"""
AirScript AI
Core Processing Pipeline (pipeline.py)

Final version with all architectural fixes:
- Cursor snaps exactly to resampled ink points (no drift)
- Proper stroke initialization sequence (seed before start)
- Validator API fully utilized (discontinuities, timeouts, duplicates)
- Render cache conflict eliminated (delegated to StrokeRenderer.draw)
- True color-agnostic mask-based OCR preprocessing
- Dynamic tracking health applied to cursor visuals
"""

import os
import time
import math
import cv2
import numpy as np

from engines.motion.validator import MotionValidator
from engines.recognition.ocr_engine import OCREngine
from engines.language.ai_corrector import AICorrector
from engines.export.exporter import Exporter
from engines.vision.camera import Camera
from engines.vision.hand_tracker import HandTracker

from engines.virtual_pen.pen_detector import PenDetector, PenState
from engines.stroke.stroke_manager import StrokeManager
from engines.stroke.stroke_renderer import StrokeRenderer
from engines.canvas.canvas import CanvasManager
from ui.canvas_view import CanvasView

from engines.digital_ink.point_filter import OneEuroFilter
from engines.debug.performance_monitor import PerformanceMonitor


# ---------------------------------------------------------
# Spatial Resampler
# ---------------------------------------------------------
class SpatialResampler:
    def __init__(self, spacing: float = 2.5, max_segment: float = 150.0):
        self.spacing = max(0.5, float(spacing))
        self.max_segment = float(max_segment)
        self._last = None

    def reset(self):
        self._last = None

    def add_point(self, x: float, y: float):
        if self._last is None:
            self._last = (float(x), float(y))
            return [(float(x), float(y))]

        x0, y0 = self._last
        x1, y1 = float(x), float(y)
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)

        if dist < 1e-6:
            return []

        if dist > self.max_segment:
            self._last = (x1, y1)
            return [(x1, y1)]

        steps = max(1, int(math.floor(dist / self.spacing)))
        points = []
        for s in range(1, steps + 1):
            t = s / float(steps)
            xi = x0 + dx * t
            yi = y0 + dy * t
            points.append((xi, yi))

        self._last = (x1, y1)
        return points


# ---------------------------------------------------------
# Hand Selector
# ---------------------------------------------------------
class HandSelector:
    def __init__(self):
        self.last_pos = None

    def select(self, hands):
        if not hands:
            return None
        
        if self.last_pos is None:
            hand = hands[0]
            fingertip = hand.landmarks[8]
            self.last_pos = (fingertip.px, fingertip.py)
            return hand
            
        best, best_dist = None, None
        lx, ly = self.last_pos
        for h in hands:
            f = h.landmarks[8]
            dx, dy = f.px - lx, f.py - ly
            d2 = dx * dx + dy * dy
            if best is None or d2 < best_dist:
                best, best_dist = h, d2
                
        f = best.landmarks[8]
        self.last_pos = (f.px, f.py)
        return best

    def reset(self):
        self.last_pos = None


# ==========================================================
# Processing Pipeline
# ==========================================================
class ProcessingPipeline:
    def __init__(self, debug=False):
        os.makedirs("outputs", exist_ok=True)
        self.DEBUG = debug

        self.camera = Camera()
        self.hand_tracker = HandTracker()

        self.pen_detector = PenDetector()
        self.point_filter = OneEuroFilter(min_cutoff=1.2, beta=0.03, d_cutoff=1.0)
        self.validator = MotionValidator(
            min_distance=1.0, 
            max_distance=150.0,
            max_velocity=6000.0, 
            tracking_timeout=0.30
        )
        self.resampler = SpatialResampler(spacing=2.5, max_segment=self.validator.max_distance)

        self.stroke_manager = StrokeManager()
        self.canvas = CanvasManager()
        self.renderer = StrokeRenderer()
        self.canvas_view = CanvasView(width=1280, height=720)

        self.ocr = OCREngine()
        self.ai = AICorrector()
        self.exporter = Exporter()

        self.monitor = PerformanceMonitor()
        self.hand_selector = HandSelector()

        self.previous_state = PenState.HOVER
        self.current_state = PenState.HOVER
        self.state_counter = 0
        self.required_frames = 3

        self.write_confirm_start = None
        self.write_confirm_duration = 0.08

    # --------------------------------------------------
    def update_state(self, detected_state):
        if detected_state == self.current_state:
            self.state_counter += 1
        else:
            self.current_state = detected_state
            self.state_counter = 1
            
        if self.state_counter >= self.required_frames:
            return self.current_state
            
        return self.previous_state

    # --------------------------------------------------
    def capture_frame(self):
        frame = self.camera.read()
        if frame is None:
            return None, None
            
        self.monitor.update_frame()
        frame = cv2.flip(frame, 1)
        
        results = self.hand_tracker.process(frame)
        hands = self.hand_tracker.extract_hand_data(frame, results)
        
        if self.DEBUG:
            try:
                frame = self.hand_tracker.draw_landmarks(frame, results)
            except Exception:
                pass
                
        return frame, hands

    # --------------------------------------------------
    def process_hand(self, frame, hands):
        if not hands:
            self.renderer.hide_canvas_cursor()
            self.monitor.hand_lost()
            if self.stroke_manager.has_active_stroke():
                if self.stroke_manager.tracking_lost():
                    finished = self.stroke_manager.end_stroke()
                    if finished is not None:
                        self.canvas.add_stroke(finished)
                    self.validator.reset()
                    self.hand_selector.reset()
                    self.resampler.reset()
                    self.write_confirm_start = None
            return frame

        hand = self.hand_selector.select(hands)
        if hand is None:
            self.monitor.hand_lost()
            return frame

        fingertip = hand.landmarks[8]
        fx, fy = self.point_filter.filter(fingertip.px, fingertip.py)

        # Handle API gracefully just in case
        val_result = self.validator.validate(fx, fy)
        if len(val_result) == 4:
            accepted, distance, velocity, info = val_result
        else:
            accepted, distance, velocity = val_result
            info = {}

        self.monitor.update_velocity(velocity if velocity else 0)
        self.monitor.update_jump(distance)
        
        # Determine tracking health dynamically
        is_tracking = accepted and not info.get("timeout", False)

        # Handle discontinuities seamlessly
        if info.get("discontinuity") or info.get("timeout"):
            if self.stroke_manager.has_active_stroke():
                finished = self.stroke_manager.end_stroke()
                if finished is not None:
                    self.canvas.add_stroke(finished)
                self.write_confirm_start = None
            self.resampler.reset()

        self.monitor.hand_found()
        self.stroke_manager.tracking_found()

        detected_state = self.pen_detector.get_state(hand)
        pen_state = self.update_state(detected_state)
        now = time.perf_counter()

        cursor_x, cursor_y = fx, fy

        if pen_state == PenState.WRITING:
            if self.write_confirm_start is None:
                self.write_confirm_start = now
            if (self.write_confirm_start is not None and
                (now - self.write_confirm_start) >= self.write_confirm_duration and
                not self.stroke_manager.has_active_stroke()):
                if accepted:
                    self.resampler.reset()
                    # Seed point, start stroke, then add point
                    resampled_points = self.resampler.add_point(fx, fy)
                    self.stroke_manager.start_stroke()
                    for rx, ry in resampled_points:
                        self.stroke_manager.add_point(rx, ry)
                        cursor_x, cursor_y = rx, ry
        else:
            self.write_confirm_start = None

        if pen_state == PenState.HOVER and self.previous_state == PenState.WRITING:
            finished = self.stroke_manager.end_stroke()
            if finished is not None:
                self.canvas.add_stroke(finished)
            self.validator.reset()
            self.hand_selector.reset()
            self.resampler.reset()
            self.write_confirm_start = None

        if pen_state == PenState.WRITING and self.stroke_manager.has_active_stroke():
            if accepted and not info.get("duplicate"):
                resampled_points = self.resampler.add_point(fx, fy)
                for (rx, ry) in resampled_points:
                    stored = self.stroke_manager.add_point(rx, ry)
                    if stored:
                        self.monitor.point_added()
                        cursor_x, cursor_y = rx, ry  # Snap cursor perfectly to ink
                    else:
                        self.monitor.point_rejected()
            elif info.get("duplicate"):
                # Silently ignore duplicates to keep stats clean
                pass
            else:
                self.monitor.point_rejected()

        self.previous_state = pen_state

        # Update visuals using precise ink-aligned coordinates and true tracking state
        self.renderer.update_canvas_cursor(
            cursor_x, 
            cursor_y, 
            writing=(pen_state == PenState.WRITING), 
            tracking=is_tracking
        )
        
        frame = self.renderer.draw_cursor(
            frame, 
            cursor_x, 
            cursor_y, 
            writing=(pen_state == PenState.WRITING), 
            tracking=is_tracking
        )
        
        return frame

    # --------------------------------------------------
    def compose_frame(self, camera_frame):
        self.renderer.set_color(self.canvas_view.ink_color())
        overlay = self.renderer.draw(self.canvas.get_strokes(), self.stroke_manager.get_live_stroke())
        display_frame = self.canvas_view.background()

        # Crisp mask-based blending
        mask = np.any(overlay != 0, axis=2)
        display_frame[mask] = overlay[mask]

        # PiP camera (cursor is already baked into camera_frame)
        try:
            pip_w, pip_h = 260, 180
            camera_small = cv2.resize(camera_frame, (pip_w, pip_h))
            h, w = display_frame.shape[:2]
            margin = 20
            y1, y2 = h - pip_h - margin, h - margin
            x1, x2 = w - pip_w - margin, w - margin
            
            # Place PiP and outline
            display_frame[y1:y2, x1:x2] = camera_small
            cv2.rectangle(
                display_frame,
                (x1 - 2, y1 - 2),
                (x2 + 2, y2 + 2),
                (180, 180, 180),
                2,
            )
        except Exception:
            pass

        fps_display = int(self.monitor.current_fps)
        mode = "WRITING" if self.stroke_manager.has_active_stroke() else "READY"
        self.draw_hud(display_frame, mode, fps_display)

        cv2.imshow("AirScript AI", display_frame)
        return display_frame, overlay

    # --------------------------------------------------
    def draw_hud(self, frame, mode, fps):
        cv2.rectangle(frame, (10, 10), (470, 220), (35, 35, 35), -1)
        cv2.putText(frame, "AirScript AI", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "T = Toggle Canvas | C = Clear | R = OCR | Q = Quit",
                    (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        color = (0, 255, 0) if mode == "READY" else (0, 0, 255)
        cv2.putText(frame, f"Mode : {mode}", (930, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"FPS : {fps}", (930, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        try:
            stats = self.monitor.stats()
            cv2.putText(frame, f"Added : {stats.get('added', 0)}", (930, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Rejected : {stats.get('rejected', 0)}", (930, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            avg_vel = stats.get("avg_velocity", None)
            if avg_vel is not None:
                cv2.putText(frame, f"Avg Vel : {avg_vel:.1f}", (930, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(frame, f"Tracking Lost : {stats.get('lost', 0)}", (930, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            canvas_mode = "Black" if self.canvas_view.dark_mode else "White"
            cv2.putText(frame, f"Canvas : {canvas_mode}", (25, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(frame, f"Filter : OneEuro", (25, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(frame, f"Strokes : {len(self.canvas.get_strokes())}", (25, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(frame, f"Points : {self.stroke_manager.total_points() if hasattr(self.stroke_manager, 'total_points') else 0}",
                        (25, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        except Exception:
            pass

    # --------------------------------------------------
    def run_ocr_pipeline(self, overlay):
        try:
            os.makedirs("outputs", exist_ok=True)
            bg = self.canvas_view.background()
            
            if overlay.shape != bg.shape:
                bg = cv2.resize(bg, (overlay.shape[1], overlay.shape[0]))

            # Create binary mask where ink exists regardless of theme
            mask = np.any(overlay != bg, axis=2).astype(np.uint8) * 255

            coords = cv2.findNonZero(mask)
            if coords is None:
                print("No writing found for OCR.")
                return None

            x, y, w, h = cv2.boundingRect(coords)
            
            # Crop mask closely with padding
            pad = 15
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(mask.shape[1], x + w + pad)
            y1 = min(mask.shape[0], y + h + pad)
            crop_mask = mask[y0:y1, x0:x1]

            # Reconstruct high-contrast black on white text
            th = np.ones_like(crop_mask) * 255
            th[crop_mask == 255] = 0

            # Close micro-gaps
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

            # Scale up for OCR engine readability
            h2, w2 = th.shape[:2]
            th_resized = cv2.resize(th, (w2 * 2, h2 * 2), interpolation=cv2.INTER_LINEAR)

            image_path = "outputs/handwriting_preprocessed.png"
            cv2.imwrite(image_path, th_resized)

            print("\nRunning OCR on optimized document matrix...")
            ocr_text = self.ocr.recognize(image_path)

            corrected_text = self.ai.correct(ocr_text)
            files = self.exporter.export_all(corrected_text)

            return {
                "raw": ocr_text,
                "corrected": corrected_text,
                "files": files,
                "timestamp": time.time(),
            }
        except Exception as e:
            print("OCR Pipeline Error:", e)
            return None

    # --------------------------------------------------
    def handle_keyboard(self, overlay):
        key = cv2.waitKey(1) & 0xFF

        if key == ord("t"):
            self.canvas_view.toggle()
        elif key == ord("c"):
            self.stroke_manager.clear()
            try:
                self.canvas.clear()
            except Exception:
                pass
            self.validator.reset()
            self.hand_selector.reset()
            self.resampler.reset()
            self.write_confirm_start = None
        elif key == ord("r"):
            try:
                self.run_ocr_pipeline(overlay)
            except Exception as e:
                print("OCR Error:", e)
        elif key == ord("q"):
            return False

        return True

    # --------------------------------------------------
    def run(self):
        self.camera.start()
        try:
            while True:
                frame, hands = self.capture_frame()
                if frame is None:
                    break

                frame = self.process_hand(frame, hands)
                display_frame, overlay = self.compose_frame(frame)

                if not self.handle_keyboard(overlay):
                    break
        finally:
            try:
                self.camera.stop()
            except Exception:
                pass
            try:
                self.hand_tracker.close()
            except Exception:
                pass
            cv2.destroyAllWindows()