"""
AirScript AI
core/pipeline.py

Main real-time application pipeline. Wires together every engine in the
project using only the public APIs each module already exposes:

    Camera -> HandTracker -> PenDetector -> MotionValidator -> StrokeManager
        -> CanvasManager -> StrokeRenderer / CanvasView
        -> OCREngine -> AICorrector -> Exporter (text) + CanvasExporter (image)

Everything is instrumented end-to-end with PerformanceMonitor.

Controls (while the preview window has focus):
    q  - quit
    c  - clear the canvas
    z  - undo last stroke
    y  - redo last undone stroke
    t  - cycle canvas theme (LIGHT / DARK / GRID)
    h  - toggle the HUD overlay
    s  - snapshot canvas -> OCR -> AI correction -> export (txt/pdf/docx + image)
    p  - save the performance log to outputs/performance_log.json
    v  - toggle the live camera preview

Writing gesture:
    - Raise your INDEX FINGER to write.
    - Raise INDEX + MIDDLE fingers together to pause or finish the stroke.
"""

from __future__ import annotations

import os
import time

import cv2

from engines.vision.camera import Camera
from engines.vision.hand_tracker import HandTracker
from engines.virtual_pen.pen_detector import PenDetector, PenState
from engines.motion.validator import MotionValidator
from engines.stroke.stroke_manager import StrokeManager
from engines.digital_ink.resampler import SpatialResampler
from engines.canvas.canvas import CanvasManager
from engines.canvas.exporter import CanvasExporter
from ui.canvas_view import CanvasView, CanvasTheme
from engines.stroke.stroke_renderer import StrokeRenderer
from engines.recognition.ocr_engine import OCREngine
from engines.language.ai_corrector import AICorrector
from engines.export.exporter import Exporter
from engines.debug.performance_monitor import PerformanceMonitor


class Pipeline:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        verbose: bool = True,
    ):
        self.width = width
        self.height = height
        self._verbose = verbose

        # ---- Capture ----
        self.camera = Camera(
            width=width,
            height=height,
            fps=fps,
            logger=self._log,
        )

        # ---- Tracking / Gesture ----
        self.hand_tracker = HandTracker()
        self.pen_detector = PenDetector()
        self.validator = MotionValidator()

        # ---- Ink pipeline ----
        self.resampler = SpatialResampler(spacing=3.0)
        self.stroke_manager = StrokeManager(on_stroke_finished=self._on_stroke_finished)
        self.canvas = CanvasManager()

        # ---- Rendering ----
        self.canvas_view = CanvasView(width=width, height=height, theme=CanvasTheme.LIGHT)
        self.renderer = StrokeRenderer(width=width, height=height)

        # ---- Recognition / Output ----
        self.ocr = OCREngine()
        self.ai = AICorrector(logger=self._log)
        self.exporter = Exporter()           # text exporter (TXT / PDF / DOCX text)
        self.canvas_exporter = CanvasExporter()  # image exporter (PNG / PDF / DOCX with image)

        # ---- Telemetry ----
        self.monitor = PerformanceMonitor(thread_safe=False)

        self._running = False
        self._show_hud = True
        self._show_camera = True
        self._last_result_text = ""
        self._camera_frame = None
        self._pointer = None
        self._pen_state = PenState.HOVER
        self._pen_confidence = 0.0

        # Export status banner (shown on canvas for a few seconds after export)
        self._export_status: str = ""
        self._export_status_time: float = 0.0
        self._EXPORT_BANNER_DURATION: float = 4.0  # seconds to show the banner

    # -----------------------------------------------------
    # Logging
    # -----------------------------------------------------
    def _log(self, msg: str):
        if self._verbose:
            print(f"[Pipeline] {msg}")

    # -----------------------------------------------------
    # Stroke lifecycle callback (fired by StrokeManager)
    # -----------------------------------------------------
    def _on_stroke_finished(self, stroke):
        """Resample the finished stroke for consistent spacing, then commit it."""
        try:
            points = getattr(stroke, "points", None)
            if points:
                stroke.points = self.resampler.resample(points)
                stroke.recompute_metrics()
        except Exception as e:
            self._log(f"Resample failed: {e}")

        if not self.canvas.add_stroke(stroke, finalize=True):
            self._log("Stroke rejected by CanvasManager")

    # -----------------------------------------------------
    # Main loop
    # -----------------------------------------------------
    def run(self):
        self.camera.start()
        self._running = True

        window_name = "AirScript AI"
        cv2.namedWindow(window_name)

        # Print startup controls
        self._log("Controls: [s] Export  [c] Clear  [z] Undo  [y] Redo  [t] Theme  [h] HUD  [v] Camera  [q] Quit")
        self._log("Gesture : index finger writes | index + middle fingers pause")

        try:
            while self._running:
                self.monitor.tick()

                with self.monitor.measure("camera_read"):
                    frame = self.camera.read()
                if frame is None:
                    continue

                frame = cv2.flip(frame, 1)
                self._camera_frame = frame

                with self.monitor.measure("hand_tracking"):
                    results = self.hand_tracker.process(frame)
                    hands = self.hand_tracker.extract_hand_data(frame, results)
                hand = hands[0] if hands else None

                self.monitor.record_tracking(hand is not None)
                self._process_hand(hand)

                canvas_frame = self._render_frame()

                if self._show_hud:
                    self._draw_hud(canvas_frame)
                self._draw_control_strip(canvas_frame)

                # Draw export status banner if active
                self._draw_export_banner(canvas_frame)

                cv2.imshow(window_name, canvas_frame)
                key = cv2.waitKeyEx(1)
                self._handle_key(key)

        finally:
            self._shutdown()

    # -----------------------------------------------------
    # Per-frame gesture / ink handling
    # -----------------------------------------------------
    def _process_hand(self, hand):
        if hand is None:
            self._pointer = None
            self._pen_state = PenState.HOVER
            self._pen_confidence = 0.0
            timed_out = self.stroke_manager.tracking_lost()
            if timed_out:
                self.stroke_manager.end_stroke()
                self.validator.reset()
            self.renderer.hide_canvas_cursor()
            return

        self.stroke_manager.tracking_found()

        with self.monitor.measure("pen_detector"):
            pen_state = self.pen_detector.get_state(hand)
            confidence = self.pen_detector.get_confidence()

        # The index tip is the direct and predictable writing point for both
        # the one-finger write gesture and two-finger pause gesture.
        if len(hand.landmarks) >= 9:
            tip_x, tip_y = hand.landmarks[8].px_f, hand.landmarks[8].py_f
        else:
            tip_x, tip_y = hand.stabilized_tip
        draw_x, draw_y = tip_x, tip_y

        self._pen_state = pen_state
        self._pen_confidence = confidence
        self.monitor.record_pen(pen_state.name, confidence)

        self._pointer = (draw_x, draw_y)

        with self.monitor.measure("validator"):
            accepted, distance, velocity, info = self.validator.validate(draw_x, draw_y)

        motion_info = {
            "status": "accepted" if accepted else "rejected",
            "distance": distance,
            "velocity": velocity,
            "clamped_velocity": bool(info.get("clamped_velocity", False)),
        }
        if not accepted:
            motion_info["reason"] = "duplicate" if info.get("duplicate") else "unknown"
        self.monitor.record_motion(motion_info)

        if pen_state == PenState.WRITING:
            if info.get("discontinuity") and self.stroke_manager.has_active_stroke():
                self.stroke_manager.end_stroke()
                self.validator.reset()
                accepted, distance, velocity, info = self.validator.validate(draw_x, draw_y)
            if not self.stroke_manager.has_active_stroke():
                self.stroke_manager.start_stroke()
            if accepted:
                self.stroke_manager.add_point(draw_x, draw_y)
        else:
            if self.stroke_manager.has_active_stroke():
                self.stroke_manager.end_stroke()
            self.validator.reset()

        self.renderer.update_canvas_cursor(
            draw_x,
            draw_y,
            writing=(pen_state == PenState.WRITING),
            tracking=True,
        )

    # -----------------------------------------------------
    # Rendering
    # -----------------------------------------------------
    def _render_frame(self):
        with self.monitor.measure("canvas_render"):
            self.renderer.set_color(self.canvas_view.ink_color())
            background = self.canvas_view.background_copy()
            live_stroke = self.stroke_manager.get_live_stroke()
            ink_layer = self.renderer.draw(self.canvas.get_strokes(), live_stroke)
            canvas_frame = self.canvas_view.blend(background, ink_layer, copy_base=False)
            if self._show_camera:
                self._draw_camera_preview(canvas_frame)
        return canvas_frame

    def _draw_camera_preview(self, canvas_frame):
        """Draw a mirrored camera picture-in-picture with a clear pointer state."""
        if self._camera_frame is None:
            return
        preview_w = min(360, max(160, self.width // 4))
        preview_h = int(preview_w * self.height / self.width)
        margin = 16
        x0, y0 = self.width - preview_w - margin, self.height - preview_h - margin
        preview = cv2.resize(self._camera_frame, (preview_w, preview_h))
        if self._pointer is None:
            label, color = "NO HAND", (100, 100, 255)
        elif self._pen_state == PenState.WRITING:
            label, color = "WRITING", (0, 0, 255)
        else:
            label, color = "INDEX TO WRITE", (0, 220, 0)
        if self._pointer is not None:
            px = int(self._pointer[0] * preview_w / self.width)
            py = int(self._pointer[1] * preview_h / self.height)
            cv2.circle(preview, (px, py), 12, color, 3, cv2.LINE_AA)
            cv2.circle(preview, (px, py), 3, color, -1, cv2.LINE_AA)
        canvas_frame[y0:y0 + preview_h, x0:x0 + preview_w] = preview
        cv2.rectangle(canvas_frame, (x0, y0), (x0 + preview_w, y0 + preview_h), color, 3, cv2.LINE_AA)
        cv2.rectangle(canvas_frame, (x0, y0 - 24), (x0 + preview_w, y0), (25, 25, 25), -1)
        cv2.putText(canvas_frame, label, (x0 + 7, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _draw_hud(self, canvas_frame):
        hud = self.monitor.get_hud_stats()
        stats = self.canvas.get_stats()
        ai_status = "ON  (" + self.ai.config.model_name + ")" if self.ai.available else "OFF (local fallback)"
        info_lines = [
            f"FPS: {hud['fps']}",
            f"Pen: {hud['pen_state']} ({hud['confidence']:.2f})",
            f"Strokes: {stats['stroke_count']}  Pts: {stats['point_count']}",
            f"Accept: {hud['accept_rate']}%",
            f"Theme: {self.canvas_view.theme.name}",
            f"AI: {ai_status}",
            "Gesture: Index writes. Index + middle pauses.",
            "[z] Undo  [y] Redo  [h] Info  [v] Camera",
            "[c] Clear  [s] Export  [t] Theme  [q] Quit",
        ]
        self.canvas_view.draw_hud(canvas_frame, title="AirScript AI", info_lines=info_lines)

    def _draw_export_banner(self, canvas_frame):
        """Draw a temporary status banner after export."""
        if not self._export_status:
            return
        elapsed = time.perf_counter() - self._export_status_time
        if elapsed > self._EXPORT_BANNER_DURATION:
            self._export_status = ""
            return

        # Fade alpha from 1.0 -> 0.0 in the last second
        alpha = 1.0
        fade_start = self._EXPORT_BANNER_DURATION - 1.0
        if elapsed > fade_start:
            alpha = 1.0 - (elapsed - fade_start)

        h, w = canvas_frame.shape[:2]
        banner_h = 50
        y0 = h // 2 - banner_h // 2
        y1 = y0 + banner_h

        # Draw semi-transparent banner
        is_success = self._export_status.startswith("OK")
        bg_color = (20, 120, 20) if is_success else (20, 20, 180)
        overlay = canvas_frame.copy()
        cv2.rectangle(overlay, (80, y0), (w - 80, y1), bg_color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha * 0.88, canvas_frame, 1 - alpha * 0.88, 0, canvas_frame)

        # Draw text
        text_color = (255, 255, 255)
        txt = self._export_status
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(txt, font, 0.65, 2)
        tx = (w - tw) // 2
        ty = y0 + (banner_h + th) // 2
        cv2.putText(canvas_frame, txt, (tx, ty), font, 0.65, text_color, 2, cv2.LINE_AA)

    def _draw_control_strip(self, canvas_frame):
        """Keep essential controls visible even when the detailed HUD is hidden."""
        h, w = canvas_frame.shape[:2]
        text = "Click this window, then:  Z Undo   Y Redo   H Info   V Camera   C Clear   S Export   Q Quit"
        overlay = canvas_frame.copy()
        cv2.rectangle(overlay, (0, h - 34), (w, h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.88, canvas_frame, 0.12, 0, canvas_frame)
        cv2.putText(canvas_frame, text, (18, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    def _set_status(self, message: str):
        self._export_status = message
        self._export_status_time = time.perf_counter()

    # -----------------------------------------------------
    # Keyboard controls
    # -----------------------------------------------------
    def _handle_key(self, key: int):
        if key == -1:
            return
        try:
            char = chr(key & 0xFF).lower()
        except ValueError:
            char = ''

        if char == 'q' or key == 27:  # 'q' or ESC
            self._running = False
        elif char == 'c':
            self.canvas.clear()
            self.stroke_manager.clear()
            self.validator.reset()
            self.renderer.clear()
            self._set_status("OK  Canvas cleared")
        elif char == 'z':
            result = self.canvas.undo()
            self._set_status("OK  Undo: last stroke removed" if result else "Undo unavailable: no strokes")
        elif char == 'y':
            result = self.canvas.redo()
            self._set_status("OK  Redo: stroke restored" if result else "Redo unavailable: nothing to restore")
        elif char == 't':
            self.canvas_view.toggle()
            self.renderer.invalidate_cache()
            self._set_status(f"OK  Theme: {self.canvas_view.theme.name}")
        elif char == 'h':
            self._show_hud = not self._show_hud
            self._set_status("OK  Detailed info shown" if self._show_hud else "OK  Detailed info hidden")
        elif char == 'v':
            self._show_camera = not self._show_camera
            self._set_status("OK  Camera preview shown" if self._show_camera else "OK  Camera preview hidden")
        elif char == 's':
            self._trigger_export()
        elif char == 'p':
            self._save_performance_log()

    def _trigger_export(self):
        """Called when user presses 's'. Shows status banner on completion."""
        if self.canvas.is_empty():
            self._export_status = "Canvas is empty - write something first!"
            self._export_status_time = time.perf_counter()
            self._log("Canvas is empty, nothing to export.")
            return
        try:
            paths = self.export_and_recognize()
            if paths and paths.get("success"):
                n_files = len(paths.get("files", []))
                preview = (self._last_result_text[:55] + "...") if len(self._last_result_text) > 55 else self._last_result_text
                self._export_status = f"OK  Exported {n_files} files | {repr(preview)}"
            else:
                self._export_status = "Export failed — check terminal for details"
        except Exception as e:
            self._export_status = f"Export error: {e}"
            self._log(f"Export exception: {e}")
        self._export_status_time = time.perf_counter()

    # -----------------------------------------------------
    # Snapshot -> OCR -> AI correction -> Export
    # -----------------------------------------------------
    def export_and_recognize(self):
        bbox = self.canvas.get_content_bbox()
        if bbox is None:
            self._log("Canvas is empty, nothing to export.")
            return None

        with self.monitor.measure("ocr_snapshot"):
            ink_layer = self.renderer.draw(self.canvas.get_strokes(), None)
            snapshot = self.canvas_view.blend(self.canvas_view.background_copy(), ink_layer)

        min_x, min_y, max_x, max_y = bbox
        pad = 60
        x0 = max(0, int(min_x) - pad)
        y0 = max(0, int(min_y) - pad)
        x1 = min(self.width, int(max_x) + pad)
        y1 = min(self.height, int(max_y) + pad)
        crop = snapshot[y0:y1, x0:x1]

        os.makedirs("outputs", exist_ok=True)
        tmp_path = "outputs/_ocr_capture.png"
        cv2.imwrite(tmp_path, crop)

        ocr_start = time.perf_counter()
        with self.monitor.measure("ocr"):
            ocr_result = self.ocr.recognize(tmp_path, return_confidence=True)
        ocr_duration_ms = (time.perf_counter() - ocr_start) * 1000.0

        raw_text = ocr_result.get("text", "") if isinstance(ocr_result, dict) else str(ocr_result)
        word_count = len(ocr_result.get("words", [])) if isinstance(ocr_result, dict) else 0
        self.monitor.record_ocr(
            success=bool(raw_text.strip()),
            words=word_count,
            chars=len(raw_text),
            duration_ms=ocr_duration_ms,
        )

        if not raw_text.strip():
            self._log("OCR returned empty text. Canvas may need more strokes or Tesseract may need PATH setup.")

        with self.monitor.measure("ai_correction"):
            corrected = self.ai.correct(raw_text, return_metadata=True)

        final_text = corrected.get("corrected_text", raw_text) or raw_text
        used_fallback = corrected.get("used_fallback", True)
        self._last_result_text = final_text
        ai_tag = "[local]" if used_fallback else "[Gemini]"
        self._log(f"OCR+AI {ai_tag} result ({len(final_text)} chars): {final_text[:80]!r}")

        # ---- Text export (TXT / PDF / DOCX with corrected text) ----
        with self.monitor.measure("export_text"):
            text_paths = self.exporter.export_all(final_text)
        self._log(f"Text exported: {text_paths}")

        # ---- Image export (PNG / PDF / DOCX embedding the canvas image + text) ----
        image_paths = {}
        try:
            with self.monitor.measure("export_image"):
                result = self.canvas_exporter.export(
                    snapshot,
                    format="all",
                    crop_bbox=bbox,
                    white_bg=True,
                    text_content=final_text if final_text.strip() else None,
                )
            image_paths = result
            self._log(f"Image exported: png={result.get('png', {}).get('path','?')} | "
                      f"pdf={result.get('pdf', {}).get('path','?')} | "
                      f"docx={result.get('docx', {}).get('path','?')}")
        except Exception as e:
            self._log(f"Image export failed: {e}")

        files = [path for path in text_paths.values() if path]
        files.extend(
            item.get("path") for item in image_paths.values()
            if isinstance(item, dict) and item.get("success") and item.get("path")
        )
        return {
            "success": bool(files),
            "files": files,
            "text_exports": text_paths,
            "image_exports": image_paths,
            "ocr_text": raw_text,
            "corrected_text": final_text,
        }

    def _save_performance_log(self):
        os.makedirs("outputs", exist_ok=True)
        ok = self.monitor.save_log("outputs/performance_log.json")
        self._log(f"Performance log saved: {ok}")

    # -----------------------------------------------------
    # Shutdown
    # -----------------------------------------------------
    def _shutdown(self):
        self._log("Shutting down pipeline...")
        try:
            self.camera.stop()
        except Exception as e:
            self._log(f"Camera stop error: {e}")
        try:
            self.hand_tracker.close()
        except Exception as e:
            self._log(f"HandTracker close error: {e}")
        try:
            self.ai.shutdown(wait=False)
        except Exception:
            pass
        cv2.destroyAllWindows()
        self._save_performance_log()


def main():
    pipeline = Pipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
