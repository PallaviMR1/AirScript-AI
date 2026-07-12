"""
AirScript AI
core/pipeline.py

Main real-time application pipeline. Wires together every engine in the
project using only the public APIs each module already exposes:

    Camera -> HandTracker -> PenDetector -> MotionValidator -> StrokeManager
        -> CanvasManager -> StrokeRenderer / CanvasView
        -> OCREngine -> AICorrector -> Exporter

Everything is instrumented end-to-end with PerformanceMonitor.

Note: CanvasManager and StrokeManager both depend on a `models.stroke.Stroke`
/ `models.stroke.BoundingBox` implementation (imported inside those modules).
That module is assumed to exist in the project as-is; this file does not
redefine or alter it.

Controls (while the preview window has focus):
    q  - quit
    c  - clear the canvas
    z  - undo last stroke
    y  - redo last undone stroke
    t  - cycle canvas theme (LIGHT / DARK / GRID)
    h  - toggle the HUD overlay
    s  - snapshot canvas -> OCR -> AI correction -> export (txt/pdf/docx)
    p  - save the performance log to outputs/performance_log.json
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
        self.resampler = SpatialResampler(spacing=5.0)
        self.stroke_manager = StrokeManager(on_stroke_finished=self._on_stroke_finished)
        self.canvas = CanvasManager()

        # ---- Rendering ----
        self.canvas_view = CanvasView(width=width, height=height, theme=CanvasTheme.LIGHT)
        self.renderer = StrokeRenderer(width=width, height=height)

        # ---- Recognition / Output ----
        self.ocr = OCREngine()
        self.ai = AICorrector()
        self.exporter = Exporter()

        # ---- Telemetry ----
        self.monitor = PerformanceMonitor(thread_safe=False)

        self._running = False
        self._show_hud = True
        self._last_result_text = ""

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

        try:
            while self._running:
                self.monitor.tick()

                with self.monitor.measure("camera_read"):
                    frame = self.camera.read()
                if frame is None:
                    continue

                frame = cv2.flip(frame, 1)

                with self.monitor.measure("hand_tracking"):
                    results = self.hand_tracker.process(frame)
                    hands = self.hand_tracker.extract_hand_data(frame, results)
                hand = hands[0] if hands else None

                self.monitor.record_tracking(hand is not None)
                self._process_hand(hand)

                canvas_frame = self._render_frame()

                if self._show_hud:
                    self._draw_hud(canvas_frame)

                cv2.imshow(window_name, canvas_frame)
                key = cv2.waitKey(1) & 0xFF
                self._handle_key(key)

        finally:
            self._shutdown()

    # -----------------------------------------------------
    # Per-frame gesture / ink handling
    # -----------------------------------------------------
    def _process_hand(self, hand):
        if hand is None:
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
        self.monitor.record_pen(pen_state.name, confidence)

        tip_x, tip_y = hand.stabilized_tip

        with self.monitor.measure("validator"):
            accepted, distance, velocity, info = self.validator.validate(tip_x, tip_y)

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
            if not self.stroke_manager.has_active_stroke():
                self.stroke_manager.start_stroke()
            if accepted:
                self.stroke_manager.add_point(tip_x, tip_y)
        else:
            if self.stroke_manager.has_active_stroke():
                self.stroke_manager.end_stroke()
            self.validator.reset()

        self.renderer.update_canvas_cursor(
            tip_x,
            tip_y,
            writing=(pen_state == PenState.WRITING),
            tracking=True,
        )

    # -----------------------------------------------------
    # Rendering
    # -----------------------------------------------------
    def _render_frame(self):
        with self.monitor.measure("canvas_render"):
            self.renderer.set_adaptive_color(
                "black" if self.canvas_view.theme == CanvasTheme.DARK else "white"
            )
            background = self.canvas_view.background_copy()
            live_stroke = self.stroke_manager.get_live_stroke()
            ink_layer = self.renderer.draw(self.canvas.get_strokes(), live_stroke)
            canvas_frame = self.canvas_view.blend(background, ink_layer)
        return canvas_frame

    def _draw_hud(self, canvas_frame):
        hud = self.monitor.get_hud_stats()
        stats = self.canvas.get_stats()
        info_lines = [
            f"FPS: {hud['fps']}",
            f"Pen: {hud['pen_state']} ({hud['confidence']:.2f})",
            f"Strokes: {stats['stroke_count']}  Pts: {stats['point_count']}",
            f"Accept: {hud['accept_rate']}%",
            f"Theme: {self.canvas_view.theme.name}",
        ]
        self.canvas_view.draw_hud(canvas_frame, title="AirScript AI", info_lines=info_lines)

    # -----------------------------------------------------
    # Keyboard controls
    # -----------------------------------------------------
    def _handle_key(self, key: int):
        if key in (ord('q'), 27):  # 'q' or ESC
            self._running = False
        elif key == ord('c'):
            self.canvas.clear()
            self.stroke_manager.clear()
            self.validator.reset()
            self.renderer.clear()
        elif key == ord('z'):
            self.canvas.undo()
        elif key == ord('y'):
            self.canvas.redo()
        elif key == ord('t'):
            self.canvas_view.toggle()
            self.renderer.invalidate_cache()
        elif key == ord('h'):
            self._show_hud = not self._show_hud
        elif key == ord('s'):
            self.export_and_recognize()
        elif key == ord('p'):
            self._save_performance_log()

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
        pad = 20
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

        with self.monitor.measure("ai_correction"):
            corrected = self.ai.correct(raw_text, return_metadata=True)

        final_text = corrected.get("corrected_text", raw_text) or raw_text
        self._last_result_text = final_text
        self._log(f"OCR+AI result ({len(final_text)} chars): {final_text[:80]!r}")

        with self.monitor.measure("export"):
            paths = self.exporter.export_all(final_text)
        self._log(f"Exported: {paths}")
        return paths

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
