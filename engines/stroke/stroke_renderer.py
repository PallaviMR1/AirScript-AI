"""
AirScript AI
engines/stroke/stroke_renderer.py

High-performance, layered digital ink renderer.
Strictly outputs np.uint8 BGR arrays matching the (1280, 720, 3) frame shape.
"""

import math
import cv2
import numpy as np
from typing import List, Tuple, Optional, Any

class StrokeRenderer:
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height

        # Strictly initialized as uint8 to prevent OpenCV crash (-209)
        self.permanent_layer: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self.live_layer: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self.cursor_layer: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self.overlay: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)

        self._committed_count: int = 0
        self.stroke_color: Tuple[int, int, int] = (0, 0, 0)

        # Pen config
        self.min_width: int = 3
        self.max_width: int = 7
        self.line_type = cv2.LINE_AA
        self.max_segment_length: int = 40

        # Cursor State
        self.cursor_x: Optional[float] = None
        self.cursor_y: Optional[float] = None
        self.cursor_writing: bool = False
        self.cursor_tracking: bool = True
        self.cursor_radius = 10
        self.crosshair = 12

    # --- API EXPECTED BY PIPELINE ---

    def set_color(self, color: Tuple[int, int, int]):
        self.stroke_color = color

    def set_adaptive_color(self, canvas_mode: str = "white"):
        color = (255, 255, 255) if canvas_mode == "black" else (0, 0, 0)
        if color != self.stroke_color:
            self.stroke_color = color
            self.invalidate_cache()

    def clear(self):
        self.permanent_layer.fill(0)
        self.live_layer.fill(0)
        self.cursor_layer.fill(0)
        self.overlay.fill(0)
        self._committed_count = 0

    def invalidate_cache(self):
        self.permanent_layer.fill(0)
        self._committed_count = 0

    def update_canvas_cursor(self, x: float, y: float, writing: bool, tracking: bool = True):
        self.cursor_x = x
        self.cursor_y = y
        self.cursor_writing = bool(writing)
        self.cursor_tracking = bool(tracking)

    def hide_canvas_cursor(self):
        self.cursor_x = None
        self.cursor_y = None

    def draw_cursor(self, frame: np.ndarray, x: float, y: float, writing: bool = False, tracking: bool = True) -> np.ndarray:
        """AR camera cursor. Returns uint8 frame."""
        if frame is None: return frame

        cx, cy = int(round(x)), int(round(y))
        color = (0, 0, 255) if writing else (0, 255, 0)
        if not tracking: color = (150, 150, 150)

        cv2.circle(frame, (cx, cy), self.cursor_radius, color, 2, self.line_type)
        cv2.circle(frame, (cx, cy), max(2, self.cursor_radius // 3), color, -1, self.line_type)
        return frame

    def draw(self, strokes: List[Any], live_stroke: Optional[Any] = None) -> np.ndarray:
        """
        Exact signature expected by pipeline.
        Returns a (H, W, 3) uint8 numpy array.
        """
        new_count = len(strokes)
        if new_count < self._committed_count:
            self.invalidate_cache()
            new_count = len(strokes)

        if new_count > self._committed_count:
            for stroke in strokes[self._committed_count:new_count]:
                self._render_stroke(stroke, self.permanent_layer)
            self._committed_count = new_count

        self.live_layer.fill(0)
        if live_stroke is not None:
            self._render_stroke(live_stroke, self.live_layer)

        self.cursor_layer.fill(0)
        if self.cursor_x is not None and self.cursor_y is not None:
            self._draw_crosshair()

        self.overlay = cv2.add(self.permanent_layer, self.live_layer)
        self.overlay = cv2.add(self.overlay, self.cursor_layer)

        # Guarantee uint8 return
        return self.overlay.astype(np.uint8)

    # --- INTERNAL RENDERING ---

    def _render_stroke(self, stroke: Any, layer: np.ndarray):
        points = getattr(stroke, "points", [])
        if len(points) < 2: return

        # Fast integer polyline rendering
        pts = np.array([[int(round(p.x)), int(round(p.y))] for p in points], dtype=np.int32)
        cv2.polylines(layer, [pts], isClosed=False, color=self.stroke_color, thickness=4, lineType=self.line_type)

        # Round caps
        for p in (pts[0], pts[-1]):
            cv2.circle(layer, tuple(p), 2, self.stroke_color, -1, self.line_type)

    def _draw_crosshair(self):
        cx, cy = int(round(self.cursor_x)), int(round(self.cursor_y))
        color = (0, 0, 255) if self.cursor_writing else (0, 255, 0)

        cv2.line(self.cursor_layer, (cx - self.crosshair, cy), (cx + self.crosshair, cy), color, 1, self.line_type)
        cv2.line(self.cursor_layer, (cx, cy - self.crosshair), (cx, cy + self.crosshair), color, 1, self.line_type)
        cv2.circle(self.cursor_layer, (cx, cy), self.cursor_radius, color, 2, self.line_type)
