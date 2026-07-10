"""
AirScript AI
Digital Ink Engine

stroke_renderer.py

Renderer vFinal — efficient, high-quality digital ink renderer.

Features:
- Layered rendering: permanent / live / cursor layers
- Commit cache to avoid re-rendering completed strokes
- Catmull-Rom spline smoothing
- Split invalid runs to avoid long jumps
- Optimized drawing: single polyline + sparse joint circles (fewer draw calls)
- Live vs final sampling (fast live, high-quality final)
- Camera cursor (outer ring, inner dot, glow) and canvas cursor (crosshair + circle)
- Adaptive color helper and explicit color API
- Fast composite using OpenCV add with NumPy fallback
"""

import math
import numpy as np
import cv2
from typing import Optional


class StrokeRenderer:
    def __init__(self, width: int = 1280, height: int = 720):
        # Canvas dimensions
        self.width = width
        self.height = height

        # Layered rendering
        self.permanent_layer = np.zeros((height, width, 3), dtype=np.uint8)
        self.live_layer = np.zeros((height, width, 3), dtype=np.uint8)
        self.cursor_layer = np.zeros((height, width, 3), dtype=np.uint8)
        self.overlay = np.zeros((height, width, 3), dtype=np.uint8)

        # Commit cache (how many strokes have been stamped to permanent_layer)
        self._committed_count = 0

        # Ink appearance (explicit only — pipeline chooses adaptive color)
        self.stroke_color = (0, 0, 0)

        # Dynamic width range (pixels)
        self.min_width = 3
        self.max_width = 7

        # Cursor appearance (camera + canvas)
        self.cursor_radius = 10

        # Ink appears slightly below fingertip (keep original behavior)
        self.pen_offset = 18

        # Rendering
        self.line_type = cv2.LINE_AA

        # Segment rules (safety net)
        self.max_segment_length = 40  # pixels

        # Sampling density
        self.samples_per_segment = 4
        self.samples_per_segment_final = 10

        # Velocity sensitivity for width mapping (pixels/sec -> width)
        self._velocity_sensitivity = 1500.0

        # Canvas cursor
        self.show_canvas_cursor = True
        self.cursor_x: Optional[float] = None
        self.cursor_y: Optional[float] = None
        self.cursor_writing = False
        self.cursor_tracking = True

        # Cursor colors
        self.cursor_ready_color = (0, 255, 0)
        self.cursor_write_color = (0, 0, 255)
        self.cursor_lost_color = (150, 150, 150)

        # Crosshair size
        self.crosshair = 12

        # Draw cursor shadow
        self.cursor_shadow = True

    # -------------------------
    # Color API
    # -------------------------
    def set_color(self, color):
        """Set ink color explicitly. Pipeline decides canvas mode."""
        self.stroke_color = color

    def set_adaptive_color(self, canvas_mode: str = "white"):
        """
        Convenience: set ink color based on canvas background.
        canvas_mode: "white" or "black"
        """
        if canvas_mode == "white":
            self.stroke_color = (0, 0, 0)
        elif canvas_mode == "black":
            self.stroke_color = (255, 255, 255)
        else:
            self.stroke_color = (0, 0, 0)

    # -------------------------
    # Geometry / math helpers
    # -------------------------
    def _distance(self, p1, p2) -> float:
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def _point_time(self, p) -> Optional[float]:
        for attr in ("t", "time", "timestamp"):
            val = getattr(p, attr, None)
            if val is not None:
                try:
                    return float(val)
                except Exception:
                    return None
        return None

    def _stroke_width(self, distance: float, velocity: Optional[float] = None) -> int:
        if velocity is not None:
            width = self.max_width - (velocity / self._velocity_sensitivity)
        else:
            width = self.max_width - (distance / 18.0)
        width = max(self.min_width, min(self.max_width, width))
        return int(round(width))

    def _valid_segment(self, p1, p2) -> bool:
        distance = self._distance(p1, p2)
        return distance <= self.max_segment_length

    def _offset(self, x: float, y: float) -> tuple:
        ox = int(round(x))
        oy = int(round(y + self.pen_offset))
        ox = max(0, min(self.width - 1, ox))
        oy = max(0, min(self.height - 1, oy))
        return ox, oy

    @staticmethod
    def _catmull_rom_point(p0, p1, p2, p3, t: float) -> tuple:
        t2 = t * t
        t3 = t2 * t
        x = 0.5 * (
            (2 * p1[0])
            + (-p0[0] + p2[0]) * t
            + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
            + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
        )
        y = 0.5 * (
            (2 * p1[1])
            + (-p0[1] + p2[1]) * t
            + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
            + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
        )
        return x, y

    # -------------------------
    # Cursor API
    # -------------------------
    def update_canvas_cursor(self, x: float, y: float, writing: bool, tracking: bool = True):
        """Update cursor position, writing state, and tracking state."""
        self.cursor_x = x
        self.cursor_y = y
        self.cursor_writing = bool(writing)
        self.cursor_tracking = bool(tracking)

    def hide_canvas_cursor(self):
        """Hide cursor when tracking is lost or explicitly requested."""
        self.cursor_x = None
        self.cursor_y = None

    def _cursor_color(self):
        if not self.cursor_tracking:
            return self.cursor_lost_color
        if self.cursor_writing:
            return self.cursor_write_color
        return self.cursor_ready_color

    def draw_canvas_cursor(self):
        """Draw crosshair + circle cursor onto cursor_layer (not the ink layers)."""
        if not self.show_canvas_cursor:
            return
        if self.cursor_x is None or self.cursor_y is None:
            return

        cx, cy = self._offset(self.cursor_x, self.cursor_y)
        color = self._cursor_color()

        if self.cursor_shadow:
            cv2.circle(self.cursor_layer, (cx + 2, cy + 2), self.cursor_radius,
                       (50, 50, 50), 2, self.line_type)

        cv2.line(self.cursor_layer, (cx - self.crosshair, cy),
                 (cx + self.crosshair, cy), color, 1, self.line_type)
        cv2.line(self.cursor_layer, (cx, cy - self.crosshair),
                 (cx, cy + self.crosshair), color, 1, self.line_type)
        cv2.circle(self.cursor_layer, (cx, cy), self.cursor_radius,
                   color, 2, self.line_type)

    # -------------------------
    # Camera cursor (display-only)
    # -------------------------
    def draw_cursor(self, frame, x: float, y: float, writing: bool = False, tracking: bool = True):
        """
        Draw a professional cursor on the provided camera frame:
        outer ring, inner dot, glow, shadow, and crosshair.
        Display-only — does not touch any ink layer.
        """
        if frame is None:
            return frame

        cx, cy = self._offset(x, y)

        if not tracking:
            color = self.cursor_lost_color
        elif writing:
            color = self.cursor_write_color
        else:
            color = self.cursor_ready_color

        if self.cursor_shadow:
            cv2.circle(frame, (cx + 2, cy + 2), self.cursor_radius + 2,
                       (50, 50, 50), 2, self.line_type)

        glow_radius = self.cursor_radius + 6
        cv2.circle(frame, (cx, cy), glow_radius, color, 1, self.line_type)
        cv2.circle(frame, (cx, cy), self.cursor_radius, color, 2, self.line_type)

        cv2.line(frame, (cx - self.crosshair, cy),
                 (cx + self.crosshair, cy), color, 1, self.line_type)
        cv2.line(frame, (cx, cy - self.crosshair),
                 (cx, cy + self.crosshair), color, 1, self.line_type)

        inner_radius = max(2, self.cursor_radius // 3)
        cv2.circle(frame, (cx, cy), inner_radius, color, -1, self.line_type)

        return frame

    # -------------------------
    # Stroke shaping helpers
    # -------------------------
    def _split_into_valid_runs(self, points, point_count):
        runs = []
        current = [points[0]]
        for i in range(1, point_count):
            p1, p2 = points[i - 1], points[i]
            if self._valid_segment(p1, p2):
                current.append(p2)
            else:
                runs.append(current)
                current = [p2]
        runs.append(current)
        return runs

    def _point_widths(self, run):
        n = len(run)
        widths = []
        for i in range(n):
            if i == 0:
                if n > 1:
                    dist = self._distance(run[0], run[1])
                    t1, t2 = self._point_time(run[0]), self._point_time(run[1])
                else:
                    dist, t1, t2 = 0.0, None, None
            else:
                dist = self._distance(run[i - 1], run[i])
                t1, t2 = self._point_time(run[i - 1]), self._point_time(run[i])

            velocity = None
            if t1 is not None and t2 is not None:
                dt = max(1e-3, float(t2) - float(t1))
                velocity = dist / dt

            widths.append(self._stroke_width(dist, velocity))
        return widths

    def _build_catmull_rom_path(self, run, widths, samples: int):
        padded = [run[0]] + list(run) + [run[-1]]
        n = len(run)
        smooth_pts = []

        for i in range(n - 1):
            p0 = padded[i]
            p1 = padded[i + 1]
            p2 = padded[i + 2]
            p3 = padded[i + 3]

            c0 = self._offset(p0.x, p0.y)
            c1 = self._offset(p1.x, p1.y)
            c2 = self._offset(p2.x, p2.y)
            c3 = self._offset(p3.x, p3.y)

            w1, w2 = widths[i], widths[i + 1]

            for s in range(samples):
                t = s / samples
                x, y = self._catmull_rom_point(c0, c1, c2, c3, t)
                w = w1 + (w2 - w1) * t
                smooth_pts.append((x, y, w))

        last_c = self._offset(run[-1].x, run[-1].y)
        last_w = widths[-1]
        smooth_pts.append((last_c[0], last_c[1], last_w))

        return smooth_pts

    def _draw_smooth_path(self, smooth_pts, layer):
        """
        Optimized drawing:
        - Draw a single polyline (cv2.polylines) with an averaged thickness
        - Draw a limited number of joint circles for rounded look (sparse)
        """
        if not smooth_pts:
            return

        # Build integer point list for polyline
        pts = np.array([[int(round(x)), int(round(y))] for (x, y, _) in smooth_pts], dtype=np.int32)

        # Average thickness (mean of widths)
        widths = [w for (_, _, w) in smooth_pts]
        avg_w = max(1, int(round(sum(widths) / len(widths))))

        # Draw polyline once
        try:
            cv2.polylines(layer, [pts], False, self.stroke_color, avg_w, self.line_type)
        except Exception:
            # Fallback to segment drawing
            for i in range(1, len(pts)):
                xa, ya = tuple(pts[i - 1])
                xb, yb = tuple(pts[i])
                cv2.line(layer, (xa, ya), (xb, yb), self.stroke_color, avg_w, self.line_type)

        # Sparse joint circles for rounded joints
        max_joints = 20
        n = len(smooth_pts)
        if n <= max_joints:
            indices = range(n)
        else:
            step = max(1, n // max_joints)
            indices = list(range(0, n, step))
            if indices[-1] != n - 1:
                indices.append(n - 1)

        for idx in indices:
            x, y, w = smooth_pts[idx]
            xi, yi = int(round(x)), int(round(y))
            r = max(1, int(round(w)) // 2)
            cv2.circle(layer, (xi, yi), r, self.stroke_color, -1, self.line_type)

    def _render_run(self, run, layer, samples: int):
        n = len(run)
        if n == 1:
            x, y = self._offset(run[0].x, run[0].y)
            cv2.circle(layer, (x, y), max(1, self.max_width // 2),
                       self.stroke_color, -1, self.line_type)
            return

        widths = self._point_widths(run)

        if n == 2:
            x0, y0 = self._offset(run[0].x, run[0].y)
            x1, y1 = self._offset(run[1].x, run[1].y)
            smooth = [(x0, y0, widths[0]), (x1, y1, widths[1])]
            self._draw_smooth_path(smooth, layer)
            return

        smooth_pts = self._build_catmull_rom_path(run, widths, samples)
        self._draw_smooth_path(smooth_pts, layer)

    def render_stroke(self, stroke, layer=None, high_quality: bool = False):
        """
        Render a single stroke onto the given layer.
        high_quality: if True, use samples_per_segment_final for denser smoothing.
        """
        if stroke is None:
            return
        if layer is None:
            layer = self.permanent_layer

        points = getattr(stroke, "points", None)
        if points is None:
            raise AttributeError("Stroke object missing 'points' attribute")

        point_count = getattr(stroke, "point_count", len(points))
        if point_count < 1:
            return

        samples = self.samples_per_segment_final if high_quality else self.samples_per_segment

        for run in self._split_into_valid_runs(points, point_count):
            self._render_run(run, layer, samples)

    # Back-compat shim
    def draw_single_stroke(self, stroke):
        self.render_stroke(stroke, self.permanent_layer, high_quality=True)

    # -------------------------
    # Core drawing / composite
    # -------------------------
    def clear(self):
        self.permanent_layer.fill(0)
        self.live_layer.fill(0)
        self.cursor_layer.fill(0)
        self.overlay.fill(0)
        self._committed_count = 0

    def invalidate_cache(self):
        self.permanent_layer.fill(0)
        self._committed_count = 0

    def _composite(self):
        """
        Fast composite using OpenCV add. Fallback to NumPy masking if needed.
        """
        result = self.permanent_layer.copy()
        try:
            result = cv2.add(result, self.live_layer)
            result = cv2.add(result, self.cursor_layer)
        except Exception:
            live_mask = np.any(self.live_layer != 0, axis=2)
            result[live_mask] = self.live_layer[live_mask]
            cursor_mask = np.any(self.cursor_layer != 0, axis=2)
            result[cursor_mask] = self.cursor_layer[cursor_mask]
        return result

    def draw(self, strokes, live_stroke=None):
        """
        Render completed strokes (committed once), live stroke (cheap), and cursor.
        Permanent strokes are rendered with high_quality=True; live stroke uses low sampling.
        """
        new_count = len(strokes)

        # If strokes list shrank (undo), rebuild permanent layer
        if new_count < self._committed_count:
            self.permanent_layer.fill(0)
            self._committed_count = 0
            new_count = len(strokes)

        # Stamp new strokes onto permanent layer (high quality)
        if new_count > self._committed_count:
            for stroke in strokes[self._committed_count:new_count]:
                try:
                    self.render_stroke(stroke, self.permanent_layer, high_quality=True)
                except Exception as e:
                    print("Stroke Render Error:", e)
            self._committed_count = new_count

        # Live stroke: cheap rendering into live_layer
        self.live_layer.fill(0)
        if live_stroke is not None:
            try:
                self.render_stroke(live_stroke, self.live_layer, high_quality=False)
            except Exception as e:
                print("Live Stroke Render Error:", e)

        # Cursor layer
        self.cursor_layer.fill(0)
        if self.cursor_x is not None and self.cursor_y is not None:
            try:
                self.draw_canvas_cursor()
            except Exception as e:
                print("Canvas Cursor Draw Error:", e)

        # Composite layers
        self.overlay = self._composite()
        return self.overlay
