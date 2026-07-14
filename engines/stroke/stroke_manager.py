"""
AirScript AI
Stroke Manager (final)

Responsibilities:
- Manage a single active stroke lifecycle (IDLE, DRAWING, PAUSED)
- Time-based pause/resume (FPS independent)
- Configurable noise rejection thresholds (min_points, min_length, min_duration)
- Per-point timestamps, stroke metadata (duration, length, bbox, velocities)
- Optional thread-safety via internal lock
- O(1) running statistics
- Lightweight callback hook (on_stroke_finished)
- Clear boolean returns and explicit status semantics

Public API:
- start_stroke() -> bool
- add_point(x, y, timestamp=None) -> bool
- pause() -> bool
- resume() -> bool
- end_stroke() -> Optional[Stroke]
- cancel_stroke() -> None
- tracking_found() -> None
- tracking_lost() -> bool  # returns True when pause exceeded tracking_timeout
- clear() -> None
- has_active_stroke() -> bool
- get_live_stroke() -> Optional[Stroke]
- total_points() -> int
- total_strokes() -> int
- get_stats() -> dict
"""

import time
import math
import threading
from enum import Enum
from typing import Optional, Dict, Any, Callable

from models.stroke import Stroke


class StrokeState(Enum):
    IDLE = 0
    DRAWING = 1
    PAUSED = 2


class StrokeManager:
    def __init__(
        self,
        tracking_timeout: float = 0.30,
        min_points: int = 3,
        min_length: float = 5.0,
        min_duration: float = 0.05,
        max_points_per_stroke: int = 5000,
        on_stroke_finished: Optional[Callable[[Stroke], None]] = None,
        thread_safe: bool = False,
    ):
        # Thresholds
        self.tracking_timeout = float(tracking_timeout)
        self.min_points = int(min_points)
        self.min_length = float(min_length)
        self.min_duration = float(min_duration)
        self.max_points_per_stroke = int(max_points_per_stroke)

        # Callback
        self.on_stroke_finished = on_stroke_finished

        # Active Stroke State
        self.current_stroke: Optional[Stroke] = None
        self.state: StrokeState = StrokeState.IDLE
        self.stroke_id = 0

        # Timing
        self.start_time: float = 0.0
        self.last_seen_time: float = 0.0
        self.pause_start_time: Optional[float] = None
        self.pause_count: int = 0

        # Spatial / Temporal Metadata Tracker
        self._last_point: Optional[tuple] = None
        self.stroke_length: float = 0.0
        self.min_x: float = float("inf")
        self.min_y: float = float("inf")
        self.max_x: float = float("-inf")
        self.max_y: float = float("-inf")
        self.max_velocity: float = 0.0
        self._point_times: list[float] = []

        # Global Statistics (O(1) Running Totals)
        self._total_points: int = 0
        self._total_strokes: int = 0
        self._total_length: float = 0.0

        # Thread safety
        self._lock = threading.RLock() if thread_safe else None

    # -------------------------
    # Internal helpers
    # -------------------------
    def _lock_acquire(self):
        if self._lock:
            self._lock.acquire()

    def _lock_release(self):
        if self._lock:
            self._lock.release()

    def _reset_active_metadata(self):
        self._last_point = None
        self.stroke_length = 0.0
        self.min_x, self.min_y = float("inf"), float("inf")
        self.max_x, self.max_y = float("-inf"), float("-inf")
        self.max_velocity = 0.0
        self._point_times = []
        self.pause_count = 0

    def _reset_state(self):
        self.current_stroke = None
        self.state = StrokeState.IDLE
        self.pause_start_time = None

    # -------------------------
    # Start / Pause / Resume
    # -------------------------
    def start_stroke(self) -> bool:
        """Begin a new stroke. Returns True on success."""
        self._lock_acquire()
        try:
            if self.state != StrokeState.IDLE:
                return False

            self.stroke_id += 1
            self.current_stroke = Stroke(id=self.stroke_id)
            self.state = StrokeState.DRAWING

            now = time.perf_counter()
            self.start_time = now
            self.last_seen_time = now
            self.pause_start_time = None

            self._reset_active_metadata()
            return True
        finally:
            self._lock_release()

    def pause(self) -> bool:
        """Pause the active stroke."""
        self._lock_acquire()
        try:
            if self.state != StrokeState.DRAWING:
                return False
            self.state = StrokeState.PAUSED
            self.pause_start_time = time.perf_counter()
            self.pause_count += 1
            return True
        finally:
            self._lock_release()

    def resume(self) -> bool:
        """Resume a paused stroke."""
        self._lock_acquire()
        try:
            if self.state != StrokeState.PAUSED:
                return False
            self.state = StrokeState.DRAWING
            self.last_seen_time = time.perf_counter()
            self.pause_start_time = None
            return True
        finally:
            self._lock_release()

    # -------------------------
    # Add point
    # -------------------------
    def add_point(self, x: float, y: float, timestamp: Optional[float] = None) -> bool:
        """
        Add a point to the active stroke. Auto-resumes if paused.
        timestamp: optional seconds (perf_counter or epoch) for the point; if None, uses perf_counter()
        """
        self._lock_acquire()
        try:
            if self.state not in (StrokeState.DRAWING, StrokeState.PAUSED):
                return False

            if self.state == StrokeState.PAUSED:
                self.resume()

            if self.current_stroke is None:
                return False

            # Enforce max points cap relying on unified Stroke interface
            try:
                point_count = int(getattr(self.current_stroke, "point_count", len(getattr(self.current_stroke, "points", []))))
            except Exception:
                point_count = 0
            if point_count >= self.max_points_per_stroke:
                return False

            now = time.perf_counter() if timestamp is None else float(timestamp)
            self.last_seen_time = now

            # Add point to stroke model; prefer stroke.add_point(x,y,t) if available
            try:
                if hasattr(self.current_stroke, "add_point"):
                    try:
                        self.current_stroke.add_point(x, y, now)
                    except TypeError:
                        self.current_stroke.add_point(x, y)
                else:
                    pts = getattr(self.current_stroke, "points", None)
                    if isinstance(pts, list):
                        pts.append((x, y))
            except Exception:
                return False

            self._total_points += 1

            # Update bounding box
            if x < self.min_x:
                self.min_x = x
            if x > self.max_x:
                self.max_x = x
            if y < self.min_y:
                self.min_y = y
            if y > self.max_y:
                self.max_y = y

            # Update length and velocity
            if self._last_point is not None:
                lx, ly = self._last_point
                dist = math.hypot(x - lx, y - ly)
                self.stroke_length += dist
                prev_time = self._point_times[-1] if self._point_times else now
                dt = max(1e-3, now - prev_time)
                velocity = dist / dt if dt > 0 else 0.0
                if velocity > self.max_velocity:
                    self.max_velocity = velocity

            self._last_point = (x, y)
            self._point_times.append(now)

            return True
        finally:
            self._lock_release()

    # -------------------------
    # End stroke
    # -------------------------
    def end_stroke(self) -> Optional[Stroke]:
        """
        Finalize current stroke. Applies noise rejection and attaches explicit attributes.
        Fires on_stroke_finished callback if successful.
        """
        self._lock_acquire()
        try:
            if self.state == StrokeState.IDLE or self.current_stroke is None:
                return None

            now = time.perf_counter()
            duration = now - self.start_time if self.start_time else 0.0

            # Determine point_count safely
            try:
                point_count = int(getattr(self.current_stroke, "point_count", len(getattr(self.current_stroke, "points", []))))
            except Exception:
                point_count = 0

            # Noise rejection
            if (point_count < self.min_points or
                self.stroke_length < self.min_length or
                duration < self.min_duration):
                self._reset_state()
                return None

            # Trim the trailing "hook". Since FPS is low, only trim 1 point.
            try:
                pts = getattr(self.current_stroke, "points", [])
                if isinstance(pts, list) and len(pts) > 4:
                    self.current_stroke.points = pts[:-1]
                    if hasattr(self.current_stroke, "recompute_metrics"):
                        self.current_stroke.recompute_metrics()
            except Exception:
                pass

            try:
                if hasattr(self.current_stroke, "finish"):
                    self.current_stroke.finish()
            except Exception:
                pass

            # Attach direct attributes to Stroke
            finished = self.current_stroke
            try:
                finished.duration = duration
                finished.length = self.stroke_length
                finished.avg_velocity = (self.stroke_length / duration) if duration > 0 else 0.0
                finished.max_velocity = self.max_velocity
                finished.pause_count = self.pause_count
                if self.min_x != float("inf") and self.min_y != float("inf"):
                    finished.bbox = (self.min_x, self.min_y, self.max_x, self.max_y)
                else:
                    finished.bbox = None
            except Exception:
                # If stroke model doesn't accept attributes, ignore silently
                pass

            # Update running global stats
            self._total_strokes += 1
            self._total_length += self.stroke_length

            # Reset active state
            self._reset_state()

            # Execute hook
            if self.on_stroke_finished:
                try:
                    self.on_stroke_finished(finished)
                except Exception:
                    pass

            return finished
        finally:
            self._lock_release()

    # -------------------------
    # Cancel stroke
    # -------------------------
    def cancel_stroke(self) -> None:
        """Abort the current stroke without saving it."""
        self._lock_acquire()
        try:
            self._reset_state()
        finally:
            self._lock_release()

    # -------------------------
    # Tracking lifecycle hooks
    # -------------------------
    def tracking_found(self) -> None:
        """Called when hand is detected. Auto-resume from PAUSED."""
        self._lock_acquire()
        try:
            self.last_seen_time = time.perf_counter()
            if self.state == StrokeState.PAUSED:
                self.resume()
        finally:
            self._lock_release()

    def tracking_lost(self) -> bool:
        """
        Moves to PAUSED. Returns True if the pause exceeded tracking_timeout
        (indicating the stroke should be ended).
        """
        self._lock_acquire()
        try:
            if self.state == StrokeState.IDLE:
                return False

            if self.state == StrokeState.DRAWING:
                self.pause()

            now = time.perf_counter()
            if self.pause_start_time is not None and (now - self.pause_start_time) >= self.tracking_timeout:
                return True
            return False
        finally:
            self._lock_release()

    # -------------------------
    # System APIs
    # -------------------------
    def clear(self) -> None:
        """Reset all state and global statistics."""
        self._lock_acquire()
        try:
            self._reset_state()
            self._reset_active_metadata()
            self._total_points = 0
            self._total_strokes = 0
            self._total_length = 0.0
            self.stroke_id = 0
        finally:
            self._lock_release()

    def has_active_stroke(self) -> bool:
        return self.state in (StrokeState.DRAWING, StrokeState.PAUSED)

    def get_live_stroke(self) -> Optional[Stroke]:
        return self.current_stroke

    def total_points(self) -> int:
        return int(self._total_points)

    def total_strokes(self) -> int:
        return int(self._total_strokes)

    def get_stats(self) -> Dict[str, Any]:
        """Return O(1) performance snapshots."""
        avg_points = (self._total_points / self._total_strokes) if self._total_strokes else 0.0
        avg_length = (self._total_length / self._total_strokes) if self._total_strokes else 0.0

        return {
            "state": self.state.name,
            "active": self.has_active_stroke(),
            "total_points": self._total_points,
            "total_strokes": self._total_strokes,
            "avg_points_per_stroke": avg_points,
            "avg_stroke_length": avg_length,
            "pause_count": self.pause_count,
        }
