"""
AirScript AI
Stroke Data Model (models/stroke.py) - Enhanced

Improvements:
- Added elapsed property (live duration)
- Added recompute_metrics() to recalc length, per-point velocities, bbox, and average_velocity
- Safer from_dict deserialization (tolerant to missing keys, sorts points, clamps dt)
- BoundingBox.from_dict tolerant to missing keys
- to_json / from_json convenience methods
- Velocity computation clamps dt to epsilon to avoid division by zero
- Minor helpers: scale_and_translate, trim_to_max_points
- Added max_velocity (peak instantaneous velocity) and pause_count (mid-stroke
  hesitations, i.e. gaps between consecutive points >= pause_threshold seconds)
- Added avg_velocity / bbox as alias properties for average_velocity / bounding_box,
  so callers using either naming convention (e.g. StrokeManager, StrokeRenderer)
  work without modification
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import math
import time
import json


_EPS_DT = 1e-6  # small epsilon to avoid division by zero in velocity calculations
_DEFAULT_PAUSE_THRESHOLD = 0.3  # seconds; gap >= this between points counts as a pause


@dataclass
class StrokePoint:
    """A single point in a stroke."""
    x: float
    y: float
    timestamp: float
    velocity: float = 0.0  # Instantaneous velocity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "timestamp": float(self.timestamp),
            "velocity": float(self.velocity),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StrokePoint':
        # tolerate missing keys
        x = float(data.get("x", 0.0))
        y = float(data.get("y", 0.0))
        timestamp = float(data.get("timestamp", time.perf_counter()))
        velocity = float(data.get("velocity", 0.0))
        return cls(x=x, y=y, timestamp=timestamp, velocity=velocity)


@dataclass
class BoundingBox:
    min_x: float = float('inf')
    min_y: float = float('inf')
    max_x: float = float('-inf')
    max_y: float = float('-inf')

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_x": self.min_x,
            "min_y": self.min_y,
            "max_x": self.max_x,
            "max_y": self.max_y,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BoundingBox':
        # tolerant defaults
        min_x = float(data.get("min_x", float('inf')))
        min_y = float(data.get("min_y", float('inf')))
        max_x = float(data.get("max_x", float('-inf')))
        max_y = float(data.get("max_y", float('-inf')))
        return cls(min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y)

    def is_valid(self) -> bool:
        return self.min_x != float('inf') and self.min_y != float('inf') and \
               self.max_x != float('-inf') and self.max_y != float('-inf')

    def width(self) -> float:
        if not self.is_valid():
            return 0.0
        return self.max_x - self.min_x

    def height(self) -> float:
        if not self.is_valid():
            return 0.0
        return self.max_y - self.min_y


@dataclass
class Stroke:
    """
    Rich stroke object used by the Stroke Engine and Digital Ink Engine.
    """
    id: int
    points: List[StrokePoint] = field(default_factory=list)
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float = 0.0
    length: float = 0.0
    average_velocity: float = 0.0
    max_velocity: float = 0.0
    pause_count: int = 0
    pause_threshold: float = _DEFAULT_PAUSE_THRESHOLD
    bounding_box: BoundingBox = field(default_factory=BoundingBox)
    is_finished: bool = False

    # -----------------------------------------------------
    def add_point(self, x: float, y: float, timestamp: Optional[float] = None):
        """Adds a point, capturing high-precision timing and instantaneous velocity."""
        ts = timestamp if timestamp is not None else time.perf_counter()

        point = StrokePoint(
            x=float(x),
            y=float(y),
            timestamp=float(ts)
        )

        if self.points:
            previous = self.points[-1]
            dist = math.hypot(point.x - previous.x, point.y - previous.y)
            # clamp dt to avoid division by zero
            dt = max(_EPS_DT, point.timestamp - previous.timestamp)
            # update length and velocity
            self.length += dist
            point.velocity = dist / dt if dt > 0 else previous.velocity
            # track peak velocity
            if point.velocity > self.max_velocity:
                self.max_velocity = point.velocity
            # track mid-stroke pauses (gap between points >= threshold)
            if dt >= self.pause_threshold:
                self.pause_count += 1
        else:
            # first point: velocity remains 0.0
            point.velocity = 0.0

        self.points.append(point)
        self._update_bounding_box(point)

    # -----------------------------------------------------
    def _update_bounding_box(self, point: StrokePoint):
        if point.x < self.bounding_box.min_x:
            self.bounding_box.min_x = point.x
        if point.x > self.bounding_box.max_x:
            self.bounding_box.max_x = point.x
        if point.y < self.bounding_box.min_y:
            self.bounding_box.min_y = point.y
        if point.y > self.bounding_box.max_y:
            self.bounding_box.max_y = point.y

    # -----------------------------------------------------
    def finish(self):
        """Seals the stroke and computes final geometric properties."""
        if self.is_finished:
            return

        self.end_time = time.perf_counter()
        self.is_finished = True

        dur = self.duration
        if dur > 0:
            self.average_velocity = self.length / dur
        else:
            self.average_velocity = 0.0

    # -----------------------------------------------------
    # New: recompute metrics from points (useful after from_dict or edits)
    # -----------------------------------------------------
    def recompute_metrics(self):
        """
        Recompute length, per-point velocities, bounding box, max_velocity,
        pause_count, and average_velocity from the current points list.
        Safe to call after deserialization or edits.
        """
        self.length = 0.0
        self.max_velocity = 0.0
        self.pause_count = 0
        self.bounding_box = BoundingBox()
        prev = None
        for p in self.points:
            self._update_bounding_box(p)
            if prev is not None:
                dist = math.hypot(p.x - prev.x, p.y - prev.y)
                dt = max(_EPS_DT, p.timestamp - prev.timestamp)
                self.length += dist
                p.velocity = dist / dt if dt > 0 else prev.velocity
                if p.velocity > self.max_velocity:
                    self.max_velocity = p.velocity
                if dt >= self.pause_threshold:
                    self.pause_count += 1
            else:
                p.velocity = 0.0
            prev = p

        # recompute average_velocity and end_time if finished
        if self.is_finished:
            dur = self.duration
            if dur > 0:
                self.average_velocity = self.length / dur
            else:
                self.average_velocity = 0.0
        else:
            # live average velocity (based on current elapsed)
            dur = self.elapsed
            if dur > 0:
                self.average_velocity = self.length / dur
            else:
                self.average_velocity = 0.0

    # -----------------------------------------------------
    # Convenience Properties
    # -----------------------------------------------------
    @property
    def point_count(self) -> int:
        return len(self.points)

    @property
    def duration(self) -> float:
        """
        Final duration if finished, otherwise duration since start_time.
        """
        if self.is_finished:
            return float(self.end_time - self.start_time) if (self.end_time and self.start_time) else 0.0
        return float(time.perf_counter() - self.start_time)

    @property
    def elapsed(self) -> float:
        """Alias for live elapsed time (always returns time.perf_counter() - start_time)."""
        return float(time.perf_counter() - self.start_time)

    @property
    def is_empty(self) -> bool:
        return len(self.points) == 0

    @property
    def last_point(self) -> Optional[StrokePoint]:
        if self.points:
            return self.points[-1]
        return None

    @property
    def centroid(self) -> Tuple[float, float]:
        """Calculates the geometric center of the stroke for OCR spatial analysis."""
        if self.is_empty:
            return (0.0, 0.0)
        cx = sum(p.x for p in self.points) / self.point_count
        cy = sum(p.y for p in self.points) / self.point_count
        return (cx, cy)

    # -----------------------------------------------------
    # Naming-compatibility aliases
    # -----------------------------------------------------
    @property
    def avg_velocity(self) -> float:
        """Alias for average_velocity, for callers (e.g. StrokeManager) using the short name."""
        return self.average_velocity

    @avg_velocity.setter
    def avg_velocity(self, value: float):
        self.average_velocity = float(value)

    @property
    def bbox(self) -> BoundingBox:
        """Alias for bounding_box, for callers (e.g. StrokeRenderer) using the short name."""
        return self.bounding_box

    @bbox.setter
    def bbox(self, value: BoundingBox):
        self.bounding_box = value

    # -----------------------------------------------------
    # Serialization
    # -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Serializes stroke to a JSON-compatible dictionary."""
        return {
            "id": int(self.id),
            "points": [p.to_dict() for p in self.points],
            "start_time": float(self.start_time),
            "end_time": float(self.end_time),
            "length": float(self.length),
            "average_velocity": float(self.average_velocity),
            "max_velocity": float(self.max_velocity),
            "pause_count": int(self.pause_count),
            "pause_threshold": float(self.pause_threshold),
            "bounding_box": self.bounding_box.to_dict(),
            "is_finished": bool(self.is_finished),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Stroke':
        """
        Reconstructs a Stroke from a dictionary.
        - Tolerant to missing keys
        - Sorts points by timestamp
        - Recomputes metrics for consistency
        """
        stroke_id = int(data.get("id", 0))
        stroke = cls(id=stroke_id)
        # load times if present (note: these are monotonic perf_counter values)
        stroke.start_time = float(data.get("start_time", time.perf_counter()))
        stroke.end_time = float(data.get("end_time", 0.0))
        stroke.length = float(data.get("length", 0.0))
        stroke.average_velocity = float(data.get("average_velocity", 0.0))
        stroke.max_velocity = float(data.get("max_velocity", 0.0))
        stroke.pause_count = int(data.get("pause_count", 0))
        stroke.pause_threshold = float(data.get("pause_threshold", _DEFAULT_PAUSE_THRESHOLD))
        stroke.is_finished = bool(data.get("is_finished", False))

        # bounding box
        if "bounding_box" in data and isinstance(data["bounding_box"], dict):
            stroke.bounding_box = BoundingBox.from_dict(data["bounding_box"])
        else:
            stroke.bounding_box = BoundingBox()

        # points
        pts = data.get("points", [])
        if isinstance(pts, list) and pts:
            # build StrokePoint list, tolerate missing fields
            spoints = []
            for p in pts:
                try:
                    sp = StrokePoint.from_dict(p)
                    spoints.append(sp)
                except Exception:
                    # skip malformed point
                    continue
            # sort by timestamp to ensure monotonic order
            spoints.sort(key=lambda s: s.timestamp)
            stroke.points = spoints
            # recompute metrics to ensure consistency
            stroke.recompute_metrics()
        else:
            stroke.points = []

        # If stroke was marked finished but average_velocity is zero, recompute
        if stroke.is_finished and stroke.average_velocity == 0.0:
            dur = stroke.duration
            if dur > 0:
                stroke.average_velocity = stroke.length / dur

        return stroke

    # -----------------------------------------------------
    # JSON helpers
    # -----------------------------------------------------
    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> 'Stroke':
        """Deserialize from JSON string."""
        data = json.loads(s)
        return cls.from_dict(data)

    # -----------------------------------------------------
    # Utility helpers
    # -----------------------------------------------------
    def scale_and_translate(self, sx: float = 1.0, sy: Optional[float] = None, dx: float = 0.0, dy: float = 0.0):
        """
        Scale and translate stroke coordinates in-place.
        sx, sy: scale factors (if sy is None, sy = sx)
        dx, dy: translation offsets
        """
        if sy is None:
            sy = sx
        for p in self.points:
            p.x = p.x * sx + dx
            p.y = p.y * sy + dy
        # recompute bounding box and metrics
        self.recompute_metrics()

    def trim_to_max_points(self, max_points: int):
        """
        Trim oldest points if the stroke exceeds max_points.
        Useful to enforce memory caps.
        """
        if max_points <= 0:
            return
        if len(self.points) <= max_points:
            return
        # keep the most recent points
        self.points = self.points[-max_points:]
        # recompute metrics after trimming
        self.recompute_metrics()