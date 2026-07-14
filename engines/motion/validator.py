"""
AirScript AI

Motion Validator V2 (handwriting-friendly, relaxed)

This validator is permissive by design: it filters duplicates and detects
tracking timeouts, but it does not aggressively reject points based on
velocity, distance, or angle. Instead it returns metadata so the stroke
pipeline can decide whether to ignore, start a new run, or clamp values.

API
---
validator = MotionValidator(...)
accepted, distance, velocity, info = validator.validate(x, y)
validator.reset()

Returned `info` is a dict with optional keys:
  - fresh: True when this is the first accepted point after reset
  - timeout: True when tracking timeout occurred (fresh start)
  - duplicate: True when the point is considered a duplicate/jitter (benign ignore)
  - discontinuity: True when the point is far from the last accepted point;
                   caller may want to start a new run
  - clamped_velocity: True when velocity exceeded max_velocity and was clamped
"""

import math
import time
from typing import Tuple, Dict, Optional


class MotionValidator:
    def __init__(
        self,
        min_distance: float = 1.0,
        max_distance: float = 500.0,
        max_velocity: float = 10000.0,
        tracking_timeout: float = 0.30,
    ):
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)
        self.max_velocity = float(max_velocity)
        self.tracking_timeout = float(tracking_timeout)
        self.reset()

    # --------------------------------------------------
    # State management
    # --------------------------------------------------
    def reset(self) -> None:
        self.last_point: Optional[Tuple[float, float]] = None
        self.previous_point: Optional[Tuple[float, float]] = None
        self.last_time: Optional[float] = None
        self.last_direction: Optional[float] = None

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    @staticmethod
    def _distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    @staticmethod
    def _direction(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

    def _update_history(self, point: Tuple[float, float], now: float) -> None:
        """Update previous_point, last_point, last_time, and last_direction."""
        self.previous_point = self.last_point
        self.last_point = point
        self.last_time = now
        try:
            if self.previous_point is not None:
                self.last_direction = self._direction(self.previous_point, self.last_point)
            else:
                self.last_direction = None
        except Exception:
            self.last_direction = None

    # --------------------------------------------------
    # Core validation pipeline (relaxed)
    # --------------------------------------------------
    def validate(self, x: float, y: float) -> Tuple[bool, float, float, Dict]:
        now = time.perf_counter()
        point = (float(x), float(y))
        info: Dict = {}

        # First point: accept and initialize
        if self.last_point is None or self.last_time is None:
            self.previous_point = None
            self.last_point = point
            self.last_time = now
            self.last_direction = None
            info["fresh"] = True
            return True, 0.0, 0.0, info

        # Tracking timeout: treat as fresh start
        dt_since_last = now - self.last_time
        if dt_since_last > self.tracking_timeout:
            self.previous_point = None
            self.last_point = point
            self.last_time = now
            self.last_direction = None
            info["timeout"] = True
            info["fresh"] = True
            return True, 0.0, 0.0, info

        # Compute distance and velocity relative to last accepted point
        dist = self._distance(self.last_point, point)
        dt = max(1.0 / 60.0, now - self.last_time)  # safer fallback
        velocity = dist / dt

        # Duplicate / jitter handling
        if dist < self.min_distance:
            info["duplicate"] = True
            return False, dist, velocity, info

        # Large jump handling: report discontinuity but keep history
        if dist > self.max_distance:
            info["discontinuity"] = True
            self._update_history(point, now)
            return True, dist, velocity, info

        # High velocity: clamp but accept
        if velocity > self.max_velocity:
            velocity = self.max_velocity
            info["clamped_velocity"] = True

        # Normal acceptance
        self._update_history(point, now)
        return True, dist, velocity, info
