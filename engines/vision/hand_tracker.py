"""
AirScript AI
hand_tracker.py

HandTracker (updated)

Features:
- Uses MediaPipe Hands for single-hand detection.
- Per-landmark OneEuro smoothing (configurable) with deterministic seeding.
- Float-preserving coordinates (normalized and pixel floats) while keeping pixel ints for compatibility.
- Adaptive teleport detection (frame-diagonal based) and robust reseeding.
- Configurable thresholds: min_bbox_px, max_teleport_ratio, min_hand_score, ema_alpha.
- Stabilized fingertip (weighted TIP/DIP using landmark visibility/confidence).
- Telemetry API: get_state() returns last raw/smoothed landmarks, center, velocity, and quality metrics.
- Safe resource handling: idempotent close(), context manager support.
- Minimal, compatible public API: process(frame) and extract_hand_data(frame, results).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import cv2
import mediapipe as mp

# Try to import OneEuroFilter from your point_filter module; fallback to simple EMA if unavailable.
try:
    from engines.digital_ink.point_filter import OneEuroFilter
except Exception:
    OneEuroFilter = None  # we'll implement a simple EMA fallback below


# -------------------------
# Data classes
# -------------------------
@dataclass
class Landmark:
    """
    Landmark representation.

    - id: landmark index (0..20)
    - x, y, z: normalized coordinates (0..1)
    - px_f, py_f: pixel coordinates as floats (preserve sub-pixel)
    - px, py: pixel coordinates as ints (for compatibility)
    - visibility: optional visibility/confidence (0..1)
    """
    id: int
    x: float
    y: float
    z: float
    px_f: float
    py_f: float
    px: int
    py: int
    visibility: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": int(self.id),
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "px_f": float(self.px_f),
            "py_f": float(self.py_f),
            "px": int(self.px),
            "py": int(self.py),
            "visibility": float(self.visibility),
        }


@dataclass
class Hand:
    """
    Hand representation returned by extract_hand_data.
    - landmarks: list[Landmark]
    - handedness: "Left" or "Right" (MediaPipe label)
    - score: handedness score (0..1)
    - bbox: (min_x, min_y, max_x, max_y) pixel ints
    - center: (cx_f, cy_f) pixel floats (palm center)
    - direction: normalized vector (dx, dy) of index finger (float)
    - velocity: palm velocity (vx, vy) in pixels/sec (float)
    """
    landmarks: List[Landmark]
    handedness: str
    score: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    direction: Tuple[float, float]
    velocity: Tuple[float, float]

    @property
    def stabilized_tip(self) -> Tuple[int, int]:
        """
        Stable fingertip coordinate: weighted average of TIP (8) and DIP (7)
        using their visibility as weights, returned as ints for compatibility.
        """
        if len(self.landmarks) > 8:
            l7 = self.landmarks[7]
            l8 = self.landmarks[8]
            w7 = max(0.001, l7.visibility)
            w8 = max(0.001, l8.visibility)
            sx = (l7.px_f * w7 + l8.px_f * w8) / (w7 + w8)
            sy = (l7.py_f * w7 + l8.py_f * w8) / (w7 + w8)
            return int(round(sx)), int(round(sy))
        return 0, 0


# -------------------------
# Fallback EMA filter (if OneEuroFilter not available)
# -------------------------
class _EMAFilter:
    """Simple per-coordinate exponential moving average fallback."""
    def __init__(self, alpha: float = 0.55):
        self.alpha = float(alpha)
        self.initialized = False
        self.prev_x = 0.0
        self.prev_y = 0.0

    def reset(self):
        self.initialized = False
        self.prev_x = 0.0
        self.prev_y = 0.0

    def filter(self, x: float, y: float) -> Tuple[float, float]:
        if not self.initialized:
            self.prev_x = float(x)
            self.prev_y = float(y)
            self.initialized = True
            return float(x), float(y)
        fx = self.alpha * float(x) + (1.0 - self.alpha) * self.prev_x
        fy = self.alpha * float(y) + (1.0 - self.alpha) * self.prev_y
        self.prev_x = fx
        self.prev_y = fy
        return fx, fy


# -------------------------
# HandTracker
# -------------------------
class HandTracker:
    """
    HandTracker wraps MediaPipe Hands and provides stabilized, float-preserving
    landmark outputs with per-landmark smoothing and robust teleport handling.

    Constructor options:
      - use_oneeuro: if True and OneEuroFilter is available, use it per-landmark.
      - oneeuro_params: dict passed to OneEuroFilter constructor.
      - ema_alpha: fallback EMA alpha if OneEuroFilter not available.
      - min_bbox_px: minimum bbox size in pixels to accept a detection.
      - max_teleport_ratio: teleport threshold as fraction of frame diagonal (e.g., 0.25).
      - min_hand_score: minimum handedness score to accept detection.
      - min_landmark_visibility: minimum average landmark visibility to accept detection.
      - debug: if True, saves debug images via cv2.imwrite when extract_hand_data is called.
    """

    def __init__(
        self,
        use_oneeuro: bool = True,
        oneeuro_params: Optional[Dict[str, Any]] = None,
        ema_alpha: float = 0.55,
        min_bbox_px: int = 25,
        max_teleport_ratio: float = 0.25,
        min_hand_score: float = 0.5,
        min_landmark_visibility: float = 0.3,
        debug: bool = False,
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        # MediaPipe Hands instance tuned for single-hand tracking
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        # Smoothing configuration
        self.use_oneeuro = bool(use_oneeuro) and (OneEuroFilter is not None)
        self.oneeuro_params = oneeuro_params or {}
        self.ema_alpha = float(ema_alpha)
        self.debug = bool(debug)

        # Rejection and teleport thresholds
        self.min_bbox_px = int(min_bbox_px)
        self.max_teleport_ratio = float(max_teleport_ratio)
        self.min_hand_score = float(min_hand_score)
        self.min_landmark_visibility = float(min_landmark_visibility)

        # Per-landmark filters (initialized lazily per frame size)
        self._landmark_filters: Optional[List[Any]] = None
        self._frame_size: Optional[Tuple[int, int]] = None

        # Temporal state
        self._prev_center: Optional[Tuple[float, float]] = None
        self._prev_time: Optional[float] = None

        # Last telemetry snapshot
        self._last_raw_landmarks: Optional[List[Tuple[float, float]]] = None
        self._last_smoothed_landmarks: Optional[List[Tuple[float, float]]] = None
        self._last_center: Optional[Tuple[float, float]] = None
        self._last_velocity: Optional[Tuple[float, float]] = None
        self._last_quality: Optional[Dict[str, Any]] = None

        # Resource state
        self._closed = False

    # -------------------------
    # Internal helpers
    # -------------------------
    def _ensure_filters(self, frame_w: int, frame_h: int):
        """
        Initialize per-landmark filters when frame size changes or on first use.
        """
        if self._landmark_filters is None or self._frame_size != (frame_w, frame_h):
            self._frame_size = (frame_w, frame_h)
            self._landmark_filters = []
            for _ in range(21):
                if self.use_oneeuro and OneEuroFilter is not None:
                    # instantiate OneEuroFilter with provided params
                    params = dict(self.oneeuro_params)
                    # ensure thread_safe False by default for performance
                    params.setdefault("thread_safe", False)
                    filt = OneEuroFilter(**params)
                else:
                    filt = _EMAFilter(alpha=self.ema_alpha)
                self._landmark_filters.append(filt)

    def _frame_diagonal(self, w: int, h: int) -> float:
        return math.hypot(w, h)

    def _teleport_threshold_px(self, w: int, h: int) -> float:
        return self._frame_diagonal(w, h) * self.max_teleport_ratio

    def _seed_filters(self, raw_coords: List[Tuple[float, float]]):
        """
        Seed per-landmark filters deterministically with raw coordinates.
        """
        if not self._landmark_filters:
            return
        for i, filt in enumerate(self._landmark_filters):
            x, y = raw_coords[i]
            # OneEuroFilter has initialize method in our point_filter; fallback EMA has reset + filter
            try:
                if hasattr(filt, "initialize"):
                    filt.initialize(x, y)
                else:
                    filt.reset()
                    # call filter once to seed
                    filt.filter(x, y)
            except Exception:
                # best-effort: reset and continue
                try:
                    filt.reset()
                except Exception:
                    pass

    # -------------------------
    # Public API: process frame with MediaPipe
    # -------------------------
    def process(self, frame):
        """
        Run MediaPipe Hands on the BGR frame and return raw results object.
        This method does not modify the frame.
        """
        if self._closed:
            raise RuntimeError("HandTracker is closed")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        return results

    # -------------------------
    # Public API: extract structured hand data
    # -------------------------
    def extract_hand_data(self, frame, results) -> List[Hand]:
        """
        Convert MediaPipe results into a list of Hand objects with stabilized landmarks.

        Returns an empty list if no valid hand is found.
        """
        if self._closed:
            raise RuntimeError("HandTracker is closed")

        output: List[Hand] = []

        if results is None or results.multi_hand_landmarks is None:
            # reset temporal smoothing state on tracking loss
            self._last_raw_landmarks = None
            self._last_smoothed_landmarks = None
            self._last_center = None
            self._last_velocity = None
            self._last_quality = None
            return output

        h, w = frame.shape[:2]
        now = time.perf_counter()
        dt = max(1e-6, (now - self._prev_time) if self._prev_time is not None else 1e-3)
        self._prev_time = now

        # ensure filters are ready for this frame size
        self._ensure_filters(w, h)

        # collect handedness labels and scores if present
        handedness_list = []
        handedness_scores = []
        if results.multi_handedness:
            for item in results.multi_handedness:
                cls = item.classification[0]
                handedness_list.append(cls.label)
                handedness_scores.append(cls.score)

        # iterate detected hands (we configured max_num_hands=1)
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            # compute raw normalized coords and pixel floats
            raw_norm = [(lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)) for lm in hand_landmarks.landmark]
            raw_px_f = [lm.x * w for lm in hand_landmarks.landmark]
            raw_py_f = [lm.y * h for lm in hand_landmarks.landmark]
            raw_px_f = [float(x) for x in raw_px_f]
            raw_py_f = [float(y) for y in raw_py_f]

            # bounding box in pixel ints (use rounded pixel floats)
            px_ints = [int(round(x)) for x in raw_px_f]
            py_ints = [int(round(y)) for y in raw_py_f]
            min_x, max_x = min(px_ints), max(px_ints)
            min_y, max_y = min(py_ints), max(py_ints)

            # reject tiny boxes (likely false positives)
            if (max_x - min_x) < self.min_bbox_px or (max_y - min_y) < self.min_bbox_px:
                continue

            # compute average landmark visibility
            vis_vals = [v for (_, _, _, v) in raw_norm]
            avg_vis = sum(vis_vals) / len(vis_vals) if vis_vals else 1.0

            # handedness score
            score = handedness_scores[idx] if idx < len(handedness_scores) else 1.0
            if score < self.min_hand_score or avg_vis < self.min_landmark_visibility:
                # low confidence detection; skip
                continue

            # palm center (wrist 0, index_mcp 5, pinky_mcp 17) using pixel floats
            cx_f = (raw_px_f[0] + raw_px_f[5] + raw_px_f[17]) / 3.0
            cy_f = (raw_py_f[0] + raw_py_f[5] + raw_py_f[17]) / 3.0

            # palm velocity (pixels/sec) using previous center
            vx, vy = 0.0, 0.0
            if self._last_center is not None:
                prev_cx, prev_cy = self._last_center
                vx = (cx_f - prev_cx) / dt
                vy = (cy_f - prev_cy) / dt
            self._last_center = (cx_f, cy_f)

            # Telemetry raw coords list
            raw_coords = list(zip(raw_px_f, raw_py_f))

            # Teleport detection: if any landmark jumped more than threshold, reseed filters
            teleport_threshold = self._teleport_threshold_px(w, h)
            teleport_detected = False
            if self._last_raw_landmarks:
                # compute max jump across landmarks
                max_jump = 0.0
                for (rx, ry), (prx, pry) in zip(raw_coords, self._last_raw_landmarks):
                    jump = math.hypot(rx - prx, ry - pry)
                    if jump > max_jump:
                        max_jump = jump
                if max_jump > teleport_threshold:
                    teleport_detected = True
            else:
                # no previous data -> seed filters
                teleport_detected = True

            # If teleport detected, reseed filters with raw coords for stability
            if teleport_detected:
                self._seed_filters(raw_coords)

            # Apply per-landmark smoothing
            smoothed_coords: List[Tuple[float, float]] = []
            for i, (rx, ry) in enumerate(raw_coords):
                filt = self._landmark_filters[i]
                try:
                    # OneEuroFilter expects normalized or pixel coords; we use pixel floats
                    if hasattr(filt, "filter"):
                        sx, sy = filt.filter(rx, ry)
                    else:
                        # fallback: treat as EMA-like
                        sx, sy = filt.filter(rx, ry)
                except Exception:
                    # on any filter error, fallback to raw
                    sx, sy = float(rx), float(ry)
                smoothed_coords.append((float(sx), float(sy)))

            # Build Landmark objects (preserve normalized coords and both float/int pixels)
            landmarks: List[Landmark] = []
            for i, lm in enumerate(hand_landmarks.landmark):
                nx, ny, nz, vis = raw_norm[i]
                px_f, py_f = smoothed_coords[i]
                px_i = int(round(px_f))
                py_i = int(round(py_f))
                landmarks.append(
                    Landmark(
                        id=i,
                        x=float(nx),
                        y=float(ny),
                        z=float(nz),
                        px_f=px_f,
                        py_f=py_f,
                        px=px_i,
                        py=py_i,
                        visibility=float(vis),
                    )
                )

            # Index finger direction: vector from PIP (6) to TIP (8) using smoothed coords
            dx = landmarks[8].px_f - landmarks[6].px_f
            dy = landmarks[8].py_f - landmarks[6].py_f
            mag = math.hypot(dx, dy)
            direction = (dx / mag, dy / mag) if mag > 1e-6 else (0.0, 0.0)

            # Compose Hand object
            label = handedness_list[idx] if idx < len(handedness_list) else "Unknown"
            hand_obj = Hand(
                landmarks=landmarks,
                handedness=label,
                score=float(score),
                bbox=(min_x, min_y, max_x, max_y),
                center=(cx_f, cy_f),
                direction=direction,
                velocity=(vx, vy),
            )

            # Save telemetry snapshot
            self._last_raw_landmarks = raw_coords
            self._last_smoothed_landmarks = smoothed_coords
            self._last_velocity = (vx, vy)
            self._last_quality = {
                "avg_visibility": avg_vis,
                "hand_score": float(score),
                "teleport_detected": bool(teleport_detected),
                "bbox": (min_x, min_y, max_x, max_y),
            }

            # Optionally save debug image
            if self.debug:
                try:
                    ts = int(time.time() * 1000)
                    debug_frame = frame.copy()
                    # draw bbox
                    cv2.rectangle(debug_frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
                    # draw smoothed landmarks
                    for lm in landmarks:
                        cv2.circle(debug_frame, (lm.px, lm.py), 2, (0, 0, 255), -1)
                    cv2.putText(debug_frame, f"score:{score:.2f} vis:{avg_vis:.2f}", (min_x, min_y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
                    cv2.imwrite(f"outputs/handtracker_debug_{ts}.png", debug_frame)
                except Exception:
                    pass

            output.append(hand_obj)

        return output

    # -------------------------
    # Telemetry & helpers
    # -------------------------
    def get_state(self) -> Dict[str, Any]:
        """
        Return a telemetry snapshot:
        {
            "last_raw_landmarks": [(x_f,y_f), ...] or None,
            "last_smoothed_landmarks": [(x_f,y_f), ...] or None,
            "last_center": (cx_f, cy_f) or None,
            "last_velocity": (vx, vy) or None,
            "last_quality": {...} or None
        }
        """
        return {
            "last_raw_landmarks": list(self._last_raw_landmarks) if self._last_raw_landmarks else None,
            "last_smoothed_landmarks": list(self._last_smoothed_landmarks) if self._last_smoothed_landmarks else None,
            "last_center": tuple(self._last_center) if self._last_center else None,
            "last_velocity": tuple(self._last_velocity) if self._last_velocity else None,
            "last_quality": dict(self._last_quality) if self._last_quality else None,
            "frame_size": tuple(self._frame_size) if self._frame_size else None,
        }

    def seed(self, normalized_coords: List[Tuple[float, float]], frame_w: int, frame_h: int):
        """
        Deterministically seed the internal filters from normalized coordinates (0..1).
        Useful for tests or when resuming from a known pose.
        """
        if len(normalized_coords) < 21:
            raise ValueError("seed requires 21 normalized landmark tuples")
        raw_coords = [(nx * frame_w, ny * frame_h) for (nx, ny) in normalized_coords[:21]]
        self._ensure_filters(frame_w, frame_h)
        self._seed_filters(raw_coords)
        self._last_raw_landmarks = raw_coords
        self._last_smoothed_landmarks = raw_coords
        self._last_center = ((raw_coords[0][0] + raw_coords[5][0] + raw_coords[17][0]) / 3.0,
                             (raw_coords[0][1] + raw_coords[5][1] + raw_coords[17][1]) / 3.0)
        self._prev_time = time.perf_counter()

    # -------------------------
    # Resource management
    # -------------------------
    def close(self):
        """Close MediaPipe resources. Idempotent."""
        if self._closed:
            return
        try:
            self.hands.close()
        except Exception:
            pass
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("HandTracker is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
