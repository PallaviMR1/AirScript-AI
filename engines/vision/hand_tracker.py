"""MediaPipe hand-tracking adapter used by the application pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp

try:
    from engines.digital_ink.point_filter import OneEuroFilter
except ImportError:
    OneEuroFilter = None


@dataclass
class Landmark:
    id: int
    x: float
    y: float
    z: float
    px: int
    py: int
    px_f: float
    py_f: float
    visibility: float = 1.0


@dataclass
class Hand:
    landmarks: List[Landmark]
    handedness: str
    score: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    direction: Tuple[float, float]
    velocity: Tuple[float, float]

    @property
    def stabilized_tip(self) -> Tuple[int, int]:
        if len(self.landmarks) <= 8:
            return (0, 0)
        tip = self.landmarks[8]
        return (tip.px, tip.py)


class EMAFilter:
    def __init__(self, alpha: float = 0.55):
        self.alpha = alpha
        self.initialized = False
        self.x = self.y = 0.0

    def reset(self) -> None:
        self.initialized = False

    def filter(self, x: float, y: float) -> Tuple[float, float]:
        if not self.initialized:
            self.initialized = True
            self.x, self.y = x, y
        else:
            self.x = self.alpha * x + (1.0 - self.alpha) * self.x
            self.y = self.alpha * y + (1.0 - self.alpha) * self.y
        return self.x, self.y


class HandTracker:
    """Convert MediaPipe results into stable, pixel-coordinate Hand objects."""

    def __init__(self, max_tracking_width: int = 640):
        if not hasattr(mp, "solutions"):
            version = getattr(mp, "__version__", "unknown")
            raise RuntimeError(
                "This project requires the legacy MediaPipe Hands API. "
                f"Installed version: {version}. Run: pip install --force-reinstall mediapipe==0.10.21"
            )
        self.mp_hands = mp.solutions.hands
        self.detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.50,
        )
        self.filters = [self._new_filter() for _ in range(21)]
        self.previous_center: Optional[Tuple[float, float]] = None
        self.previous_time: Optional[float] = None
        self.last_hand: Optional[Hand] = None
        self.closed = False
        self.max_tracking_width = max(0, int(max_tracking_width))

    @staticmethod
    def _new_filter():
        if OneEuroFilter is not None:
            return OneEuroFilter()
        return EMAFilter()

    def process(self, frame):
        if self.closed:
            return None
        tracking_frame = frame
        height, width = frame.shape[:2]
        if self.max_tracking_width and width > self.max_tracking_width:
            scale = self.max_tracking_width / width
            tracking_frame = cv2.resize(
                frame,
                (self.max_tracking_width, max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(tracking_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.detector.process(rgb)
        rgb.flags.writeable = True
        return results

    def extract_hand_data(self, frame, results) -> List[Hand]:
        if results is None or not results.multi_hand_landmarks:
            self.last_hand = None
            self.previous_center = None
            self.previous_time = None
            return []

        frame_h, frame_w = frame.shape[:2]
        raw = results.multi_hand_landmarks[0].landmark
        if len(raw) < 21:
            self.last_hand = None
            return []

        landmarks: List[Landmark] = []
        for i, lm in enumerate(raw):
            px, py = lm.x * frame_w, lm.y * frame_h
            px, py = self.filters[i].filter(px, py)
            landmarks.append(Landmark(i, lm.x, lm.y, lm.z, int(round(px)), int(round(py)), float(px), float(py)))

        xs, ys = [p.px for p in landmarks], [p.py for p in landmarks]
        center = (
            (landmarks[0].px_f + landmarks[5].px_f + landmarks[17].px_f) / 3.0,
            (landmarks[0].py_f + landmarks[5].py_f + landmarks[17].py_f) / 3.0,
        )
        now = time.perf_counter()
        velocity = (0.0, 0.0)
        if self.previous_center is not None and self.previous_time is not None:
            dt = max(0.001, now - self.previous_time)
            velocity = ((center[0] - self.previous_center[0]) / dt, (center[1] - self.previous_center[1]) / dt)
        self.previous_center, self.previous_time = center, now

        label, score = "Unknown", 1.0
        if results.multi_handedness:
            classification = results.multi_handedness[0].classification[0]
            label, score = classification.label, float(classification.score)
        hand = Hand(landmarks, label, score, (min(xs), min(ys), max(xs), max(ys)), center, (0.0, 0.0), velocity)
        self.last_hand = hand
        return [hand]

    def get_state(self):
        if self.last_hand is None:
            return {"tracking": False, "center": None, "velocity": (0.0, 0.0), "bbox": None, "score": 0.0, "landmarks": None}
        return {"tracking": True, "center": self.last_hand.center, "velocity": self.last_hand.velocity, "bbox": self.last_hand.bbox, "score": self.last_hand.score, "landmarks": self.last_hand.landmarks}

    def reset(self) -> None:
        self.previous_center = self.previous_time = self.last_hand = None
        for point_filter in self.filters:
            point_filter.reset()

    def close(self) -> None:
        if not self.closed:
            self.detector.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
