"""Gesture detector for AirScript's index-write, two-finger-pause controls."""

from __future__ import annotations

import math
import time
from enum import Enum


class PenState(Enum):
    HOVER = 0
    WRITING = 1


class PenDetector:
    """Write with one raised index finger; pause with index plus middle raised.

    A short state hold and confidence smoothing prevent a momentary landmark
    error from cutting an active stroke or adding unwanted ink.
    """

    def __init__(
        self,
        enter_threshold: float = 0.65,
        exit_threshold: float = 0.45,
        ema_alpha: float = 0.55,
        enter_hold_time: float = 0.05,
        exit_hold_time: float = 0.08,
        hold_time: float | None = None,
    ):
        if hold_time is not None:
            enter_hold_time = exit_hold_time = hold_time
        if exit_threshold >= enter_threshold:
            raise ValueError("exit_threshold must be smaller than enter_threshold")
        self.enter_threshold = float(enter_threshold)
        self.exit_threshold = float(exit_threshold)
        self.ema_alpha = min(1.0, max(0.0, float(ema_alpha)))
        self.enter_hold_time = max(0.0, float(enter_hold_time))
        self.exit_hold_time = max(0.0, float(exit_hold_time))
        self.reset()

    @staticmethod
    def _angle(a, b, c) -> float:
        first = (a.x - b.x, a.y - b.y, a.z - b.z)
        second = (c.x - b.x, c.y - b.y, c.z - b.z)
        magnitude = math.sqrt(sum(value * value for value in first)) * math.sqrt(sum(value * value for value in second))
        if magnitude <= 1e-8:
            return 0.0
        dot = sum(left * right for left, right in zip(first, second))
        return math.degrees(math.acos(max(-1.0, min(1.0, dot / magnitude))))

    def _extension_score(self, landmarks, mcp: int, pip: int, tip: int) -> float:
        angle = self._angle(landmarks[mcp], landmarks[pip], landmarks[tip])
        # MediaPipe returns near 180 degrees for a straight finger.  A zero
        # angle only occurs with synthetic/minimal test landmarks and is not
        # accepted as a raised finger in live use.
        return max(0.0, min(1.0, (angle - 135.0) / 35.0))

    def _gesture_scores(self, hand) -> tuple[float, float]:
        if hand is None or len(hand.landmarks) < 21:
            return 0.0, 0.0
        landmarks = hand.landmarks
        index_score = self._extension_score(landmarks, 5, 6, 8)
        middle_score = self._extension_score(landmarks, 9, 10, 12)
        return index_score, middle_score

    def update(self, hand):
        now = time.perf_counter()
        index_score, middle_score = self._gesture_scores(hand)
        # Two raised fingers is an explicit pause gesture.  Middle must be
        # clearly raised, which lets a slightly bent resting middle finger pass.
        raw_confidence = index_score if middle_score < self.enter_threshold else 0.0
        self.current_confidence = self.ema_alpha * raw_confidence + (1.0 - self.ema_alpha) * self.current_confidence

        target = self.state
        hold = 0.0
        if self.state is PenState.HOVER and self.current_confidence >= self.enter_threshold:
            target, hold = PenState.WRITING, self.enter_hold_time
        elif self.state is PenState.WRITING and (
            self.current_confidence <= self.exit_threshold or middle_score >= self.enter_threshold
        ):
            target, hold = PenState.HOVER, self.exit_hold_time

        if target is self.state:
            self._candidate_state = None
            self._candidate_since = now
        elif self._candidate_state is not target:
            self._candidate_state = target
            self._candidate_since = now
            if hold == 0.0:
                self.state = target
                self.last_transition = now
                self._candidate_state = None
        elif now - self._candidate_since >= hold:
            self.state = target
            self.last_transition = now
            self._candidate_state = None
        return self.state, self.current_confidence

    def get_state(self, hand):
        return self.update(hand)[0]

    def get_confidence(self) -> float:
        return float(self.current_confidence)

    def is_writing(self) -> bool:
        return self.state is PenState.WRITING

    def is_hovering(self) -> bool:
        return self.state is PenState.HOVER

    def reset(self) -> None:
        self.state = PenState.HOVER
        self.current_confidence = 0.0
        self.last_transition = time.perf_counter()
        self._candidate_since = self.last_transition
        self._candidate_state = None

    def get_debug_info(self):
        return {"state": self.state.name, "confidence": round(self.current_confidence, 3)}
