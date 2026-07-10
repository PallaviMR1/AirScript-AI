"""
AirScript AI
Pen Detector

Professional gesture classification and state machine for digital ink.

Upgrades:
✓ Safe attribute fetching (getattr fallbacks for HandTracker compatibility)
✓ EMA Confidence Smoothing (prevents micro-jitter in the score)
✓ Weighted 5-finger scoring (Thumb, Index, Middle, Ring, Pinky)
✓ Internal rich state machine wrapped in a backwards-compatible binary API
"""

import math
import time
from enum import Enum
from typing import Tuple


class PenState(Enum):
    """Public API states expected by pipeline.py"""
    HOVER = 0
    WRITING = 1


class _InternalState(Enum):
    """Internal temporal states for advanced gesture hysteresis"""
    IDLE = 0
    READY = 1
    PREPARING = 2
    WRITING = 3
    PAUSED = 4
    LOST = 5


class PenDetector:
    def __init__(
        self,
        enter_threshold: float = 0.82,
        exit_threshold: float = 0.65,
        prep_duration: float = 0.05,
        pause_cooldown: float = 0.25,
        ema_alpha: float = 0.15,
    ):
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.prep_duration = prep_duration
        self.pause_cooldown = pause_cooldown
        self.ema_alpha = ema_alpha

        self._state = _InternalState.IDLE
        self.current_confidence = 0.0

        # Temporal trackers
        self.state_enter_time = time.perf_counter()
        self.last_update_time = time.perf_counter()

    # --------------------------------------------------
    # 3D Vector Math
    # --------------------------------------------------
    def _calculate_3d_angle(self, p1, p2, p3) -> float:
        """
        Calculates the angle at p2 formed by vectors p2->p1 and p2->p3.
        Uses normalized 3D coordinates (x, y, z) for rotation invariance.
        """
        v1 = (p1.x - p2.x, p1.y - p2.y, p1.z - p2.z)
        v2 = (p3.x - p2.x, p3.y - p2.y, p3.z - p2.z)

        dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2 + v2[2]**2)

        if mag1 * mag2 == 0:
            return 0.0

        val = max(-1.0, min(1.0, dot / (mag1 * mag2)))
        return math.degrees(math.acos(val))

    # --------------------------------------------------
    # Finger Geometry Scoring
    # --------------------------------------------------
    def _score_extension(self, hand, mcp_idx: int, pip_idx: int, tip_idx: int) -> float:
        lm = hand.landmarks
        angle = self._calculate_3d_angle(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
        return max(0.0, min(1.0, (angle - 130.0) / 40.0))

    def _score_curl(self, hand, mcp_idx: int, pip_idx: int, tip_idx: int) -> float:
        lm = hand.landmarks
        angle = self._calculate_3d_angle(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
        return max(0.0, min(1.0, (150.0 - angle) / 60.0))

    # --------------------------------------------------
    # Confidence Engine
    # --------------------------------------------------
    def _calculate_confidence(self, hand) -> float:
        if hand is None or len(hand.landmarks) < 21:
            return 0.0

        # Weighted 5-finger gesture scoring
        idx_ext = self._score_extension(hand, 5, 6, 8)
        mid_curl = self._score_curl(hand, 9, 10, 12)
        rng_curl = self._score_curl(hand, 13, 14, 16)
        pnk_curl = self._score_curl(hand, 17, 18, 20)
        
        # Thumb tuck relies on CMC(1), MCP(2), TIP(4)
        thb_curl = self._score_curl(hand, 1, 2, 4)

        gesture_score = (
            (idx_ext * 0.40) +
            (mid_curl * 0.20) +
            (rng_curl * 0.15) +
            (pnk_curl * 0.15) +
            (thb_curl * 0.10)
        )
        
        # Fast fail: Index must be at least partially extended
        gesture_score *= max(0.0, min(1.0, idx_ext * 2.0))

        # Safe metadata fetching
        tracking_score = getattr(hand, "score", 1.0)
        raw_confidence = gesture_score * tracking_score

        # Kinematic Penalty
        velocity = getattr(hand, "velocity", (0.0, 0.0))
        vel_mag = math.hypot(velocity[0], velocity[1])
        if vel_mag > 4000.0:
            raw_confidence *= 0.7 

        return float(max(0.0, min(1.0, raw_confidence)))

    # --------------------------------------------------
    # Temporal State Machine
    # --------------------------------------------------
    def _transition(self, new_state: _InternalState, now: float):
        if self._state != new_state:
            self._state = new_state
            self.state_enter_time = now

    def update(self, hand) -> Tuple[_InternalState, float]:
        now = time.perf_counter()
        
        if hand is None:
            raw_conf = 0.0
        else:
            raw_conf = self._calculate_confidence(hand)

        # EMA Smoothing for stability
        self.current_confidence = (
            (1.0 - self.ema_alpha) * self.current_confidence + 
            (self.ema_alpha * raw_conf)
        )

        time_in_state = now - self.state_enter_time

        # Scenario 1: Tracking Lost
        if hand is None:
            if self._state == _InternalState.WRITING:
                self._transition(_InternalState.PAUSED, now)
            elif self._state == _InternalState.PAUSED and time_in_state > self.pause_cooldown:
                self._transition(_InternalState.LOST, now)
            elif self._state not in (_InternalState.PAUSED, _InternalState.LOST):
                self._transition(_InternalState.LOST, now)
            
            return self._state, self.current_confidence

        # Scenario 2: High Confidence
        if self.current_confidence >= self.enter_threshold:
            if self._state in (_InternalState.IDLE, _InternalState.READY, _InternalState.LOST):
                self._transition(_InternalState.PREPARING, now)
            elif self._state == _InternalState.PREPARING and time_in_state >= self.prep_duration:
                self._transition(_InternalState.WRITING, now)
            elif self._state == _InternalState.PAUSED:
                # 50ms stable cooldown before resuming from pause
                if time_in_state >= 0.05:
                    self._transition(_InternalState.WRITING, now)

        # Scenario 3: Low Confidence
        elif self.current_confidence < self.exit_threshold:
            if self._state == _InternalState.WRITING:
                self._transition(_InternalState.PAUSED, now)
            elif self._state == _InternalState.PAUSED and time_in_state >= self.pause_cooldown:
                self._transition(_InternalState.READY, now)
            elif self._state in (_InternalState.PREPARING, _InternalState.LOST):
                self._transition(_InternalState.READY, now)
            elif self._state == _InternalState.READY and time_in_state > 2.0:
                self._transition(_InternalState.IDLE, now)

        # Hysteresis Zone: do nothing
        else:
            if self._state in (_InternalState.IDLE, _InternalState.LOST):
                self._transition(_InternalState.READY, now)

        return self._state, self.current_confidence

    # --------------------------------------------------
    # Public Pipeline API
    # --------------------------------------------------
    def get_state(self, hand) -> PenState:
        """
        Translates the internal rich state machine into the 
        binary HOVER/WRITING output that pipeline.py expects.
        """
        internal_state, _ = self.update(hand)
        
        # Only output WRITING if the internal machine is fully locked in
        if internal_state == _InternalState.WRITING:
            return PenState.WRITING
            
        return PenState.HOVER

    def reset(self):
        """Hard reset for pipeline clears."""
        self._state = _InternalState.IDLE
        self.current_confidence = 0.0
        self.state_enter_time = time.perf_counter()