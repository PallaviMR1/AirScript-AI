"""
AirScript AI
Pen Detector V2

Lightweight gesture detector for real-time air writing.

Features
--------
✓ Index finger writing gesture
✓ Confidence smoothing
✓ Hysteresis
✓ Stable writing detection
✓ Compatible with current pipeline
"""

import math
import time

from enum import Enum


# --------------------------------------------------------
# Public API
# --------------------------------------------------------

class PenState(Enum):

    HOVER = 0

    WRITING = 1


# --------------------------------------------------------
# Pen Detector
# --------------------------------------------------------

class PenDetector:

    def __init__(

        self,

        enter_threshold=0.55,

        exit_threshold=0.40,

        ema_alpha=0.35,

        hold_time=0.04,

    ):

        # Gesture thresholds

        self.enter_threshold = float(enter_threshold)

        self.exit_threshold = float(exit_threshold)

        self.ema_alpha = float(ema_alpha)

        self.hold_time = float(hold_time)

        # Current state

        self.state = PenState.HOVER

        self.current_confidence = 0.0

        self.last_transition = time.perf_counter()

    # --------------------------------------------------
    # Angle helper
    # --------------------------------------------------

    @staticmethod
    def _angle(a, b, c):

        ab = (

            a.x - b.x,

            a.y - b.y,

            a.z - b.z,

        )

        cb = (

            c.x - b.x,

            c.y - b.y,

            c.z - b.z,

        )

        dot = (

            ab[0] * cb[0] +

            ab[1] * cb[1] +

            ab[2] * cb[2]

        )

        mag1 = math.sqrt(

            ab[0]**2 +

            ab[1]**2 +

            ab[2]**2

        )

        mag2 = math.sqrt(

            cb[0]**2 +

            cb[1]**2 +

            cb[2]**2

        )

        if mag1 == 0 or mag2 == 0:

            return 0.0

        value = max(

            -1.0,

            min(

                1.0,

                dot / (mag1 * mag2)

            )

        )

        return math.degrees(

            math.acos(value)

        )
        # --------------------------------------------------
    # Finger scoring
    # --------------------------------------------------

    def _extension_score(self, hand, mcp, pip, tip):
        """
        Returns a score between 0 and 1 indicating how
        extended a finger is.
        """

        lm = hand.landmarks

        angle = self._angle(

            lm[mcp],
            lm[pip],
            lm[tip],

        )

        return max(

            0.0,

            min(

                1.0,

                (angle - 135.0) / 35.0

            )

        )

    # --------------------------------------------------

    def _curl_score(self, hand, mcp, pip, tip):
        """
        Returns a score between 0 and 1 indicating how
        folded a finger is.
        """

        lm = hand.landmarks

        angle = self._angle(

            lm[mcp],
            lm[pip],
            lm[tip],

        )

        return max(

            0.0,

            min(

                1.0,

                (155.0 - angle) / 60.0

            )

        )

    # --------------------------------------------------
    # Confidence
    # --------------------------------------------------

    def _calculate_confidence(self, hand):

        if hand is None:

            return 0.0

        if len(hand.landmarks) < 21:

            return 0.0

        # -------------------------------
        # Finger scores
        # -------------------------------

        index_extension = self._extension_score(

            hand,

            5,

            6,

            8,

        )

        middle_curl = self._curl_score(

            hand,

            9,

            10,

            12,

        )

        ring_curl = self._curl_score(

            hand,

            13,

            14,

            16,

        )

        pinky_curl = self._curl_score(

            hand,

            17,

            18,

            20,

        )

        thumb_curl = self._curl_score(

            hand,

            1,

            2,

            4,

        )

        # -------------------------------
        # Gesture confidence
        # -------------------------------

        gesture = (

            index_extension * 0.45 +

            middle_curl * 0.20 +

            ring_curl * 0.15 +

            pinky_curl * 0.10 +

            thumb_curl * 0.10

        )

        # Require the index finger to be
        # reasonably extended.

        gesture *= max(

            0.0,

            min(

                1.0,

                index_extension * 1.8

            )

        )

        # -------------------------------
        # Tracking quality
        # -------------------------------

        tracking_score = getattr(

            hand,

            "score",

            1.0,

        )

        confidence = (

            gesture *

            tracking_score

        )

        # -------------------------------
        # Velocity penalty
        # -------------------------------

        vx, vy = getattr(

            hand,

            "velocity",

            (0.0, 0.0),

        )

        speed = math.hypot(

            vx,

            vy,

        )

        if speed > 5000.0:

            confidence *= 0.85

        confidence = max(

            0.0,

            min(

                1.0,

                confidence

            )

        )

        # -------------------------------
        # EMA smoothing
        # -------------------------------

        self.current_confidence = (

            (1.0 - self.ema_alpha)

            *

            self.current_confidence

            +

            self.ema_alpha

            *

            confidence

        )

        return self.current_confidence
    
        # --------------------------------------------------
    # State Machine
    # --------------------------------------------------

    def update(self, hand):
        """
        Updates the detector state.

        Returns
        -------
        (PenState, confidence)
        """

        now = time.perf_counter()

        confidence = self._calculate_confidence(hand)

        # ------------------------------------------
        # Enter WRITING
        # ------------------------------------------

        if self.state == PenState.HOVER:

            if confidence >= self.enter_threshold:

                if (now - self.last_transition) >= self.hold_time:

                    self.state = PenState.WRITING

                    self.last_transition = now

            else:

                # keep timer fresh until confidence rises
                self.last_transition = now

        # ------------------------------------------
        # Leave WRITING
        # ------------------------------------------

        else:

            if confidence <= self.exit_threshold:

                if (now - self.last_transition) >= self.hold_time:

                    self.state = PenState.HOVER

                    self.last_transition = now

            else:

                self.last_transition = now

        return self.state, confidence

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def get_state(self, hand):
        """
        Returns:

            PenState.HOVER

        or

            PenState.WRITING
        """

        state, confidence = self.update(hand)

        # Optional debug (comment out after testing)
        #
        # print(
        #     f"Pen: {state.name:<8} "
        #     f"Confidence={confidence:.2f}"
        # )

        return state
        # --------------------------------------------------
    # Utilities
    # --------------------------------------------------

    def get_confidence(self):
        """
        Returns the current smoothed confidence.

        Useful for:
            • HUD
            • Performance monitor
            • Debugging
        """

        return float(self.current_confidence)

    # --------------------------------------------------

    def is_writing(self):
        """
        Convenience helper.
        """

        return self.state == PenState.WRITING

    # --------------------------------------------------

    def is_hovering(self):
        """
        Convenience helper.
        """

        return self.state == PenState.HOVER

    # --------------------------------------------------

    def reset(self):
        """
        Resets detector state.

        Call when:
            • Pipeline resets
            • User clears canvas
            • Camera restarts
        """

        self.state = PenState.HOVER

        self.current_confidence = 0.0

        self.last_transition = time.perf_counter()

    # --------------------------------------------------

    def get_debug_info(self):
        """
        Returns detector telemetry.

        Example
        -------
        {
            "state": "WRITING",
            "confidence": 0.81,
            "enter_threshold": 0.55,
            "exit_threshold": 0.40
        }
        """

        return {

            "state": self.state.name,

            "confidence": round(
                self.current_confidence,
                3,
            ),

            "enter_threshold": self.enter_threshold,

            "exit_threshold": self.exit_threshold,

        }

    # --------------------------------------------------

    def __repr__(self):

        return (

            f"PenDetector("

            f"state={self.state.name}, "

            f"confidence={self.current_confidence:.2f})"

        )