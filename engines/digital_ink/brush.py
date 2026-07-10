"""
AirScript AI
Digital Ink Engine

brush.py

Determines brush thickness based on writing speed.

Slow movement  -> Thick stroke
Fast movement  -> Thin stroke
"""

import math


class VelocityBrush:
    """
    Dynamic brush width generator.

    The faster the user writes,
    the thinner the stroke becomes.
    """

    def __init__(
        self,
        min_width=2,
        max_width=8,
        max_velocity=40,
    ):

        self.min_width = min_width
        self.max_width = max_width
        self.max_velocity = max_velocity

    # --------------------------------------------------

    def _distance(self, p1, p2):

        return math.hypot(
            p2[0] - p1[0],
            p2[1] - p1[1],
        )

    # --------------------------------------------------

    def compute_widths(self, curve):

        """
        Parameters
        ----------
        curve : list[(x,y)]

        Returns
        -------
        list[int]

        Brush width for every point.
        """

        if len(curve) < 2:

            return [self.max_width]

        widths = []

        previous = curve[0]

        for current in curve:

            velocity = self._distance(
                previous,
                current,
            )

            velocity = min(
                velocity,
                self.max_velocity,
            )

            ratio = velocity / self.max_velocity

            width = (
                self.max_width
                - ratio
                * (
                    self.max_width
                    - self.min_width
                )
            )

            widths.append(
                max(
                    self.min_width,
                    int(round(width)),
                )
            )

            previous = current

        return widths

    # --------------------------------------------------

    def set_width_range(
        self,
        minimum,
        maximum,
    ):

        self.min_width = minimum
        self.max_width = maximum

    # --------------------------------------------------

    def set_max_velocity(
        self,
        velocity,
    ):

        self.max_velocity = velocity