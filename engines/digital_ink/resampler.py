"""
AirScript AI
Digital Ink Engine

resampler.py

Resamples a stroke so that consecutive points are
approximately equally spaced.

This produces consistent handwriting regardless of
how fast or slowly the user writes.
"""

import math


class SpatialResampler:
    """
    Resamples stroke points using fixed spatial spacing.

    Example

    Before:
        ●●●●●●────────●────────────●

    After:
        ●──●──●──●──●──●──●──●──●
    """

    def __init__(self, spacing=5.0):

        # Desired distance (pixels)
        self.spacing = float(spacing)

    # ----------------------------------------------------

    def resample(self, points):

        if len(points) < 2:
            return points

        new_points = [points[0]]

        accumulated_distance = 0.0

        previous = points[0]

        for current in points[1:]:

            dx = current.x - previous.x
            dy = current.y - previous.y

            distance = math.hypot(dx, dy)

            accumulated_distance += distance

            if accumulated_distance >= self.spacing:

                new_points.append(current)

                accumulated_distance = 0.0

            previous = current

        # Always preserve the last point
        if new_points[-1] is not points[-1]:

            new_points.append(points[-1])

        return new_points

    # ----------------------------------------------------

    def set_spacing(self, spacing):

        """
        Allows changing spacing dynamically.
        """

        self.spacing = float(spacing)