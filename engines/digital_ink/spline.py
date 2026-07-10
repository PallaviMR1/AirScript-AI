"""
AirScript AI
Digital Ink Engine

spline.py

Generates smooth Catmull-Rom spline curves from
resampled handwriting points.
"""

import numpy as np


class CatmullRomSpline:
    """
    Smooth curve generator using Catmull-Rom Splines.

    Advantages
    ----------
    - Passes through all control points
    - Produces natural handwriting
    - Fast enough for real-time rendering
    """

    def __init__(self, samples_per_segment=10):

        self.samples = samples_per_segment

    # ----------------------------------------------------

    def interpolate(self, points):

        """
        Parameters
        ----------
        points : list
            List of Point objects.

        Returns
        -------
        list[(int,int)]
            Smooth curve points.
        """

        if len(points) < 4:

            return [(p.x, p.y) for p in points]

        curve = []

        # Duplicate first and last point for smoother edges
        extended = [points[0]] + points + [points[-1]]

        for i in range(1, len(extended) - 2):

            p0 = extended[i - 1]
            p1 = extended[i]
            p2 = extended[i + 1]
            p3 = extended[i + 2]

            for t in np.linspace(0.0, 1.0, self.samples):

                t2 = t * t
                t3 = t2 * t

                x = 0.5 * (
                    (2 * p1.x)
                    + (-p0.x + p2.x) * t
                    + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2
                    + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3
                )

                y = 0.5 * (
                    (2 * p1.y)
                    + (-p0.y + p2.y) * t
                    + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2
                    + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3
                )

                curve.append(
                    (
                        int(round(x)),
                        int(round(y))
                    )
                )

        return curve

    # ----------------------------------------------------

    def set_samples(self, samples):

        """
        Change interpolation density.
        """

        self.samples = max(2, int(samples))