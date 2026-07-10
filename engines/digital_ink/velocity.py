import math


class VelocityEstimator:
    """
    Computes writing velocity between consecutive points.
    """

    def estimate(self, stroke):

        velocities = []

        points = stroke.points

        if len(points) < 2:
            return velocities

        velocities.append(0.0)

        for i in range(1, len(points)):

            previous = points[i - 1]
            current = points[i]

            distance = math.dist(
                (previous.x, previous.y),
                (current.x, current.y),
            )

            dt = current.timestamp - previous.timestamp

            if dt <= 0:
                velocity = 0.0
            else:
                velocity = distance / dt

            velocities.append(velocity)

        return velocities