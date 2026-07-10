import math
import time


class LowPassFilter:
    def __init__(self):
        self.initialized = False
        self.previous = 0.0

    def filter(self, value, alpha):

        if not self.initialized:

            self.previous = value
            self.initialized = True

            return value

        result = alpha * value + (1 - alpha) * self.previous

        self.previous = result

        return result


class OneEuroFilter:

    def __init__(
        self,
        min_cutoff=1.0,
        beta=0.02,
        d_cutoff=1.0,
    ):

        self.min_cutoff = min_cutoff

        self.beta = beta

        self.d_cutoff = d_cutoff

        self.x_filter = LowPassFilter()

        self.dx_filter = LowPassFilter()

        self.last_time = None

        self.last_value = None

    def alpha(self, cutoff, dt):

        tau = 1.0 / (2 * math.pi * cutoff)

        return 1.0 / (1.0 + tau / dt)

    def filter(self, value):

        current_time = time.time()

        if self.last_time is None:

            self.last_time = current_time

            self.last_value = value

            return value

        dt = current_time - self.last_time

        if dt <= 0:

            return value

        derivative = (value - self.last_value) / dt

        derivative = self.dx_filter.filter(
            derivative,
            self.alpha(self.d_cutoff, dt),
        )

        cutoff = self.min_cutoff + self.beta * abs(derivative)

        filtered = self.x_filter.filter(
            value,
            self.alpha(cutoff, dt),
        )

        self.last_time = current_time

        self.last_value = filtered

        return filtered