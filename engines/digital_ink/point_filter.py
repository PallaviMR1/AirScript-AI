"""
AirScript AI
Digital Ink Engine

point_filter.py

Point filtering for smooth real-time handwriting.
"""

from abc import ABC, abstractmethod
import math
import time


# ==========================================================
# Base Filter
# ==========================================================

class PointFilter(ABC):

    @abstractmethod
    def filter(self, x, y):
        pass

    @abstractmethod
    def reset(self):
        pass


# ==========================================================
# Low Pass Filter (helper)
# ==========================================================

class LowPassFilter:

    def __init__(self):
        self.initialized = False
        self.previous = 0.0

    def filter(self, value, alpha):
        if not self.initialized:
            self.previous = value
            self.initialized = True
            return value

        filtered = alpha * value + (1 - alpha) * self.previous
        self.previous = filtered
        return filtered

    def reset(self):
        self.initialized = False
        self.previous = 0.0


# ==========================================================
# One Euro Filter
# ==========================================================

class OneEuroFilter(PointFilter):

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.x_filter = LowPassFilter()
        self.y_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.dy_filter = LowPassFilter()

        self.last_time = None
        self.last_x = None
        self.last_y = None

    def alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x, y):
        current_time = time.perf_counter()

        # First point
        if self.last_time is None:
            self.last_time = current_time
            self.last_x = x
            self.last_y = y
            self.x_filter.reset()
            self.y_filter.reset()
            self.dx_filter.reset()
            self.dy_filter.reset()
            return int(x), int(y)

        dt = current_time - self.last_time
        if dt <= 0:
            dt = 1 / 60

        # Estimate velocity
        dx = (x - self.last_x) / dt
        dy = (y - self.last_y) / dt

        dx_hat = self.dx_filter.filter(dx, self.alpha(self.d_cutoff, dt))
        dy_hat = self.dy_filter.filter(dy, self.alpha(self.d_cutoff, dt))

        # Adaptive cutoff
        cutoff_x = self.min_cutoff + self.beta * abs(dx_hat)
        cutoff_y = self.min_cutoff + self.beta * abs(dy_hat)

        filtered_x = self.x_filter.filter(x, self.alpha(cutoff_x, dt))
        filtered_y = self.y_filter.filter(y, self.alpha(cutoff_y, dt))

        self.last_time = current_time
        self.last_x = x
        self.last_y = y

        return int(filtered_x), int(filtered_y)

    def reset(self):
        self.last_time = None
        self.last_x = None
        self.last_y = None
        self.x_filter.reset()
        self.y_filter.reset()
        self.dx_filter.reset()
        self.dy_filter.reset()


# ==========================================================
# Moving Average Filter
# ==========================================================

class MovingAverageFilter(PointFilter):

    def __init__(self, window_size=5):
        """
        window_size: number of points to average
        """
        self.window_size = window_size
        self.points_x = []
        self.points_y = []

    def filter(self, x, y):
        self.points_x.append(x)
        self.points_y.append(y)

        if len(self.points_x) > self.window_size:
            self.points_x.pop(0)
            self.points_y.pop(0)

        avg_x = sum(self.points_x) / len(self.points_x)
        avg_y = sum(self.points_y) / len(self.points_y)

        return int(avg_x), int(avg_y)

    def reset(self):
        self.points_x.clear()
        self.points_y.clear()


# ==========================================================
# No Filter
# ==========================================================

class NoFilter(PointFilter):

    def filter(self, x, y):
        return int(x), int(y)

    def reset(self):
        pass


# ==========================================================
# Filter Factory
# ==========================================================

def get_filter(name, **kwargs):
    """
    Factory method to return the appropriate filter instance.
    
    Parameters:
        name (str): Name of the filter. Options:
            - "none"
            - "lowpass"
            - "oneeuro"
            - "movingaverage"
        kwargs: Extra parameters for filter constructors.
    
    Returns:
        PointFilter instance
    """
    name = name.lower()

    if name == "none":
        return NoFilter()

    elif name == "lowpass":
        class LowPassPointFilter(PointFilter):
            def __init__(self, alpha=0.5):
                self.alpha = alpha
                self.filter_x = LowPassFilter()
                self.filter_y = LowPassFilter()

            def filter(self, x, y):
                fx = self.filter_x.filter(x, self.alpha)
                fy = self.filter_y.filter(y, self.alpha)
                return int(fx), int(fy)

            def reset(self):
                self.filter_x.reset()
                self.filter_y.reset()

        return LowPassPointFilter(**kwargs)

    elif name == "oneeuro":
        return OneEuroFilter(**kwargs)

    elif name == "movingaverage":
        return MovingAverageFilter(**kwargs)

    else:
        raise ValueError(f"Unknown filter name: {name}")
