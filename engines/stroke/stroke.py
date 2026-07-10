from dataclasses import dataclass, field
from typing import List
import time


@dataclass
class StrokePoint:
    """
    Represents a single point in a handwriting stroke.
    """

    x: int
    y: int
    timestamp: float


@dataclass
class Stroke:
    """
    Represents one complete handwriting stroke.
    """

    id: int

    points: List[StrokePoint] = field(default_factory=list)

    start_time: float = field(default_factory=time.time)

    end_time: float = 0.0

    def add_point(self, x: int, y: int):

        self.points.append(
            StrokePoint(
                x=x,
                y=y,
                timestamp=time.time()
            )
        )

    def finish(self):

        self.end_time = time.time()

    @property
    def point_count(self):

        return len(self.points)