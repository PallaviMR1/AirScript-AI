from dataclasses import dataclass
from typing import List


@dataclass
class Landmark:
    """
    Represents a single hand landmark.
    """

    id: int

    x: float
    y: float
    z: float

    px: int
    py: int


@dataclass
class HandData:
    """
    Represents one detected hand.
    """

    landmarks: List[Landmark]

    handedness: str