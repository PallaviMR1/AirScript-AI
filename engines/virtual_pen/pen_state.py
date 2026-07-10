from enum import Enum


class PenState(Enum):
    """
    Possible states of the virtual pen.
    """

    HOVER = 0
    PEN_DOWN = 1
    WRITING = 2
    PEN_UP = 3