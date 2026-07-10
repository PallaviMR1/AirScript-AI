from enum import Enum


class Event(Enum):

    NONE = 0

    PEN_DOWN = 1

    PEN_MOVE = 2

    PEN_UP = 3