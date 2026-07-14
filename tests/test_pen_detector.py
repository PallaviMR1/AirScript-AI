from types import SimpleNamespace

from engines.virtual_pen.pen_detector import PenDetector, PenState


def make_hand(index_extended=True, middle_extended=False):
    landmarks = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    landmarks[5], landmarks[6], landmarks[8] = (
        SimpleNamespace(x=0.0, y=1.0, z=0.0),
        SimpleNamespace(x=0.0, y=0.5, z=0.0),
        SimpleNamespace(x=0.0, y=0.0 if index_extended else 1.0, z=0.0),
    )
    landmarks[9], landmarks[10], landmarks[12] = (
        SimpleNamespace(x=1.0, y=1.0, z=0.0),
        SimpleNamespace(x=1.0, y=0.5, z=0.0),
        SimpleNamespace(x=1.0, y=0.0 if middle_extended else 1.0, z=0.0),
    )
    return SimpleNamespace(landmarks=landmarks)


def test_two_raised_fingers_pause_writing():
    detector = PenDetector(ema_alpha=0.5, hold_time=0.0)

    detector.get_state(make_hand())
    assert detector.get_state(make_hand()) is PenState.WRITING

    assert detector.get_state(make_hand(middle_extended=True)) is PenState.HOVER
