from engines.motion.validator import MotionValidator


def test_large_jump_is_reported_without_rejection():
    validator = MotionValidator(max_distance=10.0)
    assert validator.validate(10, 10)[0]

    accepted, distance, _, info = validator.validate(100, 10)

    assert accepted
    assert distance > 10.0
    assert info["discontinuity"]
