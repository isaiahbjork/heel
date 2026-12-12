from go2hub import brake


def test_tight_mode_shrinks_brake_and_restores():
    brake.set_tight(True)
    try:
        assert brake.CLEAR == 0.03 and brake.STOP_M == 0.15 and brake.FULL_M == 0.5
        assert brake.ramp(0.3, brake.STOP_M) > 0  # 0.3 m ahead still moves in tight mode
    finally:
        brake.set_tight(False)
    assert brake.CLEAR == 0.08 and brake.STOP_M == 0.35 and brake.FULL_M == 1.0
    assert brake.ramp(0.3, brake.STOP_M) == 0  # normal mode stops at 0.35 m
