from chendong_n0_phase2_surprise_probe import _first_rise


def test_first_rise_detects_second_epoch_bump():
    assert _first_rise([0.7, 0.75, 0.6]) == 1


def test_first_rise_none_when_strictly_down():
    assert _first_rise([0.8, 0.7, 0.6]) is None


def test_first_rise_single_value():
    assert _first_rise([0.5]) is None
