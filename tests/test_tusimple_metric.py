import pytest

from lane_detection.eval_tusimple import bench

H = list(range(240, 720, 10))


def lane(x0, slope):
    return [x0 + slope * (h - 240) for h in H]


GT = [lane(500, -0.6), lane(700, 0.6), lane(300, -1.2)]


def test_perfect_prediction():
    acc, fp, fn = bench(GT, GT, H)
    assert (acc, fp, fn) == (1.0, 0.0, 0.0)


def test_small_error_is_tolerated():
    pred = [[x + 10 for x in ln] for ln in GT]
    acc, fp, fn = bench(pred, GT, H)
    assert acc == 1.0 and fn == 0.0


def test_missing_lane_is_a_false_negative():
    acc, fp, fn = bench(GT[:2], GT, H)
    assert fn == pytest.approx(1 / 3)
    assert acc == pytest.approx(2 / 3)


def test_spurious_lane_is_a_false_positive():
    pred = GT + [lane(1100, 1.5)]
    acc, fp, fn = bench(pred, GT, H)
    assert fp == pytest.approx(1 / 4)
    assert acc == 1.0
