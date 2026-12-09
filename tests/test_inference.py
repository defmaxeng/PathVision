"""LaneDetector runs end to end with random weights (no checkpoint needed)."""
import numpy as np
import torch

from lane_detection.inference import LaneDetector


def test_detector_output_contract():
    torch.manual_seed(0)
    det = LaneDetector(checkpoint="does/not/exist.pth", device="cpu")
    assert not det.loaded
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    curves, points = det(frame)
    for c in curves:
        assert len(c) == 3 and all(len(p) == 2 for p in c)
    bottoms = [c[-1][0] for c in curves]
    assert bottoms == sorted(bottoms)
    for lane in points:
        for x, y in lane:
            assert 0 <= x <= det.infer_width and 0 <= y <= det.infer_height


def test_postprocess_sorts_and_scales():
    det = LaneDetector(checkpoint="does/not/exist.pth", device="cpu")
    rows = det.y_norm.shape[0]
    x = np.stack([np.full(rows, v) for v in (0.8, 0.2, 0.5, 0.35)])
    present = np.ones_like(x, bool)
    present[3] = False                     # one lane absent entirely
    curves, points = det.postprocess(x, present)
    assert len(curves) == 3 and len(points) == 3
    assert [round(c[-1][0]) for c in curves] == [round(0.2 * 256), round(0.5 * 256), round(0.8 * 256)]
