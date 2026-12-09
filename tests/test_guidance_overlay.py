"""The chevron trail's ground-plane geometry, checked against a synthetic
pinhole camera whose horizon, height and lane positions are known exactly."""
import numpy as np
import pytest

from lane_detection.visualization import guidance_overlay as go

W, H = 640, 360
Y_H = 150.0          # true horizon row
CAM_H = 1.5          # camera height (m)
F = (W / 2) / np.tan(np.radians(go.HFOV_DEG) / 2)


def project(x_m, d_m):
    return W / 2 + F * x_m / d_m, Y_H + F * CAM_H / d_m


def straight_lane(x_m):
    """Quadratic Bezier (far -> near) for a straight boundary x_m metres right."""
    far = np.array(project(x_m, 60.0))
    near = np.array(project(x_m, 4.0))
    return np.stack([far, (far + near) / 2, near])


def ego_lanes(right_neighbour=True):
    xs = [-go.LANE_WIDTH_M / 2, go.LANE_WIDTH_M / 2]
    if right_neighbour:
        xs.append(1.5 * go.LANE_WIDTH_M)
    return [go.LaneCurve(straight_lane(x)) for x in xs]


def test_recovers_horizon_and_depth_scale():
    gm = go.build_ground_model(ego_lanes(), W, H)
    assert gm is not None
    assert gm.y_h == pytest.approx(Y_H, abs=0.5)
    assert gm.K == pytest.approx(F * CAM_H, rel=0.01)


def test_projection_matches_camera():
    gm = go.build_ground_model(ego_lanes(), W, H)
    for d in (5.0, 12.0, 30.0):
        x, y = gm.project(0.0, d)
        ex, ey = project(0.0, d)
        assert (x, y) == pytest.approx((ex, ey), abs=0.5)
        # one lane to the right = the right lane's centre
        x1, _ = gm.project(1.0, d)
        assert x1 == pytest.approx(project(go.LANE_WIDTH_M, d)[0], abs=0.5)


def test_ego_lane_straddles_centre():
    xs = [-1.5, -0.5, 0.5, 1.5]                      # four boundaries, three lanes
    curves = [go.LaneCurve(straight_lane(x * go.LANE_WIDTH_M)) for x in xs]
    assert go.find_ego_lane(curves, W, H) == (1, 2, 3)
    assert go.find_ego_lane(curves[:3], W, H) == (1, 2, None)


def test_trail_stays_in_lane_without_exit():
    gm = go.build_ground_model(ego_lanes(), W, H)
    polys = go.chevron_polygons(gm, go.TrailState(odometer_m=0.0, merge_amount=0.0))
    assert len(polys) >= 5
    for poly, _ in polys:
        cx = poly[:, 0].mean()
        y = poly[:, 1].mean()
        assert gm.left.x_at(y) < cx < gm.right.x_at(y)


def test_merge_crosses_exactly_one_marker():
    gm = go.build_ground_model(ego_lanes(), W, H)
    polys = go.chevron_polygons(gm, go.TrailState(merge_amount=1.0))
    far_poly, _ = polys[0]          # farthest first
    y = far_poly[:, 1].mean()
    cx = far_poly[:, 0].mean()
    assert gm.right.x_at(y) < cx < gm.right_nb.x_at(y)
    near_poly, _ = polys[-1]
    y = near_poly[:, 1].mean()
    assert gm.left.x_at(y) < near_poly[:, 0].mean() < gm.right.x_at(y)


def test_right_lane_hysteresis():
    h = go.RightLaneHysteresis(frames=5)
    assert not any(h.update(True) for _ in range(4))      # needs 5 in a row
    assert h.update(True)
    assert h.update(False)                                 # one miss doesn't cancel
    assert all(h.update(True) for _ in range(3))
    for _ in range(5):
        h.update(False)
    assert not h.stable


def test_missing_neighbour_extrapolates_one_lane():
    gm = go.build_ground_model(ego_lanes(right_neighbour=False), W, H)
    assert gm.right_nb is None
    x1, _ = gm.project(1.0, 15.0)
    assert x1 == pytest.approx(project(go.LANE_WIDTH_M, 15.0)[0], abs=1.0)


def test_trail_scrolls_toward_camera():
    gm = go.build_ground_model(ego_lanes(), W, H)
    a = go.chevron_polygons(gm, go.TrailState(odometer_m=0.0))
    b = go.chevron_polygons(gm, go.TrailState(odometer_m=0.5))
    # Same chevron, half a metre closer -> lower in the image.
    ya = a[-2][0][:, 1].max()
    yb = b[-2][0][:, 1].max()
    assert yb > ya


def test_chevrons_shrink_with_distance():
    gm = go.build_ground_model(ego_lanes(), W, H)
    polys = go.chevron_polygons(gm, go.TrailState())
    widths = [p[:, 0].max() - p[:, 0].min() for p, _ in polys]   # far -> near
    assert all(w1 <= w2 + 1e-6 for w1, w2 in zip(widths, widths[1:]))


def test_draw_trail_changes_only_the_road():
    gm = go.build_ground_model(ego_lanes(), W, H)
    frame = np.full((H, W, 3), 90, np.uint8)
    out = go.draw_trail(frame, gm, go.TrailState())
    changed = np.abs(out.astype(int) - frame).sum(axis=2) > 10
    assert changed.any()
    assert not changed[: int(Y_H) - 5].any()   # nothing drawn above the horizon


def test_smoother_blends_matching_lanes():
    sm = go.CurveSmoother(alpha=0.5, match_px=25)
    a = [np.array([[100.0, 50], [110, 100], [120, 140]])]
    b = [np.array([[110.0, 50], [120, 100], [130, 140]])]
    sm(a)
    out = sm(b)
    np.testing.assert_allclose(out[0], (a[0] + b[0]) / 2)
