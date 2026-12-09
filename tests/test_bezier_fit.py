import numpy as np

from lane_detection.training.training_tools.bezier_loss import (
    fit_quadratic_bezier_gt,
    fit_quadratic_beziers_from_rows,
)


def quad(ctrl, t):
    t = t[:, None]
    return (1 - t) ** 2 * ctrl[0] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * ctrl[2]


def test_recovers_exact_quadratic():
    # The fit parameterizes by y, so y must be linear in t (P1.y midway) for an
    # exact recovery; x is free to curve.
    ctrl = np.array([[0.40, 0.3], [0.55, 0.625], [0.20, 0.95]])
    pts = quad(ctrl, np.linspace(0, 1, 30))
    fit = fit_quadratic_bezier_gt(pts)
    np.testing.assert_allclose(fit, ctrl, atol=1e-9)


def test_rejects_degenerate_input():
    assert fit_quadratic_bezier_gt(np.array([[0.1, 0.5], [0.2, 0.6]])) is None
    assert fit_quadratic_bezier_gt(np.array([[0.1, 0.5], [0.2, 0.5], [0.3, 0.5]])) is None


def test_rows_with_too_few_points_are_nan():
    y = np.linspace(0.3, 0.95, 48)
    x = np.tile(np.linspace(0.4, 0.2, 48), (4, 1))
    present = np.zeros((4, 48), bool)
    present[0] = True
    present[1, :2] = True
    ctrl = fit_quadratic_beziers_from_rows(x, present, y)
    assert np.isfinite(ctrl[0]).all()
    assert np.isnan(ctrl[1]).all()
