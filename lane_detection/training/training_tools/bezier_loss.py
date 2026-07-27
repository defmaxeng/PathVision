"""Cubic-Bezier ground-truth fitting + loss for the Phase-B cascaded head.

The model regresses 4 control points per lane (normalized [0,1]^2). We supervise
against a cubic Bezier least-squares-fit to the lane's ground-truth (x, y) points,
using both a control-point L1 and a sampled-curve L1 (the latter is robust to the
control-point ambiguity of nearly-collinear fits).
"""
import numpy as np
import torch


def sample_bezier_torch(ctrl, t):
    """Differentiable cubic Bezier sampler.

    ctrl: (..., 4, 2) control points; t: (K,) parameters in [0,1].
    returns: (..., K, 2) sampled points.
    """
    t = t.to(dtype=ctrl.dtype, device=ctrl.device)
    bern = torch.stack([(1 - t) ** 3,
                        3 * (1 - t) ** 2 * t,
                        3 * (1 - t) * t ** 2,
                        t ** 3], dim=0)              # (4, K)
    return torch.einsum("...jc,jk->...kc", ctrl, bern)


def fit_cubic_bezier_gt(pts):
    """Least-squares cubic Bezier through ordered points `pts` (N,2), endpoints
    pinned to the first/last point. Returns (4,2) control points, or None if it
    can't be fit (<4 pts or zero y-extent).

    Parameterization is by the point's y-coordinate (uniform in y), not chord
    length. Lanes are functions x(y) with roughly evenly-spaced rows; near the
    horizon the rows converge so chord-length bunches those points into a narrow
    t-band, leaving the fit ~linear (straight) exactly where the lane bends most.
    Uniform-y gives every row proportional leverage so the cubic can bend through
    the far/top points. Points must be ordered by y (rowcls decode already is)."""
    n = len(pts)
    if n < 4:
        return None
    y = pts[:, 1]
    span = y[-1] - y[0]
    if abs(span) <= 1e-9:
        return None
    t = (y - y[0]) / span
    p0, p3 = pts[0], pts[-1]
    b0 = (1 - t) ** 3
    b1 = 3 * (1 - t) ** 2 * t
    b2 = 3 * (1 - t) * t ** 2
    b3 = t ** 3
    # R = Q - B0*P0 - B3*P3 = B1*P1 + B2*P2  -> solve [B1 B2] @ [P1;P2] = R
    R = pts - np.outer(b0, p0) - np.outer(b3, p3)    # (N,2)
    A = np.stack([b1, b2], axis=1)                   # (N,2)
    sol, *_ = np.linalg.lstsq(A, R, rcond=None)      # (2,2): rows are P1, P2
    return np.stack([p0, sol[0], sol[1], p3], axis=0)  # (4,2)


def fit_quadratic_bezier_gt(pts):
    """Least-squares *quadratic* Bezier through ordered points `pts` (N,2), with
    the two endpoints pinned to the first/last point. Returns (3,2) control points
    [P0, P1, P2], or None if it can't be fit (<3 pts or zero y-extent).

    A quadratic Bezier has a single free control point P1 and cannot contain an
    inflection point, so it always renders a single-curvature "C" (unlike the
    cubic fit, whose extra degree of freedom lets noisy points produce a spurious
    "S"). Parameterized by the point's y-coordinate (uniform-in-y), same rationale
    as `fit_cubic_bezier_gt`. Points must be ordered by y (rowcls decode already is)."""
    n = len(pts)
    if n < 3:
        return None
    y = pts[:, 1]
    span = y[-1] - y[0]
    if abs(span) <= 1e-9:
        return None
    t = (y - y[0]) / span
    p0, p2 = pts[0], pts[-1]
    b0 = (1 - t) ** 2
    b1 = 2 * (1 - t) * t
    b2 = t ** 2
    # R = Q - B0*P0 - B2*P2 = B1*P1  ->  solve B1 (N,1) @ P1 (1,2) = R (N,2)
    R = pts - np.outer(b0, p0) - np.outer(b2, p2)      # (N,2)
    A = b1.reshape(-1, 1)                              # (N,1)
    sol, *_ = np.linalg.lstsq(A, R, rcond=None)        # (1,2): row is P1
    return np.stack([p0, sol[0], p2], axis=0)          # (3,2)


def fit_quadratic_beziers_from_rows(x_norm, present, y_norm, min_present=3):
    """Post-hoc *quadratic* Bezier fit to a row classifier's decoded per-lane
    points. Same contract as `fit_beziers_from_rows` but degree 2: returns
    (lanes, 3, 2) normalized control points; lanes with fewer than `min_present`
    points (or an unfittable fit) get NaN control points for the caller to drop."""
    lanes = x_norm.shape[0]
    ctrl = np.full((lanes, 3, 2), np.nan, dtype=np.float64)
    for lane_idx in range(lanes):
        m = present[lane_idx].astype(bool)
        if int(m.sum()) < min_present:
            continue
        pts = np.stack([x_norm[lane_idx][m], y_norm[m]], axis=-1)   # (n,2), row-ordered
        fit = fit_quadratic_bezier_gt(pts)
        if fit is not None:
            ctrl[lane_idx] = fit
    return ctrl


def fit_beziers_from_rows(x_norm, present, y_norm, min_present=4):
    """Post-hoc cubic-Bezier fit to a row classifier's decoded per-lane points.

    x_norm:  (lanes, rows) predicted lane x in [0,1].
    present: (lanes, rows) bool, which rows the row head marked present.
    y_norm:  (rows,) normalized row y-coordinates in [0,1] (row-ordered top->bottom).
    Returns (lanes, 4, 2) normalized control points; lanes with fewer than
    `min_present` points (or an unfittable fit) get NaN control points, which the
    caller is expected to drop/skip."""
    lanes = x_norm.shape[0]
    ctrl = np.full((lanes, 4, 2), np.nan, dtype=np.float64)
    for lane_idx in range(lanes):
        m = present[lane_idx].astype(bool)
        if int(m.sum()) < min_present:
            continue
        pts = np.stack([x_norm[lane_idx][m], y_norm[m]], axis=-1)   # (n,2), row-ordered
        fit = fit_cubic_bezier_gt(pts)
        if fit is not None:
            ctrl[lane_idx] = fit
    return ctrl


def bezier_loss(pred_ctrl, lanes_norm, mask, y_norm, num_samples=20, min_pts=4):
    """Combined control-point + sampled-curve L1, averaged over lanes that have a
    fittable ground-truth curve.

    pred_ctrl:  (B, L, 4, 2) predicted control points in [0,1]^2.
    lanes_norm: (B, L, rows) GT lane x in [0,1] (invalid rows zeroed).
    mask:       (B, L, rows) 1 where the row has a GT point.
    y_norm:     (rows,) fixed normalized row y-coordinates.
    Returns (loss_tensor_or_None, num_lanes_used).
    """
    device = pred_ctrl.device
    t = torch.linspace(0, 1, num_samples, device=device)
    B, L, _ = lanes_norm.shape
    losses = []
    for b in range(B):
        for l in range(L):
            m = mask[b, l] > 0.5
            if int(m.sum().item()) < min_pts:
                continue
            xs = lanes_norm[b, l][m]                 # (n,)
            ys = y_norm[m]                           # (n,)
            gt_pts = torch.stack([xs, ys], dim=-1)   # (n,2)
            gt_ctrl_np = fit_cubic_bezier_gt(gt_pts.detach().cpu().numpy())
            if gt_ctrl_np is None:
                continue
            gt_ctrl = torch.tensor(gt_ctrl_np, dtype=pred_ctrl.dtype, device=device)
            pc = pred_ctrl[b, l]                     # (4,2)
            l_ctrl = (pc - gt_ctrl).abs().mean()
            l_curve = (sample_bezier_torch(pc, t) - sample_bezier_torch(gt_ctrl, t)).abs().mean()
            losses.append(l_ctrl + l_curve)
    if not losses:
        return None, 0
    return torch.stack(losses).mean(), len(losses)
