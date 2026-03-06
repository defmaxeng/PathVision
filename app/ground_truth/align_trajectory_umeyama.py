import numpy as np
from typing import Tuple


def umeyama_alignment(
    src_points: np.ndarray,  # (N, 3), e.g. VGGT camera centers
    dst_points: np.ndarray,  # (N, 3), e.g. metric reference (VIO/GNSS)
    with_scale: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Estimate similarity transform dst ~= s * R * src + t using Umeyama.

    Returns:
        s: scalar scale
        R: (3, 3) rotation
        t: (3,) translation
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)

    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 3 or dst.shape[1] != 3:
        raise ValueError("src_points and dst_points must be shaped (N, 3)")
    if src.shape[0] != dst.shape[0] or src.shape[0] < 3:
        raise ValueError("Need same number of points and at least 3 correspondences")

    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0

    R = U @ S @ Vt

    if with_scale:
        var_src = (src_c**2).sum() / n
        s = float(np.trace(np.diag(D) @ S) / var_src)
    else:
        s = 1.0

    t = mu_dst - s * (R @ mu_src)
    return s, R, t


def camera_centers_from_extrinsics_w2c(extri_w2c: np.ndarray) -> np.ndarray:
    """
    Convert world->camera extrinsics to camera centers in world coords.
    Input shape: (S, 3, 4)
    Output shape: (S, 3)
    """
    extri = np.asarray(extri_w2c, dtype=np.float64)
    if extri.ndim != 3 or extri.shape[1:] != (3, 4):
        raise ValueError("extri_w2c must be shaped (S, 3, 4)")

    R_cw = extri[:, :, :3]      # (S, 3, 3)
    t_cw = extri[:, :, 3]       # (S, 3)
    C_w = -np.einsum("sji,sj->si", R_cw, t_cw)  # -R^T t
    return C_w


def align_extrinsics_w2c(
    extri_w2c: np.ndarray,  # (S, 3, 4), source world frame
    s: float,
    R_align: np.ndarray,    # (3, 3), source world -> target world rotation
    t_align: np.ndarray,    # (3,), source world -> target world translation
) -> np.ndarray:
    """
    Align world->camera extrinsics into target metric world frame.

    World mapping: X_target = s * R_align * X_source + t_align
    """
    extri = np.asarray(extri_w2c, dtype=np.float64)
    R_align = np.asarray(R_align, dtype=np.float64)
    t_align = np.asarray(t_align, dtype=np.float64).reshape(3)

    R_cw_src = extri[:, :, :3]   # (S, 3, 3)
    C_src = camera_centers_from_extrinsics_w2c(extri)  # (S, 3)

    # Camera centers into target frame
    C_tgt = (s * (R_align @ C_src.T)).T + t_align  # (S, 3)

    # Rotate camera orientation into target world frame
    # R_wc_tgt = R_align * R_wc_src -> R_cw_tgt = R_cw_src * R_align^T
    R_cw_tgt = np.einsum("sij,kj->sik", R_cw_src, R_align)

    # t = -R * C
    t_cw_tgt = -np.einsum("sij,sj->si", R_cw_tgt, C_tgt)

    out = np.zeros_like(extri)
    out[:, :, :3] = R_cw_tgt
    out[:, :, 3] = t_cw_tgt
    return out


def apply_similarity(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply X' = s * R * X + t to (N, 3)."""
    p = np.asarray(points, dtype=np.float64)
    return (s * (R @ p.T)).T + np.asarray(t, dtype=np.float64).reshape(3)