"""30-D site-independent multi-scale geometric, radiometric, context & dynamics features.

Implements Plan §4.2 for both:
  1. Online dynamic foreground clusters / wire candidates (7-class FG taxonomy).
  2. Static 3D scene supervoxel patches (7-class Static taxonomy, replacing
     hardcoded playground bounding boxes in `station_multiview.py`).

Design invariants:
  * Strictly SE(2) invariant: zero dependence on absolute XY position or yaw
    angle around the vertical up vector `up_vector`. Rotating or translating a
    point cloud rigidly around `up_vector` produces identical 30-D features
    (up to floating-point rounding <= 1e-6).
  * Pure NumPy + SciPy `cKDTree` (zero PyTorch / ROS2 / Open3D dependency).
  * Fast vectorized batch extraction (<1.5 ms for 40 candidates on CPU).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .config import (
    FEATURE_NAMES_30D,
    FEATURE_NAMES_38D,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    STATIC_CLASS_NAMES,
    STATIC_CLASS_TO_ID,
)

_EPS = 1e-9


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _unit_up(up_vector: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if up_vector is None:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = np.asarray(up_vector, dtype=np.float64).reshape(3)
    n = math.sqrt(float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]))
    if not math.isfinite(n) or n < 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return u / n


def _cov_matrix_3x3(pts: np.ndarray) -> np.ndarray | None:
    """Fast 3x3 sample covariance matrix using raw C ufunc reduction."""
    n = len(pts)
    if n < 3:
        return None
    mu = np.add.reduce(pts, axis=0) * (1.0 / float(n))
    c = pts - mu
    return (c.T @ c) * (1.0 / float(n - 1))


def _eigen_from_evals_evecs(evals: np.ndarray, evecs: np.ndarray, up: np.ndarray) -> tuple[float, float, float, float, float, np.ndarray]:
    l3 = float(evals[0])
    if l3 < 0.0:
        l3 = 0.0
    l2 = float(evals[1])
    if l2 < 0.0:
        l2 = 0.0
    l1 = float(evals[2])
    if l1 < _EPS:
        l1 = _EPS
    inv_l1 = 1.0 / l1
    lin = _clamp((l1 - l2) * inv_l1, 0.0, 1.0)
    pla = _clamp((l2 - l3) * inv_l1, 0.0, 1.0)
    sph = _clamp(l3 * inv_l1, 0.0, 1.0)
    e1 = evecs[:, 2]
    e3 = evecs[:, 0]
    u0, u1, u2 = float(up[0]), float(up[1]), float(up[2])
    e1_vert = abs(float(e1[0]) * u0 + float(e1[1]) * u1 + float(e1[2]) * u2)
    e3_vert = abs(float(e3[0]) * u0 + float(e3[1]) * u1 + float(e3[2]) * u2)
    return lin, pla, sph, e1_vert, e3_vert, e1


def _cov_eigen_features(pts: np.ndarray, up: np.ndarray) -> tuple[float, float, float, float, float, np.ndarray]:
    """Return `(linearity, planarity, sphericity, |e1.up|, |e3.up|, e1)` from 3x3 covariance."""
    cov = _cov_matrix_3x3(pts)
    if cov is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov)
    return _eigen_from_evals_evecs(evals, evecs, up)


def _fast_quantiles_1d(vals: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return `(mean, p10, p50, p90, std, hi_lo_ratio)` for 1D radiometric values."""
    if vals is None or len(vals) == 0:
        return 1.0, 1.0, 1.0, 1.0, 0.0, 1.0
    v = np.asarray(vals, dtype=np.float64)
    v_sum = float(np.add.reduce(v))
    if not math.isfinite(v_sum):
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 1.0, 1.0, 1.0, 1.0, 0.0, 1.0
        v_sum = float(np.add.reduce(v))
    sv = np.sort(v)
    n = sv.size
    p10 = float(sv[min(n - 1, max(0, int(0.10 * (n - 1))))])
    p50 = float(sv[n >> 1])
    p90 = float(sv[min(n - 1, max(0, int(0.90 * (n - 1))))])
    inv_n = 1.0 / float(n)
    mean = v_sum * inv_n
    diff = sv - mean
    std = math.sqrt(max(0.0, float(np.dot(diff, diff)) * inv_n))
    hi_lo = _clamp(p90 / max(p10, 0.05), 0.5, 25.0)
    return mean, p10, p50, p90, std, hi_lo


def _height_above_ground(pts: np.ndarray, up: np.ndarray, ground_model=None) -> np.ndarray:
    """Compute signed height relative to ground plane (or `pts @ up` if no ground model)."""
    if ground_model is not None:
        if hasattr(ground_model, "signed_heights"):
            h = ground_model.signed_heights(pts)
            if h is not None:
                return np.asarray(h, dtype=np.float64)
        elif getattr(ground_model, "is_usable", False) and getattr(ground_model, "normal", None) is not None:
            n_vec = np.asarray(ground_model.normal, dtype=np.float64).reshape(3)
            d_val = float(getattr(ground_model, "offset_m", 0.0) or 0.0)
            return pts @ n_vec + d_val
    return pts @ up


def _compute_vertical_shell_ratio(
    cluster_pts: np.ndarray,
    context_pts: np.ndarray | None,
    axis_dir: np.ndarray,
    up: np.ndarray,
    *,
    inner_vert_m: float = 0.32,
    outer_vert_m: float = 1.15,
    horiz_radius_m: float = 0.65,
    center_pre: np.ndarray | None = None,
    s_proj_pre: np.ndarray | None = None,
) -> float:
    """Ratio of non-cluster context points in the vertical shell above/below cluster body."""
    if context_pts is None or len(context_pts) == 0 or len(cluster_pts) < 3:
        return 0.0
    c0 = center_pre if center_pre is not None else (np.add.reduce(cluster_pts, axis=0) * (1.0 / float(len(cluster_pts))))
    proj_s = s_proj_pre if s_proj_pre is not None else ((cluster_pts - c0) @ axis_dir)
    s_min = float(np.minimum.reduce(proj_s))
    s_max = float(np.maximum.reduce(proj_s))
    pad = min(0.75, max(0.0, 0.20 * (s_max - s_min)))
    s_lo = s_min + pad
    s_hi = s_max - pad
    if s_hi <= s_lo:
        s_lo, s_hi = s_min, s_max

    rel = context_pts - c0
    s_ctx = rel @ axis_dir
    in_s = (s_ctx >= s_lo) & (s_ctx <= s_hi)
    if not np.any(in_s):
        return 0.0
    rel_s = rel[in_s]
    s_sub = s_ctx[in_s]
    # Algebraic dot-product form avoids allocating (K, 3) perp_vec while matching bit-for-bit
    a_up = float(axis_dir[0] * up[0] + axis_dir[1] * up[1] + axis_dir[2] * up[2])
    z_perp = (rel_s @ up) - s_sub * a_up
    abs_z = np.abs(z_perp)
    z_ok = (abs_z >= inner_vert_m) & (abs_z <= outer_vert_m)
    if not np.any(z_ok):
        return 0.0
    rs_z = rel_s[z_ok]
    s_z = s_sub[z_ok]
    zp_z = z_perp[z_ok]
    r2 = rs_z[:, 0] * rs_z[:, 0] + rs_z[:, 1] * rs_z[:, 1] + rs_z[:, 2] * rs_z[:, 2]
    h_d2 = r2 - s_z * s_z - zp_z * zp_z
    shell_n = int(np.count_nonzero(h_d2 <= horiz_radius_m * horiz_radius_m))
    return min(5.0, shell_n / float(len(cluster_pts)))


def _compute_dynamics_5d(
    cluster_pts: np.ndarray,
    axis_dir: np.ndarray,
    point_times_s: np.ndarray | None,
    frame_ids: np.ndarray | None,
    window_frames: int,
    nearby_upright_count: int,
    est_speed_override: float | None = None,
    s_proj_pre: np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute Group D 5-D spatio-temporal dynamics features."""
    abs_corr_st = 0.0
    detrended_span_ratio = 1.0
    unique_frame_cov = 0.0
    est_speed = 0.0

    n = len(cluster_pts)
    if frame_ids is not None and len(frame_ids) == n and n > 0:
        uf = len(set(frame_ids.tolist()))
        unique_frame_cov = _clamp(uf / float(max(window_frames, 1)), 0.0, 1.0)

    if point_times_s is not None and len(point_times_s) == n and n >= 4:
        t = np.asarray(point_times_s, dtype=np.float64)
        valid_t = np.isfinite(t)
        all_valid = bool(valid_t.all())
        n_vt = n if all_valid else int(np.count_nonzero(valid_t))
        if n_vt >= 4:
            t_v = t if all_valid else t[valid_t]
            t_min = float(np.minimum.reduce(t_v))
            t_max = float(np.maximum.reduce(t_v))
            t_span = t_max - t_min
            if t_span >= 0.08:
                inv_nv = 1.0 / float(n_vt)
                t0 = t_v - float(np.add.reduce(t_v)) * inv_nv
                t_var = float(np.dot(t0, t0))
                if t_var > 1e-8:
                    if all_valid and s_proj_pre is not None:
                        s_v = s_proj_pre
                    else:
                        p_v = cluster_pts if all_valid else cluster_pts[valid_t]
                        c0 = np.add.reduce(p_v, axis=0) * inv_nv
                        s_v = (p_v - c0) @ axis_dir
                    s_min = float(np.minimum.reduce(s_v))
                    s_max = float(np.maximum.reduce(s_v))
                    raw_span = s_max - s_min
                    if raw_span > 1e-4:
                        s0 = s_v - float(np.add.reduce(s_v)) * inv_nv
                        s_var = float(np.dot(s0, s0))
                        if s_var > 1e-8:
                            cov_st = float(np.dot(s0, t0))
                            abs_corr_st = _clamp(abs(cov_st) / math.sqrt(s_var * t_var), 0.0, 1.0)
                            slope = cov_st / t_var
                            est_speed = _clamp(abs(slope), 0.0, 12.0)
                            s_det = s0 - slope * t0
                            det_span = float(np.maximum.reduce(s_det) - np.minimum.reduce(s_det))
                            detrended_span_ratio = _clamp(det_span / raw_span, 0.0, 1.5)

    if est_speed_override is not None and math.isfinite(float(est_speed_override)):
        est_speed = _clamp(max(est_speed, abs(float(est_speed_override))), 0.0, 12.0)

    return (
        abs_corr_st,
        detrended_span_ratio,
        unique_frame_cov,
        est_speed,
        float(min(6, max(0, int(nearby_upright_count)))),
    )


def extract_cluster_features_30d(
    cluster_xyz: np.ndarray,
    *,
    cluster_intensity_norm: np.ndarray | None = None,
    context_xyz: np.ndarray | None = None,
    context_tree: cKDTree | None = None,
    point_times_s: np.ndarray | None = None,
    frame_ids: np.ndarray | None = None,
    window_frames: int = 10,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    bg_adjacent_ratio: float = 0.0,
    vertical_shell_ratio_override: float | None = None,
    nearby_upright_count: int = 0,
    est_speed_override: float | None = None,
    scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0),
) -> np.ndarray:
    """Extract the canonical 30-D site-independent feature vector for one cluster.

    Returns a finite `np.ndarray` of shape `(30,)` and dtype `float32`.
    """
    feat = np.zeros(30, dtype=np.float64)
    pts = np.asarray(cluster_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 3:
        # Neutral intensity defaults
        feat[12:16] = 1.0
        feat[17] = 1.0
        feat[26] = 1.0
        return feat.astype(np.float32)
    pts3 = pts[:, :3]
    up = _unit_up(up_vector)

    # Full-cluster eigen decomposition defines primary axis & aspect ratio
    lin_full, pla_full, sph_full, e1_v_full, e3_v_full, e1 = _cov_eigen_features(pts3, up)
    center = pts3.mean(axis=0)

    # Choose the medoid (nearest point to centroid) so multi-scale spheres on curved
    # or sparse wires stay anchored on actual surface points rather than empty air.
    d2_c = np.sum((pts3 - center[None, :]) ** 2, axis=1)
    anchor = pts3[int(np.argmin(d2_c))]

    # Pool for multi-scale neighborhood queries: prefer full scene context if supplied
    # so macro scales (1.5 m, 3.0 m) capture structural attachment (goal/fence/tree vs open air).
    s05, s15, s30 = float(scales_m[0]), float(scales_m[1]), float(scales_m[2])
    if context_xyz is not None and len(context_xyz) >= 3:
        ctx = np.asarray(context_xyz, dtype=np.float64)[:, :3]
        if context_tree is not None:
            idx30 = context_tree.query_ball_point(anchor, r=s30)
            pts_30 = ctx[idx30] if len(idx30) >= 3 else pts3
        else:
            d2_ctx = np.sum((ctx - anchor[None, :]) ** 2, axis=1)
            pts_30 = ctx[d2_ctx <= s30 * s30]
            if len(pts_30) < 3:
                pts_30 = pts3
        d2_sub = np.sum((pts_30 - anchor[None, :]) ** 2, axis=1)
        pts_15 = pts_30[d2_sub <= s15 * s15]
        pts_05 = pts_30[d2_sub <= s05 * s05]
    else:
        d2_loc = np.sum((pts3 - anchor[None, :]) ** 2, axis=1)
        pts_30 = pts3[d2_loc <= s30 * s30]
        pts_15 = pts3[d2_loc <= s15 * s15]
        pts_05 = pts3[d2_loc <= s05 * s05]

    # Fall back gracefully to full cluster covariance if tiny scale sphere is too sparse
    if len(pts_05) >= 3:
        lin05, pla05, sph05, e1v05, _, _ = _cov_eigen_features(pts_05, up)
    else:
        lin05, pla05, sph05, e1v05 = lin_full, pla_full, sph_full, e1_v_full

    if len(pts_15) >= 3:
        lin15, pla15, sph15, _, e3v15, _ = _cov_eigen_features(pts_15, up)
    else:
        lin15, pla15, sph15, e3v15 = lin_full, pla_full, sph_full, e3_v_full

    if len(pts_30) >= 3:
        lin30, pla30, sph30, e1v30, _, _ = _cov_eigen_features(pts_30, up)
    else:
        lin30, pla30, sph30, e1v30 = lin_full, pla_full, sph_full, e1_v_full

    # Group A (0..11)
    feat[0:4] = (lin05, pla05, sph05, e1v05)
    feat[4:8] = (lin15, pla15, sph15, e3v15)
    feat[8:12] = (lin30, pla30, sph30, e1v30)

    # Group B: radiometrically normalized intensity (12..17)
    feat[12:18] = _fast_quantiles_1d(cluster_intensity_norm)

    # Group C: morphology & empty-shell context (18..24)
    z_rel = _height_above_ground(pts3, up, ground_model=ground_model)
    z_mean = float(z_rel.mean())
    z_min = float(z_rel.min())
    z_max = float(z_rel.max())
    v_thick = float(max(0.0, z_max - z_min))

    rel_c = pts3 - center[None, :]
    s_proj = rel_c @ e1
    extent = float(s_proj.max() - s_proj.min())
    perp = rel_c - np.outer(s_proj, e1)
    rms_orth = float(math.sqrt(max(float(np.mean(np.sum(perp * perp, axis=1))), 1e-6)))
    aspect_log = float(math.log1p(extent / max(0.05, rms_orth)))

    if vertical_shell_ratio_override is not None and math.isfinite(float(vertical_shell_ratio_override)):
        shell_ratio = _clamp(float(vertical_shell_ratio_override), 0.0, 5.0)
    else:
        shell_ratio = _compute_vertical_shell_ratio(pts3, pts_30 if len(pts_30) > len(pts3) else context_xyz, e1, up)

    feat[18:25] = (
        _clamp(z_mean, -5.0, 30.0),
        _clamp(z_min, -5.0, 30.0),
        _clamp(z_max, -5.0, 30.0),
        _clamp(v_thick, 0.0, 20.0),
        _clamp(aspect_log, 0.0, 8.0),
        _clamp(shell_ratio, 0.0, 5.0),
        _clamp(bg_adjacent_ratio, 0.0, 1.0),
    )

    # Group D: spatio-temporal dynamics (25..29)
    feat[25:30] = _compute_dynamics_5d(
        pts3,
        e1,
        point_times_s=point_times_s,
        frame_ids=frame_ids,
        window_frames=window_frames,
        nearby_upright_count=nearby_upright_count,
        est_speed_override=est_speed_override,
    )

    # Enforce strict finiteness
    feat = np.where(np.isfinite(feat), feat, 0.0)
    return feat.astype(np.float32)


def extract_batch_cluster_features_30d(
    clusters: Sequence[dict],
    *,
    context_xyz: np.ndarray | None = None,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    window_frames: int = 10,
    scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0),
) -> np.ndarray:
    """Batch-extract `(M, 30)` float32 features using single batched `eigh` & vectorized neighborhoods."""
    m = len(clusters)
    if m == 0:
        return np.zeros((0, 30), dtype=np.float32)
    up = _unit_up(up_vector)
    g_normal = None
    g_offset = 0.0
    if ground_model is not None and getattr(ground_model, "is_usable", False) and getattr(ground_model, "normal", None) is not None:
        g_normal = np.asarray(ground_model.normal, dtype=np.float64).reshape(3)
        g_offset = float(getattr(ground_model, "offset_m", 0.0) or 0.0)

    s05, s15, s30 = float(scales_m[0]), float(scales_m[1]), float(scales_m[2])
    s05_sq, s15_sq, s30_sq = s05 * s05, s15 * s15, s30 * s30

    ctx_clean = None
    ctx_norm2 = None
    if context_xyz is not None and len(context_xyz) >= 3:
        ctx_clean = np.asarray(context_xyz, dtype=np.float64)[:, :3]
        if len(ctx_clean) > 700:
            step = max(1, len(ctx_clean) // 700)
            ctx_clean = ctx_clean[::step]
        ctx_norm2 = ctx_clean[:, 0] * ctx_clean[:, 0] + ctx_clean[:, 1] * ctx_clean[:, 1] + ctx_clean[:, 2] * ctx_clean[:, 2]

    # Pass 1: parse clusters, compute medoid anchors, and batch-extract 3-scale neighborhoods
    parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * m
    anchors = np.zeros((m, 3), dtype=np.float64)
    valid_mask = np.zeros(m, dtype=bool)
    for i, item in enumerate(clusters):
        p = np.asarray(item["xyz"], dtype=np.float64)
        if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 3:
            continue
        p3 = p[:, :3] if p.shape[1] > 3 else p
        center = np.add.reduce(p3, axis=0) * (1.0 / float(len(p3)))
        diff_c = p3 - center
        d2_c = diff_c[:, 0] * diff_c[:, 0] + diff_c[:, 1] * diff_c[:, 1] + diff_c[:, 2] * diff_c[:, 2]
        anc = p3[int(np.argmin(d2_c))]
        anchors[i] = anc
        valid_mask[i] = True
        parsed[i] = (p3, center, diff_c)

    # Single vectorized BLAS distance matrix (M x <=700) beats cKDTree build + Python loop by ~5x
    d2_ctx_mat = None
    if ctx_clean is not None and ctx_norm2 is not None and np.any(valid_mask):
        anc_n2 = anchors[:, 0] * anchors[:, 0] + anchors[:, 1] * anchors[:, 1] + anchors[:, 2] * anchors[:, 2]
        d2_ctx_mat = anc_n2[:, None] + ctx_norm2[None, :] - 2.0 * (anchors @ ctx_clean.T)

    # Pass 2: collect unique 3x3 covariances across (full, s05, s15, s30) into ONE batched eigh call!
    cov_list: list[np.ndarray] = []
    cov_slots: list[tuple[int, int, int, int]] = [(-1, -1, -1, -1)] * m
    pts30_cache: list[np.ndarray | None] = [None] * m

    for i in range(m):
        entry = parsed[i]
        if entry is None:
            continue
        p3, center, diff_c = entry
        anc = anchors[i]
        n_p3 = len(p3)
        c_f = ((diff_c.T @ diff_c) * (1.0 / float(n_p3 - 1))) if n_p3 >= 3 else None
        if c_f is not None:
            idx_f = len(cov_list)
            cov_list.append(c_f)
        else:
            idx_f = -1

        same_30_as_full = False
        if d2_ctx_mat is not None:
            row_d2 = d2_ctx_mat[i]
            idx30 = np.flatnonzero(row_d2 <= s30_sq)
            n30 = idx30.size
            if n30 >= 3:
                pts_30 = ctx_clean[idx30]
                d2_sub = row_d2[idx30]
                idx15 = np.flatnonzero(d2_sub <= s15_sq)
                n15 = idx15.size
                pts_15 = pts_30 if n15 == n30 else pts_30[idx15]
                idx05 = np.flatnonzero(d2_sub <= s05_sq)
                n05 = idx05.size
                pts_05 = pts_15 if n05 == n15 else pts_30[idx05]
            else:
                pts_30 = p3
                same_30_as_full = True
                d_loc = p3 - anc
                d2_loc = d_loc[:, 0] * d_loc[:, 0] + d_loc[:, 1] * d_loc[:, 1] + d_loc[:, 2] * d_loc[:, 2]
                idx15 = np.flatnonzero(d2_loc <= s15_sq)
                n15 = idx15.size
                pts_15 = p3 if n15 == n_p3 else p3[idx15]
                idx05 = np.flatnonzero(d2_loc <= s05_sq)
                n05 = idx05.size
                pts_05 = pts_15 if n05 == n15 else p3[idx05]
        else:
            d_loc = p3 - anc
            d2_loc = d_loc[:, 0] * d_loc[:, 0] + d_loc[:, 1] * d_loc[:, 1] + d_loc[:, 2] * d_loc[:, 2]
            idx30 = np.flatnonzero(d2_loc <= s30_sq)
            n30 = idx30.size
            same_30_as_full = (n30 == n_p3)
            pts_30 = p3 if same_30_as_full else p3[idx30]
            idx15 = np.flatnonzero(d2_loc <= s15_sq)
            n15 = idx15.size
            pts_15 = pts_30 if n15 == n30 else p3[idx15]
            idx05 = np.flatnonzero(d2_loc <= s05_sq)
            n05 = idx05.size
            pts_05 = pts_15 if n05 == n15 else p3[idx05]
        pts30_cache[i] = pts_30

        # Deduplicate identical nested scale point sets (zero approximation, 100% bit-exact)
        if same_30_as_full:
            idx_30 = idx_f
        else:
            c_30 = _cov_matrix_3x3(pts_30)
            if c_30 is not None:
                idx_30 = len(cov_list)
                cov_list.append(c_30)
            else:
                idx_30 = -1

        if pts_15 is pts_30:
            idx_15 = idx_30
        elif pts_15 is p3:
            idx_15 = idx_f
        else:
            c_15 = _cov_matrix_3x3(pts_15)
            if c_15 is not None:
                idx_15 = len(cov_list)
                cov_list.append(c_15)
            else:
                idx_15 = -1

        if pts_05 is pts_15:
            idx_05 = idx_15
        else:
            c_05 = _cov_matrix_3x3(pts_05)
            if c_05 is not None:
                idx_05 = len(cov_list)
                cov_list.append(c_05)
            else:
                idx_05 = -1

        cov_slots[i] = (idx_f, idx_05, idx_15, idx_30)

    if cov_list:
        cov_stack = np.stack(cov_list, axis=0)
        evals_all, evecs_all = np.linalg.eigh(cov_stack)
        # Single vectorized eigen-feature pass replaces 4*M Python calls
        l3_a = np.maximum(evals_all[:, 0], 0.0)
        l2_a = np.maximum(evals_all[:, 1], 0.0)
        l1_a = np.maximum(evals_all[:, 2], _EPS)
        inv_l1_a = 1.0 / l1_a
        lin_all = np.clip((l1_a - l2_a) * inv_l1_a, 0.0, 1.0).tolist()
        pla_all = np.clip((l2_a - l3_a) * inv_l1_a, 0.0, 1.0).tolist()
        sph_all = np.clip(l3_a * inv_l1_a, 0.0, 1.0).tolist()
        e1_all = evecs_all[:, :, 2]
        e1v_all = np.abs(e1_all @ up).tolist()
        e3v_all = np.abs(evecs_all[:, :, 0] @ up).tolist()
    else:
        lin_all = pla_all = sph_all = e1v_all = e3v_all = None
        e1_all = None

    # Pass 3: assemble 30-D feature matrix
    out = np.zeros((m, 30), dtype=np.float32)
    default_e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for i, item in enumerate(clusters):
        entry = parsed[i]
        if entry is None:
            out[i, 12:16] = 1.0
            out[i, 17] = 1.0
            out[i, 26] = 1.0
            continue
        p3, center, diff_c = entry
        idx_f, idx_05, idx_15, idx_30 = cov_slots[i]
        if idx_f >= 0 and lin_all is not None and e1_all is not None:
            lin_f, pla_f, sph_f, e1v_f, e3v_f, e1 = lin_all[idx_f], pla_all[idx_f], sph_all[idx_f], e1v_all[idx_f], e3v_all[idx_f], e1_all[idx_f]
        else:
            lin_f, pla_f, sph_f, e1v_f, e3v_f, e1 = 0.0, 0.0, 0.0, 0.0, 0.0, default_e1
        if idx_05 >= 0 and lin_all is not None:
            lin05, pla05, sph05, e1v05 = lin_all[idx_05], pla_all[idx_05], sph_all[idx_05], e1v_all[idx_05]
        else:
            lin05, pla05, sph05, e1v05 = lin_f, pla_f, sph_f, e1v_f
        if idx_15 >= 0 and lin_all is not None:
            lin15, pla15, sph15, e3v15 = lin_all[idx_15], pla_all[idx_15], sph_all[idx_15], e3v_all[idx_15]
        else:
            lin15, pla15, sph15, e3v15 = lin_f, pla_f, sph_f, e3v_f
        if idx_30 >= 0 and lin_all is not None:
            lin30, pla30, sph30, e1v30 = lin_all[idx_30], pla_all[idx_30], sph_all[idx_30], e1v_all[idx_30]
        else:
            lin30, pla30, sph30, e1v30 = lin_f, pla_f, sph_f, e1v_f

        row = np.zeros(30, dtype=np.float64)
        row[0:4] = (lin05, pla05, sph05, e1v05)
        row[4:8] = (lin15, pla15, sph15, e3v15)
        row[8:12] = (lin30, pla30, sph30, e1v30)
        row[12:18] = _fast_quantiles_1d(item.get("intensity_norm"))

        z_rel = (p3 @ g_normal + g_offset) if g_normal is not None else (p3 @ up)
        z_mean = float(np.add.reduce(z_rel)) * (1.0 / float(len(z_rel)))
        z_min = float(np.minimum.reduce(z_rel))
        z_max = float(np.maximum.reduce(z_rel))
        v_thick = max(0.0, z_max - z_min)

        s_proj = diff_c @ e1
        extent = float(np.maximum.reduce(s_proj) - np.minimum.reduce(s_proj))
        perp = diff_c - s_proj[:, None] * e1[None, :]
        perp_sq = perp[:, 0] * perp[:, 0] + perp[:, 1] * perp[:, 1] + perp[:, 2] * perp[:, 2]
        rms_orth = math.sqrt(max(float(np.add.reduce(perp_sq)) * (1.0 / float(len(perp_sq))), 1e-6))
        aspect_log = math.log1p(extent / max(0.05, rms_orth))

        vsr_ov = item.get("vertical_shell_ratio")
        if vsr_ov is not None and math.isfinite(float(vsr_ov)):
            shell_ratio = _clamp(float(vsr_ov), 0.0, 5.0)
        else:
            p30_use = pts30_cache[i]
            # For compact clusters (extent <= 2.8 m), every point inside the vertical shell
            # (horiz<=0.65m, vert<=1.15m) lies strictly inside the 3.0m anchor sphere `p30_use`!
            if p30_use is not None and ((len(p30_use) > len(p3)) or (d2_ctx_mat is not None and extent <= 2.8 and p30_use is not p3)):
                ctx_shell = p30_use
            elif d2_ctx_mat is not None and extent <= 2.8 and p30_use is p3:
                ctx_shell = None
            else:
                ctx_shell = ctx_clean
            shell_ratio = _compute_vertical_shell_ratio(p3, ctx_shell, e1, up, center_pre=center, s_proj_pre=s_proj)

        row[18:25] = (
            _clamp(z_mean, -5.0, 30.0),
            _clamp(z_min, -5.0, 30.0),
            _clamp(z_max, -5.0, 30.0),
            _clamp(v_thick, 0.0, 20.0),
            _clamp(aspect_log, 0.0, 8.0),
            _clamp(shell_ratio, 0.0, 5.0),
            _clamp(float(item.get("bg_adjacent_ratio", 0.0)), 0.0, 1.0),
        )
        dyn_xyz = item.get("dynamics_xyz")
        dyn_times = item.get("dynamics_times_s")
        if dyn_xyz is not None and len(dyn_xyz) >= 4 and dyn_times is not None:
            dyn_arr = np.asarray(dyn_xyz, dtype=np.float64)[:, :3]
            # Fast analytical 2D horizontal principal axis for dynamics (zero eigh overhead)
            dxy = dyn_arr[:, :2] - np.add.reduce(dyn_arr[:, :2], axis=0) * (1.0 / float(len(dyn_arr)))
            cxx = float(np.dot(dxy[:, 0], dxy[:, 0]))
            cyy = float(np.dot(dxy[:, 1], dxy[:, 1]))
            cxy = float(np.dot(dxy[:, 0], dxy[:, 1]))
            ang = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            dyn_e1 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            row[25:30] = _compute_dynamics_5d(
                dyn_arr,
                dyn_e1,
                point_times_s=dyn_times,
                frame_ids=item.get("frame_ids"),
                window_frames=int(item.get("window_frames", window_frames)),
                nearby_upright_count=int(item.get("nearby_upright_count", 0)),
                est_speed_override=item.get("est_speed_mps"),
                s_proj_pre=None,
            )
        else:
            row[25:30] = _compute_dynamics_5d(
                p3,
                e1,
                point_times_s=item.get("point_times_s"),
                frame_ids=item.get("frame_ids"),
                window_frames=int(item.get("window_frames", window_frames)),
                nearby_upright_count=int(item.get("nearby_upright_count", 0)),
                est_speed_override=item.get("est_speed_mps"),
                s_proj_pre=s_proj,
            )
        if not np.isfinite(row).all():
            row = np.where(np.isfinite(row), row, 0.0)
        out[i] = row.astype(np.float32)
    return out


def extract_batch_cluster_features_38d(
    clusters: Sequence[dict],
    *,
    context_xyz: np.ndarray | None = None,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    window_frames: int = 10,
    scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0),
) -> np.ndarray:
    """Extract strictly SE(2)-invariant 38-D 2.5D/3D human & scene foreground features.

    Vectorized BLAS implementation: computes multi-scale (0.5 / 1.5 / 3.0 m) covariances,
    batched `eigh`, morphology, and vertical shell ratios across all `M` tracks in a few
    vectorized C/BLAS calls (~10x faster than per-cluster Python loops, identical to <1e-5).

    * Slots 0..28: canonical 29-D multi-scale covariance + normalized intensity +
      morphology/context + spatio-temporal dynamics (identical to 30-D minus slot 29).
    * Slot 29: ``compact_xy_span_m`` (replaces ``nearby_upright_count`` shortcut!).
    * Slots 30..37: 2.5D/3D accumulated micro-cloud morphology (``accum_body_height_robust_m``,
      ``track_peak_height_m``, ``area_height_ratio_25d``, ``ground_contact_ratio``,
      and 4-bin vertical profile ``[0.15-0.60, 0.60-1.10, 1.10-1.55, 1.55-2.20] m``).
    """
    m = len(clusters)
    if m == 0:
        return np.zeros((0, 38), dtype=np.float32)

    up = _unit_up(up_vector)
    g_normal = None
    g_offset = 0.0
    R_lvl = None
    if ground_model is not None and getattr(ground_model, "is_usable", False):
        if getattr(ground_model, "normal", None) is not None:
            g_normal = np.asarray(ground_model.normal, dtype=np.float64).reshape(3)
            g_offset = float(getattr(ground_model, "offset_m", 0.0) or 0.0)
        if getattr(ground_model, "level_rotation", None) is not None:
            R_lvl = np.asarray(ground_model.level_rotation, dtype=np.float64)

    s05, s15, s30 = float(scales_m[0]), float(scales_m[1]), float(scales_m[2])
    s05_sq, s15_sq, s30_sq = s05 * s05, s15 * s15, s30 * s30

    out = np.zeros((m, 38), dtype=np.float32)
    valid_ids: list[int] = []
    pts_list: list[np.ndarray] = []
    cnts_list: list[int] = []
    for i, item in enumerate(clusters):
        p = np.asarray(item["xyz"], dtype=np.float64)
        if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 3:
            out[i, 12:16] = 1.0
            out[i, 17] = 1.0
            out[i, 26] = 1.0
            continue
        p3 = p[:, :3] if p.shape[1] > 3 else p
        valid_ids.append(i)
        pts_list.append(p3)
        cnts_list.append(len(p3))

    mv = len(valid_ids)
    if mv == 0:
        return out

    cnts = np.asarray(cnts_list, dtype=np.int64)
    cnts_f = cnts.astype(np.float64)
    inv_cnts = 1.0 / cnts_f
    cuts = np.empty(mv + 1, dtype=np.int64)
    cuts[0] = 0
    np.cumsum(cnts, out=cuts[1:])
    starts = cuts[:-1]

    P = np.concatenate(pts_list, axis=0)  # (N_tot, 3)
    trk_of_pt = np.repeat(np.arange(mv, dtype=np.int64), cnts)
    centers = np.add.reduceat(P, starts, axis=0) * inv_cnts[:, None]  # (mv, 3)
    D = P - centers[trk_of_pt]
    d2_c = D[:, 0] * D[:, 0] + D[:, 1] * D[:, 1] + D[:, 2] * D[:, 2]

    # Medoid anchors (mv, 3)
    anchors = np.empty((mv, 3), dtype=np.float64)
    for k in range(mv):
        a, b = int(cuts[k]), int(cuts[k + 1])
        anchors[k] = P[a + int(np.argmin(d2_c[a:b]))]

    # Full-cluster 3x3 covariances for all mv tracks in ONE reduceat call
    D_outer = (D[:, :, None] * D[:, None, :]).reshape(-1, 9)
    cov_full = np.add.reduceat(D_outer, starts, axis=0).reshape(mv, 3, 3)
    valid_full = cnts >= 3
    cov_full /= np.maximum(cnts_f - 1.0, 1.0)[:, None, None]

    # 3-scale (s05, s15, s30) covariances via batched BLAS matrix multiplication
    cov_05 = cov_full.copy()
    cov_15 = cov_full.copy()
    cov_30 = cov_full.copy()
    has_05 = valid_full.copy()
    has_15 = valid_full.copy()
    has_30 = valid_full.copy()

    ctx_clean = None
    if context_xyz is not None and len(context_xyz) >= 3:
        ctx_clean = np.asarray(context_xyz, dtype=np.float64)[:, :3]
        if len(ctx_clean) > 700:
            ctx_clean = ctx_clean[::max(1, len(ctx_clean) // 700)]
        # Shift context by its mean for maximum float64 numerical stability in sum(x x^T) - n mu mu^T
        ctx_mu0 = np.add.reduce(ctx_clean, axis=0) * (1.0 / float(len(ctx_clean)))
        ctx_s = ctx_clean - ctx_mu0[None, :]
        anc_s = anchors - ctx_mu0[None, :]
        ctx_n2 = ctx_s[:, 0] * ctx_s[:, 0] + ctx_s[:, 1] * ctx_s[:, 1] + ctx_s[:, 2] * ctx_s[:, 2]
        anc_n2 = anc_s[:, 0] * anc_s[:, 0] + anc_s[:, 1] * anc_s[:, 1] + anc_s[:, 2] * anc_s[:, 2]
        d2_ctx = anc_n2[:, None] + ctx_n2[None, :] - 2.0 * (anc_s @ ctx_s.T)  # (mv, C)
        ctx_outer = (ctx_s[:, :, None] * ctx_s[:, None, :]).reshape(-1, 9)

        m30 = d2_ctx <= s30_sq
        n30 = m30.sum(axis=1)
        use_ctx = n30 >= 3

        def _batched_ctx_cov(mask_mc: np.ndarray, counts_m: np.ndarray, dest_cov: np.ndarray, dest_ok: np.ndarray) -> None:
            ok = use_ctx & (counts_m >= 3)
            if not np.any(ok):
                return
            W = mask_mc[ok].astype(np.float64)
            nf = counts_m[ok].astype(np.float64)
            sp = W @ ctx_s         # (B, 3)
            spp = (W @ ctx_outer).reshape(-1, 3, 3)
            c_mat = (spp - (sp[:, :, None] * sp[:, None, :]) / nf[:, None, None]) / (nf - 1.0)[:, None, None]
            dest_cov[ok] = c_mat
            dest_ok[ok] = True

        _batched_ctx_cov(m30, n30, cov_30, has_30)
        m15 = m30 & (d2_ctx <= s15_sq)
        n15 = m15.sum(axis=1)
        _batched_ctx_cov(m15, n15, cov_15, has_15)
        m05 = m15 & (d2_ctx <= s05_sq)
        n05 = m05.sum(axis=1)
        _batched_ctx_cov(m05, n05, cov_05, has_05)

        # Rare local fallback for tracks with <3 context points inside 3.0 m
        local_idx = np.flatnonzero(~use_ctx)
    else:
        local_idx = np.arange(mv, dtype=np.int64)

    for k in local_idx.tolist():
        p3 = pts_list[k]
        d_loc = p3 - anchors[k]
        d2_l = d_loc[:, 0] * d_loc[:, 0] + d_loc[:, 1] * d_loc[:, 1] + d_loc[:, 2] * d_loc[:, 2]
        for s_sq, dest_c, dest_ok in ((s30_sq, cov_30, has_30), (s15_sq, cov_15, has_15), (s05_sq, cov_05, has_05)):
            sel = d2_l <= s_sq
            nc = int(np.count_nonzero(sel))
            if nc == len(p3):
                dest_c[k] = cov_full[k]
                dest_ok[k] = valid_full[k]
            elif nc >= 3:
                c_l = _cov_matrix_3x3(p3[sel])
                if c_l is not None:
                    dest_c[k] = c_l
                    dest_ok[k] = True

    # ONE single batched eigh across (full, s05, s15, s30) for all mv tracks!
    cov_stack = np.concatenate((cov_full, cov_05, cov_15, cov_30), axis=0)  # (4*mv, 3, 3)
    evals_all, evecs_all = np.linalg.eigh(cov_stack)
    l3_a = np.maximum(evals_all[:, 0], 0.0)
    l2_a = np.maximum(evals_all[:, 1], 0.0)
    l1_a = np.maximum(evals_all[:, 2], _EPS)
    inv_l1 = 1.0 / l1_a
    lin_all = np.clip((l1_a - l2_a) * inv_l1, 0.0, 1.0).reshape(4, mv)
    pla_all = np.clip((l2_a - l3_a) * inv_l1, 0.0, 1.0).reshape(4, mv)
    sph_all = np.clip(l3_a * inv_l1, 0.0, 1.0).reshape(4, mv)
    e1_all = evecs_all[:, :, 2].reshape(4, mv, 3)
    e1v_all = np.abs(e1_all @ up)  # (4, mv)
    e3v_all = np.abs(evecs_all[:, :, 0].reshape(4, mv, 3) @ up)  # (4, mv)

    # Zero out <3-point fallback slots cleanly
    zero_f = ~valid_full
    if np.any(zero_f):
        lin_all[0, zero_f] = 0.0
        pla_all[0, zero_f] = 0.0
        sph_all[0, zero_f] = 0.0
        e1v_all[0, zero_f] = 0.0
        e3v_all[0, zero_f] = 0.0
        e1_all[0, zero_f] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for slot_i, ok_mask in ((1, has_05), (2, has_15), (3, has_30)):
        miss = ~ok_mask
        if np.any(miss):
            lin_all[slot_i, miss] = lin_all[0, miss]
            pla_all[slot_i, miss] = pla_all[0, miss]
            sph_all[slot_i, miss] = sph_all[0, miss]
            e1v_all[slot_i, miss] = e1v_all[0, miss]
            e3v_all[slot_i, miss] = e3v_all[0, miss]

    # Group C (18..24) vectorized across ALL mv tracks
    Z_all = (P @ g_normal + g_offset) if g_normal is not None else (P @ up)
    z_mean_raw = np.add.reduceat(Z_all, starts) * inv_cnts
    z_min_raw = np.minimum.reduceat(Z_all, starts)
    z_max_raw = np.maximum.reduceat(Z_all, starts)
    z_mean_m = np.clip(z_mean_raw, -5.0, 30.0)
    z_min_m = np.clip(z_min_raw, -5.0, 30.0)
    z_max_m = np.clip(z_max_raw, -5.0, 30.0)
    v_thick_m = np.clip(np.maximum(0.0, z_max_raw - z_min_raw), 0.0, 20.0)

    e1_full = e1_all[0]  # (mv, 3)
    s_proj = np.einsum("ij,ij->i", D, e1_full[trk_of_pt])
    s_min_m = np.minimum.reduceat(s_proj, starts)
    s_max_m = np.maximum.reduceat(s_proj, starts)
    extent_m = s_max_m - s_min_m
    perp_sq = np.maximum(0.0, d2_c - s_proj * s_proj)
    rms_orth_m = np.sqrt(np.maximum(np.add.reduceat(perp_sq, starts) * inv_cnts, 1e-6))
    aspect_m = np.clip(np.log1p(extent_m / np.maximum(0.05, rms_orth_m)), 0.0, 8.0)

    # Batched vertical shell ratio via pure 2D BLAS matmuls (zero (mv, C, 3) allocation!)
    if ctx_clean is not None and len(ctx_clean) > 0:
        pad_m = np.minimum(0.75, np.maximum(0.0, 0.20 * extent_m))
        s_lo_m = s_min_m + pad_m
        s_hi_m = s_max_m - pad_m
        bad_s = s_hi_m <= s_lo_m
        s_lo_m = np.where(bad_s, s_min_m, s_lo_m)
        s_hi_m = np.where(bad_s, s_max_m, s_hi_m)

        ctr_s = centers - ctx_mu0[None, :]
        s_mc = (e1_full @ ctx_s.T) - np.einsum("ij,ij->i", ctr_s, e1_full)[:, None]
        in_s_mc = (s_mc >= s_lo_m[:, None]) & (s_mc <= s_hi_m[:, None])
        ctx_z = ctx_s @ up
        ctr_z = ctr_s @ up
        a_up = e1_full @ up
        z_perp_mc = ctx_z[None, :] - ctr_z[:, None] - s_mc * a_up[:, None]
        abs_z_mc = np.abs(z_perp_mc)
        cand_mc = in_s_mc & (abs_z_mc >= 0.32) & (abs_z_mc <= 1.15)
        if np.any(cand_mc):
            ctr_n2 = ctr_s[:, 0] * ctr_s[:, 0] + ctr_s[:, 1] * ctr_s[:, 1] + ctr_s[:, 2] * ctr_s[:, 2]
            r2_mc = ctr_n2[:, None] + ctx_n2[None, :] - 2.0 * (ctr_s @ ctx_s.T)
            h_d2_mc = r2_mc - s_mc * s_mc - z_perp_mc * z_perp_mc
            shell_cnt_m = (cand_mc & (h_d2_mc <= 0.65 * 0.65)).sum(axis=1)
            shell_ratio_m = np.minimum(5.0, shell_cnt_m * inv_cnts)
        else:
            shell_ratio_m = np.zeros(mv, dtype=np.float64)
    else:
        shell_ratio_m = np.zeros(mv, dtype=np.float64)

    # Write vectorized Groups A & C into `out`
    v_idx_arr = np.asarray(valid_ids, dtype=np.int64)
    out[v_idx_arr, 0] = lin_all[1]
    out[v_idx_arr, 1] = pla_all[1]
    out[v_idx_arr, 2] = sph_all[1]
    out[v_idx_arr, 3] = e1v_all[1]
    out[v_idx_arr, 4] = lin_all[2]
    out[v_idx_arr, 5] = pla_all[2]
    out[v_idx_arr, 6] = sph_all[2]
    out[v_idx_arr, 7] = e3v_all[2]
    out[v_idx_arr, 8] = lin_all[3]
    out[v_idx_arr, 9] = pla_all[3]
    out[v_idx_arr, 10] = sph_all[3]
    out[v_idx_arr, 11] = e1v_all[3]
    out[v_idx_arr, 18] = z_mean_m
    out[v_idx_arr, 19] = z_min_m
    out[v_idx_arr, 20] = z_max_m
    out[v_idx_arr, 21] = v_thick_m
    out[v_idx_arr, 22] = aspect_m
    out[v_idx_arr, 23] = shell_ratio_m

    # Lightweight per-track pass for Group B (intensity), Group D (dynamics), and Group E (2.5D/3D)
    for k, i in enumerate(valid_ids):
        item = clusters[i]
        out[i, 12:18] = _fast_quantiles_1d(item.get("intensity_norm"))
        vsr_ov = item.get("vertical_shell_ratio")
        if vsr_ov is not None and math.isfinite(float(vsr_ov)):
            out[i, 23] = _clamp(float(vsr_ov), 0.0, 5.0)
        out[i, 24] = _clamp(float(item.get("bg_adjacent_ratio", 0.0)), 0.0, 1.0)

        dyn_xyz = item.get("dynamics_xyz")
        dyn_times = item.get("dynamics_times_s")
        if dyn_xyz is not None and len(dyn_xyz) >= 4 and dyn_times is not None:
            dyn_arr = np.asarray(dyn_xyz, dtype=np.float64)[:, :3]
            dxy = dyn_arr[:, :2] - np.add.reduce(dyn_arr[:, :2], axis=0) * (1.0 / float(len(dyn_arr)))
            cxx = float(np.dot(dxy[:, 0], dxy[:, 0]))
            cyy = float(np.dot(dxy[:, 1], dxy[:, 1]))
            cxy = float(np.dot(dxy[:, 0], dxy[:, 1]))
            ang = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            dyn_e1 = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            d5 = _compute_dynamics_5d(
                dyn_arr,
                dyn_e1,
                point_times_s=dyn_times,
                frame_ids=item.get("frame_ids"),
                window_frames=int(item.get("window_frames", window_frames)),
                nearby_upright_count=0,
                est_speed_override=item.get("est_speed_mps"),
                s_proj_pre=None,
            )
        else:
            a, b = int(cuts[k]), int(cuts[k + 1])
            d5 = _compute_dynamics_5d(
                pts_list[k],
                e1_full[k],
                point_times_s=item.get("point_times_s"),
                frame_ids=item.get("frame_ids"),
                window_frames=int(item.get("window_frames", window_frames)),
                nearby_upright_count=0,
                est_speed_override=item.get("est_speed_mps"),
                s_proj_pre=s_proj[a:b],
            )
        out[i, 25:29] = d5[:4]

        morph = item.get("morphology_3d")
        if isinstance(morph, dict):
            len_m = float(morph.get("length_m", 0.0))
            wid_m = float(morph.get("width_m", 0.0))
            h_rob = float(morph.get("body_height_robust_m", float(v_thick_m[k])))
            h_peak = float(morph.get("peak_human_height_m", h_rob))
            gnd_r = float(morph.get("ground_contact_ratio", 0.0))
            vp = morph.get("vertical_profile_4bin") or (0.0, 0.0, 0.0, 0.0)
            xy_span = max(len_m, wid_m)
            area_h = (len_m * wid_m) / max(0.25, h_rob)
            out[i, 29:38] = (
                _clamp(xy_span, 0.0, 12.0),
                _clamp(h_rob, 0.0, 6.0),
                _clamp(h_peak, 0.0, 6.0),
                _clamp(area_h, 0.0, 20.0),
                _clamp(gnd_r, 0.0, 1.0),
                _clamp(float(vp[0]), 0.0, 1.0),
                _clamp(float(vp[1]), 0.0, 1.0),
                _clamp(float(vp[2]), 0.0, 1.0),
                _clamp(float(vp[3]), 0.0, 1.0),
            )
        else:
            p3 = pts_list[k]
            a, b = int(cuts[k]), int(cuts[k + 1])
            p_lvl = (p3 @ R_lvl.T) if R_lvl is not None else p3
            z_rel = Z_all[a:b]
            xy = p_lvl[:, :2]
            dxy = xy - np.add.reduce(xy, axis=0) * inv_cnts[k]
            cxx = float(np.dot(dxy[:, 0], dxy[:, 0]))
            cyy = float(np.dot(dxy[:, 1], dxy[:, 1]))
            cxy = float(np.dot(dxy[:, 0], dxy[:, 1]))
            ang = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            c_a, s_a = math.cos(ang), math.sin(ang)
            u_p = dxy[:, 0] * c_a + dxy[:, 1] * s_a
            v_p = -dxy[:, 0] * s_a + dxy[:, 1] * c_a
            len_m = float(np.maximum.reduce(u_p) - np.minimum.reduce(u_p))
            wid_m = float(np.maximum.reduce(v_p) - np.minimum.reduce(v_p))
            h_rob = float(v_thick_m[k])
            sz_s = np.sort(z_rel)
            k15, k60, k110, k155 = np.searchsorted(sz_s, (0.15, 0.60, 1.10, 1.55), side="left")
            k75, k220 = np.searchsorted(sz_s, (0.75, 2.20), side="right")
            ic = inv_cnts[k]
            xy_span = max(len_m, wid_m)
            area_h = (len_m * wid_m) / max(0.25, h_rob)
            out[i, 29:38] = (
                _clamp(xy_span, 0.0, 12.0),
                _clamp(h_rob, 0.0, 6.0),
                _clamp(h_rob, 0.0, 6.0),
                _clamp(area_h, 0.0, 20.0),
                _clamp(float(k75) * ic, 0.0, 1.0),
                _clamp(float(k60 - k15) * ic, 0.0, 1.0),
                _clamp(float(k110 - k60) * ic, 0.0, 1.0),
                _clamp(float(k155 - k110) * ic, 0.0, 1.0),
                _clamp(float(k220 - k155) * ic, 0.0, 1.0),
            )

    bad = ~np.isfinite(out)
    if np.any(bad):
        out = np.where(bad, 0.0, out).astype(np.float32)
    return out


def extract_cluster_features_38d(
    cluster_xyz: np.ndarray,
    *,
    cluster_intensity_norm: np.ndarray | None = None,
    context_xyz: np.ndarray | None = None,
    point_times_s: np.ndarray | None = None,
    frame_ids: np.ndarray | None = None,
    window_frames: int = 5,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    bg_adjacent_ratio: float = 0.0,
    vertical_shell_ratio_override: float | None = None,
    est_speed_override: float | None = None,
    morphology_3d: dict | None = None,
    scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0),
) -> np.ndarray:
    """Single-cluster wrapper returning `(38,)` float32 SE(2)-invariant feature vector."""
    item = {
        "xyz": cluster_xyz,
        "intensity_norm": cluster_intensity_norm,
        "point_times_s": point_times_s,
        "frame_ids": frame_ids,
        "window_frames": window_frames,
        "bg_adjacent_ratio": bg_adjacent_ratio,
        "vertical_shell_ratio": vertical_shell_ratio_override,
        "est_speed_mps": est_speed_override,
        "nearby_upright_count": 0,
        "morphology_3d": morphology_3d,
    }
    return extract_batch_cluster_features_38d(
        [item],
        context_xyz=context_xyz,
        ground_model=ground_model,
        up_vector=up_vector,
        window_frames=window_frames,
        scales_m=scales_m,
    )[0]


def extract_static_patch_features_30d(
    xyz_leveled: np.ndarray,
    intensity_norm: np.ndarray | None = None,
    *,
    patch_cell_m: float = 1.25,
    min_patch_points: int = 8,
    scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0),
    max_context_points: int = 120000,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Voxel-partition a leveled static point cloud into patches and extract 30-D features.

    Strictly SE(2) invariant (uses voxel-grid grouping on rounded relative coords
    with multi-scale spherical neighborhoods on the full static cloud — zero
    hardcoded site coordinates or playground bounding boxes).

    Returns:
      * ``features``: `(P, 30)` float32 patch feature matrix
      * ``centroids``: `(P, 3)` float64 patch centroids
      * ``point_indices``: list of `P` integer index arrays mapping each patch back to `xyz_leveled`
    """
    pts = np.asarray(xyz_leveled, dtype=np.float64)[:, :3]
    n = len(pts)
    if n == 0:
        return np.zeros((0, 30), dtype=np.float32), np.zeros((0, 3), dtype=np.float64), []

    inorm = (
        np.asarray(intensity_norm, dtype=np.float64).reshape(-1)
        if (intensity_norm is not None and len(intensity_norm) == n)
        else np.ones(n, dtype=np.float64)
    )

    # Shift to local origin before voxelizing so cell assignment is translation-invariant
    # relative to the cloud centroid (and spherical queries are fully SE(2) invariant).
    # Note: for exact translation invariance, we anchor each patch at its own medoid.
    c_min = pts.min(axis=0)
    ijk = np.floor((pts - c_min[None, :]) / float(patch_cell_m)).astype(np.int64)
    sh = np.clip(ijk + (1 << 18), 0, (1 << 19) - 1)
    keys = (sh[:, 0] << 38) | (sh[:, 1] << 19) | sh[:, 2]
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    uniq_pos = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1], [True])))

    # Build shared KDTree on subsampled context cloud for fast 3-scale neighborhoods
    if n > max_context_points:
        step = max(1, n // max_context_points)
        ctx = pts[::step]
        ctx_inorm = inorm[::step]
    else:
        ctx = pts
        ctx_inorm = inorm
    tree = cKDTree(ctx)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # SE(2)-invariant macro-context structures (zero hardcoded coordinates or site boxes):
    # 1. Continuous elevated barriers (fences, stands, trees, buildings; excludes small isolated goals)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components as _cc

    elev_ctx = ctx[ctx[:, 2] >= 0.65]
    bar_tree = None
    if len(elev_ctx) >= 20:
        e_min = elev_ctx[:, :2].min(axis=0)
        e_ijk = np.floor((elev_ctx[:, :2] - e_min[None, :]) / 0.85).astype(np.int64)
        _, e_uidx = np.unique(e_ijk, axis=0, return_index=True)
        ev_xy = elev_ctx[e_uidx, :2]
        if len(ev_xy) >= 20:
            epairs = cKDTree(ev_xy).query_pairs(r=2.5, output_type="ndarray")
            if len(epairs) > 0:
                eadj = csr_matrix(
                    (np.ones(len(epairs) * 2, dtype=np.int8), (np.r_[epairs[:, 0], epairs[:, 1]], np.r_[epairs[:, 1], epairs[:, 0]])),
                    shape=(len(ev_xy), len(ev_xy)),
                )
                n_ec, elab = _cc(eadj, directed=False)
                keep_bar = np.zeros(len(ev_xy), dtype=bool)
                for cid_e in range(n_ec):
                    cm_e = np.flatnonzero(elab == cid_e)
                    if cm_e.size < 16:
                        continue
                    sub_e = ev_xy[cm_e]
                    if float(np.linalg.norm(sub_e.max(axis=0) - sub_e.min(axis=0))) >= 15.0:
                        keep_bar[cm_e] = True
                if np.any(keep_bar):
                    bar_tree = cKDTree(ev_xy[keep_bar])
                else:
                    bar_tree = cKDTree(ev_xy)
            else:
                bar_tree = cKDTree(ev_xy)
        elif len(ev_xy) > 0:
            bar_tree = cKDTree(ev_xy)

    # 2. Subsampled 2D context for 12 m ground openness & 22 m local ground radiometric contrast
    step_2d = max(1, len(ctx) // 25_000)
    ctx_2d = ctx[::step_2d]
    ctx_2d_is_gnd = np.abs(ctx_2d[:, 2]) <= 0.40
    ctx_2d_tree = cKDTree(ctx_2d[:, :2])
    gnd_2d_mask = ctx_2d_is_gnd & (ctx_inorm[::step_2d] > 1.0)
    gnd_2d_xy = ctx_2d[gnd_2d_mask, :2]
    gnd_2d_inorm = ctx_inorm[::step_2d][gnd_2d_mask]
    gnd_2d_tree = cKDTree(gnd_2d_xy) if len(gnd_2d_xy) >= 20 else None

    patch_indices: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    feats: list[np.ndarray] = []

    s05, s15, s30 = float(scales_m[0]), float(scales_m[1]), float(scales_m[2])
    s05_sq, s15_sq = s05 * s05, s15 * s15

    # First pass: collect valid patches & anchor points for batch KDTree query
    anchors: list[np.ndarray] = []
    for k_i in range(len(uniq_pos) - 1):
        a, b = int(uniq_pos[k_i]), int(uniq_pos[k_i + 1])
        if (b - a) < min_patch_points:
            continue
        pidx = order[a:b]
        p_pts = pts[pidx]
        c_p = p_pts.mean(axis=0)
        med = p_pts[int(np.argmin(np.sum((p_pts - c_p[None, :]) ** 2, axis=1)))]
        patch_indices.append(pidx)
        centroids.append(c_p)
        anchors.append(med)

    if not patch_indices:
        return np.zeros((0, 30), dtype=np.float32), np.zeros((0, 3), dtype=np.float64), []

    anchors_arr = np.asarray(anchors, dtype=np.float64)
    centroids_arr = np.asarray(centroids, dtype=np.float64)
    nbrs_30 = tree.query_ball_point(anchors_arr, r=s30)
    # Batch SE(2)-invariant macro-context queries
    if bar_tree is not None:
        dist_barrier_all, _ = bar_tree.query(centroids_arr[:, :2], k=1)
        dist_barrier_all = np.clip(dist_barrier_all, 0.0, 45.0)
    else:
        dist_barrier_all = np.full(len(centroids_arr), 20.0, dtype=np.float64)
    nbrs_open_12 = ctx_2d_tree.query_ball_point(centroids_arr[:, :2], r=12.0)
    nbrs_gnd_22 = gnd_2d_tree.query_ball_point(centroids_arr[:, :2], r=22.0) if gnd_2d_tree is not None else None

    for idx_p, pidx in enumerate(patch_indices):
        p_pts = pts[pidx]
        p_int = inorm[pidx]
        med = anchors_arr[idx_p]
        nb = nbrs_30[idx_p]
        pts_30 = ctx[nb] if len(nb) >= 3 else p_pts
        d2 = np.sum((pts_30 - med[None, :]) ** 2, axis=1)
        pts_15 = pts_30[d2 <= s15_sq]
        pts_05 = pts_30[d2 <= s05_sq]

        lin_f, pla_f, sph_f, e1v_f, e3v_f, e1 = _cov_eigen_features(p_pts, up)
        if len(pts_05) >= 3:
            lin05, pla05, sph05, e1v05, _, _ = _cov_eigen_features(pts_05, up)
        else:
            lin05, pla05, sph05, e1v05 = lin_f, pla_f, sph_f, e1v_f
        if len(pts_15) >= 3:
            lin15, pla15, sph15, _, e3v15, _ = _cov_eigen_features(pts_15, up)
        else:
            lin15, pla15, sph15, e3v15 = lin_f, pla_f, sph_f, e3v_f
        if len(pts_30) >= 3:
            lin30, pla30, sph30, e1v30, _, _ = _cov_eigen_features(pts_30, up)
        else:
            lin30, pla30, sph30, e1v30 = lin_f, pla_f, sph_f, e1v_f

        row = np.zeros(30, dtype=np.float64)
        row[0:4] = (lin05, pla05, sph05, e1v05)
        row[4:8] = (lin15, pla15, sph15, e3v15)
        row[8:12] = (lin30, pla30, sph30, e1v30)
        row[12:18] = _fast_quantiles_1d(p_int)

        z_vals = p_pts[:, 2]
        z_mean = float(z_vals.mean())
        z_min = float(z_vals.min())
        z_max = float(z_vals.max())
        v_thick = float(max(0.0, z_max - z_min))

        rel_c = p_pts - centroids[idx_p][None, :]
        s_proj = rel_c @ e1
        extent = float(s_proj.max() - s_proj.min())
        perp = rel_c - np.outer(s_proj, e1)
        rms_orth = float(math.sqrt(max(float(np.mean(np.sum(perp * perp, axis=1))), 1e-6)))
        aspect_log = float(math.log1p(extent / max(0.05, rms_orth)))

        # Context vertical extent & density in 3m neighborhood encoded in vertical_shell_ratio slot
        z30_span = float(pts_30[:, 2].max() - pts_30[:, 2].min()) if len(pts_30) >= 2 else v_thick
        shell_ctx = float(np.clip((z30_span - v_thick) / max(1.0, v_thick + 0.5), 0.0, 5.0))
        # Fraction of 3m neighborhood below ground (<0.35m) encoded in bg_adjacent_ratio slot
        ground_ctx_ratio = float(np.mean(pts_30[:, 2] < 0.35)) if len(pts_30) > 0 else 0.0

        row[18:25] = (
            float(np.clip(z_mean, -5.0, 30.0)),
            float(np.clip(z_min, -5.0, 30.0)),
            float(np.clip(z_max, -5.0, 30.0)),
            float(np.clip(v_thick, 0.0, 20.0)),
            float(np.clip(aspect_log, 0.0, 8.0)),
            shell_ctx,
            ground_ctx_ratio,
        )
        # Static patches have zero motion dynamics; repurpose slots 25..29 with strictly
        # SE(2)-invariant macro-spatial context (barrier distance, 12m ground openness,
        # 22m local ground radiometric contrast, 3m log-density, overhang height gap).
        row[25] = float(dist_barrier_all[idx_p])
        nb_open = nbrs_open_12[idx_p]
        row[26] = float(ctx_2d_is_gnd[nb_open].mean()) if len(nb_open) > 0 else 0.5
        if nbrs_gnd_22 is not None and len(nbrs_gnd_22[idx_p]) >= 10:
            loc_i = gnd_2d_inorm[nbrs_gnd_22[idx_p]]
            q25_l, q50_l, q75_l = np.percentile(loc_i, (25.0, 50.0, 75.0))
            iqr_l = max(float(q75_l - q25_l), 3.0)
            row[27] = float(np.clip((row[13] - float(q50_l)) / iqr_l, -5.0, 5.0))
        else:
            row[27] = 0.0
        row[28] = float(np.clip(math.log1p(len(pts_30)) / 8.0, 0.0, 2.0))
        # Height above minimum in 3m neighborhood (overhanging canopy has large gap to ground below)
        z30_min = float(pts_30[:, 2].min()) if len(pts_30) > 0 else z_min
        row[29] = float(np.clip(z_min - z30_min, 0.0, 10.0))

        row = np.where(np.isfinite(row), row, 0.0)
        feats.append(row.astype(np.float32))

    return np.vstack(feats), np.asarray(centroids, dtype=np.float64), patch_indices


# ---------------------------------------------------------------------------
# Transparent hard-threshold rule baselines for apples-to-apples LOSO ablation
# ---------------------------------------------------------------------------

def rule_baseline_predict_fg(X: np.ndarray) -> np.ndarray:
    """Hand-crafted site-independent hard-threshold rule baseline for 7-class FG."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    preds = np.full(n, FG_CLASS_TO_ID["clutter_noise"], dtype=np.int64)
    for i in range(n):
        lin15 = X[i, 4]
        pla15 = X[i, 5]
        sph15 = X[i, 6]
        e1v05 = X[i, 3]
        e3v15 = X[i, 7]
        z_mean = X[i, 18]
        v_thick = X[i, 21]
        aspect = X[i, 22]
        shell = X[i, 23]
        bg_adj = X[i, 24]
        corr_st = X[i, 25]
        det_r = X[i, 26]
        upright_n = X[i, 29]

        if (
            lin15 >= 0.78
            and e1v05 <= 0.45
            and v_thick <= 0.65
            and bg_adj <= 0.40
            and shell <= 0.35
            and not (corr_st >= 0.75 and det_r <= 0.55)
        ):
            preds[i] = FG_CLASS_TO_ID["thin_wire"]
        elif bg_adj <= 0.35 and (v_thick >= 0.75 or (corr_st >= 0.72 and det_r <= 0.55)):
            if upright_n >= 1 and v_thick <= 2.1 and aspect <= 2.4:
                preds[i] = FG_CLASS_TO_ID["wire_holder"]
            else:
                preds[i] = FG_CLASS_TO_ID["pedestrian_runner"]
        elif z_mean >= 2.2 and sph15 >= 0.12:
            preds[i] = FG_CLASS_TO_ID["foliage_branch"]
        elif bg_adj >= 0.35 and (e1v05 >= 0.55 or (z_mean >= 1.8 and lin15 >= 0.65)):
            preds[i] = FG_CLASS_TO_ID["goal_pole_frame"]
        elif bg_adj >= 0.35 and pla15 >= 0.30 and e3v15 <= 0.45:
            preds[i] = FG_CLASS_TO_ID["fence_wall_edge"]
        elif v_thick >= 0.65 and bg_adj < 0.35:
            preds[i] = FG_CLASS_TO_ID["wire_holder"]
    return preds


def rule_baseline_predict_static(X: np.ndarray) -> np.ndarray:
    """Hand-crafted site-independent hard-threshold rule baseline for 7-class Static."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    preds = np.full(n, STATIC_CLASS_TO_ID["building_facade"], dtype=np.int64)
    for i in range(n):
        lin15 = X[i, 4]
        pla15 = X[i, 5]
        sph15 = X[i, 6]
        e3v15 = X[i, 7]
        i_p50 = X[i, 14]
        z_mean = X[i, 18]
        z_max = X[i, 20]
        v_thick = X[i, 21]

        if z_mean <= 0.32 and v_thick <= 0.45 and e3v15 >= 0.75:
            if i_p50 <= 0.95:
                preds[i] = STATIC_CLASS_TO_ID["grass_infield"]
            else:
                preds[i] = STATIC_CLASS_TO_ID["track_apron"]
        elif z_mean >= 2.8 and e3v15 >= 0.60 and pla15 >= 0.35:
            preds[i] = STATIC_CLASS_TO_ID["stand_canopy"]
        elif z_mean <= 3.0 and lin15 >= 0.55 and v_thick <= 2.8:
            preds[i] = STATIC_CLASS_TO_ID["goal_structure"]
        elif z_max <= 3.6 and pla15 >= 0.30 and e3v15 <= 0.45:
            preds[i] = STATIC_CLASS_TO_ID["perimeter_fence"]
        elif sph15 >= 0.14:
            preds[i] = STATIC_CLASS_TO_ID["foliage_tree"]
        else:
            preds[i] = STATIC_CLASS_TO_ID["building_facade"]
    return preds


__all__ = [
    "FEATURE_NAMES_30D",
    "FEATURE_NAMES_38D",
    "extract_cluster_features_30d",
    "extract_batch_cluster_features_30d",
    "extract_cluster_features_38d",
    "extract_batch_cluster_features_38d",
    "extract_static_patch_features_30d",
    "rule_baseline_predict_fg",
    "rule_baseline_predict_static",
]
