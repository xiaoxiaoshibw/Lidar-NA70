"""Stage: line fitting via the pyRANSAC-3D adapter.

Adapter rules (already mentioned in NA70_WIRE_ALGORITHMS §2):
  * fix the Python `random` seed before every fit so concurrent calls cannot
    share global state and runs are reproducible;
  * reject degenerate input early (too few points, non-finite, all-equal);
  * re-fetch the final-line residuals from `result.A`/`result.B` ourselves -
    `Line.distances` attaches to the current iteration and is not the best
    model's residuals;
  * return raw source indices into the RayBatch, never the inliers as library
    indices.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np

from ..native_accel import try_line_ransac_native
from ..observations import RayBatch
from .config import FitConfig, PlaygroundRefineConfig
from .proposals import Proposal


@dataclass(frozen=True)
class FitResult:
    ok: bool
    reject_reason: str | None
    direction: np.ndarray | None
    point_on_line: np.ndarray | None
    inlier_ray_indices: np.ndarray | None
    inlier_source_ids: np.ndarray | None
    rms_orthogonal_m: float | None
    p95_orthogonal_m: float | None
    fitted_ray_count: int
    iteration_count: int


def _selected_points(batch: RayBatch, proposal: Proposal) -> np.ndarray:
    return batch.points[proposal.mask, :3]


def fit_line_ransac(batch: RayBatch, proposal: Proposal, cfg: FitConfig) -> FitResult:
    from pyransac3d import Line  # local import keeps optional dependency lazy

    points = _selected_points(batch, proposal)
    n = points.shape[0]
    if n < cfg.min_points:
        return FitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, None,
                         None, None, n, 0)
    if not np.isfinite(points).all():
        return FitResult(False, "DEGENERATE_SAMPLE", None, None, None, None,
                         None, None, n, 0)
    if np.unique(points, axis=0).shape[0] < 2:
        return FitResult(False, "DEGENERATE_SAMPLE", None, None, None, None,
                         None, None, n, 0)

    # pyRANSAC-3D uses Python's global `random.sample`; fix the seed before
    # every call so concurrent requests cannot interfere with a run.
    random.seed(cfg.fixed_seed)
    np.random.seed(cfg.fixed_seed)
    fitter = Line()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = fitter.fit(points, thresh=cfg.thresh_m, maxIteration=cfg.max_iteration)
    iteration_used = int(getattr(fitter, "iteration_count", cfg.max_iteration))

    A = np.asarray(result.A, dtype=np.float64)
    B = np.asarray(result.B, dtype=np.float64)
    norm = float(np.linalg.norm(A))
    if not np.isfinite(norm) or norm == 0.0:
        return FitResult(False, "FIT_REJECTED", None, None, None, None,
                         None, None, n, iteration_used)
    direction = A / norm
    point_on_line = B

    # Recompute residuals against the returned best model. The library's
    # `distances` attribute refers to the last iteration, not the best model.
    vecs = points - point_on_line
    ortho = np.linalg.norm(np.cross(vecs, direction), axis=1)
    inlier_mask = ortho <= cfg.thresh_m
    inlier_count = int(inlier_mask.sum())
    if inlier_count < cfg.min_points:
        return FitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, None,
                         None, None, n, iteration_used)

    proposal_positions = np.flatnonzero(proposal.mask)
    inlier_ray_indices = proposal_positions[inlier_mask]
    if inlier_ray_indices.size == 0:
        return FitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, None,
                         None, None, n, iteration_used)

    ortho_in = ortho[inlier_mask]
    rms = float(np.sqrt(np.mean(ortho_in ** 2)))
    p95 = float(np.quantile(ortho_in, 0.95))

    source_ids = np.column_stack((
        batch.frame_indices[inlier_ray_indices],
        batch.packet_indices[inlier_ray_indices],
        batch.point_indices[inlier_ray_indices],
    ))

    return FitResult(True, None, direction, point_on_line,
                     inlier_ray_indices, source_ids, rms, p95, n, iteration_used)


def recompute_inliers(batch: RayBatch, direction, point_on_line, thresh_m: float):
    """Return the full-candidate ortho residual + inlier mask for audit."""
    lines_dir = np.asarray(direction, dtype=np.float64)
    point = np.asarray(point_on_line, dtype=np.float64)
    vecs = batch.points[:, :3] - point
    ortho = np.linalg.norm(np.cross(vecs, lines_dir), axis=1)
    return ortho, ortho <= thresh_m


@dataclass(frozen=True)
class MedianRidgeFitResult:
    """Anti-bias per-bin median + fixed-seed RANSAC / weighted SVD line fit."""
    ok: bool
    reject_reason: str | None
    direction: np.ndarray | None
    point_on_line: np.ndarray | None
    inlier_indices: np.ndarray | None  # indices into caller's raw points array
    occupied_bins: int
    rms_orthogonal_m: float | None
    p95_orthogonal_m: float | None


def _canonical_dir(d: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = d / norm
    if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    return u


def _point_line_ortho_dist(pts: np.ndarray, origin: np.ndarray, unit_dir: np.ndarray) -> np.ndarray:
    """Fast vectorized point-to-line orthogonal distance without np.cross overhead."""
    rel = pts - origin[None, :]
    along = rel @ unit_dir
    dist_sq = np.einsum("ij,ij->i", rel, rel) - along * along
    return np.sqrt(np.maximum(0.0, dist_sq))


def _fit_line_vectorized_ransac(
    pts: np.ndarray,
    thresh_m: float,
    max_iteration: int,
    fixed_seed: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Deterministic vectorized 3D line RANSAC on bin medians.

    When the total number of unique pairs M*(M-1)/2 <= max_iteration (typical
    for wire segments up to ~25 bins), evaluates every pair exhaustively for an
    exact, seed-invariant optimum in <0.1 ms. Otherwise draws `max_iteration`
    pairs from a fixed-seed NumPy Generator.
    """
    m = len(pts)
    if m < 2:
        return None, None
    total_pairs = (m * (m - 1)) // 2
    if total_pairs <= max_iteration:
        idx_i, idx_j = np.triu_indices(m, k=1)
    else:
        rng = np.random.default_rng(fixed_seed)
        idx_i = rng.integers(0, m, size=max_iteration)
        offset = rng.integers(1, m, size=max_iteration)
        idx_j = (idx_i + offset) % m

    nat = try_line_ransac_native(pts, idx_i, idx_j, float(thresh_m))
    if nat is not None:
        u_best, p0_best, best_cnt = nat
        if best_cnt < 2:
            return None, None
        return u_best, p0_best

    p0 = pts[idx_i]
    dirs = pts[idx_j] - p0
    norms = np.linalg.norm(dirs, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-9)
    if not np.any(valid):
        return None, None
    p0 = p0[valid]
    u = dirs[valid] / norms[valid, None]

    # Orthogonal squared distance for every (hypothesis k, point j) using
    # centroid-shifted float64 2D BLAS matmuls (avoids float32 cancellation at
    # 200 m+ ranges and matches na70_line_ransac_f64 to < 1e-12).
    origin = pts.mean(axis=0)
    pts64 = pts - origin[None, :]
    p0_64 = p0 - origin[None, :]
    pts_n2 = np.einsum("ij,ij->i", pts64, pts64)
    p0_n2 = np.einsum("ij,ij->i", p0_64, p0_64)
    p0_dot_u = np.einsum("ij,ij->i", p0_64, u)
    r2 = p0_n2[:, None] + pts_n2[None, :] - 2.0 * (p0_64 @ pts64.T)
    along = (u @ pts64.T) - p0_dot_u[:, None]
    dist_sq = np.maximum(0.0, r2 - along * along)

    thresh_sq = float(thresh_m) * float(thresh_m)
    inliers = dist_sq <= thresh_sq
    counts = inliers.sum(axis=1)
    max_cnt = int(counts.max())
    if max_cnt < 2:
        return None, None

    # Among hypotheses tied for maximum inlier count, prefer lowest inlier SSE.
    top = np.flatnonzero(counts == max_cnt)
    if top.size == 1:
        best_k = int(top[0])
    else:
        top_sse = np.where(inliers[top], dist_sq[top], 0.0).sum(axis=1)
        best_k = int(top[int(np.argmin(top_sse))])
    return _canonical_dir(u[best_k]), p0[best_k].copy()


def fit_line_median_ridge(
    points_xyz: np.ndarray,
    candidate_indices: np.ndarray,
    cfg: PlaygroundRefineConfig,
    *,
    init_direction: np.ndarray | None = None,
    init_point: np.ndarray | None = None,
    up_vector: np.ndarray | None = None,
    max_vertical_cos: float | None = None,
) -> MedianRidgeFitResult:
    """Refine a 3D line using per-bin medians to suppress dense holder blobs.

    All returned ``inlier_indices`` index back into ``points_xyz`` directly
    (never renumbered). Fixed seed guarantees bit-for-bit reproducibility.
    """
    pts_all = np.asarray(points_xyz, dtype=np.float64)
    cand_idx = np.asarray(candidate_indices, dtype=np.int64)
    if pts_all.ndim != 2 or pts_all.shape[1] < 3 or cand_idx.size < cfg.min_inlier_points:
        return MedianRidgeFitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, 0, None, None)

    sub = pts_all[cand_idx, :3]
    finite = np.isfinite(sub).all(axis=1)
    if not finite.all():
        cand_idx = cand_idx[finite]
        sub = sub[finite]
    if len(sub) < cfg.min_inlier_points:
        return MedianRidgeFitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, 0, None, None)
    # Fast degeneracy check before expensive np.unique(axis=0)
    if float(np.max(np.ptp(sub, axis=0))) < 1e-9:
        return MedianRidgeFitResult(False, "DEGENERATE_SAMPLE", None, None, None, 0, None, None)

    # Determine initial projection axis (from proposal or fast 3x3 covariance eigh).
    if init_direction is not None and np.isfinite(init_direction).all() and float(np.linalg.norm(init_direction)) > 1e-6:
        axis = _canonical_dir(np.asarray(init_direction, dtype=np.float64))
        origin = np.asarray(init_point, dtype=np.float64) if (init_point is not None and np.isfinite(init_point).all()) else sub.mean(axis=0)
    else:
        origin = sub.mean(axis=0)
        c_init = sub - origin
        _, evecs = np.linalg.eigh(c_init.T @ c_init)
        axis = _canonical_dir(evecs[:, -1])

    # Step 1: bin along initial axis and take per-bin 3D medians so a dense
    # 150-point holder blob at an endpoint collapses into 1-2 medians instead
    # of skewing the whole line fit.
    along = (sub - origin) @ axis
    s_min, s_max = float(along.min()), float(along.max())
    if s_max - s_min < cfg.bin_size_m:
        return MedianRidgeFitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, 1, None, None)

    n_bins = max(2, int(np.ceil((s_max - s_min) / cfg.bin_size_m)))
    bin_ids = np.clip(((along - s_min) / cfg.bin_size_m).astype(np.int64), 0, n_bins - 1)
    # Sort once by bin_id -> O(N log N) single pass instead of O(n_bins * N) boolean scans.
    order = np.argsort(bin_ids, kind="mergesort")
    sorted_bins = bin_ids[order]
    sorted_pts = sub[order]
    split_starts = np.flatnonzero(np.concatenate(([True], sorted_bins[1:] != sorted_bins[:-1])))
    split_ends = np.concatenate((split_starts[1:], [len(sorted_bins)]))

    occupied_bins = int(split_starts.size)
    if occupied_bins < cfg.min_occupied_bins:
        return MedianRidgeFitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, occupied_bins, None, None)

    # Fully vectorized per-bin medians via 3 lexsort passes (zero Python bin loop, bit-exact).
    counts_b = split_ends - split_starts
    mid_lo = split_starts + ((counts_b - 1) >> 1)
    mid_hi = split_starts + (counts_b >> 1)
    ox = np.lexsort((sub[:, 0], bin_ids))
    oy = np.lexsort((sub[:, 1], bin_ids))
    oz = np.lexsort((sub[:, 2], bin_ids))
    med_arr = np.column_stack((
        0.5 * (sub[ox[mid_lo], 0] + sub[ox[mid_hi], 0]),
        0.5 * (sub[oy[mid_lo], 1] + sub[oy[mid_hi], 1]),
        0.5 * (sub[oz[mid_lo], 2] + sub[oz[mid_hi], 2]),
    ))
    w_arr = np.minimum(counts_b.astype(np.float64), 4.0)

    # Step 2: vectorized fixed-seed / exhaustive 3D line RANSAC on bin medians.
    best_dir = None
    best_pt = None
    if len(med_arr) >= 4:
        best_dir, best_pt = _fit_line_vectorized_ransac(
            med_arr,
            thresh_m=cfg.ransac_thresh_m,
            max_iteration=cfg.ransac_max_iteration,
            fixed_seed=cfg.fixed_seed,
        )

    if best_dir is None:
        w_sum = float(w_arr.sum())
        best_pt = (med_arr * w_arr[:, None]).sum(axis=0) / max(w_sum, 1e-12)
        centered = (med_arr - best_pt) * np.sqrt(w_arr)[:, None]
        _, evecs = np.linalg.eigh(centered.T @ centered)
        best_dir = _canonical_dir(evecs[:, -1])

    # Step 3: weighted 3x3 eigendecomposition polish on inlier bin medians.
    med_ortho = _point_line_ortho_dist(med_arr, best_pt, best_dir)
    med_in = med_ortho <= cfg.ransac_thresh_m
    med_in_count = int(med_in.sum())
    if med_in_count >= cfg.min_occupied_bins:
        m_sub = med_arr[med_in]
        m_w = w_arr[med_in]
        pt_refined = (m_sub * m_w[:, None]).sum(axis=0) / max(float(m_w.sum()), 1e-12)
        centered = (m_sub - pt_refined) * np.sqrt(m_w)[:, None]
        _, evecs = np.linalg.eigh(centered.T @ centered)
        dir_refined = _canonical_dir(evecs[:, -1])
        best_pt, best_dir = pt_refined, dir_refined

    if up_vector is not None and max_vertical_cos is not None:
        up = np.asarray(up_vector, dtype=np.float64)
        up = up / max(float(np.linalg.norm(up)), 1e-12)
        if abs(float(best_dir @ up)) > max_vertical_cos:
            return MedianRidgeFitResult(False, "FIT_REJECTED", None, None, None, occupied_bins, None, None)

    # Step 4: recompute residuals against ALL raw candidate points inside the corridor.
    ortho = _point_line_ortho_dist(sub, best_pt, best_dir)
    inlier_mask = ortho <= cfg.corridor_radius_m
    if int(inlier_mask.sum()) < cfg.min_inlier_points:
        return MedianRidgeFitResult(False, "INSUFFICIENT_SUPPORT", None, None, None, occupied_bins, None, None)

    inlier_indices = cand_idx[inlier_mask]
    ortho_in = ortho[inlier_mask]
    rms = float(np.sqrt(np.mean(ortho_in * ortho_in)))
    s_o = np.sort(ortho_in)
    p95_pos = 0.95 * (len(s_o) - 1)
    lo95 = int(p95_pos)
    hi95 = min(lo95 + 1, len(s_o) - 1)
    p95 = float(s_o[lo95] + (p95_pos - lo95) * (s_o[hi95] - s_o[lo95]))
    return MedianRidgeFitResult(
        ok=True,
        reject_reason=None,
        direction=best_dir,
        point_on_line=best_pt,
        inlier_indices=inlier_indices,
        occupied_bins=med_in_count if med_in_count >= cfg.min_occupied_bins else occupied_bins,
        rms_orthogonal_m=rms,
        p95_orthogonal_m=p95,
    )


@dataclass(frozen=True)
class CatenaryFitResult:
    """Dual straight / gravity-aligned parabolic catenary model fit result."""

    curve_model: str  # "STRAIGHT" or "CATENARY_PARABOLA"
    straight_rms_m: float
    catenary_rms_m: float
    catenary_sag_m: float
    catenary_apex_m: tuple[float, float, float] | None
    catenary_coeffs: tuple[float, float, float] | None  # (a, b, c) for z_up(s) = a*s^2 + b*s + c
    used_catenary: bool
    catenary_p95_m: float | None = None


@dataclass(frozen=True)
class TwoStageCatenaryResult:
    """Result of S0.2 two-stage narrow-lateral / wide-vertical catenary recollection."""

    inlier_indices: np.ndarray
    direction: np.ndarray
    point_on_line: np.ndarray
    catenary: CatenaryFitResult
    curve_rms_m: float
    curve_p95_m: float


def compute_catenary_curve_residuals(
    points_xyz: np.ndarray,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    catenary_coeffs: tuple[float, float, float],
    *,
    up_vector: np.ndarray | None = None,
) -> np.ndarray:
    """Return 3D orthogonal curve residual ``sqrt((z_up - z_fit(s))^2 + lat^2)`` per point."""
    pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
    if len(pts) == 0:
        return np.empty((0,), dtype=np.float64)
    origin = np.asarray(point_on_line, dtype=np.float64).reshape(3)
    d = _canonical_dir(np.asarray(direction, dtype=np.float64).reshape(3))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = float(np.linalg.norm(up))
    up_u = up / up_n if up_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rel = pts - origin[None, :]
    along = rel @ d
    s_mid = 0.5 * (float(along.min()) + float(along.max()))
    s_c = along - s_mid
    perp = rel - along[:, None] * d[None, :]
    v_axis = up_u - float(up_u @ d) * d
    vn = float(np.linalg.norm(v_axis))
    if vn < 1e-6:
        return np.linalg.norm(perp, axis=1)
    v_axis = v_axis / vn
    lat_axis = np.cross(d, v_axis)
    lat_axis /= max(float(np.linalg.norm(lat_axis)), 1e-12)

    a, b, c = float(catenary_coeffs[0]), float(catenary_coeffs[1]), float(catenary_coeffs[2])
    z_fit = a * s_c * s_c + b * s_c + c
    dz = (perp @ v_axis) - z_fit
    lat = perp @ lat_axis
    return np.sqrt(dz * dz + lat * lat)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3-vector cross product avoiding np.cross dispatch overhead."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


def _norm3(v: np.ndarray) -> float:
    return float((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5)


def _strip_continuous_vertical_tower_bins(
    sub_xyz: np.ndarray,
    origin: np.ndarray,
    d_h: np.ndarray,
    lat_u: np.ndarray,
    up_u: np.ndarray,
    slab_al: np.ndarray,
    *,
    bin_w: float = 3.5,
) -> np.ndarray:
    """Return boolean mask for ``slab_al`` excluding true continuous vertical steel pylon columns.

    Requires vertical points within ``[-10.0, +6.0] m`` of the wire altitude occupying at least
    3 distinct 1.5 m vertical bands (prevents forest canopy 20 m below the wire from triggering
    false pylon stripping across the wire mid-span).
    """
    n_sl = len(slab_al)
    if n_sl < 4 or len(sub_xyz) < 12:
        return np.ones(n_sl, dtype=bool)
    s_lo, s_hi = float(slab_al.min()), float(slab_al.max())
    if (s_hi - s_lo) < 8.0:
        return np.ones(n_sl, dtype=bool)
    rel = sub_xyz - origin[None, :]
    fg_al = rel @ d_h
    fg_lat = rel @ lat_u
    fg_v = rel @ up_u
    # Only consider structure vertically contiguous with the wire elevation band [-10, +6] m
    near = (
        (fg_al >= s_lo - 4.0)
        & (fg_al <= s_hi + 4.0)
        & (np.abs(fg_lat) <= 4.0)
        & (fg_v >= -10.0)
        & (fg_v <= 6.0)
    )
    if int(np.count_nonzero(near)) < 8:
        return np.ones(n_sl, dtype=bool)
    t_al = fg_al[near]
    t_v = fg_v[near]
    b_ids = np.floor((t_al - (s_lo - 4.0)) / bin_w).astype(np.int64)
    ord_b = np.argsort(b_ids, kind="mergesort")
    sb = b_ids[ord_b]
    sv = t_v[ord_b]
    cuts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1], [True])))
    tower_bins: set[int] = set()
    for ci in range(len(cuts) - 1):
        st, en = int(cuts[ci]), int(cuts[ci + 1])
        if (en - st) < 6:
            continue
        zv = sv[st:en]
        if float(zv.max() - zv.min()) <= 4.2:
            continue
        v_bands = np.floor((zv + 12.0) / 1.5).astype(np.int64)
        if int(np.unique(v_bands).size) >= 3:
            ub = int(sb[st])
            tower_bins.add(ub - 1)
            tower_bins.add(ub)
            tower_bins.add(ub + 1)
    if not tower_bins:
        return np.ones(n_sl, dtype=bool)
    sl_bins = np.floor((slab_al - (s_lo - 4.0)) / bin_w).astype(np.int64)
    tb_arr = np.fromiter(tower_bins, dtype=np.int64, count=len(tower_bins))
    return ~np.isin(sl_bins, tb_arr)


_PARABOLA_TRI_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _fit_parabola_ransac_1d(
    s_vals: np.ndarray,
    z_vals: np.ndarray,
    lat_vals: np.ndarray,
    *,
    inlier_radius_m: float,
    max_sag_m: float,
    bin_size_m: float = 1.5,
    max_iterations: int = 36,
    fixed_seed: int = 7,
) -> tuple[float, float, float] | None:
    """Fast fully-vectorized 3-point parabolic RANSAC on per-bin medians (deterministic)."""
    n = len(s_vals)
    if n < 5:
        return None
    s_min, s_max = float(s_vals.min()), float(s_vals.max())
    span = s_max - s_min
    if span < 3.0:
        return None
    s_mid = 0.5 * (s_min + s_max)
    s_c = s_vals - s_mid

    bs = max(float(bin_size_m), 0.5)
    n_bins = max(3, int(np.ceil(span / bs)))
    b_ids = np.clip(((s_vals - s_min) / bs).astype(np.int64), 0, n_bins - 1)
    ord_b = np.argsort(b_ids, kind="mergesort")
    sb = b_ids[ord_b]
    sc_ord = s_c[ord_b]
    zv_ord = z_vals[ord_b]
    starts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1])))
    ends = np.concatenate((starts[1:], [n]))
    m = len(starts)
    if m < 3:
        return None
    # Fully vectorized per-bin medians via 2 lexsort passes (zero Python bin loop, bit-exact).
    cnts_b = ends - starts
    mid_lo = starts + ((cnts_b - 1) >> 1)
    mid_hi = starts + (cnts_b >> 1)
    os_b = np.lexsort((s_c, b_ids))
    oz_b = np.lexsort((z_vals, b_ids))
    med_s = 0.5 * (s_c[os_b[mid_lo]] + s_c[os_b[mid_hi]])
    med_z = 0.5 * (z_vals[oz_b[mid_lo]] + z_vals[oz_b[mid_hi]])

    tri_key = (m, int(max_iterations), int(fixed_seed))
    tri_cached = _PARABOLA_TRI_CACHE.get(tri_key)
    if tri_cached is not None:
        i0, i1, i2 = tri_cached
    elif m <= 7:
        triples = [(i, j, k) for i in range(m) for j in range(i + 1, m) for k in range(j + 1, m)]
        tri_arr = np.asarray(triples, dtype=np.int64)
        i0, i1, i2 = tri_arr[:, 0], tri_arr[:, 1], tri_arr[:, 2]
        _PARABOLA_TRI_CACHE[tri_key] = (i0, i1, i2)
    else:
        l_idx = [0, 1]
        m_idx = [m // 3, m // 2, (2 * m) // 3]
        r_idx = [max(1, m - 2), m - 1]
        anchors = [
            (li, mi, ri)
            for li in l_idx
            for mi in m_idx
            for ri in r_idx
            if li < mi < ri
        ]
        n_rand = max(12, int(max_iterations) - len(anchors))
        rng = np.random.default_rng(fixed_seed)
        a0 = rng.integers(0, m, size=n_rand)
        o1 = rng.integers(1, m, size=n_rand)
        a1 = (a0 + o1) % m
        o2 = rng.integers(1, m - 1, size=n_rand)
        a2 = (a0 + np.where(o2 >= o1, o2 + 1, o2)) % m
        rand_tri = np.sort(np.column_stack((a0, a1, a2)), axis=1)
        all_tri = np.vstack((np.asarray(anchors, dtype=np.int64), rand_tri))
        i0, i1, i2 = all_tri[:, 0], all_tri[:, 1], all_tri[:, 2]
        if len(_PARABOLA_TRI_CACHE) > 256:
            _PARABOLA_TRI_CACHE.clear()
        _PARABOLA_TRI_CACHE[tri_key] = (i0, i1, i2)

    s0, s1, s2 = med_s[i0], med_s[i1], med_s[i2]
    z0, z1, z2 = med_z[i0], med_z[i1], med_z[i2]
    ds01 = s1 - s0
    ds12 = s2 - s1
    ds02 = s2 - s0
    ok_sep = (np.abs(ds01) >= 0.8) & (np.abs(ds12) >= 0.8) & (np.abs(ds02) >= 2.0)
    if not np.any(ok_sep):
        return None
    s0, s1, s2 = s0[ok_sep], s1[ok_sep], s2[ok_sep]
    z0, z1, z2 = z0[ok_sep], z1[ok_sep], z2[ok_sep]
    ds01, ds12, ds02 = ds01[ok_sep], ds12[ok_sep], ds02[ok_sep]

    d01 = (z1 - z0) / ds01
    d12 = (z2 - z1) / ds12
    a = (d12 - d01) / ds02
    b = d01 - a * (s0 + s1)
    c = z0 - a * s0 * s0 - b * s0

    half_l = 0.5 * span
    sag_est = a * half_l * half_l
    phys = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (a >= -1e-5) & (sag_est <= float(max_sag_m) * 1.25)
    if not np.any(phys):
        return None
    a, b, c = a[phys], b[phys], c[phys]

    # Float32 scoring cuts memory bandwidth in half while keeping exact winner selection
    sc32 = s_c.astype(np.float32, copy=False)
    sc2_32 = sc32 * sc32
    zv32 = z_vals.astype(np.float32, copy=False)
    lat2_32 = (lat_vals * lat_vals).astype(np.float32, copy=False)
    z_pred = (
        a.astype(np.float32)[:, None] * sc2_32[None, :]
        + b.astype(np.float32)[:, None] * sc32[None, :]
        + c.astype(np.float32)[:, None]
    )
    dz = zv32[None, :] - z_pred
    e2 = dz * dz + lat2_32[None, :]
    r2 = np.float32(float(inlier_radius_m) * float(inlier_radius_m))
    inliers = e2 <= r2
    counts = np.count_nonzero(inliers, axis=1)
    max_cnt = int(counts.max())
    if max_cnt < 5:
        return None

    top = np.flatnonzero(counts == max_cnt)
    if top.size == 1:
        best_k = int(top[0])
    else:
        sse = np.where(inliers[top], e2[top], np.float32(0.0)).sum(axis=1)
        best_k = int(top[int(np.argmin(sse))])
    return float(a[best_k]), float(b[best_k]), float(c[best_k])


def fit_two_stage_catenary_corridor(
    fg_xyz: np.ndarray,
    coarse_point: np.ndarray,
    coarse_direction: np.ndarray,
    cfg: PlaygroundRefineConfig,
    *,
    up_vector: np.ndarray | None = None,
    axis_expand_half_len_m: float = 48.0,
    body_max_gap_m: float = 18.0,
    strip_vertical_columns: bool = True,
) -> TwoStageCatenaryResult | None:
    """S0.2 two-stage catenary-aware recollection and curve-residual refinement."""
    pts = np.asarray(fg_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < max(cfg.min_inlier_points, 6):
        return None
    xyz = pts[:, :3]
    p0 = np.asarray(coarse_point, dtype=np.float64).reshape(3)
    d0 = np.asarray(coarse_direction, dtype=np.float64).reshape(3)
    if not (np.isfinite(p0).all() and np.isfinite(d0).all()):
        return None
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = _norm3(up)
    up_u = up / up_n if up_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    d_h_raw = d0 - float(d0 @ up_u) * up_u
    d_h_n = _norm3(d_h_raw)
    if d_h_n < 0.25:
        return None
    d_h = _canonical_dir(d_h_raw / d_h_n)
    lat_u = _cross3(d_h, up_u)
    lat_n = _norm3(lat_u)
    if lat_n < 1e-9:
        return None
    lat_u = lat_u / lat_n

    r_lat = float(cfg.catenary_recollect_lat_m)
    r_lat_p1 = min(1.25, max(r_lat, 1.05))
    r_vert = max(float(cfg.corridor_radius_m), float(cfg.catenary_recollect_vert_m))
    r_curve = float(cfg.catenary_curve_inlier_radius_m)
    hl = float(axis_expand_half_len_m)
    hl_p1 = hl * 1.45

    pa = p0 - hl_p1 * d_h
    pb = p0 + hl_p1 * d_h
    pad_box = max(r_lat_p1, r_vert, 4.5) + 0.5
    in_box = (
        (xyz[:, 0] >= min(pa[0], pb[0]) - pad_box) & (xyz[:, 0] <= max(pa[0], pb[0]) + pad_box)
        & (xyz[:, 1] >= min(pa[1], pb[1]) - pad_box) & (xyz[:, 1] <= max(pa[1], pb[1]) + pad_box)
        & (xyz[:, 2] >= min(pa[2], pb[2]) - pad_box) & (xyz[:, 2] <= max(pa[2], pb[2]) + pad_box)
    )
    if not np.any(in_box):
        return None
    box_idx = np.flatnonzero(in_box)
    box_xyz = xyz[box_idx]
    rel_b = box_xyz - p0[None, :]
    al_b = rel_b @ d_h
    lat_b = rel_b @ lat_u
    v_b = rel_b @ up_u

    slab_local = (np.abs(al_b) <= hl_p1) & (np.abs(lat_b) <= r_lat_p1) & (np.abs(v_b) <= r_vert)
    if int(np.count_nonzero(slab_local)) < max(cfg.min_inlier_points, 6):
        return None
    slab_idx = box_idx[slab_local]
    slab_al = al_b[slab_local]
    slab_lat = lat_b[slab_local]
    slab_v = v_b[slab_local]

    # Strip continuous vertical steel pylon columns using pre-cropped box_xyz (avoids full-cloud rescan)
    has_tall_col = strip_vertical_columns and len(box_xyz) >= 16 and float(v_b.max() - v_b.min()) > 4.2
    if has_tall_col:
        keep_sl = _strip_continuous_vertical_tower_bins(box_xyz, p0, d_h, lat_u, up_u, slab_al)
        if not np.all(keep_sl) and int(np.count_nonzero(keep_sl)) >= max(cfg.min_inlier_points, 6):
            slab_idx = slab_idx[keep_sl]
            slab_al = slab_al[keep_sl]
            slab_lat = slab_lat[keep_sl]
            slab_v = slab_v[keep_sl]

    # Pass 1: fast-path for nearly flat slabs (ptp_v < 0.25 m), else vectorized 3-point parabolic RANSAC
    if float(slab_v.max() - slab_v.min()) < 0.25:
        ransac_coeffs = (0.0, 0.0, float(np.median(slab_v)))
    else:
        ransac_coeffs = _fit_parabola_ransac_1d(
            slab_al,
            slab_v,
            slab_lat,
            inlier_radius_m=max(r_curve, 0.70),
            max_sag_m=float(cfg.catenary_max_sag_m),
            bin_size_m=float(cfg.bin_size_m),
            max_iterations=24,
            fixed_seed=int(cfg.fixed_seed),
        )
    if ransac_coeffs is None:
        return None
    ra, rb, rc = ransac_coeffs
    s_mid0 = 0.5 * (float(slab_al.min()) + float(slab_al.max()))
    sc0 = slab_al - s_mid0
    z_pred0 = ra * sc0 * sc0 + rb * sc0 + rc
    dz0 = slab_v - z_pred0
    dist0 = np.sqrt(dz0 * dz0 + slab_lat * slab_lat)
    tight_mask = dist0 <= max(r_curve, 0.70)
    if int(np.count_nonzero(tight_mask)) < max(cfg.min_inlier_points, 6):
        return None
    tight_idx = slab_idx[tight_mask]

    t_al = (xyz[tight_idx] - p0[None, :]) @ d_h
    ord_t = np.argsort(t_al)
    s_ord = t_al[ord_t]
    brks = np.flatnonzero(np.diff(s_ord) > float(body_max_gap_m)) + 1
    sts = np.concatenate(([0], brks))
    ens = np.concatenate((brks, [len(s_ord)]))
    best_se = max(
        zip(sts.tolist(), ens.tolist()),
        key=lambda se: (float(s_ord[se[1] - 1] - s_ord[se[0]]), se[1] - se[0]),
    )
    body_idx = tight_idx[ord_t[best_se[0]:best_se[1]]]
    if body_idx.size < max(cfg.min_inlier_points, 6):
        return None

    # Polish horizontal direction & symmetric midpoint on Pass-1 curve inliers
    body_pts = xyz[body_idx]
    body_center = body_pts.mean(axis=0)
    bc_rel = body_pts - body_center[None, :]
    bc_horiz = bc_rel - (bc_rel @ up_u)[:, None] * up_u[None, :]
    _, h_evecs = np.linalg.eigh(bc_horiz.T @ bc_horiz)
    d_ref = _canonical_dir(h_evecs[:, -1])
    if float(d_ref @ d_h) < 0.0:
        d_ref = -d_ref
    lat_ref = _cross3(d_ref, up_u)
    lat_ref /= max(_norm3(lat_ref), 1e-12)

    b_al1 = (body_pts - body_center[None, :]) @ d_ref
    s_mid1 = 0.5 * (float(b_al1.min()) + float(b_al1.max()))
    mid_center = body_center + s_mid1 * d_ref

    cat1 = fit_catenary_parabola(
        body_pts,
        mid_center,
        d_ref,
        up_vector=up_u,
        min_sag_m=float(cfg.catenary_min_trigger_sag_m),
        max_sag_m=float(cfg.catenary_max_sag_m),
        min_rms_improvement_ratio=float(cfg.catenary_min_rms_improvement_ratio),
        min_points=max(cfg.min_inlier_points, 6),
    )

    # Pass 2: TIGHT lateral recollection (|lat| <= r_lat) around polished axis & symmetric midpoint.
    # For moderate-sag wires (<1.8 m) Pass-1 already captures the full span cleanly; reserve the
    # full box re-scan for large-sag wires (>=1.8 m) or tilted axes (|d_ref . d_h| < 0.996).
    changed_inliers = False
    need_pass2 = (
        cat1.used_catenary
        and cat1.catenary_coeffs is not None
        and (
            float(cat1.catenary_sag_m) >= 1.80
            or abs(float(d_ref @ d_h)) < 0.996
            or float(np.max(np.abs((body_pts - mid_center[None, :]) @ lat_ref))) > r_lat
        )
    )
    if need_pass2:
        s2_rel_all = box_xyz - mid_center[None, :]
        al_b2 = s2_rel_all @ d_ref
        lat_b2 = s2_rel_all @ lat_ref
        v_b2 = s2_rel_all @ up_u
        slab2_local = (np.abs(al_b2) <= hl) & (np.abs(lat_b2) <= r_lat) & (np.abs(v_b2) <= r_vert)
        if int(np.count_nonzero(slab2_local)) >= max(cfg.min_inlier_points, 6):
            slab2_idx = box_idx[slab2_local]
            al2 = al_b2[slab2_local]
            lat2_v = lat_b2[slab2_local]
            v2_v = v_b2[slab2_local]
            if has_tall_col:
                keep2 = _strip_continuous_vertical_tower_bins(box_xyz, mid_center, d_ref, lat_ref, up_u, al2)
                if not np.all(keep2) and int(np.count_nonzero(keep2)) >= max(cfg.min_inlier_points, 6):
                    slab2_idx = slab2_idx[keep2]
                    al2 = al2[keep2]
                    lat2_v = lat2_v[keep2]
                    v2_v = v2_v[keep2]
            ca1, cb1, cc1 = cat1.catenary_coeffs
            dz2 = v2_v - (ca1 * al2 * al2 + cb1 * al2 + cc1)
            e2_dist = np.sqrt(dz2 * dz2 + lat2_v * lat2_v)
            tight2 = slab2_idx[e2_dist <= r_curve]
            if tight2.size >= max(cfg.min_inlier_points, 6):
                t2_al = (xyz[tight2] - mid_center[None, :]) @ d_ref
                o2 = np.argsort(t2_al)
                s2_ord = t2_al[o2]
                b2 = np.flatnonzero(np.diff(s2_ord) > float(body_max_gap_m)) + 1
                sts2 = np.concatenate(([0], b2))
                ens2 = np.concatenate((b2, [len(s2_ord)]))
                best2 = max(
                    zip(sts2.tolist(), ens2.tolist()),
                    key=lambda se: (float(s2_ord[se[1] - 1] - s2_ord[se[0]]), se[1] - se[0]),
                )
                new_body_idx = tight2[o2[best2[0]:best2[1]]]
                if new_body_idx.size != body_idx.size or not np.array_equal(new_body_idx, body_idx):
                    body_idx = new_body_idx
                    body_pts = xyz[body_idx]
                    body_center = body_pts.mean(axis=0)
                    changed_inliers = True

    if changed_inliers:
        cat_final = fit_catenary_parabola(
            body_pts,
            body_center,
            d_ref,
            up_vector=up_u,
            min_sag_m=float(cfg.catenary_min_trigger_sag_m),
            max_sag_m=float(cfg.catenary_max_sag_m),
            min_rms_improvement_ratio=float(cfg.catenary_min_rms_improvement_ratio),
            min_points=max(cfg.min_inlier_points, 6),
        )
    else:
        cat_final = cat1

    if not cat_final.used_catenary or cat_final.catenary_coeffs is None:
        return None
    if cat_final.catenary_sag_m < float(cfg.catenary_min_trigger_sag_m):
        return None

    c_rms = float(cat_final.catenary_rms_m)
    c_p95 = float(cat_final.catenary_p95_m) if cat_final.catenary_p95_m is not None else c_rms
    return TwoStageCatenaryResult(
        inlier_indices=body_idx,
        direction=d_ref,
        point_on_line=body_center,
        catenary=cat_final,
        curve_rms_m=c_rms,
        curve_p95_m=c_p95,
    )


def fit_catenary_parabola(
    body_xyz: np.ndarray,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    *,
    up_vector: np.ndarray | None = None,
    min_sag_m: float = 0.08,
    max_sag_m: float = 1.50,
    min_rms_improvement_ratio: float = 0.85,
    min_span_m: float = 3.0,
    min_points: int = 8,
) -> CatenaryFitResult:
    """Fit a gravity-aligned vertical parabolic catenary alongside the straight line.

    Models vertical displacement relative to the fitted straight chord as
    ``z_up(s) = a * s^2 + b * s + c`` (where ``s`` is centered axial coordinate
    and ``a > 0`` represents downward gravity sag at mid-span). Always preserves
    the straight-line reference and switches ``curve_model`` to
    ``"CATENARY_PARABOLA"`` only when sag is physically downward, meaningful,
    and reduces 3D orthogonal RMS by at least ``(1 - min_rms_improvement_ratio)``.
    """
    pts = np.asarray(body_xyz, dtype=np.float64)
    origin = np.asarray(point_on_line, dtype=np.float64).reshape(3)
    d = _canonical_dir(np.asarray(direction, dtype=np.float64).reshape(3))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = float(np.linalg.norm(up))
    up_u = up / up_n if up_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 3:
        return CatenaryFitResult("STRAIGHT", 0.0, 0.0, 0.0, None, None, False)

    rel = pts[:, :3] - origin[None, :]
    along = rel @ d
    s_min, s_max = float(along.min()), float(along.max())
    span = s_max - s_min
    s_mid = 0.5 * (s_min + s_max)
    s_c = along - s_mid
    p_mid = origin + s_mid * d

    perp = rel - along[:, None] * d[None, :]
    straight_rms = float(np.sqrt(np.mean(np.einsum("ij,ij->i", perp, perp))))
    if len(pts) < min_points or span < min_span_m:
        return CatenaryFitResult("STRAIGHT", straight_rms, straight_rms, 0.0, None, None, False)

    # Orthonormal vertical axis strictly orthogonal to wire direction d.
    v_axis = up_u - float(up_u @ d) * d
    vn = _norm3(v_axis)
    if vn < 0.25:
        return CatenaryFitResult("STRAIGHT", straight_rms, straight_rms, 0.0, None, None, False)
    v_axis = v_axis / vn
    lat_axis = _cross3(d, v_axis)
    lat_axis /= max(_norm3(lat_axis), 1e-12)

    z_up = perp @ v_axis
    lat = perp @ lat_axis

    # 2-iteration Huber-weighted parabolic fit z_up(s_c) = a*s_c^2 + b*s_c + c
    A = np.column_stack((s_c * s_c, s_c, np.ones_like(s_c)))
    w = np.ones(len(s_c), dtype=np.float64)
    coeffs = np.zeros(3, dtype=np.float64)
    reg = np.diag([1e-6, 1e-6, 1e-9])
    for _ in range(2):
        Aw = A * w[:, None]
        AtWA = Aw.T @ A + reg
        AtWz = Aw.T @ z_up
        try:
            coeffs = np.linalg.solve(AtWA, AtWz)
        except np.linalg.LinAlgError:
            return CatenaryFitResult("STRAIGHT", straight_rms, straight_rms, 0.0, None, None, False)
        res_v = z_up - A @ coeffs
        w = np.minimum(1.0, 0.12 / np.maximum(np.abs(res_v), 1e-6))

    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return CatenaryFitResult("STRAIGHT", straight_rms, straight_rms, 0.0, None, None, False)

    # Downward gravity sag requires positive curvature (a > 0): midpoint dips below chord ends.
    z_fit = A @ coeffs
    z_res = z_up - z_fit
    cat_e = np.sqrt(z_res * z_res + lat * lat)
    cat_rms = float(np.sqrt(np.mean(cat_e * cat_e)))
    s_ce = np.sort(cat_e)
    p95_pos = 0.95 * (len(s_ce) - 1)
    lo95 = int(p95_pos)
    hi95 = min(lo95 + 1, len(s_ce) - 1)
    cat_p95 = float(s_ce[lo95] + (p95_pos - lo95) * (s_ce[hi95] - s_ce[lo95]))
    half_l = 0.5 * span
    end_avg = 0.5 * ((a * half_l * half_l - b * half_l + c) + (a * half_l * half_l + b * half_l + c))
    # Vertex s_apex inside [-half_l, +half_l]
    s_apex = float(np.clip(-b / (2.0 * a), -half_l, half_l)) if a > 1e-6 else 0.0
    z_apex = a * s_apex * s_apex + b * s_apex + c
    sag_m = max(0.0, float(end_avg - z_apex)) if a > 0.0 else 0.0
    apex_pt = p_mid + s_apex * d + z_apex * v_axis

    use_cat = (
        a > 0.0
        and float(min_sag_m) <= sag_m <= float(max_sag_m)
        and cat_rms <= straight_rms * float(min_rms_improvement_ratio)
        and (straight_rms - cat_rms) >= 0.012
    )
    return CatenaryFitResult(
        curve_model="CATENARY_PARABOLA" if use_cat else "STRAIGHT",
        straight_rms_m=straight_rms,
        catenary_rms_m=cat_rms if use_cat else straight_rms,
        catenary_sag_m=sag_m,
        catenary_apex_m=(float(apex_pt[0]), float(apex_pt[1]), float(apex_pt[2])) if use_cat else None,
        catenary_coeffs=(a, b, c) if use_cat else None,
        used_catenary=bool(use_cat),
        catenary_p95_m=cat_p95 if use_cat else None,
    )
