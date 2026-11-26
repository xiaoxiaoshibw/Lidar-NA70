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

    p0 = pts[idx_i]
    dirs = pts[idx_j] - p0
    norms = np.linalg.norm(dirs, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-9)
    if not np.any(valid):
        return None, None
    p0 = p0[valid]
    u = dirs[valid] / norms[valid, None]

    # Orthogonal squared distance for every (hypothesis k, point j):
    # ||(x_j - p0_k)||^2 - ((x_j - p0_k) . u_k)^2
    rel = pts[None, :, :] - p0[:, None, :]  # (K, M, 3)
    along = np.einsum("kmd,kd->km", rel, u)
    dist_sq = np.maximum(0.0, np.einsum("kmd,kmd->km", rel, rel) - along * along)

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

    # Determine initial projection axis (from proposal or SVD of candidate points).
    if init_direction is not None and np.isfinite(init_direction).all() and float(np.linalg.norm(init_direction)) > 1e-6:
        axis = _canonical_dir(np.asarray(init_direction, dtype=np.float64))
        origin = np.asarray(init_point, dtype=np.float64) if (init_point is not None and np.isfinite(init_point).all()) else sub.mean(axis=0)
    else:
        origin = sub.mean(axis=0)
        _, _, vh = np.linalg.svd(sub - origin, full_matrices=False)
        axis = _canonical_dir(vh[0])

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

    med_arr = np.empty((occupied_bins, 3), dtype=np.float64)
    w_arr = np.empty((occupied_bins,), dtype=np.float64)
    for k, (st, en) in enumerate(zip(split_starts.tolist(), split_ends.tolist())):
        cnt = en - st
        if cnt == 1:
            med_arr[k] = sorted_pts[st]
        elif cnt == 2:
            med_arr[k] = 0.5 * (sorted_pts[st] + sorted_pts[st + 1])
        else:
            med_arr[k] = np.median(sorted_pts[st:en], axis=0)
        # Cap per-bin weight at 4 so dense human clusters cannot dominate sparse rope bins.
        w_arr[k] = 4.0 if cnt > 4 else float(cnt)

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
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        best_dir = _canonical_dir(vh[0])

    # Step 3: weighted SVD polish on inlier bin medians to remove RANSAC discretization jitter.
    med_ortho = _point_line_ortho_dist(med_arr, best_pt, best_dir)
    med_in = med_ortho <= cfg.ransac_thresh_m
    med_in_count = int(med_in.sum())
    if med_in_count >= cfg.min_occupied_bins:
        m_sub = med_arr[med_in]
        m_w = w_arr[med_in]
        pt_refined = (m_sub * m_w[:, None]).sum(axis=0) / max(float(m_w.sum()), 1e-12)
        centered = (m_sub - pt_refined) * np.sqrt(m_w)[:, None]
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        dir_refined = _canonical_dir(vh[0])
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
    rms = float(np.sqrt(np.mean(ortho_in ** 2)))
    p95 = float(np.quantile(ortho_in, 0.95))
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
