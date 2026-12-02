"""2.5D height-density peak splitting and causal 3D velocity-compensated micro-cloud accumulation.

Core 2.5D/3D engine backing NA70 full-FOV human perception & multi-object tracking:
  1. ``adaptive_cluster_and_split``: range-adaptive voxel connectivity paired with
     bounded 2.5D height-density grid peak splitting (separates side-by-side pedestrians
     at 0.85-1.05 m spacing while protecting single fast runners via temporal correlation
     and solid non-human vehicles/bars via valley-depth & co-existence checks).
  2. ``deskew_cluster_points``: strictly causal intra-window horizontal motion deskew
     preventing 4-5 m/s sprinters from smearing past the human horizontal envelope.
  3. ``TrackMicroCloud3D``: bounded per-track causal 3D point accumulator
     (``frame <= current``, capped at <= ``max_points`` per track) aligning past
     slices into the current body frame while preserving ground-relative height ``z_rel``.
  4. ``compute_3d_human_morphology``: oriented compact 3D bounding box (``bbox_3d_leveled``),
     robust quantile dimensions (``L, W, H``), ``yaw_rad``, 4-bin vertical height profile
     (``vertical_profile_4bin``), and ``ground_contact_ratio``.
  5. Unified ``classify_size_tier_3d`` and ``check_human_envelope_3d`` guaranteeing
     zero ``pedestrian_runner + LARGE`` contradictions.

Runtime dependencies: pure NumPy + SciPy only (zero PyTorch / Open3D / ROS2).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .config import (
    SIZE_TIER_ELONGATED,
    SIZE_TIER_LARGE,
    SIZE_TIER_MEDIUM_UPRIGHT,
    SIZE_TIER_SMALL,
)

_VOXEL_KEY_OFFSET = 1 << 20
_VOXEL_KEY_MASK = (1 << 21) - 1


def _pack_voxel_keys(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    ijk = np.floor(xyz / float(voxel_m)).astype(np.int64)
    shifted = np.clip(ijk + _VOXEL_KEY_OFFSET, 0, _VOXEL_KEY_MASK)
    return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]


def fast_connected_components(n_vox: int, pairs: np.ndarray) -> tuple[int, np.ndarray]:
    """Fast union-find / CSR connected components for voxel graphs."""
    if n_vox <= 1:
        return n_vox, np.zeros(n_vox, dtype=np.int32)
    if len(pairs) == 0:
        return n_vox, np.arange(n_vox, dtype=np.int32)
    if n_vox > 1200:
        rows_adj = np.concatenate((pairs[:, 0], pairs[:, 1]))
        cols_adj = np.concatenate((pairs[:, 1], pairs[:, 0]))
        adj = csr_matrix(
            (np.ones(len(rows_adj), dtype=np.int8), (rows_adj, cols_adj)),
            shape=(n_vox, n_vox),
        )
        return connected_components(adj, directed=False)
    parent = list(range(n_vox))
    for a, b in pairs.tolist():
        ra = a
        while parent[ra] != ra:
            parent[ra] = parent[parent[ra]]
            ra = parent[ra]
        rb = b
        while parent[rb] != rb:
            parent[rb] = parent[parent[rb]]
            rb = parent[rb]
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    root_map: dict[int, int] = {}
    labels = np.empty(n_vox, dtype=np.int32)
    next_id = 0
    for i in range(n_vox):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        cid = root_map.get(r)
        if cid is None:
            cid = next_id
            root_map[r] = cid
            next_id += 1
        labels[i] = cid
    return next_id, labels


def estimate_cluster_self_velocity_xy(
    pts_lvl: np.ndarray,
    pt_times_s: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Estimate causal horizontal velocity from spatio-temporal smear inside a single cluster.

    Returns ``(vel_lvl_xy[2], abs_corr_st, detrended_span_m, est_speed_mps)``.
    """
    zero_v = np.zeros(2, dtype=np.float64)
    n = len(pts_lvl)
    if n < 6 or len(pt_times_s) != n:
        return zero_v, 0.0, 0.0, 0.0
    t = np.asarray(pt_times_s, dtype=np.float64)
    if not np.isfinite(t).all():
        return zero_v, 0.0, 0.0, 0.0
    t_span = float(t.max() - t.min())
    if t_span < 0.08:
        return zero_v, 0.0, 0.0, 0.0

    xy = pts_lvl[:, :2]
    t0 = t - float(t.mean())
    t_var = float(np.dot(t0, t0))
    if t_var <= 1e-8:
        return zero_v, 0.0, 0.0, 0.0

    mu = np.add.reduce(xy, axis=0) * (1.0 / float(n))
    dxy = xy - mu[None, :]
    # Analytical 2x2 covariance principal horizontal direction (10x faster than np.linalg.eigh)
    cxx = float(np.dot(dxy[:, 0], dxy[:, 0]))
    cyy = float(np.dot(dxy[:, 1], dxy[:, 1]))
    cxy = float(np.dot(dxy[:, 0], dxy[:, 1]))
    ang = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    s = dxy @ u
    raw_span = float(s.max() - s.min())
    if raw_span < 0.35:
        return zero_v, 0.0, raw_span, 0.0

    s_var = float(np.dot(s, s))
    if s_var <= 1e-8:
        return zero_v, 0.0, raw_span, 0.0

    cov_st = float(np.dot(s, t0))
    abs_corr = min(1.0, abs(cov_st) / math.sqrt(s_var * t_var))
    # Direct 2D OLS velocity estimate
    vx = float(np.dot(dxy[:, 0], t0)) / t_var
    vy = float(np.dot(dxy[:, 1], t0)) / t_var
    spd = math.hypot(vx, vy)
    slope = cov_st / t_var
    s_det = s - slope * t0
    det_span = float(s_det.max() - s_det.min())
    return np.array([vx, vy], dtype=np.float64), abs_corr, det_span, spd


def deskew_cluster_points_lvl(
    pts_lvl: np.ndarray,
    pt_times_s: np.ndarray,
    vel_lvl_xy: np.ndarray | None = None,
    *,
    max_dt_s: float = 1.05,
    max_speed_mps: float = 10.0,
) -> tuple[np.ndarray, bool]:
    """Causally deskew cluster leveled XY points to ``t_ref = max(pt_times_s)``, keeping Z exact.

    If ``vel_lvl_xy`` is not given, falls back to intra-cluster self-velocity ONLY when the
    cluster exhibits a clear single-body spatio-temporal smear (``|corr| >= 0.72``,
    ``detrended_span <= 1.35 m``, ``1.4 <= speed <= max_speed_mps``).
    """
    n = len(pts_lvl)
    if n < 4 or len(pt_times_s) != n:
        return pts_lvl, False
    t = np.asarray(pt_times_s, dtype=np.float64)
    if not np.isfinite(t).all():
        return pts_lvl, False
    t_max = float(t.max())
    t_min = float(t.min())
    if (t_max - t_min) < 0.06:
        return pts_lvl, False

    v_use: np.ndarray | None = None
    if vel_lvl_xy is not None:
        v_arr = np.asarray(vel_lvl_xy, dtype=np.float64).reshape(2)
        if np.isfinite(v_arr).all():
            vn = math.hypot(float(v_arr[0]), float(v_arr[1]))
            if 0.45 <= vn <= max_speed_mps:
                v_use = v_arr
            elif vn > max_speed_mps:
                v_use = v_arr * (max_speed_mps / vn)
    else:
        v_self, corr_st, det_span, spd = estimate_cluster_self_velocity_xy(pts_lvl, t)
        if corr_st >= 0.72 and det_span <= 1.35 and 1.40 <= spd <= max_speed_mps:
            v_use = v_self

    if v_use is None:
        return pts_lvl, False

    dt = np.clip(t_max - t, 0.0, float(max_dt_s))
    out = pts_lvl.copy()
    out[:, 0] = pts_lvl[:, 0] + v_use[0] * dt
    out[:, 1] = pts_lvl[:, 1] + v_use[1] * dt
    return out, True


def split_cluster_25d_peaks(
    pts_lvl: np.ndarray,
    z_rel: np.ndarray,
    pt_times_s: np.ndarray,
    *,
    cell_m: float = 0.22,
    min_span_m: float = 1.35,
    min_peak_sep_m: float = 0.70,
    min_sub_points: int = 8,
    max_cells: int = 2500,
    max_peaks: int = 4,
) -> list[np.ndarray]:
    """Attempt bounded 2.5D height-density peak splitting on an oversized foreground cluster.

    Returns a list of local index arrays (length 1 if unsplit, length >= 2 if cleanly split).
    Protects:
      * single high-speed runners (strong temporal smear correlation -> never split across time);
      * solid non-human objects (vehicles / elongated bars without an inter-person air valley);
      * single broad-shouldered pedestrians (``span <= min_span_m`` or ``peak_sep < min_peak_sep_m``).
    """
    n = len(pts_lvl)
    if n < max(24, 2 * int(min_sub_points)):
        return [np.arange(n, dtype=np.int64)]

    xy = pts_lvl[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span_xy = xy_max - xy_min
    horiz_span = float(max(span_xy[0], span_xy[1]))
    if horiz_span < float(min_span_m):
        return [np.arange(n, dtype=np.int64)]

    # 0. Flat / elongated non-human bar guard: never split low flat objects (e.g. 3.0x0.45x0.50 m bar)
    z_span_parent = float(z_rel.max() - z_rel.min()) if len(z_rel) > 0 else 0.0
    z_top_parent = float(z_rel.max()) if len(z_rel) > 0 else 0.0
    if z_top_parent < 1.05 or (z_span_parent < 0.65 and horiz_span >= 1.80 * max(z_span_parent, 0.25)):
        return [np.arange(n, dtype=np.int64)]

    # 1. Single fast-runner smear guard: never split one fast person across time!
    _, corr_st, det_span, est_spd = estimate_cluster_self_velocity_xy(pts_lvl, pt_times_s)
    if corr_st >= 0.70 and det_span <= 1.28 and est_spd >= 1.35:
        return [np.arange(n, dtype=np.int64)]

    # 2. Build bounded 2.5D grid (cell_m >= 0.20, hard memory cap <= max_cells)
    c_sz = max(0.15, float(cell_m))
    nx = int(math.floor(span_xy[0] / c_sz)) + 1
    ny = int(math.floor(span_xy[1] / c_sz)) + 1
    if nx * ny > int(max_cells):
        scale = math.sqrt(float(nx * ny) / float(max(100, int(max_cells))))
        c_sz *= scale
        nx = int(math.floor(span_xy[0] / c_sz)) + 1
        ny = int(math.floor(span_xy[1] / c_sz)) + 1
    if nx < 3 and ny < 3:
        return [np.arange(n, dtype=np.int64)]

    ix = np.clip(np.floor((xy[:, 0] - xy_min[0]) / c_sz).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - xy_min[1]) / c_sz).astype(np.int32), 0, ny - 1)

    # Accumulate 2.5D cell stats: count, z_max, mean_time
    count_grid = np.zeros((nx, ny), dtype=np.float64)
    zmax_grid = np.zeros((nx, ny), dtype=np.float64)
    tsum_grid = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(count_grid, (ix, iy), 1.0)
    np.maximum.at(zmax_grid, (ix, iy), np.clip(z_rel, 0.0, 2.5))
    np.add.at(tsum_grid, (ix, iy), pt_times_s)

    # Height-weighted 2.5D density surface
    raw_score = count_grid * (0.35 + np.clip(zmax_grid, 0.0, 2.0))

    # Fast separable 3x3 binomial smoothing [0.25, 0.5, 0.25] (pure NumPy, zero external deps)
    pad = np.pad(raw_score, 1, mode="constant", constant_values=0.0)
    tmp = 0.25 * pad[:-2, :] + 0.50 * pad[1:-1, :] + 0.25 * pad[2:, :]
    smooth = 0.25 * tmp[:, :-2] + 0.50 * tmp[:, 1:-1] + 0.25 * tmp[:, 2:]

    # 3. 3x3 local maxima detection
    spad = np.pad(smooth, 1, mode="constant", constant_values=-1.0)
    center = spad[1:-1, 1:-1]
    is_max = (center > 0.0) & (count_grid >= 1.0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            is_max &= (center >= spad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny])

    cand_ij = np.argwhere(is_max)
    if len(cand_ij) < 2:
        return [np.arange(n, dtype=np.int64)]

    # Sort peaks descending by smoothed score (deterministic tie-break by grid coords)
    cand_list = [
        (-float(smooth[r, c]), int(r), int(c))
        for r, c in cand_ij.tolist()
    ]
    cand_list.sort()

    # Keep peaks with meaningful strength and separation >= min_peak_sep_m
    top_score = -cand_list[0][0]
    min_score_keep = 0.24 * top_score
    # Stricter air-gap valley required on very large (>3.0 m) objects to protect solid vehicles
    valley_ratio_limit = 0.20 if horiz_span > 3.0 else 0.42

    def _peak_mean_time(pr: int, pc: int) -> float:
        r0, r1 = max(0, pr - 1), min(nx, pr + 2)
        c0, c1 = max(0, pc - 1), min(ny, pc + 2)
        cnt_nb = float(count_grid[r0:r1, c0:c1].sum())
        if cnt_nb <= 0.0:
            return 0.0
        return float(tsum_grid[r0:r1, c0:c1].sum()) / cnt_nb

    def _valley_ok(r0: int, c0: int, s0: float, r1: int, c1: int, s1: float) -> bool:
        steps = max(4, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 1.5)))
        ts = np.linspace(0.18, 0.82, steps)
        rs = np.clip(np.rint(r0 + ts * (r1 - r0)).astype(np.int32), 0, nx - 1)
        cs = np.clip(np.rint(c0 + ts * (c1 - c0)).astype(np.int32), 0, ny - 1)
        v_min = float(smooth[rs, cs].min())
        return v_min <= valley_ratio_limit * min(s0, s1)

    selected: list[tuple[int, int, float, float, float, float]] = []  # (r, c, x, y, score, t_mean)
    for neg_s, pr, pc in cand_list:
        sc = -neg_s
        if sc < min_score_keep:
            break
        px = float(xy_min[0] + (pr + 0.5) * c_sz)
        py = float(xy_min[1] + (pc + 0.5) * c_sz)
        pt = _peak_mean_time(pr, pc)
        ok = True
        for sr, sc_i, sx, sy, s_val, st in selected:
            if math.hypot(px - sx, py - sy) < float(min_peak_sep_m):
                ok = False
                break
            # Temporal co-existence check: never split a single moving person across time
            if abs(pt - st) > 0.24:
                ok = False
                break
            if not _valley_ok(sr, sc_i, s_val, pr, pc, sc):
                ok = False
                break
        if ok:
            selected.append((pr, pc, px, py, sc, pt))
            if len(selected) >= int(max_peaks):
                break

    if len(selected) < 2:
        return [np.arange(n, dtype=np.int64)]

    # 4. Voronoi assignment of points to validated 2.5D peaks
    peak_xy = np.array([[p[2], p[3]] for p in selected], dtype=np.float64)
    d2 = np.sum((xy[:, None, :] - peak_xy[None, :, :]) ** 2, axis=2)
    assign = np.argmin(d2, axis=1)

    # Validate resulting sub-clusters: >=2 must satisfy support & upright human verticality
    sub_groups: list[np.ndarray] = []
    valid_subs = 0
    for k_i in range(len(selected)):
        idx_k = np.flatnonzero(assign == k_i)
        if idx_k.size >= int(min_sub_points):
            z_top_k = float(z_rel[idx_k].max())
            z_span_k = float(z_top_k - z_rel[idx_k].min())
            # Require upright human-like verticality (prevents chopping low flat bars or thin fences)
            if z_top_k >= 1.05 and z_span_k >= 0.48:
                valid_subs += 1
                sub_groups.append(idx_k)
    if valid_subs < 2:
        return [np.arange(n, dtype=np.int64)]

    # Absorb any tiny unassigned tail points into nearest kept peak
    if sum(len(g) for g in sub_groups) < n:
        kept_centers = np.vstack([xy[g].mean(axis=0) for g in sub_groups])
        d2_k = np.sum((xy[:, None, :] - kept_centers[None, :, :]) ** 2, axis=2)
        a_k = np.argmin(d2_k, axis=1)
        sub_groups = [np.flatnonzero(a_k == ki) for ki in range(len(sub_groups))]
        sub_groups = [g for g in sub_groups if len(g) >= int(min_sub_points)]
        if len(sub_groups) < 2:
            return [np.arange(n, dtype=np.int64)]

    return sub_groups


def adaptive_cluster_voxels(
    sub_xyz: np.ndarray,
    *,
    voxel_m: float,
    near_radius_m: float,
    far_radius_m: float,
    near_range_m: float = 28.0,
    far_range_m: float = 48.0,
    extra_far_radius_m: float | None = None,
    extra_far_range_m: float = 65.0,
    level_rotation: np.ndarray | None = None,
    return_vox_centers: bool = False,
):
    """Voxel pre-aggregation + anisotropic range-adaptive cKDTree connected components.

    Uses tighter horizontal radius ``r_xy`` at near range (preventing side-by-side pedestrian
    merging at 0.85-1.05 m spacing), standard mid-range linkage ``far_radius_m``, and optional
    wider far-range linkage ``extra_far_radius_m`` beyond ``extra_far_range_m`` to bridge sparse
    Risley scan gaps on distant opposite-track runners, while preserving full vertical linkage.
    """
    keys = _pack_voxel_keys(sub_xyz, voxel_m)
    order = np.argsort(keys, kind="quicksort")
    sorted_keys = keys[order]
    cuts = np.flatnonzero(np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1], [True])))
    vox_counts = np.diff(cuts)
    n_vox = len(vox_counts)
    if n_vox == 0:
        empty_lbl = np.empty((0,), dtype=np.int32)
        if return_vox_centers:
            return order, cuts, vox_counts, 0, empty_lbl, sorted_keys, np.empty((0, 3), dtype=np.float64)
        return order, cuts, vox_counts, 0, empty_lbl, sorted_keys

    sorted_xyz = sub_xyz[order]
    vox_centers = np.add.reduceat(sorted_xyz, cuts[:-1], axis=0) / vox_counts[:, None]

    if n_vox == 1:
        z1 = np.zeros(1, dtype=np.int32)
        if return_vox_centers:
            return order, cuts, vox_counts, 1, z1, sorted_keys, vox_centers
        return order, cuts, vox_counts, 1, z1, sorted_keys

    r_lo = min(float(near_radius_m), float(far_radius_m))
    r_mid = max(float(near_radius_m), float(far_radius_m))
    r_hi = max(r_mid, float(extra_far_radius_m)) if extra_far_radius_m is not None else r_mid
    tree = cKDTree(vox_centers)
    pairs = tree.query_pairs(r=r_hi, output_type="ndarray")
    if len(pairs) > 0 and (r_hi - r_lo) > 1e-4:
        vox_r = np.sqrt(np.einsum("ij,ij->i", vox_centers, vox_centers))
        pa = pairs[:, 0]
        pb = pairs[:, 1]
        pair_r = np.minimum(vox_r[pa], vox_r[pb])
        denom = max(1.0, float(far_range_m) - float(near_range_m))
        alpha = np.clip((pair_r - float(near_range_m)) / denom, 0.0, 1.0)
        r_xy_lim = r_lo + alpha * (r_mid - r_lo)
        if r_hi > r_mid + 1e-4:
            beta = np.clip((pair_r - float(extra_far_range_m)) / 15.0, 0.0, 1.0)
            r_xy_lim = r_xy_lim + beta * (r_hi - r_mid)
        r_z_lim = np.maximum(r_mid, r_xy_lim)
        vox_lvl = (vox_centers @ level_rotation.T) if level_rotation is not None else vox_centers
        diff = vox_lvl[pa] - vox_lvl[pb]
        d_xy2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        d_z2 = diff[:, 2] * diff[:, 2]
        # Ellipsoidal anisotropic test: tight horizontally at near range, wider at far range
        ellip = d_xy2 / (r_xy_lim * r_xy_lim) + d_z2 / (r_z_lim * r_z_lim)
        pairs = pairs[ellip <= 1.0]

    n_comp, comp_labels = fast_connected_components(n_vox, pairs)
    if return_vox_centers:
        return order, cuts, vox_counts, n_comp, comp_labels, sorted_keys, vox_centers
    return order, cuts, vox_counts, n_comp, comp_labels, sorted_keys


@dataclass
class _MicroCloudSlice:
    max_frame: int
    rel_xy_lvl: np.ndarray     # (K, 2) causally deskewed XY relative to slice center
    z_rel: np.ndarray          # (K,) ground-relative height
    intensity_norm: np.ndarray | None
    frame_ids: np.ndarray      # (K,) strictly <= max_frame


class TrackMicroCloud3D:
    """Bounded causal per-track 3D micro-cloud accumulator (Jetson 4GB memory-safe).

    Stores strictly causal past point slices (``frame <= current_frame``) within
    ``window_frames``, deduplicated by frame index, and hard-capped at ``max_points``.
    Backed by a preallocated contiguous flat buffer (``2 * max_points`` capacity) so
    eviction and body-frame retrieval are O(1) zero-copy views with zero per-tick
    multi-slice concatenation overhead.
    """

    def __init__(self, *, window_frames: int = 15, max_points: int = 256):
        self.window_frames = max(1, int(window_frames))
        self.max_points = max(16, int(max_points))
        self._cap = self.max_points * 2
        self._buf_xy = np.empty((self._cap, 2), dtype=np.float64)
        self._buf_z = np.empty(self._cap, dtype=np.float64)
        self._buf_f = np.empty(self._cap, dtype=np.int64)
        self._buf_i: np.ndarray | None = None
        self._has_i = True
        self._head = 0
        self._tail = 0
        # Queue of (max_frame, slice_point_count) matching contiguous segments in _buf_*[head:tail]
        self._slices: deque[tuple[int, int]] = deque()
        self._last_ingested_frame: int = -10**9

    def reset(self) -> None:
        self._slices.clear()
        self._head = 0
        self._tail = 0
        self._has_i = True
        self._last_ingested_frame = -10**9

    def rotate_xy(self, delta_yaw_rad: float) -> None:
        """Rotate stored relative XY micro-cloud points in-place under a verified SE(3) ego yaw delta."""
        if not math.isfinite(float(delta_yaw_rad)) or abs(float(delta_yaw_rad)) < 1e-12:
            return
        h, t = self._head, self._tail
        if h >= t:
            return
        c = math.cos(float(delta_yaw_rad))
        s = math.sin(float(delta_yaw_rad))
        xy = self._buf_xy[h:t]
        x_old = xy[:, 0].copy()
        y_old = xy[:, 1]
        xy[:, 0] = c * x_old - s * y_old
        xy[:, 1] = s * x_old + c * y_old

    @property
    def point_count(self) -> int:
        return int(self._tail - self._head)

    def _compact_if_needed(self, incoming: int) -> None:
        if self._tail + incoming <= self._cap:
            return
        n_cur = self._tail - self._head
        if n_cur > 0 and self._head > 0:
            self._buf_xy[:n_cur] = self._buf_xy[self._head:self._tail]
            self._buf_z[:n_cur] = self._buf_z[self._head:self._tail]
            self._buf_f[:n_cur] = self._buf_f[self._head:self._tail]
            if self._buf_i is not None and self._has_i:
                self._buf_i[:n_cur] = self._buf_i[self._head:self._tail]
        self._head = 0
        self._tail = n_cur
        if self._tail + incoming > self._cap:
            new_cap = max(self._cap * 2, self._tail + incoming + 32)
            new_xy = np.empty((new_cap, 2), dtype=np.float64)
            new_z = np.empty(new_cap, dtype=np.float64)
            new_f = np.empty(new_cap, dtype=np.int64)
            if n_cur > 0:
                new_xy[:n_cur] = self._buf_xy[:n_cur]
                new_z[:n_cur] = self._buf_z[:n_cur]
                new_f[:n_cur] = self._buf_f[:n_cur]
            self._buf_xy = new_xy
            self._buf_z = new_z
            self._buf_f = new_f
            if self._buf_i is not None:
                new_i = np.empty(new_cap, dtype=np.float64)
                if n_cur > 0 and self._has_i:
                    new_i[:n_cur] = self._buf_i[:n_cur]
                self._buf_i = new_i
            self._cap = new_cap

    def add_observation(
        self,
        pts_lvl: np.ndarray,
        z_rel: np.ndarray,
        frame_ids: np.ndarray,
        point_times_s: np.ndarray,
        current_frame: int,
        *,
        vel_lvl_xy: np.ndarray | None = None,
        intensity_norm: np.ndarray | None = None,
        core_crop_center_xy: np.ndarray | None = None,
        core_crop_radius_m: float = 0.0,
    ) -> None:
        """Ingest new points strictly with ``frame_id <= current_frame`` and prune stale slices."""
        f_cur = int(current_frame)
        min_keep_f = f_cur - self.window_frames + 1

        # Handle backward frame jump gracefully (strictly causal reset of future-numbered slices)
        if f_cur < self._last_ingested_frame:
            self.reset()

        # Drop expired slices in O(1) (zero memory copy)
        while self._slices and self._slices[0][0] < min_keep_f:
            _, cnt_drop = self._slices.popleft()
            self._head += cnt_drop
        if self._head >= self._tail:
            self._head = 0
            self._tail = 0

        n = len(pts_lvl)
        if n == 0:
            return
        # Deduplicate overlapping frames from sliding windows (zero-copy fast path when entire
        # 5-frame cluster is strictly newer than _last_ingested_frame — true on ~95% of ticks!)
        if len(frame_ids) == n:
            f_min = int(np.minimum.reduce(frame_ids))
            f_max_in = int(np.maximum.reduce(frame_ids))
            if f_min > self._last_ingested_frame and f_max_in <= f_cur and f_min >= min_keep_f:
                p_new = pts_lvl
                z_new = z_rel
                f_new = frame_ids
                t_new = point_times_s if len(point_times_s) == n else np.zeros(n, dtype=np.float64)
                i_new = intensity_norm if (intensity_norm is not None and len(intensity_norm) == n) else None
                max_f = f_max_in
            else:
                mask_new = (frame_ids > self._last_ingested_frame) & (frame_ids <= f_cur) & (frame_ids >= min_keep_f)
                if not np.any(mask_new):
                    # Same-frame or synthetic single-frame update: still accept if buffer is empty
                    if self._tail > self._head:
                        return
                    mask_new = frame_ids <= f_cur
                    if not np.any(mask_new):
                        return
                p_new = pts_lvl[mask_new]
                z_new = z_rel[mask_new]
                f_new = frame_ids[mask_new]
                t_new = point_times_s[mask_new] if len(point_times_s) == n else np.zeros(len(p_new), dtype=np.float64)
                i_new = intensity_norm[mask_new] if (intensity_norm is not None and len(intensity_norm) == n) else None
                max_f = int(np.maximum.reduce(f_new))
        else:
            p_new = pts_lvl
            z_new = z_rel
            f_new = np.full(n, f_cur, dtype=np.int64)
            t_new = point_times_s if len(point_times_s) == n else np.zeros(n, dtype=np.float64)
            i_new = intensity_norm if (intensity_norm is not None and len(intensity_norm) == n) else None
            max_f = f_cur

        # Optional core crop for already-confirmed compact humans experiencing a 1-frame brush-past merge
        if core_crop_center_xy is not None and core_crop_radius_m > 0.0 and len(p_new) >= 8:
            dx_c = p_new[:, 0] - float(core_crop_center_xy[0])
            dy_c = p_new[:, 1] - float(core_crop_center_xy[1])
            in_core = (dx_c * dx_c + dy_c * dy_c) <= (core_crop_radius_m * core_crop_radius_m)
            if int(np.count_nonzero(in_core)) >= 6:
                p_new = p_new[in_core]
                z_new = z_new[in_core]
                f_new = f_new[in_core]
                t_new = t_new[in_core]
                if i_new is not None:
                    i_new = i_new[in_core]
                max_f = int(np.maximum.reduce(f_new))

        # Causally deskew slice XY directly in-place (avoids 3-col copy & np.clip dispatch overhead)
        n_new = len(p_new)
        px = p_new[:, 0]
        py = p_new[:, 1]
        if n_new >= 4:
            if vel_lvl_xy is not None:
                vx = float(vel_lvl_xy[0])
                vy = float(vel_lvl_xy[1])
                vn2 = vx * vx + vy * vy
                if vn2 >= 0.49:  # >= 0.70 m/s
                    t_max = float(np.maximum.reduce(t_new))
                    t_min = float(np.minimum.reduce(t_new))
                    t_span = t_max - t_min
                    if t_span >= 0.06:
                        if vn2 > 100.0:
                            s_v = 10.0 / math.sqrt(vn2)
                            vx *= s_v
                            vy *= s_v
                        dt_s = t_max - t_new
                        if t_span > 0.65:
                            np.minimum(dt_s, 0.65, out=dt_s)
                        px = px + vx * dt_s
                        py = py + vy * dt_s
            else:
                sx = float(np.maximum.reduce(px) - np.minimum.reduce(px))
                sy = float(np.maximum.reduce(py) - np.minimum.reduce(py))
                if max(sx, sy) >= 0.85:
                    p_dsk, dsk_ok = deskew_cluster_points_lvl(p_new, t_new, vel_lvl_xy=None)
                    if dsk_ok:
                        px = p_dsk[:, 0]
                        py = p_dsk[:, 1]

        inv_n = 1.0 / float(n_new)
        c_x = float(np.add.reduce(px)) * inv_n
        c_y = float(np.add.reduce(py)) * inv_n

        # Deterministic per-slice cap so one dense close-range tick cannot evict earlier angles
        per_slice_cap = max(32, self.max_points // 2)
        if n_new > per_slice_cap:
            step = max(1, n_new // per_slice_cap)
            px = px[::step][:per_slice_cap]
            py = py[::step][:per_slice_cap]
            z_new = z_new[::step][:per_slice_cap]
            f_new = f_new[::step][:per_slice_cap]
            if i_new is not None:
                i_new = i_new[::step][:per_slice_cap]
            n_new = len(z_new)
            max_f = int(np.maximum.reduce(f_new))

        self._last_ingested_frame = max(self._last_ingested_frame, max_f)

        self._compact_if_needed(n_new)
        t0 = self._tail
        t1 = t0 + n_new
        self._buf_xy[t0:t1, 0] = px - c_x
        self._buf_xy[t0:t1, 1] = py - c_y
        self._buf_z[t0:t1] = z_new
        self._buf_f[t0:t1] = f_new
        if i_new is not None and self._has_i:
            if self._buf_i is None:
                self._buf_i = np.empty(self._cap, dtype=np.float64)
            self._buf_i[t0:t1] = i_new
        else:
            self._has_i = False
        self._tail = t1
        self._slices.append((max_f, n_new))

        # Enforce hard total point budget <= max_points in O(1)
        while (self._tail - self._head) > self.max_points and len(self._slices) > 1:
            _, cnt_drop = self._slices.popleft()
            self._head += cnt_drop
        n_tot = self._tail - self._head
        if n_tot > self.max_points and len(self._slices) == 1:
            step = max(1, n_tot // self.max_points)
            h0, t0_s = self._head, self._tail
            sub_xy = self._buf_xy[h0:t0_s:step][: self.max_points].copy()
            sub_z = self._buf_z[h0:t0_s:step][: self.max_points].copy()
            sub_f = self._buf_f[h0:t0_s:step][: self.max_points].copy()
            nk = len(sub_z)
            self._buf_xy[:nk] = sub_xy
            self._buf_z[:nk] = sub_z
            self._buf_f[:nk] = sub_f
            if self._buf_i is not None and self._has_i:
                sub_i = self._buf_i[h0:t0_s:step][: self.max_points].copy()
                self._buf_i[:nk] = sub_i
            self._head = 0
            self._tail = nk
            self._slices[0] = (self._slices[0][0], nk)

    def get_relative_xy_z(self) -> tuple[np.ndarray, np.ndarray]:
        """Return O(1) zero-copy body-frame ``(rel_xy[N,2], z_rel[N])`` views."""
        h, t = self._head, self._tail
        if h >= t:
            return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
        return self._buf_xy[h:t], self._buf_z[h:t]

    def get_relative_points(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        """Return O(1) zero-copy body-frame ``(rel_xy[N,2], z_rel[N], intensity_norm_or_None, frame_ids[N])``."""
        h, t = self._head, self._tail
        if h >= t:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                None,
                np.empty((0,), dtype=np.int64),
            )
        i_view = self._buf_i[h:t] if (self._has_i and self._buf_i is not None) else None
        return self._buf_xy[h:t], self._buf_z[h:t], i_view, self._buf_f[h:t]

    def get_aligned_points(
        self,
        center_lvl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        """Return aligned ``(xy_lvl[N,2], z_rel[N], intensity_norm_or_None, frame_ids[N])``."""
        rel_xy, z_cat, i_cat, f_cat = self.get_relative_points()
        if len(rel_xy) == 0:
            return rel_xy, z_cat, i_cat, f_cat
        cx, cy = float(center_lvl[0]), float(center_lvl[1])
        xy_out = np.empty_like(rel_xy)
        xy_out[:, 0] = rel_xy[:, 0] + cx
        xy_out[:, 1] = rel_xy[:, 1] + cy
        return xy_out, z_cat, i_cat, f_cat


@dataclass(frozen=True)
class HumanMorphology3D:
    """Compact 3D oriented bounding box and vertical profile computed on an aligned micro-cloud."""

    yaw_rad: float
    length_m: float
    width_m: float
    body_height_robust_m: float
    z_rel_min_m: float
    z_rel_max_m: float
    ground_contact_ratio: float
    vertical_profile_4bin: tuple[float, float, float, float]
    accumulated_3d_points: int
    compact_xy_span_m: float
    volume_m3: float
    horiz_aspect: float
    bbox_3d_leveled: dict
    bbox_center_leveled_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


_Z_BINS_L_ARR = np.array([0.15, 0.60, 1.10, 1.55], dtype=np.float64)
_Z_BINS_R_ARR = np.array([0.75, 2.20], dtype=np.float64)


def compute_3d_human_morphology(
    xy_lvl: np.ndarray,
    z_rel: np.ndarray,
    center_lvl: np.ndarray,
    vel_lvl_xy: np.ndarray | None = None,
    *,
    prior_yaw_rad: float = 0.0,
    xy_is_relative: bool = False,
    build_bbox_dict: bool = True,
) -> HumanMorphology3D:
    """Compute oriented 3D bounding box, robust L/W/H, 4-bin vertical profile, and ground contact."""
    n = len(xy_lvl)
    cx, cy, cz = float(center_lvl[0]), float(center_lvl[1]), float(center_lvl[2])
    if n == 0:
        return HumanMorphology3D(
            yaw_rad=float(prior_yaw_rad),
            length_m=0.0,
            width_m=0.0,
            body_height_robust_m=0.0,
            z_rel_min_m=0.0,
            z_rel_max_m=0.0,
            ground_contact_ratio=0.0,
            vertical_profile_4bin=(0.0, 0.0, 0.0, 0.0),
            accumulated_3d_points=0,
            compact_xy_span_m=0.0,
            volume_m3=0.0,
            horiz_aspect=1.0,
            bbox_3d_leveled=(
                {
                    "center_m": [round(cx, 3), round(cy, 3), round(cz, 3)],
                    "size_lwh_m": [0.0, 0.0, 0.0],
                    "yaw_rad": round(float(prior_yaw_rad), 4),
                    "z_rel_min_m": 0.0,
                    "z_rel_max_m": 0.0,
                }
                if build_bbox_dict
                else {}
            ),
            bbox_center_leveled_m=(cx, cy, cz),
        )

    if xy_is_relative:
        rx = xy_lvl[:, 0]
        ry = xy_lvl[:, 1]
    else:
        rx = xy_lvl[:, 0] - cx
        ry = xy_lvl[:, 1] - cy

    # Determine heading yaw_rad: prefer motion direction when moving cleanly, else 2D PCA axis
    yaw = float(prior_yaw_rad)
    has_vel_yaw = False
    if vel_lvl_xy is not None:
        vx, vy = float(vel_lvl_xy[0]), float(vel_lvl_xy[1])
        if math.isfinite(vx) and math.isfinite(vy) and (vx * vx + vy * vy) >= 0.2025:
            yaw = math.atan2(vy, vx)
            has_vel_yaw = True
    if (not has_vel_yaw) and n >= 6:
        inv_nf = 1.0 / float(n)
        mx = float(np.add.reduce(rx)) * inv_nf
        my = float(np.add.reduce(ry)) * inv_nf
        dxp = rx - mx
        dyp = ry - my
        cxx = float(np.dot(dxp, dxp))
        cyy = float(np.dot(dyp, dyp))
        cxy = float(np.dot(dxp, dyp))
        tr = cxx + cyy
        disc = math.sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy))
        lam1 = 0.5 * (tr + disc)
        lam2 = max(1e-6, 0.5 * (tr - disc))
        if lam1 > 1.35 * lam2:
            yaw = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)

    c_y, s_y = math.cos(yaw), math.sin(yaw)
    u_body = rx * c_y + ry * s_y
    v_body = -rx * s_y + ry * c_y

    # Fast O(N) partition quantiles (exact bit-for-bit match to sorted index quantiles!)
    if n >= 16:
        i_lo = int(0.05 * (n - 1))
        i_hi = int(0.95 * (n - 1))
        pu = np.partition(u_body, (i_lo, i_hi))
        pv = np.partition(v_body, (i_lo, i_hi))
        u_lo, u_hi = float(pu[i_lo]), float(pu[i_hi])
        v_lo, v_hi = float(pv[i_lo]), float(pv[i_hi])
        length_m = max(0.05, (u_hi - u_lo) * 1.06)
        width_m = max(0.05, (v_hi - v_lo) * 1.06)
    else:
        u_lo, u_hi = float(np.minimum.reduce(u_body)), float(np.maximum.reduce(u_body))
        v_lo, v_hi = float(np.minimum.reduce(v_body)), float(np.maximum.reduce(v_body))
        length_m = max(0.05, u_hi - u_lo)
        width_m = max(0.05, v_hi - v_lo)

    sz_s = np.sort(z_rel)
    if n >= 12:
        z_min = float(sz_s[int(0.03 * (n - 1))])
        z_max = float(sz_s[int(0.97 * (n - 1))])
    else:
        z_min = float(sz_s[0])
        z_max = float(sz_s[-1])
    body_h = max(0.0, z_max - z_min)

    # 4-bin vertical profile via pre-allocated numpy bin edges (avoids tuple-to-array conversion)
    inv_n = 1.0 / float(n)
    k_l = np.searchsorted(sz_s, _Z_BINS_L_ARR, side="left")
    k_r = np.searchsorted(sz_s, _Z_BINS_R_ARR, side="right")
    k15, k60, k110, k155 = int(k_l[0]), int(k_l[1]), int(k_l[2]), int(k_l[3])
    k75, k220 = int(k_r[0]), int(k_r[1])
    b0 = (k60 - k15) * inv_n
    b1 = (k110 - k60) * inv_n
    b2 = (k155 - k110) * inv_n
    b3 = (k220 - k155) * inv_n
    gnd_contact = k75 * inv_n

    # Body-frame center offset adjustment
    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)
    bc_x = cx + u_mid * c_y - v_mid * s_y
    bc_y = cy + u_mid * s_y + v_mid * c_y
    bc_z = cz  # keep sensor-leveled Z consistent with center_leveled_m

    xy_max = length_m if length_m >= width_m else width_m
    xy_min = width_m if length_m >= width_m else length_m
    horiz_aspect = xy_max / (xy_min if xy_min >= 0.12 else 0.12)
    volume_m3 = length_m * width_m * (body_h if body_h >= 0.25 else 0.25)

    return HumanMorphology3D(
        yaw_rad=yaw,
        length_m=length_m,
        width_m=width_m,
        body_height_robust_m=body_h,
        z_rel_min_m=z_min,
        z_rel_max_m=z_max,
        ground_contact_ratio=gnd_contact,
        vertical_profile_4bin=(round(b0, 4), round(b1, 4), round(b2, 4), round(b3, 4)) if build_bbox_dict else (b0, b1, b2, b3),
        accumulated_3d_points=int(n),
        compact_xy_span_m=xy_max,
        volume_m3=volume_m3,
        horiz_aspect=horiz_aspect,
        bbox_3d_leveled=(
            {
                "center_m": [round(bc_x, 3), round(bc_y, 3), round(bc_z, 3)],
                "size_lwh_m": [round(length_m, 3), round(width_m, 3), round(body_h, 3)],
                "yaw_rad": round(yaw, 4),
                "z_rel_min_m": round(z_min, 3),
                "z_rel_max_m": round(z_max, 3),
            }
            if build_bbox_dict
            else {}
        ),
        bbox_center_leveled_m=(bc_x, bc_y, bc_z),
    )


def classify_size_tier_3d(
    size_lwh_m: Sequence[float] | np.ndarray,
    z_rel_max_m: float,
    *,
    ped_max_xy_span_m: float = 2.40,
    ped_max_height_m: float = 2.65,
    ped_max_volume_m3: float = 4.20,
) -> str:
    """Unified pure-geometry scale tier aligned 1-to-1 with ``check_human_envelope_3d``."""
    s0 = float(size_lwh_m[0])
    s1 = float(size_lwh_m[1])
    s2 = float(size_lwh_m[2])
    dx = s0 if (math.isfinite(s0) and s0 > 0.0) else 0.0
    dy = s1 if (math.isfinite(s1) and s1 > 0.0) else 0.0
    dz = s2 if (math.isfinite(s2) and s2 > 0.0) else 0.0
    z_top = float(z_rel_max_m) if math.isfinite(float(z_rel_max_m)) else dz

    xy_max = dx if dx >= dy else dy
    xy_min = dy if dx >= dy else dx
    max_dim = xy_max if xy_max >= dz else dz
    horiz_aspect = xy_max / (xy_min if xy_min >= 0.12 else 0.12)
    volume_m3 = dx * dy * (dz if dz >= 0.25 else 0.25)

    if max_dim < 0.75 and dz < 0.90:
        return SIZE_TIER_SMALL
    if horiz_aspect >= 2.8 and xy_max >= 1.25 and dz <= 0.65 * xy_max:
        return SIZE_TIER_ELONGATED
    if (
        xy_max > ped_max_xy_span_m
        or z_top > ped_max_height_m
        or dz > 2.50
        or volume_m3 > ped_max_volume_m3
    ):
        return SIZE_TIER_LARGE
    if 0.65 <= dz <= 2.50 and xy_max <= ped_max_xy_span_m and z_top <= ped_max_height_m:
        return SIZE_TIER_MEDIUM_UPRIGHT
    if dz < 0.65 and xy_max < 1.20:
        return SIZE_TIER_SMALL
    return SIZE_TIER_MEDIUM_UPRIGHT


def check_human_envelope_3d(
    size_lwh_m: Sequence[float] | np.ndarray,
    z_rel_min_m: float,
    z_rel_max_m: float,
    *,
    effective_height_m: float | None = None,
    size_tier: str | None = None,
    ped_max_xy_span_m: float = 2.40,
    ped_max_height_m: float = 2.65,
    ped_max_volume_m3: float = 4.20,
    ped_min_height_m: float = 0.50,
    clipped_min_height_m: float = 0.26,
    allow_clipped_upper_body: bool = False,
    confirmed_human_memory: bool = False,
) -> bool:
    """Unified human geometric envelope check guaranteed consistent with ``classify_size_tier_3d``.

    Guarantees ZERO ``pedestrian_runner + LARGE`` (or ``ELONGATED``) contradictions.
    """
    s0 = float(size_lwh_m[0])
    s1 = float(size_lwh_m[1])
    s2 = float(size_lwh_m[2])
    dx = s0 if (math.isfinite(s0) and s0 > 0.0) else 0.0
    dy = s1 if (math.isfinite(s1) and s1 > 0.0) else 0.0
    dz = s2 if (math.isfinite(s2) and s2 > 0.0) else 0.0
    z_min = float(z_rel_min_m) if math.isfinite(float(z_rel_min_m)) else 0.0
    z_top = float(z_rel_max_m) if math.isfinite(float(z_rel_max_m)) else dz
    eff_h = float(effective_height_m) if (effective_height_m is not None and math.isfinite(float(effective_height_m))) else dz

    tier = size_tier or classify_size_tier_3d(
        (dx, dy, dz if dz >= eff_h else eff_h),
        z_top,
        ped_max_xy_span_m=ped_max_xy_span_m,
        ped_max_height_m=ped_max_height_m,
        ped_max_volume_m3=ped_max_volume_m3,
    )
    if tier in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED):
        return False

    xy_max = dx if dx >= dy else dy
    volume_m3 = dx * dy * (dz if dz >= 0.25 else 0.25)
    if (
        xy_max > ped_max_xy_span_m
        or z_top > ped_max_height_m
        or dz > 2.50
        or volume_m3 > ped_max_volume_m3
    ):
        return False

    # Reject high hovering small objects (e.g., 0.35 m ball/drone at z=1.6-2.0 m)
    if (not confirmed_human_memory) and z_min > 1.45 and eff_h < ped_min_height_m:
        return False

    # Height criterion: accumulated 3D height >= min_height OR confirmed human memory (handles FOV-clipped close/far views)
    if eff_h >= ped_min_height_m:
        return True
    # FOV/parapet-clipped upper-torso/head+shoulders human (only when caller verifies strong GBDT human & open-space motion)
    if (
        allow_clipped_upper_body
        and eff_h >= clipped_min_height_m
        and z_min <= 1.45
        and 1.25 <= z_top <= 1.98
        and xy_max <= 1.15
    ):
        return True
    if confirmed_human_memory and xy_max <= 1.85 and z_top <= 2.35 and eff_h >= 0.04:
        return True
    return False


__all__ = [
    "HumanMorphology3D",
    "TrackMicroCloud3D",
    "adaptive_cluster_voxels",
    "check_human_envelope_3d",
    "classify_size_tier_3d",
    "compute_3d_human_morphology",
    "deskew_cluster_points_lvl",
    "estimate_cluster_self_velocity_xy",
    "fast_connected_components",
    "split_cluster_25d_peaks",
]
