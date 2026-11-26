"""Prior-free online voxel background, StaticMap, and 3D corridor protection.

This module eliminates fixed azimuth, height, and line-direction priors:
  * Initial static background is learned from the first N frames of a fixed
    sensor (self-bootstrap) or seeded from explicit background frames for A/B
    comparison.
  * Online StaticMap absorbs newly arriving stationary clutter once a wire
    track is locked and nearly stationary.
  * 3D segment corridor protection permanently shields voxels around current
    and recent line tracks in arbitrary 3D orientations so a stationary wire
    is never absorbed into the background.
  * Memory is strictly bounded (`max_background_voxels`, `max_online_cells`)
    with LRU eviction for long-running / Jetson 4 GB deployments.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .config import PlaygroundBackgroundConfig


_KEY_OFFSET = 1 << 20
_KEY_MASK = (1 << 21) - 1


@dataclass(frozen=True)
class CorridorAnchor:
    """Orientation-free 3D line segment corridor used to protect wire voxels."""
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius_m: float
    end_pad_m: float = 0.0

    @classmethod
    def from_endpoints(
        cls,
        p0,
        p1,
        radius_m: float,
        end_pad_m: float = 0.0,
    ) -> "CorridorAnchor":
        a = tuple(float(v) for v in p0)
        b = tuple(float(v) for v in p1)
        return cls(p0=a, p1=b, radius_m=float(radius_m), end_pad_m=float(end_pad_m))

    @classmethod
    def from_center_direction(
        cls,
        center_m,
        direction,
        span_m: float,
        radius_m: float,
        end_pad_m: float = 0.0,
    ) -> "CorridorAnchor":
        c = np.asarray(center_m, dtype=np.float64)
        d = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            d = d / norm
        half = max(0.5, float(span_m) * 0.5)
        return cls.from_endpoints(c - half * d, c + half * d, radius_m, end_pad_m)


def _pack_ijk(ijk: np.ndarray) -> np.ndarray:
    """Pack integer 3D voxel indices into sortable int64 keys."""
    shifted = ijk.astype(np.int64, copy=False) + _KEY_OFFSET
    # Clamp to safe 21-bit unsigned window to prevent bit-bleed on extreme outliers.
    shifted = np.clip(shifted, 0, _KEY_MASK)
    return (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]


def _pack_points(points: np.ndarray, cell_m: float) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0,), dtype=np.int64)
    ijk = np.floor(points / cell_m).astype(np.int64)
    return _pack_ijk(ijk)


def _unpack_ijk(keys: np.ndarray) -> np.ndarray:
    """Unpack int64 voxel keys back into (N, 3) integer indices."""
    k_arr = np.asarray(keys, dtype=np.int64)
    if k_arr.size == 0:
        return np.empty((0, 3), dtype=np.int64)
    i = ((k_arr >> 42) & _KEY_MASK) - _KEY_OFFSET
    j = ((k_arr >> 21) & _KEY_MASK) - _KEY_OFFSET
    k = (k_arr & _KEY_MASK) - _KEY_OFFSET
    return np.column_stack((i, j, k))


def _fast_unique_int64(keys: np.ndarray) -> np.ndarray:
    """Sorted unique int64 keys via cache-local sort+diff (~3.7x faster than np.unique hash)."""
    arr = np.asarray(keys, dtype=np.int64)
    n = arr.size
    if n <= 1:
        return arr.copy()
    s = np.sort(arr)
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s[1:] != s[:-1]
    return s[diff]


def _dilate_ijk(unique_ijk: np.ndarray, radius: int) -> np.ndarray:
    """Expand unique voxel indices by Chebyshev radius (0 -> none, 1 -> 3x3x3)."""
    if len(unique_ijk) == 0:
        return np.empty((0,), dtype=np.int64)
    if radius <= 0:
        return _fast_unique_int64(_pack_ijk(unique_ijk))
    shifted = np.clip(unique_ijk.astype(np.int64, copy=False) + _KEY_OFFSET, radius, _KEY_MASK - radius)
    base = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
    rng = range(-radius, radius + 1)
    parts = [
        base + np.int64((dx << 42) + (dy << 21) + dz)
        for dx in rng
        for dy in rng
        for dz in rng
    ]
    return _fast_unique_int64(np.concatenate(parts))


def _valid_range_mask(points: np.ndarray, min_range_m: float, max_range_m: float) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0,), dtype=bool)
    # Squared-norm comparison avoids sqrt & intermediate norm allocations while
    # naturally evaluating NaN/Inf to False.
    r2 = np.einsum("ij,ij->i", points, points)
    return (r2 >= min_range_m * min_range_m) & (r2 <= max_range_m * max_range_m)


def corridor_protect_3d(
    points: np.ndarray,
    anchors: list[CorridorAnchor] | tuple[CorridorAnchor, ...],
    *,
    assume_finite: bool = False,
) -> np.ndarray:
    """Return a boolean mask of points inside any orientation-free 3D corridor."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0 or not anchors:
        return np.zeros((len(pts) if pts.ndim == 2 else 0,), dtype=bool)
    xyz = pts[:, :3]
    if assume_finite:
        valid_idx = None
        valid_xyz = xyz
        local_mask = np.zeros(len(xyz), dtype=bool)
    else:
        finite = np.isfinite(xyz).all(axis=1)
        mask = np.zeros(len(xyz), dtype=bool)
        if not finite.any():
            return mask
        valid_idx = np.flatnonzero(finite)
        valid_xyz = xyz[valid_idx]
        local_mask = np.zeros(len(valid_xyz), dtype=bool)
    x_col = valid_xyz[:, 0]
    y_col = valid_xyz[:, 1]
    z_col = valid_xyz[:, 2]
    for anchor in anchors:
        p0 = np.asarray(anchor.p0, dtype=np.float64)
        p1 = np.asarray(anchor.p1, dtype=np.float64)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        pad = anchor.radius_m + anchor.end_pad_m
        lo0 = min(p0[0], p1[0]) - pad
        hi0 = max(p0[0], p1[0]) + pad
        lo1 = min(p0[1], p1[1]) - pad
        hi1 = max(p0[1], p1[1]) + pad
        lo2 = min(p0[2], p1[2]) - pad
        hi2 = max(p0[2], p1[2]) + pad
        in_box = (
            (x_col >= lo0) & (x_col <= hi0)
            & (y_col >= lo1) & (y_col <= hi1)
            & (z_col >= lo2) & (z_col <= hi2)
        )
        if not in_box.any():
            continue
        box_idx = np.flatnonzero(in_box)
        box_xyz = valid_xyz[box_idx]
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        diff = box_xyz - p0
        if length < 1e-6:
            d2 = np.einsum("ij,ij->i", diff, diff)
            r_lim = anchor.radius_m + anchor.end_pad_m
            local_mask[box_idx[d2 <= r_lim * r_lim]] = True
            continue
        direction = axis / length
        along = diff @ direction
        within_len = (along >= -anchor.end_pad_m) & (along <= length + anchor.end_pad_m)
        if not within_len.any():
            continue
        sub = diff[within_len]
        sub_along = along[within_len]
        perp_sq = np.einsum("ij,ij->i", sub, sub) - sub_along * sub_along
        hit = box_idx[np.flatnonzero(within_len)[perp_sq <= anchor.radius_m * anchor.radius_m]]
        local_mask[hit] = True
    if assume_finite:
        return local_mask
    mask[valid_idx] = local_mask
    return mask


class OnlineStaticMap:
    """Bounded online persistent-return map with permanent corridor protection."""

    def __init__(
        self,
        cell_m: float = 0.30,
        min_hits: int = 12,
        min_span_frames: int = 10,
        max_cells: int = 120_000,
    ):
        self.cell_m = float(cell_m)
        self.min_hits = int(min_hits)
        self.min_span_frames = int(min_span_frames)
        self.max_cells = int(max_cells)
        self.cells: OrderedDict[int, list[int]] = OrderedDict()
        self.static_cells: set[int] = set()
        self.protected_cells: set[int] = set()
        self._sorted_active_static: np.ndarray | None = None
        self._sorted_adj_keys: np.ndarray | None = None
        self._adj_cache_sig: tuple | None = None

    def reset(self) -> None:
        self.cells.clear()
        self.static_cells.clear()
        self.protected_cells.clear()
        self._sorted_active_static = None
        self._sorted_adj_keys = None
        self._adj_cache_sig = None

    def _invalidate_static_cache(self) -> None:
        self._sorted_active_static = None
        self._sorted_adj_keys = None
        self._adj_cache_sig = None

    def mark_protected(
        self,
        points: np.ndarray,
        protect_mask: np.ndarray,
        *,
        assume_finite: bool = False,
    ) -> int:
        """Permanently shield voxels touched by protected wire points."""
        if len(points) == 0 or not np.any(protect_mask):
            return 0
        xyz = np.asarray(points, dtype=np.float64)[:, :3]
        prot = np.asarray(protect_mask, dtype=bool)
        sel = prot if assume_finite else (prot & np.isfinite(xyz).all(axis=1))
        if not np.any(sel):
            return 0
        packed = _pack_points(xyz[sel], self.cell_m)
        key_iter = set(packed.tolist()) if packed.size <= 512 else _fast_unique_int64(packed).tolist()
        added = 0
        changed_static = False
        for key in key_iter:
            if key not in self.protected_cells:
                self.protected_cells.add(key)
                added += 1
            if key in self.static_cells:
                self.static_cells.discard(key)
                changed_static = True
            self.cells.pop(key, None)
        if changed_static or added > 0:
            self._invalidate_static_cache()
        return added

    def observe(
        self,
        points: np.ndarray,
        frame_index: int,
        protect_mask: np.ndarray,
        *,
        min_hits_override: int | None = None,
        min_span_frames_override: int | None = None,
        assume_finite: bool = False,
    ) -> int:
        """Record non-protected returns; promote persistent cells to static_cells."""
        if len(points) == 0:
            return 0
        xyz = np.asarray(points, dtype=np.float64)[:, :3]
        not_prot = ~np.asarray(protect_mask, dtype=bool)
        keep = not_prot if assume_finite else (not_prot & np.isfinite(xyz).all(axis=1))
        if not np.any(keep):
            return 0
        frame = int(frame_index)
        req_hits = self.min_hits if min_hits_override is None else int(min_hits_override)
        req_span = self.min_span_frames if min_span_frames_override is None else int(min_span_frames_override)
        packed = _pack_points(xyz[keep], self.cell_m)
        key_iter = set(packed.tolist()) if packed.size <= 512 else _fast_unique_int64(packed).tolist()
        promoted = 0
        cells = self.cells
        static_cells = self.static_cells
        protected_cells = self.protected_cells
        max_cells = self.max_cells
        for key in key_iter:
            if key in protected_cells:
                continue
            rec = cells.get(key)
            if rec is None:
                cells[key] = [1, frame, frame]
                if len(cells) > max_cells:
                    self._evict_one()
            else:
                if rec[2] != frame:
                    rec[0] += 1
                    rec[2] = frame
                if key not in static_cells:
                    cells.move_to_end(key)
                    if rec[0] >= req_hits and (rec[2] - rec[1]) >= req_span:
                        static_cells.add(key)
                        promoted += 1
        if promoted > 0:
            self._invalidate_static_cache()
        return promoted

    def _evict_one(self) -> None:
        """Evict oldest entry (preferring non-static cells first) to bound memory."""
        for candidate in list(self.cells.keys()):
            if candidate not in self.static_cells:
                self.cells.pop(candidate, None)
                return
        if self.cells:
            oldest, _ = self.cells.popitem(last=False)
            if oldest in self.static_cells:
                self.static_cells.discard(oldest)
                self._invalidate_static_cache()

    def suppress_mask(
        self,
        points: np.ndarray,
        protect_mask: np.ndarray,
    ) -> np.ndarray:
        """Return boolean mask of points that should be SUPPRESSED (True = drop)."""
        n = len(points)
        if n == 0 or not self.static_cells:
            return np.zeros((n,), dtype=bool)
        xyz = np.asarray(points, dtype=np.float64)[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        prot = np.asarray(protect_mask, dtype=bool)
        drop = np.zeros((n,), dtype=bool)
        check_idx = np.flatnonzero(finite & (~prot))
        if check_idx.size == 0:
            return drop
        tbl = self._sorted_active_static
        if tbl is None:
            active = self.static_cells - self.protected_cells
            if active:
                tbl = np.fromiter(active, dtype=np.int64, count=len(active))
                tbl.sort()
            else:
                tbl = np.empty((0,), dtype=np.int64)
            self._sorted_active_static = tbl
        if tbl.size == 0:
            return drop
        keys = _pack_points(xyz[check_idx], self.cell_m)
        idx = np.searchsorted(tbl, keys)
        safe = np.minimum(idx, tbl.size - 1)
        hit = (idx < tbl.size) & (tbl[safe] == keys)
        if np.any(hit):
            drop[check_idx[hit]] = True
        return drop

    def suppress(self, points: np.ndarray, protect_mask: np.ndarray) -> np.ndarray:
        drop = self.suppress_mask(points, protect_mask)
        return points[~drop]

    def adjacency_hit_mask(
        self,
        sub_leveled: np.ndarray,
        adj_cell_m: float,
        level_rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return boolean mask of leveled points horizontally adjacent to promoted static cells."""
        n = len(sub_leveled)
        if n == 0 or not self.static_cells:
            return np.zeros((n,), dtype=bool)
        rot_sig = None if level_rotation is None else tuple(round(float(v), 5) for v in np.asarray(level_rotation).ravel())
        sig = (round(float(adj_cell_m), 4), rot_sig)
        tbl = self._sorted_adj_keys
        if tbl is None or self._adj_cache_sig != sig:
            active = self.static_cells - self.protected_cells
            if not active:
                tbl = np.empty((0,), dtype=np.int64)
            else:
                act_arr = np.fromiter(active, dtype=np.int64, count=len(active))
                ijk = _unpack_ijk(act_arr)
                centers = (ijk.astype(np.float64) + 0.5) * self.cell_m
                pts = centers @ level_rotation.T if level_rotation is not None else centers
                base_adj = _fast_unique_int64(_pack_points(pts, adj_cell_m))
                ijk_u = np.clip(_unpack_ijk(base_adj) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                base_c = (ijk_u[:, 0] << 42) | (ijk_u[:, 1] << 21) | ijk_u[:, 2]
                parts = [
                    base_c + np.int64((dx << 42) + (dy << 21))
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                ]
                tbl = _fast_unique_int64(np.concatenate(parts))
            self._sorted_adj_keys = tbl
            self._adj_cache_sig = sig
        if tbl.size == 0:
            return np.zeros((n,), dtype=bool)
        keys = _pack_points(sub_leveled, adj_cell_m)
        idx = np.searchsorted(tbl, keys)
        safe = np.minimum(idx, tbl.size - 1)
        return (idx < tbl.size) & (tbl[safe] == keys)


@dataclass(frozen=True)
class ForegroundFilterStats:
    input_points: int
    in_range_points: int
    bootstrap_dropped: int
    online_static_dropped: int
    protected_points: int
    foreground_points: int
    background_ready: bool
    bootstrap_frames_observed: int
    background_voxels: int
    online_static_cells: int
    online_protected_cells: int


class OnlineVoxelBackground:
    """Self-bootstrapping hash-voxel background + OnlineStaticMap.

    Supports both:
      * Self-bootstrap: feed opening frames of a live or recorded fixed-sensor
        stream until ``cfg.bootstrap_frames`` frames are observed, with optional
        strictly causal free-space ray-traversal carving of departed elevated
        transient objects;
      * External seeding: feed frames from a separate empty-field capture (e.g.
        Session 1 frames 0..299 for strict A/B baseline comparison) and call
        ``finalize_bootstrap(is_external=True)``.
    """

    def __init__(self, cfg: PlaygroundBackgroundConfig | None = None):
        self.cfg = cfg or PlaygroundBackgroundConfig()
        self.bootstrap_frames_observed: int = 0
        self.ready: bool = False
        self._is_self_bootstrapped: bool = True
        self._bootstrap_counts: dict[int, int] = {}
        self._bootstrap_ijk: dict[int, tuple[int, int, int]] = {}
        self._raw_voxel_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._raw_active_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._dilated_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._raw_voxel_centers: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._adj_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._far_adj_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._adj_rotation: np.ndarray | None = None
        self._last_ground_offset_m: float | None = None
        self._last_ground_exclude_height_m: float = 0.40
        self._raw_voxel_count: int = 0
        self._carved_voxel_count: int = 0
        self._pending_carved: int = 0
        self._frames_since_carve_rebuild: int = 0
        self._carve_raw_indices: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_vox_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_ang_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_ranges: np.ndarray = np.empty((0,), dtype=np.float64)
        self._carve_clear_streak: np.ndarray = np.empty((0,), dtype=np.int32)
        self._carve_evicted: np.ndarray = np.empty((0,), dtype=bool)
        self.static_map = OnlineStaticMap(
            cell_m=self.cfg.online_static_cell_m,
            min_hits=self.cfg.online_static_min_hits,
            min_span_frames=self.cfg.online_static_min_span_frames,
            max_cells=self.cfg.max_online_cells,
        )

    @property
    def background_voxel_count(self) -> int:
        return self._raw_voxel_count

    @property
    def dilated_voxel_count(self) -> int:
        return int(self._dilated_keys.size)

    @property
    def carved_voxel_count(self) -> int:
        return int(self._carved_voxel_count)

    def reset(self) -> None:
        self.bootstrap_frames_observed = 0
        self.ready = False
        self._is_self_bootstrapped = True
        self._bootstrap_counts.clear()
        self._bootstrap_ijk.clear()
        self._raw_voxel_keys = np.empty((0,), dtype=np.int64)
        self._raw_active_mask = np.empty((0,), dtype=bool)
        self._dilated_keys = np.empty((0,), dtype=np.int64)
        self._raw_voxel_centers = np.empty((0, 3), dtype=np.float32)
        self._adj_keys = np.empty((0,), dtype=np.int64)
        self._far_adj_keys = np.empty((0,), dtype=np.int64)
        self._adj_rotation = None
        self._last_ground_offset_m = None
        self._last_ground_exclude_height_m = 0.40
        self._raw_voxel_count = 0
        self._carved_voxel_count = 0
        self._pending_carved = 0
        self._frames_since_carve_rebuild = 0
        self._carve_raw_indices = np.empty((0,), dtype=np.int64)
        self._carve_vox_keys = np.empty((0,), dtype=np.int64)
        self._carve_ang_keys = np.empty((0,), dtype=np.int64)
        self._carve_ranges = np.empty((0,), dtype=np.float64)
        self._carve_clear_streak = np.empty((0,), dtype=np.int32)
        self._carve_evicted = np.empty((0,), dtype=bool)
        self.static_map.reset()

    def _angular_keys_and_ranges(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute spherical angular bin keys (az_bin, el_bin) and ranges."""
        bin_deg = max(float(getattr(self.cfg, "carve_angle_bin_deg", 0.5)), 0.05)
        r = np.linalg.norm(xyz, axis=1)
        az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        horiz = np.hypot(xyz[:, 0], xyz[:, 1])
        el = np.degrees(np.arctan2(xyz[:, 2], np.maximum(horiz, 1e-6)))
        ia = np.floor((az + 180.0) / bin_deg).astype(np.int64)
        ie = np.floor((el + 90.0) / bin_deg).astype(np.int64)
        return (ia << 16) | (ie & 0xFFFF), r

    def _init_carve_index(self) -> None:
        """Index elevated self-bootstrapped voxels eligible for causal free-space carving."""
        if (
            not self._is_self_bootstrapped
            or not getattr(self.cfg, "self_bootstrap_carve_enabled", False)
            or self._raw_voxel_keys.size == 0
        ):
            self._carve_raw_indices = np.empty((0,), dtype=np.int64)
            self._carve_vox_keys = np.empty((0,), dtype=np.int64)
            self._carve_ang_keys = np.empty((0,), dtype=np.int64)
            self._carve_ranges = np.empty((0,), dtype=np.float64)
            self._carve_clear_streak = np.empty((0,), dtype=np.int32)
            self._carve_evicted = np.empty((0,), dtype=bool)
            return

        act_idx = np.flatnonzero(self._raw_active_mask)
        if act_idx.size == 0:
            return
        centers = self._raw_voxel_centers[act_idx].astype(np.float64)
        ang_keys, ranges = self._angular_keys_and_ranges(centers)
        eligible = (ranges >= self.cfg.min_range_m) & (ranges <= float(getattr(self.cfg, "carve_max_range_m", 85.0)))
        if (
            self._adj_rotation is not None
            and self._last_ground_offset_m is not None
            and np.isfinite(self._last_ground_offset_m)
        ):
            pts_l = centers @ self._adj_rotation.T
            h_g = pts_l[:, 2] + float(self._last_ground_offset_m)
            eligible = eligible & (h_g > float(getattr(self.cfg, "carve_min_ground_height_m", 0.40)))
        sel = np.flatnonzero(eligible)
        self._carve_raw_indices = act_idx[sel]
        self._carve_vox_keys = self._raw_voxel_keys[self._carve_raw_indices]
        self._carve_ang_keys = ang_keys[sel]
        self._carve_ranges = ranges[sel]
        self._carve_clear_streak = np.zeros(sel.size, dtype=np.int32)
        self._carve_evicted = np.zeros(sel.size, dtype=bool)

    def _update_freespace_carving(self, sub_xyz: np.ndarray, sub_vox_keys: np.ndarray) -> int:
        """Strictly causal free-space ray-traversal carving of departed bootstrap ghosts.

        Uses ONLY the current frame's valid LiDAR returns:
          * Any carvable voxel hit in the current frame resets its clear streak to 0;
          * Any unhit carvable voxel whose angular bin receives a return strictly
            beyond ``r_voxel + carve_margin_m`` increments its clear streak;
          * Reaching ``carve_min_passes`` evicts the ghost voxel from both the
            dilated foreground filter and horizontal background adjacency index.
        """
        if (
            not self._is_self_bootstrapped
            or not getattr(self.cfg, "self_bootstrap_carve_enabled", False)
            or self._carve_raw_indices.size == 0
            or len(sub_xyz) == 0
        ):
            return 0
        act = np.flatnonzero(~self._carve_evicted)
        if act.size == 0:
            return 0

        # 1. Reset clear streak on any carvable voxel that is still occupied in this frame.
        uniq_cur = _fast_unique_int64(sub_vox_keys)
        c_keys = self._carve_vox_keys[act]
        pos_h = np.searchsorted(uniq_cur, c_keys)
        safe_h = np.minimum(pos_h, max(0, uniq_cur.size - 1))
        hit_now = (uniq_cur.size > 0) & (pos_h < uniq_cur.size) & (uniq_cur[safe_h] == c_keys)
        if np.any(hit_now):
            self._carve_clear_streak[act[hit_now]] = 0

        # 2. For unhit carvable voxels, check if any ray in the same angular cell reached strictly behind them.
        unhit_act = act[~hit_now]
        newly_evicted = 0
        if unhit_act.size > 0:
            ak, rr = self._angular_keys_and_ranges(sub_xyz)
            order = np.argsort(ak, kind="mergesort")
            sak = ak[order]
            srr = rr[order]
            starts = np.flatnonzero(np.concatenate(([True], sak[1:] != sak[:-1])))
            u_ak = sak[starts]
            u_maxr = np.maximum.reduceat(srr, starts)

            target_ak = self._carve_ang_keys[unhit_act]
            pos_a = np.searchsorted(u_ak, target_ak)
            safe_a = np.minimum(pos_a, u_ak.size - 1)
            in_cell = (pos_a < u_ak.size) & (u_ak[safe_a] == target_ak)
            margin = float(getattr(self.cfg, "carve_margin_m", 1.5))
            beyond = in_cell & (u_maxr[safe_a] > (self._carve_ranges[unhit_act] + margin))
            if np.any(beyond):
                b_slots = unhit_act[beyond]
                self._carve_clear_streak[b_slots] += 1
                min_passes = int(getattr(self.cfg, "carve_min_passes", 5))
                evict_slots = b_slots[self._carve_clear_streak[b_slots] >= min_passes]
                if evict_slots.size > 0:
                    self._carve_evicted[evict_slots] = True
                    self._raw_active_mask[self._carve_raw_indices[evict_slots]] = False
                    newly_evicted = int(evict_slots.size)
                    self._carved_voxel_count += newly_evicted
                    self._pending_carved += newly_evicted

        self._frames_since_carve_rebuild += 1
        batch = int(getattr(self.cfg, "carve_rebuild_batch", 4))
        if self._pending_carved >= batch or (self._pending_carved > 0 and self._frames_since_carve_rebuild >= 15):
            active_keys = self._raw_voxel_keys[self._raw_active_mask]
            self._raw_voxel_count = int(active_keys.size)
            if active_keys.size > 0:
                ijk_act = _unpack_ijk(active_keys)
                self._dilated_keys = _dilate_ijk(ijk_act, self.cfg.dilate_neighbors)
            else:
                self._dilated_keys = np.empty((0,), dtype=np.int64)
            self.build_horizontal_adjacency(
                level_rotation=self._adj_rotation,
                ground_offset_m=self._last_ground_offset_m,
                ground_exclude_height_m=self._last_ground_exclude_height_m,
                _preserve_carve=True,
            )
            self._pending_carved = 0
            self._frames_since_carve_rebuild = 0
        return newly_evicted

    def observe_bootstrap(self, points: np.ndarray, *, auto_finalize: bool = True) -> bool:
        """Accumulate one frame into the bootstrap voxel background.

        Returns True once the background is ready.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
            xyz = pts[:, :3]
            valid = _valid_range_mask(xyz, self.cfg.min_range_m, self.cfg.max_range_m)
            if np.any(valid):
                keys = _fast_unique_int64(_pack_points(xyz[valid], self.cfg.voxel_size_m))
                counts = self._bootstrap_counts
                limit = self.cfg.max_background_voxels
                for key in keys.tolist():
                    prev = counts.get(key)
                    if prev is not None:
                        counts[key] = prev + 1
                    elif len(counts) < limit:
                        counts[key] = 1
        self.bootstrap_frames_observed += 1
        if auto_finalize and self.bootstrap_frames_observed >= self.cfg.bootstrap_frames:
            self.finalize_bootstrap(is_external=False)
        return self.ready

    def finalize_bootstrap(self, *, is_external: bool = False) -> int:
        """Freeze accumulated bootstrap voxels into a sorted dilated lookup table."""
        self._is_self_bootstrapped = not bool(is_external)
        self._carved_voxel_count = 0
        self._pending_carved = 0
        self._frames_since_carve_rebuild = 0
        min_hits = self.cfg.min_bootstrap_hits
        kept_keys = [k for k, hits in self._bootstrap_counts.items() if hits >= min_hits]
        if len(kept_keys) > self.cfg.max_background_voxels:
            scored = sorted(
                ((hits, k) for k, hits in self._bootstrap_counts.items() if hits >= min_hits),
                reverse=True,
            )[: self.cfg.max_background_voxels]
            kept_keys = [k for _, k in scored]
        if kept_keys:
            key_arr = _fast_unique_int64(np.asarray(kept_keys, dtype=np.int64))
            ijk_arr = _unpack_ijk(key_arr)
            self._raw_voxel_keys = key_arr
            self._raw_active_mask = np.ones(len(key_arr), dtype=bool)
            self._raw_voxel_count = len(ijk_arr)
            self._raw_voxel_centers = ((ijk_arr.astype(np.float32) + 0.5) * np.float32(self.cfg.voxel_size_m))
            self._dilated_keys = _dilate_ijk(ijk_arr, self.cfg.dilate_neighbors)
            self.build_horizontal_adjacency(level_rotation=None)
        else:
            self._raw_voxel_keys = np.empty((0,), dtype=np.int64)
            self._raw_active_mask = np.empty((0,), dtype=bool)
            self._raw_voxel_count = 0
            self._raw_voxel_centers = np.empty((0, 3), dtype=np.float32)
            self._dilated_keys = np.empty((0,), dtype=np.int64)
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_rotation = None
            self._init_carve_index()
        # Release temporary dicts to save memory on Jetson.
        self._bootstrap_counts.clear()
        self._bootstrap_ijk.clear()
        self.ready = True
        return self._raw_voxel_count

    def build_horizontal_adjacency(
        self,
        level_rotation: np.ndarray | None = None,
        *,
        ground_offset_m: float | None = None,
        ground_exclude_height_m: float = 0.40,
        _preserve_carve: bool = False,
    ) -> int:
        """Build horizontal-only 3x3 (dz=0) background adjacency index.

        When ``level_rotation`` is provided from a reliable ground plane,
        horizontal dilation never expands upward from the ground surface while
        still detecting foreground ghosts peeling off vertical walls/fences.
        A second coarser far-range table (``_far_adj_keys``) covers wider
        angular ray gaps on sparse far-range elevated walls/fences beyond
        ``far_bg_adjacent_range_m``; when ``ground_offset_m`` is known, ground
        voxels (``h <= ground_exclude_height_m``) are excluded so 3D vertical
        wall dilation never bleeds upward from flat ground.
        """
        self._last_ground_offset_m = ground_offset_m
        self._last_ground_exclude_height_m = float(ground_exclude_height_m)
        if len(self._raw_voxel_centers) == 0:
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_rotation = None
            if not _preserve_carve:
                self._init_carve_index()
            return 0
        if self._raw_active_mask.size == len(self._raw_voxel_centers):
            raw_pts = self._raw_voxel_centers[self._raw_active_mask].astype(np.float64)
        else:
            raw_pts = self._raw_voxel_centers.astype(np.float64)
        if len(raw_pts) == 0:
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_rotation = np.asarray(level_rotation, dtype=np.float64) if level_rotation is not None else None
            if not _preserve_carve:
                self._init_carve_index()
            return 0
        if level_rotation is not None:
            R = np.asarray(level_rotation, dtype=np.float64)
            pts = raw_pts @ R.T
            self._adj_rotation = R
        else:
            pts = raw_pts
            self._adj_rotation = None
        cell = self.cfg.bg_adjacent_cell_m
        base_adj = _fast_unique_int64(_pack_points(pts, cell))
        # Clamp 1 step away from 21-bit boundaries before bit-shift dilation.
        ijk_u = np.clip(_unpack_ijk(base_adj) + _KEY_OFFSET, 1, _KEY_MASK - 1)
        base_c = (ijk_u[:, 0] << 42) | (ijk_u[:, 1] << 21) | ijk_u[:, 2]
        parts = [
            base_c + np.int64((dx << 42) + (dy << 21))
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        ]
        self._adj_keys = _fast_unique_int64(np.concatenate(parts))

        # Far-range coarse structure index for sparse perimeter fences/walls.
        far_r_min = max(0.0, self.cfg.far_bg_adjacent_range_m - 2.0 * self.cfg.far_bg_adjacent_xy_cell_m)
        r2 = np.einsum("ij,ij->i", raw_pts, raw_pts)
        far_mask = r2 >= far_r_min * far_r_min
        dz_offsets = (0,)
        if level_rotation is not None and ground_offset_m is not None and np.isfinite(ground_offset_m):
            # Exclude flat ground so vertical wall gaps can be sealed cleanly with dz in (-1, 0, 1).
            far_mask = far_mask & ((pts[:, 2] + float(ground_offset_m)) > float(ground_exclude_height_m))
            dz_offsets = (-1, 0, 1)
        far_pts = pts[far_mask]
        if len(far_pts) > 0:
            inv_scale = np.array(
                [
                    1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                    1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                    1.0 / self.cfg.far_bg_adjacent_z_cell_m,
                ],
                dtype=np.float64,
            )
            f_base = _fast_unique_int64(_pack_ijk(np.floor(far_pts * inv_scale[None, :]).astype(np.int64)))
            f_ijk = np.clip(_unpack_ijk(f_base) + _KEY_OFFSET, 1, _KEY_MASK - 1)
            f_c = (f_ijk[:, 0] << 42) | (f_ijk[:, 1] << 21) | f_ijk[:, 2]
            f_parts = [
                f_c + np.int64((dx << 42) + (dy << 21) + dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in dz_offsets
            ]
            self._far_adj_keys = _fast_unique_int64(np.concatenate(f_parts))
        else:
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
        if not _preserve_carve:
            self._init_carve_index()
        return int(self._adj_keys.size)

    def background_adjacent_ratio(self, points_xyz: np.ndarray) -> float:
        """Fraction of points horizontally adjacent to static background at same height."""
        if len(points_xyz) == 0 or (self._adj_keys.size == 0 and not self.static_map.static_cells):
            return 0.0
        pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        finite = np.isfinite(pts).all(axis=1)
        if not finite.any():
            return 0.0
        raw_sub = pts[finite]
        sub = raw_sub @ self._adj_rotation.T if self._adj_rotation is not None else raw_sub
        if self._adj_keys.size > 0:
            keys = _pack_points(sub, self.cfg.bg_adjacent_cell_m)
            tbl = self._adj_keys
            idx = np.searchsorted(tbl, keys)
            safe = np.minimum(idx, tbl.size - 1)
            hit = (idx < tbl.size) & (tbl[safe] == keys)
        else:
            hit = np.zeros(len(raw_sub), dtype=bool)
        if getattr(self.cfg, "include_online_static_in_adjacency", False) and self.static_map.static_cells:
            miss_m = ~hit
            if np.any(miss_m):
                hit[miss_m] = self.static_map.adjacency_hit_mask(
                    sub[miss_m], self.cfg.bg_adjacent_cell_m, self._adj_rotation
                )
        if self._far_adj_keys.size > 0:
            r2 = np.einsum("ij,ij->i", raw_sub, raw_sub)
            far_mask = (~hit) & (r2 >= self.cfg.far_bg_adjacent_range_m * self.cfg.far_bg_adjacent_range_m)
            if np.any(far_mask):
                inv_scale = np.array(
                    [
                        1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                        1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                        1.0 / self.cfg.far_bg_adjacent_z_cell_m,
                    ],
                    dtype=np.float64,
                )
                f_keys = _pack_ijk(np.floor(sub[far_mask] * inv_scale[None, :]).astype(np.int64))
                ftbl = self._far_adj_keys
                fidx = np.searchsorted(ftbl, f_keys)
                fsafe = np.minimum(fidx, ftbl.size - 1)
                fhit = (fidx < ftbl.size) & (ftbl[fsafe] == f_keys)
                hit[far_mask] = fhit
        return float(hit.mean())

    def _in_bootstrap_mask(self, xyz: np.ndarray, *, prepacked_keys: np.ndarray | None = None) -> np.ndarray:
        if len(xyz) == 0 or self._dilated_keys.size == 0:
            return np.zeros((len(xyz),), dtype=bool)
        keys = prepacked_keys if prepacked_keys is not None else _pack_points(xyz, self.cfg.voxel_size_m)
        table = self._dilated_keys
        idx = np.searchsorted(table, keys)
        safe = np.minimum(idx, table.size - 1)
        return (idx < table.size) & (table[safe] == keys)

    def filter_frame(
        self,
        points: np.ndarray,
        frame_index: int,
        *,
        anchors: list[CorridorAnchor] | tuple[CorridorAnchor, ...] = (),
        is_locked: bool = False,
        track_speed_mps: float = 0.0,
        allow_online_learning: bool = True,
    ) -> tuple[np.ndarray, ForegroundFilterStats]:
        """Filter one frame and return (foreground_mask, stats).

        Preserves original point indices: caller indexes ``points[fg_mask]`` or
        ``ray_ids[fg_mask]`` without any renumbering.
        """
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts) if pts.ndim == 2 else 0
        if n == 0 or pts.shape[1] < 3:
            empty_mask = np.zeros((n,), dtype=bool)
            return empty_mask, ForegroundFilterStats(
                input_points=n, in_range_points=0, bootstrap_dropped=0,
                online_static_dropped=0, protected_points=0, foreground_points=0,
                background_ready=self.ready,
                bootstrap_frames_observed=self.bootstrap_frames_observed,
                background_voxels=self._raw_voxel_count,
                online_static_cells=len(self.static_map.static_cells),
                online_protected_cells=len(self.static_map.protected_cells),
            )
        xyz = pts[:, :3]
        in_range = _valid_range_mask(xyz, self.cfg.min_range_m, self.cfg.max_range_m)
        in_range_count = int(in_range.sum())
        if not self.ready:
            empty_mask = np.zeros((n,), dtype=bool)
            return empty_mask, ForegroundFilterStats(
                input_points=n, in_range_points=in_range_count, bootstrap_dropped=0,
                online_static_dropped=0, protected_points=0, foreground_points=0,
                background_ready=False,
                bootstrap_frames_observed=self.bootstrap_frames_observed,
                background_voxels=self._raw_voxel_count,
                online_static_cells=len(self.static_map.static_cells),
                online_protected_cells=len(self.static_map.protected_cells),
            )

        in_range_idx = np.flatnonzero(in_range)
        sub_xyz = xyz[in_range_idx]
        sub_vox_keys = _pack_points(sub_xyz, self.cfg.voxel_size_m)
        if allow_online_learning:
            self._update_freespace_carving(sub_xyz, sub_vox_keys)
        bg_hit = self._in_bootstrap_mask(sub_xyz, prepacked_keys=sub_vox_keys)
        after_bg_idx = in_range_idx[~bg_hit]
        after_bg_xyz = xyz[after_bg_idx]
        bootstrap_dropped = int(bg_hit.sum())

        protect = (
            corridor_protect_3d(after_bg_xyz, anchors, assume_finite=True)
            if anchors
            else np.zeros(len(after_bg_xyz), dtype=bool)
        )
        protected_count = int(protect.sum())

        if anchors and protected_count > 0:
            self.static_map.mark_protected(after_bg_xyz, protect, assume_finite=True)

        online_drop = self.static_map.suppress_mask(after_bg_xyz, protect)
        online_dropped = int(online_drop.sum())

        if allow_online_learning:
            if (
                is_locked
                and np.isfinite(track_speed_mps)
                and abs(track_speed_mps) <= self.cfg.online_static_learn_max_speed_mps
            ):
                self.static_map.observe(after_bg_xyz, frame_index, protect, assume_finite=True)
            elif ((not is_locked) and self.cfg.unlocked_static_learn_enabled) or (
                is_locked and getattr(self.cfg, "moving_static_learn_enabled", False)
            ):
                self.static_map.observe(
                    after_bg_xyz,
                    frame_index,
                    protect,
                    min_hits_override=self.cfg.unlocked_static_min_hits,
                    min_span_frames_override=self.cfg.unlocked_static_min_span_frames,
                    assume_finite=True,
                )

        fg_mask = np.zeros((n,), dtype=bool)
        fg_mask[after_bg_idx[~online_drop]] = True
        return fg_mask, ForegroundFilterStats(
            input_points=n,
            in_range_points=in_range_count,
            bootstrap_dropped=bootstrap_dropped,
            online_static_dropped=online_dropped,
            protected_points=protected_count,
            foreground_points=int(fg_mask.sum()),
            background_ready=True,
            bootstrap_frames_observed=self.bootstrap_frames_observed,
            background_voxels=self._raw_voxel_count,
            online_static_cells=len(self.static_map.static_cells),
            online_protected_cells=len(self.static_map.protected_cells),
        )
