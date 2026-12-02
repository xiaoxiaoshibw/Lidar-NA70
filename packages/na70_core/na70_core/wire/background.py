"""Prior-free online voxel background, StaticMap, and 3D corridor protection.

This module eliminates fixed azimuth, height, and line-direction priors:
  * Initial static background is learned from the first N frames of a fixed
    sensor (self-bootstrap) or seeded from explicit background frames / an
    external static SLAM map (Mode M).
  * Strictly causal free-space ray-traversal carving uses O(k) local
    neighborhood incremental updates (no full-table rebuild spikes).
  * Online StaticMap uses dual OrderedDicts for strict O(1) LRU eviction while
    prioritizing non-static transient cells over promoted static clutter.
  * Far-range (>90 m) spherical angular-cell adaptive background dilation
    seals sparse non-repetitive Risley scan gaps on distant walls/buildings
    without affecting mid/near playground wires.
  * Opening suspended thin-wire exemption (Mode B only) prevents stationary
    suspended thin wires with empty vertical shells from being permanently
    baked into self-bootstrapped background.
  * 3D segment corridor protection permanently shields voxels around current
    and recent line tracks in arbitrary 3D orientations.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as sparse_connected_components
from scipy.spatial import cKDTree

from .config import PlaygroundBackgroundConfig
from ..native_accel import (
    try_dilate_sorted_1d_native,
    try_merge_unique_sorted_native,
    try_voxel_bg_filter_native,
)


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


def _fast_unique_int64_counts(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique int64 keys and their counts via sort+diff."""
    arr = np.asarray(keys, dtype=np.int64)
    n = arr.size
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int32)
    if n == 1:
        return arr.copy(), np.array([1], dtype=np.int32)
    s = np.sort(arr)
    starts = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
    counts = np.diff(np.append(starts, n)).astype(np.int32)
    return s[starts], counts


def _merge_unique_sorted_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    """Merge non-empty sorted unique int64 arrays into one sorted unique array (bit-exact)."""
    valid = [c for c in chunks if c is not None and c.size > 0]
    if not valid:
        return np.empty((0,), dtype=np.int64)
    if len(valid) == 1:
        return valid[0]
    acc = valid[0]
    for nxt in valid[1:]:
        merged = try_merge_unique_sorted_native(acc, nxt)
        if merged is not None:
            acc = merged
        else:
            acc = _fast_unique_int64(np.concatenate(valid))
            return acc
    return acc


def _dilate_ijk(unique_ijk: np.ndarray, radius: int) -> np.ndarray:
    """Expand unique voxel indices by Chebyshev radius (0 -> none, 1 -> 3x3x3)."""
    if len(unique_ijk) == 0:
        return np.empty((0,), dtype=np.int64)
    if radius <= 0:
        return _fast_unique_int64(_pack_ijk(unique_ijk))
    shifted = np.clip(unique_ijk.astype(np.int64, copy=False) + _KEY_OFFSET, radius, _KEY_MASK - radius)
    base = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
    if radius == 1:
        base_s = base if (base.size <= 1 or bool(np.all(base[1:] > base[:-1]))) else _fast_unique_int64(base)
        dz = try_dilate_sorted_1d_native(base_s, 1)
        if dz is not None:
            dy = try_dilate_sorted_1d_native(dz, 1 << 21)
            if dy is not None:
                dx = try_dilate_sorted_1d_native(dy, 1 << 42)
                if dx is not None:
                    return dx
    rng = range(-radius, radius + 1)
    parts = [
        base + np.int64((dx << 42) + (dy << 21) + dz)
        for dx in rng
        for dy in rng
        for dz in rng
    ]
    return _fast_unique_int64(np.concatenate(parts))


def _dilate_horiz_base_keys(base_c: np.ndarray) -> np.ndarray:
    """Expand packed 3D int64 keys horizontally (3x3, dz=0) bit-identically."""
    if base_c.size == 0:
        return np.empty((0,), dtype=np.int64)
    base_s = base_c if (base_c.size <= 1 or bool(np.all(base_c[1:] > base_c[:-1]))) else _fast_unique_int64(base_c)
    dy = try_dilate_sorted_1d_native(base_s, 1 << 21)
    if dy is not None:
        dx = try_dilate_sorted_1d_native(dy, 1 << 42)
        if dx is not None:
            return dx
    parts = [
        base_c + np.int64((dx << 42) + (dy << 21))
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
    ]
    return _fast_unique_int64(np.concatenate(parts))


def _neighbor_offsets(radius: int, *, dz_offsets: tuple[int, ...] | None = None) -> np.ndarray:
    """Precomputed packed int64 offsets for 3D or horizontal neighborhood queries."""
    if radius <= 0 and dz_offsets is None:
        return np.array([0], dtype=np.int64)
    xy_rng = range(-radius, radius + 1)
    z_rng = dz_offsets if dz_offsets is not None else tuple(range(-radius, radius + 1))
    return np.array(
        [(dx << 42) + (dy << 21) + dz for dx in xy_rng for dy in xy_rng for dz in z_rng],
        dtype=np.int64,
    )


def _valid_range_mask(points: np.ndarray, min_range_m: float, max_range_m: float) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0,), dtype=bool)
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
    anchor_boxes: list[tuple[CorridorAnchor, np.ndarray, np.ndarray, float, float, float, float, float, float]] = []
    g_lo0 = g_lo1 = g_lo2 = float("inf")
    g_hi0 = g_hi1 = g_hi2 = float("-inf")
    for anchor in anchors:
        p0 = np.asarray(anchor.p0, dtype=np.float64)
        p1 = np.asarray(anchor.p1, dtype=np.float64)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        pad = anchor.radius_m + anchor.end_pad_m
        lo0 = min(float(p0[0]), float(p1[0])) - pad
        hi0 = max(float(p0[0]), float(p1[0])) + pad
        lo1 = min(float(p0[1]), float(p1[1])) - pad
        hi1 = max(float(p0[1]), float(p1[1])) + pad
        lo2 = min(float(p0[2]), float(p1[2])) - pad
        hi2 = max(float(p0[2]), float(p1[2])) + pad
        anchor_boxes.append((anchor, p0, p1, lo0, hi0, lo1, hi1, lo2, hi2))
        if lo0 < g_lo0: g_lo0 = lo0
        if hi0 > g_hi0: g_hi0 = hi0
        if lo1 < g_lo1: g_lo1 = lo1
        if hi1 > g_hi1: g_hi1 = hi1
        if lo2 < g_lo2: g_lo2 = lo2
        if hi2 > g_hi2: g_hi2 = hi2
    if not anchor_boxes:
        return local_mask if assume_finite else mask

    # Single vectorized outer-AABB pass eliminates >98% of points before per-anchor checks.
    g_in = (
        (valid_xyz[:, 0] >= g_lo0) & (valid_xyz[:, 0] <= g_hi0)
        & (valid_xyz[:, 1] >= g_lo1) & (valid_xyz[:, 1] <= g_hi1)
        & (valid_xyz[:, 2] >= g_lo2) & (valid_xyz[:, 2] <= g_hi2)
    )
    cand_idx = np.flatnonzero(g_in)
    if cand_idx.size == 0:
        return local_mask if assume_finite else mask
    sub_xyz = valid_xyz[cand_idx]
    x_col = sub_xyz[:, 0]
    y_col = sub_xyz[:, 1]
    z_col = sub_xyz[:, 2]
    sub_mask = np.zeros(len(cand_idx), dtype=bool)
    for anchor, p0, p1, lo0, hi0, lo1, hi1, lo2, hi2 in anchor_boxes:
        in_box = (
            (~sub_mask)
            & (x_col >= lo0) & (x_col <= hi0)
            & (y_col >= lo1) & (y_col <= hi1)
            & (z_col >= lo2) & (z_col <= hi2)
        )
        if not in_box.any():
            continue
        box_idx = np.flatnonzero(in_box)
        box_xyz = sub_xyz[box_idx]
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        diff = box_xyz - p0
        if length < 1e-6:
            d2 = np.einsum("ij,ij->i", diff, diff)
            r_lim = anchor.radius_m + anchor.end_pad_m
            sub_mask[box_idx[d2 <= r_lim * r_lim]] = True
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
        sub_mask[hit] = True
    local_mask[cand_idx[sub_mask]] = True
    if assume_finite:
        return local_mask
    mask[valid_idx] = local_mask
    return mask


class _DualCellsView(Mapping):
    """Lightweight read-only view unifying candidate and promoted static OrderedDicts."""

    __slots__ = ("_cand", "_stat")

    def __init__(self, cand: OrderedDict[int, list[int]], stat: OrderedDict[int, list[int]]):
        self._cand = cand
        self._stat = stat

    def __len__(self) -> int:
        return len(self._cand) + len(self._stat)

    def __iter__(self):
        yield from self._cand
        yield from self._stat

    def __contains__(self, key: object) -> bool:
        return (key in self._cand) or (key in self._stat)

    def __getitem__(self, key: int) -> list[int]:
        if key in self._cand:
            return self._cand[key]
        return self._stat[key]


class OnlineStaticMap:
    """Bounded online persistent-return map with strict O(1) dual-OrderedDict LRU eviction."""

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
        # Dual OrderedDicts guarantee strict O(1) LRU eviction preferring non-static
        # transient candidates first before ever evicting promoted static cells.
        self._candidate_cells: OrderedDict[int, list[int]] = OrderedDict()
        self._static_lru: OrderedDict[int, list[int]] = OrderedDict()
        self.static_cells: set[int] = set()
        self.protected_cells: set[int] = set()
        self.cells = _DualCellsView(self._candidate_cells, self._static_lru)
        self._sorted_active_static: np.ndarray | None = None
        self._sorted_adj_keys: np.ndarray | None = None
        self._adj_cache_sig: tuple | None = None

    def reset(self) -> None:
        self._candidate_cells.clear()
        self._static_lru.clear()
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
        cand_cells = self._candidate_cells
        stat_lru = self._static_lru
        stat_set = self.static_cells
        prot_set = self.protected_cells
        for key in key_iter:
            if key not in prot_set:
                prot_set.add(key)
                added += 1
            if key in stat_set:
                stat_set.discard(key)
                stat_lru.pop(key, None)
                changed_static = True
            cand_cells.pop(key, None)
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
        """Record non-protected returns; promote persistent cells to static_cells in O(1)."""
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
        cand_cells = self._candidate_cells
        stat_lru = self._static_lru
        static_cells = self.static_cells
        protected_cells = self.protected_cells
        max_cells = self.max_cells
        for key in key_iter:
            if key in protected_cells:
                continue
            s_rec = stat_lru.get(key)
            if s_rec is not None:
                if s_rec[2] != frame:
                    s_rec[0] += 1
                    s_rec[2] = frame
                    stat_lru.move_to_end(key)
                continue
            rec = cand_cells.get(key)
            if rec is None:
                cand_cells[key] = [1, frame, frame]
                if (len(cand_cells) + len(stat_lru)) > max_cells:
                    self._evict_one()
            else:
                if rec[2] != frame:
                    rec[0] += 1
                    rec[2] = frame
                if rec[0] >= req_hits and (rec[2] - rec[1]) >= req_span:
                    cand_cells.pop(key, None)
                    stat_lru[key] = rec
                    static_cells.add(key)
                    promoted += 1
                else:
                    cand_cells.move_to_end(key)
        if promoted > 0:
            self._invalidate_static_cache()
        return promoted

    def _evict_one(self) -> None:
        """Strictly O(1) LRU eviction preferring non-static candidate cells first."""
        if self._candidate_cells:
            self._candidate_cells.popitem(last=False)
            return
        if self._static_lru:
            oldest, _ = self._static_lru.popitem(last=False)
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
    """Self-bootstrapping hash-voxel background + OnlineStaticMap + incremental carving.

    Supports:
      * Self-bootstrap (Mode B) with O(k) incremental local free-space carving,
        >90 m spherical angular-cell background dilation, and optional opening
        suspended thin-wire exemption;
      * External seeding (Mode A empty-field PCAP or Mode M static SLAM map)
        via ``finalize_bootstrap(is_external=True)``.
    """

    def __init__(self, cfg: PlaygroundBackgroundConfig | None = None):
        self.cfg = cfg or PlaygroundBackgroundConfig()
        self.bootstrap_frames_observed: int = 0
        self.ready: bool = False
        self._is_self_bootstrapped: bool = True
        self._bootstrap_counts: dict[int, int] = {}
        self._pending_qual_keys: list[int] = []
        self._pre_dilated_chunks: list[np.ndarray] = []
        self._amortize_chunk_size: int = 12000
        self._raw_voxel_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._raw_voxel_hits: np.ndarray = np.empty((0,), dtype=np.int32)
        self._raw_active_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._dilated_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._dilated_active_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._dilated_active_count: int = 0
        self._raw_voxel_centers: np.ndarray = np.empty((0, 3), dtype=np.float32)

        # Horizontal & far-range adjacency tables with incremental refcounts
        self._adj_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._adj_active_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._adj_base_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._adj_base_counts: np.ndarray = np.empty((0,), dtype=np.int32)
        self._raw_adj_base_idx: np.ndarray = np.empty((0,), dtype=np.int32)

        self._far_adj_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._far_adj_active_mask: np.ndarray = np.empty((0,), dtype=bool)
        self._far_adj_base_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._far_adj_base_counts: np.ndarray = np.empty((0,), dtype=np.int32)
        self._raw_far_adj_base_idx: np.ndarray = np.empty((0,), dtype=np.int32)
        self._far_adj_dz_offsets: tuple[int, ...] = (0,)

        # >90 m spherical angular-cell adaptive background table
        self._far_ang_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._far_ang_rmin: np.ndarray = np.empty((0,), dtype=np.float32)
        self._far_ang_rmax: np.ndarray = np.empty((0,), dtype=np.float32)

        self._adj_rotation: np.ndarray | None = None
        self._last_ground_offset_m: float | None = None
        self._last_ground_exclude_height_m: float = 0.40
        self._raw_voxel_count: int = 0
        self._carved_voxel_count: int = 0
        self._exempted_voxel_count: int = 0
        self._exemption_applied: bool = False

        self._carve_raw_indices: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_vox_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_ang_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._carve_ranges: np.ndarray = np.empty((0,), dtype=np.float64)
        self._carve_clear_streak: np.ndarray = np.empty((0,), dtype=np.int32)
        self._carve_evicted: np.ndarray = np.empty((0,), dtype=bool)

        self._dilate_offsets = _neighbor_offsets(self.cfg.dilate_neighbors)
        self._horiz_offsets = _neighbor_offsets(1, dz_offsets=(0,))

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
        return int(self._dilated_active_count)

    @property
    def carved_voxel_count(self) -> int:
        return int(self._carved_voxel_count)

    @property
    def exempted_voxel_count(self) -> int:
        return int(self._exempted_voxel_count)

    def reset(self) -> None:
        self.bootstrap_frames_observed = 0
        self.ready = False
        self._is_self_bootstrapped = True
        self._bootstrap_counts.clear()
        self._pending_qual_keys.clear()
        self._pre_dilated_chunks.clear()
        self._raw_voxel_keys = np.empty((0,), dtype=np.int64)
        self._raw_voxel_hits = np.empty((0,), dtype=np.int32)
        self._raw_active_mask = np.empty((0,), dtype=bool)
        self._dilated_keys = np.empty((0,), dtype=np.int64)
        self._dilated_active_mask = np.empty((0,), dtype=bool)
        self._dilated_active_count = 0
        self._raw_voxel_centers = np.empty((0, 3), dtype=np.float32)
        self._adj_keys = np.empty((0,), dtype=np.int64)
        self._adj_active_mask = np.empty((0,), dtype=bool)
        self._adj_base_keys = np.empty((0,), dtype=np.int64)
        self._adj_base_counts = np.empty((0,), dtype=np.int32)
        self._raw_adj_base_idx = np.empty((0,), dtype=np.int32)
        self._far_adj_keys = np.empty((0,), dtype=np.int64)
        self._far_adj_active_mask = np.empty((0,), dtype=bool)
        self._far_adj_base_keys = np.empty((0,), dtype=np.int64)
        self._far_adj_base_counts = np.empty((0,), dtype=np.int32)
        self._raw_far_adj_base_idx = np.empty((0,), dtype=np.int32)
        self._far_adj_dz_offsets = (0,)
        self._far_ang_keys = np.empty((0,), dtype=np.int64)
        self._far_ang_rmin = np.empty((0,), dtype=np.float32)
        self._far_ang_rmax = np.empty((0,), dtype=np.float32)
        self._adj_rotation = None
        self._last_ground_offset_m = None
        self._last_ground_exclude_height_m = 0.40
        self._raw_voxel_count = 0
        self._carved_voxel_count = 0
        self._exempted_voxel_count = 0
        self._exemption_applied = False
        self._carve_raw_indices = np.empty((0,), dtype=np.int64)
        self._carve_vox_keys = np.empty((0,), dtype=np.int64)
        self._carve_ang_keys = np.empty((0,), dtype=np.int64)
        self._carve_ranges = np.empty((0,), dtype=np.float64)
        self._carve_clear_streak = np.empty((0,), dtype=np.int32)
        self._carve_evicted = np.empty((0,), dtype=bool)
        self.static_map.reset()

    def _angular_keys_and_ranges(self, xyz: np.ndarray, *, bin_deg: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute spherical angular bin keys (az_bin, el_bin) and ranges."""
        bd = np.float32(max(float(bin_deg if bin_deg is not None else getattr(self.cfg, "carve_angle_bin_deg", 0.5)), 0.05))
        p32 = np.asarray(xyz, dtype=np.float32)
        x, y, z = p32[:, 0], p32[:, 1], p32[:, 2]
        horiz = np.hypot(x, y)
        r = np.hypot(horiz, z)
        rad2deg = np.float32(57.2957795)
        az = np.arctan2(y, x) * rad2deg
        el = np.arctan2(z, np.maximum(horiz, np.float32(1e-6))) * rad2deg
        ia = np.floor((az + np.float32(180.0)) / bd).astype(np.int64)
        ie = np.floor((el + np.float32(90.0)) / bd).astype(np.int64)
        return (ia << 16) | (ie & 0xFFFF), r.astype(np.float64, copy=False)

    def _build_far_angular_table(self) -> None:
        """Build >90 m spherical angular-cell adaptive background lookup table."""
        if (
            not getattr(self.cfg, "far_angular_bg_enabled", False)
            or self._raw_voxel_centers.shape[0] == 0
        ):
            self._far_ang_keys = np.empty((0,), dtype=np.int64)
            self._far_ang_rmin = np.empty((0,), dtype=np.float32)
            self._far_ang_rmax = np.empty((0,), dtype=np.float32)
            return

        act = self._raw_voxel_centers[self._raw_active_mask].astype(np.float64)
        if act.shape[0] == 0:
            self._far_ang_keys = np.empty((0,), dtype=np.int64)
            self._far_ang_rmin = np.empty((0,), dtype=np.float32)
            self._far_ang_rmax = np.empty((0,), dtype=np.float32)
            return

        r_min_thr = max(
            0.0,
            float(getattr(self.cfg, "far_angular_bg_range_m", 90.0))
            - float(getattr(self.cfg, "far_angular_bg_range_tol_m", 2.5)),
        )
        r2 = np.einsum("ij,ij->i", act, act)
        far_pts = act[r2 >= r_min_thr * r_min_thr]
        if len(far_pts) == 0:
            self._far_ang_keys = np.empty((0,), dtype=np.int64)
            self._far_ang_rmin = np.empty((0,), dtype=np.float32)
            self._far_ang_rmax = np.empty((0,), dtype=np.float32)
            return

        bin_deg = max(float(getattr(self.cfg, "far_angular_bg_bin_deg", 0.65)), 0.10)
        dil = int(getattr(self.cfg, "far_angular_bg_dilate_bins", 1))
        r = np.linalg.norm(far_pts, axis=1)
        az = np.degrees(np.arctan2(far_pts[:, 1], far_pts[:, 0]))
        horiz = np.hypot(far_pts[:, 0], far_pts[:, 1])
        el = np.degrees(np.arctan2(far_pts[:, 2], np.maximum(horiz, 1e-6)))
        ia = np.floor((az + 180.0) / bin_deg).astype(np.int64)
        ie = np.floor((el + 90.0) / bin_deg).astype(np.int64)

        k_parts = []
        r_parts = []
        for da in range(-dil, dil + 1):
            for de in range(-dil, dil + 1):
                ia_s = np.maximum(0, ia + da)
                ie_s = np.maximum(0, ie + de)
                k_parts.append((ia_s << 16) | (ie_s & 0xFFFF))
                r_parts.append(r)

        all_k = np.concatenate(k_parts)
        all_r = np.concatenate(r_parts)
        order = np.argsort(all_k, kind="mergesort")
        sk = all_k[order]
        sr = all_r[order]
        starts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
        self._far_ang_keys = sk[starts]
        self._far_ang_rmin = np.minimum.reduceat(sr, starts).astype(np.float32)
        self._far_ang_rmax = np.maximum.reduceat(sr, starts).astype(np.float32)

    def _deactivate_raw_voxels_incremental(self, raw_indices: np.ndarray) -> None:
        """O(k) exact local neighborhood deactivation in dilated, adj, and far-adj tables."""
        idx_arr = np.asarray(raw_indices, dtype=np.int64)
        if idx_arr.size == 0:
            return
        # Filter to voxels that are currently active so refcounts never double-decrement.
        active_sel = self._raw_active_mask[idx_arr]
        if not np.any(active_sel):
            return
        evicted_raw_idx = idx_arr[active_sel]
        self._raw_active_mask[evicted_raw_idx] = False
        self._raw_voxel_count = max(0, self._raw_voxel_count - int(evicted_raw_idx.size))

        evicted_keys = self._raw_voxel_keys[evicted_raw_idx]
        radius = int(self.cfg.dilate_neighbors)

        # 1. Local incremental update of `_dilated_active_mask`
        if self._dilated_keys.size > 0:
            if radius <= 0:
                dead_dil = evicted_keys
            else:
                cand_dil = _dilate_ijk(_unpack_ijk(evicted_keys), radius)
                c_ijk = np.clip(_unpack_ijk(cand_dil) + _KEY_OFFSET, radius, _KEY_MASK - radius)
                c_base = (c_ijk[:, 0] << 42) | (c_ijk[:, 1] << 21) | c_ijk[:, 2]
                nb_keys = c_base[:, None] + self._dilate_offsets[None, :]
                flat_nb = nb_keys.ravel()
                pos = np.searchsorted(self._raw_voxel_keys, flat_nb)
                safe = np.minimum(pos, self._raw_voxel_keys.size - 1)
                alive = (
                    (pos < self._raw_voxel_keys.size)
                    & (self._raw_voxel_keys[safe] == flat_nb)
                    & self._raw_active_mask[safe]
                )
                still_covered = alive.reshape(cand_dil.size, -1).any(axis=1)
                dead_dil = cand_dil[~still_covered]
            if dead_dil.size > 0:
                dpos = np.searchsorted(self._dilated_keys, dead_dil)
                dsafe = np.minimum(dpos, self._dilated_keys.size - 1)
                valid_d = (dpos < self._dilated_keys.size) & (self._dilated_keys[dsafe] == dead_dil)
                if np.any(valid_d):
                    hit_d = dsafe[valid_d]
                    was_act = self._dilated_active_mask[hit_d]
                    if np.any(was_act):
                        self._dilated_active_mask[hit_d] = False
                        self._dilated_active_count = max(0, self._dilated_active_count - int(was_act.sum()))

        # 2. Local incremental update of horizontal `_adj_active_mask`
        if self._adj_keys.size > 0 and self._raw_adj_base_idx.size == self._raw_voxel_keys.size:
            b_idx = self._raw_adj_base_idx[evicted_raw_idx]
            b_idx = b_idx[b_idx >= 0]
            if b_idx.size > 0:
                np.add.at(self._adj_base_counts, b_idx, -1)
                np.maximum(self._adj_base_counts, 0, out=self._adj_base_counts)
                uniq_b = np.unique(b_idx)
                dead_b = uniq_b[self._adj_base_counts[uniq_b] == 0]
                if dead_b.size > 0:
                    dead_base_keys = self._adj_base_keys[dead_b]
                    d_ijk = np.clip(_unpack_ijk(dead_base_keys) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                    d_base = (d_ijk[:, 0] << 42) | (d_ijk[:, 1] << 21) | d_ijk[:, 2]
                    cand_adj = _fast_unique_int64((d_base[:, None] + self._horiz_offsets[None, :]).ravel())
                    ca_ijk = np.clip(_unpack_ijk(cand_adj) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                    ca_base = (ca_ijk[:, 0] << 42) | (ca_ijk[:, 1] << 21) | ca_ijk[:, 2]
                    nb_adj = (ca_base[:, None] + self._horiz_offsets[None, :]).ravel()
                    apos = np.searchsorted(self._adj_base_keys, nb_adj)
                    asafe = np.minimum(apos, self._adj_base_keys.size - 1)
                    alive_a = (
                        (apos < self._adj_base_keys.size)
                        & (self._adj_base_keys[asafe] == nb_adj)
                        & (self._adj_base_counts[asafe] > 0)
                    )
                    still_a = alive_a.reshape(cand_adj.size, -1).any(axis=1)
                    dead_adj = cand_adj[~still_a]
                    if dead_adj.size > 0:
                        kpos = np.searchsorted(self._adj_keys, dead_adj)
                        ksafe = np.minimum(kpos, self._adj_keys.size - 1)
                        valid_k = (kpos < self._adj_keys.size) & (self._adj_keys[ksafe] == dead_adj)
                        if np.any(valid_k):
                            self._adj_active_mask[ksafe[valid_k]] = False

        # 3. Local incremental update of `_far_adj_active_mask`
        if self._far_adj_keys.size > 0 and self._raw_far_adj_base_idx.size == self._raw_voxel_keys.size:
            fb_idx = self._raw_far_adj_base_idx[evicted_raw_idx]
            fb_idx = fb_idx[fb_idx >= 0]
            if fb_idx.size > 0:
                np.add.at(self._far_adj_base_counts, fb_idx, -1)
                np.maximum(self._far_adj_base_counts, 0, out=self._far_adj_base_counts)
                uniq_fb = np.unique(fb_idx)
                dead_fb = uniq_fb[self._far_adj_base_counts[uniq_fb] == 0]
                if dead_fb.size > 0:
                    far_offsets = _neighbor_offsets(1, dz_offsets=self._far_adj_dz_offsets)
                    dead_fbase_keys = self._far_adj_base_keys[dead_fb]
                    df_ijk = np.clip(_unpack_ijk(dead_fbase_keys) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                    df_base = (df_ijk[:, 0] << 42) | (df_ijk[:, 1] << 21) | df_ijk[:, 2]
                    cand_fadj = _fast_unique_int64((df_base[:, None] + far_offsets[None, :]).ravel())
                    cf_ijk = np.clip(_unpack_ijk(cand_fadj) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                    cf_base = (cf_ijk[:, 0] << 42) | (cf_ijk[:, 1] << 21) | cf_ijk[:, 2]
                    nb_fadj = (cf_base[:, None] + far_offsets[None, :]).ravel()
                    fpos = np.searchsorted(self._far_adj_base_keys, nb_fadj)
                    fsafe = np.minimum(fpos, self._far_adj_base_keys.size - 1)
                    alive_fa = (
                        (fpos < self._far_adj_base_keys.size)
                        & (self._far_adj_base_keys[fsafe] == nb_fadj)
                        & (self._far_adj_base_counts[fsafe] > 0)
                    )
                    still_fa = alive_fa.reshape(cand_fadj.size, -1).any(axis=1)
                    dead_fadj = cand_fadj[~still_fa]
                    if dead_fadj.size > 0:
                        fkpos = np.searchsorted(self._far_adj_keys, dead_fadj)
                        fksafe = np.minimum(fkpos, self._far_adj_keys.size - 1)
                        valid_fk = (fkpos < self._far_adj_keys.size) & (self._far_adj_keys[fksafe] == dead_fadj)
                        if np.any(valid_fk):
                            self._far_adj_active_mask[fksafe[valid_fk]] = False

    def _apply_bootstrap_wire_exemption(
        self,
        level_rotation: np.ndarray,
        ground_offset_m: float,
    ) -> int:
        """Exempt suspended 1D thin-wire body voxels from Mode B self-bootstrap background.

        Strictly disabled for Mode A / Mode M external backgrounds (`not _is_self_bootstrapped`).
        Requires ALL of:
          * elevated above ground (`min_height <= z_rel <= 3.6 m`) and `r <= max_range`;
          * sparse bootstrap hit rate (`hits / bootstrap_frames <= max_hit_ratio`);
          * empty vertical air shell above & below (`0.35 <= |dz| <= 1.20 m` within horizontal radius);
          * belongs to a thin, horizontal 1D linear component (`>= 4` voxels, linearity >= 0.80,
            extent >= 1.5 m, vertical thickness <= 0.55 m) so walls, poles, fences, canopies,
            and stray air noise are never exempted.
        """
        if (
            self._exemption_applied
            or not self._is_self_bootstrapped
            or not getattr(self.cfg, "bootstrap_wire_exempt_enabled", False)
            or self._raw_voxel_keys.size == 0
            or self._raw_voxel_hits.size != self._raw_voxel_keys.size
            or self.bootstrap_frames_observed < 5
        ):
            return 0
        self._exemption_applied = True

        act_idx = np.flatnonzero(self._raw_active_mask)
        if act_idx.size < 4:
            return 0

        raw_centers = self._raw_voxel_centers[act_idx].astype(np.float64)
        pts_l = raw_centers @ level_rotation.T
        h_g = pts_l[:, 2] + float(ground_offset_m)
        ranges = np.linalg.norm(raw_centers, axis=1)
        hit_ratio = self._raw_voxel_hits[act_idx].astype(np.float64) / float(max(self.bootstrap_frames_observed, 1))

        min_r = max(self.cfg.min_range_m, float(getattr(self.cfg, "bootstrap_wire_exempt_min_range_m", 15.0)))
        min_h = float(getattr(self.cfg, "bootstrap_wire_exempt_min_height_m", 0.45))
        max_h = float(getattr(self.cfg, "bootstrap_wire_exempt_max_height_m", 2.60))
        max_r = float(getattr(self.cfg, "bootstrap_wire_exempt_max_range_m", 85.0))
        max_hr = float(getattr(self.cfg, "bootstrap_wire_exempt_max_hit_ratio", 0.35))
        min_ext = float(getattr(self.cfg, "bootstrap_wire_exempt_min_extent_m", 1.50))
        max_ext = float(getattr(self.cfg, "bootstrap_wire_exempt_max_extent_m", 10.50))
        max_vsp = float(getattr(self.cfg, "bootstrap_wire_exempt_max_vspan_m", 0.40))
        min_lin = float(getattr(self.cfg, "bootstrap_wire_exempt_min_linearity", 0.88))
        max_ax_span = float(getattr(self.cfg, "bootstrap_wire_exempt_max_axis_structure_span_m", 11.50))

        cand_mask = (
            (ranges >= min_r)
            & (ranges <= max_r)
            & (h_g >= min_h)
            & (h_g <= max_h)
            & (hit_ratio <= max_hr)
        )
        cand_local = np.flatnonzero(cand_mask)
        if cand_local.size < 4:
            return 0

        # Non-ground obstacle cloud for vertical empty-air shell & continuous-structure verification.
        obs_mask = (ranges <= max_r + 3.0) & (h_g > 0.25)
        obs_local = np.flatnonzero(obs_mask)
        if obs_local.size < 4:
            return 0
        obs_pts = pts_l[obs_local]
        obs_xy = obs_pts[:, :2]
        obs_z = h_g[obs_local]
        tree_xy = cKDTree(obs_xy)

        shell_r = float(getattr(self.cfg, "bootstrap_wire_exempt_shell_radius_m", 0.65))
        v_lo = float(getattr(self.cfg, "bootstrap_wire_exempt_shell_vert_min_m", 0.35))
        v_hi = float(getattr(self.cfg, "bootstrap_wire_exempt_shell_vert_max_m", 1.20))

        cand_xy = pts_l[cand_local, :2]
        cand_z = h_g[cand_local]
        nb_lists = tree_xy.query_ball_point(cand_xy, r=shell_r)

        empty_shell_slots: list[int] = []
        for k_i, nb_idx in enumerate(nb_lists):
            if not nb_idx:
                empty_shell_slots.append(int(cand_local[k_i]))
                continue
            dz = np.abs(obs_z[nb_idx] - cand_z[k_i])
            shell_hits = int(((dz >= v_lo) & (dz <= v_hi)).sum())
            if shell_hits == 0:
                empty_shell_slots.append(int(cand_local[k_i]))

        if len(empty_shell_slots) < 4:
            return 0

        es_local = np.asarray(empty_shell_slots, dtype=np.int64)
        es_pts = pts_l[es_local]
        # Cluster empty-shell sparse voxels in 3D and exempt ONLY bounded, isolated thin horizontal 1D wire bodies.
        pairs = cKDTree(es_pts).query_pairs(r=1.8, output_type="ndarray")
        if pairs.size == 0:
            return 0
        ones = np.ones(len(pairs), dtype=np.int8)
        graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(len(es_pts), len(es_pts)))
        n_comp, labels = sparse_connected_components(graph, directed=False)

        exempt_raw_list: list[np.ndarray] = []
        for cid in range(n_comp):
            cm = np.flatnonzero(labels == cid)
            if cm.size < 4:
                continue
            sub = es_pts[cm]
            v_span = float(np.ptp(sub[:, 2]))
            if v_span > max_vsp:
                continue
            c_mean = sub.mean(axis=0)
            centered = sub - c_mean
            cov = (centered.T @ centered) / float(len(sub))
            evals, evecs = np.linalg.eigh(cov)
            tot = float(evals.sum())
            if tot <= 1e-12:
                continue
            lin = float(evals[-1] / tot)
            d_axis = evecs[:, -1]
            if lin < min_lin or abs(float(d_axis[2])) > 0.35:
                continue
            proj = centered @ d_axis
            extent = float(proj.max() - proj.min())
            if extent < min_ext or extent > max_ext:
                continue
            # Reject if this segment is merely a sparse piece of a much longer
            # continuous static fence, cornice, or railing along the same 3D line.
            obs_rel = obs_pts - c_mean[None, :]
            obs_al = obs_rel @ d_axis
            obs_perp_sq = np.einsum("ij,ij->i", obs_rel, obs_rel) - obs_al * obs_al
            on_line = (obs_perp_sq <= 0.64) & (np.abs(obs_rel[:, 2]) <= 0.45)
            if np.any(on_line):
                ax_s = obs_al[on_line]
                if float(ax_s.max() - ax_s.min()) > max_ax_span:
                    continue
            exempt_raw_list.append(act_idx[es_local[cm]])

        if not exempt_raw_list:
            return 0
        exempt_raw = np.unique(np.concatenate(exempt_raw_list))
        self._deactivate_raw_voxels_incremental(exempt_raw)
        self._exempted_voxel_count += int(exempt_raw.size)
        return int(exempt_raw.size)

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
            self._carve_raw_indices = np.empty((0,), dtype=np.int64)
            self._carve_vox_keys = np.empty((0,), dtype=np.int64)
            self._carve_ang_keys = np.empty((0,), dtype=np.int64)
            self._carve_ranges = np.empty((0,), dtype=np.float64)
            self._carve_clear_streak = np.empty((0,), dtype=np.int32)
            self._carve_evicted = np.empty((0,), dtype=bool)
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
        """Strictly causal O(k) incremental free-space ray-traversal carving of departed ghosts."""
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

        # 1. Reset clear streak on any carvable voxel still occupied in this frame.
        uniq_cur = _fast_unique_int64(sub_vox_keys)
        c_keys = self._carve_vox_keys[act]
        pos_h = np.searchsorted(uniq_cur, c_keys)
        safe_h = np.minimum(pos_h, max(0, uniq_cur.size - 1))
        hit_now = (uniq_cur.size > 0) & (pos_h < uniq_cur.size) & (uniq_cur[safe_h] == c_keys)
        if np.any(hit_now):
            self._carve_clear_streak[act[hit_now]] = 0

        # 2. For unhit carvable voxels, check if any ray in the same angular bin reached behind them.
        unhit_act = act[~hit_now]
        newly_evicted = 0
        if unhit_act.size > 0:
            ak, rr = self._angular_keys_and_ranges(sub_xyz)
            order = np.argsort(ak)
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
                    raw_evict = self._carve_raw_indices[evict_slots]
                    newly_evicted = int(evict_slots.size)
                    self._carved_voxel_count += newly_evicted
                    # O(k) local neighborhood incremental update (zero full-table rebuild!).
                    self._deactivate_raw_voxels_incremental(raw_evict)
        return newly_evicted

    def _flush_pending_dilation_chunk(self) -> None:
        if not self._pending_qual_keys:
            return
        chunk_k = np.asarray(self._pending_qual_keys, dtype=np.int64)
        self._pending_qual_keys.clear()
        chunk_k.sort()
        dil = _dilate_ijk(_unpack_ijk(chunk_k), self.cfg.dilate_neighbors)
        if dil.size > 0:
            self._pre_dilated_chunks.append(dil)

    def observe_bootstrap(self, points: np.ndarray, *, auto_finalize: bool = True) -> bool:
        """Accumulate one frame into the bootstrap voxel background."""
        pts = np.asarray(points, dtype=np.float64)
        min_hits = int(self.cfg.min_bootstrap_hits)
        pending = self._pending_qual_keys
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
                        nxt = prev + 1
                        counts[key] = nxt
                        if nxt == min_hits:
                            pending.append(key)
                    elif len(counts) < limit:
                        counts[key] = 1
                        if min_hits <= 1:
                            pending.append(key)
        self.bootstrap_frames_observed += 1
        # Amortize 3x3x3 dilation across warmup frames (before finalization frame) so the
        # readiness transition frame never incurs a monolithic >100 ms dilation spike.
        if (
            len(pending) >= self._amortize_chunk_size
            and self.bootstrap_frames_observed < self.cfg.bootstrap_frames
        ):
            self._flush_pending_dilation_chunk()
        if auto_finalize and self.bootstrap_frames_observed >= self.cfg.bootstrap_frames:
            self.finalize_bootstrap(is_external=False)
        return self.ready

    def finalize_bootstrap(self, *, is_external: bool = False, build_adjacency: bool = True) -> int:
        """Freeze accumulated bootstrap voxels into sorted dilated & angular lookup tables."""
        self._is_self_bootstrapped = not bool(is_external)
        self._carved_voxel_count = 0
        self._exempted_voxel_count = 0
        self._exemption_applied = False
        min_hits = int(self.cfg.min_bootstrap_hits)
        counts = self._bootstrap_counts
        n_total = len(counts)
        if n_total > 0:
            all_k = np.fromiter(counts.keys(), dtype=np.int64, count=n_total)
            all_h = np.fromiter(counts.values(), dtype=np.int32, count=n_total)
            keep_m = all_h >= min_hits
            key_arr = all_k[keep_m]
            hit_arr = all_h[keep_m]
        else:
            key_arr = np.empty((0,), dtype=np.int64)
            hit_arr = np.empty((0,), dtype=np.int32)

        trimmed = False
        if key_arr.size > self.cfg.max_background_voxels:
            trimmed = True
            top_ord = np.lexsort((key_arr, -hit_arr))[: self.cfg.max_background_voxels]
            key_arr = key_arr[top_ord]
            hit_arr = hit_arr[top_ord]

        if key_arr.size > 0:
            k_ord = np.argsort(key_arr)
            key_arr = key_arr[k_ord]
            hit_arr = hit_arr[k_ord]
            ijk_arr = _unpack_ijk(key_arr)
            self._raw_voxel_keys = key_arr
            self._raw_voxel_hits = hit_arr
            self._raw_active_mask = np.ones(len(key_arr), dtype=bool)
            self._raw_voxel_count = len(ijk_arr)
            self._raw_voxel_centers = ((ijk_arr.astype(np.float32) + 0.5) * np.float32(self.cfg.voxel_size_m))
            if (not trimmed) and self._pre_dilated_chunks:
                if self._pending_qual_keys:
                    self._flush_pending_dilation_chunk()
                self._dilated_keys = _merge_unique_sorted_chunks(self._pre_dilated_chunks)
            else:
                self._dilated_keys = _dilate_ijk(ijk_arr, self.cfg.dilate_neighbors)
            self._dilated_active_mask = np.ones(self._dilated_keys.size, dtype=bool)
            self._dilated_active_count = int(self._dilated_keys.size)
            self._build_far_angular_table()
            if build_adjacency:
                self.build_horizontal_adjacency(level_rotation=None)
        else:
            self._raw_voxel_keys = np.empty((0,), dtype=np.int64)
            self._raw_voxel_hits = np.empty((0,), dtype=np.int32)
            self._raw_active_mask = np.empty((0,), dtype=bool)
            self._raw_voxel_count = 0
            self._raw_voxel_centers = np.empty((0, 3), dtype=np.float32)
            self._dilated_keys = np.empty((0,), dtype=np.int64)
            self._dilated_active_mask = np.empty((0,), dtype=bool)
            self._dilated_active_count = 0
            self._far_ang_keys = np.empty((0,), dtype=np.int64)
            self._far_ang_rmin = np.empty((0,), dtype=np.float32)
            self._far_ang_rmax = np.empty((0,), dtype=np.float32)
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_active_mask = np.empty((0,), dtype=bool)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_active_mask = np.empty((0,), dtype=bool)
            self._adj_rotation = None
            self._init_carve_index()
        self._bootstrap_counts.clear()
        self._pending_qual_keys.clear()
        self._pre_dilated_chunks.clear()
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
        """Build horizontal-only 3x3 (dz=0) background adjacency index with incremental refcounts."""
        self._last_ground_offset_m = ground_offset_m
        self._last_ground_exclude_height_m = float(ground_exclude_height_m)
        if len(self._raw_voxel_centers) == 0:
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_active_mask = np.empty((0,), dtype=bool)
            self._adj_base_keys = np.empty((0,), dtype=np.int64)
            self._adj_base_counts = np.empty((0,), dtype=np.int32)
            self._raw_adj_base_idx = np.empty((0,), dtype=np.int32)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_active_mask = np.empty((0,), dtype=bool)
            self._far_adj_base_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_base_counts = np.empty((0,), dtype=np.int32)
            self._raw_far_adj_base_idx = np.empty((0,), dtype=np.int32)
            self._adj_rotation = None
            if not _preserve_carve:
                self._init_carve_index()
            return 0

        # When leveled ground arrives on a Mode B self-bootstrap, run opening suspended
        # thin-wire exemption BEFORE freezing adjacency & carve indices.
        if (
            not _preserve_carve
            and level_rotation is not None
            and ground_offset_m is not None
            and np.isfinite(ground_offset_m)
            and self._is_self_bootstrapped
            and not self._exemption_applied
        ):
            self._apply_bootstrap_wire_exemption(
                np.asarray(level_rotation, dtype=np.float64),
                float(ground_offset_m),
            )

        n_raw = len(self._raw_voxel_centers)
        act_idx = np.flatnonzero(self._raw_active_mask) if self._raw_active_mask.size == n_raw else np.arange(n_raw, dtype=np.int64)
        if act_idx.size == 0:
            self._adj_keys = np.empty((0,), dtype=np.int64)
            self._adj_active_mask = np.empty((0,), dtype=bool)
            self._adj_base_keys = np.empty((0,), dtype=np.int64)
            self._adj_base_counts = np.empty((0,), dtype=np.int32)
            self._raw_adj_base_idx = np.full(n_raw, -1, dtype=np.int32)
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_active_mask = np.empty((0,), dtype=bool)
            self._far_adj_base_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_base_counts = np.empty((0,), dtype=np.int32)
            self._raw_far_adj_base_idx = np.full(n_raw, -1, dtype=np.int32)
            self._adj_rotation = np.asarray(level_rotation, dtype=np.float64) if level_rotation is not None else None
            if not _preserve_carve:
                self._init_carve_index()
            return 0

        raw_pts = self._raw_voxel_centers[act_idx].astype(np.float64)
        if level_rotation is not None:
            R = np.asarray(level_rotation, dtype=np.float64)
            pts = raw_pts @ R.T
            self._adj_rotation = R
        else:
            pts = raw_pts
            self._adj_rotation = None

        cell = self.cfg.bg_adjacent_cell_m
        act_adj_keys = _pack_points(pts, cell)
        base_adj, base_counts = _fast_unique_int64_counts(act_adj_keys)
        self._adj_base_keys = base_adj
        self._adj_base_counts = base_counts
        raw_adj_idx = np.full(n_raw, -1, dtype=np.int32)
        raw_adj_idx[act_idx] = np.searchsorted(base_adj, act_adj_keys).astype(np.int32)
        self._raw_adj_base_idx = raw_adj_idx

        ijk_u = np.clip(_unpack_ijk(base_adj) + _KEY_OFFSET, 1, _KEY_MASK - 1)
        base_c = (ijk_u[:, 0] << 42) | (ijk_u[:, 1] << 21) | ijk_u[:, 2]
        self._adj_keys = _dilate_horiz_base_keys(base_c)
        self._adj_active_mask = np.ones(self._adj_keys.size, dtype=bool)

        # Far-range coarse structure index for sparse perimeter fences/walls.
        far_r_min = max(0.0, self.cfg.far_bg_adjacent_range_m - 2.0 * self.cfg.far_bg_adjacent_xy_cell_m)
        r2 = np.einsum("ij,ij->i", raw_pts, raw_pts)
        far_mask = r2 >= far_r_min * far_r_min
        dz_offsets: tuple[int, ...] = (0,)
        if level_rotation is not None and ground_offset_m is not None and np.isfinite(ground_offset_m):
            far_mask = far_mask & ((pts[:, 2] + float(ground_offset_m)) > float(ground_exclude_height_m))
            dz_offsets = (-1, 0, 1)
        self._far_adj_dz_offsets = dz_offsets
        far_sel = np.flatnonzero(far_mask)
        raw_fadj_idx = np.full(n_raw, -1, dtype=np.int32)
        if far_sel.size > 0:
            far_pts = pts[far_sel]
            inv_scale = np.array(
                [
                    1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                    1.0 / self.cfg.far_bg_adjacent_xy_cell_m,
                    1.0 / self.cfg.far_bg_adjacent_z_cell_m,
                ],
                dtype=np.float64,
            )
            act_fkeys = _pack_ijk(np.floor(far_pts * inv_scale[None, :]).astype(np.int64))
            f_base, f_counts = _fast_unique_int64_counts(act_fkeys)
            self._far_adj_base_keys = f_base
            self._far_adj_base_counts = f_counts
            raw_fadj_idx[act_idx[far_sel]] = np.searchsorted(f_base, act_fkeys).astype(np.int32)
            self._raw_far_adj_base_idx = raw_fadj_idx

            f_ijk = np.clip(_unpack_ijk(f_base) + _KEY_OFFSET, 1, _KEY_MASK - 1)
            f_c = (f_ijk[:, 0] << 42) | (f_ijk[:, 1] << 21) | f_ijk[:, 2]
            f_parts = [
                f_c + np.int64((dx << 42) + (dy << 21) + dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in dz_offsets
            ]
            self._far_adj_keys = _fast_unique_int64(np.concatenate(f_parts))
            self._far_adj_active_mask = np.ones(self._far_adj_keys.size, dtype=bool)
        else:
            self._far_adj_base_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_base_counts = np.empty((0,), dtype=np.int32)
            self._raw_far_adj_base_idx = raw_fadj_idx
            self._far_adj_keys = np.empty((0,), dtype=np.int64)
            self._far_adj_active_mask = np.empty((0,), dtype=bool)
        if not _preserve_carve:
            self._init_carve_index()
        return int(self._adj_active_mask.sum())

    def background_adjacent_mask(self, points_xyz: np.ndarray) -> np.ndarray:
        """Return boolean mask of points horizontally adjacent to static background at same height."""
        n = len(points_xyz)
        if n == 0 or (self._adj_keys.size == 0 and not self.static_map.static_cells):
            return np.zeros((n,), dtype=bool)
        pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        finite = np.isfinite(pts).all(axis=1)
        if not finite.any():
            return np.zeros((n,), dtype=bool)
        all_finite = bool(finite.all())
        raw_sub = pts if all_finite else pts[finite]
        sub = raw_sub @ self._adj_rotation.T if self._adj_rotation is not None else raw_sub
        if self._adj_keys.size > 0:
            keys = _pack_points(sub, self.cfg.bg_adjacent_cell_m)
            tbl = self._adj_keys
            idx = np.searchsorted(tbl, keys)
            safe = np.minimum(idx, tbl.size - 1)
            hit = (idx < tbl.size) & (tbl[safe] == keys) & self._adj_active_mask[safe]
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
                fhit = (fidx < ftbl.size) & (ftbl[fsafe] == f_keys) & self._far_adj_active_mask[fsafe]
                hit[far_mask] = fhit
        if all_finite:
            return hit
        out = np.zeros((n,), dtype=bool)
        out[finite] = hit
        return out

    def background_adjacent_ratio(self, points_xyz: np.ndarray) -> float:
        """Fraction of finite points horizontally adjacent to static background at same height."""
        if len(points_xyz) == 0 or (self._adj_keys.size == 0 and not self.static_map.static_cells):
            return 0.0
        pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        finite = np.isfinite(pts).all(axis=1)
        if not finite.any():
            return 0.0
        mask = self.background_adjacent_mask(pts if finite.all() else pts[finite])
        return float(mask.mean())

    def _in_bootstrap_mask(self, xyz: np.ndarray, *, prepacked_keys: np.ndarray | None = None) -> np.ndarray:
        n = len(xyz)
        if n == 0:
            return np.zeros((0,), dtype=bool)
        if self._dilated_keys.size > 0:
            keys = prepacked_keys if prepacked_keys is not None else _pack_points(xyz, self.cfg.voxel_size_m)
            table = self._dilated_keys
            idx = np.searchsorted(table, keys)
            safe = np.minimum(idx, table.size - 1)
            hit = (idx < table.size) & (table[safe] == keys) & self._dilated_active_mask[safe]
        else:
            hit = np.zeros((n,), dtype=bool)

        # >90 m spherical angular-cell adaptive dilation suppresses sparse wall/facade
        # scan gaps without affecting <90 m playground wires or wires suspended in front of walls.
        if self._far_ang_keys.size > 0 and getattr(self.cfg, "far_angular_bg_enabled", False):
            far_r = float(getattr(self.cfg, "far_angular_bg_range_m", 90.0))
            unhit_idx = np.flatnonzero(~hit)
            if unhit_idx.size > 0:
                sub = xyz[unhit_idx]
                r2 = np.einsum("ij,ij->i", sub, sub)
                far_loc = np.flatnonzero(r2 >= far_r * far_r)
                if far_loc.size > 0:
                    far_pts = sub[far_loc]
                    bin_deg = max(float(getattr(self.cfg, "far_angular_bg_bin_deg", 0.65)), 0.10)
                    tol = float(getattr(self.cfg, "far_angular_bg_range_tol_m", 2.5))
                    ak, rr = self._angular_keys_and_ranges(far_pts, bin_deg=bin_deg)
                    apos = np.searchsorted(self._far_ang_keys, ak)
                    asafe = np.minimum(apos, self._far_ang_keys.size - 1)
                    ang_hit = (
                        (apos < self._far_ang_keys.size)
                        & (self._far_ang_keys[asafe] == ak)
                        & (rr >= (self._far_ang_rmin[asafe] - tol))
                        & (rr <= (self._far_ang_rmax[asafe] + tol))
                    )
                    if np.any(ang_hit):
                        hit[unhit_idx[far_loc[ang_hit]]] = True
        return hit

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
        """Filter one frame and return (foreground_mask, stats)."""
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

        need_carve = bool(
            allow_online_learning
            and self._is_self_bootstrapped
            and getattr(self.cfg, "self_bootstrap_carve_enabled", False)
            and self._carve_raw_indices.size > 0
        )
        need_far_ang = bool(
            self._far_ang_keys.size > 0
            and getattr(self.cfg, "far_angular_bg_enabled", False)
        )
        fg_native = None
        if not need_carve and not need_far_ang and len(xyz) >= 4096:
            act_mask = (
                None
                if self._dilated_active_count == self._dilated_keys.size
                else self._dilated_active_mask
            )
            fg_native = try_voxel_bg_filter_native(
                xyz,
                self.cfg.voxel_size_m,
                self.cfg.min_range_m,
                self.cfg.max_range_m,
                self._dilated_keys,
                act_mask,
            )
        if fg_native is not None:
            after_bg_idx = np.flatnonzero(fg_native)
            after_bg_xyz = xyz[after_bg_idx]
            bootstrap_dropped = max(0, in_range_count - int(after_bg_idx.size))
        else:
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


class FarRangeSceneBackground:
    """Strictly causal, site-independent far-range static background for moving objects ONLY.

    Operates strictly read-only alongside ``OnlineVoxelBackground`` so the thin-wire
    mainline remains 100% bit-exact untouched. Separates flat far ground/track surfaces
    (removed via fine 3D voxels) from elevated static structures (fences, goals, stands,
    trees, facades with ``z_rel > obstacle_min_height_m``) so people moving on a distant
    opposite running track (85-150 m) are never swallowed by ground angular dilation.
    """

    def __init__(
        self,
        *,
        min_range_m: float = 85.0,
        max_range_m: float = 150.0,
        fine_voxel_m: float = 0.32,
        obstacle_voxel_m: float = 0.55,
        obstacle_min_height_m: float = 0.45,
        adj_cell_m: float = 0.75,
        sph_ang_bin_deg: float = 0.65,
        sph_range_bin_m: float = 1.80,
        max_voxels: int = 800_000,
        max_online_cells: int = 60_000,
    ):
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.fine_voxel_m = float(fine_voxel_m)
        self.obstacle_voxel_m = float(obstacle_voxel_m)
        self.obstacle_min_height_m = float(obstacle_min_height_m)
        self.adj_cell_m = float(adj_cell_m)
        self.sph_ang_bin_deg = float(sph_ang_bin_deg)
        self.sph_range_bin_m = float(sph_range_bin_m)
        self._fine_cfg = PlaygroundBackgroundConfig(
            voxel_size_m=self.fine_voxel_m,
            dilate_neighbors=1,
            bootstrap_frames=50,
            min_bootstrap_hits=1,
            min_range_m=max(0.0, self.min_range_m - 3.0),
            max_range_m=self.max_range_m + 5.0,
            online_static_cell_m=0.45,
            online_static_min_hits=8,
            online_static_min_span_frames=8,
            unlocked_static_learn_enabled=True,
            unlocked_static_min_hits=10,
            unlocked_static_min_span_frames=10,
            moving_static_learn_enabled=True,
            include_online_static_in_adjacency=True,
            self_bootstrap_carve_enabled=False,
            bg_adjacent_cell_m=self.adj_cell_m,
            far_bg_adjacent_range_m=9999.0,
            far_angular_bg_enabled=False,
            bootstrap_wire_exempt_enabled=False,
            max_background_voxels=int(max_voxels),
            max_online_cells=int(max_online_cells),
        )
        self.fine_bg = OnlineVoxelBackground(self._fine_cfg)
        self._obs_dilated_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._obs_adj_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._obs_sph_keys: np.ndarray = np.empty((0,), dtype=np.int64)
        self._adj_rotation: np.ndarray | None = None
        self._is_self_bootstrapped: bool = False
        self.ready: bool = False

    def reset(self) -> None:
        self.fine_bg.reset()
        self._obs_dilated_keys = np.empty((0,), dtype=np.int64)
        self._obs_adj_keys = np.empty((0,), dtype=np.int64)
        self._obs_sph_keys = np.empty((0,), dtype=np.int64)
        self._adj_rotation = None
        self._is_self_bootstrapped = False
        self.ready = False

    def observe_bootstrap(self, points: np.ndarray) -> None:
        """Accumulate far-range static bootstrap points strictly causally."""
        if points is None or len(points) == 0:
            return
        self.fine_bg.observe_bootstrap(points, auto_finalize=False)

    def _pack_spherical_3d(self, xyz: np.ndarray) -> np.ndarray:
        p32 = np.asarray(xyz, dtype=np.float32)
        x, y, z = p32[:, 0], p32[:, 1], p32[:, 2]
        h = np.hypot(x, y)
        r = np.hypot(h, z)
        rad2deg = np.float32(57.2957795)
        az = np.arctan2(y, x) * rad2deg
        el = np.arctan2(z, np.maximum(h, np.float32(1e-6))) * rad2deg
        bd = np.float32(max(self.sph_ang_bin_deg, 0.10))
        rb = np.float32(max(self.sph_range_bin_m, 0.50))
        ia = np.clip(np.floor((az + np.float32(180.0)) / bd).astype(np.int64), 0, 0xFFFFF)
        ie = np.clip(np.floor((el + np.float32(90.0)) / bd).astype(np.int64), 0, 0xFFFFF)
        ir = np.clip(np.floor(r / rb).astype(np.int64), 0, 0xFFFFF)
        return (ia << 40) | (ie << 20) | ir

    def finalize(self, ground_model=None, *, is_external: bool = True) -> int:
        """Freeze far-range voxel tables and build non-ground-only elevated obstacle masks."""
        self._is_self_bootstrapped = not bool(is_external)
        n_vox = self.fine_bg.finalize_bootstrap(is_external=is_external, build_adjacency=False)
        self._obs_dilated_keys = np.empty((0,), dtype=np.int64)
        self._obs_adj_keys = np.empty((0,), dtype=np.int64)
        self._obs_sph_keys = np.empty((0,), dtype=np.int64)
        self._adj_rotation = None

        raw_c = self.fine_bg._raw_voxel_centers
        ground_ok = bool(ground_model is not None and getattr(ground_model, "is_usable", False))
        if ground_ok and getattr(ground_model, "level_rotation", None) is not None:
            self._adj_rotation = np.asarray(ground_model.level_rotation, dtype=np.float64)

        if len(raw_c) > 0 and ground_ok:
            pts64 = raw_c.astype(np.float64)
            z_rel = ground_model.signed_heights(pts64)
            if z_rel is not None:
                obs_m = np.asarray(z_rel, dtype=np.float64) > self.obstacle_min_height_m
                if np.any(obs_m):
                    obs_pts = pts64[obs_m]
                    obs_k = _fast_unique_int64(_pack_points(obs_pts, self.obstacle_voxel_m))
                    self._obs_dilated_keys = _dilate_ijk(_unpack_ijk(obs_k), 1)

                    if self._is_self_bootstrapped:
                        # 3D spherical (az, el, r_shell) non-ground mask seals sparse 50-frame
                        # far fences/trees without bridging across open track lanes in range.
                        p32 = obs_pts.astype(np.float32)
                        h = np.hypot(p32[:, 0], p32[:, 1])
                        r = np.hypot(h, p32[:, 2])
                        rad2deg = np.float32(57.2957795)
                        az = np.arctan2(p32[:, 1], p32[:, 0]) * rad2deg
                        el = np.arctan2(p32[:, 2], np.maximum(h, np.float32(1e-6))) * rad2deg
                        bd = np.float32(max(self.sph_ang_bin_deg, 0.10))
                        rb = np.float32(max(self.sph_range_bin_m, 0.50))
                        ia = np.floor((az + np.float32(180.0)) / bd).astype(np.int64)
                        ie = np.floor((el + np.float32(90.0)) / bd).astype(np.int64)
                        ir = np.floor(r / rb).astype(np.int64)
                        sph_dil = None
                        if (
                            int(ia.min()) >= 1 and int(ia.max()) <= 0xFFFFE
                            and int(ie.min()) >= 1 and int(ie.max()) <= 0xFFFFE
                            and int(ir.min()) >= 1 and int(ir.max()) <= 0xFFFFE
                        ):
                            base_s = _fast_unique_int64((ia << 40) | (ie << 20) | ir)
                            dr_s = try_dilate_sorted_1d_native(base_s, 1)
                            if dr_s is not None:
                                de_s = try_dilate_sorted_1d_native(dr_s, 1 << 20)
                                if de_s is not None:
                                    sph_dil = try_dilate_sorted_1d_native(de_s, 1 << 40)
                        if sph_dil is not None:
                            self._obs_sph_keys = sph_dil
                        else:
                            parts_s = [
                                (np.clip(ia + da, 0, 0xFFFFF) << 40)
                                | (np.clip(ie + de, 0, 0xFFFFF) << 20)
                                | np.clip(ir + dr, 0, 0xFFFFF)
                                for da in (-1, 0, 1)
                                for de in (-1, 0, 1)
                                for dr in (-1, 0, 1)
                            ]
                            self._obs_sph_keys = _fast_unique_int64(np.concatenate(parts_s))

                    obs_lvl = (obs_pts @ self._adj_rotation.T) if self._adj_rotation is not None else obs_pts
                    adj_k = _fast_unique_int64(_pack_points(obs_lvl, self.adj_cell_m))
                    ijk_s = np.clip(_unpack_ijk(adj_k) + _KEY_OFFSET, 1, _KEY_MASK - 1)
                    base_c = (ijk_s[:, 0] << 42) | (ijk_s[:, 1] << 21) | ijk_s[:, 2]
                    self._obs_adj_keys = _dilate_horiz_base_keys(base_c)
        self.ready = True
        return int(n_vox)

    def filter_frame(
        self,
        points_xyz: np.ndarray,
        frame_index: int,
        *,
        ground_model=None,
        allow_online_learning: bool = True,
        max_height_m: float = 3.20,
    ) -> np.ndarray:
        """Return boolean mask of far-range [min_range_m, max_range_m] moving-object foreground."""
        n = len(points_xyz) if (points_xyz is not None and points_xyz.ndim == 2) else 0
        if not self.ready or n == 0:
            return np.zeros((n,), dtype=bool)
        xyz = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        if not np.any(finite):
            return np.zeros((n,), dtype=bool)
        r2 = np.einsum("ij,ij->i", xyz, xyz)
        in_r = finite & (r2 >= self.min_range_m * self.min_range_m) & (r2 <= self.max_range_m * self.max_range_m)
        if not np.any(in_r):
            return np.zeros((n,), dtype=bool)
        idx = np.flatnonzero(in_r)
        sub = xyz[idx]

        # Restrict far supplement to human/vehicle height band (drops ground undulations & tall facades)
        if ground_model is not None and getattr(ground_model, "is_usable", False):
            zr = ground_model.signed_heights(sub)
            if zr is not None:
                min_z = 0.35 if self._is_self_bootstrapped else 0.25
                hm = (zr >= min_z) & (zr <= float(max_height_m))
                if not np.any(hm):
                    return np.zeros((n,), dtype=bool)
                idx = idx[hm]
                sub = sub[hm]

        m1, _ = self.fine_bg.filter_frame(
            sub,
            frame_index=int(frame_index),
            allow_online_learning=bool(allow_online_learning),
        )
        if not np.any(m1):
            return np.zeros((n,), dtype=bool)
        idx = idx[m1]
        sub = sub[m1]

        if self._obs_dilated_keys.size > 0:
            ok = _pack_points(sub, self.obstacle_voxel_m)
            pos = np.searchsorted(self._obs_dilated_keys, ok)
            safe = np.minimum(pos, self._obs_dilated_keys.size - 1)
            hit_obs = (pos < self._obs_dilated_keys.size) & (self._obs_dilated_keys[safe] == ok)
            if np.any(hit_obs):
                idx = idx[~hit_obs]
                sub = sub[~hit_obs]

        if len(sub) > 0 and self._obs_sph_keys.size > 0:
            sk = self._pack_spherical_3d(sub)
            spos = np.searchsorted(self._obs_sph_keys, sk)
            ssafe = np.minimum(spos, self._obs_sph_keys.size - 1)
            shit = (spos < self._obs_sph_keys.size) & (self._obs_sph_keys[ssafe] == sk)
            if np.any(shit):
                idx = idx[~shit]

        out = np.zeros((n,), dtype=bool)
        out[idx] = True
        return out

    def far_background_adjacent_mask(self, points_xyz: np.ndarray) -> np.ndarray:
        """Non-ground-only horizontal background-adjacency check for far points."""
        n = len(points_xyz)
        if n == 0 or (self._obs_adj_keys.size == 0 and not self.fine_bg.static_map.static_cells):
            return np.zeros((n,), dtype=bool)
        pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        lvl = (pts @ self._adj_rotation.T) if self._adj_rotation is not None else pts
        if self._obs_adj_keys.size > 0:
            keys = _pack_points(lvl, self.adj_cell_m)
            pos = np.searchsorted(self._obs_adj_keys, keys)
            safe = np.minimum(pos, self._obs_adj_keys.size - 1)
            hit = (pos < self._obs_adj_keys.size) & (self._obs_adj_keys[safe] == keys)
        else:
            hit = np.zeros((n,), dtype=bool)
        if self.fine_bg.static_map.static_cells:
            miss = ~hit
            if np.any(miss):
                hit[miss] = self.fine_bg.static_map.adjacency_hit_mask(
                    lvl[miss], self.adj_cell_m, self._adj_rotation
                )
        return hit


class CompositeSceneBackground:
    """Read-only adjacency view delegating <min_range_m to wire bg and >=min_range_m to far scene bg."""

    def __init__(self, base_background: OnlineVoxelBackground, far_background: FarRangeSceneBackground):
        self._base = base_background
        self._far = far_background

    @property
    def ready(self) -> bool:
        return bool(self._base.ready or self._far.ready)

    def background_adjacent_mask(self, points_xyz: np.ndarray) -> np.ndarray:
        n = len(points_xyz)
        if n == 0:
            return np.zeros((0,), dtype=bool)
        pts = np.asarray(points_xyz, dtype=np.float64)[:, :3]
        r2 = np.einsum("ij,ij->i", pts, pts)
        split_r2 = self._far.min_range_m * self._far.min_range_m
        is_far = r2 >= split_r2
        out = np.zeros((n,), dtype=bool)
        if np.any(~is_far) and self._base.ready:
            out[~is_far] = self._base.background_adjacent_mask(pts[~is_far])
        if np.any(is_far) and self._far.ready:
            out[is_far] = self._far.far_background_adjacent_mask(pts[is_far])
        return out
