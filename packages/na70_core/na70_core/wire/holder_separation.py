"""Endpoint holder-blob separation and continuous wire-body extraction.

Absorbs the endpoint-neighborhood 3D clustering approach from
`tools/rope_holder_shape_probe.py` into `na70_core.wire`, cleanly separating:
  * `measured_segment_m`          - endpoints strictly supported by continuous
                                    wire-body returns (never stretched);
  * `extrapolated_endpoints_m`    - optional fitted extrapolation toward holder
                                    centroids, stored separately and never
                                    mixed into measured support;
  * `holder_candidates`           - endpoint vertical blobs (centroids, AABBs,
                                    point counts) excluded from wire support;
  * `outside_box_support_indices` - raw indices of corridor returns outside the
                                    measured wire segment for UI review.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as sparse_connected_components
from scipy.spatial import cKDTree

from .config import PlaygroundHolderConfig


@dataclass(frozen=True)
class HolderCandidate:
    end_index: int  # 0 or 1
    centroid_m: tuple[float, float, float]
    aabb_min_m: tuple[float, float, float]
    aabb_max_m: tuple[float, float, float]
    point_count: int
    vertical_span_m: float
    density_ratio: float
    source_indices: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "end_index": int(self.end_index),
            "centroid_m": list(self.centroid_m),
            "aabb_min_m": list(self.aabb_min_m),
            "aabb_max_m": list(self.aabb_max_m),
            "point_count": int(self.point_count),
            "vertical_span_m": round(float(self.vertical_span_m), 4),
            "density_ratio": round(float(self.density_ratio), 3),
            "source_count": len(self.source_indices),
        }


@dataclass(frozen=True)
class HolderSeparationResult:
    ok: bool
    reject_reason: str | None
    measured_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    extrapolated_endpoints_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    body_support_indices: np.ndarray  # indices into caller's raw points array
    holder_candidates: tuple[HolderCandidate, ...]
    outside_box_support_indices: np.ndarray  # indices into caller's raw points array
    mid_body_density_per_m: float


def _largest_contiguous_segment(along: np.ndarray, max_gap_m: float) -> np.ndarray:
    """Return boolean mask of the largest contiguous axial cluster within max_gap_m."""
    n = len(along)
    if n == 0:
        return np.zeros((0,), dtype=bool)
    order = np.argsort(along)
    s = along[order]
    breaks = np.flatnonzero(np.diff(s) > max_gap_m) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))
    best_slice = (0, 0)
    best_score = (-1.0, -1)
    for st, en in zip(starts.tolist(), ends.tolist()):
        span = float(s[en - 1] - s[st])
        count = en - st
        score = (span, count)
        if score > best_score:
            best_score = score
            best_slice = (st, en)
    mask = np.zeros((n,), dtype=bool)
    mask[order[best_slice[0]: best_slice[1]]] = True
    return mask


def _union_find_labels(n: int, pairs: np.ndarray) -> np.ndarray:
    """Fast path-compressed disjoint-set labels avoiding scipy.sparse.csgraph overhead."""
    parent = list(range(n))
    for u, v in pairs.tolist():
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if u != v:
            if u < v:
                parent[v] = u
            else:
                parent[u] = v
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    return np.asarray(parent, dtype=np.int64)


def _connected_components(xyz: np.ndarray, radius_m: float) -> list[np.ndarray]:
    n = len(xyz)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]
    if n <= 48:
        diff = xyz[:, None, :] - xyz[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        r_idx, c_idx = np.nonzero(np.triu(d2 <= (radius_m * radius_m), k=1))
        if r_idx.size == 0:
            return [np.array([i], dtype=np.int64) for i in range(n)]
        labels = _union_find_labels(n, np.column_stack((r_idx, c_idx)))
        order = np.argsort(labels, kind="mergesort")
        sl = labels[order]
        starts = np.flatnonzero(np.concatenate(([True], sl[1:] != sl[:-1])))
        ends = np.concatenate((starts[1:], [n]))
        return [
            np.sort(order[st:en].astype(np.int64, copy=False))
            for st, en in zip(starts.tolist(), ends.tolist())
        ]
    if n > 60 and radius_m > 0.05:
        # Voxel pre-grouping (cell = 0.45 * r, max intra-cell diagonal = 0.779 * r < r)
        # is mathematically exact while shrinking dense near-range clusters 10-40x.
        cell = radius_m * 0.45
        ijk = np.floor(xyz / cell).astype(np.int64)
        keys = ((ijk[:, 0] + 1_048_576) << 42) | ((ijk[:, 1] + 1_048_576) << 21) | (ijk[:, 2] + 1_048_576)
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        starts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
        m = len(starts)
        if m < n:
            reps = xyz[order[starts]]
            inv_group = np.empty(n, dtype=np.int64)
            inv_group[order] = np.repeat(np.arange(m, dtype=np.int64), np.diff(np.append(starts, n)))
            pairs = cKDTree(reps).query_pairs(radius_m, output_type="ndarray")
            if pairs.size == 0:
                v_labels = np.arange(m, dtype=np.int64)
            elif len(pairs) <= 250:
                v_labels = _union_find_labels(m, pairs)
            else:
                ones = np.ones(len(pairs), dtype=np.int8)
                graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(m, m))
                _, v_labels = sparse_connected_components(graph, directed=False)
            labels = v_labels[inv_group]
            l_order = np.argsort(labels, kind="mergesort")
            sl = labels[l_order]
            l_starts = np.flatnonzero(np.concatenate(([True], sl[1:] != sl[:-1])))
            l_ends = np.concatenate((l_starts[1:], [n]))
            return [
                np.sort(l_order[st:en].astype(np.int64, copy=False))
                for st, en in zip(l_starts.tolist(), l_ends.tolist())
            ]
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(radius_m, output_type="ndarray")
    if pairs.size == 0:
        return [np.array([i], dtype=np.int64) for i in range(n)]
    if len(pairs) <= 250:
        labels = _union_find_labels(n, pairs)
    else:
        ones = np.ones(len(pairs), dtype=np.int8)
        graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, labels = sparse_connected_components(graph, directed=False)
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_labels[1:] != sorted_labels[:-1])))
    ends = np.concatenate((starts[1:], [n]))
    return [
        np.sort(order[st:en].astype(np.int64, copy=False))
        for st, en in zip(starts.tolist(), ends.tolist())
    ]


def separate_holders_and_body(
    all_points_xyz: np.ndarray,
    corridor_indices: np.ndarray,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    cfg: PlaygroundHolderConfig,
    *,
    up_vector: np.ndarray | None = None,
) -> HolderSeparationResult:
    """Separate endpoint holder blobs from continuous wire-body support.

    ``all_points_xyz`` is the full foreground point array for the current
    window; ``corridor_indices`` are indices into ``all_points_xyz`` near the
    fitted line. All returned indices refer directly to ``all_points_xyz``.
    """
    pts = np.asarray(all_points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        empty = np.empty((0,), dtype=np.int64)
        return HolderSeparationResult(False, "INSUFFICIENT_SUPPORT", None, None, empty, (), empty, 0.0)
    xyz = pts[:, :3]
    origin = np.asarray(point_on_line, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-9 or not np.isfinite(origin).all() or not np.isfinite(d).all():
        empty = np.empty((0,), dtype=np.int64)
        return HolderSeparationResult(False, "DEGENERATE_SAMPLE", None, None, empty, (), empty, 0.0)
    d = d / d_norm
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    raw_corr = np.asarray(corridor_indices, dtype=np.int64)
    if raw_corr.size == 0:
        empty = np.empty((0,), dtype=np.int64)
        return HolderSeparationResult(False, "INSUFFICIENT_SUPPORT", None, None, empty, (), empty, 0.0)
    if raw_corr.size == 1:
        corr_idx = raw_corr
    else:
        s_corr = np.sort(raw_corr)
        d_corr = np.empty(s_corr.size, dtype=bool)
        d_corr[0] = True
        d_corr[1:] = s_corr[1:] != s_corr[:-1]
        corr_idx = s_corr[d_corr]

    # First locate the contiguous core segment along the axis.
    corr_xyz = xyz[corr_idx]
    corr_rel = corr_xyz - origin[None, :]
    corr_along = corr_rel @ d
    corr_ortho_sq = np.einsum("ij,ij->i", corr_rel, corr_rel) - corr_along * corr_along
    core_mask = corr_ortho_sq <= (cfg.body_radius_m * cfg.body_radius_m)
    if int(core_mask.sum()) < 4:
        empty = np.empty((0,), dtype=np.int64)
        return HolderSeparationResult(False, "INSUFFICIENT_SUPPORT", None, None, empty, (), corr_idx, 0.0)

    core_along = corr_along[core_mask]
    core_contig = _largest_contiguous_segment(core_along, cfg.body_max_gap_m)
    contig_along = core_along[core_contig]
    s_lo = float(contig_along.min())
    s_hi = float(contig_along.max())
    raw_span = s_hi - s_lo
    p_lo = origin + s_lo * d
    p_hi = origin + s_hi * d

    # Estimate mid-body linear point density (points / metre) excluding end zones.
    mid_lo = s_lo + min(cfg.endpoint_region_m, raw_span * 0.25)
    mid_hi = s_hi - min(cfg.endpoint_region_m, raw_span * 0.25)
    if mid_hi > mid_lo + 0.5:
        mid_count = int(((contig_along >= mid_lo) & (contig_along <= mid_hi)).sum())
        mid_density = mid_count / (mid_hi - mid_lo)
    else:
        mid_density = float(len(contig_along)) / max(raw_span, 0.5)

    # Gather all finite foreground points inside a wide search box around the segment
    # so full human height (head to legs, ~1.7 m) around the endpoints is visible.
    # Fast AABB prefilter eliminates distant window clutter before projection & norms.
    search_rad = max(cfg.endpoint_region_m, cfg.body_radius_m) + 0.2
    pad_box = cfg.endpoint_region_m + search_rad
    box_lo = np.minimum(p_lo, p_hi) - pad_box
    box_hi = np.maximum(p_lo, p_hi) + pad_box
    in_box = (
        (xyz[:, 0] >= box_lo[0]) & (xyz[:, 0] <= box_hi[0])
        & (xyz[:, 1] >= box_lo[1]) & (xyz[:, 1] <= box_hi[1])
        & (xyz[:, 2] >= box_lo[2]) & (xyz[:, 2] <= box_hi[2])
    )
    finite_idx = np.flatnonzero(in_box)
    if finite_idx.size > 0:
        sub_box = xyz[finite_idx]
        rel_box = sub_box - origin[None, :]
        all_along = rel_box @ d
        all_ortho_sq = np.einsum("ij,ij->i", rel_box, rel_box) - all_along * all_along
        all_ortho = np.sqrt(np.maximum(0.0, all_ortho_sq))
        near_seg = (
            (all_along >= s_lo - cfg.endpoint_region_m)
            & (all_along <= s_hi + cfg.endpoint_region_m)
            & (all_ortho <= search_rad)
        )
        near_idx = finite_idx[near_seg]
        near_xyz = sub_box[near_seg]
        near_ortho = all_ortho[near_seg]
    else:
        near_idx = np.empty((0,), dtype=np.int64)
        near_xyz = np.empty((0, 3), dtype=np.float64)
        near_ortho = np.empty((0,), dtype=np.float64)

    holders: list[HolderCandidate] = []
    excluded_global = np.zeros(len(xyz), dtype=bool)

    if cfg.enabled and len(near_xyz) > 0:
        end_best_raw: list[tuple[int, float, np.ndarray, np.ndarray, float, float]] = []
        end_reg_sq = cfg.endpoint_region_m * cfg.endpoint_region_m
        for end_i, end_pt in enumerate((p_lo, p_hi)):
            d_end_vec = near_xyz - end_pt[None, :]
            end_sel = np.einsum("ij,ij->i", d_end_vec, d_end_vec) <= end_reg_sq
            if int(end_sel.sum()) < cfg.min_holder_points:
                continue
            local_pos = np.flatnonzero(end_sel)
            local_xyz = near_xyz[local_pos]
            # Exact early skip: if the entire endpoint neighborhood has vertical
            # span below min_vertical_span_m, no component inside it can qualify.
            if float(np.ptp(local_xyz @ up)) < cfg.min_vertical_span_m:
                continue
            local_ortho = near_ortho[local_pos]
            comps = _connected_components(local_xyz, cfg.link_radius_m)

            best_raw: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
            for comp in comps:
                if comp.size < cfg.min_holder_points:
                    continue
                c_xyz = local_xyz[comp]
                c_ortho = local_ortho[comp]
                v_proj = c_xyz @ up
                v_span = float(np.ptp(v_proj))
                if v_span < cfg.min_vertical_span_m:
                    continue
                # Off-axis points (head/torso/legs outside thin wire tube) distinguish
                # a vertical human from a thin wire segment entering the endpoint sphere.
                off_axis = c_ortho > (cfg.body_radius_m * 0.85)
                off_count = int(off_axis.sum())
                if off_count < max(3, cfg.min_holder_points // 2):
                    continue
                torso_xyz = c_xyz[off_axis]
                s_tx = np.sort(torso_xyz, axis=0)
                t_mid = len(s_tx) >> 1
                torso_center = s_tx[t_mid] if (len(s_tx) & 1) else 0.5 * (s_tx[t_mid - 1] + s_tx[t_mid])
                torso_axial_span = max(0.35, float(np.ptp((torso_xyz - origin) @ d)))
                local_density = float(len(torso_xyz)) / torso_axial_span
                # Density check: holder torso density should exceed mid-body density
                # (or be unambiguously tall & populated even when mid_density is dense).
                density_ratio = local_density / max(mid_density, 1.0)
                if density_ratio < cfg.density_ratio_thresh and v_span < cfg.min_vertical_span_m * 1.45:
                    continue
                dist_end = float(np.linalg.norm(torso_center - end_pt))
                if best_raw is None or dist_end < best_raw[0]:
                    best_raw = (dist_end, torso_center, torso_xyz, v_span, density_ratio)

            if best_raw is not None:
                dist_end, torso_center, torso_xyz, v_span, density_ratio = best_raw
                end_best_raw.append((end_i, dist_end, torso_center, torso_xyz, v_span, density_ratio))

        # Deduplicate when overlapping endpoint spheres on a short/partial core
        # pick the exact same physical holder at both ends (keep the closer endpoint).
        dedup_dist = float(getattr(cfg, "dedup_holder_distance_m", 0.0))
        if len(end_best_raw) >= 2 and dedup_dist > 0.0:
            if float(np.linalg.norm(end_best_raw[1][2] - end_best_raw[0][2])) < dedup_dist:
                if end_best_raw[0][1] <= end_best_raw[1][1]:
                    end_best_raw = [end_best_raw[0]]
                else:
                    end_best_raw = [end_best_raw[1]]

        # Only tighten holder exclusion adaptively for short ropes (two holders
        # <= 5.5 m apart, or a single detected holder on a <= 4.5 m contiguous core);
        # long wires keep the full exclusion radius so outstretched arms/shoulders
        # never leak into wire-body RMS.
        use_adaptive_excl = False
        if getattr(cfg, "adaptive_exclusion_enabled", False):
            if len(end_best_raw) >= 2:
                holder_spacing_m = float(np.linalg.norm(end_best_raw[1][2] - end_best_raw[0][2]))
                if holder_spacing_m <= 5.5:
                    use_adaptive_excl = True
            elif len(end_best_raw) == 1 and raw_span <= 3.5:
                use_adaptive_excl = True

        for end_i, _, torso_center, torso_xyz, v_span, density_ratio in end_best_raw:
            excl_rad = float(cfg.holder_exclusion_radius_m)
            if use_adaptive_excl and len(torso_xyz) >= 4:
                t_rel = torso_xyz - torso_center[None, :]
                t_vert = (t_rel @ up)[:, None] * up[None, :]
                t_horiz = np.linalg.norm(t_rel - t_vert, axis=1)
                s_th = np.sort(t_horiz)
                pos90 = 0.90 * (len(s_th) - 1)
                lo90 = int(pos90)
                hi90 = min(lo90 + 1, len(s_th) - 1)
                obs_rad = float(s_th[lo90] + (pos90 - lo90) * (s_th[hi90] - s_th[lo90])) + 0.16
                min_rad = float(getattr(cfg, "min_holder_exclusion_radius_m", excl_rad))
                excl_rad = float(np.clip(obs_rad, min(min_rad, excl_rad), excl_rad))
            rel_near = near_xyz - torso_center[None, :]
            rel_vert = (rel_near @ up)[:, None] * up[None, :]
            horiz_dist = np.linalg.norm(rel_near - rel_vert, axis=1)
            vert_dist = np.abs(rel_near @ up)
            cyl_mask = (horiz_dist <= excl_rad) & (vert_dist <= 1.6)
            holder_global_idx = near_idx[cyl_mask]
            if holder_global_idx.size == 0:
                continue
            h_xyz = xyz[holder_global_idx]
            amin = h_xyz.min(axis=0)
            amax = h_xyz.max(axis=0)
            cand = HolderCandidate(
                end_index=end_i,
                centroid_m=(float(torso_center[0]), float(torso_center[1]), float(torso_center[2])),
                aabb_min_m=(float(amin[0]), float(amin[1]), float(amin[2])),
                aabb_max_m=(float(amax[0]), float(amax[1]), float(amax[2])),
                point_count=int(holder_global_idx.size),
                vertical_span_m=v_span,
                density_ratio=density_ratio,
                source_indices=tuple(int(i) for i in holder_global_idx.tolist()),
            )
            holders.append(cand)
            excluded_global[holder_global_idx] = True

    # Build pure wire-body support strictly excluding holder points.
    body_pool_mask = (~excluded_global[near_idx]) & (near_ortho <= cfg.body_radius_m)
    body_pool_idx = near_idx[body_pool_mask]
    if body_pool_idx.size < 4:
        outside_idx = corr_idx[~excluded_global[corr_idx]]
        return HolderSeparationResult(
            False, "INSUFFICIENT_SUPPORT", None, None,
            np.empty((0,), dtype=np.int64), tuple(holders), outside_idx, mid_density,
        )

    body_along = (xyz[body_pool_idx] - origin) @ d
    body_contig = _largest_contiguous_segment(body_along, cfg.body_max_gap_m)
    body_idx = body_pool_idx[body_contig]
    body_s = body_along[body_contig]
    if body_idx.size < 4:
        outside_idx = corr_idx[~excluded_global[corr_idx]]
        return HolderSeparationResult(
            False, "INSUFFICIENT_SUPPORT", None, None,
            np.empty((0,), dtype=np.int64), tuple(holders), outside_idx, mid_density,
        )

    b_lo = float(body_s.min())
    b_hi = float(body_s.max())
    seg_p0 = origin + b_lo * d
    seg_p1 = origin + b_hi * d
    measured_seg = (
        (float(seg_p0[0]), float(seg_p0[1]), float(seg_p0[2])),
        (float(seg_p1[0]), float(seg_p1[1]), float(seg_p1[2])),
    )

    extrapolated = None
    if cfg.allow_extrapolation and holders:
        ext_lo, ext_hi = b_lo, b_hi
        for h in holders:
            hs = float((np.asarray(h.centroid_m, dtype=np.float64) - origin) @ d)
            if h.end_index == 0 and hs < ext_lo:
                ext_lo = hs
            elif h.end_index == 1 and hs > ext_hi:
                ext_hi = hs
        if ext_lo < b_lo or ext_hi > b_hi:
            ep0 = origin + ext_lo * d
            ep1 = origin + ext_hi * d
            extrapolated = (
                (float(ep0[0]), float(ep0[1]), float(ep0[2])),
                (float(ep1[0]), float(ep1[1]), float(ep1[2])),
            )

    in_body = np.zeros(len(xyz), dtype=bool)
    in_body[body_idx] = True
    outside_mask = (~in_body[corr_idx]) & (~excluded_global[corr_idx])
    outside_idx = corr_idx[outside_mask]

    return HolderSeparationResult(
        ok=True,
        reject_reason=None,
        measured_segment_m=measured_seg,
        extrapolated_endpoints_m=extrapolated,
        body_support_indices=body_idx,
        holder_candidates=tuple(holders),
        outside_box_support_indices=outside_idx,
        mid_body_density_per_m=float(mid_density),
    )
