"""Stage: neighbourhood PCA linearity proposals (W4-A contender).

Seeds are the strongest-valid-return points (top-K by range). Each seed
collects its k nearest valid neighbours; the SVD linearity score
lambda_1 / (lambda_1 + lambda_2 + lambda_3) measures 1-D-ness. Regions whose
linearity meets the threshold and whose dominant-axis extent is at least
min_extent_m become one Proposal. Seeds that land inside an already emitted
region are skipped, keeping deterministic order.

Per NA70_WIRE_ALGORITHMS §5, insufficient-neighbourhood cases are reported
rather than scored: a region with < min_points points is dropped with a
record in the module's last-report field (but not in the Proposal itself;
the pipeline surfaces these via stage counts).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as sparse_connected_components
from scipy.spatial import cKDTree

from ..observations import RayBatch
from .config import PlaygroundProposalConfig
from .proposal_hough import ForegroundProposal, propose_hough_foreground
from .proposals import Proposal


@dataclass(frozen=True)
class PcaConfig:
    neighbour_count: int = 24
    min_points: int = 8
    min_linearity: float = 0.90
    min_extent_m: float = 6.0
    max_regions: int = 16
    top_seed_count: int = 256
    region_merge_distance_m: float = 3.0


def validate_pca_config(cfg: PcaConfig) -> PcaConfig:
    for key in ("neighbour_count", "min_points", "max_regions", "top_seed_count"):
        value = getattr(cfg, key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg.neighbour_count < cfg.min_points:
        raise ValueError("neighbour_count must be >= min_points")
    if not 0.0 < cfg.min_linearity <= 1.0:
        raise ValueError("min_linearity must be in (0, 1]")
    if cfg.min_extent_m <= 0 or cfg.region_merge_distance_m <= 0:
        raise ValueError("extent/merge distances must be positive")
    return cfg


@dataclass(frozen=True)
class PcaReport:
    insufficient_neighbourhood: int
    below_linearity: int
    below_extent: int
    merged_into_existing: int
    emitted: int


def propose_pca(batch: RayBatch, cfg: PcaConfig):
    """Return (proposals, PcaReport); deterministic given (batch, cfg)."""
    cfg = validate_pca_config(cfg)
    valid = batch.valid_return & batch.direction_known
    if not valid.any():
        return tuple(), PcaReport(0, 0, 0, 0, 0)
    xyz = batch.points[valid, :3]
    ranges = np.linalg.norm(xyz, axis=1)
    order = np.argsort(-ranges)[: cfg.top_seed_count]

    batch_positions = np.flatnonzero(valid)
    emitted: list[Proposal] = []
    insufficient = below_lin = below_ext = merged = 0
    used = np.zeros(batch.ray_count, dtype=bool)

    for seed_slot in order:
        if len(emitted) >= cfg.max_regions:
            break
        seed_idx = batch_positions[seed_slot]
        if used[seed_idx]:
            continue
        distances = np.linalg.norm(xyz - xyz[seed_slot], axis=1)
        knn = np.argsort(distances)[: cfg.neighbour_count]
        region = xyz[knn]
        if len(region) < cfg.min_points:
            insufficient += 1
            continue
        centred = region - region.mean(axis=0)
        cov = centred.T @ centred / max(1, len(centred))
        evals = np.linalg.eigvalsh(cov)
        total = float(evals.sum())
        linearity = float(evals.max() / total) if total > 0 else 0.0
        if linearity < cfg.min_linearity:
            below_lin += 1
            continue
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        dominant = vh[0]
        projections = centred @ dominant
        extent = float(projections.max() - projections.min())
        if extent < cfg.min_extent_m:
            below_ext += 1
            continue
        ids = batch_positions[knn]
        if used[ids].any():
            merged += 1
            continue
        mask = np.zeros(batch.ray_count, dtype=bool)
        mask[ids] = True
        amin = region.min(axis=0)
        amax = region.max(axis=0)
        emitted.append(Proposal(kind="pca_linearity",
                                aabb_m=np.array([amin[0], amax[0],
                                                 amin[1], amax[1],
                                                 amin[2], amax[2]]),
                                mask=mask))
        used[ids] = True
    report = PcaReport(insufficient, below_lin, below_ext, merged, len(emitted))
    return tuple(emitted), report


def _union_find_labels_pca(n: int, pairs: np.ndarray) -> np.ndarray:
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
    return np.asarray(parent, dtype=np.int32)


def _connected_components_3d(
    xyz: np.ndarray,
    radius_m: float,
    *,
    airborne_voxel_scale: bool = False,
) -> list[np.ndarray]:
    """Deterministic Euclidean connected components via voxel-accelerated union-find / csgraph."""
    n = len(xyz)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]

    # For large foreground clouds, collapse dense points into fine voxels
    # (max intra-cell diagonal < 0.61 * r) before radius graph construction so
    # crowded pedestrian/clutter blobs never trigger O(k^2) pairwise edge blowups.
    if n > 120 and radius_m > 0.35:
        cell = min(1.25, radius_m * 0.50) if airborne_voxel_scale else min(0.35, radius_m * 0.35)
        ijk = np.floor(xyz / cell).astype(np.int64)
        shifted = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
        keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        k_ord = np.argsort(keys, kind="mergesort")
        sk = keys[k_ord]
        k_starts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
        m = k_starts.size
        if m < n:
            rep_xyz = xyz[k_ord[k_starts]]
            inv = np.empty(n, dtype=np.int64)
            inv[k_ord] = np.repeat(np.arange(m, dtype=np.int64), np.diff(np.append(k_starts, n)))
            tree = cKDTree(rep_xyz)
            pairs = tree.query_pairs(radius_m, output_type="ndarray")
            if pairs.size == 0:
                vox_labels = np.arange(m, dtype=np.int32)
            elif len(pairs) <= 250:
                vox_labels = _union_find_labels_pca(m, pairs)
            else:
                ones = np.ones(len(pairs), dtype=np.int8)
                graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(m, m))
                _, vox_labels = sparse_connected_components(graph, directed=False)
            pt_labels = vox_labels[inv]
        else:
            tree = cKDTree(xyz)
            pairs = tree.query_pairs(radius_m, output_type="ndarray")
            if pairs.size == 0:
                pt_labels = np.arange(n, dtype=np.int32)
            elif len(pairs) <= 250:
                pt_labels = _union_find_labels_pca(n, pairs)
            else:
                ones = np.ones(len(pairs), dtype=np.int8)
                graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
                _, pt_labels = sparse_connected_components(graph, directed=False)
    else:
        tree = cKDTree(xyz)
        pairs = tree.query_pairs(radius_m, output_type="ndarray")
        if pairs.size == 0:
            pt_labels = np.arange(n, dtype=np.int32)
        elif len(pairs) <= 250:
            pt_labels = _union_find_labels_pca(n, pairs)
        else:
            ones = np.ones(len(pairs), dtype=np.int8)
            graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, pt_labels = sparse_connected_components(graph, directed=False)

    order = np.argsort(pt_labels, kind="mergesort")
    sorted_labels = pt_labels[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_labels[1:] != sorted_labels[:-1])))
    ends = np.concatenate((starts[1:], [n]))
    order_i64 = order.astype(np.int64, copy=False)
    components: list[np.ndarray] = [
        (order_i64[st:en] if (en - st) == 1 else np.sort(order_i64[st:en]))
        for st, en in zip(starts.tolist(), ends.tolist())
    ]
    return components


def _voxel_balance_points(xyz: np.ndarray, voxel_m: float) -> tuple[np.ndarray, float]:
    """Collapse dense endpoint holder blobs into per-voxel centroids for unbiased PCA.

    Returns `(balanced_centroids, imbalance_ratio)` where `imbalance_ratio = max_vox / median_vox`.
    """
    if voxel_m <= 0.0 or len(xyz) <= 12:
        return xyz, 1.0
    ijk = np.floor(xyz / voxel_m).astype(np.int64)
    shifted = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
    keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    starts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
    if starts.size < 4 or starts.size >= len(xyz):
        return xyz, 1.0
    sorted_xyz = xyz[order]
    counts = np.diff(np.append(starts, len(sk)))
    sums = np.add.reduceat(sorted_xyz, starts, axis=0)
    med_c = max(float(np.median(counts)), 1.0)
    imbalance = float(counts.max()) / med_c
    return sums / counts[:, None], imbalance


def _fit_pca_candidate(
    pca_pts: np.ndarray,
    raw_region: np.ndarray,
    cfg: PlaygroundProposalConfig,
    up: np.ndarray,
) -> tuple[str, np.ndarray | None, np.ndarray | None]:
    """Evaluate PCA linearity/verticality/extent on `pca_pts` with raw extent check.

    Returns `(status, centroid, direction)` where status in `{"ok", "below_lin", "below_ext"}`.
    """
    centroid = pca_pts.mean(axis=0)
    centered = pca_pts - centroid
    cov = (centered.T @ centered) / max(1, len(centered))
    evals, evecs = np.linalg.eigh(cov)
    total = float(evals.sum())
    if total <= 1e-12:
        return "below_lin", None, None
    linearity = float(evals[-1] / total)
    direction = evecs[:, -1]
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    if direction[0] < 0 or (abs(direction[0]) < 1e-6 and direction[1] < 0):
        direction = -direction
    if abs(float(direction @ up)) > cfg.max_vertical_cos:
        return "below_lin", None, None
    raw_proj = (raw_region - centroid) @ direction
    extent = float(raw_proj.max() - raw_proj.min())
    if extent < cfg.pca_min_extent_m:
        return "below_ext", None, None
    if linearity < cfg.pca_min_linearity:
        # A wire with two dense holder blobs on its ends can have slightly
        # reduced global linearity (~0.68-0.78). Check the central 60% axial
        # core before discarding so held wires are never dropped here.
        bal_proj = centered @ direction
        s_bp = np.sort(bal_proj)
        nb = len(s_bp) - 1
        p20 = 0.20 * nb
        p80 = 0.80 * nb
        i20, i80 = int(p20), int(p80)
        q_lo = float(s_bp[i20] + (p20 - i20) * (s_bp[min(i20 + 1, nb)] - s_bp[i20]))
        q_hi = float(s_bp[i80] + (p80 - i80) * (s_bp[min(i80 + 1, nb)] - s_bp[i80]))
        core_mask = (bal_proj >= q_lo) & (bal_proj <= q_hi)
        core = pca_pts[core_mask]
        if len(core) < 4:
            return "below_lin", None, None
        core_c = core - core.mean(axis=0)
        core_evals, core_evecs = np.linalg.eigh((core_c.T @ core_c) / len(core_c))
        core_total = float(core_evals.sum())
        core_lin = float(core_evals[-1] / core_total) if core_total > 1e-12 else 0.0
        if core_lin < cfg.pca_min_linearity:
            return "below_lin", None, None
        direction = core_evecs[:, -1]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        if direction[0] < 0 or (abs(direction[0]) < 1e-6 and direction[1] < 0):
            direction = -direction
        if abs(float(direction @ up)) > cfg.max_vertical_cos:
            return "below_lin", None, None
        centroid = core.mean(axis=0)
    return "ok", centroid, direction


def propose_pca_foreground(
    fg_xyz: np.ndarray,
    cfg: PlaygroundProposalConfig,
    *,
    up_vector: np.ndarray | None = None,
    return_blob_mask: bool = False,
):
    """3D connected-component PCA linearity proposals on sparse foreground.

    Orientation-free: handles wires at any azimuth/obliquity (including nearly
    radial lines that foreshorten in 2D angular projections) while rejecting
    vertical poles and compact pedestrian blobs. Runs raw PCA first, and falls
    back to voxel-balanced covariance ONLY when high point-density imbalance
    (e.g. a dense near-range holder blob dominating a sparse short wire) tilts
    raw PCA vertically.
    """
    pts = np.asarray(fg_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < cfg.pca_min_points:
        empty_m = np.zeros((len(pts) if pts.ndim == 2 else 0,), dtype=bool)
        return ((), PcaReport(0, 0, 0, 0, 0), empty_m) if return_blob_mask else ((), PcaReport(0, 0, 0, 0, 0))
    xyz = pts[:, :3]
    finite_idx = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    if finite_idx.size < cfg.pca_min_points:
        empty_m = np.zeros((len(xyz),), dtype=bool)
        return ((), PcaReport(0, 0, 0, 0, 0), empty_m) if return_blob_mask else ((), PcaReport(0, 0, 0, 0, 0))
    valid_xyz = xyz[finite_idx]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    bridge_enabled = bool(getattr(cfg, "far_bridge_enabled", True))
    bridge_min_r = float(getattr(cfg, "far_bridge_min_range_m", 50.0))
    bridge_max_r = float(getattr(cfg, "far_bridge_max_range_m", 95.0))
    bridge_max_gap = float(getattr(cfg, "far_bridge_max_gap_m", 4.8))
    bridge_max_dz = float(getattr(cfg, "far_bridge_max_dz_m", 0.90))
    bridge_min_frag_pts = int(getattr(cfg, "far_bridge_min_frag_points", 3))

    components = _connected_components_3d(
        valid_xyz,
        cfg.pca_cluster_radius_m,
        airborne_voxel_scale=(bridge_max_r > 150.0),
    )
    # Sort deterministically by size descending then lowest index.
    components.sort(key=lambda c: (-c.size, int(c[0])))

    bal_vox = float(getattr(cfg, "pca_balance_voxel_m", 0.0))
    emitted: list[ForegroundProposal] = []
    insufficient = below_lin = below_ext = merged = 0
    far_frags: list[tuple[np.ndarray, np.ndarray, float]] = []  # (comp_idx, centroid, up_height)
    compact_blob_indices: list[np.ndarray] = []

    min_useful_sz = min(cfg.pca_min_points, bridge_min_frag_pts) if bridge_enabled else cfg.pca_min_points
    for comp_i_idx, comp in enumerate(components):
        if len(emitted) >= cfg.pca_max_proposals:
            break
        if comp.size < min_useful_sz:
            insufficient += len(components) - comp_i_idx
            break
        region = valid_xyz[comp]
        if comp.size < cfg.pca_min_points:
            insufficient += 1
            if bridge_enabled and comp.size >= bridge_min_frag_pts:
                c_f = region.mean(axis=0)
                r_f = float(np.linalg.norm(c_f))
                if bridge_min_r <= r_f <= bridge_max_r and float(np.ptp(region @ up)) <= 2.3:
                    far_frags.append((comp, c_f, float(c_f @ up)))
            continue
        status, centroid, direction = _fit_pca_candidate(region, region, cfg, up)
        if status != "ok" and bal_vox > 0.0:
            bal_pts, imbalance = _voxel_balance_points(region, bal_vox)
            if imbalance >= 4.0 and len(bal_pts) >= 6:
                status, centroid, direction = _fit_pca_candidate(bal_pts, region, cfg, up)
        if status == "below_ext":
            below_ext += 1
            if comp.size >= 40 and float(np.ptp(region @ up)) >= 0.85:
                compact_blob_indices.append(finite_idx[comp])
            if bridge_enabled and comp.size <= 120:
                c_f = region.mean(axis=0)
                r_f = float(np.linalg.norm(c_f))
                if bridge_min_r <= r_f <= bridge_max_r and float(np.ptp(region @ up)) <= 2.3:
                    far_frags.append((comp, c_f, float(c_f @ up)))
            continue
        if status != "ok" or centroid is None or direction is None:
            # Airborne far-range (>150 m) pylon/tower separation: when an overhead wire
            # physically attaches to vertical steel transmission towers, 3D clustering merges
            # [pylon + wire + pylon] into a tall hybrid component. Strip tall vertical XY
            # columns (z_span > 4.5 m) and re-evaluate the remaining horizontal wire body.
            # Strictly bypassed for ground playground (far_bridge_max_range_m <= 150.0).
            if bridge_max_r > 150.0 and comp.size >= 25:
                h_up = region @ up
                if float(np.ptp(h_up)) > 5.0 and float(np.max(np.ptp(region, axis=0))) >= max(8.0, float(cfg.pca_min_extent_m)):
                    # Build orthonormal horizontal basis (u1, u2) orthogonal to gravity up
                    ref_h = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    u1 = np.cross(up, ref_h)
                    u1 /= max(float(np.linalg.norm(u1)), 1e-12)
                    u2 = np.cross(up, u1)
                    c1 = region @ u1
                    c2 = region @ u2
                    if max(float(np.ptp(c1)), float(np.ptp(c2))) >= max(8.0, float(cfg.pca_min_extent_m)):
                        col_sz = 3.5
                        ix = np.floor(c1 / col_sz).astype(np.int64)
                        iy = np.floor(c2 / col_sz).astype(np.int64)
                        ckeys = ((ix + (1 << 18)) << 20) | (iy + (1 << 18))
                        ord_c = np.argsort(ckeys, kind="quicksort")
                        sk = ckeys[ord_c]
                        cuts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1], [True])))
                        tower_keys: set[int] = set()
                        for ci_k in range(len(cuts) - 1):
                            sl = ord_c[cuts[ci_k]:cuts[ci_k + 1]]
                            if len(sl) >= 4 and float(np.ptp(h_up[sl])) > 3.2:
                                cx_i = int(ix[sl[0]])
                                cy_i = int(iy[sl[0]])
                                for dx_t in (-1, 0, 1):
                                    for dy_t in (-1, 0, 1):
                                        tower_keys.add(((cx_i + dx_t + (1 << 18)) << 20) | (cy_i + dy_t + (1 << 18)))
                        if tower_keys:
                            tk_arr = np.fromiter(tower_keys, dtype=np.int64, count=len(tower_keys))
                            keep_wire = ~np.isin(ckeys, tk_arr)
                        else:
                            keep_wire = np.ones(len(region), dtype=bool)
                        kept_n = int(np.count_nonzero(keep_wire))
                        if kept_n >= cfg.pca_min_points and kept_n < len(region):
                            sub_comp = comp[keep_wire]
                            sub_reg = region[keep_wire]
                            st_sub, cen_sub, dir_sub = _fit_pca_candidate(sub_reg, sub_reg, cfg, up)
                            if st_sub == "ok" and cen_sub is not None and dir_sub is not None:
                                emitted.append(ForegroundProposal(
                                    kind="foreground_pca_pylon_stripped",
                                    member_indices=finite_idx[sub_comp],
                                    axis_point=(float(cen_sub[0]), float(cen_sub[1]), float(cen_sub[2])),
                                    axis_direction=(float(dir_sub[0]), float(dir_sub[1]), float(dir_sub[2])),
                                    range_layer_m=None,
                                ))
                                continue
            below_lin += 1
            if comp.size >= 60:
                c_reg = region - region.mean(axis=0)
                ev_r = np.linalg.eigvalsh((c_reg.T @ c_reg) / float(len(region)))
                tot_r = float(ev_r.sum())
                lin_r = float(ev_r[-1] / tot_r) if tot_r > 1e-12 else 0.0
                if lin_r < 0.74 and float(np.ptp(region @ up)) >= 1.05:
                    compact_blob_indices.append(finite_idx[comp])
            if bridge_enabled and comp.size <= 120:
                c_f = region.mean(axis=0)
                r_f = float(np.linalg.norm(c_f))
                if bridge_min_r <= r_f <= bridge_max_r and float(np.ptp(region @ up)) <= 2.3:
                    far_frags.append((comp, c_f, float(c_f @ up)))
            continue

        emitted.append(ForegroundProposal(
            kind="foreground_pca",
            member_indices=finite_idx[comp],
            axis_point=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            axis_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
            range_layer_m=None,
        ))

    # Far-range same-height collinear fragment bridging: recovers 50-95 m short
    # wires split across >1.8 m Risley scan gaps into 2+ small collinear blobs.
    if bridge_enabled and len(far_frags) >= 2 and len(emitted) < cfg.pca_max_proposals:
        if bridge_max_r > 150.0:
            far_frags.sort(key=lambda item: (-len(item[0]), float(np.ptp(valid_xyz[item[0]] @ up))))
            far_frags = far_frags[:10]
        else:
            far_frags = far_frags[:32]
        n_ff = len(far_frags)
        bridged_pairs: set[tuple[int, int]] = set()
        for i in range(n_ff):
            if len(emitted) >= cfg.pca_max_proposals:
                break
            comp_i, ci, zi = far_frags[i]
            for j in range(i + 1, n_ff):
                if len(emitted) >= cfg.pca_max_proposals:
                    break
                comp_j, cj, zj = far_frags[j]
                if abs(zi - zj) > bridge_max_dz:
                    continue
                dv = cj - ci
                dist = float(np.linalg.norm(dv))
                if dist < 1.2 or dist > bridge_max_gap:
                    continue
                if (i, j) in bridged_pairs:
                    continue
                ax_u = dv / dist
                if abs(float(ax_u @ up)) > cfg.max_vertical_cos:
                    continue
                # Pull in any intermediate collinear fragments lying on segment [ci, cj]
                parts = [comp_i, comp_j]
                for k in range(n_ff):
                    if k == i or k == j:
                        continue
                    comp_k, ck, zk = far_frags[k]
                    if abs(zk - 0.5 * (zi + zj)) > bridge_max_dz:
                        continue
                    rk = ck - ci
                    al_k = float(rk @ ax_u)
                    if -0.5 <= al_k <= dist + 0.5:
                        perp_k = float(np.linalg.norm(rk - al_k * ax_u))
                        if perp_k <= 0.65:
                            parts.append(comp_k)
                            bridged_pairs.add((min(i, k), max(i, k)))
                            bridged_pairs.add((min(j, k), max(j, k)))
                merged_comp = np.concatenate(parts)
                if merged_comp.size < cfg.pca_min_points:
                    continue
                reg_m = valid_xyz[merged_comp]
                st_m, cen_m, dir_m = _fit_pca_candidate(reg_m, reg_m, cfg, up)
                if st_m != "ok" and bal_vox > 0.0:
                    bal_m, imb_m = _voxel_balance_points(reg_m, bal_vox)
                    if imb_m >= 3.0 and len(bal_m) >= 6:
                        st_m, cen_m, dir_m = _fit_pca_candidate(bal_m, reg_m, cfg, up)
                if st_m == "ok" and cen_m is not None and dir_m is not None:
                    emitted.append(ForegroundProposal(
                        kind="foreground_pca_far_bridge",
                        member_indices=finite_idx[merged_comp],
                        axis_point=(float(cen_m[0]), float(cen_m[1]), float(cen_m[2])),
                        axis_direction=(float(dir_m[0]), float(dir_m[1]), float(dir_m[2])),
                        range_layer_m=None,
                    ))
                    merged += 1
    report = PcaReport(insufficient, below_lin, below_ext, merged, len(emitted))
    if return_blob_mask:
        blob_mask = np.zeros(len(xyz), dtype=bool)
        if compact_blob_indices:
            blob_mask[np.concatenate(compact_blob_indices)] = True
        return tuple(emitted), report, blob_mask
    return tuple(emitted), report


def propose_prior_free_foreground(
    fg_xyz: np.ndarray,
    cfg: PlaygroundProposalConfig,
    *,
    up_vector: np.ndarray | None = None,
) -> tuple[tuple[ForegroundProposal, ...], dict]:
    """Fuse layered Hough and 3D-CC PCA foreground proposals with deduplication."""
    raw: list[ForegroundProposal] = []
    pca_report = PcaReport(0, 0, 0, 0, 0)
    hough_count = 0
    blob_mask: np.ndarray | None = None
    if cfg.enable_pca:
        pca_props, pca_report, blob_mask = propose_pca_foreground(
            fg_xyz, cfg, up_vector=up_vector, return_blob_mask=True
        )
        raw.extend(pca_props)
    if cfg.enable_hough:
        if blob_mask is not None and len(fg_xyz) > 400 and bool(blob_mask.any()):
            keep_h = np.flatnonzero(~blob_mask)
            if keep_h.size >= 4:
                h_raw = propose_hough_foreground(fg_xyz[keep_h], cfg, up_vector=up_vector)
                hough_props = tuple(
                    ForegroundProposal(
                        kind=p.kind,
                        member_indices=keep_h[p.member_indices],
                        axis_point=p.axis_point,
                        axis_direction=p.axis_direction,
                        range_layer_m=p.range_layer_m,
                    )
                    for p in h_raw
                )
            else:
                hough_props = ()
        else:
            hough_props = propose_hough_foreground(fg_xyz, cfg, up_vector=up_vector)
        hough_count = len(hough_props)
        raw.extend(hough_props)

    # Deduplicate overlapping proposals sharing similar axis & location.
    deduped: list[ForegroundProposal] = []
    airborne_dedup = float(getattr(cfg, "far_bridge_max_range_m", 95.0)) > 150.0
    for cand in raw:
        c_pt = np.asarray(cand.axis_point, dtype=np.float64)
        c_dir = np.asarray(cand.axis_direction, dtype=np.float64)
        duplicate = False
        for kept in deduped:
            k_pt = np.asarray(kept.axis_point, dtype=np.float64)
            k_dir = np.asarray(kept.axis_direction, dtype=np.float64)
            cos_dk = abs(float(c_dir @ k_dir))
            if cos_dk >= 0.96:
                perp = float(np.linalg.norm(np.cross(c_pt - k_pt, k_dir)))
                c_sep = float(np.linalg.norm(c_pt - k_pt))
                if perp <= max(0.6, cfg.corridor_expand_m * 1.5) and c_sep <= 4.0:
                    duplicate = True
                    break
                if airborne_dedup and cos_dk >= 0.985 and perp <= 0.65 and c_sep <= 28.0:
                    duplicate = True
                    break
        if not duplicate:
            deduped.append(cand)
        if len(deduped) >= cfg.max_total_proposals:
            break

    meta = {
        "hough_proposals": hough_count,
        "pca_proposals": pca_report.emitted,
        "pca_insufficient": pca_report.insufficient_neighbourhood,
        "pca_below_linearity": pca_report.below_linearity,
        "pca_below_extent": pca_report.below_extent,
        "deduped_proposals": len(deduped),
    }
    return tuple(deduped), meta
