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


def _connected_components_3d(xyz: np.ndarray, radius_m: float) -> list[np.ndarray]:
    """Deterministic Euclidean connected components via voxel-accelerated C-level csgraph."""
    n = len(xyz)
    if n == 0:
        return []
    if n == 1:
        return [np.array([0], dtype=np.int64)]

    # For large foreground clouds, collapse dense points into fine 0.15 m voxels
    # before radius graph construction so crowded pedestrian/clutter blobs never
    # trigger O(k^2) pairwise edge blowups.
    if n > 200 and radius_m > 0.35:
        cell = min(0.15, radius_m * 0.12)
        ijk = np.floor(xyz / cell).astype(np.int64)
        shifted = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
        keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        uniq_keys, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
        m = uniq_keys.size
        if m < n:
            rep_xyz = xyz[first_idx]
            tree = cKDTree(rep_xyz)
            pairs = tree.query_pairs(radius_m, output_type="ndarray")
            if pairs.size == 0:
                vox_labels = np.arange(m, dtype=np.int32)
                n_comp = m
            else:
                ones = np.ones(len(pairs), dtype=np.int8)
                graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(m, m))
                n_comp, vox_labels = sparse_connected_components(graph, directed=False)
            pt_labels = vox_labels[inv]
        else:
            tree = cKDTree(xyz)
            pairs = tree.query_pairs(radius_m, output_type="ndarray")
            if pairs.size == 0:
                pt_labels = np.arange(n, dtype=np.int32)
                n_comp = n
            else:
                ones = np.ones(len(pairs), dtype=np.int8)
                graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
                n_comp, pt_labels = sparse_connected_components(graph, directed=False)
    else:
        tree = cKDTree(xyz)
        pairs = tree.query_pairs(radius_m, output_type="ndarray")
        if pairs.size == 0:
            pt_labels = np.arange(n, dtype=np.int32)
            n_comp = n
        else:
            ones = np.ones(len(pairs), dtype=np.int8)
            graph = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            n_comp, pt_labels = sparse_connected_components(graph, directed=False)

    order = np.argsort(pt_labels, kind="mergesort")
    sorted_labels = pt_labels[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_labels[1:] != sorted_labels[:-1])))
    ends = np.concatenate((starts[1:], [n]))
    components: list[np.ndarray] = [
        np.sort(order[st:en].astype(np.int64, copy=False))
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
        q_lo, q_hi = np.quantile(bal_proj, [0.20, 0.80])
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
) -> tuple[tuple[ForegroundProposal, ...], PcaReport]:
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
        return (), PcaReport(0, 0, 0, 0, 0)
    xyz = pts[:, :3]
    finite_idx = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    if finite_idx.size < cfg.pca_min_points:
        return (), PcaReport(0, 0, 0, 0, 0)
    valid_xyz = xyz[finite_idx]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    components = _connected_components_3d(valid_xyz, cfg.pca_cluster_radius_m)
    # Sort deterministically by size descending then lowest index.
    components.sort(key=lambda c: (-c.size, int(c[0])))

    bal_vox = float(getattr(cfg, "pca_balance_voxel_m", 0.0))
    emitted: list[ForegroundProposal] = []
    insufficient = below_lin = below_ext = merged = 0
    for comp in components:
        if len(emitted) >= cfg.pca_max_proposals:
            break
        if comp.size < cfg.pca_min_points:
            insufficient += 1
            continue
        region = valid_xyz[comp]
        status, centroid, direction = _fit_pca_candidate(region, region, cfg, up)
        if status != "ok" and bal_vox > 0.0:
            bal_pts, imbalance = _voxel_balance_points(region, bal_vox)
            if imbalance >= 4.0 and len(bal_pts) >= 6:
                status, centroid, direction = _fit_pca_candidate(bal_pts, region, cfg, up)
        if status == "below_ext":
            below_ext += 1
            continue
        if status != "ok" or centroid is None or direction is None:
            below_lin += 1
            continue

        emitted.append(ForegroundProposal(
            kind="foreground_pca",
            member_indices=finite_idx[comp],
            axis_point=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            axis_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
            range_layer_m=None,
        ))
    return tuple(emitted), PcaReport(insufficient, below_lin, below_ext, merged, len(emitted))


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
    if cfg.enable_pca:
        pca_props, pca_report = propose_pca_foreground(fg_xyz, cfg, up_vector=up_vector)
        raw.extend(pca_props)
    if cfg.enable_hough:
        hough_props = propose_hough_foreground(fg_xyz, cfg, up_vector=up_vector)
        hough_count = len(hough_props)
        raw.extend(hough_props)

    # Deduplicate overlapping proposals sharing similar axis & location.
    deduped: list[ForegroundProposal] = []
    for cand in raw:
        c_pt = np.asarray(cand.axis_point, dtype=np.float64)
        c_dir = np.asarray(cand.axis_direction, dtype=np.float64)
        duplicate = False
        for kept in deduped:
            k_pt = np.asarray(kept.axis_point, dtype=np.float64)
            k_dir = np.asarray(kept.axis_direction, dtype=np.float64)
            if abs(float(c_dir @ k_dir)) >= 0.96:
                perp = float(np.linalg.norm(np.cross(c_pt - k_pt, k_dir)))
                if perp <= max(0.6, cfg.corridor_expand_m * 1.5) and float(np.linalg.norm(c_pt - k_pt)) <= 4.0:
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
