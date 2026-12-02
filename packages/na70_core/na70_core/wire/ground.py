"""Prior-free candidate ground plane estimation, quality gates, and leveling.

Fits a dominant candidate ground plane from initial fixed-sensor background
returns without manual X/Y/Z crop priors, measures near/far consistency, and
returns an explicit quality status:
  * GROUND_RELIABLE      - consistent plane across near and far bins;
  * GROUND_DEGRADED_FAR  - consistent near/mid plane, degraded consistency at
                           far range (reports ``reliable_max_range_m``);
  * GROUND_UNKNOWN       - insufficient, non-finite, sloped, or inconsistent
                           plane; callers MUST NOT silently hard-filter by
                           height when GROUND_UNKNOWN.

The fitted plane is an uncalibrated candidate ground surface in sensor
coordinates, NOT gravity-calibrated vertical truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .config import PlaygroundGroundConfig


GROUND_RELIABLE = "GROUND_RELIABLE"
GROUND_DEGRADED_FAR = "GROUND_DEGRADED_FAR"
GROUND_UNKNOWN = "GROUND_UNKNOWN"

GROUND_CZM_RELIABLE = "GROUND_CZM_RELIABLE"
GROUND_CZM_DEGRADED = "GROUND_CZM_DEGRADED"
GROUND_CZM_UNKNOWN = "GROUND_CZM_UNKNOWN"


def _rotation_normal_to_z(normal: np.ndarray) -> np.ndarray:
    """Compute exact 3x3 rotation matrix R such that R @ normal == (0, 0, 1)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(n @ target, -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(n, target)
    s = float(np.linalg.norm(axis))
    u = axis / s
    K = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - dot) * (K @ K)


@dataclass(frozen=True)
class GroundModel:
    status: str
    reason: str | None
    normal: tuple[float, float, float] | None
    offset_m: float | None
    level_rotation: tuple[tuple[float, float, float], ...] | None
    inlier_count: int
    sample_count: int
    inlier_ratio: float
    median_residual_m: float | None
    p95_residual_m: float | None
    reliable_max_range_m: float | None
    range_profile: tuple[dict, ...] = ()

    @property
    def is_usable(self) -> bool:
        return self.status in (GROUND_RELIABLE, GROUND_DEGRADED_FAR) and self.normal is not None

    @property
    def up_vector(self) -> np.ndarray:
        if self.normal is not None:
            return np.asarray(self.normal, dtype=np.float64)
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def signed_heights(self, points: np.ndarray) -> np.ndarray | None:
        """Return signed normal distance to the candidate plane, or None if unknown."""
        if not self.is_usable or self.normal is None or self.offset_m is None:
            return None
        xyz = np.asarray(points, dtype=np.float64)[:, :3]
        n = np.asarray(self.normal, dtype=np.float64)
        return xyz @ n + float(self.offset_m)

    def level_points(self, points: np.ndarray) -> np.ndarray:
        """Rotate points around sensor origin so candidate normal aligns with +Z."""
        pts = np.asarray(points, dtype=np.float64)
        if not self.is_usable or self.level_rotation is None or len(pts) == 0:
            return pts.copy()
        R = np.asarray(self.level_rotation, dtype=np.float64)
        out = pts.copy()
        out[:, :3] = pts[:, :3] @ R.T
        return out

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "calibrated": False,
            "normal": list(self.normal) if self.normal is not None else None,
            "offset_m": self.offset_m,
            "level_rotation": [list(row) for row in self.level_rotation]
            if self.level_rotation is not None else None,
            "inlier_count": int(self.inlier_count),
            "sample_count": int(self.sample_count),
            "inlier_ratio": float(self.inlier_ratio),
            "median_residual_m": self.median_residual_m,
            "p95_residual_m": self.p95_residual_m,
            "reliable_max_range_m": self.reliable_max_range_m,
            "range_profile": [dict(row) for row in self.range_profile],
        }


def _unknown(reason: str, *, sample_count: int = 0, inlier_count: int = 0,
             inlier_ratio: float = 0.0, median_residual_m: float | None = None,
             p95_residual_m: float | None = None) -> GroundModel:
    return GroundModel(
        status=GROUND_UNKNOWN,
        reason=reason,
        normal=None,
        offset_m=None,
        level_rotation=None,
        inlier_count=inlier_count,
        sample_count=sample_count,
        inlier_ratio=inlier_ratio,
        median_residual_m=median_residual_m,
        p95_residual_m=p95_residual_m,
        reliable_max_range_m=None,
        range_profile=(),
    )


def _first_unique_ijk_indices(ijk: np.ndarray) -> np.ndarray:
    """Return sorted first-occurrence row indices for integer (N, 3) voxel coords (~10x faster than axis=0 unique)."""
    if len(ijk) <= 1:
        return np.arange(len(ijk), dtype=np.int64)
    lo = int(ijk.min())
    hi = int(ijk.max())
    if lo >= -(1 << 20) and hi <= ((1 << 20) - 1):
        off = np.int64(1 << 20)
        keys = ((ijk[:, 0] + off) << 42) | ((ijk[:, 1] + off) << 21) | (ijk[:, 2] + off)
        _, first_idx = np.unique(keys, return_index=True)
        return np.sort(first_idx)
    _, first_idx = np.unique(ijk, axis=0, return_index=True)
    return np.sort(first_idx)


def fit_candidate_ground(
    points: np.ndarray,
    cfg: PlaygroundGroundConfig | None = None,
) -> GroundModel:
    """Estimate a candidate ground plane without fixed spatial crop priors."""
    cfg = cfg or PlaygroundGroundConfig()
    if not cfg.enabled:
        return _unknown("DISABLED")

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return _unknown("EMPTY_INPUT")
    xyz = pts[:, :3]
    finite = np.isfinite(xyz).all(axis=1)
    if not np.any(finite):
        return _unknown("EMPTY_INPUT")
    xyz_all = xyz[finite]
    ranges_all = np.linalg.norm(xyz_all, axis=1)
    r_lo, r_hi = cfg.range_bounds_m
    keep = (ranges_all >= r_lo) & (ranges_all <= r_hi) & (ranges_all > 1e-3)
    xyz = xyz_all[keep]
    if len(xyz) < 3:
        return _unknown("INSUFFICIENT_POINTS", sample_count=len(xyz))

    # Voxel downsample so near-range density does not bias the global plane.
    ijk = np.floor(xyz / cfg.voxel_downsample_m).astype(np.int64)
    sample = xyz[_first_unique_ijk_indices(ijk)]
    rng = np.random.default_rng(cfg.fixed_seed)
    if len(sample) > cfg.sample_limit:
        chosen = rng.choice(len(sample), size=cfg.sample_limit, replace=False)
        sample = sample[np.sort(chosen)]

    sample_count = len(sample)
    if sample_count < max(3, cfg.min_inlier_count):
        return _unknown("INSUFFICIENT_POINTS", sample_count=sample_count)

    best_count = 0
    best_inliers = None
    thresh = float(cfg.inlier_thresh_m)
    min_nz = float(cfg.min_normal_z)

    # Vectorized deterministic 3-point batch RANSAC (replaces 300-iteration Python loop).
    n_iter = int(cfg.ransac_iterations)
    idx0 = rng.integers(0, sample_count, size=n_iter)
    off1 = rng.integers(1, sample_count, size=n_iter)
    idx1 = (idx0 + off1) % sample_count
    off2 = rng.integers(1, sample_count - 1, size=n_iter)
    idx2 = (idx0 + np.where(off2 >= off1, off2 + 1, off2)) % sample_count

    p0 = sample[idx0]
    normals = np.cross(sample[idx1] - p0, sample[idx2] - p0)
    norms = np.linalg.norm(normals, axis=1)
    valid_n = np.isfinite(norms) & (norms >= 1e-5)
    if np.any(valid_n):
        p0_v = p0[valid_n]
        n_v = normals[valid_n] / norms[valid_n, None]
        flip = n_v[:, 2] < 0.0
        if np.any(flip):
            n_v = np.where(flip[:, None], -n_v, n_v)
        upright = n_v[:, 2] >= min_nz
        if np.any(upright):
            n_u = n_v[upright]
            p0_u = p0_v[upright]
            off_u = -np.einsum("ij,ij->i", n_u, p0_u)

            # Chunked float32 BLAS scoring keeps peak temp memory < 4 MB even at 12k samples.
            sample32 = sample.astype(np.float32, copy=False)
            n32 = n_u.astype(np.float32, copy=False)
            off32 = off_u.astype(np.float32, copy=False)
            thresh32 = np.float32(thresh)
            chunk = 64
            best_k = -1
            for st in range(0, len(n32), chunk):
                en = min(len(n32), st + chunk)
                dist_blk = np.abs(n32[st:en] @ sample32.T + off32[st:en, None])
                cnts = np.count_nonzero(dist_blk <= thresh32, axis=1)
                loc_max_i = int(np.argmax(cnts))
                loc_max = int(cnts[loc_max_i])
                if loc_max > best_count:
                    best_count = loc_max
                    best_k = st + loc_max_i
            if best_k >= 0:
                # Recompute winning inlier mask in exact float64.
                dist_best = np.abs(sample @ n_u[best_k] + off_u[best_k])
                best_inliers = dist_best <= thresh
                best_count = int(np.count_nonzero(best_inliers))

    if best_inliers is None or best_count < cfg.min_inlier_count:
        return _unknown(
            "NO_VALID_PLANE",
            sample_count=sample_count,
            inlier_count=best_count,
            inlier_ratio=best_count / max(sample_count, 1),
        )

    # Least-squares SVD refit on inliers.
    inlier_pts = sample[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    if normal[2] < min_nz:
        return _unknown("SLOPE_EXCEEDED", sample_count=sample_count, inlier_count=best_count)
    offset = -float(normal @ centroid)

    signed_all = sample @ normal + offset
    abs_all = np.abs(signed_all)
    final_inliers = abs_all <= thresh
    final_count = int(final_inliers.sum())
    inlier_ratio = float(final_count / max(sample_count, 1))
    if final_count < cfg.min_inlier_count or inlier_ratio < cfg.min_inlier_ratio:
        return _unknown(
            "LOW_INLIER_SUPPORT",
            sample_count=sample_count,
            inlier_count=final_count,
            inlier_ratio=inlier_ratio,
        )

    inlier_res = abs_all[final_inliers]
    med_res = float(np.median(inlier_res))
    p95_res = float(np.quantile(inlier_res, 0.95))
    if med_res > cfg.max_median_residual_m:
        return _unknown(
            "HIGH_RESIDUAL",
            sample_count=sample_count,
            inlier_count=final_count,
            inlier_ratio=inlier_ratio,
            median_residual_m=med_res,
            p95_residual_m=p95_res,
        )

    # Range-banded consistency profile on points near ground level (|h| <= 1.0 m)
    # so elevated background structures do not distort ground flatness metrics.
    # Evaluate profile out to `profile_max_range_m` using the plane fitted on
    # `range_bounds_m` so clean near/mid plane fitting is never tilted by far
    # grazing returns while verified flat ground still guards 95..120 m.
    prof_hi = max(float(r_hi), float(cfg.profile_max_range_m))
    if prof_hi > r_hi + 1e-6:
        far_keep = (ranges_all > r_hi) & (ranges_all <= prof_hi)
        if np.any(far_keep):
            far_xyz = xyz_all[far_keep]
            far_ijk = np.floor(far_xyz / cfg.voxel_downsample_m).astype(np.int64)
            far_sample = far_xyz[_first_unique_ijk_indices(far_ijk)]
            prof_pts = np.vstack([sample, far_sample])
        else:
            prof_pts = sample
    else:
        prof_pts = sample
    prof_abs = np.abs(prof_pts @ normal + offset)
    prof_r = np.linalg.norm(prof_pts, axis=1)
    band_edges = np.arange(np.floor(r_lo / 10.0) * 10.0, np.ceil(prof_hi / 10.0) * 10.0 + 1e-6, 10.0)
    if band_edges.size < 2:
        band_edges = np.array([r_lo, prof_hi], dtype=np.float64)
    profile = []
    reliable_max = None
    far_degraded = False
    for lo, hi in zip(band_edges[:-1], band_edges[1:]):
        band_mask = (prof_r >= lo) & (prof_r < hi) & (prof_abs <= 1.0)
        band_n = int(band_mask.sum())
        if band_n < 15:
            continue
        band_res = prof_abs[band_mask]
        band_ratio = float((band_res <= thresh).mean())
        band_med = float(np.median(band_res))
        profile.append({
            "range_min_m": float(lo),
            "range_max_m": float(hi),
            "ground_band_points": band_n,
            "inlier_ratio": round(band_ratio, 4),
            "median_residual_m": round(band_med, 4),
        })
        if band_ratio >= cfg.far_min_inlier_ratio:
            reliable_max = float(hi)
        elif lo >= cfg.far_check_range_m:
            far_degraded = True

    R = _rotation_normal_to_z(normal)
    status = GROUND_DEGRADED_FAR if far_degraded else GROUND_RELIABLE
    reason = "FAR_CONSISTENCY_DEGRADED" if far_degraded else None
    return GroundModel(
        status=status,
        reason=reason,
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        offset_m=float(offset),
        level_rotation=tuple(tuple(float(v) for v in row) for row in R),
        inlier_count=final_count,
        sample_count=sample_count,
        inlier_ratio=inlier_ratio,
        median_residual_m=med_res,
        p95_residual_m=p95_res,
        reliable_max_range_m=reliable_max if reliable_max is not None else float(r_hi),
        range_profile=tuple(profile),
    )


# ---------------------------------------------------------------------------
# S0.1: INS gravity-aligned simplified Concentric Zone Model (CZM) terrain filter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConcentricZonePatch:
    """Local terrain plane fitted inside one (ring, azimuth-sector) cell in gravity-leveled frame."""

    ring_index: int
    sector_index: int
    range_min_m: float
    range_max_m: float
    az_min_deg: float
    az_max_deg: float
    normal_leveled: tuple[float, float, float]
    offset_leveled_m: float
    inlier_count: int
    total_points: int
    rms_m: float
    minor_extent_m: float
    major_extent_m: float

    def to_dict(self) -> dict:
        return {
            "ring_index": int(self.ring_index),
            "sector_index": int(self.sector_index),
            "range_bounds_m": [round(float(self.range_min_m), 2), round(float(self.range_max_m), 2)],
            "az_bounds_deg": [round(float(self.az_min_deg), 2), round(float(self.az_max_deg), 2)],
            "normal_leveled": [round(float(v), 5) for v in self.normal_leveled],
            "offset_leveled_m": round(float(self.offset_leveled_m), 4),
            "inlier_count": int(self.inlier_count),
            "total_points": int(self.total_points),
            "rms_m": round(float(self.rms_m), 4),
            "minor_extent_m": round(float(self.minor_extent_m), 3),
            "major_extent_m": round(float(self.major_extent_m), 3),
        }


@dataclass(frozen=True)
class ConcentricZoneGroundModel:
    """Gravity-aligned Concentric Zone Model (CZM) for sloped / undulating airborne terrain.

    Strictly protects suspended wires:
      1. Zones without sufficient 2D continuous horizontal extent (e.g. an isolated 1D wire
         or vertical transmission pylon) never form a terrain patch.
      2. Points falling in zones without a verified terrain patch are NEVER filtered.
      3. Within verified terrain zones, only points with ``z_above_local_terrain <= clearance``
         are classified as terrain; suspended wires above local terrain remain 100% intact.
    """

    status: str
    reason: str | None
    up_vector: tuple[float, float, float]
    level_rotation: tuple[tuple[float, float, float], ...]
    ring_edges_m: tuple[float, ...]
    sector_deg: float
    az_half_fov_deg: float
    terrain_clearance_m: float
    zones: tuple[ConcentricZonePatch, ...] = ()
    evaluated_zone_count: int = 0

    @property
    def is_usable(self) -> bool:
        return self.status in (GROUND_CZM_RELIABLE, GROUND_CZM_DEGRADED) and len(self.zones) > 0

    def _zone_lookup(self) -> dict[tuple[int, int], ConcentricZonePatch]:
        return {(z.ring_index, z.sector_index): z for z in self.zones}

    def heights_above_terrain(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(height_above_terrain_m, has_terrain_mask)`` in gravity-leveled vertical meters."""
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts) if pts.ndim == 2 else 0
        heights = np.full(n, np.nan, dtype=np.float64)
        has_terrain = np.zeros(n, dtype=bool)
        if n == 0 or pts.shape[1] < 3 or not self.is_usable:
            return heights, has_terrain

        xyz = pts[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        if not np.any(finite):
            return heights, has_terrain

        R = np.asarray(self.level_rotation, dtype=np.float64)
        xyz_lvl = xyz[finite] @ R.T
        r_xy = np.hypot(xyz_lvl[:, 0], xyz_lvl[:, 1])
        az_deg = np.degrees(np.arctan2(xyz_lvl[:, 1], np.maximum(xyz_lvl[:, 0], 1e-6)))

        edges = np.asarray(self.ring_edges_m, dtype=np.float64)
        n_rings = len(edges) - 1
        n_sectors = max(1, int(np.ceil((2.0 * self.az_half_fov_deg) / self.sector_deg)))

        ring_id = np.searchsorted(edges, r_xy, side="right") - 1
        sec_id = np.floor((az_deg + self.az_half_fov_deg) / self.sector_deg).astype(np.int64)
        in_grid = (
            (xyz_lvl[:, 0] > 0.0)
            & (ring_id >= 0)
            & (ring_id < n_rings)
            & (sec_id >= 0)
            & (sec_id < n_sectors)
        )
        if not np.any(in_grid):
            return heights, has_terrain

        fin_indices = np.flatnonzero(finite)
        lookup = self._zone_lookup()
        # Vectorized evaluation per verified zone patch (typically <= 20 patches -> <0.1 ms)
        g_pos = np.flatnonzero(in_grid)
        g_ring = ring_id[g_pos]
        g_sec = sec_id[g_pos]
        g_pts = xyz_lvl[g_pos]
        for (ri, si), patch in lookup.items():
            m = (g_ring == ri) & (g_sec == si)
            if not np.any(m):
                continue
            p_sub = g_pts[m]
            n_vec = np.asarray(patch.normal_leveled, dtype=np.float64)
            # Vertical height above tilted local terrain plane: (n . p + d) / n_z
            signed_perp = p_sub @ n_vec + float(patch.offset_leveled_m)
            z_above = signed_perp / max(float(n_vec[2]), 0.5)
            out_idx = fin_indices[g_pos[m]]
            heights[out_idx] = z_above
            has_terrain[out_idx] = True
        return heights, has_terrain

    def non_terrain_mask(
        self,
        points: np.ndarray,
        *,
        clearance_m: float | None = None,
    ) -> np.ndarray:
        """Return boolean mask of points to KEEP (protects all open-sky & suspended wire points)."""
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts) if pts.ndim == 2 else 0
        if n == 0:
            return np.zeros((0,), dtype=bool)
        if not self.is_usable:
            return np.ones(n, dtype=bool)
        clr = float(self.terrain_clearance_m if clearance_m is None else clearance_m)
        heights, has_terrain = self.heights_above_terrain(pts)
        is_terrain = has_terrain & np.isfinite(heights) & (heights <= clr)
        return ~is_terrain

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "up_vector": [round(float(v), 6) for v in self.up_vector],
            "ring_edges_m": [float(v) for v in self.ring_edges_m],
            "sector_deg": float(self.sector_deg),
            "az_half_fov_deg": float(self.az_half_fov_deg),
            "terrain_clearance_m": float(self.terrain_clearance_m),
            "reliable_zone_count": int(len(self.zones)),
            "evaluated_zone_count": int(self.evaluated_zone_count),
            "zones": [z.to_dict() for z in self.zones],
        }


def _czm_unknown(
    reason: str,
    up_u: np.ndarray,
    R_lvl: np.ndarray,
    cfg: PlaygroundGroundConfig,
    *,
    evaluated_zones: int = 0,
) -> ConcentricZoneGroundModel:
    return ConcentricZoneGroundModel(
        status=GROUND_CZM_UNKNOWN,
        reason=reason,
        up_vector=(float(up_u[0]), float(up_u[1]), float(up_u[2])),
        level_rotation=tuple(tuple(float(v) for v in row) for row in R_lvl),
        ring_edges_m=tuple(float(v) for v in cfg.czm_ring_edges_m),
        sector_deg=float(cfg.czm_sector_deg),
        az_half_fov_deg=float(cfg.czm_az_half_fov_deg),
        terrain_clearance_m=float(cfg.czm_terrain_clearance_m),
        zones=(),
        evaluated_zone_count=int(evaluated_zones),
    )


def fit_concentric_zone_ground(
    points: np.ndarray,
    cfg: PlaygroundGroundConfig | None = None,
    *,
    up_vector: np.ndarray | tuple[float, float, float] | None = None,
    return_keep_mask: bool = False,
) -> ConcentricZoneGroundModel | tuple[ConcentricZoneGroundModel, np.ndarray]:
    """Fit gravity-aligned simplified Concentric Zone Model (CZM) terrain patches.

    Designed for NA70 35 deg x 70 deg forward-looking airborne scenes with sloped hills,
    ridges, or undulating ground. Strictly causal (operates only on the supplied points).
    """
    cfg = cfg or PlaygroundGroundConfig()
    up_raw = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = float(np.linalg.norm(up_raw))
    up_u = up_raw / up_n if (np.isfinite(up_n) and up_n > 1e-9) else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_lvl = _rotation_normal_to_z(up_u)

    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts) if pts.ndim == 2 else 0

    def _ret_unk(reason: str, evaluated_zones: int = 0):
        m = _czm_unknown(reason, up_u, R_lvl, cfg, evaluated_zones=evaluated_zones)
        if return_keep_mask:
            return m, np.ones(n_pts, dtype=bool)
        return m

    if not cfg.czm_enabled:
        return _ret_unk("CZM_DISABLED")

    if pts.ndim != 2 or pts.shape[1] < 3 or n_pts < max(int(cfg.czm_min_zone_points), 24):
        return _ret_unk("EMPTY_INPUT")
    xyz = pts[:, :3]
    all_finite = bool(np.isfinite(xyz).all())
    if all_finite:
        xyz_f = xyz
        fin_idx_all = None
    else:
        finite = np.isfinite(xyz).all(axis=1)
        if not np.any(finite):
            return _ret_unk("EMPTY_INPUT")
        fin_idx_all = np.flatnonzero(finite)
        xyz_f = xyz[fin_idx_all]
    min_horiz = float(cfg.czm_min_horizontal_extent_m)
    xyz_lvl = xyz_f @ R_lvl.T

    edges = np.asarray(cfg.czm_ring_edges_m, dtype=np.float64)
    n_rings = len(edges) - 1
    sec_deg = float(cfg.czm_sector_deg)
    half_fov = float(cfg.czm_az_half_fov_deg)
    n_sectors = max(1, int(np.ceil((2.0 * half_fov) / sec_deg)))
    min_pts = int(cfg.czm_min_zone_points)

    # Filter strictly forward points before trig/binning (exact equivalent of xyz_lvl[:, 0] > 0.0)
    fwd_mask = xyz_lvl[:, 0] > 0.0
    if int(np.count_nonzero(fwd_mask)) < min_pts:
        return _ret_unk("NO_POINTS_IN_CZM_FOV")
    fwd_pos = np.flatnonzero(fwd_mask)
    f_pts = xyz_lvl[fwd_pos]

    r_xy = np.hypot(f_pts[:, 0], f_pts[:, 1])
    # Exact mathematical necessary condition in gravity-leveled frame:
    # every zone requires (z_r.max() - z_r.min()) >= min_horiz; if global leveled r_xy span < min_horiz,
    # no zone can possibly qualify (100% attitude-invariant because evaluated AFTER R_lvl leveling).
    if float(r_xy.max() - r_xy.min()) < min_horiz:
        return _ret_unk("NO_VALID_TERRAIN_ZONES")

    ring_id = np.searchsorted(edges, r_xy, side="right") - 1
    az_deg = np.degrees(np.arctan2(f_pts[:, 1], np.maximum(f_pts[:, 0], 1e-6)))
    sec_id = np.floor((az_deg + half_fov) / sec_deg).astype(np.int64)
    in_grid = (
        (ring_id >= 0)
        & (ring_id < n_rings)
        & (sec_id >= 0)
        & (sec_id < n_sectors)
    )
    if int(np.count_nonzero(in_grid)) < min_pts:
        return _ret_unk("NO_POINTS_IN_CZM_FOV")

    ig_pos = np.flatnonzero(in_grid)
    g_pts = f_pts[ig_pos]
    g_ring = ring_id[ig_pos]
    g_sec = sec_id[ig_pos]
    g_r = r_xy[ig_pos]
    g_az = az_deg[ig_pos]
    if float(g_r.max() - g_r.min()) < min_horiz:
        return _ret_unk("NO_VALID_TERRAIN_ZONES")

    zone_key = g_ring * n_sectors + g_sec
    n_zones = n_rings * n_sectors
    z_counts = np.bincount(zone_key, minlength=n_zones)
    active_zones = np.flatnonzero(z_counts >= min_pts)
    if active_zones.size == 0:
        return _ret_unk("NO_VALID_TERRAIN_ZONES")

    seed_q = float(cfg.czm_seed_quantile)
    inlier_thr = float(cfg.czm_inlier_thresh_m)
    min_nz = float(cfg.czm_min_normal_z)
    max_rms = float(cfg.czm_max_plane_rms_m)

    patches: list[ConcentricZonePatch] = []
    keep_mask = np.ones(n_pts, dtype=bool) if return_keep_mask else None
    if return_keep_mask:
        base_idx = fwd_pos[ig_pos]
        fin_grid_idx = base_idx if fin_idx_all is None else fin_idx_all[base_idx]
    else:
        fin_grid_idx = None
    clr_m = float(cfg.czm_terrain_clearance_m)
    evaluated_zones = 0

    for zk in active_zones.tolist():
        evaluated_zones += 1
        idx_z = np.flatnonzero(zone_key == zk)
        cnt = int(idx_z.size)
        z_pts = g_pts[idx_z]
        ri, si = divmod(int(zk), n_sectors)
        r_lo, r_hi = float(edges[ri]), float(edges[ri + 1])
        az_lo = -half_fov + si * sec_deg
        az_hi = min(half_fov, az_lo + sec_deg)

        # Quick 2D horizontal support & radial spread pre-check:
        # rejects 1D wires AND multi-phase parallel HV corridors (e.g. 3 phases spanning 7 m
        # radially while real sloped hillsides span >= 10 m continuously in 2D).
        z_r = g_r[idx_z]
        if float(z_r.max() - z_r.min()) < min_horiz:
            continue
        xy_c = z_pts[:, :2] - z_pts[:, :2].mean(axis=0)
        c00 = float(np.dot(xy_c[:, 0], xy_c[:, 0])) / float(cnt)
        c11 = float(np.dot(xy_c[:, 1], xy_c[:, 1])) / float(cnt)
        c01 = float(np.dot(xy_c[:, 0], xy_c[:, 1])) / float(cnt)
        tot_xy = c00 + c11
        ev1_xy = 0.5 * (tot_xy + math.hypot(c00 - c11, 2.0 * c01))
        if tot_xy < 1e-4 or float(ev1_xy / tot_xy) > 0.94:
            continue

        # O(cnt) sub-cell lowest-elevation seeding across 3 radial x 2 azimuth sub-strips via np.partition
        # (bit-identical selection set to lexsort while avoiding O(N log N) 2-key sorting).
        z_az = g_az[idx_z]
        sub_r = np.clip(((z_r - r_lo) * (3.0 / max(r_hi - r_lo, 1e-3))).astype(np.int64), 0, 2)
        sub_a = np.clip(((z_az - az_lo) * (2.0 / max(az_hi - az_lo, 1e-3))).astype(np.int64), 0, 1)
        sub_id = sub_r * 2 + sub_a
        z_col = z_pts[:, 2]
        seed_mask = np.zeros(cnt, dtype=bool)
        sub_counts = np.bincount(sub_id, minlength=6)
        eff_q = max(seed_q, 0.30)
        for sid_v in range(6):
            sc = int(sub_counts[sid_v])
            if sc == 0:
                continue
            k_keep = max(2, int(math.ceil(sc * eff_q)))
            sm = sub_id == sid_v
            if sc <= k_keep:
                seed_mask[sm] = True
            else:
                z_sub = z_col[sm]
                z_cut = float(np.partition(z_sub, k_keep - 1)[k_keep - 1])
                seed_mask[sm] = z_sub <= z_cut + 1e-6
        if int(np.count_nonzero(seed_mask)) < 6:
            k_all = max(6, int(math.ceil(cnt * seed_q)))
            z_cut = float(np.partition(z_col, min(cnt - 1, k_all - 1))[min(cnt - 1, k_all - 1)])
            seed_mask = z_col <= z_cut + 1e-6

        seed_pts = z_pts[seed_mask]
        if len(seed_pts) < 6:
            continue

        # 2-pass iterative eigendecomposition plane fit on lowest-envelope terrain seeds
        # (3x3 eigh is ~4x faster than full N x 3 SVD while mathematically identical).
        normal = None
        offset = 0.0
        inlier_mask = np.zeros(cnt, dtype=bool)
        cur_pts = seed_pts
        for _ in range(2):
            if len(cur_pts) < 4:
                normal = None
                break
            centroid = cur_pts.mean(axis=0)
            rel_c = cur_pts - centroid
            _, evecs = np.linalg.eigh(rel_c.T @ rel_c)
            n_cand = evecs[:, 0]
            if n_cand[2] < 0.0:
                n_cand = -n_cand
            n_norm = float(np.linalg.norm(n_cand))
            if not np.isfinite(n_norm) or n_norm < 1e-9:
                normal = None
                break
            n_cand = n_cand / n_norm
            off_cand = -float(n_cand @ centroid)
            signed = z_pts @ n_cand + off_cand
            inlier_mask = np.abs(signed) <= inlier_thr
            if int(np.count_nonzero(inlier_mask)) < min_pts:
                normal = None
                break
            normal = n_cand
            offset = off_cand
            cur_pts = z_pts[inlier_mask]

        if normal is None or float(normal[2]) < min_nz:
            continue

        in_pts = z_pts[inlier_mask]
        in_cnt = len(in_pts)
        res = np.abs(in_pts @ normal + offset)
        rms = float(np.sqrt(np.mean(res * res)))
        if rms > max_rms:
            continue

        # Suspended-wire & parallel-HV-corridor protection:
        # 1) Inliers must span a genuine 2D surface (minor & major horizontal extent >= min_horiz
        #    and not elongated like a 3-phase ribbon: lin2 <= 0.90).
        # 2) Inliers must populate >= 3 distinct radial depth bins so a thin corridor of parallel
        #    suspended conductors is never mistaken for continuous terrain.
        in_xy = in_pts[:, :2]
        in_xy_c = in_xy - in_xy.mean(axis=0)
        ic00 = float(np.dot(in_xy_c[:, 0], in_xy_c[:, 0])) / float(in_cnt)
        ic11 = float(np.dot(in_xy_c[:, 1], in_xy_c[:, 1])) / float(in_cnt)
        ic01 = float(np.dot(in_xy_c[:, 0], in_xy_c[:, 1])) / float(in_cnt)
        tot2 = ic00 + ic11
        disc2 = math.hypot(ic00 - ic11, 2.0 * ic01)
        ev_maj = 0.5 * (tot2 + disc2)
        lin2 = float(ev_maj / tot2) if tot2 > 1e-12 else 1.0
        if lin2 > 0.90:
            continue
        ang2 = 0.5 * math.atan2(2.0 * ic01, ic00 - ic11)
        ca2, sa2 = math.cos(ang2), math.sin(ang2)
        proj_major = in_xy_c[:, 0] * ca2 + in_xy_c[:, 1] * sa2
        proj_minor = -in_xy_c[:, 0] * sa2 + in_xy_c[:, 1] * ca2
        minor_ext = float(proj_minor.max() - proj_minor.min())
        major_ext = float(proj_major.max() - proj_major.min())
        if minor_ext < min_horiz or major_ext < min_horiz:
            continue
        # Check continuous 2D occupancy across radial depth strips (at least 3 of 4 quartiles)
        in_r = z_r[inlier_mask]
        r_span_in = float(in_r.max() - in_r.min())
        if r_span_in < min_horiz:
            continue
        r_bins = np.clip(((in_r - float(in_r.min())) / max(r_span_in, 1e-3) * 4.0).astype(np.int64), 0, 3)
        if int(np.count_nonzero(np.bincount(r_bins, minlength=4))) < 3:
            continue

        patches.append(
            ConcentricZonePatch(
                ring_index=ri,
                sector_index=si,
                range_min_m=r_lo,
                range_max_m=r_hi,
                az_min_deg=az_lo,
                az_max_deg=az_hi,
                normal_leveled=(float(normal[0]), float(normal[1]), float(normal[2])),
                offset_leveled_m=float(offset),
                inlier_count=int(in_cnt),
                total_points=int(cnt),
                rms_m=rms,
                minor_extent_m=minor_ext,
                major_extent_m=major_ext,
            )
        )
        if keep_mask is not None and fin_grid_idx is not None:
            z_above = (z_pts @ normal + float(offset)) / max(float(normal[2]), 0.5)
            is_terr = np.isfinite(z_above) & (z_above <= clr_m)
            if np.any(is_terr):
                keep_mask[fin_grid_idx[idx_z[is_terr]]] = False

    if not patches:
        return _ret_unk("NO_VALID_TERRAIN_ZONES", evaluated_zones=evaluated_zones)

    status = GROUND_CZM_RELIABLE if len(patches) >= 2 else GROUND_CZM_DEGRADED
    reason = None if status == GROUND_CZM_RELIABLE else "SINGLE_ZONE_TERRAIN_ONLY"
    model = ConcentricZoneGroundModel(
        status=status,
        reason=reason,
        up_vector=(float(up_u[0]), float(up_u[1]), float(up_u[2])),
        level_rotation=tuple(tuple(float(v) for v in row) for row in R_lvl),
        ring_edges_m=tuple(float(v) for v in cfg.czm_ring_edges_m),
        sector_deg=sec_deg,
        az_half_fov_deg=half_fov,
        terrain_clearance_m=clr_m,
        zones=tuple(patches),
        evaluated_zone_count=int(evaluated_zones),
    )
    if return_keep_mask:
        assert keep_mask is not None
        return model, keep_mask
    return model
