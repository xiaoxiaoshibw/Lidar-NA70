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

import numpy as np

from .config import PlaygroundGroundConfig


GROUND_RELIABLE = "GROUND_RELIABLE"
GROUND_DEGRADED_FAR = "GROUND_DEGRADED_FAR"
GROUND_UNKNOWN = "GROUND_UNKNOWN"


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
    _, first_idx = np.unique(ijk, axis=0, return_index=True)
    sample = xyz[np.sort(first_idx)]
    rng = np.random.default_rng(cfg.fixed_seed)
    if len(sample) > cfg.sample_limit:
        chosen = rng.choice(len(sample), size=cfg.sample_limit, replace=False)
        sample = sample[np.sort(chosen)]

    sample_count = len(sample)
    if sample_count < max(3, cfg.min_inlier_count):
        return _unknown("INSUFFICIENT_POINTS", sample_count=sample_count)

    best_count = 0
    best_inliers = None
    thresh = cfg.inlier_thresh_m
    min_nz = cfg.min_normal_z

    for _ in range(cfg.ransac_iterations):
        idx3 = rng.choice(sample_count, size=3, replace=False)
        p0, p1, p2 = sample[idx3[0]], sample[idx3[1]], sample[idx3[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-5:
            continue
        normal = normal / norm
        if normal[2] < 0.0:
            normal = -normal
        if normal[2] < min_nz:
            continue
        offset = -float(normal @ p0)
        dist = np.abs(sample @ normal + offset)
        inliers = dist <= thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers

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
            _, far_first = np.unique(far_ijk, axis=0, return_index=True)
            far_sample = far_xyz[np.sort(far_first)]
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
