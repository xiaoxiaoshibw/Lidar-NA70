"""Range and incidence-angle radiometric intensity normalization for NA70 LiDAR.

All operations are pure NumPy, deterministic, and preserve raw intensity for
source auditability.

Model:
    For surface returns with a known unit normal ``n`` (incidence cosine
    ``cos_alpha = |dot(p / ||p||, n)|``):

        I_norm = clip(I_raw * (r / r_ref)^gamma / max(cos_alpha, c_min), 0, 255)

    For sparse returns / thin wires lacking a reliable surface normal:

        I_norm = clip(I_raw * (r / r_ref)^gamma, 0, 255)

The attenuation exponent ``gamma`` is fitted automatically via robust
range-binned median log-log regression on same-material ground returns when a
reliable ground plane is available, and falls back deterministically to
``cfg.gamma_default`` otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


RADIOMETRY_SCHEMA_VERSION = "na70-radiometry-v1"
RADIOMETRY_STATUS_FITTED = "FITTED_GROUND"
RADIOMETRY_STATUS_DEFAULT = "DEFAULT_FALLBACK"


@dataclass(frozen=True)
class RadiometryConfig:
    enabled: bool = True
    r_ref_m: float = 30.0
    gamma_default: float = 0.35
    gamma_min: float = 0.0
    gamma_max: float = 2.0
    cos_min: float = 0.25
    ground_band_m: float = 0.25
    fit_min_range_m: float = 8.0
    fit_max_range_m: float = 95.0
    fit_range_bin_m: float = 5.0
    fit_min_points: int = 80
    fit_min_bins: int = 3
    fit_min_range_span_m: float = 15.0
    min_raw_intensity: float = 1.0


@dataclass(frozen=True)
class RadiometricModel:
    status: str
    gamma: float
    r_ref_m: float
    cos_min: float
    sample_count: int = 0
    occupied_bins: int = 0
    range_span_m: float = 0.0
    r2_score: float | None = None
    reason: str | None = None
    schema_version: str = RADIOMETRY_SCHEMA_VERSION

    def normalize(
        self,
        points_xyz: np.ndarray,
        raw_intensity: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(intensity_norm, raw_intensity_clean)`` preserving raw values."""
        return normalize_intensity(points_xyz, raw_intensity, self, normals=normals)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "gamma": round(float(self.gamma), 4),
            "r_ref_m": round(float(self.r_ref_m), 3),
            "cos_min": round(float(self.cos_min), 4),
            "sample_count": int(self.sample_count),
            "occupied_bins": int(self.occupied_bins),
            "range_span_m": round(float(self.range_span_m), 3),
            "r2_score": None if self.r2_score is None else round(float(self.r2_score), 4),
            "reason": self.reason,
        }


def default_radiometric_model(
    cfg: RadiometryConfig | None = None,
    *,
    reason: str = "NO_GROUND_SAMPLES",
) -> RadiometricModel:
    c = cfg or RadiometryConfig()
    return RadiometricModel(
        status=RADIOMETRY_STATUS_DEFAULT,
        gamma=float(c.gamma_default),
        r_ref_m=float(c.r_ref_m),
        cos_min=float(c.cos_min),
        reason=reason,
    )


def fit_radiometric_model(
    points_xyz: np.ndarray,
    raw_intensity: np.ndarray | None,
    *,
    ground_normal: np.ndarray | None = None,
    ground_offset_m: float | None = None,
    cfg: RadiometryConfig | None = None,
) -> RadiometricModel:
    """Fit empirical distance attenuation exponent ``gamma`` from ground returns."""
    c = cfg or RadiometryConfig()
    if not c.enabled:
        return default_radiometric_model(c, reason="DISABLED")
    if raw_intensity is None:
        return default_radiometric_model(c, reason="MISSING_INTENSITY")

    pts = np.asarray(points_xyz, dtype=np.float64)
    inten = np.asarray(raw_intensity, dtype=np.float64).reshape(-1)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0 or len(inten) != len(pts):
        return default_radiometric_model(c, reason="EMPTY_OR_MISMATCHED_INPUT")

    xyz = pts[:, :3]
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(inten) & (inten >= float(c.min_raw_intensity))
    if int(finite.sum()) < int(c.fit_min_points):
        return default_radiometric_model(c, reason="INSUFFICIENT_VALID_POINTS")

    xyz = xyz[finite]
    inten = inten[finite]
    ranges = np.linalg.norm(xyz, axis=1)
    in_r = (ranges >= float(c.fit_min_range_m)) & (ranges <= float(c.fit_max_range_m))
    if int(in_r.sum()) < int(c.fit_min_points):
        return default_radiometric_model(c, reason="INSUFFICIENT_IN_RANGE_POINTS")
    xyz = xyz[in_r]
    inten = inten[in_r]
    ranges = ranges[in_r]

    cos_scale = np.ones_like(ranges)
    if ground_normal is not None and ground_offset_m is not None and math.isfinite(float(ground_offset_m)):
        n = np.asarray(ground_normal, dtype=np.float64).reshape(-1)
        n_norm = float(np.linalg.norm(n))
        if n.size == 3 and np.isfinite(n).all() and n_norm > 1e-9:
            n = n / n_norm
            signed_h = xyz @ n + float(ground_offset_m)
            on_ground = np.abs(signed_h) <= float(c.ground_band_m)
            if int(on_ground.sum()) < int(c.fit_min_points):
                return default_radiometric_model(c, reason="INSUFFICIENT_GROUND_INLIERS")
            xyz = xyz[on_ground]
            inten = inten[on_ground]
            ranges = ranges[on_ground]
            cos_alpha = np.abs((xyz @ n) / np.maximum(ranges, 1e-6))
            cos_scale = np.maximum(cos_alpha, float(c.cos_min))

    # Bin by range and use per-bin median to suppress outlier specular marks/painted lines.
    bin_m = max(float(c.fit_range_bin_m), 1.0)
    bin_ids = np.floor((ranges - float(c.fit_min_range_m)) / bin_m).astype(np.int64)
    order = np.argsort(bin_ids, kind="mergesort")
    sb = bin_ids[order]
    sr = ranges[order]
    # Remove incidence angle effect first so fitted gamma is strictly consistent
    # with I_norm = I_raw * (r / r_ref)^gamma / max(cos_alpha, c_min).
    si = inten[order] / cos_scale[order]
    starts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1])))
    ends = np.concatenate((starts[1:], [len(sb)]))

    bin_r: list[float] = []
    bin_i: list[float] = []
    bin_w: list[float] = []
    for st, en in zip(starts.tolist(), ends.tolist()):
        cnt = en - st
        if cnt < 5:
            continue
        med_r = float(np.median(sr[st:en]))
        med_i = float(np.median(si[st:en]))
        if med_r > 0.0 and med_i > 0.0:
            bin_r.append(med_r)
            bin_i.append(med_i)
            bin_w.append(min(float(cnt), 200.0))

    if len(bin_r) < int(c.fit_min_bins):
        return default_radiometric_model(
            c,
            reason=f"INSUFFICIENT_RANGE_BINS({len(bin_r)}<{c.fit_min_bins})",
        )
    r_arr = np.asarray(bin_r, dtype=np.float64)
    i_arr = np.asarray(bin_i, dtype=np.float64)
    w_arr = np.asarray(bin_w, dtype=np.float64)
    r_span = float(r_arr.max() - r_arr.min())
    if r_span < float(c.fit_min_range_span_m):
        return default_radiometric_model(
            c,
            reason=f"INSUFFICIENT_RANGE_SPAN({r_span:.1f}<{c.fit_min_range_span_m:.1f})",
        )

    # Weighted linear regression: log(I_adj) = a - gamma * log(r / r_ref)
    x = np.log(r_arr / max(float(c.r_ref_m), 1e-3))
    y = np.log(i_arr)
    w_sum = float(w_arr.sum())
    x_mean = float(np.dot(w_arr, x)) / w_sum
    y_mean = float(np.dot(w_arr, y)) / w_sum
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(w_arr, dx * dx))
    if sxx <= 1e-9 or not math.isfinite(sxx):
        return default_radiometric_model(c, reason="DEGENERATE_LOG_RANGE")

    slope = float(np.dot(w_arr, dx * dy)) / sxx
    gamma_raw = -slope
    if not math.isfinite(gamma_raw):
        return default_radiometric_model(c, reason="NONFINITE_GAMMA")
    gamma = float(np.clip(gamma_raw, float(c.gamma_min), float(c.gamma_max)))

    # Weighted R^2 diagnostic
    y_hat = y_mean + slope * dx
    ss_res = float(np.dot(w_arr, (y - y_hat) ** 2))
    ss_tot = float(np.dot(w_arr, dy * dy))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return RadiometricModel(
        status=RADIOMETRY_STATUS_FITTED,
        gamma=gamma,
        r_ref_m=float(c.r_ref_m),
        cos_min=float(c.cos_min),
        sample_count=int(len(ranges)),
        occupied_bins=int(len(bin_r)),
        range_span_m=r_span,
        r2_score=float(np.clip(r2, -1.0, 1.0)),
        reason=None,
    )


def normalize_intensity(
    points_xyz: np.ndarray,
    raw_intensity: np.ndarray,
    model: RadiometricModel | None = None,
    *,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize intensity for range (and optional surface incidence angle).

    Returns ``(intensity_norm_f32, raw_intensity_f32)`` where the second array
    is the unmodified raw intensity preserved for audit/traceability.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    raw = np.asarray(raw_intensity, dtype=np.float32).reshape(-1)
    n = len(raw)
    if n == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) != n:
        raise ValueError("points_xyz must have shape (N, >=3) matching raw_intensity length")

    m = model or default_radiometric_model()
    raw_clean = np.where(np.isfinite(raw), raw, np.float32(0.0)).astype(np.float32, copy=False)
    xyz = pts[:, :3]
    r2 = np.einsum("ij,ij->i", xyz, xyz)
    valid_r = np.isfinite(r2) & (r2 > 1e-6)
    r = np.sqrt(np.where(valid_r, r2, 1.0))

    r_ref = max(float(m.r_ref_m), 1e-3)
    gamma = float(m.gamma)
    if abs(gamma) > 1e-9:
        dist_factor = np.where(valid_r, np.power(r / r_ref, gamma), 1.0)
    else:
        dist_factor = np.ones((n,), dtype=np.float64)

    norm_vals = raw_clean.astype(np.float64) * dist_factor

    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.shape != (n, 3):
            raise ValueError("normals must have shape (N, 3)")
        n_len = np.linalg.norm(nrm, axis=1)
        valid_n = valid_r & np.isfinite(nrm).all(axis=1) & (n_len > 1e-6)
        if np.any(valid_n):
            dot = np.abs(np.einsum("ij,ij->i", xyz[valid_n], nrm[valid_n])) / (r[valid_n] * n_len[valid_n])
            denom = np.maximum(dot, max(float(m.cos_min), 1e-3))
            norm_vals[valid_n] = norm_vals[valid_n] / denom

    out = np.clip(norm_vals, 0.0, 255.0).astype(np.float32)
    out = np.where(np.isfinite(out), out, np.float32(0.0)).astype(np.float32, copy=False)
    return out, raw_clean
