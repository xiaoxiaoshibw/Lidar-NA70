"""Stage: finite-support validation.

Takes a fit (origin, direction, inlier ray indices into the RayBatch) and
decides whether the line is supported by a finite, actually-measured segment
of the wire - not by duplicate rays that repeat the same source packet.

The metrics here go directly into the debug/acceptance contract:
  * unique source packet count;
  * projection span along the line (measured-support span, not endpoint-to-endpoint);
  * coverage as a fraction of evenly spaced bins that contain at least one
    support point;
  * largest internal gap (max distance between consecutive support projections);
  * per-bin lateral spread of support points around the line (a wire's
    support is a thin 1-D manifold; dense blobs like tree canopy have a wide
    lateral spread even when RANSAC threads a line through them);
  * sag amplitude from a quadratic residual fit along the segment. A wire
    hangs in a vertical plane, so the signed residual is projected onto the
    global +Z axis before fitting; wires with sag beyond `max_sag_m` are
    rejected as EXCESSIVE_SAG so a straight line is not silently reported
    where a curve model is required.

Extrapolation beyond the support cluster is intentionally *not* reported:
without an independent edge constraint any extrapolation figure would be a
constant of the bin width, not a measurement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..observations import RayBatch
from .config import PlaygroundSupportConfig, ValidationConfig
from .fitting import FitResult


@dataclass(frozen=True)
class FiniteSupportReport:
    ok: bool
    reject_reason: str | None
    reject_counts: dict
    unique_packet_count: int
    unique_frame_count: int
    span_m: float
    span_bin_m: float
    coverage_fraction: float
    largest_internal_gap_m: float
    max_bin_lateral_spread_m: float | None
    sag_amplitude_m: float | None
    support_density_per_m: float | None
    rms_orthogonal_m: float | None
    p95_orthogonal_m: float | None
    nearest_distance_m: float | None
    source_timestamp_last_s: float | None
    window_age_s: float | None
    segment_sensor: tuple | None  # (s_min_point_m, s_max_point_m)


def _bin_lateral_spreads(perp: np.ndarray, bin_idx: np.ndarray, n_bins: int) -> np.ndarray:
    """Coordinate-range spread of residual vectors per occupied bin."""
    spreads = np.zeros(n_bins)
    if len(bin_idx) < 2:
        return spreads
    order = np.argsort(bin_idx, kind="mergesort")
    sb = bin_idx[order]
    sp = perp[order]
    starts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1])))
    ends = np.concatenate((starts[1:], [len(sb)]))
    for st, en in zip(starts.tolist(), ends.tolist()):
        if en - st < 2:
            continue
        seg = sp[st:en]
        ranges = seg.max(axis=0) - seg.min(axis=0)
        spreads[int(sb[st])] = float(np.sqrt(ranges[0] * ranges[0] + ranges[1] * ranges[1] + ranges[2] * ranges[2]))
    return spreads


def _sag_amplitude(signed_z_residual: np.ndarray, u: np.ndarray,
                   span_m: float) -> float | None:
    """Least-squares amplitude of residual ≈ c + 4*s*u*(1-u) along the segment."""
    n = signed_z_residual.size
    if span_m <= 0 or n < 3:
        return None
    x = 4.0 * u * (1.0 - u)
    # Direct 2x2 normal equations for y ≈ c + s * x (much faster than SVD lstsq).
    sx = float(x.sum())
    sxx = float(x @ x)
    sy = float(signed_z_residual.sum())
    sxy = float(x @ signed_z_residual)
    det = n * sxx - sx * sx
    if det <= 1e-12 or not np.isfinite(det):
        return 0.0
    s = (n * sxy - sx * sy) / det
    if not np.isfinite(s):
        return None
    return float(abs(s))


def evaluate_finite_support(batch: RayBatch, fit: FitResult,
                            cfg: ValidationConfig,
                            window_end_time_s: float | None) -> FiniteSupportReport:
    if not fit.ok or fit.direction is None or fit.point_on_line is None:
        counts = {fit.reject_reason: 1} if fit.reject_reason else {}
        return FiniteSupportReport(False, fit.reject_reason, counts, 0, 0, 0.0,
                                   cfg.span_bin_m, 0.0, 0.0,
                                   None, None, None, None, None, None, None,
                                   None, None)
    idx = fit.inlier_ray_indices
    xyz = batch.points[idx, :3]
    d = fit.direction
    origin = fit.point_on_line

    along = (xyz - origin) @ d
    span = float(along.max() - along.min()) if along.size else 0.0
    projections = origin + along[:, None] * d[None, :]
    perp = xyz - projections

    packets = np.unique(batch.packet_indices[idx])
    frames = np.unique(batch.frame_indices[idx])

    bin_m = cfg.span_bin_m
    n_bins = max(1, int(np.ceil(span / bin_m)))
    occupied = np.zeros(n_bins, dtype=bool)
    bin_idx = np.clip(((along - along.min()) / bin_m).astype(int), 0, n_bins - 1)
    occupied[bin_idx] = True
    coverage = float(occupied.mean()) if n_bins else 0.0
    sorted_along = np.sort(along)
    gaps = np.diff(sorted_along)
    largest_gap = float(gaps.max()) if gaps.size else 0.0

    spreads = _bin_lateral_spreads(perp, bin_idx, n_bins)
    max_lateral = float(spreads.max()) if spreads.size else None
    u = (along - along.min()) / span if span > 0 else np.zeros_like(along)
    sag = _sag_amplitude(perp[:, 2], u, span)
    density = float(len(idx) / span) if span > 0 else None

    rms = fit.rms_orthogonal_m
    p95 = fit.p95_orthogonal_m
    dists = np.linalg.norm(xyz, axis=1)
    nearest = float(dists.min()) if dists.size else None

    times = batch.device_times[idx]
    finite_times = times[np.isfinite(times)]
    last_time = float(finite_times.max()) if finite_times.size else None
    age = None
    if window_end_time_s is not None and last_time is not None:
        age = window_end_time_s - last_time

    reasons = []
    if packets.size < cfg.min_unique_packets: reasons.append("INSUFFICIENT_SUPPORT")
    if span < cfg.min_span_m: reasons.append("INSUFFICIENT_SUPPORT")
    if coverage < cfg.min_coverage_fraction: reasons.append("LOW_COVERAGE")
    if largest_gap > cfg.max_internal_gap_m: reasons.append("LARGE_GAP")
    if max_lateral is not None and max_lateral > cfg.max_bin_lateral_spread_m:
        reasons.append("LATERAL_SPREAD")
    if sag is not None and sag > cfg.max_sag_m:
        reasons.append("EXCESSIVE_SAG")
    # A real wire re-returns from many distinct positions along itself per
    # accumulation window; a few loosely-aligned points spread over tens of
    # metres (e.g. canopy tops) cannot be confirmed as a line.
    if density is not None and span > cfg.min_span_for_density_check_m \
            and density < cfg.min_support_density_per_m:
        reasons.append("SPARSE_SUPPORT")
    if rms is not None and rms > cfg.max_rms_orthogonal_m: reasons.append("FIT_REJECTED")
    if p95 is not None and p95 > cfg.max_p95_orthogonal_m: reasons.append("FIT_REJECTED")
    if age is not None and age > cfg.max_window_age_s: reasons.append("STALE_MEASUREMENT")

    ok = not reasons
    counts = {code: reasons.count(code) for code in reasons}
    seg = None
    if along.size:
        p_min = origin + along.min() * d
        p_max = origin + along.max() * d
        seg = ([float(p_min[0]), float(p_min[1]), float(p_min[2])],
               [float(p_max[0]), float(p_max[1]), float(p_max[2])])

    return FiniteSupportReport(ok, None if ok else ";".join(reasons),
                               counts,
                               int(packets.size), int(frames.size), span, bin_m,
                               coverage, largest_gap, max_lateral, sag, density,
                               rms, p95, nearest, last_time, age, seg)


@dataclass(frozen=True)
class PlaygroundSupportReport:
    """Finite-support & thin-body validation report for prior-free playground wire."""
    ok: bool
    reject_reason: str | None
    reject_counts: dict
    support_point_count: int
    occupied_bins: int
    total_bins: int
    span_m: float
    coverage_fraction: float
    largest_internal_gap_m: float
    max_bin_lateral_spread_m: float
    max_bin_vertical_spread_m: float
    sag_amplitude_m: float | None
    support_density_per_m: float
    linearity: float
    rms_orthogonal_m: float
    p95_orthogonal_m: float
    center_m: tuple[float, float, float] | None
    direction: tuple[float, float, float] | None
    measured_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    center_range_m: float | None
    nearest_distance_m: float | None


def evaluate_playground_wire_support(
    body_xyz: np.ndarray,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    cfg: PlaygroundSupportConfig,
    *,
    up_vector: np.ndarray | None = None,
    max_vertical_cos: float | None = None,
    min_span_override_m: float | None = None,
    min_occupied_bins_override: int | None = None,
    max_lateral_spread_override_m: float | None = None,
    max_vertical_spread_override_m: float | None = None,
) -> PlaygroundSupportReport:
    """Validate stripped wire-body points against finite-support and 1-D thinness gates."""
    pts = np.asarray(body_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        return PlaygroundSupportReport(
            False, "INSUFFICIENT_SUPPORT", {"INSUFFICIENT_SUPPORT": 1},
            len(pts) if pts.ndim == 2 else 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
            None, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None,
        )
    xyz = pts[:, :3]
    if not np.isfinite(xyz).all():
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) < 4:
        return PlaygroundSupportReport(
            False, "DEGENERATE_SAMPLE", {"DEGENERATE_SAMPLE": 1},
            len(xyz), 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
            None, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None,
        )

    origin = np.asarray(point_on_line, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-9 or not np.isfinite(origin).all() or not np.isfinite(d).all():
        return PlaygroundSupportReport(
            False, "DEGENERATE_SAMPLE", {"DEGENERATE_SAMPLE": 1},
            len(xyz), 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
            None, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None,
        )
    d = d / d_norm
    if d[0] < 0 or (abs(d[0]) < 1e-6 and d[1] < 0):
        d = -d
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    along = (xyz - origin) @ d
    s_min = float(along.min())
    s_max = float(along.max())
    span = s_max - s_min
    projections = origin[None, :] + along[:, None] * d[None, :]
    perp = xyz - projections
    ortho = np.linalg.norm(perp, axis=1)

    rms = float(np.sqrt(np.mean(ortho * ortho)))
    s_o = np.sort(ortho)
    p95_pos = 0.95 * (len(s_o) - 1)
    lo95 = int(p95_pos)
    hi95 = min(lo95 + 1, len(s_o) - 1)
    p95 = float(s_o[lo95] + (p95_pos - lo95) * (s_o[hi95] - s_o[lo95]))

    p0 = origin + s_min * d
    p1 = origin + s_max * d
    center = 0.5 * (p0 + p1)
    center_range = float(np.linalg.norm(center))
    nearest_dist = float(np.linalg.norm(xyz, axis=1).min())

    bin_m = cfg.span_bin_m
    n_bins = max(1, int(np.ceil(span / bin_m))) if span > 0 else 1
    bin_idx = np.clip(((along - s_min) / bin_m).astype(np.int64), 0, n_bins - 1) if span > 0 else np.zeros(len(xyz), dtype=np.int64)
    occupied = np.zeros(n_bins, dtype=bool)
    occupied[bin_idx] = True
    occupied_count = int(occupied.sum())
    coverage = float(occupied_count / n_bins)

    sorted_along = np.sort(along)
    gaps = np.diff(sorted_along)
    largest_gap = float(gaps.max()) if gaps.size else 0.0

    # Single sorted bin pass computes both per-bin lateral spread and vertical spread.
    v_coord = xyz @ up
    max_lateral = 0.0
    max_vertical_spread = 0.0
    if len(bin_idx) >= 2:
        b_order = np.argsort(bin_idx, kind="mergesort")
        sb = bin_idx[b_order]
        sp = perp[b_order]
        sv = v_coord[b_order]
        b_starts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1])))
        # Vectorized reduceat computes per-bin lateral & vertical spreads bit-exact with zero Python loop.
        # Single-point bins naturally yield max - min == 0.0, matching the `en - st < 2` skip.
        p_rng = np.maximum.reduceat(sp, b_starts, axis=0) - np.minimum.reduceat(sp, b_starts, axis=0)
        lat_vals = np.sqrt(p_rng[:, 0] * p_rng[:, 0] + p_rng[:, 1] * p_rng[:, 1] + p_rng[:, 2] * p_rng[:, 2])
        max_lateral = float(lat_vals.max()) if lat_vals.size else 0.0
        v_rng = np.maximum.reduceat(sv, b_starts) - np.minimum.reduceat(sv, b_starts)
        max_vertical_spread = float(v_rng.max()) if v_rng.size else 0.0

    u_norm = (along - s_min) / span if span > 1e-6 else np.zeros_like(along)
    signed_up_res = perp @ up
    sag = _sag_amplitude(signed_up_res, u_norm, span)
    density = float(len(xyz) / span) if span > 1e-6 else 0.0

    # 3D linearity of stripped wire-body points.
    centered = xyz - xyz.mean(axis=0)
    cov = (centered.T @ centered) / max(1, len(centered))
    evals = np.linalg.eigvalsh(cov)
    total_var = float(evals.sum())
    linearity = float(evals[-1] / total_var) if total_var > 1e-12 else 0.0

    reasons: list[str] = []
    min_span = cfg.min_span_m if min_span_override_m is None else float(min_span_override_m)
    min_bins = cfg.min_occupied_bins if min_occupied_bins_override is None else int(min_occupied_bins_override)
    if span < min_span:
        reasons.append("INSUFFICIENT_SUPPORT")
    if occupied_count < min_bins:
        reasons.append("INSUFFICIENT_SUPPORT")
    if coverage < cfg.min_coverage_fraction:
        reasons.append("LOW_COVERAGE")
    if largest_gap > cfg.max_internal_gap_m:
        reasons.append("LARGE_GAP")
    rms_limit = max(cfg.max_rms_orthogonal_m, cfg.max_rms_per_m * center_range)
    if rms > rms_limit:
        reasons.append("FIT_REJECTED")
    if p95 > cfg.max_p95_orthogonal_m:
        reasons.append("FIT_REJECTED")
    max_lat_lim = cfg.max_bin_lateral_spread_m if max_lateral_spread_override_m is None else float(max_lateral_spread_override_m)
    max_vert_lim = cfg.max_body_vertical_spread_m if max_vertical_spread_override_m is None else float(max_vertical_spread_override_m)
    if max_lateral > max_lat_lim:
        reasons.append("LATERAL_SPREAD")
    if max_vertical_spread > max_vert_lim:
        reasons.append("LATERAL_SPREAD")
    if sag is not None and sag > cfg.max_sag_m:
        reasons.append("EXCESSIVE_SAG")
    if density < cfg.min_support_density_per_m:
        reasons.append("SPARSE_SUPPORT")
    if linearity < cfg.min_linearity:
        reasons.append("FIT_REJECTED")
    if max_vertical_cos is not None and abs(float(d @ up)) > max_vertical_cos:
        reasons.append("FIT_REJECTED")

    ok = not reasons
    counts = {code: reasons.count(code) for code in reasons}
    return PlaygroundSupportReport(
        ok=ok,
        reject_reason=None if ok else ";".join(reasons),
        reject_counts=counts,
        support_point_count=int(len(xyz)),
        occupied_bins=occupied_count,
        total_bins=int(n_bins),
        span_m=float(span),
        coverage_fraction=coverage,
        largest_internal_gap_m=largest_gap,
        max_bin_lateral_spread_m=max_lateral,
        max_bin_vertical_spread_m=max_vertical_spread,
        sag_amplitude_m=sag,
        support_density_per_m=density,
        linearity=linearity,
        rms_orthogonal_m=rms,
        p95_orthogonal_m=p95,
        center_m=(float(center[0]), float(center[1]), float(center[2])),
        direction=(float(d[0]), float(d[1]), float(d[2])),
        measured_segment_m=(
            (float(p0[0]), float(p0[1]), float(p0[2])),
            (float(p1[0]), float(p1[1]), float(p1[2])),
        ),
        center_range_m=center_range,
        nearest_distance_m=nearest_dist,
    )


@dataclass(frozen=True)
class MotionSmearReport:
    """Strictly causal spatio-temporal motion-smear trail evaluation.

    Distinguishes a true physical thin wire (static, radially moving, or axially
    moving) from a single jogging pedestrian / cyclist whose 1-D motion trail
    over a multi-frame accumulation window looks like a straight line.
    For a moving point-like body s(t) ≈ s0 + v*t + eps_body, subtracting the
    causal linear time trend collapses its instantaneous span to ~0.4-0.8 m,
    whereas a true wire retains its physical length even under axial motion.
    """

    is_smear: bool
    reason: str | None
    abs_corr_st: float
    slope_mps: float
    raw_span_m: float
    detrended_span_m: float
    detrended_span_ratio: float
    dt_span_s: float
    unique_frames: int


def evaluate_motion_smear(
    points_xyz: np.ndarray,
    point_times_s: np.ndarray | None,
    direction: np.ndarray,
    cfg: PlaygroundSupportConfig,
    *,
    frame_ids: np.ndarray | None = None,
) -> MotionSmearReport:
    """Detect moving-body motion-smear trails via causal axial-time detrending."""
    if not getattr(cfg, "motion_smear_reject_enabled", True) or point_times_s is None:
        return MotionSmearReport(False, None, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    pts = np.asarray(points_xyz, dtype=np.float64)
    ts = np.asarray(point_times_s, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 6 or ts.shape != (len(pts),):
        return MotionSmearReport(False, None, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    d = np.asarray(direction, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn < 1e-9 or not np.isfinite(d).all():
        return MotionSmearReport(False, None, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    d = d / dn

    valid = np.isfinite(pts[:, :3]).all(axis=1) & np.isfinite(ts)
    if int(valid.sum()) < 6:
        return MotionSmearReport(False, None, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    xyz = pts[valid, :3]
    t = ts[valid]
    dt_span = float(t.max() - t.min())
    if frame_ids is not None and len(frame_ids) == len(pts):
        n_frames = int(np.unique(np.asarray(frame_ids, dtype=np.int64)[valid]).size)
    else:
        n_frames = int(np.unique(np.round(t, 2)).size)

    c = xyz.mean(axis=0)
    s = (xyz - c) @ d
    raw_span = float(np.quantile(s, 0.98) - np.quantile(s, 0.02))
    if (
        dt_span < cfg.motion_smear_min_dt_span_s
        or n_frames < cfg.motion_smear_min_unique_frames
        or raw_span < 1e-4
    ):
        return MotionSmearReport(False, None, 0.0, 0.0, raw_span, raw_span, 1.0, dt_span, n_frames)

    tc = t - float(t.mean())
    sc = s - float(s.mean())
    vt = float(tc @ tc)
    vs = float(sc @ sc)
    if vt <= 1e-9 or vs <= 1e-9:
        return MotionSmearReport(False, None, 0.0, 0.0, raw_span, raw_span, 1.0, dt_span, n_frames)

    cov_st = float(tc @ sc)
    slope = cov_st / vt
    abs_corr = abs(cov_st) / float(np.sqrt(vt * vs))
    s_det = s - slope * tc
    det_span = float(np.quantile(s_det, 0.98) - np.quantile(s_det, 0.02))
    det_ratio = float(det_span / max(raw_span, 1e-6))
    abs_slope = abs(slope)

    # Robust detrended core & per-frame instantaneous compactness catch a fast
    # runner/cyclist trail even when a 2nd passing bystander adds outlier points
    # at one edge (stretching q98-q02).
    det_core = float(np.quantile(s_det, 0.85) - np.quantile(s_det, 0.15))
    core_ratio = float(det_core / max(raw_span, 1e-6))
    is_core_smear = (
        n_frames >= max(4, cfg.motion_smear_min_unique_frames)
        and det_core <= min(1.10, cfg.motion_smear_max_detrended_span_m * 0.78)
        and core_ratio <= min(0.35, cfg.motion_smear_max_span_ratio * 0.72)
    )
    is_frame_narrow_smear = False
    if n_frames >= max(4, cfg.motion_smear_min_unique_frames) and raw_span >= 2.0:
        if frame_ids is not None and len(frame_ids) == len(pts):
            f_arr = np.asarray(frame_ids, dtype=np.int64)[valid]
        else:
            f_arr = np.round(t, 2)
        f_spans = []
        for uf in np.unique(f_arr):
            sf = s[f_arr == uf]
            if sf.size >= 2:
                f_spans.append(float(sf.max() - sf.min()))
            else:
                f_spans.append(0.0)
        if f_spans:
            med_f_span = float(np.median(f_spans))
            is_frame_narrow_smear = (
                med_f_span <= 0.55 and (med_f_span / max(raw_span, 1e-6)) <= 0.22
            )

    in_speed_band = cfg.motion_smear_min_speed_mps <= abs_slope <= cfg.motion_smear_max_speed_mps
    is_smear = in_speed_band and (
        (
            abs_corr >= cfg.motion_smear_min_corr
            and (
                (
                    det_span <= cfg.motion_smear_max_detrended_span_m
                    and det_ratio <= cfg.motion_smear_max_span_ratio
                )
                or is_core_smear
            )
        )
        or (
            is_frame_narrow_smear
            and abs_corr >= max(0.68, cfg.motion_smear_min_corr - 0.10)
        )
    )
    return MotionSmearReport(
        is_smear=bool(is_smear),
        reason="MOTION_SMEAR_TRAIL" if is_smear else None,
        abs_corr_st=float(abs_corr),
        slope_mps=float(abs_slope),
        raw_span_m=float(raw_span),
        detrended_span_m=float(det_span),
        detrended_span_ratio=float(det_ratio),
        dt_span_s=float(dt_span),
        unique_frames=int(n_frames),
    )
