"""Causal point-level velocity de-skewing helpers for moving thin wires.

All operations in this module are strictly causal and pure:
  * Velocity eligibility checks inspect ONLY prior locked track state
    (`frame < current_frame`) and isolate perpendicular velocity `v_perp`
    to suppress 1-D wire axial aperture jitter.
  * Safe frame timestamp deltas defend against device time rollbacks, jumps,
    and NaNs by checking against nominal frame-rate deltas and clamping.
  * Point shifting returns a newly allocated array and never mutates the
    buffered raw foreground points.
  * Dual-hypothesis selection prefers deskewed fits only when geometry is
    valid and avoids RMS/coverage collapse on abrupt stops or reversals.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .config import PlaygroundDeskewConfig, PlaygroundTrackingConfig


@dataclass(frozen=True)
class DeskewEligibility:
    """Result of causal deskew gating from prior track state."""

    eligible: bool
    reason: str | None
    shift_velocity_mps: tuple[float, float, float] | None
    speed_perp_mps: float | None
    target_window_frames: int | None
    window_policy_reason: str | None = None
    axial_speed_mps: float | None = None
    deskew_mode: str | None = None
    omega_radps: float = 0.0
    pivot_center_m: tuple[float, float, float] | None = None


def compute_deskew_target_window(
    cfg: PlaygroundDeskewConfig,
    speed_perp_mps: float,
    range_m: float | None = None,
    *,
    radial_speed_mps: float | None = None,
) -> tuple[int, str]:
    """Select causal deskew window size from prior perpendicular speed, range, & radial motion."""
    if not cfg.adaptive_window_enabled:
        return int(cfg.window_frames), "DESKEW_FIXED_TARGET"
    rng_val = float(range_m) if (range_m is not None and math.isfinite(float(range_m))) else None
    is_far = rng_val is not None and rng_val >= cfg.far_range_m
    spd = abs(float(speed_perp_mps)) if math.isfinite(float(speed_perp_mps)) else 0.0
    if spd >= cfg.sprint_speed_mps:
        if is_far:
            return int(max(cfg.sprint_window_frames, cfg.far_min_window_frames)), "DESKEW_SPRINT_FAR"
        return int(cfg.sprint_window_frames), "DESKEW_SPRINT"
    if spd >= cfg.fast_speed_mps:
        if is_far:
            return int(max(cfg.fast_window_frames, cfg.far_min_window_frames)), "DESKEW_FAST"
        return int(cfg.fast_window_frames), "DESKEW_FAST"
    if is_far and spd < cfg.far_slow_max_speed_mps:
        return int(cfg.far_slow_window_frames), "DESKEW_FAR_SLOW"
    far_med_spd = float(getattr(cfg, "far_medium_max_speed_mps", cfg.far_slow_max_speed_mps))
    far_med_w = int(getattr(cfg, "far_medium_window_frames", cfg.window_frames))
    far_med_min_rad = float(getattr(cfg, "far_medium_min_radial_speed_mps", -0.25))
    rad_ok_for_far_med = (
        radial_speed_mps is None
        or (math.isfinite(float(radial_speed_mps)) and float(radial_speed_mps) >= far_med_min_rad)
    )
    if is_far and far_med_w > cfg.window_frames and spd <= far_med_spd and rad_ok_for_far_med:
        return int(far_med_w), "DESKEW_FAR_MEDIUM"
    if (
        getattr(cfg, "receding_window_enabled", False)
        and rng_val is not None
        and rng_val >= float(getattr(cfg, "receding_min_range_m", 42.0))
        and radial_speed_mps is not None
        and math.isfinite(float(radial_speed_mps))
        and float(radial_speed_mps) >= float(getattr(cfg, "receding_min_radial_speed_mps", 0.40))
    ):
        rec_w = int(getattr(cfg, "receding_window_frames", cfg.window_frames))
        if rec_w > cfg.window_frames:
            return int(rec_w), "DESKEW_RECEDING_MID"
    return int(cfg.window_frames), "DESKEW_MEDIUM"


def evaluate_deskew_eligibility(
    track,
    frame_index: int,
    cfg: PlaygroundDeskewConfig,
    *,
    tracking_cfg: PlaygroundTrackingConfig | None = None,
) -> DeskewEligibility:
    """Determine strictly causally whether point-level deskew may activate."""
    if not cfg.enabled:
        return DeskewEligibility(False, "DISABLED", None, None, None)
    if track is None:
        return DeskewEligibility(False, "NOT_LOCKED", None, None, None)

    v = np.asarray(track.velocity_mps, dtype=np.float64)
    d = np.asarray(track.direction, dtype=np.float64)
    if v.shape != (3,) or d.shape != (3,) or not (np.isfinite(v).all() and np.isfinite(d).all()):
        return DeskewEligibility(False, "NONFINITE_VELOCITY", None, None, None)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-9:
        return DeskewEligibility(False, "NONFINITE_VELOCITY", None, None, None)
    d_u = d / d_norm

    v_axial = float(v @ d_u) * d_u
    v_perp = v - v_axial
    decay = 1.0
    if tracking_cfg is not None:
        trk_rng_val = getattr(track, "center_range_m", None)
        far_grace = int(getattr(tracking_cfg, "far_velocity_decay_grace_misses", tracking_cfg.velocity_decay_grace_misses))
        far_rng = float(getattr(tracking_cfg, "far_coast_range_m", 60.0))
        grace = (
            max(int(tracking_cfg.velocity_decay_grace_misses), far_grace)
            if (trk_rng_val is not None and math.isfinite(float(trk_rng_val)) and float(trk_rng_val) >= far_rng)
            else int(tracking_cfg.velocity_decay_grace_misses)
        )
        if track.miss_count > grace:
            decay = max(
                0.0,
                1.0 - tracking_cfg.velocity_decay_per_miss * (track.miss_count - grace),
            )
            v_perp = v_perp * decay
            v_axial = v_axial * decay

    speed_perp = float(np.linalg.norm(v_perp))
    # Strictly causal holder-anchored axial velocity (eliminates 1-D wire aperture
    # ambiguity when holders move along the wire's own axis).
    v_ax_holder = 0.0
    holder_axial_active = False
    if (
        getattr(cfg, "holder_axial_deskew_enabled", False)
        and int(getattr(track, "holder_axial_hits", 0)) >= int(getattr(cfg, "holder_axial_min_hits", 2))
    ):
        raw_ax = float(getattr(track, "holder_axial_vel_mps", 0.0))
        if math.isfinite(raw_ax):
            max_ax = float(getattr(cfg, "holder_axial_max_speed_mps", 2.5))
            raw_ax = float(np.clip(raw_ax, -max_ax, max_ax)) * decay
            min_ax = max(float(cfg.min_speed_mps), float(getattr(cfg, "holder_axial_min_speed_mps", 0.35)))
            if abs(raw_ax) >= min_ax:
                v_ax_holder = raw_ax
                holder_axial_active = True

    direct_age = int(frame_index) - int(track.last_direct_frame)
    if direct_age < 0 or direct_age > cfg.max_direct_age_frames:
        return DeskewEligibility(False, "DIRECT_AGE_EXCEEDED", None, speed_perp, None, axial_speed_mps=v_ax_holder)
    if int(track.direct_hits) < cfg.min_direct_hits:
        return DeskewEligibility(False, "INSUFFICIENT_HITS", None, speed_perp, None, axial_speed_mps=v_ax_holder)

    # Strictly causal angular velocity from prior IMM state (rigid rotational deskew).
    raw_omega = float(getattr(track, "omega_radps", 0.0))
    omega_use = 0.0
    rot_tip_speed = 0.0
    rot_enabled = bool(getattr(cfg, "rigid_rotation_deskew_enabled", True))
    if rot_enabled and math.isfinite(raw_omega):
        max_om = float(getattr(cfg, "rigid_rotation_max_omega_radps", 1.8))
        min_om = float(getattr(cfg, "rigid_rotation_min_omega_radps", 0.06))
        om_c = float(np.clip(raw_omega, -max_om, max_om)) * decay
        span_trk = max(1.0, float(getattr(track, "span_m", 4.0)))
        if abs(om_c) >= min_om:
            omega_use = om_c
            rot_tip_speed = abs(om_c) * 0.5 * span_trk

    rot_active = omega_use != 0.0 and rot_tip_speed >= cfg.min_speed_mps
    if speed_perp < cfg.min_speed_mps and not holder_axial_active and not rot_active:
        return DeskewEligibility(False, "SPEED_BELOW_MIN", None, speed_perp, None, axial_speed_mps=v_ax_holder)

    if holder_axial_active:
        v_shift = v_perp + v_ax_holder * d_u
        d_mode = "RIGID_3D_ROT" if omega_use != 0.0 else "HOLDER_AXIAL_3D"
    elif rot_active and speed_perp < cfg.min_speed_mps:
        v_shift = v_perp
        d_mode = "RIGID_ROT"
    else:
        v_shift = v_perp + float(cfg.axial_vel_weight) * v_axial
        d_mode = "RIGID_PERP_ROT" if omega_use != 0.0 else "PERP"
    shift_norm = float(np.linalg.norm(v_shift))
    if not math.isfinite(shift_norm):
        return DeskewEligibility(False, "NONFINITE_VELOCITY", None, speed_perp, None, axial_speed_mps=v_ax_holder)
    if shift_norm > cfg.max_speed_mps:
        v_shift = v_shift * (cfg.max_speed_mps / shift_norm)
        shift_norm = float(cfg.max_speed_mps)

    track_range = getattr(track, "center_range_m", None)
    radial_speed = None
    fc = getattr(track, "filtered_center_m", None)
    pivot_center: tuple[float, float, float] | None = None
    if fc is not None:
        fc_arr = np.asarray(fc, dtype=np.float64)
        fc_norm = float(np.linalg.norm(fc_arr))
        if fc_arr.shape == (3,) and math.isfinite(fc_norm) and fc_norm > 1e-6:
            radial_speed = float(v_shift @ (fc_arr / fc_norm))
            pivot_center = (float(fc_arr[0]), float(fc_arr[1]), float(fc_arr[2]))
    eff_speed = max(shift_norm if holder_axial_active else speed_perp, rot_tip_speed)
    target_w, policy_reason = compute_deskew_target_window(
        cfg, eff_speed, track_range, radial_speed_mps=radial_speed
    )
    return DeskewEligibility(
        eligible=True,
        reason=None,
        shift_velocity_mps=(float(v_shift[0]), float(v_shift[1]), float(v_shift[2])),
        speed_perp_mps=eff_speed,
        target_window_frames=int(target_w),
        window_policy_reason=policy_reason,
        axial_speed_mps=v_ax_holder,
        deskew_mode=d_mode,
        omega_radps=float(omega_use),
        pivot_center_m=pivot_center,
    )


def compute_safe_frame_dts(
    frame_indices: Sequence[int],
    times_s: Sequence[float],
    *,
    nominal_fps: float,
    max_window_span_s: float,
    dt_mismatch_tol_factor: float,
) -> tuple[np.ndarray, float, int]:
    """Compute safe non-negative forward dt = t_latest - t_frame for buffered slices.

    Guards against device-time rollbacks, frozen clocks, NaNs, and extreme jumps
    by checking each slice delta against ``(f_latest - f_i) / nominal_fps`` and
    clamping to ``[0.0, max_window_span_s]``.
    """
    n = len(frame_indices)
    if n == 0:
        return np.empty((0,), dtype=np.float64), 0.0, 0
    if len(times_s) != n:
        raise ValueError("frame_indices and times_s must have identical lengths")

    fps = max(float(nominal_fps), 1e-6)
    f_latest = int(frame_indices[-1])
    t_last_raw = float(times_s[-1])
    anomalies = 0
    if math.isfinite(t_last_raw):
        t_latest = t_last_raw
    else:
        t_latest = float(f_latest) / fps
        anomalies += 1

    dts = np.empty((n,), dtype=np.float64)
    tol = max(float(dt_mismatch_tol_factor), 1.0)
    max_span = max(float(max_window_span_s), 0.0)
    for idx, (f_i, t_i) in enumerate(zip(frame_indices, times_s)):
        df = f_latest - int(f_i)
        if df <= 0:
            if df < 0:
                anomalies += 1
            dts[idx] = 0.0
            continue
        dt_nom = float(df) / fps
        t_val = float(t_i)
        dt_raw = t_latest - t_val if math.isfinite(t_val) else math.nan
        if math.isfinite(dt_raw) and dt_raw >= 0.0 and (dt_nom / tol) <= dt_raw <= (dt_nom * tol):
            dt = dt_raw
        else:
            dt = dt_nom
            anomalies += 1
        if dt > max_span:
            dt = max_span
            anomalies += 1
        elif dt < 0.0:
            dt = 0.0
            anomalies += 1
        dts[idx] = dt

    return dts, float(t_latest), int(anomalies)


def compute_packet_time_offsets(
    n_points: int,
    packet_capture_times: Sequence[float] | None = None,
    *,
    nominal_frame_dt_s: float = 0.1,
    points_per_packet: int = 200,
    max_intra_frame_span_s: float = 0.20,
) -> np.ndarray:
    """Compute causal intra-frame point time offsets ``t_pt - t_frame_end <= 0``.

    For NA70's 100-packet frames (200 rays/packet, ~100 ms/frame), packet 0
    arrives ~0.10 s before packet 99. Assigning exact packet-level offsets
    removes up to 10-35 cm of intra-frame smear at 1.0-3.5 m/s while remaining
    strictly causal (every offset is in ``[-max_intra_frame_span_s, 0.0]``).
    Guards against NaNs, rollbacks, and large jumps by falling back to linear
    packet index spacing.
    """
    n = int(n_points)
    if n <= 0:
        return np.empty((0,), dtype=np.float64)
    ppp = max(1, int(points_per_packet))
    pkt_idx = np.arange(n, dtype=np.int64) // ppp
    n_pkts = int(pkt_idx[-1]) + 1
    if n_pkts <= 1:
        return np.zeros((n,), dtype=np.float64)

    max_span = max(0.0, float(max_intra_frame_span_s))
    nom_dt = max(0.0, min(float(nominal_frame_dt_s), max_span))
    nom_pkt_offsets = -((n_pkts - 1 - np.arange(n_pkts, dtype=np.float64)) / float(n_pkts)) * nom_dt

    if packet_capture_times is not None and len(packet_capture_times) >= n_pkts:
        raw_t = np.asarray(packet_capture_times[:n_pkts], dtype=np.float64)
        t_end = float(raw_t[-1])
        if math.isfinite(t_end):
            diffs = raw_t - t_end  # expected <= 0
            # Accept real packet timestamps only when monotonic-ish and within sane bounds.
            sane = np.isfinite(diffs) & (diffs <= 1e-4) & (diffs >= -max_span)
            if bool(np.all(sane)) and float(diffs[-1] - diffs[0]) >= 0.005:
                pkt_offsets = np.clip(diffs, -max_span, 0.0)
                return pkt_offsets[pkt_idx]
    return nom_pkt_offsets[pkt_idx]


def refine_deskew_velocity_4d(
    raw_pts_xyz: np.ndarray,
    point_dts: np.ndarray,
    prior_velocity_mps: Sequence[float] | np.ndarray,
    wire_direction: Sequence[float] | np.ndarray,
    reference_point: Sequence[float] | np.ndarray,
    cfg: PlaygroundDeskewConfig,
) -> tuple[float, float, float] | None:
    """Strictly causal 4D space-time Huber-IRLS refinement of perpendicular velocity.

    Uses ONLY points inside the current causal window (``dt >= 0``, i.e.
    ``t_i <= current_time_s``) to solve ``q_i + v_perp * dt_i = const`` in the
    2D cross-section orthogonal to ``wire_direction``. Returns a refined
    perpendicular velocity vector when residual RMS drops meaningfully, else
    ``None`` (keep prior velocity).
    """
    if not cfg.velocity_refine_enabled or cfg.velocity_refine_max_delta_mps <= 0.0:
        return None
    pts = np.asarray(raw_pts_xyz, dtype=np.float64)
    dts = np.asarray(point_dts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 18 or dts.shape != (len(pts),):
        return None
    d = np.asarray(wire_direction, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    v0 = np.asarray(prior_velocity_mps, dtype=np.float64)
    p_ref = np.asarray(reference_point, dtype=np.float64)
    if dn < 1e-9 or not (np.isfinite(d).all() and np.isfinite(v0).all() and np.isfinite(p_ref).all()):
        return None
    d = d / dn
    v_prior = v0 - float(v0 @ d) * d

    valid = np.isfinite(pts[:, :3]).all(axis=1) & np.isfinite(dts) & (dts >= 0.0)
    if int(valid.sum()) < 18:
        return None
    pts_v = pts[valid, :3]
    dts_v = dts[valid]
    dt_span = float(dts_v.max() - dts_v.min())
    if dt_span < cfg.velocity_refine_min_dt_span_s:
        return None
    if int(np.unique(np.round(dts_v, 2)).size) < 4:
        return None

    # Orthogonalize points relative to reference_point and shift by prior velocity.
    rel = pts_v - p_ref[None, :]
    q = rel - (rel @ d)[:, None] * d[None, :]
    y = q + dts_v[:, None] * v_prior[None, :]

    # Pre-filter gross clutter outside a generous 0.9 m tube around shifted median.
    y_med = np.median(y, axis=0)
    prior_dist = np.linalg.norm(y - y_med[None, :], axis=1)
    core = prior_dist <= 0.90
    if int(core.sum()) < 18:
        return None
    y = y[core]
    dts_c = dts_v[core]
    if float(dts_c.max() - dts_c.min()) < cfg.velocity_refine_min_dt_span_s:
        return None

    prior_rms = float(np.sqrt(np.mean(np.sum((y - y.mean(axis=0)[None, :]) ** 2, axis=1))))

    # 3-iteration Bayesian Ridge Huber-IRLS solving y_i ≈ b + slope * dt_i -> delta_v = -slope.
    # Regularization (`prior_lambda`) anchors delta_v toward 0 (trusting the multi-window
    # Kalman velocity) so sparse windows never overfit endpoint slope noise.
    w = np.ones(len(y), dtype=np.float64)
    slope = np.zeros(3, dtype=np.float64)
    huber_delta = 0.15
    prior_lambda = 1.5
    for _ in range(3):
        w_sum = float(w.sum())
        if w_sum <= 1e-9:
            return None
        t_mean = float(np.dot(w, dts_c)) / w_sum
        y_mean = (w[:, None] * y).sum(axis=0) / w_sum
        dt_z = dts_c - t_mean
        y_z = y - y_mean[None, :]
        denom = float(np.dot(w, dt_z * dt_z)) + prior_lambda
        if denom < 1e-4:
            return None
        slope = ((w * dt_z)[:, None] * y_z).sum(axis=0) / denom
        slope = slope - float(slope @ d) * d
        res = np.linalg.norm(y_z - dt_z[:, None] * slope[None, :], axis=1)
        w = np.minimum(1.0, huber_delta / np.maximum(res, 1e-6))

    delta_v = -slope
    dv_norm = float(np.linalg.norm(delta_v))
    if not math.isfinite(dv_norm) or dv_norm < 0.08:
        return None
    if dv_norm > cfg.velocity_refine_max_delta_mps:
        delta_v = delta_v * (cfg.velocity_refine_max_delta_mps / dv_norm)

    v_cand = v_prior + delta_v
    v_cand = v_cand - float(v_cand @ d) * d
    v_norm = float(np.linalg.norm(v_cand))
    if not math.isfinite(v_norm) or v_norm < cfg.min_speed_mps:
        return None
    if v_norm > cfg.max_speed_mps:
        v_cand = v_cand * (cfg.max_speed_mps / v_norm)

    # Verify weighted inlier RMS improvement before triggering an extra candidate fit.
    y_ref = q[core] + dts_c[:, None] * v_cand[None, :]
    y_ref_mean = (w[:, None] * y_ref).sum(axis=0) / max(float(w.sum()), 1e-9)
    ref_rms = float(np.sqrt(np.mean(np.sum((y_ref - y_ref_mean[None, :]) ** 2, axis=1))))
    if ref_rms > prior_rms - cfg.velocity_refine_min_rms_gain_m:
        return None
    return (float(v_cand[0]), float(v_cand[1]), float(v_cand[2]))


def deskew_window_points(
    win_xyz: np.ndarray,
    win_point_dts: np.ndarray,
    shift_velocity_mps: Sequence[float] | np.ndarray,
    *,
    omega_radps: float = 0.0,
    pivot_center_m: Sequence[float] | np.ndarray | None = None,
    up_vector: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Rigidly deskew window points by translation + optional Rodrigues rotation around `up_vector`.

    When ``omega_radps == 0.0`` or ``pivot_center_m is None``, reduces identically
    to pure translation ``p' = p + dt * v``. When ``omega_radps != 0.0``, applies
    exact finite-angle rigid body transport from ``t_i = t_latest - dt_i`` to
    ``t_latest``:
        ``r_i = p_i - (c_latest - v * dt_i)``
        ``p'_i = c_latest + R(up, omega * dt_i) @ r_i``
    which preserves rigid wire length with zero lever-arm stretching.
    """
    pts = np.asarray(win_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    dts = np.asarray(win_point_dts, dtype=np.float64)
    if dts.shape != (len(pts),):
        raise ValueError("win_point_dts length must match win_xyz")
    vel = np.asarray(shift_velocity_mps, dtype=np.float64)
    if vel.shape != (3,) or not np.isfinite(vel).all():
        raise ValueError("shift_velocity_mps must be a finite 3-vector")

    om = float(omega_radps)
    if not math.isfinite(om) or abs(om) < 1e-6 or pivot_center_m is None:
        return pts[:, :3] + dts[:, None] * vel[None, :]

    c_ref = np.asarray(pivot_center_m, dtype=np.float64).reshape(3)
    if not np.isfinite(c_ref).all():
        return pts[:, :3] + dts[:, None] * vel[None, :]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64).reshape(3)
    un = float(np.linalg.norm(up))
    u = up / un if (un > 1e-12 and np.isfinite(un)) else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Vectorized exact Rodrigues rotation of r_i = p_i - (c_ref - v * dt_i) by angle = om * dt_i
    r = pts[:, :3] - c_ref[None, :] + dts[:, None] * vel[None, :]
    angles = om * dts
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    u_dot_r = (r @ u)[:, None]
    u_cross_r = np.cross(u[None, :], r)
    r_rot = r * cos_a + u_cross_r * sin_a + u[None, :] * (u_dot_r * (1.0 - cos_a))
    return c_ref[None, :] + r_rot


def choose_deskew_or_raw_candidate(
    cand_deskew: dict | None,
    cand_raw: dict | None,
    cfg: PlaygroundDeskewConfig,
) -> tuple[dict | None, bool, str | None, dict]:
    """Select between deskewed and un-deskewed hypotheses with safety fallback."""
    rms_compare = {
        "raw_rms_m": round(float(cand_raw["rms_orthogonal_m"]), 4) if cand_raw is not None else None,
        "shifted_rms_m": round(float(cand_deskew["rms_orthogonal_m"]), 4) if cand_deskew is not None else None,
        "raw_bins": int(cand_raw["occupied_bins"]) if cand_raw is not None else None,
        "shifted_bins": int(cand_deskew["occupied_bins"]) if cand_deskew is not None else None,
        "raw_span_m": round(float(cand_raw["span_m"]), 3) if cand_raw is not None else None,
        "shifted_span_m": round(float(cand_deskew["span_m"]), 3) if cand_deskew is not None else None,
    }
    if cand_deskew is None and cand_raw is None:
        return None, False, "BOTH_FAILED", rms_compare
    if cand_deskew is None:
        return cand_raw, False, "DESKEW_NO_CANDIDATE", rms_compare
    if cand_raw is None:
        return cand_deskew, True, None, rms_compare

    r_sh = float(cand_deskew["rms_orthogonal_m"])
    r_raw = float(cand_raw["rms_orthogonal_m"])
    b_sh = int(cand_deskew["occupied_bins"])
    b_raw = int(cand_raw["occupied_bins"])
    sp_sh = float(cand_deskew["span_m"])
    sp_raw = float(cand_raw["span_m"])

    major_coverage_gain = (
        (b_sh >= b_raw + cfg.coverage_gain_min_bins)
        and (sp_sh >= sp_raw * cfg.coverage_gain_min_span_ratio)
        and (r_sh <= cfg.coverage_gain_max_rms_m)
    )
    # When deskewing dramatically sharpens a smeared raw cloud (e.g. raw smear
    # merged endpoint holders into an artificially long line while crisp deskew
    # cleanly stripped both holders down to a sharp pure wire body), do not
    # misclassify clean holder stripping as SPAN_COLLAPSED.
    h_sh = len(cand_deskew.get("holder_candidates") or ())
    h_raw = len(cand_raw.get("holder_candidates") or ())
    vsp_sh = float(cand_deskew.get("max_bin_vertical_spread_m", 0.0))
    vsp_raw = float(cand_raw.get("max_bin_vertical_spread_m", 0.0))
    holder_strip_sharpening = (
        h_sh > h_raw
        and sp_sh >= cfg.sharpening_min_span_m
        and b_sh >= cfg.sharpening_min_bins
        and (vsp_sh <= max(0.22, vsp_raw * 0.70) or r_sh <= r_raw * 0.90)
    )
    major_rms_sharpening = (
        (
            (r_sh <= r_raw * cfg.sharpening_rms_ratio)
            and (r_sh <= cfg.sharpening_max_rms_m)
            and (sp_sh >= cfg.sharpening_min_span_m)
            and (b_sh >= cfg.sharpening_min_bins)
        )
        or holder_strip_sharpening
    )
    if sp_sh < sp_raw * cfg.fallback_min_span_ratio and b_sh < b_raw and not major_rms_sharpening:
        return cand_raw, False, "SPAN_COLLAPSED", rms_compare
    if b_sh + cfg.coverage_gain_min_bins <= b_raw and r_sh >= r_raw:
        return cand_raw, False, "COVERAGE_DEGRADED", rms_compare
    if (
        b_raw >= cfg.min_raw_bins_for_rms_compare
        and r_sh > max(r_raw + cfg.fallback_rms_margin_m, r_raw * cfg.fallback_rms_ratio)
        and not major_coverage_gain
    ):
        return cand_raw, False, "RMS_DEGRADED", rms_compare

    return cand_deskew, True, None, rms_compare
