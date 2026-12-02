"""Causal physical rope-length constancy, diagnosis, and segment geometry helpers.

Extracted verbatim from ``na70_core.wire.tracking`` (Stage S3 modular refactor)
with zero behavioral drift. All symbols remain re-exported from ``tracking.py``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import PlaygroundTrackingConfig


LENGTH_DIAG_DISABLED = "DISABLED"
LENGTH_DIAG_INITIALIZING = "INITIALIZING"
LENGTH_DIAG_CONSISTENT = "CONSISTENT"
LENGTH_DIAG_RADAR_PARTIAL_SHORT = "RADAR_PARTIAL_SCAN_SHORT"
LENGTH_DIAG_CLUTTER_ELONGATION = "CLUTTER_OR_HOLDER_ELONGATION"
LENGTH_DIAG_INIT_FULL_REVEAL = "INITIAL_FULL_REVEAL_GROWTH"
LENGTH_DIAG_LATE_FULL_REVEAL = "LATE_FULL_REVEAL_GROWTH"
LENGTH_DIAG_INIT_CLEAN_REFINE = "INITIAL_CLEAN_REFINEMENT"
LENGTH_DIAG_COASTING_HOLD = "COASTING_HOLD_LENGTH"
LENGTH_DIAG_HOLDER_BOUND_RECAL = "HOLDER_BOUND_RECALIBRATION"


def _canonical_unit(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12 or not np.isfinite(n):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = arr / n
    if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    return u


def _align_direction(new_dir: np.ndarray, ref_dir: np.ndarray) -> np.ndarray:
    u = new_dir / max(float(np.linalg.norm(new_dir)), 1e-12)
    if float(u @ ref_dir) < 0.0:
        u = -u
    return u


def _box_corners_from_endpoints(
    p0: np.ndarray,
    p1: np.ndarray,
    half_width_m: float,
    half_height_m: float,
    up_vector: np.ndarray | None = None,
) -> list[list[float]]:
    ax0 = float(p1[0] - p0[0])
    ax1 = float(p1[1] - p0[1])
    ax2 = float(p1[2] - p0[2])
    length = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    if length < 1e-6:
        dx, dy, dz = 1.0, 0.0, 0.0
    else:
        inv_l = 1.0 / length
        dx, dy, dz = ax0 * inv_l, ax1 * inv_l, ax2 * inv_l
    if up_vector is None:
        ux, uy, uz = 0.0, 0.0, 1.0
    else:
        ux, uy, uz = float(up_vector[0]), float(up_vector[1]), float(up_vector[2])
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un > 1e-12:
            ux, uy, uz = ux / un, uy / un, uz / un
        else:
            ux, uy, uz = 0.0, 0.0, 1.0
    lx = dy * uz - dz * uy
    ly = dz * ux - dx * uz
    lz = dx * uy - dy * ux
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    if ln < 1e-5:
        ux, uy, uz = 0.0, 1.0, 0.0
        lx = dy * uz - dz * uy
        ly = dz * ux - dx * uz
        lz = dx * uy - dy * ux
        ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    inv_ln = 1.0 / max(ln, 1e-12)
    lx, ly, lz = lx * inv_ln, ly * inv_ln, lz * inv_ln
    vx = ly * dz - lz * dy
    vy = lz * dx - lx * dz
    vz = lx * dy - ly * dx
    vn = math.sqrt(vx * vx + vy * vy + vz * vz)
    inv_vn = 1.0 / max(vn, 1e-12)
    vx, vy, vz = vx * inv_vn, vy * inv_vn, vz * inv_vn
    hw_x, hw_y, hw_z = half_width_m * lx, half_width_m * ly, half_width_m * lz
    hh_x, hh_y, hh_z = half_height_m * vx, half_height_m * vy, half_height_m * vz
    x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
    x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])
    b0 = (x0 - hw_x, y0 - hw_y, z0 - hw_z)
    b1 = (x1 - hw_x, y1 - hw_y, z1 - hw_z)
    b2 = (x1 + hw_x, y1 + hw_y, z1 + hw_z)
    b3 = (x0 + hw_x, y0 + hw_y, z0 + hw_z)
    return [
        [b0[0] - hh_x, b0[1] - hh_y, b0[2] - hh_z],
        [b1[0] - hh_x, b1[1] - hh_y, b1[2] - hh_z],
        [b2[0] - hh_x, b2[1] - hh_y, b2[2] - hh_z],
        [b3[0] - hh_x, b3[1] - hh_y, b3[2] - hh_z],
        [b0[0] + hh_x, b0[1] + hh_y, b0[2] + hh_z],
        [b1[0] + hh_x, b1[1] + hh_y, b1[2] + hh_z],
        [b2[0] + hh_x, b2[1] + hh_y, b2[2] + hh_z],
        [b3[0] + hh_x, b3[1] + hh_y, b3[2] + hh_z],
    ]


def _segment_nearest_range(p0: np.ndarray, p1: np.ndarray) -> float:
    """Exact shortest Euclidean distance from sensor origin to 3D segment [p0, p1]."""
    ab = p1 - p0
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return float(np.linalg.norm(p0))
    t = float(np.clip(-float(p0 @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p0 + t * ab))


def resolve_inextensible_length(
    cfg: PlaygroundTrackingConfig,
    prev: Any,
    cand: dict,
    *,
    raw_seg: tuple[tuple[float, float, float], tuple[float, float, float]],
    d_aligned: np.ndarray,
    pred_center: np.ndarray,
) -> dict:
    """Enforce causal physical rope-length constancy & diagnose partial radar scans vs clutter.

    Physical principles:
      1. A real rope does not stretch longer after lock (suppresses unstripped-holder / clutter spikes).
      2. A real rope does not shrink shorter after lock (never abruptly shrinks on radar petal dropout).
      3. When observed span deviates from locked length, prioritize diagnosing radar partial scan
         (endpoint inset, subset of predicted span, wide holders, or scan sparsity) and anchor the
         constant-length segment onto the current frame's directly measured 3D line.
    """
    rp0 = np.asarray(raw_seg[0], dtype=np.float64)
    rp1 = np.asarray(raw_seg[1], dtype=np.float64)
    if float((rp1 - rp0) @ d_aligned) < 0.0:
        rp0, rp1 = rp1, rp0
    raw_center = 0.5 * (rp0 + rp1)
    raw_vec = rp1 - rp0
    raw_norm = float(np.linalg.norm(raw_vec))
    d_line = raw_vec / raw_norm if raw_norm > 1e-9 else d_aligned.copy()
    l_obs = max(float(cand["span_m"]), raw_norm, 1e-6)
    rms = float(cand.get("rms_orthogonal_m", 0.1))
    cov = float(cand.get("coverage_fraction", 0.5))
    bins = int(cand.get("occupied_bins", 4))
    pts = int(cand.get("support_point_count", 10))
    gap = float(cand.get("largest_internal_gap_m", 0.0))
    rng = float(cand.get("center_range_m", 40.0))
    holders = cand.get("holder_candidates") or ()
    n_holders = len(holders)

    l_lock_prev = float(prev.locked_length_m if prev.locked_length_m is not None else prev.span_m)
    l_conf_prev = float(prev.length_confidence)
    grow_streak = int(prev.length_clean_grow_streak)
    grow_samples = list(prev.length_clean_grow_samples)
    short_recal_streak = int(getattr(prev, "length_short_recal_streak", 0))
    short_recal_samples = list(getattr(prev, "length_short_recal_samples", ()))
    consistent_hits = int(prev.length_consistent_hits)

    if not cfg.length_lock_enabled:
        return {
            "seg": (tuple(float(v) for v in rp0), tuple(float(v) for v in rp1)),
            "center": raw_center,
            "span_m": l_obs,
            "locked_length_m": l_obs,
            "length_confidence": min(0.99, l_conf_prev + 0.15 * (1.0 - l_conf_prev)),
            "diagnosis": LENGTH_DIAG_DISABLED,
            "constrained": False,
            "radar_dropout_likely": False,
            "consistent_hits": consistent_hits + 1,
            "grow_streak": 0,
            "grow_samples": (),
            "short_recal_streak": 0,
            "short_recal_samples": (),
            "raw_span_stable": abs(l_obs - prev.span_m) <= max(1.2, 0.25 * prev.span_m),
        }

    tol_m = max(cfg.length_consistent_tol_m, cfg.length_consistent_tol_ratio * l_lock_prev)
    is_clean = rms <= cfg.length_clean_rms_m
    is_locked = l_conf_prev >= cfg.length_lock_confidence

    pred_s_mid = float((pred_center - raw_center) @ d_line)
    pred_s_lo = pred_s_mid - 0.5 * l_lock_prev
    pred_s_hi = pred_s_mid + 0.5 * l_lock_prev
    obs_s_lo = -0.5 * l_obs
    obs_s_hi = +0.5 * l_obs

    holder_s_vals = sorted(
        float((np.asarray(h["centroid_m"], dtype=np.float64) - raw_center) @ d_line)
        for h in holders
        if isinstance(h, dict) and h.get("centroid_m") is not None
    )
    holder_span_m = (holder_s_vals[-1] - holder_s_vals[0]) if len(holder_s_vals) >= 2 else None
    holder_mid_s = (0.5 * (holder_s_vals[0] + holder_s_vals[-1])) if len(holder_s_vals) >= 2 else None
    holder_upper_m = (
        max(1.8, float(holder_span_m) - 2.0 * float(getattr(cfg, "length_holder_body_margin_m", 0.28)))
        if (getattr(cfg, "length_holder_upper_bound_enabled", True) and holder_span_m is not None and holder_span_m >= 2.0)
        else None
    )

    recess_lo = obs_s_lo - pred_s_lo
    recess_hi = pred_s_hi - obs_s_hi
    end_tol = cfg.length_end_anchor_tol_m
    one_end_anchored = (
        (abs(recess_lo) <= end_tol and recess_hi > tol_m * 0.5)
        or (abs(recess_hi) <= end_tol and recess_lo > tol_m * 0.5)
    )
    subset_of_pred = (recess_lo >= -end_tol) and (recess_hi >= -end_tol)
    holders_confirm_full = holder_span_m is not None and holder_span_m >= l_lock_prev * 0.85
    sparse_scan = (
        cov < 0.85
        or gap >= 1.2
        or bins < max(4, int(prev.length_peak_bins * 0.85))
        or pts < max(15, int(prev.length_peak_points * 0.75))
        or rng >= 45.0
    )

    delta_m = l_obs - l_lock_prev
    l_lock_new = l_lock_prev
    l_conf_new = l_conf_prev
    diagnosis = LENGTH_DIAG_CONSISTENT
    constrained = False
    radar_dropout_likely = False
    raw_span_stable = abs(delta_m) <= tol_m

    if delta_m < -tol_m:
        # Observed SHORTER than locked physical length.
        grow_streak = 0
        grow_samples = []
        # During early low-confidence initialization ONLY, allow a much cleaner
        # near-full observation (>= length_init_refine_ratio) to trim an initially
        # noisy/cluttered acquisition overshoot; never allow partial-scan drops!
        cleaner_init_refine = (
            (not is_locked)
            and (l_obs >= l_lock_prev * cfg.length_init_refine_ratio)
            and (
                (rms <= prev.length_best_rms_m * 0.85 and rms <= cfg.length_clean_rms_m * 1.20)
                or (
                    n_holders >= 2
                    and prev.length_peak_holders < 2
                    and rms <= cfg.length_clean_rms_m
                    and l_obs >= l_lock_prev * 0.80
                )
            )
        )
        # Controlled downward recalibration ONLY when BOTH holders consistently bracket
        # a clean shorter physical net span across K >= length_downward_recal_hits updates.
        dual_holder_shorter = (
            is_locked
            and holder_upper_m is not None
            and is_clean
            and cov >= 0.55
            and holder_upper_m < l_lock_prev - tol_m * 0.85
        )
        if dual_holder_shorter:
            recal_target = max(l_obs, min(holder_upper_m, l_lock_prev - 0.10))
            short_recal_streak += 1
            short_recal_samples.append(recal_target)
            recal_k = int(getattr(cfg, "length_downward_recal_hits", 8))
            if len(short_recal_samples) > recal_k:
                short_recal_samples = short_recal_samples[-recal_k:]
        else:
            short_recal_streak = 0
            short_recal_samples = []

        if cleaner_init_refine:
            target_ref = min(l_obs, holder_upper_m) if holder_upper_m is not None else l_obs
            l_lock_new = 0.35 * l_lock_prev + 0.65 * target_ref
            l_conf_new = min(cfg.length_lock_confidence - 0.05, l_conf_prev + 0.14)
            diagnosis = LENGTH_DIAG_INIT_CLEAN_REFINE
            constrained = abs(l_lock_new - l_obs) > 0.05
            radar_dropout_likely = False
        elif dual_holder_shorter and short_recal_streak >= int(getattr(cfg, "length_downward_recal_hits", 8)):
            recal_alpha = float(getattr(cfg, "length_downward_recal_ema_alpha", 0.25))
            med_bound = float(np.median(short_recal_samples))
            l_lock_new = (1.0 - recal_alpha) * l_lock_prev + recal_alpha * med_bound
            l_conf_new = max(cfg.length_lock_confidence, l_conf_prev * 0.96)
            diagnosis = LENGTH_DIAG_HOLDER_BOUND_RECAL
            constrained = abs(l_lock_new - l_obs) > 0.05
            radar_dropout_likely = False
            short_recal_streak = 0
            short_recal_samples = []
        else:
            # Priority diagnosis: radar partial scan / dropout -> DO NOT shrink locked rope!
            l_lock_new = l_lock_prev
            diagnosis = LENGTH_DIAG_RADAR_PARTIAL_SHORT
            constrained = True
            radar_dropout_likely = bool(
                one_end_anchored or subset_of_pred or holders_confirm_full or sparse_scan
            )
            # Preserve lock confidence floor so intermittent petal dropouts never unlock length.
            floor_c = min(l_conf_prev, cfg.length_lock_confidence) if is_locked else l_conf_prev * 0.96
            l_conf_new = max(floor_c, l_conf_prev * 0.99)
    elif delta_m > tol_m:
        # Observed LONGER than locked physical length.
        short_recal_streak = 0
        short_recal_samples = []
        if not is_locked:
            good_reveal = (
                (rms <= max(cfg.length_clean_rms_m * 1.45, prev.length_best_rms_m * 2.2 + 0.04))
                and (bins >= max(5, prev.length_peak_bins - 1))
                and (cov >= 0.35)
            )
            if good_reveal:
                # Initial hits only caught a partial span; radar has now revealed the full rope.
                # During unconfirmed TENTATIVE, jump immediately (blend=1.0) so partial fragments
                # never drag down the first confirmed lock.
                obs_capped = (
                    min(l_obs, holder_upper_m + 0.35)
                    if (holder_upper_m is not None and is_clean and holder_upper_m >= l_lock_prev)
                    else l_obs
                )
                blend = 1.0 if (not prev.confirmed or l_conf_prev <= 0.35) else 0.85
                l_lock_new = (1.0 - blend) * l_lock_prev + blend * obs_capped
                noisy_reveal = rms > cfg.length_clean_rms_m * 1.20
                max_reveal_c = 0.32 if noisy_reveal else 0.48
                l_conf_new = max(
                    0.24,
                    min(max_reveal_c, 0.20 + 0.022 * bins + (0.10 if (n_holders >= 2 and not noisy_reveal) else 0.0)),
                )
                consistent_hits = 1
                grow_streak = 0
                grow_samples = []
                diagnosis = LENGTH_DIAG_INIT_FULL_REVEAL
                constrained = abs(l_lock_new - l_obs) > 0.05
            else:
                l_lock_new = l_lock_prev
                diagnosis = LENGTH_DIAG_CLUTTER_ELONGATION
                constrained = True
        else:
            # Already confidently locked -> inextensible rope does not grow on clutter/holder leakage.
            clean_late_grow = (
                is_clean
                and cov >= cfg.length_late_grow_min_coverage
                and bins >= cfg.length_late_grow_min_bins
                and (prev.length_peak_holders < 2 or n_holders >= 2)
            )
            if clean_late_grow:
                grow_streak += 1
                obs_g = min(l_obs, holder_upper_m + 0.35) if (holder_upper_m is not None and holder_upper_m >= l_lock_prev) else l_obs
                grow_samples.append(obs_g)
                if len(grow_samples) > cfg.length_unlock_grow_hits:
                    grow_samples = grow_samples[-cfg.length_unlock_grow_hits:]
            else:
                grow_streak = 0
                grow_samples = []

            if grow_streak >= cfg.length_unlock_grow_hits:
                l_lock_new = float(np.median(grow_samples))
                l_conf_new = float(cfg.length_lock_confidence)
                consistent_hits = 2
                grow_streak = 0
                grow_samples = []
                diagnosis = LENGTH_DIAG_LATE_FULL_REVEAL
                constrained = abs(l_lock_new - l_obs) > 0.05
            else:
                l_lock_new = l_lock_prev
                diagnosis = LENGTH_DIAG_CLUTTER_ELONGATION
                constrained = True
    else:
        # Consistent with locked length: reinforce confidence and freeze length gently.
        grow_streak = 0
        grow_samples = []
        short_recal_streak = 0
        short_recal_samples = []
        consistent_hits += 1
        noisy_frame = rms > cfg.length_clean_rms_m * 1.20
        if noisy_frame:
            gain = 0.08
            step_bonus = 0.03
        else:
            gain = (
                0.18
                + (0.06 if is_clean else 0.0)
                + (0.06 if bins >= 8 else 0.0)
                + (0.06 if n_holders >= 2 else 0.0)
            )
            step_bonus = 0.06
        l_conf_new = min(0.99, l_conf_prev + gain * (1.0 - l_conf_prev) + step_bonus)
        # Do not prematurely lock length from noisy high-RMS frames alone unless
        # >= 5 consistent frames confirm that the far-range wire itself is noisy.
        if (not is_locked) and noisy_frame and consistent_hits < 5:
            l_conf_new = min(l_conf_new, cfg.length_lock_confidence - 0.08)
        if not is_locked:
            alpha_l = 0.30 if is_clean else (0.08 if noisy_frame else 0.18)
        elif l_conf_prev >= 0.90:
            alpha_l = cfg.length_locked_ema_alpha * 0.25
        else:
            alpha_l = cfg.length_locked_ema_alpha
        obs_c = min(l_obs, holder_upper_m + 0.35) if (holder_upper_m is not None and is_clean and l_obs > holder_upper_m + 0.35) else l_obs
        l_lock_new = (1.0 - alpha_l) * l_lock_prev + alpha_l * obs_c
        diagnosis = LENGTH_DIAG_CONSISTENT
        constrained = abs(l_lock_new - l_obs) > 0.05

    # Use a short-span-damped axis direction when reconstructing endpoints so a 2-3 m
    # partial-scan fragment's ~2 deg angular noise does not lever-arm whip the far end.
    if diagnosis == LENGTH_DIAG_RADAR_PARTIAL_SHORT and l_obs < 0.70 * l_lock_new:
        span_frac = float(np.clip(l_obs / max(l_lock_new, 1e-6), 0.20, 0.70))
        dir_w = 0.20 + 0.55 * ((span_frac - 0.20) / 0.50)
        d_axis = _canonical_unit(dir_w * d_line + (1.0 - dir_w) * prev.direction)
        if float(d_axis @ d_line) < 0.0:
            d_axis = -d_axis
    else:
        d_axis = _canonical_unit(0.75 * d_line + 0.25 * prev.direction)
        if float(d_axis @ d_line) < 0.0:
            d_axis = -d_axis

    pred_s_mid_ax = float((pred_center - raw_center) @ d_axis)
    holder_mid_ax = None
    if len(holders) >= 2:
        hs_ax = sorted(
            float((np.asarray(h["centroid_m"], dtype=np.float64) - raw_center) @ d_axis)
            for h in holders
            if isinstance(h, dict) and h.get("centroid_m") is not None
        )
        if len(hs_ax) >= 2:
            holder_mid_ax = 0.5 * (hs_ax[0] + hs_ax[-1])

    # Closed-form endpoint-anchored placement of [out_s_lo, out_s_hi] with exact length l_lock_new:
    # - When l_obs <= l_lock_new (partial scan): covers all directly observed points while staying
    #   closest to the predicted/holder-anchored interval.
    # - When l_obs > l_lock_new (clutter elongation): stays contained inside observed span closest
    #   to the predicted/holder-anchored interval, trimming the contaminated end automatically.
    anchor_mid = pred_s_mid_ax
    if holder_mid_ax is not None and cfg.length_holder_anchor_weight > 0.0:
        w_h = float(cfg.length_holder_anchor_weight)
        anchor_mid = (1.0 - w_h) * pred_s_mid_ax + w_h * holder_mid_ax
    anchor_s_lo = anchor_mid - 0.5 * l_lock_new
    a = obs_s_lo
    b = obs_s_hi - l_lock_new
    out_s_lo = float(np.clip(anchor_s_lo, min(a, b), max(a, b)))
    out_s_hi = out_s_lo + l_lock_new
    out_p0 = raw_center + out_s_lo * d_axis
    out_p1 = raw_center + out_s_hi * d_axis
    out_center = 0.5 * (out_p0 + out_p1)
    out_seg = (
        (float(out_p0[0]), float(out_p0[1]), float(out_p0[2])),
        (float(out_p1[0]), float(out_p1[1]), float(out_p1[2])),
    )
    return {
        "seg": out_seg,
        "center": out_center,
        "direction": _canonical_unit(d_axis),
        "span_m": float(l_lock_new),
        "locked_length_m": float(l_lock_new),
        "length_confidence": float(np.clip(l_conf_new, 0.0, 0.99)),
        "diagnosis": diagnosis,
        "constrained": bool(constrained),
        "radar_dropout_likely": bool(radar_dropout_likely),
        "consistent_hits": int(consistent_hits),
        "grow_streak": int(grow_streak),
        "grow_samples": tuple(float(v) for v in grow_samples),
        "short_recal_streak": int(short_recal_streak),
        "short_recal_samples": tuple(float(v) for v in short_recal_samples),
        "raw_span_stable": bool(raw_span_stable),
    }
