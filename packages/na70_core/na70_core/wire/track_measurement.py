"""Direct measurement assimilation, IMM update, and holder-anchored axial velocity.

Extracted verbatim from ``na70_core.wire.tracking`` (Stage S3 modular refactor)
with zero behavioral drift. Delegated from ``CausalVelocityWireTracker``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .imm_predictor import RigidWireIMMPredictor, estimate_holder_angular_rate
from .length_lock import (
    LENGTH_DIAG_CLUTTER_ELONGATION,
    LENGTH_DIAG_COASTING_HOLD,
    LENGTH_DIAG_CONSISTENT,
    LENGTH_DIAG_DISABLED,
    LENGTH_DIAG_HOLDER_BOUND_RECAL,
    LENGTH_DIAG_INIT_CLEAN_REFINE,
    LENGTH_DIAG_INIT_FULL_REVEAL,
    LENGTH_DIAG_INITIALIZING,
    LENGTH_DIAG_LATE_FULL_REVEAL,
    LENGTH_DIAG_RADAR_PARTIAL_SHORT,
    _align_direction,
    _canonical_unit,
    _segment_nearest_range,
)


def extract_holder_centroids(
    holders: tuple[dict, ...],
) -> tuple[tuple[float, float, float], ...]:
    out: list[tuple[float, float, float]] = []
    for h in holders:
        if isinstance(h, dict) and h.get("centroid_m") is not None:
            c = h["centroid_m"]
            if len(c) == 3 and all(math.isfinite(float(v)) for v in c):
                out.append((float(c[0]), float(c[1]), float(c[2])))
    return tuple(out)

def update_holder_axial_velocity(
    tracker: Any,
    prev: Any,
    cur_holders: tuple[tuple[float, float, float], ...],
    d_smooth: np.ndarray,
    meas_t: float,
    *,
    is_reacquire: bool = False,
) -> tuple[float, int, tuple[tuple[float, float, float], ...], float | None, bool, bool]:
    """Strictly causal holder-anchored axial velocity update.

    Returns `(vel_mps, hits, next_centroids, next_time_s, matched_now, pair_consistent)`.
    """
    if is_reacquire:
        return (
            0.0,
            0,
            cur_holders,
            meas_t if cur_holders else None,
            False,
            False,
        )

    sign = -1.0 if float(d_smooth @ prev.direction) < 0.0 else 1.0
    prev_ax = sign * float(prev.holder_axial_vel_mps)
    prev_hits = int(prev.holder_axial_hits)
    prev_holders = prev.last_holder_centroids_m
    prev_t = prev.last_holder_time_s

    if not cur_holders:
        decayed = prev_ax * 0.75
        next_hits = max(0, prev_hits - 1) if abs(decayed) < 0.15 else prev_hits
        # Keep previous holder centroids briefly so a single missed-holder update can bridge.
        if prev_t is not None and math.isfinite(float(prev_t)) and 0.0 <= (meas_t - float(prev_t)) <= 1.8:
            return decayed, next_hits, prev_holders, prev_t, False, False
        return decayed, 0, (), None, False, False

    if not prev_holders or prev_t is None or not math.isfinite(float(prev_t)):
        return prev_ax * 0.75, 0, cur_holders, meas_t, False, False

    dt_h = float(meas_t) - float(prev_t)
    if not math.isfinite(dt_h) or dt_h < tracker.min_vel_update_dt_s or dt_h > 1.8:
        # Time rollback or stale holder memory: refresh anchor without velocity spike.
        next_ax = prev_ax if (math.isfinite(dt_h) and dt_h < tracker.min_vel_update_dt_s) else prev_ax * 0.5
        next_h = prev_hits if (math.isfinite(dt_h) and dt_h < tracker.min_vel_update_dt_s) else 0
        return next_ax, next_h, cur_holders, meas_t, False, False

    prev_arr = np.asarray(prev_holders, dtype=np.float64)
    cur_arr = np.asarray(cur_holders, dtype=np.float64)
    # Predict prior perpendicular + axial shift so fast running/axial holders stay matched 1-to-1.
    v_pred = prev.velocity_mps - float(prev.velocity_mps @ d_smooth) * d_smooth + prev_ax * d_smooth
    pred_arr = prev_arr + v_pred[None, :] * dt_h

    max_jump = tracker.holder_match_max_jump_m * max(1.0, dt_h / 0.6)
    cost = np.full((len(prev_arr), len(cur_arr)), 1e9, dtype=np.float64)
    for i in range(len(prev_arr)):
        for j in range(len(cur_arr)):
            raw_d = float(np.linalg.norm(cur_arr[j] - prev_arr[i]))
            pred_d = float(np.linalg.norm(cur_arr[j] - pred_arr[i]))
            if raw_d <= max_jump and pred_d <= max_jump:
                cost[i, j] = pred_d

    r_idx, c_idx = linear_sum_assignment(cost)
    ds_list: list[float] = []
    for i, j in zip(r_idx, c_idx):
        if cost[i, j] < 1e8:
            ds_list.append(float((cur_arr[j] - prev_arr[i]) @ d_smooth))

    if not ds_list:
        return prev_ax * 0.5, 0, cur_holders, meas_t, False, False

    pair_consistent = False
    if len(ds_list) >= 2:
        if abs(ds_list[0] - ds_list[1]) > 1.2:
            # Holders moved inconsistently (e.g. passing bystander next to one end) -> ignore update.
            return prev_ax * 0.7, max(0, prev_hits - 1), cur_holders, meas_t, False, False
        pair_consistent = True
        raw_v = float(np.mean(ds_list)) / dt_h
        alpha = tracker.holder_axial_ema_alpha
    else:
        raw_v = ds_list[0] / dt_h
        alpha = tracker.holder_axial_ema_alpha * 0.70

    if not math.isfinite(raw_v) or abs(raw_v) > tracker.holder_axial_max_speed_mps * 1.4:
        return prev_ax * 0.7, max(0, prev_hits - 1), cur_holders, meas_t, False, False

    raw_v = float(np.clip(raw_v, -tracker.holder_axial_max_speed_mps, tracker.holder_axial_max_speed_mps))
    if prev_hits == 0:
        new_ax = alpha * raw_v
    else:
        new_ax = (1.0 - alpha) * prev_ax + alpha * raw_v
    new_ax = float(np.clip(new_ax, -tracker.holder_axial_max_speed_mps, tracker.holder_axial_max_speed_mps))
    return new_ax, prev_hits + 1, cur_holders, meas_t, True, pair_consistent

def apply_direct_measurement(
    tracker: Any,
    prev: Any | None,
    cand: dict,
    frame_index: int,
    time_s: float,
    *,
    is_reacquire: bool = False,
    up_vector: np.ndarray | None = None,
) -> Any:
    c_meas_raw = np.asarray(cand["center_m"], dtype=np.float64)
    d_meas = _canonical_unit(cand["direction"])
    raw_seg = tuple(tuple(float(v) for v in pt) for pt in cand["measured_segment_m"])
    raw_span_m = float(cand["span_m"])
    ext = (
        tuple(tuple(float(v) for v in pt) for pt in cand["extrapolated_endpoints_m"])
        if cand.get("extrapolated_endpoints_m") is not None else None
    )
    meas_t_raw = cand.get("measurement_time_s")
    meas_t = float(meas_t_raw) if (meas_t_raw is not None and math.isfinite(float(meas_t_raw))) else float(time_s)
    rms_val = float(cand["rms_orthogonal_m"])
    bins_val = int(cand["occupied_bins"])
    pts_val = int(cand["support_point_count"])
    cov_val = float(cand["coverage_fraction"])
    lin_val = float(cand["linearity"])
    holders_val = tuple(cand.get("holder_candidates", ()))
    n_holders = len(holders_val)
    cur_holder_centroids = tracker._extract_holder_centroids(holders_val)
    curve_model_val = str(cand.get("curve_model", "STRAIGHT"))
    cat_sag_val = float(cand.get("catenary_sag_m", 0.0) or 0.0)
    cat_rms_val = None if cand.get("catenary_rms_m") is None else float(cand["catenary_rms_m"])
    cat_apex_raw = cand.get("catenary_apex_m")
    cat_apex_val = tuple(float(v) for v in cat_apex_raw) if (cat_apex_raw is not None and len(cat_apex_raw) == 3) else None
    cat_coeff_raw = cand.get("catenary_coeffs")
    cat_coeff_val = tuple(float(v) for v in cat_coeff_raw) if (cat_coeff_raw is not None and len(cat_coeff_raw) == 3) else None

    if prev is None:
        init_imm = (
            RigidWireIMMPredictor(c_meas_raw, d_meas, cfg=tracker._imm_cfg)
            if getattr(tracker.cfg, "use_imm_predictor", False)
            else None
        )
        init_l_conf = min(
            0.45,
            0.18
            + (0.08 if rms_val <= tracker.cfg.length_clean_rms_m else 0.0)
            + (0.08 if bins_val >= 8 else 0.0)
            + (0.10 if n_holders >= 2 else 0.0),
        )
        init_diag = LENGTH_DIAG_INITIALIZING if tracker.cfg.length_lock_enabled else LENGTH_DIAG_DISABLED
        init_t_conf = tracker._compute_track_confidence(
            direct_hits=1,
            rms=rms_val,
            linearity=lin_val,
            occupied_bins=bins_val,
            coverage_fraction=cov_val,
            length_confidence=init_l_conf,
            prev_conf=0.0,
            length_diag=init_diag,
        )
        return tracker._track_state_cls(
            track_id=tracker._mint_id(),
            filtered_center_m=c_meas_raw.copy(),
            velocity_mps=np.zeros(3, dtype=np.float64),
            direction=d_meas,
            span_m=raw_span_m,
            measured_segment_m=raw_seg,
            extrapolated_endpoints_m=ext,
            center_range_m=float(cand["center_range_m"]),
            nearest_distance_m=float(cand["nearest_distance_m"]),
            last_direct_frame=int(frame_index),
            last_direct_time_s=float(time_s),
            last_update_frame=int(frame_index),
            last_update_time_s=float(time_s),
            direct_hits=1,
            miss_count=0,
            confirmed=tracker.cfg.confirm_hits <= 1,
            rms_orthogonal_m=rms_val,
            p95_orthogonal_m=float(cand["p95_orthogonal_m"]),
            sag_amplitude_m=None if cand.get("sag_amplitude_m") is None else float(cand["sag_amplitude_m"]),
            coverage_fraction=cov_val,
            largest_internal_gap_m=float(cand["largest_internal_gap_m"]),
            support_point_count=pts_val,
            occupied_bins=bins_val,
            linearity=lin_val,
            holder_candidates=holders_val,
            outside_box_count=int(cand.get("outside_box_count", 0)),
            state_time_s=meas_t,
            last_direct_measurement_time_s=meas_t,
            raw_observed_span_m=raw_span_m,
            raw_observed_segment_m=raw_seg,
            locked_length_m=raw_span_m,
            length_confidence=init_l_conf,
            track_confidence=init_t_conf,
            length_change_diagnosis=init_diag,
            length_constrained=False,
            length_radar_dropout_likely=False,
            length_consistent_hits=1,
            length_clean_grow_streak=0,
            length_clean_grow_samples=(),
            length_short_recal_streak=0,
            length_short_recal_samples=(),
            length_best_rms_m=rms_val,
            length_peak_bins=bins_val,
            length_peak_points=pts_val,
            length_peak_holders=n_holders,
            holder_axial_vel_mps=0.0,
            holder_axial_hits=0,
            last_holder_centroids_m=cur_holder_centroids,
            last_holder_time_s=meas_t if cur_holder_centroids else None,
            imm=init_imm,
            omega_radps=0.0,
            accel_mps2=(0.0, 0.0, 0.0),
            imm_mode_probs=init_imm.mode_probs if init_imm is not None else (0.4, 0.4, 0.2),
            curve_model=curve_model_val,
            catenary_sag_m=cat_sag_val,
            catenary_rms_m=cat_rms_val,
            catenary_apex_m=cat_apex_val,
            catenary_coeffs=cat_coeff_val,
        )

    dt_pred = tracker._safe_target_dt(prev, frame_index, meas_t)
    base_dir_t = (
        prev.last_direct_measurement_time_s
        if prev.last_direct_measurement_time_s is not None
        else prev.last_direct_time_s
    )
    df_dir = max(0, int(frame_index) - int(prev.last_direct_frame))
    fps = max(tracker.nominal_fps, 1e-6)
    dt_vel_raw = meas_t - float(base_dir_t)
    dt_vel_max = max(2.5, (float(df_dir) / fps) * 3.0 + 1.5)
    if math.isfinite(dt_vel_raw) and tracker.min_vel_update_dt_s <= dt_vel_raw <= dt_vel_max:
        dt_vel = float(dt_vel_raw)
    elif math.isfinite(dt_vel_raw) and dt_vel_raw < tracker.min_vel_update_dt_s:
        # Switching from deskewed (t_latest) back to un-deskewed (t_mid) can yield
        # near-zero or negative measurement_time_s difference; freeze velocity rather
        # than dividing by tiny dt and creating a false velocity spike.
        dt_vel = 0.0
    else:
        dt_nom = float(df_dir) / fps
        dt_vel = dt_nom if dt_nom >= tracker.min_vel_update_dt_s else 0.0

    p_pp, p_pv, p_vv = float(prev.kf_p_pp), float(prev.kf_p_pv), float(prev.kf_p_vv)
    d_aligned = _align_direction(d_meas, prev.direction)
    d_smooth = _canonical_unit(0.75 * d_aligned + 0.25 * prev.direction)

    # Resolve causal inextensible wire length & endpoint-anchored segment BEFORE Kalman update
    # so single-end radar dropouts never inject fake 2-4 m axial center jumps into velocity.
    pred_anchor_c = tracker.predict_center(prev, frame_index, time_s, target_time_s=meas_t)
    len_res = tracker._resolve_inextensible_length(
        prev,
        cand,
        raw_seg=raw_seg,
        d_aligned=d_aligned,
        pred_center=pred_anchor_c,
    )
    seg = len_res["seg"]
    c_meas = len_res["center"]
    if len_res.get("direction") is not None:
        d_smooth = len_res["direction"]
    span_out = float(len_res["span_m"])
    out_p0 = np.asarray(seg[0], dtype=np.float64)
    out_p1 = np.asarray(seg[1], dtype=np.float64)
    center_range_out = float(np.linalg.norm(c_meas))
    if tracker.cfg.length_lock_enabled:
        nearest_out = min(float(cand["nearest_distance_m"]), _segment_nearest_range(out_p0, out_p1))
    else:
        nearest_out = float(cand["nearest_distance_m"])

    (
        holder_ax_vel,
        holder_ax_hits,
        next_holder_centroids,
        next_holder_time_s,
        holder_ax_matched,
        holder_pair_consistent,
    ) = tracker._update_holder_axial_velocity(
        prev,
        cur_holder_centroids,
        d_smooth,
        meas_t,
        is_reacquire=is_reacquire,
    )
    holder_axial_trusted = (
        holder_ax_matched
        and abs(holder_ax_vel) >= 0.25
        and (holder_ax_hits >= tracker.holder_axial_min_hits or holder_pair_consistent)
    )

    next_imm: RigidWireIMMPredictor | None = None
    omega_out = 0.0
    accel_out = (0.0, 0.0, 0.0)
    mode_probs_out = (0.4, 0.4, 0.2)
    conf95_perp_out: float | None = None
    conf95_axial_out: float | None = None
    conf95_end_out: float | None = None

    use_imm = bool(getattr(tracker.cfg, "use_imm_predictor", False))
    if use_imm:
        imm_inst = (
            prev.imm.copy()
            if prev.imm is not None
            else RigidWireIMMPredictor(
                prev.filtered_center_m,
                prev.direction,
                cfg=tracker._imm_cfg,
                init_velocity_mps=prev.velocity_mps,
            )
        )
        dt_h_om = (
            float(meas_t) - float(prev.last_holder_time_s)
            if (prev.last_holder_time_s is not None and math.isfinite(float(prev.last_holder_time_s)))
            else 0.0
        )
        holder_omega = (
            estimate_holder_angular_rate(
                prev.last_holder_centroids_m,
                cur_holder_centroids,
                d_smooth,
                dt_h_om,
                up_vector=up_vector,
                max_omega_radps=tracker._imm_cfg.max_omega_radps,
            )
            if (not is_reacquire and len(prev.last_holder_centroids_m) >= 2 and len(cur_holder_centroids) >= 2)
            else None
        )
        prev_was_deskewed = (
            prev.last_direct_measurement_time_s is not None
            and math.isfinite(float(prev.last_direct_measurement_time_s))
            and abs(float(prev.last_direct_time_s) - float(prev.last_direct_measurement_time_s)) < 0.08
        )
        cur_is_deskewed = abs(float(time_s) - float(meas_t)) < 0.08
        deskew_to_raw_switch = prev_was_deskewed and (not cur_is_deskewed) and (not is_reacquire)
        if (
            prev.direct_hits == 1
            and not is_reacquire
            and dt_vel >= tracker.min_vel_update_dt_s
        ):
            # Immediate two-hit velocity seeding for CV/CA branches eliminates multi-step
            # ramp-up lag on fast moving wires while keeping static wires in Model 0.
            disp_1 = c_meas - prev.filtered_center_m
            al_1 = float(disp_1 @ d_smooth) * d_smooth
            perp_1 = disp_1 - al_1
            ax_s1 = 0.35 if bool(len_res["raw_span_stable"]) else 0.05
            v_seed1 = tracker._clamp_velocity(0.85 * (perp_1 + ax_s1 * al_1) / dt_vel)
            if float(np.linalg.norm(v_seed1)) >= 0.35:
                imm_inst.xs[1][3:6] = v_seed1
                imm_inst.xs[2][3:6] = v_seed1
                imm_inst.mu = np.array([0.10, 0.72, 0.18], dtype=np.float64)
                imm_inst._combine()
        dt_imm = dt_pred if dt_vel >= tracker.min_vel_update_dt_s else 0.0
        imm_inst.update(
            dt=dt_imm,
            meas_center_m=c_meas,
            meas_direction=d_smooth,
            rms_orthogonal_m=rms_val,
            center_range_m=center_range_out,
            occupied_bins=bins_val,
            obs_span_m=raw_span_m,
            raw_span_stable=bool(len_res["raw_span_stable"]),
            holder_axial_trusted=holder_axial_trusted,
            refined_velocity_mps=cand.get("refined_velocity_mps"),
            refined_vel_includes_axial=bool(cand.get("refined_vel_includes_axial", False)),
            holder_axial_vel_mps=holder_ax_vel if holder_axial_trusted else None,
            holder_pair_consistent=holder_pair_consistent,
            holder_omega_radps=holder_omega,
            up_vector=up_vector,
            is_reacquire=is_reacquire,
        )
        next_imm = imm_inst
        c_filt = imm_inst.center_m
        v_new = imm_inst.velocity_mps
        omega_out = float(imm_inst.omega_radps)
        accel_out = tuple(float(v) for v in imm_inst.accel_mps2)
        mode_probs_out = imm_inst.mode_probs
        fc_now = imm_inst.forecast_horizon(0.5, span_out)
        conf95_perp_out = float(fc_now["conf95_perp_m"])
        conf95_axial_out = float(fc_now["conf95_axial_m"])
        conf95_end_out = float(fc_now["conf95_endpoint_m"])
    elif df_dir > 0 or abs(dt_pred) > 1e-6:
        # 1-D line aperture decomposition: perpendicular displacement is directly
        # observable; axial midpoint shifts under non-repetitive scan petal flicker
        # are damped unless the observed span stays consistent or holder anchors confirm axial motion.
        def _decompose(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            al = float(vec @ d_smooth) * d_smooth
            return vec - al, al

        span_stable = bool(len_res["raw_span_stable"])
        axial_vel_scale = 0.35 if span_stable else 0.05
        axial_pos_scale = 0.85 if holder_axial_trusted else (0.65 if span_stable else 0.25)

        if is_reacquire:
            dt_re = max(dt_pred, dt_vel)
            if dt_re >= tracker.min_vel_update_dt_s:
                disp_p, disp_a = _decompose(c_meas - prev.filtered_center_m)
                v_disp = (disp_p + axial_vel_scale * disp_a) / dt_re
                v_new = tracker._clamp_velocity(0.5 * prev.velocity_mps + 0.5 * v_disp)
            else:
                v_new = prev.velocity_mps.copy()
            c_filt = c_meas.copy()
            p_pp, p_pv, p_vv = 0.08, 0.0, 1.8
        elif prev.direct_hits == 1:
            if dt_vel >= tracker.min_vel_update_dt_s:
                disp_p, disp_a = _decompose(c_meas - prev.filtered_center_m)
                init_gain = 0.80 if tracker.cfg.use_kalman_filter else 0.60
                v_new = tracker._clamp_velocity(init_gain * (disp_p + axial_vel_scale * disp_a) / dt_vel)
                c_filt = prev.filtered_center_m + tracker.cfg.alpha_pos * (disp_p + axial_pos_scale * disp_a)
                p_pp, p_pv, p_vv = 0.04, 0.08, 0.85
            else:
                c_filt = c_meas.copy()
                v_new = prev.velocity_mps.copy()
        elif tracker.cfg.use_kalman_filter:
            c_pred = prev.filtered_center_m + prev.velocity_mps * dt_pred
            res_p, res_a = _decompose(c_meas - c_pred)
            dt_k = max(0.05, abs(dt_pred)) if abs(dt_pred) > 1e-4 else max(0.05, float(df_dir) / fps)
            q_var = float(tracker.cfg.kalman_process_accel_mps2) ** 2
            # Predict 2x2 perpendicular state covariance
            p_pp_m = p_pp + 2.0 * dt_k * p_pv + (dt_k * dt_k) * p_vv + 0.25 * (dt_k ** 4) * q_var
            p_pv_m = p_pv + dt_k * p_vv + 0.5 * (dt_k ** 3) * q_var
            p_vv_m = p_vv + (dt_k * dt_k) * q_var

            rms_m = max(0.08, float(cand.get("rms_orthogonal_m", 0.08)))
            rng_m = max(10.0, float(cand.get("center_range_m", 40.0)))
            occ_b = max(3.0, float(cand.get("occupied_bins", 6)))
            r_meas = min(0.25, max(0.014, (rms_m * rms_m) * (1.0 + 0.02 * rng_m) * (6.0 / occ_b)))
            s_inn = p_pp_m + r_meas

            # Innovation-gated maneuver detection (abrupt stop / reversal / acceleration):
            # inflate velocity covariance only when perpendicular innovation exceeds threshold.
            inn_sigma = float(np.linalg.norm(res_p)) / math.sqrt(max(s_inn, 1e-9))
            if inn_sigma > tracker.cfg.kalman_maneuver_sigma:
                p_vv_m = max(p_vv_m, 2.2)
                p_pv_m = max(p_pv_m, 0.6 * dt_k * p_vv_m)
                p_pp_m = max(p_pp_m, (dt_k * dt_k) * p_vv_m * 0.5)
                s_inn = p_pp_m + r_meas

            k_p = float(np.clip(p_pp_m / max(s_inn, 1e-9), 0.45, 0.90))
            k_v = float(np.clip(p_pv_m / max(s_inn, 1e-9), 0.20, 1.85))
            c_filt = c_pred + k_p * res_p + (tracker.cfg.alpha_pos * axial_pos_scale) * res_a

            if dt_vel >= tracker.min_vel_update_dt_s:
                v_raw = prev.velocity_mps + k_v * res_p + (tracker.cfg.beta_vel / dt_vel) * (axial_vel_scale * res_a)
                vp, va = _decompose(v_raw)
                v_new = tracker._clamp_velocity(vp + (0.85 if span_stable else 0.45) * va)
                # Joseph-safe scalar covariance update
                p_pp = max(1e-4, (1.0 - k_p) * p_pp_m)
                p_pv = (1.0 - k_p) * p_pv_m
                p_vv = max(0.02, p_vv_m - k_v * p_pv_m)
            else:
                v_new = prev.velocity_mps.copy()
                p_pp = max(1e-4, (1.0 - k_p) * p_pp_m)
        else:
            c_pred = prev.filtered_center_m + prev.velocity_mps * dt_pred
            res_p, res_a = _decompose(c_meas - c_pred)
            c_filt = c_pred + tracker.cfg.alpha_pos * (res_p + axial_pos_scale * res_a)
            if dt_vel >= tracker.min_vel_update_dt_s:
                v_raw = prev.velocity_mps + (tracker.cfg.beta_vel / dt_vel) * (res_p + axial_vel_scale * res_a)
                # Gently damp residual axial drift when span fluctuates.
                vp, va = _decompose(v_raw)
                v_new = tracker._clamp_velocity(vp + (0.85 if span_stable else 0.45) * va)
            else:
                v_new = prev.velocity_mps.copy()

        if holder_axial_trusted and not is_reacquire:
            vp_h, _ = _decompose(v_new)
            v_new = tracker._clamp_velocity(vp_h + holder_ax_vel * d_smooth)
    else:
        c_filt = c_meas.copy()
        v_new = prev.velocity_mps.copy()

    max_v_up = float(getattr(tracker.cfg, "max_vertical_speed_mps", 0.0))
    if up_vector is not None and max_v_up > 0.0:
        up_arr = np.asarray(up_vector, dtype=np.float64)
        up_norm = float(np.linalg.norm(up_arr))
        if up_arr.shape == (3,) and math.isfinite(up_norm) and up_norm > 1e-9:
            up_u = up_arr / up_norm
            v_up = float(v_new @ up_u)
            if math.isfinite(v_up) and abs(v_up) > max_v_up:
                v_new = v_new + (float(np.clip(v_up, -max_v_up, max_v_up)) - v_up) * up_u

    hits = prev.direct_hits + 1
    t_conf = tracker._compute_track_confidence(
        direct_hits=hits,
        rms=rms_val,
        linearity=lin_val,
        occupied_bins=bins_val,
        coverage_fraction=cov_val,
        length_confidence=len_res["length_confidence"],
        prev_conf=0.0 if is_reacquire else prev.track_confidence,
        length_diag=len_res["diagnosis"],
    )
    return tracker._track_state_cls(
        track_id=prev.track_id,
        filtered_center_m=c_filt,
        velocity_mps=v_new,
        direction=d_smooth,
        span_m=span_out,
        measured_segment_m=seg,
        extrapolated_endpoints_m=ext,
        center_range_m=center_range_out,
        nearest_distance_m=nearest_out,
        last_direct_frame=int(frame_index),
        last_direct_time_s=float(time_s),
        last_update_frame=int(frame_index),
        last_update_time_s=float(time_s),
        direct_hits=hits,
        miss_count=0,
        confirmed=prev.confirmed or (hits >= tracker.cfg.confirm_hits),
        rms_orthogonal_m=rms_val,
        p95_orthogonal_m=float(cand["p95_orthogonal_m"]),
        sag_amplitude_m=None if cand.get("sag_amplitude_m") is None else float(cand["sag_amplitude_m"]),
        coverage_fraction=cov_val,
        largest_internal_gap_m=float(cand["largest_internal_gap_m"]),
        support_point_count=pts_val,
        occupied_bins=bins_val,
        linearity=lin_val,
        holder_candidates=holders_val,
        outside_box_count=int(cand.get("outside_box_count", 0)),
        state_time_s=meas_t,
        last_direct_measurement_time_s=meas_t,
        kf_p_pp=p_pp,
        kf_p_pv=p_pv,
        kf_p_vv=p_vv,
        raw_observed_span_m=raw_span_m,
        raw_observed_segment_m=raw_seg,
        locked_length_m=len_res["locked_length_m"],
        length_confidence=len_res["length_confidence"],
        track_confidence=t_conf,
        length_change_diagnosis=len_res["diagnosis"],
        length_constrained=len_res["constrained"],
        length_radar_dropout_likely=len_res["radar_dropout_likely"],
        length_consistent_hits=len_res["consistent_hits"],
        length_clean_grow_streak=len_res["grow_streak"],
        length_clean_grow_samples=len_res["grow_samples"],
        length_short_recal_streak=len_res.get("short_recal_streak", 0),
        length_short_recal_samples=len_res.get("short_recal_samples", ()),
        # Track reference RMS of length-setting observations (not tiny partial-scan fragments).
        length_best_rms_m=(
            rms_val
            if len_res["diagnosis"] in (LENGTH_DIAG_INIT_FULL_REVEAL, LENGTH_DIAG_INIT_CLEAN_REFINE, LENGTH_DIAG_LATE_FULL_REVEAL)
            else min(float(prev.length_best_rms_m), rms_val)
            if len_res["diagnosis"] == LENGTH_DIAG_CONSISTENT
            else float(prev.length_best_rms_m)
        ),
        length_peak_bins=max(int(prev.length_peak_bins), bins_val),
        length_peak_points=max(int(prev.length_peak_points), pts_val),
        length_peak_holders=max(int(prev.length_peak_holders), n_holders),
        holder_axial_vel_mps=float(holder_ax_vel),
        holder_axial_hits=int(holder_ax_hits),
        last_holder_centroids_m=next_holder_centroids,
        last_holder_time_s=next_holder_time_s,
        imm=next_imm,
        omega_radps=omega_out,
        accel_mps2=accel_out,
        imm_mode_probs=mode_probs_out,
        conf95_perp_m=conf95_perp_out,
        conf95_axial_m=conf95_axial_out,
        conf95_endpoint_m=conf95_end_out,
        curve_model=curve_model_val,
        catenary_sag_m=cat_sag_val,
        catenary_rms_m=cat_rms_val,
        catenary_apex_m=cat_apex_val,
        catenary_coeffs=cat_coeff_val,
    )
