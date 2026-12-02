"""Window slice assembly, CZM terrain filtering, and multi-wire candidate discovery.

Extracted verbatim from ``PlaygroundWireEngine.ingest_frame`` (Stage S3 modular refactor)
with zero behavioral drift.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .candidate_refinement import (
    _extract_orientation_free_corridor,
    _refine_and_validate_candidate,
    detect_playground_foreground_candidates,
)
from .deskew import (
    choose_deskew_or_raw_candidate,
    compute_safe_frame_dts,
    deskew_window_points,
    evaluate_deskew_eligibility,
    refine_deskew_velocity_4d,
)
from .ego_motion import (
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_FIXED,
    EGO_STATUS_UNOBS_PARTIAL,
    transform_points_between_poses,
)
from .ground import GROUND_CZM_UNKNOWN, fit_concentric_zone_ground


def run_window_assembly_and_discovery(engine: Any, ctx: Any) -> None:
    """Execute window assembly, CZM terrain filtering, and wire candidate discovery."""
    frame_index = ctx.frame_index
    time_s = ctx.time_s
    ab_cfg = ctx.ab_cfg
    active_range = ctx.active_range
    active_track = ctx.active_track
    ego_pose = ctx.ego_pose
    elig = ctx.elig
    frame_ego_ok = ctx.frame_ego_ok
    frame_ego_status = ctx.frame_ego_status
    win_slices = ctx.win_slices
    window_policy_reason = ctx.window_policy_reason

    def _resolve_window_ego_status(slices: list[_BufferedForegroundFrame]) -> tuple[bool, str]:
        if not slices:
            return False, frame_ego_status
        statuses = [s.ego_pose_status for s in slices]
        if all(st == EGO_STATUS_FIXED for st in statuses):
            return False, EGO_STATUS_FIXED
        if all(st == EGO_STATUS_COMPENSATED and s.ego_pose is not None for st, s in zip(statuses, slices)):
            return True, EGO_STATUS_COMPENSATED
        for st in reversed(statuses):
            if st not in (EGO_STATUS_FIXED, EGO_STATUS_COMPENSATED):
                return False, st
        return False, EGO_STATUS_UNOBS_PARTIAL

    def _assemble_slices(slices: list[_BufferedForegroundFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, int, int, float, int]:
        if not slices:
            empty3 = np.empty((0, 3), dtype=np.float64)
            empty1 = np.empty((0,), dtype=np.int64)
            empty_f = np.empty((0,), dtype=np.float64)
            t_val = float(time_s) if math.isfinite(float(time_s)) else float(frame_index) / max(engine.cfg.window.nominal_fps, 1e-6)
            return empty3, empty1, empty1, empty_f, t_val, t_val, 0, int(frame_index), int(frame_index), 0.0, 0
        dts, t_lat, anom = compute_safe_frame_dts(
            [s.frame_index for s in slices],
            [s.time_s for s in slices],
            nominal_fps=engine.cfg.window.nominal_fps,
            max_window_span_s=engine.cfg.deskew.max_window_span_s,
            dt_mismatch_tol_factor=engine.cfg.deskew.dt_mismatch_tol_factor,
        )
        ego_ok_win, _ = _resolve_window_ego_status(slices)
        dst_pose = slices[-1].ego_pose if ego_ok_win else None
        dt_by_slice = {id(s): float(dt_v) for s, dt_v in zip(slices, dts.tolist())}
        nonempty = [s for s in slices if len(s.xyz) > 0]
        if nonempty:
            if dst_pose is not None:
                # Strictly causal SE(3) ego-motion compensation into the latest sensor frame
                # without mutating buffered raw coordinates.
                pts_list = [
                    s.xyz if s is slices[-1] else transform_points_between_poses(s.xyz, s.ego_pose, dst_pose)
                    for s in nonempty
                ]
                pts_cat = np.vstack(pts_list)
            else:
                pts_cat = np.vstack([s.xyz for s in nonempty])
            f_refs = np.concatenate([np.full(len(s.xyz), s.frame_index, dtype=np.int64) for s in nonempty])
            p_refs = np.concatenate([s.raw_point_indices for s in nonempty])
            pt_dts = np.concatenate([
                np.clip(
                    dt_by_slice[id(s)] - s.point_time_offsets_s,
                    0.0,
                    engine.cfg.deskew.max_window_span_s,
                )
                for s in nonempty
            ])
        else:
            pts_cat = np.empty((0, 3), dtype=np.float64)
            f_refs = np.empty((0,), dtype=np.int64)
            p_refs = np.empty((0,), dtype=np.int64)
            pt_dts = np.empty((0,), dtype=np.float64)
        mid_t = t_lat - 0.5 * float(dts[0])
        dt_raw_span = float(slices[-1].time_s - slices[0].time_s)
        span_s = max(0.0, dt_raw_span) if math.isfinite(dt_raw_span) else max(0.0, float(dts[0]))
        dropped = sum(s.bg_stats.online_static_dropped for s in slices)
        return pts_cat, f_refs, p_refs, pt_dts, t_lat, mid_t, anom, slices[0].frame_index, slices[-1].frame_index, span_s, dropped

    def _assemble_slice_intensities(
        slices: list[_BufferedForegroundFrame],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        nonempty = [s for s in slices if len(s.xyz) > 0]
        if not nonempty:
            return None, None
        if all(s.intensity_raw is not None for s in nonempty):
            i_raw_cat = np.concatenate([s.intensity_raw for s in nonempty])
            i_norm_cat = np.concatenate([
                s.intensity_norm if s.intensity_norm is not None else s.intensity_raw
                for s in nonempty
            ])
            return i_raw_cat, i_norm_cat
        return None, None

    (
        win_xyz,
        win_frame_refs,
        win_pt_refs,
        win_point_dts,
        safe_t_latest,
        raw_mid_time_s,
        dt_anomalies,
        w_start_f,
        w_end_f,
        w_span_s,
        online_dropped,
    ) = _assemble_slices(win_slices)
    win_i_raw, win_i_norm = _assemble_slice_intensities(win_slices)
    win_point_times = safe_t_latest - win_point_dts
    win_actual = len(win_slices)

    used_frame_refs = win_frame_refs
    used_pt_refs = win_pt_refs
    used_fg_count = len(win_xyz)

    if engine._open_air_mode and frame_ego_ok and ego_pose is not None:
        # Align vertical axis to true gravity-up expressed in the current pitched/rolled sensor frame.
        R_ws_up = np.asarray(ego_pose.rotation_world_from_sensor, dtype=np.float64)
        up = R_ws_up.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up_n = float(np.linalg.norm(up))
        up = up / up_n if up_n > 1e-9 else engine.ground_model.up_vector
    else:
        up = engine.ground_model.up_vector

    # S0.1: Strictly causal INS gravity-aligned CZM terrain filtering (airborne open-air only;
    # ground playground has czm_enabled=False and bypasses with 0 overhead).
    czm_status: str | None = None
    czm_filtered_count = 0
    if engine._open_air_mode and engine.cfg.ground.czm_enabled:
        if len(win_xyz) >= engine.cfg.ground.czm_min_zone_points:
            engine.czm_ground_model, czm_keep = fit_concentric_zone_ground(
                win_xyz, engine.cfg.ground, up_vector=up, return_keep_mask=True
            )
            czm_status = engine.czm_ground_model.status
            if engine.czm_ground_model.is_usable:
                n_kept_czm = int(np.count_nonzero(czm_keep))
                czm_filtered_count = int(len(win_xyz) - n_kept_czm)
                if czm_filtered_count > 0:
                    win_xyz = win_xyz[czm_keep]
                    win_frame_refs = win_frame_refs[czm_keep]
                    win_pt_refs = win_pt_refs[czm_keep]
                    win_point_dts = win_point_dts[czm_keep]
                    win_point_times = win_point_times[czm_keep]
                    if win_i_raw is not None:
                        win_i_raw = win_i_raw[czm_keep]
                    if win_i_norm is not None:
                        win_i_norm = win_i_norm[czm_keep]
                    used_frame_refs = win_frame_refs
                    used_pt_refs = win_pt_refs
                    used_fg_count = len(win_xyz)
        else:
            engine.czm_ground_model = None
            czm_status = GROUND_CZM_UNKNOWN
    candidates: list[dict] = []
    search_mode = "prior_free_full_fov"
    prop_meta: dict = {}
    use_deskew = False
    deskew_velocity_used: tuple[float, float, float] | None = elig.shift_velocity_mps
    deskew_velocity_refined = False
    fallback_reason: str | None = elig.reason
    rms_compare: dict | None = None

    def _stamp_measurement_time(cands: list[dict], point_times: np.ndarray, is_deskew_hyp: bool) -> None:
        if not engine.cfg.deskew.enabled:
            return
        for cand in cands:
            if is_deskew_hyp:
                cand["measurement_time_s"] = float(safe_t_latest)
            else:
                b_idx = cand.get("body_support_fg_indices")
                if b_idx is not None and len(b_idx) > 0 and len(point_times) > 0:
                    m_t = float(np.mean(point_times[b_idx]))
                    cand["measurement_time_s"] = min(float(safe_t_latest), m_t)
                else:
                    cand["measurement_time_s"] = float(raw_mid_time_s)

    def _search_active_hypothesis(
        pts_xyz: np.ndarray,
        raw_pts_xyz: np.ndarray,
        frame_refs: np.ndarray,
        point_times: np.ndarray,
        target_t: float | None,
        pad_lat_m: float,
        win_n: int,
        is_deskew_hyp: bool,
        allow_prior_free_fallback: bool = True,
        fg_intensity_raw: np.ndarray | None = None,
        fg_intensity_norm: np.ndarray | None = None,
    ) -> tuple[dict | None, str, dict]:
        spec = engine.tracker.local_corridor_spec(frame_index, time_s, target_time_s=target_t)
        assert spec is not None
        hyp_mode = "local_corridor"
        hyp_meta: dict = {}
        hyp_cands: list[dict] = []
        # Lossless local spatial crop around predicted track reduces 5,000-pt Mode B
        # clutter clouds to ~200 local points for corridor refinement, holder separation,
        # vertical shell checks, and fallback proposals (indices remapped back to full window).
        crop_rad = engine.cfg.tracking.max_assoc_center_jump_m + spec["half_len_m"] + 4.5 + float(pad_lat_m)
        c_s = spec["center_m"]
        if len(pts_xyz) > 350:
            in_crop = (
                (np.abs(pts_xyz[:, 0] - c_s[0]) <= crop_rad)
                & (np.abs(pts_xyz[:, 1] - c_s[1]) <= crop_rad)
                & (np.abs(pts_xyz[:, 2] - c_s[2]) <= crop_rad)
            )
            crop_idx = np.flatnonzero(in_crop)
        else:
            crop_idx = None

        if crop_idx is not None:
            if crop_idx.size < engine.cfg.refine.min_inlier_points:
                return None, hyp_mode, hyp_meta
            w_pts = pts_xyz[crop_idx]
            w_raw = raw_pts_xyz[crop_idx]
            w_frefs = frame_refs[crop_idx]
            w_ptimes = point_times[crop_idx]
            w_ir = fg_intensity_raw[crop_idx] if fg_intensity_raw is not None else None
            w_in = fg_intensity_norm[crop_idx] if fg_intensity_norm is not None else None
        else:
            w_pts, w_raw, w_frefs, w_ptimes = pts_xyz, raw_pts_xyz, frame_refs, point_times
            w_ir, w_in = fg_intensity_raw, fg_intensity_norm

        local_idx = _extract_orientation_free_corridor(
            w_pts,
            spec["center_m"],
            spec["direction"],
            up,
            spec["gate_lat_m"] + float(pad_lat_m),
            spec["gate_vert_m"],
            spec["half_len_m"],
        )
        if local_idx.size >= engine.cfg.refine.min_inlier_points:
            cand = _refine_and_validate_candidate(
                w_pts,
                local_idx,
                engine.cfg,
                init_direction=spec["direction"],
                init_point=spec["center_m"],
                up_vector=up,
                is_acquisition=False,
                window_frames_actual=win_n,
                proposal_kind="local_corridor",
                fg_frame_ids=w_frefs,
                fg_point_times=w_ptimes,
                fg_intensity_raw=w_ir,
                fg_intensity_norm=w_in,
                background=engine.background,
                raw_fg_xyz=w_raw,
                ground_model=engine.ground_model,
            )
            if cand is not None:
                hyp_cands.append(cand)
        if allow_prior_free_fallback and not hyp_cands and len(w_pts) >= engine.cfg.refine.min_inlier_points:
            hyp_mode = "local_corridor_fallback_prior_free"
            rad_sub = engine.cfg.tracking.max_assoc_center_jump_m + spec["half_len_m"] + 3.0 + float(pad_lat_m)
            near_mask = np.linalg.norm(w_pts - spec["center_m"][None, :], axis=1) <= rad_sub
            hyp_cands, hyp_meta = detect_playground_foreground_candidates(
                w_pts, engine.cfg, ground_model=engine.ground_model,
                is_acquisition=False, window_frames_actual=win_n,
                search_subset_mask=near_mask,
                fg_frame_ids=w_frefs,
                fg_point_times=w_ptimes,
                fg_intensity_raw=w_ir,
                fg_intensity_norm=w_in,
                background=engine.background,
                raw_fg_xyz=w_raw,
            )
        if crop_idx is not None and hyp_cands:
            for cand in hyp_cands:
                cand["body_support_fg_indices"] = crop_idx[cand["body_support_fg_indices"]]
                cand["outside_box_fg_indices"] = crop_idx[cand["outside_box_fg_indices"]]
        _stamp_measurement_time(hyp_cands, point_times, is_deskew_hyp)
        matched = []
        for cand in hyp_cands:
            if win_n > engine.cfg.window.moving_frames and cand.get("unique_frame_count", 1) < engine.cfg.support.min_unique_frames:
                continue
            ok, cost = engine.tracker._matches_active(cand, frame_index, time_s)
            if ok:
                matched.append((cost, cand))
        if matched:
            matched.sort(key=lambda item: item[0])
            return matched[0][1], hyp_mode, hyp_meta
        return None, hyp_mode, hyp_meta

    if engine.tracker.active is not None:
        if elig.eligible:
            if win_actual < 2 or len(win_xyz) < engine.cfg.refine.min_inlier_points:
                fallback_reason = "WINDOW_TOO_SHORT"
                best_raw, search_mode, prop_meta = _search_active_hypothesis(
                    win_xyz, win_xyz, win_frame_refs, win_point_times,
                    raw_mid_time_s, 0.0, win_actual, False,
                    fg_intensity_raw=win_i_raw, fg_intensity_norm=win_i_norm,
                )
                if best_raw is not None:
                    candidates = [best_raw]
            else:
                assert elig.shift_velocity_mps is not None
                v_prior_shift = elig.shift_velocity_mps
                omega_prior_shift = float(elig.omega_radps) if engine.cfg.deskew.rigid_rotation_deskew_enabled else 0.0
                pivot_shift = elig.pivot_center_m
                shifted_xyz = deskew_window_points(
                    win_xyz,
                    win_point_dts,
                    v_prior_shift,
                    omega_radps=omega_prior_shift,
                    pivot_center_m=pivot_shift,
                    up_vector=up,
                )
                cand_deskew, mode_sh, meta_sh = _search_active_hypothesis(
                    shifted_xyz, win_xyz, win_frame_refs, win_point_times,
                    safe_t_latest, engine.cfg.deskew.corridor_pad_m, win_actual, True,
                    allow_prior_free_fallback=True,
                    fg_intensity_raw=win_i_raw, fg_intensity_norm=win_i_norm,
                )
                # Strictly causal 4D space-time velocity refinement on current window
                # points: tightens RMS & adapts immediately during acceleration/braking.
                if (
                    engine.cfg.deskew.velocity_refine_enabled
                    and cand_deskew is not None
                    and active_track is not None
                ):
                    body_idx = cand_deskew.get("body_support_fg_indices")
                    if body_idx is not None and len(body_idx) >= 10:
                        v_ref = refine_deskew_velocity_4d(
                            win_xyz[body_idx],
                            win_point_dts[body_idx],
                            v_prior_shift,
                            cand_deskew["direction"],
                            cand_deskew["center_m"],
                            engine.cfg.deskew,
                        )
                        if v_ref is not None:
                            v_ref_use = v_ref
                            includes_ax = False
                            if elig.deskew_mode in ("HOLDER_AXIAL_3D", "RIGID_3D_ROT") and elig.axial_speed_mps:
                                d_ax = np.asarray(active_track.direction, dtype=np.float64)
                                dn_ax = float(np.linalg.norm(d_ax))
                                if dn_ax > 1e-9:
                                    d_ax = d_ax / dn_ax
                                    v_comb = np.asarray(v_ref, dtype=np.float64) + float(elig.axial_speed_mps) * d_ax
                                    vn_comb = float(np.linalg.norm(v_comb))
                                    if vn_comb > engine.cfg.deskew.max_speed_mps:
                                        v_comb = v_comb * (engine.cfg.deskew.max_speed_mps / vn_comb)
                                    v_ref_use = (float(v_comb[0]), float(v_comb[1]), float(v_comb[2]))
                                    includes_ax = True
                            ref_shifted = deskew_window_points(
                                win_xyz,
                                win_point_dts,
                                v_ref_use,
                                omega_radps=omega_prior_shift,
                                pivot_center_m=pivot_shift,
                                up_vector=up,
                            )
                            cand_ref, mode_ref, meta_ref = _search_active_hypothesis(
                                ref_shifted, win_xyz, win_frame_refs, win_point_times,
                                safe_t_latest, engine.cfg.deskew.corridor_pad_m, win_actual, True,
                                allow_prior_free_fallback=False,
                                fg_intensity_raw=win_i_raw, fg_intensity_norm=win_i_norm,
                            )
                            if (
                                cand_ref is not None
                                and cand_ref["rms_orthogonal_m"] <= cand_deskew["rms_orthogonal_m"] - engine.cfg.deskew.velocity_refine_min_rms_gain_m
                                and cand_ref["occupied_bins"] >= max(3, cand_deskew["occupied_bins"] - 1)
                                and cand_ref["span_m"] >= cand_deskew["span_m"] * 0.85
                            ):
                                cand_ref["refined_velocity_mps"] = list(v_ref_use)
                                cand_ref["refined_vel_includes_axial"] = bool(includes_ax)
                                cand_deskew, mode_sh, meta_sh = cand_ref, mode_ref, meta_ref
                                deskew_velocity_used = v_ref_use
                                deskew_velocity_refined = True

                # When deskew already matched cleanly inside the predicted corridor,
                # skip the expensive full-FOV prior-free fallback on the smeared raw cloud
                # while still running the lightweight local-corridor check for safety comparison.
                raw_allow_fallback = cand_deskew is None
                cand_raw, mode_raw, meta_raw = _search_active_hypothesis(
                    win_xyz, win_xyz, win_frame_refs, win_point_times,
                    raw_mid_time_s, 0.0, win_actual, False,
                    allow_prior_free_fallback=raw_allow_fallback,
                    fg_intensity_raw=win_i_raw, fg_intensity_norm=win_i_norm,
                )
                chosen, use_deskew, fallback_reason, rms_compare = choose_deskew_or_raw_candidate(
                    cand_deskew, cand_raw, engine.cfg.deskew,
                )
                if use_deskew:
                    search_mode, prop_meta = mode_sh, meta_sh
                else:
                    search_mode, prop_meta = mode_raw, meta_raw

                # Causal sparse-expand fallback: when a medium/receding deskewed window
                # hits a Risley scan petal gap (`BOTH_FAILED`) at mid/far range, retry a
                # longer already-buffered causal window before giving up to COASTING/LOST.
                exp_w = int(getattr(engine.cfg.deskew, "sparse_expand_window_frames", 14))
                if (
                    chosen is None
                    and engine.fixed_window_frames is None
                    and getattr(engine.cfg.deskew, "sparse_expand_fallback_enabled", False)
                    and win_actual < exp_w
                    and active_range is not None
                    and float(active_range) >= float(getattr(engine.cfg.deskew, "sparse_expand_min_range_m", 40.0))
                    and (elig.speed_perp_mps is None or float(elig.speed_perp_mps) <= engine.cfg.deskew.fast_speed_mps)
                ):
                    exp_min = frame_index - exp_w + 1
                    exp_slices = [item for item in engine._buffer if exp_min <= item.frame_index <= frame_index]
                    if len(exp_slices) > win_actual:
                        (
                            e_xyz, e_f_refs, e_p_refs, e_dts, e_t_lat, e_mid_t,
                            _, e_start_f, e_end_f, e_span_s, e_dropped,
                        ) = _assemble_slices(exp_slices)
                        if len(e_xyz) >= engine.cfg.refine.min_inlier_points:
                            e_i_raw, e_i_norm = _assemble_slice_intensities(exp_slices)
                            e_pt_times = e_t_lat - e_dts
                            e_shifted = deskew_window_points(
                                e_xyz,
                                e_dts,
                                v_prior_shift,
                                omega_radps=omega_prior_shift,
                                pivot_center_m=pivot_shift,
                                up_vector=up,
                            )
                            cand_ed, mode_ed, meta_ed = _search_active_hypothesis(
                                e_shifted, e_xyz, e_f_refs, e_pt_times,
                                e_t_lat, engine.cfg.deskew.corridor_pad_m, len(exp_slices), True,
                                allow_prior_free_fallback=True,
                                fg_intensity_raw=e_i_raw, fg_intensity_norm=e_i_norm,
                            )
                            cand_er, mode_er, meta_er = _search_active_hypothesis(
                                e_xyz, e_xyz, e_f_refs, e_pt_times,
                                e_mid_t, 0.0, len(exp_slices), False,
                                allow_prior_free_fallback=(cand_ed is None),
                                fg_intensity_raw=e_i_raw, fg_intensity_norm=e_i_norm,
                            )
                            chosen_e, use_ed, fb_e, cmp_e = choose_deskew_or_raw_candidate(
                                cand_ed, cand_er, engine.cfg.deskew,
                            )
                            if chosen_e is not None:
                                # Freshness invariant: expanded fallback MUST include body support
                                # from the current update interval so total occlusion never recycles
                                # stale pre-occlusion frames to suppress LOST expiry.
                                body_idx_e = chosen_e.get("body_support_fg_indices")
                                fresh_cut = int(frame_index) - int(engine.cfg.window.update_step_frames)
                                has_fresh = (
                                    body_idx_e is not None
                                    and len(body_idx_e) > 0
                                    and int(e_f_refs[body_idx_e].max()) >= fresh_cut
                                )
                                if not has_fresh:
                                    chosen_e = None
                            if chosen_e is not None:
                                chosen = chosen_e
                                use_deskew = use_ed
                                fallback_reason = fb_e
                                rms_compare = cmp_e
                                window_policy_reason = "DESKEW_SPARSE_EXPAND"
                                search_mode, prop_meta = (mode_ed, meta_ed) if use_ed else (mode_er, meta_er)
                                used_frame_refs = e_f_refs
                                used_pt_refs = e_p_refs
                                used_fg_count = len(e_xyz)
                                w_start_f = e_start_f
                                w_end_f = e_end_f
                                win_actual = len(exp_slices)
                                w_span_s = e_span_s
                                online_dropped = e_dropped

                # Safety fallback on abrupt stop/reversal: retry un-deskewed trailing short window
                # when (a) deskew+raw failed, (b) deskew was rejected for RMS degradation, OR
                # (c) IMM multi-hypothesis freshness check detects that the chosen candidate only
                # fits stale pre-maneuver frames (max_body_frame < frame_index - 1) while fresh
                # post-stop / post-reversal returns exist around the previous track center.
                chosen_stale_ghost = False
                if (
                    chosen is not None
                    and getattr(engine.cfg.tracking, "use_imm_predictor", False)
                    and active_track is not None
                    and active_track.speed_mps >= 0.85
                    and win_actual >= 5
                ):
                    b_idx_chk = chosen.get("body_support_fg_indices")
                    if b_idx_chk is not None and len(b_idx_chk) > 0:
                        max_b_f = int(used_frame_refs[b_idx_chk].max())
                        # Require >= 3 trailing frames completely absent from body support
                        # so natural 1-2 frame NA70 petal gaps on steady wires never false-trigger,
                        # while abrupt stops & 180-deg reversals (missing last 3-4 frames) rescue immediately.
                        if max_b_f < int(frame_index) - 2:
                            chosen_stale_ghost = True

                need_short_fb = (
                    chosen is None
                    or chosen_stale_ghost
                    or (
                        not use_deskew
                        and fallback_reason == "RMS_DEGRADED"
                        and float(chosen.get("rms_orthogonal_m", 0.0)) > 0.065
                    )
                )
                if need_short_fb and engine.fixed_window_frames is None and win_actual > engine.cfg.window.moving_frames:
                    short_min = frame_index - engine.cfg.window.moving_frames + 1
                    short_slices = [s for s in win_slices if s.frame_index >= short_min]
                    if short_slices and len(short_slices) < win_actual:
                        (
                            s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                            _, s_start_f, s_end_f, s_span_s, s_dropped,
                        ) = _assemble_slices(short_slices)
                        s_i_raw, s_i_norm = _assemble_slice_intensities(short_slices)
                        s_pt_times = s_t_lat - s_dts
                        cand_short = None
                        mode_s = "local_corridor"
                        meta_s: dict = {}
                        if chosen_stale_ghost and active_track is not None and len(s_xyz) >= engine.cfg.refine.min_inlier_points:
                            # IMM Model 0 (Stop) / Model 2 (Reversal) maneuver corridor hypothesis:
                            # search trailing 5-frame raw cloud centered at previous filtered center
                            # with widened lateral envelope to immediately capture stopped or reversed wire.
                            c_prev_m = active_track.filtered_center_m
                            d_prev_m = active_track.direction
                            man_lat = max(2.2, min(4.2, active_track.speed_mps * 1.1 + 1.2))
                            man_hl = max(4.5, active_track.span_m * 0.5 + engine.cfg.tracking.local_corridor_end_pad_m)
                            man_idx = _extract_orientation_free_corridor(
                                s_xyz, c_prev_m, d_prev_m, up, man_lat,
                                engine.cfg.tracking.local_corridor_vertical_m + 0.35, man_hl,
                            )
                            if man_idx.size >= engine.cfg.refine.min_inlier_points:
                                cand_short = _refine_and_validate_candidate(
                                    s_xyz, man_idx, engine.cfg,
                                    init_direction=d_prev_m, init_point=c_prev_m,
                                    up_vector=up, is_acquisition=False,
                                    window_frames_actual=len(short_slices),
                                    proposal_kind="local_corridor_maneuver",
                                    fg_frame_ids=s_f_refs, fg_point_times=s_pt_times,
                                    fg_intensity_raw=s_i_raw, fg_intensity_norm=s_i_norm,
                                    background=engine.background, raw_fg_xyz=s_xyz,
                                    ground_model=engine.ground_model,
                                )
                                if cand_short is not None:
                                    _stamp_measurement_time([cand_short], s_pt_times, False)
                                    mode_s = "imm_maneuver_corridor"
                        if cand_short is None:
                            cand_short, mode_s, meta_s = _search_active_hypothesis(
                                s_xyz, s_xyz, s_f_refs, s_pt_times,
                                s_mid_t, 0.0, len(short_slices), False,
                                allow_prior_free_fallback=chosen_stale_ghost,
                                fg_intensity_raw=s_i_raw, fg_intensity_norm=s_i_norm,
                            )
                        short_is_fresh = False
                        if cand_short is not None:
                            sb_chk = cand_short.get("body_support_fg_indices")
                            if sb_chk is not None and len(sb_chk) > 0:
                                short_is_fresh = int(s_f_refs[sb_chk].max()) >= int(frame_index) - 1
                        accept_short = cand_short is not None and (
                            chosen is None
                            or (chosen_stale_ghost and short_is_fresh)
                            or (
                                not chosen_stale_ghost
                                and float(cand_short["rms_orthogonal_m"]) < float(chosen["rms_orthogonal_m"]) * 0.82
                            )
                        )
                        if accept_short and cand_short is not None:
                            was_none = chosen is None
                            chosen = cand_short
                            use_deskew = False
                            fallback_reason = (
                                "STALE_DESKEW_MANEUVER"
                                if chosen_stale_ghost
                                else ("SHORT_WINDOW_FALLBACK" if was_none else "RMS_DEGRADED_SHORT_SHRINK")
                            )
                            window_policy_reason = (
                                "DESKEW_STALE_MANEUVER_RESCUE"
                                if chosen_stale_ghost
                                else ("DESKEW_SHORT_FALLBACK" if was_none else "DESKEW_MANEUVER_SHRINK")
                            )
                            search_mode, prop_meta = mode_s, meta_s
                            used_frame_refs = s_f_refs
                            used_pt_refs = s_p_refs
                            used_fg_count = len(s_xyz)
                            w_start_f = s_start_f
                            w_end_f = s_end_f
                            win_actual = len(short_slices)
                            w_span_s = s_span_s
                            online_dropped = s_dropped
                if chosen is not None:
                    candidates = [chosen]
        else:
            target_t = raw_mid_time_s if engine.cfg.deskew.enabled else None
            cand_nd, search_mode, prop_meta = _search_active_hypothesis(
                win_xyz, win_xyz, win_frame_refs, win_point_times,
                target_t, 0.0, win_actual, False,
                allow_prior_free_fallback=True,
                fg_intensity_raw=win_i_raw, fg_intensity_norm=win_i_norm,
            )
            if cand_nd is not None:
                candidates.append(cand_nd)
            # Causal static-to-moving onset / far-range mid fallback: when a locked
            # static/far wire fails on a long 15f window, try an intermediate 10f
            # window at far range before falling back to 5-6f so sparse far wires
            # are not starved while sudden onset motion still breaks turnaround loops.
            short_static_n = max(
                int(engine.cfg.window.moving_frames),
                6 if (active_range is not None and active_range >= engine.cfg.window.static_far_range_m) else int(engine.cfg.window.moving_frames),
            )
            if not candidates and engine.fixed_window_frames is None and win_actual > short_static_n:
                fb_trials: list[tuple[int, str]] = []
                mid_far_n = int(getattr(engine.cfg.window, "static_far_short_fallback_frames", 0))
                far_max_r = float(getattr(engine.cfg.window, "relock_far_max_range_m", 95.0))
                if (
                    active_range is not None
                    and engine.cfg.window.static_far_range_m <= active_range <= far_max_r
                    and mid_far_n > short_static_n
                    and win_actual > mid_far_n
                ):
                    fb_trials.append((mid_far_n, "STATIC_FAR_MID_FALLBACK"))
                fb_trials.append((short_static_n, "STATIC_SHORT_FALLBACK"))
                for fb_n, fb_reason in fb_trials:
                    short_min = frame_index - fb_n + 1
                    short_slices = [s for s in win_slices if s.frame_index >= short_min]
                    if short_slices and len(short_slices) < win_actual:
                        (
                            s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                            _, s_start_f, s_end_f, s_span_s, s_dropped,
                        ) = _assemble_slices(short_slices)
                        s_i_raw, s_i_norm = _assemble_slice_intensities(short_slices)
                        s_pt_times = s_t_lat - s_dts
                        cand_short, mode_s, meta_s = _search_active_hypothesis(
                            s_xyz, s_xyz, s_f_refs, s_pt_times,
                            s_mid_t, 0.0, len(short_slices), False,
                            fg_intensity_raw=s_i_raw, fg_intensity_norm=s_i_norm,
                        )
                        if cand_short is not None:
                            candidates = [cand_short]
                            search_mode = f"{mode_s}_short_fallback"
                            prop_meta = meta_s
                            window_policy_reason = fb_reason
                            used_frame_refs = s_f_refs
                            used_pt_refs = s_p_refs
                            used_fg_count = len(s_xyz)
                            w_start_f = s_start_f
                            w_end_f = s_end_f
                            win_actual = len(short_slices)
                            w_span_s = s_span_s
                            online_dropped = s_dropped
                            break
        # Symmetric local corridor + rigid deskew + 4D velocity refinement for ALL
        # secondary active tracks (multi-wire support without primary-only asymmetry).
        if len(engine.tracker.active_tracks) > 1 and active_track is not None:
            sec_dsk_on = bool(getattr(engine.cfg.deskew, "secondary_tracks_deskew_enabled", True))
            for sec_trk in engine.tracker.active_tracks:
                if sec_trk.track_id == active_track.track_id:
                    continue
                sec_elig = (
                    evaluate_deskew_eligibility(sec_trk, frame_index, engine.cfg.deskew, tracking_cfg=engine.cfg.tracking)
                    if sec_dsk_on
                    else None
                )
                sec_cand_deskew = None
                if sec_elig is not None and sec_elig.eligible and sec_elig.shift_velocity_mps is not None and win_actual >= 2:
                    sec_om = float(sec_elig.omega_radps) if engine.cfg.deskew.rigid_rotation_deskew_enabled else 0.0
                    sec_sh_xyz = deskew_window_points(
                        win_xyz,
                        win_point_dts,
                        sec_elig.shift_velocity_mps,
                        omega_radps=sec_om,
                        pivot_center_m=sec_elig.pivot_center_m,
                        up_vector=up,
                    )
                    sec_spec_d = engine.tracker._corridor_for_track(
                        sec_trk, frame_index, time_s, target_time_s=safe_t_latest
                    )
                    sec_idx_d = _extract_orientation_free_corridor(
                        sec_sh_xyz,
                        sec_spec_d["center_m"],
                        sec_spec_d["direction"],
                        up,
                        sec_spec_d["gate_lat_m"] + engine.cfg.deskew.corridor_pad_m,
                        sec_spec_d["gate_vert_m"],
                        sec_spec_d["half_len_m"],
                    )
                    if sec_idx_d.size >= engine.cfg.refine.min_inlier_points:
                        sec_cand_deskew = _refine_and_validate_candidate(
                            sec_sh_xyz,
                            sec_idx_d,
                            engine.cfg,
                            init_direction=sec_spec_d["direction"],
                            init_point=sec_spec_d["center_m"],
                            up_vector=up,
                            is_acquisition=False,
                            window_frames_actual=win_actual,
                            proposal_kind="local_corridor_sec_deskew",
                            fg_frame_ids=win_frame_refs,
                            fg_point_times=win_point_times,
                            fg_intensity_raw=win_i_raw,
                            fg_intensity_norm=win_i_norm,
                            background=engine.background,
                            raw_fg_xyz=win_xyz,
                            ground_model=engine.ground_model,
                        )
                        if sec_cand_deskew is not None:
                            _stamp_measurement_time([sec_cand_deskew], win_point_times, True)
                            # Optional 4D velocity refinement for secondary track
                            sb_idx = sec_cand_deskew.get("body_support_fg_indices")
                            if engine.cfg.deskew.velocity_refine_enabled and sb_idx is not None and len(sb_idx) >= 10:
                                sv_ref = refine_deskew_velocity_4d(
                                    win_xyz[sb_idx],
                                    win_point_dts[sb_idx],
                                    sec_elig.shift_velocity_mps,
                                    sec_cand_deskew["direction"],
                                    sec_cand_deskew["center_m"],
                                    engine.cfg.deskew,
                                )
                                if sv_ref is not None:
                                    sec_cand_deskew["refined_velocity_mps"] = list(sv_ref)
                                    sec_cand_deskew["refined_vel_includes_axial"] = False

                sec_spec = engine.tracker._corridor_for_track(
                    sec_trk, frame_index, time_s,
                    target_time_s=raw_mid_time_s if engine.cfg.deskew.enabled else None,
                )
                sec_idx = _extract_orientation_free_corridor(
                    win_xyz,
                    sec_spec["center_m"],
                    sec_spec["direction"],
                    up,
                    sec_spec["gate_lat_m"],
                    sec_spec["gate_vert_m"],
                    sec_spec["half_len_m"],
                )
                sec_cand_raw = None
                if sec_idx.size >= engine.cfg.refine.min_inlier_points:
                    sec_cand_raw = _refine_and_validate_candidate(
                        win_xyz,
                        sec_idx,
                        engine.cfg,
                        init_direction=sec_spec["direction"],
                        init_point=sec_spec["center_m"],
                        up_vector=up,
                        is_acquisition=False,
                        window_frames_actual=win_actual,
                        proposal_kind="local_corridor",
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        fg_intensity_raw=win_i_raw,
                        fg_intensity_norm=win_i_norm,
                        background=engine.background,
                        raw_fg_xyz=win_xyz,
                        ground_model=engine.ground_model,
                    )
                    if sec_cand_raw is not None:
                        _stamp_measurement_time([sec_cand_raw], win_point_times, False)

                if sec_cand_deskew is not None or sec_cand_raw is not None:
                    sec_chosen, _, _, _ = choose_deskew_or_raw_candidate(
                        sec_cand_deskew, sec_cand_raw, engine.cfg.deskew
                    )
                    if sec_chosen is not None:
                        candidates.append(sec_chosen)
        # Open-air concurrent multi-wire discovery (e.g. 3-phase high-voltage corridors):
        # while Track 1 is already locked, also update tentative tracks & scan unclaimed
        # residual foreground outside active corridors so parallel phases confirm cleanly.
        # Strictly bypassed in ground playground modes (`_open_air_mode == False`).
        if engine._open_air_mode and ab_cfg.multi_wire_discovery_enabled and len(win_xyz) >= engine.cfg.refine.min_inlier_points:
            # 1. Local corridor updates for tentative secondary wires so they promote promptly
            for tent_trk in engine.tracker.tentative_tracks:
                t_spec = engine.tracker._corridor_for_track(
                    tent_trk, frame_index, time_s,
                    target_time_s=raw_mid_time_s if engine.cfg.deskew.enabled else None,
                )
                t_idx = _extract_orientation_free_corridor(
                    win_xyz,
                    t_spec["center_m"],
                    t_spec["direction"],
                    up,
                    t_spec["gate_lat_m"],
                    t_spec["gate_vert_m"],
                    t_spec["half_len_m"],
                )
                if t_idx.size >= engine.cfg.refine.min_inlier_points:
                    t_cand = _refine_and_validate_candidate(
                        win_xyz,
                        t_idx,
                        engine.cfg,
                        init_direction=t_spec["direction"],
                        init_point=t_spec["center_m"],
                        up_vector=up,
                        is_acquisition=False,
                        window_frames_actual=win_actual,
                        proposal_kind="local_corridor_tentative",
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        fg_intensity_raw=win_i_raw,
                        fg_intensity_norm=win_i_norm,
                        background=engine.background,
                        raw_fg_xyz=win_xyz,
                        ground_model=engine.ground_model,
                    )
                    if t_cand is not None:
                        _stamp_measurement_time([t_cand], win_point_times, False)
                        candidates.append(t_cand)

            # 2. Residual full-FOV discovery outside already-claimed track corridors.
            # Run immediately on the first 3 locked updates (so parallel 3-phase corridors lock
            # promptly), then periodically at `multi_wire_discovery_interval_updates` to keep
            # per-frame CPU well inside real-time budgets even in heavy mountain/pylon clutter.
            engine._open_air_locked_updates += 1
            disc_int = max(1, int(ab_cfg.multi_wire_discovery_interval_updates))
            run_res_disc = (
                search_mode != "local_corridor_fallback_prior_free"
                and not use_deskew
                and (
                    engine._open_air_locked_updates <= 2
                    or (engine._open_air_locked_updates % disc_int) == 0
                )
            )
            if run_res_disc and len(engine.tracker.active_tracks) < engine.cfg.tracking.max_tracks:
                excl_r = float(ab_cfg.multi_wire_exclude_radius_m)
                residual_mask = np.ones(len(win_xyz), dtype=bool)
                claimed_segs: list[tuple[np.ndarray, np.ndarray, float]] = []
                for atrk in engine.tracker.active_tracks:
                    if atrk.measured_segment_m is not None:
                        sag_v = max(2.2, float(getattr(atrk, "catenary_sag_m", 0.0) or 0.0) + 1.5)
                        claimed_segs.append((
                            np.asarray(atrk.measured_segment_m[0], dtype=np.float64),
                            np.asarray(atrk.measured_segment_m[1], dtype=np.float64),
                            sag_v,
                        ))
                for c_existing in candidates:
                    cseg = c_existing.get("measured_segment_m")
                    if cseg is not None and len(cseg) == 2:
                        sag_v = max(2.2, float(c_existing.get("catenary_sag_m", 0.0) or 0.0) + 1.5)
                        claimed_segs.append((
                            np.asarray(cseg[0], dtype=np.float64),
                            np.asarray(cseg[1], dtype=np.float64),
                            sag_v,
                        ))
                for seg_a, seg_b, vert_excl in claimed_segs:
                    ab_vec = seg_b - seg_a
                    ab_len2 = float(np.dot(ab_vec, ab_vec))
                    if ab_len2 <= 1e-9:
                        continue
                    rel_p = win_xyz - seg_a[None, :]
                    proj_t = np.clip((rel_p @ ab_vec) / ab_len2, -0.15, 1.15)
                    closest_p = seg_a[None, :] + proj_t[:, None] * ab_vec[None, :]
                    diff_p = win_xyz - closest_p
                    v_off = np.abs(diff_p @ up)
                    h_vec = diff_p - (diff_p @ up)[:, None] * up[None, :]
                    h_d2 = np.einsum("ij,ij->i", h_vec, h_vec)
                    # Anisotropic exclusion tube: tight laterally (preserves 3.5 m parallel phases),
                    # taller vertically to cover large catenary sag (4.5 m) so a single sagging wire
                    # never re-spawns duplicate ghost tracks on its own ends/apex.
                    residual_mask &= ~((h_d2 <= excl_r * excl_r) & (v_off <= vert_excl))
                if int(np.count_nonzero(residual_mask)) >= max(10, engine.cfg.refine.acquire_min_points):
                    res_cands, _ = detect_playground_foreground_candidates(
                        win_xyz,
                        engine.cfg,
                        ground_model=engine.ground_model,
                        is_acquisition=True,
                        window_frames_actual=win_actual,
                        search_subset_mask=residual_mask,
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        fg_intensity_raw=win_i_raw,
                        fg_intensity_norm=win_i_norm,
                        background=engine.background,
                        raw_fg_xyz=win_xyz,
                        disable_hough=True,
                    )
                    if res_cands:
                        _stamp_measurement_time(res_cands, win_point_times, False)
                        for rc in res_cands:
                            rc_c = np.asarray(rc["center_m"], dtype=np.float64)
                            rc_d = np.asarray(rc["direction"], dtype=np.float64)
                            is_dup = False
                            for ex in candidates:
                                ex_c = np.asarray(ex["center_m"], dtype=np.float64)
                                ex_d = np.asarray(ex["direction"], dtype=np.float64)
                                if abs(float(rc_d @ ex_d)) >= 0.94:
                                    diff_re = rc_c - ex_c
                                    perp_re = float(np.linalg.norm(diff_re - float(diff_re @ ex_d) * ex_d))
                                    if perp_re <= 2.4:
                                        is_dup = True
                                        break
                            if not is_dup:
                                candidates.append(rc)
    else:
        engine._open_air_locked_updates = 0
        relock_spec = engine.tracker.relock_corridor_spec(frame_index, time_s)
        rad_relock = 0.0
        far_max_r_rl = float(getattr(engine.cfg.window, "relock_far_max_range_m", 95.0))

        def _try_relock_corridor(
            c_xyz: np.ndarray,
            c_f_refs: np.ndarray,
            c_pt_times: np.ndarray,
            c_win_actual: int,
            c_i_raw: np.ndarray | None = None,
            c_i_norm: np.ndarray | None = None,
        ) -> list[dict]:
            if (
                relock_spec is None
                or not getattr(engine.cfg.tracking, "relock_corridor_search_enabled", False)
                or float(relock_spec["pred_range_m"]) > far_max_r_rl
                or len(c_xyz) < engine.cfg.refine.min_inlier_points
            ):
                return []
            gate_lat_r = min(max(float(relock_spec["gate_m"]), 2.0), 5.0)
            half_len_r = max(5.0, float(relock_spec["prev_span_m"]) * 0.5 + 3.0)
            r_idx = _extract_orientation_free_corridor(
                c_xyz,
                relock_spec["center_m"],
                relock_spec["direction"],
                up,
                gate_lat_r,
                1.2,
                half_len_r,
            )
            if r_idx.size < engine.cfg.refine.min_inlier_points:
                return []
            r_cand = _refine_and_validate_candidate(
                c_xyz,
                r_idx,
                engine.cfg,
                init_direction=relock_spec["direction"],
                init_point=relock_spec["center_m"],
                up_vector=up,
                is_acquisition=False,
                window_frames_actual=c_win_actual,
                proposal_kind="relock_corridor",
                fg_frame_ids=c_f_refs,
                fg_point_times=c_pt_times,
                fg_intensity_raw=c_i_raw,
                fg_intensity_norm=c_i_norm,
                background=engine.background,
                raw_fg_xyz=c_xyz,
                ground_model=engine.ground_model,
            )
            if r_cand is not None:
                ok_rl, _ = engine.tracker._matches_relock(r_cand, relock_spec)
                if ok_rl:
                    return [r_cand]
            return []

        if relock_spec is not None:
            search_mode = "controlled_relock"
            rad_relock = relock_spec["gate_m"] + engine.cfg.tracking.relock_max_jump_m + max(6.0, relock_spec["prev_span_m"])
            rl_cands = _try_relock_corridor(win_xyz, win_frame_refs, win_point_times, win_actual, win_i_raw, win_i_norm)
            if rl_cands:
                candidates = rl_cands
                search_mode = "controlled_relock_corridor"
            if not candidates:
                c_rl = relock_spec["center_m"]
                if len(win_xyz) > 350:
                    rl_crop = np.flatnonzero(
                        (np.abs(win_xyz[:, 0] - c_rl[0]) <= rad_relock + 3.0)
                        & (np.abs(win_xyz[:, 1] - c_rl[1]) <= rad_relock + 3.0)
                        & (np.abs(win_xyz[:, 2] - c_rl[2]) <= rad_relock + 3.0)
                    )
                else:
                    rl_crop = None
                if rl_crop is not None:
                    if rl_crop.size >= engine.cfg.refine.min_inlier_points:
                        sub_rl = win_xyz[rl_crop]
                        near_mask = np.linalg.norm(sub_rl - c_rl[None, :], axis=1) <= rad_relock
                        candidates, prop_meta = detect_playground_foreground_candidates(
                            sub_rl, engine.cfg, ground_model=engine.ground_model,
                            is_acquisition=False, window_frames_actual=win_actual,
                            search_subset_mask=near_mask,
                            fg_frame_ids=win_frame_refs[rl_crop],
                            fg_point_times=win_point_times[rl_crop],
                            fg_intensity_raw=win_i_raw[rl_crop] if win_i_raw is not None else None,
                            fg_intensity_norm=win_i_norm[rl_crop] if win_i_norm is not None else None,
                            background=engine.background,
                            raw_fg_xyz=sub_rl,
                        )
                        for c_it in candidates:
                            c_it["body_support_fg_indices"] = rl_crop[c_it["body_support_fg_indices"]]
                            c_it["outside_box_fg_indices"] = rl_crop[c_it["outside_box_fg_indices"]]
                else:
                    near_mask = np.linalg.norm(win_xyz - c_rl[None, :], axis=1) <= rad_relock if len(win_xyz) else None
                    candidates, prop_meta = detect_playground_foreground_candidates(
                        win_xyz, engine.cfg, ground_model=engine.ground_model,
                        is_acquisition=False, window_frames_actual=win_actual,
                        search_subset_mask=near_mask,
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        fg_intensity_raw=win_i_raw,
                        fg_intensity_norm=win_i_norm,
                        background=engine.background,
                        raw_fg_xyz=win_xyz,
                    )
        else:
            search_mode = "prior_free_full_fov"
            candidates, prop_meta = detect_playground_foreground_candidates(
                win_xyz, engine.cfg, ground_model=engine.ground_model,
                is_acquisition=True, window_frames_actual=win_actual,
                fg_frame_ids=win_frame_refs,
                fg_point_times=win_point_times,
                fg_intensity_raw=win_i_raw,
                fg_intensity_norm=win_i_norm,
                background=engine.background,
                raw_fg_xyz=win_xyz,
            )
        # Dual-scale causal unlocked fallback: when the primary init window (e.g. 10f
        # for far sparse static acquisition) yields zero candidates (e.g. fast wire
        # smeared prior to velocity lock), retry trailing short window (e.g. 5f).
        short_init_n = int(engine.cfg.window.init_short_fallback_frames)
        if (
            not candidates
            and engine.fixed_window_frames is None
            and short_init_n > 0
            and win_actual > short_init_n
        ):
            short_min = frame_index - short_init_n + 1
            short_slices = [s for s in win_slices if s.frame_index >= short_min]
            if short_slices and len(short_slices) < win_actual:
                (
                    s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                    _, s_start_f, s_end_f, s_span_s, s_dropped,
                ) = _assemble_slices(short_slices)
                s_i_raw, s_i_norm = _assemble_slice_intensities(short_slices)
                min_req_pts = (
                    engine.cfg.refine.min_inlier_points
                    if relock_spec is not None
                    else engine.cfg.refine.acquire_min_points
                )
                if len(s_xyz) < min_req_pts or len(s_xyz) == len(win_xyz):
                    s_cands, s_meta = [], {}
                else:
                    s_pt_times = s_t_lat - s_dts
                    if relock_spec is not None:
                        s_cands = _try_relock_corridor(s_xyz, s_f_refs, s_pt_times, len(short_slices), s_i_raw, s_i_norm)
                        s_meta = {}
                        if s_cands:
                            search_mode = "controlled_relock_corridor"
                        else:
                            near_s = np.linalg.norm(s_xyz - relock_spec["center_m"][None, :], axis=1) <= rad_relock if len(s_xyz) else None
                            s_cands, s_meta = detect_playground_foreground_candidates(
                                s_xyz, engine.cfg, ground_model=engine.ground_model,
                                is_acquisition=False, window_frames_actual=len(short_slices),
                                search_subset_mask=near_s,
                                fg_frame_ids=s_f_refs,
                                fg_point_times=s_pt_times,
                                fg_intensity_raw=s_i_raw,
                                fg_intensity_norm=s_i_norm,
                                background=engine.background,
                                raw_fg_xyz=s_xyz,
                            )
                    else:
                        # Dense Mode B crowd (>1500 pts on trailing 5f after 10f already
                        # exhausted full Hough+PCA with 0 candidates): run fast PCA-only
                        # on trailing 5f to keep unlocked CPU P95 strictly <20 ms without
                        # missing fast moving wires (PCA cleanly detects high-linearity wires).
                        skip_h_fb = (len(s_xyz) > 850 and len(win_xyz) > 1500)
                        s_cands, s_meta = detect_playground_foreground_candidates(
                            s_xyz, engine.cfg, ground_model=engine.ground_model,
                            is_acquisition=True, window_frames_actual=len(short_slices),
                            fg_frame_ids=s_f_refs,
                            fg_point_times=s_pt_times,
                            fg_intensity_raw=s_i_raw,
                            fg_intensity_norm=s_i_norm,
                            background=engine.background,
                            raw_fg_xyz=s_xyz,
                            disable_hough=skip_h_fb,
                        )
                if s_cands:
                    candidates = s_cands
                    prop_meta = s_meta
                    search_mode = f"{search_mode}_short_fallback"
                    window_policy_reason = "UNLOCKED_SHORT_FALLBACK"
                    used_frame_refs = s_f_refs
                    used_pt_refs = s_p_refs
                    used_fg_count = len(s_xyz)
                    w_start_f = s_start_f
                    w_end_f = s_end_f
                    win_actual = len(short_slices)
                    w_span_s = s_span_s
                    online_dropped = s_dropped
                    win_point_times = s_pt_times
                    raw_mid_time_s = s_mid_t
        # Prevent a transient lost track from blinding the rest of the FOV for 10 s:
        # short-lived tracks (<= 5 hits) escape after 1.5 s; established tracks wait 3.5 s
        # before scanning full FOV under strict acquisition gates.
        lost_trk_ref = engine.tracker.lost
        escape_age = 15 if (lost_trk_ref is not None and lost_trk_ref.direct_hits <= 5) else 35
        if not candidates and relock_spec is not None and relock_spec["age_frames"] >= escape_age:
            ff_cands, ff_meta = detect_playground_foreground_candidates(
                win_xyz, engine.cfg, ground_model=engine.ground_model,
                is_acquisition=True, window_frames_actual=win_actual,
                fg_frame_ids=win_frame_refs,
                fg_point_times=win_point_times,
                background=engine.background,
                raw_fg_xyz=win_xyz,
            )
            if ff_cands:
                candidates = ff_cands
                prop_meta = ff_meta
                search_mode = "controlled_relock_full_fov_escape"
        _stamp_measurement_time(candidates, win_point_times, False)


    ctx.candidates = candidates
    ctx.czm_filtered_count = czm_filtered_count
    ctx.czm_status = czm_status
    ctx.deskew_velocity_refined = deskew_velocity_refined
    ctx.deskew_velocity_used = deskew_velocity_used
    ctx.dt_anomalies = dt_anomalies
    ctx.fallback_reason = fallback_reason
    ctx.online_dropped = online_dropped
    ctx.prop_meta = prop_meta
    ctx.rms_compare = rms_compare
    ctx.search_mode = search_mode
    ctx.up = up
    ctx.use_deskew = use_deskew
    ctx.used_fg_count = used_fg_count
    ctx.used_frame_refs = used_frame_refs
    ctx.used_pt_refs = used_pt_refs
    ctx.w_end_f = w_end_f
    ctx.w_span_s = w_span_s
    ctx.w_start_f = w_start_f
    ctx.win_actual = win_actual
    ctx.win_i_norm = win_i_norm
    ctx.win_point_times = win_point_times
    ctx.win_xyz = win_xyz
    ctx.window_policy_reason = window_policy_reason
    ctx._resolve_window_ego_status = _resolve_window_ego_status
    ctx._assemble_slices = _assemble_slices
    ctx._assemble_slice_intensities = _assemble_slice_intensities
