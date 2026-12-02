"""Strong-semantics scoring, human/moving-object tracking, and final output row assembly.

Extracted verbatim from ``PlaygroundWireEngine.ingest_frame`` (Stage S3 modular refactor)
with zero behavioral drift.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..radiometry import RadiometryConfig
from ..semantics import (
    ActiveWireContext,
    DEFAULT_MODELS_DIR,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    PureNumpyGBDT,
    UNKNOWN_LABEL,
    extract_batch_cluster_features_30d,
    run_scene_moving_objects_step,
)
from .avoidance import summarize_multi_wire_avoidance
from .background import CompositeSceneBackground, CorridorAnchor
from .candidate_refinement import _extract_fast_upright_blobs
from .deskew import deskew_window_points
from .ground import GROUND_CZM_UNKNOWN
from .tracking import (
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
)


def _make_radiometry_cfg(rad_cfg) -> RadiometryConfig:
    return RadiometryConfig(
        enabled=bool(rad_cfg.enabled),
        r_ref_m=float(rad_cfg.r_ref_m),
        gamma_default=float(rad_cfg.gamma_default),
        gamma_min=float(rad_cfg.gamma_min),
        gamma_max=float(rad_cfg.gamma_max),
        cos_min=float(rad_cfg.cos_min),
        ground_band_m=float(rad_cfg.ground_band_m),
        fit_min_range_m=float(rad_cfg.fit_min_range_m),
        fit_max_range_m=float(rad_cfg.fit_max_range_m),
        fit_range_bin_m=float(rad_cfg.fit_range_bin_m),
        fit_min_points=int(rad_cfg.fit_min_points),
        fit_min_bins=int(rad_cfg.fit_min_bins),
        fit_min_range_span_m=float(rad_cfg.fit_min_range_span_m),
        min_raw_intensity=float(rad_cfg.min_raw_intensity),
    )


_FG_GBDT_CACHE: dict[str, PureNumpyGBDT | None] = {}


def _load_cached_fg_gbdt(model_file: str) -> PureNumpyGBDT | None:
    p = Path(model_file)
    if not p.is_absolute():
        p = DEFAULT_MODELS_DIR / p
    key = str(p.resolve())
    if key in _FG_GBDT_CACHE:
        return _FG_GBDT_CACHE[key]
    if not p.is_file():
        return None
    try:
        model = PureNumpyGBDT.load(p)
    except Exception:
        return None
    _FG_GBDT_CACHE[key] = model
    return model



def run_semantics_and_finalize_row(engine: Any, ctx: Any) -> dict:
    """Run M2 strong-semantics gating, tracker step, 3D moving objects, avoidance & row build."""
    frame_index = ctx.frame_index
    time_s = ctx.time_s
    t0 = ctx.t0
    xyz = ctx.xyz
    raw_intensity_all = ctx.raw_intensity_all
    raw_offsets = ctx.raw_offsets
    ab_cfg = ctx.ab_cfg
    active_track = ctx.active_track
    candidates = ctx.candidates
    czm_filtered_count = ctx.czm_filtered_count
    czm_status = ctx.czm_status
    deskew_velocity_refined = ctx.deskew_velocity_refined
    deskew_velocity_used = ctx.deskew_velocity_used
    dt_anomalies = ctx.dt_anomalies
    elig = ctx.elig
    fallback_reason = ctx.fallback_reason
    health_report = ctx.health_report
    intra_deskew_applied = ctx.intra_deskew_applied
    intra_deskew_status = ctx.intra_deskew_status
    just_expired = ctx.just_expired
    online_dropped = ctx.online_dropped
    own_omega_sensor = ctx.own_omega_sensor
    own_vel_sensor = ctx.own_vel_sensor
    prop_meta = ctx.prop_meta
    rms_compare = ctx.rms_compare
    search_mode = ctx.search_mode
    up = ctx.up
    use_deskew = ctx.use_deskew
    used_fg_count = ctx.used_fg_count
    used_frame_refs = ctx.used_frame_refs
    used_pt_refs = ctx.used_pt_refs
    w_end_f = ctx.w_end_f
    w_span_s = ctx.w_span_s
    w_start_f = ctx.w_start_f
    win_actual = ctx.win_actual
    win_i_norm = ctx.win_i_norm
    win_point_times = ctx.win_point_times
    win_req = ctx.win_req
    win_slices = ctx.win_slices
    win_xyz = ctx.win_xyz
    window_policy_reason = ctx.window_policy_reason
    _resolve_window_ego_status = ctx._resolve_window_ego_status
    _assemble_slices = ctx._assemble_slices
    _assemble_slice_intensities = ctx._assemble_slice_intensities

    # M2 Stage A strong-semantics scoring + causal runner tracking + static suppress mask.
    # STRICT INVARIANT: completely bypassed when semantics.enabled=False (bit-exact M1).
    sem_infer_ms: float | None = None
    runner_hijack_guard_active = False
    tracked_runner_count = 0
    sem_active = bool(engine.cfg.semantics.enabled and engine._fg_gbdt is not None)
    if sem_active:
        t_sem0 = time.perf_counter()
        sem_cfg = engine.cfg.semantics
        # Match active window arrays corresponding to `candidates`
        sem_xyz = win_xyz
        sem_fids = used_frame_refs
        sem_times = win_point_times
        sem_inorm = win_i_norm
        if len(sem_fids) != len(sem_xyz):
            # Re-assemble exact slices used by short/expanded fallback
            used_slices = [s for s in engine._buffer if w_start_f <= s.frame_index <= w_end_f]
            if used_slices:
                sem_xyz = np.vstack([s.xyz for s in used_slices if len(s.xyz) > 0]) if any(len(s.xyz) > 0 for s in used_slices) else np.empty((0, 3))
                _, sem_inorm = _assemble_slice_intensities(used_slices)
                if len(sem_times) != len(sem_xyz):
                    sem_times = np.full(len(sem_xyz), float(time_s), dtype=np.float64)
        n_sem_pts = len(sem_xyz)
        # When deskew was applied to active wire candidates, evaluate geometric 30-D
        # features on the deskewed (motion-sharpened) body coordinates rather than
        # smeared raw points so moving wires retain true high linearity & p(thin_wire).
        sem_cand_xyz = sem_xyz
        if use_deskew and deskew_velocity_used is not None and n_sem_pts > 0 and len(sem_times) == n_sem_pts:
            dt_sem = np.maximum(0.0, float(sem_times.max()) - sem_times)
            om_sem = float(elig.omega_radps) if engine.cfg.deskew.rigid_rotation_deskew_enabled else 0.0
            piv_sem = (
                elig.pivot_center_m
                if elig.pivot_center_m is not None
                else (active_track.filtered_center_m if active_track is not None else None)
            )
            sem_cand_xyz = deskew_window_points(
                sem_xyz, dt_sem, deskew_velocity_used,
                omega_radps=om_sem, pivot_center_m=piv_sem, up_vector=up,
            )

        cand_items: list[dict] = []
        cand_valid_slots: list[int] = []
        cand_excl_mask = np.zeros(n_sem_pts, dtype=bool)
        holder_excl_centers: list[np.ndarray] = []
        for idx_c, c in enumerate(candidates):
            b_idx = c.get("body_support_fg_indices")
            if b_idx is None or len(b_idx) == 0 or int(np.max(b_idx)) >= n_sem_pts:
                continue
            cand_excl_mask[b_idx] = True
            for hc in (c.get("holder_candidates") or ()):
                cm = hc.get("centroid_m")
                if cm is not None and len(cm) == 3:
                    holder_excl_centers.append(np.asarray(cm, dtype=np.float64))
            cand_items.append({
                "xyz": sem_cand_xyz[b_idx],
                "intensity_norm": sem_inorm[b_idx] if (sem_inorm is not None and len(sem_inorm) == n_sem_pts) else None,
                "point_times_s": sem_times[b_idx] if len(sem_times) == n_sem_pts else None,
                "frame_ids": sem_fids[b_idx] if len(sem_fids) == n_sem_pts else None,
                "window_frames": win_actual,
                "bg_adjacent_ratio": float(c.get("bg_adjacent_ratio", 0.0)),
                "vertical_shell_ratio": float(c.get("vertical_shell_ratio", 0.0)),
                "nearby_upright_count": len(c.get("holder_candidates") or ()),
                "est_speed_mps": active_track.speed_mps if active_track is not None else None,
            })
            cand_valid_slots.append(idx_c)

        runner_blobs: list[dict] = []
        # Only search for crossing runners within a local 8 m envelope around an active wire
        # (keeps online semantic overhead < 1.2 ms while preserving full anti-hijack safety).
        if (
            sem_cfg.runner_tracking_enabled
            and engine._runner_tracker is not None
            and active_track is not None
            and n_sem_pts >= 8
        ):
            c_act = active_track.filtered_center_m
            r_box = max(8.0, 0.5 * active_track.span_m + 4.5)
            near_act = (
                (np.abs(sem_xyz[:, 0] - c_act[0]) <= r_box)
                & (np.abs(sem_xyz[:, 1] - c_act[1]) <= r_box)
                & (np.abs(sem_xyz[:, 2] - c_act[2]) <= 4.0)
                & (~cand_excl_mask)
            )
            # Exclude wire's own endpoint holders (radius 1.6 m) so holders never trigger runner hijack
            if active_track.measured_segment_m is not None:
                holder_excl_centers.append(np.asarray(active_track.measured_segment_m[0], dtype=np.float64))
                holder_excl_centers.append(np.asarray(active_track.measured_segment_m[1], dtype=np.float64))
            near_idx = np.flatnonzero(near_act)
            if near_idx.size >= 8 and holder_excl_centers:
                sub_n = sem_xyz[near_idx]
                keep_h = np.ones(len(near_idx), dtype=bool)
                for hc_pt in holder_excl_centers:
                    d2_h = np.sum((sub_n - hc_pt[None, :]) ** 2, axis=1)
                    keep_h &= (d2_h > 1.65 * 1.65)
                near_idx = near_idx[keep_h]
            if near_idx.size >= 8:
                sub_r_xyz = sem_xyz[near_idx]
                sub_r_bg = engine.background.background_adjacent_mask(sub_r_xyz) if engine.background.ready else None
                runner_blobs = _extract_fast_upright_blobs(
                    sub_r_xyz,
                    sem_inorm[near_idx] if (sem_inorm is not None and len(sem_inorm) == n_sem_pts) else None,
                    sem_fids[near_idx] if len(sem_fids) == n_sem_pts else np.full(len(near_idx), int(frame_index), dtype=np.int64),
                    sem_times[near_idx] if len(sem_times) == n_sem_pts else np.full(len(near_idx), float(time_s), dtype=np.float64),
                    sub_r_bg,
                    engine.ground_model,
                    up,
                    None,
                    max_blobs=4,
                )

        all_sem_items = cand_items + runner_blobs
        if all_sem_items:
            X_sem = extract_batch_cluster_features_30d(
                all_sem_items,
                context_xyz=sem_cand_xyz if n_sem_pts > 0 else None,
                ground_model=engine.ground_model,
                up_vector=up,
                window_frames=win_actual,
                scales_m=sem_cfg.feature_scales_m,
            )
            probs_all = engine._fg_gbdt.predict_proba(X_sem)
            log_k = math.log(max(len(FG_CLASS_NAMES), 2))
            id_wire = FG_CLASS_TO_ID["thin_wire"]
            id_run = FG_CLASS_TO_ID["pedestrian_runner"]
            id_goal = FG_CLASS_TO_ID["goal_pole_frame"]
            id_fence = FG_CLASS_TO_ID["fence_wall_edge"]
            id_fol = FG_CLASS_TO_ID["foliage_branch"]

            # 1. Update independent CausalRunnerTracker & check anti-hijack guard
            if sem_cfg.runner_tracking_enabled and engine._runner_tracker is not None and active_track is not None:
                runner_dets: list[tuple[np.ndarray, float]] = []
                for bi, blob in enumerate(runner_blobs):
                    p_r = float(probs_all[len(cand_items) + bi, id_run])
                    if p_r >= sem_cfg.runner_min_prob:
                        runner_dets.append((blob["centroid_m"], p_r))
                engine._runner_tracker.update(runner_dets, int(frame_index), float(time_s))
                tracked_runner_count = len(engine._runner_tracker.tracks)
                if active_track.measured_segment_m is not None:
                    d_run, _ = engine._runner_tracker.min_distance_to_segment(
                        active_track.measured_segment_m[0],
                        active_track.measured_segment_m[1],
                        float(time_s),
                        min_hits=1,
                    )
                    if d_run <= sem_cfg.runner_hijack_dist_m:
                        runner_hijack_guard_active = True

            # 2. Score & conservatively gate wire candidates + update StaticSemanticSuppressMask
            if engine._static_sem_mask is not None:
                engine._static_sem_mask.prune(int(frame_index))
            filtered_candidates: list[dict] = []
            sem_by_slot: dict[int, tuple[np.ndarray, dict]] = {}
            for ci, orig_slot in enumerate(cand_valid_slots):
                p = probs_all[ci]
                best_id = int(np.argmax(p))
                conf = float(p[best_id])
                ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12)))) / log_k
                is_unk = (conf < sem_cfg.unknown_conf_threshold) or (ent > sem_cfg.unknown_max_entropy)
                p_wire = float(p[id_wire])
                p_run = float(p[id_run])
                p_stat = float(p[id_goal] + p[id_fence] + p[id_fol])
                c = candidates[orig_slot]
                b_pts = cand_items[ci]["xyz"]

                # Acquisition-stage semantic gating suppresses static structural & runner FPs
                # without hurting recall on genuine thin wires.
                if active_track is None:
                    if p_stat >= sem_cfg.non_wire_hard_reject_prob and p_wire < sem_cfg.wire_min_prob_soft_gate:
                        if sem_cfg.static_suppress_enabled and engine._static_sem_mask is not None and p_stat >= sem_cfg.static_suppress_min_prob:
                            engine._static_sem_mask.mark_static(b_pts, int(frame_index))
                        continue
                    if p_run >= sem_cfg.runner_min_prob and p_run > p_wire * 2.0:
                        continue
                    if (
                        sem_cfg.static_suppress_enabled
                        and engine._static_sem_mask is not None
                        and p_wire < 0.45
                        and engine._static_sem_mask.suppressed_ratio(b_pts, int(frame_index)) >= 0.70
                    ):
                        continue

                p_dict = {name: round(float(p[k_i]), 4) for k_i, name in enumerate(FG_CLASS_NAMES)}
                c["semantic_label"] = UNKNOWN_LABEL if is_unk else FG_CLASS_NAMES[best_id]
                c["semantic_confidence"] = round(conf, 4)
                c["semantic_is_unknown"] = bool(is_unk)
                c["semantic_probs"] = p_dict
                c["semantic_p_wire"] = round(p_wire, 4)
                c["_semantic_probs_vec"] = p.copy()
                c["_semantic_score_weight"] = float(sem_cfg.candidate_score_weight)
                c["_runner_hijack_guard_active"] = bool(runner_hijack_guard_active)
                c["_runner_hijack_wire_prob_floor"] = float(sem_cfg.runner_hijack_wire_prob_floor)
                filtered_candidates.append(c)
                sem_by_slot[len(filtered_candidates) - 1] = (p.copy(), p_dict)

            # Keep any candidate that couldn't be feature-extracted (defensive)
            valid_set = set(cand_valid_slots)
            for idx_c, c in enumerate(candidates):
                if idx_c not in valid_set:
                    filtered_candidates.append(c)
            if active_track is None and len(filtered_candidates) > 1:
                filtered_candidates.sort(
                    key=lambda item: (float(item.get("semantic_p_wire", 0.5)), int(item.get("occupied_bins", 0))),
                    reverse=True,
                )
            candidates = filtered_candidates
        sem_infer_ms = (time.perf_counter() - t_sem0) * 1000.0

    # Strip numpy index arrays before handing candidate dicts to tracker,
    # while keeping a lookup map to export source refs if requested.
    best_refs_lookup = {}
    best_sem_lookup: dict[int, dict] = {}
    clean_candidates = []
    for idx_c, c in enumerate(candidates):
        body_fg = c["body_support_fg_indices"]
        out_fg = c["outside_box_fg_indices"]
        clean = {
            k: v for k, v in c.items()
            if k not in ("body_support_fg_indices", "outside_box_fg_indices", "_semantic_probs_vec")
        }
        clean["_cand_slot"] = idx_c
        clean_candidates.append(clean)
        best_refs_lookup[idx_c] = (body_fg, out_fg)
        if "_semantic_probs_vec" in c:
            best_sem_lookup[idx_c] = {
                "probs_vec": c["_semantic_probs_vec"],
                "label": c.get("semantic_label"),
                "confidence": c.get("semantic_confidence"),
                "is_unknown": c.get("semantic_is_unknown"),
                "probs": c.get("semantic_probs"),
            }

    row = engine.tracker.step(
        frame_index=int(frame_index),
        time_s=float(time_s),
        candidates=clean_candidates,
        up_vector=up,
        forecast_step_frames=engine.cfg.window.update_step_frames,
        just_expired_hint=just_expired,
    )

    if row["status"] == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
        seg = row["measured_segment_m"]
        new_anchor = CorridorAnchor.from_endpoints(
            seg[0], seg[1],
            radius_m=engine.cfg.background.corridor_protect_radius_m,
            end_pad_m=engine.cfg.background.corridor_protect_end_pad_m,
        )
        # Deduplicate nearly identical consecutive anchors (stationary wire) so
        # corridor_protect_3d does not re-check 15 overlapping copies every frame.
        if engine._recent_anchors:
            prev_a = engine._recent_anchors[-1]
            d_fwd = max(
                sum((prev_a.p0[k] - new_anchor.p0[k]) ** 2 for k in range(3)),
                sum((prev_a.p1[k] - new_anchor.p1[k]) ** 2 for k in range(3)),
            )
            d_rev = max(
                sum((prev_a.p0[k] - new_anchor.p1[k]) ** 2 for k in range(3)),
                sum((prev_a.p1[k] - new_anchor.p0[k]) ** 2 for k in range(3)),
            )
            if min(d_fwd, d_rev) <= 0.25 * 0.25:
                engine._recent_anchors.pop()
        engine._recent_anchors.append(new_anchor)
        if candidates and (engine.include_refs or sem_active):
            # Match the winning candidate closest to raw observed segment center (fallback stabilized center)
            raw_seg = row.get("raw_observed_segment_m")
            if raw_seg is not None:
                rc = 0.5 * (
                    np.asarray(raw_seg[0], dtype=np.float64)
                    + np.asarray(raw_seg[1], dtype=np.float64)
                )
            else:
                rc = np.asarray(row["center_m"], dtype=np.float64)
            win_slot = min(
                range(len(clean_candidates)),
                key=lambda k: float(np.linalg.norm(np.asarray(clean_candidates[k]["center_m"]) - rc)),
            )
            if engine.include_refs:
                body_fg, out_fg = best_refs_lookup[win_slot]
                row["body_support_refs"] = [
                    [int(used_frame_refs[i]), int(used_pt_refs[i])] for i in body_fg.tolist()
                ]
                row["outside_box_refs"] = [
                    [int(used_frame_refs[i]), int(used_pt_refs[i])] for i in out_fg.tolist()
                ]
            if sem_active and win_slot in best_sem_lookup and engine._sem_smoother is not None:
                s_info = best_sem_lookup[win_slot]
                sm_res = engine._sem_smoother.update(
                    str(row["track_id"]),
                    s_info["probs_vec"],
                    int(frame_index),
                )
                row["semantic_label"] = s_info["label"]
                row["semantic_confidence"] = s_info["confidence"]
                row["semantic_is_unknown"] = s_info["is_unknown"]
                row["semantic_probs"] = s_info["probs"]
                row["semantic_smoothed_label"] = sm_res["label"]
                row["semantic_smoothed_confidence"] = sm_res["confidence"]
                row["semantic_smoothed_is_unknown"] = sm_res["is_unknown"]
                row["semantic_smoothed_probs"] = sm_res["probs"]

    engine.last_semantic_infer_ms = round(float(sem_infer_ms), 4) if sem_active else None
    engine.last_scene_objects_ms = None
    if sem_active:
        row["semantics_enabled"] = True
        row["runner_hijack_guard_active"] = bool(runner_hijack_guard_active)
        row["tracked_runner_count"] = int(tracked_runner_count)

        # Full-FOV moving objects branch runs STRICTLY read-only AFTER engine.tracker.step(...)
        # so thin-wire tracking is 100% bit-exact zero-degradation by construction.
        if engine.cfg.semantics.scene_objects_enabled and engine._moving_obj_tracker is not None:
            scene_win_req = int(engine.cfg.semantics.scene_objects_window_frames)
            scene_far_win_req = int(getattr(engine.cfg.semantics, "scene_objects_far_window_frames", scene_win_req))
            scene_far_r = float(getattr(engine.cfg.semantics, "scene_objects_far_range_m", 65.0))
            use_far_bg = bool(engine._scene_far_bg is not None and engine._scene_far_bg.ready and (not engine._open_air_mode))
            far_bg_r = float(engine._scene_far_bg.min_range_m) if use_far_bg else float("inf")

            scene_min_f = int(frame_index) - scene_win_req + 1
            scene_slices = [item for item in engine._buffer if scene_min_f <= item.frame_index <= frame_index]
            (
                sc_xyz, sc_f_refs, _, sc_dts, sc_t_lat, _, _, _, _, _, _,
            ) = _assemble_slices(scene_slices)
            _, sc_i_norm = _assemble_slice_intensities(scene_slices)
            sc_pt_times = sc_t_lat - sc_dts
            sc_win_actual = len(scene_slices)

            # Multi-range causal assembly:
            #   * < far_r (65 m): crisp 5-frame window from wire foreground buffer
            #   * [far_r, far_bg_r) (65-85 m): extended 10-frame causal window from wire buffer
            #   * [far_bg_r, max_r] (85-150 m): 10-frame causal window from non-ground-aware FarRangeSceneBackground
            if len(sc_xyz) > 0 and use_far_bg:
                r2_sc = np.einsum("ij,ij->i", sc_xyz, sc_xyz)
                keep_near_band = r2_sc < (far_bg_r * far_bg_r)
                if not np.all(keep_near_band):
                    sc_xyz = sc_xyz[keep_near_band]
                    sc_f_refs = sc_f_refs[keep_near_band]
                    sc_pt_times = sc_pt_times[keep_near_band]
                    if sc_i_norm is not None:
                        sc_i_norm = sc_i_norm[keep_near_band]

            extra_xyz_parts: list[np.ndarray] = []
            extra_f_parts: list[np.ndarray] = []
            extra_t_parts: list[np.ndarray] = []
            extra_i_parts: list[np.ndarray | None] = []
            if scene_far_win_req > scene_win_req:
                mid_far_min_f = int(frame_index) - scene_far_win_req + 1
                older_slices = [
                    item for item in engine._buffer
                    if mid_far_min_f <= item.frame_index < scene_min_f
                ]
                if older_slices:
                    o_xyz, o_f, _, o_dts, o_tlat, _, _, _, _, _, _ = _assemble_slices(older_slices)
                    if len(o_xyz) > 0:
                        r2_o = np.einsum("ij,ij->i", o_xyz, o_xyz)
                        m_midfar = (r2_o >= scene_far_r * scene_far_r) & (r2_o < far_bg_r * far_bg_r)
                        if np.any(m_midfar):
                            _, o_in = _assemble_slice_intensities(older_slices)
                            extra_xyz_parts.append(o_xyz[m_midfar])
                            extra_f_parts.append(o_f[m_midfar])
                            extra_t_parts.append((o_tlat - o_dts)[m_midfar])
                            extra_i_parts.append(o_in[m_midfar] if o_in is not None else None)
            if use_far_bg and engine._scene_far_buffer:
                far_min_f = int(frame_index) - max(scene_win_req, scene_far_win_req) + 1
                far_slices = [
                    item for item in engine._scene_far_buffer
                    if far_min_f <= item.frame_index <= frame_index
                ]
                if far_slices:
                    f_xyz, f_f, _, f_dts, f_tlat, _, _, _, _, _, _ = _assemble_slices(far_slices)
                    if len(f_xyz) > 0:
                        _, f_in = _assemble_slice_intensities(far_slices)
                        extra_xyz_parts.append(f_xyz)
                        extra_f_parts.append(f_f)
                        extra_t_parts.append(f_tlat - f_dts)
                        extra_i_parts.append(f_in)
                    sc_win_actual = max(sc_win_actual, len(far_slices))

            if extra_xyz_parts:
                sc_xyz = np.vstack([sc_xyz, *extra_xyz_parts]) if len(sc_xyz) > 0 else np.vstack(extra_xyz_parts)
                sc_f_refs = np.concatenate([sc_f_refs, *extra_f_parts]) if len(sc_f_refs) > 0 else np.concatenate(extra_f_parts)
                sc_pt_times = np.concatenate([sc_pt_times, *extra_t_parts]) if len(sc_pt_times) > 0 else np.concatenate(extra_t_parts)
                has_any_i = (sc_i_norm is not None) or any(p is not None for p in extra_i_parts)
                if has_any_i:
                    i_chunks: list[np.ndarray] = []
                    if len(sc_xyz) > sum(len(x) for x in extra_xyz_parts):
                        n_base = len(sc_xyz) - sum(len(x) for x in extra_xyz_parts)
                        i_chunks.append(
                            sc_i_norm if (sc_i_norm is not None and len(sc_i_norm) == n_base)
                            else np.ones(n_base, dtype=np.float32)
                        )
                    for x_p, i_p in zip(extra_xyz_parts, extra_i_parts):
                        i_chunks.append(i_p if (i_p is not None and len(i_p) == len(x_p)) else np.ones(len(x_p), dtype=np.float32))
                    sc_i_norm = np.concatenate(i_chunks).astype(np.float32, copy=False)

            # Read-only paused-human persistence check: when an already-verified open-space
            # moving human pauses >2 s, OnlineStaticMap (for thin-wire safety, untouched) may
            # mask their stationary torso from fg_xyz. Re-inject ONLY verified raw LiDAR returns
            # inside those confirmed paused human cylinders so real standing pauses stay measured
            # (zero ghosting if the person leaves, zero effect on static background or thin wires).
            if len(xyz) > 0 and engine._moving_obj_tracker.tracks:
                mov_thr = float(engine._moving_obj_tracker.cfg.moving_speed_mps)
                pause_centers = [
                    trk.center_m
                    for trk in engine._moving_obj_tracker.tracks
                    if getattr(trk, "open_space_human_verified", False)
                    and trk.misses <= 2
                    and float(np.linalg.norm(trk.velocity_mps)) < mov_thr
                    and 0.0 <= (float(time_s) - float(getattr(trk, "last_moving_time_s", -1e9))) <= float(engine._moving_obj_tracker.cfg.pause_hold_s)
                ]
                if pause_centers:
                    re_mask = np.zeros(len(xyz), dtype=bool)
                    for pc in pause_centers:
                        # Only re-inject if fg_xyz already dropped points at this paused human
                        if len(sc_xyz) > 0:
                            ex_n = int(np.count_nonzero(
                                ((sc_xyz[:, 0] - float(pc[0])) ** 2 + (sc_xyz[:, 1] - float(pc[1])) ** 2) <= 0.65 * 0.65
                            ))
                            if ex_n >= 10:
                                continue
                        dx_p = xyz[:, 0] - float(pc[0])
                        dy_p = xyz[:, 1] - float(pc[1])
                        dz_p = xyz[:, 2] - float(pc[2])
                        re_mask |= ((dx_p * dx_p + dy_p * dy_p) <= 0.65 * 0.65) & (np.abs(dz_p) <= 1.35)
                    if np.any(re_mask):
                        re_idx = np.flatnonzero(re_mask)
                        if engine.ground_model.is_usable:
                            rh = engine.ground_model.signed_heights(xyz[re_idx])
                            if rh is not None:
                                re_idx = re_idx[rh >= float(engine._moving_obj_tracker.cfg.min_ground_height_m)]
                        if re_idx.size >= 4:
                            add_xyz = xyz[re_idx]
                            add_fids = np.full(len(add_xyz), int(frame_index), dtype=np.int64)
                            add_times = float(time_s) + raw_offsets[re_idx]
                            sc_xyz = np.vstack([sc_xyz, add_xyz]) if len(sc_xyz) > 0 else add_xyz
                            sc_f_refs = np.concatenate([sc_f_refs, add_fids]) if len(sc_f_refs) > 0 else add_fids
                            sc_pt_times = np.concatenate([sc_pt_times, add_times]) if len(sc_pt_times) > 0 else add_times
                            if sc_i_norm is not None:
                                if raw_intensity_all is not None:
                                    add_in, _ = engine.radiometric_model.normalize(add_xyz, raw_intensity_all[re_idx])
                                    sc_i_norm = np.concatenate([sc_i_norm, np.asarray(add_in, dtype=np.float32).reshape(-1)])
                                else:
                                    sc_i_norm = np.concatenate([sc_i_norm, np.ones(len(add_xyz), dtype=np.float32)])

            active_wire_ctxs: list[ActiveWireContext] = []
            seen_wire_ids: set[str] = set()
            row_seg = (
                row.get("measured_segment_m")
                if row["status"] == PLAYGROUND_STATUS_MEASURED
                else (
                    row.get("predicted_segment_m")
                    if row["status"] == PLAYGROUND_STATUS_PREDICTED
                    else None
                )
            )
            if row_seg is not None and len(row_seg) == 2:
                w_tid = str(row.get("track_id") or "wire-0")
                seen_wire_ids.add(w_tid)
                w_vel = (
                    np.asarray(row["velocity_mps"], dtype=np.float64).reshape(3)
                    if row.get("velocity_mps") is not None
                    else np.zeros(3, dtype=np.float64)
                )
                w_ref_t = row.get("measurement_time_s")
                if w_ref_t is None:
                    w_ref_t = float(sc_t_lat)
                h_ctrs = tuple(
                    np.asarray(hc["centroid_m"], dtype=np.float64).reshape(3)
                    for hc in (row.get("holder_candidates") or ())
                    if isinstance(hc, dict)
                    and hc.get("centroid_m") is not None
                    and len(hc["centroid_m"]) == 3
                )
                active_wire_ctxs.append(
                    ActiveWireContext(
                        track_id=w_tid,
                        p0_m=np.asarray(row_seg[0], dtype=np.float64).reshape(3),
                        p1_m=np.asarray(row_seg[1], dtype=np.float64).reshape(3),
                        velocity_mps=w_vel,
                        ref_time_s=float(w_ref_t),
                        holder_centers_m=h_ctrs,
                    )
                )
            for atrk in engine.tracker.active_tracks:
                if atrk.track_id in seen_wire_ids or atrk.measured_segment_m is None:
                    continue
                seen_wire_ids.add(atrk.track_id)
                active_wire_ctxs.append(
                    ActiveWireContext(
                        track_id=atrk.track_id,
                        p0_m=np.asarray(atrk.measured_segment_m[0], dtype=np.float64).reshape(3),
                        p1_m=np.asarray(atrk.measured_segment_m[1], dtype=np.float64).reshape(3),
                        velocity_mps=np.asarray(atrk.velocity_mps, dtype=np.float64).reshape(3),
                        ref_time_s=float(atrk.last_direct_time_s),
                        holder_centers_m=(),
                    )
                )

            bg_for_scene = (
                CompositeSceneBackground(engine.background, engine._scene_far_bg)
                if use_far_bg and engine._scene_far_bg is not None
                else engine.background
            )
            mov_objs, mov_summary, sc_ms = run_scene_moving_objects_step(
                engine._moving_obj_tracker,
                engine._scene_fg_gbdt if engine._scene_fg_gbdt is not None else engine._fg_gbdt,
                xyz=sc_xyz,
                intensity_norm=sc_i_norm,
                frame_ids=sc_f_refs,
                point_times_s=sc_pt_times,
                frame_index=int(frame_index),
                time_s=float(time_s),
                window_frames_actual=sc_win_actual,
                ground_model=engine.ground_model,
                up_vector=up,
                background=bg_for_scene,
                active_wire_segments=active_wire_ctxs,
            )
            engine.last_scene_objects_ms = round(float(sc_ms), 4)
            row["moving_objects"] = mov_objs
            row["moving_object_summary"] = mov_summary

    deskew_applied_final = bool(
        use_deskew
        and row["status"] == PLAYGROUND_STATUS_MEASURED
        and row.get("transition") == "TRACKING"
    )
    if use_deskew and not deskew_applied_final:
        fallback_reason = "ASSOC_REJECTED"
    final_vel_vec = deskew_velocity_used if deskew_applied_final else elig.shift_velocity_mps
    final_speed_perp = (
        float(np.linalg.norm(final_vel_vec))
        if (deskew_applied_final and final_vel_vec is not None)
        else elig.speed_perp_mps
    )

    win_ego_compensated, win_ego_status = _resolve_window_ego_status(win_slices)
    row.update({
        "is_causal": True,
        "search_mode": search_mode,
        "ego_motion_status": win_ego_status,
        "ego_motion_compensated": bool(win_ego_compensated),
        "intra_frame_ego_deskew_applied": bool(intra_deskew_applied),
        "intra_frame_ego_status": intra_deskew_status,
        "window_frames_requested": int(win_req),
        "window_frames_actual": int(win_actual),
        "window_policy_reason": window_policy_reason,
        "window_start_frame": int(w_start_f),
        "window_end_frame": int(w_end_f),
        "window_span_s": round(float(w_span_s), 4),
        "ground_status": engine.ground_model.status,
        "ground_reliable_max_range_m": engine.ground_model.reliable_max_range_m,
        "foreground_points": int(used_fg_count),
        "background_voxels": int(engine.background.background_voxel_count),
        "background_carved_voxels": int(engine.background.carved_voxel_count),
        "background_exempted_voxels": int(engine.background.exempted_voxel_count),
        "background_mode": engine._background_mode,
        "radiometry_gamma": round(float(engine.radiometric_model.gamma), 4),
        "radiometry_status": engine.radiometric_model.status,
        "online_static_cells": int(len(engine.background.static_map.static_cells)),
        "online_protected_cells": int(len(engine.background.static_map.protected_cells)),
        "online_static_dropped": int(online_dropped),
        "proposal_meta": prop_meta,
        "deskew_applied": deskew_applied_final,
        "deskew_eligible": bool(elig.eligible),
        "deskew_velocity_mps": [round(float(v), 4) for v in final_vel_vec] if final_vel_vec is not None else None,
        "deskew_speed_perp_mps": round(float(final_speed_perp), 4) if final_speed_perp is not None else None,
        "deskew_axial_speed_mps": round(float(elig.axial_speed_mps), 4) if elig.axial_speed_mps is not None else None,
        "deskew_mode": elig.deskew_mode if deskew_applied_final else None,
        "deskew_velocity_refined": bool(deskew_applied_final and deskew_velocity_refined),
        "deskew_window_frames": int(win_actual) if deskew_applied_final else 0,
        "deskew_rms_raw_vs_shifted": rms_compare,
        "deskew_fallback_reason": None if deskew_applied_final else fallback_reason,
        "deskew_dt_anomalies": int(dt_anomalies),
    })
    if engine._open_air_mode:
        tent_records = [
            engine.tracker._build_record(
                frame_index=int(frame_index),
                time_s=float(time_s),
                status=PLAYGROUND_STATUS_TENTATIVE,
                transition="TENTATIVE",
                track=t_trk,
                up_vector=up,
            )
            for t_trk in engine.tracker.tentative_tracks
            if (int(frame_index) - int(t_trk.last_direct_frame)) <= engine.cfg.window.update_step_frames
        ]
        row["tentative_tracks"] = tent_records
        if engine.cfg.ground.czm_enabled:
            row["czm_ground_status"] = czm_status or GROUND_CZM_UNKNOWN
            row["czm_terrain_filtered_points"] = int(czm_filtered_count)
            row["czm_reliable_zones"] = (
                int(len(engine.czm_ground_model.zones))
                if engine.czm_ground_model is not None
                else 0
            )
        if health_report is not None:
            row["system_health"] = health_report
        if engine._airborne_advisory_enabled:
            row["avoidance_advisory"] = summarize_multi_wire_avoidance(
                row,
                aircraft_velocity_sensor_mps=own_vel_sensor,
                aircraft_angular_rate_sensor_radps=own_omega_sensor,
                system_health=health_report,
                airborne_cfg=ab_cfg,
                up_vector=up,
            )
    row["processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return row
