"""SYNTHETIC unit, adversarial, and causality tests for point-level velocity de-skewing."""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    OnlineVoxelBackground,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundBackgroundConfig,
    PlaygroundDeskewConfig,
    PlaygroundTrackingConfig,
    PlaygroundWindowConfig,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V1,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V2,
    build_playground_scenario,
    compute_deskew_target_window,
    compute_safe_frame_dts,
    deskew_window_points,
    load_playground_wire_config,
    select_dynamic_window_frames,
    select_dynamic_window_with_reason,
    validate_playground_wire_config_dict,
)
from na70_core.wire.pipeline import _refine_and_validate_candidate


def _run_seq(seq_name: str, *, deskew_enabled: bool, fixed_window: int | None = None, include_refs: bool = False):
    seq = build_playground_scenario(seq_name)
    cfg = load_playground_wire_config(
        overrides={
            "background": {"bootstrap_frames": seq.bootstrap_frames},
            "deskew": {"enabled": deskew_enabled},
        }
    )
    eng = PlaygroundWireEngine(cfg, fixed_window_frames=fixed_window, include_refs=include_refs)
    rows = []
    for idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        row = eng.ingest_frame(idx, t_s, pts)
        if row is not None:
            rows.append(row)
    return seq, cfg, eng, rows


def _perp_err(pt_a, pt_b, axis_dir) -> float:
    a = np.asarray(pt_a, dtype=np.float64)
    b = np.asarray(pt_b, dtype=np.float64)
    d = np.asarray(axis_dir, dtype=np.float64)
    d /= max(float(np.linalg.norm(d)), 1e-12)
    diff = a - b
    return float(np.linalg.norm(diff - float(diff @ d) * d))


@pytest.mark.parametrize(
    "scenario_name",
    [
        "fast_oblique_wire_30deg_moving",
        "fast_oblique_wire_60deg_moving",
        "fast_oblique_wire_90deg_moving",
    ],
)
def test_deskew_reduces_rms_lag_and_forecast_error_on_fast_oblique_wires(scenario_name: str):
    """SYNTHETIC: on 30/60/90 deg fast wires (2.4-2.8 m/s), 10f deskew slashes RMS, lag, and forecast error."""
    seq, _, _, rows_on = _run_seq(scenario_name, deskew_enabled=True, fixed_window=10)
    _, _, _, rows_off = _run_seq(scenario_name, deskew_enabled=False, fixed_window=10)
    _, _, _, rows_dyn = _run_seq(scenario_name, deskew_enabled=True, fixed_window=None)

    centers = seq.truth["per_frame_center_sensor_m"]
    d_true = np.asarray(seq.truth["direction_sensor"], dtype=np.float64)

    meas_on = [r for r in rows_on if r["status"] == PLAYGROUND_STATUS_MEASURED]
    meas_off = [r for r in rows_off if r["status"] == PLAYGROUND_STATUS_MEASURED]
    meas_dyn = [r for r in rows_dyn if r["status"] == PLAYGROUND_STATUS_MEASURED]

    assert len(meas_on) >= 10
    assert len(meas_off) >= 8
    assert len(meas_dyn) >= 10

    deskew_hits = [r for r in meas_on if r["deskew_applied"]]
    assert len(deskew_hits) >= max(4, (len(meas_on) - 2) // 2)
    # On 2.4-2.8 m/s wires, fast Kalman convergence immediately enters adaptive FAST/SPRINT tiers (6-10f).
    assert any(r["deskew_applied"] and r["window_frames_requested"] in (6, 8, 10) for r in meas_dyn)

    rms_on = float(np.median([r["rms_orthogonal_m"] for r in deskew_hits]))
    rms_off = float(np.median([r["rms_orthogonal_m"] for r in meas_off if r["frame"] >= deskew_hits[0]["frame"]]))
    assert rms_on < 0.10, f"{scenario_name}: deskew RMS {rms_on:.4f} too high"
    assert rms_on < rms_off * 0.6, f"{scenario_name}: RMS on={rms_on:.4f} vs off={rms_off:.4f}"

    lag_on = float(np.median([_perp_err(r["center_m"], centers[r["frame"]], d_true) for r in deskew_hits]))
    lag_off = float(np.median([_perp_err(r["center_m"], centers[r["frame"]], d_true) for r in meas_off if r["frame"] >= deskew_hits[0]["frame"]]))
    assert lag_on < 0.15, f"{scenario_name}: deskew lag {lag_on:.4f} m >= 0.15 m"
    assert lag_off > 0.50, f"{scenario_name}: expected un-deskewed half-window lag > 0.50 m, got {lag_off:.4f}"

    fc_on = [
        _perp_err(
            0.5 * (np.asarray(r["forecast_endpoints_m"][0]) + np.asarray(r["forecast_endpoints_m"][1])),
            centers[r["forecast_target_frame"]],
            d_true,
        )
        for r in deskew_hits
        if r.get("forecast_endpoints_m") and r.get("forecast_target_frame") is not None and r["forecast_target_frame"] < len(centers)
    ]
    fc_off = [
        _perp_err(
            0.5 * (np.asarray(r["forecast_endpoints_m"][0]) + np.asarray(r["forecast_endpoints_m"][1])),
            centers[r["forecast_target_frame"]],
            d_true,
        )
        for r in meas_off
        if r.get("forecast_endpoints_m") and r.get("forecast_target_frame") is not None and r["forecast_target_frame"] < len(centers) and r["frame"] >= deskew_hits[0]["frame"]
    ]
    assert fc_on and fc_off
    assert float(np.median(fc_on)) < float(np.median(fc_off)) * 0.5


def test_deskew_safe_fallback_on_abrupt_stop_and_reversal():
    """SYNTHETIC adversarial: abrupt stop & velocity reversal trigger fallback without tracker divergence."""
    # 1. Abrupt stop
    seq_stop, _, _, rows_stop = _run_seq("moving_wire_abrupt_stop", deskew_enabled=True, fixed_window=None)
    stop_f = seq_stop.truth["stop_frame"]
    d_stop = np.asarray(seq_stop.truth["direction_sensor"], dtype=np.float64)
    c_stop = seq_stop.truth["per_frame_center_sensor_m"]

    pre_stop = [r for r in rows_stop if r["frame"] < stop_f and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert any(r["deskew_applied"] for r in pre_stop), "deskew must activate during pre-stop motion"

    post_stop_meas = [r for r in rows_stop if r["frame"] >= stop_f + 15 and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(post_stop_meas) >= 4, f"tracker failed to stay locked after stop: {[r['status'] for r in rows_stop]}"
    post_errs = [_perp_err(r["center_m"], c_stop[r["frame"]], d_stop) for r in post_stop_meas]
    assert float(np.median(post_errs)) < 0.25
    assert any(not r["deskew_applied"] for r in post_stop_meas[-2:]), "deskew must turn off once stopped"

    # 2. Abrupt reversal
    seq_rev, _, _, rows_rev = _run_seq("moving_wire_reversal", deskew_enabled=True, fixed_window=None)
    rev_f = seq_rev.truth["reversal_frame"]
    d_rev = np.asarray(seq_rev.truth["direction_sensor"], dtype=np.float64)
    c_rev = seq_rev.truth["per_frame_center_sensor_m"]

    pre_rev = [r for r in rows_rev if r["frame"] < rev_f and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert any(r["deskew_applied"] for r in pre_rev), "deskew must activate prior to reversal"

    around_rev = [r for r in rows_rev if rev_f <= r["frame"] <= rev_f + 20]
    assert any((not r["deskew_applied"]) and r.get("deskew_fallback_reason") is not None for r in around_rev)

    late_rev = [r for r in rows_rev if r["frame"] >= rev_f + 25 and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(late_rev) >= 3, f"tracker did not recover after reversal: {[(r['frame'], r['status']) for r in rows_rev]}"
    late_errs = [_perp_err(r["center_m"], c_rev[r["frame"]], d_rev) for r in late_rev]
    assert float(np.median(late_errs)) < 0.35


@pytest.mark.parametrize(
    "scenario_name",
    [
        "no_rope_two_runners_negative",
        "no_rope_pedestrian_near_goal_fence_negative",
    ],
)
def test_deskew_preserves_zero_false_locks_on_pedestrian_negatives(scenario_name: str):
    """SYNTHETIC negative: deskew.enabled=True produces 0 locks & 0 deskew triggers on runners/goal/fence."""
    _, _, _, rows = _run_seq(scenario_name, deskew_enabled=True, fixed_window=None)
    locks = [r for r in rows if r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]
    assert len(locks) == 0, f"{scenario_name} produced false locks: {locks[:2]}"
    assert all(not r["deskew_applied"] for r in rows)


def test_deskew_strict_causality_and_buffer_raw_index_immutability():
    """SYNTHETIC: future-frame perturbation leaves past rows identical and buffer/raw_point_indices immutable."""
    seq = build_playground_scenario("fast_oblique_wire_60deg_moving")
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}, "deskew": {"enabled": True}}
    )
    cutoff = 50
    eng_a = PlaygroundWireEngine(cfg, fixed_window_frames=10, include_refs=True)
    eng_b = PlaygroundWireEngine(cfg, fixed_window_frames=10, include_refs=True)

    rows_a = []
    rows_b = []
    buffer_snapshots: dict[int, np.ndarray] = {}
    for idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        ra = eng_a.ingest_frame(idx, t_s, pts)
        if ra is not None:
            rows_a.append(ra)
            if ra["deskew_applied"] and ra["frame"] <= cutoff:
                for sl in eng_a._buffer:
                    buffer_snapshots[sl.frame_index] = sl.xyz.copy()
                # Verify body_support_refs index directly into raw unshifted frame points
                for fi, pi in ra["body_support_refs"]:
                    assert 0 <= pi < len(seq.frames[fi])
                for sl in eng_a._buffer:
                    assert np.array_equal(sl.xyz, buffer_snapshots[sl.frame_index])

        pts_b = pts if idx <= cutoff else np.vstack([pts, np.full((30, 3), 999.0)])
        rb = eng_b.ingest_frame(idx, t_s, pts_b)
        if rb is not None:
            rows_b.append(rb)

    rows_a_pre = [{k: v for k, v in r.items() if k != "processing_ms"} for r in rows_a if r["frame"] <= cutoff]
    rows_b_pre = [{k: v for k, v in r.items() if k != "processing_ms"} for r in rows_b if r["frame"] <= cutoff]
    assert rows_a_pre == rows_b_pre
    assert any(r["deskew_applied"] for r in rows_a_pre)

    # Confirm deskew_window_points never mutates input
    arr = np.array([[10.0, 2.0, 1.0], [12.0, 3.0, 1.0]], dtype=np.float64)
    arr_orig = arr.copy()
    shifted = deskew_window_points(arr, np.array([0.4, 0.2]), np.array([-1.0, 0.5, 0.0]))
    assert np.array_equal(arr, arr_orig)
    assert not np.allclose(shifted, arr)


def test_raw_background_adjacency_blocks_shifted_leakage_escape():
    """SYNTHETIC: shifting background-adjacent points into open air does NOT bypass background_adjacent_ratio."""
    rng = np.random.default_rng(303)
    bg_pts = np.column_stack([np.full(120, 60.0), np.linspace(-5.0, 5.0, 120), np.full(120, 1.5)])
    bg = OnlineVoxelBackground(PlaygroundBackgroundConfig(bootstrap_frames=1, min_range_m=5.0, max_range_m=120.0))
    bg.observe_bootstrap(bg_pts, auto_finalize=True)
    assert bg.ready

    # Raw points sit right on the static wall; shifted_pts sit 4 m in open air.
    raw_pts = np.column_stack([np.full(40, 60.05) + rng.normal(0, 0.02, 40), np.linspace(-4.0, 4.0, 40), np.full(40, 1.5)])
    shifted_pts = raw_pts + np.array([-4.0, 0.0, 0.0])
    cfg = load_playground_wire_config()
    idx_all = np.arange(len(shifted_pts), dtype=np.int64)
    fids = np.repeat(np.arange(4, dtype=np.int64), 10)

    # Without raw_fg_xyz, shifted points look open-air and pass; WITH raw_fg_xyz=raw_pts, MUST be rejected!
    cand_escaped = _refine_and_validate_candidate(
        shifted_pts, idx_all, cfg, init_direction=np.array([0.0, 1.0, 0.0]), init_point=shifted_pts.mean(axis=0),
        up_vector=np.array([0.0, 0.0, 1.0]), is_acquisition=False, window_frames_actual=4,
        proposal_kind="local_corridor", fg_frame_ids=fids, background=bg, raw_fg_xyz=None,
    )
    cand_blocked = _refine_and_validate_candidate(
        shifted_pts, idx_all, cfg, init_direction=np.array([0.0, 1.0, 0.0]), init_point=shifted_pts.mean(axis=0),
        up_vector=np.array([0.0, 0.0, 1.0]), is_acquisition=False, window_frames_actual=4,
        proposal_kind="local_corridor", fg_frame_ids=fids, background=bg, raw_fg_xyz=raw_pts,
    )
    assert cand_escaped is not None
    assert cand_blocked is None


def test_safe_dts_clamping_and_measurement_time_switch_continuity():
    """SYNTHETIC: timestamp rollback/jump/NaN clamped safely; deskew<->raw switch produces no velocity spike."""
    dts, t_lat, anom = compute_safe_frame_dts(
        [1, 2, 3, 4],
        [5.0, float("nan"), 1.0, 10.4],  # jump & NaN & rollback relative to 10.4
        nominal_fps=10.0,
        max_window_span_s=0.25,
        dt_mismatch_tol_factor=2.0,
    )
    assert t_lat == pytest.approx(10.4)
    assert anom >= 3
    assert np.all(dts >= 0.0)
    assert np.all(dts <= 0.25)
    assert dts[-1] == 0.0

    # Verify CausalVelocityWireTracker transitions smoothly between t_mid and t_latest
    tcfg = PlaygroundTrackingConfig(confirm_hits=1, alpha_pos=0.65, beta_vel=0.25)
    trk = CausalVelocityWireTracker(tcfg, nominal_fps=10.0, min_vel_update_dt_s=0.15)
    v_true = np.array([-2.0, 0.0, 0.0])

    def _c(x: float, mt: float) -> dict:
        c = np.array([x, 0.0, 1.3])
        d = np.array([0.0, 1.0, 0.0])
        return {
            "center_m": c.tolist(),
            "direction": d.tolist(),
            "measured_segment_m": [(c - 3.5 * d).tolist(), (c + 3.5 * d).tolist()],
            "extrapolated_endpoints_m": None,
            "span_m": 7.0,
            "center_range_m": float(np.linalg.norm(c)),
            "nearest_distance_m": float(np.linalg.norm(c)),
            "rms_orthogonal_m": 0.03,
            "p95_orthogonal_m": 0.05,
            "coverage_fraction": 0.95,
            "largest_internal_gap_m": 0.3,
            "support_point_count": 50,
            "occupied_bins": 14,
            "linearity": 0.99,
            "holder_candidates": [],
            "outside_box_count": 0,
            "measurement_time_s": mt,
        }

    # Un-deskewed lagged hits (t_mid = t - 0.20)
    trk.step(10, 1.0, [_c(50.0 - 2.0 * 0.8, 0.8)])
    trk.step(15, 1.5, [_c(50.0 - 2.0 * 1.3, 1.3)])
    # Switch to deskewed (t_latest = t)
    r20 = trk.step(20, 2.0, [_c(50.0 - 2.0 * 2.0, 2.0)])
    assert abs(r20["velocity_mps"][0] - (-2.0)) < 0.85
    r25 = trk.step(25, 2.5, [_c(50.0 - 2.0 * 2.5, 2.5)])
    # Switch back to un-deskewed fallback at f=30 (t_mid = 2.55 -> dt_vel = 0.05 < 0.15!)
    r30 = trk.step(30, 3.0, [_c(50.0 - 2.0 * 2.55, 2.55)])
    assert abs(r30["velocity_mps"][0] - r25["velocity_mps"][0]) < 1e-6, "velocity spiked on deskew->raw fallback!"
    assert r30["speed_mps"] <= 3.5


def test_dynamic_window_scheduler_and_deskew_config_validation():
    wcfg = PlaygroundWindowConfig(
        init_frames=5, moving_frames=5, static_near_frames=5,
        static_far_frames=8, static_far_range_m=45.0, moving_speed_thresh_mps=0.35,
        min_frames=5, max_frames=10,
    )
    assert select_dynamic_window_frames(wcfg, is_locked=False, deskew_active=True, deskew_target_frames=10) == 5
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=1.5, deskew_active=False) == 5
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=1.5, deskew_active=True, deskew_target_frames=10) == 10
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=1.5, deskew_active=True, deskew_target_frames=8) == 8
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=1.5, deskew_active=True, deskew_target_frames=10, fixed_window_frames=5) == 5

    # v1, v2, and v3 config compatibility
    v1_cfg = validate_playground_wire_config_dict({"schema_version": SCHEMA_VERSION_PLAYGROUND_CONFIG_V1})
    v2_cfg = validate_playground_wire_config_dict({"schema_version": SCHEMA_VERSION_PLAYGROUND_CONFIG_V2})
    v3_cfg = validate_playground_wire_config_dict({"schema_version": SCHEMA_VERSION_PLAYGROUND_CONFIG})
    assert v1_cfg.deskew.enabled is True
    assert v2_cfg.deskew.adaptive_window_enabled is True
    assert v3_cfg.window.init_frames == 10 and v3_cfg.window.static_far_frames == 15

    bad_deskew_payloads = [
        {"deskew": {"enabled": 1}},
        {"deskew": {"unknown_key": 1}},
        {"deskew": {"window_frames": 1}},
        {"deskew": {"window_frames": 99}},
        {"deskew": {"adaptive_window_enabled": "yes"}},
        {"deskew": {"far_slow_window_frames": 99}},
        {"deskew": {"fast_speed_mps": 2.8, "sprint_speed_mps": 2.4}},
        {"deskew": {"far_slow_max_speed_mps": 2.2, "fast_speed_mps": 1.9}},
        {"deskew": {"sprint_window_frames": 1}},
        {"deskew": {"far_min_window_frames": 99}},
        {"window": {"init_short_fallback_frames": -1}},
        {"window": {"init_short_fallback_frames": 99}},
        {"deskew": {"min_speed_mps": float("nan")}},
        {"deskew": {"min_speed_mps": 4.0, "max_speed_mps": 3.0}},
        {"deskew": {"axial_vel_weight": 0.6}},
        {"deskew": {"max_window_span_s": 0.0}},
        {"deskew": {"dt_mismatch_tol_factor": 0.5}},
        {"deskew": {"fallback_rms_ratio": 0.8}},
        {"deskew": {"fallback_min_span_ratio": 0.0}},
        {"deskew": {"min_vel_update_dt_s": float("inf")}},
    ]
    for bad in bad_deskew_payloads:
        with pytest.raises(ValueError):
            validate_playground_wire_config_dict(bad)


def test_speed_and_range_adaptive_window_tiers_and_policy_reasons():
    """SYNTHETIC: verify v3 speed+range causal window tiers, far sprint floor, and policy reasons."""
    cfg = load_playground_wire_config()
    dcfg = cfg.deskew
    wcfg = cfg.window

    # Deskew target window tiers
    assert compute_deskew_target_window(dcfg, 0.8, 72.0) == (14, "DESKEW_FAR_SLOW")
    assert compute_deskew_target_window(dcfg, 1.5, 72.0) == (14, "DESKEW_FAR_MEDIUM")
    assert compute_deskew_target_window(dcfg, 1.75, 72.0) == (10, "DESKEW_MEDIUM")
    assert compute_deskew_target_window(dcfg, 1.5, 72.0, radial_speed_mps=-1.0) == (10, "DESKEW_MEDIUM")
    assert compute_deskew_target_window(dcfg, 1.5, 40.0) == (10, "DESKEW_MEDIUM")
    assert compute_deskew_target_window(dcfg, 2.2, 40.0) == (8, "DESKEW_FAST")
    assert compute_deskew_target_window(dcfg, 2.9, 40.0) == (6, "DESKEW_SPRINT")
    assert compute_deskew_target_window(dcfg, 2.9, 72.0) == (8, "DESKEW_SPRINT_FAR")

    flat_dcfg = PlaygroundDeskewConfig(adaptive_window_enabled=False, window_frames=10)
    assert compute_deskew_target_window(flat_dcfg, 2.9, 72.0) == (10, "DESKEW_FIXED_TARGET")

    # Full dynamic window selector with reasons
    assert select_dynamic_window_with_reason(wcfg, is_locked=False) == (10, "UNLOCKED_INIT")
    assert select_dynamic_window_with_reason(wcfg, is_locked=True, speed_mps=0.05, range_m=32.0) == (5, "STATIC_NEAR")
    assert select_dynamic_window_with_reason(wcfg, is_locked=True, speed_mps=0.05, range_m=52.0) == (10, "STATIC_MID")
    assert select_dynamic_window_with_reason(wcfg, is_locked=True, speed_mps=0.05, range_m=75.0) == (15, "STATIC_FAR")
    assert select_dynamic_window_with_reason(wcfg, is_locked=True, speed_mps=1.5, range_m=75.0, deskew_active=False) == (5, "MOVING_RAW")
    assert select_dynamic_window_with_reason(
        wcfg, is_locked=True, speed_mps=0.8, range_m=72.0,
        deskew_active=True, deskew_target_frames=14, deskew_policy_reason="DESKEW_FAR_SLOW",
    ) == (14, "DESKEW_FAR_SLOW")
    assert select_dynamic_window_with_reason(wcfg, is_locked=True, fixed_window_frames=7) == (7, "FIXED_OVERRIDE")


def test_v3_adaptive_window_tightens_on_fast_wire_and_is_strictly_causal():
    """SYNTHETIC: on 2.8 m/s moving wire, v3 tightens deskew window and obeys future-frame invariance."""
    seq = build_playground_scenario("fast_oblique_wire_60deg_moving")
    cfg = load_playground_wire_config(overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}})
    cutoff = 55
    eng_a = PlaygroundWireEngine(cfg)
    eng_b = PlaygroundWireEngine(cfg)
    rows_a, rows_b = [], []
    for idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        ra = eng_a.ingest_frame(idx, t_s, pts)
        pts_b = pts if idx <= cutoff else np.vstack([pts, np.full((40, 3), 77.0)])
        rb = eng_b.ingest_frame(idx, t_s, pts_b)
        if ra is not None:
            rows_a.append(ra)
        if rb is not None:
            rows_b.append(rb)

    # Strict causality: future perturbation must not alter any past row or window policy decision
    strip = lambda rs: [{k: v for k, v in r.items() if k != "processing_ms"} for r in rs if r["frame"] <= cutoff]
    assert strip(rows_a) == strip(rows_b)

    meas = [r for r in rows_a if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(meas) >= 10
    assert all(r.get("window_policy_reason") for r in rows_a)
    # Once speed ramps up to ~2.8 m/s, adaptive deskew must tighten window below 10 frames (to 8 or 6)
    deskew_tight = [
        r for r in meas
        if r["deskew_applied"] and r["window_frames_requested"] <= 8
        and r.get("window_policy_reason") in ("DESKEW_FAST", "DESKEW_SPRINT", "DESKEW_SPRINT_FAR")
    ]
    assert len(deskew_tight) >= 3, f"expected speed tightening on 2.8 m/s wire; got {[(r['frame'], r['window_frames_requested'], r['window_policy_reason'], r['deskew_speed_perp_mps']) for r in meas]}"

    # Far stationary wire (~70 m) must expand to 15f STATIC_FAR once locked
    seq_far = build_playground_scenario("oblique_wire_90deg_far")
    cfg_far = load_playground_wire_config(overrides={"background": {"bootstrap_frames": seq_far.bootstrap_frames}})
    eng_far = PlaygroundWireEngine(cfg_far)
    rows_far = [r for i, (p, t) in enumerate(zip(seq_far.frames, seq_far.times_s)) if (r := eng_far.ingest_frame(i, t, p)) is not None]
    assert any(
        r["status"] == PLAYGROUND_STATUS_MEASURED and r["window_frames_requested"] == 15 and r["window_policy_reason"] == "STATIC_FAR"
        for r in rows_far
    )


def test_unlocked_dual_scale_short_fallback_acquires_fast_wire_without_false_locks():
    """SYNTHETIC: when long unlocked window smears a fast wire, trailing 5f fallback acquires cleanly; negatives stay 0."""
    from na70_core.wire.synthetic import _assemble_playground_sequence, _sample_wire_frame

    # Fast 3.2 m/s sparse wire where 15 frames span 4.5 m of raw smear (fails 15f acquisition)
    # while trailing 5 frames span 1.28 m and pass cleanly once fallback triggers.
    d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    vel = np.array([-3.2, 0.0, 0.0], dtype=np.float64)
    c0 = np.array([76.0, 0.0, 1.4], dtype=np.float64)

    def _fn(f, active_f, t_s, rng):
        # First 10 post-bootstrap frames empty so buffer fills before the fast wire enters at active_f>=10,
        # and keep moving for 40 frames with realistic sparse density (5 pts/f).
        if active_f < 10:
            return np.empty((0, 3), dtype=np.float64)
        c = c0 + vel * ((active_f - 10) * 0.1)
        return _sample_wire_frame(c - 4.0 * d, c + 4.0 * d, 5, rng, noise_m=0.03)

    seq = _assemble_playground_sequence(
        "fast_sparse_entry_for_short_fallback",
        n_frames=85, bootstrap_frames=15, frame_fn=_fn, has_wire=True,
        truth={}, expect={}, seed=511, tilt_deg=10.0,
    )

    cfg_on = load_playground_wire_config(
        overrides={
            "background": {"bootstrap_frames": seq.bootstrap_frames},
            "window": {"init_frames": 15, "init_short_fallback_frames": 5, "max_frames": 15},
        }
    )
    cfg_off = load_playground_wire_config(
        overrides={
            "background": {"bootstrap_frames": seq.bootstrap_frames},
            "window": {"init_frames": 15, "init_short_fallback_frames": 0, "max_frames": 15},
        }
    )
    eng_on = PlaygroundWireEngine(cfg_on)
    eng_off = PlaygroundWireEngine(cfg_off)
    rows_on = [r for i, (p, t) in enumerate(zip(seq.frames, seq.times_s)) if (r := eng_on.ingest_frame(i, t, p)) is not None]
    rows_off = [r for i, (p, t) in enumerate(zip(seq.frames, seq.times_s)) if (r := eng_off.ingest_frame(i, t, p)) is not None]

    meas_on = [r for r in rows_on if r["status"] == PLAYGROUND_STATUS_MEASURED]
    meas_off = [r for r in rows_off if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(meas_on) > len(meas_off), f"expected fallback to acquire more than disabled: on={len(meas_on)}, off={len(meas_off)}"
    assert any(r.get("window_policy_reason") == "UNLOCKED_SHORT_FALLBACK" for r in rows_on)
    assert all(r.get("window_policy_reason") != "UNLOCKED_SHORT_FALLBACK" for r in rows_off)

    # Hard negative must remain strictly 0 locks even with dual-scale unlocked fallback active
    neg = build_playground_scenario("no_rope_two_runners_negative")
    cfg_neg = load_playground_wire_config(overrides={"background": {"bootstrap_frames": neg.bootstrap_frames}})
    eng_neg = PlaygroundWireEngine(cfg_neg)
    neg_rows = [r for i, (p, t) in enumerate(zip(neg.frames, neg.times_s)) if (r := eng_neg.ingest_frame(i, t, p)) is not None]
    assert all(r["status"] not in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) for r in neg_rows)
