"""SYNTHETIC tests for NA70 airborne 200 m+ open-air wire obstacle-avoidance mode.

Strictly verifies:
  1. ``wire_airborne_200m.yaml`` loads cleanly via ``load_airborne_wire_config()`` without
     altering ``wire_playground.yaml`` or its SHA-256 hash.
  2. ``PlaygroundWireEngine.seed_open_air_background()`` starts immediately with zero
     static bootstrap wait and never bakes moving airborne returns into ``OnlineStaticMap``.
  3. On a SYNTHETIC aircraft approaching a 225 m overhead power line at 25 m/s with
     verified Grade-A SE(3) ego poses, the engine acquires and continuously tracks the
     wire beyond 200 m (``ego_motion_compensated=True``) and ``summarize_wire_avoidance()``
     outputs conservative range, clearance, closing speed, and TTC advisory telemetry.
  4. On Grade-C host-receive timestamps or uncalibrated extrinsics, P6 gating rejects
     compensation explicitly (``UNOBSERVABLE_TIME_GRADE`` / ``UNOBSERVABLE_EXTRINSIC``).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_NA70_PKG = Path(__file__).resolve().parents[2] / "packages" / "na70_core"
if str(_NA70_PKG) not in sys.path:
    sys.path.insert(0, str(_NA70_PKG))

from na70_core.replay import ReplayStreamReader
from na70_core.wire import (
    AIRBORNE_SCENARIO_BUILDERS,
    AIRBORNE_SIM_CLASSIFICATION,
    ALERT_ADVISORY,
    ALERT_CAUTION,
    ALERT_CLEAR,
    ALERT_UNOBSERVABLE,
    ALERT_WARNING,
    AVOIDANCE_READINESS_LABEL,
    AirborneHealthMonitor,
    CONFLICT_DIRECT,
    CONFLICT_RECEDING_CLEAR,
    CONFLICT_SAFE_PASS_BY,
    CONFLICT_TURN_CUT_IN,
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_UNOBS_EXTRINSIC,
    EGO_STATUS_UNOBS_TIME,
    EgoPoseBuffer,
    EgoPoseSample,
    FAULT_EGO_EXTRINSIC_INVALID,
    FAULT_EGO_TIME_GRADE_DEGRADED,
    FAULT_FRAME_GAP_DEGRADED,
    FAULT_NEAR_RANGE_OCCLUSION,
    FAULT_STREAM_DROPOUT,
    FAULT_TIMESTAMP_JUMP,
    FAULT_TIMESTAMP_ROLLBACK,
    GROUND_CZM_RELIABLE,
    GROUND_RELIABLE,
    HEALTH_STATE_DEGRADED,
    HEALTH_STATE_HEALTHY,
    HEALTH_STATE_UNOBSERVABLE,
    INTRA_DESKEW_APPLIED,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundGroundConfig,
    PlaygroundWireEngine,
    build_airborne_scenario,
    closest_point_on_catenary_to_origin,
    closest_point_on_segment_to_origin,
    compute_wire_cpa_tcpa,
    export_airborne_replay_bundle,
    fit_candidate_ground,
    fit_concentric_zone_ground,
    fit_two_stage_catenary_corridor,
    load_airborne_wire_config,
    load_playground_wire_config,
    run_airborne_scenario,
    summarize_multi_wire_avoidance,
    summarize_wire_avoidance,
    undistort_frame_points_se3,
)


def _synth_airborne_wire_frame(
    rng: np.random.Generator,
    aircraft_x_m: float,
    *,
    wire_world_x_m: float = 235.0,
    wire_half_span_y_m: float = 22.0,
    wire_world_z_m: float = 6.0,
    wire_sag_m: float = 0.85,
    n_wire_pts: int = 12,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, EgoPoseSample]:
    """Generate one SYNTHETIC sensor-frame scan of a world-fixed overhead power line at >200 m."""
    # Aircraft flies along +X with optional small pitch perturbation.
    pitch = math.radians(pitch_deg)
    c, s = math.cos(pitch), math.sin(pitch)
    R_w_s = np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float64)
    t_w = np.array([aircraft_x_m, 0.0, 0.0], dtype=np.float64)

    ys = np.sort(rng.uniform(-wire_half_span_y_m, wire_half_span_y_m, size=n_wire_pts))
    xs = np.full_like(ys, wire_world_x_m) + rng.normal(0.0, 0.04, size=n_wire_pts)
    norm_u = ys / max(wire_half_span_y_m, 1e-6)
    zs = wire_world_z_m - wire_sag_m * (1.0 - norm_u * norm_u) + rng.normal(0.0, 0.03, size=n_wire_pts)
    pts_world = np.column_stack([xs, ys, zs])

    # Convert to current sensor frame: p_s = R_w_s^T (p_w - t_w)
    pts_sensor = (pts_world - t_w[None, :]) @ R_w_s
    inten = rng.uniform(18.0, 42.0, size=(n_wire_pts, 1))
    pts_4d = np.hstack([pts_sensor, inten]).astype(np.float64)

    pose = EgoPoseSample.from_matrix(
        R_w_s,
        t_w,
        time_grade="A",
        extrinsic_calibrated=True,
        sync_error_bound_s=0.001,
        pose_rms_m=0.02,
        source="SYNTHETIC_INS_GRADE_A",
    )
    return pts_4d, pose


def test_airborne_200m_config_loads_and_preserves_playground_hash():
    pg_cfg = load_playground_wire_config()
    ab_cfg = load_airborne_wire_config()

    assert pg_cfg.sha256() == "8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed"
    assert ab_cfg.background.max_range_m >= 250.0
    assert any(hi >= 220.0 for _, hi in ab_cfg.proposal.range_layers_m)
    assert ab_cfg.ground.enabled is False
    assert ab_cfg.holder_separation.enabled is False
    assert ab_cfg.semantics.enabled is False
    assert ab_cfg.ego_motion.enabled is True


def test_synthetic_airborne_200m_wire_detection_tracking_and_avoidance_advisory():
    """SYNTHETIC: aircraft at 25 m/s approaches an overhead power line from 235 m -> 197.5 m."""
    rng = np.random.default_rng(20261129)
    cfg = load_airborne_wire_config()
    engine = PlaygroundWireEngine(cfg)
    seed_info = engine.seed_open_air_background()

    assert seed_info["mode"] == "MODE_AIRBORNE_OPEN_AIR"
    assert seed_info["background_voxels"] == 0
    assert engine.background.ready is True

    dt_s = 0.1  # 10 Hz NA70 frame cadence
    cruise_speed_mps = 25.0
    rows = []
    advisories = []
    for fidx in range(16):
        t_s = fidx * dt_s
        aircraft_x = cruise_speed_mps * t_s  # 0 m -> 37.5 m, wire range 235 m -> 197.5 m
        pitch_deg = 1.2 * math.sin(0.5 * fidx)
        pts_4d, pose = _synth_airborne_wire_frame(
            rng,
            aircraft_x,
            wire_world_x_m=235.0,
            pitch_deg=pitch_deg,
        )
        row = engine.ingest_frame(
            fidx,
            t_s,
            pts_4d,
            ego_pose=pose,
        )
        if row is not None:
            rows.append(row)
            advisories.append(
                summarize_wire_avoidance(
                    row,
                    aircraft_velocity_sensor_mps=(cruise_speed_mps, 0.0, 0.0),
                    safety_margin_m=15.0,
                )
            )

    assert len(rows) >= 6
    # Open-air mode must NEVER bake moving airborne points into OnlineStaticMap.
    assert all(r["online_static_cells"] == 0 for r in rows)
    assert all(r["background_mode"] == "MODE_AIRBORNE_OPEN_AIR" for r in rows)
    assert all(r["ego_motion_compensated"] is True for r in rows)
    assert all(r["ego_motion_status"] == EGO_STATUS_COMPENSATED for r in rows)

    measured_over_200m = [
        (r, adv)
        for r, adv in zip(rows, advisories)
        if r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)
        and adv["has_active_wire"]
        and adv["exceeds_200m_detection"]
    ]
    assert len(measured_over_200m) >= 3, f"Expected >=3 active detections >200 m, got {len(measured_over_200m)}"

    first_row, first_adv = measured_over_200m[0]
    assert first_adv["readiness_label"] == AVOIDANCE_READINESS_LABEL
    assert first_adv["ego_motion_verified"] is True
    assert 200.0 <= first_adv["closest_range_m"] <= 240.0
    assert first_adv["conservative_clearance_m"] < first_adv["closest_range_m"]
    assert first_adv["closing_speed_mps"] is not None and 20.0 <= first_adv["closing_speed_mps"] <= 26.0
    assert first_adv["conservative_ttc_s"] is not None and 6.0 <= first_adv["conservative_ttc_s"] <= 12.0


def test_airborne_ego_motion_gate_rejects_grade_c_and_uncalibrated():
    """SYNTHETIC: P6 safety gate refuses Grade-C host timestamps and uncalibrated extrinsics."""
    rng = np.random.default_rng(11)
    cfg = load_airborne_wire_config()
    engine = PlaygroundWireEngine(cfg)
    engine.seed_open_air_background()

    pts_4d, _ = _synth_airborne_wire_frame(rng, 0.0, wire_world_x_m=220.0)
    bad_time_pose = EgoPoseSample.from_matrix(
        np.eye(3),
        np.zeros(3),
        time_grade="C",
        extrinsic_calibrated=True,
        sync_error_bound_s=0.001,
        pose_rms_m=0.01,
    )
    row_c = engine.ingest_frame(0, 0.0, pts_4d, ego_pose=bad_time_pose, force_update=True)
    assert row_c is not None
    assert row_c["ego_motion_compensated"] is False
    assert row_c["ego_motion_status"] == EGO_STATUS_UNOBS_TIME
    adv_c = summarize_wire_avoidance(row_c)
    assert adv_c["ego_motion_verified"] is False

    bad_ext_pose = EgoPoseSample.from_matrix(
        np.eye(3),
        np.zeros(3),
        time_grade="A",
        extrinsic_calibrated=False,
        sync_error_bound_s=0.001,
        pose_rms_m=0.01,
    )
    row_ext = engine.ingest_frame(1, 0.1, pts_4d, ego_pose=bad_ext_pose, force_update=True)
    assert row_ext is not None
    assert row_ext["ego_motion_compensated"] is False
    assert row_ext["ego_motion_status"] == EGO_STATUS_UNOBS_EXTRINSIC


def test_closest_point_on_segment_to_origin_geometry():
    pt, dist = closest_point_on_segment_to_origin([210.0, -30.0, 5.0], [210.0, 30.0, 5.0])
    assert np.allclose(pt, [210.0, 0.0, 5.0], atol=1e-9)
    assert abs(dist - math.hypot(210.0, 5.0)) < 1e-9


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def test_ego_pose_buffer_slerp_causality_and_quality_gates():
    """G1: SO(3) SLERP accuracy, strict causality (no future extrapolation), gap & Grade-C gates."""
    buf = EgoPoseBuffer(max_samples=100, max_sync_error_s=0.005, max_pose_rms_m=0.05, max_interp_gap_s=0.05)

    # Push 200 Hz poses over [0.0, 0.1] rotating +10 deg/s yaw and moving +30 m/s along X
    yaw_rate = math.radians(10.0)
    for k in range(21):
        t = k * 0.005
        pose = EgoPoseSample.from_matrix(
            _rot_z(yaw_rate * t),
            [30.0 * t, 0.0, 5.0],
            time_grade="A",
            extrinsic_calibrated=True,
            sync_error_bound_s=0.001,
            pose_rms_m=0.02,
            timestamp_s=t,
        )
        ok, st = buf.push(t, pose)
        assert ok is True
        assert st == EGO_STATUS_COMPENSATED

    # Monotonic rollback strictly rejected
    ok_rb, st_rb = buf.push(0.05, pose)
    assert ok_rb is False
    assert st_rb == EGO_STATUS_UNOBS_TIME
    assert buf.last_rollback_detected is True
    assert buf.rollback_count == 1

    # Interpolate at midpoint t=0.0425 (between 0.040 and 0.045)
    pose_mid, st_mid = buf.interpolate(0.0425)
    assert pose_mid is not None
    assert st_mid == EGO_STATUS_COMPENSATED
    np.testing.assert_allclose(pose_mid.rotation_world_from_sensor, _rot_z(yaw_rate * 0.0425), atol=1e-9)
    np.testing.assert_allclose(pose_mid.translation_world_m, [30.0 * 0.0425, 0.0, 5.0], atol=1e-9)

    # Strict causality: querying future t=0.105 > latest 0.100 MUST fail (never extrapolate!)
    pose_fut, st_fut = buf.interpolate(0.105)
    assert pose_fut is None
    assert "FUTURE" in st_fut or "RANGE" in st_fut

    # Large gap (> 0.05 s) between samples MUST reject interpolation inside the gap
    pose_gap = EgoPoseSample.from_matrix(
        _rot_z(yaw_rate * 0.30),
        [30.0 * 0.30, 0.0, 5.0],
        time_grade="A",
        extrinsic_calibrated=True,
        sync_error_bound_s=0.001,
        pose_rms_m=0.02,
    )
    buf.push(0.30, pose_gap)
    pose_g, st_g = buf.interpolate(0.20)
    assert pose_g is None
    assert "GAP" in st_g

    # Grade-C pose is rejected by P6 gate
    bad_c = EgoPoseSample.from_matrix(np.eye(3), [0.0, 0.0, 0.0], time_grade="C", extrinsic_calibrated=True)
    ok_c, st_c = buf.push(0.305, bad_c)
    assert ok_c is False
    assert st_c == EGO_STATUS_UNOBS_TIME


def test_undistort_frame_points_se3_exact_6dof_recovery():
    """G1: noiseless rotating+translating 220 m wire recovers exact frame-end rigid geometry."""
    buf = EgoPoseBuffer(max_samples=200, max_sync_error_s=0.005, max_pose_rms_m=0.05, max_interp_gap_s=0.025)
    yaw_rate = math.radians(12.0)
    pitch_rate = math.radians(6.0)
    vel_w = np.array([28.0, -3.0, 1.5], dtype=np.float64)

    def pose_at(t: float) -> tuple[np.ndarray, np.ndarray]:
        return _rot_z(yaw_rate * t) @ _rot_y(pitch_rate * t), vel_w * t

    for k in range(25):
        t = k * 0.005
        R, tr = pose_at(t)
        buf.push(t, EgoPoseSample.from_matrix(R, tr, time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01))

    t_end = 0.100
    R_end, tr_end = pose_at(t_end)
    end_pose = EgoPoseSample.from_matrix(R_end, tr_end, time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01)

    # 100 world-fixed points along a wire at x=220 m, each observed at a different packet time t_k in [0.001, 0.100]
    ys = np.linspace(-25.0, 25.0, 100)
    pts_world = np.column_stack([np.full_like(ys, 220.0), ys, np.full_like(ys, 12.0)])
    offsets = np.linspace(-0.099, 0.0, 100)

    distorted_sensor = np.empty_like(pts_world)
    for i in range(100):
        Rk, trk = pose_at(t_end + float(offsets[i]))
        distorted_sensor[i] = Rk.T @ (pts_world[i] - trk)
    expected_end_sensor = (pts_world - tr_end[None, :]) @ R_end

    # Without intra-frame deskew, distortion at 220 m under 12 deg/s yaw is >4 m!
    raw_err = float(np.max(np.linalg.norm(distorted_sensor - expected_end_sensor, axis=1)))
    assert raw_err > 3.5

    undist, applied, status, ref_used = undistort_frame_points_se3(
        distorted_sensor, offsets, t_end, buf, ref_pose=end_pose
    )
    assert applied is True
    assert status == INTRA_DESKEW_APPLIED
    assert ref_used is not None
    max_err = float(np.max(np.linalg.norm(undist - expected_end_sensor, axis=1)))
    assert max_err < 1e-4, f"Expected sub-0.1mm exact recovery, got {max_err:.6f} m"


def test_catenary_closest_point_and_multi_wire_avoidance_failsafe():
    """G2: 4.5 m large-sag catenary closest point beats straight chord; UNOBSERVABLE forbids CLEAR."""
    # Wire from y=-40 to y=+40 at x=200 m, endpoints at z=20 m, dipping 4.5 m at center -> apex at (200, 0, 15.5)
    p0 = np.array([200.0, -40.0, 20.0])
    p1 = np.array([200.0, 40.0, 20.0])
    cat_pt, cat_dist, used_cat = closest_point_on_catenary_to_origin(
        p0, p1,
        catenary_sag_m=4.5,
        up_vector=[0.0, 0.0, 1.0],
    )
    chord_pt, chord_dist = closest_point_on_segment_to_origin(p0, p1)
    assert used_cat is True
    # True lowest/closest point is [200, 0, 15.5], whereas straight chord gives [200, 0, 20.0] (4.5 m error!)
    assert abs(float(cat_pt[2]) - 15.5) < 0.05
    assert abs(float(chord_pt[2]) - 20.0) < 1e-6
    assert cat_dist < chord_dist - 0.30

    # Multi-wire aggregation across 3 parallel phases ranks closest hazard first
    row_3ph = {
        "status": PLAYGROUND_STATUS_MEASURED,
        "ego_motion_compensated": True,
        "tracks": [
            {
                "track_id": "pw-0001",
                "status": PLAYGROUND_STATUS_MEASURED,
                "measured_segment_m": [[140.0, -25.0, 10.0], [140.0, 25.0, 10.0]],
                "center_m": [140.0, 0.0, 10.0],
                "direction": [0.0, 1.0, 0.0],
                "conf95_perp_m": 0.4,
            },
            {
                "track_id": "pw-0002",
                "status": PLAYGROUND_STATUS_MEASURED,
                "measured_segment_m": [[85.0, -25.0, 10.0], [85.0, 25.0, 10.0]],
                "center_m": [85.0, 0.0, 10.0],
                "direction": [0.0, 1.0, 0.0],
                "conf95_perp_m": 0.4,
            },
        ],
        "tentative_tracks": [
            {
                "track_id": "pw-0003",
                "status": "TENTATIVE",
                "measured_segment_m": [[220.0, -25.0, 10.0], [220.0, 25.0, 10.0]],
                "center_m": [220.0, 0.0, 10.0],
                "direction": [0.0, 1.0, 0.0],
            },
        ],
    }
    adv = summarize_multi_wire_avoidance(
        row_3ph,
        aircraft_velocity_sensor_mps=(35.0, 0.0, 0.0),
        airborne_cfg=load_airborne_wire_config().effective_airborne,
    )
    assert adv["readiness_label"] == AVOIDANCE_READINESS_LABEL
    assert adv["wire_count"] == 3
    assert adv["tentative_wire_count"] == 1
    assert adv["primary_hazard"]["track_id"] == "pw-0002"
    assert adv["alert_level"] == ALERT_WARNING

    # BIT UNOBSERVABLE strictly forbids CLEAR even when 0 wires are tracked!
    adv_unobs = summarize_multi_wire_avoidance(
        {"status": "NO_TARGET", "tracks": []},
        system_health={"health_state": HEALTH_STATE_UNOBSERVABLE, "fault_codes": [FAULT_STREAM_DROPOUT]},
        airborne_cfg=load_airborne_wire_config().effective_airborne,
    )
    assert adv_unobs["alert_level"] == ALERT_UNOBSERVABLE
    assert adv_unobs["alert_level"] != ALERT_CLEAR


def test_airborne_health_monitor_fault_injection_and_recovery():
    """G2: BIT monitor catches dropout, rollback, time jump, Grade-C, extrinsic, near clutter, and recovers."""
    ab_cfg = load_airborne_wire_config().effective_airborne
    mon = AirborneHealthMonitor(ab_cfg)
    pts_clean = np.array([[220.0, 0.0, 10.0], [220.0, 5.0, 10.0]], dtype=np.float64)

    # Normal Grade-A frames -> HEALTHY
    h0 = mon.update(frame_index=0, time_s=0.0, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    h1 = mon.update(frame_index=1, time_s=0.1, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h0["health_state"] == HEALTH_STATE_HEALTHY
    assert h1["health_state"] == HEALTH_STATE_HEALTHY

    # Modest frame gap (0.42 s > 0.35 s, < 0.60 s) -> DEGRADED
    h_gap = mon.update(frame_index=2, time_s=0.52, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_gap["health_state"] == HEALTH_STATE_DEGRADED
    assert FAULT_FRAME_GAP_DEGRADED in h_gap["fault_codes"]

    # Stream dropout (0.8 s > 0.60 s) -> UNOBSERVABLE
    h_drop = mon.update(frame_index=3, time_s=1.32, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_drop["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_STREAM_DROPOUT in h_drop["fault_codes"]

    # Timestamp rollback -> UNOBSERVABLE
    h_rb = mon.update(frame_index=4, time_s=1.20, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_rb["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_TIMESTAMP_ROLLBACK in h_rb["fault_codes"]

    # Timestamp jump -> UNOBSERVABLE (stream dropout + timestamp jump)
    h_jmp = mon.update(frame_index=5, time_s=3.50, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_jmp["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_TIMESTAMP_JUMP in h_jmp["fault_codes"]

    # Grade-C / uncalibrated extrinsic -> UNOBSERVABLE
    h_gc = mon.update(frame_index=6, time_s=3.60, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_UNOBS_TIME, ego_motion_compensated=False)
    assert h_gc["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_EGO_TIME_GRADE_DEGRADED in h_gc["fault_codes"]

    h_ex = mon.update(frame_index=7, time_s=3.70, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_UNOBS_EXTRINSIC, ego_motion_compensated=False)
    assert h_ex["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_EGO_EXTRINSIC_INVALID in h_ex["fault_codes"]

    # Near-range rain/fog occlusion (>1800 pts within 15 m, >65% ratio) -> UNOBSERVABLE
    dense_rain = np.column_stack([
        np.full(2000, 9.0),
        np.linspace(-3.0, 3.0, 2000),
        np.linspace(-2.0, 2.0, 2000),
    ])
    h_rain = mon.update(frame_index=8, time_s=3.80, points_xyz=dense_rain, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_rain["health_state"] == HEALTH_STATE_UNOBSERVABLE
    assert FAULT_NEAR_RANGE_OCCLUSION in h_rain["fault_codes"]

    # Recovery hysteresis: requires recovery_healthy_frames (2) consecutive clean frames
    h_r1 = mon.update(frame_index=9, time_s=3.90, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_r1["health_state"] == HEALTH_STATE_DEGRADED  # still recovering
    h_r2 = mon.update(frame_index=10, time_s=4.00, points_xyz=pts_clean, ego_motion_status=EGO_STATUS_COMPENSATED, ego_motion_compensated=True)
    assert h_r2["health_state"] == HEALTH_STATE_HEALTHY


def test_airborne_sil_key_scenarios_and_replay_bundle_roundtrip(tmp_path: Path):
    """G3: key SIL scenarios (S2 3-phase, S6 negative, S7 fault) & .na70bin bundle round-trip."""
    cfg = load_airborne_wire_config()

    # S2: 3-phase parallel HV corridor tracks >=2-3 concurrent wires >200 m
    sc2 = build_airborne_scenario("s2_35mps_260m_three_phase")
    res2 = run_airborne_scenario(sc2, cfg=cfg, intra_deskew=True, audit_prefix_causality=True)
    assert res2["summary"]["classification"] == AIRBORNE_SIM_CLASSIFICATION
    assert res2["summary"]["first_detect_range_m"] >= 200.0
    assert res2["summary"]["max_concurrent_tracks"] >= 2
    assert res2["summary"]["causality_violations"] == 0

    # Export standard offline replay bundle and read back via ReplayStreamReader
    bundle_dir = tmp_path / "s2_bundle"
    manifest = export_airborne_replay_bundle(sc2, bundle_dir, cfg=cfg)
    bin_file = Path(manifest["na70bin"])
    assert bin_file.is_file()
    assert Path(manifest["track_rows_json"]).is_file()
    assert Path(manifest["meta_json"]).is_file()
    assert manifest["summary"]["classification"] == AIRBORNE_SIM_CLASSIFICATION
    with ReplayStreamReader(bin_file) as reader:
        assert reader.is_mmap is True
        assert len(reader.frame_indices) == len(sc2.frames)
        assert reader.xyz_i.shape[0] == len(sc2.frames)
        assert reader.xyz_i.shape[2] == 4

    # S6: negative sky/mountain/bird/rain clutter has 0% false alarms
    sc6 = build_airborne_scenario("s6_negative_open_sky_clutter")
    res6 = run_airborne_scenario(sc6, cfg=cfg, intra_deskew=True)
    assert res6["summary"]["false_alarm_rate"] == 0.0

    # S7: fault injection 100% UNOBSERVABLE + 0 false locks + reacquired
    sc7 = build_airborne_scenario("s7_fault_injection_grade_c_dropout")
    res7 = run_airborne_scenario(sc7, cfg=cfg, intra_deskew=True)
    assert res7["summary"]["fault_unobservable_accuracy"] == 1.0
    assert res7["summary"]["fault_false_locks"] == 0
    assert res7["summary"]["post_recovery_reacquired"] is True


def test_airborne_web_api_and_udp_live_mode_smoke():
    """G4: WebUI /api/wire/playground/airborne/* endpoints & UDP live --mode airborne smoke."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    web_dir = Path(__file__).resolve().parents[1]
    if str(web_dir) not in sys.path:
        sys.path.insert(0, str(web_dir))
    from backend.wire_playground_api import create_wire_playground_router

    app = FastAPI()
    app.include_router(create_wire_playground_router(web_dir.parent))
    client = TestClient(app)

    r_list = client.get("/api/wire/playground/airborne/scenarios")
    assert r_list.status_code == 200
    body_list = r_list.json()
    assert body_list["classification"] == AIRBORNE_SIM_CLASSIFICATION
    assert body_list["readiness_label"] == AVOIDANCE_READINESS_LABEL
    assert len(body_list["scenarios"]) == len(AIRBORNE_SCENARIO_BUILDERS)

    r_404 = client.get("/api/wire/playground/airborne/scenarios/nonexistent/overview")
    assert r_404.status_code == 404

    r_ov = client.get("/api/wire/playground/airborne/scenarios/s1_cruise_240m_single/overview?intra_deskew=true")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["classification"] == AIRBORNE_SIM_CLASSIFICATION
    assert ov["frame_count"] > 20
    assert len(ov["timeline"]) >= 10

    r_fr = client.get("/api/wire/playground/airborne/scenarios/s1_cruise_240m_single/frame?frame=10&intra_deskew=true")
    assert r_fr.status_code == 200
    fr_body = r_fr.json()
    assert fr_body["row"]["is_causal"] is True
    assert fr_body["row"]["avoidance_advisory"]["readiness_label"] == AVOIDANCE_READINESS_LABEL
    assert fr_body["row"]["system_health"]["health_state"] == HEALTH_STATE_HEALTHY

    r_cl = client.get("/api/wire/playground/airborne/scenarios/s1_cruise_240m_single/cloud?end_frame=10&count=3")
    assert r_cl.status_code == 200
    assert r_cl.headers["x-classification"] == AIRBORNE_SIM_CLASSIFICATION
    pts_f32 = np.frombuffer(r_cl.content, dtype=np.float32)
    assert pts_f32.size % 4 == 0 and pts_f32.size > 0

    # UDP live server airborne preset smoke (no socket start needed)
    tools_live_dir = web_dir.parent / "tools" / "na70_live_web"
    if str(tools_live_dir) not in sys.path:
        sys.path.insert(0, str(tools_live_dir))
    import server as live_server

    srv = live_server.LiveWireServer(mode="airborne", http_host="127.0.0.1", http_port=0, udp_port=0)
    assert srv.mode == "airborne"
    assert srv.engine.background.ready is True
    assert srv.tracker_snapshot["mode"] == "airborne"
    assert srv.tracker_snapshot["readiness_label"] == AVOIDANCE_READINESS_LABEL
    snap_reset = srv.reset_background()
    assert snap_reset["background_ready"] is True
    assert snap_reset["transition"] == "OPEN_AIR_RESET"


def test_s01_vectorized_ground_ransac_and_czm_slope_vs_wire_protection():
    """S0.1: vectorized RANSAC & INS gravity-aligned CZM filter sloped terrain with zero wire deletion."""
    rng = np.random.default_rng(20261130)

    # 1. Vectorized single-plane ground RANSAC on slightly tilted ground + elevated clutter
    gx = rng.uniform(12.0, 85.0, size=900)
    gy = rng.uniform(-25.0, 25.0, size=900)
    gz = -1.6 + 0.03 * gx - 0.02 * gy + rng.normal(0.0, 0.04, size=900)
    g_pts = np.column_stack([gx, gy, gz])
    clutter = np.column_stack([rng.uniform(20.0, 70.0, size=80), rng.uniform(-10.0, 10.0, size=80), rng.uniform(2.0, 8.0, size=80)])
    gm = fit_candidate_ground(np.vstack([g_pts, clutter]), PlaygroundGroundConfig(enabled=True))
    assert gm.status == GROUND_RELIABLE
    assert gm.normal is not None and gm.normal[2] > 0.99

    # 2. Ground playground config keeps czm_enabled=False and bit-exact SHA-256
    pg_cfg = load_playground_wire_config()
    assert pg_cfg.ground.czm_enabled is False
    assert pg_cfg.sha256() == "8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed"

    # 3. Gravity-aligned CZM with 10 deg aircraft nose-down pitch over sloped mountain + ridge + suspended wire
    ab_cfg = load_airborne_wire_config()
    assert ab_cfg.ground.czm_enabled is True
    R_ws = _rot_y(math.radians(10.0))
    up_sensor = R_ws.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Sloped hillside (x in [168, 255], y in [-85, 85]) + gentle ridge step in world frame
    tx = rng.uniform(168.0, 255.0, size=900)
    ty = rng.uniform(-85.0, 85.0, size=900)
    tz = -22.0 + 0.14 * (tx - 168.0) + 0.05 * np.abs(ty) + rng.normal(0.0, 0.35, size=900)
    terrain_w = np.column_stack([tx, ty, tz])

    # Suspended single overhead wire 18+ m above the hillside
    wy = np.linspace(-35.0, 35.0, 40)
    wx = np.full_like(wy, 210.0)
    wz = 12.0 - 2.0 * (1.0 - (wy / 35.0) ** 2)
    wire_w = np.column_stack([wx, wy, wz])

    all_sensor = np.vstack([terrain_w, wire_w]) @ R_ws
    czm = fit_concentric_zone_ground(all_sensor, ab_cfg.ground, up_vector=up_sensor)
    assert czm.status == GROUND_CZM_RELIABLE
    assert len(czm.zones) >= 2

    keep_mask = czm.non_terrain_mask(all_sensor)
    terrain_filtered_ratio = float(np.mean(~keep_mask[: len(terrain_w)]))
    wire_kept_ratio = float(np.mean(keep_mask[len(terrain_w) :]))
    assert terrain_filtered_ratio >= 0.75, f"Expected >=75% sloped terrain filtered, got {terrain_filtered_ratio:.2%}"
    assert wire_kept_ratio == 1.0, f"Suspended wire must have 0% false deletion, got {wire_kept_ratio:.2%}"

    # 4. Isolated 3-phase parallel wires (3.5 m spacing) with NO ground below must NEVER form a terrain patch
    phases = []
    for x0 in (240.0, 243.5, 247.0):
        py = np.linspace(-36.0, 36.0, 45)
        phases.append(np.column_stack([np.full_like(py, x0), py, np.full_like(py, 6.0)]))
    three_phase_pts = np.vstack(phases)
    czm_3ph = fit_concentric_zone_ground(three_phase_pts, ab_cfg.ground, up_vector=[0.0, 0.0, 1.0])
    assert czm_3ph.is_usable is False
    assert bool(np.all(czm_3ph.non_terrain_mask(three_phase_pts))) is True


def test_s02_two_stage_catenary_corridor_large_sag_and_tower_clutter():
    """S0.2: two-stage catenary recollection recovers 4.5 m sag accurately & rejects attached pylons."""
    rng = np.random.default_rng(20261131)
    ab_cfg = load_airborne_wire_config()
    assert ab_cfg.refine.catenary_two_stage_enabled is True

    # 90 m span wire with true 4.5 m sag + two vertical transmission pylons + low canopy points
    u = np.linspace(0.0, 1.0, 48)
    wy = -45.0 + 90.0 * u
    wx = np.full_like(wy, 220.0) + rng.normal(0.0, 0.04, size=len(u))
    wz = 24.0 - 4.0 * u * (1.0 - u) * 4.5 + rng.normal(0.0, 0.04, size=len(u))
    wire_pts = np.column_stack([wx, wy, wz])

    pylon_l = np.column_stack([
        rng.uniform(218.5, 221.5, size=60),
        rng.uniform(-48.5, -45.5, size=60),
        rng.uniform(-10.0, 26.0, size=60),
    ])
    pylon_r = np.column_stack([
        rng.uniform(218.5, 221.5, size=60),
        rng.uniform(45.5, 48.5, size=60),
        rng.uniform(-10.0, 26.0, size=60),
    ])
    fg_xyz = np.vstack([wire_pts, pylon_l, pylon_r])

    # 1) Pure 4.5 m large-sag cross-valley wire recovers exact sag [4.25, 4.75] m
    res_clean = fit_two_stage_catenary_corridor(
        wire_pts,
        coarse_point=np.array([220.0, 0.0, 20.8], dtype=np.float64),
        coarse_direction=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        cfg=ab_cfg.refine,
        up_vector=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        axis_expand_half_len_m=48.0,
        body_max_gap_m=18.0,
        strip_vertical_columns=True,
    )
    assert res_clean is not None
    assert res_clean.catenary.used_catenary is True
    assert 4.25 <= res_clean.catenary.catenary_sag_m <= 4.75
    assert res_clean.catenary.catenary_rms_m < 0.10

    # 2) Same wire with attached vertical steel pylons strips pylons with 0 pylon inliers and exact curvature/apex
    res = fit_two_stage_catenary_corridor(
        fg_xyz,
        coarse_point=np.array([220.0, 0.0, 20.8], dtype=np.float64),
        coarse_direction=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        cfg=ab_cfg.refine,
        up_vector=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        axis_expand_half_len_m=48.0,
        body_max_gap_m=18.0,
        strip_vertical_columns=True,
    )
    assert res is not None
    assert res.catenary.used_catenary is True
    assert res.catenary.catenary_coeffs is not None
    assert abs(res.catenary.catenary_coeffs[0] - (4.0 * 4.5 / (90.0 ** 2))) < 2.5e-4
    assert res.catenary.catenary_apex_m is not None and abs(res.catenary.catenary_apex_m[2] - 19.5) < 0.15
    assert res.catenary.catenary_rms_m < 0.12
    # Must not ingest pylon points (indices >= len(wire_pts))
    assert int(np.count_nonzero(res.inlier_indices >= len(wire_pts))) == 0


def test_s03_3d_cpa_tcpa_flyover_and_turning_cutin():
    """S0.3: 3D trajectory CPA/TCPA separates direct conflict, 35 m safe flyover, and 12 deg/s turn cut-in."""
    ab_cfg = load_airborne_wire_config().effective_airborne
    safety_r = ab_cfg.safety_margin_m + 0.5

    # 1. Direct head-on threat at x=120 m, z=0 m
    row_direct = {
        "status": PLAYGROUND_STATUS_MEASURED,
        "ego_motion_compensated": True,
        "tracks": [{
            "track_id": "pw-direct",
            "status": PLAYGROUND_STATUS_MEASURED,
            "measured_segment_m": [[120.0, -35.0, 0.0], [120.0, 35.0, 0.0]],
            "center_m": [120.0, 0.0, 0.0],
            "direction": [0.0, 1.0, 0.0],
            "conf95_perp_m": 0.4,
        }],
    }
    adv_direct = summarize_multi_wire_avoidance(
        row_direct,
        aircraft_velocity_sensor_mps=(30.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_direct["conflict_geometry"] == CONFLICT_DIRECT
    assert adv_direct["cpa_miss_distance_m"] < 0.5
    assert 3.8 <= adv_direct["tcpa_s"] <= 4.2
    assert adv_direct["alert_level"] in (ALERT_CAUTION, ALERT_WARNING)

    # 2. Safe flyover: wire 35 m below aircraft at x=85 m (old radial TTC = 2.6 s would false-WARNING!)
    row_flyover = {
        "status": PLAYGROUND_STATUS_MEASURED,
        "ego_motion_compensated": True,
        "tracks": [{
            "track_id": "pw-flyover",
            "status": PLAYGROUND_STATUS_MEASURED,
            "measured_segment_m": [[85.0, -35.0, -35.0], [85.0, 35.0, -35.0]],
            "center_m": [85.0, 0.0, -35.0],
            "direction": [0.0, 1.0, 0.0],
            "conf95_perp_m": 0.4,
        }],
    }
    adv_fly = summarize_multi_wire_avoidance(
        row_flyover,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_fly["conflict_geometry"] == CONFLICT_SAFE_PASS_BY
    assert adv_fly["flyover_vertical_clearance_m"] is not None and adv_fly["flyover_vertical_clearance_m"] >= 34.0
    assert adv_fly["conservative_cpa_clearance_m"] > 15.0
    assert adv_fly["alert_level"] == ALERT_ADVISORY

    # 3. 12 deg/s turning cut-in from offset safe parallel corridor
    row_turn = {
        "status": PLAYGROUND_STATUS_MEASURED,
        "ego_motion_compensated": True,
        "tracks": [{
            "track_id": "pw-turn",
            "status": PLAYGROUND_STATUS_MEASURED,
            "measured_segment_m": [[88.0, 36.0, 0.0], [168.0, 72.0, 0.0]],
            "center_m": [128.0, 54.0, 0.0],
            "direction": [0.9119, 0.4104, 0.0],
            "conf95_perp_m": 0.4,
        }],
    }
    adv_straight = summarize_multi_wire_avoidance(
        row_turn,
        aircraft_velocity_sensor_mps=(25.0, 0.0, 0.0),
        aircraft_angular_rate_sensor_radps=(0.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_straight["conflict_geometry"] == CONFLICT_SAFE_PASS_BY
    assert adv_straight["alert_level"] == ALERT_ADVISORY

    adv_turning = summarize_multi_wire_avoidance(
        row_turn,
        aircraft_velocity_sensor_mps=(25.0, 0.0, 0.0),
        aircraft_angular_rate_sensor_radps=(0.0, 0.0, math.radians(12.0)),
        airborne_cfg=ab_cfg,
    )
    assert adv_turning["conflict_geometry"] == CONFLICT_TURN_CUT_IN
    assert adv_turning["conservative_cpa_clearance_m"] <= 0.0
    assert adv_turning["alert_level"] in (ALERT_CAUTION, ALERT_WARNING)

    # 4. Receding wire behind velocity vector
    cpa_rec = compute_wire_cpa_tcpa(
        np.array([[100.0, -20.0, 0.0], [100.0, 20.0, 0.0]], dtype=np.float64),
        v_own_sensor_mps=np.array([-20.0, 0.0, 0.0], dtype=np.float64),
        r_eff_m=safety_r,
    )
    assert cpa_rec["conflict_geometry"] == CONFLICT_RECEDING_CLEAR


def test_s04_extreme_sil_matrix_s9_to_s12_and_causality():
    """S0.4: S9-S12 extreme SIL scenarios pass all hard acceptance & zero-causality-violation checks."""
    cfg = load_airborne_wire_config()

    res9 = run_airborne_scenario(build_airborne_scenario("s9_ultra_sparse_240m_risley"), cfg=cfg, audit_prefix_causality=True)
    assert res9["summary"]["first_detect_range_m"] >= 200.0
    assert res9["summary"]["active_updates"] >= 12
    assert res9["summary"]["causality_violations"] == 0

    res10 = run_airborne_scenario(build_airborne_scenario("s10_safe_flyover_35m_clearance"), cfg=cfg, audit_prefix_causality=True)
    assert res10["summary"]["first_detect_range_m"] >= 200.0
    assert res10["summary"]["warning_updates"] == 0
    assert res10["summary"]["safe_pass_by_updates"] >= 5
    assert res10["summary"]["causality_violations"] == 0

    res11 = run_airborne_scenario(build_airborne_scenario("s11_turning_cutin_12dps"), cfg=cfg, audit_prefix_causality=True)
    assert res11["summary"]["safe_pass_by_updates"] >= 2
    assert res11["summary"]["turn_cutin_updates"] >= 3
    assert res11["summary"]["caution_or_warning_updates"] >= 5
    assert res11["summary"]["causality_violations"] == 0

    res12 = run_airborne_scenario(build_airborne_scenario("s12_double_layer_crossing_wires"), cfg=cfg, audit_prefix_causality=True)
    assert res12["summary"]["first_detect_range_m"] >= 200.0
    assert res12["summary"]["max_concurrent_tracks"] >= 2
    assert res12["summary"]["concurrent_ge2_updates"] >= 6
    assert res12["summary"]["crosstalk_frames"] == 0
    assert res12["summary"]["causality_violations"] == 0


def test_p02_cpa_vertical_threshold_pass_geometries_and_single_multi_parity():
    """P0.2: enforce flyover_min_vertical_clearance_m, separate lateral/overhead/underpass, match single & multi APIs."""
    from dataclasses import replace
    from na70_core.wire import (
        MOTION_MODEL_VALID,
        PASS_GEOM_LATERAL,
        PASS_GEOM_OVERHEAD,
        PASS_GEOM_UNDERPASS,
    )

    ab_base = load_airborne_wire_config().effective_airborne
    ab_strict_vert = replace(ab_base, flyover_min_vertical_clearance_m=40.0)

    def _make_row(seg):
        c = [0.5 * (seg[0][i] + seg[1][i]) for i in range(3)]
        trk = {
            "track_id": "pw-geom",
            "status": PLAYGROUND_STATUS_MEASURED,
            "measured_segment_m": seg,
            "center_m": c,
            "direction": [0.0, 1.0, 0.0],
            "conf95_perp_m": 0.4,
        }
        return {
            **trk,
            "ego_motion_compensated": True,
            "ego_motion_status": EGO_STATUS_COMPENSATED,
            "tracks": [trk],
        }

    # 1. Exact same 35 m overhead geometry, varying ONLY flyover_min_vertical_clearance_m (20 m vs 40 m)
    row_over = _make_row([[85.0, -35.0, -35.0], [85.0, 35.0, -35.0]])
    m_allow = summarize_multi_wire_avoidance(row_over, aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0), airborne_cfg=ab_base)
    s_allow = summarize_wire_avoidance(
        row_over,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_base,
        safety_margin_m=ab_base.safety_margin_m,
        flyover_safe_margin_m=ab_base.flyover_safe_margin_m,
        flyover_min_vertical_clearance_m=ab_base.flyover_min_vertical_clearance_m,
    )
    assert m_allow["pass_geometry"] == PASS_GEOM_OVERHEAD
    assert m_allow["safe_downgrade_allowed"] is True
    assert m_allow["conflict_geometry"] == CONFLICT_SAFE_PASS_BY
    assert m_allow["alert_level"] == ALERT_ADVISORY
    for key in ("alert_level", "conflict_geometry", "pass_geometry", "safe_downgrade_allowed", "motion_model_validity"):
        assert s_allow[key] == m_allow[key]

    m_block = summarize_multi_wire_avoidance(row_over, aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0), airborne_cfg=ab_strict_vert)
    s_block = summarize_wire_avoidance(
        row_over,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_strict_vert,
        safety_margin_m=ab_strict_vert.safety_margin_m,
        flyover_safe_margin_m=ab_strict_vert.flyover_safe_margin_m,
        flyover_min_vertical_clearance_m=ab_strict_vert.flyover_min_vertical_clearance_m,
    )
    assert m_block["pass_geometry"] == PASS_GEOM_OVERHEAD
    assert m_block["safe_downgrade_allowed"] is False
    assert m_block["conflict_geometry"] == CONFLICT_DIRECT
    assert m_block["alert_level"] == ALERT_WARNING
    for key in ("alert_level", "conflict_geometry", "pass_geometry", "safe_downgrade_allowed", "motion_model_validity"):
        assert s_block[key] == m_block[key]

    # 2. Underpass (aircraft 35 m BELOW overhead wire) must NEVER downgrade to SAFE_PASS_BY / ADVISORY
    row_under = _make_row([[85.0, -35.0, 35.0], [85.0, 35.0, 35.0]])
    m_under = summarize_multi_wire_avoidance(row_under, aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0), airborne_cfg=ab_base)
    s_under = summarize_wire_avoidance(
        row_under,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_base,
        safety_margin_m=ab_base.safety_margin_m,
        flyover_safe_margin_m=ab_base.flyover_safe_margin_m,
        flyover_min_vertical_clearance_m=ab_base.flyover_min_vertical_clearance_m,
    )
    assert m_under["pass_geometry"] == PASS_GEOM_UNDERPASS
    assert m_under["safe_downgrade_allowed"] is False
    assert m_under["conflict_geometry"] == CONFLICT_DIRECT
    assert m_under["alert_level"] == ALERT_WARNING
    for key in ("alert_level", "conflict_geometry", "pass_geometry", "safe_downgrade_allowed", "motion_model_validity"):
        assert s_under[key] == m_under[key]

    # 3. Genuine lateral bypass (36 m horizontal offset at z=0) remains safe even with strict vertical threshold
    row_lat = _make_row([[88.0, 36.0, 0.0], [168.0, 72.0, 0.0]])
    m_lat = summarize_multi_wire_avoidance(row_lat, aircraft_velocity_sensor_mps=(25.0, 0.0, 0.0), airborne_cfg=ab_strict_vert)
    s_lat = summarize_wire_avoidance(
        row_lat,
        aircraft_velocity_sensor_mps=(25.0, 0.0, 0.0),
        airborne_cfg=ab_strict_vert,
        safety_margin_m=ab_strict_vert.safety_margin_m,
        flyover_safe_margin_m=ab_strict_vert.flyover_safe_margin_m,
        flyover_min_vertical_clearance_m=ab_strict_vert.flyover_min_vertical_clearance_m,
    )
    assert m_lat["pass_geometry"] == PASS_GEOM_LATERAL
    assert m_lat["motion_model_validity"] == MOTION_MODEL_VALID
    assert m_lat["safe_downgrade_allowed"] is True
    assert m_lat["conflict_geometry"] == CONFLICT_SAFE_PASS_BY
    assert m_lat["alert_level"] == ALERT_ADVISORY
    for key in ("alert_level", "conflict_geometry", "pass_geometry", "safe_downgrade_allowed", "motion_model_validity"):
        assert s_lat[key] == m_lat[key]


def test_p03_cpa_forbids_downgrade_outside_motion_model_assumptions():
    """P0.3: pull-up, push-over, long lookahead / growing uncertainty, and untrusted motion never downgrade alerts."""
    from na70_core.wire import (
        MOTION_MODEL_LONG_HORIZON,
        MOTION_MODEL_UNMODELED_ROTATION,
        MOTION_MODEL_UNTRUSTED,
    )

    ab_cfg = load_airborne_wire_config().effective_airborne
    base_trk = {
        "track_id": "pw-adv",
        "status": PLAYGROUND_STATUS_MEASURED,
        "measured_segment_m": [[85.0, -35.0, -35.0], [85.0, 35.0, -35.0]],
        "center_m": [85.0, 0.0, -35.0],
        "direction": [0.0, 1.0, 0.0],
        "conf95_perp_m": 0.4,
        "velocity_mps": [-28.0, 0.0, 0.0],
    }
    row_ok = {
        **base_trk,
        "ego_motion_compensated": True,
        "ego_motion_status": EGO_STATUS_COMPENSATED,
        "tracks": [base_trk],
    }

    # 1. Push-over (pitch-down) & pull-up (pitch-up): body pitch rate is NOT flight-path pitch rate -> forbid downgrade
    for omega in ((0.0, 0.15, 0.0), (0.0, -0.15, 0.0), (0.15, 0.0, 0.0)):
        adv = summarize_multi_wire_avoidance(
            row_ok,
            aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
            aircraft_angular_rate_sensor_radps=omega,
            airborne_cfg=ab_cfg,
        )
        assert adv["motion_model_validity"] == MOTION_MODEL_UNMODELED_ROTATION
        assert adv["safe_downgrade_allowed"] is False
        assert adv["conflict_geometry"] == CONFLICT_DIRECT
        assert adv["alert_level"] == ALERT_WARNING

    # 2. Growing IMM uncertainty envelope over lookahead tau: t=0 looks clear (0.4 m), but at tau~3.9 s envelope breaches
    growing_trk = {
        **base_trk,
        "measured_segment_m": [[105.0, -35.0, -35.0], [105.0, 35.0, -35.0]],
        "center_m": [105.0, 0.0, -35.0],
        "conf95_perp_m": 1.0,
        "forecast_multistep": [
            {"horizon_s": 0.5, "conf95_perp_m": 2.0},
            {"horizon_s": 1.0, "conf95_perp_m": 4.5},
            {"horizon_s": 2.0, "conf95_perp_m": 10.0},
        ],
    }
    row_grow = {
        **growing_trk,
        "ego_motion_compensated": True,
        "ego_motion_status": EGO_STATUS_COMPENSATED,
        "tracks": [growing_trk],
    }
    adv_grow = summarize_multi_wire_avoidance(
        row_grow,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_grow["cpa_effective_envelope_m"] > 30.0
    assert adv_grow["conservative_cpa_clearance_m"] <= 5.0
    assert adv_grow["safe_downgrade_allowed"] is False
    assert adv_grow["alert_level"] in (ALERT_CAUTION, ALERT_WARNING)

    # 3. Long lookahead beyond trusted model horizon (tcpa = 10.5 s > 8.0 s) -> forbid downgrade
    adv_long = summarize_multi_wire_avoidance(
        row_ok,
        aircraft_velocity_sensor_mps=(8.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_long["tcpa_s"] > 8.0
    assert adv_long["motion_model_validity"] == MOTION_MODEL_LONG_HORIZON
    assert adv_long["safe_downgrade_allowed"] is False
    assert adv_long["alert_level"] == ALERT_WARNING

    # 4. Missing ownship velocity (falling back to tracker -v_trk) OR unverified ego motion -> forbid downgrade
    adv_no_vel = summarize_multi_wire_avoidance(
        row_ok,
        aircraft_velocity_sensor_mps=None,
        airborne_cfg=ab_cfg,
    )
    assert adv_no_vel["motion_model_validity"] == MOTION_MODEL_UNTRUSTED
    assert adv_no_vel["safe_downgrade_allowed"] is False
    assert adv_no_vel["alert_level"] == ALERT_WARNING

    row_unverified = {
        **base_trk,
        "ego_motion_compensated": False,
        "ego_motion_status": EGO_STATUS_UNOBS_TIME,
        "tracks": [base_trk],
    }
    adv_unver = summarize_multi_wire_avoidance(
        row_unverified,
        aircraft_velocity_sensor_mps=(28.0, 0.0, 0.0),
        airborne_cfg=ab_cfg,
    )
    assert adv_unver["motion_model_validity"] == MOTION_MODEL_UNTRUSTED
    assert adv_unver["safe_downgrade_allowed"] is False
    assert adv_unver["alert_level"] == ALERT_WARNING


def test_p04_czm_sparse_points_attitude_invariance_and_imm_cache_key_safety():
    """P0.4 & IMM cache: <250 sparse terrain/wire CZM is attitude-invariant; IMM F/Q cache ignores id() reuse."""
    import gc
    from na70_core.wire.imm_predictor import (
        IMMConfig,
        _FQ_FORECAST_SCALARS_CACHE,
        _FQ_TRIPLE_CACHE,
        _assemble_11d_fq_triple,
        _get_forecast_scalars_triple,
    )

    rng = np.random.default_rng(20261202)
    ab_cfg = load_airborne_wire_config()

    # Sparse sloped terrain patch (< 250 points total) cleanly inside central sector [-7, +7] deg & ring [90, 160] m
    tx = rng.uniform(105.0, 145.0, size=180)
    ty = rng.uniform(-10.0, 10.0, size=180)
    tz = -18.0 + 0.14 * (tx - 105.0) + rng.normal(0.0, 0.10, size=180)
    terrain_w = np.column_stack([tx, ty, tz])

    # Suspended wire negative (< 250 points total)
    wy = np.linspace(-25.0, 25.0, 70)
    wire_w = np.column_stack([np.full_like(wy, 120.0), wy, np.full_like(wy, 14.0)])

    def _rot_x(rad: float) -> np.ndarray:
        c, s = math.cos(rad), math.sin(rad)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    # Include steep nose-down pitch + combined pitch/roll where raw sensor-X span shrinks below min_horiz before leveling
    attitudes = [
        ("level", np.eye(3, dtype=np.float64), True),
        ("pitch_30", _rot_y(math.radians(30.0)), True),
        ("pitch_plus_78", _rot_y(math.radians(78.0)), True),
        ("pitch_roll", _rot_y(math.radians(-22.0)) @ _rot_x(math.radians(18.0)), False),
    ]
    saw_short_raw_x = False
    ref_terr_mask = None
    for name, R_ws, expect_exact in attitudes:
        up_s = R_ws.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pts_terr_s = terrain_w @ R_ws
        pts_wire_s = wire_w @ R_ws
        if float(pts_terr_s[:, 0].max() - pts_terr_s[:, 0].min()) < ab_cfg.ground.czm_min_horizontal_extent_m:
            saw_short_raw_x = True

        czm_t, keep_t = fit_concentric_zone_ground(pts_terr_s, ab_cfg.ground, up_vector=up_s, return_keep_mask=True)
        assert czm_t.is_usable is True, f"Expected usable CZM for attitude={name}"
        assert float(np.mean(~keep_t)) >= 0.85
        if ref_terr_mask is None:
            ref_terr_mask = keep_t
        elif expect_exact:
            assert bool(np.array_equal(keep_t, ref_terr_mask)), f"Pure pitch {name} must produce exact mask"
        else:
            # Combined pitch+roll introduces small SO(3) yaw holonomy across sector edge; core terrain remains consistent
            assert float(np.mean(keep_t == ref_terr_mask)) >= 0.85

        czm_w, keep_w = fit_concentric_zone_ground(pts_wire_s, ab_cfg.ground, up_vector=up_s, return_keep_mask=True)
        assert czm_w.is_usable is False
        assert bool(np.all(keep_w)) is True
    assert saw_short_raw_x is True, "Test must cover attitude where raw sensor-X span < min_horiz before leveling"

    # IMM F/Q global cache must be keyed by config values, never raw object id()
    _FQ_TRIPLE_CACHE.clear()
    _FQ_FORECAST_SCALARS_CACHE.clear()
    cfg_a = IMMConfig(static_vel_damp_rate=2.0, cv_q_accel_mps2=0.10, singer_sigma_a_mps2=1.0)
    fq_a_cold = _assemble_11d_fq_triple(0.5, cfg_a)
    sc_a_cold = _get_forecast_scalars_triple(0.5, cfg_a)
    del cfg_a
    gc.collect()

    # Allocate many configs with different values to exercise potential id() reuse
    for k in range(20):
        cfg_b = IMMConfig(
            static_vel_damp_rate=9.0 + 0.1 * k,
            cv_q_accel_mps2=0.80 + 0.05 * k,
            singer_sigma_a_mps2=5.0 + 0.2 * k,
        )
        fq_b_warm = _assemble_11d_fq_triple(0.5, cfg_b)
        sc_b_warm = _get_forecast_scalars_triple(0.5, cfg_b)
        # Clear and recompute cold to assert exact equivalence
        _FQ_TRIPLE_CACHE.clear()
        _FQ_FORECAST_SCALARS_CACHE.clear()
        fq_b_cold = _assemble_11d_fq_triple(0.5, cfg_b)
        sc_b_cold = _get_forecast_scalars_triple(0.5, cfg_b)
        assert not np.allclose(fq_b_warm[0][0], fq_a_cold[0][0])
        for m in range(3):
            assert np.array_equal(fq_b_warm[m][0], fq_b_cold[m][0])
            assert np.array_equal(fq_b_warm[m][1], fq_b_cold[m][1])
            assert np.array_equal(sc_b_warm[m][5], sc_b_cold[m][5])
            assert sc_b_warm[m][:5] == sc_b_cold[m][:5]
            assert sc_b_warm[m][6] == sc_b_cold[m][6]
