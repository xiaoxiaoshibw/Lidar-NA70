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

from na70_core.wire import (
    AVOIDANCE_READINESS_LABEL,
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_UNOBS_EXTRINSIC,
    EGO_STATUS_UNOBS_TIME,
    EgoPoseSample,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    closest_point_on_segment_to_origin,
    load_airborne_wire_config,
    load_playground_wire_config,
    summarize_wire_avoidance,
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

    assert pg_cfg.sha256() == "56601def59c9e0c4502c16da0626b5b60e8ba428d817d7470cb65a801cb04f44"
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
