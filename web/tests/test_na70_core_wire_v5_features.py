"""SYNTHETIC unit and end-to-end tests for v5 core upgrades, ego-motion contract, sag, and ROS2 bridge."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

from na70_core.wire import (
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_FIXED,
    EGO_STATUS_UNOBS_BUDGET,
    EGO_STATUS_UNOBS_EXTRINSIC,
    EGO_STATUS_UNOBS_PARTIAL,
    EGO_STATUS_UNOBS_POSE,
    EGO_STATUS_UNOBS_TIME,
    EgoPoseSample,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V4,
    build_playground_scenario,
    load_playground_wire_config,
    transform_points_between_poses,
    validate_ego_pose_sample,
    validate_playground_wire_config_dict,
)
from na70_core.wire.background import _fast_unique_int64
from na70_core.wire.holder_separation import _connected_components


def test_v5_config_schema_compatibility_and_ego_motion_validation():
    cfg = load_playground_wire_config()
    assert cfg.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG
    assert cfg.deskew.sharpening_max_rms_m == pytest.approx(0.12)
    assert cfg.ego_motion.enabled is True
    assert cfg.ego_motion.max_sync_error_s == pytest.approx(0.005)

    # Backward compatibility with v4 config dictionaries
    d_v4 = cfg.to_dict()
    d_v4["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V4
    d_v4.pop("ego_motion", None)
    for k in ("sharpening_rms_ratio", "sharpening_max_rms_m", "sharpening_min_span_m", "sharpening_min_bins"):
        d_v4["deskew"].pop(k, None)
    loaded_v4 = validate_playground_wire_config_dict(d_v4)
    assert loaded_v4.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG_V4

    # Reject invalid v5 thresholds
    bad = cfg.to_dict()
    bad["ego_motion"]["max_sync_error_s"] = 0.0
    with pytest.raises(ValueError, match="ego_motion.max_sync_error_s"):
        validate_playground_wire_config_dict(bad)

    bad2 = cfg.to_dict()
    bad2["deskew"]["sharpening_rms_ratio"] = 1.5
    with pytest.raises(ValueError, match="deskew.sharpening_rms_ratio"):
        validate_playground_wire_config_dict(bad2)


def test_fast_unique_and_connected_components_equivalence():
    rng = np.random.default_rng(77)
    for n in (0, 1, 10, 500, 10_000):
        arr = rng.integers(-5000, 5000, size=n, dtype=np.int64)
        assert np.array_equal(_fast_unique_int64(arr), np.unique(arr))

    # Small (n=24), medium (n=60), and large (n=150) 2-cluster point sets
    for per_cluster in (12, 30, 75):
        c1 = rng.normal([0.0, 0.0, 0.0], 0.08, size=(per_cluster, 3))
        c2 = rng.normal([5.0, 0.0, 0.0], 0.08, size=(per_cluster, 3))
        pts = np.vstack([c1, c2])
        comps = _connected_components(pts, radius_m=0.45)
        sizes = sorted(len(c) for c in comps)
        assert sizes == [per_cluster, per_cluster]


def test_sagging_catenary_wire_detected_and_reports_accurate_sag():
    """SYNTHETIC: suspended 10 m wire at 50 m with 0.22 m parabolic sag + 2 holders."""
    seq = build_playground_scenario("sagging_catenary_wire_50m")
    cfg = load_playground_wire_config(overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}})
    eng = PlaygroundWireEngine(cfg)
    measured = []
    for idx, (t_s, pts) in enumerate(zip(seq.times_s, seq.frames)):
        row = eng.ingest_frame(idx, t_s, pts)
        if row is not None and row["status"] == PLAYGROUND_STATUS_MEASURED:
            measured.append(row)
    assert len(measured) >= seq.expect["min_measured_updates"]
    sags = [float(r["sag_amplitude_m"]) for r in measured if r.get("sag_amplitude_m") is not None]
    assert len(sags) >= seq.expect["min_measured_updates"]
    med_sag = float(np.median(sags))
    assert seq.expect["min_sag_m"] <= med_sag <= seq.expect["max_sag_m"]
    assert all(r["ego_motion_status"] == EGO_STATUS_FIXED for r in measured)
    assert all(r["ego_motion_compensated"] is False for r in measured)


def test_ego_motion_quality_gates_reject_unverified_poses():
    I = np.eye(3)
    ok_pose = EgoPoseSample.from_matrix(
        I, [0.0, 0.0, 0.0],
        time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01, source="SYNTHETIC",
    )
    assert validate_ego_pose_sample(ok_pose) == (True, EGO_STATUS_COMPENSATED)
    assert validate_ego_pose_sample(None) == (False, EGO_STATUS_FIXED)

    # Host-timestamp Grade C MUST be rejected as UNOBSERVABLE_TIME_GRADE
    grade_c = EgoPoseSample.from_matrix(
        I, [0.0, 0.0, 0.0],
        time_grade="C", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01,
    )
    assert validate_ego_pose_sample(grade_c) == (False, EGO_STATUS_UNOBS_TIME)

    # Uncalibrated extrinsics MUST be rejected
    uncal = EgoPoseSample.from_matrix(
        I, [0.0, 0.0, 0.0],
        time_grade="A", extrinsic_calibrated=False, sync_error_bound_s=0.001, pose_rms_m=0.01,
    )
    assert validate_ego_pose_sample(uncal) == (False, EGO_STATUS_UNOBS_EXTRINSIC)

    # Sync/pose error exceeding budget MUST be rejected
    bad_budget = EgoPoseSample.from_matrix(
        I, [0.0, 0.0, 0.0],
        time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.053, pose_rms_m=0.01,
    )
    assert validate_ego_pose_sample(bad_budget) == (False, EGO_STATUS_UNOBS_BUDGET)

    # Non-orthonormal matrix MUST be rejected
    bad_R = EgoPoseSample.from_matrix(
        I * 2.0, [0.0, 0.0, 0.0],
        time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01,
    )
    assert validate_ego_pose_sample(bad_R) == (False, EGO_STATUS_UNOBS_POSE)

    # Rigid transform round-trip exactness
    yaw = np.deg2rad(12.0)
    R_dst = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    p_src = EgoPoseSample.from_matrix(I, [1.0, 2.0, 0.0], time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01)
    p_dst = EgoPoseSample.from_matrix(R_dst, [2.5, 2.2, 0.0], time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01)
    world_pt = np.array([[40.0, 5.0, 2.0]])
    src_pt = world_pt - np.array([[1.0, 2.0, 0.0]])
    dst_expected = (world_pt - np.array([[2.5, 2.2, 0.0]])) @ R_dst
    dst_got = transform_points_between_poses(src_pt, p_src, p_dst)
    assert np.allclose(dst_got, dst_expected, atol=1e-9)


def test_ego_motion_verified_se3_restores_sharp_wire_on_moving_radar():
    """SYNTHETIC: mobile radar translating + pitching/yawing observing stationary 9 m wire."""
    rng = np.random.default_rng(2026)
    p0_w = np.array([42.0, -4.5, 2.2])
    p1_w = np.array([42.0, 4.5, 2.2])

    frames = []
    poses_verified = []
    poses_grade_c = []
    for f in range(55):
        t_s = f * 0.1
        # Realistic mobile-carrier pitch + yaw oscillation that linear target deskew cannot cancel.
        yaw = np.deg2rad(8.0 * np.sin(2.5 * t_s))
        pitch = np.deg2rad(5.0 * np.sin(3.2 * t_s))
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        R_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        R_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        R_ws = R_z @ R_y
        t_ws = np.array([1.2 * t_s, 0.4 * np.sin(2.0 * t_s), 0.25 * np.sin(3.0 * t_s)])
        u = rng.uniform(0.0, 1.0, size=24)
        wire_w = p0_w[None, :] + u[:, None] * (p1_w - p0_w)[None, :] + rng.normal(0.0, 0.015, (24, 3))
        # Map world points into current moving sensor frame: p_s = R_ws^T (p_w - t_ws)
        wire_s = (wire_w - t_ws[None, :]) @ R_ws
        frames.append((f, t_s, wire_s))
        poses_verified.append(EgoPoseSample.from_matrix(
            R_ws, t_ws,
            time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01, source="SYNTHETIC",
        ))
        poses_grade_c.append(EgoPoseSample.from_matrix(
            R_ws, t_ws,
            time_grade="C", extrinsic_calibrated=True, sync_error_bound_s=0.001, pose_rms_m=0.01, source="HOST_C",
        ))

    cfg = load_playground_wire_config()
    # Verified Grade-A SE(3) compensation (empty static bg since radar is moving)
    eng_ok = PlaygroundWireEngine(cfg, fixed_window_frames=8)
    eng_ok.seed_external_background([])
    rows_ok = []
    for (f, t_s, pts), pose in zip(frames, poses_verified):
        pts_copy = pts.copy()
        row = eng_ok.ingest_frame(f, t_s, pts, ego_pose=pose)
        assert np.array_equal(pts, pts_copy)  # never mutates caller buffer
        if row is not None:
            rows_ok.append(row)

    meas_ok = [r for r in rows_ok if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(meas_ok) >= 7
    assert all(r["ego_motion_status"] == EGO_STATUS_COMPENSATED for r in meas_ok)
    assert all(r["ego_motion_compensated"] is True for r in meas_ok)
    assert float(np.median([r["rms_orthogonal_m"] for r in meas_ok])) < 0.06

    # Grade-C pose MUST be refused (no silent compensation) and status must be UNOBSERVABLE_TIME_GRADE
    eng_c = PlaygroundWireEngine(cfg, fixed_window_frames=8)
    eng_c.seed_external_background([])
    rows_c = []
    for (f, t_s, pts), pose in zip(frames, poses_grade_c):
        row = eng_c.ingest_frame(f, t_s, pts, ego_pose=pose)
        if row is not None:
            rows_c.append(row)
    assert len(rows_c) >= 8
    assert all(r["ego_motion_status"] == EGO_STATUS_UNOBS_TIME for r in rows_c)
    assert all(r["ego_motion_compensated"] is False for r in rows_c)
    # Without SE(3) compensation, 5 deg pitch + 8 deg yaw oscillation at 42 m smears >3 m across 8f
    meas_c = [r for r in rows_c if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(meas_c) < len(meas_ok)


def test_ros2_wire_tracker_bridge_from_backend_pytest():
    repo_root = Path(__file__).resolve().parents[2]
    ros_pkg = repo_root / "ROS2" / "src" / "na70_wire_tracker"
    if str(ros_pkg) not in sys.path:
        sys.path.insert(0, str(ros_pkg))
    from na70_wire_tracker.bridge import build_marker_specs, extract_points_from_pointcloud2

    @dataclass
    class _Stamp:
        sec: int
        nanosec: int

    @dataclass
    class _Hdr:
        stamp: _Stamp
        frame_id: str = "lidar_frame"

    @dataclass
    class _Fld:
        name: str
        offset: int
        datatype: int

    @dataclass
    class _PC2:
        header: _Hdr
        height: int
        width: int
        fields: list
        is_bigendian: bool
        point_step: int
        row_step: int
        data: bytes

    buf = b"".join(struct.pack("<ffff", 35.0 + i * 0.5, 1.0, 1.5, -0.05 + i * 0.025) for i in range(3))
    msg = _PC2(
        header=_Hdr(_Stamp(12, 0)),
        height=1, width=3,
        fields=[_Fld("x", 0, 7), _Fld("y", 4, 7), _Fld("z", 8, 7), _Fld("offset_time", 12, 7)],
        is_bigendian=False, point_step=16, row_step=48, data=buf,
    )
    xyz, off, t_end = extract_points_from_pointcloud2(msg)
    assert xyz.shape == (3, 3)
    assert t_end == pytest.approx(12.0)
    assert np.all(off <= 0.0)

    specs = build_marker_specs({"status": "LOST", "tracks": []}, frame_id="lidar_frame")
    assert len(specs) == 1 and specs[0]["action"] == "DELETEALL"
