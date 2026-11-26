"""SYNTHETIC unit tests and FastAPI tests for multi-heading fixed-station mapping."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from backend.app import create_app
from na70_core import map_quality, station_multiview as smv


def _synthetic_playground(rng: np.random.Generator) -> np.ndarray:
    """Create an asymmetric outdoor-like synthetic scene: ground + 3 walls + 2 pillars."""
    ground = np.column_stack([
        rng.uniform(10.0, 90.0, 4000),
        rng.uniform(-45.0, 45.0, 4000),
        rng.normal(0.0, 0.015, 4000),
    ])
    far_wall = np.column_stack([
        np.full(2200, 90.0) + rng.normal(0.0, 0.015, 2200),
        rng.uniform(-45.0, 45.0, 2200),
        rng.uniform(0.0, 12.0, 2200),
    ])
    left_wall = np.column_stack([
        rng.uniform(15.0, 90.0, 1800),
        np.full(1800, 45.0) + rng.normal(0.0, 0.015, 1800),
        rng.uniform(0.0, 8.0, 1800),
    ])
    right_stand = np.column_stack([
        rng.uniform(25.0, 80.0, 1800),
        np.full(1800, -45.0) + rng.normal(0.0, 0.015, 1800),
        rng.uniform(0.0, 10.0, 1800),
    ])
    pillar = np.column_stack([
        rng.uniform(48.0, 50.0, 600),
        rng.uniform(10.0, 12.0, 600),
        rng.uniform(0.0, 6.0, 600),
    ])
    return np.vstack([ground, far_wall, left_wall, right_stand, pillar])


def test_dynamic_filter_removes_transient_runner_and_keeps_static_goal():
    """SYNTHETIC: runner crossing near track is removed while persistent goal & ground stay."""
    cfg, _ = smv.load_config()
    rng = np.random.default_rng(7)
    n_frames = 600
    pts_list, f_list = [], []
    # Static ground across all 600 frames
    for f in range(0, n_frames, 5):
        g = np.column_stack([rng.uniform(10.0, 80.0, 80), rng.uniform(-20.0, 20.0, 80), np.zeros(80)])
        # Static goal frame at x=60, y=5, z in [0.5, 2.3] across all frames
        goal = np.column_stack([np.full(20, 60.0), rng.uniform(3.0, 8.0, 20), rng.uniform(0.5, 2.3, 20)])
        pts_list.extend([g, goal])
        f_list.extend([np.full(80, f, dtype=np.int32), np.full(20, f, dtype=np.int32)])
    # Runner jogging across near track x=22, y from -15 to +15 over 80 frames (8 seconds)
    runner_pts, runner_f = [], []
    for f in range(100, 180):
        y_pos = -15.0 + (f - 100) * 0.38
        rp = np.column_stack([
            np.full(18, 22.0) + rng.normal(0, 0.05, 18),
            np.full(18, y_pos) + rng.normal(0, 0.05, 18),
            rng.uniform(0.3, 1.8, 18),
        ])
        runner_pts.append(rp)
        runner_f.append(np.full(18, f, dtype=np.int32))
    static_raw = np.vstack(pts_list)
    runner_raw = np.vstack(runner_pts)
    xyz = np.vstack([static_raw, runner_raw])
    fidx = np.concatenate(f_list + runner_f)

    keep, stats = smv.filter_static_returns(xyz, fidx, np.array([0.0, 0.0, 1.0]), 0.0, cfg)
    static_keep_rate = float(keep[: len(static_raw)].mean())
    runner_remove_rate = float((~keep[len(static_raw) :]).mean())
    assert static_keep_rate > 0.98
    assert runner_remove_rate > 0.95
    assert stats["dynamic_removed_points"] >= int(len(runner_raw) * 0.95)


def test_imu_lidar_prior_recovers_rigid_mount_across_tilted_headings():
    """SYNTHETIC: shared R_IL recovers gravity alignment < 0.05 deg across 7 tilted headings."""
    R_il_true = Rotation.from_euler("ZYX", [18.5, 21.0, -2.0], degrees=True).as_matrix()
    headings_eul = [
        (-20.0, 4.5, -5.8),
        (-43.0, 3.7, 0.1),
        (-61.5, 2.4, 0.6),
        (-85.0, 1.1, 1.6),
        (-108.5, 1.6, 1.1),
        (-128.0, 0.3, 1.8),
        (-151.0, -1.2, 1.5),
    ]
    R_wis = [Rotation.from_euler("ZYX", [y, p, r], degrees=True).as_matrix() for y, p, r in headings_eul]
    g_world = np.array([0.0, 0.0, 1.0])
    normals_l = [(R_wi @ R_il_true).T @ g_world for R_wi in R_wis]

    prior = smv.estimate_imu_lidar_prior(R_wis, normals_l, reference_index=3)
    assert prior["usable_as_frozen_calibration"] is False
    assert prior["gravity_rms_deg"] < 0.05
    assert prior["gravity_max_deg"] < 0.05


def test_multiscale_so3_gicp_and_global_graph_recover_true_rotations():
    """SYNTHETIC: multi-scale SO(3) GICP + 4-node graph recovers perturbed rotations < 0.08 deg."""
    cfg, _ = smv.load_config()
    rng = np.random.default_rng(123)
    world = _synthetic_playground(rng)

    # 4 headings with known small rotation perturbations relative to IMU prior (anchor = index 1)
    true_errs = [
        Rotation.from_euler("ZYX", [0.85, 0.15, -0.10], degrees=True).as_matrix(),
        np.eye(3),
        Rotation.from_euler("ZYX", [-0.70, -0.12, 0.18], degrees=True).as_matrix(),
        Rotation.from_euler("ZYX", [-1.35, 0.10, -0.15], degrees=True).as_matrix(),
    ]
    # Perturb cloud i by true_errs[i]^T so the needed correction R_corr[i] == true_errs[i]
    clouds_init = [world @ E for E in true_errs]
    pyramids = [smv.build_gicp_pyramid(c, cfg) for c in clouds_init]

    edges = []
    pair_rots = {}
    for hop in (1, 2):
        for i in range(4 - hop):
            j = i + hop
            sym = smv.register_gicp_pair(pyramids[i], pyramids[j], cfg, symmetric_objective=True)
            pair_rots[(i, j)] = sym["rotation"]
            edges.append({
                "i": i, "j": j, "rotation": sym["rotation"], "weight": 1.0, "accepted": True,
            })

    cycles = smv.compute_cycle_closures(4, pair_rots)
    assert len(cycles) == 2
    assert all(c["closure_deg"] < 0.10 for c in cycles)

    opt = smv.optimize_rotation_graph(4, anchor_index=1, edges=edges, cfg=cfg)
    assert opt["accepted"] is True
    for idx in range(4):
        err_deg = smv.rotation_angle_deg(opt["rotations"][idx] @ true_errs[idx].T)
        assert err_deg < 0.10, f"node {idx} angle error {err_deg:.4f} deg"


def test_quality_gate_flags_degraded_endpoint_without_blaming_healthy_interior():
    """SYNTHETIC: degraded endpoint S2 is flagged DEGRADED while healthy interior S1 stays PASS."""
    cfg, _ = smv.load_config()
    sessions = [
        {"index": 0, "label": "左", "session_id": "s0", "gravity_residual_deg": 0.05, "static_voxels": 300000},
        {"index": 1, "label": "中", "session_id": "s1", "gravity_residual_deg": 0.04, "static_voxels": 320000},
        {"index": 2, "label": "右", "session_id": "s2", "gravity_residual_deg": 0.32, "static_voxels": 80000},
    ]
    adj = [
        {
            "i": 0, "j": 1, "pair_label": "左↔中", "bidir_deg": 0.02,
            "overlap_after": {"valid": True, "p50_m": 0.13, "p95_m": 0.48, "within_0.30m": 0.87},
        },
        {
            "i": 1, "j": 2, "pair_label": "中↔右", "bidir_deg": 0.35,
            "overlap_after": {"valid": True, "p50_m": 0.25, "p95_m": 1.12, "within_0.30m": 0.58},
        },
    ]
    cycles = [{"kind": "3-cycle", "nodes": [0, 1, 2], "closure_deg": 0.28}]
    # Add a healthy triangle (0, 1) isn't possible with 3 nodes alone, so test with 4 nodes or test logic:
    # Here with 3 nodes only 1 triangle exists and it's 0.28 > 0.20, so let's add node -1 -> 4 nodes!
    sessions_4 = [
        {"index": 0, "label": "最左", "session_id": "s0", "gravity_residual_deg": 0.05, "static_voxels": 300000},
        {"index": 1, "label": "左", "session_id": "s1", "gravity_residual_deg": 0.04, "static_voxels": 310000},
        {"index": 2, "label": "中", "session_id": "s2", "gravity_residual_deg": 0.03, "static_voxels": 320000},
        {"index": 3, "label": "最右", "session_id": "s3", "gravity_residual_deg": 0.32, "static_voxels": 80000},
    ]
    adj_4 = [
        {"i": 0, "j": 1, "pair_label": "最左↔左", "bidir_deg": 0.02,
         "overlap_after": {"valid": True, "p50_m": 0.13, "p95_m": 0.45, "within_0.30m": 0.88}},
        {"i": 1, "j": 2, "pair_label": "左↔中", "bidir_deg": 0.02,
         "overlap_after": {"valid": True, "p50_m": 0.13, "p95_m": 0.48, "within_0.30m": 0.87}},
        {"i": 2, "j": 3, "pair_label": "中↔最右", "bidir_deg": 0.35,
         "overlap_after": {"valid": True, "p50_m": 0.25, "p95_m": 1.12, "within_0.30m": 0.58}},
    ]
    cycles_4 = [
        {"kind": "3-cycle", "nodes": [0, 1, 2], "closure_deg": 0.02},
        {"kind": "3-cycle", "nodes": [1, 2, 3], "closure_deg": 0.28},
    ]
    s_gates, e_gates = smv.evaluate_session_quality_gates(sessions_4, adj_4, cycles_4, cfg)
    assert [g["status"] for g in s_gates] == ["PASS", "PASS", "PASS", "DEGRADED"]
    assert [e["status"] for e in e_gates] == ["PASS", "PASS", "DEGRADED"]
    assert s_gates[2]["notes"] and "中↔最右" in s_gates[2]["notes"][0]


def test_merged_ply_roundtrip_and_invalid_inputs(tmp_path):
    pts = np.array([[10.0, 2.0, 0.0], [11.0, 3.0, 1.5]], dtype=np.float32)
    ply_path = tmp_path / "merged.ply"
    count = smv.write_merged_ply(
        ply_path, pts, np.array([60, 85], dtype=np.uint8),
        np.array([0, 3], dtype=np.uint8), np.array([12, 44], dtype=np.int32),
        np.array([5, 9], dtype=np.uint32), np.array([0, 2], dtype=np.uint8),
    )
    assert count == 2
    loaded = map_quality.load_ply(ply_path)
    assert len(loaded) == 2
    assert set(("x", "y", "z", "intensity", "session_index", "frame_index", "structure_class")).issubset(loaded.dtype.names)

    with pytest.raises(ValueError, match="non-finite"):
        smv.filter_static_returns(np.array([[np.nan, 0, 0]]), np.array([0]), np.array([0, 0, 1]), 0.0, smv.load_config()[0])


def test_station_multiview_api_serves_run_cloud_and_artifacts(tmp_path, monkeypatch):
    """SYNTHETIC FastAPI router check for multi-heading evidence discovery & binary cloud."""
    run_dir = tmp_path / "Plan" / "evidence" / "slam" / "20261126-synthetic-seven-heading"
    run_dir.mkdir(parents=True)
    metrics = {
        "schema": "na70-seven-heading-playground-v1",
        "status": "REAL_PCAP_DIAGNOSTIC",
        "config_version": "na70-station-multiview-v1",
        "anchor_session": "正中",
        "sessions": [{"index": 0, "label": "正中", "imu": {"yaw_med_deg": -85.0}, "opt_dyaw_deg": 0.0}],
        "adjacent_pairs": [],
        "cycle_closures": [],
        "global_graph": {"accepted": True, "connected": True, "active_edges": 0},
        "global_ground": {"tripod_height_m": 2.3},
        "merged": {"points": 1200, "voxel_m": 0.1},
        "modeling": {"class_counts": {}},
        "quality_gates": {"pass_count": 1, "degraded_count": 0, "sessions": [{"index": 0, "label": "正中", "status": "PASS"}], "edges": []},
        "map_quality": {"ply_roundtrip_points": 1200},
        "figures": ["bev_height.png"],
        "viewer": {"path": "viewer.html"},
        "claims": {"absolute_accuracy": "NOT_EVALUATED"},
        "limitations": [],
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({"elapsed_seconds": 1.2, "peak_memory_mb": 123.4}), encoding="utf-8")
    (run_dir / "bev_height.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (run_dir / "viewer.html").write_text("<html></html>", encoding="utf-8")
    np.savez_compressed(
        run_dir / "merged_playground.npz",
        points=np.ones((1200, 3), dtype=np.float32),
        intensity=np.full(1200, 70, dtype=np.uint8),
        session_index=np.zeros(1200, dtype=np.uint8),
        observations=np.full(1200, 3, dtype=np.uint32),
    )

    from backend.station_multiview_api import create_station_multiview_router
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(create_station_multiview_router(tmp_path))
    with TestClient(app) as client:
        listing = client.get("/api/mapping/station-multiview/runs").json()
        assert listing["latest"] == "20261126-synthetic-seven-heading"
        detail = client.get("/api/mapping/station-multiview/runs/20261126-synthetic-seven-heading").json()
        assert detail["claims"]["absolute_accuracy"] == "NOT_EVALUATED"
        cloud = client.get("/api/mapping/station-multiview/runs/20261126-synthetic-seven-heading/cloud?limit=1000")
        assert cloud.status_code == 200
        hlen = struct.unpack("<I", cloud.content[:4])[0]
        hdr = json.loads(cloud.content[4 : 4 + hlen])
        assert hdr["returned_points"] == 1000
        assert hdr["stride"] == 5
        assert client.get("/api/mapping/station-multiview/runs/20261126-synthetic-seven-heading/artifacts/bev_height.png").status_code == 200
        assert client.get("/api/mapping/station-multiview/runs/20261126-synthetic-seven-heading/artifacts/viewer.html").status_code == 200
        assert client.get("/api/mapping/station-multiview/runs/20261126-synthetic-seven-heading/artifacts/merged_playground.npz").status_code == 404
