"""SYNTHETIC unit & MOT benchmark tests for NA70 2.5D/3D human perception and multi-object tracking.

All scenarios in this module are explicitly marked ``SYNTHETIC``.
Covers:
  - 8-scenario ground-truth MOT benchmark generator & scorer sanity;
  - Strict determinism & non-empty outputs across all 8 critical human/non-human scenarios;
  - Anti-contradiction contract (`pedestrian_runner` never paired with `size_tier == LARGE`);
  - Strict causal prefix-truncation equivalence across synthetic scenarios;
  - (Expanded in H1/H2/H3 with 2.5D splitting, 3D velocity-compensated micro-cloud accumulation,
    SE(2) invariance of 3D features, and full H5 synthetic MOT gate assertions.)
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from na70_core.semantics import (
    CausalMovingObjectTracker,
    FEATURE_NAMES_38D,
    FG_CLASS_NAMES,
    SIZE_TIER_LARGE,
    SceneMovingObjectConfig,
    TrackMicroCloud3D,
    UNKNOWN_MOVING_LABEL,
    check_human_envelope_3d,
    classify_size_tier_3d,
    extract_cluster_features_38d,
    extract_scene_foreground_clusters,
    split_cluster_25d_peaks,
)
from na70_core.semantics.human_benchmark import (
    SYNTHETIC_EVIDENCE_LABEL,
    build_human_3d_benchmark_scenarios,
    run_synthetic_human_benchmark,
)
from na70_core.wire import (
    PlaygroundWireEngine,
    load_playground_wire_config,
)


def test_synthetic_8_scenarios_build_deterministically_and_cover_all_categories():
    """SYNTHETIC: all 8 benchmark scenarios build deterministically with valid GT & finite points."""
    sc_a = build_human_3d_benchmark_scenarios(seed=20261128)
    sc_b = build_human_3d_benchmark_scenarios(seed=20261128)
    assert len(sc_a) == 8
    assert [s.name for s in sc_a] == [s.name for s in sc_b]
    for sa, sb in zip(sc_a, sc_b):
        assert sa.evidence_label == SYNTHETIC_EVIDENCE_LABEL
        assert len(sa.frames) == len(sb.frames) == len(sa.times_s) == len(sa.point_time_offsets)
        assert np.array_equal(sa.frames[-1], sb.frames[-1])
        assert np.isfinite(sa.frames[-1]).all()
        assert any(len(v) > 0 for v in sa.gt_by_frame.values())


def test_synthetic_8_scenario_mot_benchmark_executes_and_reports_all_metrics():
    """SYNTHETIC: unified 8-scenario MOT scorer runs cleanly and checks hard zero-FP / zero-crosstalk invariants."""
    base_cfg = load_playground_wire_config()

    def _mk_eng(n_boot: int):
        cfg = replace(base_cfg, background=replace(base_cfg.background, bootstrap_frames=n_boot))
        return PlaygroundWireEngine(cfg)

    report = run_synthetic_human_benchmark(_mk_eng, seed=20261128)
    assert report["evidence_label"] == SYNTHETIC_EVIDENCE_LABEL
    assert len(report["per_scenario"]) == 8

    summ = report["summary"]
    for key in (
        "human_precision",
        "human_recall",
        "human_f1",
        "non_human_unknown_acc",
        "side_by_side_separation_rate",
        "far_sparse_human_recall",
        "pause_retention_rate",
        "dual_holder_both_rate",
        "mota",
        "idf1",
        "idsw_total",
    ):
        assert key in summ and math.isfinite(float(summ[key]))

    # Hard zero-leakage invariants & H5 synthetic MOT gates
    assert summ["static_fence_fp_frames"] == 0
    assert summ["wire_crosstalk_count"] == 0
    assert summ["human_f1"] >= 0.90
    assert summ["non_human_unknown_acc"] >= 0.95
    assert summ["non_human_human_fp"] == 0
    assert summ["side_by_side_separation_rate"] >= 0.85
    assert summ["far_sparse_human_recall"] >= 0.85
    assert summ["pause_retention_rate"] >= 0.85
    assert summ["dual_holder_both_rate"] >= 0.85
    assert summ["idsw_total"] <= 1


def test_3d_microcloud_and_human_tracker_strict_causal_prefix_truncation():
    """SYNTHETIC: prefix-truncating any 2.5D/3D scenario produces 100% identical outputs (0 future leakage)."""
    base_cfg = load_playground_wire_config()
    scenarios = build_human_3d_benchmark_scenarios(seed=20261128)
    # Test crossing + side-by-side + paused human (heavily exercise 2.5D split, 3D micro-cloud, pause retention)
    for sc in (scenarios[1], scenarios[2], scenarios[5]):
        cfg = replace(base_cfg, background=replace(base_cfg.background, bootstrap_frames=sc.bootstrap_frames))
        eng_full = PlaygroundWireEngine(cfg)
        full_rows = []
        for idx, (pts4, ts, off) in enumerate(zip(sc.frames, sc.times_s, sc.point_time_offsets)):
            r = eng_full.ingest_frame(idx, ts, pts4, point_time_offsets_s=off)
            if r is not None:
                full_rows.append(r)

        cut_f = len(sc.frames) // 2 + 5
        eng_pre = PlaygroundWireEngine(cfg)
        pre_rows = []
        for idx, (pts4, ts, off) in enumerate(zip(sc.frames[: cut_f + 1], sc.times_s[: cut_f + 1], sc.point_time_offsets[: cut_f + 1])):
            r = eng_pre.ingest_frame(idx, ts, pts4, point_time_offsets_s=off)
            if r is not None:
                pre_rows.append(r)

        full_cut = [r for r in full_rows if int(r["frame"]) <= cut_f]
        assert len(pre_rows) == len(full_cut) and len(pre_rows) > 0
        for ra, rb in zip(pre_rows, full_cut):
            a = {k: v for k, v in ra.items() if k != "processing_ms"}
            b = {k: v for k, v in rb.items() if k != "processing_ms"}
            assert a == b, f"causal leakage on {sc.name} frame {ra.get('frame')}"


def test_38d_features_are_strictly_se2_invariant_and_shortcut_free():
    """SYNTHETIC: rotating yaw by +127 deg + translating (+95, -62) m keeps all 38 features identical (<0.5% drift)."""
    assert len(FEATURE_NAMES_38D) == 38
    assert "nearby_upright_count" not in FEATURE_NAMES_38D
    rng = np.random.default_rng(321)
    n = 48
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
    rad = rng.uniform(0.05, 0.26, size=n)
    pts = np.column_stack([
        28.0 + rad * np.cos(ang),
        -4.0 + rad * np.sin(ang),
        rng.uniform(0.20, 1.72, size=n),
    ])
    ctx = np.vstack([pts, rng.uniform([22.0, -10.0, 0.1], [34.0, 2.0, 2.5], size=(90, 3))])
    inorm = rng.uniform(0.6, 1.5, size=n).astype(np.float32)
    times = np.linspace(0.0, 0.45, n)
    fids = np.repeat(np.arange(5, dtype=np.int64), n // 5 + 1)[:n]

    f0 = extract_cluster_features_38d(
        pts, cluster_intensity_norm=inorm, context_xyz=ctx, point_times_s=times, frame_ids=fids,
        bg_adjacent_ratio=0.02, est_speed_override=1.6,
    )
    yaw = math.radians(127.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([95.0, -62.0, 0.0])
    f1 = extract_cluster_features_38d(
        pts @ R.T + shift[None, :],
        cluster_intensity_norm=inorm,
        context_xyz=ctx @ R.T + shift[None, :],
        point_times_s=times,
        frame_ids=fids,
        bg_adjacent_ratio=0.02,
        est_speed_override=1.6,
    )
    assert f0.shape == (38,) and np.isfinite(f0).all()
    assert np.allclose(f0, f1, atol=1e-3, rtol=5e-3)


def test_25d_peak_split_and_3d_microcloud_memory_guard_and_unified_envelope():
    """SYNTHETIC: 2.5D split separates side-by-side people without chopping vehicles/bars; micro-cloud stays <= cap; zero ped+LARGE contradiction."""
    rng = np.random.default_rng(42)
    # 1. Two side-by-side pedestrians at 0.95 m spacing -> must split into 2
    p1 = np.column_stack([rng.normal(24.0, 0.10, 40), rng.normal(0.0, 0.12, 40), rng.uniform(0.2, 1.72, 40)])
    p2 = np.column_stack([rng.normal(24.95, 0.10, 40), rng.normal(0.05, 0.12, 40), rng.uniform(0.2, 1.68, 40)])
    pair_pts = np.vstack([p1, p2])
    subs = split_cluster_25d_peaks(
        pair_pts, pair_pts[:, 2], np.full(len(pair_pts), 1.0),
        cell_m=0.22, min_span_m=1.15, min_peak_sep_m=0.65, min_sub_points=8,
    )
    assert len(subs) == 2

    # 2. Flat elongated 3.0x0.45x0.50 m bar -> must NOT split
    bar = np.column_stack([rng.uniform(34.8, 35.2, 40), rng.uniform(-1.5, 1.5, 40), rng.uniform(0.65, 1.15, 40)])
    subs_bar = split_cluster_25d_peaks(bar, bar[:, 2], np.full(len(bar), 1.0), min_span_m=1.15, min_sub_points=8)
    assert len(subs_bar) == 1

    # 3. TrackMicroCloud3D hard point budget cap <= 256 over 50 ticks (Jetson 4GB guard)
    mc = TrackMicroCloud3D(window_frames=15, max_points=256)
    for tick in range(50):
        f = tick * 5
        pts_t = np.column_stack([rng.normal(20.0 + 0.5 * tick, 0.2, 120), rng.normal(0.0, 0.2, 120), rng.uniform(0.2, 1.7, 120)])
        mc.add_observation(pts_t, pts_t[:, 2], np.full(120, f, dtype=np.int64), np.full(120, f * 0.1), current_frame=f)
        assert mc.point_count <= 256

    # 4. Unified size_tier / human envelope mathematically forbids pedestrian_runner + LARGE
    for sz in ([2.1, 2.1, 1.8], [3.8, 1.8, 1.5], [1.5, 1.5, 2.7], [3.2, 0.45, 0.50]):
        tier = classify_size_tier_3d(sz, max(sz[2], 1.7))
        env_ok = check_human_envelope_3d(sz, 0.2, max(sz[2], 1.7), size_tier=tier)
        if tier == SIZE_TIER_LARGE:
            assert env_ok is False


def test_apply_ego_pose_delta_rotates_microcloud_yaw_and_leveled_fields():
    """SYNTHETIC: verified SE(3) ego delta updates 3D micro-cloud XY, yaw_rad, leveled centers, and 8-corner AABB."""
    rng = np.random.default_rng(7)
    cfg = SceneMovingObjectConfig(confirm_hits=1)
    tracker = CausalMovingObjectTracker(cfg)
    pts = np.column_stack([
        20.0 + rng.uniform(-0.35, 0.35, 32),
        2.0 + rng.uniform(-0.15, 0.15, 32),
        rng.uniform(0.25, 1.70, 32),
    ])
    clusters = extract_scene_foreground_clusters(
        pts,
        frame_ids=np.full(len(pts), 10, dtype=np.int64),
        point_times_s=np.full(len(pts), 1.0),
        cfg=cfg,
    )
    assert len(clusters) == 1
    probs = np.zeros((1, len(FG_CLASS_NAMES)), dtype=np.float64)
    probs[0, FG_CLASS_NAMES.index("pedestrian_runner")] = 0.95
    tracker.step(clusters, probs, frame_index=10, time_s=1.0)
    assert len(tracker.tracks) == 1
    trk = tracker.tracks[0]
    xy_before = trk.micro_cloud.get_relative_xy_z()[0].copy()
    yaw_before = trk.yaw_rad
    c_before = trk.center_m.copy()
    b3_before = trk.bbox_3d_center_leveled_m.copy()

    ang = math.radians(90.0)
    R = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    t = np.array([1.5, -2.0, 0.0])
    tracker.apply_ego_pose_delta(R, t)

    xy_after = trk.micro_cloud.get_relative_xy_z()[0]
    expected_xy = np.column_stack([-xy_before[:, 1], xy_before[:, 0]])
    assert np.allclose(xy_after, expected_xy, atol=1e-9)
    assert np.allclose(trk.center_m, R @ c_before + t, atol=1e-9)
    assert np.allclose(trk.center_leveled_m, R @ c_before + t, atol=1e-9)
    assert np.allclose(trk.bbox_3d_center_leveled_m, R @ b3_before + t, atol=1e-9)
    expected_yaw = math.atan2(math.sin(yaw_before + ang), math.cos(yaw_before + ang))
    assert abs(math.atan2(math.sin(trk.yaw_rad - expected_yaw), math.cos(trk.yaw_rad - expected_yaw))) < 1e-9
    assert np.all(trk.bbox_max_m > trk.bbox_min_m)
    assert len(trk.history_leveled_xy) == len(trk.history_centers_m) == 1
    assert np.allclose(trk.history_leveled_xy[0], trk.history_centers_m[0][:2], atol=1e-3)

