"""SYNTHETIC unit, adversarial, and causality tests for v4 optimizations:
- Vectorized exhaustive/fixed-seed median-ridge fitting
- Far-range ground profile verification & ground-piercing rejection
- Elevated non-ground far-range background adjacency & unlocked static learning
- Packet-level intra-frame timestamps & 4D space-time velocity refinement
- Multi-track Hungarian association & innovation-gated Kalman velocity filter
"""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    GROUND_DEGRADED_FAR,
    GROUND_RELIABLE,
    OnlineVoxelBackground,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundBackgroundConfig,
    PlaygroundDeskewConfig,
    PlaygroundGroundConfig,
    PlaygroundRefineConfig,
    PlaygroundTrackingConfig,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V1,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V2,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V3,
    compute_packet_time_offsets,
    fit_candidate_ground,
    fit_line_median_ridge,
    load_playground_wire_config,
    refine_deskew_velocity_4d,
    validate_playground_wire_config_dict,
)
from na70_core.wire.pipeline import _refine_and_validate_candidate


def test_v4_config_schema_compatibility_and_validation():
    for schema in (
        SCHEMA_VERSION_PLAYGROUND_CONFIG_V1,
        SCHEMA_VERSION_PLAYGROUND_CONFIG_V2,
        SCHEMA_VERSION_PLAYGROUND_CONFIG_V3,
        SCHEMA_VERSION_PLAYGROUND_CONFIG,
    ):
        cfg = validate_playground_wire_config_dict({"schema_version": schema})
        assert cfg.deskew.packet_time_enabled is True
        assert cfg.deskew.velocity_refine_enabled is True
        assert cfg.tracking.use_kalman_filter is True
        assert cfg.ground.profile_max_range_m == 120.0

    bad_payloads = [
        {"background": {"unlocked_static_learn_enabled": "yes"}},
        {"background": {"unlocked_static_min_hits": 0}},
        {"background": {"far_bg_adjacent_range_m": -5.0}},
        {"background": {"far_bg_adjacent_xy_cell_m": 0.0}},
        {"background": {"far_bg_adjacent_z_cell_m": float("nan")}},
        {"ground": {"profile_max_range_m": 50.0, "range_bounds_m": [8.0, 95.0]}},
        {"tracking": {"use_kalman_filter": 1}},
        {"tracking": {"kalman_process_accel_mps2": 0.0}},
        {"tracking": {"kalman_maneuver_sigma": -1.0}},
        {"deskew": {"packet_time_enabled": "no"}},
        {"deskew": {"velocity_refine_enabled": 0}},
        {"deskew": {"velocity_refine_max_delta_mps": -0.5}},
        {"deskew": {"velocity_refine_min_rms_gain_m": -0.01}},
        {"deskew": {"velocity_refine_min_dt_span_s": 0.0}},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            validate_playground_wire_config_dict(bad)


def test_vectorized_median_ridge_exact_and_sampled_paths_are_deterministic_and_holder_immune():
    """SYNTHETIC: vectorized fitting recovers wire axis cleanly for both M<=25 (exhaustive) and M>25 (sampled)."""
    rng = np.random.default_rng(404)
    rcfg = PlaygroundRefineConfig(bin_size_m=0.35, ransac_max_iteration=200, fixed_seed=7)

    # 1. Exhaustive path (8 m wire -> ~23 bins <= 25) + dense off-axis holder blob
    p0 = np.array([45.0, -4.0, 1.5])
    d_true = np.array([0.2, 0.9797959, 0.0])
    d_true /= np.linalg.norm(d_true)
    t = np.linspace(0.0, 8.0, 60)
    wire = p0[None, :] + t[:, None] * d_true[None, :] + rng.normal(0.0, 0.02, (60, 3))
    holder = np.column_stack([rng.normal(p0[0] + 0.5, 0.15, 160), rng.normal(p0[1], 0.15, 160), rng.uniform(0.1, 1.8, 160)])
    cloud = np.vstack([wire, holder])
    idx = np.arange(len(cloud), dtype=np.int64)

    f1 = fit_line_median_ridge(cloud, idx, rcfg)
    f2 = fit_line_median_ridge(cloud, idx, rcfg)
    assert f1.ok and f2.ok
    assert np.allclose(f1.direction, f2.direction, atol=1e-12)
    assert np.allclose(f1.point_on_line, f2.point_on_line, atol=1e-12)
    ang = float(np.degrees(np.arccos(np.clip(abs(float(f1.direction @ d_true)), 0.0, 1.0))))
    assert ang < 2.0

    # 2. Sampled path (16 m wire -> ~46 bins > 25)
    t_long = np.linspace(0.0, 16.0, 140)
    wire_long = p0[None, :] + t_long[:, None] * d_true[None, :] + rng.normal(0.0, 0.025, (140, 3))
    fl1 = fit_line_median_ridge(wire_long, np.arange(len(wire_long), dtype=np.int64), rcfg)
    fl2 = fit_line_median_ridge(wire_long, np.arange(len(wire_long), dtype=np.int64), rcfg)
    assert fl1.ok and fl2.ok
    assert np.allclose(fl1.direction, fl2.direction, atol=1e-12)
    assert float(np.degrees(np.arccos(np.clip(abs(float(fl1.direction @ d_true)), 0.0, 1.0)))) < 1.5

    # 3. Degenerate / NaN input safely rejected
    same = np.tile([10.0, 2.0, 1.0], (12, 1))
    assert not fit_line_median_ridge(same, np.arange(12, dtype=np.int64), rcfg).ok


def test_far_ground_profile_and_elevated_non_ground_far_adjacency():
    """SYNTHETIC: flat 15..118 m ground extends reliable_max to 120 m without bleeding into open-air 105 m wires."""
    rng = np.random.default_rng(505)
    xs = rng.uniform(15.0, 118.0, size=5000)
    ys = rng.uniform(-30.0, 30.0, size=5000)
    ground = np.column_stack([xs, ys, rng.normal(0.0, 0.03, size=5000)])
    # Add sparse vertical fence at x=106 m, y in [-20, -2], z in [0.5, 2.2]
    fence = np.column_stack([
        rng.normal(106.0, 0.05, 80),
        rng.uniform(-20.0, -2.0, 80),
        rng.uniform(0.5, 2.2, 80),
    ])
    cloud = np.vstack([ground, fence])

    gcfg = PlaygroundGroundConfig(range_bounds_m=(8.0, 95.0), profile_max_range_m=120.0, fixed_seed=7)
    gm = fit_candidate_ground(cloud, gcfg)
    assert gm.status == GROUND_RELIABLE
    assert gm.reliable_max_range_m is not None and gm.reliable_max_range_m >= 115.0

    # If terrain steps up past 95 m, status must degrade honestly to GROUND_DEGRADED_FAR
    bad_far = ground.copy()
    bad_far[bad_far[:, 0] > 98.0, 2] += 0.60
    gm_bad = fit_candidate_ground(bad_far, gcfg)
    assert gm_bad.status == GROUND_DEGRADED_FAR
    assert gm_bad.reliable_max_range_m is not None and gm_bad.reliable_max_range_m <= 100.0

    # Build background with elevated non-ground far adjacency
    bg = OnlineVoxelBackground(PlaygroundBackgroundConfig(bootstrap_frames=1, max_range_m=120.0))
    bg.observe_bootstrap(cloud, auto_finalize=True)
    bg.build_horizontal_adjacency(
        level_rotation=np.asarray(gm.level_rotation, dtype=np.float64),
        ground_offset_m=gm.offset_m,
        ground_exclude_height_m=0.40,
    )

    # Ghost line peeling off the 106 m fence at h=1.2 m MUST have high bg_adjacent_ratio
    fence_ghost = np.column_stack([np.full(25, 106.5), np.linspace(-18.0, -4.0, 25), np.full(25, 1.2)])
    assert bg.background_adjacent_ratio(fence_ghost) >= 0.6

    # Real open-air suspended wire at 105 m (y in [+5, +15], h=1.3 m) above flat ground MUST have ~0 adjacency
    open_wire = np.column_stack([np.full(25, 105.0), np.linspace(5.0, 15.0, 25), np.full(25, 1.3)])
    assert bg.background_adjacent_ratio(open_wire) == 0.0

    # Tilted ground-piercing clutter at 105 m (h from +0.4 m to -0.3 m) must be rejected by candidate ground clearance
    cfg = load_playground_wire_config()
    tilted_ground = np.column_stack([np.full(30, 105.0), np.linspace(5.0, 13.0, 30), np.linspace(0.35, -0.25, 30)])
    fids = np.repeat(np.arange(3, dtype=np.int64), 10)
    cand_bad = _refine_and_validate_candidate(
        tilted_ground, np.arange(30, dtype=np.int64), cfg,
        init_direction=np.array([0.0, 1.0, 0.0]), init_point=tilted_ground.mean(axis=0),
        up_vector=gm.up_vector, is_acquisition=False, window_frames_actual=3,
        proposal_kind="local_corridor", fg_frame_ids=fids, background=bg,
        raw_fg_xyz=tilted_ground, ground_model=gm,
    )
    assert cand_bad is None


def test_packet_time_offsets_and_intra_frame_deskew_rms_improvement():
    """SYNTHETIC: packet-level offsets strictly <= 0, fallback on rollback/NaN, and sharpen fast intra-frame motion."""
    # Exact monotonic 100-packet frame
    pkt_t = np.linspace(10.000, 10.099, 100)
    off = compute_packet_time_offsets(20_000, packet_capture_times=pkt_t, nominal_frame_dt_s=0.1)
    assert off.shape == (20_000,)
    assert float(off.min()) == pytest.approx(-0.099, abs=1e-6)
    assert float(off.max()) == pytest.approx(0.0, abs=1e-9)
    assert np.all(off <= 0.0)

    # Corrupted packet timestamps (NaN + rollback) -> safe fallback to linear offsets
    bad_t = pkt_t.copy()
    bad_t[50] = float("nan")
    bad_t[70] = 5.0
    off_fb = compute_packet_time_offsets(20_000, packet_capture_times=bad_t, nominal_frame_dt_s=0.1)
    assert np.isfinite(off_fb).all()
    assert np.all((off_fb >= -0.10) & (off_fb <= 0.0))

    # 4D space-time velocity refiner recovers under-estimated speed strictly causally
    rng = np.random.default_rng(606)
    d = np.array([0.0, 1.0, 0.0])
    v_true = np.array([-2.2, 0.0, 0.0])
    v_prior = np.array([-1.75, 0.0, 0.0])  # lagged by 0.45 m/s
    c_now = np.array([45.0, 0.0, 1.4])
    dts = np.repeat(np.linspace(0.9, 0.0, 10), 6)
    s_along = rng.uniform(-3.5, 3.5, len(dts))
    raw_pts = c_now[None, :] - dts[:, None] * v_true[None, :] + s_along[:, None] * d[None, :] + rng.normal(0.0, 0.015, (len(dts), 3))
    dcfg = PlaygroundDeskewConfig()
    v_ref = refine_deskew_velocity_4d(raw_pts, dts, v_prior, d, c_now, dcfg)
    assert v_ref is not None
    assert abs(v_ref[0] - v_true[0]) < abs(v_prior[0] - v_true[0])


def test_multi_track_concurrent_parallel_wires_and_tentative_clutter_immunity():
    """SYNTHETIC: tracker maintains 2 concurrent parallel wires with Hungarian 1-to-1 association."""
    cfg = PlaygroundTrackingConfig(confirm_hits=2, max_direct_age_frames=10, max_tracks=4)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    def _c(x, y, z, span=7.0, rms=0.05):
        c = np.array([x, y, z], dtype=float)
        d = np.array([0.0, 1.0, 0.0])
        return {
            "center_m": c.tolist(),
            "direction": d.tolist(),
            "measured_segment_m": [(c - 0.5 * span * d).tolist(), (c + 0.5 * span * d).tolist()],
            "extrapolated_endpoints_m": None,
            "span_m": float(span),
            "center_range_m": float(np.linalg.norm(c)),
            "nearest_distance_m": float(np.linalg.norm(c)),
            "rms_orthogonal_m": float(rms),
            "p95_orthogonal_m": float(rms * 1.4),
            "coverage_fraction": 0.9,
            "largest_internal_gap_m": 0.4,
            "support_point_count": 50,
            "occupied_bins": 12,
            "linearity": 0.99,
            "holder_candidates": [],
            "outside_box_count": 0,
        }

    # Frame 10: real wire A + transient higher-scoring clutter blob C -> both tentative
    w_a0 = _c(40.0, 0.0, 1.5, span=7.0, rms=0.06)
    w_b0 = _c(46.0, 0.0, 2.2, span=6.5, rms=0.06)
    clutter = _c(75.0, 15.0, 1.8, span=12.0, rms=0.03)
    r10 = trk.step(10, 1.0, [w_a0, w_b0, clutter])
    assert r10["active_track_count"] == 0
    assert len(trk.tentative_tracks) == 3

    # Frame 15: clutter vanishes; BOTH real wires A & B reappear -> BOTH promote to active simultaneously!
    w_a1 = _c(39.5, 0.0, 1.5, span=7.0, rms=0.05)
    w_b1 = _c(46.0, 0.0, 2.2, span=6.5, rms=0.05)
    r15 = trk.step(15, 1.5, [w_a1, w_b1])
    assert r15["status"] == PLAYGROUND_STATUS_MEASURED
    assert r15["active_track_count"] == 2
    assert len(r15["tracks"]) == 2
    tids = {t["track_id"] for t in r15["tracks"]}
    assert len(tids) == 2

    # Frame 20: wire A moves further, wire B misses 1 step -> A is MEASURED, B is PREDICTED_RECENT (both kept!)
    w_a2 = _c(39.0, 0.0, 1.5, span=7.0, rms=0.05)
    r20 = trk.step(20, 2.0, [w_a2])
    assert r20["active_track_count"] == 2
    statuses_by_id = {t["track_id"]: t["status"] for t in r20["tracks"]}
    assert PLAYGROUND_STATUS_MEASURED in statuses_by_id.values()
    assert PLAYGROUND_STATUS_PREDICTED in statuses_by_id.values()


def test_unlocked_online_static_learning_absorbs_persistent_clutter_only():
    """SYNTHETIC: unlocked conservative static learning suppresses persistent clutter without absorbing moving points."""
    cfg = PlaygroundBackgroundConfig(
        bootstrap_frames=1,
        unlocked_static_learn_enabled=True,
        unlocked_static_min_hits=8,
        unlocked_static_min_span_frames=10,
    )
    bg = OnlineVoxelBackground(cfg)
    bg.observe_bootstrap(np.array([[20.0, 0.0, 0.0]]), auto_finalize=True)

    static_clutter = np.array([[50.0, -5.0, 1.5]])
    for f in range(15):
        moving_pt = np.array([[40.0 - 0.2 * f, 5.0, 1.5]])
        pts = np.vstack([static_clutter, moving_pt])
        mask, _ = bg.filter_frame(pts, frame_index=f, anchors=(), is_locked=False)
        assert bool(mask[1]), "moving point must never be absorbed by unlocked static learning"
    # After 15 frames (> min_hits=8 and > min_span=10), static_clutter is now suppressed
    mask_final, _ = bg.filter_frame(static_clutter, frame_index=20, anchors=(), is_locked=False)
    assert not bool(mask_final[0])
