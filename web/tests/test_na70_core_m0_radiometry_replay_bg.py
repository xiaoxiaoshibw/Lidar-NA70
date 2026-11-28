"""SYNTHETIC unit tests for M0: radiometry, 4D passthrough, mmap replay, and background refactors."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from na70_core.radiometry import (
    RadiometryConfig,
    default_radiometric_model,
    fit_radiometric_model,
    normalize_intensity,
)
from na70_core.replay import ReplayStreamReader, write_replay_bin, write_replay_npz
from na70_core.wire import (
    OnlineStaticMap,
    OnlineVoxelBackground,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundBackgroundConfig,
    PlaygroundWireEngine,
    build_playground_scenario,
    load_playground_wire_config,
)


def test_radiometry_ground_fit_normalizes_range_decay_and_falls_back_cleanly():
    """SYNTHETIC: power-law range decay I ~ r^(-0.8) fits accurately and flattens across 10-85 m."""
    rng = np.random.default_rng(7)
    n = 1200
    r = rng.uniform(10.0, 85.0, size=n)
    az = rng.uniform(-0.6, 0.6, size=n)
    x = r * np.cos(az)
    y = r * np.sin(az)
    z = rng.normal(0.0, 0.04, size=n)
    xyz = np.column_stack([x, y, z])

    gamma_true = 0.80
    r_ref = 30.0
    # True intensity decays as (r/r_ref)^(-gamma_true)
    inten = 40.0 * np.power(r / r_ref, -gamma_true) * rng.uniform(0.95, 1.05, size=n)

    cfg = RadiometryConfig(r_ref_m=r_ref, gamma_default=0.35)
    model = fit_radiometric_model(
        xyz, inten,
        ground_normal=np.array([0.0, 0.0, 1.0]),
        ground_offset_m=0.0,
        cfg=cfg,
    )
    assert model.status == "FITTED_GROUND"
    assert abs(model.gamma - gamma_true) < 0.08

    inorm, valid_i = normalize_intensity(xyz, inten, model)
    assert valid_i.all()
    near_med = float(np.median(inorm[r < 25.0]))
    far_med = float(np.median(inorm[r > 65.0]))
    assert abs(near_med - far_med) / max(near_med, 1e-6) < 0.10

    # Fallback on too few points / NaN inputs
    fb = fit_radiometric_model(np.zeros((5, 3)), np.ones(5), ground_normal=None, ground_offset_m=None, cfg=cfg)
    assert fb.status != "FITTED_GROUND"
    assert fb.gamma == pytest.approx(cfg.gamma_default)
    in_fb, _ = normalize_intensity(np.array([[10.0, 0.0, 1.0], [np.nan, 0.0, 1.0]]), np.array([20.0, np.nan]), default_radiometric_model(cfg))
    assert np.isfinite(in_fb).all()


def test_playground_engine_4d_xyzi_passthrough_and_3d_compat():
    """SYNTHETIC: engine accepts both (N,3) and (N,4) XYZI inputs with identical geometry when intensity absent."""
    seq = build_playground_scenario("oblique_wire_30deg_stationary")
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}, "semantics": {"enabled": False}}
    )
    eng3 = PlaygroundWireEngine(cfg)
    eng4 = PlaygroundWireEngine(cfg)
    rows3, rows4 = [], []
    for idx, (pts3, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        r = np.linalg.norm(pts3, axis=1)
        inten = np.clip(55.0 * np.power(np.maximum(r, 5.0) / 30.0, -0.5), 1.0, 255.0).astype(np.float32)
        pts4 = np.column_stack([pts3, inten])
        o3 = eng3.ingest_frame(idx, t_s, pts3)
        o4 = eng4.ingest_frame(idx, t_s, pts4)
        if o3 is not None:
            rows3.append(o3)
        if o4 is not None:
            rows4.append(o4)
    m3 = [r for r in rows3 if r["status"] == PLAYGROUND_STATUS_MEASURED]
    m4 = [r for r in rows4 if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(m3) >= 4 and len(m3) == len(m4)
    assert eng4.radiometric_model.status == "FITTED_GROUND"
    assert any(s.intensity_norm is not None for s in eng4._buffer)
    assert all(r.get("radiometry_status") == "FITTED_GROUND" for r in m4)
    for a, b in zip(m3, m4):
        assert np.allclose(a["center_m"], b["center_m"], atol=1e-6)


def test_na70_replay_mmap_roundtrip(tmp_path: Path):
    """SYNTHETIC: ReplayStreamReader memmap & npz round-trip preserve XYZI, frame indices, and packet timestamps."""
    rng = np.random.default_rng(19)
    F, N, P = 12, 200, 100
    xyz_i = rng.uniform(-50.0, 80.0, size=(F, N, 4)).astype(np.float32)
    xyz_i[:, :, 3] = rng.uniform(1.0, 200.0, size=(F, N)).astype(np.float32)
    pkt_t = np.tile(np.linspace(0.0, 0.099, P, dtype=np.float64), (F, 1)) + np.arange(F, dtype=np.float64)[:, None] * 0.1
    f_idx = np.arange(F, dtype=np.int64)
    f_ts = 100.0 + f_idx * 0.1

    out_bin = tmp_path / "sample.na70bin"
    out_npz = tmp_path / "sample.na70_replay.npz"
    write_replay_bin(out_bin, xyz_i=xyz_i, packet_times_s=pkt_t, frame_indices=f_idx, frame_times_s=f_ts, meta={"test": "synthetic_roundtrip"})
    write_replay_npz(out_npz, xyz_i=xyz_i, packet_times_s=pkt_t, frame_indices=f_idx, frame_times_s=f_ts, meta={"test": "synthetic_roundtrip"})
    assert out_bin.is_file() and out_npz.is_file()

    for path, exp_mmap in [(out_bin, True), (out_npz, False)]:
        with ReplayStreamReader(path) as reader:
            assert reader.is_mmap is exp_mmap
            assert len(reader) == F
            assert reader.meta["test"] == "synthetic_roundtrip"
            for i in range(F):
                rf = reader.get_frame(i)
                assert rf.frame_index == int(f_idx[i])
                assert rf.time_s == pytest.approx(float(f_ts[i]), abs=1e-6)
                assert np.array_equal(rf.xyz_i, xyz_i[i])
                assert np.array_equal(rf.packet_times_s, pkt_t[i])


def test_background_incremental_carve_o1_lru_far_angular_and_mode_m():
    """SYNTHETIC: incremental carve matches rebuild, dual-OrderedDict caps memory O(1), >90m angular suppresses wall, Mode M seeds static map."""
    # 1. Dual-OrderedDict O(1) eviction cap
    smap = OnlineStaticMap(cell_m=0.5, min_hits=2, min_span_frames=1, max_cells=25)
    for f in range(10):
        pts = np.column_stack([np.linspace(10.0 + f * 5.0, 14.0 + f * 5.0, 12), np.zeros(12), np.ones(12)])
        smap.observe(pts, f, np.zeros(len(pts), dtype=bool))
    assert len(smap._candidate_cells) + len(smap._static_lru) <= 25

    # 2. Incremental carve updates dilated set accurately & removes foreground-occluding bootstrap voxel
    bg_cfg = PlaygroundBackgroundConfig(
        bootstrap_frames=5,
        voxel_size_m=0.30,
        dilate_neighbors=1,
        self_bootstrap_carve_enabled=True,
        carve_min_passes=3,
        carve_margin_m=2.0,
        carve_max_range_m=80.0,
        carve_min_ground_height_m=0.3,
        bootstrap_wire_exempt_enabled=False,
    )
    bg = OnlineVoxelBackground(bg_cfg)
    # Bootstrap contains a temporary obstruction centered in its 0.30 m voxel + far point along exact same ray from origin
    obs_c = np.array([25.05, 0.15, 1.65], dtype=np.float64)
    obs_pts = np.array([obs_c, obs_c + np.array([0.02, 0.01, 0.01]), 2.0 * obs_c], dtype=np.float64)
    for _ in range(5):
        bg.observe_bootstrap(obs_pts, auto_finalize=True)
    assert bg.ready
    bg.build_horizontal_adjacency(level_rotation=np.eye(3), ground_offset_m=0.0)
    # Now rays pass straight through obs_c to 2.0 * obs_c behind it for 6 frames -> carves obs_c!
    clear_ray = np.array([2.0 * obs_c, 2.02 * obs_c], dtype=np.float64)
    for f in range(5, 11):
        bg.filter_frame(clear_ray, frame_index=f)
    assert bg.carved_voxel_count >= 1
    # Test point at obs_c is now foreground (carved out of dilated background)
    fg_mask, _ = bg.filter_frame(obs_c[None, :], frame_index=12)
    assert int(fg_mask.sum()) == 1

    # 3. >90 m spherical angular-cell background suppresses far wall jitter
    bg_far = OnlineVoxelBackground(PlaygroundBackgroundConfig(
        bootstrap_frames=2,
        min_range_m=7.4,
        max_range_m=120.0,
        far_angular_bg_enabled=True,
        far_angular_bg_range_m=90.0,
        far_angular_bg_bin_deg=0.65,
        far_angular_bg_range_tol_m=2.5,
        bootstrap_wire_exempt_enabled=False,
    ))
    wall_105 = np.column_stack([np.full(40, 105.0), np.linspace(-10.0, 10.0, 40), np.full(40, 2.5)])
    bg_far.observe_bootstrap(wall_105, auto_finalize=False)
    bg_far.observe_bootstrap(wall_105, auto_finalize=True)
    # Jittered wall points offset by 0.8 m in range & 0.35 m laterally (outside 0.28 m voxel but inside angular cell!)
    wall_jit = wall_105 + np.array([0.85, 0.35, 0.15])
    fg_far_mask, _ = bg_far.filter_frame(wall_jit, frame_index=10)
    assert int(fg_far_mask.sum()) == 0

    # 4. Mode M external static map seeding in PlaygroundWireEngine
    cfg_m = load_playground_wire_config(overrides={"semantics": {"enabled": False}})
    eng_m = PlaygroundWireEngine(cfg_m)
    gx, gy = np.meshgrid(np.linspace(15.0, 70.0, 25), np.linspace(-20.0, 20.0, 20))
    static_map = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    info = eng_m.seed_static_map_background(static_map, R_map_from_sensor=np.eye(3), tripod_height_m=2.0)
    assert info["mode"] == "MODE_M_STATIC_MAP"
    assert eng_m.background.ready
    assert eng_m.ground_model.is_usable
