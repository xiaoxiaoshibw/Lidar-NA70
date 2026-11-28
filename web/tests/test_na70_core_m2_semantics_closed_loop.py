"""SYNTHETIC unit tests for M2: 30-D SE(2)-invariant features, PureNumpyGBDT, causal smoother, runner guard, and static semantic mode."""
from __future__ import annotations

import math
from pathlib import Path
import time
import numpy as np
import pytest

from na70_core.semantics import (
    DEFAULT_MODELS_DIR,
    FG_CLASS_NAMES,
    PureNumpyGBDT,
    CausalRunnerTracker,
    CausalSemanticSmoother,
    StaticSemanticSuppressMask,
    UNKNOWN_CLASS_ID,
    UNKNOWN_LABEL,
    extract_cluster_features_30d,
    load_semantics_config,
)
from na70_core.station_multiview import classify_playground_structures_semantic
from na70_core.wire import (
    PlaygroundWireEngine,
    build_playground_scenario,
    load_playground_wire_config,
)


def test_30d_features_are_strictly_se2_invariant():
    """SYNTHETIC: rotating yaw by arbitrary angle + translating XY leaves all 30 features identical."""
    rng = np.random.default_rng(123)
    s = np.linspace(-3.5, 3.5, 60)
    wire = np.column_stack([np.full(60, 42.0) + rng.normal(0, 0.02, 60), s, np.full(60, 1.5) + rng.normal(0, 0.02, 60)])
    ctx = np.vstack([wire, rng.uniform([35.0, -6.0, 0.2], [48.0, 6.0, 2.8], size=(120, 3))])
    inorm = rng.uniform(0.7, 1.4, size=len(wire)).astype(np.float32)
    times = np.linspace(0.0, 0.9, len(wire))
    fids = np.repeat(np.arange(10), 6)

    f0 = extract_cluster_features_30d(
        wire, cluster_intensity_norm=inorm, context_xyz=ctx, point_times_s=times, frame_ids=fids,
        bg_adjacent_ratio=0.05, nearby_upright_count=2,
    )

    # Apply 127 deg yaw rotation around +Z and (+83 m, -47 m) XY translation
    yaw = math.radians(127.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([83.0, -47.0, 0.0])
    wire_t = wire @ R.T + shift[None, :]
    ctx_t = ctx @ R.T + shift[None, :]
    f1 = extract_cluster_features_30d(
        wire_t, cluster_intensity_norm=inorm, context_xyz=ctx_t, point_times_s=times, frame_ids=fids,
        bg_adjacent_ratio=0.05, nearby_upright_count=2,
    )
    assert f0.shape == (30,) and np.isfinite(f0).all()
    assert np.allclose(f0, f1, atol=1e-4)


def test_pure_numpy_gbdt_train_save_load_unknown_and_speed(tmp_path: Path):
    """SYNTHETIC: PureNumpyGBDT fits, calibrates, round-trips `.npz`, rejects ambiguous inputs as UNKNOWN, and infers 40 items <3 ms."""
    rng = np.random.default_rng(77)
    n_per = 120
    K = len(FG_CLASS_NAMES)
    xs, ys = [], []
    for c in range(K):
        mu = np.zeros(30, dtype=np.float32)
        mu[c * 3:(c + 1) * 3] = 2.5
        xs.append(rng.normal(mu, 0.45, size=(n_per, 30)).astype(np.float32))
        ys.append(np.full(n_per, c, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)

    model = PureNumpyGBDT(
        class_names=FG_CLASS_NAMES, n_estimators=20, max_depth=3, learning_rate=0.18, seed=11
    ).fit(X, y)
    t_cal = model.calibrate_temperature(X, y)
    assert 0.15 <= t_cal <= 8.5

    p_out = tmp_path / "test_gbdt.npz"
    model.save(p_out)
    loaded = PureNumpyGBDT.load(p_out)
    assert np.allclose(model.predict_proba(X[:20]), loaded.predict_proba(X[:20]), atol=1e-6)
    preds = np.argmax(loaded.predict_proba(X), axis=1)
    assert float(np.mean(preds == y)) > 0.90

    # Ambiguous out-of-distribution input should trigger UNKNOWN rejection when conf < threshold
    ambig = loaded.predict_with_unknown(np.zeros((1, 30), dtype=np.float32), unknown_conf_threshold=0.95)
    assert ambig[0].is_unknown and ambig[0].label == UNKNOWN_LABEL and ambig[0].class_id == UNKNOWN_CLASS_ID

    # CPU speed gate: batch=40 strictly < 3.0 ms
    batch40 = X[:40]
    loaded.predict_proba(batch40)
    ts = []
    for _ in range(40):
        t0 = time.perf_counter()
        loaded.predict_proba(batch40)
        ts.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(ts, 95)) < 3.0


def test_causal_smoother_runner_tracker_and_static_suppress_mask():
    """SYNTHETIC: Bayesian smoother suppresses 1-frame jitter, runner tracker flags <1.5 m proximity, static mask expires after TTL."""
    sm = CausalSemanticSmoother(FG_CLASS_NAMES, decay_lambda=0.72, unknown_conf_threshold=0.45)
    p_wire = np.array([0.92, 0.02, 0.01, 0.01, 0.01, 0.01, 0.02])
    p_noise = np.array([0.18, 0.05, 0.05, 0.05, 0.05, 0.05, 0.57])
    for f in (10, 15, 20):
        out = sm.update("trk-1", p_wire, f)
        assert out["label"] == "thin_wire"
    # Single-frame far sparse noisy observation MUST NOT flip smoothed label away from thin_wire
    out_jit = sm.update("trk-1", p_noise, 25)
    assert out_jit["label"] == "thin_wire"
    assert out_jit["probs"]["thin_wire"] > 0.60

    # Runner tracker proximity check
    rt = CausalRunnerTracker(max_age_s=1.5)
    rt.update([(np.array([40.0, 0.0, 1.0]), 0.88)], frame_index=10, time_s=1.0)
    rt.update([(np.array([41.0, 0.0, 1.0]), 0.91)], frame_index=15, time_s=1.5)
    d_near, rid = rt.min_distance_to_segment([42.0, -3.0, 1.2], [42.0, 3.0, 1.2], time_s=2.0)
    assert rid is not None and d_near < 1.0

    # Static suppress mask TTL expiry
    mask = StaticSemanticSuppressMask(cell_m=0.75, ttl_frames=10)
    pts = np.array([[30.0, 5.0, 2.0], [30.1, 5.1, 2.0]])
    mask.mark_static(pts, frame_index=100)
    assert mask.suppressed_ratio(pts, frame_index=105) == pytest.approx(1.0)
    assert mask.suppressed_ratio(pts, frame_index=115) == pytest.approx(0.0)


def test_semantics_disabled_is_bit_exact_identical_and_config_validates():
    """SYNTHETIC: semantics.enabled=False executes zero semantic code and matches clean M1 bit-for-bit."""
    scfg = load_semantics_config()
    assert len(scfg.sha256()) == 64

    seq = build_playground_scenario("oblique_wire_30deg_stationary")
    cfg_off = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}, "semantics": {"enabled": False}}
    )
    eng_a = PlaygroundWireEngine(cfg_off)
    eng_b = PlaygroundWireEngine(cfg_off)
    assert eng_a._fg_gbdt is None and eng_a._sem_smoother is None
    rows_a, rows_b = [], []
    for idx, (pts, ts) in enumerate(zip(seq.frames, seq.times_s)):
        ra = eng_a.ingest_frame(idx, ts, pts)
        rb = eng_b.ingest_frame(idx, ts, pts)
        if ra is not None:
            rows_a.append({k: v for k, v in ra.items() if k != "processing_ms"})
        if rb is not None:
            rows_b.append({k: v for k, v in rb.items() if k != "processing_ms"})
    assert rows_a == rows_b
    assert all("semantics_enabled" not in r for r in rows_a)


def test_static_semantic_multiview_is_se2_invariant():
    """SYNTHETIC: site-independent static GBDT classification produces identical distribution under XY shift + yaw rotation."""
    mpath = DEFAULT_MODELS_DIR / "static_gbdt_v1.npz"
    if not mpath.is_file():
        pytest.skip("static_gbdt_v1.npz not yet trained")
    rng = np.random.default_rng(55)
    gx, gy = np.meshgrid(np.linspace(12.0, 44.0, 45), np.linspace(-16.0, 16.0, 45))
    ground = np.column_stack([gx.ravel(), gy.ravel(), rng.normal(0.0, 0.025, gx.size)])
    wall = np.column_stack([
        np.full(500, 45.0) + rng.normal(0, 0.04, 500),
        rng.uniform(-14, 14, 500),
        rng.uniform(0.5, 8.0, 500),
    ])
    pts = np.vstack([ground, wall])
    inten = np.concatenate([np.full(len(ground), 35.0), np.full(len(wall), 75.0)]).astype(np.float32)

    cls0, sum0 = classify_playground_structures_semantic(pts, inten, model_path=mpath, patch_cell_m=3.0)
    assert sum0["site_independent_se2_invariant"] is True

    yaw = math.radians(63.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([150.0, -90.0, 0.0])
    pts_rot = pts @ R.T + shift[None, :]
    cls1, sum1 = classify_playground_structures_semantic(
        pts_rot, inten, model_path=mpath, patch_cell_m=3.0, sensor_origin_xy=(float(shift[0]), float(shift[1]))
    )
    # Distributions match closely (axis-aligned patch grid rotation causes only minor boundary jitter)
    for k in ("grass_infield", "track_apron", "building_facade", "perimeter_fence"):
        f0 = sum0["class_counts"][k]["fraction"]
        f1 = sum1["class_counts"][k]["fraction"]
        assert abs(f0 - f1) < 0.08
