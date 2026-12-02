"""SYNTHETIC unit tests for full-FOV moving-object clustering, causal multi-object tracking,
honest UNKNOWN_MOVING classification, switch bit-exact isolation, robustness, and strict causality.

All scenarios in this module are explicitly SYNTHETIC.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from na70_core.semantics import (
    ActiveWireContext,
    CausalMovingObjectTracker,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    MOTION_STATE_MOVING,
    MOTION_STATE_QUASI_STATIC,
    MOVING_OBJECT_STATE_COASTING,
    MOVING_OBJECT_STATE_CONFIRMED,
    SIZE_TIER_ELONGATED,
    SIZE_TIER_LARGE,
    SIZE_TIER_MEDIUM_UPRIGHT,
    SIZE_TIER_SMALL,
    SceneMovingObjectConfig,
    UNKNOWN_MOVING_LABEL,
    classify_size_tier,
    extract_scene_foreground_clusters,
    load_semantics_config,
)
from na70_core.wire import (
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)


def _make_upright_person_pts(
    center_xy: tuple[float, float],
    rng: np.random.Generator,
    n_pts: int = 28,
    height_m: float = 1.72,
    radius_m: float = 0.24,
    intensity: float = 42.0,
) -> np.ndarray:
    cx, cy = center_xy
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_pts)
    rad = rng.uniform(0.05, radius_m, size=n_pts)
    xs = cx + rad * np.cos(ang)
    ys = cy + rad * np.sin(ang)
    zs = rng.uniform(0.18, height_m, size=n_pts)
    inten = np.clip(rng.normal(intensity, 4.0, size=n_pts), 5.0, 250.0)
    return np.column_stack([xs, ys, zs, inten]).astype(np.float64)


def _make_box_object_pts(
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    rng: np.random.Generator,
    n_pts: int = 45,
    intensity: float = 85.0,
) -> np.ndarray:
    cx, cy, cz = center_xyz
    dx, dy, dz = size_xyz
    xs = rng.uniform(cx - 0.5 * dx, cx + 0.5 * dx, size=n_pts)
    ys = rng.uniform(cy - 0.5 * dy, cy + 0.5 * dy, size=n_pts)
    zs = rng.uniform(cz - 0.5 * dz, cz + 0.5 * dz, size=n_pts)
    inten = np.clip(rng.normal(intensity, 6.0, size=n_pts), 5.0, 250.0)
    return np.column_stack([xs, ys, zs, inten]).astype(np.float64)


def _make_composite_synthetic_sequence(
    *,
    n_bootstrap: int = 6,
    n_active: int = 45,
    seed: int = 20261128,
) -> tuple[list[np.ndarray], list[float], int]:
    """Build a SYNTHETIC composite scene:
    - Flat ground + static background perimeter fence at x = 68 m
    - Suspended thin wire at x = 42 m, y in [-3.2, 3.2], z = 1.45 m + 2 standing wire_holders at y = +/-4.1 m
    - Independent pedestrian runner jogging at x = 28 m, y from -9.0 m -> +3.6 m (~2.8 m/s)
    - Oversized non-human moving body (3.8 m x 1.8 m x 1.5 m) moving at x = 55 m, y from +10.0 m -> -1.2 m (~2.5 m/s)
    - Static flickering fence residual right next to the background fence (x = 67.55 m, y = -12.0 m)
    """
    rng = np.random.default_rng(seed)
    # Dense static ground grid
    gx, gy = np.meshgrid(np.linspace(12.0, 74.0, 32), np.linspace(-22.0, 22.0, 24))
    ground_base = np.column_stack([
        gx.ravel(),
        gy.ravel(),
        np.zeros(gx.size),
        np.full(gx.size, 36.0),
    ])
    # Static background fence at x = 68.0 m
    fy = np.linspace(-18.0, 18.0, 90)
    fz = np.linspace(0.2, 2.4, 8)
    fyg, fzg = np.meshgrid(fy, fz)
    fence_base = np.column_stack([
        np.full(fyg.size, 68.0),
        fyg.ravel(),
        fzg.ravel(),
        np.full(fyg.size, 65.0),
    ])

    frames: list[np.ndarray] = []
    times_s: list[float] = []
    total_f = n_bootstrap + n_active
    for fi in range(total_f):
        t = fi * 0.1
        g_pts = ground_base.copy()
        g_pts[:, :3] += rng.normal(0.0, 0.015, size=(len(g_pts), 3))
        f_pts = fence_base.copy()
        f_pts[:, :3] += rng.normal(0.0, 0.02, size=(len(f_pts), 3))
        chunks = [g_pts, f_pts]

        if fi >= n_bootstrap:
            k = fi - n_bootstrap
            dt = k * 0.1
            # 1. Suspended thin wire + 2 holders
            wy = np.linspace(-3.2, 3.2, 22)
            wire_pts = np.column_stack([
                np.full(len(wy), 42.0) + rng.normal(0.0, 0.015, size=len(wy)),
                wy + rng.normal(0.0, 0.02, size=len(wy)),
                np.full(len(wy), 1.45) + rng.normal(0.0, 0.015, size=len(wy)),
                np.full(len(wy), 48.0),
            ])
            h0 = _make_upright_person_pts((42.0, -4.15), rng, n_pts=24, height_m=1.70)
            h1 = _make_upright_person_pts((42.0, +4.15), rng, n_pts=24, height_m=1.70)

            # 2. Independent jogging runner (2.8 m/s along +Y)
            runner_y = -9.0 + 2.8 * dt
            runner_pts = _make_upright_person_pts((28.0, runner_y), rng, n_pts=26, height_m=1.74)

            # 3. Large non-human moving body (3.8 x 1.8 x 1.5 m, 2.5 m/s along -Y)
            large_y = 10.0 - 2.5 * dt
            large_pts = _make_box_object_pts((55.0, large_y, 1.05), (1.8, 3.8, 1.5), rng, n_pts=48)

            # 4. Static fence residual flickering just in front of background fence (bg-adjacent!)
            jitter_y = -12.0 + 0.12 * math.sin(fi * 0.7)
            fence_flicker = _make_box_object_pts((67.55, jitter_y, 1.2), (0.25, 1.4, 1.6), rng, n_pts=22, intensity=64.0)

            chunks.extend([wire_pts, h0, h1, runner_pts, large_pts, fence_flicker])

        frames.append(np.vstack(chunks).astype(np.float64))
        times_s.append(t)
    return frames, times_s, n_bootstrap


def test_scene_objects_config_validation_and_sha256():
    """SYNTHETIC: all 22 scene_objects_* YAML fields load cleanly, enter sha256, and reject invalid values."""
    wcfg_on = load_playground_wire_config()
    wcfg_off = load_playground_wire_config(overrides={"semantics": {"scene_objects_enabled": False}})
    assert wcfg_on.semantics.scene_objects_enabled is True
    assert wcfg_off.semantics.scene_objects_enabled is False
    assert wcfg_on.sha256() != wcfg_off.sha256()

    scfg_on = load_semantics_config()
    scfg_off = load_semantics_config(overrides={"scene_objects_enabled": False})
    assert scfg_on.scene_objects_max_tracks == 36
    assert scfg_on.scene_objects_max_range_m == 150.0
    assert scfg_on.sha256() != scfg_off.sha256()

    bad_cases = [
        {"scene_objects_enabled": "yes"},
        {"scene_objects_min_range_m": 100.0, "scene_objects_max_range_m": 95.0},
        {"scene_objects_min_cluster_points": 2},
        {"scene_objects_max_tracks": 0},
        {"scene_objects_max_speed_mps": 0.3, "scene_objects_moving_speed_mps": 0.45},
        {"scene_objects_static_suppress_prob": 1.2},
        {"scene_objects_max_moving_bg_adj": -0.1},
        {"scene_objects_window_frames": 999},
        {"scene_objects_unknown_typo": 1.0},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            load_playground_wire_config(overrides={"semantics": bad})
        if "scene_objects_window_frames" not in bad:
            with pytest.raises(ValueError):
                load_semantics_config(overrides=bad)


def test_composite_scene_wire_holders_runner_unknown_large_and_static_fence():
    """SYNTHETIC: full engine locks wire while tracking holders, runner, honest UNKNOWN_MOVING large target, and suppressing static fence residual."""
    frames, times_s, n_boot = _make_composite_synthetic_sequence()
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": n_boot}}
    )
    eng = PlaygroundWireEngine(cfg)
    rows = []
    for fi, (pts, ts) in enumerate(zip(frames, times_s)):
        r = eng.ingest_frame(fi, ts, pts)
        if r is not None:
            rows.append(r)

    post_rows = [r for r in rows if int(r["frame"]) >= n_boot + 15]
    assert len(post_rows) >= 4
    assert any(r["status"] == PLAYGROUND_STATUS_MEASURED for r in post_rows)

    all_objs = [o for r in post_rows for o in r.get("moving_objects", [])]
    assert len(all_objs) > 0
    assert all(o["is_causal"] is True for o in all_objs)

    # 1. Wire body must NOT be duplicated as thin_wire in moving_objects
    assert all(o["semantic_label"] != "thin_wire" for o in all_objs)

    # 2. Wire holders linked to active wire track
    holders = [o for o in all_objs if o["semantic_label"] == "wire_holder"]
    assert len(holders) >= 2
    assert all(o["linked_wire_track_id"] is not None for o in holders)

    # 3. Independent runner tracked as MOVING near x ~ 28 m
    runner_objs = [
        o for o in all_objs
        if o["motion_state"] == MOTION_STATE_MOVING
        and 24.0 <= float(o["center_m"][0]) <= 32.0
    ]
    assert len(runner_objs) >= 2
    assert any(o["semantic_label"] == "pedestrian_runner" for o in runner_objs)
    assert any(1.2 <= float(o["speed_mps"]) <= 4.5 for o in runner_objs)
    for ro in runner_objs:
        assert len(ro["forecast_05s_m"]) == 3 and all(math.isfinite(v) for v in ro["forecast_05s_m"])

    # 4. Large non-human moving body near x ~ 55 m MUST be honestly rejected as UNKNOWN_MOVING [LARGE]
    large_objs = [
        o for o in all_objs
        if o["motion_state"] == MOTION_STATE_MOVING
        and 51.0 <= float(o["center_m"][0]) <= 59.0
    ]
    assert len(large_objs) >= 2
    assert all(o["semantic_label"] == UNKNOWN_MOVING_LABEL for o in large_objs)
    assert all(o["semantic_is_unknown"] is True for o in large_objs)
    assert all(o["size_tier"] == SIZE_TIER_LARGE for o in large_objs)

    # 5. Static flickering fence residual near x ~ 67.5 m MUST NOT be emitted as MOVING
    fence_moving = [
        o for o in all_objs
        if o["motion_state"] == MOTION_STATE_MOVING and float(o["center_m"][0]) >= 64.0
    ]
    assert len(fence_moving) == 0
    assert any(int(r["moving_object_summary"]["suppressed_static_count"]) >= 1 for r in post_rows)


def test_small_elongated_and_low_conf_ood_rejected_honestly_as_unknown_moving():
    """SYNTHETIC: non-human SMALL/ELONGATED moving targets and ambiguous OOD probabilities map cleanly to UNKNOWN_MOVING."""
    assert classify_size_tier([0.4, 0.4, 0.35], 1.1) == SIZE_TIER_SMALL
    assert classify_size_tier([0.7, 0.6, 1.65], 1.75) == SIZE_TIER_MEDIUM_UPRIGHT
    assert classify_size_tier([3.5, 1.8, 1.5], 1.65) == SIZE_TIER_LARGE
    assert classify_size_tier([3.2, 0.5, 0.5], 0.8) == SIZE_TIER_ELONGATED

    cfg = SceneMovingObjectConfig(confirm_hits=2)
    tracker = CausalMovingObjectTracker(cfg)
    rng = np.random.default_rng(99)

    p_uniform = np.full(len(FG_CLASS_NAMES), 1.0 / len(FG_CLASS_NAMES), dtype=np.float64)
    p_fence = np.full(len(FG_CLASS_NAMES), 0.02, dtype=np.float64)
    p_fence[FG_CLASS_TO_ID["fence_wall_edge"]] = 0.88

    last_objs = []
    last_sum = {}
    for step_i in range(6):
        f_idx = step_i * 5
        t_s = f_idx * 0.1
        # Small moving object (0.45 x 0.45 x 0.40 m) moving at 2.4 m/s
        small_xyz = _make_box_object_pts((22.0, -4.0 + 2.4 * t_s, 1.0), (0.45, 0.45, 0.40), rng, n_pts=16)[:, :3]
        # Elongated moving object (3.0 x 0.45 x 0.50 m) moving at 2.0 m/s
        elong_xyz = _make_box_object_pts((35.0, 6.0 - 2.0 * t_s, 0.9), (0.45, 3.0, 0.50), rng, n_pts=24)[:, :3]
        # Static fence jittering in place (+/- 0.1 m)
        stat_xyz = _make_box_object_pts((48.0, 0.0 + 0.1 * ((-1) ** step_i), 1.2), (0.3, 1.5, 1.5), rng, n_pts=20)[:, :3]

        all_xyz = np.vstack([small_xyz, elong_xyz, stat_xyz])
        fids = np.full(len(all_xyz), f_idx, dtype=np.int64)
        ptimes = np.full(len(all_xyz), t_s, dtype=np.float64)
        clusters = extract_scene_foreground_clusters(all_xyz, frame_ids=fids, point_times_s=ptimes, cfg=cfg)
        assert len(clusters) == 3
        probs = []
        for cl in clusters:
            if cl.center_m[0] > 44.0:
                probs.append(p_fence)
            else:
                probs.append(p_uniform)
        last_objs, last_sum = tracker.step(clusters, np.vstack(probs), frame_index=f_idx, time_s=t_s)

    assert last_sum["suppressed_static_count"] >= 1
    assert len(last_objs) == 2
    labels = {o["semantic_label"] for o in last_objs}
    tiers = {o["size_tier"] for o in last_objs}
    assert labels == {UNKNOWN_MOVING_LABEL}
    assert tiers == {SIZE_TIER_SMALL, SIZE_TIER_ELONGATED}
    assert all(o["motion_state"] == MOTION_STATE_MOVING for o in last_objs)
    assert all(o["semantic_is_unknown"] is True for o in last_objs)

    # Verify COASTING transition when objects disappear for 1 tick
    coast_objs, _ = tracker.step([], np.empty((0, len(FG_CLASS_NAMES))), frame_index=30, time_s=3.0)
    assert len(coast_objs) == 2
    assert all(o["track_state"] == MOVING_OBJECT_STATE_COASTING for o in coast_objs)


def test_switch_isolation_bit_exact_m1_v9_and_wire_zero_degradation():
    """SYNTHETIC:
    - semantics.enabled=False is bit-exact M1;
    - scene_objects_enabled=False is bit-exact v9 with no moving_objects keys;
    - scene_objects_enabled=True produces bit-exact identical wire-tracking outputs as scene_objects_enabled=False.
    """
    frames, times_s, n_boot = _make_composite_synthetic_sequence(n_active=35, seed=777)

    cfg_m1 = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": n_boot}, "semantics": {"enabled": False}}
    )
    cfg_v9_off = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": n_boot}, "semantics": {"enabled": True, "scene_objects_enabled": False}}
    )
    cfg_v9_on = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": n_boot}, "semantics": {"enabled": True, "scene_objects_enabled": True}}
    )

    def _run(cfg):
        eng = PlaygroundWireEngine(cfg)
        out = []
        for fi, (pts, ts) in enumerate(zip(frames, times_s)):
            r = eng.ingest_frame(fi, ts, pts)
            if r is not None:
                out.append(r)
        return eng, out

    eng_m1_a, rows_m1_a = _run(cfg_m1)
    _, rows_m1_b = _run(cfg_m1)
    eng_off, rows_off = _run(cfg_v9_off)
    eng_on, rows_on = _run(cfg_v9_on)

    assert eng_m1_a._moving_obj_tracker is None
    assert eng_off._moving_obj_tracker is None
    assert eng_on._moving_obj_tracker is not None

    # 1. M1 bit-exact repeatability & zero semantic keys
    clean_m1_a = [{k: v for k, v in r.items() if k != "processing_ms"} for r in rows_m1_a]
    clean_m1_b = [{k: v for k, v in r.items() if k != "processing_ms"} for r in rows_m1_b]
    assert clean_m1_a == clean_m1_b
    assert all("semantics_enabled" not in r and "moving_objects" not in r for r in rows_m1_a)

    # 2. scene_objects_enabled=False has zero moving_objects keys
    assert all("moving_objects" not in r and "moving_object_summary" not in r for r in rows_off)
    assert any(r.get("semantics_enabled") is True for r in rows_off)

    # 3. scene_objects_enabled=True keeps EVERY wire-tracking field bit-exact identical to scene_objects_enabled=False
    assert len(rows_off) == len(rows_on)
    strip_keys = {"processing_ms", "moving_objects", "moving_object_summary"}
    for roff, ron in zip(rows_off, rows_on):
        assert {k: v for k, v in roff.items() if k not in strip_keys} == {
            k: v for k, v in ron.items() if k not in strip_keys
        }
        if ron.get("semantics_enabled"):
            assert "moving_objects" in ron and "moving_object_summary" in ron
            assert "tracked_runner_count" in ron


def test_robustness_empty_nan_out_of_order_and_max_tracks_cap():
    """SYNTHETIC: empty frames, NaN/Inf points, backward timestamps, and >max_tracks crowded scenes never crash or exceed caps."""
    cfg = SceneMovingObjectConfig(max_tracks=24, max_clusters_per_frame=20, confirm_hits=1)
    tracker = CausalMovingObjectTracker(cfg)
    rng = np.random.default_rng(1234)

    # Empty & NaN/Inf inputs
    assert extract_scene_foreground_clusters(np.empty((0, 3)), cfg=cfg) == []
    nan_pts = np.full((25, 3), np.nan, dtype=np.float64)
    assert extract_scene_foreground_clusters(nan_pts, cfg=cfg) == []
    inf_pts = np.full((25, 3), np.inf, dtype=np.float64)
    assert extract_scene_foreground_clusters(inf_pts, cfg=cfg) == []

    # Out-of-order timestamps & NaN time_s
    p_run = np.full((1, len(FG_CLASS_NAMES)), 0.02, dtype=np.float64)
    p_run[0, FG_CLASS_TO_ID["pedestrian_runner"]] = 0.88
    blob = _make_upright_person_pts((25.0, 0.0), rng, n_pts=20)[:, :3]
    cl1 = extract_scene_foreground_clusters(blob, frame_ids=np.full(len(blob), 10), point_times_s=np.full(len(blob), 1.0), cfg=cfg)
    objs1, _ = tracker.step(cl1, p_run, frame_index=10, time_s=1.0)
    objs2, _ = tracker.step(cl1, p_run, frame_index=8, time_s=0.5)   # backward frame & time
    objs3, _ = tracker.step(cl1, p_run, frame_index=15, time_s=float("nan"))  # NaN time
    for lst in (objs1, objs2, objs3):
        for o in lst:
            assert all(math.isfinite(v) for v in o["center_m"])
            assert all(math.isfinite(v) for v in o["velocity_mps"])
            assert all(math.isfinite(v) for v in o["forecast_05s_m"])

    # Crowded scene with 36 separate clusters across 2 ticks -> strictly capped at max_clusters_per_frame & max_tracks
    tracker.reset()
    for tick, base_x in enumerate((15.0, 40.0)):
        blobs = []
        for idx in range(25):
            row_i, col_i = divmod(idx, 5)
            blobs.append(_make_upright_person_pts((base_x + row_i * 4.0, -10.0 + col_i * 4.0), rng, n_pts=14)[:, :3])
        crowd = np.vstack(blobs)
        cls = extract_scene_foreground_clusters(crowd, frame_ids=np.full(len(crowd), tick * 5), point_times_s=np.full(len(crowd), tick * 0.5), cfg=cfg)
        assert len(cls) <= cfg.max_clusters_per_frame
        probs = np.tile(p_run, (len(cls), 1))
        objs, summ = tracker.step(cls, probs, frame_index=tick * 5, time_s=tick * 0.5)
        assert summ["active_internal_tracks"] <= cfg.max_tracks
        assert len(objs) <= cfg.max_tracks


def test_strict_causal_prefix_truncation_equivalence():
    """SYNTHETIC: truncating or perturbing future frames > K leaves all outputs for frames <= K bit-exact identical."""
    frames, times_s, n_boot = _make_composite_synthetic_sequence(n_active=40, seed=31415)
    cfg = load_playground_wire_config(overrides={"background": {"bootstrap_frames": n_boot}})

    eng_full = PlaygroundWireEngine(cfg)
    rows_full = {}
    for fi, (pts, ts) in enumerate(zip(frames, times_s)):
        r = eng_full.ingest_frame(fi, ts, pts)
        if r is not None:
            rows_full[fi] = r

    rng_p = np.random.default_rng(999)
    for cut_frame in (n_boot + 10, n_boot + 20, n_boot + 30):
        # 1. Prefix-only run stopping at cut_frame
        eng_pre = PlaygroundWireEngine(cfg)
        for fi in range(cut_frame + 1):
            r = eng_pre.ingest_frame(fi, times_s[fi], frames[fi])
            if r is not None:
                lhs = {k: v for k, v in r.items() if k != "processing_ms"}
                rhs = {k: v for k, v in rows_full[fi].items() if k != "processing_ms"}
                assert lhs == rhs

        # 2. Future-perturbed run (inject massive fake moving objects in all frames > cut_frame)
        eng_pert = PlaygroundWireEngine(cfg)
        for fi, (pts, ts) in enumerate(zip(frames, times_s)):
            pts_in = pts
            if fi > cut_frame:
                fake = _make_box_object_pts((20.0, -5.0 + 0.4 * (fi - cut_frame), 1.5), (3.0, 3.0, 2.0), rng_p, n_pts=80)
                pts_in = np.vstack([pts, fake])
            r = eng_pert.ingest_frame(fi, ts, pts_in)
            if r is not None and fi <= cut_frame:
                lhs = {k: v for k, v in r.items() if k != "processing_ms"}
                rhs = {k: v for k, v in rows_full[fi].items() if k != "processing_ms"}
                assert lhs == rhs


def test_far_opposite_track_runner_tracked_with_zero_wire_regression_and_strict_causality():
    """SYNTHETIC: opposite-track runner at 112 m (in front of 122 m fence) is tracked & recognized,
    far fence flicker stays suppressed, thin-wire mainline is 100% bit-exact, and prefix truncation is exact."""
    rng = np.random.default_rng(20261129)
    n_boot = 8
    n_active = 42
    # Flat playground ground spanning 12..135 m
    gx, gy = np.meshgrid(np.linspace(12.0, 134.0, 48), np.linspace(-26.0, 26.0, 26))
    ground_base = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size), np.full(gx.size, 36.0)])
    # Far static perimeter fence behind opposite track at x = 122 m
    fy, fz = np.meshgrid(np.linspace(-24.0, 24.0, 90), np.linspace(0.5, 2.6, 7))
    fence_base = np.column_stack([np.full(fy.size, 122.0), fy.ravel(), fz.ravel(), np.full(fy.size, 65.0)])

    frames: list[np.ndarray] = []
    times_s: list[float] = []
    for fi in range(n_boot + n_active):
        t = fi * 0.1
        g = ground_base.copy()
        g[:, :3] += rng.normal(0.0, 0.015, size=(len(g), 3))
        f = fence_base.copy()
        f[:, :3] += rng.normal(0.0, 0.02, size=(len(f), 3))
        chunks = [g, f]
        if fi >= n_boot:
            dt = (fi - n_boot) * 0.1
            # Mid-range suspended thin wire at 42 m
            wy = np.linspace(-3.2, 3.2, 22)
            wire = np.column_stack([
                np.full(len(wy), 42.0) + rng.normal(0.0, 0.015, size=len(wy)),
                wy + rng.normal(0.0, 0.02, size=len(wy)),
                np.full(len(wy), 1.45) + rng.normal(0.0, 0.015, size=len(wy)),
                np.full(len(wy), 48.0),
            ])
            h0 = _make_upright_person_pts((42.0, -4.15), rng, n_pts=20, height_m=1.70)
            h1 = _make_upright_person_pts((42.0, +4.15), rng, n_pts=20, height_m=1.70)
            # Far opposite-track runner jogging at x = 112 m (10 m in front of fence), 2.2 m/s along +Y
            far_y = -12.0 + 2.2 * dt
            far_runner = _make_upright_person_pts((112.0, far_y), rng, n_pts=8, height_m=1.68, radius_m=0.28)
            # Static far fence jitter right on x = 121.8 m -> must be suppressed
            far_flicker = _make_box_object_pts((121.8, -14.0 + 0.1 * math.sin(fi), 1.3), (0.25, 1.2, 1.4), rng, n_pts=10, intensity=64.0)
            chunks.extend([wire, h0, h1, far_runner, far_flicker])
        frames.append(np.vstack(chunks).astype(np.float64))
        times_s.append(t)

    cfg_on = load_playground_wire_config(overrides={"background": {"bootstrap_frames": n_boot}})
    cfg_off = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": n_boot}, "semantics": {"scene_objects_enabled": False}}
    )
    eng_on = PlaygroundWireEngine(cfg_on)
    eng_off = PlaygroundWireEngine(cfg_off)
    rows_on: dict[int, dict] = {}
    rows_off: dict[int, dict] = {}
    for fi, (pts, ts) in enumerate(zip(frames, times_s)):
        ron = eng_on.ingest_frame(fi, ts, pts)
        roff = eng_off.ingest_frame(fi, ts, pts)
        if ron is not None:
            rows_on[fi] = ron
        if roff is not None:
            rows_off[fi] = roff

    # 1. Thin-wire mainline 100% bit-exact zero degradation
    assert list(rows_on.keys()) == list(rows_off.keys())
    for fi in rows_on:
        w_on = {k: v for k, v in rows_on[fi].items() if k not in ("processing_ms", "moving_objects", "moving_object_summary")}
        w_off = {k: v for k, v in rows_off[fi].items() if k != "processing_ms"}
        assert w_on == w_off, f"thin-wire diff at frame {fi}"

    # 2. Opposite-track runner at ~112 m is tracked & classified as pedestrian_runner
    post_objs = [o for fi, r in rows_on.items() if fi >= n_boot + 15 for o in r.get("moving_objects", [])]
    far_runners = [
        o for o in post_objs
        if o["semantic_label"] == "pedestrian_runner" and 105.0 <= float(o["range_m"]) <= 120.0
    ]
    assert len(far_runners) >= 3, f"expected opposite-track runner at ~112 m, got {post_objs}"
    # Far static fence flicker around (121.8, -14.0) must not leak as moving object
    far_fence_fp = [
        o for o in post_objs
        if float(o["center_m"][0]) >= 120.0 and abs(float(o["center_m"][1]) - (-14.0)) <= 2.5
    ]
    assert len(far_fence_fp) == 0

    # 3. Strict causal prefix truncation equivalence with far-range buffer active
    cut_f = n_boot + 25
    eng_pre = PlaygroundWireEngine(cfg_on)
    for fi in range(cut_f + 1):
        r = eng_pre.ingest_frame(fi, times_s[fi], frames[fi])
        if r is not None:
            lhs = {k: v for k, v in r.items() if k != "processing_ms"}
            rhs = {k: v for k, v in rows_on[fi].items() if k != "processing_ms"}
            assert lhs == rhs
