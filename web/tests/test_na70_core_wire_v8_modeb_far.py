"""SYNTHETIC unit, adversarial, and end-to-end tests for thin-wire v8:
  - v8 schema validation, v1-v7 backward compatibility, and legacy clamping
  - Mode B strictly causal free-space ray-traversal carving (evicts departed
    bootstrap wire ghosts, preserves continuously hit static walls, never runs
    in Mode A external background, and keeps empty-field false locks at 0)
  - OnlineStaticMap horizontal adjacency and moving-state static learning
  - Holder endpoint deduplication (< dedup_holder_distance_m) & vertical velocity clamp
  - Far-range relock/tentative window bounds (62-95 m, excluding 110+ m walls)
    and split-holder relock corridor recovery + clutter rejection
  - S2 receding radial deskew window scheduling (DESKEW_FAR_MEDIUM radial guard,
    DESKEW_RECEDING_MID, DESKEW_SPARSE_EXPAND) with strict causal audit
  - Primary track handoff after expiry (prev_primary_id=None -> ACQUIRED)
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V6,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V7,
    compute_deskew_target_window,
    load_playground_wire_config,
    select_dynamic_window_with_reason,
    validate_playground_wire_config_dict,
)
from na70_core.wire.background import CorridorAnchor, OnlineVoxelBackground
from na70_core.wire.holder_separation import separate_holders_and_body

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from run_playground_wire_tracker import audit_causal_invariants  # noqa: E402


def _make_held_wire_pts(
    rng: np.random.Generator,
    center: np.ndarray,
    direction: np.ndarray,
    *,
    bare_span_m: float = 2.6,
    holder_offset_m: float = 1.75,
    n_wire_pts: int = 16,
    n_holder0_pts: int = 24,
    n_holder1_pts: int = 24,
    wire_noise_m: float = 0.015,
    holder_height_m: float = 1.45,
) -> np.ndarray:
    """SYNTHETIC single-frame point cloud of a held horizontal wire."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    c = np.asarray(center, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    lat = np.cross(d, up)
    lat /= max(float(np.linalg.norm(lat)), 1e-12)

    parts = []
    if n_wire_pts > 0:
        s_vals = np.linspace(-0.5 * bare_span_m, 0.5 * bare_span_m, n_wire_pts)
        wire = (
            c[None, :]
            + s_vals[:, None] * d[None, :]
            + rng.normal(0.0, wire_noise_m, size=(n_wire_pts, 1)) * lat[None, :]
            + rng.normal(0.0, wire_noise_m, size=(n_wire_pts, 1)) * up[None, :]
        )
        parts.append(wire)

    for sign, n_h in ((-1.0, n_holder0_pts), (+1.0, n_holder1_pts)):
        if n_h <= 0:
            continue
        hc = c + sign * holder_offset_m * d
        z_off = rng.uniform(-0.85, holder_height_m - 0.85, size=(n_h, 1))
        a_off = rng.normal(0.0, 0.08, size=(n_h, 1))
        l_off = rng.normal(0.0, 0.08, size=(n_h, 1))
        parts.append(hc[None, :] + a_off * d[None, :] + l_off * lat[None, :] + z_off * up[None, :])

    return np.vstack(parts) if parts else np.empty((0, 3), dtype=np.float64)


def _make_ground_and_wall_pts(
    rng: np.random.Generator,
    *,
    n_ground: int = 600,
    wall_x_m: float = 88.0,
    wall_y_span: tuple[float, float] = (-18.0, 18.0),
    wall_z_span: tuple[float, float] = (0.0, 4.5),
    n_wall: int = 500,
) -> np.ndarray:
    """SYNTHETIC flat ground (z=0) + persistent solid back wall."""
    gx = rng.uniform(12.0, 82.0, size=(n_ground, 1))
    gy = rng.uniform(-18.0, 18.0, size=(n_ground, 1))
    gz = rng.normal(0.0, 0.015, size=(n_ground, 1))
    ground = np.hstack([gx, gy, gz])

    wx = np.full((n_wall, 1), wall_x_m) + rng.normal(0.0, 0.02, size=(n_wall, 1))
    wy = rng.uniform(wall_y_span[0], wall_y_span[1], size=(n_wall, 1))
    wz = rng.uniform(wall_z_span[0], wall_z_span[1], size=(n_wall, 1))
    wall = np.hstack([wx, wy, wz])
    return np.vstack([ground, wall])


def test_v8_config_schema_and_v1_to_v7_backward_compatibility():
    cfg = load_playground_wire_config()
    assert cfg.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG
    d_v8 = cfg.to_dict()
    d_v8["schema_version"] = "na70-wire-playground-config-v8"
    assert validate_playground_wire_config_dict(d_v8).schema_version == "na70-wire-playground-config-v8"
    assert cfg.background.self_bootstrap_carve_enabled is True
    assert cfg.background.carve_angle_bin_deg == pytest.approx(0.30)
    assert cfg.background.carve_margin_m == pytest.approx(2.0)
    assert cfg.background.carve_min_passes == 5
    assert cfg.background.moving_static_learn_enabled is True
    assert cfg.background.include_online_static_in_adjacency is True
    assert cfg.window.relock_far_frames == 15
    assert cfg.window.relock_far_max_range_m == pytest.approx(95.0)
    assert cfg.window.tentative_far_frames == 15
    assert cfg.window.static_far_short_fallback_frames == 10
    assert cfg.holder_separation.dedup_holder_distance_m == pytest.approx(1.0)
    assert cfg.tracking.max_vertical_speed_mps == pytest.approx(0.45)
    assert cfg.tracking.relock_corridor_search_enabled is True
    assert cfg.deskew.far_medium_max_speed_mps == pytest.approx(1.65)
    assert cfg.deskew.far_medium_min_radial_speed_mps == pytest.approx(-0.25)
    assert cfg.deskew.receding_window_enabled is True
    assert cfg.deskew.sparse_expand_fallback_enabled is True

    # v7 payload without any v8 keys loads cleanly with v8 defaults
    d_v7 = cfg.to_dict()
    d_v7["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V7
    for k in (
        "moving_static_learn_enabled",
        "include_online_static_in_adjacency",
        "self_bootstrap_carve_enabled",
        "carve_angle_bin_deg",
        "carve_margin_m",
        "carve_min_passes",
        "carve_max_range_m",
        "carve_min_ground_height_m",
        "carve_rebuild_batch",
    ):
        d_v7["background"].pop(k, None)
    for k in ("relock_far_frames", "relock_far_max_range_m", "tentative_far_frames", "static_far_short_fallback_frames"):
        d_v7["window"].pop(k, None)
    d_v7["holder_separation"].pop("dedup_holder_distance_m", None)
    for k in (
        "far_acquire_range_m",
        "far_acquire_short_wire_max_vspread_m",
        "far_acquire_max_body_vertical_spread_m",
        "tracking_shell_end_pad_m",
        "tracking_shell_min_points",
    ):
        d_v7["support"].pop(k, None)
    for k in ("max_vertical_speed_mps", "far_coast_range_m", "far_velocity_decay_grace_misses", "relock_corridor_search_enabled"):
        d_v7["tracking"].pop(k, None)
    for k in (
        "far_medium_max_speed_mps",
        "far_medium_window_frames",
        "far_medium_min_radial_speed_mps",
        "receding_window_enabled",
        "receding_min_radial_speed_mps",
        "receding_min_range_m",
        "receding_window_frames",
        "sparse_expand_fallback_enabled",
        "sparse_expand_window_frames",
        "sparse_expand_min_range_m",
    ):
        d_v7["deskew"].pop(k, None)

    loaded_v7 = validate_playground_wire_config_dict(d_v7)
    assert loaded_v7.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG_V7
    assert loaded_v7.background.self_bootstrap_carve_enabled is True
    assert loaded_v7.window.relock_far_frames == 15

    # Legacy small buffer clamps omitted v8 window defaults safely
    d_small = dict(d_v7)
    d_small["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V6
    d_small["window"] = {**d_v7["window"], "max_frames": 10, "max_buffered_frames": 12, "static_far_frames": 10}
    d_small["deskew"] = {**d_v7["deskew"], "far_slow_window_frames": 10, "window_frames": 8}
    loaded_small = validate_playground_wire_config_dict(d_small)
    assert loaded_small.window.relock_far_frames <= 12
    assert loaded_small.window.tentative_far_frames <= 12
    assert loaded_small.deskew.far_medium_window_frames <= 12

    # Explicit invalid v8 fields raise ValueError
    for section, key, bad_val in (
        ("background", "carve_min_passes", 0),
        ("background", "carve_angle_bin_deg", 0.0),
        ("window", "relock_far_max_range_m", 0.0),
        ("support", "tracking_shell_min_points", 0),
        ("tracking", "max_vertical_speed_mps", -0.5),
        ("deskew", "far_medium_min_radial_speed_mps", float("nan")),
    ):
        bad = cfg.to_dict()
        bad[section][key] = bad_val
        with pytest.raises(ValueError, match=key):
            validate_playground_wire_config_dict(bad)


def test_modeb_causal_freespace_carving_evicts_departed_wire_and_preserves_static_wall():
    """SYNTHETIC: Mode B self-bootstrap absorbs stationary wire, then carves ghosts once departed
    so returning wire stays locked; static walls and Mode A external background are untouched."""
    rng = np.random.default_rng(801)
    base_cfg = load_playground_wire_config()
    cfg_on = replace(
        base_cfg,
        background=replace(
            base_cfg.background,
            bootstrap_frames=20,
            carve_min_passes=4,
            carve_rebuild_batch=2,
            carve_angle_bin_deg=0.45,
            carve_margin_m=1.5,
        ),
    )
    cfg_off = replace(
        cfg_on,
        background=replace(cfg_on.background, self_bootstrap_carve_enabled=False),
    )

    home_center = np.array([68.0, 0.0, 1.4], dtype=np.float64)
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    static_pillar_center = np.array([50.0, -10.0, 1.6], dtype=np.float64)

    frames = []
    for f in range(160):
        bg_pts = _make_ground_and_wall_pts(rng, n_ground=500, wall_x_m=88.0, n_wall=650)
        # Persistent static pillar at 50 m (stays occupied every frame -> must never be carved)
        pillar = static_pillar_center[None, :] + rng.normal(0.0, 0.06, size=(35, 3))
        if f < 25:
            y_c = 0.0  # Stationary during Mode B bootstrap -> baked into background!
        elif f < 65:
            # Walk laterally to y = +10 m so rays pass through y=0 onto 88 m back wall
            y_c = min(10.0, (f - 25) * 0.35)
        elif f < 105:
            # Stay at y = +10 m while rays keep passing behind y=0
            y_c = 10.0
        elif f < 130:
            # Walk back smoothly to home y = 0 m
            y_c = max(0.0, 10.0 - (f - 105) * 0.40)
        else:
            # Stand back at original bootstrap home spot y = 0 m!
            y_c = 0.0
        c_now = np.array([68.0, y_c, 1.4], dtype=np.float64)
        wire_pts = _make_held_wire_pts(rng, c_now, direction, bare_span_m=3.4, holder_offset_m=2.1)
        # Ensure dense rays pass straight behind the home spot onto the 88 m wall when away
        extra_rays = np.column_stack([
            np.full(140, 88.0),
            rng.uniform(-4.0, 4.0, size=140),
            rng.uniform(0.5, 3.0, size=140),
        ])
        frames.append((f, f * 0.1, np.vstack([bg_pts, pillar, wire_pts, extra_rays])))

    eng_on = PlaygroundWireEngine(cfg_on)
    eng_off = PlaygroundWireEngine(cfg_off)
    rows_on, rows_off = [], []
    for f, ts, pts in frames:
        r1 = eng_on.ingest_frame(f, ts, pts)
        r2 = eng_off.ingest_frame(f, ts, pts)
        if r1 is not None:
            rows_on.append(r1)
        if r2 is not None:
            rows_off.append(r2)

    aud_on = audit_causal_invariants(rows_on, cfg_on.tracking.max_direct_age_frames, deskew_cfg=cfg_on.deskew)
    assert aud_on["passed"] is True, aud_on["violations"]
    assert eng_on.background.carved_voxel_count > 0
    assert eng_off.background.carved_voxel_count == 0

    # Static pillar at (50, -10, 1.6) must still be suppressed by background (never carved!)
    pillar_probe = static_pillar_center[None, :] + np.zeros((10, 3))
    mask_pillar, _ = eng_on.background.filter_frame(pillar_probe, frame_index=161, allow_online_learning=False)
    assert int(mask_pillar.sum()) == 0

    # Returning to original bootstrap home spot (f >= 130): carved Mode B stays locked!
    ret_on = [r for r in rows_on if r["frame"] >= 130 and r["status"] == PLAYGROUND_STATUS_MEASURED]
    ret_off = [r for r in rows_off if r["frame"] >= 130 and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(ret_on) >= 5
    assert len(ret_on) > len(ret_off)

    # Mode A external seeding MUST never trigger carving
    eng_ext = PlaygroundWireEngine(cfg_on)
    eng_ext.seed_external_background([pts for _, _, pts in frames[:20]])
    for f, ts, pts in frames[20:80]:
        eng_ext.ingest_frame(f, ts, pts)
    assert eng_ext.background.carved_voxel_count == 0

    # Adversarial empty field (ground + wall + static pillar only): 0 false locks with carving ON
    eng_empty = PlaygroundWireEngine(cfg_on)
    empty_rows = []
    for f in range(90):
        pts_e = np.vstack([
            _make_ground_and_wall_pts(rng, n_ground=500, wall_x_m=88.0, n_wall=500),
            static_pillar_center[None, :] + rng.normal(0.0, 0.06, size=(35, 3)),
        ])
        re = eng_empty.ingest_frame(f, f * 0.1, pts_e)
        if re is not None:
            empty_rows.append(re)
    assert all(r["status"] != PLAYGROUND_STATUS_MEASURED for r in empty_rows)


def test_online_static_adjacency_and_moving_static_learning():
    """SYNTHETIC: moving_static_learn promotes off-corridor static clutter while protecting wire corridor."""
    base_cfg = load_playground_wire_config()
    bg_cfg = replace(
        base_cfg.background,
        bootstrap_frames=5,
        online_static_min_hits=5,
        online_static_min_span_frames=4,
        unlocked_static_min_hits=5,
        unlocked_static_min_span_frames=4,
        moving_static_learn_enabled=True,
        include_online_static_in_adjacency=True,
        self_bootstrap_carve_enabled=False,
    )
    bg = OnlineVoxelBackground(bg_cfg)
    for _ in range(5):
        bg.observe_bootstrap(np.array([[20.0, 0.0, 0.0]], dtype=np.float64))
    assert bg.ready

    clutter = np.array([[45.0, 8.0, 1.5], [45.1, 8.0, 1.5], [45.2, 8.0, 1.5]], dtype=np.float64)
    wire = np.array([[45.0, -2.0, 1.5], [45.0, 0.0, 1.5], [45.0, 2.0, 1.5]], dtype=np.float64)
    anchor = CorridorAnchor.from_endpoints((45.0, -2.0, 1.5), (45.0, 2.0, 1.5), radius_m=1.6, end_pad_m=2.0)

    # Feed 10 frames while track is moving at 1.4 m/s: off-corridor clutter promoted, wire protected!
    for f in range(10, 20):
        pts = np.vstack([clutter, wire])
        fg_mask, _ = bg.filter_frame(pts, frame_index=f, anchors=[anchor], is_locked=True, track_speed_mps=1.4)
        # Protected wire points must stay foreground on every frame
        assert bool(np.all(fg_mask[len(clutter):]))
    assert len(bg.static_map.static_cells) > 0
    # Nearby point horizontally adjacent (0.4 m away) to promoted online static clutter must trigger bg_adjacent_ratio
    probe_near_clutter = np.array([[45.4, 8.2, 1.5], [45.5, 8.2, 1.5]], dtype=np.float64)
    assert bg.background_adjacent_ratio(probe_near_clutter) > 0.5
    # Protected wire points themselves must have 0 background adjacency
    assert bg.background_adjacent_ratio(wire) == pytest.approx(0.0)


def test_holder_deduplication_and_vertical_velocity_clamp():
    """SYNTHETIC: duplicate holder selected at both ends is deduplicated; vertical velocity spikes clamped."""
    rng = np.random.default_rng(802)
    cfg = load_playground_wire_config()
    center = np.array([50.0, 0.0, 1.5], dtype=np.float64)
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Short 2.4 m bare wire with ONE dense vertical holder near center-left (inside both 1.8 m end regions!)
    s_vals = np.linspace(-1.2, 1.2, 18)
    wire = center[None, :] + s_vals[:, None] * direction[None, :] + rng.normal(0.0, 0.01, size=(18, 3))
    single_holder = (
        (center + np.array([0.0, -0.35, 0.0]))[None, :]
        + np.column_stack([
            rng.normal(0.0, 0.07, size=60),
            rng.normal(0.0, 0.07, size=60),
            rng.uniform(-0.7, 0.8, size=60),
        ])
    )
    cloud = np.vstack([wire, single_holder])
    sep = separate_holders_and_body(
        cloud,
        np.arange(len(cloud), dtype=np.int64),
        center,
        direction,
        cfg.holder_separation,
        up_vector=up,
    )
    assert len(sep.holder_candidates) <= 1

    # Vertical velocity clamp test: sudden +1.5 m vertical jump in 0.5 s must be clamped to <= max_vertical_speed_mps
    trk = CausalVelocityWireTracker(cfg.tracking, nominal_fps=10.0)
    def _cand(c_xyz):
        p0 = (c_xyz[0], c_xyz[1] - 2.0, c_xyz[2])
        p1 = (c_xyz[0], c_xyz[1] + 2.0, c_xyz[2])
        return {
            "center_m": list(c_xyz),
            "direction": [0.0, 1.0, 0.0],
            "span_m": 4.0,
            "measured_segment_m": [list(p0), list(p1)],
            "center_range_m": float(np.linalg.norm(c_xyz)),
            "nearest_distance_m": float(np.linalg.norm(c_xyz)),
            "rms_orthogonal_m": 0.04,
            "p95_orthogonal_m": 0.08,
            "coverage_fraction": 0.9,
            "largest_internal_gap_m": 0.4,
            "support_point_count": 30,
            "occupied_bins": 8,
            "linearity": 0.98,
            "holder_candidates": [],
        }

    trk.step(0, 0.0, [_cand([74.0, 0.0, 1.5])], up_vector=up)
    trk.step(5, 0.5, [_cand([74.5, 0.0, 1.5])], up_vector=up)
    row_jump = trk.step(10, 1.0, [_cand([75.0, 0.0, 3.0])], up_vector=up)
    assert row_jump["status"] == PLAYGROUND_STATUS_MEASURED
    v = np.asarray(row_jump["velocity_mps"], dtype=np.float64)
    assert abs(float(v @ up)) <= cfg.tracking.max_vertical_speed_mps + 1e-6
    assert v[0] > 0.4  # Horizontal radial velocity preserved


def test_far_range_relock_bounds_and_split_holder_corridor_recovery():
    """SYNTHETIC: RELOCK_FAR/TENTATIVE_FAR stay bounded to <= 95 m; relock corridor recovers split-holder wire."""
    cfg = load_playground_wire_config()
    # Window policy upper bound check (protects against 110+ m stadium wall rescue)
    assert select_dynamic_window_with_reason(cfg.window, is_locked=False, relock_range_m=75.0) == (15, "RELOCK_FAR")
    assert select_dynamic_window_with_reason(cfg.window, is_locked=False, relock_range_m=113.0) == (10, "UNLOCKED_INIT")
    assert select_dynamic_window_with_reason(cfg.window, is_locked=False, tentative_range_m=76.0) == (15, "TENTATIVE_FAR")
    assert select_dynamic_window_with_reason(cfg.window, is_locked=False, tentative_range_m=113.0) == (10, "UNLOCKED_INIT")

    # End-to-end split-holder relock recovery
    rng = np.random.default_rng(803)
    eng = PlaygroundWireEngine(cfg)
    bg_frames = [_make_ground_and_wall_pts(rng, n_ground=400, wall_x_m=105.0, n_wall=200) for _ in range(12)]
    eng.seed_external_background(bg_frames)

    center = np.array([66.0, 0.0, 1.6], dtype=np.float64)
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rows = []
    for f in range(90):
        if f < 30:
            # Clean initial lock (4.6 m bare wire between two holders at +-2.7 m)
            pts = _make_held_wire_pts(rng, center, direction, bare_span_m=4.6, holder_offset_m=2.7, n_wire_pts=20)
        elif f < 60:
            # 30-frame complete occlusion clears 15f far window + 10f direct-age coast -> forces LOST
            pts = np.empty((0, 3), dtype=np.float64)
        else:
            # Split-holder wire with a 2.2 m center scan gap (> pca_cluster_radius_m=1.8 m)
            # so blind PCA splits it into two short pieces, while relock corridor recovers it!
            s_left = np.linspace(-2.2, -1.15, 8)
            s_right = np.linspace(1.15, 2.2, 8)
            s_all = np.concatenate([s_left, s_right])
            pts = center[None, :] + s_all[:, None] * direction[None, :] + rng.normal(0.0, 0.015, size=(len(s_all), 3))
        row = eng.ingest_frame(f, f * 0.1, pts)
        if row is not None:
            rows.append(row)

    aud = audit_causal_invariants(rows, cfg.tracking.max_direct_age_frames, deskew_cfg=cfg.deskew)
    assert aud["passed"] is True, aud["violations"]
    assert any(r["status"] == PLAYGROUND_STATUS_LOST for r in rows)
    reacq = [r for r in rows if r["frame"] >= 60 and r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(reacq) >= 2
    assert any(r.get("transition") == "REACQUIRED" for r in reacq)

    # Adversarial vertical pole inside the relock corridor after LOST MUST be rejected!
    eng_adv = PlaygroundWireEngine(cfg)
    eng_adv.seed_external_background(bg_frames)
    adv_rows = []
    for f in range(85):
        if f < 30:
            pts = _make_held_wire_pts(rng, center, direction, bare_span_m=4.6, holder_offset_m=2.7, n_wire_pts=20)
        elif f < 60:
            pts = np.empty((0, 3), dtype=np.float64)
        else:
            # Tall vertical pole at exact predicted relock center
            pts = center[None, :] + np.column_stack([
                rng.normal(0.0, 0.08, size=40),
                rng.normal(0.0, 0.08, size=40),
                rng.uniform(-0.8, 1.8, size=40),
            ])
        r_a = eng_adv.ingest_frame(f, f * 0.1, pts)
        if r_a is not None:
            adv_rows.append(r_a)
    assert any(r["status"] == PLAYGROUND_STATUS_LOST for r in adv_rows)
    assert all(r["status"] != PLAYGROUND_STATUS_MEASURED for r in adv_rows if r["frame"] >= 60)


def test_s2_receding_radial_deskew_window_and_end_to_end_causal_audit():
    """SYNTHETIC: receding radial motion gets expanded deskew windows; approaching sprints stay compact."""
    cfg = load_playground_wire_config()
    # Far receding (1.45 m/s, v_rad=+1.3) -> DESKEW_FAR_MEDIUM (14f)
    assert compute_deskew_target_window(cfg.deskew, 1.45, 68.0, radial_speed_mps=+1.30) == (14, "DESKEW_FAR_MEDIUM")
    # Far approaching sprint (1.45 m/s, v_rad=-1.20) -> DESKEW_MEDIUM (10f)
    assert compute_deskew_target_window(cfg.deskew, 1.45, 68.0, radial_speed_mps=-1.20) == (10, "DESKEW_MEDIUM")
    # Mid-range receding (50 m, v_rad=+0.90) -> DESKEW_RECEDING_MID (12f)
    assert compute_deskew_target_window(cfg.deskew, 1.30, 50.0, radial_speed_mps=+0.90) == (12, "DESKEW_RECEDING_MID")
    # Mid-range approaching (50 m, v_rad=-0.90) -> DESKEW_MEDIUM (10f)
    assert compute_deskew_target_window(cfg.deskew, 1.30, 50.0, radial_speed_mps=-0.90) == (10, "DESKEW_MEDIUM")

    # End-to-end receding wire: stationary for opening 20f to acquire, then recedes 45 m -> 72 m at +1.35 m/s
    rng = np.random.default_rng(804)
    eng = PlaygroundWireEngine(cfg)
    bg_frames = [_make_ground_and_wall_pts(rng, n_ground=400, wall_x_m=105.0, n_wall=200) for _ in range(10)]
    eng.seed_external_background(bg_frames)
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rows = []
    for f in range(220):
        r_now = 45.0 if f < 20 else 45.0 + 1.35 * ((f - 20) * 0.1)
        c_now = np.array([r_now, 0.0, 1.6], dtype=np.float64)
        pts = _make_held_wire_pts(rng, c_now, direction, bare_span_m=4.4, holder_offset_m=2.6, n_wire_pts=18)
        pt_off = rng.uniform(-0.08, 0.0, size=len(pts))
        row = eng.ingest_frame(f, f * 0.1, pts, point_time_offsets_s=pt_off)
        if row is not None:
            rows.append(row)

    aud = audit_causal_invariants(rows, cfg.tracking.max_direct_age_frames, deskew_cfg=cfg.deskew)
    assert aud["passed"] is True, aud["violations"]
    measured = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(measured) >= 35
    reasons = {r.get("window_policy_reason") for r in measured}
    assert "DESKEW_RECEDING_MID" in reasons or "DESKEW_FAR_MEDIUM" in reasons


def test_primary_handoff_from_none_emits_acquired_not_tracking():
    """SYNTHETIC: when primary track expires leaving _primary_track_id=None, adopting a secondary track
    must emit transition='ACQUIRED' (never 'TRACKING') so causal direct-age invariant holds."""
    cfg = load_playground_wire_config()
    trk = CausalVelocityWireTracker(replace(cfg.tracking, confirm_hits=1), nominal_fps=10.0)

    def _cand(x_m: float, y_m: float):
        return {
            "center_m": [x_m, y_m, 1.5],
            "direction": [0.0, 1.0, 0.0],
            "span_m": 4.0,
            "measured_segment_m": [[x_m, y_m - 2.0, 1.5], [x_m, y_m + 2.0, 1.5]],
            "center_range_m": float(np.hypot(x_m, y_m)),
            "nearest_distance_m": float(np.hypot(x_m, y_m)),
            "rms_orthogonal_m": 0.04,
            "p95_orthogonal_m": 0.08,
            "coverage_fraction": 0.9,
            "largest_internal_gap_m": 0.4,
            "support_point_count": 30,
            "occupied_bins": 8,
            "linearity": 0.98,
            "holder_candidates": [],
        }

    rows = []
    # f=0, 5: track A measured (primary)
    rows.append(trk.step(0, 0.0, [_cand(40.0, 0.0)]))
    rows.append(trk.step(5, 0.5, [_cand(40.0, 0.0)]))
    # f=10: track A coasts (age 5), track B acquires 15 m away
    rows.append(trk.step(10, 1.0, [_cand(55.0, 10.0)]))
    # f=15: track A coasts (age 10), track B refreshes directly (last_direct=15)
    rows.append(trk.step(15, 1.5, [_cand(55.0, 10.0)]))
    # f=20: track A expires (age 15 > 10) while track B coasts (age 5 <= 10) -> LOST & _primary_track_id=None
    r20 = trk.step(20, 2.0, [])
    rows.append(r20)
    assert r20["status"] == PLAYGROUND_STATUS_LOST
    # f=25: track B (still active, age 10 <= 10) gets measured while _primary_track_id is None -> MUST emit ACQUIRED!
    r25 = trk.step(25, 2.5, [_cand(55.0, 10.0)])
    rows.append(r25)
    assert r25["status"] == PLAYGROUND_STATUS_MEASURED
    assert r25["transition"] == "ACQUIRED"

    for r in rows:
        r["is_causal"] = True
    aud = audit_causal_invariants(rows, cfg.tracking.max_direct_age_frames)
    assert aud["passed"] is True, aud["violations"]


def test_manual_endpoint_annotation_helper_never_marks_ground_truth(tmp_path: Path):
    """SYNTHETIC: endpoint review helper exports PENDING_MANUAL_REVIEW only and rejects unreviewed templates."""
    import eval_wire_annotate_endpoints as ann

    fake_pcap = tmp_path / "sample.pcap"
    fake_pcap.write_bytes(b"synthetic")
    tpl = ann.build_pending_annotation_template(
        fake_pcap,
        [50, 100],
        window_frames=10,
        tracker_hints_by_frame={50: {"status": "MEASURED_CURRENT", "center_m": [40.0, 0.0, 1.5], "measured_segment_m": [[40, -2, 1.5], [40, 2, 1.5]], "center_range_m": 40.0}},
    )
    assert tpl["status"] == ann.STATUS_PENDING
    assert tpl["is_ground_truth"] is False
    assert tpl["frames"][0]["endpoint_a_m"] is None
    assert tpl["frames"][0]["endpoint_b_m"] is None
    assert tpl["frames"][0]["tracker_reference_hint"]["warning"] == "ALGORITHM_HINT_ONLY_NOT_GROUND_TRUTH"

    # Unreviewed template MUST fail ground-truth validation
    ok_pending, errs_pending = ann.validate_annotation_payload(tpl)
    assert ok_pending is False
    assert len(errs_pending) == 2

    # Explicitly reviewed payload passes validation
    tpl["frames"][0].update({
        "review_status": ann.STATUS_REVIEWED,
        "reviewer": "qa-engineer",
        "reviewed_at": "2026-11-27T10:00:00",
        "rope_present": True,
        "endpoint_a_m": [40.0, -1.7, 1.5],
        "endpoint_b_m": [40.0, 1.7, 1.5],
    })
    tpl["frames"][1].update({
        "review_status": ann.STATUS_REVIEWED,
        "reviewer": "qa-engineer",
        "reviewed_at": "2026-11-27T10:01:00",
        "rope_present": False,
    })
    ok_rev, errs_rev = ann.validate_annotation_payload(tpl)
    assert ok_rev is True, errs_rev

