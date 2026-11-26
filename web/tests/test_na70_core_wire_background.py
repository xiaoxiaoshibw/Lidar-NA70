"""SYNTHETIC unit tests for M1 online voxel background, corridor protection, and ground quality."""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire.background import (
    CorridorAnchor,
    OnlineStaticMap,
    OnlineVoxelBackground,
    corridor_protect_3d,
)
from na70_core.wire.config import PlaygroundBackgroundConfig, PlaygroundGroundConfig
from na70_core.wire.ground import (
    GROUND_DEGRADED_FAR,
    GROUND_RELIABLE,
    GROUND_UNKNOWN,
    fit_candidate_ground,
)


def _wire_points(p0, p1, n=40) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    return p0[None, :] + t[:, None] * (p1 - p0)[None, :]


def test_stationary_wire_200_frames_never_absorbed_into_background():
    """SYNTHETIC: stationary oblique wire survives 200 frames while new static clutter is suppressed."""
    cfg = PlaygroundBackgroundConfig(
        voxel_size_m=0.28,
        bootstrap_frames=5,
        online_static_cell_m=0.30,
        online_static_min_hits=10,
        online_static_min_span_frames=8,
        online_static_learn_max_speed_mps=0.35,
        corridor_protect_radius_m=1.2,
        corridor_protect_end_pad_m=2.0,
    )
    bg = OnlineVoxelBackground(cfg)
    rng = np.random.default_rng(101)
    # Initial empty ground background at z=0
    gx, gy = np.meshgrid(np.linspace(15, 70, 30), np.linspace(-25, 25, 30))
    ground = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    for _ in range(5):
        bg.observe_bootstrap(ground + rng.normal(0, 0.02, ground.shape))
    assert bg.ready
    assert bg.background_voxel_count > 0

    # Oblique wire at ~45 deg orientation
    p0 = (35.0, -5.0, 2.0)
    p1 = (42.0, 2.0, 2.2)
    wire = _wire_points(p0, p1, n=35)
    # Newly arriving static interference pole far from the wire
    pole = np.column_stack([
        np.full(15, 50.0),
        np.full(15, -14.0),
        np.linspace(0.8, 3.0, 15),
    ])
    anchor = CorridorAnchor.from_endpoints(p0, p1, radius_m=1.2, end_pad_m=2.0)

    # Run 200 frames with stationary wire + late pole
    last_wire_kept = 0
    last_pole_kept = 0
    for frame in range(200):
        frame_pts = np.vstack([
            ground,
            wire + rng.normal(0, 0.015, wire.shape),
            pole + rng.normal(0, 0.01, pole.shape),
        ])
        fg_mask, stats = bg.filter_frame(
            frame_pts,
            frame_index=frame,
            anchors=[anchor],
            is_locked=True,
            track_speed_mps=0.05,
        )
        wire_slice = fg_mask[len(ground): len(ground) + len(wire)]
        pole_slice = fg_mask[len(ground) + len(wire):]
        last_wire_kept = int(wire_slice.sum())
        last_pole_kept = int(pole_slice.sum())
        assert last_wire_kept == len(wire), f"frame {frame} lost wire points to background"
        assert stats.online_protected_cells > 0

    assert last_wire_kept == len(wire)
    assert last_pole_kept == 0, "new stationary pole should be suppressed after min_hits/min_span"


def test_fast_moving_track_blocks_online_static_learning():
    cfg = PlaygroundBackgroundConfig(
        bootstrap_frames=2,
        online_static_min_hits=4,
        online_static_min_span_frames=3,
        online_static_learn_max_speed_mps=0.30,
    )
    bg = OnlineVoxelBackground(cfg)
    bg.observe_bootstrap(np.array([[20.0, 0.0, 0.0]]))
    bg.observe_bootstrap(np.array([[20.0, 0.0, 0.0]]))
    assert bg.ready

    clutter = np.array([[40.0, 5.0, 2.0]])
    for frame in range(15):
        mask, _ = bg.filter_frame(
            clutter, frame_index=frame, anchors=(), is_locked=True, track_speed_mps=1.5
        )
        assert bool(mask[0])
    assert len(bg.static_map.static_cells) == 0


def test_corridor_protect_3d_handles_arbitrary_orientations_and_nan():
    for angle_deg in (0.0, 30.0, 60.0, 90.0, 135.0):
        rad = np.deg2rad(angle_deg)
        d = np.array([np.cos(rad), np.sin(rad), 0.05])
        d /= np.linalg.norm(d)
        c = np.array([45.0, 10.0, 3.0])
        anchor = CorridorAnchor.from_center_direction(c, d, span_m=8.0, radius_m=1.0, end_pad_m=1.5)
        perp = np.array([-d[1], d[0], 0.0])
        pts = np.array([
            c,
            c + 4.5 * d,
            c + 0.8 * perp,
            c + 2.5 * perp,
            [np.nan, 0.0, 0.0],
        ])
        mask = corridor_protect_3d(pts, [anchor])
        assert mask.tolist() == [True, True, True, False, False]


def test_online_static_map_respects_memory_cap():
    sm = OnlineStaticMap(cell_m=0.30, min_hits=3, min_span_frames=2, max_cells=50)
    rng = np.random.default_rng(7)
    pts = rng.uniform((10.0, -30.0, 1.0), (80.0, 30.0, 5.0), size=(300, 3))
    sm.observe(pts, frame_index=0, protect_mask=np.zeros(len(pts), dtype=bool))
    assert len(sm.cells) <= 50


def test_filter_frame_handles_empty_and_nonfinite_safely():
    cfg = PlaygroundBackgroundConfig(bootstrap_frames=1)
    bg = OnlineVoxelBackground(cfg)
    bg.observe_bootstrap(np.empty((0, 3)))
    assert bg.ready
    bad = np.array([[np.nan, 1.0, 2.0], [np.inf, 0.0, 0.0], [0.0, 0.0, 0.0], [30.0, 1.0, 2.0]])
    mask, stats = bg.filter_frame(bad, frame_index=1)
    assert mask.tolist() == [False, False, False, True]
    assert stats.foreground_points == 1
    bg.reset()
    assert not bg.ready
    assert bg.bootstrap_frames_observed == 0


def test_ground_fit_tilted_playground_plane_and_leveling_preserves_distances():
    """SYNTHETIC: tilted 21 deg playground plane recovers normal & preserves distances."""
    rng = np.random.default_rng(42)
    true_n = np.array([-0.36, -0.02, 0.9327], dtype=float)
    true_n /= np.linalg.norm(true_n)
    true_d = 2.4
    # Build dense ground plane in sensor coords where true_n . p + true_d = 0
    xs = rng.uniform(12.0, 80.0, size=3500)
    ys = rng.uniform(-25.0, 25.0, size=3500)
    zs = -(true_n[0] * xs + true_n[1] * ys + true_d) / true_n[2]
    ground = np.column_stack([xs, ys, zs]) + rng.normal(0, 0.03, (3500, 3))
    # Add elevated clutter (buildings/trees)
    clutter = rng.uniform((20.0, -25.0, 15.0), (80.0, 25.0, 35.0), size=(400, 3))
    cloud = np.vstack([ground, clutter])

    model = fit_candidate_ground(cloud, PlaygroundGroundConfig(fixed_seed=7))
    assert model.status == GROUND_RELIABLE
    assert model.is_usable
    angle_deg = np.degrees(np.arccos(np.clip(abs(np.dot(model.normal, true_n)), 0.0, 1.0)))
    assert angle_deg < 0.5
    assert abs(model.offset_m - true_d) < 0.15

    # Leveling rotates normal to +Z while preserving origin and all pairwise distances
    probe = np.array([[30.0, -5.0, 10.0], [40.0, 2.0, 15.0]])
    leveled = model.level_points(probe)
    assert np.allclose(np.linalg.norm(probe, axis=1), np.linalg.norm(leveled, axis=1), atol=1e-6)
    assert np.isclose(np.linalg.norm(probe[1] - probe[0]), np.linalg.norm(leveled[1] - leveled[0]), atol=1e-6)
    n_leveled = np.asarray(model.level_rotation) @ np.asarray(model.normal)
    assert np.allclose(n_leveled, [0.0, 0.0, 1.0], atol=1e-6)


def test_ground_fit_degraded_far_and_unknown_fallbacks():
    """SYNTHETIC: empty, NaN, steep slope -> GROUND_UNKNOWN; curved far terrain -> GROUND_DEGRADED_FAR."""
    cfg = PlaygroundGroundConfig(fixed_seed=7)
    assert fit_candidate_ground(np.empty((0, 3)), cfg).status == GROUND_UNKNOWN
    assert fit_candidate_ground(np.full((500, 3), np.nan), cfg).status == GROUND_UNKNOWN

    rng = np.random.default_rng(19)
    # Steep vertical wall (normal ~ [1, 0, 0], n[2] ~ 0 < min_normal_z)
    wall = np.column_stack([
        np.full(1500, 35.0) + rng.normal(0, 0.02, 1500),
        rng.uniform(-20.0, 20.0, 1500),
        rng.uniform(1.0, 20.0, 1500),
    ])
    wall_model = fit_candidate_ground(wall, cfg)
    assert wall_model.status == GROUND_UNKNOWN
    assert wall_model.signed_heights(wall) is None
    assert np.array_equal(wall_model.level_points(wall), wall)

    # Flat near ground [15..55 m] + raised step (+0.45 m) beyond 65 m -> GROUND_DEGRADED_FAR
    xs_near = rng.uniform(15.0, 55.0, 2200)
    ys_near = rng.uniform(-20.0, 20.0, 2200)
    near_g = np.column_stack([xs_near, ys_near, rng.normal(0.0, 0.03, 2200)])
    xs_far = rng.uniform(62.0, 88.0, 800)
    ys_far = rng.uniform(-20.0, 20.0, 800)
    far_g = np.column_stack([xs_far, ys_far, 0.55 + rng.normal(0.0, 0.03, 800)])
    curved = np.vstack([near_g, far_g])
    far_model = fit_candidate_ground(curved, cfg)
    assert far_model.status == GROUND_DEGRADED_FAR
    assert far_model.reason == "FAR_CONSISTENCY_DEGRADED"
    assert far_model.reliable_max_range_m is not None
    assert far_model.reliable_max_range_m <= 65.0
