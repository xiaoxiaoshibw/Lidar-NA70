"""Deterministic SYNTHETIC wire-scene fixtures for the wire pipeline.

Everything produced here is SYNTHETIC: scenes may test code behaviour only
and never enter real TP / range / detection-rate denominators (mirrors the
goal_detection.synthetic fixture precedent). Scenes are built directly as a
RayBatch - no PCAP roundtrip - with NA70-shaped identities: zero-distance
filler rays (direction unknown), packet-shared device times, and global
(frame, packet, point) ids.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from ..observations import RayBatch


SCHEMA_VERSION = "na70-wire-synthetic-v1"


@dataclass(frozen=True)
class SyntheticScene:
    name: str
    batch: RayBatch
    roi_aabb_m: tuple
    truth: dict
    expect: dict  # behavioural hints verified by the runner / tests


def wire_segment(p0, p1, spacing_m, rng, sag_m=0.0, drop_interval=None,
                 noise_m=0.02) -> np.ndarray:
    """Sample a straight wire; optional parabolic sag and dropped middle span."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    length = float(np.linalg.norm(p1 - p0))
    n = max(2, int(length / spacing_m) + 1)
    t = np.linspace(0.0, 1.0, n)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    if sag_m:
        pts[:, 2] -= sag_m * 4.0 * t * (1.0 - t)
    if drop_interval is not None:
        keep = (t < drop_interval[0]) | (t > drop_interval[1])
        pts = pts[keep]
    if noise_m:
        pts = pts + rng.normal(0.0, noise_m, pts.shape)
    return pts


def tree_blobs(centers, per_blob, sigma_m, rng) -> np.ndarray:
    chunks = [rng.normal(c, sigma_m, (per_blob, 3)) for c in centers]
    return np.vstack(chunks) if chunks else np.empty((0, 3))


def ground_grid(x_range, y_range, step_m, rng, noise_m=0.03) -> np.ndarray:
    xs = np.arange(x_range[0], x_range[1] + 1e-6, step_m)
    ys = np.arange(y_range[0], y_range[1] + 1e-6, step_m)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    return pts + rng.normal(0.0, noise_m, pts.shape)


def _assemble(name, elements, roi, truth, expect, *, seed: int,
              frames: int = 16, packets_per_frame: int = 25,
              time_jump_after_packet: int | None = None,
              time_jump_seconds: float = 1.5) -> SyntheticScene:
    """Distribute labelled scene points deterministically across ray slots.

    Element points are shuffled with the scenario seed and written into
    consecutive packets, one ray per slot; remaining slots stay zero-distance
    (invalid, direction unknown), mirroring the real PCAP return structure.
    """
    rng = np.random.default_rng(seed)
    labelled = []
    for label, pts in elements:
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        for row in pts:
            labelled.append((label, row))
    order = rng.permutation(len(labelled)) if labelled else np.array([], dtype=int)
    labelled = [labelled[i] for i in order]

    packets_total = frames * packets_per_frame
    rays_total = packets_total * 200
    if len(labelled) > rays_total:
        raise ValueError(f"scene {name} overflows ray budget")
    codes = np.zeros((rays_total, 4), dtype=np.uint16)
    points = np.zeros((rays_total, 4), dtype=np.float32)
    labels = np.array(["invalid"] * rays_total, dtype=object)
    assignments = rng.choice(rays_total, size=len(labelled), replace=False) \
        if labelled else np.array([], dtype=int)
    for assignment, (label, xyz) in zip(assignments, labelled):
        r = float(np.linalg.norm(xyz))
        distance_code = int(min(65535, max(1, round(r / 0.016))))
        codes[assignment] = (distance_code, 512 + (assignment % 7), assignment % 3,
                             int(rng.integers(20, 90)))
        points[assignment, :3] = xyz.astype(np.float32)
        points[assignment, 3] = codes[assignment, 3]
        labels[assignment] = label

    frame_indices = np.repeat(np.arange(frames), packets_per_frame * 200).astype(np.int64)
    packet_indices = np.repeat(np.arange(packets_total), 200).astype(np.int64)
    point_indices = np.tile(np.arange(packets_per_frame * 200), frames).astype(np.int64)

    device_per_packet = 0.001 * np.arange(packets_total, dtype=float)
    if time_jump_after_packet is not None:
        device_per_packet[time_jump_after_packet:] += time_jump_seconds
    device_times = np.repeat(device_per_packet, 200)
    capture_times = device_times.copy()

    sha = hashlib.sha256(f"{SCHEMA_VERSION}:{name}:{seed}".encode()).hexdigest()
    batch = RayBatch.from_decoded(
        capture_sha256=sha, coordinate_frame="lidar_link", install_direction=1,
        codes=codes, points=points, frame_indices=frame_indices,
        packet_indices=packet_indices, point_indices=point_indices,
        device_times=device_times, capture_times=capture_times)
    return SyntheticScene(name=name, batch=batch, roi_aabb_m=roi,
                          truth={**truth, "labels_per_ray": None, "schema": SCHEMA_VERSION},
                          expect=expect)


def single_wire_50m(seed: int = 11) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((50, -15, 8), (50, 15, 8), 0.3, rng)
    elements = [("wire", wire), ("ground", ground_grid((40, 60), (-20, 20), 4.0, rng))]
    return _assemble("single_wire_50m", elements,
                     (45, 55, -20, 20, 5, 12),
                     {"wire": {"endpoints": [[50, -15, 8], [50, 15, 8]], "identity": "wire"}},
                     {"status_in": ("MEASURED_CURRENT",), "nearest_m_approx": 50.0},
                     seed=seed)


def sag_wire_100m(seed: int = 12) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((100, -20, 10), (100, 20, 10), 0.4, rng, sag_m=0.8)
    return _assemble("sag_wire_100m", [("wire", wire)],
                     (95, 105, -25, 25, 6, 14),
                     {"wire": {"endpoints": [[100, -20, 10], [100, 20, 10]], "sag_m": 0.8}},
                     {"status_in": ("MEASURED_CURRENT",)},
                     seed=seed)


def sparse_wire_200m(seed: int = 13) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((200, -4, 18), (200, 4, 18), 0.7, rng)
    sub = wire[rng.choice(len(wire), size=12, replace=False)]
    return _assemble("sparse_wire_200m", [("wire", sub)],
                     (195, 205, -10, 10, 14, 22),
                     {"wire": {"support_points": int(len(sub)), "distance_m": 200}},
                     {"status_in": ("MEASURED_CURRENT",)},
                     seed=seed)


def ultra_sparse_wire_200m(seed: int = 14) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((200, -4, 18), (200, 4, 18), 0.7, rng)
    sub = wire[rng.choice(len(wire), size=3, replace=False)]
    return _assemble("ultra_sparse_wire_200m", [("wire", sub)],
                     (195, 205, -10, 10, 14, 22),
                     {"wire": {"support_points": int(len(sub)), "distance_m": 200}},
                     {"status_in": ("MEASURED_CURRENT", "UNKNOWN"),
                      "reject_if_unknown": "INSUFFICIENT_SUPPORT"},
                     seed=seed)


def trees_only_negative(seed: int = 15) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    centers = [(60, y, 8 + 2 * (i % 3)) for i, y in enumerate((-12, -4, 0, 6, 14, 20))]
    trees = tree_blobs(centers, 30, 2.5, rng)
    return _assemble("trees_only_negative", [("tree", trees)],
                     (50, 70, -20, 25, 5, 15),
                     {"tree": {"blobs": len(centers)}, "wire": None},
                     # Weakness #1 (phantom line, locked 2026-10-03). The
                     # RANSAC inliers here are ~12 canopy-top points that
                     # span 34 m -> density < 1/m -> SPARSE_SUPPORT gate
                     # (replaces the insufficient per-bin lateral gate).
                     {"status_not_in": ("MEASURED_CURRENT",),
                      "reject_if_unknown": "SPARSE_SUPPORT"},
                     seed=seed)


def fence_rails_line_negative(seed: int = 16) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    rail1 = wire_segment((30, -30, 1.0), (30, 0, 1.0), 0.25, rng)
    rail2 = wire_segment((30, 4, 1.0), (30, 30, 1.0), 0.25, rng)
    return _assemble("fence_rails_line_negative",
                     [("fence", rail1), ("fence", rail2)],
                     (25, 35, -35, 35, 0.2, 2.5),
                     {"fence": {"identity": "fence_rail", "note": "geometry is a true line but not a wire"}},
                     {"status_in": ("MEASURED_CURRENT",),
                      "truth_identity": "fence_rail"},
                     seed=seed)


def building_edge_180m(seed: int = 17) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    edge = wire_segment((180, -30, 12), (180, 30, 12.6), 0.5, rng)
    facade = rng.uniform((175, -30, 3), (185, 30, 11), (120, 3))
    return _assemble("building_edge_180m",
                     [("building", edge), ("building", facade)],
                     (170, 190, -35, 35, 8, 16),
                     {"building": {"identity": "roof_eave"}},
                     {"status_in": ("MEASURED_CURRENT",), "truth_identity": "roof_eave"},
                     seed=seed)


def crossing_wires(seed: int = 18) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire_a = wire_segment((80, -20, 8), (80, 20, 8), 0.3, rng)
    wire_b = wire_segment((78, -14, 11), (82, 14, 5), 0.6, rng)
    return _assemble("crossing_wires",
                     [("wire_a", wire_a), ("wire_b", wire_b)],
                     (72, 88, -25, 25, 3, 14),
                     {"wire_a": {"endpoints": [[80, -20, 8], [80, 20, 8]]},
                      "wire_b": {"endpoints": [[78, -14, 11], [82, 14, 5]]}},
                     {"status_in": ("MEASURED_CURRENT",)},
                     seed=seed)


def occluded_wire_gap60(seed: int = 19) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((120, -100, 9), (120, 100, 9), 0.4, rng,
                        drop_interval=(0.45, 0.75))
    return _assemble("occluded_wire_gap60", [("wire", wire)],
                     (115, 125, -105, 105, 6, 14),
                     {"wire": {"gap_m": 60.0}},
                     {"status_not_in": ("MEASURED_CURRENT",),
                      "reject_if_unknown": "LARGE_GAP"},
                     seed=seed)


def catenary_wire_150m(seed: int = 20) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((150, -75, 12), (150, 75, 12), 0.5, rng, sag_m=2.0)
    return _assemble("catenary_wire_150m", [("wire", wire)],
                     (145, 155, -80, 80, 8, 16),
                     {"wire": {"sag_m": 2.0, "span_m": 150.0}},
                     # Weakness #2 (sag accepted by straight model, locked
                     # 2026-10-03) is now gated by max_sag_m: a 2 m sag must
                     # be rejected as EXCESSIVE_SAG so a curve model (P4) is
                     # required rather than silently accepting the line.
                     {"status_not_in": ("MEASURED_CURRENT",),
                      "reject_if_unknown": "EXCESSIVE_SAG"},
                     seed=seed)


def partial_occlusion_150m(seed: int = 21) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((150, -5, 10), (150, 5, 10), 0.4, rng)
    wall = rng.uniform((145, -30, 2), (155, -10, 20), (200, 3))
    return _assemble("partial_occlusion_150m", [("wire", wire), ("building", wall)],
                     (140, 160, -8, 8, 7, 13),
                     {"wire": {"visible_span_m": 10.0, "distance_m": 150}},
                     {"status_in": ("MEASURED_CURRENT",)},
                     seed=seed)


def time_jump_window(seed: int = 22) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    wire = wire_segment((60, -10, 7), (60, 10, 7), 0.3, rng)
    return _assemble("time_jump_window", [("wire", wire)],
                     (55, 65, -15, 15, 4, 12),
                     {"wire": {"endpoints": [[60, -10, 7], [60, 10, 7]]},
                      "time_jump_seconds": 1.5},
                     {"status_in": ("MEASURED_CURRENT",),
                      "window_quality_note": "PARTIAL_WINDOW"},
                     seed=seed, time_jump_after_packet=200, time_jump_seconds=1.5)


def two_wires_close_50m(seed: int = 23) -> SyntheticScene:
    """Two parallel wires 4 m apart; proposal layer must separate them."""
    rng = np.random.default_rng(seed)
    wire_a = wire_segment((50, -20, 8), (50, 20, 8), 0.25, rng)
    wire_b = wire_segment((50, -20, 12), (50, 20, 12), 0.25, rng)
    return _assemble("two_wires_close_50m",
                     [("wire_a", wire_a), ("wire_b", wire_b)],
                     (45, 55, -25, 25, 5, 15),
                     {"wire_a": {"endpoints": [[50, -20, 8], [50, 20, 8]]},
                      "wire_b": {"endpoints": [[50, -20, 12], [50, 20, 12]]}},
                     {"note": "proposal_separation_case"},
                     seed=seed)


def wire_in_canopy_100m(seed: int = 24) -> SyntheticScene:
    """A clear wire running through a canopy deck. Proposals that task the
    wire must not drown it in canopy blobs."""
    rng = np.random.default_rng(seed)
    wire = wire_segment((100, -25, 6), (100, 25, 6), 0.3, rng)
    canopy = rng.uniform((95, -30, 8), (105, 30, 14), (240, 3))
    return _assemble("wire_in_canopy_100m",
                     [("wire", wire), ("tree_canopy", canopy)],
                     (90, 110, -30, 30, 4, 16),
                     {"wire": {"endpoints": [[100, -25, 6], [100, 25, 6]]},
                      "tree_canopy": {"blobs": "uniform"}},
                     {"note": "wire_vs_canopy_separation"},
                     seed=seed)


SCENARIO_BUILDERS = {
    builder.__name__: builder for builder in (
        single_wire_50m, sag_wire_100m, sparse_wire_200m,
        ultra_sparse_wire_200m, trees_only_negative, fence_rails_line_negative,
        building_edge_180m, crossing_wires, occluded_wire_gap60,
        catenary_wire_150m, partial_occlusion_150m, time_jump_window,
        two_wires_close_50m, wire_in_canopy_100m)
}


def build_scenario(name: str, seed: int | None = None) -> SyntheticScene:
    if name not in SCENARIO_BUILDERS:
        raise ValueError(f"unknown synthetic scenario {name!r}")
    builder = SCENARIO_BUILDERS[name]
    return builder() if seed is None else builder(seed)


# ---------------------------------------------------------------------------
# SYNTHETIC playground multi-frame adversarial sequences (M2/M3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlaygroundSyntheticSequence:
    """Deterministic multi-frame SYNTHETIC playground sequence (10 Hz)."""
    name: str
    frames: tuple[np.ndarray, ...]  # each (Ni, 3) float64 XYZ in sensor frame
    times_s: tuple[float, ...]
    bootstrap_frames: int
    has_wire: bool
    truth: dict
    expect: dict
    schema_version: str = "na70-wire-playground-synthetic-v1"


def _person_blob(center_xy: tuple[float, float], ground_z: float,
                 height_m: float, count: int, rng: np.random.Generator) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    xs = rng.normal(cx, 0.16, count)
    ys = rng.normal(cy, 0.16, count)
    zs = ground_z + rng.uniform(0.08, height_m, count)
    return np.column_stack([xs, ys, zs])


def _static_playground_env(rng: np.random.Generator, *, tilt_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Build static ground + goal frame + fence + light poles (returns pts, R_tilt)."""
    gx, gy = np.meshgrid(np.linspace(12.0, 90.0, 34), np.linspace(-35.0, 35.0, 30))
    ground = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])

    # Static football goal frame (7.32 m wide x 2.44 m tall) at x=58, y=14
    post_l = np.column_stack([np.full(18, 58.0), np.full(18, 10.34), np.linspace(0.0, 2.44, 18)])
    post_r = np.column_stack([np.full(18, 58.0), np.full(18, 17.66), np.linspace(0.0, 2.44, 18)])
    crossbar = np.column_stack([np.full(36, 58.0), np.linspace(10.34, 17.66, 36), np.full(36, 2.44)])

    # Static perimeter fence rail at x=82, y in [-30, 30], z=1.5 m
    fence = np.column_stack([np.full(80, 82.0), np.linspace(-30.0, 30.0, 80), np.full(80, 1.5)])

    # Two vertical light poles
    pole1 = np.column_stack([np.full(25, 34.0), np.full(25, -22.0), np.linspace(0.0, 6.0, 25)])
    pole2 = np.column_stack([np.full(25, 62.0), np.full(25, -24.0), np.linspace(0.0, 6.0, 25)])

    static = np.vstack([ground, post_l, post_r, crossbar, fence, pole1, pole2])
    if abs(tilt_deg) > 1e-6:
        rad = np.deg2rad(tilt_deg)
        c, s = np.cos(rad), np.sin(rad)
        # Pitch sensor downward by tilt_deg -> ground rises in sensor +Z with +X.
        R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)
        static = static @ R.T
    else:
        R = np.eye(3, dtype=np.float64)
    return static, R


def _sample_wire_frame(p0: np.ndarray, p1: np.ndarray, pts_per_frame: int,
                       rng: np.random.Generator, noise_m: float = 0.025) -> np.ndarray:
    t = rng.uniform(0.0, 1.0, pts_per_frame)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    return pts + rng.normal(0.0, noise_m, pts.shape)


def _assemble_playground_sequence(
    name: str,
    n_frames: int,
    bootstrap_frames: int,
    frame_fn,
    *,
    has_wire: bool,
    truth: dict,
    expect: dict,
    seed: int,
    tilt_deg: float = 0.0,
) -> PlaygroundSyntheticSequence:
    rng = np.random.default_rng(seed)
    static_base, R = _static_playground_env(rng, tilt_deg=tilt_deg)
    frames = []
    times = []
    for f in range(n_frames):
        t_s = f * 0.1
        # Simulate non-repetitive sampling by picking ~55% of static points per frame + sensor noise
        sub_mask = rng.random(len(static_base)) < 0.55
        env_pts = static_base[sub_mask] + rng.normal(0.0, 0.02, (int(sub_mask.sum()), 3))
        if f < bootstrap_frames:
            dyn_pts = np.empty((0, 3), dtype=np.float64)
        else:
            dyn_world = frame_fn(f, f - bootstrap_frames, t_s, rng)
            dyn_pts = (dyn_world @ R.T) if len(dyn_world) else np.empty((0, 3), dtype=np.float64)
        frame_xyz = np.vstack([env_pts, dyn_pts]) if len(dyn_pts) else env_pts
        frames.append(frame_xyz.astype(np.float64))
        times.append(round(t_s, 4))
    return PlaygroundSyntheticSequence(
        name=name,
        frames=tuple(frames),
        times_s=tuple(times),
        bootstrap_frames=bootstrap_frames,
        has_wire=has_wire,
        truth={**truth, "tilt_deg": tilt_deg, "R_world_to_sensor": R.tolist()},
        expect=expect,
    )


def oblique_wire_30deg_stationary(seed: int = 101) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: stationary 8 m wire at 30 deg orientation, +22 deg azimuth (outside old sector)."""
    center = np.array([44.0, 18.0, 1.35])
    rad = np.deg2rad(30.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0])
    p0, p1 = center - 4.0 * d, center + 4.0 * d

    def fn(f, active_f, t_s, rng):
        return _sample_wire_frame(p0, p1, 18, rng)

    return _assemble_playground_sequence(
        "oblique_wire_30deg_stationary",
        n_frames=65, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={"endpoints_world_m": [p0.tolist(), p1.tolist()], "direction_world": d.tolist(), "angle_deg": 30.0},
        expect={"min_measured_updates": 6, "max_center_err_m": 0.6, "max_angle_err_deg": 8.0},
        seed=seed, tilt_deg=18.0,
    )


def oblique_wire_60deg_moving(seed: int = 102) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: moving 8 m wire oriented at 60 deg, velocity (-1.1, +0.4, 0) m/s."""
    c0 = np.array([62.0, -8.0, 1.30])
    vel = np.array([-1.1, 0.4, 0.0])
    rad = np.deg2rad(60.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0])

    def fn(f, active_f, t_s, rng):
        dt = active_f * 0.1
        c = c0 + vel * dt
        return _sample_wire_frame(c - 4.0 * d, c + 4.0 * d, 18, rng)

    return _assemble_playground_sequence(
        "oblique_wire_60deg_moving",
        n_frames=90, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={"start_center_world_m": c0.tolist(), "velocity_mps": vel.tolist(), "direction_world": d.tolist(), "angle_deg": 60.0},
        expect={"min_measured_updates": 10, "max_angle_err_deg": 10.0},
        seed=seed, tilt_deg=15.0,
    )


def oblique_wire_90deg_far(seed: int = 103) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: far ~70 m wire oriented at 90 deg (along +X, nearly radial)."""
    center = np.array([68.0, 22.0, 1.40])
    d = np.array([1.0, 0.0, 0.0])
    p0, p1 = center - 4.5 * d, center + 4.5 * d

    def fn(f, active_f, t_s, rng):
        return _sample_wire_frame(p0, p1, 14, rng)

    return _assemble_playground_sequence(
        "oblique_wire_90deg_far",
        n_frames=70, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={"endpoints_world_m": [p0.tolist(), p1.tolist()], "direction_world": d.tolist(), "angle_deg": 90.0},
        expect={"min_measured_updates": 6, "max_angle_err_deg": 10.0},
        seed=seed, tilt_deg=0.0,
    )


def held_wire_two_holders_45deg(seed: int = 104) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: 8.5 m oblique wire at 45 deg with two 1.7 m holders at both endpoints."""
    center = np.array([40.0, 6.0, 1.25])
    rad = np.deg2rad(45.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0])
    p0 = center - 4.25 * d
    p1 = center + 4.25 * d

    def fn(f, active_f, t_s, rng):
        wire = _sample_wire_frame(p0, p1, 20, rng)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.72, 45, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.68, 45, rng)
        return np.vstack([wire, h0, h1])

    return _assemble_playground_sequence(
        "held_wire_two_holders_45deg",
        n_frames=65, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={
            "endpoints_world_m": [p0.tolist(), p1.tolist()],
            "holder_centroids_world_m": [
                [float(p0[0]), float(p0[1]), 0.86],
                [float(p1[0]), float(p1[1]), 0.84],
            ],
            "direction_world": d.tolist(),
            "expected_body_span_min_m": 5.0,
            "expected_body_span_max_m": 8.0,
        },
        expect={"min_measured_updates": 6, "expect_holders": True},
        seed=seed, tilt_deg=12.0,
    )


def no_rope_two_runners_negative(seed: int = 105) -> PlaygroundSyntheticSequence:
    """SYNTHETIC hard negative: 2 pedestrians running across playground, NO rope."""
    def fn(f, active_f, t_s, rng):
        dt = active_f * 0.1
        # Runner 1 moves diagonally; runner 2 moves roughly parallel ~5 m away
        r1 = _person_blob((30.0 + 1.4 * dt, -12.0 + 1.1 * dt), 0.0, 1.75, 45, rng)
        r2 = _person_blob((34.5 + 1.2 * dt, -9.0 + 1.0 * dt), 0.0, 1.68, 45, rng)
        return np.vstack([r1, r2])

    return _assemble_playground_sequence(
        "no_rope_two_runners_negative",
        n_frames=85, bootstrap_frames=15, frame_fn=fn, has_wire=False,
        truth={"wire": None, "pedestrians": 2},
        expect={"confirmed_measured_updates": 0},
        seed=seed, tilt_deg=18.0,
    )


def no_rope_pedestrian_near_goal_fence_negative(seed: int = 106) -> PlaygroundSyntheticSequence:
    """SYNTHETIC hard negative: pedestrians walking near static goal frame & fence, NO rope."""
    def fn(f, active_f, t_s, rng):
        dt = active_f * 0.1
        # Pedestrian 1 walks right along the goal mouth at x=57
        p1 = _person_blob((57.0, 9.0 + 0.9 * dt), 0.0, 1.72, 42, rng)
        # Pedestrian 2 walks along the perimeter fence at x=80.5
        p2 = _person_blob((80.5, -10.0 + 1.1 * dt), 0.0, 1.70, 35, rng)
        return np.vstack([p1, p2])

    return _assemble_playground_sequence(
        "no_rope_pedestrian_near_goal_fence_negative",
        n_frames=80, bootstrap_frames=15, frame_fn=fn, has_wire=False,
        truth={"wire": None, "pedestrians": 2, "near_static_structures": True},
        expect={"confirmed_measured_updates": 0},
        seed=seed, tilt_deg=15.0,
    )


def moving_wire_occlusion_reacquire(seed: int = 107) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: moving oblique wire fully occluded for 16 frames (>10 max direct age), then reappears."""
    c0 = np.array([56.0, -4.0, 1.30])
    vel = np.array([-0.9, 0.3, 0.0])
    rad = np.deg2rad(50.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0])

    def fn(f, active_f, t_s, rng):
        # Fully occluded during active frames 32..53 (22 frames -> >10 age LOST even with 5f window)
        if 32 <= active_f <= 53:
            return np.empty((0, 3), dtype=np.float64)
        dt = active_f * 0.1
        c = c0 + vel * dt
        p0, p1 = c - 4.0 * d, c + 4.0 * d
        wire = _sample_wire_frame(p0, p1, 20, rng)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.70, 35, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.68, 35, rng)
        return np.vstack([wire, h0, h1])

    return _assemble_playground_sequence(
        "moving_wire_occlusion_reacquire",
        n_frames=110, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={
            "start_center_world_m": c0.tolist(),
            "velocity_mps": vel.tolist(),
            "direction_world": d.tolist(),
            "occlusion_frames": [47, 68],
        },
        expect={"expect_lost": True, "expect_reacquired": True},
        seed=seed, tilt_deg=10.0,
    )


def _build_fast_oblique_moving_wire(
    name: str,
    *,
    angle_deg: float,
    c0_world: tuple[float, float, float],
    speed_perp_mps: float,
    tilt_deg: float,
    seed: int,
    n_frames: int = 85,
    bootstrap_frames: int = 15,
    pts_per_frame: int = 15,
) -> PlaygroundSyntheticSequence:
    c0 = np.asarray(c0_world, dtype=np.float64)
    rad = np.deg2rad(angle_deg)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    vel = float(speed_perp_mps) * n_perp

    def center_at(f: int) -> np.ndarray:
        active_f = max(0, f - bootstrap_frames)
        return c0 + vel * (active_f * 0.1)

    def fn(f, active_f, t_s, rng):
        c = center_at(f)
        return _sample_wire_frame(c - 4.0 * d, c + 4.0 * d, pts_per_frame, rng, noise_m=0.025)

    seq = _assemble_playground_sequence(
        name,
        n_frames=n_frames,
        bootstrap_frames=bootstrap_frames,
        frame_fn=fn,
        has_wire=True,
        truth={},
        expect={"min_measured_updates": 8, "max_angle_err_deg": 8.0},
        seed=seed,
        tilt_deg=tilt_deg,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ center_at(f)).tolist() for f in range(n_frames)]
    vel_sensor = (R @ vel).tolist()
    dir_sensor = (R @ d).tolist()
    return PlaygroundSyntheticSequence(
        name=seq.name,
        frames=seq.frames,
        times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames,
        has_wire=seq.has_wire,
        truth={
            **seq.truth,
            "start_center_world_m": c0.tolist(),
            "velocity_world_mps": vel.tolist(),
            "velocity_sensor_mps": vel_sensor,
            "direction_world": d.tolist(),
            "direction_sensor": dir_sensor,
            "angle_deg": float(angle_deg),
            "speed_perp_mps": float(abs(speed_perp_mps)),
            "per_frame_center_sensor_m": centers_sensor,
        },
        expect=seq.expect,
    )


def fast_oblique_wire_30deg_moving(seed: int = 201) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: fast 8 m wire at 30 deg moving perpendicular at 2.4 m/s."""
    return _build_fast_oblique_moving_wire(
        "fast_oblique_wire_30deg_moving",
        angle_deg=30.0,
        c0_world=(48.0, -10.0, 1.35),
        speed_perp_mps=2.4,
        tilt_deg=14.0,
        seed=seed,
    )


def fast_oblique_wire_60deg_moving(seed: int = 202) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: fast 8 m wire at 60 deg moving perpendicular at 2.8 m/s."""
    return _build_fast_oblique_moving_wire(
        "fast_oblique_wire_60deg_moving",
        angle_deg=60.0,
        c0_world=(60.0, -4.0, 1.30),
        speed_perp_mps=2.8,
        tilt_deg=12.0,
        seed=seed,
    )


def fast_oblique_wire_90deg_moving(seed: int = 203) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: fast 8 m wire at 90 deg moving perpendicular along +Y at 2.5 m/s."""
    return _build_fast_oblique_moving_wire(
        "fast_oblique_wire_90deg_moving",
        angle_deg=90.0,
        c0_world=(52.0, -8.0, 1.40),
        speed_perp_mps=2.5,
        tilt_deg=10.0,
        seed=seed,
    )


def moving_wire_abrupt_stop(seed: int = 204) -> PlaygroundSyntheticSequence:
    """SYNTHETIC adversarial: 45 deg wire moving at 2.4 m/s then abruptly stopping."""
    bootstrap_frames = 15
    n_frames = 100
    stop_active_f = 35
    c0 = np.array([54.0, -6.0, 1.30], dtype=np.float64)
    rad = np.deg2rad(45.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    vel = 2.4 * np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    c_stop = c0 + vel * (stop_active_f * 0.1)

    def state_at(f: int) -> tuple[np.ndarray, np.ndarray]:
        active_f = max(0, f - bootstrap_frames)
        if active_f < stop_active_f:
            return c0 + vel * (active_f * 0.1), vel
        return c_stop, np.zeros(3, dtype=np.float64)

    def fn(f, active_f, t_s, rng):
        c, _ = state_at(f)
        p0, p1 = c - 4.0 * d, c + 4.0 * d
        wire = _sample_wire_frame(p0, p1, 18, rng, noise_m=0.025)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.70, 28, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.68, 28, rng)
        return np.vstack([wire, h0, h1])

    seq = _assemble_playground_sequence(
        "moving_wire_abrupt_stop",
        n_frames=n_frames,
        bootstrap_frames=bootstrap_frames,
        frame_fn=fn,
        has_wire=True,
        truth={},
        expect={"stop_frame": bootstrap_frames + stop_active_f},
        seed=seed,
        tilt_deg=12.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ state_at(f)[0]).tolist() for f in range(n_frames)]
    vels_sensor = [(R @ state_at(f)[1]).tolist() for f in range(n_frames)]
    return PlaygroundSyntheticSequence(
        name=seq.name,
        frames=seq.frames,
        times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames,
        has_wire=seq.has_wire,
        truth={
            **seq.truth,
            "stop_frame": bootstrap_frames + stop_active_f,
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": centers_sensor,
            "per_frame_vel_sensor_mps": vels_sensor,
        },
        expect=seq.expect,
    )


def moving_wire_reversal(seed: int = 205) -> PlaygroundSyntheticSequence:
    """SYNTHETIC adversarial: 50 deg wire moving at +2.2 m/s then abruptly reversing to -2.0 m/s."""
    bootstrap_frames = 15
    n_frames = 105
    rev_active_f = 35
    c0 = np.array([52.0, -8.0, 1.30], dtype=np.float64)
    rad = np.deg2rad(50.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    vel_fwd = 2.2 * n_perp
    vel_rev = -2.0 * n_perp
    c_turn = c0 + vel_fwd * (rev_active_f * 0.1)

    def state_at(f: int) -> tuple[np.ndarray, np.ndarray]:
        active_f = max(0, f - bootstrap_frames)
        if active_f < rev_active_f:
            return c0 + vel_fwd * (active_f * 0.1), vel_fwd
        return c_turn + vel_rev * ((active_f - rev_active_f) * 0.1), vel_rev

    def fn(f, active_f, t_s, rng):
        c, _ = state_at(f)
        p0, p1 = c - 4.0 * d, c + 4.0 * d
        return _sample_wire_frame(p0, p1, 18, rng, noise_m=0.025)

    seq = _assemble_playground_sequence(
        "moving_wire_reversal",
        n_frames=n_frames,
        bootstrap_frames=bootstrap_frames,
        frame_fn=fn,
        has_wire=True,
        truth={},
        expect={"reversal_frame": bootstrap_frames + rev_active_f},
        seed=seed,
        tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ state_at(f)[0]).tolist() for f in range(n_frames)]
    vels_sensor = [(R @ state_at(f)[1]).tolist() for f in range(n_frames)]
    return PlaygroundSyntheticSequence(
        name=seq.name,
        frames=seq.frames,
        times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames,
        has_wire=seq.has_wire,
        truth={
            **seq.truth,
            "reversal_frame": bootstrap_frames + rev_active_f,
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": centers_sensor,
            "per_frame_vel_sensor_mps": vels_sensor,
        },
        expect=seq.expect,
    )


def sagging_catenary_wire_50m(seed: int = 113) -> PlaygroundSyntheticSequence:
    """SYNTHETIC: 10 m suspended wire at ~50 m with realistic 0.22 m parabolic sag + 2 holders."""
    center = np.array([48.0, 12.0, 1.85])
    rad = np.deg2rad(38.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0])
    half_span = 5.0
    sag_m = 0.22
    p0 = center - half_span * d
    p1 = center + half_span * d

    def fn(f, active_f, t_s, rng):
        u = rng.uniform(0.0, 1.0, size=24)
        base = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
        # Gravity-aligned parabolic sag: z drops by sag_m at midpoint (u = 0.5).
        base[:, 2] -= 4.0 * sag_m * u * (1.0 - u)
        wire = base + rng.normal(0.0, 0.015, base.shape)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.80, 35, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.78, 35, rng)
        return np.vstack([wire, h0, h1])

    return _assemble_playground_sequence(
        "sagging_catenary_wire_50m",
        n_frames=65,
        bootstrap_frames=15,
        frame_fn=fn,
        has_wire=True,
        truth={
            "endpoints_world_m": [p0.tolist(), p1.tolist()],
            "direction_world": d.tolist(),
            "sag_amplitude_m": sag_m,
        },
        expect={"min_measured_updates": 6, "min_sag_m": 0.10, "max_sag_m": 0.35},
        seed=seed,
        tilt_deg=14.0,
    )


def maneuver_abrupt_stop_held(seed: int = 211) -> PlaygroundSyntheticSequence:
    """SYNTHETIC M1 maneuver: 8 m held wire moving at 2.6 m/s then abruptly stopping."""
    bootstrap_frames = 15
    n_frames = 105
    stop_active_f = 35
    c0 = np.array([50.0, -8.0, 1.35], dtype=np.float64)
    rad = np.deg2rad(35.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    vel = 2.6 * n_perp
    c_stop = c0 + vel * (stop_active_f * 0.1)

    def state_at(f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        af = max(0, f - bootstrap_frames)
        if af < stop_active_f:
            c = c0 + vel * (af * 0.1)
            v = vel
        else:
            c = c_stop
            v = np.zeros(3, dtype=np.float64)
        return c, v, d

    def fn(f, active_f, t_s, rng):
        c, _, du = state_at(f)
        p0, p1 = c - 4.0 * du, c + 4.0 * du
        wire = _sample_wire_frame(p0, p1, 20, rng, noise_m=0.022)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.72, 32, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.70, 32, rng)
        return np.vstack([wire, h0, h1])

    seq = _assemble_playground_sequence(
        "maneuver_abrupt_stop_held",
        n_frames=n_frames, bootstrap_frames=bootstrap_frames, frame_fn=fn,
        has_wire=True, truth={}, expect={"stop_frame": bootstrap_frames + stop_active_f},
        seed=seed, tilt_deg=12.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    ep_sensor = []
    centers_sensor = []
    for f in range(n_frames):
        c, _, du = state_at(f)
        centers_sensor.append((R @ c).tolist())
        ep_sensor.append([(R @ (c - 4.0 * du)).tolist(), (R @ (c + 4.0 * du)).tolist()])
    return PlaygroundSyntheticSequence(
        name=seq.name, frames=seq.frames, times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames, has_wire=True,
        truth={
            **seq.truth,
            "maneuver_window": [bootstrap_frames + stop_active_f - 5, bootstrap_frames + stop_active_f + 25],
            "per_frame_center_sensor_m": centers_sensor,
            "per_frame_endpoints_sensor_m": ep_sensor,
            "true_length_m": 8.0,
        },
        expect=seq.expect,
    )


def maneuver_180_reversal_held(seed: int = 212) -> PlaygroundSyntheticSequence:
    """SYNTHETIC M1 maneuver: 7.5 m held wire reversing smoothly+sharply from +2.4 to -2.2 m/s."""
    bootstrap_frames = 15
    n_frames = 115
    turn_f = 35
    decel_frames = 8  # 0.8 s rapid braking + reversal
    c0 = np.array([54.0, -7.0, 1.32], dtype=np.float64)
    rad = np.deg2rad(48.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    v_fwd = 2.4
    v_rev = -2.2

    # Precompute exact discrete kinematics in world frame
    cs_w: list[np.ndarray] = []
    vs_w: list[np.ndarray] = []
    cur_c = c0.copy()
    for f in range(n_frames):
        af = max(0, f - bootstrap_frames)
        if af <= turn_f:
            spd = v_fwd
        elif af <= turn_f + decel_frames:
            u = (af - turn_f) / float(decel_frames)
            spd = v_fwd + (v_rev - v_fwd) * u
        else:
            spd = v_rev
        if f > bootstrap_frames:
            cur_c = cur_c + (spd * n_perp) * 0.1
        cs_w.append(cur_c.copy())
        vs_w.append(spd * n_perp)

    def fn(f, active_f, t_s, rng):
        c = cs_w[f]
        p0, p1 = c - 3.75 * d, c + 3.75 * d
        wire = _sample_wire_frame(p0, p1, 20, rng, noise_m=0.022)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.72, 32, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.68, 32, rng)
        return np.vstack([wire, h0, h1])

    seq = _assemble_playground_sequence(
        "maneuver_180_reversal_held",
        n_frames=n_frames, bootstrap_frames=bootstrap_frames, frame_fn=fn,
        has_wire=True, truth={}, expect={"reversal_frame": bootstrap_frames + turn_f},
        seed=seed, tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ cs_w[f]).tolist() for f in range(n_frames)]
    ep_sensor = [[(R @ (cs_w[f] - 3.75 * d)).tolist(), (R @ (cs_w[f] + 3.75 * d)).tolist()] for f in range(n_frames)]
    return PlaygroundSyntheticSequence(
        name=seq.name, frames=seq.frames, times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames, has_wire=True,
        truth={
            **seq.truth,
            "maneuver_window": [bootstrap_frames + turn_f - 5, bootstrap_frames + turn_f + decel_frames + 25],
            "per_frame_center_sensor_m": centers_sensor,
            "per_frame_endpoints_sensor_m": ep_sensor,
            "true_length_m": 7.5,
        },
        expect=seq.expect,
    )


def maneuver_single_end_swing(seed: int = 213) -> PlaygroundSyntheticSequence:
    """SYNTHETIC M1 maneuver: 8 m held wire swinging around one stationary holder (omega = 0.38 rad/s)."""
    bootstrap_frames = 15
    n_frames = 100
    pivot = np.array([42.0, -4.0, 1.30], dtype=np.float64)
    length_m = 8.0
    theta0 = math.radians(-20.0)
    omega = 0.38  # rad/s -> outer holder moves at ~3.0 m/s, center at ~1.5 m/s!

    def endpoints_at(f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        af = max(0, f - bootstrap_frames)
        th = theta0 + omega * (af * 0.1)
        du = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
        p0 = pivot.copy()
        p1 = pivot + length_m * du
        return p0, p1, du

    def fn(f, active_f, t_s, rng):
        p0, p1, _ = endpoints_at(f)
        wire = _sample_wire_frame(p0, p1, 22, rng, noise_m=0.022)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.72, 34, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.70, 34, rng)
        return np.vstack([wire, h0, h1])

    seq = _assemble_playground_sequence(
        "maneuver_single_end_swing",
        n_frames=n_frames, bootstrap_frames=bootstrap_frames, frame_fn=fn,
        has_wire=True, truth={}, expect={"min_measured_updates": 8, "omega_radps": omega},
        seed=seed, tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = []
    ep_sensor = []
    for f in range(n_frames):
        p0, p1, _ = endpoints_at(f)
        c = 0.5 * (p0 + p1)
        centers_sensor.append((R @ c).tolist())
        ep_sensor.append([(R @ p0).tolist(), (R @ p1).tolist()])
    return PlaygroundSyntheticSequence(
        name=seq.name, frames=seq.frames, times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames, has_wire=True,
        truth={
            **seq.truth,
            "maneuver_window": [bootstrap_frames + 15, n_frames - 6],
            "omega_radps": omega,
            "per_frame_center_sensor_m": centers_sensor,
            "per_frame_endpoints_sensor_m": ep_sensor,
            "true_length_m": length_m,
        },
        expect=seq.expect,
    )


def slack_catenary_large_sag(seed: int = 214) -> PlaygroundSyntheticSequence:
    """SYNTHETIC M1 geometry: 10 m slack rope with large 0.55 m parabolic sag + 2 holders."""
    center = np.array([46.0, 8.0, 1.95], dtype=np.float64)
    rad = np.deg2rad(32.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    half_span = 5.0
    sag_m = 0.55
    p0 = center - half_span * d
    p1 = center + half_span * d

    def fn(f, active_f, t_s, rng):
        u = rng.uniform(0.0, 1.0, size=26)
        base = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
        base[:, 2] -= 4.0 * sag_m * u * (1.0 - u)
        wire = base + rng.normal(0.0, 0.015, base.shape)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.85, 36, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.82, 36, rng)
        return np.vstack([wire, h0, h1])

    return _assemble_playground_sequence(
        "slack_catenary_large_sag",
        n_frames=65, bootstrap_frames=15, frame_fn=fn, has_wire=True,
        truth={
            "endpoints_world_m": [p0.tolist(), p1.tolist()],
            "direction_world": d.tolist(),
            "sag_amplitude_m": sag_m,
        },
        expect={"min_measured_updates": 6, "expect_catenary": True, "min_sag_m": 0.35, "max_sag_m": 0.75},
        seed=seed, tilt_deg=12.0,
    )


def dual_parallel_wires_moving(seed: int = 215) -> PlaygroundSyntheticSequence:
    """SYNTHETIC M1 multi-track: two parallel 8 m wires separated by 9 m moving at different speeds."""
    bootstrap_frames = 15
    n_frames = 90
    rad = np.deg2rad(40.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    c1_0 = np.array([38.0, -10.0, 1.35], dtype=np.float64)
    v1 = 1.8 * n_perp
    c2_0 = np.array([50.0, 4.0, 1.40], dtype=np.float64)
    v2 = -1.6 * n_perp

    def fn(f, active_f, t_s, rng):
        dt = active_f * 0.1
        c1 = c1_0 + v1 * dt
        c2 = c2_0 + v2 * dt
        w1 = _sample_wire_frame(c1 - 4.0 * d, c1 + 4.0 * d, 20, rng, noise_m=0.022)
        w2 = _sample_wire_frame(c2 - 4.0 * d, c2 + 4.0 * d, 20, rng, noise_m=0.022)
        return np.vstack([w1, w2])

    return _assemble_playground_sequence(
        "dual_parallel_wires_moving",
        n_frames=n_frames, bootstrap_frames=bootstrap_frames, frame_fn=fn, has_wire=True,
        truth={
            "wire1_start_world_m": c1_0.tolist(), "wire1_vel_mps": v1.tolist(),
            "wire2_start_world_m": c2_0.tolist(), "wire2_vel_mps": v2.tolist(),
            "direction_world": d.tolist(),
        },
        expect={"min_active_tracks": 2},
        seed=seed, tilt_deg=10.0,
    )


PLAYGROUND_SCENARIO_BUILDERS = {
    fn.__name__: fn for fn in (
        oblique_wire_30deg_stationary,
        oblique_wire_60deg_moving,
        oblique_wire_90deg_far,
        held_wire_two_holders_45deg,
        no_rope_two_runners_negative,
        no_rope_pedestrian_near_goal_fence_negative,
        moving_wire_occlusion_reacquire,
        fast_oblique_wire_30deg_moving,
        fast_oblique_wire_60deg_moving,
        fast_oblique_wire_90deg_moving,
        moving_wire_abrupt_stop,
        moving_wire_reversal,
        sagging_catenary_wire_50m,
        maneuver_abrupt_stop_held,
        maneuver_180_reversal_held,
        maneuver_single_end_swing,
        slack_catenary_large_sag,
        dual_parallel_wires_moving,
    )
}


def build_playground_scenario(name: str, seed: int | None = None) -> PlaygroundSyntheticSequence:
    if name not in PLAYGROUND_SCENARIO_BUILDERS:
        raise ValueError(f"unknown playground synthetic scenario {name!r}")
    builder = PLAYGROUND_SCENARIO_BUILDERS[name]
    return builder() if seed is None else builder(seed)
