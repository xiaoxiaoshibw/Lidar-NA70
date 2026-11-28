"""SYNTHETIC 8-scenario ground-truth benchmark & CLEAR MOT / IDF1 / IDSW evaluator for NA70 2.5D/3D human perception.

ALL scenarios and metrics produced by this module are explicitly marked ``SYNTHETIC``.
Covers the 8 critical failure modes of NA70 non-repetitive petal-scan LiDAR:
  1. regular_walk_jog          : single pedestrians walking/jogging across 15-45 m
  2. side_by_side_pair         : two pedestrians walking side-by-side at 0.95 m lateral spacing
  3. crossing_with_occlusion   : two pedestrians crossing diagonally with 0.7 s brief occlusion
  4. far_sparse_partial_scan   : pedestrians at 40 m & 52 m with partial-body 5-frame scan slices (dz = 0.25-0.55 m)
  5. high_speed_sprint         : runner sprinting at 4.5 m/s (5-frame 0.5 s motion smear > 2.4 m without deskew)
  6. pause_and_resume          : pedestrian walking -> 3.0 s full pause -> resuming walk
  7. dual_wire_holders_moving  : moving thin wire with 2 upright holders (one sparse) to check dual recall & zero wire crosstalk
  8. non_human_negatives       : large vehicle-like box (3.8x1.8x1.5 m), small flying ball (0.35 m), elongated object (3.0x0.4x0.5 m), and static flickering fence

Runtime dependencies: pure NumPy + SciPy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import (
    UNKNOWN_MOVING_LABEL,
)
from .moving_objects import (
    MOTION_STATE_MOVING,
    MOTION_STATE_QUASI_STATIC,
)


SYNTHETIC_EVIDENCE_LABEL = "SYNTHETIC"

HUMAN_GT_CLASSES = frozenset({"pedestrian_runner", "wire_holder"})
NON_HUMAN_GT_CLASS = "non_human_dynamic"


@dataclass(frozen=True)
class SyntheticGTObject:
    gt_id: str
    gt_class: str  # "pedestrian_runner" | "wire_holder" | "non_human_dynamic"
    center_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float]
    size_m: tuple[float, float, float]
    is_moving: bool = True
    is_occluded: bool = False
    expected_size_tier: str | None = None
    tag: str = ""


@dataclass(frozen=True)
class SyntheticHumanScenario:
    name: str
    description: str
    bootstrap_frames: int
    eval_start_frame: int
    frames: list[np.ndarray]
    times_s: list[float]
    point_time_offsets: list[np.ndarray]
    gt_by_frame: dict[int, list[SyntheticGTObject]]
    evidence_label: str = SYNTHETIC_EVIDENCE_LABEL


def _make_ground_and_fence(rng: np.random.Generator, *, include_fence: bool = True) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(np.linspace(10.0, 74.0, 34), np.linspace(-24.0, 24.0, 26))
    ground = np.column_stack([
        gx.ravel(),
        gy.ravel(),
        np.zeros(gx.size),
        np.full(gx.size, 36.0),
    ])
    if not include_fence:
        return ground, np.empty((0, 4), dtype=np.float64)
    fy = np.linspace(-20.0, 20.0, 96)
    fz = np.linspace(0.2, 2.4, 8)
    fyg, fzg = np.meshgrid(fy, fz)
    fence = np.column_stack([
        np.full(fyg.size, 68.0),
        fyg.ravel(),
        fzg.ravel(),
        np.full(fyg.size, 65.0),
    ])
    return ground, fence


def _sample_human_frame_pts(
    center_xy: tuple[float, float],
    vel_xy: tuple[float, float],
    rng: np.random.Generator,
    *,
    n_pts: int = 16,
    height_m: float = 1.72,
    z_band: tuple[float, float] | None = None,
    radius_x: float = 0.22,
    radius_y: float = 0.24,
    intensity: float = 42.0,
    intra_frame_offsets: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample realistic single-frame NA70 returns on a human torso/legs/head with intra-frame motion."""
    if n_pts <= 0:
        return np.empty((0, 4), dtype=np.float64), np.empty((0,), dtype=np.float64)
    if intra_frame_offsets is None:
        offs = np.sort(rng.uniform(-0.095, 0.0, size=n_pts))
    else:
        offs = np.asarray(intra_frame_offsets, dtype=np.float64)

    cx, cy = float(center_xy[0]), float(center_xy[1])
    vx, vy = float(vel_xy[0]), float(vel_xy[1])

    if z_band is not None:
        z_lo, z_hi = float(z_band[0]), float(z_band[1])
        zs = rng.uniform(z_lo, z_hi, size=n_pts)
    else:
        # Realistic human vertical distribution: legs + torso + head
        parts = rng.choice(3, size=n_pts, p=[0.30, 0.52, 0.18])
        zs = np.empty(n_pts, dtype=np.float64)
        m_leg = parts == 0
        m_tor = parts == 1
        m_hd = parts == 2
        zs[m_leg] = rng.uniform(0.18, 0.78, size=int(np.count_nonzero(m_leg)))
        zs[m_tor] = rng.uniform(0.78, min(1.45, height_m - 0.20), size=int(np.count_nonzero(m_tor)))
        zs[m_hd] = rng.uniform(max(1.35, height_m - 0.25), height_m, size=int(np.count_nonzero(m_hd)))

    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_pts)
    # Taper radius slightly near head and ankles
    rad_scale = np.where(zs > height_m - 0.28, 0.58, np.where(zs < 0.70, 0.78, 1.0))
    rad = rng.uniform(0.25, 1.0, size=n_pts) * rad_scale
    dx = rad * radius_x * np.cos(ang)
    dy = rad * radius_y * np.sin(ang)

    xs = cx + vx * offs + dx
    ys = cy + vy * offs + dy
    inten = np.clip(rng.normal(intensity, 5.0, size=n_pts), 6.0, 250.0)
    pts = np.column_stack([xs, ys, zs, inten]).astype(np.float64)
    return pts, offs


def _sample_box_frame_pts(
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    vel_xyz: tuple[float, float, float],
    rng: np.random.Generator,
    *,
    n_pts: int = 36,
    intensity: float = 82.0,
) -> tuple[np.ndarray, np.ndarray]:
    offs = np.sort(rng.uniform(-0.095, 0.0, size=n_pts))
    cx, cy, cz = center_xyz
    dx, dy, dz = size_xyz
    vx, vy, vz = vel_xyz
    xs = cx + vx * offs + rng.uniform(-0.5 * dx, 0.5 * dx, size=n_pts)
    ys = cy + vy * offs + rng.uniform(-0.5 * dy, 0.5 * dy, size=n_pts)
    zs = cz + vz * offs + rng.uniform(-0.5 * dz, 0.5 * dz, size=n_pts)
    inten = np.clip(rng.normal(intensity, 6.0, size=n_pts), 6.0, 250.0)
    return np.column_stack([xs, ys, zs, inten]).astype(np.float64), offs


def _build_scene_frame(
    ground_base: np.ndarray,
    fence_base: np.ndarray,
    extra_chunks: list[tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    g = ground_base.copy()
    g[:, :3] += rng.normal(0.0, 0.015, size=(len(g), 3))
    chunks = [g]
    offs = [np.zeros(len(g), dtype=np.float64)]
    if len(fence_base) > 0:
        f = fence_base.copy()
        f[:, :3] += rng.normal(0.0, 0.02, size=(len(f), 3))
        chunks.append(f)
        offs.append(np.zeros(len(f), dtype=np.float64))
    for pts, o in extra_chunks:
        if len(pts) > 0:
            chunks.append(pts)
            offs.append(o)
    return np.vstack(chunks).astype(np.float64), np.concatenate(offs).astype(np.float64)


def build_human_3d_benchmark_scenarios(seed: int = 20261128) -> list[SyntheticHumanScenario]:
    """Generate all 8 SYNTHETIC ground-truth MOT scenarios."""
    scenarios: list[SyntheticHumanScenario] = []
    n_boot = 6

    # 1. Regular walk & jog (15-45 m)
    def _s1() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 1)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 55
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                dt = (fi - n_boot) * 0.1
                # Walker at x=20 m, y: -6 -> +1.7 m (1.4 m/s)
                p1x, p1y = 20.0 + 0.15 * dt, -6.0 + 1.4 * dt
                chunks.append(_sample_human_frame_pts((p1x, p1y), (0.15, 1.4), rng, n_pts=18, height_m=1.74))
                gt_f.append(SyntheticGTObject("gt-walk", "pedestrian_runner", (p1x, p1y, 0.92), (0.15, 1.4, 0.0), (0.55, 0.55, 1.60), True, tag="regular"))
                # Jogger at x=38 m, y: +8 -> -6.3 m (2.6 m/s)
                p2x, p2y = 38.0 - 0.2 * dt, 8.0 - 2.6 * dt
                chunks.append(_sample_human_frame_pts((p2x, p2y), (-0.2, -2.6), rng, n_pts=14, height_m=1.76))
                gt_f.append(SyntheticGTObject("gt-jog", "pedestrian_runner", (p2x, p2y, 0.94), (-0.2, -2.6, 0.0), (0.55, 0.55, 1.62), True, tag="regular"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="1_regular_walk_jog",
            description="Single pedestrians walking (1.4 m/s @ 20 m) and jogging (2.6 m/s @ 38 m)",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 2. Side-by-side pair walking closely (0.95 m spacing)
    def _s2() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 2)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 55
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                dt = (fi - n_boot) * 0.1
                y_pos = -6.5 + 1.35 * dt
                x_left = 24.0
                x_right = 24.95  # 0.95 m side-by-side separation (< 1.15 m v1 cluster radius!)
                chunks.append(_sample_human_frame_pts((x_left, y_pos), (0.0, 1.35), rng, n_pts=18, height_m=1.72, radius_x=0.20, radius_y=0.20))
                chunks.append(_sample_human_frame_pts((x_right, y_pos + 0.08), (0.0, 1.35), rng, n_pts=18, height_m=1.68, radius_x=0.20, radius_y=0.20))
                gt_f.append(SyntheticGTObject("gt-sbs-1", "pedestrian_runner", (x_left, y_pos, 0.92), (0.0, 1.35, 0.0), (0.48, 0.48, 1.58), True, tag="side_by_side"))
                gt_f.append(SyntheticGTObject("gt-sbs-2", "pedestrian_runner", (x_right, y_pos + 0.08), (0.0, 1.35, 0.0), (0.48, 0.48, 1.54), True, tag="side_by_side"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="2_side_by_side_pair",
            description="Two pedestrians walking side-by-side at 0.95 m spacing @ 24 m",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 3. Diagonal crossing with 0.7 s occlusion
    def _s3() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 3)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 65
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                k = fi - n_boot
                dt = k * 0.1
                # Person A crosses from (26, -5.5) -> (32, +5.5) at (0.95, 1.75) m/s
                ax, ay = 26.0 + 0.95 * dt, -5.5 + 1.75 * dt
                # Person B crosses from (32, -5.5) -> (26, +5.5) at (-0.95, 1.75) m/s; occluded around k=28..34 (0.7 s)
                bx, by = 32.0 - 0.95 * dt, -5.5 + 1.75 * dt
                b_occ = 28 <= k <= 34
                chunks.append(_sample_human_frame_pts((ax, ay), (0.95, 1.75), rng, n_pts=18, height_m=1.76))
                gt_f.append(SyntheticGTObject("gt-cross-A", "pedestrian_runner", (ax, ay, 0.94), (0.95, 1.75, 0.0), (0.52, 0.52, 1.62), True, tag="crossing"))
                if not b_occ:
                    chunks.append(_sample_human_frame_pts((bx, by), (-0.95, 1.75), rng, n_pts=18, height_m=1.68))
                gt_f.append(SyntheticGTObject("gt-cross-B", "pedestrian_runner", (bx, by, 0.90), (-0.95, 1.75, 0.0), (0.52, 0.52, 1.54), True, is_occluded=b_occ, tag="crossing"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="3_crossing_with_occlusion",
            description="Two pedestrians crossing diagonally with 0.7 s occlusion on person B",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 4. Far-range sparse partial-body scan (40 m & 52 m; single 5-frame dz = 0.25-0.55 m)
    def _s4() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 4)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 65
        # Slow vertical petal sweep cycling between legs/torso/upper-body every ~5 frames
        bands = [(0.22, 0.56), (0.68, 1.08), (1.18, 1.64)]
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                k = fi - n_boot
                dt = k * 0.1
                b_idx1 = (k // 5) % len(bands)
                b_idx2 = ((k // 5) + 1) % len(bands)
                # Person 1 at 42 m, walking 1.5 m/s
                x1, y1 = 42.0, -7.0 + 1.5 * dt
                chunks.append(_sample_human_frame_pts((x1, y1), (0.0, 1.5), rng, n_pts=4, height_m=1.72, z_band=bands[b_idx1]))
                gt_f.append(SyntheticGTObject("gt-far-42", "pedestrian_runner", (x1, y1, 0.92), (0.0, 1.5, 0.0), (0.55, 0.55, 1.58), True, tag="far_sparse"))
                # Person 2 at 54 m, walking 1.3 m/s
                x2, y2 = 54.0, 6.5 - 1.3 * dt
                chunks.append(_sample_human_frame_pts((x2, y2), (0.0, -1.3), rng, n_pts=3, height_m=1.70, z_band=bands[b_idx2]))
                gt_f.append(SyntheticGTObject("gt-far-54", "pedestrian_runner", (x2, y2, 0.90), (0.0, -1.3, 0.0), (0.55, 0.55, 1.55), True, tag="far_sparse"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="4_far_sparse_partial_scan",
            description="Far-range (42 m & 54 m) pedestrians with sparse partial-body 5-frame scan slices (dz=0.34-0.46 m)",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 19,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 5. High-speed sprint (4.5 m/s)
    def _s5() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 5)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 50
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                dt = (fi - n_boot) * 0.1
                rx, ry = 28.0, -12.0 + 4.5 * dt
                chunks.append(_sample_human_frame_pts((rx, ry), (0.0, 4.5), rng, n_pts=14, height_m=1.78, radius_x=0.24, radius_y=0.28))
                gt_f.append(SyntheticGTObject("gt-sprint", "pedestrian_runner", (rx, ry, 0.95), (0.0, 4.5, 0.0), (0.58, 0.62, 1.65), True, tag="high_speed"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="5_high_speed_sprint",
            description="High-speed runner at 4.5 m/s (raw 5-frame smear > 2.4 m without deskew)",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 6. Walk -> pause 3.0 s -> resume walking
    def _s6() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 6)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 85  # 25f walk + 30f pause + 30f walk
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                k = fi - n_boot
                if k < 25:
                    py = -6.0 + 1.6 * (k * 0.1)
                    vy = 1.6
                    moving = True
                elif k < 55:
                    py = -6.0 + 1.6 * 2.5
                    vy = 0.0
                    moving = False
                else:
                    py = -6.0 + 1.6 * 2.5 + 1.6 * ((k - 55) * 0.1)
                    vy = 1.6
                    moving = True
                px = 26.0
                chunks.append(_sample_human_frame_pts((px, py), (0.0, vy), rng, n_pts=18, height_m=1.73))
                gt_f.append(SyntheticGTObject("gt-pause", "pedestrian_runner", (px, py, 0.92), (0.0, vy, 0.0), (0.52, 0.52, 1.60), moving, tag="pause_resume"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="6_pause_and_resume",
            description="Pedestrian walks 2.5 s -> pauses 3.0 s -> resumes walking 3.0 s",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 7. Dual wire holders synchronously moving a thin wire
    def _s7() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 7)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 55
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                dt = (fi - n_boot) * 0.1
                wx = 34.0 + 1.15 * dt
                wy_vals = np.linspace(-2.6, 2.6, 20)
                w_off = np.sort(rng.uniform(-0.095, 0.0, size=len(wy_vals)))
                w_pts = np.column_stack([
                    wx + 1.15 * w_off + rng.normal(0.0, 0.015, size=len(wy_vals)),
                    wy_vals + rng.normal(0.0, 0.02, size=len(wy_vals)),
                    np.full(len(wy_vals), 1.42) + rng.normal(0.0, 0.015, size=len(wy_vals)),
                    np.full(len(wy_vals), 48.0),
                ])
                chunks.append((w_pts, w_off))
                # Holder 0 (normal density) & Holder 1 (sparser partial returns, testing dual-end recall)
                chunks.append(_sample_human_frame_pts((wx, -3.45), (1.15, 0.0), rng, n_pts=18, height_m=1.72))
                chunks.append(_sample_human_frame_pts((wx, +3.45), (1.15, 0.0), rng, n_pts=7, height_m=1.68))
                gt_f.append(SyntheticGTObject("gt-holder-L", "wire_holder", (wx, -3.45, 0.92), (1.15, 0.0, 0.0), (0.55, 0.55, 1.60), True, tag="wire_holder"))
                gt_f.append(SyntheticGTObject("gt-holder-R", "wire_holder", (wx, +3.45, 0.90), (1.15, 0.0, 0.0), (0.55, 0.55, 1.56), True, tag="wire_holder"))
            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="7_dual_wire_holders_moving",
            description="Moving thin wire (1.15 m/s @ 34-40 m) with 2 holders (one sparse) checking dual recall & 0 wire crosstalk",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    # 8. Non-human dynamic negatives + static flickering fence
    def _s8() -> SyntheticHumanScenario:
        rng = np.random.default_rng(seed + 8)
        g_base, f_base = _make_ground_and_fence(rng)
        frames, times, offsets, gt = [], [], [], {}
        n_active = 50
        for fi in range(n_boot + n_active):
            t = fi * 0.1
            chunks = []
            gt_f: list[SyntheticGTObject] = []
            if fi >= n_boot:
                dt = (fi - n_boot) * 0.1
                # A: Large vehicle-like moving box (3.8 x 1.8 x 1.5 m, 2.8 m/s)
                vy_a = -2.8
                ay = 8.5 + vy_a * dt
                chunks.append(_sample_box_frame_pts((48.0, ay, 1.00), (1.8, 3.8, 1.5), (0.0, vy_a, 0.0), rng, n_pts=44, intensity=90.0))
                gt_f.append(SyntheticGTObject("gt-veh", NON_HUMAN_GT_CLASS, (48.0, ay, 1.00), (0.0, vy_a, 0.0), (1.8, 3.8, 1.5), True, expected_size_tier="LARGE", tag="non_human"))

                # B: Small moving ball/drone (0.35 m cube at z=1.8 m, 3.2 m/s)
                vy_b = 3.2
                by = -9.0 + vy_b * dt
                chunks.append(_sample_box_frame_pts((22.0, by, 1.80), (0.35, 0.35, 0.35), (0.0, vy_b, 0.0), rng, n_pts=14, intensity=60.0))
                gt_f.append(SyntheticGTObject("gt-ball", NON_HUMAN_GT_CLASS, (22.0, by, 1.80), (0.0, vy_b, 0.0), (0.35, 0.35, 0.35), True, expected_size_tier="SMALL", tag="non_human"))

                # C: Elongated moving object (3.0 x 0.4 x 0.5 m at z=0.85 m, 2.2 m/s)
                vy_c = -2.2
                cy = 7.0 + vy_c * dt
                chunks.append(_sample_box_frame_pts((34.0, cy, 0.85), (0.40, 3.0, 0.50), (0.0, vy_c, 0.0), rng, n_pts=24, intensity=72.0))
                gt_f.append(SyntheticGTObject("gt-elong", NON_HUMAN_GT_CLASS, (34.0, cy, 0.85), (0.0, vy_c, 0.0), (0.40, 3.0, 0.50), True, expected_size_tier="ELONGATED", tag="non_human"))

                # D: Static flickering fence adjacent to x=68 m background fence (NOT in GT -> must be 0 FP!)
                fy_jit = -11.0 + 0.14 * math.sin(fi * 0.7)
                chunks.append(_sample_box_frame_pts((67.55, fy_jit, 1.25), (0.25, 1.4, 1.6), (0.0, 0.0, 0.0), rng, n_pts=22, intensity=65.0))

            pts, off = _build_scene_frame(g_base, f_base, chunks, rng)
            frames.append(pts)
            times.append(t)
            offsets.append(off)
            gt[fi] = gt_f
        return SyntheticHumanScenario(
            name="8_non_human_negatives",
            description="Large vehicle box + small hovering ball + elongated object + static flickering fence (must reject as UNKNOWN_MOVING / suppress fence)",
            bootstrap_frames=n_boot,
            eval_start_frame=n_boot + 14,
            frames=frames,
            times_s=times,
            point_time_offsets=offsets,
            gt_by_frame=gt,
        )

    for builder in (_s1, _s2, _s3, _s4, _s5, _s6, _s7, _s8):
        scenarios.append(builder())
    return scenarios


def score_synthetic_scenario(
    scenario: SyntheticHumanScenario,
    rows: Sequence[dict],
    *,
    match_dist_m: float = 1.60,
    sbs_match_dist_m: float = 0.75,
) -> dict:
    """Compute CLEAR MOT, IDF1, IDSW, Human P/R/F1, Non-Human UNKNOWN_MOVING acc, and scenario-specific metrics."""
    eval_rows = [r for r in rows if int(r["frame"]) >= scenario.eval_start_frame]

    # Association & classification counters
    human_gt_total = 0
    human_tp = 0
    human_fp = 0
    human_fn = 0
    human_cls_correct = 0  # matched human GT and predicted pedestrian_runner or wire_holder
    human_unk_mis = 0      # matched human GT but predicted UNKNOWN_MOVING

    non_human_gt_total = 0
    non_human_matched = 0
    non_human_unknown_correct = 0
    non_human_human_fp = 0

    static_fence_fp_frames = 0
    wire_crosstalk_count = 0

    # CLEAR MOT counters (over all visible GT objects in scenario)
    mot_gt_total = 0
    mot_tp = 0
    mot_fp = 0
    mot_fn = 0
    mot_idsw = 0
    last_gt_to_pred: dict[str, str] = {}

    # Global co-occurrence counts for IDF1
    gt_counts: dict[str, int] = {}
    pred_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}

    # Scenario-specific counters
    sbs_ticks = 0
    sbs_separated_ticks = 0
    far_gt_total = 0
    far_human_recalled = 0
    pause_ticks = 0
    pause_retained_ticks = 0
    dual_holder_ticks = 0
    dual_holder_both_ticks = 0

    # Label flips across tracks
    track_last_label: dict[str, str] = {}
    label_transitions = 0
    label_flips = 0

    for r in eval_rows:
        fi = int(r["frame"])
        objs = list(r.get("moving_objects") or [])
        gts_all = list(scenario.gt_by_frame.get(fi, ()))
        gts_vis = [g for g in gts_all if not g.is_occluded]

        # Wire crosstalk check
        wire_crosstalk_count += sum(1 for o in objs if o.get("semantic_label") == "thin_wire")

        # Static fence FP check (near x >= 64 m)
        if any(o.get("motion_state") == MOTION_STATE_MOVING and float(o["center_m"][0]) >= 64.0 for o in objs):
            static_fence_fp_frames += 1

        # Track label flips
        for o in objs:
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])
            prev_l = track_last_label.get(oid)
            if prev_l is not None:
                label_transitions += 1
                if prev_l != lbl:
                    label_flips += 1
            track_last_label[oid] = lbl

        # Hungarian 1-to-1 matching in XY (ground-leveled / sensor frame are identical in flat-ground synth)
        n_g = len(gts_vis)
        n_p = len(objs)
        mot_gt_total += n_g
        for g in gts_vis:
            gt_counts[g.gt_id] = gt_counts.get(g.gt_id, 0) + 1
            if g.gt_class in HUMAN_GT_CLASSES:
                human_gt_total += 1
                if g.tag == "far_sparse":
                    far_gt_total += 1
            else:
                non_human_gt_total += 1
        for o in objs:
            oid = str(o["object_id"])
            pred_counts[oid] = pred_counts.get(oid, 0) + 1

        # Determine matching radius (tighter 0.75 m for side-by-side separation!)
        is_sbs = scenario.name.startswith("2_side_by_side")
        r_match = sbs_match_dist_m if is_sbs else match_dist_m

        matched_g: dict[int, int] = {}
        matched_p: dict[int, int] = {}
        if n_g > 0 and n_p > 0:
            cost = np.full((n_g, n_p), 1e9, dtype=np.float64)
            for gi, g in enumerate(gts_vis):
                gx, gy = float(g.center_m[0]), float(g.center_m[1])
                for pi, o in enumerate(objs):
                    ox, oy = float(o["center_m"][0]), float(o["center_m"][1])
                    d = math.hypot(gx - ox, gy - oy)
                    if d <= r_match:
                        cost[gi, pi] = d
            ri, ci = linear_sum_assignment(cost)
            for gi, pi in zip(ri.tolist(), ci.tolist()):
                if cost[gi, pi] < 1e8:
                    matched_g[gi] = pi
                    matched_p[pi] = gi

        mot_tp += len(matched_g)
        mot_fn += (n_g - len(matched_g))
        mot_fp += (n_p - len(matched_p))

        for gi, pi in matched_g.items():
            g = gts_vis[gi]
            o = objs[pi]
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])

            pair_counts[(g.gt_id, oid)] = pair_counts.get((g.gt_id, oid), 0) + 1
            prev_oid = last_gt_to_pred.get(g.gt_id)
            if prev_oid is not None and prev_oid != oid:
                mot_idsw += 1
            last_gt_to_pred[g.gt_id] = oid

            if g.gt_class in HUMAN_GT_CLASSES:
                is_pred_human = lbl in HUMAN_GT_CLASSES
                if is_pred_human:
                    human_tp += 1
                    human_cls_correct += 1
                    if g.tag == "far_sparse":
                        far_human_recalled += 1
                else:
                    human_fn += 1
                    if lbl == UNKNOWN_MOVING_LABEL:
                        human_unk_mis += 1
            else:
                non_human_matched += 1
                if lbl == UNKNOWN_MOVING_LABEL:
                    non_human_unknown_correct += 1
                elif lbl in HUMAN_GT_CLASSES:
                    non_human_human_fp += 1
                    human_fp += 1

        # Unmatched human GTs -> FN
        for gi, g in enumerate(gts_vis):
            if gi not in matched_g and g.gt_class in HUMAN_GT_CLASSES:
                human_fn += 1

        # Unmatched predicted humans -> FP
        for pi, o in enumerate(objs):
            if pi not in matched_p and str(o["semantic_label"]) in HUMAN_GT_CLASSES:
                human_fp += 1

        # Scenario-specific metrics
        if is_sbs and n_g == 2:
            sbs_ticks += 1
            if len(matched_g) == 2:
                # Both matched to 2 distinct human tracks
                o0 = objs[matched_g[0]]
                o1 = objs[matched_g[1]]
                if o0["object_id"] != o1["object_id"] and (
                    str(o0["semantic_label"]) in HUMAN_GT_CLASSES
                    and str(o1["semantic_label"]) in HUMAN_GT_CLASSES
                ):
                    sbs_separated_ticks += 1

        if scenario.name.startswith("6_pause") and n_g == 1 and not gts_vis[0].is_moving:
            pause_ticks += 1
            if 0 in matched_g and str(objs[matched_g[0]]["semantic_label"]) in HUMAN_GT_CLASSES:
                pause_retained_ticks += 1

        if scenario.name.startswith("7_dual_wire_holders") and n_g == 2:
            dual_holder_ticks += 1
            n_h_matched = sum(
                1 for gi, pi in matched_g.items()
                if str(objs[pi]["semantic_label"]) == "wire_holder"
            )
            if n_h_matched == 2:
                dual_holder_both_ticks += 1

    # Compute IDF1 via optimal global GT <-> Pred track matching
    gt_ids = sorted(gt_counts.keys())
    pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pred_ids):
                score_mat[i, j] = -float(pair_counts.get((gid, pid), 0))
        ri, ci = linear_sum_assignment(score_mat)
        for i, j in zip(ri.tolist(), ci.tolist()):
            idtp += int(pair_counts.get((gt_ids[i], pred_ids[j]), 0))
    tot_gt_occ = sum(gt_counts.values())
    tot_pred_occ = sum(pred_counts.values())
    idf1 = (2.0 * idtp / max(1, tot_gt_occ + tot_pred_occ)) if (tot_gt_occ + tot_pred_occ) > 0 else 1.0
    mota = (1.0 - float(mot_fn + mot_fp + mot_idsw) / max(1, mot_gt_total)) if mot_gt_total > 0 else 1.0

    h_prec = float(human_tp / max(1, human_tp + human_fp)) if (human_tp + human_fp) > 0 else (1.0 if human_gt_total == 0 else 0.0)
    h_rec = float(human_tp / max(1, human_gt_total)) if human_gt_total > 0 else 1.0
    h_f1 = (2.0 * h_prec * h_rec / (h_prec + h_rec)) if (h_prec + h_rec) > 0 else 0.0
    nh_unk_acc = float(non_human_unknown_correct / max(1, non_human_matched)) if non_human_matched > 0 else (1.0 if non_human_gt_total == 0 else 0.0)

    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "evidence_label": SYNTHETIC_EVIDENCE_LABEL,
        "eval_ticks": int(len(eval_rows)),
        "human_gt_total": int(human_gt_total),
        "human_tp": int(human_tp),
        "human_fp": int(human_fp),
        "human_fn": int(human_fn),
        "human_unk_mis": int(human_unk_mis),
        "human_precision": round(h_prec, 4),
        "human_recall": round(h_rec, 4),
        "human_f1": round(h_f1, 4),
        "non_human_gt_total": int(non_human_gt_total),
        "non_human_matched": int(non_human_matched),
        "non_human_unknown_correct": int(non_human_unknown_correct),
        "non_human_human_fp": int(non_human_human_fp),
        "non_human_unknown_acc": round(nh_unk_acc, 4),
        "static_fence_fp_frames": int(static_fence_fp_frames),
        "wire_crosstalk_count": int(wire_crosstalk_count),
        "mot_gt_total": int(mot_gt_total),
        "mot_tp": int(mot_tp),
        "mot_fp": int(mot_fp),
        "mot_fn": int(mot_fn),
        "idsw": int(mot_idsw),
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "idtp": int(idtp),
        "tot_gt_occ": int(tot_gt_occ),
        "tot_pred_occ": int(tot_pred_occ),
        "label_transitions": int(label_transitions),
        "label_flips": int(label_flips),
        "label_flip_rate": round(float(label_flips / max(1, label_transitions)), 4),
        "sbs_ticks": int(sbs_ticks),
        "sbs_separated_ticks": int(sbs_separated_ticks),
        "sbs_separation_rate": round(float(sbs_separated_ticks / max(1, sbs_ticks)), 4) if sbs_ticks > 0 else None,
        "far_gt_total": int(far_gt_total),
        "far_human_recalled": int(far_human_recalled),
        "far_sparse_recall": round(float(far_human_recalled / max(1, far_gt_total)), 4) if far_gt_total > 0 else None,
        "pause_ticks": int(pause_ticks),
        "pause_retained_ticks": int(pause_retained_ticks),
        "pause_retention_rate": round(float(pause_retained_ticks / max(1, pause_ticks)), 4) if pause_ticks > 0 else None,
        "dual_holder_ticks": int(dual_holder_ticks),
        "dual_holder_both_ticks": int(dual_holder_both_ticks),
        "dual_holder_both_rate": round(float(dual_holder_both_ticks / max(1, dual_holder_ticks)), 4) if dual_holder_ticks > 0 else None,
    }


def run_synthetic_human_benchmark(
    engine_factory: Callable[[int], object],
    *,
    seed: int = 20261128,
) -> dict:
    """Execute all 8 SYNTHETIC scenarios through `engine_factory(bootstrap_frames)` and return aggregated MOT report."""
    scenarios = build_human_3d_benchmark_scenarios(seed=seed)
    per_scenario: list[dict] = []

    tot_h_tp = tot_h_fp = tot_h_fn = tot_h_gt = 0
    tot_nh_matched = tot_nh_unk = tot_nh_hfp = tot_nh_gt = 0
    tot_mot_gt = tot_mot_tp = tot_mot_fp = tot_mot_fn = tot_idsw = 0
    tot_idtp = tot_gt_occ = tot_pred_occ = 0
    tot_fence_fp = tot_wire_xtalk = 0
    tot_flips = tot_trans = 0
    sbs_rate = far_rec = pause_ret = dual_h_rate = 0.0
    crossing_idsw = pause_idsw = 0

    for sc in scenarios:
        eng = engine_factory(sc.bootstrap_frames)
        rows = []
        for fi, (pts, ts, off) in enumerate(zip(sc.frames, sc.times_s, sc.point_time_offsets)):
            r = eng.ingest_frame(fi, ts, pts, point_time_offsets_s=off)
            if r is not None:
                rows.append(r)
        res = score_synthetic_scenario(sc, rows)
        per_scenario.append(res)

        tot_h_tp += res["human_tp"]
        tot_h_fp += res["human_fp"]
        tot_h_fn += res["human_fn"]
        tot_h_gt += res["human_gt_total"]
        tot_nh_gt += res["non_human_gt_total"]
        tot_nh_matched += res["non_human_matched"]
        tot_nh_unk += res["non_human_unknown_correct"]
        tot_nh_hfp += res["non_human_human_fp"]
        tot_mot_gt += res["mot_gt_total"]
        tot_mot_tp += res["mot_tp"]
        tot_mot_fp += res["mot_fp"]
        tot_mot_fn += res["mot_fn"]
        tot_idsw += res["idsw"]
        tot_idtp += res["idtp"]
        tot_gt_occ += res["tot_gt_occ"]
        tot_pred_occ += res["tot_pred_occ"]
        tot_fence_fp += res["static_fence_fp_frames"]
        tot_wire_xtalk += res["wire_crosstalk_count"]
        tot_flips += res["label_flips"]
        tot_trans += res["label_transitions"]

        if res["sbs_separation_rate"] is not None:
            sbs_rate = res["sbs_separation_rate"]
        if res["far_sparse_recall"] is not None:
            far_rec = res["far_sparse_recall"]
        if res["pause_retention_rate"] is not None:
            pause_ret = res["pause_retention_rate"]
        if res["dual_holder_both_rate"] is not None:
            dual_h_rate = res["dual_holder_both_rate"]
        if sc.name.startswith("3_crossing"):
            crossing_idsw = res["idsw"]
        if sc.name.startswith("6_pause"):
            pause_idsw = res["idsw"]

    h_prec = float(tot_h_tp / max(1, tot_h_tp + tot_h_fp))
    h_rec = float(tot_h_tp / max(1, tot_h_gt))
    h_f1 = (2.0 * h_prec * h_rec / (h_prec + h_rec)) if (h_prec + h_rec) > 0 else 0.0
    nh_unk_acc = float(tot_nh_unk / max(1, tot_nh_matched)) if tot_nh_matched > 0 else 0.0
    mota = 1.0 - float(tot_mot_fn + tot_mot_fp + tot_idsw) / max(1, tot_mot_gt)
    idf1 = 2.0 * tot_idtp / max(1, tot_gt_occ + tot_pred_occ)
    flip_rate = float(tot_flips / max(1, tot_trans))

    summary = {
        "evidence_label": SYNTHETIC_EVIDENCE_LABEL,
        "human_precision": round(h_prec, 4),
        "human_recall": round(h_rec, 4),
        "human_f1": round(h_f1, 4),
        "non_human_unknown_acc": round(nh_unk_acc, 4),
        "non_human_matched_rate": round(float(tot_nh_matched / max(1, tot_nh_gt)), 4),
        "non_human_human_fp": int(tot_nh_hfp),
        "side_by_side_separation_rate": round(sbs_rate, 4),
        "far_sparse_human_recall": round(far_rec, 4),
        "pause_retention_rate": round(pause_ret, 4),
        "dual_holder_both_rate": round(dual_h_rate, 4),
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "idsw_total": int(tot_idsw),
        "crossing_idsw": int(crossing_idsw),
        "pause_idsw": int(pause_idsw),
        "static_fence_fp_frames": int(tot_fence_fp),
        "wire_crosstalk_count": int(tot_wire_xtalk),
        "label_flip_rate": round(flip_rate, 4),
    }
    gates = {
        "human_f1_pass": bool(h_f1 >= 0.90),
        "side_by_side_sep_pass": bool(sbs_rate >= 0.85),
        "far_sparse_recall_pass": bool(far_rec >= 0.85),
        "non_human_unknown_acc_pass": bool(nh_unk_acc >= 0.95 and tot_nh_hfp == 0),
        "static_fence_fp_zero": bool(tot_fence_fp == 0),
        "wire_crosstalk_zero": bool(tot_wire_xtalk == 0),
    }
    gates["all_passed"] = all(gates.values())
    return {
        "schema_version": "na70-human-3d-synthetic-bench-v1",
        "evidence_label": SYNTHETIC_EVIDENCE_LABEL,
        "summary": summary,
        "gates": gates,
        "per_scenario": per_scenario,
    }


__all__ = [
    "HUMAN_GT_CLASSES",
    "NON_HUMAN_GT_CLASS",
    "SYNTHETIC_EVIDENCE_LABEL",
    "SyntheticGTObject",
    "SyntheticHumanScenario",
    "build_human_3d_benchmark_scenarios",
    "run_synthetic_human_benchmark",
    "score_synthetic_scenario",
]
