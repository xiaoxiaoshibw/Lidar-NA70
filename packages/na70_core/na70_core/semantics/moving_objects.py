"""Full-FOV 2.5D/3D moving-object & human perception, causal multi-object tracking, and honest semantic classification.

Upgrades NA70 full-FOV scene moving-object perception to 2.5D + 3D while preserving
100% bit-exact zero degradation on thin-wire tracking:
  1. ``extract_scene_foreground_clusters``: range-adaptive 3D voxel connectivity +
     bounded 2.5D height-density peak splitting (separates side-by-side pedestrians at
     0.85-1.05 m while protecting single fast runners and solid non-human objects),
     dual-end wire-holder vertical body protection, and causal intra-window deskew.
  2. ``TrackMicroCloud3D`` & ``compute_3d_human_morphology``: strictly causal bounded
     per-track 3D velocity-compensated micro-cloud accumulation (``frame <= current``,
     capped at ``<= max_points``), oriented 3D bounding box ``bbox_3d_leveled``,
     robust quantile dimensions, 4-bin vertical profile, and ground contact ratio.
  3. ``CausalMovingObjectTracker``: strictly causal 6D CV tracker with fixed coast
     prediction timing, 3D size + heading-consistent Hungarian assignment, occlusion
     reconnection, unified ``size_tier`` / human envelope (zero ``pedestrian_runner + LARGE``
     contradictions), hysteresis anti-flicker, and ``STOPPED_HUMAN`` pause retention.

Runtime dependencies: pure NumPy + SciPy only (zero PyTorch / Open3D / ROS2).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import (
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    MOVING_OBJECT_STATIC_CLASSES,
    SIZE_TIER_ELONGATED,
    SIZE_TIER_LARGE,
    SIZE_TIER_MEDIUM_UPRIGHT,
    SIZE_TIER_SMALL,
    UNKNOWN_MOVING_LABEL,
)
from .features import extract_batch_cluster_features_30d, extract_batch_cluster_features_38d
from .gbdt_classifier import PureNumpyGBDT
from .human_3d import (
    HumanMorphology3D,
    TrackMicroCloud3D,
    adaptive_cluster_voxels,
    check_human_envelope_3d,
    classify_size_tier_3d,
    compute_3d_human_morphology,
    deskew_cluster_points_lvl,
    split_cluster_25d_peaks,
)
from .temporal_smoother import CausalSemanticSmoother


MOVING_OBJECT_STATE_TENTATIVE = "TENTATIVE"
MOVING_OBJECT_STATE_CONFIRMED = "CONFIRMED"
MOVING_OBJECT_STATE_COASTING = "COASTING"

MOTION_STATE_MOVING = "MOVING"
MOTION_STATE_QUASI_STATIC = "QUASI_STATIC"
MOTION_STATE_STOPPED_HUMAN = "STOPPED_HUMAN"

_STATIC_CLASS_SET = frozenset(MOVING_OBJECT_STATIC_CLASSES)


@dataclass(frozen=True)
class SceneMovingObjectConfig:
    """YAML-backed parameters controlling full-FOV 2.5D/3D moving-object clustering & tracking."""

    enabled: bool = True
    window_frames: int = 5
    min_range_m: float = 7.4
    max_range_m: float = 150.0
    min_ground_height_m: float = 0.15
    cluster_voxel_m: float = 0.38
    cluster_radius_m: float = 1.15
    near_cluster_radius_m: float = 0.64
    near_cluster_range_m: float = 28.0
    split_enabled: bool = True
    split_cell_m: float = 0.22
    split_min_span_m: float = 1.35
    split_min_peak_sep_m: float = 0.65
    split_max_cells: int = 2500
    accum_enabled: bool = True
    accum_window_frames: int = 15
    accum_max_points: int = 256
    deskew_enabled: bool = True
    min_cluster_points: int = 8
    max_clusters_per_frame: int = 32
    wire_exclude_radius_m: float = 1.00
    holder_link_radius_m: float = 1.80
    holder_min_points: int = 5
    holder_endpoint_protect_m: float = 0.65
    confirm_hits: int = 2
    near_track_confirm_hits: int = 3
    max_tracks: int = 36
    max_assoc_dist_m: float = 3.20
    coast_reassoc_bonus_m: float = 1.25
    max_age_s: float = 1.50
    reassoc_max_age_s: float = 2.30
    max_speed_mps: float = 12.0
    moving_speed_mps: float = 0.45
    moving_min_disp_m: float = 1.10
    static_suppress_prob: float = 0.72
    max_moving_bg_adj: float = 0.55
    ped_max_xy_span_m: float = 2.40
    ped_max_height_m: float = 2.65
    ped_min_height_m: float = 0.48
    ped_clipped_min_height_m: float = 0.26
    ped_max_volume_m3: float = 4.20
    human_confirm_prob: float = 0.50
    human_hold_prob: float = 0.28
    pause_hold_s: float = 4.50
    # Far-range opposite-track parameters (65-150 m)
    far_range_m: float = 65.0
    far_window_frames: int = 10
    far_min_cluster_points: int = 5
    far_cluster_radius_m: float = 1.35
    far_bg_range_m: float = 85.0
    far_reassoc_max_age_s: float = 3.00
    # Shared semantics thresholds from parent config
    feature_scales_m: tuple[float, float, float] = (0.5, 1.5, 3.0)
    unknown_conf_threshold: float = 0.45
    unknown_max_entropy: float = 0.78
    temporal_lambda: float = 0.72
    temporal_max_age_frames: int = 30
    runner_min_prob: float = 0.55

    @classmethod
    def from_semantics_config(cls, sem_cfg) -> "SceneMovingObjectConfig":
        return cls(
            enabled=bool(sem_cfg.scene_objects_enabled),
            window_frames=int(sem_cfg.scene_objects_window_frames),
            min_range_m=float(sem_cfg.scene_objects_min_range_m),
            max_range_m=float(sem_cfg.scene_objects_max_range_m),
            min_ground_height_m=float(sem_cfg.scene_objects_min_ground_height_m),
            cluster_voxel_m=float(sem_cfg.scene_objects_cluster_voxel_m),
            cluster_radius_m=float(sem_cfg.scene_objects_cluster_radius_m),
            near_cluster_radius_m=float(getattr(sem_cfg, "scene_objects_near_cluster_radius_m", 0.64)),
            near_cluster_range_m=float(getattr(sem_cfg, "scene_objects_near_cluster_range_m", 28.0)),
            split_enabled=bool(getattr(sem_cfg, "scene_objects_split_enabled", True)),
            split_cell_m=float(getattr(sem_cfg, "scene_objects_split_cell_m", 0.22)),
            split_min_span_m=float(getattr(sem_cfg, "scene_objects_split_min_span_m", 1.35)),
            split_min_peak_sep_m=float(getattr(sem_cfg, "scene_objects_split_min_peak_sep_m", 0.65)),
            split_max_cells=int(getattr(sem_cfg, "scene_objects_split_max_cells", 2500)),
            accum_enabled=bool(getattr(sem_cfg, "scene_objects_accum_enabled", True)),
            accum_window_frames=int(getattr(sem_cfg, "scene_objects_accum_window_frames", 15)),
            accum_max_points=int(getattr(sem_cfg, "scene_objects_accum_max_points", 256)),
            deskew_enabled=bool(getattr(sem_cfg, "scene_objects_deskew_enabled", True)),
            min_cluster_points=int(sem_cfg.scene_objects_min_cluster_points),
            max_clusters_per_frame=int(sem_cfg.scene_objects_max_clusters_per_frame),
            wire_exclude_radius_m=float(sem_cfg.scene_objects_wire_exclude_radius_m),
            holder_link_radius_m=float(sem_cfg.scene_objects_holder_link_radius_m),
            holder_min_points=int(getattr(sem_cfg, "scene_objects_holder_min_points", 5)),
            holder_endpoint_protect_m=float(getattr(sem_cfg, "scene_objects_holder_endpoint_protect_m", 0.65)),
            confirm_hits=int(sem_cfg.scene_objects_confirm_hits),
            near_track_confirm_hits=int(getattr(sem_cfg, "scene_objects_near_track_confirm_hits", 3)),
            max_tracks=int(sem_cfg.scene_objects_max_tracks),
            max_assoc_dist_m=float(sem_cfg.scene_objects_max_assoc_dist_m),
            coast_reassoc_bonus_m=float(getattr(sem_cfg, "scene_objects_coast_reassoc_bonus_m", 1.25)),
            max_age_s=float(sem_cfg.scene_objects_max_age_s),
            reassoc_max_age_s=float(getattr(sem_cfg, "scene_objects_reassoc_max_age_s", 2.30)),
            max_speed_mps=float(sem_cfg.scene_objects_max_speed_mps),
            moving_speed_mps=float(sem_cfg.scene_objects_moving_speed_mps),
            moving_min_disp_m=float(sem_cfg.scene_objects_moving_min_disp_m),
            static_suppress_prob=float(sem_cfg.scene_objects_static_suppress_prob),
            max_moving_bg_adj=float(sem_cfg.scene_objects_max_moving_bg_adj),
            ped_max_xy_span_m=float(sem_cfg.scene_objects_ped_max_xy_span_m),
            ped_max_height_m=float(sem_cfg.scene_objects_ped_max_height_m),
            ped_min_height_m=float(getattr(sem_cfg, "scene_objects_ped_min_height_m", 0.48)),
            ped_clipped_min_height_m=float(getattr(sem_cfg, "scene_objects_ped_clipped_min_height_m", 0.26)),
            ped_max_volume_m3=float(getattr(sem_cfg, "scene_objects_ped_max_volume_m3", 4.20)),
            human_confirm_prob=float(getattr(sem_cfg, "scene_objects_human_confirm_prob", 0.50)),
            human_hold_prob=float(getattr(sem_cfg, "scene_objects_human_hold_prob", 0.28)),
            pause_hold_s=float(getattr(sem_cfg, "scene_objects_pause_hold_s", 4.50)),
            far_range_m=float(getattr(sem_cfg, "scene_objects_far_range_m", 65.0)),
            far_window_frames=int(getattr(sem_cfg, "scene_objects_far_window_frames", 10)),
            far_min_cluster_points=int(getattr(sem_cfg, "scene_objects_far_min_cluster_points", 5)),
            far_cluster_radius_m=float(getattr(sem_cfg, "scene_objects_far_cluster_radius_m", 1.35)),
            far_bg_range_m=float(getattr(sem_cfg, "scene_objects_far_bg_range_m", 85.0)),
            far_reassoc_max_age_s=float(getattr(sem_cfg, "scene_objects_far_reassoc_max_age_s", 3.00)),
            feature_scales_m=tuple(float(v) for v in sem_cfg.feature_scales_m),
            unknown_conf_threshold=float(sem_cfg.unknown_conf_threshold),
            unknown_max_entropy=float(sem_cfg.unknown_max_entropy),
            temporal_lambda=float(sem_cfg.temporal_lambda),
            temporal_max_age_frames=int(sem_cfg.temporal_max_age_frames),
            runner_min_prob=float(sem_cfg.runner_min_prob),
        )


@dataclass(frozen=True)
class ActiveWireContext:
    """Read-only description of an active thin-wire track for body exclusion & holder linking."""

    track_id: str
    p0_m: np.ndarray
    p1_m: np.ndarray
    velocity_mps: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    ref_time_s: float | None = None
    holder_centers_m: tuple[np.ndarray, ...] = ()


@dataclass
class SceneForegroundCluster:
    """One 2.5D/3D foreground cluster extracted from the short scene window."""

    xyz: np.ndarray
    xyz_leveled: np.ndarray
    z_rel: np.ndarray
    intensity_norm: np.ndarray | None
    frame_ids: np.ndarray
    point_times_s: np.ndarray
    center_m: np.ndarray
    center_leveled_m: np.ndarray
    bbox_min_m: np.ndarray
    bbox_max_m: np.ndarray
    bbox_leveled_min_m: np.ndarray
    bbox_leveled_max_m: np.ndarray
    size_m: np.ndarray
    z_rel_min_m: float
    z_rel_max_m: float
    bg_adjacent_ratio: float
    point_count: int
    unique_frames: int
    mean_time_s: float
    nearest_wire_endpoint_dist_m: float
    nearest_wire_track_id: str | None
    size_tier: str
    was_split_25d: bool = False
    was_deskewed: bool = False

    def to_feature_item(
        self,
        window_frames: int,
        *,
        holder_link_radius_m: float = 1.80,
        max_cluster_points: int = 160,
        strip_holder_shortcut: bool = False,
    ) -> dict:
        is_near_wire_end = (
            (not strip_holder_shortcut)
            and self.nearest_wire_track_id is not None
            and math.isfinite(self.nearest_wire_endpoint_dist_m)
            and self.nearest_wire_endpoint_dist_m <= float(holder_link_radius_m)
        )
        n = len(self.xyz)
        if n > max_cluster_points:
            step = max(1, n // max_cluster_points)
            c_xyz = self.xyz[::step]
            c_inorm = self.intensity_norm[::step] if self.intensity_norm is not None else None
            c_times = self.point_times_s[::step]
            c_fids = self.frame_ids[::step]
        else:
            c_xyz = self.xyz
            c_inorm = self.intensity_norm
            c_times = self.point_times_s
            c_fids = self.frame_ids
        return {
            "xyz": c_xyz,
            "intensity_norm": c_inorm,
            "point_times_s": c_times,
            "frame_ids": c_fids,
            "window_frames": int(window_frames),
            "bg_adjacent_ratio": float(self.bg_adjacent_ratio),
            "nearby_upright_count": 1 if is_near_wire_end else 0,
        }


def _vec3_norm(v: np.ndarray) -> float:
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _get_level_rotation(ground_model) -> np.ndarray | None:
    if (
        ground_model is not None
        and getattr(ground_model, "is_usable", False)
        and getattr(ground_model, "level_rotation", None) is not None
    ):
        return np.asarray(ground_model.level_rotation, dtype=np.float64)
    return None


def _resolve_cfg(cfg: SceneMovingObjectConfig | object | None) -> SceneMovingObjectConfig:
    if cfg is None:
        return SceneMovingObjectConfig()
    if isinstance(cfg, SceneMovingObjectConfig):
        return cfg
    return SceneMovingObjectConfig.from_semantics_config(cfg)


def _unit_up(up_vector: Sequence[float] | np.ndarray | None, ground_model=None) -> np.ndarray:
    if up_vector is not None:
        u = np.asarray(up_vector, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(u))
        if math.isfinite(n) and n > 1e-9:
            return u / n
    if ground_model is not None and hasattr(ground_model, "up_vector"):
        u = np.asarray(ground_model.up_vector, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(u))
        if math.isfinite(n) and n > 1e-9:
            return u / n
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _signed_heights(pts: np.ndarray, up: np.ndarray, ground_model=None) -> tuple[np.ndarray, bool]:
    if ground_model is not None and getattr(ground_model, "is_usable", False) and hasattr(ground_model, "signed_heights"):
        h = ground_model.signed_heights(pts)
        if h is not None:
            return np.asarray(h, dtype=np.float64), True
    return pts @ up, False


def classify_size_tier(
    size_m: Sequence[float] | np.ndarray,
    z_rel_max_m: float,
    *,
    ped_max_xy_span_m: float = 2.40,
    ped_max_height_m: float = 2.65,
    ped_max_volume_m3: float = 4.20,
) -> str:
    """Assign a pure-geometry coarse scale tier (unified with 3D human envelope)."""
    return classify_size_tier_3d(
        size_m,
        z_rel_max_m,
        ped_max_xy_span_m=ped_max_xy_span_m,
        ped_max_height_m=ped_max_height_m,
        ped_max_volume_m3=ped_max_volume_m3,
    )


def _wire_body_exclusion_mask(
    xyz: np.ndarray,
    pt_times: np.ndarray,
    up: np.ndarray,
    active_wires: Sequence[ActiveWireContext],
    exclude_radius_m: float,
    *,
    endpoint_protect_m: float = 0.65,
) -> np.ndarray:
    """Return boolean mask of points belonging to active thin-wire bodies (protecting BOTH holders)."""
    n = len(xyz)
    excl = np.zeros(n, dtype=bool)
    r_exc = float(exclude_radius_m)
    if n == 0 or not active_wires or r_exc <= 0.0:
        return excl

    r_exc2 = r_exc * r_exc
    prot_r = max(0.0, float(endpoint_protect_m))
    prot_r2 = prot_r * prot_r

    for w in active_wires:
        p0 = np.asarray(w.p0_m, dtype=np.float64).reshape(3)
        p1 = np.asarray(w.p1_m, dtype=np.float64).reshape(3)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        ab = p1 - p0
        length = float(np.linalg.norm(ab))
        vel = np.asarray(w.velocity_mps, dtype=np.float64).reshape(3)
        use_vel = (
            w.ref_time_s is not None
            and math.isfinite(float(w.ref_time_s))
            and np.isfinite(vel).all()
            and float(np.linalg.norm(vel)) > 1e-3
            and len(pt_times) == n
        )
        if use_vel:
            dt_pt = np.clip(pt_times - float(w.ref_time_s), -0.80, 0.20)
            p0_eff = p0[None, :] + np.outer(dt_pt, vel)
            rel = xyz - p0_eff
        else:
            dt_pt = None
            rel = xyz - p0[None, :]

        if length < 1e-4:
            hit = np.einsum("ij,ij->i", rel, rel) <= r_exc2
        else:
            u = ab / length
            s = rel @ u
            perp = rel - np.outer(s, u)
            d_perp2 = np.einsum("ij,ij->i", perp, perp)
            # Exclude interior wire body cylinder; trim tightly near both ends (0.18 m) while
            # vertical holder protection preserves torso/legs/head outside +-0.22 m of wire Z.
            end_trim = min(0.18, 0.10 * length) if length >= 1.5 else 0.0
            hit_body = (s >= end_trim) & (s <= (length - end_trim)) & (d_perp2 <= r_exc2)
            # Near wire ends [0, end_trim] / [L-end_trim, L]: tight thin-wire tube ONLY (0.28 m)
            near_cap = ((s >= 0.0) & (s < end_trim)) | ((s > (length - end_trim)) & (s <= length))
            hit = hit_body | (near_cap & (d_perp2 <= 0.28 * 0.28))

        # Protect vertical human bodies around BOTH explicit holder_centers AND wire endpoints p0/p1!
        protect_pts: list[np.ndarray] = [p0, p1]
        for hc in w.holder_centers_m:
            hc_arr = np.asarray(hc, dtype=np.float64).reshape(3)
            if np.isfinite(hc_arr).all():
                protect_pts.append(hc_arr)

        if prot_r > 0.0 and np.any(hit):
            hit_idx = np.flatnonzero(hit)
            sub_xyz = xyz[hit_idx]
            sub_z = sub_xyz @ up
            keep_holder = np.zeros(len(hit_idx), dtype=bool)
            for anchor_pt in protect_pts:
                anchor_z = float(anchor_pt @ up)
                if use_vel and dt_pt is not None:
                    diff_h = sub_xyz - (anchor_pt[None, :] + np.outer(dt_pt[hit_idx], vel))
                else:
                    diff_h = sub_xyz - anchor_pt[None, :]
                z_diff = diff_h @ up
                horiz_diff = diff_h - np.outer(z_diff, up)
                h_d2 = np.einsum("ij,ij->i", horiz_diff, horiz_diff)
                # Keep vertical torso/legs/head outside the 0.22 m thin-wire height slice
                keep_holder |= (h_d2 <= prot_r2) & (np.abs(sub_z - anchor_z) > 0.22)
            if np.any(keep_holder):
                hit[hit_idx[keep_holder]] = False

        excl |= hit
    return excl


def _unpack_active_wires(
    active_wire_segments: Sequence[ActiveWireContext],
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float | None, bool, tuple[np.ndarray, ...]]]:
    pre_wires = []
    for w in active_wire_segments:
        p0 = np.asarray(w.p0_m, dtype=np.float64).reshape(3)
        p1 = np.asarray(w.p1_m, dtype=np.float64).reshape(3)
        vel = np.asarray(w.velocity_mps, dtype=np.float64).reshape(3)
        use_v = (
            w.ref_time_s is not None
            and math.isfinite(float(w.ref_time_s))
            and np.isfinite(vel).all()
            and _vec3_norm(vel) > 1e-3
        )
        hcs = tuple(
            np.asarray(hc, dtype=np.float64).reshape(3)
            for hc in w.holder_centers_m
            if np.isfinite(hc).all()
        )
        pre_wires.append((w.track_id, p0, p1, vel, float(w.ref_time_s) if w.ref_time_s is not None else None, use_v, hcs))
    return pre_wires


def _nearest_wire_from_pre(
    center_m: np.ndarray,
    mean_t: float,
    pre_wires: Sequence[tuple],
) -> tuple[float, str | None]:
    wire_d = float("inf")
    wire_tid: str | None = None
    if not pre_wires:
        return wire_d, wire_tid
    cx, cy, cz = float(center_m[0]), float(center_m[1]), float(center_m[2])
    for w_tid, p0, p1, vel, ref_t, use_v, hcs in pre_wires:
        pts_chk = (p0, p1) + hcs
        for pt in pts_chk:
            dx, dy, dz = cx - float(pt[0]), cy - float(pt[1]), cz - float(pt[2])
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < wire_d:
                wire_d = d
                wire_tid = w_tid
        if use_v and ref_t is not None and math.isfinite(mean_t):
            dt_c = max(-0.80, min(0.20, mean_t - ref_t))
            sx, sy, sz_v = float(vel[0]) * dt_c, float(vel[1]) * dt_c, float(vel[2]) * dt_c
            for pt in pts_chk:
                dx = cx - (float(pt[0]) + sx)
                dy = cy - (float(pt[1]) + sy)
                dz = cz - (float(pt[2]) + sz_v)
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d < wire_d:
                    wire_d = d
                    wire_tid = w_tid
    return wire_d, wire_tid


def extract_scene_foreground_clusters(
    xyz: np.ndarray,
    *,
    intensity_norm: np.ndarray | None = None,
    frame_ids: np.ndarray | None = None,
    point_times_s: np.ndarray | None = None,
    cfg: SceneMovingObjectConfig | object | None = None,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    background=None,
    active_wire_segments: Sequence[ActiveWireContext] = (),
    active_non_supp_centers: Sequence[np.ndarray] | None = None,
    pre_suppressed_out: list[int] | None = None,
    max_input_points: int = 1600,
) -> list[SceneForegroundCluster]:
    """Extract full-FOV 2.5D/3D foreground clusters with range-adaptive connectivity & peak splitting."""
    scfg = _resolve_cfg(cfg)
    pts = np.asarray(xyz, dtype=np.float64)
    min_any_pts = min(
        scfg.min_cluster_points,
        scfg.far_min_cluster_points,
        scfg.holder_min_points if active_wire_segments else scfg.min_cluster_points,
    )
    if pts.ndim != 2 or pts.shape[0] < min_any_pts or pts.shape[1] < 3:
        return []
    pts3 = pts[:, :3]
    n_raw = len(pts3)

    inorm = (
        np.asarray(intensity_norm, dtype=np.float32).reshape(-1)
        if (intensity_norm is not None and len(intensity_norm) == n_raw)
        else None
    )
    fids = (
        np.asarray(frame_ids, dtype=np.int64).reshape(-1)
        if (frame_ids is not None and len(frame_ids) == n_raw)
        else np.zeros(n_raw, dtype=np.int64)
    )
    if point_times_s is not None and len(point_times_s) == n_raw:
        ptimes = np.asarray(point_times_s, dtype=np.float64).reshape(-1)
        if not np.isfinite(ptimes).all():
            fin_t = ptimes[np.isfinite(ptimes)]
            fill_t = float(np.median(fin_t)) if fin_t.size > 0 else 0.0
            ptimes = np.where(np.isfinite(ptimes), ptimes, fill_t)
    else:
        ptimes = np.zeros(n_raw, dtype=np.float64)

    # 1. Combined finite + range + ground height filter BEFORE far-preserving CPU budget guard
    cap = max(600, int(max_input_points))
    valid = np.isfinite(pts3).all(axis=1)
    if not np.any(valid):
        return []
    r2 = pts3[:, 0] * pts3[:, 0] + pts3[:, 1] * pts3[:, 1] + pts3[:, 2] * pts3[:, 2]
    valid &= (r2 >= scfg.min_range_m * scfg.min_range_m) & (r2 <= scfg.max_range_m * scfg.max_range_m)
    up = _unit_up(up_vector, ground_model=ground_model)
    z_rel_raw, ground_usable = _signed_heights(pts3, up, ground_model=ground_model)
    if ground_usable and scfg.min_ground_height_m > 0.0:
        valid &= (z_rel_raw >= scfg.min_ground_height_m)
    keep_idx = np.flatnonzero(valid)
    if keep_idx.size < min_any_pts:
        return []

    # Far-preserving deterministic CPU-budget cap: never let dense near-range crowds
    # stride-decimate sparse far-range (opposite-track) targets below min_cluster_points!
    if keep_idx.size > cap:
        far_r2 = float(scfg.far_range_m) * float(scfg.far_range_m)
        is_far_k = r2[keep_idx] >= far_r2
        far_k = keep_idx[is_far_k]
        near_k = keep_idx[~is_far_k]
        cap_far = min(far_k.size, max(350, cap // 2))
        if far_k.size > cap_far:
            far_k = far_k[::max(1, far_k.size // cap_far)]
        cap_near = max(250, cap - far_k.size)
        if near_k.size > cap_near:
            near_k = near_k[::max(1, near_k.size // cap_near)]
        keep_idx = np.concatenate((near_k, far_k)) if (near_k.size > 0 and far_k.size > 0) else (near_k if near_k.size > 0 else far_k)
    sub_xyz = pts3[keep_idx]
    sub_fids = fids[keep_idx]
    sub_times = ptimes[keep_idx]
    z_rel_all = z_rel_raw[keep_idx]
    sub_inorm = inorm[keep_idx] if inorm is not None else None

    # 3. Causal velocity-aware active thin-wire body exclusion (protecting BOTH holders)
    if active_wire_segments:
        excl = _wire_body_exclusion_mask(
            sub_xyz,
            sub_times,
            up,
            active_wire_segments,
            scfg.wire_exclude_radius_m,
            endpoint_protect_m=scfg.holder_endpoint_protect_m,
        )
        if np.any(excl):
            keep_nw = ~excl
            if int(np.count_nonzero(keep_nw)) < min_any_pts:
                return []
            sub_xyz = sub_xyz[keep_nw]
            sub_fids = sub_fids[keep_nw]
            sub_times = sub_times[keep_nw]
            z_rel_all = z_rel_all[keep_nw]
            if sub_inorm is not None:
                sub_inorm = sub_inorm[keep_nw]

    if len(sub_xyz) < min_any_pts:
        return []

    # 5. Anisotropic 3-tier range-adaptive 3D voxel connectivity
    R_lvl_pre = _get_level_rotation(ground_model)
    order, cuts, vox_counts, n_comp, comp_labels, sorted_keys, vox_centers = adaptive_cluster_voxels(
        sub_xyz,
        voxel_m=scfg.cluster_voxel_m,
        near_radius_m=scfg.near_cluster_radius_m,
        far_radius_m=scfg.cluster_radius_m,
        near_range_m=scfg.near_cluster_range_m,
        far_range_m=scfg.near_cluster_range_m + 8.0,
        extra_far_radius_m=scfg.far_cluster_radius_m,
        extra_far_range_m=scfg.far_range_m,
        level_rotation=R_lvl_pre,
        return_vox_centers=True,
    )
    if n_comp == 0:
        return []

    comp_counts = np.bincount(comp_labels, weights=vox_counts, minlength=n_comp)
    surv_cids = np.flatnonzero(comp_counts >= min_any_pts)
    if surv_cids.size == 0:
        return []

    vox_first_keys = sorted_keys[cuts[:-1]]
    comp_min_key = np.full(n_comp, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(comp_min_key, comp_labels, vox_first_keys)
    surv_meta = [
        (-int(round(comp_counts[cid])), int(comp_min_key[cid]), int(cid))
        for cid in surv_cids.tolist()
    ]
    surv_meta.sort()
    # Keep slightly more raw components before splitting/filtering so sparse endpoint holders survive
    raw_cap = scfg.max_clusters_per_frame + (6 if active_wire_segments else 0)
    kept_cids = [item[2] for item in surv_meta[:raw_cap]]
    kept_rank = np.full(n_comp, -1, dtype=np.int32)
    for rank_i, cid in enumerate(kept_cids):
        kept_rank[cid] = rank_i

    vox_slot = kept_rank[comp_labels]
    kept_vox_mask = vox_slot >= 0
    if not np.any(kept_vox_mask):
        return []

    # Query static-background adjacency on unique kept voxel centers (~6x fewer lookups than raw points;
    # voxel_m=0.38 m is well inside the 0.65 m 3x3 dilated background-adjacency footprint).
    if background is not None and getattr(background, "ready", False) and hasattr(background, "background_adjacent_mask"):
        vox_bg_all = np.zeros(len(vox_centers), dtype=bool)
        vox_bg_all[kept_vox_mask] = np.asarray(
            background.background_adjacent_mask(vox_centers[kept_vox_mask]),
            dtype=bool,
        )
        pt_bg_sorted = np.repeat(vox_bg_all, vox_counts)
    else:
        pt_bg_sorted = None

    pt_slot_sorted = np.repeat(vox_slot, vox_counts)
    in_kept = pt_slot_sorted >= 0
    if not np.any(in_kept):
        return []

    kept_ord_idx = order[in_kept]
    kept_slots = pt_slot_sorted[in_kept]
    slot_order = np.argsort(kept_slots, kind="quicksort")
    s_slots = kept_slots[slot_order]
    s_ord_idx = kept_ord_idx[slot_order]
    s_cuts = np.flatnonzero(np.concatenate(([True], s_slots[1:] != s_slots[:-1], [True])))

    kept_xyz = sub_xyz[s_ord_idx]
    kept_fids = sub_fids[s_ord_idx]
    kept_times = sub_times[s_ord_idx]
    kept_z_rel = z_rel_all[s_ord_idx]
    kept_inorm = sub_inorm[s_ord_idx] if sub_inorm is not None else None
    kept_bg_adj = pt_bg_sorted[in_kept][slot_order] if pt_bg_sorted is not None else np.zeros(len(kept_xyz), dtype=bool)
    R_lvl = R_lvl_pre
    kept_leveled = (kept_xyz @ R_lvl.T) if R_lvl is not None else kept_xyz

    pre_wires = _unpack_active_wires(active_wire_segments)
    clusters: list[SceneForegroundCluster] = []
    assoc_r2_pre = float(scfg.max_assoc_dist_m) ** 2
    act_ctrs = list(active_non_supp_centers) if active_non_supp_centers else []
    skipped_bg_count = pre_suppressed_out if (pre_suppressed_out is not None and len(pre_suppressed_out) >= 1) else [0]

    # Single vectorized reduceat pass for all raw components (~85-90% are unsplit -> zero per-cluster loops!)
    g_starts = s_cuts[:-1]
    g_cnts = np.diff(s_cuts).astype(np.float64)
    g_inv_cnts = 1.0 / np.maximum(g_cnts, 1.0)
    g_xyz_mean = np.add.reduceat(kept_xyz, g_starts, axis=0) * g_inv_cnts[:, None]
    g_lvl_mean = np.add.reduceat(kept_leveled, g_starts, axis=0) * g_inv_cnts[:, None]
    g_t_mean = np.add.reduceat(kept_times, g_starts) * g_inv_cnts
    g_bmin = np.minimum.reduceat(kept_xyz, g_starts, axis=0)
    g_bmax = np.maximum.reduceat(kept_xyz, g_starts, axis=0)
    g_blmin = np.minimum.reduceat(kept_leveled, g_starts, axis=0)
    g_blmax = np.maximum.reduceat(kept_leveled, g_starts, axis=0)
    g_zmin = np.minimum.reduceat(kept_z_rel, g_starts)
    g_zmax = np.maximum.reduceat(kept_z_rel, g_starts)
    g_bg_mean = np.add.reduceat(kept_bg_adj.astype(np.float64), g_starts) * g_inv_cnts
    upper_all = kept_z_rel >= 0.48
    g_upper_cnt = np.add.reduceat(upper_all.astype(np.int32), g_starts)
    g_upper_bg_sum = np.add.reduceat((upper_all & kept_bg_adj).astype(np.float64), g_starts)

    def _emit_cluster(
        c_xyz: np.ndarray,
        c_lvl: np.ndarray,
        c_zrel: np.ndarray,
        c_fids: np.ndarray,
        c_times: np.ndarray,
        c_inorm: np.ndarray | None,
        c_bg: np.ndarray,
        was_split: bool,
        pre: tuple | None = None,
    ) -> None:
        cnt_i = len(c_xyz)
        if cnt_i < min_any_pts:
            return
        if pre is not None:
            center_m, center_lvl_pre, mean_t, b_min, b_max, bl_min, bl_max, z_min, z_max, bg_ratio = pre
        else:
            inv_c = 1.0 / float(cnt_i)
            center_m = np.add.reduce(c_xyz, axis=0) * inv_c
            center_lvl_pre = np.add.reduce(c_lvl, axis=0) * inv_c
            mean_t = float(np.add.reduce(c_times)) * inv_c
            b_min = np.minimum.reduce(c_xyz, axis=0)
            b_max = np.maximum.reduce(c_xyz, axis=0)
            bl_min = np.minimum.reduce(c_lvl, axis=0)
            bl_max = np.maximum.reduce(c_lvl, axis=0)
            z_min = float(np.minimum.reduce(c_zrel))
            z_max = float(np.maximum.reduce(c_zrel))
            upper_m = c_zrel >= 0.48
            u_cnt = int(np.count_nonzero(upper_m))
            if u_cnt >= 3:
                bg_ratio = float(np.count_nonzero(c_bg[upper_m])) / float(u_cnt)
            else:
                bg_ratio = float(np.count_nonzero(c_bg)) * inv_c

        wire_d, wire_tid = _nearest_wire_from_pre(center_m, mean_t, pre_wires)
        near_wire_end = (wire_tid is not None) and (wire_d <= scfg.holder_link_radius_m)
        center_r = _vec3_norm(center_m)
        min_req = (
            scfg.holder_min_points
            if near_wire_end
            else (scfg.far_min_cluster_points if center_r >= scfg.far_range_m else scfg.min_cluster_points)
        )
        if cnt_i < min_req:
            return

        # Causal intra-window horizontal deskew ONLY on horizontally wide smeared clusters (>= 1.35 m;
        # compact <1.35 m clusters are already inside the human envelope and deskewed by TrackMicroCloud3D)
        was_deskewed = False
        if scfg.deskew_enabled and cnt_i >= 6 and max(float(bl_max[0] - bl_min[0]), float(bl_max[1] - bl_min[1])) >= 1.35:
            c_lvl_eff, was_deskewed = deskew_cluster_points_lvl(c_lvl, c_times, vel_lvl_xy=None)
            if was_deskewed:
                bl_min = np.minimum.reduce(c_lvl_eff, axis=0)
                bl_max = np.maximum.reduce(c_lvl_eff, axis=0)
                center_lvl = np.add.reduce(c_lvl_eff, axis=0) * (1.0 / float(cnt_i))
                center_m_eff = (R_lvl.T @ center_lvl) if R_lvl is not None else center_lvl.copy()
            else:
                center_lvl = center_lvl_pre
                center_m_eff = center_m
        else:
            center_lvl = center_lvl_pre
            center_m_eff = center_m

        size_m = np.maximum(0.0, bl_max - bl_min)
        size_m[2] = max(0.0, z_max - z_min)
        max_win_f = max(scfg.window_frames, scfg.far_window_frames) if center_r >= scfg.far_range_m else scfg.window_frames
        uniq_f = len(set(c_fids.tolist())) if cnt_i <= 64 else min(max_win_f, int(np.maximum.reduce(c_fids) - np.minimum.reduce(c_fids)) + 1)

        tier = classify_size_tier_3d(
            size_m,
            z_max,
            ped_max_xy_span_m=scfg.ped_max_xy_span_m,
            ped_max_height_m=scfg.ped_max_height_m,
            ped_max_volume_m3=scfg.ped_max_volume_m3,
        )
        clusters.append(
            SceneForegroundCluster(
                xyz=c_xyz,
                xyz_leveled=c_lvl,
                z_rel=c_zrel,
                intensity_norm=c_inorm,
                frame_ids=c_fids,
                point_times_s=c_times,
                center_m=center_m_eff,
                center_leveled_m=center_lvl,
                bbox_min_m=b_min,
                bbox_max_m=b_max,
                bbox_leveled_min_m=bl_min,
                bbox_leveled_max_m=bl_max,
                size_m=size_m,
                z_rel_min_m=z_min,
                z_rel_max_m=z_max,
                bg_adjacent_ratio=bg_ratio,
                point_count=cnt_i,
                unique_frames=uniq_f,
                mean_time_s=mean_t,
                nearest_wire_endpoint_dist_m=float(wire_d),
                nearest_wire_track_id=wire_tid,
                size_tier=tier,
                was_split_25d=was_split,
                was_deskewed=was_deskewed,
            )
        )

    for gi in range(len(s_cuts) - 1):
        a_i, b_i = int(s_cuts[gi]), int(s_cuts[gi + 1])
        cnt_i = b_i - a_i
        if cnt_i < min_any_pts:
            continue
        c_xyz = kept_xyz[a_i:b_i]
        c_lvl = kept_leveled[a_i:b_i]
        c_zrel = kept_z_rel[a_i:b_i]
        c_fids = kept_fids[a_i:b_i]
        c_times = kept_times[a_i:b_i]
        c_inorm = kept_inorm[a_i:b_i] if kept_inorm is not None else None
        c_bg = kept_bg_adj[a_i:b_i]

        # Skip expensive 2.5D peak splitting AND _emit_cluster on static background-adjacent wall/fence blobs
        u_cnt_g = int(g_upper_cnt[gi])
        bg_r_g = float(g_upper_bg_sum[gi] / float(u_cnt_g)) if u_cnt_g >= 3 else float(g_bg_mean[gi])
        is_bg_blob = bg_r_g > scfg.max_moving_bg_adj
        # Check pre_suppressed_static_count accuracy when extract skipped bg blobs
        if is_bg_blob:
            gc = g_xyz_mean[gi]
            wd_g, wtid_g = _nearest_wire_from_pre(gc, float(g_t_mean[gi]), pre_wires)
            near_w_g = (wtid_g is not None) and (wd_g <= scfg.holder_link_radius_m)
            if not near_w_g:
                near_act_g = False
                if act_ctrs:
                    gx, gy, gz = float(gc[0]), float(gc[1]), float(gc[2])
                    for tc in act_ctrs:
                        dx, dy, dz = gx - float(tc[0]), gy - float(tc[1]), gz - float(tc[2])
                        if (dx * dx + dy * dy + dz * dz) <= assoc_r2_pre:
                            near_act_g = True
                            break
                if not near_act_g:
                    skipped_bg_count[0] += 1
                    continue

        # 6. Bounded 2.5D height-density peak splitting on horizontally wide upright non-background near/mid clusters
        sub_groups = None
        gc_r2 = float(g_xyz_mean[gi, 0] ** 2 + g_xyz_mean[gi, 1] ** 2 + g_xyz_mean[gi, 2] ** 2)
        if (
            (not is_bg_blob)
            and scfg.split_enabled
            and gc_r2 < (scfg.far_range_m * scfg.far_range_m)
            and cnt_i >= max(24, 2 * scfg.min_cluster_points)
            and float(g_zmax[gi]) >= 1.05
        ):
            span_x = float(g_blmax[gi, 0] - g_blmin[gi, 0])
            span_y = float(g_blmax[gi, 1] - g_blmin[gi, 1])
            if max(span_x, span_y) >= scfg.split_min_span_m:
                sub_groups = split_cluster_25d_peaks(
                    c_lvl,
                    c_zrel,
                    c_times,
                    cell_m=scfg.split_cell_m,
                    min_span_m=scfg.split_min_span_m,
                    min_peak_sep_m=scfg.split_min_peak_sep_m,
                    min_sub_points=scfg.min_cluster_points,
                    max_cells=scfg.split_max_cells,
                )

        if sub_groups is not None and len(sub_groups) >= 2:
            for g_idx in sub_groups:
                _emit_cluster(
                    c_xyz[g_idx],
                    c_lvl[g_idx],
                    c_zrel[g_idx],
                    c_fids[g_idx],
                    c_times[g_idx],
                    c_inorm[g_idx] if c_inorm is not None else None,
                    c_bg[g_idx],
                    was_split=True,
                    pre=None,
                )
        else:
            _emit_cluster(
                c_xyz, c_lvl, c_zrel, c_fids, c_times, c_inorm, c_bg,
                was_split=False,
                pre=(
                    g_xyz_mean[gi], g_lvl_mean[gi], float(g_t_mean[gi]),
                    g_bmin[gi], g_bmax[gi], g_blmin[gi], g_blmax[gi],
                    float(g_zmin[gi]), float(g_zmax[gi]), bg_r_g,
                ),
            )

    # Enforce hard max_clusters_per_frame while always prioritizing wire-endpoint holders & largest clusters
    if len(clusters) > scfg.max_clusters_per_frame:
        clusters.sort(
            key=lambda cl: (
                0 if (cl.nearest_wire_track_id is not None and cl.nearest_wire_endpoint_dist_m <= scfg.holder_link_radius_m) else 1,
                -cl.point_count,
                _vec3_norm(cl.center_m),
            )
        )
        clusters = clusters[: scfg.max_clusters_per_frame]
    return clusters


@dataclass
class MovingObjectTrack:
    """Internal state of one causally tracked full-FOV 2.5D/3D scene object."""

    object_id: str
    center_m: np.ndarray
    velocity_mps: np.ndarray
    origin_center_m: np.ndarray
    last_hit_center_m: np.ndarray
    center_leveled_m: np.ndarray
    bbox_min_m: np.ndarray
    bbox_max_m: np.ndarray
    bbox_leveled_min_m: np.ndarray
    bbox_leveled_max_m: np.ndarray
    size_m: np.ndarray
    z_rel_min_m: float
    z_rel_max_m: float
    bg_adjacent_ratio: float
    point_count: int
    unique_frames: int
    size_tier: str
    first_frame: int
    last_frame: int
    state_frame: int
    first_time_s: float
    last_time_s: float
    state_time_s: float
    hits: int = 1
    consecutive_hits: int = 1
    misses: int = 0
    age_frames: int = 0
    track_state: str = MOVING_OBJECT_STATE_TENTATIVE
    motion_state: str = MOTION_STATE_QUASI_STATIC
    max_net_disp_m: float = 0.0
    ever_moved: bool = False
    last_moving_time_s: float = -1e9
    confirmed_human_ever: bool = False
    open_space_human_verified: bool = False
    min_moving_bg_adj: float = 1.0
    min_compact_xy_m: float = 99.0
    required_confirm_hits: int = 2
    last_cluster_z_max_m: float = 0.0
    peak_human_height_m: float = 0.0
    last_final_label: str = UNKNOWN_MOVING_LABEL
    linked_wire_track_id: str | None = None
    nearest_wire_endpoint_dist_m: float = float("inf")
    raw_semantic_label: str = UNKNOWN_MOVING_LABEL
    raw_semantic_confidence: float = 0.0
    smoothed_entropy_norm: float = 1.0
    smoothed_probs: dict[str, float] = field(default_factory=dict)
    final_label: str = UNKNOWN_MOVING_LABEL
    final_confidence: float = 0.0
    semantic_is_unknown: bool = True
    unknown_reason: str | None = None
    suppressed_static: bool = True
    suppressed_reason: str | None = None
    # 3D micro-cloud & morphology fields (H1/H4)
    micro_cloud: TrackMicroCloud3D = field(default_factory=lambda: TrackMicroCloud3D(window_frames=15, max_points=256))
    yaw_rad: float = 0.0
    body_height_robust_m: float = 0.0
    ground_contact_ratio: float = 0.0
    vertical_profile_4bin: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    accumulated_3d_points: int = 0
    bbox_3d_center_leveled_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    history_centers_m: deque = field(default_factory=lambda: deque(maxlen=30))
    history_leveled_xy: deque = field(default_factory=lambda: deque(maxlen=30))


class CausalMovingObjectTracker:
    """Strictly causal 6D CV 2.5D/3D multi-object tracker with micro-cloud accumulation & honest rejection."""

    def __init__(self, cfg: SceneMovingObjectConfig | object | None = None):
        self.cfg: SceneMovingObjectConfig = _resolve_cfg(cfg)
        self.tracks: list[MovingObjectTrack] = []
        self._next_id: int = 1
        self._last_frame: int | None = None
        self._last_time_s: float | None = None
        self._smoother = CausalSemanticSmoother(
            FG_CLASS_NAMES,
            decay_lambda=self.cfg.temporal_lambda,
            max_age_frames=self.cfg.temporal_max_age_frames,
            unknown_conf_threshold=self.cfg.unknown_conf_threshold,
            unknown_max_entropy=self.cfg.unknown_max_entropy,
        )

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._last_frame = None
        self._last_time_s = None
        self._smoother.reset()

    def apply_ego_pose_delta(
        self,
        R_curr_from_prev: np.ndarray,
        t_curr_from_prev: np.ndarray,
        *,
        ground_model=None,
    ) -> None:
        """Transform prior track states (including 3D micro-cloud & leveled fields) into current sensor frame."""
        R = np.asarray(R_curr_from_prev, dtype=np.float64).reshape(3, 3)
        t = np.asarray(t_curr_from_prev, dtype=np.float64).reshape(3)
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            return
        R_lvl = _get_level_rotation(ground_model)
        R_lvl_rel = (R_lvl @ R @ R_lvl.T) if R_lvl is not None else R
        delta_yaw = math.atan2(float(R_lvl_rel[1, 0]), float(R_lvl_rel[0, 0]))
        for trk in self.tracks:
            old_center_lvl = trk.center_leveled_m.copy()
            trk.center_m = R @ trk.center_m + t
            trk.origin_center_m = R @ trk.origin_center_m + t
            trk.last_hit_center_m = R @ trk.last_hit_center_m + t
            trk.velocity_mps = R @ trk.velocity_mps
            trk.center_leveled_m = (R_lvl @ trk.center_m) if R_lvl is not None else trk.center_m.copy()
            trk.yaw_rad = math.atan2(math.sin(trk.yaw_rad + delta_yaw), math.cos(trk.yaw_rad + delta_yaw))
            trk.micro_cloud.rotate_xy(delta_yaw)
            b3_off = trk.bbox_3d_center_leveled_m - old_center_lvl
            trk.bbox_3d_center_leveled_m = trk.center_leveled_m + (R_lvl_rel @ b3_off)

            x0, y0, z0 = float(trk.bbox_min_m[0]), float(trk.bbox_min_m[1]), float(trk.bbox_min_m[2])
            x1, y1, z1 = float(trk.bbox_max_m[0]), float(trk.bbox_max_m[1]), float(trk.bbox_max_m[2])
            corners = np.array([
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ], dtype=np.float64)
            c_rot = corners @ R.T + t[None, :]
            trk.bbox_min_m = c_rot.min(axis=0)
            trk.bbox_max_m = c_rot.max(axis=0)

            half_l = 0.5 * float(trk.size_m[0])
            half_w = 0.5 * float(trk.size_m[1])
            hz = 0.5 * max(0.05, float(trk.size_m[2]))
            c_y, s_y = abs(math.cos(trk.yaw_rad)), abs(math.sin(trk.yaw_rad))
            hx = half_l * c_y + half_w * s_y
            hy = half_l * s_y + half_w * c_y
            cx_l, cy_l, cz_l = float(trk.center_leveled_m[0]), float(trk.center_leveled_m[1]), float(trk.center_leveled_m[2])
            trk.bbox_leveled_min_m = np.array([cx_l - hx, cy_l - hy, cz_l - hz], dtype=np.float64)
            trk.bbox_leveled_max_m = np.array([cx_l + hx, cy_l + hy, cz_l + hz], dtype=np.float64)

            if trk.history_centers_m:
                new_hist = deque(maxlen=30)
                new_hist_lvl = deque(maxlen=30)
                for p in trk.history_centers_m:
                    p_new = R @ np.asarray(p, dtype=np.float64) + t
                    new_hist.append([round(float(v), 3) for v in p_new])
                    p_lvl = (R_lvl @ p_new) if R_lvl is not None else p_new
                    new_hist_lvl.append([round(float(p_lvl[0]), 3), round(float(p_lvl[1]), 3)])
                trk.history_centers_m = new_hist
                trk.history_leveled_xy = new_hist_lvl

    def _safe_time(self, frame_index: int, time_s: float) -> float:
        if isinstance(time_s, (int, float)) and not isinstance(time_s, bool) and math.isfinite(float(time_s)):
            return float(time_s)
        if self._last_time_s is not None and self._last_frame is not None:
            return self._last_time_s + max(0.0, float(frame_index - self._last_frame) * 0.1)
        return float(frame_index) * 0.1

    def _safe_dt(self, t_now: float, prev_t: float, frame_index: int, prev_frame: int) -> float:
        dt_t = t_now - prev_t
        if math.isfinite(dt_t) and dt_t >= 0.0:
            return dt_t
        df = int(frame_index) - int(prev_frame)
        return max(0.0, float(df) * 0.1) if df > 0 else 0.0

    def _update_track_morphology_3d(
        self,
        trk: MovingObjectTrack,
        cl: SceneForegroundCluster,
        frame_index: int,
        R_lvl: np.ndarray | None,
    ) -> None:
        """Update per-track causal 3D micro-cloud, oriented bbox, robust L/W/H, and unified size_tier."""
        v_lvl = (R_lvl @ trk.velocity_mps) if R_lvl is not None else trk.velocity_mps
        v_lvl_xy = v_lvl[:2] if trk.hits >= 2 else None

        if self.cfg.accum_enabled:
            # 1) When a track links to an active wire endpoint and its clean post-wire-exclusion cluster
            # is compact (<= 1.25 m) while prior pre-wire slices inflated it to LARGE/ELONGATED, reset
            # stale pre-wire slices so endpoint holders are never falsely rejected on wire acquisition.
            cl_xy = max(float(cl.size_m[0]), float(cl.size_m[1]))
            if (
                trk.linked_wire_track_id is not None
                and trk.nearest_wire_endpoint_dist_m <= self.cfg.holder_link_radius_m
                and cl_xy <= 1.25
                and trk.size_tier in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED)
            ):
                trk.micro_cloud.reset()

            # 2) Only for ALREADY-confirmed compact humans experiencing a 1-frame brush-past merge
            # (> 1.85 m), crop ingested micro-cloud around the tracked body core so one merged frame
            # does not poison the 3D micro-cloud for the next 3 ticks (never runs on vehicles/bars!).
            crop_c = None
            crop_r = 0.0
            if trk.confirmed_human_ever and trk.min_compact_xy_m <= 1.25 and cl_xy > 1.85:
                crop_c = trk.center_leveled_m[:2]
                crop_r = 1.05
            trk.micro_cloud.add_observation(
                cl.xyz_leveled,
                cl.z_rel,
                cl.frame_ids,
                cl.point_times_s,
                current_frame=frame_index,
                vel_lvl_xy=v_lvl_xy,
                intensity_norm=cl.intensity_norm,
                core_crop_center_xy=crop_c,
                core_crop_radius_m=crop_r,
            )
            xy_al, z_al = trk.micro_cloud.get_relative_xy_z()
            xy_is_rel = True
        else:
            xy_al = cl.xyz_leveled[:, :2]
            z_al = cl.z_rel
            xy_is_rel = False

        morph: HumanMorphology3D = compute_3d_human_morphology(
            xy_al,
            z_al,
            trk.center_leveled_m,
            vel_lvl_xy=v_lvl[:2],
            prior_yaw_rad=trk.yaw_rad,
            xy_is_relative=xy_is_rel,
            build_bbox_dict=False,
        )
        trk.yaw_rad = morph.yaw_rad
        trk.body_height_robust_m = morph.body_height_robust_m
        trk.ground_contact_ratio = morph.ground_contact_ratio
        trk.vertical_profile_4bin = morph.vertical_profile_4bin
        trk.accumulated_3d_points = morph.accumulated_3d_points
        bc = morph.bbox_center_leveled_m
        trk.bbox_3d_center_leveled_m[0] = bc[0]
        trk.bbox_3d_center_leveled_m[1] = bc[1]
        trk.bbox_3d_center_leveled_m[2] = bc[2]

        # Blend robust 3D accumulated geometry cleanly into track size & z bounds (in-place)
        trk.size_m[0] = morph.length_m
        trk.size_m[1] = morph.width_m
        trk.size_m[2] = morph.body_height_robust_m
        trk.z_rel_min_m = morph.z_rel_min_m
        trk.z_rel_max_m = morph.z_rel_max_m
        trk.size_tier = classify_size_tier_3d(
            trk.size_m,
            trk.z_rel_max_m,
            ped_max_xy_span_m=self.cfg.ped_max_xy_span_m,
            ped_max_height_m=self.cfg.ped_max_height_m,
            ped_max_volume_m3=self.cfg.ped_max_volume_m3,
        )

        # Update axis-aligned leveled bbox to reflect robust accumulated body extents (in-place)
        half_l = 0.5 * morph.length_m
        half_w = 0.5 * morph.width_m
        c_y, s_y = abs(math.cos(morph.yaw_rad)), abs(math.sin(morph.yaw_rad))
        hx = half_l * c_y + half_w * s_y
        hy = half_l * s_y + half_w * c_y
        cx_l, cy_l, cz_l = float(trk.center_leveled_m[0]), float(trk.center_leveled_m[1]), float(trk.center_leveled_m[2])
        hz = 0.5 * max(0.05, morph.body_height_robust_m)
        trk.bbox_leveled_min_m[0] = cx_l - hx
        trk.bbox_leveled_min_m[1] = cy_l - hy
        trk.bbox_leveled_min_m[2] = cz_l - hz
        trk.bbox_leveled_max_m[0] = cx_l + hx
        trk.bbox_leveled_max_m[1] = cy_l + hy
        trk.bbox_leveled_max_m[2] = cz_l + hz

        # Remember peak robust upright height & minimum compact footprint ONLY when non-oversized
        if trk.size_tier not in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED) and morph.z_rel_max_m <= self.cfg.ped_max_height_m:
            trk.peak_human_height_m = max(trk.peak_human_height_m * 0.985, morph.body_height_robust_m)
            if morph.compact_xy_span_m > 0.05:
                trk.min_compact_xy_m = min(trk.min_compact_xy_m, morph.compact_xy_span_m)

    def _update_motion_state(self, trk: MovingObjectTrack, t_now: float) -> None:
        # Use MEASURED last_hit_center_m (never dead-reckoning coast center!) so coasting
        # alone can NEVER fabricate net displacement and promote a quasi-static blob to MOVING.
        net_disp = _vec3_norm(trk.last_hit_center_m - trk.origin_center_m)
        if math.isfinite(net_disp):
            trk.max_net_disp_m = max(trk.max_net_disp_m, net_disp)
        speed = _vec3_norm(trk.velocity_mps)
        if (
            math.isfinite(speed)
            and speed >= self.cfg.moving_speed_mps
            and trk.max_net_disp_m >= self.cfg.moving_min_disp_m
        ):
            trk.motion_state = MOTION_STATE_MOVING
            trk.ever_moved = True
            if trk.misses == 0:
                trk.last_moving_time_s = t_now
            trk.min_moving_bg_adj = min(trk.min_moving_bg_adj, float(trk.bg_adjacent_ratio))
            if trk.confirmed_human_ever and trk.min_moving_bg_adj <= 0.25:
                trk.open_space_human_verified = True
            return

        # Controlled STOPPED_HUMAN retention: ONLY a previously confirmed open-space moving human
        # who pauses briefly (<= pause_hold_s) retains human track continuity even if OnlineStaticMap
        # momentarily promotes their stationary torso cells; empty-field static objects never reach
        # ever_moved & confirmed_human_ever so static FP stays 0.00%.
        pause_bg_ok = (
            trk.bg_adjacent_ratio <= self.cfg.max_moving_bg_adj
            or trk.open_space_human_verified
        )
        if (
            trk.ever_moved
            and trk.confirmed_human_ever
            and self.cfg.pause_hold_s > 0.0
            and 0.0 <= (t_now - trk.last_moving_time_s) <= self.cfg.pause_hold_s
            and pause_bg_ok
            and trk.size_tier not in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED)
            and max(trk.body_height_robust_m, trk.peak_human_height_m) >= self.cfg.ped_min_height_m
            and trk.z_rel_max_m >= 0.80
        ):
            trk.motion_state = MOTION_STATE_STOPPED_HUMAN
        else:
            trk.motion_state = MOTION_STATE_QUASI_STATIC

    def _adjudicate_semantics(self, trk: MovingObjectTrack) -> None:
        """Apply unified 3D human envelope, hysteresis anti-flicker, pause retention & honest UNKNOWN_MOVING."""
        cfg = self.cfg
        probs = trk.smoothed_probs
        if not probs:
            trk.final_label = UNKNOWN_MOVING_LABEL
            trk.final_confidence = 0.0
            trk.semantic_is_unknown = True
            trk.unknown_reason = "EMPTY_PROBS"
            trk.suppressed_static = True
            trk.suppressed_reason = "EMPTY_PROBS"
            return

        sm_top_class = max(FG_CLASS_NAMES, key=lambda c: float(probs.get(c, 0.0)))
        sm_top_prob = float(probs.get(sm_top_class, 0.0))
        p_wire = float(probs.get("thin_wire", 0.0))
        p_holder = float(probs.get("wire_holder", 0.0))
        p_runner = float(probs.get("pedestrian_runner", 0.0))
        p_human = min(1.0, p_runner + p_holder)
        p_static_sum = sum(float(probs.get(c, 0.0)) for c in MOVING_OBJECT_STATIC_CLASSES)
        sm_is_unk = (sm_top_prob < cfg.unknown_conf_threshold) or (trk.smoothed_entropy_norm > cfg.unknown_max_entropy)

        is_moving = trk.motion_state == MOTION_STATE_MOVING
        is_stopped_human = trk.motion_state == MOTION_STATE_STOPPED_HUMAN
        eff_height = max(trk.body_height_robust_m, trk.peak_human_height_m if trk.confirmed_human_ever else 0.0)
        allow_clipped_upper = (
            is_moving
            and trk.max_net_disp_m >= 1.80
            and trk.bg_adjacent_ratio <= 0.35
            and p_human >= 0.75
            and p_static_sum < 0.20
        )
        within_ped_envelope = check_human_envelope_3d(
            trk.size_m,
            trk.z_rel_min_m,
            trk.z_rel_max_m,
            effective_height_m=eff_height,
            size_tier=trk.size_tier,
            ped_max_xy_span_m=cfg.ped_max_xy_span_m,
            ped_max_height_m=cfg.ped_max_height_m,
            ped_max_volume_m3=cfg.ped_max_volume_m3,
            ped_min_height_m=cfg.ped_min_height_m,
            clipped_min_height_m=cfg.ped_clipped_min_height_m,
            allow_clipped_upper_body=allow_clipped_upper,
            confirmed_human_memory=trk.confirmed_human_ever,
        )
        # For an already-verified open-space moving human, don't let transient low-leg
        # ground-contact adjacency (z_max <= 0.65 m) or brief pause online-static learning
        # falsely trigger Rule 4 HIGH_BG_ADJACENCY.
        low_leg_partial_exempt = (
            trk.open_space_human_verified
            and is_moving
            and trk.last_cluster_z_max_m <= 0.68
        )
        pause_online_bg_exempt = trk.open_space_human_verified and is_stopped_human
        low_bg_adj = (
            trk.bg_adjacent_ratio <= cfg.max_moving_bg_adj
            or low_leg_partial_exempt
            or pause_online_bg_exempt
        )

        trk.unknown_reason = None
        trk.suppressed_static = False
        trk.suppressed_reason = None

        # Rule 1: Explicit wire holder linked to an active thin-wire endpoint
        holder_envelope_ok = within_ped_envelope or (
            trk.size_tier not in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED)
            and trk.z_rel_max_m >= 0.80
            and trk.z_rel_max_m <= cfg.ped_max_height_m
            and max(float(trk.size_m[0]), float(trk.size_m[1])) <= cfg.ped_max_xy_span_m
        )
        if (
            trk.linked_wire_track_id is not None
            and trk.nearest_wire_endpoint_dist_m <= cfg.holder_link_radius_m
            and holder_envelope_ok
            and p_static_sum < 0.88
            and p_wire < 0.65
        ):
            trk.final_label = "wire_holder"
            trk.final_confidence = round(min(1.0, max(p_holder, p_human)), 4)
            trk.semantic_is_unknown = False
            trk.confirmed_human_ever = True
            trk.last_final_label = "wire_holder"
            return

        if trk.nearest_wire_endpoint_dist_m > cfg.holder_link_radius_m:
            trk.linked_wire_track_id = None

        # Rule 2: Stray thin_wire fragment near active wire or non-moving -> suppress
        if sm_top_class == "thin_wire" and not sm_is_unk and p_wire >= 0.50:
            if (trk.nearest_wire_endpoint_dist_m <= 3.5) or (not is_moving):
                trk.final_label = "thin_wire"
                trk.final_confidence = round(p_wire, 4)
                trk.semantic_is_unknown = False
                trk.suppressed_static = True
                trk.suppressed_reason = "WIRE_DUPLICATE"
                return

        # Rule 3: Static structural / clutter residual suppression when NOT moving and NOT paused human
        if (
            (sm_top_class in _STATIC_CLASS_SET)
            and (sm_top_prob >= cfg.static_suppress_prob or p_static_sum >= cfg.static_suppress_prob)
            and (not is_moving)
            and (not is_stopped_human)
        ):
            trk.final_label = sm_top_class
            trk.final_confidence = round(sm_top_prob, 4)
            trk.semantic_is_unknown = False
            trk.suppressed_static = True
            trk.suppressed_reason = "STATIC_CLASS_SUPPRESSED"
            return

        # Rule 4: High background adjacency rejects flickering wall/fence/tree edges
        if not low_bg_adj:
            trk.final_label = sm_top_class if not sm_is_unk else UNKNOWN_MOVING_LABEL
            trk.final_confidence = round(sm_top_prob, 4)
            trk.semantic_is_unknown = bool(sm_is_unk)
            trk.suppressed_static = True
            trk.suppressed_reason = "HIGH_BG_ADJACENCY"
            return

        # Rule 4b: Far-range (>= far_bg_range_m) low/flat scan-gap crawl & static-post guard.
        # Real opposite-track runners/vehicles at 85-150 m reach z_rel_max >= 0.72 m and
        # body height >= 0.28 m; paper-thin ground/fence-rail scan-gap crawl stays < 0.28 m.
        trk_r_now = _vec3_norm(trk.center_m)
        is_far_bg_zone = trk_r_now >= cfg.far_bg_range_m
        if is_far_bg_zone:
            far_tall_ok = (eff_height >= 0.28 or trk.z_rel_max_m >= 0.90) and (trk.z_rel_max_m >= 0.72)
            if not far_tall_ok:
                trk.final_label = sm_top_class if not sm_is_unk else UNKNOWN_MOVING_LABEL
                trk.final_confidence = round(sm_top_prob, 4)
                trk.semantic_is_unknown = bool(sm_is_unk)
                trk.suppressed_static = True
                trk.suppressed_reason = "FAR_LOW_CLUTTER_SUPPRESSED"
                return

        # Rule 5: Valid pedestrian_runner (unified 3D envelope + hysteresis anti-flicker + pause retention)
        if within_ped_envelope:
            # 5a. Fresh / direct human confirmation (note: unlinked wire_holder prediction inside
            # human envelope & moving openly is also human anatomy once shortcut is stripped)
            human_enter = (
                (sm_top_class == "pedestrian_runner" and not sm_is_unk and p_runner >= cfg.human_confirm_prob)
                or (
                    is_moving
                    and sm_top_class in ("pedestrian_runner", "wire_holder")
                    and not sm_is_unk
                    and p_human >= cfg.human_confirm_prob
                )
            )
            # 5b. Hysteresis hold: an already-confirmed human stays pedestrian_runner across
            # momentary 1-frame sparse scans as long as it remains inside the human 3D envelope
            # and does not strongly match static structural clutter.
            human_hold = (
                trk.confirmed_human_ever
                and (is_moving or is_stopped_human)
                and p_human >= cfg.human_hold_prob
                and p_static_sum < cfg.static_suppress_prob
            )
            # 5c. Paused human retention when briefly stationary
            paused_hold = (
                is_stopped_human
                and trk.confirmed_human_ever
                and trk.open_space_human_verified
            )
            if human_enter or human_hold or paused_hold:
                static_human_ok = (not is_far_bg_zone) and (p_runner >= max(cfg.runner_min_prob, 0.60) and trk.z_rel_max_m >= 0.90)
                if is_moving or is_stopped_human or static_human_ok:
                    trk.final_label = "pedestrian_runner"
                    trk.final_confidence = round(min(1.0, max(p_runner, p_human)), 4)
                    trk.semantic_is_unknown = False
                    if human_enter:
                        trk.confirmed_human_ever = True
                        if trk.ever_moved and trk.min_moving_bg_adj <= 0.25:
                            trk.open_space_human_verified = True
                    trk.last_final_label = "pedestrian_runner"
                    return

        # Rule 6: Confirmed real moving object not matching trained valid classes -> HONEST UNKNOWN_MOVING
        if is_moving:
            if trk.size_tier in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED) or not within_ped_envelope:
                if sm_top_class in ("pedestrian_runner", "wire_holder") or trk.size_tier in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED):
                    reason = "SIZE_OUT_OF_PED_ENVELOPE"
                elif sm_is_unk:
                    reason = "LOW_CONFIDENCE_OR_HIGH_ENTROPY"
                else:
                    reason = "MOVING_NON_TRAINED_CLASS"
            elif sm_is_unk:
                reason = "LOW_CONFIDENCE_OR_HIGH_ENTROPY"
            elif sm_top_class == "wire_holder":
                reason = "UNLINKED_HOLDER_CLASS"
            else:
                reason = "MOVING_NON_TRAINED_CLASS"
            trk.final_label = UNKNOWN_MOVING_LABEL
            trk.final_confidence = round(sm_top_prob, 4)
            trk.semantic_is_unknown = True
            trk.unknown_reason = reason
            trk.last_final_label = UNKNOWN_MOVING_LABEL
            return

        # Rule 7: Unconfirmed quasi-static non-human/ambiguous fragment -> suppress
        trk.final_label = sm_top_class if not sm_is_unk else UNKNOWN_MOVING_LABEL
        trk.final_confidence = round(sm_top_prob, 4)
        trk.semantic_is_unknown = bool(sm_is_unk)
        trk.suppressed_static = True
        trk.suppressed_reason = "QUASI_STATIC_SUPPRESSED"

    def _build_output_row(self, trk: MovingObjectTrack, R_lvl: np.ndarray | None = None) -> dict:
        cm = trk.center_m
        vm = trk.velocity_mps
        fc05 = cm + 0.5 * vm
        fc05_lvl = (R_lvl @ fc05) if R_lvl is not None else fc05
        # Single vectorized C round replaces 33 Python round() + 11 .tolist() dispatches per track
        buf = np.empty((11, 3), dtype=np.float64)
        buf[0] = cm
        buf[1] = trk.center_leveled_m
        buf[2] = vm
        buf[3] = fc05
        buf[4] = fc05_lvl
        buf[5] = trk.bbox_min_m
        buf[6] = trk.bbox_max_m
        buf[7] = trk.bbox_leveled_min_m
        buf[8] = trk.bbox_leveled_max_m
        buf[9] = trk.size_m
        buf[10] = trk.bbox_3d_center_leveled_m
        cm_l, cl_l, vm_l, fc05_l, fc05_lvl_l, bmin_l, bmax_l, blmin_l, blmax_l, sz_l, b3c_l = np.round(buf, 3).tolist()
        yaw_r = round(float(trk.yaw_rad), 4)
        zmin_r = round(float(trk.z_rel_min_m), 3)
        zmax_r = round(float(trk.z_rel_max_m), 3)
        vp = trk.vertical_profile_4bin
        bbox3d = {
            "center_m": b3c_l,
            "size_lwh_m": sz_l,
            "yaw_rad": yaw_r,
            "z_rel_min_m": zmin_r,
            "z_rel_max_m": zmax_r,
        }
        return {
            "object_id": trk.object_id,
            "track_state": trk.track_state,
            "motion_state": trk.motion_state,
            "semantic_label": trk.final_label,
            "semantic_confidence": round(float(trk.final_confidence), 4),
            "semantic_is_unknown": bool(trk.semantic_is_unknown),
            "unknown_reason": trk.unknown_reason,
            "semantic_raw_label": trk.raw_semantic_label,
            "semantic_entropy_norm": round(float(trk.smoothed_entropy_norm), 4),
            "semantic_probs": dict(trk.smoothed_probs),
            "size_tier": trk.size_tier,
            "linked_wire_track_id": trk.linked_wire_track_id,
            "center_m": cm_l,
            "center_leveled_m": cl_l,
            "range_m": round(math.sqrt(float(cm[0] * cm[0] + cm[1] * cm[1] + cm[2] * cm[2])), 3),
            "velocity_mps": vm_l,
            "speed_mps": round(math.sqrt(float(vm[0] * vm[0] + vm[1] * vm[1] + vm[2] * vm[2])), 3),
            "net_displacement_m": round(float(trk.max_net_disp_m), 3),
            "forecast_05s_m": fc05_l,
            "forecast_05s_leveled_m": fc05_lvl_l,
            "bbox_min_m": bmin_l,
            "bbox_max_m": bmax_l,
            "bbox_leveled_min_m": blmin_l,
            "bbox_leveled_max_m": blmax_l,
            "bbox_3d_leveled": bbox3d,
            "size_m": sz_l,
            "body_height_robust_m": round(float(trk.body_height_robust_m), 3),
            "yaw_rad": yaw_r,
            "z_rel_min_m": zmin_r,
            "z_rel_max_m": zmax_r,
            "ground_contact_ratio": round(float(trk.ground_contact_ratio), 4),
            "vertical_profile_4bin": [round(float(vp[0]), 4), round(float(vp[1]), 4), round(float(vp[2]), 4), round(float(vp[3]), 4)],
            "accumulated_3d_points": int(trk.accumulated_3d_points),
            "bg_adjacent_ratio": round(float(trk.bg_adjacent_ratio), 4),
            "point_count": int(trk.point_count),
            "unique_frames": int(trk.unique_frames),
            "hits": int(trk.hits),
            "misses": int(trk.misses),
            "age_frames": int(trk.age_frames),
            "history_centers_m": list(trk.history_centers_m),
            "history_leveled_xy": list(trk.history_leveled_xy),
            "is_causal": True,
        }

    def step(
        self,
        clusters: Sequence[SceneForegroundCluster],
        obs_probs: np.ndarray | None,
        frame_index: int,
        time_s: float,
        *,
        ground_model=None,
        window_frames_actual: int = 0,
        pre_suppressed_static_count: int = 0,
        raw_cluster_count_override: int | None = None,
        classify_tracks_fn: Callable[[list[tuple[MovingObjectTrack, SceneForegroundCluster]]], np.ndarray] | None = None,
    ) -> tuple[list[dict], dict]:
        """Execute one strictly causal 2.5D/3D multi-object tracking + semantic smoothing tick.

        Supports either:
          * precomputed ``obs_probs`` of shape ``(len(clusters), K)`` (backward-compatible API), OR
          * ``classify_tracks_fn(updated_pairs)`` called AFTER 3D micro-cloud alignment so the
            semantic classifier directly inspects the causally accumulated 3D human micro-cloud.
        """
        f_idx = int(frame_index)
        t_now = self._safe_time(f_idx, time_s)
        n_det = len(clusters)
        R_lvl = _get_level_rotation(ground_model)
        probs_arr = None
        if obs_probs is not None:
            p_cand = np.asarray(obs_probs, dtype=np.float64)
            if p_cand.ndim == 2 and p_cand.shape == (n_det, len(FG_CLASS_NAMES)):
                probs_arr = p_cand
            else:
                probs_arr = np.full((n_det, len(FG_CLASS_NAMES)), 1.0 / len(FG_CLASS_NAMES), dtype=np.float64)

        # 1. Predict prior tracks accurately from state_time_s (no double-prediction during coasting!)
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        n_trk = len(self.tracks)
        max_dt_i = max(self.cfg.max_age_s, self.cfg.reassoc_max_age_s, self.cfg.far_reassoc_max_age_s)
        dts_hit = [0.0] * n_trk
        pred_arr = np.empty((n_trk, 3), dtype=np.float64)
        gates = np.empty(n_trk, dtype=np.float64)
        trk_sizes = np.empty((n_trk, 3), dtype=np.float64)
        trk_vels = np.empty((n_trk, 3), dtype=np.float64)
        trk_speeds = np.empty(n_trk, dtype=np.float64)

        max_assoc_d = self.cfg.max_assoc_dist_m
        coast_bonus_cfg = self.cfg.coast_reassoc_bonus_m
        far_r_cfg = self.cfg.far_range_m
        for i, trk in enumerate(self.tracks):
            dt_pred = t_now - trk.state_time_s
            if not (dt_pred >= 0.0):
                df = f_idx - trk.state_frame
                dt_pred = float(df) * 0.1 if df > 0 else 0.0
            if dt_pred > max_dt_i:
                dt_pred = max_dt_i
            dt_hit = t_now - trk.last_time_s
            if not (dt_hit >= 0.0):
                df = f_idx - trk.last_frame
                dt_hit = float(df) * 0.1 if df > 0 else 0.0
            dts_hit[i] = dt_hit
            v = trk.velocity_mps
            v0, v1, v2 = float(v[0]), float(v[1]), float(v[2])
            spd_i = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
            c = trk.center_m
            pred_arr[i, 0] = float(c[0]) + v0 * dt_pred
            pred_arr[i, 1] = float(c[1]) + v1 * dt_pred
            pred_arr[i, 2] = float(c[2]) + v2 * dt_pred
            trk_r_i = math.sqrt(float(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]))
            is_coast_conf = trk.track_state == MOVING_OBJECT_STATE_COASTING and trk.hits >= trk.required_confirm_hits
            cb = (coast_bonus_cfg + (0.75 if trk_r_i >= far_r_cfg else 0.0)) if is_coast_conf else 0.0
            dt_h_cap = dt_hit if dt_hit < max_dt_i else max_dt_i
            grow = 0.5 * spd_i * dt_h_cap
            gates[i] = max_assoc_d + cb + (grow if grow < 2.2 else 2.2)
            trk_sizes[i] = trk.size_m
            trk_vels[i] = v
            trk_speeds[i] = spd_i

        # Collect (track, cluster, det_idx) pairs whose semantics need updating this tick
        updated_pairs: list[tuple[MovingObjectTrack, SceneForegroundCluster, int]] = []

        if n_trk > 0 and n_det > 0:
            det_centers = np.array([cl.center_m for cl in clusters], dtype=np.float64)
            det_sizes = np.array([cl.size_m for cl in clusters], dtype=np.float64)
            diff_pos = pred_arr[:, None, :] - det_centers[None, :, :]
            d_mat = np.sqrt(np.einsum("ijk,ijk->ij", diff_pos, diff_pos))
            diff_sz = trk_sizes[:, None, :] - det_sizes[None, :, :]
            sz_mat = np.minimum(np.sqrt(np.einsum("ijk,ijk->ij", diff_sz, diff_sz)), 4.0)

            # Motion-direction consistency penalty prevents ID swaps during diagonal crossings
            last_hit_pos = np.array([trk.last_hit_center_m for trk in self.tracks], dtype=np.float64)
            disp_from_hit = det_centers[None, :, :] - last_hit_pos[:, None, :]
            disp_norm = np.sqrt(np.einsum("ijk,ijk->ij", disp_from_hit, disp_from_hit))
            dir_pen = np.zeros((n_trk, n_det), dtype=np.float64)
            fast_mask = trk_speeds >= 0.75
            if np.any(fast_mask):
                u_vel = trk_vels[fast_mask] / np.maximum(trk_speeds[fast_mask, None], 1e-6)
                d_sub = disp_from_hit[fast_mask]
                dn_sub = disp_norm[fast_mask]
                valid_d = dn_sub >= 0.35
                cos_dir = np.einsum("ik,ijk->ij", u_vel, d_sub) / np.maximum(dn_sub, 1e-6)
                dir_pen[fast_mask] = np.where(valid_d, 0.45 * np.maximum(0.0, 1.0 - cos_dir), 0.0)

            cost = np.where(d_mat <= gates[:, None], d_mat + 0.14 * sz_mat + dir_pen, 1e9)
            r_ind, c_ind = linear_sum_assignment(cost)
            max_vel_dt = max_dt_i + 0.6
            for i, j in zip(r_ind.tolist(), c_ind.tolist()):
                if cost[i, j] >= 1e8:
                    continue
                matched_t.add(i)
                matched_d.add(j)
                trk = self.tracks[i]
                cl = clusters[j]
                dt_h = dts_hit[i]
                prev_hit_c = trk.last_hit_center_m
                dx_m = float(cl.center_m[0]) - float(prev_hit_c[0])
                dy_m = float(cl.center_m[1]) - float(prev_hit_c[1])
                dz_m = float(cl.center_m[2]) - float(prev_hit_c[2])
                step_move_m = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)
                if 0.08 <= dt_h <= max_vel_dt:
                    inv_dt = 1.0 / dt_h
                    vx_o, vy_o, vz_o = dx_m * inv_dt, dy_m * inv_dt, dz_m * inv_dt
                    vn = step_move_m * inv_dt
                    if math.isfinite(vn):
                        if vn > self.cfg.max_speed_mps:
                            s_cap = self.cfg.max_speed_mps / vn
                            vx_o *= s_cap
                            vy_o *= s_cap
                            vz_o *= s_cap
                        beta = 0.65 if trk.hits <= 1 else (0.35 if trk.misses > 0 else 0.45)
                        omb = 1.0 - beta
                        v_cur = trk.velocity_mps
                        v_cur[0] = omb * float(v_cur[0]) + beta * vx_o
                        v_cur[1] = omb * float(v_cur[1]) + beta * vy_o
                        v_cur[2] = omb * float(v_cur[2]) + beta * vz_o
                alpha_meas = 0.78 if trk.misses > 0 else 0.68
                oma = 1.0 - alpha_meas
                trk.center_m[0] = oma * float(pred_arr[i, 0]) + alpha_meas * float(cl.center_m[0])
                trk.center_m[1] = oma * float(pred_arr[i, 1]) + alpha_meas * float(cl.center_m[1])
                trk.center_m[2] = oma * float(pred_arr[i, 2]) + alpha_meas * float(cl.center_m[2])
                trk.last_hit_center_m = cl.center_m
                trk.center_leveled_m = (R_lvl @ trk.center_m) if R_lvl is not None else trk.center_m.copy()
                trk.bbox_min_m = cl.bbox_min_m
                trk.bbox_max_m = cl.bbox_max_m
                # Preserve clean open-space bg_adj on pure ankle-only partial scans (z_max <= 0.55 m)
                # of already-verified open-space humans so ground-plane dilation doesn't fake wall adjacency.
                if not (trk.open_space_human_verified and float(cl.z_rel_max_m) <= 0.55):
                    trk.bg_adjacent_ratio = 0.40 * trk.bg_adjacent_ratio + 0.60 * float(cl.bg_adjacent_ratio)
                trk.last_cluster_z_max_m = float(cl.z_rel_max_m)
                prev_pts_n = trk.point_count
                trk.point_count = int(cl.point_count)
                trk.unique_frames = int(cl.unique_frames)
                trk.nearest_wire_endpoint_dist_m = float(cl.nearest_wire_endpoint_dist_m)
                trk.linked_wire_track_id = cl.nearest_wire_track_id
                trk.hits += 1
                trk.consecutive_hits += 1
                was_coasting = trk.misses > 0
                trk.misses = 0
                trk.last_frame = f_idx
                trk.state_frame = f_idx
                trk.last_time_s = t_now
                trk.state_time_s = t_now
                trk.age_frames = max(0, f_idx - trk.first_frame)
                if trk.hits >= trk.required_confirm_hits:
                    trk.track_state = MOVING_OBJECT_STATE_CONFIRMED
                cm_t = trk.center_m
                cl_t = trk.center_leveled_m
                trk.history_centers_m.append([round(float(cm_t[0]), 3), round(float(cm_t[1]), 3), round(float(cm_t[2]), 3)])
                trk.history_leveled_xy.append([round(float(cl_t[0]), 3), round(float(cl_t[1]), 3)])

                # Causal stationary-suppressed fast-path: skip redundant micro-cloud + morphology + GBDT
                # ONLY for already-suppressed stationary non-human clutter that has not moved (<0.22 m)
                # and is away from wire endpoints; re-verify every 8th hit and immediately on any motion!
                vm_t = trk.velocity_mps
                trk_spd_now = math.sqrt(float(vm_t[0] * vm_t[0] + vm_t[1] * vm_t[1] + vm_t[2] * vm_t[2]))
                is_stationary_clutter = (
                    trk.suppressed_static
                    and (not trk.confirmed_human_ever)
                    and (not trk.ever_moved)
                    and (not was_coasting)
                    and trk.hits >= 3
                    and (trk.hits % 8 != 0)
                    and step_move_m < 0.22
                    and trk.max_net_disp_m < 0.35
                    and trk_spd_now < 0.25
                    and trk.nearest_wire_endpoint_dist_m > self.cfg.holder_link_radius_m
                    and trk.point_count <= max(32, int(prev_pts_n * 1.8))
                    and bool(trk.smoothed_probs)
                )
                if is_stationary_clutter:
                    self._update_motion_state(trk, t_now)
                    continue

                self._update_track_morphology_3d(trk, cl, f_idx, R_lvl)
                self._update_motion_state(trk, t_now)

                # Causal verified-human / wire-holder cadence GBDT fast-path: when a confirmed
                # human or linked wire_holder already has high confidence AND its newly updated
                # 3D micro-cloud morphology still fits a compact upright human, reuse its smoothed
                # distribution between 5-hit GBDT refreshes while STILL running full 3D morphology,
                # motion, bg_adj & envelope adjudication on 100% of ticks (zero-tick delay on anomaly!).
                trk_r_now = _vec3_norm(trk.center_m)
                far_cadence_ok = (trk_r_now >= self.cfg.far_range_m) and (trk.body_height_robust_m >= 0.32) and (trk.final_confidence >= 0.72)
                skip_verified_human_gbdt = (
                    (not was_coasting)
                    and trk.hits >= 3
                    and (trk.hits % 5 != 0)
                    and trk.size_tier not in (SIZE_TIER_LARGE, SIZE_TIER_ELONGATED)
                    and (trk.body_height_robust_m >= self.cfg.ped_min_height_m or far_cadence_ok)
                    and max(float(trk.size_m[0]), float(trk.size_m[1])) <= 1.50
                    and bool(trk.smoothed_probs)
                    and (
                        (
                            trk.open_space_human_verified
                            and trk.motion_state == MOTION_STATE_MOVING
                            and trk.final_label == "pedestrian_runner"
                            and (trk.final_confidence >= 0.80 or far_cadence_ok)
                            and trk.bg_adjacent_ratio <= 0.30
                            and trk.nearest_wire_endpoint_dist_m > (self.cfg.holder_link_radius_m + 0.6)
                        )
                        or (
                            trk.confirmed_human_ever
                            and trk.final_label == "wire_holder"
                            and trk.final_confidence >= 0.78
                            and trk.linked_wire_track_id is not None
                            and trk.nearest_wire_endpoint_dist_m <= self.cfg.holder_link_radius_m
                        )
                    )
                )
                if skip_verified_human_gbdt:
                    self._adjudicate_semantics(trk)
                else:
                    updated_pairs.append((trk, cl, j))

        # 2. Coast or expire unmatched tracks
        surviving: list[MovingObjectTrack] = []
        for i, trk in enumerate(self.tracks):
            if i in matched_t:
                surviving.append(trk)
                continue
            trk.misses += 1
            trk.consecutive_hits = 0
            dt_age = self._safe_dt(t_now, trk.last_time_s, f_idx, trk.last_frame)
            if trk.track_state == MOVING_OBJECT_STATE_TENTATIVE:
                if trk.misses >= 2 or dt_age > 0.65:
                    continue
            else:
                # Confirmed moving/human tracks retain silent internal association memory up to
                # reassoc_max_age_s (or far_reassoc_max_age_s at far range; visible coast stays <= 2 misses!)
                trk_r_coast = _vec3_norm(trk.center_m)
                reassoc_lim = (
                    max(self.cfg.reassoc_max_age_s, self.cfg.far_reassoc_max_age_s)
                    if trk_r_coast >= self.cfg.far_range_m
                    else self.cfg.reassoc_max_age_s
                )
                eff_max_age = (
                    max(self.cfg.max_age_s, reassoc_lim)
                    if (trk.confirmed_human_ever or trk.ever_moved)
                    else self.cfg.max_age_s
                )
                if dt_age > eff_max_age:
                    continue
            dt_step = self._safe_dt(t_now, trk.state_time_s, f_idx, trk.state_frame)
            dt_step = min(max(dt_step, 0.0), 0.6)
            delta = trk.velocity_mps * dt_step
            trk.center_m = trk.center_m + delta
            trk.bbox_min_m = trk.bbox_min_m + delta
            trk.bbox_max_m = trk.bbox_max_m + delta
            trk.center_leveled_m = (R_lvl @ trk.center_m) if R_lvl is not None else trk.center_m.copy()
            d_lvl = (R_lvl @ delta) if R_lvl is not None else delta
            trk.bbox_leveled_min_m = trk.bbox_leveled_min_m + d_lvl
            trk.bbox_leveled_max_m = trk.bbox_leveled_max_m + d_lvl
            trk.bbox_3d_center_leveled_m = trk.bbox_3d_center_leveled_m + d_lvl
            # Gentle velocity damping during occlusion preserves accurate crossing trajectory
            trk.velocity_mps = trk.velocity_mps * 0.94
            trk.state_frame = f_idx
            trk.state_time_s = t_now
            trk.age_frames = max(0, f_idx - trk.first_frame)
            if trk.track_state == MOVING_OBJECT_STATE_CONFIRMED:
                trk.track_state = MOVING_OBJECT_STATE_COASTING
            self._update_motion_state(trk, t_now)
            surviving.append(trk)
        self.tracks = surviving

        # 3. Spawn new TENTATIVE tracks for unmatched detections (up to max_tracks)
        unmatched_indices = [j for j in range(n_det) if j not in matched_d]
        unmatched_indices.sort(
            key=lambda j: (-clusters[j].point_count, _vec3_norm(clusters[j].center_m))
        )
        active_conf_xy = [
            (float(t.center_leveled_m[0]), float(t.center_leveled_m[1]))
            for t in self.tracks
            if t.track_state == MOVING_OBJECT_STATE_CONFIRMED and t.misses == 0
        ]
        for j in unmatched_indices:
            if len(self.tracks) >= self.cfg.max_tracks:
                break
            cl = clusters[j]
            near_wire_end = (
                cl.nearest_wire_track_id is not None
                and cl.nearest_wire_endpoint_dist_m <= self.cfg.holder_link_radius_m
            )
            req_hits = self.cfg.confirm_hits
            if (not near_wire_end) and active_conf_xy and self.cfg.near_track_confirm_hits > req_hits:
                cx_l, cy_l = float(cl.center_leveled_m[0]), float(cl.center_leveled_m[1])
                for ax, ay in active_conf_xy:
                    if (cx_l - ax) ** 2 + (cy_l - ay) ** 2 <= 1.35 * 1.35:
                        req_hits = self.cfg.near_track_confirm_hits
                        break
            oid = f"obj-{self._next_id:03d}"
            self._next_id += 1
            init_state = (
                MOVING_OBJECT_STATE_CONFIRMED
                if req_hits <= 1
                else MOVING_OBJECT_STATE_TENTATIVE
            )
            trk = MovingObjectTrack(
                object_id=oid,
                center_m=cl.center_m.copy(),
                velocity_mps=np.zeros(3, dtype=np.float64),
                origin_center_m=cl.center_m.copy(),
                last_hit_center_m=cl.center_m.copy(),
                center_leveled_m=cl.center_leveled_m.copy(),
                bbox_min_m=cl.bbox_min_m.copy(),
                bbox_max_m=cl.bbox_max_m.copy(),
                bbox_leveled_min_m=cl.bbox_leveled_min_m.copy(),
                bbox_leveled_max_m=cl.bbox_leveled_max_m.copy(),
                size_m=cl.size_m.copy(),
                z_rel_min_m=float(cl.z_rel_min_m),
                z_rel_max_m=float(cl.z_rel_max_m),
                last_cluster_z_max_m=float(cl.z_rel_max_m),
                bg_adjacent_ratio=float(cl.bg_adjacent_ratio),
                point_count=int(cl.point_count),
                unique_frames=int(cl.unique_frames),
                size_tier=cl.size_tier,
                first_frame=f_idx,
                last_frame=f_idx,
                state_frame=f_idx,
                first_time_s=t_now,
                last_time_s=t_now,
                state_time_s=t_now,
                hits=1,
                consecutive_hits=1,
                misses=0,
                age_frames=0,
                required_confirm_hits=int(req_hits),
                track_state=init_state,
                motion_state=MOTION_STATE_QUASI_STATIC,
                max_net_disp_m=0.0,
                linked_wire_track_id=cl.nearest_wire_track_id,
                nearest_wire_endpoint_dist_m=float(cl.nearest_wire_endpoint_dist_m),
                micro_cloud=TrackMicroCloud3D(
                    window_frames=self.cfg.accum_window_frames,
                    max_points=self.cfg.accum_max_points,
                ),
            )
            trk.history_centers_m.append([round(float(v), 3) for v in trk.center_m])
            trk.history_leveled_xy.append([round(float(trk.center_leveled_m[0]), 3), round(float(trk.center_leveled_m[1]), 3)])
            self._update_track_morphology_3d(trk, cl, f_idx, R_lvl)
            self._update_motion_state(trk, t_now)
            self.tracks.append(trk)
            # Defer GBDT inference on unexported 1-hit TENTATIVE blobs away from wire endpoints:
            # transient single-frame clutter dies before hit 2, while real targets run full 3D GBDT
            # immediately upon hit 2 with a richer 2-tick accumulated micro-cloud!
            if init_state == MOVING_OBJECT_STATE_CONFIRMED or near_wire_end:
                updated_pairs.append((trk, cl, j))

        # 4. Batch semantic inference (uses 3D aligned micro-clouds when classify_tracks_fn provided!)
        if updated_pairs:
            if classify_tracks_fn is not None:
                pair_probs = np.asarray(
                    classify_tracks_fn([(trk, cl) for trk, cl, _ in updated_pairs]),
                    dtype=np.float64,
                )
            elif probs_arr is not None:
                pair_probs = np.vstack([probs_arr[j] for _, _, j in updated_pairs])
            else:
                pair_probs = np.full((len(updated_pairs), len(FG_CLASS_NAMES)), 1.0 / len(FG_CLASS_NAMES), dtype=np.float64)

            for idx_u, (trk, _, _) in enumerate(updated_pairs):
                p_vec = pair_probs[idx_u]
                raw_id = int(np.argmax(p_vec))
                trk.raw_semantic_label = FG_CLASS_NAMES[raw_id]
                trk.raw_semantic_confidence = round(float(p_vec[raw_id]), 4)
                sm = self._smoother.update(trk.object_id, p_vec, f_idx)
                trk.smoothed_probs = sm["probs"]
                trk.smoothed_entropy_norm = float(sm["entropy_norm"])
                self._adjudicate_semantics(trk)

        self._smoother.prune(f_idx)
        self._last_frame = f_idx
        self._last_time_s = t_now

        # 5. Export confirmed / short-coasting non-suppressed objects
        suppressed_static_count = int(pre_suppressed_static_count)
        exported: list[dict] = []
        for trk in self.tracks:
            if trk.suppressed_static:
                if trk.track_state in (MOVING_OBJECT_STATE_CONFIRMED, MOVING_OBJECT_STATE_COASTING) or trk.misses == 0:
                    suppressed_static_count += 1
                continue
            if trk.track_state == MOVING_OBJECT_STATE_CONFIRMED:
                exported.append(self._build_output_row(trk, R_lvl=R_lvl))
            elif trk.track_state == MOVING_OBJECT_STATE_COASTING and trk.misses <= 2 and trk.hits >= 3:
                exported.append(self._build_output_row(trk, R_lvl=R_lvl))

        exported.sort(
            key=lambda item: (
                0 if item["motion_state"] == MOTION_STATE_MOVING else (1 if item["motion_state"] == MOTION_STATE_STOPPED_HUMAN else 2),
                float(item["range_m"]),
                str(item["object_id"]),
            )
        )

        class_counts: dict[str, int] = {}
        moving_class_counts: dict[str, int] = {}
        size_tier_counts: dict[str, int] = {}
        for item in exported:
            lbl = str(item["semantic_label"])
            class_counts[lbl] = class_counts.get(lbl, 0) + 1
            if item["motion_state"] == MOTION_STATE_MOVING:
                moving_class_counts[lbl] = moving_class_counts.get(lbl, 0) + 1
            st = str(item["size_tier"])
            size_tier_counts[st] = size_tier_counts.get(st, 0) + 1

        raw_cnt = int(n_det if raw_cluster_count_override is None else raw_cluster_count_override)
        summary = {
            "total_count": int(len(exported)),
            "moving_count": int(sum(1 for o in exported if o["motion_state"] == MOTION_STATE_MOVING)),
            "stopped_human_count": int(sum(1 for o in exported if o["motion_state"] == MOTION_STATE_STOPPED_HUMAN)),
            "quasi_static_count": int(sum(1 for o in exported if o["motion_state"] == MOTION_STATE_QUASI_STATIC)),
            "confirmed_count": int(sum(1 for o in exported if o["track_state"] == MOVING_OBJECT_STATE_CONFIRMED)),
            "coasting_count": int(sum(1 for o in exported if o["track_state"] == MOVING_OBJECT_STATE_COASTING)),
            "active_internal_tracks": int(len(self.tracks)),
            "raw_cluster_count": raw_cnt,
            "suppressed_static_count": int(suppressed_static_count),
            "class_counts": class_counts,
            "moving_class_counts": moving_class_counts,
            "size_tier_counts": size_tier_counts,
            "window_frames_actual": int(window_frames_actual),
            "is_causal": True,
        }
        return exported, summary


def _build_track_feature_item(
    trk: MovingObjectTrack,
    cl: SceneForegroundCluster,
    *,
    window_frames: int,
    cfg: SceneMovingObjectConfig,
    ground_model=None,
    R_lvl: np.ndarray | None = None,
    strip_holder_shortcut: bool = False,
) -> dict:
    """Build feature item blending causally aligned 3D micro-cloud geometry with current-tick dynamics."""
    trk_spd = _vec3_norm(trk.velocity_mps)
    est_spd = min(12.0, trk_spd) if (trk.hits >= 2 and math.isfinite(trk_spd)) else None
    morph_meta = {
        "body_height_robust_m": float(trk.body_height_robust_m),
        "peak_human_height_m": float(trk.peak_human_height_m),
        "ground_contact_ratio": float(trk.ground_contact_ratio),
        "vertical_profile_4bin": trk.vertical_profile_4bin,
        "length_m": float(trk.size_m[0]),
        "width_m": float(trk.size_m[1]),
        "accumulated_3d_points": int(trk.accumulated_3d_points),
        "max_net_disp_m": float(trk.max_net_disp_m),
    }

    # When 3D micro-cloud accumulated richer multi-frame body structure (> current cluster points),
    # build the feature dict directly without wasting cl.to_feature_item() slicing!
    if cfg.accum_enabled and trk.accumulated_3d_points > cl.point_count and trk.accumulated_3d_points >= 8:
        rel_xy, z_al, i_al, f_al = trk.micro_cloud.get_relative_points()
        if len(rel_xy) >= 8:
            # Subsample BEFORE adding center & R_lvl transform (<= 32 pts for 38-D covariance while <=256 pts drive morphology!)
            if len(rel_xy) > 32:
                step = max(1, len(rel_xy) // 32)
                rel_xy = rel_xy[::step]
                z_al = z_al[::step]
                f_al = f_al[::step]
                if i_al is not None:
                    i_al = i_al[::step]
            g_off = (
                float(getattr(ground_model, "offset_m", 0.0) or 0.0)
                if (ground_model is not None and getattr(ground_model, "is_usable", False))
                else 0.0
            )
            pts_lvl_3d = np.empty((len(rel_xy), 3), dtype=np.float64)
            pts_lvl_3d[:, 0] = rel_xy[:, 0] + float(trk.center_leveled_m[0])
            pts_lvl_3d[:, 1] = rel_xy[:, 1] + float(trk.center_leveled_m[1])
            pts_lvl_3d[:, 2] = z_al - g_off
            pts_sensor_3d = (pts_lvl_3d @ R_lvl) if R_lvl is not None else pts_lvl_3d
            is_near_wire_end = (
                (not strip_holder_shortcut)
                and cl.nearest_wire_track_id is not None
                and math.isfinite(cl.nearest_wire_endpoint_dist_m)
                and cl.nearest_wire_endpoint_dist_m <= float(cfg.holder_link_radius_m)
            )
            # Cap live dynamics slice to <= 32 pts for fast 2D OLS smear features
            n_cl = len(cl.xyz)
            if n_cl > 32:
                d_step = max(1, n_cl // 32)
                dyn_xyz = cl.xyz[::d_step]
                dyn_times = cl.point_times_s[::d_step]
            else:
                dyn_xyz = cl.xyz
                dyn_times = cl.point_times_s
            item = {
                "xyz": pts_sensor_3d,
                "intensity_norm": i_al if i_al is not None else cl.intensity_norm,
                "point_times_s": None,
                "frame_ids": f_al,
                "window_frames": max(int(window_frames), int(cfg.accum_window_frames)),
                "bg_adjacent_ratio": float(cl.bg_adjacent_ratio),
                "nearby_upright_count": 1 if is_near_wire_end else 0,
                "dynamics_xyz": dyn_xyz,
                "dynamics_times_s": dyn_times,
                "morphology_3d": morph_meta,
            }
            if est_spd is not None:
                item["est_speed_mps"] = est_spd
            return item

    base_item = cl.to_feature_item(
        window_frames,
        holder_link_radius_m=cfg.holder_link_radius_m,
        max_cluster_points=64,
        strip_holder_shortcut=strip_holder_shortcut,
    )
    if est_spd is not None:
        base_item["est_speed_mps"] = est_spd
    base_item["morphology_3d"] = morph_meta
    return base_item


def run_scene_moving_objects_step(
    tracker: CausalMovingObjectTracker,
    fg_gbdt: PureNumpyGBDT,
    *,
    xyz: np.ndarray,
    intensity_norm: np.ndarray | None,
    frame_ids: np.ndarray,
    point_times_s: np.ndarray,
    frame_index: int,
    time_s: float,
    window_frames_actual: int,
    ground_model=None,
    up_vector: Sequence[float] | np.ndarray | None = None,
    background=None,
    active_wire_segments: Sequence[ActiveWireContext] = (),
) -> tuple[list[dict], dict, float]:
    """End-to-end strictly causal full-FOV 2.5D/3D clustering + micro-cloud GBDT + multi-object tracking."""
    t0 = time.perf_counter()
    cfg = tracker.cfg
    active_non_supp_centers = [
        trk.center_m for trk in tracker.tracks if not trk.suppressed_static
    ]
    pre_suppressed_holder = [0]
    clusters = extract_scene_foreground_clusters(
        xyz,
        intensity_norm=intensity_norm,
        frame_ids=frame_ids,
        point_times_s=point_times_s,
        cfg=cfg,
        ground_model=ground_model,
        up_vector=up_vector,
        background=background,
        active_wire_segments=active_wire_segments,
        active_non_supp_centers=active_non_supp_centers,
        pre_suppressed_out=pre_suppressed_holder,
    )
    raw_total = len(clusters) + pre_suppressed_holder[0]

    # Fast-path static wall/fence pre-suppression (catches any 2.5D split sub-clusters)
    bg_cut = float(cfg.max_moving_bg_adj)
    assoc_r2 = float(cfg.max_assoc_dist_m) ** 2
    eval_clusters: list[SceneForegroundCluster] = []
    pre_suppressed = pre_suppressed_holder[0]
    for cl in clusters:
        near_wire_end = (
            cl.nearest_wire_track_id is not None
            and cl.nearest_wire_endpoint_dist_m <= cfg.holder_link_radius_m
        )
        if (not near_wire_end) and cl.bg_adjacent_ratio > bg_cut:
            near_active = False
            if active_non_supp_centers:
                cx, cy, cz = float(cl.center_m[0]), float(cl.center_m[1]), float(cl.center_m[2])
                for tc in active_non_supp_centers:
                    dx, dy, dz = cx - float(tc[0]), cy - float(tc[1]), cz - float(tc[2])
                    if (dx * dx + dy * dy + dz * dz) <= assoc_r2:
                        near_active = True
                        break
            if not near_active:
                pre_suppressed += 1
                continue
        eval_clusters.append(cl)

    R_lvl = _get_level_rotation(ground_model)
    ctx_use = xyz
    if len(xyz) > 96:
        ctx_use = xyz[::max(1, len(xyz) // 96)]
    w_act = max(1, int(window_frames_actual))
    # Auto-detect whether loaded GBDT expects 30-D (v1) or 3D-enhanced features (v2)
    n_model_feats = int(getattr(fg_gbdt, "n_features", 30))
    strip_shortcut = bool(n_model_feats > 30 or getattr(fg_gbdt, "metadata", {}).get("strip_holder_shortcut", False))

    def _classify_tracks_batch(pairs: list[tuple[MovingObjectTrack, SceneForegroundCluster]]) -> np.ndarray:
        if not pairs:
            return np.empty((0, len(FG_CLASS_NAMES)), dtype=np.float64)
        feat_items = [
            _build_track_feature_item(
                trk,
                cl,
                window_frames=w_act,
                cfg=cfg,
                ground_model=ground_model,
                R_lvl=R_lvl,
                strip_holder_shortcut=strip_shortcut,
            )
            for trk, cl in pairs
        ]
        if n_model_feats > 30:
            X_feat = extract_batch_cluster_features_38d(
                feat_items,
                context_xyz=ctx_use if len(ctx_use) > 0 else None,
                ground_model=ground_model,
                up_vector=up_vector,
                window_frames=w_act,
                scales_m=cfg.feature_scales_m,
            )
        else:
            X_feat = extract_batch_cluster_features_30d(
                feat_items,
                context_xyz=ctx_use if len(ctx_use) > 0 else None,
                ground_model=ground_model,
                up_vector=up_vector,
                window_frames=w_act,
                scales_m=cfg.feature_scales_m,
            )
        return fg_gbdt.predict_proba(X_feat)

    objects, summary = tracker.step(
        eval_clusters,
        None,
        frame_index=int(frame_index),
        time_s=float(time_s),
        ground_model=ground_model,
        window_frames_actual=int(window_frames_actual),
        pre_suppressed_static_count=pre_suppressed,
        raw_cluster_count_override=raw_total,
        classify_tracks_fn=_classify_tracks_batch if eval_clusters else None,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    return objects, summary, float(total_ms)


__all__ = [
    "ActiveWireContext",
    "CausalMovingObjectTracker",
    "MOTION_STATE_MOVING",
    "MOTION_STATE_QUASI_STATIC",
    "MOTION_STATE_STOPPED_HUMAN",
    "MOVING_OBJECT_STATE_COASTING",
    "MOVING_OBJECT_STATE_CONFIRMED",
    "MOVING_OBJECT_STATE_TENTATIVE",
    "MovingObjectTrack",
    "SceneForegroundCluster",
    "SceneMovingObjectConfig",
    "classify_size_tier",
    "extract_scene_foreground_clusters",
    "run_scene_moving_objects_step",
]
