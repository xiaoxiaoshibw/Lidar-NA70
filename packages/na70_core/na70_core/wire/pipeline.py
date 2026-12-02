"""Wire window-level and causal playground/airborne pipeline orchestration.

Core stages are split cleanly across focused internal modules (Stage S3):
  * ``pipeline_window.py``      - Classic RayBatch detection window entry points
  * ``candidate_refinement.py`` - Foreground PCA / corridor / catenary candidate refinement
  * ``pipeline_discovery.py``   - Window slice assembly, CZM terrain filter, multi-wire search
  * ``pipeline_semantics.py``   - Strong semantics, moving objects, avoidance & row assembly

All public and internal symbols remain re-exported here for 100% compatibility.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import time
from typing import Any, Sequence

import numpy as np

from ..observations import RayBatch
from ..radiometry import (
    RadiometricModel,
    RadiometryConfig,
    default_radiometric_model,
    fit_radiometric_model,
)
from ..semantics import (
    ActiveWireContext,
    CausalMovingObjectTracker,
    CausalRunnerTracker,
    CausalSemanticSmoother,
    DEFAULT_MODELS_DIR,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    PureNumpyGBDT,
    SceneMovingObjectConfig,
    StaticSemanticSuppressMask,
    UNKNOWN_LABEL,
    extract_batch_cluster_features_30d,
    run_scene_moving_objects_step,
)
from ..windows import SelectedWindow
from .avoidance import summarize_multi_wire_avoidance
from .background import (
    CompositeSceneBackground,
    CorridorAnchor,
    FarRangeSceneBackground,
    ForegroundFilterStats,
    OnlineVoxelBackground,
)
from .candidate_refinement import (
    _extract_fast_upright_blobs,
    _extract_orientation_free_corridor,
    _refine_and_validate_candidate,
    _vertical_shell_clutter_ratio,
    detect_playground_foreground_candidates,
)
from .config import PlaygroundWireConfig, WireConfig, load_playground_wire_config
from .constants import (
    GEOMETRY_LINE,
    GEOMETRY_UNKNOWN_LINE,
    STATUS_MEASURED_CURRENT,
    STATUS_NO_CURRENT_MEASUREMENT,
    STATUS_UNKNOWN,
    STATUS_UNOBSERVABLE,
)
from .deskew import (
    choose_deskew_or_raw_candidate,
    compute_safe_frame_dts,
    deskew_window_points,
    evaluate_deskew_eligibility,
    refine_deskew_velocity_4d,
)
from .ego_motion import (
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_FIXED,
    EGO_STATUS_UNOBS_PARTIAL,
    INTRA_DESKEW_APPLIED,
    INTRA_DESKEW_SKIPPED_DISABLED,
    INTRA_DESKEW_SKIPPED_NO_BUFFER,
    INTRA_DESKEW_SKIPPED_NO_OFFSETS,
    EgoPoseBuffer,
    EgoPoseSample,
    _rotmat_to_rotvec,
    transform_points_between_poses,
    undistort_frame_points_se3,
    validate_ego_pose_sample,
)
from .fitting import (
    _point_line_ortho_dist,
    compute_catenary_curve_residuals,
    fit_catenary_parabola,
    fit_line_median_ridge,
    fit_line_ransac,
    fit_two_stage_catenary_corridor,
)
from .ground import (
    GROUND_CZM_UNKNOWN,
    GROUND_UNKNOWN,
    ConcentricZoneGroundModel,
    GroundModel,
    fit_candidate_ground,
    fit_concentric_zone_ground,
)
from .health import AirborneHealthMonitor, HEALTH_STATE_UNOBSERVABLE
from .holder_separation import separate_holders_and_body
from .pipeline_discovery import run_window_assembly_and_discovery
from .pipeline_semantics import (
    _FG_GBDT_CACHE,
    _load_cached_fg_gbdt,
    _make_radiometry_cfg,
    run_semantics_and_finalize_row,
)
from .pipeline_window import (
    DetectionBatchOutput,
    DetectionOutput,
    WindowInputs,
    _candidate_from_fit,
    _detect_window,
    _evaluate_proposals,
    _trace,
    run_detection_window,
    run_detection_window_multi,
)
from .proposal_full_fov import FullFovConfig, propose_full_fov
from .proposal_pca import propose_prior_free_foreground
from .proposals import make_manual_roi_proposal
from .tracking import (
    CausalVelocityWireTracker,
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
    PLAYGROUND_TRACKER_SCHEMA,
    select_dynamic_window_frames,
    select_dynamic_window_with_reason,
)
from .validation import evaluate_finite_support, evaluate_motion_smear, evaluate_playground_wire_support


@dataclass
class _BufferedForegroundFrame:
    frame_index: int
    time_s: float
    xyz: np.ndarray
    raw_point_indices: np.ndarray
    point_time_offsets_s: np.ndarray
    bg_stats: ForegroundFilterStats
    intensity_raw: np.ndarray | None = None
    intensity_norm: np.ndarray | None = None
    ego_pose: EgoPoseSample | None = None
    ego_pose_status: str = EGO_STATUS_FIXED
    intra_frame_ego_deskew_applied: bool = False
    intra_frame_ego_status: str = INTRA_DESKEW_SKIPPED_NO_BUFFER

@dataclass
class _IngestFrameContext:
    """Mutable per-update state passed cleanly between ingest_frame stages."""
    frame_index: int
    time_s: float
    t0: float
    xyz: np.ndarray
    raw_intensity_all: np.ndarray | None
    raw_offsets: np.ndarray
    ab_cfg: Any
    active_range: float | None
    active_track: Any
    ego_pose: EgoPoseSample | None
    elig: Any
    frame_ego_ok: bool
    frame_ego_status: str
    health_report: dict | None
    intra_deskew_applied: bool
    intra_deskew_status: str
    just_expired: bool
    own_omega_sensor: np.ndarray | None
    own_vel_sensor: np.ndarray | None
    win_req: int
    win_slices: list[_BufferedForegroundFrame]
    window_policy_reason: str
    candidates: list[dict] | None = None
    czm_filtered_count: int = 0
    czm_status: str | None = None
    deskew_velocity_refined: bool = False
    deskew_velocity_used: Any = None
    dt_anomalies: int = 0
    fallback_reason: str | None = None
    online_dropped: int = 0
    prop_meta: dict | None = None
    rms_compare: dict | None = None
    search_mode: str = ""
    up: np.ndarray | None = None
    use_deskew: bool = False
    used_fg_count: int = 0
    used_frame_refs: np.ndarray | None = None
    used_pt_refs: np.ndarray | None = None
    w_end_f: int = 0
    w_span_s: float = 0.0
    w_start_f: int = 0
    win_actual: int = 0
    win_i_norm: np.ndarray | None = None
    win_point_times: np.ndarray | None = None
    win_xyz: np.ndarray | None = None
    _resolve_window_ego_status: Any = None
    _assemble_slices: Any = None
    _assemble_slice_intensities: Any = None


class PlaygroundWireEngine:
    """Unified causal prior-free playground wire detector & tracker.

    Shared single source of truth for:
      * offline 9-session A/B benchmarking (`tools/run_playground_wire_tracker.py`);
      * WebUI `/wire/` playback & on-demand runs;
      * real-time UDP 2368 / mmap replay streaming (`tools/na70_live_web/server.py`).
    """

    def __init__(
        self,
        cfg: PlaygroundWireConfig | None = None,
        *,
        fixed_window_frames: int | None = None,
        include_refs: bool = False,
    ):
        self.cfg = cfg or load_playground_wire_config()
        self.fixed_window_frames = fixed_window_frames
        self.include_refs = bool(include_refs)
        self.background = OnlineVoxelBackground(self.cfg.background)
        self.ground_model: GroundModel = fit_candidate_ground(np.empty((0, 3)), self.cfg.ground)
        self.czm_ground_model: ConcentricZoneGroundModel | None = None
        self._rad_cfg: RadiometryConfig = _make_radiometry_cfg(self.cfg.radiometry)
        self.radiometric_model: RadiometricModel = default_radiometric_model(self._rad_cfg)
        self.tracker = CausalVelocityWireTracker(
            self.cfg.tracking,
            nominal_fps=self.cfg.window.nominal_fps,
            min_vel_update_dt_s=self.cfg.deskew.min_vel_update_dt_s,
            holder_axial_ema_alpha=self.cfg.deskew.holder_axial_ema_alpha,
            holder_axial_max_speed_mps=self.cfg.deskew.holder_axial_max_speed_mps,
            holder_match_max_jump_m=self.cfg.deskew.holder_match_max_jump_m,
            holder_axial_min_hits=self.cfg.deskew.holder_axial_min_hits,
        )
        self._buffer: deque[_BufferedForegroundFrame] = deque(
            maxlen=self.cfg.window.max_buffered_frames
        )
        self._recent_anchors: deque[CorridorAnchor] = deque(
            maxlen=self.cfg.background.corridor_protect_history
        )
        self._ground_samples: list[np.ndarray] = []
        self._ground_intensity_samples: list[np.ndarray] = []
        self._ground_sample_total: int = 0
        self._ground_sample_cap: int = 80_000
        self._frames_ingested: int = 0
        self._start_frame: int | None = None
        self._last_update_frame: int | None = None
        self._last_update_ego_pose: EgoPoseSample | None = None
        self._last_verified_ego_pose: EgoPoseSample | None = None
        self._last_verified_ego_time_s: float | None = None
        self._background_mode: str = "MODE_B_SELF_BOOTSTRAP"
        self._open_air_mode: bool = False
        self._airborne_advisory_enabled: bool = False
        self._airborne_health_enabled: bool = False
        self._open_air_locked_updates: int = 0
        self.health_monitor: AirborneHealthMonitor | None = None
        self.config_sha256: str = self.cfg.sha256()
        self.last_semantic_infer_ms: float | None = None
        self.last_scene_objects_ms: float | None = None
        # M2 Stage A strong semantics (strictly disabled & zero overhead when semantics.enabled=False)
        self._fg_gbdt: PureNumpyGBDT | None = None
        self._scene_fg_gbdt: PureNumpyGBDT | None = None
        self._sem_smoother: CausalSemanticSmoother | None = None
        self._runner_tracker: CausalRunnerTracker | None = None
        self._static_sem_mask: StaticSemanticSuppressMask | None = None
        self._moving_obj_tracker: CausalMovingObjectTracker | None = None
        self._scene_far_bg: FarRangeSceneBackground | None = None
        self._scene_far_buffer: deque[_BufferedForegroundFrame] = deque(maxlen=15)
        if self.cfg.semantics.enabled:
            self._fg_gbdt = _load_cached_fg_gbdt(self.cfg.semantics.fg_model_file)
            self._sem_smoother = CausalSemanticSmoother(
                FG_CLASS_NAMES,
                decay_lambda=self.cfg.semantics.temporal_lambda,
                max_age_frames=self.cfg.semantics.temporal_max_age_frames,
                unknown_conf_threshold=self.cfg.semantics.unknown_conf_threshold,
                unknown_max_entropy=self.cfg.semantics.unknown_max_entropy,
            )
            self._runner_tracker = CausalRunnerTracker(
                max_age_s=self.cfg.semantics.runner_max_age_s,
            )
            self._static_sem_mask = StaticSemanticSuppressMask(
                ttl_frames=self.cfg.semantics.static_suppress_ttl_frames,
            )
            if self.cfg.semantics.scene_objects_enabled:
                scene_model_name = getattr(self.cfg.semantics, "scene_objects_fg_model_file", self.cfg.semantics.fg_model_file)
                self._scene_fg_gbdt = _load_cached_fg_gbdt(scene_model_name) or self._fg_gbdt
                self._moving_obj_tracker = CausalMovingObjectTracker(
                    SceneMovingObjectConfig.from_semantics_config(self.cfg.semantics)
                )
                far_bg_min_r = float(getattr(self.cfg.semantics, "scene_objects_far_bg_range_m", 85.0))
                far_bg_max_r = float(self.cfg.semantics.scene_objects_max_range_m)
                far_win_max = max(15, int(getattr(self.cfg.semantics, "scene_objects_far_window_frames", 10)))
                self._scene_far_buffer = deque(maxlen=far_win_max)
                if far_bg_max_r > far_bg_min_r + 1.0:
                    self._scene_far_bg = FarRangeSceneBackground(
                        min_range_m=far_bg_min_r,
                        max_range_m=far_bg_max_r,
                    )

    def reset(self) -> None:
        self.background.reset()
        self.ground_model = fit_candidate_ground(np.empty((0, 3)), self.cfg.ground)
        self.czm_ground_model = None
        self.radiometric_model = default_radiometric_model(self._rad_cfg)
        self.tracker.reset()
        self._buffer.clear()
        self._recent_anchors.clear()
        self._ground_samples.clear()
        self._ground_intensity_samples.clear()
        self._ground_sample_total = 0
        self._frames_ingested = 0
        self._start_frame = None
        self._last_update_frame = None
        self._last_update_ego_pose = None
        self._last_verified_ego_pose = None
        self._last_verified_ego_time_s = None
        self._background_mode = "MODE_B_SELF_BOOTSTRAP"
        self._open_air_mode = False
        self._airborne_advisory_enabled = False
        self._airborne_health_enabled = False
        self._open_air_locked_updates = 0
        self.health_monitor = None
        self.last_semantic_infer_ms = None
        self.last_scene_objects_ms = None
        if self._sem_smoother is not None:
            self._sem_smoother.reset()
        if self._runner_tracker is not None:
            self._runner_tracker.reset()
        if self._static_sem_mask is not None:
            self._static_sem_mask.reset()
        if self._moving_obj_tracker is not None:
            self._moving_obj_tracker.reset()
        if self._scene_far_bg is not None:
            self._scene_far_bg.reset()
        self._scene_far_buffer.clear()

    def _collect_ground_sample(
        self,
        points_xyz: np.ndarray,
        intensity: np.ndarray | None = None,
    ) -> None:
        if not self.cfg.ground.enabled or self._ground_sample_total >= self._ground_sample_cap:
            return
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            return
        xyz = pts[:, :3]
        raw_i = None
        if intensity is not None and len(intensity) == len(pts):
            raw_i = np.asarray(intensity, dtype=np.float32).reshape(-1)
        elif pts.shape[1] >= 4:
            raw_i = pts[:, 3].astype(np.float32, copy=False)
        finite = np.isfinite(xyz).all(axis=1)
        if not finite.any():
            return
        valid = xyz[finite]
        valid_i = raw_i[finite] if raw_i is not None else None
        budget = min(2500, self._ground_sample_cap - self._ground_sample_total)
        if len(valid) > budget:
            stride = max(1, len(valid) // budget)
            valid = valid[::stride][:budget]
            if valid_i is not None:
                valid_i = valid_i[::stride][:budget]
        self._ground_samples.append(valid)
        if valid_i is not None:
            self._ground_intensity_samples.append(valid_i)
        self._ground_sample_total += len(valid)

    def _finalize_ground(self) -> None:
        if self._ground_samples:
            merged = np.vstack(self._ground_samples)
            self.ground_model = fit_candidate_ground(merged, self.cfg.ground)
            merged_i = (
                np.concatenate(self._ground_intensity_samples)
                if len(self._ground_intensity_samples) == len(self._ground_samples)
                else None
            )
            if merged_i is not None and len(merged_i) == len(merged):
                g_norm = np.asarray(self.ground_model.normal, dtype=np.float64) if self.ground_model.is_usable else None
                g_off_fit = self.ground_model.offset_m if self.ground_model.is_usable else None
                self.radiometric_model = fit_radiometric_model(
                    merged,
                    merged_i,
                    ground_normal=g_norm,
                    ground_offset_m=g_off_fit,
                    cfg=self._rad_cfg,
                )
            else:
                self.radiometric_model = default_radiometric_model(self._rad_cfg, reason="NO_INTENSITY_CHANNEL")
            self._ground_samples.clear()
            self._ground_intensity_samples.clear()
            self._ground_sample_total = 0
        else:
            self.ground_model = fit_candidate_ground(np.empty((0, 3)), self.cfg.ground)
            self.radiometric_model = default_radiometric_model(self._rad_cfg)
        # Re-index horizontal background adjacency in leveled coordinates when ground is usable
        # so ground voxels at h~0 never bleed upward into suspended-wire heights.
        if self.background.ready:
            rot = np.asarray(self.ground_model.level_rotation, dtype=np.float64) if (
                self.ground_model.is_usable and self.ground_model.level_rotation is not None
            ) else None
            g_off = self.ground_model.offset_m if self.ground_model.is_usable else None
            self.background.build_horizontal_adjacency(
                level_rotation=rot,
                ground_offset_m=g_off,
                ground_exclude_height_m=self.cfg.ground.ground_clearance_m + 0.15,
            )

    def seed_open_air_background(
        self,
        *,
        enable_advisory: bool | None = None,
        enable_health_monitor: bool | None = None,
    ) -> dict:
        """Open-air airborne mode: zero static-background wait and no sensor-frame static baking.

        Intended for aircraft forward-looking 200 m+ wire obstacle avoidance where no
        pre-recorded empty-field PCAP or static ground bootstrap exists. All in-range
        points pass straight to causal SE(3) ego-motion compensation, proposals,
        catenary/line fitting, and IMM-EKF tracking. Optionally enables read-only
        multi-wire avoidance advisory and causal BIT health monitoring (off with zero
        overhead in ground playground modes).
        """
        self.reset()
        self._background_mode = "MODE_AIRBORNE_OPEN_AIR"
        self._open_air_mode = True
        ab_cfg = self.cfg.effective_airborne
        self._airborne_advisory_enabled = (
            bool(ab_cfg.avoidance_enabled) if enable_advisory is None else bool(enable_advisory)
        )
        self._airborne_health_enabled = (
            bool(ab_cfg.health_monitor_enabled) if enable_health_monitor is None else bool(enable_health_monitor)
        )
        self.health_monitor = AirborneHealthMonitor(ab_cfg) if self._airborne_health_enabled else None
        voxels = self.background.finalize_bootstrap(is_external=True, build_adjacency=False)
        self._finalize_ground()
        return {
            "mode": self._background_mode,
            "background_voxels": voxels,
            "dilated_voxels": self.background.dilated_voxel_count,
            "ground": self.ground_model.to_dict(),
            "radiometry": self.radiometric_model.to_dict(),
            "airborne_advisory_enabled": self._airborne_advisory_enabled,
            "airborne_health_enabled": self._airborne_health_enabled,
        }

    def seed_external_background(self, frames_xyz: list[np.ndarray] | tuple[np.ndarray, ...]) -> dict:
        """Seed initial voxel background & candidate ground from explicit empty-field frames."""
        self.reset()
        self._background_mode = "MODE_A_EXTERNAL_BG"
        for frame_pts in frames_xyz:
            self.background.observe_bootstrap(frame_pts, auto_finalize=False)
            self._collect_ground_sample(frame_pts)
            if self._scene_far_bg is not None:
                self._scene_far_bg.observe_bootstrap(frame_pts)
        voxels = self.background.finalize_bootstrap(is_external=True, build_adjacency=False)
        self._finalize_ground()
        if self._scene_far_bg is not None:
            self._scene_far_bg.finalize(self.ground_model, is_external=True)
        return {
            "mode": self._background_mode,
            "bootstrap_frames": self.background.bootstrap_frames_observed,
            "background_voxels": voxels,
            "dilated_voxels": self.background.dilated_voxel_count,
            "ground": self.ground_model.to_dict(),
            "radiometry": self.radiometric_model.to_dict(),
        }

    def seed_static_map_background(
        self,
        map_points_xyz: np.ndarray,
        *,
        R_map_from_sensor: np.ndarray | None = None,
        R_sensor_from_map: np.ndarray | None = None,
        t_sensor_from_map: np.ndarray | None = None,
        tripod_height_m: float = 0.0,
        map_intensity: np.ndarray | None = None,
        min_forward_x_m: float = 4.0,
        min_range_m: float | None = None,
        max_range_m: float | None = None,
        chunk_size: int = 250_000,
    ) -> dict:
        """Mode M: seed external background & ground directly from a static 3D SLAM map.

        Transforms map coordinates into the sensor frame via either:
          * ``R_map_from_sensor`` + ``tripod_height_m`` (station-multiview convention
            ``p_map = p_sensor @ R_map_from_sensor.T + [0, 0, tripod_height_m]``), or
          * ``R_sensor_from_map`` and optional ``t_sensor_from_map``
            (``p_sensor = p_map @ R_sensor_from_map.T + t_sensor_from_map``), or
          * identity (if ``map_points_xyz`` is already in the sensor frame).
        """
        self.reset()
        self._background_mode = "MODE_M_STATIC_MAP"
        pts = np.asarray(map_points_xyz, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            voxels = self.background.finalize_bootstrap(is_external=True)
            self._finalize_ground()
            return {
                "mode": self._background_mode,
                "input_map_points": 0,
                "projected_points": 0,
                "background_voxels": voxels,
                "dilated_voxels": self.background.dilated_voxel_count,
                "ground": self.ground_model.to_dict(),
                "radiometry": self.radiometric_model.to_dict(),
            }

        xyz_map = pts[:, :3]
        raw_i = None
        if map_intensity is not None and len(map_intensity) == len(pts):
            raw_i = np.asarray(map_intensity, dtype=np.float32).reshape(-1)
        elif pts.shape[1] >= 4:
            raw_i = pts[:, 3].astype(np.float32, copy=False)

        r_lo = self.cfg.background.min_range_m if min_range_m is None else float(min_range_m)
        r_hi = self.cfg.background.max_range_m + 5.0 if max_range_m is None else float(max_range_m)

        if R_map_from_sensor is not None:
            R_ms = np.asarray(R_map_from_sensor, dtype=np.float64)
            if R_ms.shape != (3, 3):
                raise ValueError("R_map_from_sensor must be (3, 3)")
            R_sm = R_ms.T
            t_sm = -R_sm @ np.array([0.0, 0.0, float(tripod_height_m)], dtype=np.float64)
        elif R_sensor_from_map is not None:
            R_sm = np.asarray(R_sensor_from_map, dtype=np.float64)
            if R_sm.shape != (3, 3):
                raise ValueError("R_sensor_from_map must be (3, 3)")
            t_sm = (
                np.asarray(t_sensor_from_map, dtype=np.float64).reshape(3)
                if t_sensor_from_map is not None
                else np.zeros(3, dtype=np.float64)
            )
        else:
            R_sm = np.eye(3, dtype=np.float64)
            t_sm = (
                np.asarray(t_sensor_from_map, dtype=np.float64).reshape(3)
                if t_sensor_from_map is not None
                else np.array([0.0, 0.0, -float(tripod_height_m)], dtype=np.float64)
            )

        n_total = len(xyz_map)
        projected_total = 0
        c_sz = max(10_000, int(chunk_size))
        far_bg = self._scene_far_bg
        far_lo2 = (max(0.0, far_bg.min_range_m - 3.0) ** 2) if far_bg is not None else 0.0
        far_hi2 = ((far_bg.max_range_m + 5.0) ** 2) if far_bg is not None else 0.0
        for st in range(0, n_total, c_sz):
            en = min(n_total, st + c_sz)
            chunk = xyz_map[st:en]
            fin = np.isfinite(chunk).all(axis=1)
            if not np.any(fin):
                continue
            c_fin = chunk[fin]
            sensor_pts = c_fin @ R_sm.T + t_sm[None, :]
            r2 = np.einsum("ij,ij->i", sensor_pts, sensor_pts)
            fwd_ok = (sensor_pts[:, 0] > float(min_forward_x_m)) if math.isfinite(float(min_forward_x_m)) else None
            keep = (r2 >= r_lo * r_lo) & (r2 <= r_hi * r_hi)
            if fwd_ok is not None:
                keep = keep & fwd_ok
            if np.any(keep):
                kept_pts = sensor_pts[keep]
                projected_total += int(len(kept_pts))
                self.background.observe_bootstrap(kept_pts, auto_finalize=False)
                kept_i = raw_i[st:en][fin][keep] if raw_i is not None else None
                self._collect_ground_sample(kept_pts, intensity=kept_i)
            if far_bg is not None:
                f_keep = (r2 >= far_lo2) & (r2 <= far_hi2)
                if fwd_ok is not None:
                    f_keep = f_keep & fwd_ok
                if np.any(f_keep):
                    far_bg.observe_bootstrap(sensor_pts[f_keep])

        voxels = self.background.finalize_bootstrap(is_external=True, build_adjacency=False)
        self._finalize_ground()
        if far_bg is not None:
            far_bg.finalize(self.ground_model, is_external=True)
        return {
            "mode": self._background_mode,
            "input_map_points": int(n_total),
            "projected_points": int(projected_total),
            "background_voxels": voxels,
            "dilated_voxels": self.background.dilated_voxel_count,
            "ground": self.ground_model.to_dict(),
            "radiometry": self.radiometric_model.to_dict(),
        }

    def _current_anchors(self) -> list[CorridorAnchor]:
        # Order active tracks first so corridor_protect_3d protects points immediately
        # on the first anchor and skips redundant work on historical anchors.
        anchors: list[CorridorAnchor] = []
        rad = self.cfg.background.corridor_protect_radius_m
        pad = self.cfg.background.corridor_protect_end_pad_m
        for trk in self.tracker.active_tracks:
            p0, p1 = trk.measured_segment_m
            anchors.append(CorridorAnchor.from_endpoints(p0, p1, radius_m=rad, end_pad_m=pad))
        for trk in self.tracker.tentative_tracks:
            p0, p1 = trk.measured_segment_m
            anchors.append(CorridorAnchor.from_endpoints(p0, p1, radius_m=rad, end_pad_m=pad))
        for trk in self.tracker.lost_tracks:
            p0, p1 = trk.measured_segment_m
            anchors.append(CorridorAnchor.from_endpoints(p0, p1, radius_m=rad * 1.4, end_pad_m=pad + 1.5))
        anchors.extend(self._recent_anchors)
        return anchors

    def ingest_frame(
        self,
        frame_index: int,
        time_s: float,
        points_xyz: np.ndarray,
        *,
        intensity: np.ndarray | None = None,
        raw_point_indices: np.ndarray | None = None,
        point_time_offsets_s: np.ndarray | None = None,
        ego_pose: EgoPoseSample | None = None,
        ego_pose_buffer: EgoPoseBuffer | None = None,
        aircraft_velocity_sensor_mps: Sequence[float] | None = None,
        aircraft_angular_rate_sensor_radps: Sequence[float] | None = None,
        force_update: bool = False,
    ) -> dict | None:
        """Ingest one frame strictly causally (supports 3D XYZ or 4D XYZI); return tracking row on update ticks."""
        t0 = time.perf_counter()
        if self._start_frame is None:
            self._start_frame = int(frame_index)
        self._frames_ingested += 1
        ab_cfg = self.cfg.effective_airborne

        # Resolve frame-end ego pose strictly causally (explicit ego_pose or causal EgoPoseBuffer).
        resolved_ego_pose = ego_pose
        if not self.cfg.ego_motion.enabled:
            frame_ego_ok, frame_ego_status = False, EGO_STATUS_FIXED
            resolved_ego_pose = None
        elif resolved_ego_pose is not None:
            frame_ego_ok, frame_ego_status = validate_ego_pose_sample(
                resolved_ego_pose,
                max_sync_error_s=self.cfg.ego_motion.max_sync_error_s,
                max_pose_rms_m=self.cfg.ego_motion.max_pose_rms_m,
            )
        elif ego_pose_buffer is not None:
            interp_pose, interp_st = ego_pose_buffer.interpolate(
                float(time_s),
                max_query_time_s=float(time_s),
                max_interp_gap_s=ab_cfg.pose_buffer_max_interp_gap_s,
            )
            resolved_ego_pose = interp_pose
            frame_ego_ok = bool(interp_pose is not None and interp_st == EGO_STATUS_COMPENSATED)
            frame_ego_status = interp_st
        else:
            frame_ego_ok, frame_ego_status = False, EGO_STATUS_FIXED

        # Estimate causal ownship linear velocity & angular rate in current sensor frame for airborne avoidance.
        own_vel_sensor: np.ndarray | None = None
        if aircraft_velocity_sensor_mps is not None:
            v_arg = np.asarray(aircraft_velocity_sensor_mps, dtype=np.float64).reshape(3)
            if np.isfinite(v_arg).all():
                own_vel_sensor = v_arg
        elif frame_ego_ok and resolved_ego_pose is not None:
            if ego_pose_buffer is not None:
                own_vel_sensor = ego_pose_buffer.estimate_sensor_velocity_mps(
                    float(time_s),
                    max_query_time_s=float(time_s),
                )
            if (
                own_vel_sensor is None
                and self._last_verified_ego_pose is not None
                and self._last_verified_ego_time_s is not None
                and math.isfinite(float(time_s))
            ):
                dt_v = float(time_s) - self._last_verified_ego_time_s
                if 0.005 <= dt_v <= 0.50:
                    R_vc = np.asarray(resolved_ego_pose.rotation_world_from_sensor, dtype=np.float64)
                    t_vc = np.asarray(resolved_ego_pose.translation_world_m, dtype=np.float64)
                    t_vp = np.asarray(self._last_verified_ego_pose.translation_world_m, dtype=np.float64)
                    own_vel_sensor = R_vc.T @ ((t_vc - t_vp) / dt_v)

        own_omega_sensor: np.ndarray | None = None
        if aircraft_angular_rate_sensor_radps is not None:
            om_arg = np.asarray(aircraft_angular_rate_sensor_radps, dtype=np.float64).reshape(3)
            if np.isfinite(om_arg).all():
                own_omega_sensor = om_arg
        elif frame_ego_ok and resolved_ego_pose is not None:
            if ego_pose_buffer is not None:
                own_omega_sensor = ego_pose_buffer.estimate_sensor_angular_rate_radps(
                    float(time_s),
                    max_query_time_s=float(time_s),
                )
            if (
                own_omega_sensor is None
                and self._last_verified_ego_pose is not None
                and self._last_verified_ego_time_s is not None
                and math.isfinite(float(time_s))
            ):
                dt_v = float(time_s) - self._last_verified_ego_time_s
                if 0.005 <= dt_v <= 0.50:
                    R_vc = np.asarray(resolved_ego_pose.rotation_world_from_sensor, dtype=np.float64)
                    R_vp = np.asarray(self._last_verified_ego_pose.rotation_world_from_sensor, dtype=np.float64)
                    own_omega_sensor = _rotmat_to_rotvec(R_vp.T @ R_vc) / dt_v

        if frame_ego_ok and resolved_ego_pose is not None and math.isfinite(float(time_s)):
            self._last_verified_ego_pose = resolved_ego_pose
            self._last_verified_ego_time_s = float(time_s)
        else:
            self._last_verified_ego_pose = None
            self._last_verified_ego_time_s = None

        pts = np.asarray(points_xyz, dtype=np.float64)
        n_pts = len(pts) if pts.ndim == 2 else 0
        xyz = pts[:, :3] if (n_pts > 0 and pts.shape[1] >= 3) else np.empty((0, 3), dtype=np.float64)
        raw_xyz_for_health = xyz
        if intensity is not None and len(intensity) == len(xyz):
            raw_intensity_all = np.asarray(intensity, dtype=np.float32).reshape(-1)
        elif n_pts > 0 and pts.shape[1] >= 4:
            raw_intensity_all = pts[:, 3].astype(np.float32, copy=False)
        else:
            raw_intensity_all = None
        if raw_point_indices is None:
            raw_ids = np.arange(len(xyz), dtype=np.int64)
        else:
            raw_ids = np.asarray(raw_point_indices, dtype=np.int64)

        has_raw_offsets = (
            point_time_offsets_s is not None
            and self.cfg.deskew.packet_time_enabled
            and len(point_time_offsets_s) == len(xyz)
        )
        if has_raw_offsets:
            raw_offsets = np.asarray(point_time_offsets_s, dtype=np.float64)
            bad_off = ~np.isfinite(raw_offsets)
            if np.any(bad_off):
                raw_offsets = np.where(bad_off, 0.0, raw_offsets)
            raw_offsets = np.clip(raw_offsets, -0.20, 0.0)
        else:
            raw_offsets = np.zeros(len(xyz), dtype=np.float64)

        # G1: Intra-frame packet-level SE(3) deskew BEFORE buffering & inter-frame compensation.
        # Ground playground mode without ego_pose_buffer bypasses completely with zero mutation.
        intra_deskew_applied = False
        intra_deskew_status = INTRA_DESKEW_SKIPPED_NO_BUFFER
        if self.cfg.ego_motion.enabled and (self._open_air_mode or ego_pose_buffer is not None):
            if not ab_cfg.intra_frame_deskew_enabled:
                intra_deskew_status = INTRA_DESKEW_SKIPPED_DISABLED
            elif ego_pose_buffer is None:
                intra_deskew_status = INTRA_DESKEW_SKIPPED_NO_BUFFER
            elif not frame_ego_ok or resolved_ego_pose is None:
                intra_deskew_status = frame_ego_status
            elif not has_raw_offsets or len(xyz) == 0 or float(np.max(np.abs(raw_offsets))) <= 1e-7:
                intra_deskew_status = INTRA_DESKEW_SKIPPED_NO_OFFSETS
            else:
                # Pass caller's unclipped finite offsets when present so future-offset queries
                # are explicitly rejected instead of silently clipped.
                offsets_for_se3 = np.asarray(point_time_offsets_s, dtype=np.float64).reshape(-1)
                deskewed_xyz, intra_ok, intra_st, _ = undistort_frame_points_se3(
                    xyz,
                    offsets_for_se3,
                    float(time_s),
                    ego_pose_buffer,
                    ref_pose=resolved_ego_pose,
                    max_sync_error_s=self.cfg.ego_motion.max_sync_error_s,
                    max_pose_rms_m=self.cfg.ego_motion.max_pose_rms_m,
                    max_interp_gap_s=ab_cfg.pose_buffer_max_interp_gap_s,
                    max_offset_span_s=ab_cfg.intra_frame_max_offset_span_s,
                )
                intra_deskew_applied = bool(intra_ok)
                intra_deskew_status = intra_st
                if intra_ok:
                    xyz = deskewed_xyz
                    # Points are now rigidly mapped to frame-end t_end; residual intra-frame offset is 0.
                    raw_offsets = np.zeros(len(xyz), dtype=np.float64)

        step = self.cfg.window.update_step_frames
        is_update_tick = force_update or (
            self._last_update_frame is None
            or (frame_index - self._last_update_frame) >= step
        )

        # G2: Causal airborne BIT health monitor (open-air mode only; zero overhead in ground mode).
        health_report: dict | None = None
        if self._open_air_mode and self.health_monitor is not None:
            health_report = self.health_monitor.update(
                frame_index=int(frame_index),
                time_s=float(time_s),
                points_xyz=raw_xyz_for_health,
                ego_motion_status=frame_ego_status,
                ego_motion_compensated=bool(frame_ego_ok),
                intra_frame_ego_status=intra_deskew_status,
                intra_frame_ego_deskew_applied=intra_deskew_applied,
                pose_buffer_rollback=bool(ego_pose_buffer.last_rollback_detected) if ego_pose_buffer is not None else False,
            )
            if health_report["health_state"] == HEALTH_STATE_UNOBSERVABLE:
                # Fail-safe isolation: purge unverified/stale sliding-window & track state so
                # zero phantom locks survive across sync degradation, dropouts, or blinding clutter.
                had_active = bool(self.tracker.active_tracks)
                self._buffer.clear()
                self._scene_far_buffer.clear()
                self.tracker.active_tracks.clear()
                self.tracker.tentative_tracks.clear()
                self.tracker.lost_tracks.clear()
                self.tracker._primary_track_id = None
                self._last_update_ego_pose = None
                if is_update_tick:
                    self._last_update_frame = int(frame_index)
                    unobs_row: dict = {
                        "schema_version": PLAYGROUND_TRACKER_SCHEMA,
                        "frame": int(frame_index),
                        "time_s": round(float(time_s), 6) if math.isfinite(float(time_s)) else None,
                        "status": PLAYGROUND_STATUS_LOST if had_active else PLAYGROUND_STATUS_NO_TARGET,
                        "transition": "UNOBSERVABLE_FAULT_CLEAR" if had_active else "UNOBSERVABLE_FAULT",
                        "evidence_role": "UNKNOWN",
                        "geometry_class": None,
                        "identity_status": "NOT_EVALUATED",
                        "is_causal": True,
                        "active_track_count": 0,
                        "tracks": [],
                        "tentative_tracks": [],
                        "background_ready": self.background.ready,
                        "background_mode": self._background_mode,
                        "ground_status": self.ground_model.status,
                        "window_frames_requested": 0,
                        "window_frames_actual": 0,
                        "window_policy_reason": "UNOBSERVABLE_HEALTH_FAULT",
                        "window_start_frame": int(frame_index),
                        "window_end_frame": int(frame_index),
                        "window_span_s": 0.0,
                        "foreground_points": 0,
                        "online_static_cells": int(len(self.background.static_map.static_cells)),
                        "deskew_applied": False,
                        "deskew_eligible": False,
                        "deskew_velocity_mps": None,
                        "deskew_speed_perp_mps": None,
                        "deskew_axial_speed_mps": None,
                        "deskew_mode": None,
                        "deskew_window_frames": 0,
                        "deskew_rms_raw_vs_shifted": None,
                        "deskew_fallback_reason": "UNOBSERVABLE_HEALTH_FAULT",
                        "deskew_dt_anomalies": 0,
                        "ego_motion_status": frame_ego_status,
                        "ego_motion_compensated": False,
                        "intra_frame_ego_deskew_applied": bool(intra_deskew_applied),
                        "intra_frame_ego_status": intra_deskew_status,
                        "track_confidence": 0.0,
                        "length_confidence": 0.0,
                        "locked_length_m": None,
                        "raw_observed_span_m": None,
                        "length_change_diagnosis": None,
                        "length_constrained": False,
                        "length_radar_dropout_likely": False,
                        "measurement_time_s": None,
                        "system_health": health_report,
                        "processing_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                    if self._airborne_advisory_enabled:
                        unobs_row["avoidance_advisory"] = summarize_multi_wire_avoidance(
                            unobs_row,
                            aircraft_velocity_sensor_mps=own_vel_sensor,
                            aircraft_angular_rate_sensor_radps=own_omega_sensor,
                            system_health=health_report,
                            airborne_cfg=ab_cfg,
                        )
                    return unobs_row
                return None

        # Keep existing variable name `ego_pose` synchronized with `resolved_ego_pose` below.
        ego_pose = resolved_ego_pose

        # Self-bootstrap mode when no external background was seeded.
        if not self.background.ready:
            self.background.observe_bootstrap(xyz, auto_finalize=False)
            self._collect_ground_sample(xyz, intensity=raw_intensity_all)
            if self._scene_far_bg is not None:
                self._scene_far_bg.observe_bootstrap(xyz)
            if self.background.bootstrap_frames_observed >= self.cfg.background.bootstrap_frames:
                self.background.finalize_bootstrap(build_adjacency=False)
                self._finalize_ground()
                if self._scene_far_bg is not None:
                    self._scene_far_bg.finalize(self.ground_model, is_external=False)
            if is_update_tick:
                self._last_update_frame = int(frame_index)
                return {
                    "schema_version": PLAYGROUND_TRACKER_SCHEMA,
                    "frame": int(frame_index),
                    "time_s": round(float(time_s), 6),
                    "status": PLAYGROUND_STATUS_BOOTSTRAP,
                    "transition": "BOOTSTRAP",
                    "evidence_role": "UNKNOWN",
                    "geometry_class": None,
                    "identity_status": "NOT_EVALUATED",
                    "is_causal": True,
                    "bootstrap_progress": f"{self.background.bootstrap_frames_observed}/{self.cfg.background.bootstrap_frames}",
                    "background_ready": self.background.ready,
                    "ground_status": self.ground_model.status,
                    "window_frames_requested": 0,
                    "window_frames_actual": 0,
                    "window_policy_reason": "BOOTSTRAP",
                    "window_start_frame": int(frame_index),
                    "window_end_frame": int(frame_index),
                    "window_span_s": 0.0,
                    "foreground_points": 0,
                    "deskew_applied": False,
                    "deskew_eligible": False,
                    "deskew_velocity_mps": None,
                    "deskew_speed_perp_mps": None,
                    "deskew_axial_speed_mps": None,
                    "deskew_mode": None,
                    "deskew_window_frames": 0,
                    "deskew_rms_raw_vs_shifted": None,
                    "deskew_fallback_reason": "BOOTSTRAP",
                    "deskew_dt_anomalies": 0,
                    "ego_motion_status": frame_ego_status,
                    "ego_motion_compensated": False,
                    "intra_frame_ego_deskew_applied": bool(intra_deskew_applied),
                    "intra_frame_ego_status": intra_deskew_status,
                    "track_confidence": 0.0,
                    "length_confidence": 0.0,
                    "locked_length_m": None,
                    "raw_observed_span_m": None,
                    "length_change_diagnosis": None,
                    "length_constrained": False,
                    "length_radar_dropout_likely": False,
                    "measurement_time_s": None,
                    "processing_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            return None

        anchors = None if self._open_air_mode else self._current_anchors()
        is_locked = self.tracker.active is not None
        speed_mps = self.tracker.active.speed_mps if self.tracker.active is not None else 0.0
        fg_mask, bg_stats = self.background.filter_frame(
            xyz,
            frame_index=frame_index,
            anchors=anchors,
            is_locked=is_locked,
            track_speed_mps=speed_mps,
            allow_online_learning=(not self._open_air_mode),
        )
        fg_xyz = xyz[fg_mask]
        fg_raw_ids = raw_ids[fg_mask]
        fg_offsets = raw_offsets[fg_mask]
        fg_i_raw = None
        fg_i_norm = None
        if raw_intensity_all is not None:
            fg_i_sel = raw_intensity_all[fg_mask]
            if self.cfg.radiometry.enabled and len(fg_xyz) > 0:
                fg_i_norm, fg_i_raw = self.radiometric_model.normalize(fg_xyz, fg_i_sel)
            else:
                fg_i_raw = fg_i_sel
                fg_i_norm = fg_i_sel
        self._buffer.append(_BufferedForegroundFrame(
            frame_index=int(frame_index),
            time_s=float(time_s),
            xyz=fg_xyz,
            raw_point_indices=fg_raw_ids,
            point_time_offsets_s=fg_offsets,
            bg_stats=bg_stats,
            intensity_raw=fg_i_raw,
            intensity_norm=fg_i_norm,
            ego_pose=ego_pose if frame_ego_ok else None,
            ego_pose_status=frame_ego_status,
            intra_frame_ego_deskew_applied=bool(intra_deskew_applied),
            intra_frame_ego_status=intra_deskew_status,
        ))

        # Strictly read-only far-range foreground buffer for full-FOV moving objects (85-150 m).
        # Never mutates `self.background`, `self._buffer`, or any thin-wire pipeline input.
        if self._scene_far_bg is not None and self._scene_far_bg.ready and (not self._open_air_mode):
            far_mask = self._scene_far_bg.filter_frame(
                xyz,
                frame_index=frame_index,
                ground_model=self.ground_model,
                allow_online_learning=(self._background_mode != "MODE_M_STATIC_MAP"),
            )
            far_xyz = xyz[far_mask]
            far_raw_ids = raw_ids[far_mask]
            far_offsets = raw_offsets[far_mask]
            far_i_raw = None
            far_i_norm = None
            if raw_intensity_all is not None:
                far_i_sel = raw_intensity_all[far_mask]
                if self.cfg.radiometry.enabled and len(far_xyz) > 0:
                    far_i_norm, far_i_raw = self.radiometric_model.normalize(far_xyz, far_i_sel)
                else:
                    far_i_raw = far_i_sel
                    far_i_norm = far_i_sel
            self._scene_far_buffer.append(_BufferedForegroundFrame(
                frame_index=int(frame_index),
                time_s=float(time_s),
                xyz=far_xyz,
                raw_point_indices=far_raw_ids,
                point_time_offsets_s=far_offsets,
                bg_stats=bg_stats,
                intensity_raw=far_i_raw,
                intensity_norm=far_i_norm,
                ego_pose=ego_pose if frame_ego_ok else None,
                ego_pose_status=frame_ego_status,
                intra_frame_ego_deskew_applied=bool(intra_deskew_applied),
                intra_frame_ego_status=intra_deskew_status,
            ))

        if not is_update_tick:
            return None

        self._last_update_frame = int(frame_index)

        # If both previous update and current frame carry verified SE(3) ego poses,
        # rigidly carry prior tracker states into the current sensor frame so
        # platform pitch/roll/yaw/translation never corrupts association or velocity.
        if frame_ego_ok and ego_pose is not None:
            if self._last_update_ego_pose is not None:
                R_prev = np.asarray(self._last_update_ego_pose.rotation_world_from_sensor, dtype=np.float64)
                t_prev = np.asarray(self._last_update_ego_pose.translation_world_m, dtype=np.float64)
                R_curr = np.asarray(ego_pose.rotation_world_from_sensor, dtype=np.float64)
                t_curr = np.asarray(ego_pose.translation_world_m, dtype=np.float64)
                R_rel = R_curr.T @ R_prev
                t_rel = R_curr.T @ (t_prev - t_curr)
                self.tracker.apply_ego_pose_delta(R_rel, t_rel)
                if self._moving_obj_tracker is not None:
                    self._moving_obj_tracker.apply_ego_pose_delta(
                        R_rel,
                        t_rel,
                        ground_model=self.ground_model,
                    )
            self._last_update_ego_pose = ego_pose
        else:
            self._last_update_ego_pose = None

        # Enforce expiry BEFORE deskew eligibility & window selection so an expired
        # track does not stay on a deskewed corridor instead of entering relock.
        just_expired = self.tracker.enforce_direct_age(frame_index, time_s)
        active_track = self.tracker.active
        is_locked_now = active_track is not None
        speed_now = active_track.speed_mps if active_track is not None else 0.0
        active_range = active_track.center_range_m if active_track is not None else None

        elig = evaluate_deskew_eligibility(
            active_track,
            frame_index,
            self.cfg.deskew,
            tracking_cfg=self.cfg.tracking,
        )
        sched_speed = (
            elig.speed_perp_mps
            if (self.cfg.deskew.enabled and elig.speed_perp_mps is not None)
            else speed_now
        )
        relock_spec_peek = None if is_locked_now else self.tracker.relock_corridor_spec(frame_index, time_s)
        tent_peek_range = None
        if not is_locked_now and relock_spec_peek is None and self.tracker.tentative_tracks:
            far_min_t = float(self.cfg.window.static_far_range_m)
            far_max_t = float(getattr(self.cfg.window, "relock_far_max_range_m", 95.0))
            in_band = [
                float(t.center_range_m)
                for t in self.tracker.tentative_tracks
                if (frame_index - t.last_direct_frame) <= self.cfg.tracking.max_direct_age_frames
                and far_min_t <= float(t.center_range_m) <= far_max_t
            ]
            if in_band:
                tent_peek_range = max(in_band)
        win_req, window_policy_reason = select_dynamic_window_with_reason(
            self.cfg.window,
            is_locked=is_locked_now,
            speed_mps=sched_speed,
            range_m=active_range,
            fixed_window_frames=self.fixed_window_frames,
            deskew_active=elig.eligible,
            deskew_target_frames=elig.target_window_frames,
            deskew_policy_reason=elig.window_policy_reason,
            relock_range_m=relock_spec_peek["pred_range_m"] if relock_spec_peek is not None else None,
            tentative_range_m=tent_peek_range,
        )
        min_frame = frame_index - win_req + 1
        win_slices = [item for item in self._buffer if min_frame <= item.frame_index <= frame_index]


        ctx = _IngestFrameContext(
            frame_index=frame_index,
            time_s=time_s,
            t0=t0,
            xyz=xyz,
            raw_intensity_all=raw_intensity_all,
            raw_offsets=raw_offsets,
            ab_cfg=ab_cfg,
            active_range=active_range,
            active_track=active_track,
            ego_pose=ego_pose,
            elig=elig,
            frame_ego_ok=frame_ego_ok,
            frame_ego_status=frame_ego_status,
            health_report=health_report,
            intra_deskew_applied=intra_deskew_applied,
            intra_deskew_status=intra_deskew_status,
            just_expired=just_expired,
            own_omega_sensor=own_omega_sensor,
            own_vel_sensor=own_vel_sensor,
            win_req=win_req,
            win_slices=win_slices,
            window_policy_reason=window_policy_reason,
        )
        run_window_assembly_and_discovery(self, ctx)
        return run_semantics_and_finalize_row(self, ctx)
