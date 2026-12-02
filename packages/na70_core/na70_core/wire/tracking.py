"""Stage: multi-window line association, causal velocity wire tracker, and marks.

Core implementation split cleanly across internal modules (Stage S3):
  * ``multi_target.py``        - Hungarian MultiTargetTracker and dynamic window selector
  * ``length_lock.py``         - Causal inextensible rope-length lock and segment geometry
  * ``track_measurement.py``   - Direct measurement assimilation and holder axial velocity
  * ``track_serialization.py`` - Track record serialization and IMM forecast formatting

All public and internal symbols remain exported here for 100% compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import PlaygroundTrackingConfig, PlaygroundWindowConfig
from .imm_predictor import (
    IMMConfig,
    RigidWireIMMPredictor,
    estimate_holder_angular_rate,
)
from .length_lock import (
    LENGTH_DIAG_CLUTTER_ELONGATION,
    LENGTH_DIAG_COASTING_HOLD,
    LENGTH_DIAG_CONSISTENT,
    LENGTH_DIAG_DISABLED,
    LENGTH_DIAG_HOLDER_BOUND_RECAL,
    LENGTH_DIAG_INIT_CLEAN_REFINE,
    LENGTH_DIAG_INIT_FULL_REVEAL,
    LENGTH_DIAG_INITIALIZING,
    LENGTH_DIAG_LATE_FULL_REVEAL,
    LENGTH_DIAG_RADAR_PARTIAL_SHORT,
    _align_direction,
    _box_corners_from_endpoints,
    _canonical_unit,
    _segment_nearest_range,
    resolve_inextensible_length,
)
from .multi_target import (
    ROLE_EXPIRED,
    ROLE_MEASURED,
    ROLE_PREDICTED,
    SCHEMA_VERSION,
    STATE_COASTING,
    STATE_CONFIRMED,
    STATE_EXPIRED,
    STATE_TENTATIVE,
    TRACK_SCHEMA_VERSION,
    AssociationGates,
    MultiTargetTracker,
    TrackEntry,
    TrackGeometry,
    TrackOutput,
    _angle_deg,
    _box_corners,
    _unit,
    associate_candidate,
    bucket_outputs,
    select_dynamic_window_frames,
    select_dynamic_window_with_reason,
)
from .track_measurement import (
    apply_direct_measurement,
    extract_holder_centroids,
    update_holder_axial_velocity,
)
from .track_serialization import (
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
    PLAYGROUND_TRACKER_SCHEMA,
    build_track_record,
    forecast_for_track,
)


@dataclass
class PlaygroundTrackState:
    track_id: str
    filtered_center_m: np.ndarray
    velocity_mps: np.ndarray
    direction: np.ndarray
    span_m: float
    measured_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]]
    extrapolated_endpoints_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    center_range_m: float
    nearest_distance_m: float
    last_direct_frame: int
    last_direct_time_s: float
    last_update_frame: int
    last_update_time_s: float
    direct_hits: int = 1
    miss_count: int = 0
    confirmed: bool = False
    rms_orthogonal_m: float = 0.0
    p95_orthogonal_m: float = 0.0
    sag_amplitude_m: float | None = None
    coverage_fraction: float = 0.0
    largest_internal_gap_m: float = 0.0
    support_point_count: int = 0
    occupied_bins: int = 0
    linearity: float = 0.0
    holder_candidates: tuple[dict, ...] = ()
    outside_box_count: int = 0
    state_time_s: float | None = None
    last_direct_measurement_time_s: float | None = None
    kf_p_pp: float = 0.08
    kf_p_pv: float = 0.0
    kf_p_vv: float = 2.0
    raw_observed_span_m: float | None = None
    raw_observed_segment_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    locked_length_m: float | None = None
    length_confidence: float = 0.0
    track_confidence: float = 0.0
    length_change_diagnosis: str = LENGTH_DIAG_INITIALIZING
    length_constrained: bool = False
    length_radar_dropout_likely: bool = False
    length_consistent_hits: int = 1
    length_clean_grow_streak: int = 0
    length_clean_grow_samples: tuple[float, ...] = ()
    length_short_recal_streak: int = 0
    length_short_recal_samples: tuple[float, ...] = ()
    length_best_rms_m: float = 0.25
    length_peak_bins: int = 0
    length_peak_points: int = 0
    length_peak_holders: int = 0
    holder_axial_vel_mps: float = 0.0
    holder_axial_hits: int = 0
    last_holder_centroids_m: tuple[tuple[float, float, float], ...] = ()
    last_holder_time_s: float | None = None
    imm: RigidWireIMMPredictor | None = None
    omega_radps: float = 0.0
    accel_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    imm_mode_probs: tuple[float, float, float] = (0.4, 0.4, 0.2)
    conf95_perp_m: float | None = None
    conf95_axial_m: float | None = None
    conf95_endpoint_m: float | None = None
    curve_model: str = "STRAIGHT"
    catenary_sag_m: float = 0.0
    catenary_rms_m: float | None = None
    catenary_apex_m: tuple[float, float, float] | None = None
    catenary_coeffs: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.state_time_s is None:
            self.state_time_s = float(self.last_update_time_s)
        if self.last_direct_measurement_time_s is None:
            self.last_direct_measurement_time_s = float(self.last_direct_time_s)
        if self.raw_observed_span_m is None:
            self.raw_observed_span_m = float(self.span_m)
        if self.raw_observed_segment_m is None:
            self.raw_observed_segment_m = self.measured_segment_m
        if self.locked_length_m is None:
            self.locked_length_m = float(self.span_m)

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity_mps))


class CausalVelocityWireTracker:
    """Strictly causal multi-track Kalman/alpha-beta velocity tracker with hard direct-age expiry.

    Supports up to ``cfg.max_tracks`` concurrent active/tentative/lost tracks via
    Hungarian 1-to-1 association while keeping backward-compatible single-primary
    properties (``active``, ``tentative``, ``lost``) and output schema.

    Hard invariants:
      * Only accepts updates in non-decreasing frame order (no future leakage).
      * ``PREDICTED_RECENT`` never resets ``last_direct_frame`` or ``miss_count``.
      * When ``frame_index - last_direct_frame > max_direct_age_frames``, an
        active track MUST transition to ``LOST`` (display segment cleared).
      * Returning from ``LOST`` requires a fresh direct measurement passing
        relock geometry gates and emits ``transition = "REACQUIRED"``.
    """

    def __init__(
        self,
        cfg: PlaygroundTrackingConfig | None = None,
        *,
        nominal_fps: float = 10.0,
        min_vel_update_dt_s: float = 0.15,
        holder_axial_ema_alpha: float = 0.55,
        holder_axial_max_speed_mps: float = 2.5,
        holder_match_max_jump_m: float = 2.2,
        holder_axial_min_hits: int = 2,
    ):
        self.cfg = cfg or PlaygroundTrackingConfig()
        self.nominal_fps = float(nominal_fps)
        self.min_vel_update_dt_s = float(min_vel_update_dt_s)
        self.holder_axial_ema_alpha = float(holder_axial_ema_alpha)
        self.holder_axial_max_speed_mps = float(holder_axial_max_speed_mps)
        self.holder_match_max_jump_m = float(holder_match_max_jump_m)
        self.holder_axial_min_hits = int(holder_axial_min_hits)
        self.active_tracks: list[PlaygroundTrackState] = []
        self.tentative_tracks: list[PlaygroundTrackState] = []
        self.lost_tracks: list[PlaygroundTrackState] = []
        self._primary_track_id: str | None = None
        self.last_frame_seen: int | None = None
        self._next_id = 1
        self._imm_cfg = IMMConfig(
            enabled=bool(getattr(self.cfg, "use_imm_predictor", True)),
            static_vel_damp_rate=float(getattr(self.cfg, "imm_static_vel_damp_rate", 2.2)),
            cv_q_accel_mps2=float(getattr(self.cfg, "imm_cv_q_accel_mps2", 0.28)),
            singer_alpha_inv_s=float(getattr(self.cfg, "imm_singer_alpha_inv_s", 1.2)),
            singer_sigma_a_mps2=float(getattr(self.cfg, "imm_singer_sigma_a_mps2", 1.8)),
            max_speed_mps=float(self.cfg.max_speed_mps),
            max_vertical_speed_mps=float(getattr(self.cfg, "max_vertical_speed_mps", 0.45)),
            max_omega_radps=float(getattr(self.cfg, "imm_max_omega_radps", 1.8)),
            forecast_horizons_s=tuple(float(h) for h in getattr(self.cfg, "imm_forecast_horizons_s", (0.2, 0.5, 1.0))),
            mahalanobis_gate_sigma=float(getattr(self.cfg, "imm_mahalanobis_gate_sigma", 3.8)),
        )

    def apply_ego_pose_delta(self, R_dst_from_src: np.ndarray, t_dst_from_src: np.ndarray) -> None:
        """Transform stored track states from previous sensor frame into current sensor frame."""
        R = np.asarray(R_dst_from_src, dtype=np.float64)
        t = np.asarray(t_dst_from_src, dtype=np.float64)
        if R.shape != (3, 3) or t.shape != (3,):
            return

        def _xform_pt(p) -> tuple[float, float, float]:
            v = R @ np.asarray(p, dtype=np.float64) + t
            return (float(v[0]), float(v[1]), float(v[2]))

        for bucket in (self.active_tracks, self.tentative_tracks, self.lost_tracks):
            for trk in bucket:
                if trk.imm is not None:
                    trk.imm.apply_rigid_transform(R, t)
                    trk.accel_mps2 = tuple(float(v) for v in trk.imm.accel_mps2)
                trk.filtered_center_m = R @ trk.filtered_center_m + t
                trk.velocity_mps = R @ trk.velocity_mps
                d_rot = R @ trk.direction
                d_new = _canonical_unit(d_rot)
                if float(d_rot @ d_new) < 0.0:
                    trk.holder_axial_vel_mps = -float(trk.holder_axial_vel_mps)
                trk.direction = d_new
                p0, p1 = trk.measured_segment_m
                trk.measured_segment_m = (_xform_pt(p0), _xform_pt(p1))
                if trk.raw_observed_segment_m is not None:
                    rp0, rp1 = trk.raw_observed_segment_m
                    trk.raw_observed_segment_m = (_xform_pt(rp0), _xform_pt(rp1))
                if trk.extrapolated_endpoints_m is not None:
                    e0, e1 = trk.extrapolated_endpoints_m
                    trk.extrapolated_endpoints_m = (_xform_pt(e0), _xform_pt(e1))
                if trk.last_holder_centroids_m:
                    trk.last_holder_centroids_m = tuple(_xform_pt(hc) for hc in trk.last_holder_centroids_m)
                if trk.catenary_apex_m is not None:
                    trk.catenary_apex_m = _xform_pt(trk.catenary_apex_m)
                trk.center_range_m = float(np.linalg.norm(trk.filtered_center_m))

    def _pick_primary(self, tracks: list[PlaygroundTrackState]) -> PlaygroundTrackState | None:
        if not tracks:
            return None
        if self._primary_track_id is not None:
            for trk in tracks:
                if trk.track_id == self._primary_track_id:
                    return trk
        return max(
            tracks,
            key=lambda t: (
                t.direct_hits,
                round(float(t.track_confidence), 2),
                -round(float(t.rms_orthogonal_m), 3),
                t.span_m,
                -t.miss_count,
            ),
        )

    @property
    def active(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.active_tracks)

    @active.setter
    def active(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.active_tracks.clear()
        else:
            self.active_tracks = [value]
            self._primary_track_id = value.track_id

    @property
    def tentative(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.tentative_tracks)

    @tentative.setter
    def tentative(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.tentative_tracks.clear()
        else:
            self.tentative_tracks = [value]

    @property
    def lost(self) -> PlaygroundTrackState | None:
        return self._pick_primary(self.lost_tracks)

    @lost.setter
    def lost(self, value: PlaygroundTrackState | None) -> None:
        if value is None:
            self.lost_tracks.clear()
        else:
            self.lost_tracks = [value]

    def reset(self) -> None:
        self.active_tracks.clear()
        self.tentative_tracks.clear()
        self.lost_tracks.clear()
        self._primary_track_id = None
        self.last_frame_seen = None
        self._next_id = 1

    def _mint_id(self) -> str:
        tid = f"pw-{self._next_id:04d}"
        self._next_id += 1
        return tid

    def _safe_dt(self, now_frame: int, now_time_s: float, prev_frame: int, prev_time_s: float) -> float:
        df = now_frame - prev_frame
        if df <= 0:
            return 0.0
        dt_t = now_time_s - prev_time_s
        if np.isfinite(dt_t) and 0.01 <= dt_t <= max(2.0, df / self.nominal_fps * 3.0):
            return float(dt_t)
        return float(df) / self.nominal_fps

    def _safe_target_dt(self, track: PlaygroundTrackState, frame_index: int, target_time_s: float) -> float:
        """Compute time delta from ``track.state_time_s`` to ``target_time_s`` with rollback/jump guards."""
        base_t = track.state_time_s if track.state_time_s is not None else track.last_update_time_s
        dt_raw = float(target_time_s) - float(base_t)
        df = max(0, int(frame_index) - int(track.last_update_frame))
        fps = max(self.nominal_fps, 1e-6)
        max_dt = max(2.0, (float(df) / fps) * 3.0 + 1.5)
        if math.isfinite(dt_raw) and -1.0 <= dt_raw <= max_dt:
            return dt_raw
        return float(df) / fps

    def _clamp_velocity(self, v: np.ndarray) -> np.ndarray:
        speed = float(np.linalg.norm(v))
        if not np.isfinite(speed):
            return np.zeros(3, dtype=np.float64)
        if speed > self.cfg.max_speed_mps:
            return v * (self.cfg.max_speed_mps / speed)
        return v

    def predict_center(
        self,
        track: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> np.ndarray:
        t_tgt = float(time_s) if target_time_s is None else float(target_time_s)
        dt = self._safe_target_dt(track, frame_index, t_tgt)
        if dt == 0.0:
            return track.filtered_center_m.copy()
        if dt < 0.0:
            decay = 1.0
        else:
            far_grace = int(getattr(self.cfg, "far_velocity_decay_grace_misses", self.cfg.velocity_decay_grace_misses))
            far_rng = float(getattr(self.cfg, "far_coast_range_m", 60.0))
            grace = (
                max(int(self.cfg.velocity_decay_grace_misses), far_grace)
                if (math.isfinite(float(track.center_range_m)) and float(track.center_range_m) >= far_rng)
                else int(self.cfg.velocity_decay_grace_misses)
            )
            decay = (
                1.0
                if track.miss_count <= grace
                else max(0.0, 1.0 - self.cfg.velocity_decay_per_miss * (track.miss_count - grace))
            )
        if getattr(self.cfg, "use_imm_predictor", False) and track.imm is not None and dt > 0.0:
            x_p, _ = track.imm._predict_mean_readonly(dt * decay)
            return x_p[0:3].copy()
        return track.filtered_center_m + track.velocity_mps * (dt * decay)

    def predict_direction(
        self,
        track: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> np.ndarray:
        if getattr(self.cfg, "use_imm_predictor", False) and track.imm is not None:
            t_tgt = float(time_s) if target_time_s is None else float(target_time_s)
            dt = self._safe_target_dt(track, frame_index, t_tgt)
            if dt > 0.0:
                _, d_p = track.imm._predict_mean_readonly(dt)
                return _canonical_unit(d_p)
        return track.direction.copy()

    def enforce_direct_age(self, frame_index: int, time_s: float) -> bool:
        """Expire any active track whose direct observation age exceeds limit."""
        primary_before = self.active
        primary_expired = False
        kept_active: list[PlaygroundTrackState] = []
        for trk in self.active_tracks:
            age = frame_index - trk.last_direct_frame
            if age > self.cfg.max_direct_age_frames:
                self.lost_tracks.append(trk)
                if primary_before is not None and trk.track_id == primary_before.track_id:
                    primary_expired = True
            else:
                kept_active.append(trk)
        self.active_tracks = kept_active
        # Prune stale tentative & expired lost tracks cleanly.
        self.tentative_tracks = [
            t for t in self.tentative_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.max_direct_age_frames
        ]
        self.lost_tracks = [
            t for t in self.lost_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.relock_memory_frames
        ][-self.cfg.max_tracks:]
        return primary_expired

    def _corridor_for_track(
        self,
        trk: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> dict:
        pred_center = self.predict_center(trk, frame_index, time_s, target_time_s=target_time_s)
        pred_dir = self.predict_direction(trk, frame_index, time_s, target_time_s=target_time_s)
        pred_range = float(np.linalg.norm(pred_center))
        base_lat = max(self.cfg.local_corridor_radial_min_m, self.cfg.local_corridor_radial_per_m * pred_range)
        # Covariance-informed corridor expansion during high-uncertainty maneuvers (bounded)
        if getattr(self.cfg, "use_imm_predictor", False) and trk.conf95_perp_m is not None:
            base_lat = max(base_lat, min(2.8, float(trk.conf95_perp_m) * 0.95))
        gate_lat = base_lat + self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        gate_vert = self.cfg.local_corridor_vertical_m + self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        half_len = max(4.5, trk.span_m * 0.5 + self.cfg.local_corridor_end_pad_m)
        return {
            "track_id": trk.track_id,
            "center_m": pred_center,
            "direction": pred_dir,
            "gate_lat_m": float(gate_lat),
            "gate_vert_m": float(gate_vert),
            "half_len_m": float(half_len),
            "prev_span_m": float(trk.span_m),
            "miss_count": int(trk.miss_count),
        }

    def local_corridor_spec(
        self,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> dict | None:
        """Return orientation-free predicted search corridor for the primary active track."""
        trk = self.active
        if trk is None:
            return None
        return self._corridor_for_track(trk, frame_index, time_s, target_time_s=target_time_s)

    def all_local_corridor_specs(
        self,
        frame_index: int,
        time_s: float,
        *,
        target_time_s: float | None = None,
    ) -> list[dict]:
        """Return predicted search corridors for all active tracks."""
        return [
            self._corridor_for_track(trk, frame_index, time_s, target_time_s=target_time_s)
            for trk in self.active_tracks
        ]

    def _relock_spec_for_track(self, trk: PlaygroundTrackState, frame_index: int, time_s: float) -> dict | None:
        age = frame_index - trk.last_direct_frame
        if age > self.cfg.relock_memory_frames:
            return None
        dt = min(max(0.0, self._safe_target_dt(trk, frame_index, time_s)), 3.0)
        pred_center = trk.filtered_center_m + trk.velocity_mps * dt
        pred_range = float(np.linalg.norm(pred_center))
        gate = (
            max(self.cfg.relock_gate_min_m, self.cfg.relock_gate_per_m * pred_range)
            + self.cfg.relock_growth_per_s * (age / self.nominal_fps)
        )
        return {
            "track_id": trk.track_id,
            "center_m": pred_center,
            "pred_range_m": pred_range,
            "direction": trk.direction.copy(),
            "gate_m": float(gate),
            "prev_span_m": float(trk.span_m),
            "age_frames": int(age),
        }

    def relock_corridor_spec(self, frame_index: int, time_s: float) -> dict | None:
        """Return widened search envelope if a primary LOST track is still within relock memory."""
        trk = self.lost
        if trk is None:
            return None
        spec = self._relock_spec_for_track(trk, frame_index, time_s)
        if spec is None:
            self.lost_tracks = [t for t in self.lost_tracks if t.track_id != trk.track_id]
        return spec

    def _matches_track(self, trk: PlaygroundTrackState, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        meas_t = cand.get("measurement_time_s")
        target_t = float(meas_t) if (meas_t is not None and math.isfinite(float(meas_t))) else None
        pred_c = self.predict_center(trk, frame_index, time_s, target_time_s=target_t)
        pred_d = self.predict_direction(trk, frame_index, time_s, target_time_s=target_t)
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        diff = c_meas - pred_c
        # Decompose innovation into perpendicular (strict) vs axial (wire-aperture tolerant):
        # non-repetitive scan petals illuminate shifting sub-segments along a 1-D wire.
        along_jump = abs(float(diff @ pred_d))
        perp_jump = float(np.linalg.norm(diff - (diff @ pred_d) * pred_d))
        growth = self.cfg.local_gate_growth_per_miss_m * trk.miss_count
        max_perp = max(1.5, self.cfg.max_assoc_center_jump_m * 0.65) + growth
        max_along = self.cfg.max_assoc_center_jump_m + 0.35 * trk.span_m + growth
        if perp_jump > max_perp or along_jump > max_along:
            return False, float("inf")
        angle = min(_angle_deg(d_meas, pred_d), _angle_deg(d_meas, trk.direction))
        max_ang = self.cfg.max_assoc_angle_deg
        # Anti-crossover runner hijack guard (active ONLY when semantics.enabled=True and
        # an independently tracked pedestrian_runner is within runner_hijack_dist_m).
        if cand.get("_runner_hijack_guard_active"):
            max_ang = max_ang * 0.70
            p_wire_c = cand.get("semantic_p_wire")
            p_floor = float(cand.get("_runner_hijack_wire_prob_floor", 0.35))
            if p_wire_c is not None and float(p_wire_c) < p_floor:
                return False, float("inf")
        if angle > max_ang:
            return False, float("inf")
        if trk.span_m > 2.0 and cand["span_m"] < trk.span_m * self.cfg.tracking_min_span_ratio:
            return False, float("inf")
        score = (
            perp_jump / max(max_perp, 1e-6)
            + 0.25 * along_jump / max(max_along, 1e-6)
            + 0.5 * angle / max(self.cfg.max_assoc_angle_deg, 1e-6)
        )
        if getattr(self.cfg, "use_imm_predictor", False) and trk.imm is not None:
            t_tgt = float(time_s) if target_t is None else target_t
            dt_m = max(0.0, self._safe_target_dt(trk, frame_index, t_tgt))
            maha = trk.imm.mahalanobis_distance(c_meas, d_meas, dt_m)
            score = 0.75 * score + 0.25 * (maha / max(float(getattr(self.cfg, "imm_mahalanobis_gate_sigma", 3.8)), 1.0))
        if "semantic_p_wire" in cand and cand["semantic_p_wire"] is not None:
            w_sem = float(cand.get("_semantic_score_weight", 0.30))
            p_w = float(np.clip(cand["semantic_p_wire"], 0.0, 1.0))
            score = score * (1.0 + w_sem * (1.0 - p_w))
        return True, score

    def _matches_active(self, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        trk = self.active
        if trk is None:
            return False, float("inf")
        return self._matches_track(trk, cand, frame_index, time_s)

    def _matches_relock_track(self, trk: PlaygroundTrackState, cand: dict, spec: dict) -> tuple[bool, float]:
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        pred_c = spec["center_m"]
        dist_center = float(np.linalg.norm(c_meas - pred_c))
        if dist_center > spec["gate_m"] + self.cfg.relock_max_jump_m * 0.5:
            return False, float("inf")
        if abs(float(cand["center_range_m"]) - spec["pred_range_m"]) > self.cfg.relock_max_jump_m:
            return False, float("inf")
        cos = abs(float(d_meas @ trk.direction))
        if cos < self.cfg.relock_min_direction_cos:
            return False, float("inf")
        if cand["span_m"] < trk.span_m * self.cfg.relock_min_span_ratio:
            return False, float("inf")
        return True, dist_center

    def _matches_relock(self, cand: dict, spec: dict) -> tuple[bool, float]:
        trk = self.lost
        if trk is None:
            return False, float("inf")
        return self._matches_relock_track(trk, cand, spec)

    def _matches_tentative_track(self, trk: PlaygroundTrackState, cand: dict, frame_index: int, time_s: float) -> tuple[bool, float]:
        if frame_index - trk.last_direct_frame > self.cfg.max_direct_age_frames:
            return False, float("inf")
        c_meas = np.asarray(cand["center_m"], dtype=np.float64)
        d_meas = _canonical_unit(cand["direction"])
        jump = float(np.linalg.norm(c_meas - trk.filtered_center_m))
        angle = _angle_deg(d_meas, trk.direction)
        if jump <= self.cfg.max_assoc_center_jump_m * 1.3 and angle <= self.cfg.max_assoc_angle_deg * 1.25:
            return True, jump
        return False, float("inf")

    def _matches_tentative(self, cand: dict, frame_index: int, time_s: float) -> bool:
        trk = self.tentative
        if trk is None:
            return False
        ok, _ = self._matches_tentative_track(trk, cand, frame_index, time_s)
        return ok

    def _compute_track_confidence(
        self,
        *,
        direct_hits: int,
        rms: float,
        linearity: float,
        occupied_bins: int,
        coverage_fraction: float,
        length_confidence: float,
        prev_conf: float,
        length_diag: str,
    ) -> float:
        """Strictly causal [0, 1] lock confidence combining persistence, geometry, support, & length lock."""
        c_hits = 1.0 - math.exp(-float(max(direct_hits, 1)) / max(self.cfg.confidence_hits_tau, 0.5))
        c_geom = (
            0.65 * float(np.clip(1.0 - float(rms) / 0.30, 0.25, 1.0))
            + 0.35 * float(np.clip((float(linearity) - 0.80) / 0.16, 0.25, 1.0))
        )
        c_sup = (
            0.55 * float(np.clip(float(occupied_bins) / 8.0, 0.35, 1.0))
            + 0.45 * float(np.clip(float(coverage_fraction) / 0.65, 0.35, 1.0))
        )
        c_len = 0.40 + 0.60 * float(np.clip(length_confidence, 0.0, 1.0))
        inst = c_hits * (0.40 * c_geom + 0.25 * c_sup + 0.35 * c_len)
        if prev_conf > 0.0:
            if length_diag == LENGTH_DIAG_RADAR_PARTIAL_SHORT:
                inst = max(inst, prev_conf * 0.94)
            elif length_diag == LENGTH_DIAG_CLUTTER_ELONGATION:
                inst = max(inst * 0.96, prev_conf * 0.92)
            conf = 0.55 * inst + 0.45 * prev_conf
        else:
            conf = inst
        return float(np.clip(conf, 0.0, 0.999))

    _track_state_cls = PlaygroundTrackState

    def _resolve_inextensible_length(
        self,
        prev: PlaygroundTrackState,
        cand: dict,
        *,
        raw_seg: tuple[tuple[float, float, float], tuple[float, float, float]],
        d_aligned: np.ndarray,
        pred_center: np.ndarray,
    ) -> dict:
        return resolve_inextensible_length(
            self.cfg,
            prev,
            cand,
            raw_seg=raw_seg,
            d_aligned=d_aligned,
            pred_center=pred_center,
        )

    def _extract_holder_centroids(
        self,
        holders: tuple[dict, ...],
    ) -> tuple[tuple[float, float, float], ...]:
        return extract_holder_centroids(holders)

    def _update_holder_axial_velocity(
        self,
        prev: PlaygroundTrackState,
        cur_holders: tuple[tuple[float, float, float], ...],
        d_smooth: np.ndarray,
        meas_t: float,
        *,
        is_reacquire: bool = False,
    ) -> tuple[float, int, tuple[tuple[float, float, float], ...], float | None, bool, bool]:
        return update_holder_axial_velocity(
            self, prev, cur_holders, d_smooth, meas_t, is_reacquire=is_reacquire,
        )

    def _apply_direct_measurement(
        self,
        prev: PlaygroundTrackState | None,
        cand: dict,
        frame_index: int,
        time_s: float,
        *,
        is_reacquire: bool = False,
        up_vector: np.ndarray | None = None,
    ) -> PlaygroundTrackState:
        return apply_direct_measurement(
            self, prev, cand, frame_index, time_s, is_reacquire=is_reacquire, up_vector=up_vector,
        )

    def _build_record(
        self,
        *,
        frame_index: int,
        time_s: float,
        status: str,
        transition: str | None,
        track: PlaygroundTrackState | None,
        up_vector: np.ndarray | None,
        predicted_segment_m: tuple | None = None,
        forecast_segment_m: tuple | None = None,
        forecast_target_frame: int | None = None,
        forecast_multistep: list[dict] | None = None,
    ) -> dict:
        return build_track_record(
            self.cfg,
            frame_index=frame_index,
            time_s=time_s,
            status=status,
            transition=transition,
            track=track,
            up_vector=up_vector,
            predicted_segment_m=predicted_segment_m,
            forecast_segment_m=forecast_segment_m,
            forecast_target_frame=forecast_target_frame,
            forecast_multistep=forecast_multistep,
        )

    def _forecast_for_track(
        self,
        trk: PlaygroundTrackState,
        frame_index: int,
        time_s: float,
        forecast_step_frames: int,
    ) -> tuple[tuple | None, int | None, list[dict] | None]:
        return forecast_for_track(
            self.cfg, self.nominal_fps, trk, frame_index, time_s, forecast_step_frames,
        )

    def step(
        self,
        frame_index: int,
        time_s: float,
        candidates: list[dict] | tuple[dict, ...],
        *,
        up_vector: np.ndarray | None = None,
        forecast_step_frames: int = 5,
        just_expired_hint: bool = False,
    ) -> dict:
        """Advance multi-track state strictly causally by one detection window."""
        if self.last_frame_seen is not None and frame_index < self.last_frame_seen:
            raise ValueError(f"non-causal frame order: {frame_index} < {self.last_frame_seen}")
        self.last_frame_seen = int(frame_index)

        # Enforce hard direct-observation age ceiling BEFORE attempting update.
        just_expired = bool(just_expired_hint) or self.enforce_direct_age(frame_index, time_s)
        cand_list = list(candidates)
        used_cands: set[int] = set()
        active_records: dict[str, dict] = {}
        newly_expired_records: list[dict] = []

        # Step 1: One-to-one Hungarian association for all active confirmed tracks.
        if self.active_tracks and cand_list:
            n_t, n_c = len(self.active_tracks), len(cand_list)
            cost = np.full((n_t, n_c), 1e9, dtype=np.float64)
            for i, trk in enumerate(self.active_tracks):
                for j, cand in enumerate(cand_list):
                    ok, val = self._matches_track(trk, cand, frame_index, time_s)
                    if ok:
                        cost[i, j] = val
            rows_idx, cols_idx = linear_sum_assignment(cost)
            matched_active: dict[int, int] = {
                int(i): int(j) for i, j in zip(rows_idx, cols_idx) if cost[i, j] < 1e8
            }
        else:
            matched_active = {}

        next_active: list[PlaygroundTrackState] = []
        for i, trk in enumerate(self.active_tracks):
            if i in matched_active:
                j = matched_active[i]
                used_cands.add(j)
                updated = self._apply_direct_measurement(
                    trk, cand_list[j], frame_index, time_s, up_vector=up_vector
                )
                next_active.append(updated)
                fc_seg, fc_frame, fc_multi = self._forecast_for_track(updated, frame_index, time_s, forecast_step_frames)
                active_records[updated.track_id] = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_MEASURED, transition="TRACKING",
                    track=updated, up_vector=up_vector,
                    forecast_segment_m=fc_seg, forecast_target_frame=fc_frame,
                    forecast_multistep=fc_multi,
                )
            else:
                trk.miss_count += 1
                age = frame_index - trk.last_direct_frame
                if age > self.cfg.max_direct_age_frames:
                    self.lost_tracks.append(trk)
                    newly_expired_records.append(self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_LOST, transition="LOST",
                        track=trk, up_vector=up_vector,
                    ))
                else:
                    dt_coast = max(0.0, self._safe_target_dt(trk, frame_index, float(time_s)))
                    if getattr(self.cfg, "use_imm_predictor", False) and trk.imm is not None and dt_coast > 0.0:
                        c_before = trk.imm.center_m
                        trk.imm.predict_in_place(dt_coast, up_vector=up_vector)
                        pred_c = trk.imm.center_m
                        delta = pred_c - c_before
                        trk.filtered_center_m = pred_c
                        trk.velocity_mps = trk.imm.velocity_mps
                        trk.omega_radps = float(trk.imm.omega_radps)
                        trk.accel_mps2 = tuple(float(v) for v in trk.imm.accel_mps2)
                        trk.imm_mode_probs = trk.imm.mode_probs
                        d_coast = _align_direction(trk.imm.direction, trk.direction)
                        trk.direction = _canonical_unit(d_coast)
                        p0_prev = np.asarray(trk.measured_segment_m[0], dtype=np.float64)
                        p1_prev = np.asarray(trk.measured_segment_m[1], dtype=np.float64)
                        c_seg_new = 0.5 * (p0_prev + p1_prev) + delta
                        if float(d_coast @ (p1_prev - p0_prev)) < 0.0:
                            d_coast = -d_coast
                        half_l = 0.5 * max(0.2, float(trk.span_m))
                        p0 = c_seg_new - half_l * d_coast
                        p1 = c_seg_new + half_l * d_coast
                        fc_c = trk.imm.forecast_horizon(0.5, trk.span_m)
                        trk.conf95_perp_m = float(fc_c["conf95_perp_m"])
                        trk.conf95_axial_m = float(fc_c["conf95_axial_m"])
                        trk.conf95_endpoint_m = float(fc_c["conf95_endpoint_m"])
                    else:
                        pred_c = self.predict_center(trk, frame_index, time_s, target_time_s=float(time_s))
                        delta = pred_c - trk.filtered_center_m
                        trk.filtered_center_m = pred_c
                        p0 = np.asarray(trk.measured_segment_m[0], dtype=np.float64) + delta
                        p1 = np.asarray(trk.measured_segment_m[1], dtype=np.float64) + delta
                    trk.last_update_frame = int(frame_index)
                    trk.last_update_time_s = float(time_s)
                    trk.state_time_s = float(time_s)
                    pred_seg = (tuple(float(v) for v in p0), tuple(float(v) for v in p1))
                    trk.measured_segment_m = pred_seg
                    trk.track_confidence = float(
                        np.clip(trk.track_confidence * math.exp(-self.cfg.confidence_miss_decay), 0.05, 0.999)
                    )
                    trk.length_change_diagnosis = LENGTH_DIAG_COASTING_HOLD
                    trk.length_constrained = True
                    trk.length_radar_dropout_likely = True
                    next_active.append(trk)
                    fc_seg_c, fc_fr_c, fc_mu_c = self._forecast_for_track(trk, frame_index, time_s, forecast_step_frames)
                    active_records[trk.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_PREDICTED, transition="COASTING",
                        track=trk, up_vector=up_vector,
                        predicted_segment_m=pred_seg,
                        forecast_segment_m=fc_seg_c, forecast_target_frame=fc_fr_c,
                        forecast_multistep=fc_mu_c,
                    )
        self.active_tracks = next_active

        # Step 2: Controlled relock for recently LOST tracks using unmatched candidates.
        rem_idx = [j for j in range(len(cand_list)) if j not in used_cands]
        valid_lost_specs: list[tuple[int, PlaygroundTrackState, dict]] = []
        kept_lost: list[PlaygroundTrackState] = []
        for l_idx, trk in enumerate(self.lost_tracks):
            spec = self._relock_spec_for_track(trk, frame_index, time_s)
            if spec is not None:
                valid_lost_specs.append((len(kept_lost), trk, spec))
                kept_lost.append(trk)
        self.lost_tracks = kept_lost

        if valid_lost_specs and rem_idx and len(self.active_tracks) < self.cfg.max_tracks:
            cost_l = np.full((len(valid_lost_specs), len(rem_idx)), 1e9, dtype=np.float64)
            for ri, (_, trk, spec) in enumerate(valid_lost_specs):
                for ci, cj in enumerate(rem_idx):
                    ok, dist = self._matches_relock_track(trk, cand_list[cj], spec)
                    if ok:
                        cost_l[ri, ci] = dist
            r_l, c_l = linear_sum_assignment(cost_l)
            reacquired_ids: set[str] = set()
            for ri, ci in zip(r_l, c_l):
                if cost_l[ri, ci] >= 1e8 or len(self.active_tracks) >= self.cfg.max_tracks:
                    continue
                _, trk, _ = valid_lost_specs[int(ri)]
                cj = rem_idx[int(ci)]
                used_cands.add(cj)
                revived = self._apply_direct_measurement(
                    trk, cand_list[cj], frame_index, time_s, is_reacquire=True, up_vector=up_vector
                )
                revived.confirmed = True
                self.active_tracks.append(revived)
                reacquired_ids.add(revived.track_id)
                active_records[revived.track_id] = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_MEASURED, transition="REACQUIRED",
                    track=revived, up_vector=up_vector,
                )
            if reacquired_ids:
                self.lost_tracks = [t for t in self.lost_tracks if t.track_id not in reacquired_ids]

        # Step 3: Associate remaining candidates with TENTATIVE tracks via Hungarian assignment
        # so a transient clutter blob can never overwrite an emerging real wire.
        rem_idx = [j for j in range(len(cand_list)) if j not in used_cands]
        # Only spawn/promote tentative tracks when no active track is currently locked OR
        # multiple tracks are allowed and candidate is spatially separated from existing tracks.
        def _is_near_existing(cand: dict, pool: list[PlaygroundTrackState]) -> bool:
            cc = np.asarray(cand["center_m"], dtype=np.float64)
            cd = _canonical_unit(cand["direction"])
            for t in pool:
                diff = cc - t.filtered_center_m
                al = abs(float(diff @ t.direction))
                perp = float(np.linalg.norm(diff - float(diff @ t.direction) * t.direction))
                # Reject duplicate proposals belonging to the same wire corridor
                # (while preserving genuinely separated parallel wires >= 3.0 m apart).
                if abs(float(cd @ t.direction)) >= 0.85 and perp <= 2.8 and al <= max(4.5, 0.75 * t.span_m):
                    return True
                if float(np.linalg.norm(diff)) <= 2.5:
                    return True
            return False

        self.tentative_tracks = [
            t for t in self.tentative_tracks
            if (frame_index - t.last_direct_frame) <= self.cfg.max_direct_age_frames
        ]
        if self.tentative_tracks and rem_idx:
            cost_t = np.full((len(self.tentative_tracks), len(rem_idx)), 1e9, dtype=np.float64)
            for ti, trk in enumerate(self.tentative_tracks):
                for ci, cj in enumerate(rem_idx):
                    if _is_near_existing(cand_list[cj], self.active_tracks):
                        continue
                    ok, dist = self._matches_tentative_track(trk, cand_list[cj], frame_index, time_s)
                    if ok:
                        cost_t[ti, ci] = dist
            r_t, c_t = linear_sum_assignment(cost_t)
            matched_tent: dict[int, int] = {
                int(ti): rem_idx[int(ci)] for ti, ci in zip(r_t, c_t) if cost_t[ti, ci] < 1e8
            }
        else:
            matched_tent = {}

        next_tent: list[PlaygroundTrackState] = []
        partial_min_span = float(getattr(self.cfg, "tentative_partial_min_span_m", 5.0))
        partial_extra = int(getattr(self.cfg, "tentative_partial_extra_hits", 2))
        for ti, trk in enumerate(self.tentative_tracks):
            if ti in matched_tent:
                cj = matched_tent[ti]
                used_cands.add(cj)
                promoted = self._apply_direct_measurement(
                    trk, cand_list[cj], frame_index, time_s, up_vector=up_vector
                )
                # Causal full-reveal maturity guard: a 1-holder partial fragment (<5 m)
                # of a longer wire waits up to `partial_extra` extra hits while TENTATIVE
                # so the full physical wire span reveals before locking & confirming.
                # Dual-holder short ropes (e.g. 1125 3.45 m) and clean unheld wires confirm immediately.
                need_more_reveal = (
                    partial_extra > 0
                    and promoted.span_m < partial_min_span
                    and len(promoted.holder_candidates) == 1
                    and promoted.direct_hits < (self.cfg.confirm_hits + partial_extra)
                )
                if promoted.confirmed and (not need_more_reveal) and len(self.active_tracks) < self.cfg.max_tracks:
                    self.active_tracks.append(promoted)
                    active_records[promoted.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_MEASURED, transition="ACQUIRED",
                        track=promoted, up_vector=up_vector,
                    )
                else:
                    promoted.confirmed = False
                    next_tent.append(promoted)
            else:
                next_tent.append(trk)
        self.tentative_tracks = next_tent

        # Step 4: Spawn new tentative (or immediate active if confirm_hits<=1) tracks from remaining candidates.
        rem_cands = [
            cand_list[j] for j in range(len(cand_list))
            if j not in used_cands
            and not _is_near_existing(cand_list[j], self.active_tracks)
            and not _is_near_existing(cand_list[j], self.tentative_tracks)
        ]
        if rem_cands:
            def _rank(c: dict) -> float:
                n_h = len(c.get("holder_candidates") or ())
                h_bonus = 1.45 if n_h >= 2 else (1.15 if n_h == 1 else 1.0)
                rms_c = max(float(c["rms_orthogonal_m"]), 0.03)
                return float(c["occupied_bins"]) * float(c["span_m"]) * h_bonus / (rms_c ** 1.3)

            def _is_near_lost_relock(c: dict) -> bool:
                if not valid_lost_specs:
                    return False
                cc = np.asarray(c["center_m"], dtype=np.float64)
                for _, l_trk, l_spec in valid_lost_specs:
                    rad = float(l_spec["gate_m"]) + self.cfg.relock_max_jump_m + max(6.0, float(l_trk.span_m))
                    if float(np.linalg.norm(cc - l_spec["center_m"])) <= rad:
                        return True
                return False

            rem_cands.sort(key=_rank, reverse=True)
            for cand in rem_cands:
                if len(self.active_tracks) + len(self.tentative_tracks) >= self.cfg.max_tracks:
                    break
                if _is_near_existing(cand, self.active_tracks) or _is_near_existing(cand, self.tentative_tracks):
                    continue
                # When a lost track is awaiting controlled relock and no active track exists,
                # do not immediately hijack into a fresh tentative ID if the candidate lies
                # inside any lost track's relock envelope; allow spawning far-away wires.
                if not self.active_tracks and self.lost_tracks and _is_near_lost_relock(cand):
                    continue
                new_trk = self._apply_direct_measurement(
                    None, cand, frame_index, time_s, up_vector=up_vector
                )
                if new_trk.confirmed and len(self.active_tracks) < self.cfg.max_tracks:
                    self.active_tracks.append(new_trk)
                    active_records[new_trk.track_id] = self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_MEASURED, transition="ACQUIRED",
                        track=new_trk, up_vector=up_vector,
                    )
                else:
                    self.tentative_tracks.append(new_trk)

        # Build sorted multi-track payload for callers/UI while keeping primary row 100% compatible.
        multi_tracks_out = [active_records[tid] for tid in sorted(active_records)]

        primary_active = self.active
        if primary_active is not None and primary_active.track_id in active_records:
            prev_primary_id = self._primary_track_id
            candidate_row = active_records[primary_active.track_id]
            switched = prev_primary_id is not None and prev_primary_id != primary_active.track_id
            # Never silently hand off primary view from an expired track to a
            # secondary track that is currently COASTING (not directly measured),
            # whether the primary expired in enforce_direct_age() or in the loop.
            if switched and candidate_row["status"] != PLAYGROUND_STATUS_MEASURED and (newly_expired_records or just_expired):
                self._primary_track_id = None
                rec = (
                    dict(newly_expired_records[0])
                    if newly_expired_records
                    else self._build_record(
                        frame_index=frame_index, time_s=time_s,
                        status=PLAYGROUND_STATUS_LOST, transition="LOST",
                        track=self.lost, up_vector=up_vector,
                    )
                )
                rec["active_track_count"] = len(self.active_tracks)
                rec["tracks"] = multi_tracks_out
                return rec
            if prev_primary_id is None and candidate_row["status"] != PLAYGROUND_STATUS_MEASURED and self.lost is not None:
                rec = self._build_record(
                    frame_index=frame_index, time_s=time_s,
                    status=PLAYGROUND_STATUS_LOST, transition=None,
                    track=self.lost, up_vector=up_vector,
                )
                rec["active_track_count"] = len(self.active_tracks)
                rec["tracks"] = multi_tracks_out
                return rec
            self._primary_track_id = primary_active.track_id
            primary_row = dict(candidate_row)
            if (switched or prev_primary_id is None) and primary_row["status"] == PLAYGROUND_STATUS_MEASURED and primary_row.get("transition") == "TRACKING":
                primary_row["transition"] = "ACQUIRED"
            primary_row["active_track_count"] = len(self.active_tracks)
            primary_row["tracks"] = multi_tracks_out
            return primary_row

        if newly_expired_records:
            self._primary_track_id = None
            rec = dict(newly_expired_records[0])
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        primary_lost = self.lost
        if primary_lost is not None:
            rec = self._build_record(
                frame_index=frame_index, time_s=time_s,
                status=PLAYGROUND_STATUS_LOST, transition="LOST" if just_expired else None,
                track=primary_lost, up_vector=up_vector,
            )
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        primary_tent = self.tentative
        if primary_tent is not None and primary_tent.last_direct_frame == int(frame_index):
            rec = self._build_record(
                frame_index=frame_index, time_s=time_s,
                status=PLAYGROUND_STATUS_TENTATIVE, transition="TENTATIVE",
                track=primary_tent, up_vector=up_vector,
            )
            rec["active_track_count"] = 0
            rec["tracks"] = []
            return rec

        rec = self._build_record(
            frame_index=frame_index, time_s=time_s,
            status=PLAYGROUND_STATUS_NO_TARGET, transition=None,
            track=None, up_vector=up_vector,
        )
        rec["active_track_count"] = 0
        rec["tracks"] = []
        return rec
