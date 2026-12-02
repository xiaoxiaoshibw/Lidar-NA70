"""Causal airborne Built-In Test (BIT) health & fail-safe degradation monitor (G2).

Monitors frame cadence/stream dropouts, timestamp rollbacks/jumps, P6 ego-motion
synchronization/extrinsic integrity, intra-frame deskew health, and near-range
clutter/rain-fog blinding occlusion.

Hard safety invariant:
  Whenever ``health_state == HEALTH_STATE_UNOBSERVABLE``, downstream avoidance
  reporting MUST emit ``alert_level == "UNOBSERVABLE"`` and is strictly forbidden
  from claiming ``CLEAR``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import PlaygroundAirborneConfig
from .ego_motion import (
    EGO_STATUS_COMPENSATED,
    EGO_STATUS_FIXED,
    EGO_STATUS_UNOBS_BUDGET,
    EGO_STATUS_UNOBS_EXTRINSIC,
    EGO_STATUS_UNOBS_PARTIAL,
    EGO_STATUS_UNOBS_POSE,
    EGO_STATUS_UNOBS_TIME,
)

HEALTH_SCHEMA_VERSION = "na70-airborne-health-v1"
HEALTH_STATE_HEALTHY = "HEALTHY"
HEALTH_STATE_DEGRADED = "DEGRADED"
HEALTH_STATE_UNOBSERVABLE = "UNOBSERVABLE"

FAULT_FRAME_GAP_DEGRADED = "FRAME_GAP_DEGRADED"
FAULT_STREAM_DROPOUT = "FRAME_STREAM_DROPOUT"
FAULT_TIMESTAMP_NON_FINITE = "TIMESTAMP_NON_FINITE"
FAULT_TIMESTAMP_ROLLBACK = "TIMESTAMP_ROLLBACK"
FAULT_TIMESTAMP_JUMP = "TIMESTAMP_JUMP"
FAULT_EGO_TIME_GRADE_DEGRADED = "EGO_TIME_GRADE_DEGRADED"
FAULT_EGO_EXTRINSIC_INVALID = "EGO_EXTRINSIC_INVALID"
FAULT_EGO_ERROR_BUDGET_EXCEEDED = "EGO_ERROR_BUDGET_EXCEEDED"
FAULT_EGO_POSE_INVALID = "EGO_POSE_INVALID"
FAULT_EGO_POSE_MISSING = "EGO_POSE_MISSING"
FAULT_EGO_WINDOW_PARTIAL = "EGO_WINDOW_PARTIAL"
FAULT_INTRA_DESKEW_REJECTED = "INTRA_FRAME_DESKEW_REJECTED"
FAULT_POSE_BUFFER_ROLLBACK = "POSE_BUFFER_ROLLBACK"
FAULT_NEAR_CLUTTER_DEGRADED = "NEAR_RANGE_CLUTTER_DEGRADED"
FAULT_NEAR_RANGE_OCCLUSION = "NEAR_RANGE_RAIN_FOG_OCCLUSION"
FAULT_RECOVERY_STABILIZING = "RECOVERY_STABILIZING"


class AirborneHealthMonitor:
    """Strictly causal airborne sensor & perception BIT state machine."""

    def __init__(self, cfg: PlaygroundAirborneConfig | None = None):
        self.cfg = cfg or PlaygroundAirborneConfig()
        self._last_time_s: float | None = None
        self._last_frame_index: int | None = None
        self._healthy_streak: int = 0
        self._in_fault_recovery: bool = False
        self._frames_seen: int = 0
        self._unobservable_frames: int = 0
        self._degraded_frames: int = 0
        self._last_report: dict[str, Any] | None = None

    def reset(self) -> None:
        self._last_time_s = None
        self._last_frame_index = None
        self._healthy_streak = 0
        self._in_fault_recovery = False
        self._frames_seen = 0
        self._unobservable_frames = 0
        self._degraded_frames = 0
        self._last_report = None

    @property
    def last_report(self) -> dict[str, Any] | None:
        return self._last_report

    def update(
        self,
        *,
        frame_index: int,
        time_s: float,
        points_xyz: np.ndarray | None = None,
        ego_motion_status: str = EGO_STATUS_FIXED,
        ego_motion_compensated: bool = False,
        intra_frame_ego_status: str | None = None,
        intra_frame_ego_deskew_applied: bool = False,
        pose_buffer_rollback: bool = False,
    ) -> dict[str, Any]:
        """Evaluate causal BIT health for the current frame."""
        self._frames_seen += 1
        unobs_faults: list[str] = []
        deg_faults: list[str] = []

        t_ok = math.isfinite(float(time_s))
        dt_s: float | None = None
        if not t_ok:
            unobs_faults.append(FAULT_TIMESTAMP_NON_FINITE)
        else:
            t_cur = float(time_s)
            if self._last_time_s is not None:
                dt_s = t_cur - self._last_time_s
                if dt_s < -1e-6:
                    unobs_faults.append(FAULT_TIMESTAMP_ROLLBACK)
                elif dt_s > float(self.cfg.stream_dropout_s):
                    unobs_faults.append(FAULT_STREAM_DROPOUT)
                    if dt_s > float(self.cfg.max_time_jump_s):
                        deg_faults.append(FAULT_TIMESTAMP_JUMP)
                elif dt_s > float(self.cfg.max_frame_gap_s):
                    deg_faults.append(FAULT_FRAME_GAP_DEGRADED)
            # Only advance monotonic reference on non-rollback finite timestamps
            if self._last_time_s is None or t_cur >= self._last_time_s - 1e-6:
                self._last_time_s = t_cur

        self._last_frame_index = int(frame_index)

        if pose_buffer_rollback:
            unobs_faults.append(FAULT_POSE_BUFFER_ROLLBACK)

        ego_st = str(ego_motion_status or EGO_STATUS_FIXED)
        if ego_st == EGO_STATUS_UNOBS_TIME:
            unobs_faults.append(FAULT_EGO_TIME_GRADE_DEGRADED)
        elif ego_st == EGO_STATUS_UNOBS_EXTRINSIC:
            unobs_faults.append(FAULT_EGO_EXTRINSIC_INVALID)
        elif ego_st == EGO_STATUS_UNOBS_BUDGET:
            unobs_faults.append(FAULT_EGO_ERROR_BUDGET_EXCEEDED)
        elif ego_st == EGO_STATUS_UNOBS_POSE:
            unobs_faults.append(FAULT_EGO_POSE_INVALID)
        elif ego_st == EGO_STATUS_UNOBS_PARTIAL:
            if ego_motion_compensated:
                deg_faults.append(FAULT_EGO_WINDOW_PARTIAL)
            else:
                unobs_faults.append(FAULT_EGO_WINDOW_PARTIAL)
        elif ego_st == EGO_STATUS_FIXED and bool(self.cfg.require_verified_ego_pose):
            unobs_faults.append(FAULT_EGO_POSE_MISSING)

        if intra_frame_ego_status and str(intra_frame_ego_status).startswith("REJECTED_"):
            if ego_st == EGO_STATUS_COMPENSATED and ego_motion_compensated:
                deg_faults.append(FAULT_INTRA_DESKEW_REJECTED)
            else:
                unobs_faults.append(FAULT_INTRA_DESKEW_REJECTED)

        # Near-range clutter / rain-fog blinding occlusion inspection
        near_count = 0
        total_valid = 0
        near_ratio = 0.0
        if points_xyz is not None:
            pts = np.asarray(points_xyz, dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
                xyz = pts[:, :3]
                fin = np.isfinite(xyz).all(axis=1)
                if np.any(fin):
                    valid_xyz = xyz[fin]
                    r2 = np.einsum("ij,ij->i", valid_xyz, valid_xyz)
                    nonzero = r2 > 1e-6
                    total_valid = int(np.count_nonzero(nonzero))
                    if total_valid > 0:
                        near_r2 = float(self.cfg.near_clutter_range_m) ** 2
                        near_count = int(np.count_nonzero(nonzero & (r2 <= near_r2)))
                        near_ratio = float(near_count / total_valid)
                        if (
                            near_count >= int(self.cfg.near_clutter_unobservable_points)
                            and near_ratio >= float(self.cfg.near_clutter_unobservable_ratio)
                        ):
                            unobs_faults.append(FAULT_NEAR_RANGE_OCCLUSION)
                        elif near_count >= int(self.cfg.near_clutter_degraded_points):
                            deg_faults.append(FAULT_NEAR_CLUTTER_DEGRADED)

        if unobs_faults:
            state = HEALTH_STATE_UNOBSERVABLE
            self._healthy_streak = 0
            self._in_fault_recovery = True
            self._unobservable_frames += 1
        elif deg_faults:
            state = HEALTH_STATE_DEGRADED
            self._healthy_streak = 0
            self._degraded_frames += 1
        else:
            self._healthy_streak += 1
            if self._in_fault_recovery and self._healthy_streak < int(self.cfg.recovery_healthy_frames):
                state = HEALTH_STATE_DEGRADED
                deg_faults.append(FAULT_RECOVERY_STABILIZING)
                self._degraded_frames += 1
            else:
                self._in_fault_recovery = False
                state = HEALTH_STATE_HEALTHY

        fault_codes = list(dict.fromkeys(unobs_faults + deg_faults))
        report = {
            "schema_version": HEALTH_SCHEMA_VERSION,
            "health_state": state,
            "is_healthy": state == HEALTH_STATE_HEALTHY,
            "is_degraded": state == HEALTH_STATE_DEGRADED,
            "is_unobservable": state == HEALTH_STATE_UNOBSERVABLE,
            "clear_allowed": state != HEALTH_STATE_UNOBSERVABLE,
            "fault_codes": fault_codes,
            "unobservable_faults": unobs_faults,
            "degraded_faults": deg_faults,
            "frame_index": int(frame_index),
            "time_s": round(float(time_s), 6) if t_ok else None,
            "frame_dt_s": None if dt_s is None else round(float(dt_s), 4),
            "ego_motion_status": ego_st,
            "ego_motion_compensated": bool(ego_motion_compensated),
            "intra_frame_ego_status": intra_frame_ego_status,
            "intra_frame_ego_deskew_applied": bool(intra_frame_ego_deskew_applied),
            "near_clutter_points": int(near_count),
            "near_clutter_total_points": int(total_valid),
            "near_clutter_ratio": round(float(near_ratio), 4),
            "healthy_recovery_streak": int(self._healthy_streak),
            "frames_seen": int(self._frames_seen),
            "unobservable_frames": int(self._unobservable_frames),
            "degraded_frames": int(self._degraded_frames),
        }
        self._last_report = report
        return report
