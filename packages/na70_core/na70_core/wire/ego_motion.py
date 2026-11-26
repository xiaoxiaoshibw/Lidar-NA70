"""Strictly quality-gated SE(3) ego-motion compensation contract for mobile NA70 (P6).

Enforces the formal safety boundary from `Plan/NA70_细线识别统一开发计划_20261116.md`:
  - Never treats host-receive timestamps (Grade C) or uncalibrated extrinsics
    as valid hardware synchronization.
  - Only transforms causal past window frames into the current sensor frame
    when EVERY frame in the window carries an orthonormal pose whose time grade,
    extrinsic calibration flag, and error bounds pass configured thresholds.
  - Otherwise emits an explicit ``UNOBSERVABLE_*`` or ``FIXED_RADAR_ASSUMED``
    status without mutating raw sensor coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


EGO_STATUS_FIXED = "FIXED_RADAR_ASSUMED"
EGO_STATUS_COMPENSATED = "COMPENSATED_SE3"
EGO_STATUS_UNOBS_TIME = "UNOBSERVABLE_TIME_GRADE"
EGO_STATUS_UNOBS_EXTRINSIC = "UNOBSERVABLE_EXTRINSIC"
EGO_STATUS_UNOBS_BUDGET = "UNOBSERVABLE_ERROR_BUDGET"
EGO_STATUS_UNOBS_POSE = "UNOBSERVABLE_INVALID_POSE"
EGO_STATUS_UNOBS_PARTIAL = "UNOBSERVABLE_PARTIAL_WINDOW"

VALID_HARDWARE_TIME_GRADES = ("A", "HARDWARE_SYNC")


@dataclass(frozen=True)
class EgoPoseSample:
    """Sensor-to-world rigid pose sample with explicit quality provenance."""

    rotation_world_from_sensor: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    translation_world_m: tuple[float, float, float]
    time_grade: str = "C"
    extrinsic_calibrated: bool = False
    sync_error_bound_s: float | None = None
    pose_rms_m: float | None = None
    source: str = "UNKNOWN"

    @classmethod
    def from_matrix(
        cls,
        R_world_from_sensor: np.ndarray | Sequence[Sequence[float]],
        t_world_m: np.ndarray | Sequence[float],
        *,
        time_grade: str = "C",
        extrinsic_calibrated: bool = False,
        sync_error_bound_s: float | None = None,
        pose_rms_m: float | None = None,
        source: str = "UNKNOWN",
    ) -> "EgoPoseSample":
        R = np.asarray(R_world_from_sensor, dtype=np.float64)
        t = np.asarray(t_world_m, dtype=np.float64)
        if R.shape != (3, 3) or t.shape != (3,):
            raise ValueError("EgoPoseSample requires (3,3) rotation and (3,) translation")
        return cls(
            rotation_world_from_sensor=(
                (float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
                (float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
                (float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
            ),
            translation_world_m=(float(t[0]), float(t[1]), float(t[2])),
            time_grade=str(time_grade),
            extrinsic_calibrated=bool(extrinsic_calibrated),
            sync_error_bound_s=None if sync_error_bound_s is None else float(sync_error_bound_s),
            pose_rms_m=None if pose_rms_m is None else float(pose_rms_m),
            source=str(source),
        )


def validate_ego_pose_sample(
    pose: EgoPoseSample | None,
    *,
    max_sync_error_s: float = 0.005,
    max_pose_rms_m: float = 0.05,
) -> tuple[bool, str]:
    """Check whether a single EgoPoseSample satisfies P6 compensation gates."""
    if pose is None:
        return False, EGO_STATUS_FIXED
    if str(pose.time_grade).upper() not in VALID_HARDWARE_TIME_GRADES:
        return False, EGO_STATUS_UNOBS_TIME
    if not bool(pose.extrinsic_calibrated):
        return False, EGO_STATUS_UNOBS_EXTRINSIC
    if (
        pose.sync_error_bound_s is None
        or not math.isfinite(pose.sync_error_bound_s)
        or pose.sync_error_bound_s < 0.0
        or pose.sync_error_bound_s > float(max_sync_error_s)
    ):
        return False, EGO_STATUS_UNOBS_BUDGET
    if (
        pose.pose_rms_m is None
        or not math.isfinite(pose.pose_rms_m)
        or pose.pose_rms_m < 0.0
        or pose.pose_rms_m > float(max_pose_rms_m)
    ):
        return False, EGO_STATUS_UNOBS_BUDGET

    R = np.asarray(pose.rotation_world_from_sensor, dtype=np.float64)
    t = np.asarray(pose.translation_world_m, dtype=np.float64)
    if R.shape != (3, 3) or t.shape != (3,) or not (np.isfinite(R).all() and np.isfinite(t).all()):
        return False, EGO_STATUS_UNOBS_POSE
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-3 or abs(det_r - 1.0) > 1e-3:
        return False, EGO_STATUS_UNOBS_POSE
    return True, EGO_STATUS_COMPENSATED


def transform_points_between_poses(
    points_src: np.ndarray,
    pose_src: EgoPoseSample,
    pose_dst: EgoPoseSample,
) -> np.ndarray:
    """Rigidly map sensor-frame points from ``pose_src`` into ``pose_dst``.

    Computes ``p_dst = R_dst^T (R_src p_src + t_src - t_dst)`` into a newly
    allocated array (never mutates ``points_src``).
    """
    pts = np.asarray(points_src, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    R_src = np.asarray(pose_src.rotation_world_from_sensor, dtype=np.float64)
    t_src = np.asarray(pose_src.translation_world_m, dtype=np.float64)
    R_dst = np.asarray(pose_dst.rotation_world_from_sensor, dtype=np.float64)
    t_dst = np.asarray(pose_dst.translation_world_m, dtype=np.float64)
    R_rel = R_dst.T @ R_src
    t_rel = R_dst.T @ (t_src - t_dst)
    return pts[:, :3] @ R_rel.T + t_rel[None, :]
