"""Strictly quality-gated SE(3) ego-motion compensation contract for mobile NA70 (P6).

Enforces the formal safety boundary from `Plan/NA70_细线识别统一开发计划_20261116.md`:
  - Never treats host-receive timestamps (Grade C) or uncalibrated extrinsics
    as valid hardware synchronization.
  - Only transforms causal past window frames (or intra-frame packets via
    ``EgoPoseBuffer`` + ``undistort_frame_points_se3``) into the reference
    sensor frame when EVERY participating pose carries an orthonormal SE(3)
    transform whose time grade, extrinsic calibration flag, and error bounds
    pass configured thresholds.
  - Strictly causal: never extrapolates into the future or reads poses with
    timestamp > query/frame end time.
  - Otherwise emits an explicit ``UNOBSERVABLE_*`` / ``REJECTED_*`` /
    ``FIXED_RADAR_ASSUMED`` status without mutating raw sensor coordinates.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from ..native_accel import load_native_lib, try_undistort_se3_native


EGO_STATUS_FIXED = "FIXED_RADAR_ASSUMED"
EGO_STATUS_COMPENSATED = "COMPENSATED_SE3"
EGO_STATUS_UNOBS_TIME = "UNOBSERVABLE_TIME_GRADE"
EGO_STATUS_UNOBS_EXTRINSIC = "UNOBSERVABLE_EXTRINSIC"
EGO_STATUS_UNOBS_BUDGET = "UNOBSERVABLE_ERROR_BUDGET"
EGO_STATUS_UNOBS_POSE = "UNOBSERVABLE_INVALID_POSE"
EGO_STATUS_UNOBS_PARTIAL = "UNOBSERVABLE_PARTIAL_WINDOW"

# Intra-frame packet-level SE(3) deskew statuses
INTRA_DESKEW_APPLIED = "APPLIED_PACKET_SE3"
INTRA_DESKEW_SKIPPED_NO_BUFFER = "SKIPPED_NO_POSE_BUFFER"
INTRA_DESKEW_SKIPPED_NO_OFFSETS = "SKIPPED_ZERO_OFFSETS"
INTRA_DESKEW_SKIPPED_DISABLED = "SKIPPED_DISABLED"
INTRA_DESKEW_REJECTED_FUTURE = "REJECTED_FUTURE_TIME_QUERY"
INTRA_DESKEW_REJECTED_OUT_OF_RANGE = "REJECTED_POSE_OUT_OF_RANGE"
INTRA_DESKEW_REJECTED_GAP = "REJECTED_POSE_GAP_EXCEEDED"
INTRA_DESKEW_REJECTED_QUALITY = "REJECTED_POSE_QUALITY_GATE"
INTRA_DESKEW_REJECTED_OFFSET_SPAN = "REJECTED_OFFSET_SPAN_EXCEEDED"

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
    timestamp_s: float | None = None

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
        timestamp_s: float | None = None,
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
            timestamp_s=None if timestamp_s is None else float(timestamp_s),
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

    rot = pose.rotation_world_from_sensor
    trn = pose.translation_world_m
    if len(rot) != 3 or len(trn) != 3:
        return False, EGO_STATUS_UNOBS_POSE
    try:
        r00, r01, r02 = float(rot[0][0]), float(rot[0][1]), float(rot[0][2])
        r10, r11, r12 = float(rot[1][0]), float(rot[1][1]), float(rot[1][2])
        r20, r21, r22 = float(rot[2][0]), float(rot[2][1]), float(rot[2][2])
        tx, ty, tz = float(trn[0]), float(trn[1]), float(trn[2])
    except (TypeError, ValueError, IndexError):
        return False, EGO_STATUS_UNOBS_POSE
    if not (
        math.isfinite(r00) and math.isfinite(r01) and math.isfinite(r02)
        and math.isfinite(r10) and math.isfinite(r11) and math.isfinite(r12)
        and math.isfinite(r20) and math.isfinite(r21) and math.isfinite(r22)
        and math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)
    ):
        return False, EGO_STATUS_UNOBS_POSE
    # Exact Frobenius norm ||R^T R - I||_F and det(R) without allocating 3x3 NumPy arrays
    c00 = r00 * r00 + r10 * r10 + r20 * r20 - 1.0
    c11 = r01 * r01 + r11 * r11 + r21 * r21 - 1.0
    c22 = r02 * r02 + r12 * r12 + r22 * r22 - 1.0
    c01 = r00 * r01 + r10 * r11 + r20 * r21
    c02 = r00 * r02 + r10 * r12 + r20 * r22
    c12 = r01 * r02 + r11 * r12 + r21 * r22
    ortho_sq = c00 * c00 + c11 * c11 + c22 * c22 + 2.0 * (c01 * c01 + c02 * c02 + c12 * c12)
    det_r = (
        r00 * (r11 * r22 - r12 * r21)
        - r01 * (r10 * r22 - r12 * r20)
        + r02 * (r10 * r21 - r11 * r20)
    )
    if ortho_sq > 1e-6 or abs(det_r - 1.0) > 1e-3:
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


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) geodesic SLERP & causal high-rate pose buffer (G1)
# ---------------------------------------------------------------------------

def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Exact logarithm map ``log(R)`` from SO(3) to rotation vector ``theta * u``."""
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    skew = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    if theta < 1e-7:
        return 0.5 * skew
    if theta < math.pi - 1e-5:
        return (0.5 * theta / math.sin(theta)) * skew
    # Near pi: recover unit axis from symmetric part (R + I) / 2.
    diag = np.maximum(0.0, np.array([R[0, 0] + 1.0, R[1, 1] + 1.0, R[2, 2] + 1.0], dtype=np.float64) * 0.5)
    k = int(np.argmax(diag))
    axis = np.zeros(3, dtype=np.float64)
    axis[k] = math.sqrt(max(diag[k], 1e-12))
    for j in range(3):
        if j != k:
            axis[j] = (R[k, j] + R[j, k]) / (4.0 * axis[k])
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if float(np.dot(axis, skew)) < 0.0:
        axis = -axis
    return theta * axis


def _rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map ``exp([rv]_x)`` into SO(3)."""
    v = np.asarray(rv, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-7:
        t2 = theta * theta
        s = 1.0 - t2 / 6.0
        c = 0.5 - t2 / 24.0
    else:
        s = math.sin(theta) / theta
        c = (1.0 - math.cos(theta)) / (theta * theta)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    K = np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * K + c * (K @ K)


def slerp_rotations(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SO(3) SLERP: ``R(alpha) = R0 @ exp(alpha * log(R0^T R1))`` for ``alpha in [0, 1]``."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return np.asarray(R0, dtype=np.float64).copy()
    if a >= 1.0:
        return np.asarray(R1, dtype=np.float64).copy()
    R_a = np.asarray(R0, dtype=np.float64)
    R_b = np.asarray(R1, dtype=np.float64)
    rv = _rotmat_to_rotvec(R_a.T @ R_b)
    return R_a @ _rotvec_to_rotmat(a * rv)


@dataclass(frozen=True)
class _PoseBufferEntry:
    timestamp_s: float
    pose: EgoPoseSample
    R: np.ndarray
    t: np.ndarray
    valid: bool
    status: str


class EgoPoseBuffer:
    """Strictly causal bounded high-rate INS pose buffer with SO(3) SLERP + linear translation.

    Hard safety & causality invariants:
      1. Only accepts monotonically non-decreasing timestamps (rollbacks are explicitly
         rejected and flagged via ``last_rollback_detected``).
      2. Every entry retains its P6 validation outcome; interpolation between two bracketing
         poses succeeds ONLY if BOTH poses passed P6 gates AND their time gap does not exceed
         ``max_interp_gap_s``.
      3. Never extrapolates past the latest arrived pose (or past ``max_query_time_s`` when
         specified), guaranteeing strict prefix-truncation causality.
    """

    def __init__(
        self,
        *,
        max_samples: int = 2000,
        max_sync_error_s: float = 0.005,
        max_pose_rms_m: float = 0.05,
        max_interp_gap_s: float = 0.025,
    ):
        if int(max_samples) < 2:
            raise ValueError("max_samples must be >= 2")
        self.max_samples = int(max_samples)
        self.max_sync_error_s = float(max_sync_error_s)
        self.max_pose_rms_m = float(max_pose_rms_m)
        self.max_interp_gap_s = float(max_interp_gap_s)
        self._times: list[float] = []
        self._entries: list[_PoseBufferEntry] = []
        self.last_rollback_detected: bool = False
        self.rollback_count: int = 0

    def clear(self) -> None:
        self._times.clear()
        self._entries.clear()
        self.last_rollback_detected = False
        self.rollback_count = 0

    @property
    def sample_count(self) -> int:
        return len(self._entries)

    @property
    def earliest_time_s(self) -> float | None:
        return self._times[0] if self._times else None

    @property
    def latest_time_s(self) -> float | None:
        return self._times[-1] if self._times else None

    @property
    def latest_sample(self) -> EgoPoseSample | None:
        return self._entries[-1].pose if self._entries else None

    def push(self, timestamp_s: float, pose: EgoPoseSample) -> tuple[bool, str]:
        """Insert a new timestamped INS pose strictly causally."""
        t_val = float(timestamp_s)
        if not math.isfinite(t_val):
            return False, EGO_STATUS_UNOBS_POSE

        if self._times and t_val < self._times[-1] - 1e-9:
            self.last_rollback_detected = True
            self.rollback_count += 1
            return False, EGO_STATUS_UNOBS_TIME
        self.last_rollback_detected = False

        ok, status = validate_ego_pose_sample(
            pose,
            max_sync_error_s=self.max_sync_error_s,
            max_pose_rms_m=self.max_pose_rms_m,
        )
        R = np.asarray(pose.rotation_world_from_sensor, dtype=np.float64)
        t_vec = np.asarray(pose.translation_world_m, dtype=np.float64)
        stamped = (
            pose
            if pose.timestamp_s is not None and abs(pose.timestamp_s - t_val) <= 1e-9
            else EgoPoseSample(
                rotation_world_from_sensor=pose.rotation_world_from_sensor,
                translation_world_m=pose.translation_world_m,
                time_grade=pose.time_grade,
                extrinsic_calibrated=pose.extrinsic_calibrated,
                sync_error_bound_s=pose.sync_error_bound_s,
                pose_rms_m=pose.pose_rms_m,
                source=pose.source,
                timestamp_s=t_val,
            )
        )
        entry = _PoseBufferEntry(t_val, stamped, R, t_vec, bool(ok), status)

        if self._times and abs(t_val - self._times[-1]) <= 1e-9:
            # Replace identical-timestamp duplicate deterministically.
            self._times[-1] = t_val
            self._entries[-1] = entry
        else:
            self._times.append(t_val)
            self._entries.append(entry)
            if len(self._entries) > self.max_samples:
                excess = len(self._entries) - self.max_samples
                del self._times[:excess]
                del self._entries[:excess]
        return ok, status

    def _causal_limit_index(self, max_query_time_s: float | None) -> int:
        """Return count of entries with ``timestamp_s <= max_query_time_s``."""
        if max_query_time_s is None:
            return len(self._times)
        return bisect_right(self._times, float(max_query_time_s) + 1e-9)

    def _interpolate_raw(
        self,
        query_time_s: float,
        *,
        limit_n: int,
        gap_limit: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None, _PoseBufferEntry | None, _PoseBufferEntry | None, str]:
        q = float(query_time_s)
        if not math.isfinite(q):
            return None, None, None, None, EGO_STATUS_UNOBS_POSE
        if limit_n <= 0:
            return None, None, None, None, INTRA_DESKEW_REJECTED_OUT_OF_RANGE
        t_first = self._times[0]
        t_last = self._times[limit_n - 1]
        if q > t_last + 1e-9:
            return None, None, None, None, INTRA_DESKEW_REJECTED_FUTURE
        if q < t_first - 1e-9:
            return None, None, None, None, INTRA_DESKEW_REJECTED_OUT_OF_RANGE

        idx_hi = bisect_right(self._times, q, 0, limit_n)
        # Exact match on the left neighbor
        if idx_hi > 0 and abs(self._times[idx_hi - 1] - q) <= 1e-9:
            e = self._entries[idx_hi - 1]
            if not e.valid:
                return None, None, e, e, e.status
            return e.R.copy(), e.t.copy(), e, e, EGO_STATUS_COMPENSATED
        # Exact match on right neighbor (possible when q is within 1e-9 below t_first or t_last)
        if idx_hi < limit_n and abs(self._times[idx_hi] - q) <= 1e-9:
            e = self._entries[idx_hi]
            if not e.valid:
                return None, None, e, e, e.status
            return e.R.copy(), e.t.copy(), e, e, EGO_STATUS_COMPENSATED

        if idx_hi <= 0 or idx_hi >= limit_n:
            return None, None, None, None, INTRA_DESKEW_REJECTED_OUT_OF_RANGE

        e0 = self._entries[idx_hi - 1]
        e1 = self._entries[idx_hi]
        if not e0.valid:
            return None, None, e0, e1, e0.status
        if not e1.valid:
            return None, None, e0, e1, e1.status
        dt = e1.timestamp_s - e0.timestamp_s
        if dt <= 0.0 or dt > gap_limit + 1e-12:
            return None, None, e0, e1, INTRA_DESKEW_REJECTED_GAP

        alpha = (q - e0.timestamp_s) / dt
        R_q = slerp_rotations(e0.R, e1.R, alpha)
        t_q = (1.0 - alpha) * e0.t + alpha * e1.t
        return R_q, t_q, e0, e1, EGO_STATUS_COMPENSATED

    def interpolate(
        self,
        query_time_s: float,
        *,
        max_query_time_s: float | None = None,
        max_interp_gap_s: float | None = None,
    ) -> tuple[EgoPoseSample | None, str]:
        """Strictly causal SO(3) SLERP + linear translation interpolation at ``query_time_s``."""
        q = float(query_time_s)
        if not math.isfinite(q):
            return None, EGO_STATUS_UNOBS_POSE
        if max_query_time_s is not None and q > float(max_query_time_s) + 1e-9:
            return None, INTRA_DESKEW_REJECTED_FUTURE
        limit_n = self._causal_limit_index(max_query_time_s)
        gap_lim = self.max_interp_gap_s if max_interp_gap_s is None else float(max_interp_gap_s)
        R_q, t_q, e0, e1, status = self._interpolate_raw(q, limit_n=limit_n, gap_limit=gap_lim)
        if R_q is None or t_q is None or e0 is None or e1 is None:
            return None, status
        sync_b = max(
            e0.pose.sync_error_bound_s or 0.0,
            e1.pose.sync_error_bound_s or 0.0,
        )
        rms_b = max(
            e0.pose.pose_rms_m or 0.0,
            e1.pose.pose_rms_m or 0.0,
        )
        pose_out = EgoPoseSample.from_matrix(
            R_q,
            t_q,
            time_grade="A",
            extrinsic_calibrated=True,
            sync_error_bound_s=sync_b,
            pose_rms_m=rms_b,
            source=e0.pose.source if e0 is e1 else f"SLERP({e0.pose.source})",
            timestamp_s=q,
        )
        return pose_out, EGO_STATUS_COMPENSATED

    def interpolate_batch(
        self,
        query_times_s: np.ndarray,
        *,
        max_query_time_s: float | None = None,
        max_interp_gap_s: float | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, bool, str]:
        """Vectorized batch-interpolation ``(R_batch, t_batch, ok, status)`` strictly causally.

        Rejects the entire batch on the first future query, gap violation, or P6
        quality failure so partial corrupted clouds are never silently produced.
        """
        qt = np.asarray(query_times_s, dtype=np.float64).reshape(-1)
        m = len(qt)
        if m == 0:
            return np.empty((0, 3, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), True, EGO_STATUS_COMPENSATED
        if not np.isfinite(qt).all():
            return None, None, False, EGO_STATUS_UNOBS_POSE
        if max_query_time_s is not None and float(qt.max()) > float(max_query_time_s) + 1e-9:
            return None, None, False, INTRA_DESKEW_REJECTED_FUTURE
        limit_n = self._causal_limit_index(max_query_time_s)
        if limit_n <= 0:
            return None, None, False, INTRA_DESKEW_REJECTED_OUT_OF_RANGE
        if float(qt.max()) > self._times[limit_n - 1] + 1e-9:
            return None, None, False, INTRA_DESKEW_REJECTED_FUTURE
        if float(qt.min()) < self._times[0] - 1e-9:
            return None, None, False, INTRA_DESKEW_REJECTED_OUT_OF_RANGE

        gap_lim = self.max_interp_gap_s if max_interp_gap_s is None else float(max_interp_gap_s)
        times_arr = np.asarray(self._times[:limit_n], dtype=np.float64)
        idx_hi = np.searchsorted(times_arr, qt, side="right")
        # Clamp boundary queries within 1e-9 of endpoints
        idx_lo = np.clip(idx_hi - 1, 0, limit_n - 1)
        idx_hi_c = np.clip(idx_hi, 0, limit_n - 1)
        # Snap exact right-neighbor hits (within 1e-9 of times_arr[idx_hi_c])
        exact_lo = np.abs(times_arr[idx_lo] - qt) <= 1e-9
        exact_hi = (~exact_lo) & (np.abs(times_arr[idx_hi_c] - qt) <= 1e-9)
        idx_lo = np.where(exact_hi, idx_hi_c, idx_lo)
        idx_hi_c = np.where(exact_lo, idx_lo, idx_hi_c)

        # Validate every participating bracketing entry & gap strictly
        used_indices = np.unique(np.concatenate([idx_lo, idx_hi_c]))
        for ui in used_indices.tolist():
            e_u = self._entries[ui]
            if not e_u.valid:
                return None, None, False, e_u.status
        dt_arr = times_arr[idx_hi_c] - times_arr[idx_lo]
        non_exact = idx_lo != idx_hi_c
        if np.any(non_exact):
            if np.any((dt_arr[non_exact] <= 0.0) | (dt_arr[non_exact] > gap_lim + 1e-12)):
                return None, None, False, INTRA_DESKEW_REJECTED_GAP

        # Gather R0, R1, t0, t1 in contiguous arrays and execute vectorized SO(3) geodesic SLERP
        R0 = np.stack([self._entries[i].R for i in idx_lo.tolist()], axis=0)
        t0 = np.stack([self._entries[i].t for i in idx_lo.tolist()], axis=0)
        if not np.any(non_exact):
            return R0, t0, True, EGO_STATUS_COMPENSATED

        R1 = np.stack([self._entries[i].R for i in idx_hi_c.tolist()], axis=0)
        t1 = np.stack([self._entries[i].t for i in idx_hi_c.tolist()], axis=0)
        alpha = np.where(non_exact, (qt - times_arr[idx_lo]) / np.where(non_exact, dt_arr, 1.0), 0.0)
        alpha = np.clip(alpha, 0.0, 1.0)
        t_out = (1.0 - alpha)[:, None] * t0 + alpha[:, None] * t1

        # Vectorized log(R0^T @ R1) -> scaled rotvec -> Rodrigues exp
        R_rel = np.einsum("nji,njk->nik", R0, R1)
        tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
        cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
        theta = np.arccos(cos_th)
        skew = np.column_stack([
            R_rel[:, 2, 1] - R_rel[:, 1, 2],
            R_rel[:, 0, 2] - R_rel[:, 2, 0],
            R_rel[:, 1, 0] - R_rel[:, 0, 1],
        ])
        near_pi = theta >= (math.pi - 1e-5)
        small = theta < 1e-7
        safe_sin = np.where(small | near_pi, 1.0, np.sin(theta))
        scale_log = np.where(small, 0.5, 0.5 * theta / safe_sin)
        rv = skew * scale_log[:, None]
        if np.any(near_pi):
            for idx_p in np.flatnonzero(near_pi).tolist():
                rv[idx_p] = _rotmat_to_rotvec(R_rel[idx_p])

        rv_a = rv * alpha[:, None]
        ang = np.linalg.norm(rv_a, axis=1)
        ang_small = ang < 1e-7
        ang_safe = np.where(ang_small, 1.0, ang)
        ang2 = ang * ang
        s_fac = np.where(ang_small, 1.0 - ang2 / 6.0, np.sin(ang_safe) / ang_safe)
        c_fac = np.where(ang_small, 0.5 - ang2 / 24.0, (1.0 - np.cos(ang_safe)) / (ang_safe * ang_safe))

        vx, vy, vz = rv_a[:, 0], rv_a[:, 1], rv_a[:, 2]
        K = np.zeros((m, 3, 3), dtype=np.float64)
        K[:, 0, 1] = -vz
        K[:, 0, 2] = vy
        K[:, 1, 0] = vz
        K[:, 1, 2] = -vx
        K[:, 2, 0] = -vy
        K[:, 2, 1] = vx
        K2 = np.einsum("nij,njk->nik", K, K)
        R_step = np.eye(3, dtype=np.float64)[None, :, :] + s_fac[:, None, None] * K + c_fac[:, None, None] * K2
        R_out = np.einsum("nij,njk->nik", R0, R_step)
        return R_out, t_out, True, EGO_STATUS_COMPENSATED

    def extract_causal_window_arrays(
        self,
        t_min_s: float,
        t_max_s: float,
        *,
        max_query_time_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Extract contiguous causal bracketing pose slice if all bracketing entries pass P6.

        Returns ``None`` if any entry in the bracketing window failed P6 validation or
        bounds are violated so the caller can fall back to the exact per-query diagnostic path.
        """
        limit_n = self._causal_limit_index(max_query_time_s)
        if limit_n <= 0:
            return None
        if float(t_max_s) > self._times[limit_n - 1] + 1e-9 or float(t_min_s) < self._times[0] - 1e-9:
            return None
        i0 = max(0, bisect_right(self._times, float(t_min_s), 0, limit_n) - 1)
        if i0 > 0 and abs(self._times[i0 - 1] - float(t_min_s)) <= 1e-9:
            i0 -= 1
        i1 = min(limit_n - 1, bisect_right(self._times, float(t_max_s), 0, limit_n))
        for k in range(i0, i1 + 1):
            if not self._entries[k].valid:
                return None
        p_times = np.asarray(self._times[i0 : i1 + 1], dtype=np.float64)
        p_R = np.stack([self._entries[k].R for k in range(i0, i1 + 1)], axis=0)
        p_t = np.stack([self._entries[k].t for k in range(i0, i1 + 1)], axis=0)
        return p_times, p_R, p_t

    def estimate_sensor_velocity_mps(
        self,
        query_time_s: float,
        *,
        lookback_s: float = 0.05,
        max_query_time_s: float | None = None,
    ) -> np.ndarray | None:
        """Strictly causal ownship linear velocity in the sensor frame at ``query_time_s``."""
        cutoff = float(query_time_s) if max_query_time_s is None else min(float(query_time_s), float(max_query_time_s))
        p_now, st_now = self.interpolate(query_time_s, max_query_time_s=cutoff)
        if p_now is None or st_now != EGO_STATUS_COMPENSATED:
            return None
        lb = max(0.005, float(lookback_s))
        t_prev = max(self._times[0] if self._times else query_time_s, float(query_time_s) - lb)
        dt = float(query_time_s) - t_prev
        if dt < 1e-4:
            return None
        p_prev, st_prev = self.interpolate(t_prev, max_query_time_s=cutoff)
        if p_prev is None or st_prev != EGO_STATUS_COMPENSATED:
            return None
        t_now = np.asarray(p_now.translation_world_m, dtype=np.float64)
        t_old = np.asarray(p_prev.translation_world_m, dtype=np.float64)
        R_now = np.asarray(p_now.rotation_world_from_sensor, dtype=np.float64)
        v_world = (t_now - t_old) / dt
        return R_now.T @ v_world

    def estimate_sensor_angular_rate_radps(
        self,
        query_time_s: float,
        *,
        lookback_s: float = 0.05,
        max_query_time_s: float | None = None,
    ) -> np.ndarray | None:
        """Strictly causal ownship angular rate (rad/s) in the sensor frame at ``query_time_s``."""
        cutoff = float(query_time_s) if max_query_time_s is None else min(float(query_time_s), float(max_query_time_s))
        p_now, st_now = self.interpolate(query_time_s, max_query_time_s=cutoff)
        if p_now is None or st_now != EGO_STATUS_COMPENSATED:
            return None
        lb = max(0.005, float(lookback_s))
        t_prev = max(self._times[0] if self._times else query_time_s, float(query_time_s) - lb)
        dt = float(query_time_s) - t_prev
        if dt < 1e-4:
            return None
        p_prev, st_prev = self.interpolate(t_prev, max_query_time_s=cutoff)
        if p_prev is None or st_prev != EGO_STATUS_COMPENSATED:
            return None
        R_now = np.asarray(p_now.rotation_world_from_sensor, dtype=np.float64)
        R_old = np.asarray(p_prev.rotation_world_from_sensor, dtype=np.float64)
        # R_old^T @ R_now = exp(omega * dt) in body/sensor frame
        return _rotmat_to_rotvec(R_old.T @ R_now) / dt


def undistort_frame_points_se3(
    points_xyz: np.ndarray,
    point_time_offsets_s: np.ndarray | None,
    frame_time_s: float,
    pose_buffer: EgoPoseBuffer | None,
    *,
    ref_pose: EgoPoseSample | None = None,
    max_sync_error_s: float = 0.005,
    max_pose_rms_m: float = 0.05,
    max_interp_gap_s: float | None = None,
    max_offset_span_s: float = 0.20,
) -> tuple[np.ndarray, bool, str, EgoPoseSample | None]:
    """Rigidly deskew intra-frame NA70 packet points into the frame-end sensor frame.

    Computes ``p_Lr = T_WL(t_end)^-1 * T_WL(t_k) * p_Lk`` where ``t_k = frame_time_s + offset_k``
    and ``offset_k <= 0`` (strictly causal). Never mutates ``points_xyz``.

    Returns
    -------
    tuple[np.ndarray, bool, str, EgoPoseSample | None]
        ``(deskewed_xyz, applied, status, ref_pose_used)``.
        When rejected or skipped, returns the untouched input XYZ slice ``pts[:, :3]``
        with ``applied=False`` and an explicit diagnostic status code.
    """
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64), False, INTRA_DESKEW_SKIPPED_NO_OFFSETS, ref_pose
    xyz = pts[:, :3]

    if pose_buffer is None:
        return xyz, False, INTRA_DESKEW_SKIPPED_NO_BUFFER, ref_pose

    if not math.isfinite(float(frame_time_s)):
        return xyz, False, EGO_STATUS_UNOBS_POSE, None

    if point_time_offsets_s is None or len(point_time_offsets_s) != len(xyz):
        return xyz, False, INTRA_DESKEW_SKIPPED_NO_OFFSETS, ref_pose

    offsets = np.asarray(point_time_offsets_s, dtype=np.float64).reshape(-1)
    if not np.isfinite(offsets).all():
        return xyz, False, INTRA_DESKEW_REJECTED_OFFSET_SPAN, ref_pose
    if float(offsets.max()) > 1e-6:
        return xyz, False, INTRA_DESKEW_REJECTED_FUTURE, ref_pose
    span_lim = max(0.0, float(max_offset_span_s))
    if float(offsets.min()) < -span_lim - 1e-6:
        return xyz, False, INTRA_DESKEW_REJECTED_OFFSET_SPAN, ref_pose
    if float(np.max(np.abs(offsets))) <= 1e-7:
        return xyz, False, INTRA_DESKEW_SKIPPED_NO_OFFSETS, ref_pose

    # Validate or causally resolve the frame-end reference pose T_WL(t_end).
    t_end = float(frame_time_s)
    if ref_pose is not None:
        ref_ok, ref_status = validate_ego_pose_sample(
            ref_pose,
            max_sync_error_s=max_sync_error_s,
            max_pose_rms_m=max_pose_rms_m,
        )
        if not ref_ok:
            return xyz, False, ref_status, None
        ref_used = ref_pose
    else:
        ref_used, ref_status = pose_buffer.interpolate(
            t_end,
            max_query_time_s=t_end,
            max_interp_gap_s=max_interp_gap_s,
        )
        if ref_used is None or ref_status != EGO_STATUS_COMPENSATED:
            return xyz, False, ref_status, None

    R_end = np.asarray(ref_used.rotation_world_from_sensor, dtype=np.float64)
    t_end_vec = np.asarray(ref_used.translation_world_m, dtype=np.float64)

    # Optional C++17 ctypes hot-path kernel (exact SO(3) SLERP + SE(3) transform, silent NumPy fallback)
    if load_native_lib() is not None:
        t_min = t_end + float(offsets.min())
        t_max = t_end + float(offsets.max())
        win = pose_buffer.extract_causal_window_arrays(t_min, t_max, max_query_time_s=t_end)
        if win is not None:
            p_times, p_R, p_t = win
            gap_lim = pose_buffer.max_interp_gap_s if max_interp_gap_s is None else float(max_interp_gap_s)
            out_nat, rc_nat = try_undistort_se3_native(
                xyz, t_end + offsets, p_times, p_R, p_t, R_end, t_end_vec, gap_lim,
            )
            if rc_nat == 0 and out_nat is not None:
                return out_nat, True, INTRA_DESKEW_APPLIED, ref_used
            if rc_nat == -3:
                return xyz, False, INTRA_DESKEW_REJECTED_GAP, ref_used

    # Deduplicate packet-level timestamps (NA70 has <=100 unique packet offsets per frame)
    # so SO(3) SLERP executes at most U <= 100 times instead of 20,000 times.
    unique_offs, inv = np.unique(offsets, return_inverse=True)
    query_times = t_end + unique_offs
    R_k, t_k, batch_ok, batch_status = pose_buffer.interpolate_batch(
        query_times,
        max_query_time_s=t_end,
        max_interp_gap_s=max_interp_gap_s,
    )
    if not batch_ok or R_k is None or t_k is None:
        return xyz, False, batch_status, ref_used

    R_end_T = R_end.T

    # T_WL(t_end)^-1 * T_WL(t_k): R_rel[u] = R_end^T @ R_k[u], t_rel[u] = R_end^T @ (t_k[u] - t_end)
    R_rel = np.einsum("ij,ujk->uik", R_end_T, R_k)
    t_rel = (t_k - t_end_vec[None, :]) @ R_end  # (t_k - t_end) @ (R_end^T)^T = R_end^T @ (t_k - t_end)

    # Apply per-point transform: p_Lr[n] = R_rel[inv[n]] @ p_Lk[n] + t_rel[inv[n]]
    out_xyz = np.einsum("nij,nj->ni", R_rel[inv], xyz) + t_rel[inv]
    return out_xyz, True, INTRA_DESKEW_APPLIED, ref_used
