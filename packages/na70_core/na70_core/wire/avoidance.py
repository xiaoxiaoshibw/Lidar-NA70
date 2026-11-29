"""Airborne wire obstacle-avoidance perception advisory helper (200 m+ mission).

Computes strictly read-only geometric clearance and conservative Time-to-Closest-Approach
(TTC) telemetry from a causal wire tracker row. Never issues flight-control commands and
explicitly stamps every payload as ``PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .ego_motion import EGO_STATUS_COMPENSATED
from .tracking import PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED

AVOIDANCE_SCHEMA_VERSION = "na70-airborne-wire-advisory-v1"
AVOIDANCE_READINESS_LABEL = "PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED"


def closest_point_on_segment_to_origin(
    p0: Sequence[float],
    p1: Sequence[float],
) -> tuple[np.ndarray, float]:
    """Return ``(closest_point_m, distance_m)`` from sensor origin ``(0, 0, 0)`` to finite segment ``[p0, p1]``."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(p1, dtype=np.float64).reshape(3)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return a.copy(), float(np.linalg.norm(a))
    t = float(np.clip(-np.dot(a, ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return closest, float(np.linalg.norm(closest))


def summarize_wire_avoidance(
    row: Mapping[str, Any],
    *,
    aircraft_velocity_sensor_mps: Sequence[float] | None = None,
    safety_margin_m: float = 15.0,
    min_closing_speed_mps: float = 0.5,
) -> dict[str, Any]:
    """Derive conservative airborne wire obstacle-avoidance advisory metrics from one tracker row.

    Parameters
    ----------
    row:
        Output dictionary emitted by ``PlaygroundWireEngine.ingest_frame()``.
    aircraft_velocity_sensor_mps:
        Optional 3D ownship velocity expressed in the current sensor frame (m/s),
        used to compute radial closing speed toward a world-stationary wire when
        ego-motion poses are rigidly compensated into the current sensor frame.
        When omitted, falls back to ``-velocity_mps`` of the tracked wire in sensor frame.
    safety_margin_m:
        Additive geometric clearance margin (m) subtracted alongside IMM 95% normal
        uncertainty to yield ``conservative_clearance_m``.
    min_closing_speed_mps:
        Minimum closing speed (m/s) required to emit a finite conservative TTC.
    """
    margin = max(0.0, float(safety_margin_m))
    status = str(row.get("status") or "UNKNOWN")
    evidence_role = str(row.get("evidence_role") or "UNKNOWN")
    ego_status = str(row.get("ego_motion_status") or "UNKNOWN")
    ego_verified = bool(row.get("ego_motion_compensated")) and ego_status == EGO_STATUS_COMPENSATED
    is_active = status in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)

    seg = row.get("measured_segment_m")
    if (seg is None or len(seg) != 2) and row.get("predicted_segment_m") is not None:
        seg = row.get("predicted_segment_m")

    if not is_active or seg is None or len(seg) != 2:
        return {
            "schema_version": AVOIDANCE_SCHEMA_VERSION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "has_active_wire": False,
            "status": status,
            "evidence_role": evidence_role,
            "is_current_measurement": status == PLAYGROUND_STATUS_MEASURED,
            "ego_motion_status": ego_status,
            "ego_motion_verified": ego_verified,
            "closest_point_sensor_m": None,
            "closest_range_m": None,
            "uncertainty_95_m": None,
            "safety_margin_m": round(margin, 3),
            "conservative_clearance_m": None,
            "closing_speed_mps": None,
            "conservative_ttc_s": None,
            "exceeds_200m_detection": False,
        }

    p0 = np.asarray(seg[0], dtype=np.float64).reshape(3)
    p1 = np.asarray(seg[1], dtype=np.float64).reshape(3)
    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        return {
            "schema_version": AVOIDANCE_SCHEMA_VERSION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "has_active_wire": False,
            "status": status,
            "evidence_role": evidence_role,
            "is_current_measurement": False,
            "ego_motion_status": ego_status,
            "ego_motion_verified": ego_verified,
            "closest_point_sensor_m": None,
            "closest_range_m": None,
            "uncertainty_95_m": None,
            "safety_margin_m": round(margin, 3),
            "conservative_clearance_m": None,
            "closing_speed_mps": None,
            "conservative_ttc_s": None,
            "exceeds_200m_detection": False,
        }

    closest_pt, closest_range = closest_point_on_segment_to_origin(p0, p1)
    unit_to_wire = closest_pt / max(closest_range, 1e-9)

    # Extract IMM 95% confidence radius at shortest forecast horizon if available.
    unc_95 = 0.0
    forecasts = row.get("imm_forecasts") or row.get("forecast_horizons") or {}
    if isinstance(forecasts, Mapping) and forecasts:
        for fc in forecasts.values():
            if isinstance(fc, Mapping):
                rad = fc.get("normal_conf95_m")
                if rad is not None and math.isfinite(float(rad)):
                    unc_95 = max(unc_95, float(rad))
                    break
    if unc_95 == 0.0:
        rms = row.get("rms_orthogonal_m")
        if rms is not None and math.isfinite(float(rms)):
            unc_95 = max(0.0, 2.0 * float(rms))

    conservative_clearance = max(0.0, closest_range - unc_95 - margin)

    closing_speed: float | None = None
    if aircraft_velocity_sensor_mps is not None:
        v_own = np.asarray(aircraft_velocity_sensor_mps, dtype=np.float64).reshape(3)
        if np.isfinite(v_own).all():
            closing_speed = float(np.dot(v_own, unit_to_wire))
    else:
        v_trk_raw = row.get("velocity_mps")
        if v_trk_raw is not None and len(v_trk_raw) == 3:
            v_trk = np.asarray(v_trk_raw, dtype=np.float64).reshape(3)
            if np.isfinite(v_trk).all():
                # In sensor frame, a wire moving toward the sensor has dot(v_trk, unit_to_wire) < 0.
                closing_speed = float(-np.dot(v_trk, unit_to_wire))

    ttc_s: float | None = None
    if closing_speed is not None and closing_speed >= float(min_closing_speed_mps):
        ttc_s = conservative_clearance / closing_speed

    return {
        "schema_version": AVOIDANCE_SCHEMA_VERSION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "has_active_wire": True,
        "status": status,
        "evidence_role": evidence_role,
        "is_current_measurement": status == PLAYGROUND_STATUS_MEASURED,
        "ego_motion_status": ego_status,
        "ego_motion_verified": ego_verified,
        "closest_point_sensor_m": [round(float(v), 3) for v in closest_pt],
        "closest_range_m": round(float(closest_range), 3),
        "uncertainty_95_m": round(float(unc_95), 3),
        "safety_margin_m": round(margin, 3),
        "conservative_clearance_m": round(float(conservative_clearance), 3),
        "closing_speed_mps": None if closing_speed is None else round(float(closing_speed), 3),
        "conservative_ttc_s": None if ttc_s is None else round(float(ttc_s), 3),
        "exceeds_200m_detection": bool(closest_range >= 200.0),
    }
