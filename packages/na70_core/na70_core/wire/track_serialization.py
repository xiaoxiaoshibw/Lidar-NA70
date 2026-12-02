"""Track record serialization and IMM/kinematic forecast packaging.

Extracted verbatim from ``na70_core.wire.tracking`` (Stage S3 modular refactor)
with zero behavioral drift. All symbols remain re-exported from ``tracking.py``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .config import PlaygroundTrackingConfig
from .length_lock import _box_corners_from_endpoints


PLAYGROUND_TRACKER_SCHEMA = "na70-wire-playground-track-v1"

PLAYGROUND_STATUS_BOOTSTRAP = "BOOTSTRAP"
PLAYGROUND_STATUS_NO_TARGET = "NO_TARGET"
PLAYGROUND_STATUS_TENTATIVE = "TENTATIVE"
PLAYGROUND_STATUS_MEASURED = "MEASURED_CURRENT"
PLAYGROUND_STATUS_PREDICTED = "PREDICTED_RECENT"
PLAYGROUND_STATUS_LOST = "LOST"


def build_track_record(
    cfg: PlaygroundTrackingConfig,
    *,
    frame_index: int,
    time_s: float,
    status: str,
    transition: str | None,
    track: Any | None,
    up_vector: np.ndarray | None,
    predicted_segment_m: tuple | None = None,
    forecast_segment_m: tuple | None = None,
    forecast_target_frame: int | None = None,
    forecast_multistep: list[dict] | None = None,
) -> dict:
    row: dict = {
        "schema_version": PLAYGROUND_TRACKER_SCHEMA,
        "frame": int(frame_index),
        "time_s": round(float(time_s), 6),
        "status": status,
        "transition": transition,
        "evidence_role": (
            "MEASURED_CURRENT" if status == PLAYGROUND_STATUS_MEASURED
            else "PREDICTED_RECENT" if status == PLAYGROUND_STATUS_PREDICTED
            else "UNKNOWN"
        ),
        "geometry_class": "UNKNOWN_LINE" if status in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) else None,
        "identity_status": "NOT_EVALUATED",
    }
    if track is None or status in (PLAYGROUND_STATUS_NO_TARGET, PLAYGROUND_STATUS_LOST, PLAYGROUND_STATUS_TENTATIVE):
        if track is not None:
            row["track_id"] = track.track_id
            row["last_direct_frame"] = int(track.last_direct_frame)
            row["direct_age_frames"] = int(frame_index - track.last_direct_frame)
            row["miss_count"] = int(track.miss_count)
            row["track_confidence"] = 0.0 if status == PLAYGROUND_STATUS_LOST else round(float(track.track_confidence), 4)
            row["length_confidence"] = round(float(track.length_confidence), 4)
            row["locked_length_m"] = None if track.locked_length_m is None else round(float(track.locked_length_m), 4)
            row["raw_observed_span_m"] = (
                round(float(track.raw_observed_span_m), 4)
                if (status == PLAYGROUND_STATUS_TENTATIVE and track.raw_observed_span_m is not None)
                else None
            )
            row["length_change_diagnosis"] = "LOST" if status == PLAYGROUND_STATUS_LOST else track.length_change_diagnosis
            row["length_constrained"] = False
            row["length_radar_dropout_likely"] = False
        else:
            row["track_id"] = None
            row["last_direct_frame"] = None
            row["direct_age_frames"] = None
            row["miss_count"] = 0
            row["track_confidence"] = 0.0
            row["length_confidence"] = 0.0
            row["locked_length_m"] = None
            row["raw_observed_span_m"] = None
            row["length_change_diagnosis"] = None
            row["length_constrained"] = False
            row["length_radar_dropout_likely"] = False
        row["measurement_time_s"] = None
        return row

    active_seg = predicted_segment_m if (status == PLAYGROUND_STATUS_PREDICTED and predicted_segment_m is not None) else track.measured_segment_m
    p0 = np.asarray(active_seg[0], dtype=np.float64)
    p1 = np.asarray(active_seg[1], dtype=np.float64)
    seg_center = 0.5 * (p0 + p1)
    row.update({
        "track_id": track.track_id,
        "last_direct_frame": int(track.last_direct_frame),
        "last_direct_time_s": round(float(track.last_direct_time_s), 6),
        "measurement_time_s": round(float(track.state_time_s), 6) if track.state_time_s is not None else round(float(time_s), 6),
        "direct_age_frames": int(frame_index - track.last_direct_frame),
        "direct_hits": int(track.direct_hits),
        "miss_count": int(track.miss_count),
        "track_confidence": round(float(track.track_confidence), 4),
        "length_confidence": round(float(track.length_confidence), 4),
        "locked_length_m": None if track.locked_length_m is None else round(float(track.locked_length_m), 4),
        "raw_observed_span_m": (
            round(float(track.raw_observed_span_m), 4)
            if (status == PLAYGROUND_STATUS_MEASURED and track.raw_observed_span_m is not None)
            else None
        ),
        "raw_observed_segment_m": (
            [list(track.raw_observed_segment_m[0]), list(track.raw_observed_segment_m[1])]
            if (status == PLAYGROUND_STATUS_MEASURED and track.raw_observed_segment_m is not None)
            else None
        ),
        "length_change_diagnosis": track.length_change_diagnosis,
        "length_constrained": bool(track.length_constrained),
        "length_radar_dropout_likely": bool(track.length_radar_dropout_likely),
        "center_m": [float(v) for v in seg_center],
        "filtered_center_m": [float(v) for v in track.filtered_center_m],
        "velocity_mps": [float(v) for v in track.velocity_mps],
        "speed_mps": round(float(track.speed_mps), 4),
        "direction": [float(v) for v in track.direction],
        "span_m": round(float(track.span_m), 4),
        "center_range_m": round(float(np.linalg.norm(seg_center)), 4),
        "nearest_distance_m": round(float(track.nearest_distance_m), 4) if status == PLAYGROUND_STATUS_MEASURED else None,
        "measured_segment_m": [list(track.measured_segment_m[0]), list(track.measured_segment_m[1])] if status == PLAYGROUND_STATUS_MEASURED else None,
        "predicted_segment_m": [list(active_seg[0]), list(active_seg[1])] if status == PLAYGROUND_STATUS_PREDICTED else None,
        "extrapolated_endpoints_m": [list(track.extrapolated_endpoints_m[0]), list(track.extrapolated_endpoints_m[1])] if track.extrapolated_endpoints_m else None,
        "forecast_endpoints_m": [list(forecast_segment_m[0]), list(forecast_segment_m[1])] if forecast_segment_m else None,
        "forecast_target_frame": int(forecast_target_frame) if forecast_target_frame is not None else None,
        "forecast_multistep": forecast_multistep,
        "imm_enabled": bool(track.imm is not None),
        "imm_mode_probs": [round(float(p), 4) for p in track.imm_mode_probs] if track.imm is not None else None,
        "imm_omega_rps": round(float(track.omega_radps), 5) if track.imm is not None else None,
        "imm_accel_mps2": [round(float(v), 4) for v in track.accel_mps2] if track.imm is not None else None,
        "conf95_perp_m": None if track.conf95_perp_m is None else round(float(track.conf95_perp_m), 4),
        "conf95_axial_m": None if track.conf95_axial_m is None else round(float(track.conf95_axial_m), 4),
        "conf95_endpoint_m": None if track.conf95_endpoint_m is None else round(float(track.conf95_endpoint_m), 4),
        "curve_model": track.curve_model,
        "catenary_sag_m": round(float(track.catenary_sag_m), 4),
        "catenary_rms_m": None if track.catenary_rms_m is None else round(float(track.catenary_rms_m), 4),
        "catenary_apex_m": list(track.catenary_apex_m) if track.catenary_apex_m is not None else None,
        "catenary_coeffs": (
            [round(float(v), 8) for v in track.catenary_coeffs]
            if track.catenary_coeffs is not None
            else None
        ),
        "box_corners": _box_corners_from_endpoints(
            p0, p1, cfg.box_half_width_m, cfg.box_half_height_m, up_vector=up_vector
        ),
        "rms_orthogonal_m": round(float(track.rms_orthogonal_m), 4),
        "p95_orthogonal_m": round(float(track.p95_orthogonal_m), 4),
        "sag_amplitude_m": None if track.sag_amplitude_m is None else round(float(track.sag_amplitude_m), 4),
        "coverage_fraction": round(float(track.coverage_fraction), 4),
        "largest_internal_gap_m": round(float(track.largest_internal_gap_m), 4),
        "support_point_count": int(track.support_point_count),
        "occupied_bins": int(track.occupied_bins),
        "linearity": round(float(track.linearity), 4),
        "holder_candidates": list(track.holder_candidates),
        "outside_box_count": int(track.outside_box_count),
    })
    return row


def forecast_for_track(
    cfg: PlaygroundTrackingConfig,
    nominal_fps: float,
    trk: Any,
    frame_index: int,
    time_s: float,
    forecast_step_frames: int,
) -> tuple[tuple | None, int | None, list[dict] | None]:
    if trk.direct_hits < 2 or forecast_step_frames <= 0:
        return None, None, None
    base_state_t = float(trk.state_time_s) if trk.state_time_s is not None else float(time_s)
    lag_compensate_s = max(0.0, min(1.0, float(time_s) - base_state_t))
    horizon_step_s = float(forecast_step_frames) / max(nominal_fps, 1e-6)
    if getattr(cfg, "use_imm_predictor", False) and trk.imm is not None:
        multistep = trk.imm.forecast_multistep(trk.span_m, base_lag_s=lag_compensate_s)
        fc_step = next(
            (m for m in multistep if abs(float(m["horizon_s"]) - horizon_step_s) < 1e-4),
            None,
        )
        if fc_step is None:
            fc_step = trk.imm.forecast_horizon(horizon_step_s, trk.span_m, base_lag_s=lag_compensate_s)
        ep = fc_step["endpoints_m"]
        # Anchor rigid displacement onto measured_segment_m center so zero-horizon
        # continuity matches the current measured wire smoothly while applying
        # exact IMM rigid translation + rotation.
        p0_m = np.asarray(trk.measured_segment_m[0], dtype=np.float64)
        p1_m = np.asarray(trk.measured_segment_m[1], dtype=np.float64)
        c_meas_cur = 0.5 * (p0_m + p1_m)
        c_shift = np.asarray(fc_step["center_m"], dtype=np.float64) - trk.imm.center_m
        c_fc = c_meas_cur + c_shift
        d_fc = np.asarray(fc_step["direction"], dtype=np.float64)
        if float(d_fc @ (p1_m - p0_m)) < 0.0:
            d_fc = -d_fc
        half_l = 0.5 * max(0.2, float(trk.span_m))
        fp0 = c_fc - half_l * d_fc
        fp1 = c_fc + half_l * d_fc
        seg_out = (tuple(float(v) for v in fp0), tuple(float(v) for v in fp1))
        return seg_out, frame_index + forecast_step_frames, multistep

    dt_f = horizon_step_s + lag_compensate_s
    shift = trk.velocity_mps * dt_f
    p0 = np.asarray(trk.measured_segment_m[0], dtype=np.float64) + shift
    p1 = np.asarray(trk.measured_segment_m[1], dtype=np.float64) + shift
    return (tuple(float(v) for v in p0), tuple(float(v) for v in p1)), frame_index + forecast_step_frames, None
