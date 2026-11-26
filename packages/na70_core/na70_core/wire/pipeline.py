"""Wire window-level pipeline stage orchestration.

`_detect_window` runs, for one detection window (one RayBatch built from a
`SelectedWindow` decode):
  proposals -> fit -> finite-support validation -> evidence_classification.

The single-output `run_detection_window` keeps the historical "best/longest
line" contract. `run_detection_window_multi` returns every accepted line from
the same window so the multi-target tracker can lock several wires at once.
Both share one execution path; the only difference is how many accepted
candidates are surfaced.

Every output carries:
  * every executed stage's trace row (stage,status,counts,reject reasons);
  * status bucket - LINE only if every gate passed, else UNKNOWN_LINE /
    NO_CURRENT_MEASUREMENT / UNOBSERVABLE with the first failing stage;
  * source-audit fields (WindowInputs.source_window_id, capture_sha256).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np

from ..observations import RayBatch
from ..windows import SelectedWindow
from .background import CorridorAnchor, ForegroundFilterStats, OnlineVoxelBackground
from .config import PlaygroundWireConfig, WireConfig, load_playground_wire_config
from .constants import (GEOMETRY_LINE, GEOMETRY_UNKNOWN_LINE,
                        STATUS_MEASURED_CURRENT, STATUS_NO_CURRENT_MEASUREMENT,
                        STATUS_UNKNOWN, STATUS_UNOBSERVABLE)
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
    EgoPoseSample,
    transform_points_between_poses,
    validate_ego_pose_sample,
)
from .fitting import _point_line_ortho_dist, fit_line_median_ridge, fit_line_ransac
from .ground import GROUND_UNKNOWN, GroundModel, fit_candidate_ground
from .holder_separation import separate_holders_and_body
from .proposal_full_fov import FullFovConfig, propose_full_fov
from .proposal_pca import propose_prior_free_foreground
from .proposals import make_manual_roi_proposal
from .tracking import (
    CausalVelocityWireTracker,
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_TRACKER_SCHEMA,
    select_dynamic_window_frames,
    select_dynamic_window_with_reason,
)
from .validation import evaluate_finite_support, evaluate_motion_smear, evaluate_playground_wire_support


@dataclass(frozen=True)
class WindowInputs:
    batch: RayBatch
    selected_window: SelectedWindow
    source_window_id: str
    manual_roi_aabb_m: tuple | None
    config: WireConfig
    window_end_device_time_s: float | None
    availability: str = "available"  # available|partial_capture|invalid_time
    enable_full_fov: bool = False
    full_fov_config: FullFovConfig | None = None


@dataclass(frozen=True)
class DetectionOutput:
    status: str
    geometry_class: str | None
    first_blocking_stage: str | None
    reject_reason: str | None
    candidate_line: dict | None
    stage_trace: tuple
    window_id: str
    source_window_id: str
    capture_sha256: str

    def to_dict(self) -> dict:
        return {
            "schema_version": "na70-wire-pipeline-output-v1",
            "status": self.status,
            "geometry_class": self.geometry_class,
            "first_blocking_stage": self.first_blocking_stage,
            "reject_reason": self.reject_reason,
            "candidate_line": self.candidate_line,
            "stage_trace": [dict(row) for row in self.stage_trace],
            "window_id": self.window_id,
            "source_window_id": self.source_window_id,
            "capture_sha256": self.capture_sha256,
        }


@dataclass(frozen=True)
class DetectionBatchOutput:
    status: str
    geometry_class: str | None
    first_blocking_stage: str | None
    reject_reason: str | None
    candidates: tuple
    stage_trace: tuple
    window_id: str
    source_window_id: str
    capture_sha256: str

    def to_dict(self) -> dict:
        return {
            "schema_version": "na70-wire-pipeline-batch-output-v1",
            "status": self.status,
            "geometry_class": self.geometry_class,
            "first_blocking_stage": self.first_blocking_stage,
            "reject_reason": self.reject_reason,
            "candidate_count": len(self.candidates),
            "candidates": list(self.candidates),
            "stage_trace": [dict(row) for row in self.stage_trace],
            "window_id": self.window_id,
            "source_window_id": self.source_window_id,
            "capture_sha256": self.capture_sha256,
        }


def _trace(stage, stage_status, **extra):
    row = {"stage": stage, "status": stage_status}
    for key, value in extra.items():
        row[key] = value if not isinstance(value, np.ndarray) else value.tolist()
    return row


def _candidate_from_fit(fit, support, proposal_index, proposal_kind) -> dict:
    return {
        "proposal_index": int(proposal_index),
        "proposal_kind": proposal_kind,
        "direction": [float(v) for v in fit.direction],
        "point_on_line": [float(v) for v in fit.point_on_line],
        "segment_endpoints_sensor_m": list(support.segment_sensor) if support.segment_sensor else None,
        "nearest_distance_m": support.nearest_distance_m,
        "unique_packet_count": support.unique_packet_count,
        "unique_frame_count": support.unique_frame_count,
        "span_m": support.span_m,
        "coverage_fraction": support.coverage_fraction,
        "largest_internal_gap_m": support.largest_internal_gap_m,
        "rms_orthogonal_m": support.rms_orthogonal_m,
        "p95_orthogonal_m": support.p95_orthogonal_m,
        "source_timestamp_last_s": support.source_timestamp_last_s,
        "window_age_s": support.window_age_s,
        "source_ray_indices": [int(i) for i in fit.inlier_ray_indices],
        "inlier_source_ids_count": int(fit.inlier_ray_indices.size),
        "support_density_per_m": support.support_density_per_m,
        "max_bin_lateral_spread_m": support.max_bin_lateral_spread_m,
        "sag_amplitude_m": support.sag_amplitude_m,
        "source_ids_sha256": hashlib.sha256(
            fit.inlier_source_ids.tobytes()).hexdigest()
        if fit.inlier_source_ids is not None else None,
    }


def _evaluate_proposals(proposals, batch, cfg, window_end_device_time_s):
    """Fit + validate every proposal; return accepted entries and reject rows."""
    accepted = []
    outcomes = []
    first_fit_reject = None
    first_support_reject = None
    for proposal_index, proposal in enumerate(proposals):
        fit = fit_line_ransac(batch, proposal, cfg.fit)
        if not fit.ok:
            if first_fit_reject is None:
                first_fit_reject = fit.reject_reason
            outcomes.append({
                "proposal_index": proposal_index, "proposal_kind": proposal.kind,
                "stage": "fit", "status": "rejected",
                "reject_reason": fit.reject_reason,
                "input_count": proposal.ray_count})
            continue
        support = evaluate_finite_support(batch, fit, cfg.validation,
                                          window_end_device_time_s)
        if not support.ok:
            if first_support_reject is None:
                first_support_reject = support.reject_reason
            outcomes.append({
                "proposal_index": proposal_index, "proposal_kind": proposal.kind,
                "stage": "finite_support", "status": "rejected",
                "reject_reason": support.reject_reason,
                "reject_counts": support.reject_counts,
                "input_count": proposal.ray_count,
                "unique_packet_count": support.unique_packet_count,
                "span_m": support.span_m,
                "coverage_fraction": support.coverage_fraction})
            continue
        outcomes.append({
            "proposal_index": proposal_index, "proposal_kind": proposal.kind,
            "stage": "finite_support", "status": "completed",
            "input_count": proposal.ray_count,
            "unique_packet_count": support.unique_packet_count,
            "span_m": support.span_m})
        accepted.append((proposal_index, proposal.kind, fit, support))
    return accepted, outcomes, first_fit_reject, first_support_reject


def _detect_window(inputs: WindowInputs) -> DetectionBatchOutput:
    batch = inputs.batch
    cfg = inputs.config
    stages: list[dict] = []

    def output(status, geometry, first_block, reject, candidates=()):
        return DetectionBatchOutput(
            status, geometry, first_block, reject, tuple(candidates),
            tuple(stages),
            inputs.selected_window.end_frame_index if inputs.selected_window else None,
            inputs.source_window_id, batch.capture_sha256)

    stages.append(_trace("decode", "completed", input_rays=batch.ray_count,
                         source_window_id=inputs.source_window_id))
    if inputs.availability == "invalid_time":
        stages.append(_trace("time_quality", "rejected", reject_reason="INVALID_TIME"))
        return output(STATUS_UNOBSERVABLE, None, "time_quality", "INVALID_TIME")
    stages.append(_trace("time_quality", "completed"))
    stages.append(_trace("direction_quality", "completed",
                         direction_known_count=int(batch.direction_known.sum()),
                         direction_unknown_count=int((~batch.direction_known).sum())))
    stages.append(_trace("motion_gate", "skipped",
                         note="static PCAP assumed; moving-without-pose rejected by W3 contract"))
    if inputs.availability == "partial_capture":
        stages.append(_trace("window_quality", "skipped",
                             note="partial capture kept for diagnosis",
                             reject_reason="PARTIAL_WINDOW"))
    else:
        stages.append(_trace("window_quality", "completed"))

    if not batch.valid_return.any():
        stages.append(_trace("valid_return", "rejected", reject_reason="NO_VALID_RETURN",
                             input_count=batch.ray_count, accepted_count=0))
        return output(STATUS_NO_CURRENT_MEASUREMENT, None, "valid_return", "NO_VALID_RETURN")
    stages.append(_trace("valid_return", "completed",
                         valid_count=int(batch.valid_return.sum())))

    if inputs.manual_roi_aabb_m:
        if not cfg.proposal.use_manual_roi:
            stages.append(_trace("roi_or_proposal", "rejected", reject_reason="NO_PROPOSAL"))
            return output(STATUS_UNKNOWN, None, "roi_or_proposal", "NO_PROPOSAL")
        proposals = (make_manual_roi_proposal(batch, inputs.manual_roi_aabb_m,
                                              require_direction_known=cfg.validation.require_direction_known),)
        stages.append(_trace("roi_or_proposal", "completed",
                             input_count=batch.ray_count,
                             output_count=proposals[0].ray_count,
                             proposal_kind="manual_roi",
                             aabb=list(inputs.manual_roi_aabb_m)))
    elif inputs.enable_full_fov:
        full_fov_cfg = inputs.full_fov_config
        if full_fov_cfg is None:
            stages.append(_trace("roi_or_proposal", "rejected",
                                 reject_reason="NO_PROPOSAL",
                                 note="enable_full_fov requires full_fov_config"))
            return output(STATUS_UNKNOWN, None, "roi_or_proposal", "NO_PROPOSAL")
        proposals = propose_full_fov(batch, full_fov_cfg)
        stages.append(_trace("roi_or_proposal", "completed",
                             input_count=batch.ray_count,
                             candidate_count=len(proposals),
                             proposal_kind="full_fov_component",
                             max_components=full_fov_cfg.max_components))
        if not proposals:
            return output(STATUS_NO_CURRENT_MEASUREMENT, None,
                          "roi_or_proposal", "NO_PROPOSAL")
    else:
        stages.append(_trace("roi_or_proposal", "skipped", note="no manual ROI provided",
                             reject_reason="NO_PROPOSAL"))
        return output(STATUS_UNKNOWN, None, "roi_or_proposal", "NO_PROPOSAL")

    accepted, outcomes, first_fit_reject, first_support_reject = _evaluate_proposals(
        proposals, batch, cfg, inputs.window_end_device_time_s)
    stages.append(_trace("proposals_outcomes", "completed",
                         proposal_count=len(proposals),
                         accepted_count=len(accepted),
                         outcomes=outcomes))
    if not accepted:
        reason = first_support_reject or first_fit_reject or "NO_PROPOSAL"
        stage = "finite_support" if first_support_reject else "fit"
        stages.append(_trace(stage, "rejected", reject_reason=reason,
                             proposal_count=len(proposals)))
        if first_support_reject:
            return output(STATUS_UNKNOWN, None, "finite_support", reason)
        return output(STATUS_UNKNOWN, None, "fit", reason)

    accepted.sort(key=lambda item: (-item[3].span_m, item[0]))
    candidates = [_candidate_from_fit(fit, support, index, kind)
                  for index, kind, fit, support in accepted]
    best_index, best_kind, fit, support = accepted[0]
    stages.append(_trace("fit", "completed",
                         seed=cfg.fit.fixed_seed,
                         thresh_m=cfg.fit.thresh_m,
                         iterations=fit.iteration_count,
                         inlier_ray_count=int(fit.inlier_ray_indices.size)))
    stages.append(_trace("finite_support", "completed",
                         ok=support.ok, reject_reason=support.reject_reason,
                         reject_counts=support.reject_counts,
                         unique_packet_count=support.unique_packet_count,
                         unique_frame_count=support.unique_frame_count,
                         span_m=support.span_m, span_bin_m=support.span_bin_m,
                         coverage_fraction=support.coverage_fraction,
                         largest_internal_gap_m=support.largest_internal_gap_m,
                         max_bin_lateral_spread_m=support.max_bin_lateral_spread_m,
                         sag_amplitude_m=support.sag_amplitude_m,
                         rms_orthogonal_m=support.rms_orthogonal_m,
                         p95_orthogonal_m=support.p95_orthogonal_m,
                         nearest_distance_m=support.nearest_distance_m,
                         source_timestamp_last_s=support.source_timestamp_last_s,
                         window_age_s=support.window_age_s))
    stages.append(_trace("background_check", "skipped",
                         note="no background pairing available in this run"))
    stages.append(_trace("freshness", "completed",
                         window_age_s=support.window_age_s,
                         window_age_max_s=cfg.validation.max_window_age_s))
    stages.append(_trace("association", "skipped", note="single window run"))
    stages.append(_trace("output", "completed", geometry_class=GEOMETRY_LINE,
                         output_status=STATUS_MEASURED_CURRENT,
                         candidate_count=len(candidates)))
    return output(STATUS_MEASURED_CURRENT, GEOMETRY_LINE, None, None, candidates)


def run_detection_window(inputs: WindowInputs) -> DetectionOutput:
    """Historical single-best-line entry point (keeps existing callers stable)."""
    batch_out = _detect_window(inputs)
    best = None
    if batch_out.candidates:
        best = max(batch_out.candidates, key=lambda c: c["span_m"])
    return DetectionOutput(batch_out.status, batch_out.geometry_class,
                           batch_out.first_blocking_stage, batch_out.reject_reason,
                           best, batch_out.stage_trace, batch_out.window_id,
                           batch_out.source_window_id, batch_out.capture_sha256)


def run_detection_window_multi(inputs: WindowInputs) -> DetectionBatchOutput:
    """Return every validated line from one window (multi-target upstream)."""
    return _detect_window(inputs)


# ---------------------------------------------------------------------------
# Prior-free playground thin-wire detection & causal tracking engine (M2/M3)
# ---------------------------------------------------------------------------

def _extract_orientation_free_corridor(
    fg_xyz: np.ndarray,
    center_m: np.ndarray,
    direction: np.ndarray,
    up_vector: np.ndarray,
    gate_lat_m: float,
    gate_vert_m: float,
    half_len_m: float,
) -> np.ndarray:
    """Extract foreground indices inside an arbitrary-orientation 3D corridor."""
    if len(fg_xyz) == 0:
        return np.empty((0,), dtype=np.int64)
    d = direction / max(float(np.linalg.norm(direction)), 1e-12)
    up = up_vector / max(float(np.linalg.norm(up_vector)), 1e-12)
    if float(np.linalg.norm(np.cross(d, up))) < 1e-5:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    lat = np.cross(d, up)
    lat /= max(float(np.linalg.norm(lat)), 1e-12)
    vert = np.cross(lat, d)
    vert /= max(float(np.linalg.norm(vert)), 1e-12)

    rel = fg_xyz - center_m[None, :]
    along = rel @ d
    keep_len = np.abs(along) <= half_len_m
    if not keep_len.any():
        return np.empty((0,), dtype=np.int64)
    idx = np.flatnonzero(keep_len)
    sub = rel[idx]
    ok = (np.abs(sub @ lat) <= gate_lat_m) & (np.abs(sub @ vert) <= gate_vert_m)
    return idx[ok]


def _vertical_shell_clutter_ratio(
    all_fg_xyz: np.ndarray,
    body_xyz: np.ndarray,
    body_center: np.ndarray,
    body_dir: np.ndarray,
    up_vector: np.ndarray,
    holder_indices: set[int],
    cfg: PlaygroundWireConfig,
    *,
    is_acquisition: bool = True,
) -> tuple[float, int, int]:
    """Measure raw foreground clutter strictly above/below the mid-wire body.

    A horizontally moving thin wire smears horizontally, NOT vertically; empty
    air remains above and below the mid-wire (`ratio ~ 0.0`). Pedestrians,
    cyclists, crowds, bushes, and walls occupy the vertical shell (`ratio >= 0.5`).
    """
    b_along = (body_xyz - body_center[None, :]) @ body_dir
    s_lo, s_hi = float(b_along.min()), float(b_along.max())
    span = s_hi - s_lo
    center_r = float(np.linalg.norm(body_center))
    in_track_shell_range = center_r <= float(getattr(cfg.window, "relock_far_max_range_m", 95.0))
    if is_acquisition or not in_track_shell_range:
        pad = min(0.5, span * 0.15)
    else:
        end_pad_cfg = float(getattr(cfg.support, "tracking_shell_end_pad_m", 0.5))
        pad = min(end_pad_cfg, span * 0.22)
    if s_hi - s_lo <= 2.0 * pad + 0.1:
        pad = 0.0
    rel = all_fg_xyz - body_center[None, :]
    along = rel @ body_dir
    in_mid = (along >= s_lo + pad) & (along <= s_hi - pad)
    if holder_indices:
        h_mask = np.zeros(len(all_fg_xyz), dtype=bool)
        valid_h = [i for i in holder_indices if 0 <= i < len(all_fg_xyz)]
        if valid_h:
            h_mask[valid_h] = True
        in_mid = in_mid & (~h_mask)
    if not np.any(in_mid):
        return 0.0, 0, 0
    sub_rel = rel[in_mid]
    sub_along = along[in_mid]
    perp = sub_rel - sub_along[:, None] * body_dir[None, :]
    vert_signed = perp @ up_vector
    vert_abs = np.abs(vert_signed)
    horiz_vec = perp - vert_signed[:, None] * up_vector[None, :]
    horiz_abs = np.linalg.norm(horiz_vec, axis=1)

    inner_cnt = int((np.linalg.norm(perp, axis=1) <= cfg.holder_separation.body_radius_m).sum())
    shell_cnt = int((
        (horiz_abs <= cfg.support.shell_horiz_radius_m)
        & (vert_abs > cfg.support.shell_inner_vert_m)
        & (vert_abs <= cfg.support.shell_outer_vert_m)
    ).sum())
    if not is_acquisition and in_track_shell_range:
        min_sh = int(getattr(cfg.support, "tracking_shell_min_points", 1))
        if shell_cnt < min_sh and inner_cnt < 6:
            return 0.0, shell_cnt, inner_cnt
    ratio = float(shell_cnt / max(inner_cnt, 1))
    return ratio, shell_cnt, inner_cnt


def _refine_and_validate_candidate(
    fg_xyz: np.ndarray,
    cand_indices: np.ndarray,
    cfg: PlaygroundWireConfig,
    *,
    init_direction: np.ndarray | None,
    init_point: np.ndarray | None,
    up_vector: np.ndarray,
    is_acquisition: bool,
    window_frames_actual: int,
    proposal_kind: str,
    fg_frame_ids: np.ndarray | None = None,
    fg_point_times: np.ndarray | None = None,
    background: OnlineVoxelBackground | None = None,
    raw_fg_xyz: np.ndarray | None = None,
    ground_model: GroundModel | None = None,
) -> dict | None:
    """Run axis expansion -> median-ridge refinement -> holder separation -> finite-support & empty-air gates."""
    # Expand candidate along its initial axis up to +-axis_expand_half_len_m so
    # sparse far-range returns across scan gaps are gathered before refinement.
    expanded_idx = cand_indices
    if init_direction is not None and init_point is not None and len(fg_xyz) > 0:
        d0 = np.asarray(init_direction, dtype=np.float64)
        n0 = float(np.linalg.norm(d0))
        if n0 > 1e-9 and np.isfinite(init_point).all():
            d0 = d0 / n0
            c0 = np.asarray(init_point, dtype=np.float64)
            rel0 = fg_xyz - c0[None, :]
            al0 = rel0 @ d0
            in_len0 = np.abs(al0) <= cfg.proposal.axis_expand_half_len_m
            if np.any(in_len0):
                idx0 = np.flatnonzero(in_len0)
                sub0 = rel0[idx0]
                al_sub0 = al0[idx0]
                or0_sq = np.einsum("ij,ij->i", sub0, sub0) - al_sub0 * al_sub0
                wide = idx0[or0_sq <= (cfg.proposal.corridor_expand_m ** 2)]
                if wide.size >= cfg.refine.min_inlier_points:
                    expanded_idx = wide

    fit = fit_line_median_ridge(
        fg_xyz,
        expanded_idx,
        cfg.refine,
        init_direction=init_direction,
        init_point=init_point,
        up_vector=up_vector,
        max_vertical_cos=cfg.proposal.max_vertical_cos,
    )
    if not fit.ok or fit.direction is None or fit.point_on_line is None or fit.inlier_indices is None:
        return None

    # Re-gather all foreground points along the refined axis up to +-axis_expand_half_len_m.
    rel1 = fg_xyz - fit.point_on_line[None, :]
    al1 = rel1 @ fit.direction
    in_len1 = np.abs(al1) <= cfg.proposal.axis_expand_half_len_m
    if np.any(in_len1):
        idx1 = np.flatnonzero(in_len1)
        sub1 = rel1[idx1]
        al_sub1 = al1[idx1]
        or1_sq = np.einsum("ij,ij->i", sub1, sub1) - al_sub1 * al_sub1
        refined_corridor = idx1[or1_sq <= (cfg.refine.corridor_radius_m ** 2)]
    else:
        refined_corridor = np.empty((0,), dtype=np.int64)
    if refined_corridor.size < cfg.refine.min_inlier_points:
        refined_corridor = fit.inlier_indices

    sep = separate_holders_and_body(
        fg_xyz,
        refined_corridor,
        fit.point_on_line,
        fit.direction,
        cfg.holder_separation,
        up_vector=up_vector,
    )
    if not sep.ok or sep.body_support_indices.size < cfg.refine.min_inlier_points:
        return None

    body_xyz = fg_xyz[sep.body_support_indices]
    # Multi-frame persistence gate: a 5+ frame window candidate supported by only
    # a single scan-line streak frame is rejected during acquisition.
    unique_frame_count = 1
    if fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz):
        unique_frame_count = len(set(fg_frame_ids[sep.body_support_indices].tolist()))
        if is_acquisition and window_frames_actual >= 3 and unique_frame_count < cfg.support.min_unique_frames:
            return None

    # Re-polish direction on the pure holder-free wire body so holders never skew the axis.
    body_center = body_xyz.mean(axis=0)
    _, _, vh = np.linalg.svd(body_xyz - body_center, full_matrices=False)
    polished_dir = vh[0]
    polished_dir /= max(float(np.linalg.norm(polished_dir)), 1e-12)
    if float(polished_dir @ fit.direction) < 0.0:
        polished_dir = -polished_dir
    if abs(float(polished_dir @ up_vector)) > cfg.proposal.max_vertical_cos:
        return None

    min_span = (
        min(cfg.support.acquire_min_span_m, cfg.support.acquire_short_wire_min_span_m)
        if is_acquisition
        else cfg.support.min_span_m
    )
    min_bins = cfg.support.min_occupied_bins if is_acquisition else cfg.support.tracking_min_occupied_bins
    support = evaluate_playground_wire_support(
        body_xyz,
        body_center,
        polished_dir,
        cfg.support,
        up_vector=up_vector,
        max_vertical_cos=cfg.proposal.max_vertical_cos,
        min_span_override_m=min_span,
        min_occupied_bins_override=min_bins,
    )
    if not support.ok or support.measured_segment_m is None or support.center_m is None:
        return None

    # Vertical empty-air shell check: kills cyclists/pedestrians/crowds/walls while
    # preserving horizontally running thin wires.
    holder_idx_set = {i for h in sep.holder_candidates for i in h.source_indices}
    shell_ratio, shell_cnt, inner_cnt = _vertical_shell_clutter_ratio(
        fg_xyz, body_xyz, body_center, polished_dir, up_vector, holder_idx_set, cfg,
        is_acquisition=is_acquisition,
    )
    if shell_ratio > cfg.support.max_vertical_shell_ratio:
        return None

    # Horizontal static-background adjacency check: MUST run strictly on unshifted
    # raw coordinates so deskewed motion compensation never lets distant static
    # wall/fence leakage escape background voxel adjacency.
    raw_pts = fg_xyz if raw_fg_xyz is None else np.asarray(raw_fg_xyz, dtype=np.float64)
    if len(raw_pts) != len(fg_xyz):
        raise ValueError("raw_fg_xyz length must match fg_xyz")
    raw_body_pts = raw_pts[sep.body_support_indices]

    # Spatio-temporal detrended runner-smear filter: rejects single moving
    # runners/cyclists whose multi-frame trail mimics a straight line, while
    # preserving static, radial, and axially moving thin wires (whose instantaneous
    # detrended span remains >= physical wire length).
    smear_corr = 0.0
    smear_det_span = float(support.span_m)
    if (
        cfg.support.motion_smear_reject_enabled
        and fg_point_times is not None
        and len(fg_point_times) == len(fg_xyz)
    ):
        body_times = fg_point_times[sep.body_support_indices]
        body_fids = (
            fg_frame_ids[sep.body_support_indices]
            if (fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz))
            else None
        )
        smear = evaluate_motion_smear(
            raw_body_pts,
            body_times,
            polished_dir,
            cfg.support,
            frame_ids=body_fids,
        )
        if smear.is_smear:
            return None
        smear_corr = smear.abs_corr_st
        smear_det_span = smear.detrended_span_m

    # Candidate-level ground clearance on unshifted body support strictly inside
    # the verified reliable ground range (never filters when GROUND_UNKNOWN).
    if (
        ground_model is not None
        and ground_model.is_usable
        and cfg.ground.apply_ground_clearance_when_reliable
        and cfg.ground.ground_clearance_m > 0.0
    ):
        body_h = ground_model.signed_heights(raw_body_pts)
        if body_h is not None and body_h.size > 0:
            max_rel = ground_model.reliable_max_range_m or cfg.ground.range_bounds_m[1]
            med_r = float(np.median(np.linalg.norm(raw_body_pts, axis=1)))
            if med_r <= max_rel:
                if float(np.median(body_h)) < cfg.ground.ground_clearance_m:
                    return None
                # Reject tilted ground-piercing clutter whose endpoints dip below ground.
                seg_pts = np.asarray(support.measured_segment_m, dtype=np.float64)
                seg_h = ground_model.signed_heights(seg_pts)
                if seg_h is not None and (
                    float(seg_h.mean()) < cfg.ground.ground_clearance_m
                    or float(seg_h.min()) < -0.05
                ):
                    return None

    bg_adj = 0.0
    if background is not None and background.ready:
        bg_adj = background.background_adjacent_ratio(raw_body_pts)
        if bg_adj > cfg.support.max_bg_adjacent_ratio:
            return None

    if is_acquisition:
        if support.support_point_count < cfg.refine.acquire_min_points:
            return None
        pts_per_frame = support.support_point_count / max(1, window_frames_actual)
        if pts_per_frame < cfg.refine.acquire_min_density_per_frame:
            return None
        # Reject vertically thick multi-pedestrian / near-track clutter during
        # initial acquisition while accounting for far-range beam divergence (>= 60 m).
        far_acq = (
            support.center_range_m is not None
            and float(getattr(cfg.support, "far_acquire_range_m", 60.0))
            <= float(support.center_range_m)
            <= float(getattr(cfg.window, "relock_far_max_range_m", 95.0))
        )
        acq_vsp_cfg = (
            float(getattr(cfg.support, "far_acquire_max_body_vertical_spread_m", cfg.support.acquire_max_body_vertical_spread_m))
            if far_acq
            else cfg.support.acquire_max_body_vertical_spread_m
        )
        if support.max_bin_vertical_spread_m > min(cfg.support.max_body_vertical_spread_m, acq_vsp_cfg):
            return None
        if support.span_m < cfg.support.acquire_min_span_m:
            # Gated short-wire acquisition (e.g. ~2.25 m bare rope between two holders
            # ~3.45 m apart): accept ONLY with dual-holder bracketing OR ultra-clean
            # truly-unheld thin-wire geometry on a mature window (>= 8 frames) so
            # 1-holder partial scans of longer wires (or short clutter) never lock early.
            holder_span_m = 0.0
            if len(sep.holder_candidates) >= 2:
                h_s = sorted(
                    float((np.asarray(h.centroid_m, dtype=np.float64) - body_center) @ polished_dir)
                    for h in sep.holder_candidates
                )
                holder_span_m = h_s[-1] - h_s[0]
            short_vsp_limit = (
                float(getattr(cfg.support, "far_acquire_short_wire_max_vspread_m", cfg.support.acquire_short_wire_max_vspread_m))
                if (far_acq and shell_ratio <= 0.15 and bg_adj <= 0.15)
                else cfg.support.acquire_short_wire_max_vspread_m
            )
            dual_holder_short = (
                len(sep.holder_candidates) >= 2
                and holder_span_m >= cfg.support.acquire_short_wire_min_holder_span_m
                and support.rms_orthogonal_m <= cfg.support.acquire_short_wire_max_rms_m
                and support.max_bin_vertical_spread_m <= short_vsp_limit
                and shell_ratio <= 0.18
                and bg_adj <= 0.25
            )
            min_clean_frames = min(max(1, window_frames_actual), max(cfg.support.min_unique_frames, 3))
            clean_unheld_short = (
                len(sep.holder_candidates) == 0
                and window_frames_actual >= 8
                and support.rms_orthogonal_m <= cfg.support.acquire_short_wire_clean_max_rms_m
                and support.linearity >= cfg.support.acquire_short_wire_clean_min_linearity
                and support.coverage_fraction >= cfg.support.acquire_short_wire_clean_min_coverage
                and support.max_bin_vertical_spread_m <= 0.20
                and shell_ratio <= 0.12
                and bg_adj <= 0.15
                and (fg_frame_ids is None or unique_frame_count >= min_clean_frames)
            )
            if not (dual_holder_short or clean_unheld_short):
                return None

    return {
        "proposal_kind": proposal_kind,
        "center_m": list(support.center_m),
        "direction": list(support.direction),
        "measured_segment_m": [list(support.measured_segment_m[0]), list(support.measured_segment_m[1])],
        "extrapolated_endpoints_m": (
            [list(sep.extrapolated_endpoints_m[0]), list(sep.extrapolated_endpoints_m[1])]
            if sep.extrapolated_endpoints_m is not None else None
        ),
        "span_m": float(support.span_m),
        "center_range_m": float(support.center_range_m),
        "nearest_distance_m": float(support.nearest_distance_m),
        "rms_orthogonal_m": float(support.rms_orthogonal_m),
        "p95_orthogonal_m": float(support.p95_orthogonal_m),
        "sag_amplitude_m": None if support.sag_amplitude_m is None else float(support.sag_amplitude_m),
        "coverage_fraction": float(support.coverage_fraction),
        "largest_internal_gap_m": float(support.largest_internal_gap_m),
        "max_bin_lateral_spread_m": float(support.max_bin_lateral_spread_m),
        "max_bin_vertical_spread_m": float(support.max_bin_vertical_spread_m),
        "support_density_per_m": float(support.support_density_per_m),
        "support_point_count": int(support.support_point_count),
        "occupied_bins": int(support.occupied_bins),
        "unique_frame_count": int(unique_frame_count),
        "vertical_shell_ratio": round(float(shell_ratio), 4),
        "bg_adjacent_ratio": round(float(bg_adj), 4),
        "motion_smear_corr": round(float(smear_corr), 4),
        "motion_smear_detrended_span_m": round(float(smear_det_span), 4),
        "linearity": float(support.linearity),
        "holder_candidates": [h.to_dict() for h in sep.holder_candidates],
        "body_support_fg_indices": sep.body_support_indices,
        "outside_box_fg_indices": sep.outside_box_support_indices,
        "outside_box_count": int(sep.outside_box_support_indices.size),
    }


def detect_playground_foreground_candidates(
    fg_xyz: np.ndarray,
    cfg: PlaygroundWireConfig,
    *,
    ground_model: GroundModel | None = None,
    is_acquisition: bool = True,
    window_frames_actual: int = 5,
    search_subset_mask: np.ndarray | None = None,
    fg_frame_ids: np.ndarray | None = None,
    fg_point_times: np.ndarray | None = None,
    background: OnlineVoxelBackground | None = None,
    raw_fg_xyz: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """Run prior-free M2 proposals + refinement + holder separation + validation."""
    pts = np.asarray(fg_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < cfg.refine.min_inlier_points:
        return [], {"deduped_proposals": 0, "accepted_candidates": 0}
    xyz = pts[:, :3]
    raw_pts = xyz if raw_fg_xyz is None else np.asarray(raw_fg_xyz, dtype=np.float64)[:, :3]
    if len(raw_pts) != len(xyz):
        raise ValueError("raw_fg_xyz length must match fg_xyz")
    up = ground_model.up_vector if (ground_model is not None and ground_model.is_usable) else np.array([0.0, 0.0, 1.0])

    # Apply optional ground-clearance filter ONLY when ground is usable AND strictly
    # inside reliable_max_range_m (never silently hard-filter when GROUND_UNKNOWN).
    # Evaluate clearance on unshifted raw_pts so shifting never bypasses ground filtering.
    work_mask = np.isfinite(xyz).all(axis=1) & np.isfinite(raw_pts).all(axis=1)
    if search_subset_mask is not None:
        work_mask = work_mask & np.asarray(search_subset_mask, dtype=bool)
    if (
        ground_model is not None
        and ground_model.is_usable
        and cfg.ground.apply_ground_clearance_when_reliable
        and cfg.ground.ground_clearance_m > 0.0
    ):
        heights = ground_model.signed_heights(raw_pts)
        if heights is not None:
            r = np.linalg.norm(raw_pts, axis=1)
            max_rel = ground_model.reliable_max_range_m or cfg.ground.range_bounds_m[1]
            below_ground = (r <= max_rel) & (heights < cfg.ground.ground_clearance_m)
            work_mask = work_mask & (~below_ground)

    work_idx = np.flatnonzero(work_mask)
    if work_idx.size < cfg.refine.min_inlier_points:
        return [], {"deduped_proposals": 0, "accepted_candidates": 0}

    work_xyz = xyz[work_idx]
    proposals, prop_meta = propose_prior_free_foreground(work_xyz, cfg.proposal, up_vector=up)

    accepted: list[dict] = []
    for prop in proposals:
        # Map member indices back into fg_xyz so holder separation sees full foreground.
        global_members = work_idx[prop.member_indices]
        cand = _refine_and_validate_candidate(
            xyz,
            global_members,
            cfg,
            init_direction=np.asarray(prop.axis_direction, dtype=np.float64),
            init_point=np.asarray(prop.axis_point, dtype=np.float64),
            up_vector=up,
            is_acquisition=is_acquisition,
            window_frames_actual=window_frames_actual,
            proposal_kind=prop.kind,
            fg_frame_ids=fg_frame_ids,
            fg_point_times=fg_point_times,
            background=background,
            raw_fg_xyz=raw_pts,
            ground_model=ground_model,
        )
        if cand is None:
            continue
        # Deduplicate validated candidates referring to the same physical line.
        c_pt = np.asarray(cand["center_m"], dtype=np.float64)
        c_dir = np.asarray(cand["direction"], dtype=np.float64)
        duplicate_idx = None
        for idx_k, kept in enumerate(accepted):
            k_pt = np.asarray(kept["center_m"], dtype=np.float64)
            k_dir = np.asarray(kept["direction"], dtype=np.float64)
            if abs(float(c_dir @ k_dir)) >= 0.94 and float(np.linalg.norm(c_pt - k_pt)) <= 2.5:
                duplicate_idx = idx_k
                break
        if duplicate_idx is None:
            accepted.append(cand)
        else:
            prev = accepted[duplicate_idx]
            if (cand["occupied_bins"], cand["span_m"]) > (prev["occupied_bins"], prev["span_m"]):
                accepted[duplicate_idx] = cand

    prop_meta["accepted_candidates"] = len(accepted)
    return accepted, prop_meta


@dataclass
class _BufferedForegroundFrame:
    frame_index: int
    time_s: float
    xyz: np.ndarray
    raw_point_indices: np.ndarray
    point_time_offsets_s: np.ndarray
    bg_stats: ForegroundFilterStats
    ego_pose: EgoPoseSample | None = None
    ego_pose_status: str = EGO_STATUS_FIXED


class PlaygroundWireEngine:
    """Unified causal prior-free playground wire detector & tracker.

    Shared single source of truth for:
      * offline 9-session A/B benchmarking (`tools/run_playground_wire_tracker.py`);
      * WebUI `/wire/` playback & on-demand runs;
      * real-time UDP 2368 streaming (`tools/na70_live_web/server.py`).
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
        self._ground_sample_total: int = 0
        self._ground_sample_cap: int = 80_000
        self._frames_ingested: int = 0
        self._start_frame: int | None = None
        self._last_update_frame: int | None = None
        self._last_update_ego_pose: EgoPoseSample | None = None
        self.config_sha256: str = self.cfg.sha256()

    def reset(self) -> None:
        self.background.reset()
        self.ground_model = fit_candidate_ground(np.empty((0, 3)), self.cfg.ground)
        self.tracker.reset()
        self._buffer.clear()
        self._recent_anchors.clear()
        self._ground_samples.clear()
        self._ground_sample_total = 0
        self._frames_ingested = 0
        self._start_frame = None
        self._last_update_frame = None
        self._last_update_ego_pose = None

    def _collect_ground_sample(self, points_xyz: np.ndarray) -> None:
        if not self.cfg.ground.enabled or self._ground_sample_total >= self._ground_sample_cap:
            return
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
            return
        xyz = pts[:, :3]
        finite = np.isfinite(xyz).all(axis=1)
        if not finite.any():
            return
        valid = xyz[finite]
        budget = min(2500, self._ground_sample_cap - self._ground_sample_total)
        if len(valid) > budget:
            stride = max(1, len(valid) // budget)
            valid = valid[::stride][:budget]
        self._ground_samples.append(valid)
        self._ground_sample_total += len(valid)

    def _finalize_ground(self) -> None:
        if self._ground_samples:
            merged = np.vstack(self._ground_samples)
            self.ground_model = fit_candidate_ground(merged, self.cfg.ground)
            self._ground_samples.clear()
            self._ground_sample_total = 0
        else:
            self.ground_model = fit_candidate_ground(np.empty((0, 3)), self.cfg.ground)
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

    def seed_external_background(self, frames_xyz: list[np.ndarray] | tuple[np.ndarray, ...]) -> dict:
        """Seed initial voxel background & candidate ground from explicit empty-field frames."""
        self.reset()
        for frame_pts in frames_xyz:
            self.background.observe_bootstrap(frame_pts, auto_finalize=False)
            self._collect_ground_sample(frame_pts)
        voxels = self.background.finalize_bootstrap(is_external=True)
        self._finalize_ground()
        return {
            "bootstrap_frames": self.background.bootstrap_frames_observed,
            "background_voxels": voxels,
            "dilated_voxels": self.background.dilated_voxel_count,
            "ground": self.ground_model.to_dict(),
        }

    def _current_anchors(self) -> list[CorridorAnchor]:
        anchors = list(self._recent_anchors)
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
        return anchors

    def ingest_frame(
        self,
        frame_index: int,
        time_s: float,
        points_xyz: np.ndarray,
        *,
        raw_point_indices: np.ndarray | None = None,
        point_time_offsets_s: np.ndarray | None = None,
        ego_pose: EgoPoseSample | None = None,
        force_update: bool = False,
    ) -> dict | None:
        """Ingest one frame strictly causally; return tracking row on update ticks."""
        t0 = time.perf_counter()
        if self._start_frame is None:
            self._start_frame = int(frame_index)
        self._frames_ingested += 1
        if ego_pose is None or not self.cfg.ego_motion.enabled:
            frame_ego_ok, frame_ego_status = False, EGO_STATUS_FIXED
        else:
            frame_ego_ok, frame_ego_status = validate_ego_pose_sample(
                ego_pose,
                max_sync_error_s=self.cfg.ego_motion.max_sync_error_s,
                max_pose_rms_m=self.cfg.ego_motion.max_pose_rms_m,
            )

        pts = np.asarray(points_xyz, dtype=np.float64)
        n_pts = len(pts) if pts.ndim == 2 else 0
        xyz = pts[:, :3] if (n_pts > 0 and pts.shape[1] >= 3) else np.empty((0, 3), dtype=np.float64)
        if raw_point_indices is None:
            raw_ids = np.arange(len(xyz), dtype=np.int64)
        else:
            raw_ids = np.asarray(raw_point_indices, dtype=np.int64)
        if point_time_offsets_s is not None and self.cfg.deskew.packet_time_enabled and len(point_time_offsets_s) == len(xyz):
            raw_offsets = np.asarray(point_time_offsets_s, dtype=np.float64)
            bad_off = ~np.isfinite(raw_offsets)
            if np.any(bad_off):
                raw_offsets = np.where(bad_off, 0.0, raw_offsets)
            raw_offsets = np.clip(raw_offsets, -0.20, 0.0)
        else:
            raw_offsets = np.zeros(len(xyz), dtype=np.float64)

        step = self.cfg.window.update_step_frames
        is_update_tick = force_update or (
            self._last_update_frame is None
            or (frame_index - self._last_update_frame) >= step
        )

        # Self-bootstrap mode when no external background was seeded.
        if not self.background.ready:
            self.background.observe_bootstrap(xyz, auto_finalize=False)
            self._collect_ground_sample(xyz)
            if self.background.bootstrap_frames_observed >= self.cfg.background.bootstrap_frames:
                self.background.finalize_bootstrap()
                self._finalize_ground()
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

        anchors = self._current_anchors()
        is_locked = self.tracker.active is not None
        speed_mps = self.tracker.active.speed_mps if self.tracker.active is not None else 0.0
        fg_mask, bg_stats = self.background.filter_frame(
            xyz,
            frame_index=frame_index,
            anchors=anchors,
            is_locked=is_locked,
            track_speed_mps=speed_mps,
        )
        fg_xyz = xyz[fg_mask]
        fg_raw_ids = raw_ids[fg_mask]
        fg_offsets = raw_offsets[fg_mask]
        self._buffer.append(_BufferedForegroundFrame(
            frame_index=int(frame_index),
            time_s=float(time_s),
            xyz=fg_xyz,
            raw_point_indices=fg_raw_ids,
            point_time_offsets_s=fg_offsets,
            bg_stats=bg_stats,
            ego_pose=ego_pose if frame_ego_ok else None,
            ego_pose_status=frame_ego_status,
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
                self.tracker.apply_ego_pose_delta(R_curr.T @ R_prev, R_curr.T @ (t_prev - t_curr))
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

        def _resolve_window_ego_status(slices: list[_BufferedForegroundFrame]) -> tuple[bool, str]:
            if not slices:
                return False, frame_ego_status
            statuses = [s.ego_pose_status for s in slices]
            if all(st == EGO_STATUS_FIXED for st in statuses):
                return False, EGO_STATUS_FIXED
            if all(st == EGO_STATUS_COMPENSATED and s.ego_pose is not None for st, s in zip(statuses, slices)):
                return True, EGO_STATUS_COMPENSATED
            for st in reversed(statuses):
                if st not in (EGO_STATUS_FIXED, EGO_STATUS_COMPENSATED):
                    return False, st
            return False, EGO_STATUS_UNOBS_PARTIAL

        def _assemble_slices(slices: list[_BufferedForegroundFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, int, int, float, int]:
            if not slices:
                empty3 = np.empty((0, 3), dtype=np.float64)
                empty1 = np.empty((0,), dtype=np.int64)
                empty_f = np.empty((0,), dtype=np.float64)
                t_val = float(time_s) if math.isfinite(float(time_s)) else float(frame_index) / max(self.cfg.window.nominal_fps, 1e-6)
                return empty3, empty1, empty1, empty_f, t_val, t_val, 0, int(frame_index), int(frame_index), 0.0, 0
            dts, t_lat, anom = compute_safe_frame_dts(
                [s.frame_index for s in slices],
                [s.time_s for s in slices],
                nominal_fps=self.cfg.window.nominal_fps,
                max_window_span_s=self.cfg.deskew.max_window_span_s,
                dt_mismatch_tol_factor=self.cfg.deskew.dt_mismatch_tol_factor,
            )
            ego_ok_win, _ = _resolve_window_ego_status(slices)
            dst_pose = slices[-1].ego_pose if ego_ok_win else None
            dt_by_slice = {id(s): float(dt_v) for s, dt_v in zip(slices, dts.tolist())}
            nonempty = [s for s in slices if len(s.xyz) > 0]
            if nonempty:
                if dst_pose is not None:
                    # Strictly causal SE(3) ego-motion compensation into the latest sensor frame
                    # without mutating buffered raw coordinates.
                    pts_list = [
                        s.xyz if s is slices[-1] else transform_points_between_poses(s.xyz, s.ego_pose, dst_pose)
                        for s in nonempty
                    ]
                    pts_cat = np.vstack(pts_list)
                else:
                    pts_cat = np.vstack([s.xyz for s in nonempty])
                f_refs = np.concatenate([np.full(len(s.xyz), s.frame_index, dtype=np.int64) for s in nonempty])
                p_refs = np.concatenate([s.raw_point_indices for s in nonempty])
                pt_dts = np.concatenate([
                    np.clip(
                        dt_by_slice[id(s)] - s.point_time_offsets_s,
                        0.0,
                        self.cfg.deskew.max_window_span_s,
                    )
                    for s in nonempty
                ])
            else:
                pts_cat = np.empty((0, 3), dtype=np.float64)
                f_refs = np.empty((0,), dtype=np.int64)
                p_refs = np.empty((0,), dtype=np.int64)
                pt_dts = np.empty((0,), dtype=np.float64)
            mid_t = t_lat - 0.5 * float(dts[0])
            dt_raw_span = float(slices[-1].time_s - slices[0].time_s)
            span_s = max(0.0, dt_raw_span) if math.isfinite(dt_raw_span) else max(0.0, float(dts[0]))
            dropped = sum(s.bg_stats.online_static_dropped for s in slices)
            return pts_cat, f_refs, p_refs, pt_dts, t_lat, mid_t, anom, slices[0].frame_index, slices[-1].frame_index, span_s, dropped

        (
            win_xyz,
            win_frame_refs,
            win_pt_refs,
            win_point_dts,
            safe_t_latest,
            raw_mid_time_s,
            dt_anomalies,
            w_start_f,
            w_end_f,
            w_span_s,
            online_dropped,
        ) = _assemble_slices(win_slices)
        win_point_times = safe_t_latest - win_point_dts
        win_actual = len(win_slices)

        used_frame_refs = win_frame_refs
        used_pt_refs = win_pt_refs
        used_fg_count = len(win_xyz)

        up = self.ground_model.up_vector
        candidates: list[dict] = []
        search_mode = "prior_free_full_fov"
        prop_meta: dict = {}
        use_deskew = False
        deskew_velocity_used: tuple[float, float, float] | None = elig.shift_velocity_mps
        deskew_velocity_refined = False
        fallback_reason: str | None = elig.reason
        rms_compare: dict | None = None

        def _stamp_measurement_time(cands: list[dict], point_times: np.ndarray, is_deskew_hyp: bool) -> None:
            if not self.cfg.deskew.enabled:
                return
            for cand in cands:
                if is_deskew_hyp:
                    cand["measurement_time_s"] = float(safe_t_latest)
                else:
                    b_idx = cand.get("body_support_fg_indices")
                    if b_idx is not None and len(b_idx) > 0 and len(point_times) > 0:
                        m_t = float(np.mean(point_times[b_idx]))
                        cand["measurement_time_s"] = min(float(safe_t_latest), m_t)
                    else:
                        cand["measurement_time_s"] = float(raw_mid_time_s)

        def _search_active_hypothesis(
            pts_xyz: np.ndarray,
            raw_pts_xyz: np.ndarray,
            frame_refs: np.ndarray,
            point_times: np.ndarray,
            target_t: float | None,
            pad_lat_m: float,
            win_n: int,
            is_deskew_hyp: bool,
            allow_prior_free_fallback: bool = True,
        ) -> tuple[dict | None, str, dict]:
            spec = self.tracker.local_corridor_spec(frame_index, time_s, target_time_s=target_t)
            assert spec is not None
            hyp_mode = "local_corridor"
            hyp_meta: dict = {}
            hyp_cands: list[dict] = []
            local_idx = _extract_orientation_free_corridor(
                pts_xyz,
                spec["center_m"],
                spec["direction"],
                up,
                spec["gate_lat_m"] + float(pad_lat_m),
                spec["gate_vert_m"],
                spec["half_len_m"],
            )
            if local_idx.size >= self.cfg.refine.min_inlier_points:
                cand = _refine_and_validate_candidate(
                    pts_xyz,
                    local_idx,
                    self.cfg,
                    init_direction=spec["direction"],
                    init_point=spec["center_m"],
                    up_vector=up,
                    is_acquisition=False,
                    window_frames_actual=win_n,
                    proposal_kind="local_corridor",
                    fg_frame_ids=frame_refs,
                    fg_point_times=point_times,
                    background=self.background,
                    raw_fg_xyz=raw_pts_xyz,
                    ground_model=self.ground_model,
                )
                if cand is not None:
                    hyp_cands.append(cand)
            if allow_prior_free_fallback and not hyp_cands and len(pts_xyz) >= self.cfg.refine.min_inlier_points:
                hyp_mode = "local_corridor_fallback_prior_free"
                rad_sub = self.cfg.tracking.max_assoc_center_jump_m + spec["half_len_m"] + 3.0 + float(pad_lat_m)
                near_mask = np.linalg.norm(pts_xyz - spec["center_m"][None, :], axis=1) <= rad_sub
                hyp_cands, hyp_meta = detect_playground_foreground_candidates(
                    pts_xyz, self.cfg, ground_model=self.ground_model,
                    is_acquisition=False, window_frames_actual=win_n,
                    search_subset_mask=near_mask,
                    fg_frame_ids=frame_refs,
                    fg_point_times=point_times,
                    background=self.background,
                    raw_fg_xyz=raw_pts_xyz,
                )
            _stamp_measurement_time(hyp_cands, point_times, is_deskew_hyp)
            matched = []
            for cand in hyp_cands:
                if win_n > self.cfg.window.moving_frames and cand.get("unique_frame_count", 1) < self.cfg.support.min_unique_frames:
                    continue
                ok, cost = self.tracker._matches_active(cand, frame_index, time_s)
                if ok:
                    matched.append((cost, cand))
            if matched:
                matched.sort(key=lambda item: item[0])
                return matched[0][1], hyp_mode, hyp_meta
            return None, hyp_mode, hyp_meta

        if self.tracker.active is not None:
            if elig.eligible:
                if win_actual < 2 or len(win_xyz) < self.cfg.refine.min_inlier_points:
                    fallback_reason = "WINDOW_TOO_SHORT"
                    best_raw, search_mode, prop_meta = _search_active_hypothesis(
                        win_xyz, win_xyz, win_frame_refs, win_point_times,
                        raw_mid_time_s, 0.0, win_actual, False,
                    )
                    if best_raw is not None:
                        candidates = [best_raw]
                else:
                    assert elig.shift_velocity_mps is not None
                    v_prior_shift = elig.shift_velocity_mps
                    shifted_xyz = deskew_window_points(win_xyz, win_point_dts, v_prior_shift)
                    cand_deskew, mode_sh, meta_sh = _search_active_hypothesis(
                        shifted_xyz, win_xyz, win_frame_refs, win_point_times,
                        safe_t_latest, self.cfg.deskew.corridor_pad_m, win_actual, True,
                        allow_prior_free_fallback=True,
                    )
                    # Strictly causal 4D space-time velocity refinement on current window
                    # points: tightens RMS & adapts immediately during acceleration/braking.
                    if (
                        self.cfg.deskew.velocity_refine_enabled
                        and cand_deskew is not None
                        and active_track is not None
                    ):
                        body_idx = cand_deskew.get("body_support_fg_indices")
                        if body_idx is not None and len(body_idx) >= 10:
                            v_ref = refine_deskew_velocity_4d(
                                win_xyz[body_idx],
                                win_point_dts[body_idx],
                                v_prior_shift,
                                cand_deskew["direction"],
                                cand_deskew["center_m"],
                                self.cfg.deskew,
                            )
                            if v_ref is not None:
                                v_ref_use = v_ref
                                if elig.deskew_mode == "HOLDER_AXIAL_3D" and elig.axial_speed_mps:
                                    d_ax = np.asarray(active_track.direction, dtype=np.float64)
                                    dn_ax = float(np.linalg.norm(d_ax))
                                    if dn_ax > 1e-9:
                                        d_ax = d_ax / dn_ax
                                        v_comb = np.asarray(v_ref, dtype=np.float64) + float(elig.axial_speed_mps) * d_ax
                                        vn_comb = float(np.linalg.norm(v_comb))
                                        if vn_comb > self.cfg.deskew.max_speed_mps:
                                            v_comb = v_comb * (self.cfg.deskew.max_speed_mps / vn_comb)
                                        v_ref_use = (float(v_comb[0]), float(v_comb[1]), float(v_comb[2]))
                                ref_shifted = deskew_window_points(win_xyz, win_point_dts, v_ref_use)
                                cand_ref, mode_ref, meta_ref = _search_active_hypothesis(
                                    ref_shifted, win_xyz, win_frame_refs, win_point_times,
                                    safe_t_latest, self.cfg.deskew.corridor_pad_m, win_actual, True,
                                    allow_prior_free_fallback=False,
                                )
                                if (
                                    cand_ref is not None
                                    and cand_ref["rms_orthogonal_m"] <= cand_deskew["rms_orthogonal_m"] - self.cfg.deskew.velocity_refine_min_rms_gain_m
                                    and cand_ref["occupied_bins"] >= max(3, cand_deskew["occupied_bins"] - 1)
                                    and cand_ref["span_m"] >= cand_deskew["span_m"] * 0.85
                                ):
                                    cand_ref["refined_velocity_mps"] = list(v_ref_use)
                                    cand_deskew, mode_sh, meta_sh = cand_ref, mode_ref, meta_ref
                                    deskew_velocity_used = v_ref_use
                                    deskew_velocity_refined = True

                    # When deskew already matched cleanly inside the predicted corridor,
                    # skip the expensive full-FOV prior-free fallback on the smeared raw cloud
                    # while still running the lightweight local-corridor check for safety comparison.
                    raw_allow_fallback = cand_deskew is None
                    cand_raw, mode_raw, meta_raw = _search_active_hypothesis(
                        win_xyz, win_xyz, win_frame_refs, win_point_times,
                        raw_mid_time_s, 0.0, win_actual, False,
                        allow_prior_free_fallback=raw_allow_fallback,
                    )
                    chosen, use_deskew, fallback_reason, rms_compare = choose_deskew_or_raw_candidate(
                        cand_deskew, cand_raw, self.cfg.deskew,
                    )
                    if use_deskew:
                        search_mode, prop_meta = mode_sh, meta_sh
                    else:
                        search_mode, prop_meta = mode_raw, meta_raw

                    # Causal sparse-expand fallback: when a medium/receding deskewed window
                    # hits a Risley scan petal gap (`BOTH_FAILED`) at mid/far range, retry a
                    # longer already-buffered causal window before giving up to COASTING/LOST.
                    exp_w = int(getattr(self.cfg.deskew, "sparse_expand_window_frames", 14))
                    if (
                        chosen is None
                        and self.fixed_window_frames is None
                        and getattr(self.cfg.deskew, "sparse_expand_fallback_enabled", False)
                        and win_actual < exp_w
                        and active_range is not None
                        and float(active_range) >= float(getattr(self.cfg.deskew, "sparse_expand_min_range_m", 40.0))
                        and (elig.speed_perp_mps is None or float(elig.speed_perp_mps) <= self.cfg.deskew.fast_speed_mps)
                    ):
                        exp_min = frame_index - exp_w + 1
                        exp_slices = [item for item in self._buffer if exp_min <= item.frame_index <= frame_index]
                        if len(exp_slices) > win_actual:
                            (
                                e_xyz, e_f_refs, e_p_refs, e_dts, e_t_lat, e_mid_t,
                                _, e_start_f, e_end_f, e_span_s, e_dropped,
                            ) = _assemble_slices(exp_slices)
                            if len(e_xyz) >= self.cfg.refine.min_inlier_points:
                                e_pt_times = e_t_lat - e_dts
                                e_shifted = deskew_window_points(e_xyz, e_dts, v_prior_shift)
                                cand_ed, mode_ed, meta_ed = _search_active_hypothesis(
                                    e_shifted, e_xyz, e_f_refs, e_pt_times,
                                    e_t_lat, self.cfg.deskew.corridor_pad_m, len(exp_slices), True,
                                    allow_prior_free_fallback=True,
                                )
                                cand_er, mode_er, meta_er = _search_active_hypothesis(
                                    e_xyz, e_xyz, e_f_refs, e_pt_times,
                                    e_mid_t, 0.0, len(exp_slices), False,
                                    allow_prior_free_fallback=(cand_ed is None),
                                )
                                chosen_e, use_ed, fb_e, cmp_e = choose_deskew_or_raw_candidate(
                                    cand_ed, cand_er, self.cfg.deskew,
                                )
                                if chosen_e is not None:
                                    # Freshness invariant: expanded fallback MUST include body support
                                    # from the current update interval so total occlusion never recycles
                                    # stale pre-occlusion frames to suppress LOST expiry.
                                    body_idx_e = chosen_e.get("body_support_fg_indices")
                                    fresh_cut = int(frame_index) - int(self.cfg.window.update_step_frames)
                                    has_fresh = (
                                        body_idx_e is not None
                                        and len(body_idx_e) > 0
                                        and int(e_f_refs[body_idx_e].max()) >= fresh_cut
                                    )
                                    if not has_fresh:
                                        chosen_e = None
                                if chosen_e is not None:
                                    chosen = chosen_e
                                    use_deskew = use_ed
                                    fallback_reason = fb_e
                                    rms_compare = cmp_e
                                    window_policy_reason = "DESKEW_SPARSE_EXPAND"
                                    search_mode, prop_meta = (mode_ed, meta_ed) if use_ed else (mode_er, meta_er)
                                    used_frame_refs = e_f_refs
                                    used_pt_refs = e_p_refs
                                    used_fg_count = len(e_xyz)
                                    w_start_f = e_start_f
                                    w_end_f = e_end_f
                                    win_actual = len(exp_slices)
                                    w_span_s = e_span_s
                                    online_dropped = e_dropped

                    # Safety fallback on abrupt stop/reversal: retry un-deskewed trailing short window.
                    if chosen is None and self.fixed_window_frames is None and win_actual > self.cfg.window.moving_frames:
                        short_min = frame_index - self.cfg.window.moving_frames + 1
                        short_slices = [s for s in win_slices if s.frame_index >= short_min]
                        if short_slices and len(short_slices) < win_actual:
                            (
                                s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                                _, s_start_f, s_end_f, s_span_s, s_dropped,
                            ) = _assemble_slices(short_slices)
                            s_pt_times = s_t_lat - s_dts
                            cand_short, mode_s, meta_s = _search_active_hypothesis(
                                s_xyz, s_xyz, s_f_refs, s_pt_times,
                                s_mid_t, 0.0, len(short_slices), False,
                            )
                            if cand_short is not None:
                                chosen = cand_short
                                use_deskew = False
                                fallback_reason = "SHORT_WINDOW_FALLBACK"
                                window_policy_reason = "DESKEW_SHORT_FALLBACK"
                                search_mode, prop_meta = mode_s, meta_s
                                used_frame_refs = s_f_refs
                                used_pt_refs = s_p_refs
                                used_fg_count = len(s_xyz)
                                w_start_f = s_start_f
                                w_end_f = s_end_f
                                win_actual = len(short_slices)
                                w_span_s = s_span_s
                                online_dropped = s_dropped
                    if chosen is not None:
                        candidates = [chosen]
            else:
                target_t = raw_mid_time_s if self.cfg.deskew.enabled else None
                search_mode = "local_corridor"
                spec = self.tracker.local_corridor_spec(frame_index, time_s, target_time_s=target_t)
                assert spec is not None
                local_idx = _extract_orientation_free_corridor(
                    win_xyz,
                    spec["center_m"],
                    spec["direction"],
                    up,
                    spec["gate_lat_m"],
                    spec["gate_vert_m"],
                    spec["half_len_m"],
                )
                if local_idx.size >= self.cfg.refine.min_inlier_points:
                    cand = _refine_and_validate_candidate(
                        win_xyz,
                        local_idx,
                        self.cfg,
                        init_direction=spec["direction"],
                        init_point=spec["center_m"],
                        up_vector=up,
                        is_acquisition=False,
                        window_frames_actual=win_actual,
                        proposal_kind="local_corridor",
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        background=self.background,
                        raw_fg_xyz=win_xyz,
                        ground_model=self.ground_model,
                    )
                    if cand is not None:
                        candidates.append(cand)
                if not candidates and len(win_xyz) >= self.cfg.refine.min_inlier_points:
                    search_mode = "local_corridor_fallback_prior_free"
                    rad_sub = self.cfg.tracking.max_assoc_center_jump_m + spec["half_len_m"] + 3.0
                    near_mask = np.linalg.norm(win_xyz - spec["center_m"][None, :], axis=1) <= rad_sub
                    candidates, prop_meta = detect_playground_foreground_candidates(
                        win_xyz, self.cfg, ground_model=self.ground_model,
                        is_acquisition=False, window_frames_actual=win_actual,
                        search_subset_mask=near_mask,
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        background=self.background,
                        raw_fg_xyz=win_xyz,
                    )
                _stamp_measurement_time(candidates, win_point_times, False)
                # Causal static-to-moving onset / far-range mid fallback: when a locked
                # static/far wire fails on a long 15f window, try an intermediate 10f
                # window at far range before falling back to 5-6f so sparse far wires
                # are not starved while sudden onset motion still breaks turnaround loops.
                short_static_n = max(
                    int(self.cfg.window.moving_frames),
                    6 if (active_range is not None and active_range >= self.cfg.window.static_far_range_m) else int(self.cfg.window.moving_frames),
                )
                if not candidates and self.fixed_window_frames is None and win_actual > short_static_n:
                    fb_trials: list[tuple[int, str]] = []
                    mid_far_n = int(getattr(self.cfg.window, "static_far_short_fallback_frames", 0))
                    far_max_r = float(getattr(self.cfg.window, "relock_far_max_range_m", 95.0))
                    if (
                        active_range is not None
                        and self.cfg.window.static_far_range_m <= active_range <= far_max_r
                        and mid_far_n > short_static_n
                        and win_actual > mid_far_n
                    ):
                        fb_trials.append((mid_far_n, "STATIC_FAR_MID_FALLBACK"))
                    fb_trials.append((short_static_n, "STATIC_SHORT_FALLBACK"))
                    for fb_n, fb_reason in fb_trials:
                        short_min = frame_index - fb_n + 1
                        short_slices = [s for s in win_slices if s.frame_index >= short_min]
                        if short_slices and len(short_slices) < win_actual:
                            (
                                s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                                _, s_start_f, s_end_f, s_span_s, s_dropped,
                            ) = _assemble_slices(short_slices)
                            s_pt_times = s_t_lat - s_dts
                            cand_short, mode_s, meta_s = _search_active_hypothesis(
                                s_xyz, s_xyz, s_f_refs, s_pt_times,
                                s_mid_t, 0.0, len(short_slices), False,
                            )
                            if cand_short is not None:
                                candidates = [cand_short]
                                search_mode = f"{mode_s}_short_fallback"
                                prop_meta = meta_s
                                window_policy_reason = fb_reason
                                used_frame_refs = s_f_refs
                                used_pt_refs = s_p_refs
                                used_fg_count = len(s_xyz)
                                w_start_f = s_start_f
                                w_end_f = s_end_f
                                win_actual = len(short_slices)
                                w_span_s = s_span_s
                                online_dropped = s_dropped
                                break
            # Also search local corridors of any secondary active tracks (multi-wire support).
            if len(self.tracker.active_tracks) > 1 and active_track is not None:
                for sec_trk in self.tracker.active_tracks:
                    if sec_trk.track_id == active_track.track_id:
                        continue
                    sec_spec = self.tracker._corridor_for_track(
                        sec_trk, frame_index, time_s,
                        target_time_s=raw_mid_time_s if self.cfg.deskew.enabled else None,
                    )
                    sec_idx = _extract_orientation_free_corridor(
                        win_xyz,
                        sec_spec["center_m"],
                        sec_spec["direction"],
                        up,
                        sec_spec["gate_lat_m"],
                        sec_spec["gate_vert_m"],
                        sec_spec["half_len_m"],
                    )
                    if sec_idx.size >= self.cfg.refine.min_inlier_points:
                        sec_cand = _refine_and_validate_candidate(
                            win_xyz,
                            sec_idx,
                            self.cfg,
                            init_direction=sec_spec["direction"],
                            init_point=sec_spec["center_m"],
                            up_vector=up,
                            is_acquisition=False,
                            window_frames_actual=win_actual,
                            proposal_kind="local_corridor",
                            fg_frame_ids=win_frame_refs,
                            fg_point_times=win_point_times,
                            background=self.background,
                            raw_fg_xyz=win_xyz,
                            ground_model=self.ground_model,
                        )
                        if sec_cand is not None:
                            _stamp_measurement_time([sec_cand], win_point_times, False)
                            candidates.append(sec_cand)
        else:
            relock_spec = self.tracker.relock_corridor_spec(frame_index, time_s)
            rad_relock = 0.0
            far_max_r_rl = float(getattr(self.cfg.window, "relock_far_max_range_m", 95.0))

            def _try_relock_corridor(
                c_xyz: np.ndarray,
                c_f_refs: np.ndarray,
                c_pt_times: np.ndarray,
                c_win_actual: int,
            ) -> list[dict]:
                if (
                    relock_spec is None
                    or not getattr(self.cfg.tracking, "relock_corridor_search_enabled", False)
                    or float(relock_spec["pred_range_m"]) > far_max_r_rl
                    or len(c_xyz) < self.cfg.refine.min_inlier_points
                ):
                    return []
                gate_lat_r = min(max(float(relock_spec["gate_m"]), 2.0), 5.0)
                half_len_r = max(5.0, float(relock_spec["prev_span_m"]) * 0.5 + 3.0)
                r_idx = _extract_orientation_free_corridor(
                    c_xyz,
                    relock_spec["center_m"],
                    relock_spec["direction"],
                    up,
                    gate_lat_r,
                    1.2,
                    half_len_r,
                )
                if r_idx.size < self.cfg.refine.min_inlier_points:
                    return []
                r_cand = _refine_and_validate_candidate(
                    c_xyz,
                    r_idx,
                    self.cfg,
                    init_direction=relock_spec["direction"],
                    init_point=relock_spec["center_m"],
                    up_vector=up,
                    is_acquisition=False,
                    window_frames_actual=c_win_actual,
                    proposal_kind="relock_corridor",
                    fg_frame_ids=c_f_refs,
                    fg_point_times=c_pt_times,
                    background=self.background,
                    raw_fg_xyz=c_xyz,
                    ground_model=self.ground_model,
                )
                if r_cand is not None:
                    ok_rl, _ = self.tracker._matches_relock(r_cand, relock_spec)
                    if ok_rl:
                        return [r_cand]
                return []

            if relock_spec is not None:
                search_mode = "controlled_relock"
                rad_relock = relock_spec["gate_m"] + self.cfg.tracking.relock_max_jump_m + max(6.0, relock_spec["prev_span_m"])
                rl_cands = _try_relock_corridor(win_xyz, win_frame_refs, win_point_times, win_actual)
                if rl_cands:
                    candidates = rl_cands
                    search_mode = "controlled_relock_corridor"
                if not candidates:
                    near_mask = np.linalg.norm(win_xyz - relock_spec["center_m"][None, :], axis=1) <= rad_relock if len(win_xyz) else None
                    candidates, prop_meta = detect_playground_foreground_candidates(
                        win_xyz, self.cfg, ground_model=self.ground_model,
                        is_acquisition=False, window_frames_actual=win_actual,
                        search_subset_mask=near_mask,
                        fg_frame_ids=win_frame_refs,
                        fg_point_times=win_point_times,
                        background=self.background,
                        raw_fg_xyz=win_xyz,
                    )
            else:
                search_mode = "prior_free_full_fov"
                candidates, prop_meta = detect_playground_foreground_candidates(
                    win_xyz, self.cfg, ground_model=self.ground_model,
                    is_acquisition=True, window_frames_actual=win_actual,
                    fg_frame_ids=win_frame_refs,
                    fg_point_times=win_point_times,
                    background=self.background,
                    raw_fg_xyz=win_xyz,
                )
            # Dual-scale causal unlocked fallback: when the primary init window (e.g. 10f
            # for far sparse static acquisition) yields zero candidates (e.g. fast wire
            # smeared prior to velocity lock), retry trailing short window (e.g. 5f).
            short_init_n = int(self.cfg.window.init_short_fallback_frames)
            if (
                not candidates
                and self.fixed_window_frames is None
                and short_init_n > 0
                and win_actual > short_init_n
            ):
                short_min = frame_index - short_init_n + 1
                short_slices = [s for s in win_slices if s.frame_index >= short_min]
                if short_slices and len(short_slices) < win_actual:
                    (
                        s_xyz, s_f_refs, s_p_refs, s_dts, s_t_lat, s_mid_t,
                        _, s_start_f, s_end_f, s_span_s, s_dropped,
                    ) = _assemble_slices(short_slices)
                    min_req_pts = (
                        self.cfg.refine.min_inlier_points
                        if relock_spec is not None
                        else self.cfg.refine.acquire_min_points
                    )
                    if len(s_xyz) < min_req_pts or len(s_xyz) == len(win_xyz):
                        s_cands, s_meta = [], {}
                    else:
                        s_pt_times = s_t_lat - s_dts
                        if relock_spec is not None:
                            s_cands = _try_relock_corridor(s_xyz, s_f_refs, s_pt_times, len(short_slices))
                            s_meta = {}
                            if s_cands:
                                search_mode = "controlled_relock_corridor"
                            else:
                                near_s = np.linalg.norm(s_xyz - relock_spec["center_m"][None, :], axis=1) <= rad_relock if len(s_xyz) else None
                                s_cands, s_meta = detect_playground_foreground_candidates(
                                    s_xyz, self.cfg, ground_model=self.ground_model,
                                    is_acquisition=False, window_frames_actual=len(short_slices),
                                    search_subset_mask=near_s,
                                    fg_frame_ids=s_f_refs,
                                    fg_point_times=s_pt_times,
                                    background=self.background,
                                    raw_fg_xyz=s_xyz,
                                )
                        else:
                            s_cands, s_meta = detect_playground_foreground_candidates(
                                s_xyz, self.cfg, ground_model=self.ground_model,
                                is_acquisition=True, window_frames_actual=len(short_slices),
                                fg_frame_ids=s_f_refs,
                                fg_point_times=s_pt_times,
                                background=self.background,
                                raw_fg_xyz=s_xyz,
                            )
                    if s_cands:
                        candidates = s_cands
                        prop_meta = s_meta
                        search_mode = f"{search_mode}_short_fallback"
                        window_policy_reason = "UNLOCKED_SHORT_FALLBACK"
                        used_frame_refs = s_f_refs
                        used_pt_refs = s_p_refs
                        used_fg_count = len(s_xyz)
                        w_start_f = s_start_f
                        w_end_f = s_end_f
                        win_actual = len(short_slices)
                        w_span_s = s_span_s
                        online_dropped = s_dropped
                        win_point_times = s_pt_times
                        raw_mid_time_s = s_mid_t
            # Prevent a transient lost track from blinding the rest of the FOV for 10 s:
            # short-lived tracks (<= 5 hits) escape after 1.5 s; established tracks wait 3.5 s
            # before scanning full FOV under strict acquisition gates.
            lost_trk_ref = self.tracker.lost
            escape_age = 15 if (lost_trk_ref is not None and lost_trk_ref.direct_hits <= 5) else 35
            if not candidates and relock_spec is not None and relock_spec["age_frames"] >= escape_age:
                ff_cands, ff_meta = detect_playground_foreground_candidates(
                    win_xyz, self.cfg, ground_model=self.ground_model,
                    is_acquisition=True, window_frames_actual=win_actual,
                    fg_frame_ids=win_frame_refs,
                    fg_point_times=win_point_times,
                    background=self.background,
                    raw_fg_xyz=win_xyz,
                )
                if ff_cands:
                    candidates = ff_cands
                    prop_meta = ff_meta
                    search_mode = "controlled_relock_full_fov_escape"
            _stamp_measurement_time(candidates, win_point_times, False)

        # Strip numpy index arrays before handing candidate dicts to tracker,
        # while keeping a lookup map to export source refs if requested.
        best_refs_lookup = {}
        clean_candidates = []
        for idx_c, c in enumerate(candidates):
            body_fg = c["body_support_fg_indices"]
            out_fg = c["outside_box_fg_indices"]
            clean = {k: v for k, v in c.items() if k not in ("body_support_fg_indices", "outside_box_fg_indices")}
            clean["_cand_slot"] = idx_c
            clean_candidates.append(clean)
            best_refs_lookup[idx_c] = (body_fg, out_fg)

        row = self.tracker.step(
            frame_index=int(frame_index),
            time_s=float(time_s),
            candidates=clean_candidates,
            up_vector=up,
            forecast_step_frames=self.cfg.window.update_step_frames,
            just_expired_hint=just_expired,
        )

        if row["status"] == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
            seg = row["measured_segment_m"]
            new_anchor = CorridorAnchor.from_endpoints(
                seg[0], seg[1],
                radius_m=self.cfg.background.corridor_protect_radius_m,
                end_pad_m=self.cfg.background.corridor_protect_end_pad_m,
            )
            # Deduplicate nearly identical consecutive anchors (stationary wire) so
            # corridor_protect_3d does not re-check 15 overlapping copies every frame.
            if self._recent_anchors:
                prev_a = self._recent_anchors[-1]
                d_fwd = max(
                    sum((prev_a.p0[k] - new_anchor.p0[k]) ** 2 for k in range(3)),
                    sum((prev_a.p1[k] - new_anchor.p1[k]) ** 2 for k in range(3)),
                )
                d_rev = max(
                    sum((prev_a.p0[k] - new_anchor.p1[k]) ** 2 for k in range(3)),
                    sum((prev_a.p1[k] - new_anchor.p0[k]) ** 2 for k in range(3)),
                )
                if min(d_fwd, d_rev) <= 0.25 * 0.25:
                    self._recent_anchors.pop()
            self._recent_anchors.append(new_anchor)
            if self.include_refs and candidates:
                # Match the winning candidate closest to raw observed segment center (fallback stabilized center)
                raw_seg = row.get("raw_observed_segment_m")
                if raw_seg is not None:
                    rc = 0.5 * (
                        np.asarray(raw_seg[0], dtype=np.float64)
                        + np.asarray(raw_seg[1], dtype=np.float64)
                    )
                else:
                    rc = np.asarray(row["center_m"], dtype=np.float64)
                win_slot = min(
                    range(len(clean_candidates)),
                    key=lambda k: float(np.linalg.norm(np.asarray(clean_candidates[k]["center_m"]) - rc)),
                )
                body_fg, out_fg = best_refs_lookup[win_slot]
                row["body_support_refs"] = [
                    [int(used_frame_refs[i]), int(used_pt_refs[i])] for i in body_fg.tolist()
                ]
                row["outside_box_refs"] = [
                    [int(used_frame_refs[i]), int(used_pt_refs[i])] for i in out_fg.tolist()
                ]

        deskew_applied_final = bool(
            use_deskew
            and row["status"] == PLAYGROUND_STATUS_MEASURED
            and row.get("transition") == "TRACKING"
        )
        if use_deskew and not deskew_applied_final:
            fallback_reason = "ASSOC_REJECTED"
        final_vel_vec = deskew_velocity_used if deskew_applied_final else elig.shift_velocity_mps
        final_speed_perp = (
            float(np.linalg.norm(final_vel_vec))
            if (deskew_applied_final and final_vel_vec is not None)
            else elig.speed_perp_mps
        )

        win_ego_compensated, win_ego_status = _resolve_window_ego_status(win_slices)
        row.update({
            "is_causal": True,
            "search_mode": search_mode,
            "ego_motion_status": win_ego_status,
            "ego_motion_compensated": bool(win_ego_compensated),
            "window_frames_requested": int(win_req),
            "window_frames_actual": int(win_actual),
            "window_policy_reason": window_policy_reason,
            "window_start_frame": int(w_start_f),
            "window_end_frame": int(w_end_f),
            "window_span_s": round(float(w_span_s), 4),
            "ground_status": self.ground_model.status,
            "ground_reliable_max_range_m": self.ground_model.reliable_max_range_m,
            "foreground_points": int(used_fg_count),
            "background_voxels": int(self.background.background_voxel_count),
            "background_carved_voxels": int(self.background.carved_voxel_count),
            "online_static_cells": int(len(self.background.static_map.static_cells)),
            "online_protected_cells": int(len(self.background.static_map.protected_cells)),
            "online_static_dropped": int(online_dropped),
            "proposal_meta": prop_meta,
            "deskew_applied": deskew_applied_final,
            "deskew_eligible": bool(elig.eligible),
            "deskew_velocity_mps": [round(float(v), 4) for v in final_vel_vec] if final_vel_vec is not None else None,
            "deskew_speed_perp_mps": round(float(final_speed_perp), 4) if final_speed_perp is not None else None,
            "deskew_axial_speed_mps": round(float(elig.axial_speed_mps), 4) if elig.axial_speed_mps is not None else None,
            "deskew_mode": elig.deskew_mode if deskew_applied_final else None,
            "deskew_velocity_refined": bool(deskew_applied_final and deskew_velocity_refined),
            "deskew_window_frames": int(win_actual) if deskew_applied_final else 0,
            "deskew_rms_raw_vs_shifted": rms_compare,
            "deskew_fallback_reason": None if deskew_applied_final else fallback_reason,
            "deskew_dt_anomalies": int(dt_anomalies),
            "processing_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        })
        return row
