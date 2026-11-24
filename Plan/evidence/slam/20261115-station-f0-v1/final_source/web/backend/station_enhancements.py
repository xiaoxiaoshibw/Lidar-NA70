"""Controlled station enhancements, always preserving the B1 yaw coordinates.

E1 only changes grouping/selection. It cannot improve coordinates on common
points, and the reported geometry spectra are diagnostics, not pass thresholds.
"""
from __future__ import annotations

import hashlib
import json
import math
import copy
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def configuration() -> dict:
    # JSON is a YAML subset and follows the repository's dependency-free config convention.
    return json.loads(Path(__file__).with_suffix(".yaml").read_text(encoding="utf-8"))


def load_dwell_candidates(path: Path) -> tuple[list[dict], dict]:
    path = Path(path)
    data = path.read_bytes()
    candidates = json.loads(data)
    if not isinstance(candidates, list):
        raise ValueError("dwell candidates must be a list")
    return candidates, dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(),
        status="EXPLORATORY_QUATERNION_SPEED_CANDIDATES_NOT_REVIEWED_STATIC_TRUTH",
        selected_fields=["session", "id", "start_unix", "end_unix"],
        excluded_fields="candidate plane/yaw/leveling/old point selection are not used")


def geometry_diagnostics(points: np.ndarray, raw_points: np.ndarray, cfg: dict) -> dict:
    points = np.asarray(points, dtype=float)
    raw_points = np.asarray(raw_points, dtype=float)
    count = len(points)
    if not count:
        return dict(status="EMPTY", point_count=0)
    azimuth = np.degrees(np.arctan2(raw_points[:, 1], raw_points[:, 0]))
    elevation = np.degrees(np.arctan2(raw_points[:, 2], np.linalg.norm(raw_points[:, :2], axis=1)))
    bins = np.floor(np.column_stack((azimuth + 180, elevation + 90)) / cfg["angular_bin_deg"]).astype(np.int32)
    result = dict(status="DIAGNOSTIC_NOT_ACCEPTANCE", point_count=count,
                  angular_bins=int(len(np.unique(bins, axis=0))),
                  angular_bin_deg=cfg["angular_bin_deg"])
    budget = cfg["geometry_sample_budget"]
    sample = points[np.linspace(0, count-1, min(count, budget), dtype=int)]
    if len(sample) < cfg["normal_neighbors"]:
        return dict(**result, spectrum_status="INSUFFICIENT_POINTS")
    centered = sample - sample.mean(axis=0)
    covariance = centered.T @ centered / len(sample)
    values = np.linalg.eigvalsh(covariance)
    result["spatial_covariance_eigenvalues_m2"] = values.tolist()
    result["pca_minor_major_ratio"] = float(values[0] / values[-1]) if values[-1] > 0 else None
    tree = cKDTree(sample)
    queries = sample[np.linspace(0, len(sample)-1, min(len(sample), cfg["normal_sample_budget"]), dtype=int)]
    _, neighbors = tree.query(queries, k=cfg["normal_neighbors"], workers=-1)
    neighborhoods = sample[neighbors]
    neighborhoods -= neighborhoods.mean(axis=1, keepdims=True)
    covariances = np.einsum("nki,nkj->nij", neighborhoods, neighborhoods) / cfg["normal_neighbors"]
    _, vectors = np.linalg.eigh(covariances)
    normals = vectors[:, :, 0]
    radius = float(np.sqrt(np.mean(np.sum(queries**2, axis=1))))
    jacobian = np.column_stack((np.cross(queries, normals) / max(radius, np.finfo(float).eps), normals))
    spectrum = np.linalg.eigvalsh(jacobian.T @ jacobian / len(jacobian))
    result.update(point_to_plane_scaled_hessian_eigenvalues=spectrum.tolist(),
                  hessian_jacobian="[cross(point,normal)/rms_radius, normal]; unitless, estimated within this submap",
                  rotational_radius_m=radius, normal_count=len(queries),
                  normal_neighbors=cfg["normal_neighbors"],
                  observability_acceptance="NOT_FROZEN_NO_INDEPENDENT_NOISE_BASELINE")
    return result


def scale_basis(points: np.ndarray, time_s: np.ndarray, fit_indices: np.ndarray) -> dict:
    """Sample-limited static repeatability, using frozen fit source indices only."""
    points, time_s, fit_indices = np.asarray(points), np.asarray(time_s), np.asarray(fit_indices)
    if points.shape != (len(time_s), 3) or fit_indices.dtype.kind not in "iu" or not len(fit_indices):
        raise ValueError("invalid fit-point scale basis")
    if not np.isfinite(points).all() or not np.isfinite(time_s).all():
        raise ValueError("nonfinite scale basis")
    selected, times = points[fit_indices], time_s[fit_indices]
    duration = float(time_s.max())
    first, last = selected[times < duration / 3], selected[times > duration * 2 / 3]
    if not len(first) or not len(last) or len(selected) < 2:
        raise ValueError("missing independent static fit time blocks")
    forward = cKDTree(last).query(first, workers=-1)[0]
    reverse = cKDTree(first).query(last, workers=-1)[0]
    spacing = cKDTree(selected).query(selected, k=2, workers=-1)[0][:, 1]
    def summary(values):
        return dict(count=len(values), median_m=float(np.median(values)), p95_m=float(np.quantile(values, .95)))
    return dict(status="FIT_ONLY_SAMPLING_LIMITED_STATIC_REPEATABILITY_NOT_ACCURACY_THRESHOLD",
        fit_points=len(selected), first_third=summary(forward), last_third=summary(reverse),
        fit_sampling_spacing=summary(spacing), validation_used=False,
        accuracy_acceptance_threshold="NOT_ESTABLISHED_FROM_SPARSE_NEAREST_NEIGHBOR_REPEATABILITY",
        rationale=f"Finest .25m voxel is compared with {np.median(spacing):.6f}m median fit sample spacing; .5m and 1m form factors-of-two coarse levels. These are exploratory numerical resolutions, not validated physical noise bounds.",
        correspondence_policy="Original 1.2/.7m limits retained; no enlarged search radius to absorb failure",
        plan=dict(voxel_m=[1., .5, .25], normal_radius_m=[4., 2., 1.], correspondence_m=[1.2, .7, .7], tukey_k=.5))


def stationary_repeatability(positions, time_s, fit_indices):
    """Public runner name; positional order is positions, time_s, fit_indices."""
    return scale_basis(positions, time_s, fit_indices)


def multiscale_registration(source: np.ndarray, target: np.ndarray, initial=None,
                            cfg: dict | None = None) -> dict:
    """Fit-only ICP candidate; callers must retain/rollback by frozen validation.

    Source/target must already exclude validation source observations. Geometric
    gates alone do not authorize fusion. Per-level source representative indices
    preserve provenance; normal estimation uses a genuinely changing radius.
    """
    cfg = configuration()["e2a"] if cfg is None else cfg
    current = np.eye(4) if initial is None else np.asarray(initial, dtype=float).copy()
    source, target = np.asarray(source), np.asarray(target)
    if source.ndim != 2 or source.shape[1:] != (3,) or target.ndim != 2 or target.shape[1:] != (3,):
        raise ValueError("source and target must be Nx3")
    if not len(source) or not len(target) or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("empty or nonfinite ICP input")
    if current.shape != (4, 4) or not np.isfinite(current).all() or not np.allclose(current[3], [0, 0, 0, 1]):
        raise ValueError("invalid initial transform")
    if not cfg["enabled"]:
        return dict(candidate_transform=current, stages=[], lineage=[], status="DISABLED_B1_UNCHANGED",
                    fusion_authorized=False, validation_used_in_fit=False)
    if cfg["tukey_k"] != .5:
        raise ValueError("E2a preserves original Tukey k=0.5")
    voxels = np.asarray([level["voxel_m"] for level in cfg["levels"]], dtype=float)
    radii = np.asarray([level["normal_radius_m"] for level in cfg["levels"]], dtype=float)
    distances = np.asarray([level["correspondence_m"] for level in cfg["levels"]], dtype=float)
    if len(voxels) < 2 or not np.isfinite(np.r_[voxels, radii, distances]).all() or np.any(voxels <= 0) or np.any(radii <= 0) or np.any(distances <= 0):
        raise ValueError("invalid multiscale schedule")
    fixed_control = cfg.get("schedule_kind") == "B1_FIXED_SCALE_CONTROL"
    scale_order_valid = (np.all(voxels == .5) and np.all(radii == 2.)) if fixed_control else (np.all(np.diff(voxels) < 0) and np.all(np.diff(radii) < 0))
    if not scale_order_valid or np.any(distances > 1.2):
        raise ValueError("E2a requires decreasing voxel/normal scales without wider correspondences")
    import open3d as o3d
    from .station_baseline import to_open3d, voxel_downsample
    stages, lineage = [], []
    for number, level in enumerate(cfg["levels"]):
        src, src_ids = voxel_downsample(source, level["voxel_m"])
        dst, dst_ids = voxel_downsample(target, level["voxel_m"])
        lineage.append(dict(source_indices=src_ids, target_indices=dst_ids))
        record = dict(level=number, **level, source_points=len(src), target_points=len(dst),
                      tukey_k=cfg["tukey_k"], normal_max_nn=cfg["normal_max_nn"], before=current.tolist())
        if len(src) < 3 or len(dst) < 3:
            record.update(accepted=False, reasons=["insufficient_points"], after=current.tolist())
            stages.append(record)
            continue
        source_cloud, target_cloud = to_open3d(src), to_open3d(dst)
        target_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=level["normal_radius_m"], max_nn=cfg["normal_max_nn"]))
        candidate = o3d.pipelines.registration.registration_icp(source_cloud, target_cloud,
            level["correspondence_m"], current,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(
                o3d.pipelines.registration.TukeyLoss(k=cfg["tukey_k"])),
            o3d.pipelines.registration.ICPConvergenceCriteria(relative_fitness=cfg["relative_fitness"],
                relative_rmse=cfg["relative_rmse"], max_iteration=cfg["max_iteration"]))
        matrix = np.asarray(candidate.transformation)
        delta = matrix @ np.linalg.inv(current)
        yaw = math.degrees(math.atan2(delta[1, 0], delta[0, 0]))
        translation = float(np.linalg.norm(delta[:3, 3]))
        reasons = []
        if not np.isfinite(matrix).all(): reasons.append("nonfinite_candidate")
        if not candidate.fitness >= cfg["min_fitness"]: reasons.append("fitness_below_original_gate")
        if not abs(yaw) < cfg["max_abs_yaw_deg"]: reasons.append("yaw_outside_original_gate")
        if not translation < cfg["max_translation_m"]: reasons.append("translation_outside_original_gate")
        if not reasons:
            current = matrix.copy()
        record.update(candidate=matrix.tolist(), incremental_transform=delta.tolist(),
            fitness=float(candidate.fitness), inlier_rmse_m=float(candidate.inlier_rmse),
            delta_yaw_deg=yaw, delta_translation_m=translation, accepted=not reasons,
            reasons=reasons or ["original_geometric_gates_passed_validation_still_required"], after=current.tolist())
        stages.append(record)
    return dict(candidate_transform=current, stages=stages, lineage=lineage,
                status="CANDIDATE_REQUIRES_INDEPENDENT_VALIDATION", fusion_authorized=False,
                validation_used_in_fit=False, source_points=len(source), target_points=len(target))


def multiscale_pair(source_fit, target_fit, initial_transform=None, cfg=None):
    """E2a on, with the same fit-only pair contract as the fixed-scale control."""
    settings = copy.deepcopy(configuration()["e2a"] if cfg is None else cfg)
    settings["enabled"] = True
    return multiscale_registration(source_fit, target_fit, initial_transform, settings)


def single_scale_pair(source_fit, target_fit, initial_transform=None, cfg=None):
    """E2a off control: same fit selection/initial pose, original .5m/2m scales."""
    settings = copy.deepcopy(configuration()["e2a"] if cfg is None else cfg)
    settings.update(enabled=True, schedule_kind="B1_FIXED_SCALE_CONTROL", levels=[
        dict(voxel_m=.5, normal_radius_m=2., correspondence_m=1.2),
        dict(voxel_m=.5, normal_radius_m=2., correspondence_m=.7)])
    return multiscale_registration(source_fit, target_fit, initial_transform, settings)


def organize_submaps(inputs: list[dict], baseline_sessions: list, dwell_candidates: list[dict],
                     cfg: dict | None = None) -> dict:
    cfg = configuration() if cfg is None else cfg
    e1 = cfg["e1"]
    if e1["reestimate_dwell_yaw"] or e1["use_quaternions"]:
        raise ValueError("Y1/Q1 require separate experiments; E1 preserves B1 point yaw")
    if e1["include_rotation_segments"]:
        raise ValueError("rotation fusion requires a separate quality gate")
    if e1["angular_bin_deg"] <= 0 or e1["geometry_sample_budget"] < 3 or e1["normal_neighbors"] < 3:
        raise ValueError("invalid geometry diagnostic configuration")
    by_index = {item["index"]: item for item in inputs}
    sessions = {session.index: session for session in baseline_sessions}
    if by_index.keys() != sessions.keys():
        raise ValueError("input/baseline session mismatch")
    if not e1["enabled"]:
        return dict(variants={}, dwell_masks={index: np.ones(len(session.points), dtype=bool)
            for index, session in sessions.items()},
            report=dict(version=cfg["version"], status="DISABLED_B1_UNCHANGED"))
    result = dict(variants={}, dwell_masks={}, report=dict(version=cfg["version"],
        coordinate_changes="NONE: B1 point yaw and session transforms unchanged",
        common_point_geometric_improvement="EXACTLY_ZERO_BY_CONSTRUCTION",
        Y1=False, Q1=False, rotation_fusion=False, sessions=[]))
    dwell_groups = {}
    for index, session in sessions.items():
        item = by_index[index]
        if len(item["points"]) != len(session.points):
            raise ValueError("input/baseline source point correspondence mismatch")
        mask = np.zeros(len(session.points), dtype=bool)
        groups = []
        selected_candidates = sorted([candidate for candidate in dwell_candidates if candidate["session"] == item["session_id"]],
                                     key=lambda value: value["start_unix"])
        previous_end = -np.inf
        for candidate in selected_candidates:
            start, end = float(candidate["start_unix"]), float(candidate["end_unix"])
            if not np.isfinite([start, end]).all() or start >= end or start <= previous_end:
                raise ValueError("invalid or overlapping dwell intervals")
            previous_end = end
            selected = (item["time_absolute"] >= start) & (item["time_absolute"] <= end)
            mask |= selected
            groups.append((candidate, np.flatnonzero(selected)))
        result["dwell_masks"][index] = mask
        dwell_groups[index] = groups
        result["report"]["sessions"].append(dict(session=index, source_points=len(mask),
            static_candidate_points=int(mask.sum()), rotation_or_settling_points=int((~mask).sum()),
            coverage_loss=float(np.mean(~mask)), dwell_count=len(groups),
            classification="EXPLORATORY_DWELL_CANDIDATES; complement is rotation_or_settling_or_unknown"))
    for length in e1["window_lengths_s"]:
        if length is not None and (not np.isfinite(length) or length <= 0):
            raise ValueError("window length must be positive or null for whole dwell")
        name = "whole_dwell" if length is None else f"{length:g}s"
        submaps, records, memberships = [], [], {}
        for index, session in sessions.items():
            item = by_index[index]
            memberships[index] = np.full(len(session.points), -1, dtype=np.int32)
            # Session transform includes B1 final ground. This fixed transform is
            # diagnostic only; no submap is independently leveled or reestimated.
            transform = session.transform
            for candidate, dwell_indices in dwell_groups[index]:
                start, end = float(candidate["start_unix"]), float(candidate["end_unix"])
                edges = np.array([start, end]) if length is None else np.r_[np.arange(start, end, length), end]
                for part, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                    times = item["time_absolute"][dwell_indices]
                    keep = (times >= lo) & ((times <= hi) if part == len(edges)-2 else (times < hi))
                    selected = dwell_indices[keep]
                    if not len(selected):
                        continue
                    identifier = len(submaps)
                    memberships[index][selected] = identifier
                    points = session.points[selected].astype(float) @ transform[:3, :3].T + transform[:3, 3]
                    geometry = geometry_diagnostics(points, item["points"][selected], e1)
                    record = dict(submap=identifier, capture=item["session_id"], session=index,
                                  dwell=candidate["id"], window=part, start_unix=float(lo), end_unix=float(hi),
                                  duration_s=float(hi-lo), points=len(selected), geometry=geometry,
                                  state="DWELL_CANDIDATE", yaw_source="B1_UNCHANGED")
                    submaps.append(dict(**record, indices=selected))
                    records.append(record)
        result["variants"][name] = dict(submaps=submaps, point_submap_ids=memberships,
                                        report=dict(submap_count=len(records), submaps=records))
    return result
