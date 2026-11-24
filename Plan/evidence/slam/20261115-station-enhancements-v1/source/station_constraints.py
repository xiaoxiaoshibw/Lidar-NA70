"""Experimental solver-side station priors and small-submap pose graph.

This module is an explicit enhancement of the shared mapping path, never the
B1 baseline. Installation lever arms and prior scales are assumptions, not
field calibration. Independent validation remains a caller-side veto.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def configuration(overrides=None):
    cfg = json.loads(Path(__file__).with_suffix(".yaml").read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        if key not in cfg:
            raise ValueError(f"Unknown station constraint parameter: {key}")
        if isinstance(cfg[key], str):
            if value != cfg[key]:
                raise ValueError(f"Frozen constraint identity cannot change: {key}")
        elif isinstance(cfg[key], list):
            if (not isinstance(value, list) or len(value) != len(cfg[key])
                    or not np.isfinite(value).all()
                    or any(x < 0 if key == "lever_sensitivity_m" else x <= 0 for x in value)):
                raise ValueError(f"Invalid station constraint parameter: {key}")
            cfg[key] = value
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid station constraint parameter: {key}")
        else:
            cfg[key] = value
    return cfg


def _points(points, name):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"{name} must be finite Nx3")
    return points


def _pose(pose, name="pose"):
    pose = np.asarray(pose, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-9)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)):
        raise ValueError(f"{name} must be a finite rigid homogeneous transform")
    return pose


def _sample(points, maximum):
    if len(points) <= maximum:
        return points
    return points[np.linspace(0, len(points) - 1, int(maximum), dtype=np.int64)]


def _move(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def _delta(values):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(values[:3]).as_matrix()
    pose[:3, 3] = values[3:]
    return pose


def lever_expected_translation(nominal_yaw_deg, lever_m):
    """Existing T_map_axis Rz T_axis_lidar expression with zero-angle t=0.

    The axis is ASSUMED parallel to the pre-level map +Z. Both its direction
    and the lever vector need field calibration before physical acceptance.
    """
    from .turntable import turntable_pose
    lever = np.asarray(lever_m, dtype=np.float64)
    if lever.shape != (3,) or not np.isfinite(lever).all() or not np.isfinite(nominal_yaw_deg):
        raise ValueError("finite nominal yaw and three-component lever are required")
    calibration = {"map_turntable": {"translation_m": (-lever).tolist(), "rpy_deg": [0, 0, 0]},
                   "turntable_lidar": {"translation_m": lever.tolist(), "rpy_deg": [0, 0, 0]}}
    return turntable_pose(float(nominal_yaw_deg), calibration)[:3, 3]


def _prior(pose, nominal_yaw_deg, lever_m, cfg, prior_scale):
    translation = lever_expected_translation(nominal_yaw_deg, lever_m)
    rotation = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
    return np.r_[rotation / np.radians(cfg["attitude_sigma_deg"]) / prior_scale,
                 (pose[:3, 3] - translation) / cfg["station_sigma_m"] / prior_scale]


def _bounds(cfg):
    return np.r_[np.radians(cfg["increment_rotation_bounds_deg"]),
                 np.full(3, cfg["increment_translation_bound_m"])]


def _tukey_weights(residual, k):
    scaled = residual / k
    return np.where(np.abs(scaled) < 1, (1 - scaled**2)**2, 0.0)


def geometry_observability(source_fit, target_fit, pose, cfg=None):
    """Geometric rank at an independently fitted pair, without prior rows."""
    from .mapping import estimate_normals
    from .registration_se2 import point_to_plane_observability
    cfg = configuration(cfg)
    source = _sample(_points(source_fit, "source_fit"), cfg["maximum_source_points"])
    target = _sample(_points(target_fit, "target_fit"), cfg["maximum_target_points"])
    if min(len(source), len(target)) < 3:
        return dict(rank=0, correspondence_count=0, reason="insufficient_geometry")
    moved = _move(source, _pose(pose))
    distances, indices = cKDTree(target).query(moved, workers=1)
    normal = estimate_normals(target, int(cfg["normal_neighbors"]))[indices]
    error = np.einsum("ij,ij->i", moved-target[indices], normal)
    use = (distances < cfg["correspondence_m"]) & (_tukey_weights(error, cfg["tukey_k_m"]) > 0)
    result = point_to_plane_observability(moved[use], normal[use], cfg["weak_eigenvalue_ratio"])
    result.update(correspondence_count=int(use.sum()), rank_excludes_priors=True)
    return result


def _correction_diagnostics(candidate, initial, values, cfg):
    rotation = float(np.degrees(np.linalg.norm(Rotation.from_matrix(candidate[:3, :3]).as_rotvec())))
    translation = float(np.linalg.norm(candidate[:3, 3]))
    incremental_rotation = float(np.degrees(np.linalg.norm(values[:3])))
    incremental_translation = float(np.linalg.norm(values[3:]))
    ratio = np.abs(values) / _bounds(cfg)
    saturated = bool(np.any(ratio >= cfg["boundary_saturation_ratio"]))
    reasons = []
    if saturated:
        reasons.append("solver_boundary_saturated")
    if rotation > cfg["cumulative_rotation_bound_deg"]:
        reasons.append("cumulative_rotation_exceeds_assumed_envelope")
    if translation > cfg["cumulative_translation_bound_m"]:
        reasons.append("cumulative_translation_exceeds_assumed_envelope")
    return dict(increment_rotation_deg=incremental_rotation, increment_translation_m=incremental_translation,
                cumulative_rotation_deg=rotation, cumulative_translation_m=translation,
                parameter_boundary_ratios=ratio.tolist(), boundary_saturated=saturated,
                before=initial.tolist(), candidate=candidate.tolist(), reasons=reasons)


def constrained_pair(source_fit, target_fit, initial_transform, cfg=None,
                     nominal_yaw_deg=0.0, lever_m=None, prior_scale=1.0):
    """Fit only supplied fitting points; no validation points enter the solver.

    Correspondences and Tukey IRLS weights are frozen within each bounded
    least-squares call. Translation/attitude priors are residuals in that same
    objective, rather than checks appended to an unconstrained ICP result.
    """
    from .mapping import estimate_normals
    from .registration_se2 import point_to_plane_observability
    cfg = configuration(cfg)
    lever_m = [0.0, 0.0, 0.0] if lever_m is None else list(lever_m)
    if not np.isfinite(prior_scale) or prior_scale <= 0:
        raise ValueError("prior_scale must be finite and positive")
    expected_translation = lever_expected_translation(nominal_yaw_deg, lever_m)
    initial = _pose(initial_transform, "initial_transform")
    source = _sample(_points(source_fit, "source_fit"), cfg["maximum_source_points"])
    target = _sample(_points(target_fit, "target_fit"), cfg["maximum_target_points"])
    history = []
    if min(len(source), len(target)) < cfg["minimum_correspondences"]:
        return dict(accepted=False, candidate_transform=initial, final_transform=initial,
                    diagnostics=dict(reasons=["insufficient_fit_points"], history=history))
    normals = estimate_normals(target, int(cfg["normal_neighbors"]))
    tree = cKDTree(target)
    values = np.zeros(6)
    bounds = _bounds(cfg)
    latest_observability = None
    latest_result = None
    rejection = []
    for iteration in range(int(cfg["outer_iterations"])):
        current = _delta(values) @ initial
        moved = _move(source, current)
        distances, indices = tree.query(moved, workers=1)
        use = distances < cfg["correspondence_m"]
        if use.sum() < cfg["minimum_correspondences"]:
            rejection.append("insufficient_correspondences")
            break
        matched, normal = target[indices[use]], normals[indices[use]]
        error = np.einsum("ij,ij->i", moved[use] - matched, normal)
        weights = _tukey_weights(error, cfg["tukey_k_m"])
        if np.count_nonzero(weights) < cfg["minimum_correspondences"]:
            rejection.append("insufficient_tukey_supported_correspondences")
            break
        latest_observability = point_to_plane_observability(moved[use][weights > 0], normal[weights > 0], cfg["weak_eigenvalue_ratio"])
        fit_source = source[use]
        def objective(candidate_values):
            pose = _delta(candidate_values) @ initial
            geometry = np.einsum("ij,ij->i", _move(fit_source, pose) - matched, normal) * np.sqrt(weights)
            return np.r_[geometry, _prior(pose, nominal_yaw_deg, lever_m, cfg, prior_scale)]
        previous = values.copy()
        latest_result = least_squares(objective, values, bounds=(-bounds, bounds), method="trf",
            ftol=cfg["solver_ftol"], xtol=cfg["solver_xtol"], gtol=cfg["solver_gtol"],
            max_nfev=int(cfg["max_nfev"]), x_scale=bounds, loss="linear")
        values = latest_result.x
        history.append(dict(iteration=iteration, correspondences=int(use.sum()),
            tukey_supported=int(np.count_nonzero(weights)), geometry_rank=latest_observability["rank"],
            solver_success=bool(latest_result.success), solver_status=int(latest_result.status),
            nfev=int(latest_result.nfev), cost=float(latest_result.cost),
            values=values.tolist(), incremental_update=(values-previous).tolist(),
            geometry_rms_before_m=float(np.sqrt(np.mean(error**2))),
            objective_priors_entered=True))
    candidate = _delta(values) @ initial
    diagnostics = _correction_diagnostics(candidate, initial, values, cfg)
    rejection.extend(diagnostics["reasons"])
    if latest_observability is None or latest_observability["rank"] < cfg["minimum_geometry_rank"]:
        rejection.append("degenerate_geometry_prior_does_not_establish_observability")
    if latest_result is None or not latest_result.success:
        rejection.append("least_squares_not_converged")
    diagnostics.update(reasons=list(dict.fromkeys(rejection)), history=history,
        observability=latest_observability, parameter_status=cfg["parameter_status"],
        nominal_yaw_deg=float(nominal_yaw_deg), lever_m=lever_m, prior_scale=float(prior_scale),
        expected_translation_m=expected_translation.tolist(),
        station_prior_sigma_m=cfg["station_sigma_m"] * prior_scale,
        attitude_prior_sigma_deg=(np.asarray(cfg["attitude_sigma_deg"]) * prior_scale).tolist(),
        prior_residuals=_prior(candidate, nominal_yaw_deg, lever_m, cfg, prior_scale).tolist(),
        final_validation="NOT_EVALUATED_CALLER_MUST_REVIEW_INDEPENDENT_POINTS",
        source_fit_count=len(source), target_fit_count=len(target),
        robust_loss="Tukey_IRLS_k_0.5m_default_unchanged", geometry_rank_excludes_priors=True)
    accepted = not rejection
    return dict(accepted=accepted, candidate_transform=candidate,
                final_transform=candidate if accepted else initial, diagnostics=diagnostics)


def _components(count, edges):
    adjacent = [set() for _ in range(count)]
    for edge in edges:
        if edge["accepted"]:
            adjacent[edge["source"]].add(edge["target"])
            adjacent[edge["target"]].add(edge["source"])
    components, seen = [], set()
    for index in range(count):
        if index in seen:
            continue
        pending, group = [index], []
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node); group.append(node)
            pending.extend(adjacent[node] - seen)
        components.append(sorted(group))
    return components


def _edge_error(source, target, measurement, cfg):
    prediction = np.linalg.inv(target) @ source
    error = np.linalg.inv(measurement) @ prediction
    return np.r_[Rotation.from_matrix(error[:3, :3]).as_rotvec() / np.radians(cfg["graph_rotation_sigma_deg"]),
                 error[:3, 3] / cfg["graph_translation_sigma_m"]]


def optimize_station_graph(node_poses, edges, cfg=None, nominal_yaws=None, lever_m=None):
    """Small bounded joint problem; every disconnected component keeps its gauge.

    Only independently reviewed geometric measurements enter the objective.
    Similar headings and adjacent timestamps are never evidence for an edge.
    """
    cfg = configuration(cfg)
    poses = [_pose(p, f"node_{i}") for i, p in enumerate(node_poses)]
    if not poses:
        raise ValueError("at least one node pose is required")
    nominal_yaws = np.zeros(len(poses)) if nominal_yaws is None else np.asarray(nominal_yaws, dtype=float)
    if nominal_yaws.shape != (len(poses),) or not np.isfinite(nominal_yaws).all():
        raise ValueError("one finite nominal yaw is required per graph node")
    lever_m = [0.0, 0.0, 0.0] if lever_m is None else list(lever_m)
    lever_expected_translation(0, lever_m)
    records = []
    for index, original in enumerate(edges):
        edge = copy.deepcopy(original)
        edge["edge_index"] = index
        edge["accepted"] = False
        reasons = []
        source, target = edge.get("source"), edge.get("target")
        if (not isinstance(source, int) or not isinstance(target, int)
                or min(source, target) < 0 or max(source, target) >= len(poses) or source == target):
            reasons.append("invalid_edge_nodes")
        if original.get("accepted") is not True:
            reasons.append("upstream_geometry_rejected")
        if original.get("independent") is not True:
            reasons.append("independent_geometry_evidence_missing")
        reviews = original.get("forward", {}).get("accepted") is True and original.get("reverse", {}).get("accepted") is True
        if not reviews:
            reasons.append("independent_bidirectional_validation_not_passed")
        if not isinstance(original.get("geometry_rank"), int) or original["geometry_rank"] < cfg["minimum_geometry_rank"]:
            reasons.append("geometry_edge_rank_unknown_or_degenerate")
        weight = edge.get("weight", 1.0)
        if not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight <= 0:
            reasons.append("invalid_edge_weight")
        try:
            measurement = _pose(edge.get("measurement"), "edge_measurement")
            edge["measurement"] = measurement.tolist()
        except (ValueError, TypeError):
            reasons.append("invalid_edge_measurement")
        edge.update(accepted=not reasons, reasons=reasons or ["independent_geometry_review_passed"],
                    status="accepted" if not reasons else "rejected", weight=weight)
        records.append(edge)
    initial_components = _components(len(poses), records)
    history = []
    candidate = [p.copy() for p in poses]
    accepted_solver = True
    for pass_index in range(2):
        components = _components(len(poses), records)
        anchors = {group[0] for group in components}
        free = [i for i in range(len(poses)) if i not in anchors]
        active = [e for e in records if e["accepted"]]
        if not free or not active:
            accepted_solver = False
            break
        bound = np.tile(_bounds(cfg), len(free))
        def decode(values):
            result = [p.copy() for p in poses]
            for index, node in enumerate(free):
                result[node] = _delta(values[index*6:(index+1)*6]) @ poses[node]
            return result
        def geometry(values):
            transformed = decode(values)
            return np.concatenate([np.sqrt(edge["weight"]) * _edge_error(transformed[edge["source"]],
                transformed[edge["target"]], np.asarray(edge["measurement"]), cfg) for edge in active])
        def objective(values):
            transformed = decode(values)
            return np.r_[geometry(values), np.concatenate([_prior(transformed[i], nominal_yaws[i], lever_m, cfg, 1.0) for i in free])]
        fit = least_squares(objective, np.zeros(6*len(free)), bounds=(-bound, bound), method="trf",
            x_scale=bound, max_nfev=int(cfg["graph_max_nfev"]), ftol=cfg["solver_ftol"],
            xtol=cfg["solver_xtol"], gtol=cfg["solver_gtol"], loss="soft_l1")
        candidate = decode(fit.x)
        saturated = bool(np.any(np.abs(fit.x) >= cfg["boundary_saturation_ratio"] * bound))
        violations = []
        for node in free:
            values = fit.x[free.index(node)*6:(free.index(node)+1)*6]
            violation = _correction_diagnostics(candidate[node], poses[node], values, cfg)
            if violation["reasons"]:
                violations.append(dict(node=node, **violation))
        revoked = []
        for edge in active:
            residual = _edge_error(candidate[edge["source"]], candidate[edge["target"]], np.asarray(edge["measurement"]), cfg)
            edge["normalized_residual_before"] = _edge_error(poses[edge["source"]], poses[edge["target"]], np.asarray(edge["measurement"]), cfg).tolist()
            edge["normalized_residual_after"] = residual.tolist()
            if np.linalg.norm(residual) > cfg["graph_edge_outlier_sigma"]:
                edge.update(accepted=False, status="revoked", reasons=["joint_geometry_residual_inconsistent"])
                revoked.append(edge["edge_index"])
        history.append(dict(pass_index=pass_index, components=components, anchors=sorted(anchors),
            free_nodes=free, solver_success=bool(fit.success), cost=float(fit.cost), nfev=int(fit.nfev),
            boundary_saturated=saturated, cumulative_violations=violations, revoked_edge_indices=revoked,
            optimization_values=fit.x.tolist(), priors_inside_objective=True))
        accepted_solver = bool(fit.success and not saturated and not violations)
        if not revoked:
            break
    components = _components(len(poses), records)
    reasons = []
    if not any(e["accepted"] for e in records):
        reasons.append("no_reliable_geometry_edges")
    if len(components) > 1:
        reasons.append("graph_disconnected_components_preserved")
    if not accepted_solver:
        reasons.append("solver_or_station_envelope_gate_failed")
    if history and history[-1]["revoked_edge_indices"]:
        reasons.append("edges_revoked_without_stable_resolve")
    accepted = not reasons
    return dict(accepted=accepted, candidate_poses=candidate,
        final_poses=candidate if accepted else poses, components=components, initial_components=initial_components,
        edges=records, diagnostics=dict(reasons=reasons, history=history,
            parameter_status=cfg["parameter_status"], nominal_yaws_deg=nominal_yaws.tolist(), lever_m=lever_m,
            translation_edge_sigma_m=cfg["graph_translation_sigma_m"], rotation_edge_sigma_deg=cfg["graph_rotation_sigma_deg"],
            final_validation="NOT_EVALUATED_CALLER_MUST_REVIEW_INDEPENDENT_POINTS",
            anchors_are_coordinate_gauges_not_station_priors=True, priors_inside_objective=True),
        loop_closure_used=False,
        loop_claim="No edge is promoted to a reliable physical revisit merely by entering a graph")
