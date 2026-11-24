"""Faithful PCAP-adapted NA70 B0/B1 numerical core.

Arithmetic helpers are copied from the read-only build_lidar_slam.py whose
SHA-256 is recorded in station_baseline.yaml. B1 changes only the confirmed
near/sample ground-inlier indexing defect; logging adds no numerical updates.
This is the one baseline core used by mapping and its offline runner.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import numpy as np
import open3d as o3d
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

@dataclass
class Session:
    name: str
    label: str
    folder: Path
    index: int
    points: np.ndarray
    intensity: np.ndarray
    time_s: np.ndarray
    imu_t: np.ndarray
    imu_yaw: np.ndarray
    lidar_start: float
    deskew_yaw: np.ndarray
    raw_points: np.ndarray
    source: dict
    correction: np.ndarray
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    scan_stats: dict = field(default_factory=dict)
    icp_stats: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)

def rot_z(degrees: float | np.ndarray) -> np.ndarray:
    """Return a z rotation matrix, or an (N, 3, 3) stack for an array."""
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if np.ndim(c) == 0:
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out = np.zeros((len(c), 3, 3), dtype=np.float64)
    out[:, 0, 0] = c
    out[:, 0, 1] = -s
    out[:, 1, 0] = s
    out[:, 1, 1] = c
    out[:, 2, 2] = 1.0
    return out

def apply_rot_z(points: np.ndarray, degrees: float | np.ndarray) -> np.ndarray:
    """Rotate XYZ points around Z without allocating an Nx3x3 matrix."""
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    x = points[:, 0].astype(np.float64, copy=False)
    y = points[:, 1].astype(np.float64, copy=False)
    out = np.empty_like(points, dtype=np.float32)
    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y
    out[:, 2] = points[:, 2]
    return out

def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    xyz = points.astype(np.float64, copy=False) @ transform[:3, :3].T
    xyz += transform[:3, 3]
    return xyz.astype(np.float32)

def jsonable(value):
    """Recursively convert NumPy values into standard JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value

def unique_sorted_time(
    times: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average duplicate timestamps and return a strictly sorted sequence."""
    order = np.argsort(times, kind="stable")
    times = times[order]
    values = values[order]
    unique, inverse = np.unique(times, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    return unique, sums / np.maximum(counts, 1)

def deskew_yaw(
    lidar_time: np.ndarray,
    imu_time: np.ndarray,
    imu_yaw: np.ndarray,
    step_s: float = 0.25,
    static_rate_deg_s: float = 0.25,
    minimum_static_s: float = 0.75,
) -> np.ndarray:
    """Use measured yaw while moving and remove stationary IMU drift.

    The previous implementation treated every interval below 2 deg/s as
    stationary.  That can erase slow real rotations.  This version detects
    motion on a smoothed rate curve and only replaces genuinely static runs
    with their robust median.
    """
    yaw = np.interp(lidar_time, imu_time, imu_yaw)
    grid = np.arange(
        math.floor(float(imu_time[0]) * 2) / 2,
        math.ceil(float(imu_time[-1]) * 2) / 2 + step_s,
        step_s,
    )
    grid_yaw = np.interp(grid, imu_time, imu_yaw)
    window = max(3, int(round(1.0 / step_s)))
    if window % 2 == 0:
        window += 1
    smooth_yaw = median_filter(grid_yaw, size=window, mode="nearest")
    rate = np.abs(np.gradient(smooth_yaw, grid))
    static = rate < static_rate_deg_s

    stabilized_grid = grid_yaw.copy()
    starts = np.flatnonzero(np.diff(np.r_[False, static, False]))
    for start, stop in zip(starts[::2], starts[1::2]):
        if (stop - start) * step_s >= minimum_static_s:
            stabilized_grid[start:stop] = np.median(grid_yaw[start:stop])

    return np.interp(lidar_time, grid, stabilized_grid)

def voxel_downsample(
    points: np.ndarray, voxel: float, intensity: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    keys = np.floor(points / voxel).astype(np.int64)
    _, indices = np.unique(keys, axis=0, return_index=True)
    if intensity is None:
        return points[indices], indices
    return points[indices], intensity[indices]

def score_yaw(
    sample: np.ndarray,
    tree: cKDTree,
    delta_deg: float,
    overlap_mask: np.ndarray,
    threshold: float,
    overlap_min_points: int = 200,
) -> tuple[float, float]:
    moved = apply_rot_z(sample, delta_deg)
    distances, _ = tree.query(moved, k=1, workers=-1)
    if overlap_mask.sum() >= overlap_min_points:
        distances = distances[overlap_mask]
    hit = float(np.mean(distances < threshold))
    median = float(np.median(distances))
    return hit, median

def to_open3d(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return cloud

def write_cloud_ply(
    path: Path,
    points: np.ndarray,
    intensity: np.ndarray,
    session: np.ndarray,
    time_s: np.ndarray | None = None,
    comment: str = "NA70 registered lidar map",
) -> None:
    fields = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("session", "u1"),
    ]
    if time_s is not None:
        fields.append(("time_s", "<f4"))
    data = np.empty(len(points), dtype=fields)
    data["x"], data["y"], data["z"] = points.T
    data["intensity"] = intensity
    data["session"] = session
    if time_s is not None:
        data["time_s"] = time_s
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment {comment}",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "property float intensity",
        "property uchar session",
    ]
    if time_s is not None:
        header.append("property float time_s")
    header.append("end_header")
    with path.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())


def load_config(path: Path | None = None) -> dict:
    """JSON is a YAML subset, matching the existing mapping config loader."""
    return json.loads((path or Path(__file__).with_suffix(".yaml")).read_text(encoding="utf-8"))


def configuration(overrides: dict | None = None) -> dict:
    """Validate a partial override against the versioned baseline contract."""
    default = load_config()
    def merge(base, patch, prefix=""):
        if not isinstance(patch, dict):
            raise ValueError(f"{prefix or 'station_config'} must be an object")
        for key, value in patch.items():
            name = f"{prefix}.{key}" if prefix else key
            if key not in base:
                raise ValueError(f"Unknown station parameter: {name}")
            if isinstance(base[key], dict):
                merge(base[key], value, name)
            elif isinstance(base[key], str):
                if value != base[key]:
                    raise ValueError(f"Frozen baseline identity cannot change: {name}")
            elif isinstance(base[key], list):
                if not isinstance(value, list) or not value or any(not isinstance(x, (int, float)) or not np.isfinite(x) or x <= 0 for x in value):
                    raise ValueError(f"Invalid station parameter: {name}")
                base[key] = value
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid station parameter: {name}")
                if isinstance(base[key], int) and not isinstance(value, int):
                    raise ValueError(f"Station parameter must be integral: {name}")
                base[key] = value
    merge(default, overrides or {})
    if default["range_min_m"] >= default["range_max_m"]:
        raise ValueError("range_min_m must be below range_max_m")
    return default


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Fixed-station mapping cancelled")


def _notify(progress, stage, **detail):
    if progress is not None:
        progress({"stage": stage, **detail})


def prepare_sessions(inputs: list[dict], config: dict) -> tuple[list[Session], float]:
    if not inputs or inputs[0]["label"] != "正中":
        raise ValueError("The center capture must be the first reference session")
    sessions = []
    for item in inputs:
        points = np.asarray(item["points"], dtype=np.float32)
        time_s = np.asarray(item["time_s"], dtype=np.float32)
        intensity = np.asarray(item["intensity"], dtype=np.float32)
        imu_t = np.asarray(item["imu_t"], dtype=np.float64)
        imu_yaw = np.asarray(item["imu_yaw"], dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or len(time_s) != len(points) or len(intensity) != len(points)):
            raise ValueError("Nonempty finite Nx3 points and matching time/intensity are required")
        if (not np.isfinite(points).all() or not np.isfinite(time_s).all()
                or not np.isfinite(intensity).all() or len(imu_t) < 2
                or imu_t.shape != imu_yaw.shape or not np.isfinite(imu_t).all()
                or not np.isfinite(imu_yaw).all() or np.any(np.diff(imu_t) <= 0)):
            raise ValueError("Invalid points/time or IMU timeline; do not silently repair inputs")
        # Match original PLY float32 t -> float64 plus the exact start event.
        absolute_time = time_s.astype(np.float64) + float(item["lidar_start"])
        yaw = deskew_yaw(absolute_time, imu_t, imu_yaw, **config["deskew"])
        sessions.append(Session(
            name=item.get("name", item.get("session_id", str(len(sessions)))),
            label=item["label"], folder=Path(item["folder"]),
            index=int(item["index"]), points=points.copy(),
            intensity=intensity, time_s=time_s, imu_t=imu_t, imu_yaw=imu_yaw,
            lidar_start=float(item["lidar_start"]), deskew_yaw=yaw,
            raw_points=points, source=item.get("source", {}),
            correction=np.zeros(len(points), dtype=np.float64)))
    reference_yaw = float(np.median(sessions[0].deskew_yaw))
    for session in sessions:
        session.deskew_yaw -= reference_yaw
        session.points = apply_rot_z(session.points, session.deskew_yaw)
    return sessions, reference_yaw


def align_scans(sessions, config, observations, progress=None, cancelled=None):
    """Original one-second coarse/fine yaw search with side-channel records."""
    cfg = config["scan"]
    map_points, _ = voxel_downsample(sessions[0].points, cfg["target_voxel_m"])
    tree = cKDTree(map_points)
    rng = np.random.default_rng(config["numpy_scan_seed"])
    for session in sessions[1:]:
        span = cfg["return_span_deg"] if session.label == "左到右到左" else cfg["ordinary_span_deg"]
        centers, offsets, hits, medians, overlaps = [], [], [], [], []
        records = []
        duration = float(session.time_s.max())
        edges = np.arange(0.0, duration + cfg["window_s"], cfg["window_s"])
        for window_index, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
            _check_cancel(cancelled)
            mask = (session.time_s >= start) & (session.time_s < stop)
            record = {"session": session.name, "session_index": session.index,
                      "window": window_index, "start_s": float(start), "stop_s": float(stop),
                      "point_count": int(mask.sum()), "candidates": []}
            if mask.sum() < cfg["min_points"]:
                record.update(status="skipped", reason="original_window_min_points")
                records.append(record)
                continue
            sample, sample_indices = voxel_downsample(session.points[mask], cfg["sample_voxel_m"])
            if len(sample) > cfg["max_sample_points"]:
                choice = rng.choice(len(sample), cfg["max_sample_points"], replace=False)
                sample, sample_indices = sample[choice], sample_indices[choice]
            # References are relative to this session's filtered input array.
            record["sample_input_indices"] = np.flatnonzero(mask)[sample_indices].tolist()
            raw_distance, _ = tree.query(sample, k=1, workers=-1)
            overlap = raw_distance < cfg["overlap_distance_m"]
            if overlap.sum() < cfg["overlap_min_points"]:
                overlap = np.ones(len(sample), dtype=bool)
            best = (-1.0, np.inf, 0.0)
            for delta in np.arange(-span, span + 1e-9, cfg["coarse_step_deg"]):
                hit, med = score_yaw(sample, tree, delta, overlap, cfg["hit_distance_m"], cfg["overlap_min_points"])
                record["candidates"].append({"pass": "coarse", "yaw_deg": float(delta), "hit": hit, "median_m": med})
                if hit > best[0] or (abs(hit - best[0]) < 1e-12 and med < best[1]):
                    best = (hit, med, float(delta))
            coarse = best[2]
            for delta in np.arange(coarse - cfg["fine_half_span_deg"],
                                   coarse + cfg["fine_half_span_deg"] + cfg["fine_stop_padding_deg"],
                                   cfg["fine_step_deg"]):
                hit, med = score_yaw(sample, tree, delta, overlap, cfg["hit_distance_m"], cfg["overlap_min_points"])
                record["candidates"].append({"pass": "fine", "yaw_deg": float(delta), "hit": hit, "median_m": med})
                if hit > best[0] or (abs(hit - best[0]) < 1e-12 and med < best[1]):
                    best = (hit, med, float(delta))
            centers.append((start + stop) * 0.5)
            offsets.append(best[2]); hits.append(best[0]); medians.append(best[1])
            overlaps.append(float(overlap.mean()))
            record.update(status="searched", selected_yaw_deg=best[2], hit=best[0], median_m=best[1], overlap=float(overlap.mean()))
            records.append(record)
            _notify(progress, "scan", session=session.name, window=window_index, windows=len(edges)-1)
        if not centers:
            observations["scan_candidates"].extend(records)
            raise ValueError(f"No original >= {cfg['min_points']} point windows: {session.name}")
        centers_arr, offsets_arr = np.asarray(centers), np.asarray(offsets)
        hits_arr, medians_arr, overlap_arr = np.asarray(hits), np.asarray(medians), np.asarray(overlaps)
        good = hits_arr >= max(cfg["min_hit_rate"], float(np.median(hits_arr)) * cfg["relative_hit_gate"])
        if good.sum() < cfg["minimum_good_windows"]:
            good = np.ones_like(good)
        smoothed = median_filter(offsets_arr, size=cfg["median_filter_size"], mode="nearest")
        smoothed = np.where(good, smoothed, np.nan)
        valid = np.isfinite(smoothed)
        smoothed = np.interp(centers_arr, centers_arr[valid], smoothed[valid])
        if np.ptp(session.deskew_yaw) < cfg["stationary_yaw_span_deg"]:
            smoothed[:] = float(np.median(offsets_arr[good]))
        correction = np.interp(session.time_s, centers_arr, smoothed)
        session.correction = correction
        session.points = apply_rot_z(session.points, correction)
        for record, good_value, smoothed_value in zip((r for r in records if r["status"] == "searched"), good, smoothed):
            record.update(good=bool(good_value), applied_center_correction_deg=float(smoothed_value))
        observations["scan_candidates"].extend(records)
        session.scan_stats = {
            "median_correction_deg": float(np.median(correction)),
            "correction_range_deg": [float(np.min(correction)), float(np.max(correction))],
            "valid_windows": int(good.sum()), "windows": int(len(good)),
            "median_hit_rate": float(np.median(hits_arr)),
            "median_overlap_ratio": float(np.median(overlap_arr)),
            "median_nearest_m": float(np.median(medians_arr)),
            "negative_time_points_excluded_from_search_only": int(np.count_nonzero(session.time_s < 0)),
            "trajectory": {"time_s": centers_arr.tolist(), "yaw_correction_deg": smoothed.tolist(),
                           "hit_rate": hits_arr.tolist(), "overlap_ratio": overlap_arr.tolist()}}
        added, _ = voxel_downsample(session.points, cfg["target_voxel_m"])
        map_points = np.vstack((map_points, added))
        tree = cKDTree(map_points)
    return map_points


def refine_icp(sessions, config, observations, progress=None, cancelled=None):
    cfg = config["icp"]
    downsample = [voxel_downsample(s.points, cfg["voxel_m"])[0] for s in sessions]
    current = [points.copy() for points in downsample]
    for round_index, threshold in enumerate(cfg["correspondence_m"], start=1):
        for session_index, session in enumerate(sessions[1:], start=1):
            _check_cancel(cancelled)
            target = to_open3d(np.vstack([current[i] for i in range(len(sessions)) if i != session_index]))
            target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=cfg["normal_radius_m"], max_nn=cfg["normal_max_nn"]))
            result = o3d.pipelines.registration.registration_icp(
                to_open3d(current[session_index]), target, threshold, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(
                    o3d.pipelines.registration.TukeyLoss(k=cfg["tukey_k"])),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=cfg["relative_fitness"], relative_rmse=cfg["relative_rmse"], max_iteration=cfg["max_iteration"]))
            correction = np.asarray(result.transformation)
            yaw_delta = math.degrees(math.atan2(correction[1, 0], correction[0, 0]))
            translation_delta = float(np.linalg.norm(correction[:3, 3]))
            reasons = []
            if not result.fitness >= cfg["min_fitness"]: reasons.append("fitness_below_original_gate")
            if not abs(yaw_delta) < cfg["max_abs_yaw_deg"]: reasons.append("yaw_outside_original_gate")
            if not translation_delta < cfg["max_translation_m"]: reasons.append("translation_outside_original_gate")
            before = session.transform.copy()
            if not reasons:
                session.transform = correction @ session.transform
                current[session_index] = transform_points(current[session_index], correction)
            record = {"session": session.name, "session_index": session.index,
                      "round": round_index, "correspondence_m": threshold,
                      "voxel_m": cfg["voxel_m"], "fitness": float(result.fitness),
                      "inlier_rmse_m": float(result.inlier_rmse), "delta_yaw_deg": float(yaw_delta),
                      "delta_translation_m": translation_delta, "candidate": correction.tolist(),
                      "before": before.tolist(), "after": session.transform.tolist(),
                      "accepted": not reasons, "reasons": reasons or ["original_gates_passed"],
                      "source_points": len(current[session_index]), "target_points": len(target.points)}
            observations["icp_candidates"].append(record)
            session.icp_stats = {"last_round": round_index, "last_threshold_m": threshold,
                                 "fitness": float(result.fitness), "inlier_rmse_m": float(result.inlier_rmse),
                                 "delta_yaw_deg": float(yaw_delta), "delta_translation_m": translation_delta,
                                 "accepted": not reasons, "reasons": reasons}
            _notify(progress, "icp", session=session.name, round=round_index)


def fit_ground_plane(near, cfg):
    """Single external solver boundary; diagnostics can intercept its realization."""
    plane, inliers = to_open3d(near).segment_plane(distance_threshold=cfg["plane_distance_m"],
        ransac_n=cfg["ransac_n"], num_iterations=cfg["iterations"], probability=cfg["probability"])
    return plane, inliers


def estimate_ground(points, config=None, variant="B1", observations=None):
    config = config or load_config()
    cfg = config["ground"]
    sample, sample_indices = voxel_downsample(points, cfg["voxel_m"])
    ranges = np.linalg.norm(sample[:, :2], axis=1)
    near_indices = np.flatnonzero((ranges > cfg["min_horizontal_range_m"]) & (ranges < cfg["max_horizontal_range_m"]))
    near = sample[near_indices]
    if len(near) > cfg["max_points"]:
        choice = np.random.default_rng(config["numpy_ground_seed"]).choice(len(near), cfg["max_points"], replace=False)
        near, near_indices = near[choice], near_indices[choice]
    if len(near) < cfg["ransac_n"]:
        raise ValueError("Too few near points for original ground RANSAC")
    near_sha256 = hashlib.sha256(near.tobytes()).hexdigest()
    plane, inliers = fit_ground_plane(near, cfg)
    a, b, c, d = np.asarray(plane, dtype=np.float64)
    normal = np.array([a, b, c], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal *= -1.0
        d *= -1.0
    up = np.array([0.0, 0.0, 1.0])
    cross = np.cross(normal, up)
    dot = float(np.clip(np.dot(normal, up), -1.0, 1.0))
    if np.linalg.norm(cross) < cfg["parallel_epsilon"]:
        rotation = np.eye(3)
    else:
        skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
        rotation = np.eye(3) + skew + skew @ skew * ((1.0 - dot) / (np.linalg.norm(cross) ** 2))
    # The sole B0 -> B1 numerical repair: inliers index the final near cloud.
    transformed = (sample if variant == "B0" else near) @ rotation.T
    ground_z = float(np.median(transformed[inliers, 2]))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[2, 3] = -ground_z
    stats = {"plane_coefficients_abcd": plane, "normal": normal.tolist(),
             "tilt_deg": float(np.degrees(np.arccos(dot))), "ground_z_before_m": ground_z,
             "inlier_ratio": float(len(inliers) / len(near)), "ground_transform": transform,
             "index_domain": "sample_known_defect" if variant == "B0" else "final_near",
             "solver_realization": "FRESH_OPEN3D_RANSAC_UNLESS_DIAGNOSTIC_HELPER_INTERCEPTED", "near_sha256": near_sha256,
             "sample_count": len(sample), "near_count": len(near), "inlier_count": len(inliers)}
    if observations is not None:
        observations["ground_arrays"] = {"sample_input_indices": sample_indices,
            "near_sample_indices": near_indices, "inliers": np.asarray(inliers, dtype=np.int64),
            "near": near, "rotation": rotation, "transform": transform,
            "plane": np.asarray(plane, dtype=np.float64), "near_sha256": np.asarray(near_sha256)}
    return transform, stats


def reconstruct_session(session: Session, ground_transform: np.ndarray, session_icp: np.ndarray) -> np.ndarray:
    """Preserve both float32 yaw rotations and pre-ground float32 rounding."""
    points = apply_rot_z(session.raw_points, session.deskew_yaw)
    if session.label != "正中":
        points = apply_rot_z(points, session.correction)
    return transform_points(transform_points(points, session_icp), ground_transform)


def _persist(out_dir, result, observations):
    import csv
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chain_dir = out_dir / "chain"
    chain_dir.mkdir(exist_ok=True)
    for key in ("scan_candidates", "icp_candidates"):
        with (out_dir / f"{key}.jsonl").open("w", encoding="utf-8") as handle:
            for record in observations[key]:
                handle.write(json.dumps(jsonable(record), ensure_ascii=False, allow_nan=False) + "\n")
    np.savez_compressed(out_dir / "ground_fit.npz", **observations["ground_arrays"])
    rows = []
    for session, session_icp in zip(result["sessions"], result["session_icp"]):
        arrays = {"raw_points": session.raw_points, "deskew_yaw_deg": session.deskew_yaw,
                  "coarse_correction_deg": session.correction, "time_s": session.time_s,
                  "intensity": session.intensity, "session_icp": session_icp,
                  "ground_transform": result["ground_transform"], "final_transform": session.transform}
        arrays.update({f"source_{key}": value for key, value in session.source.items() if isinstance(value, np.ndarray)})
        np.savez_compressed(chain_dir / f"session_{session.index}.npz", **arrays)
        trajectory = session.scan_stats.get("trajectory", {})
        for i, relative in enumerate(trajectory.get("time_s", [])):
            rows.append({"session": session.name, "session_index": session.index, "window": i,
                "time_s": relative, "t_absolute": session.lidar_start + relative,
                "reference_yaw_deg": result["report"]["reference_yaw_deg"],
                "yaw_prior_deg": float(np.interp(relative, session.time_s, session.deskew_yaw)),
                "yaw_correction_deg": trajectory["yaw_correction_deg"][i],
                "record_kind": "window_correction_not_continuous_lio_pose"})
    (out_dir / "trajectory.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(rows[0]) if rows else ["session", "record_kind"]
    with (out_dir / "trajectory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (out_dir / "station_report.json").write_text(json.dumps(jsonable(result["report"]), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run_baseline(inputs: list[dict], config=None, variant="B1", out_dir=None, progress=None, cancelled=None):
    if variant not in ("B0", "B1"):
        raise ValueError("variant must be B0 or B1")
    config = configuration(config)
    o3d.utility.random.seed(config["open3d_seed"])
    observations = {"scan_candidates": [], "icp_candidates": []}
    _check_cancel(cancelled)
    sessions, reference_yaw = prepare_sessions(inputs, config)
    _notify(progress, "loaded", sessions=len(sessions))
    align_scans(sessions, config, observations, progress, cancelled)
    refine_icp(sessions, config, observations, progress, cancelled)
    _check_cancel(cancelled)
    session_icp = [s.transform.copy() for s in sessions]
    before_ground = np.vstack([transform_points(s.points, s.transform) for s in sessions])
    ground_transform, ground_stats = estimate_ground(before_ground, config, variant, observations)
    full_points = transform_points(before_ground, ground_transform)
    for session in sessions:
        session.transform = ground_transform @ session.transform
    _notify(progress, "ground", points=len(full_points))
    report = {"variant": variant, "config_version": config["config_version"],
        "source_sha256": config["source_sha256"], "reference_yaw_deg": reference_yaw,
        "input_kind": "PCAP_ADAPTED_BASELINE", "ply_equivalence": "PLY_EQUIVALENCE_UNVERIFIED",
        "point_time_kind": "PACKET_APPROXIMATION", "imu_used": True, "loop_closure_used": False,
        "absolute_accuracy": "NOT_EVALUATED", "point_count": len(full_points),
        "transform_chain": "float32(T_ground * float32(T_session_icp * float32(Rz(coarse) * float32(Rz(yaw_prior-reference_yaw) * p_raw)))))",
        "rounding_note": "Center skips the second yaw rotation exactly as in original; final session matrix alone is not bit-exact due to the original intermediate float32 rounding.",
        "ground": ground_stats,
        "sessions": [{"name": s.name, "label": s.label, "index": s.index, "points": len(s.points),
            "scan": s.scan_stats, "icp": s.icp_stats, "session_icp": icp,
            "world_from_yaw_corrected_session": s.transform} for s, icp in zip(sessions, session_icp)],
        "icp_candidate_count": len(observations["icp_candidates"]),
        "icp_accepted_count": sum(r["accepted"] for r in observations["icp_candidates"]),
        "scan_window_count": len(observations["scan_candidates"]),
        "claims": {"faithful_original_input_equivalence": False, "complete_slam": False,
                   "absolute_accuracy_evaluated": False, "jetson_performance_evaluated": False},
        "output_record_changes": ["actual stabilized center reference yaw recorded",
            "per-window original selected correction and all candidates recorded",
            "all ICP candidates, rejection reasons and accumulated transforms recorded",
            "two yaw rotations and intermediate float32 map rounding saved for exact reconstruction"]}
    result = {"sessions": sessions, "full_points": full_points, "points_before_ground": before_ground,
              "intensity": np.concatenate([s.intensity for s in sessions]),
              "time_s": np.concatenate([s.time_s for s in sessions]),
              "session_index": np.concatenate([np.full(len(s.points), s.index, dtype=np.uint8) for s in sessions]),
              "session_icp": session_icp, "ground_transform": ground_transform,
              "report": report, "observations": observations}
    if out_dir is not None:
        _persist(out_dir, result, observations)
    return result
