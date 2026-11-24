# -*- coding: utf-8 -*-
"""Build a deskewed, multi-session NA70 lidar map.

The four captures were made from one place while the sensor was rotated.
Consequently this pipeline performs single-station rotational SLAM:

1. Use the recorded IMU attitude to deskew every lidar point.
2. Match one-second scans to the growing multi-session map.
3. Refine session poses with multi-scale ICP.
4. Level the result to the detected ground plane.
5. Export the merged point cloud, poses, previews and a conservative DEM.

No full 6-DoF walking trajectory is invented.  The raw data only supports a
rotational map around one sensor location.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, Normalize
from matplotlib.ticker import ScalarFormatter
import numpy as np
import open3d as o3d
from scipy.ndimage import binary_closing, binary_fill_holes, median_filter
from scipy.spatial import cKDTree

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


RAW_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("i", "<f4"),
        ("d", "<f4"),
        ("r", "<f4"),
        ("t", "<f4"),
        ("f", "<u2"),
    ]
)

SESSION_COLORS = np.array(
    [
        [0.90, 0.12, 0.18],
        [0.08, 0.70, 0.30],
        [0.05, 0.38, 0.95],
        [0.62, 0.16, 0.78],
    ],
    dtype=np.float32,
)


@dataclass
class Session:
    name: str
    label: str
    folder: Path
    ply: Path
    index: int
    points: np.ndarray
    intensity: np.ndarray
    time_s: np.ndarray
    imu_t: np.ndarray
    imu_yaw: np.ndarray
    lidar_start: float
    deskew_yaw: np.ndarray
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


def read_raw_ply(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            chunk = f.read(1)
            if not chunk:
                raise ValueError(f"PLY header is incomplete: {path}")
            header += chunk
        text = header.decode("ascii", errors="strict")
        if "format binary_little_endian 1.0" not in text:
            raise ValueError(f"Only binary little-endian PLY is supported: {path}")
        count = None
        for line in text.splitlines():
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
        if count is None:
            raise ValueError(f"No vertex count in {path}")
        data = np.fromfile(f, dtype=RAW_DTYPE, count=count)
    if data.size != count:
        raise ValueError(f"Incomplete PLY: {path}, {data.size} != {count}")
    return data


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


def read_imu(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [
        json.loads(line)
        for line in (folder / "imu_frames.jsonl").open(encoding="utf-8")
    ]
    times = np.asarray([row["t_unix"] for row in rows], dtype=np.float64)
    yaw = np.degrees(
        np.unwrap(np.radians([float(row["euler"][2]) for row in rows]))
    )
    return unique_sorted_time(times, yaw)


def read_lidar_start(folder: Path) -> float:
    for line in (folder / "events.jsonl").open(encoding="utf-8"):
        event = json.loads(line)
        if event.get("kind") == "lidar_started":
            return float(event["t_unix"])
    raise ValueError(f"lidar_started event is missing in {folder}")


def deskew_yaw(
    lidar_time: np.ndarray,
    imu_time: np.ndarray,
    imu_yaw: np.ndarray,
    step_s: float = 0.25,
    static_rate_deg_s: float = 0.25,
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
        if (stop - start) * step_s >= 0.75:
            stabilized_grid[start:stop] = np.median(grid_yaw[start:stop])

    return np.interp(lidar_time, grid, stabilized_grid)


def load_sessions(project_root: Path, min_range: float, max_range: float) -> list[Session]:
    sessions: list[Session] = []
    session_dirs = sorted(
        p for p in (project_root / "操场").iterdir() if p.is_dir()
    )
    priority = {"左到右到左": 3, "正中": 0, "左": 1, "右": 2}
    session_dirs.sort(
        key=lambda p: next(
            (rank for label, rank in priority.items() if label in p.name), 99
        )
    )
    for index, folder in enumerate(session_dirs):
        stamp = "-".join(folder.name.split("-")[:3])
        candidates = list((project_root / "点云_PLY").glob(f"{stamp}*.ply"))
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one PLY for {folder.name}, found {len(candidates)}"
            )
        label = next(
            label for label in priority if label in folder.name
        )
        raw = read_raw_ply(candidates[0])
        points = np.column_stack((raw["x"], raw["y"], raw["z"])).astype(
            np.float32
        )
        ranges = np.linalg.norm(points, axis=1)
        keep = (ranges >= min_range) & (ranges <= max_range)
        points = points[keep]
        intensity = raw["i"][keep].astype(np.float32)
        relative_time = raw["t"][keep].astype(np.float32)
        del raw, ranges, keep

        imu_t, imu_yaw = read_imu(folder)
        start = read_lidar_start(folder)
        absolute_time = relative_time.astype(np.float64) + start
        yaw = deskew_yaw(absolute_time, imu_t, imu_yaw)
        sessions.append(
            Session(
                name=folder.name,
                label=label,
                folder=folder,
                ply=candidates[0],
                index=index,
                points=points,
                intensity=intensity,
                time_s=relative_time,
                imu_t=imu_t,
                imu_yaw=imu_yaw,
                lidar_start=start,
                deskew_yaw=yaw,
            )
        )
        print(
            f"[load] {label:6s} {len(points):,} points  "
            f"yaw {np.percentile(yaw, 1):.2f}..{np.percentile(yaw, 99):.2f} deg",
            flush=True,
        )
    if not sessions or sessions[0].label != "正中":
        raise ValueError("The center capture is required as the reference session.")
    # Use the stabilized center heading as the world +X direction.  Using a
    # single raw IMU sample would leave the reference session slightly rotated.
    reference_yaw = float(np.median(sessions[0].deskew_yaw))
    for session in sessions:
        session.deskew_yaw -= reference_yaw
        session.points = apply_rot_z(session.points, session.deskew_yaw)
    return sessions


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
) -> tuple[float, float]:
    moved = apply_rot_z(sample, delta_deg)
    distances, _ = tree.query(moved, k=1, workers=-1)
    if overlap_mask.sum() >= 200:
        distances = distances[overlap_mask]
    hit = float(np.mean(distances < threshold))
    median = float(np.median(distances))
    return hit, median


def align_scans(
    sessions: list[Session], reference: Session, voxel: float = 0.4
) -> np.ndarray:
    """Estimate per-second yaw to scan-match all sessions to the reference map."""
    map_points, _ = voxel_downsample(reference.points, 0.5)
    tree = cKDTree(map_points)
    rng = np.random.default_rng(7)

    for session in sessions[1:]:
        span = 25.0 if session.label == "左到右到左" else 10.0
        centers: list[float] = []
        offsets: list[float] = []
        hits: list[float] = []
        medians: list[float] = []
        overlaps: list[float] = []

        duration = float(session.time_s.max())
        edges = np.arange(0.0, duration + 1.0, 1.0)
        for start, stop in zip(edges[:-1], edges[1:]):
            mask = (session.time_s >= start) & (session.time_s < stop)
            if mask.sum() < 800:
                continue
            sample, _ = voxel_downsample(session.points[mask], voxel)
            if len(sample) > 4500:
                sample = sample[rng.choice(len(sample), 4500, replace=False)]
            raw_distance, _ = tree.query(sample, k=1, workers=-1)
            overlap = raw_distance < 6.0
            if overlap.sum() < 200:
                overlap = np.ones(len(sample), dtype=bool)

            best = (-1.0, np.inf, 0.0)
            for delta in np.arange(-span, span + 1e-9, 0.5):
                hit, med = score_yaw(sample, tree, delta, overlap, 1.0)
                if hit > best[0] or (abs(hit - best[0]) < 1e-12 and med < best[1]):
                    best = (hit, med, float(delta))
            coarse = best[2]
            for delta in np.arange(coarse - 0.5, coarse + 0.501, 0.1):
                hit, med = score_yaw(sample, tree, delta, overlap, 1.0)
                if hit > best[0] or (abs(hit - best[0]) < 1e-12 and med < best[1]):
                    best = (hit, med, float(delta))

            centers.append((start + stop) * 0.5)
            offsets.append(best[2])
            hits.append(best[0])
            medians.append(best[1])
            overlaps.append(float(overlap.mean()))

        centers_arr = np.asarray(centers)
        offsets_arr = np.asarray(offsets)
        hits_arr = np.asarray(hits)
        medians_arr = np.asarray(medians)
        overlap_arr = np.asarray(overlaps)
        good = hits_arr >= max(0.08, float(np.median(hits_arr)) * 0.55)
        if good.sum() < 3:
            good = np.ones_like(good)
        smoothed = median_filter(offsets_arr, size=5, mode="nearest")
        smoothed = np.where(good, smoothed, np.nan)
        valid = np.isfinite(smoothed)
        smoothed = np.interp(centers_arr, centers_arr[valid], smoothed[valid])
        if np.ptp(session.deskew_yaw) < 5.0:
            smoothed[:] = float(np.median(offsets_arr[good]))

        correction = np.interp(session.time_s, centers_arr, smoothed)
        session.points = apply_rot_z(session.points, correction)
        session.scan_stats = {
            "median_correction_deg": float(np.median(correction)),
            "correction_range_deg": [
                float(np.min(correction)),
                float(np.max(correction)),
            ],
            "valid_windows": int(good.sum()),
            "windows": int(len(good)),
            "median_hit_rate": float(np.median(hits_arr)),
            "median_overlap_ratio": float(np.median(overlap_arr)),
            "median_nearest_m": float(np.median(medians_arr)),
            "trajectory": {
                "time_s": centers_arr.tolist(),
                "yaw_correction_deg": smoothed.tolist(),
                "hit_rate": hits_arr.tolist(),
                "overlap_ratio": overlap_arr.tolist(),
            },
        }
        print(
            f"[scan] {session.label:6s} correction "
            f"{np.median(correction):+.2f} deg, "
            f"hit {np.median(hits_arr):.0%}, "
            f"windows {good.sum()}/{len(good)}",
            flush=True,
        )
        added, _ = voxel_downsample(session.points, 0.5)
        map_points = np.vstack((map_points, added))
        tree = cKDTree(map_points)
    return map_points


def to_open3d(points: np.ndarray) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return cloud


def refine_icp(sessions: list[Session]) -> None:
    """Jointly refine session poses against all of the other sessions."""
    downsample = []
    for session in sessions:
        points, _ = voxel_downsample(session.points, 0.5)
        downsample.append(points)
    current = [points.copy() for points in downsample]

    for round_index, threshold in enumerate((1.2, 0.7), start=1):
        for session_index, session in enumerate(sessions[1:], start=1):
            targets = [
                current[i] for i in range(len(sessions)) if i != session_index
            ]
            target = to_open3d(np.vstack(targets))
            target.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=36)
            )
            source = to_open3d(current[session_index])
            estimation = (
                o3d.pipelines.registration.TransformationEstimationPointToPlane(
                    o3d.pipelines.registration.TukeyLoss(k=0.5)
                )
            )
            result = o3d.pipelines.registration.registration_icp(
                source,
                target,
                threshold,
                np.eye(4),
                estimation,
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=1e-7,
                    relative_rmse=1e-7,
                    max_iteration=80,
                ),
            )
            correction = np.asarray(result.transformation)
            # Reject implausible drift from a stationary, yaw-only capture.
            yaw_delta = math.degrees(
                math.atan2(correction[1, 0], correction[0, 0])
            )
            translation_delta = float(np.linalg.norm(correction[:3, 3]))
            if (
                result.fitness >= 0.10
                and abs(yaw_delta) < 5.0
                and translation_delta < 1.5
            ):
                session.transform = correction @ session.transform
                current[session_index] = transform_points(
                    current[session_index], correction
                )
            session.icp_stats = {
                "last_round": round_index,
                "last_threshold_m": threshold,
                "fitness": float(result.fitness),
                "inlier_rmse_m": float(result.inlier_rmse),
                "delta_yaw_deg": float(yaw_delta),
                "delta_translation_m": translation_delta,
            }
        print(f"[icp ] round {round_index} complete", flush=True)


def estimate_ground(
    points: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Estimate the dominant ground plane and return a z-up, z=0 transform."""
    sample, _ = voxel_downsample(points, 0.5)
    ranges = np.linalg.norm(sample[:, :2], axis=1)
    near = sample[(ranges > 5.0) & (ranges < 220.0)]
    if len(near) > 220_000:
        near = near[
            np.random.default_rng(11).choice(
                len(near), 220_000, replace=False
            )
        ]
    cloud = to_open3d(near)
    plane, inliers = cloud.segment_plane(
        distance_threshold=0.18,
        ransac_n=3,
        num_iterations=3000,
        probability=0.999,
    )
    a, b, c, d = np.asarray(plane, dtype=np.float64)
    normal = np.array([a, b, c], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal *= -1.0
        d *= -1.0

    up = np.array([0.0, 0.0, 1.0])
    cross = np.cross(normal, up)
    dot = float(np.clip(np.dot(normal, up), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-10:
        rotation = np.eye(3)
    else:
        skew = np.array(
            [
                [0.0, -cross[2], cross[1]],
                [cross[2], 0.0, -cross[0]],
                [-cross[1], cross[0], 0.0],
            ]
        )
        rotation = (
            np.eye(3)
            + skew
            + skew @ skew * ((1.0 - dot) / (np.linalg.norm(cross) ** 2))
        )
    transformed = sample @ rotation.T
    ground_z = float(np.median(transformed[inliers, 2]))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[2, 3] = -ground_z
    stats = {
        "plane_coefficients_abcd": plane,
        "normal": normal.tolist(),
        "tilt_deg": float(np.degrees(np.arccos(dot))),
        "ground_z_before_m": ground_z,
        "inlier_ratio": float(len(inliers) / len(near)),
        "ground_transform": transform,
    }
    return transform, stats


def map_quality(
    sessions: list[Session], voxel: float = 0.5
) -> list[dict]:
    downsample = []
    for session in sessions:
        points = transform_points(session.points, session.transform)
        points, _ = voxel_downsample(points, voxel)
        downsample.append(points)
    rng = np.random.default_rng(23)
    results = []
    for index, session in enumerate(sessions):
        other = np.vstack(
            [downsample[i] for i in range(len(sessions)) if i != index]
        )
        tree = cKDTree(other)
        points = downsample[index]
        if len(points) > 25_000:
            points = points[rng.choice(len(points), 25_000, replace=False)]
        distances, _ = tree.query(points, k=1, workers=-1)
        close = distances[(distances > 0.02) & (distances < 3.0)]
        result = {
            "median_nearest_m": float(np.median(close)),
            "rmse_below_3m": float(np.sqrt(np.mean(close**2))),
            "within_0_5m": float(np.mean(distances < 0.5)),
            "within_1m": float(np.mean(distances < 1.0)),
        }
        session.quality = result
        results.append(result)
    return results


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


def write_mesh_ply(
    path: Path,
    vertices: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray,
) -> None:
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            "comment NA70 conservative 2.5D terrain mesh",
            f"element vertex {len(vertices)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
    ) + "\n"
    vertices_data = np.empty(
        len(vertices),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertices_data["x"], vertices_data["y"], vertices_data["z"] = vertices.T
    vertices_data["red"], vertices_data["green"], vertices_data["blue"] = (
        colors.T
    )
    faces_data = np.empty(
        len(faces),
        dtype=[("count", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")],
    )
    faces_data["count"] = 3
    faces_data["v0"], faces_data["v1"], faces_data["v2"] = faces.T
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices_data.tobytes())
        f.write(faces_data.tobytes())


def build_dem(
    points: np.ndarray,
    intensity: np.ndarray,
    resolution: float,
    out_dir: Path,
) -> dict:
    """Build a conservative ground surface from a robust low-percentile height."""
    # Keep the model useful while excluding very sparse far-range noise.
    radial = np.linalg.norm(points[:, :2], axis=1)
    keep = (radial > 4.0) & (radial < 260.0)
    p = points[keep]
    intensity = intensity[keep]
    x_min, y_min = np.floor(p[:, :2].min(axis=0) / resolution) * resolution
    x_max, y_max = np.ceil(p[:, :2].max(axis=0) / resolution) * resolution
    nx = int(round((x_max - x_min) / resolution)) + 1
    ny = int(round((y_max - y_min) / resolution)) + 1
    ix = np.clip(np.floor((p[:, 0] - x_min) / resolution).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((p[:, 1] - y_min) / resolution).astype(np.int32), 0, ny - 1)
    cell = iy.astype(np.int64) * nx + ix
    counts = np.bincount(cell, minlength=nx * ny)

    order = np.argsort(p[:, 2], kind="stable")
    z_sorted = p[order, 2]
    c_sorted = cell[order]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.arange(len(cell)) - starts[c_sorted]
    low_index = order[
        (rank <= np.maximum(1, np.floor((counts[c_sorted] - 1) * 0.20)))
    ]
    z_grid = (
        np.bincount(
            cell[low_index], weights=p[low_index, 2], minlength=nx * ny
        )
        / np.maximum(np.bincount(cell[low_index], minlength=nx * ny), 1)
    ).reshape(ny, nx)
    occupied = counts.reshape(ny, nx) >= 3
    occupied = binary_closing(occupied, structure=np.ones((3, 3), bool))
    occupied = binary_fill_holes(occupied)
    # Repair isolated height spikes without inventing large missing regions.
    z_valid = np.where(occupied, z_grid, np.nan)
    z_filled = np.where(np.isfinite(z_valid), z_valid, np.nanmedian(z_valid))
    z_grid = median_filter(z_filled, size=3, mode="nearest")
    z_grid = np.where(occupied, z_grid, np.nan)
    valid_count = int(occupied.sum())

    yy, xx = np.nonzero(occupied)
    vertices = np.column_stack(
        (
            x_min + xx * resolution,
            y_min + yy * resolution,
            z_grid[yy, xx],
        )
    ).astype(np.float32)
    index_grid = np.full(occupied.shape, -1, dtype=np.int32)
    index_grid[yy, xx] = np.arange(valid_count, dtype=np.int32)
    valid_id = occupied.astype(np.uint8)
    possible = (
        valid_id[:-1, :-1]
        & valid_id[:-1, 1:]
        & valid_id[1:, :-1]
        & valid_id[1:, 1:]
    )
    cell_y, cell_x = np.nonzero(possible)
    a = index_grid[cell_y, cell_x]
    b = index_grid[cell_y, cell_x + 1]
    c = index_grid[cell_y + 1, cell_x]
    d = index_grid[cell_y + 1, cell_x + 1]
    # Choose the diagonal with the smaller height difference to reduce ridges.
    use_bd = np.abs(z_grid[cell_y, cell_x] - z_grid[cell_y + 1, cell_x + 1]) <= (
        np.abs(z_grid[cell_y, cell_x + 1] - z_grid[cell_y + 1, cell_x])
    )
    faces = np.empty((len(a) * 2, 3), dtype=np.int32)
    even = np.flatnonzero(use_bd) * 2
    odd = even + 1
    faces[even] = np.column_stack((a, b, d))[use_bd]
    faces[odd] = np.column_stack((a, d, c))[use_bd]
    even = np.flatnonzero(~use_bd) * 2
    odd = even + 1
    faces[even] = np.column_stack((a, b, c))[~use_bd]
    faces[odd] = np.column_stack((b, d, c))[~use_bd]

    zlo, zhi = np.percentile(vertices[:, 2], [1, 99])
    norm = Normalize(zlo, max(zhi, zlo + 1e-6))
    colors = (plt.get_cmap("turbo")(norm(vertices[:, 2]))[:, :3] * 255).astype(
        np.uint8
    )
    write_mesh_ply(out_dir / "操场_DEM_50cm.ply", vertices, colors, faces)

    with (out_dir / "操场_DEM_50cm.obj").open("w", encoding="ascii") as f:
        f.write("# NA70 conservative 2.5D terrain model\n")
        for vertex, color in zip(vertices, colors):
            f.write(
                f"v {vertex[0]:.4f} {vertex[1]:.4f} {vertex[2]:.4f} "
                f"{color[0] / 255:.4f} {color[1] / 255:.4f} "
                f"{color[2] / 255:.4f}\n"
            )
        for face in faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

    stats = {
        "resolution_m": resolution,
        "grid_shape": [int(nx), int(ny)],
        "valid_cells": valid_count,
        "grid_coverage": float(valid_count / occupied.size),
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "extent_xy_m": [
            float(vertices[:, 0].min()),
            float(vertices[:, 0].max()),
            float(vertices[:, 1].min()),
            float(vertices[:, 1].max()),
        ],
        "height_p1_p50_p99": np.percentile(vertices[:, 2], [1, 50, 99]).tolist(),
    }
    return stats, z_grid, [x_min, x_max, y_min, y_max]


def make_previews(
    sessions: list[Session],
    points: np.ndarray,
    intensity: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    dem_grid: np.ndarray,
    dem_extent: list[float],
) -> None:
    radial = np.linalg.norm(points[:, :2], axis=1)
    near = (radial < 230.0) & (points[:, 2] > -10.0) & (points[:, 2] < 90.0)
    p = points[near]
    value = intensity[near]
    label = labels[near]
    rng = np.random.default_rng(31)
    if len(p) > 350_000:
        selected = rng.choice(len(p), 350_000, replace=False)
    else:
        selected = np.arange(len(p))
    p = p[selected]
    value = value[selected]
    label = label[selected]

    fig, axes = plt.subplots(2, 2, figsize=(18, 15), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(p[:, 1], p[:, 0], c=SESSION_COLORS[label % 4], s=0.35, linewidths=0)
    ax.set_aspect("equal")
    ax.set_title("Top view colored by capture session")
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("X (m)")
    ax.grid(alpha=0.25)
    ax = axes[0, 1]
    ax.scatter(p[:, 1], p[:, 0], c=p[:, 2], s=0.35, cmap="turbo", linewidths=0)
    ax.set_aspect("equal")
    ax.set_title("Top view colored by height")
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("X (m)")
    ax.grid(alpha=0.25)
    ax = axes[1, 0]
    ax.scatter(p[:, 0], p[:, 2], c=value, s=0.35, cmap="gray", linewidths=0)
    ax.set_ylim(-5, 55)
    ax.set_title("Elevation section XZ colored by reflectivity")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.grid(alpha=0.25)
    ax = axes[1, 1]
    ax.scatter(p[:, 1], p[:, 2], c=p[:, 2], s=0.35, cmap="turbo", linewidths=0)
    ax.set_ylim(-5, 55)
    ax.set_title("Elevation section YZ")
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("Z (m)")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "操场_SLAM_预览.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 11))
    ax.scatter(p[:, 1], p[:, 0], c=SESSION_COLORS[label % 4], s=0.45, linewidths=0)
    ax.set_aspect("equal")
    ax.set_title("NA70 single-station SLAM: session overlay")
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("X (m)")
    names = [session.label for session in sessions]
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=SESSION_COLORS[i],
            label=names[i],
        )
        for i in range(len(names))
    ]
    ax.legend(handles=handles, loc="upper right")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "操场_SLAM_会话叠加.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 10))
    masked = np.ma.masked_invalid(dem_grid)
    ls = LightSource(azdeg=315, altdeg=38)
    shade = ls.hillshade(
        np.nan_to_num(dem_grid, nan=np.nanmedian(dem_grid)),
        vert_exag=0.8,
        dx=0.5,
        dy=0.5,
    )
    im = ax.imshow(
        masked,
        origin="lower",
        extent=dem_extent,
        cmap="terrain",
        interpolation="nearest",
    )
    ax.imshow(
        shade,
        origin="lower",
        extent=dem_extent,
        cmap="gray",
        alpha=0.30,
    )
    ax.set_aspect("equal")
    ax.set_title("Conservative 2.5D terrain model (0.5 m grid)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    fig.colorbar(im, ax=ax, label="Height (m)", shrink=0.8)
    fig.savefig(out_dir / "操场_地形模型预览.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Compact oblique projection for a quick 3D sanity check without a viewer.
    camera_az = np.deg2rad(-28.0)
    camera_el = np.deg2rad(24.0)
    x_rot = np.cos(camera_az) * p[:, 0] - np.sin(camera_az) * p[:, 1]
    y_rot = np.sin(camera_az) * p[:, 0] + np.cos(camera_az) * p[:, 1]
    screen_x = x_rot
    screen_y = p[:, 2] * np.cos(camera_el) - y_rot * np.sin(camera_el)
    depth = y_rot * np.cos(camera_el) + p[:, 2] * np.sin(camera_el)
    order = np.argsort(depth)
    fig, ax = plt.subplots(figsize=(14, 9), facecolor="black")
    ax.set_facecolor("black")
    ax.scatter(
        screen_x[order],
        screen_y[order],
        c=p[order, 2],
        cmap="turbo",
        s=0.35,
        linewidths=0,
        alpha=0.85,
    )
    ax.set_aspect("equal")
    ax.set_title("Oblique 3D point-cloud preview", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    fig.savefig(
        out_dir / "操场_SLAM_3D预览.png",
        dpi=170,
        bbox_inches="tight",
        facecolor="black",
    )
    plt.close(fig)


def write_trajectory(sessions: list[Session], out_dir: Path) -> None:
    with (out_dir / "trajectory.csv").open("w", encoding="utf-8") as f:
        f.write(
            "session,time_s,absolute_imu_yaw_deg,deskew_yaw_relative_deg,"
            "scan_correction_deg,scan_hit_rate\n"
        )
        for session in sessions:
            start = float(session.time_s.min())
            stop = float(session.time_s.max())
            times = np.arange(start, stop + 0.5, 0.5)
            absolute_time = times + session.lidar_start
            stable = deskew_yaw(
                absolute_time, session.imu_t, session.imu_yaw
            )
            relative = stable - np.interp(
                sessions[0].lidar_start,
                sessions[0].imu_t,
                sessions[0].imu_yaw,
            )
            trajectory = session.scan_stats.get("trajectory", {})
            if trajectory:
                centers = np.asarray(trajectory["time_s"])
                corrections = np.asarray(trajectory["yaw_correction_deg"])
                hits = np.asarray(trajectory["hit_rate"])
                corr = np.interp(times, centers, corrections)
                hit = np.interp(times, centers, hits)
            else:
                corr = np.zeros_like(times)
                hit = np.ones_like(times)
            for t, ay, rel, co, hi in zip(
                times, stable, relative, corr, hit
            ):
                f.write(
                    f"{session.label},{t:.2f},{ay:.6f},{rel:.6f},"
                    f"{co:.6f},{hi:.6f}\n"
                )


def report_writer(
    sessions: list[Session],
    points: np.ndarray,
    ground_stats: dict,
    dem_stats: dict,
    out_dir: Path,
) -> None:
    azimuth = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    radial = np.linalg.norm(points[:, :2], axis=1)
    az = azimuth[(radial > 10) & (radial < 220)]
    bins = np.arange(-180, 181, 5)
    hist, _ = np.histogram(az, bins=bins)
    occupied = hist > max(20, int(len(az) * 1e-6))
    circular = np.r_[occupied, occupied]
    gaps = []
    run = 0
    for item in circular:
        if not item:
            run += 1
        elif run:
            gaps.append(run)
            run = 0
    largest_gap = max(gaps, default=0) * 5

    coverage_sector = float(occupied.mean() * 360.0)
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    lines = [
        "# NA70 操场单站旋转式 SLAM 报告",
        "",
        "## 结果",
        "",
        f"- 拼接点数：{len(points):,}",
        f"- 输出范围 X：{bbox_min[0]:.2f} .. {bbox_max[0]:.2f} m",
        f"- 输出范围 Y：{bbox_min[1]:.2f} .. {bbox_max[1]:.2f} m",
        f"- 输出范围 Z：{bbox_min[2]:.2f} .. {bbox_max[2]:.2f} m",
        f"- 地面平面倾角：{ground_stats['tilt_deg']:.2f}°",
        f"- 估算方位覆盖：约 {coverage_sector:.0f}°；最大连续空缺 {largest_gap:.0f}°",
        f"- 地形网格：0.5 m，{dem_stats['vertices']:,} 顶点，"
        f"{dem_stats['triangles']:,} 三角面",
        "",
        "## 方法",
        "",
        "1. 读取 PCAP 转换后的四个 PLY，保留 2–300 m 有效回波。",
        "2. 用 IMU 绝对 yaw 对每点去畸变，静止段用段中值消除 IMU 慢漂移。",
        "3. 以“正中”为参考，逐秒进行 yaw 扫描匹配，消除会话间航向跳变。",
        "4. 以其他会话组成的目标图做 1.2 m / 0.7 m 多尺度点到面 ICP。",
        "5. 用 RANSAC 估计主地面并变换到 Z=0；最后输出全量点云与 2.5D DEM。",
        "",
        "## 会话配准",
        "",
        "| 会话 | 扫描修正中值 | 扫描命中率 | ICP fitness | ICP RMSE | 跨会话最近邻中值 | 1 m 内比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for session in sessions:
        scan = session.scan_stats
        icp = session.icp_stats
        quality = session.quality
        if session is sessions[0]:
            lines.append(
                f"| {session.label}（参考） | 0.00° | — | — | — | "
                f"{quality.get('median_nearest_m', 0.0):.3f} m | "
                f"{quality.get('within_1m', 0.0):.1%} |"
            )
        else:
            lines.append(
                f"| {session.label} | {scan.get('median_correction_deg', 0.0):+.2f}° | "
                f"{scan.get('median_hit_rate', 1.0):.0%} | "
                f"{icp.get('fitness', 1.0):.3f} | "
                f"{icp.get('inlier_rmse_m', 0.0):.3f} m | "
                f"{quality.get('median_nearest_m', 0.0):.3f} m | "
                f"{quality.get('within_1m', 0.0):.1%} |"
            )
    lines += [
        "",
        "## 文件",
        "",
        "- `操场_SLAM_全量.ply`：全部拼接点，保留 intensity、session、time_s。",
        "- `操场_SLAM_50cm.ply`：0.5 m 体素降采样，适合 CloudCompare 流畅查看。",
        "- `操场_DEM_50cm.ply` / `.obj`：保守的 2.5D 地面网格。",
        "- `transforms.json`：传感器世界系、地面校正和各会话 4×4 变换。",
        "- `trajectory.csv`：逐 0.5 s 的 IMU yaw 与扫描匹配修正。",
        "- `操场_SLAM_预览.png`、`操场_SLAM_会话叠加.png`、"
        "`操场_SLAM_3D预览.png`、`操场_地形模型预览.png`：结果检查图。",
        "",
        "## 数据限制",
        "",
        "- 四个会话是同一站位的旋转采集，不是走动式 SLAM，无法恢复可靠平移轨迹。",
        "- 实际视场没有完整 360° 覆盖；背面缺失部分没有补造。",
        "- 点云近密远疏，0.5 m DEM 只表达可观测地表；树木、看台等立面应使用点云查看。",
        "- 远距离残余误差仍会大于近距离；不应把 DEM 当作测绘级成果。",
    ]
    (out_dir / "SLAM_报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(
            r"D:\我的文件啊啊啊啊\周报＋文档\项目们\雷达\数据\操场数据"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.cwd() / "lidar_slam_output",
    )
    parser.add_argument("--min-range", type=float, default=2.0)
    parser.add_argument("--max-range", type=float, default=300.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading and deskewing sessions", flush=True)
    sessions = load_sessions(args.project_root, args.min_range, args.max_range)
    reference = sessions[0]

    print("[2/7] Multi-session scan matching", flush=True)
    align_scans(sessions, reference)

    print("[3/7] Refining with multi-scale ICP", flush=True)
    refine_icp(sessions)

    print("[4/7] Building final point cloud", flush=True)
    map_parts = []
    intensity_parts = []
    time_parts = []
    label_parts = []
    for session in sessions:
        transformed = transform_points(session.points, session.transform)
        map_parts.append(transformed)
        intensity_parts.append(session.intensity)
        time_parts.append(session.time_s)
        label_parts.append(
            np.full(len(transformed), session.index, dtype=np.uint8)
        )
    full_points = np.vstack(map_parts)
    full_intensity = np.concatenate(intensity_parts)
    full_time = np.concatenate(time_parts)
    full_labels = np.concatenate(label_parts)
    del map_parts, intensity_parts, time_parts, label_parts

    print("[5/7] Ground leveling and quality metrics", flush=True)
    ground_transform, ground_stats = estimate_ground(full_points)
    full_points = transform_points(full_points, ground_transform)
    for session in sessions:
        session.transform = ground_transform @ session.transform
    quality = map_quality(sessions)
    print(
        f"      ground tilt {ground_stats['tilt_deg']:.2f} deg, "
        f"quality "
        + ", ".join(f"{q['median_nearest_m']:.3f} m" for q in quality),
        flush=True,
    )

    print("[6/7] Writing point clouds, poses and plots", flush=True)
    write_cloud_ply(
        args.out / "操场_SLAM_全量.ply",
        full_points,
        full_intensity,
        full_labels,
        full_time,
        "NA70 single-station rotational SLAM, ground-leveled world frame",
    )
    dense_points, dense_indices = voxel_downsample(full_points, 0.5)
    write_cloud_ply(
        args.out / "操场_SLAM_50cm.ply",
        dense_points,
        full_intensity[dense_indices],
        full_labels[dense_indices],
        full_time[dense_indices],
        "NA70 single-station rotational SLAM, 0.5 m voxel preview",
    )

    transforms = {
        "reference_session": reference.label,
        "ground": jsonable(ground_stats),
        "sessions": [
            {
                "label": session.label,
                "name": session.name,
                "world_from_session": session.transform.tolist(),
                "scan_stats": {
                    key: value
                    for key, value in session.scan_stats.items()
                    if key != "trajectory"
                },
                "icp_stats": session.icp_stats,
                "quality": session.quality,
            }
            for session in sessions
        ],
    }
    (args.out / "transforms.json").write_text(
        json.dumps(jsonable(transforms), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_trajectory(sessions, args.out)

    print("[7/7] Building conservative terrain surface and report", flush=True)
    dem_stats, dem_grid, dem_extent = build_dem(
        full_points, full_intensity, 0.5, args.out
    )
    make_previews(
        sessions,
        full_points,
        full_intensity,
        full_labels,
        args.out,
        dem_grid,
        dem_extent,
    )
    report_writer(sessions, full_points, ground_stats, dem_stats, args.out)
    (args.out / "metrics.json").write_text(
        json.dumps(
            jsonable({
                "point_count": int(len(full_points)),
                "downsampled_point_count": int(len(dense_points)),
                "ground": ground_stats,
                "dem": dem_stats,
                "sessions": [
                    {
                        "label": session.label,
                        "scan": session.scan_stats,
                        "icp": session.icp_stats,
                        "quality": session.quality,
                    }
                    for session in sessions
                ],
            }),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
