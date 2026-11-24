"""Replay recoverable NA70 angle codes against a SYNTHETIC playground."""

import argparse
import base64
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core")]

from backend import decoder
from na70_core.geometry import directions_from_codes
from na70_core.observations import direction_known_from_codes
from na70_core.registration import voxel_average


def height(x, y, plane):
    return plane[0] * x + plane[1] * y + plane[2]


def in_rectangle(x, y, bounds):
    xmin, xmax, ymin, ymax = bounds
    return (xmin <= x) & (x < xmax) & (ymin <= y) & (y < ymax)


def structures(config):
    """Supply external dimensions for one building and two tubular goal frames."""
    xmin, xmax, ymin, ymax = config["clubhouse_xy_m"]
    plane = config["synthetic_ground_plane"]
    boxes = [(np.array([xmin, ymin, height(xmin, ymin, plane)]),
              np.array([xmax, ymax, config["clubhouse_roof_z_m"]]))]
    thickness = config["goal_tube_m"]
    half_width = config["goal_inner_width_m"] / 2
    for x in config["goal_positions_x_m"]:
        base = height(x, 0, plane)
        bar = base + config["goal_inner_height_m"]
        for y0, y1 in [(-half_width - thickness, -half_width),
                       (half_width, half_width + thickness)]:
            boxes.append((np.array([x - thickness / 2, y0, base - thickness]),
                          np.array([x + thickness / 2, y1, bar])))
        boxes.append((np.array([x - thickness / 2, -half_width - thickness, bar]),
                      np.array([x + thickness / 2, half_width + thickness, bar + thickness])))
    return boxes


def exterior_faces(boxes):
    for box_index, (lower, upper) in enumerate(boxes):
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for side, bound in enumerate((lower, upper)):
                # Omit interfaces with the ground and between beams. The crossbar
                # still has an underside between its two supports.
                if axis == 2:
                    if box_index % 3 != 0 or box_index == 0 and side == 0:
                        continue
                    if side == 0:
                        trims = np.array([0, boxes[1][1][1] - boxes[1][0][1]])
                        yield axis, bound[axis], other, lower[other] + trims, upper[other] - trims, side
                        continue
                yield axis, bound[axis], other, lower[other], upper[other], side


def read_directions(path, config):
    scan = decoder.scan_pcap(path)
    frames = scan.frames[:config["frames_per_station"]]
    if len(frames) != config["frames_per_station"] or not all(f["complete"] for f in frames):
        raise ValueError("The capture must have the requested number of complete frames.")
    pitch_min, pitch_max = config["raw_pitch_codes"]
    yaw_min, yaw_max = config["raw_azimuth_codes"]
    result = []
    source_returns = no_returns = 0
    with path.open("rb") as source:
        for frame in frames:
            codes = decoder.decode_frame_codes(path, frame, source)
            mask = (direction_known_from_codes(codes)
                    & (codes[:, 1] >= pitch_min) & (codes[:, 1] <= pitch_max)
                    & (codes[:, 2] >= yaw_min) & (codes[:, 2] <= yaw_max))
            no_returns += int(np.count_nonzero(mask & (codes[:, 0] == 0)))
            source_returns += int(np.count_nonzero(mask & (codes[:, 0] > 0)))
            result.append(directions_from_codes(codes[mask], 0, 0).astype(np.float64))
    directions = np.concatenate(result)
    if not len(result[0]):
        raise ValueError("No recoverable in-envelope directions in first frame.")
    return directions, len(result[0]), {
        "point_slots": sum(frame["point_count"] for frame in frames),
        "angle_codes_reused": len(directions),
        "original_nonzero_distance_codes": source_returns,
        "original_zero_distance_codes_with_angles": no_returns,
        "source_capture_interval_s": frames[-1]["end_time"] - frames[0]["capture_time"],
    }


def scan_station(optical_rays, station, faces, config, first_count):
    """Use known synthetic pose and intersect the nearest surface along each ray."""
    # The formal geometry helper already converted raw prism coordinates to +X forward.
    yaw, tilt = np.deg2rad([station["yaw"], config["sensor_downtilt_deg"]])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    rotation = np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0, cp]])
    rays = optical_rays @ rotation.T
    origin = np.array(station["xyz"])
    dx, dy, dz = rays.T
    plane = config["synthetic_ground_plane"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ground_t = (height(*origin[:2], plane) - origin[2]) / (dz - plane[0]*dx - plane[1]*dy)
        gx, gy = origin[0] + ground_t * dx, origin[1] + ground_t * dy
        ground_hit = ((ground_t > 0) & in_rectangle(gx, gy, config["bounds_m"])
                      & ~in_rectangle(gx, gy, config["clubhouse_xy_m"]))
        closest = np.where(ground_hit, ground_t, np.inf)
        surface = np.zeros(len(rays), dtype=np.uint8)
        for axis, bound, (u, v), lower, upper, _ in faces:
            distance = (bound - origin[axis]) / rays[:, axis]
            a, b = origin[u] + distance * rays[:, u], origin[v] + distance * rays[:, v]
            hit = ((distance > 0) & (distance < closest) & (lower[0] <= a) & (a < upper[0])
                   & (lower[1] <= b) & (b < upper[1]))
            ids = np.flatnonzero(hit)
            candidate = origin + distance[ids, None] * rays[ids]
            ids = ids[candidate[:, 2] >= height(*candidate[:, :2].T, plane) - 1e-9]
            closest[ids] = distance[ids]
            surface[ids] = 1
    lo, hi = config["range_m"]
    keep = np.flatnonzero((lo <= closest) & (closest <= hi))
    quantum = config["range_quantum_m"]
    ranges = np.rint(closest[keep] / quantum) * quantum
    exact = origin + closest[keep, None] * rays[keep]
    points = (origin + ranges[:, None] * rays[keep]).astype(np.float32)
    return points, exact[surface[keep] == 0], int(np.count_nonzero(keep < first_count))


def fit_ground(points, config):
    lo, hi = config["ground_fit_initial_z_m"]
    ground = points[(lo < points[:, 2]) & (points[:, 2] < hi)]
    basis = np.column_stack([ground[:, :2], np.ones(len(ground))])
    rough = np.linalg.lstsq(basis, ground[:, 2], rcond=None)[0]
    inliers = abs(basis @ rough - ground[:, 2]) < config["ground_fit_max_residual_m"]
    plane, _, rank, _ = np.linalg.lstsq(basis[inliers], ground[inliers, 2], rcond=None)
    if rank < 3:
        raise ValueError("Insufficient spread for the synthetic ground fit.")
    return plane


def ground_cell_ids(points, config):
    xmin, xmax, ymin, _ = config["bounds_m"]
    step = config["ground_cell_m"]
    col, row = np.floor((points[:, :2] - [xmin, ymin]) / step).astype(int).T
    return row * round((xmax - xmin) / step) + col


def complete_cloud(observed, plane, faces, config):
    xmin, xmax, ymin, ymax = config["bounds_m"]
    step = config["ground_cell_m"]
    x, y = np.meshgrid(np.arange(xmin + step/2, xmax, step), np.arange(ymin + step/2, ymax, step))
    outside = ~in_rectangle(x, y, config["clubhouse_xy_m"])
    ground = np.column_stack([x[outside], y[outside], height(x[outside], y[outside], plane)])
    ox, oy, oz = observed.T
    ground_like = (in_rectangle(ox, oy, config["bounds_m"])
                   & (abs(oz - height(ox, oy, plane)) < config["ground_fit_max_residual_m"]))
    present = ground_cell_ids(observed[ground_like], config)
    proposed_ground = ground[~np.isin(ground_cell_ids(ground, config), present)]

    prior_samples = []
    for axis, other_value, (u, v), lower, upper, _ in faces:
        count = np.maximum(1, np.ceil((upper - lower) / config["structure_prior_spacing_m"]).astype(int))
        cu, cv = [(np.arange(n) + 0.5) / n * (b - a) + a for a, b, n in zip(lower, upper, count)]
        pu, pv = np.meshgrid(cu, cv)
        face = np.empty((pu.size, 3))
        face[:, u], face[:, v], face[:, axis] = pu.ravel(), pv.ravel(), other_value
        prior_samples.append(face[face[:, 2] >= height(*face[:, :2].T, plane)])

    voxel = config["voxel_m"]
    occupied = {tuple(key) for key in np.floor(observed / voxel).astype(int)}
    fills = []
    for proposed in (proposed_ground, np.concatenate(prior_samples)):
        # Choose occupied cells in the same coordinate precision used by the PLY.
        proposed = proposed.astype(np.float32)
        keep = []
        for point, key in zip(proposed, np.floor(proposed / voxel).astype(int)):
            key = tuple(key)
            if key not in occupied:
                keep.append(point)
                occupied.add(key)
        fills.append(np.asarray(keep).reshape(-1, 3))
    return ground, fills


def guides(plane):
    """Field marking and lane layout from the site diagram, with fitted elevations."""
    def path(xy, color):
        return {"kind": "path", "color": color,
                "points": [[x, y, height(x, y, plane) + 0.02] for x, y in xy]}

    white = "#dff5eb"
    markings = [
        path([(-49, -29), (49, -29), (49, 29), (-49, 29), (-49, -29)], white),
        path([(0, -29), (0, 29)], white),
        path([(9.15*np.cos(a), 9.15*np.sin(a)) for a in np.linspace(0, 2*np.pi, 65)], white),
    ]
    for side in [-1, 1]:
        markings.extend(path([(side*49, -width), (side*(49-length), -width),
                              (side*(49-length), width), (side*49, width)], white)
                        for length, width in [(16.5, 20.16), (5.5, 9.16)])
    for r in np.linspace(34.3, 40.3, 7):
        xy = [(33*np.sign(np.cos(a)) + r*np.cos(a), r*np.sin(a))
              for a in np.linspace(-np.pi/2 + 1e-8, 3*np.pi/2 + 1e-8, 173)]
        # The two sampled semicircles are joined by the straight track sections.
        xy = ([(33, -r)] + xy[:86] + [(33, r), (-33, r)] + xy[86:]
              + [(-33, -r), (33, -r)])
        markings.append(path(xy, "#e5a583"))
    return markings


def pack(xyz):
    return base64.b64encode(xyz.astype("<f4").tobytes()).decode("ascii")


def write_ply(path, observed, weights, fills=()):
    xyz = np.concatenate([observed, *fills])
    records = np.empty(len(xyz), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("source", "u1"), ("hits", "<u4"),
    ])
    records["x"], records["y"], records["z"] = xyz.T
    categories = np.repeat(np.arange(1 + len(fills)), [len(observed), *(len(f) for f in fills)])
    colors = np.array([[84, 216, 183], [251, 185, 102], [251, 136, 62]], dtype=np.uint8)
    records["red"], records["green"], records["blue"] = colors[categories].T
    records["source"] = categories
    records["hits"] = np.concatenate([weights, np.zeros(len(xyz) - len(observed), dtype=int)])
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment SYNTHETIC source 0 raycast observation, 1 fitted ground, 2 structure prior\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property uchar source\nproperty uint hits\nend_header\n")
    path.write_bytes(header.encode("ascii") + records.tobytes())


def write_model(path, plane, faces, markings, config):
    """Export the fitted and prior exterior geometry in metres, Z up."""
    lines = ["# SYNTHETIC NA70 playground; fitted terrain and supplied structure priors.",
             "# X long axis, Y short axis, Z up. Coordinates in metres.", "g fitted_terrain"]
    next_index = 1

    def add_geometry(vertices, command):
        nonlocal next_index
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
        lines.append(command + " " + " ".join(map(str, range(next_index, next_index + len(vertices)))))
        next_index += len(vertices)

    xmin, xmax, ymin, ymax = config["bounds_m"]
    left, right, front, back = config["clubhouse_xy_m"]
    for x0, x1, y0, y1 in [(xmin, left, ymin, ymax), (right, xmax, ymin, ymax),
                            (left, right, ymin, front), (left, right, back, ymax)]:
        quad = [(x, y, height(x, y, plane)) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
        add_geometry(quad, "f")

    lines.append("g structure_priors")
    for axis, level, (u, v), lower, upper, side in faces:
        a, b = lower
        c, d = upper
        verts = np.empty((4, 3))
        verts[:, u], verts[:, v], verts[:, axis] = [a, c, c, a], [b, b, d, d], level
        if axis != 2:
            verts[:, 2] = np.maximum(verts[:, 2], height(*verts[:, :2].T, plane))
        if side != int(axis != 1):
            verts = verts[::-1]
        add_geometry(verts, "f")

    lines.append("g layout_guides")
    for marking in markings:
        add_geometry(marking["points"], "l")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="override the source of raw NA70 angles")
    args = parser.parse_args()
    start = perf_counter()
    config_path = HERE / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    path = (args.capture or ROOT / config["capture"]).resolve()
    directions, first_count, pattern = read_directions(path, config)
    faces = list(exterior_faces(structures(config)))
    stations = config["stations"]
    scans = [scan_station(directions, station, faces, config, first_count) for station in stations]
    first = scans[0][0][:scans[0][2]]
    first_ground = scan_station(directions[:first_count], stations[0], faces, config, first_count)[1]
    multi = np.concatenate([s[0] for s in scans])
    multi_ground = np.concatenate([s[1] for s in scans])
    voxel = config["voxel_m"]
    clean = voxel_average(multi, voxel)
    plane = fit_ground(clean.means, config)
    domain, fills = complete_cloud(clean.means, plane, faces, config)
    domain_ids = ground_cell_ids(domain, config)

    def covered(points):
        return int(np.count_nonzero(np.isin(domain_ids, ground_cell_ids(points, config))))

    def stage(stage_id, label, xyz, unique, hits, preview=True):
        cap = config["raw_preview_limit"]
        index = np.linspace(0, len(xyz) - 1, min(cap, len(xyz)), dtype=int)
        return {"id": stage_id, "label": label, "points": len(xyz), "unique": unique,
                "groundHit": hits, "groundTotal": len(domain),
                "shown": len(index) if preview else 0, "xyz": pack(xyz[index]) if preview else ""}

    multi_covered = covered(multi_ground)
    stages = [
        stage("first", "首帧", first, voxel_average(first, voxel).size, covered(first_ground)),
        stage("one", "单站累积", scans[0][0], voxel_average(scans[0][0], voxel).size, covered(scans[0][1])),
        stage("multi", "多站累积", multi, clean.size, multi_covered),
        stage("clean", "体素去重", clean.means, clean.size, multi_covered),
        dict(stage("complete", "几何补全", clean.means, clean.size, multi_covered, preview=False),
             points=clean.size + sum(len(layer) for layer in fills)),
    ]
    fill = np.concatenate(fills)
    map_keys = np.floor(np.concatenate([clean.means, fill]).astype(np.float32) / voxel).astype(np.int64)
    ground_model_hit = covered(np.concatenate([multi_ground, fills[0]]))
    if (int(clean.weights.sum()) != len(multi) or len(np.unique(map_keys, axis=0)) != len(map_keys)
            or not (stages[0]["groundHit"] < stages[1]["groundHit"] < multi_covered < ground_model_hit)
            or any(len(layer) == 0 for layer in fills)):
        raise RuntimeError("Simulation coverage, deduplication or fill invariant failed.")

    markings = guides(plane)
    data = {"stages": stages, "stations": stations, "bounds": config["bounds_m"],
            "fill": pack(fill), "fillCount": len(fill), "groundFillCount": len(fills[0]),
            "structureFillCount": len(fills[1]), "modeledGroundHit": ground_model_hit,
            "voxel": voxel, "groundStep": config["ground_cell_m"],
            "framesPerStation": config["frames_per_station"],
            "timePerStation": pattern["source_capture_interval_s"],
            "shapes": markings}
    template = (HERE / "viewer.template.html").read_text(encoding="utf-8")
    if template.count("__PLAYGROUND_DATA__") != 1:
        raise ValueError("Viewer must have one data placeholder.")
    (HERE / "playground.html").write_text(
        template.replace("__PLAYGROUND_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
        encoding="utf-8",
    )
    write_ply(HERE / "observed.ply", clean.means, clean.weights)
    write_ply(HERE / "completed.ply", clean.means, clean.weights, fills)
    write_model(HERE / "playground.obj", plane, faces, markings, config)
    metrics = {
        "status": "SYNTHETIC", "version": config["version"], "capture": str(path),
        "capture_sha256": sha256(path), "config_sha256": sha256(config_path),
        "generator_sha256": sha256(Path(__file__)), "template_sha256": sha256(HERE / "viewer.template.html"),
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
        "direction_pattern": pattern,
        "stages": [{key: value for key, value in row.items() if key != "xyz"} for row in stages],
        "station_hits": {station["name"]: len(scan[0]) for station, scan in zip(stations, scans)},
        "merged_return_count": len(multi) - clean.size,
        "inferred_ground_points": len(fills[0]), "inferred_structure_points": len(fills[1]),
        "ground_cells_observed_or_modeled": ground_model_hit,
        "ground_plane_fit": plane.tolist(),
        "ground_model_rmse_against_synthetic_plane_m": float(np.sqrt(np.mean(
            (domain[:, 2] - height(*domain[:, :2].T, config["synthetic_ground_plane"]))**2))),
        "elapsed_s": round(perf_counter() - start, 3),
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
