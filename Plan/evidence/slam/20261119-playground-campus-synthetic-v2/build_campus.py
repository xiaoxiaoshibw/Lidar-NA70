"""Build a synthetic playground and surrounding towers using recorded NA70 directions."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from campus import building_faces, building_guides

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "20261119-playground-synthetic-v1"
sys.path.insert(0, str(PREVIOUS))
import build as playground


def outside_footprints(x, y, footprints):
    mask = np.ones(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    for footprint in footprints:
        mask &= np.logical_not(playground.in_rectangle(x, y, footprint))
    return mask


def ground_domain(config, plane, footprints):
    xmin, xmax, ymin, ymax = config["bounds_m"]
    step = config["ground_cell_m"]
    x, y = np.meshgrid(np.arange(xmin + step/2, xmax, step),
                       np.arange(ymin + step/2, ymax, step))
    valid = outside_footprints(x, y, footprints)
    return np.column_stack([x[valid], y[valid], playground.height(x[valid], y[valid], plane)])


def sample_faces(faces, plane, spacing):
    parts = []
    for axis, level, (u, v), lower, upper, _ in faces:
        count = np.maximum(1, np.ceil((upper - lower) / spacing).astype(int))
        cu, cv = [(np.arange(n) + 0.5) / n * (b - a) + a for a, b, n in zip(lower, upper, count)]
        pu, pv = np.meshgrid(cu, cv)
        xyz = np.empty((pu.size, 3))
        xyz[:, u], xyz[:, v], xyz[:, axis] = pu.ravel(), pv.ravel(), level
        parts.append(xyz[xyz[:, 2] >= playground.height(*xyz[:, :2].T, plane)])
    return np.concatenate(parts)


def complete_cloud(observed, domain, plane, field_faces, tower_faces, config, footprints):
    ox, oy, oz = observed.T
    ground_like = (playground.in_rectangle(ox, oy, config["bounds_m"])
                   & outside_footprints(ox, oy, footprints)
                   & (abs(oz - playground.height(ox, oy, plane)) < config["ground_fit_max_residual_m"]))
    occupied_ground = playground.ground_cell_ids(observed[ground_like], config)
    proposed_ground = domain[~np.isin(playground.ground_cell_ids(domain, config), occupied_ground)]
    near_structures = sample_faces(field_faces, plane, config["structure_prior_spacing_m"])
    towers = sample_faces(tower_faces, plane, config["tower_prior_spacing_m"])
    size = config["voxel_m"]
    occupied = {tuple(key) for key in np.floor(observed.astype(np.float32) / size).astype(int)}
    accepted = []
    for layer in (proposed_ground, near_structures, towers):
        xyz = layer.astype(np.float32)
        keep = []
        for point, key in zip(xyz, np.floor(xyz / size).astype(int)):
            key = tuple(key)
            if key not in occupied:
                keep.append(point)
                occupied.add(key)
        accepted.append(np.asarray(keep, dtype=np.float32).reshape(-1, 3))
    return accepted


def facade_bins(xyz, face, plane, step, tolerance):
    """Count surface cells near one plane, with a tolerance for range quantization."""
    axis, level, (u, v), lower, upper, _ = face
    shape = np.ceil((upper - lower) / step).astype(int)
    uv = xyz[:, (u, v)]
    # Exclude ambiguous edge hits that lie within tolerance of adjoining faces.
    near = ((abs(xyz[:, axis] - level) <= tolerance)
            & np.all((lower + tolerance < uv) & (uv < upper - tolerance), axis=1)
            & (xyz[:, 2] >= playground.height(*xyz[:, :2].T, plane) - tolerance))
    indices = np.floor((uv[near] - lower) / step).astype(int)
    indices = np.clip(indices, 0, shape - 1)
    return int(np.unique(indices[:, 0] * shape[1] + indices[:, 1]).size), int(np.prod(shape))


def coverage_rows(xyz, config, plane, faces):
    rows = []
    step = config["facade_cell_m"]
    tolerance = config["range_quantum_m"] * 0.55
    for index, building in enumerate(config["buildings"]):
        group = faces[5 * index:5 * (index + 1)]
        wall = [facade_bins(xyz, face, plane, step, tolerance) for face in group[:4]]
        roof = facade_bins(xyz, group[-1], plane, step, tolerance)
        rows.append({
            "name": building["name"],
            "wallCellsHit": sum(hit for hit, _ in wall),
            "wallCellsTotal": sum(total for _, total in wall),
            "frontCellsHit": wall[2][0],
            "frontCellsTotal": wall[2][1],
            "rearCellsHit": wall[3][0],
            "rearCellsTotal": wall[3][1],
            "roofCellsHit": roof[0],
            "roofCellsTotal": roof[1],
        })
    return rows


def quad(face, plane):
    axis, level, (u, v), lower, upper, side = face
    a, b = lower
    c, d = upper
    verts = np.empty((4, 3))
    verts[:, u], verts[:, v], verts[:, axis] = [a, c, c, a], [b, b, d, d], level
    if axis != 2:
        verts[:, 2] = np.maximum(verts[:, 2], playground.height(*verts[:, :2].T, plane))
    return verts if side == int(axis != 1) else verts[::-1]


def layout_guides(config, plane):
    xmin, xmax, _, _ = config["bounds_m"]
    front, back = config["road_y_m"]

    def line(xa, xb, y, color):
        return {"kind": "line", "group": "layout", "color": color,
                "points": [[x, y, playground.height(x, y, plane) + 0.025] for x in (xa, xb)]}

    middle = (front + back) / 2
    road = [line(xmin, xmax, y, "#9ea8ae") for y in (front, back)]
    road.extend(line(x, min(x + 4, xmax), middle, "#d5bd8e") for x in range(xmin + 2, xmax, 9))
    return playground.guides(plane) + road


def write_model(path, plane, config, footprints, field_faces, tower_mesh, markings):
    """Write a terrain mesh with building footprints removed and named tower groups."""
    xmin, xmax, ymin, ymax = config["bounds_m"]
    xs = sorted({xmin, xmax, *(x for box in footprints for x in box[:2])})
    ys = sorted({ymin, ymax, *(y for box in footprints for y in box[2:])})
    lines = ["# SYNTHETIC, metres, Z up; fitted terrain and parameterized exterior surfaces.",
             "g fitted_terrain"]
    first = 1

    def add(vertices, command):
        nonlocal first
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
        lines.append(command + " " + " ".join(map(str, range(first, first + len(vertices)))))
        first += len(vertices)

    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            if outside_footprints((x0 + x1)/2, (y0 + y1)/2, footprints):
                add([(x, y, playground.height(x, y, plane))
                     for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], "f")

    lines.append("g goals_and_annex")
    for face in field_faces:
        add(quad(face, plane), "f")
    for i in range(len(config["buildings"])):
        lines.append(f"g tower_{i + 1:02d}")
        for surface in tower_mesh[5*i:5*(i+1)]:
            add(surface["vertices"], "f")
    lines.append("g site_layout_and_facade_guides")
    for mark in markings:
        add(mark["points"], "l")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="override the source of raw NA70 angles")
    args = parser.parse_args()
    start = perf_counter()
    base_config_path = PREVIOUS / "config.json"
    overrides_path = HERE / "config.json"
    base_config = json.loads(base_config_path.read_text(encoding="utf-8"))
    config = {**base_config, **json.loads(overrides_path.read_text(encoding="utf-8"))}
    path = (args.capture or playground.ROOT / config["capture"]).resolve()
    rays, first_count, pattern = playground.read_directions(path, config)
    buildings = config["buildings"]
    footprint = [config["clubhouse_xy_m"], *(b["xy_m"] for b in buildings)]
    world_plane = config["synthetic_ground_plane"]
    field_faces = list(playground.exterior_faces(playground.structures(config)))
    tower_faces = list(building_faces(buildings, world_plane))
    faces = field_faces + tower_faces
    stations = config["stations"] + config["additional_stations"]

    def scan(station, directions):
        return playground.scan_station(directions, station, faces, {
            **config, "sensor_downtilt_deg": station.get("downtilt_deg", config["sensor_downtilt_deg"])
        }, first_count)

    scans = [scan(station, rays) for station in stations]
    first, first_ground, _ = scan(stations[0], rays[:first_count])
    multi = np.concatenate([s[0] for s in scans])
    multi_ground = np.concatenate([s[1] for s in scans])
    if not outside_footprints(*multi_ground[:, :2].T, footprint).all():
        raise RuntimeError("Ground hit lies inside a building footprint.")
    clean = playground.voxel_average(multi, config["voxel_m"])
    fitted_plane = playground.fit_ground(clean.means, config)
    domain = ground_domain(config, fitted_plane, footprint)
    domain_ids = playground.ground_cell_ids(domain, config)
    ground, near_fill, tower_fill = complete_cloud(
        clean.means, domain, fitted_plane, field_faces, tower_faces, config, footprint
    )
    structures = np.vstack([near_fill, tower_fill])
    additions = np.vstack([ground, structures])
    completed = np.vstack([clean.means, additions])
    keys = np.floor(completed.astype(np.float32) / config["voxel_m"]).astype(np.int64)
    if int(clean.weights.sum()) != len(multi) or len(np.unique(keys, axis=0)) != len(keys):
        raise RuntimeError("Export must retain all return counts and have one point per voxel.")

    def ground_count(xyz):
        return int(np.count_nonzero(np.isin(domain_ids, playground.ground_cell_ids(xyz, config))))

    def stage(stage_id, label, xyz, unique, ground_hit, facade, cap):
        index = np.linspace(0, len(xyz) - 1, min(cap, len(xyz)), dtype=int)
        return {
            "id": stage_id, "label": label, "points": len(xyz), "unique": unique,
            "groundHit": ground_hit, "groundTotal": len(domain), "shown": len(index),
            "facadeHit": sum(row["wallCellsHit"] + row["roofCellsHit"] for row in facade),
            "facadeTotal": sum(row["wallCellsTotal"] + row["roofCellsTotal"] for row in facade),
            "xyz": playground.pack(xyz[index]) if cap else "",
        }

    facade_first = coverage_rows(first, config, world_plane, tower_faces)
    facade_one = coverage_rows(scans[0][0], config, world_plane, tower_faces)
    facade_multi = coverage_rows(multi, config, world_plane, tower_faces)
    facade_model = coverage_rows(completed, config, world_plane, tower_faces)
    if any(row["roofCellsHit"] or row["rearCellsHit"] for row in facade_multi):
        raise RuntimeError("Ground-level front/side stations unexpectedly hit a roof or rear face.")
    if any(not row["wallCellsHit"] for row in facade_multi):
        raise RuntimeError("At least one planned tower was missed by all simulated stations.")
    cap = config["raw_preview_limit"]
    multi_count = ground_count(multi_ground)
    modeled_count = ground_count(np.vstack([multi_ground, ground]))
    stages = [
        stage("first", "首帧", first, playground.voxel_average(first, config["voxel_m"]).size,
              ground_count(first_ground), facade_first, cap),
        stage("one", "单站累积", scans[0][0], playground.voxel_average(scans[0][0], config["voxel_m"]).size,
              ground_count(scans[0][1]), facade_one, cap),
        stage("multi", "多站累积", multi, clean.size, multi_count, facade_multi, cap),
        stage("clean", "体素去重", clean.means, clean.size, multi_count, facade_multi, cap),
        stage("complete", "几何补全", completed, clean.size, multi_count, facade_multi, 0),
    ]

    terrain_marks = layout_guides(config, fitted_plane)
    facade_marks = building_guides(buildings, fitted_plane)
    tower_mesh = []
    for i, face in enumerate(tower_faces):
        axis, _, _, _, _, side = face
        building = buildings[i // 5]
        normal = [0, 0, 0]
        normal[axis] = 2*side - 1
        tower_mesh.append({
            "group": "building", "vertices": quad(face, fitted_plane).tolist(),
            "color": building["color"], "normal": normal
        })
    data = {
        "stages": stages, "bounds": config["bounds_m"], "viewBounds": config["bounds_m"],
        "stations": stations, "buildings": buildings,
        "heightMax": max(b["roof_z_m"] for b in buildings), "surfaces": tower_mesh,
        "shapes": terrain_marks + facade_marks,
        "fill": playground.pack(additions), "fillCount": len(additions),
        "groundFillCount": len(ground), "structureFillCount": len(structures),
        "modeledGroundHit": modeled_count,
        "modeledFacadeHit": sum(row["wallCellsHit"] + row["roofCellsHit"] for row in facade_model),
        "buildingCoverage": facade_multi,
        "voxel": config["voxel_m"], "groundStep": config["ground_cell_m"],
        "facadeStep": config["facade_cell_m"], "framesPerStation": config["frames_per_station"],
        "timePerStation": pattern["source_capture_interval_s"],
    }
    template_path = HERE / "viewer.template.html"
    template = template_path.read_text(encoding="utf-8")
    if template.count("__PLAYGROUND_DATA__") != 1:
        raise ValueError("Viewer must have one data placeholder.")
    (HERE / "campus.html").write_text(
        template.replace("__PLAYGROUND_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
        encoding="utf-8",
    )
    playground.write_ply(HERE / "observed.ply", clean.means, clean.weights)
    playground.write_ply(HERE / "completed.ply", clean.means, clean.weights, (ground, structures))
    write_model(HERE / "campus.obj", fitted_plane, config, footprint, field_faces,
                tower_mesh, terrain_marks + facade_marks)
    hash_inputs = [Path(__file__), HERE / "campus.py", template_path, overrides_path,
                   base_config_path, PREVIOUS / "build.py"]
    metrics = {
        "status": "SYNTHETIC", "version": config["version"],
        "capture": str(path), "capture_sha256": playground.sha256(path),
        "source_sha256": {
            str(file.relative_to(HERE.parent)): playground.sha256(file) for file in hash_inputs
        },
        "direction_pattern": pattern, "stages": [
            {key: val for key, val in row.items() if key != "xyz"} for row in stages
        ],
        "station_hits": [len(s[0]) for s in scans],
        "merged_return_count": len(multi) - clean.size,
        "inferred_ground_points": len(ground), "inferred_structure_points": len(structures),
        "inferred_tower_points": len(tower_fill), "ground_cells_observed_or_modeled": modeled_count,
        "tower_cells_observed_or_modeled": data["modeledFacadeHit"],
        "building_coverage": facade_multi, "building_modeled_coverage": facade_model,
        "ground_plane_fit": fitted_plane.tolist(),
        "elapsed_s": round(perf_counter() - start, 3),
    }
    text = json.dumps(metrics, ensure_ascii=False, indent=2)
    (HERE / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
