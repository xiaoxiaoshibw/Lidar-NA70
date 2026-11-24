"""Extract diagnostic high-layer regions from recorded NA70 returns."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from viewer import write_viewer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "packages" / "na70_core"))
from na70_core.scene import voxel_downsample


def read_map(path):
    with np.load(path) as data:
        xyz = data["points"][:, :3]
        dwell = data["dwell"]
        refs = data["refs"]
    if len(xyz) == 0 or len(dwell) != len(xyz) or len(refs) != len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Invalid fixed-origin map input.")
    return xyz, dwell, refs


def facade_candidates(xyz, dwell, config):
    ranges = np.linalg.norm(xyz, axis=1)
    source_indices = np.flatnonzero(
        (ranges >= config["min_slant_range_m"]) & (xyz[:, 2] >= config["min_map_z_m"])
    )
    if len(source_indices) == 0:
        return []
    cells = np.floor(xyz[source_indices] / config["cell_m"]).astype(np.int32)
    xy, point_column = np.unique(cells[:, :2], axis=0, return_inverse=True)
    xyz_cells = np.unique(cells, axis=0)
    _, height_count = np.unique(xyz_cells[:, :2], axis=0, return_counts=True)
    origin = xy.min(axis=0)
    grid = np.zeros(tuple(xy.max(axis=0) - origin + 1), dtype=np.bool_)
    supported = xy[height_count >= config["min_height_bins"]]
    grid[tuple((supported - origin).T)] = True
    components, count = label(grid, structure=np.ones((3, 3), dtype=bool))
    component_of_point = components[tuple((xy - origin).T)][point_column]
    component_sizes = np.bincount(components.ravel())

    dwell_xyz = np.unique(np.column_stack([dwell[source_indices], cells]), axis=0)
    dwell_xy, dwell_height_count = np.unique(dwell_xyz[:, :3], axis=0, return_counts=True)
    support = dwell_xy[dwell_height_count >= config["min_height_bins"]]
    support_component = components[tuple((support[:, 1:] - origin).T)]

    results = []
    for component in range(1, count + 1):
        if component_sizes[component] < config["min_xy_cells"]:
            continue
        indices = source_indices[component_of_point == component]
        q05, q95 = np.quantile(xyz[indices, 2], [.05, .95])
        if q95 < config["min_q95_map_z_m"] or q95 - q05 < config["min_q05_to_q95_z_span_m"]:
            continue
        dwells, cells_per_dwell = np.unique(support[support_component == component, 0], return_counts=True)
        enough = cells_per_dwell >= config["min_supported_xy_cells_per_dwell"]
        if np.count_nonzero(enough) >= config["min_support_dwells"]:
            results.append((indices, dwells[enough].tolist(), int(component_sizes[component])))
    return sorted(results, key=lambda item: float(np.median(ranges[item[0]])))


def central_returns(xyz, ranges, config):
    bearing = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    alo, ahi = config["azimuth_deg"]
    rlo, rhi = config["slant_range_m"]
    zlo, zhi = config["map_z_m"]
    return np.flatnonzero((alo <= bearing) & (bearing < ahi) & (rlo <= ranges) & (ranges < rhi)
                          & (zlo <= xyz[:, 2]) & (xyz[:, 2] < zhi))


def sample(indices, limit):
    return indices[np.linspace(0, len(indices) - 1, min(len(indices), limit), dtype=int)]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    config_path = HERE / "config.yaml"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    input_path = HERE.parent / config["source"]
    comparison_path = HERE.parent / config["comparison"]
    xyz, dwell, refs = read_map(input_path)
    last_xyz, _, _ = read_map(comparison_path)
    ranges = np.linalg.norm(xyz, axis=1)
    last_ranges = np.linalg.norm(last_xyz, axis=1)
    quantiles = [.05, .5, .95]
    records = []

    def region(identifier, kind, indices, dwells, cells=None):
        return {
            "id": identifier,
            "kind": kind,
            "count": len(indices),
            "range_m_q05_q50_q95": np.quantile(ranges[indices], quantiles).tolist(),
            "z_m_q05_q50_q95": np.quantile(xyz[indices, 2], quantiles).tolist(),
            "center_xyz_m": np.median(xyz[indices], axis=0).tolist(),
            "support_dwells": dwells,
            "source_sessions": np.unique(refs[indices, 0]).tolist(),
            "xy_cells": cells,
            "xyz": xyz[sample(indices, config["max_preview_points_per_region"])],
        }

    for i, (indices, dwells, cells) in enumerate(facade_candidates(xyz, dwell, config), start=1):
        records.append(region(f"F{i}", "facade_candidate", indices, dwells, cells))
    central = central_returns(xyz, ranges, config["central_return_patch"])
    if len(central):
        patch = region("R1", "return_patch", central, np.unique(dwell[central]).tolist())
        patch["label"] = "中央远处高位回波"
        records.append(patch)
    if not records:
        raise RuntimeError("Found no qualifying far returns.")
    background, _, _ = voxel_downsample(xyz, config["background_voxel_m"])
    background = xyz[sample(background, config["max_background_points"])]
    viewer_path = HERE / "real_far_facades.html"
    write_viewer(viewer_path, background, records)
    metrics = {
        "status": "REAL_DATA_GEOMETRY_DIAGNOSTIC",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_sha256": {
            str(path.relative_to(HERE.parent)): digest(path)
            for path in (input_path, comparison_path, config_path, Path(__file__), HERE / "viewer.py")
        },
        "retained_points": len(xyz),
        "retained_range_ge_190_m": int(np.count_nonzero(ranges >= 190)),
        "retained_range_ge_200_m_and_z_ge_30_m": int(np.count_nonzero((ranges >= 200) & (xyz[:, 2] >= 30))),
        "comparison_retained_range_ge_200_m_and_z_ge_30_m": int(np.count_nonzero(
            (last_ranges >= 200) & (last_xyz[:, 2] >= 30)
        )),
        "background_preview_points": len(background),
        "regions": [{key: value for key, value in row.items() if key != "xyz"} for row in records],
    }
    result = json.dumps(metrics, ensure_ascii=False, indent=2)
    (HERE / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
