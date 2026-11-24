"""Export local exterior facade meshes supported by NA70 measurements."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import plotly
import scipy

from fit import fit_patch
from viewer import write_viewer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "packages" / "na70_core"))
from na70_core.scene import voxel_downsample


def mesh(origin, tangent, cells, step):
    """One quad per supported raster cell. Retain holes between cells."""
    offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    uv, inverse = np.unique((cells[:, None] + offsets).reshape(-1, 2), axis=0, return_inverse=True)
    uv = uv * step
    xy = origin + uv[:, :1] * tangent
    vertices = np.column_stack([xy, uv[:, 1]])
    indices = inverse.reshape(-1, 4)
    triangles = np.vstack([indices[:, [0, 1, 2]], indices[:, [0, 2, 3]]])
    normal = np.array([tangent[1], -tangent[0]])
    if normal @ origin > 0:
        triangles = triangles[:, ::-1]
    return vertices, triangles


def sample(xyz, limit):
    return xyz[np.linspace(0, len(xyz) - 1, min(len(xyz), limit), dtype=int)]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_obj(path, patches):
    lines = ["# NA70 measured-return-supported local exterior plane patches.",
             "# metres, Z up, fixed-origin diagnostic map. Gaps represent unsupported cells."]
    start = 1
    for patch in patches:
        lines.append(f"g {patch['id']}")
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in patch["vertices"])
        lines.extend(f"f {a} {b} {c}" for a, b, c in patch["triangles"] + start)
        start += len(patch["vertices"])
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main():
    config_path = HERE / "config.yaml"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_dir = HERE.parent / config["source_dir"]
    transform_path = source_dir / "transforms.json"
    poses = json.loads(transform_path.read_text(encoding="utf-8"))
    map_path = source_dir / "B_dwell_yaw.npz"
    files = [config_path, Path(__file__), HERE / "fit.py", HERE / "viewer.py", transform_path, map_path]
    records = []
    patches = []
    support = {}
    for spec in config["patches"]:
        pose = poses[spec["dwell"]]
        path = source_dir / f"{pose['id']}.npz"
        files.append(path)
        with np.load(path) as raw:
            local = raw["points"][:, :3]
            refs = raw["refs"]
        level = np.array(pose["ground_level_rotation"])
        yaw = np.array(pose["initial_yaw_transform"])[:3, :3]
        xyz = ((local @ level.T).astype(np.float32) @ yaw.T).astype(np.float32)
        fit = fit_patch(xyz, refs[:, 1], spec, config)
        if not len(fit["cells"]):
            raise RuntimeError(f"No repeat-supported raster cells for {spec['id']}.")
        cells = np.asarray(fit["cells"], dtype=np.int64)
        indices = np.asarray(fit["test_indices"])
        ix = spec["id"]
        if not len(indices) or not (refs[indices, 1] % 2 == 1).all():
            raise RuntimeError(f"Odd-frame support provenance check failed for {ix}.")
        vertices, triangles = mesh(np.asarray(fit["origin"]), np.asarray(fit["tangent"]),
                                   cells, config["raster_m"])
        points = xyz[indices]
        support[f"{ix}_cells"] = cells
        support[f"{ix}_odd_refs"] = refs[indices]
        support[f"{ix}_odd_xyz"] = points
        support[f"{ix}_origin"] = np.asarray(fit["origin"])
        support[f"{ix}_tangent"] = np.asarray(fit["tangent"])
        row = {
            **spec,
            **{key: val for key, val in fit.items()
               if key not in {"cells", "test_indices", "origin", "tangent", "test_xyz", "train_indices"}},
            "source_session_index": int(refs[indices[0], 0]),
            "range_m_q05_q50_q95": np.quantile(np.linalg.norm(points, axis=1), [.05, .5, .95]).tolist(),
            "map_z_m_q05_q50_q95": np.quantile(points[:, 2], [.05, .5, .95]).tolist(),
            "supported_area_m2": len(cells) * config["raster_m"] ** 2,
            "triangles": len(triangles),
            "odd_shared_cells_point_count": len(indices),
        }
        records.append(row)
        patches.append({**row, "vertices": vertices, "triangles": triangles,
                        "test_xyz": sample(points, config["max_view_points_per_patch"])})
    with np.load(map_path) as data:
        background = data["points"][:, :3]
    keep, _, _ = voxel_downsample(background, config["background_voxel_m"])
    background = sample(background[keep], config["max_background_points"])
    write_obj(HERE / "measured_facade_patches.obj", patches)
    np.savez_compressed(HERE / "patch_support.npz", **support)
    write_viewer(HERE / "measured_facade_model.html", background, patches)
    metrics = {
        "status": "REAL_DATA_LOCAL_FACADE_MESH_DIAGNOSTIC",
        "verification": "WITHIN_DWELL_EVEN_FIT_ODD_CHECK",
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "plotly": plotly.__version__,
        "source_sha256": {str(path.relative_to(HERE.parent)): digest(path) for path in files},
        "background_preview_points": len(background), "patches": records,
    }
    result = json.dumps(metrics, ensure_ascii=False, indent=2)
    (HERE / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
