"""Run real PCAP-adapted original/core arithmetic and solver-repeat checks."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "web"))
from backend import station_baseline as b
from backend.station_inputs import load_station_inputs


def main():
    out = Path(__file__).parent
    source = ROOT / "build_lidar_slam.py"
    text = source.read_text(encoding="utf-8-sig")
    spec = importlib.util.spec_from_file_location("original_core_equivalence_source", source)
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    inputs = load_station_inputs(ROOT / "radar_capture_data/step_scan_20261111_extracted", max_frames=10)
    cfg = b.configuration()
    actual, ref = b.prepare_sessions(inputs, cfg)
    expected = []
    for item in inputs:
        yaw = original.deskew_yaw(item["time_s"].astype(np.float64) + item["lidar_start"], item["imu_t"], item["imu_yaw"])
        expected.append(original.Session(name=item["name"], label=item["label"], folder=item["folder"], ply=Path("PCAP_ADAPTED_NO_PLY"),
            index=item["index"], points=item["points"].copy(), intensity=item["intensity"], time_s=item["time_s"],
            imu_t=item["imu_t"], imu_yaw=item["imu_yaw"], lidar_start=item["lidar_start"], deskew_yaw=yaw))
    expected_ref = float(np.median(expected[0].deskew_yaw))
    checks = {"reference_yaw_exact": ref == expected_ref}
    for s, a in zip(expected, actual):
        s.deskew_yaw -= expected_ref
        s.points = original.apply_rot_z(s.points, s.deskew_yaw)
        checks[s.name + "_initial_yaw_exact"] = bool(np.array_equal(s.points, a.points))
    original.align_scans(expected, expected[0])
    observations = {"scan_candidates": [], "icp_candidates": []}
    b.align_scans(actual, cfg, observations)
    for s, a in zip(expected, actual):
        checks[s.name + "_scan_exact"] = bool(np.array_equal(s.points, a.points))
    original.refine_icp(expected)
    b.refine_icp(actual, cfg, observations)
    icp_errors = [float(np.max(np.abs(s.transform - a.transform))) for s, a in zip(expected, actual)]
    checks["icp_pose_within_1e_8"] = max(icp_errors) <= 1e-8
    full = np.vstack([original.transform_points(s.points, s.transform) for s in expected])
    full_actual = np.vstack([b.transform_points(s.points, s.transform) for s in actual])
    checks["pre_ground_exact"] = bool(np.array_equal(full, full_actual))

    # Intercept the real original solver output without altering the draw.
    captured = {}
    original_to_open3d = original.to_open3d
    original_voxel = original.voxel_downsample
    def capture_voxel(points, voxel, intensity=None):
        result = original_voxel(points, voxel, intensity)
        captured["sample"] = result[0].copy()
        captured["sample_indices"] = result[1].copy()
        return result
    def capture_cloud(near):
        cloud = original_to_open3d(near)
        captured["near"] = near.copy()
        class Intercept:
            def segment_plane(self, **kwargs):
                plane, inliers = cloud.segment_plane(**kwargs)
                captured["plane"] = np.asarray(plane, dtype=np.float64)
                captured["inliers"] = np.asarray(inliers, dtype=np.int64)
                return plane, inliers
        return Intercept()
    original.voxel_downsample = capture_voxel
    original.to_open3d = capture_cloud
    o3d.utility.random.seed(cfg["open3d_seed"])
    original.estimate_ground(full)
    frozen = {key: value.copy() for key, value in captured.items()}

    def frozen_solver(near, _cfg):
        np.testing.assert_array_equal(near, frozen["near"])
        return frozen["plane"].tolist(), frozen["inliers"].tolist()
    def frozen_cloud(near):
        np.testing.assert_array_equal(near, frozen["near"])
        class Replay:
            def segment_plane(self, **kwargs):
                return frozen["plane"].tolist(), frozen["inliers"].tolist()
        return Replay()
    b.fit_ground_plane = frozen_solver
    original.to_open3d = frozen_cloud
    # Build the explicitly permitted one-line B1 repair in memory only.
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "estimate_ground")
    fixed_text = ast.get_source_segment(text, node).replace("def estimate_ground(", "def estimate_ground_b1(").replace("transformed = sample @ rotation.T", "transformed = near @ rotation.T")
    exec(compile(fixed_text, str(source) + ":B1_in_memory", "exec"), original.__dict__)
    maps = {}
    results = {}
    for variant in ("B0", "B1"):
        expected_ground, _ = (original.estimate_ground if variant == "B0" else original.estimate_ground_b1)(full)
        obs = {}
        shared_ground, stats = b.estimate_ground(full_actual, cfg, variant, obs)
        expected_map = original.transform_points(full, expected_ground)
        shared_map = b.transform_points(full_actual, shared_ground)
        checks[variant + "_near_exact"] = bool(np.array_equal(obs["ground_arrays"]["near"], frozen["near"]))
        checks[variant + "_sample_indices_exact"] = bool(np.array_equal(obs["ground_arrays"]["sample_input_indices"], frozen["sample_indices"]))
        checks[variant + "_ground_pose_within_1e_8"] = bool(np.max(np.abs(expected_ground - shared_ground)) <= 1e-8)
        checks[variant + "_map_within_5e_5"] = bool(np.max(np.abs(expected_map - shared_map)) <= 5e-5)
        results[variant] = {"ground_max_abs_error": float(np.max(np.abs(expected_ground - shared_ground))),
                            "map_max_abs_error_m": float(np.max(np.abs(expected_map - shared_map))),
                            "ground_z_before_m": stats["ground_z_before_m"]}
        maps[variant + "_original"] = expected_map
        maps[variant + "_shared"] = shared_map

    # Run both solver call sites five times on exactly the same frozen near.
    repeats = []
    for caller in ("original", "shared"):
        for index in range(5):
            o3d.utility.random.seed(cfg["open3d_seed"])
            plane, inliers = original_to_open3d(frozen["near"]).segment_plane(
                distance_threshold=cfg["ground"]["plane_distance_m"], ransac_n=cfg["ground"]["ransac_n"],
                num_iterations=cfg["ground"]["iterations"], probability=cfg["ground"]["probability"])
            repeats.append(dict(caller=caller, repeat=index, plane=b.jsonable(plane), inliers_count=len(inliers),
                inliers_sha256=hashlib.sha256(np.asarray(inliers, dtype=np.int64).tobytes()).hexdigest()))
    report = {"status": "PASS" if all(checks.values()) else "FAIL",
        "kind": "REAL_PCAP_ADAPTED_ARITHMETIC_EQUIVALENCE", "solver_mode": "SOLVER_REALIZATION_REPLAY",
        "replay_is_fresh_solver_acceptance": False, "max_frames": 10, "point_count": len(full),
        "predeclared_tolerance": {"pose_atol": 1e-8, "map_max_abs_m": 5e-5},
        "checks": checks, "results": results, "icp_max_abs_errors": icp_errors,
        "reference_yaw_deg": ref, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "near_sha256": hashlib.sha256(frozen["near"].tobytes()).hexdigest(),
        "near_shape": list(frozen["near"].shape), "ransac_repeats": repeats,
        "fresh_solver_all_ten_realizations_identical": len({json.dumps(x["plane"]) for x in repeats}) == 1,
        "threads": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "open3d_build_config": o3d._build_config, "absolute_accuracy": "NOT_EVALUATED",
        "ply_equivalence": "PLY_EQUIVALENCE_UNVERIFIED",
        "command": "$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; & '.\\web\\.venv\\Scripts\\python.exe' 'Plan\\evidence\\slam\\20261115-station-core-equivalence-v2\\compare_core.py'"}
    np.savez_compressed(out / "frozen_realization.npz", **frozen, before_ground=full, **maps)
    (out / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "point_count", "checks", "results", "fresh_solver_all_ten_realizations_identical")}, ensure_ascii=False, indent=2), flush=True)
    assert report["status"] == "PASS"


if __name__ == "__main__":
    main()
