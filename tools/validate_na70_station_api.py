"""Run real fixed-station API jobs and compare a frozen B1 evidence directory.

The fixed-solver experiment injects only an already observed RANSAC output at
the solver boundary after an exact near-cloud assertion. It is a validation
fixture, never a production configuration or a claimed new measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time
import traceback
from uuid import uuid4

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))

import numpy as np
from fastapi.testclient import TestClient
from backend.app import create_app
from backend import station_baseline
from backend.station_inputs import SESSION_SPECS, sha256


def save(path, value):
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(station_baseline.jsonable(value), ensure_ascii=False,
                                     indent=2, allow_nan=False), "utf-8")
    temporary.replace(target)


def read_exported_map(path):
    """Read this project's output schema, not an unavailable input PLY."""
    with Path(path).open("rb") as handle:
        lines = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("incomplete baseline map header")
            lines.append(line.decode("ascii").strip())
            if line == b"end_header\n":
                break
        properties = [line for line in lines if line.startswith("property ")]
        expected = ["property float x", "property float y", "property float z",
                    "property float intensity", "property uchar session", "property float time_s"]
        if properties != expected:
            raise ValueError("unexpected baseline output map schema")
        count = int(next(line.split()[-1] for line in lines if line.startswith("element vertex ")))
        records = np.fromfile(handle, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                             ("i", "<f4"), ("session", "u1"), ("t", "<f4")], count=count)
    if len(records) != count:
        raise ValueError("incomplete baseline output map")
    return np.column_stack([records[name] for name in ("x", "y", "z")])


def import_links(app, input_root, maximum_frames, session_specs=SESSION_SPECS):
    """Index byte-identical hardlinks through the existing Store.index path."""
    store = app.state.store
    sources = []
    for session_id, label in session_specs:
        folder = input_root / session_id
        original = folder / "raw" / "lidar.pcap"
        identifier = str(uuid4())
        target = store.directory(identifier)
        target.mkdir()
        os.link(original, target / "capture.pcap")
        meta = dict(id=identifier, filename=f"{session_id}.pcap", size=original.stat().st_size,
                    status="indexing", progress=0., frame_count=0, duration=0., valid_packets=0,
                    invalid_packets=0, ignored_packets=0, warnings=[], error=None,
                    analysis_status="not_analyzed", analysis_progress=0, analysis_error=None,
                    sha256=sha256(original), created_at=time.time(),
                    import_method="HARDLINK_SAME_BYTES_THEN_PRODUCTION_STORE_INDEX")
        store.items[identifier] = dict(meta=meta, frames=[], analysis=None,
                                       cancel=threading.Event(), analysis_cancel=threading.Event())
        store.save(store.items[identifier])
        store.index(identifier)
        if meta["status"] != "ready":
            raise RuntimeError(f"capture indexing failed: {meta}")
        source = dict(capture_id=identifier, station_session_dir=str(folder))
        if maximum_frames is not None:
            source["max_frames"] = maximum_frames
        sources.append(source)
        print(json.dumps(dict(stage="indexed", session=session_id, capture_id=identifier,
                              frames=meta["frame_count"])), flush=True)
    return sources


def wait_job(client, job_id, timeout=3600):
    started, last_progress = time.monotonic(), -1
    while time.monotonic() - started < timeout:
        response = client.get(f"/api/mapping/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["status"] in ("ready", "error", "cancelled"):
            return job
        if int(job.get("progress", 0) // 10) != last_progress:
            last_progress = int(job.get("progress", 0) // 10)
            print(json.dumps(dict(stage="api_progress", job_id=job_id,
                                  status=job["status"], progress=job["progress"])), flush=True)
        time.sleep(.25)
    raise TimeoutError(job_id)


def compare(directory, reference, tolerance):
    ref_report = json.loads((reference / "station_report.json").read_text("utf-8"))
    got_report = json.loads((directory / "station" / "station_report.json").read_text("utf-8"))
    expected = read_exported_map(reference / "map.ply")
    with np.load(directory / "station" / "full_resolution.npz") as cloud:
        actual = cloud["points"]
        equal_shape = actual.shape == expected.shape
        maximum_point_error = float(np.max(np.abs(actual - expected))) if equal_shape else None
    pose_errors = [float(np.max(np.abs(np.asarray(actual_session["world_from_yaw_corrected_session"])
                                         - np.asarray(expected_session["world_from_yaw_corrected_session"]))))
                   for actual_session, expected_session in zip(got_report["sessions"], ref_report["sessions"])]
    def decisions(path):
        return [(row["session"], row["round"], row["accepted"], row["reasons"])
                for row in (json.loads(line) for line in path.read_text("utf-8").splitlines())]
    same_decisions = decisions(directory / "station" / "icp_candidates.jsonl") == decisions(reference / "icp_candidates.jsonl")
    passed = (equal_shape and maximum_point_error <= tolerance["points_abs_m"]
              and max(pose_errors, default=0.) <= tolerance["matrix_abs"] and same_decisions)
    return dict(status="PASSED" if passed else "FAILED", points_shape_equal=equal_shape,
                point_count=len(expected), maximum_coordinate_difference_m=maximum_point_error,
                maximum_pose_matrix_difference=max(pose_errors, default=0.),
                pose_matrix_differences=pose_errors, accept_reject_equal=same_decisions,
                reference_yaw_difference_deg=got_report["reference_yaw_deg"] - ref_report["reference_yaw_deg"],
                plane_original=ref_report["ground"]["plane_coefficients_abcd"],
                plane_api=got_report["ground"]["plane_coefficients_abcd"],
                tolerance=tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=ROOT / "radar_capture_data/step_scan_20261111_extracted")
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--experiment", choices=("fresh", "fixed", "both"), default="both")
    parser.add_argument("--store-root", type=Path)
    parser.add_argument("--sessions-json", type=Path)
    parser.add_argument("--skip-compare", action="store_true")
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    store_root = args.store_root.resolve() if args.store_root else output / "store"
    maximum_frames = args.max_frames or None
    output.mkdir(parents=True, exist_ok=False)
    tolerance = dict(points_abs_m=5e-5, matrix_abs=1e-8, decisions="EXACT")
    run = dict(status="running", command=[sys.executable, *sys.argv], max_frames=maximum_frames,
               store_root=str(store_root),
               environment=dict(python=sys.version, platform=platform.platform(),
                                packages={name: importlib.metadata.version(name) for name in
                                          ("numpy", "scipy", "open3d", "fastapi", "starlette", "httpx")},
                                threads={name: os.environ.get(name) for name in
                                         ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
               input_root=str(args.input_root.resolve()), reference=str(reference),
               experiment=args.experiment, equivalence_tolerance_declared_before_run=tolerance,
               import_method="HARDLINK_SAME_BYTES_THEN_PRODUCTION_STORE_INDEX",
               http_transport="in_process_TestClient; no listening socket",
               fixed_solver_scope="VALIDATION_FIXTURE_ONLY; observed plane and inliers replayed after exact near-cloud assertion",
               started_at=time.time(), experiments=[])
    save(output / "run.json", run)
    (output / "source").mkdir()
    source_paths = [Path(__file__), *[ROOT / "web/backend" / name for name in
                    ("mapping.py", "mapping_jobs.py", "app.py", "station_inputs.py",
                     "station_baseline.py", "station_baseline.yaml")]]
    for path in source_paths:
        shutil.copy2(path, output / "source" / path.name)
    save(output / "source_manifest.json", [dict(path=str(path), sha256=sha256(path)) for path in source_paths])
    original_solver = station_baseline.fit_ground_plane
    fixture = np.load(reference / "ground_fit.npz") if args.experiment != "fresh" else None
    frozen_report = json.loads((reference / "station_report.json").read_text("utf-8")) if fixture is not None else None
    plane = np.asarray(frozen_report["ground"]["plane_coefficients_abcd"]) if frozen_report else None
    def observed_solver(near, cfg):
        if not np.array_equal(near, fixture["near"]):
            raise AssertionError("frozen RANSAC fixture near cloud differs from current upstream numerical result")
        return plane.copy(), fixture["inliers"].tolist()
    try:
        app = create_app(store_root)
        with TestClient(app) as client:
            if args.sessions_json:
                sources = json.loads(args.sessions_json.read_text("utf-8"))
                for source in sources:
                    source.pop("max_frames", None)
                    if maximum_frames is not None:
                        source["max_frames"] = maximum_frames
                    app.state.store.get(source["capture_id"])
            else:
                sources = import_links(app, args.input_root.resolve(), maximum_frames)
            save(output / "sessions.json", sources)
            for kind in (["fresh", "fixed"] if args.experiment == "both" else [args.experiment]):
                station_baseline.fit_ground_plane = observed_solver if kind == "fixed" else original_solver
                request = dict(mode="fixed_station_rotation", sessions=sources)
                response = client.post("/api/mapping/jobs", json=request)
                response.raise_for_status()
                created = response.json()
                finished = wait_job(client, created["job_id"])
                item = dict(kind=kind, job_id=created["job_id"], status=finished["status"],
                            job=finished, request=request)
                if finished["status"] == "ready":
                    directory = store_root / finished["capture_id"] / "mapping" / finished["job_id"]
                    if not args.skip_compare:
                        item["comparison"] = compare(directory, reference, tolerance)
                    exported = client.post(f"/api/mapping/jobs/{finished['job_id']}/export")
                    exported.raise_for_status()
                    item["export"] = exported.json()
                    item["map_metadata_http_status"] = client.get(f"/api/mapping/jobs/{finished['job_id']}/map").status_code
                run["experiments"].append(item)
                save(output / "run.json", run)
                print(json.dumps(dict(stage="api_experiment", kind=kind, job_id=finished["job_id"],
                                      status=finished["status"], comparison=item.get("comparison")), ensure_ascii=False), flush=True)
        station_baseline.fit_ground_plane = original_solver
        with TestClient(create_app(store_root)) as client:
            for item in run["experiments"]:
                restored = client.get(f"/api/mapping/jobs/{item['job_id']}")
                restored.raise_for_status()
                item["restart_status"] = restored.json()["status"]
                item["restart_map_http_status"] = client.get(f"/api/mapping/jobs/{item['job_id']}/map").status_code
        run.update(status="completed", finished_at=time.time(),
                   absolute_accuracy="NOT_EVALUATED",
                   numerical_equivalence_scope="SEE_EXPERIMENT_COMPARISONS; unreplayed fit repeatability remains separately evaluated")
        gate = dict(absolute_accuracy="NOT_EVALUATED", engineering_ready=all(
                    item["status"] == item.get("restart_status") == "ready"
                    and item.get("restart_map_http_status") == 200 for item in run["experiments"]))
        for item in run["experiments"]:
            if "comparison" in item:
                gate["frozen_solver_equivalence" if item["kind"] == "fixed" else "fresh_solver_equivalence"] = dict(
                    passed=item["comparison"]["status"] == "PASSED", **item["comparison"])
        save(output / "validation.json", gate)
    except BaseException as error:
        run.update(status="failed", error=repr(error))
        (output / "failure.log").write_text(traceback.format_exc(), "utf-8")
        raise
    finally:
        station_baseline.fit_ground_plane = original_solver
        if fixture is not None:
            fixture.close()
        save(output / "run.json", run)


if __name__ == "__main__":
    main()
