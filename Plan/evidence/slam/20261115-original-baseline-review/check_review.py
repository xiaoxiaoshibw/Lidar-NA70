"""Read-only baseline audit; synthetic ground-index check, no map building.

The candidate fix is applied only to an AST in memory. The original source
and captures are never changed. Run from the repository root with web/.venv.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "build_lidar_slam.py"
SOURCE_HASH = "062cb8c6231fbd1445ed206b37fbf3e7112275620a4fd4f888372358d8e05834"
SESSION_IDS = (
    "20261111-162048-547700", "20261111-162216-840500",
    "20261111-162335-049400", "20261111-162652-675200",
)


class GroundCloud:
    def segment_plane(self, **kwargs):
        # RANSAC indices refer to the three range-filtered points, all z=-2.
        return [0.0, 0.0, 1.0, 2.0], [0, 1, 2]


def evaluate(function):
    namespace = {
        "np": np,
        "voxel_downsample": lambda points, voxel: (points, np.arange(len(points))),
        "to_open3d": lambda points: GroundCloud(),
    }
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    points = np.array([
        [0.0, 0.0, 99.0], [1.0, 0.0, 100.0],
        [10.0, 0.0, -2.0], [20.0, 0.0, -2.0], [30.0, 0.0, -2.0],
    ])
    transform, stats = namespace["estimate_ground"](points)
    return dict(ground_z_before_m=stats["ground_z_before_m"], tz_m=transform[2, 3])


def timeline(folder):
    sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
    from backend import decoder

    events = [json.loads(line) for line in
              (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    started = next(float(row["t_unix"]) for row in events
                   if row.get("kind") == "lidar_started")
    imu = [json.loads(line) for line in
           (folder / "imu_frames.jsonl").read_text(encoding="utf-8").splitlines()]
    times = np.asarray([float(row["t_unix"]) for row in imu])
    scan = decoder.scan_pcap(folder / "raw/lidar.pcap")
    packets = np.asarray([t for frame in scan.frames for t in frame["packet_capture_times"]])
    assert len(packets) and len(times) and np.all(np.diff(times) >= 0)
    return dict(
        lidar_started_unix=started, pcap_first_unix=float(packets[0]),
        pcap_last_unix=float(packets[-1]), imu_first_unix=float(times[0]),
        imu_last_unix=float(times[-1]), imu_rows=len(times),
        imu_unique_host_times=len(np.unique(times)), valid_packets=scan.valid_packets,
        frames=len(scan.frames), first_packet_minus_event_ms=float((packets[0]-started)*1000),
        imu_first_minus_pcap_first_ms=float((times[0]-packets[0])*1000),
        imu_last_minus_pcap_last_ms=float((times[-1]-packets[-1])*1000),
        packets_before_imu=int(np.sum(packets < times[0])),
        packets_after_imu=int(np.sum(packets > times[-1])),
    )


def main():
    source_bytes = SOURCE.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    assert digest == SOURCE_HASH, "Original source changed; review before reusing this audit"
    module = ast.parse(source_bytes.decode("utf-8"))
    original = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "estimate_ground")
    candidate = copy.deepcopy(original)
    assignments = [node for node in ast.walk(candidate) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "transformed"
                           for target in node.targets)]
    assert len(assignments) == 1
    expression = assignments[0].value
    assert isinstance(expression, ast.BinOp) and isinstance(expression.left, ast.Name)
    assert expression.left.id == "sample"
    expression.left.id = "near"
    observed, proposed = evaluate(original), evaluate(candidate)
    assert observed == dict(ground_z_before_m=99.0, tz_m=-99.0)
    assert proposed == dict(ground_z_before_m=-2.0, tz_m=2.0)

    archive = ROOT / "radar_capture_data/20261111-162652-675200数据.zip"
    with zipfile.ZipFile(archive) as source_zip:
        members = source_zip.namelist()
    versions = {}
    for name in ("numpy", "scipy", "open3d", "matplotlib", "pytest"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sessions = []
    for session_id in SESSION_IDS:
        folder = ROOT / "radar_capture_data/step_scan_20261111_extracted" / session_id
        files = [folder / relative for relative in
                 ("raw/lidar.pcap", "imu_frames.jsonl", "manifest.json", "events.jsonl")]
        assert all(path.is_file() for path in files), f"Missing input: {session_id}"
        sessions.append(dict(session_id=session_id, pcap_bytes=files[0].stat().st_size,
                             timeline=timeline(folder)))
    print(json.dumps(dict(
        status="READ_ONLY_REVIEW_COMPLETE",
        evidence_kinds=["SYNTHETIC_INDEX_REPRODUCER", "REAL_INPUT_METADATA_AND_PACKET_TIMELINE"],
        code_sha256=digest, python=platform.python_version(), packages=versions,
        ground_index=dict(original=observed, candidate_in_memory_only=proposed),
        archive_member_count=len(members),
        archive_ply_count=sum(name.lower().endswith(".ply") for name in members),
        sessions=sessions, input_content_hashes_rechecked=False,
        original_source_modified=False, map_reconstruction_run=False,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
