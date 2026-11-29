"""Traceable PCAP adaptation for the source-preserving station baseline.

Protocol parsing and factory/installation coordinates belong to decoder only.
The original PLY generator is unavailable: this adapter makes no PLY equivalence
claim and does not invent the original PLY d/r/f fields.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from . import decoder


SESSION_SPECS = (
    ("20261111-162048-547700", "正中"),
    ("20261111-162216-840500", "左"),
    ("20261111-162335-049400", "右"),
    ("20261111-162652-675200", "左到右到左"),
)
INPUT_VERSION = "na70-station-pcap-adapter-v1"


def sha256(path: Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _timeline(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("empty or nonfinite timeline")
    delta = np.diff(values)
    positive = delta[delta > 0]
    return dict(count=len(values), first_unix=float(values[0]), last_unix=float(values[-1]),
                min_unix=float(values.min()), max_unix=float(values.max()),
                adjacent_duplicates=int(np.sum(delta == 0)),
                duplicate_rows=int(len(values) - len(np.unique(values))),
                backwards=int(np.sum(delta < 0)),
                positive_gap_median_s=float(np.median(positive)) if len(positive) else None,
                positive_gap_p95_s=float(np.quantile(positive, .95)) if len(positive) else None,
                largest_positive_gaps_s=np.sort(positive)[-10:][::-1].tolist())


def read_imu(folder: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preserve original unwrap-before-stable-sort and duplicate averaging."""
    rows = [json.loads(line) for line in (folder / "imu_frames.jsonl").read_text(encoding="utf-8").splitlines()]
    times = np.asarray([row["t_unix"] for row in rows], dtype=np.float64)
    angles = np.asarray([float(row["euler"][2]) for row in rows], dtype=np.float64)
    if not np.isfinite(angles).all():
        raise ValueError("nonfinite IMU yaw")
    stats = _timeline(times)
    stats["segments"] = sorted(set(row.get("segment", 0) for row in rows))
    yaw = np.degrees(np.unwrap(np.radians(angles)))
    order = np.argsort(times, kind="stable")
    unique, inverse = np.unique(times[order], return_inverse=True)
    sums = np.bincount(inverse, weights=yaw[order])
    counts = np.bincount(inverse)
    stats["duplicate_handling"] = "unwrap_in_original_order_then_stable_sort_and_average"
    stats["outside_interpolation"] = "endpoint_hold_preserved"
    return unique, sums / np.maximum(counts, 1), stats


def load_station_session(folder: Path, index: int, label: str,
                         min_range: float = 2.0, max_range: float = 300.0,
                         max_frames: int | None = None, install_direction: int = 1) -> dict:
    folder = Path(folder)
    if not np.isfinite([min_range, max_range]).all() or not 0 <= min_range < max_range:
        raise ValueError("invalid range interval")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if install_direction not in (1, 2):
        raise ValueError("invalid install_direction")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [float(event["t_unix"]) for event in events if event.get("kind") == "lidar_started"]
    if len(starts) != 1 or not np.isfinite(starts[0]):
        raise ValueError("exactly one finite lidar_started event is required")
    start = starts[0]
    imu_t, imu_yaw, imu_stats = read_imu(folder)
    capture_manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    file_manifest = []
    for item in capture_manifest["files"]:
        path = folder / item["path"]
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("input manifest path escapes session directory")
        actual = sha256(path)
        file_manifest.append(dict(path=item["path"], bytes=path.stat().st_size,
                                  sha256=actual, declared_sha256=item["sha256"],
                                  verified=actual == item["sha256"]))
    if not all(item["verified"] for item in file_manifest):
        raise ValueError(f"capture input hash mismatch: {folder}")
    pcap = folder / "raw/lidar.pcap"
    scan = decoder.scan_pcap(pcap)
    frames = scan.frames if max_frames is None else scan.frames[:max_frames]
    packet_times = np.concatenate([np.asarray(frame["packet_capture_times"], dtype=np.float64) for frame in frames])
    packet_relative = packet_times - start
    packet_compatible = packet_relative.astype(np.float32)
    quantization = packet_compatible.astype(np.float64) - packet_relative
    # Keep accepted observations in their original frame/packet/point order.
    chunks, refs, times, frame_points = [], [], [], []
    source_point_count = 0
    nonfinite_count = 0
    with pcap.open("rb") as source:
        for frame in frames:
            points = decoder.decode_frame(pcap, frame, install_direction=install_direction, source=source)
            source_point_count += len(points)
            finite = np.isfinite(points).all(axis=1)
            nonfinite_count += int(np.sum(~finite))
            if not finite.all():
                raise ValueError("nonfinite decoder output; refusing silent repair")
            distance = np.linalg.norm(points[:, :3], axis=1)
            selected = np.flatnonzero((distance >= min_range) & (distance <= max_range))
            chunks.append(points[selected])
            packet_index = selected // 200
            refs.append(np.column_stack((np.full(len(selected), index, dtype=np.int32),
                                         np.full(len(selected), frame["index"], dtype=np.int32),
                                         frame["packet_start_index"] + packet_index,
                                         selected % 200)).astype(np.int32))
            frame_points.append(selected.astype(np.int32))
            times.append(np.asarray(frame["packet_capture_times"], dtype=np.float64)[packet_index])
    xyzi = np.concatenate(chunks)
    if not len(xyzi):
        raise ValueError("no points survive the original range interval")
    absolute = np.concatenate(times)
    relative = absolute - start
    source_refs = np.concatenate(refs)
    manifest = dict(schema=INPUT_VERSION, session_id=folder.name, label=label, index=index,
        status="PCAP_ADAPTED_BASELINE", ply_equivalence="PLY_EQUIVALENCE_UNVERIFIED",
        folder=str(folder.resolve()), files=file_manifest,
        event_sha256=sha256(folder / "events.jsonl"), manifest_sha256=sha256(folder / "manifest.json"),
        lidar_start=start, packet_timeline=_timeline(packet_times), imu_timeline=imu_stats,
        first_packet_minus_event_ms=float((packet_times[0] - start) * 1000),
        negative_relative_packets=int(np.sum(packet_relative < 0)),
        negative_relative_selected_points=int(np.sum(relative < 0)),
        packets_before_imu=int(np.sum(packet_times < imu_t[0])),
        packets_after_imu=int(np.sum(packet_times > imu_t[-1])),
        selected_points_before_imu=int(np.sum(absolute < imu_t[0])),
        selected_points_after_imu=int(np.sum(absolute > imu_t[-1])),
        float32_relative_time_max_abs_error_s=float(np.max(np.abs(quantization))),
        float32_relative_time_rms_error_s=float(np.sqrt(np.mean(quantization**2))),
        packet_capture_times_float64=packet_times.tolist(),
        all_frames=len(scan.frames), selected_frames=len(frames), valid_packets=scan.valid_packets,
        selected_packets=len(packet_times), invalid_packets=scan.invalid_packets,
        ignored_packets=scan.ignored_packets, warnings=scan.warnings,
        source_points=source_point_count, selected_points=len(xyzi), nonfinite_points=nonfinite_count,
        range_excluded_points=source_point_count-len(xyzi), min_range_m=min_range, max_range_m=max_range,
        install_direction=install_direction, install_evidence="FORMAL_DECODER_DEFAULT_PHYSICAL_INSTALLATION_UNVERIFIED",
        timing="PACKET_APPROXIMATION", time_zero="lidar_started_event_unix",
        baseline_time="float32(packet_capture_time-lidar_started)+same_lidar_started",
        original_time="packet_capture_time_float64_retained_without_clipping",
        refs_columns=["session_index", "frame_index", "global_valid_packet_index", "point_in_packet"],
        source_order="valid packet order retained; no timeline clipping or reordering",
        factory_offsets=[dict(frame=frame["index"], pitch_deg=frame["pitch_offset"], yaw_deg=frame["yaw_offset"])
                         for frame in frames])
    return dict(session_id=folder.name, name=folder.name, label=label, index=index, folder=folder,
                points=xyzi[:, :3].copy(), intensity=xyzi[:, 3].copy(),
                time_s=relative.astype(np.float32), time_absolute=absolute,
                imu_t=imu_t, imu_yaw=imu_yaw, lidar_start=start, manifest=manifest,
                source=dict(refs=source_refs, time_absolute=absolute,
                            frame_point_index=np.concatenate(frame_points)))


def load_station_inputs(root: Path, min_range: float = 2.0, max_range: float = 300.0,
                        max_frames: int | None = None, session_ids: list[str] | None = None,
                        install_direction: int = 1) -> list[dict]:
    root = Path(root)
    requested = {name for name, _ in SESSION_SPECS} if session_ids is None else set(session_ids)
    if not requested or requested - {name for name, _ in SESSION_SPECS}:
        raise ValueError("unknown or empty session selection")
    return [load_station_session(root / name, index, label, min_range, max_range, max_frames, install_direction)
            for index, (name, label) in enumerate(SESSION_SPECS) if name in requested]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    reports = []
    for index, (name, label) in enumerate(SESSION_SPECS):
        data = load_station_session(args.root / name, index, label, max_frames=args.max_frames)
        reports.append(data["manifest"])
        (args.out / f"{name}.json").write_text(json.dumps(data["manifest"], ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(dict(session=name, points=len(data["points"]),
                              negative_packets=data["manifest"]["negative_relative_packets"])), flush=True)
        del data
    repository = Path(__file__).resolve().parents[2]
    archive = repository / "radar_capture_data/20261111-162652-675200数据.zip"
    archive_info = dict(path=str(archive), sha256=sha256(archive)) if archive.is_file() else dict(path=str(archive), exists=False)
    if archive.is_file():
        with zipfile.ZipFile(archive) as source:
            archive_info.update(member_count=len(source.namelist()), ply_members=[name for name in source.namelist() if name.lower().endswith(".ply")])
    source_paths = [p for p in (
                    Path(__file__), repository / "build_lidar_slam.py", repository / "web/backend/decoder.py",
                    repository / "packages/na70_core/na70_core/geometry.py",
                    repository / "ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp") if p.is_file()]
    try:
        import psutil
        memory = psutil.Process().memory_info()
        peak = round(memory.peak_wset / 1024**2, 2) if hasattr(memory, "peak_wset") else None
        peak_note = "OS process high-water RSS for this offline R0 command, not service or per-session memory"
    except ImportError as error:
        peak, peak_note = None, f"existing OS memory counter unavailable: {error}"
    report = dict(schema=INPUT_VERSION, status="R0_INPUT_CONTRACT_COMPLETE_PLY_EQUIVALENCE_UNVERIFIED",
        source_hashes={str(path.relative_to(repository)): sha256(path) for path in source_paths},
        archive=archive_info, original_ply_generator="NOT_FOUND_IN_REPOSITORY_OR_INPUT_ARCHIVE",
        source_ply_directory_exists=(repository / "点云_PLY").exists(),
        sessions=reports, environment=dict(python=sys.version, platform=platform.platform(),
            packages={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "open3d")}),
        command_line=subprocess_command(), elapsed_s=time.perf_counter()-started,
        peak_memory_mb=peak, peak_memory_scope=peak_note,
        coordinate_contract=dict(frame="lidar_link", units="metres; driver angular codes converted to radians",
            distance_code_m=.016, pitch_code_deg=.0258, yaw_code_deg=.0432,
            normal_install_raw_mapping="[d*sin(pitch), -d*cos(yaw)*cos(pitch), -d*sin(yaw)*cos(pitch)]",
            factory_rotation="Ry(pitch_offset) @ Rz(yaw_offset); LAST factory state in each frame",
            yaw_baseline="positive right-handed Rz around decoder Z, positive X toward positive Y",
            physical_yaw_axis_status="UNVERIFIED: source script rotates decoder Z; decoder normal-install main optical axis is X; no IMU-to-LiDAR mounting calibration supplied",
            imu_lidar_extrinsic="ASSUMED_NOT_CALIBRATED", hardware_time_sync="NOT_VERIFIED"),
        claims=dict(absolute_accuracy="NOT_EVALUATED", point_time="PACKET_APPROXIMATION",
                    ply_equivalence="PLY_EQUIVALENCE_UNVERIFIED", field_mapping_accuracy="NOT_EVALUATED"))
    (args.out / "input_contract.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "run.json").write_text(json.dumps({key: report[key] for key in
        ("schema", "status", "source_hashes", "environment", "command_line", "elapsed_s", "peak_memory_mb", "peak_memory_scope", "claims")},
        ensure_ascii=False, indent=2), encoding="utf-8")


def subprocess_command() -> list[str]:
    return [sys.executable, "-m", "backend.station_inputs", *sys.argv[1:]]


if __name__ == "__main__":
    main()
