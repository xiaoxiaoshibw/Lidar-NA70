"""Pre-unpack NA70 classic PCAP recordings into zero-copy mmap replay containers.

Uses the sole official PCAP decoder (`web/backend/decoder.py`) so coordinate
frames, factory pitch/yaw offsets, timestamps, and raw reflectance intensity
remain bit-identical to live/offline decoding.

Supports both:
  * `.na70bin` (64-byte-aligned true OS `np.memmap` zero-copy frame stream)
  * `.na70_replay.npz` (uncompressed portable single-file NumPy archive)
  * optional `imu_host_receive.csv` and Mode M static map embedding.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]

from backend import decoder  # noqa: E402
from na70_core.replay import REPLAY_SCHEMA_VERSION, write_replay_bin, write_replay_npz  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_optional_imu_csv(imu_csv: Path) -> dict[str, np.ndarray] | None:
    if not imu_csv.is_file():
        return None
    ts, quats, gyros, accels = [], [], [], []
    with imu_csv.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            t_val = row.get("host_time_s") or row.get("time_s") or row.get("timestamp_s")
            if t_val is None:
                continue
            try:
                ts.append(float(t_val))
                quats.append([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])])
                gyros.append([
                    float(row.get("gx_rps", row.get("gx", 0.0))),
                    float(row.get("gy_rps", row.get("gy", 0.0))),
                    float(row.get("gz_rps", row.get("gz", 0.0))),
                ])
                accels.append([
                    float(row.get("ax_mps2", row.get("ax", 0.0))),
                    float(row.get("ay_mps2", row.get("ay", 0.0))),
                    float(row.get("az_mps2", row.get("az", 0.0))),
                ])
            except (KeyError, ValueError):
                continue
    if not ts:
        return None
    return {
        "times_s": np.asarray(ts, dtype=np.float64),
        "quat_xyzw": np.asarray(quats, dtype=np.float64),
        "gyro_rps": np.asarray(gyros, dtype=np.float64),
        "accel_mps2": np.asarray(accels, dtype=np.float64),
    }


def pack_pcap_to_replay(
    pcap_path: Path,
    output_path: Path,
    *,
    install_direction: int = 1,
    fmt: str = "bin",
    imu_csv: Path | None = None,
    map_bg_npz: Path | None = None,
    max_frames: int | None = None,
) -> dict:
    """Decode one classic NA70 PCAP using `backend.decoder` and write replay container."""
    t0 = time.perf_counter()
    pcap = Path(pcap_path)
    scan = decoder.scan_pcap(pcap)
    complete_metas = [m for m in scan.frames if m.get("complete")]
    if max_frames is not None and max_frames > 0:
        complete_metas = complete_metas[: int(max_frames)]
    if not complete_metas:
        raise ValueError(f"No complete 100-packet frames found in {pcap}")

    n_frames = len(complete_metas)
    pts_per_frame = int(complete_metas[0]["point_count"])
    pkts_per_frame = int(complete_metas[0]["packet_count"])

    xyz_i = np.empty((n_frames, pts_per_frame, 4), dtype=np.float32)
    packet_times_s = np.full((n_frames, pkts_per_frame), np.nan, dtype=np.float64)
    packet_device_times_s = np.full((n_frames, pkts_per_frame), np.nan, dtype=np.float64)
    frame_indices = np.empty((n_frames,), dtype=np.int64)
    frame_times_s = np.empty((n_frames,), dtype=np.float64)

    with pcap.open("rb") as fh:
        for slot, meta in enumerate(complete_metas):
            arr = decoder.decode_frame(pcap, meta, install_direction=install_direction, source=fh)
            if arr.shape != (pts_per_frame, 4):
                raise ValueError(f"Unexpected decoded frame shape {arr.shape} at frame {meta['index']}")
            xyz_i[slot] = arr
            pkt_cap = meta.get("packet_capture_times") or []
            if len(pkt_cap) == pkts_per_frame:
                packet_times_s[slot] = np.asarray(pkt_cap, dtype=np.float64)
            pkt_dev = meta.get("packet_device_times") or []
            if len(pkt_dev) == pkts_per_frame:
                packet_device_times_s[slot] = np.asarray(
                    [np.nan if v is None else float(v) for v in pkt_dev], dtype=np.float64
                )
            frame_indices[slot] = int(meta["index"])
            t_start = float(meta["time"])
            span = (
                max(0.0, min(0.20, float(meta["end_time"] - meta["capture_time"])))
                if ("end_time" in meta and "capture_time" in meta)
                else 0.0
            )
            frame_times_s[slot] = t_start + span

    imu_data = None
    if imu_csv is not None:
        imu_data = _load_optional_imu_csv(Path(imu_csv))
    else:
        auto_imu = pcap.parent.parent / "imu_host_receive.csv"
        if auto_imu.is_file():
            imu_data = _load_optional_imu_csv(auto_imu)

    map_bg_xyz = None
    if map_bg_npz is not None and Path(map_bg_npz).is_file():
        z = np.load(map_bg_npz, allow_pickle=False)
        for key in ("points", "xyz", "map_bg_xyz"):
            if key in z.files:
                map_bg_xyz = np.asarray(z[key][:, :3], dtype=np.float32)
                break
        z.close()

    cap_sha = sha256_file(pcap)
    meta_out = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_pcap_name": pcap.name,
        "capture_sha256": cap_sha,
        "install_direction": int(install_direction),
        "decoder_version": decoder.DECODER_VERSION,
        "complete_frames": int(n_frames),
        "total_scan_frames": int(len(scan.frames)),
        "points_per_frame": int(pts_per_frame),
        "packets_per_frame": int(pkts_per_frame),
        "nominal_fps": 10.0,
        "packet_time_source": "capture",
        "device_time_present": bool(np.isfinite(packet_device_times_s).any()),
        "has_imu": imu_data is not None,
        "imu_time_grade": "HOST_RECEIVE_GRADE_C" if imu_data is not None else None,
        "has_map_bg": map_bg_xyz is not None,
    }

    if fmt == "bin":
        out = write_replay_bin(
            output_path,
            xyz_i=xyz_i,
            packet_times_s=packet_times_s,
            packet_device_times_s=packet_device_times_s,
            frame_indices=frame_indices,
            frame_times_s=frame_times_s,
            meta=meta_out,
            imu_data=imu_data,
            map_bg_xyz=map_bg_xyz,
        )
    elif fmt == "npz":
        out = write_replay_npz(
            output_path,
            xyz_i=xyz_i,
            packet_times_s=packet_times_s,
            packet_device_times_s=packet_device_times_s,
            frame_indices=frame_indices,
            frame_times_s=frame_times_s,
            meta=meta_out,
            imu_data=imu_data,
            map_bg_xyz=map_bg_xyz,
        )
    else:
        raise ValueError(f"Unsupported format {fmt!r}; choose 'bin' or 'npz'")

    elapsed_s = time.perf_counter() - t0
    return {
        "output_path": str(out),
        "format": fmt,
        "size_mb": round(out.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(elapsed_s, 3),
        "meta": meta_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-unpack NA70 classic PCAP into mmap replay stream")
    ap.add_argument("pcap", type=Path, help="Input .pcap path")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .na70bin or .na70_replay.npz path")
    ap.add_argument("--format", choices=("bin", "npz"), default=None, help="Container format (inferred from suffix if omitted)")
    ap.add_argument("--install-direction", type=int, choices=(1, 2), default=1)
    ap.add_argument("--imu-csv", type=Path, default=None)
    ap.add_argument("--map-bg-npz", type=Path, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    fmt = args.format
    if fmt is None:
        fmt = "npz" if str(args.output).endswith(".npz") else "bin"

    res = pack_pcap_to_replay(
        args.pcap,
        args.output,
        install_direction=args.install_direction,
        fmt=fmt,
        imu_csv=args.imu_csv,
        map_bg_npz=args.map_bg_npz,
        max_frames=args.max_frames,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
