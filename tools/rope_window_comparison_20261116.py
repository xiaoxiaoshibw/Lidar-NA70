"""Exploratory window-duration comparison for the two user-marked segments."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT / "packages" / "na70_core"))
from backend import decoder, thin_wire  # noqa: E402

OUT = ROOT / "Plan/evidence/thin-wire/20261116-window-duration-compare-v2"
DATA = ROOT / "radar_capture_data/20261116"
CASES = [
    ("near31", np.array([27.33, -10.40, 9.27]), np.array([30.32, -2.53, 10.56])),
    ("near40", np.array([35.28, -12.84, 12.74]), np.array([38.39, -4.87, 13.85])),
]
RADIUS = 0.5  # exploratory, not a measured physical tolerance
MARGIN = 1.0  # remove both end regions to reduce person contamination
ENDS = (100, 200, 280)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    pcaps = sorted(DATA.glob("*/raw/lidar.pcap"))[:3]
    cfg = thin_wire.load_config()
    rows = []
    references = []
    manifest = {"inputs": [], "end_frames": ENDS, "radius_m": RADIUS,
                "end_exclusion_m": MARGIN, "endpoint_source": "user point-cloud markings, not independent truth",
                "notes": "Non-overlapping 5s windows; nested durations overlap within each endpoint; no ground-truth attribution."}
    for session, path in enumerate(pcaps, 1):
        scan = decoder.scan_pcap(path)
        packets = thin_wire.packet_timeline(scan, cfg)
        manifest["inputs"].append({"session": session, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scan_warnings": scan.warnings})
        for end in ENDS:
            selected, info = thin_wire.select_window(packets, end, 5, cfg)
            if info["time_quality"] != "ok":
                raise RuntimeError(f"{session=} {end=} {info['time_quality']=}")
            data = thin_wire.decode_window(path, scan, selected, cfg)
            xyz = data["points"][:, :3]
            for name, a, b in CASES:
                v = b - a; length = float(np.linalg.norm(v)); unit = v / length
                relative = xyz - a
                t = relative @ unit
                distance = np.linalg.norm(relative - t[:, None] * unit, axis=1)
                corridor = data["valid_mask"] & (t >= MARGIN) & (t <= length - MARGIN) & (distance <= RADIUS)
                keep = np.flatnonzero(corridor)
                for i in keep:
                    references.append((session, end, name, int(data["frame_indices"][i]), int(data["point_indices"][i]), int(data["packet_indices"][i]), float(data["device_times"][i]), float(t[i]), float(distance[i])))
                for duration in (None, 0.5, 1.0, 2.0, 5.0):
                    pkts, meta = thin_wire.select_window(packets, end, duration, cfg)
                    packet_ids = np.fromiter((p.index for p in pkts), dtype=np.int64)
                    mask = corridor & np.isin(data["packet_indices"], packet_ids)
                    along = t[mask]
                    counts, _ = np.histogram(along, bins=np.linspace(MARGIN, length - MARGIN, 7))
                    rows.append({"session": session, "end_frame": end, "segment": name,
                        "duration_s": duration if duration is not None else "single_frame",
                        "span_s": meta["actual_span_s"], "quality": meta["time_quality"],
                        "start_frame": meta["first_frame"], "last_frame": end,
                        "start_device_time": meta["actual_start_device_time"], "end_device_time": meta["actual_end_device_time"],
                        "start_capture_relative_s": pkts[0].capture_time - packets[0].capture_time,
                        "end_capture_relative_s": pkts[-1].capture_time - packets[0].capture_time,
                        "packet_count": meta["packet_count"], "valid_points_in_corridor": int(mask.sum()),
                        "unique_frames_with_points": int(np.unique(data["frame_indices"][mask]).size),
                        "unique_packets_with_points": int(np.unique(data["packet_indices"][mask]).size),
                        "occupied_of_6_bins": int(np.count_nonzero(counts)), "counts_by_bin": counts.tolist()})
            print(f"session {session}, frame {end} complete", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "corridor_point_refs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["session", "end_frame", "segment", "frame", "point", "packet", "device_time", "along_m", "distance_m"]); w.writerows(references)


if __name__ == "__main__": main()
