"""E1 source/time selection only; B1 geometry evaluation belongs to full runner."""
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
from backend.station_inputs import SESSION_SPECS, load_station_session, sha256
from backend.station_enhancements import load_dwell_candidates, configuration

out = Path(__file__).parent
began = time.perf_counter()
candidate_path = ROOT / "Plan/evidence/slam/20261115-step-scan-reconstruction/submaps.json"
candidates, candidate_manifest = load_dwell_candidates(candidate_path)
reports = []
for index, (name, label) in enumerate(SESSION_SPECS):
    item = load_station_session(ROOT / "radar_capture_data/step_scan_20261111_extracted" / name, index, label)
    t = item["time_absolute"]
    mask = np.zeros(len(t), dtype=bool)
    selected_candidates = [row for row in candidates if row["session"] == name]
    variants = {}
    for row in selected_candidates:
        mask |= (t >= row["start_unix"]) & (t <= row["end_unix"])
    for seconds in configuration()["e1"]["window_lengths_s"]:
        key = "whole_dwell" if seconds is None else f"{seconds:g}s"
        windows = []
        for row in selected_candidates:
            start, end = row["start_unix"], row["end_unix"]
            edges = np.array([start, end]) if seconds is None else np.r_[np.arange(start, end, seconds), end]
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                take = (t >= a) & ((t <= b) if k == len(edges)-2 else (t < b))
                windows.append(dict(dwell=row["id"], points=int(take.sum()), duration_s=float(b-a)))
        variants[key] = dict(window_count=sum(row["points"] > 0 for row in windows),
                             selected_points=sum(row["points"] for row in windows), windows=windows)
    reports.append(dict(session=name, label=label, source_points=len(t),
        static_candidate_points=int(mask.sum()), excluded_points=int((~mask).sum()),
        coverage_loss=float(np.mean(~mask)), dwell_count=len(selected_candidates), variants=variants))
    del item, t
report = dict(status="SOURCE_SELECTION_STATISTICS_ONLY_B1_GEOMETRY_PENDING", sessions=reports,
    candidate_manifest=candidate_manifest, elapsed_s=time.perf_counter()-began,
    script_sha256=sha256(Path(__file__)), common_point_coordinates="unchanged by E1 selection",
    assumptions="IMU quaternion-speed dwells are exploratory candidates, not reviewed static truth")
(out / "selection_counts.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
