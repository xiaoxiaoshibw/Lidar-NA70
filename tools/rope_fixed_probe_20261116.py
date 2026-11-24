"""Exploratory fixed-sensor rope replay; never a validated live detector."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT / "packages" / "na70_core"))
from backend import decoder  # noqa: E402


def roi_mask(x, bounds):
    return np.isfinite(x).all(axis=1) & np.all((x >= bounds[:, 0]) & (x <= bounds[:, 1]), axis=1)


def read_frame(path, scan, i, source, bounds):
    pts = decoder.decode_frame(path, scan.frames[i], 1, source=source)
    xyz = pts[:, :3]
    mask = (np.linalg.norm(xyz, axis=1) > 0) & roi_mask(xyz, bounds)
    return xyz[mask], np.flatnonzero(mask)


def candidate(points, refs, cfg):
    """Find a line-like accumulation in a cross-section fixed by the prior."""
    if len(points) == 0:
        return None
    direction = np.asarray(cfg["direction"], dtype=float)
    direction /= np.linalg.norm(direction)
    axis1 = np.cross(direction, [0., 0., 1.]); axis1 /= np.linalg.norm(axis1)
    axis2 = np.cross(direction, axis1)
    a, b = points @ axis1, points @ axis2
    edges = [np.arange(*cfg["projection_a"]), np.arange(*cfg["projection_b"])]
    hist, _, _ = np.histogram2d(a, b, bins=edges)
    scores = uniform_filter(hist, size=3, mode="constant") * 9
    maxima = (scores == maximum_filter(scores, size=5)) & (scores >= cfg["min_points"])
    peaks = np.argwhere(maxima)
    peaks = sorted(peaks, key=lambda ij: scores[tuple(ij)], reverse=True)[:cfg["max_peaks"]]
    options = []
    for i, j in peaks:
        aa = (edges[0][i] + edges[0][i + 1]) / 2
        bb = (edges[1][j] + edges[1][j + 1]) / 2
        mask = np.hypot(a - aa, b - bb) <= cfg["tube_radius_m"]
        if mask.sum() < cfg["min_points"]:
            continue
        p = points[mask]; source = refs[mask]
        t = p @ direction
        lo, hi = np.quantile(t, [.05, .95]); span = hi - lo
        bins = np.unique(np.floor((t - lo) / cfg["span_bin_m"]).astype(int))
        occupied = sum((bins >= 0) & (bins <= span / cfg["span_bin_m"]))
        if span < cfg["min_span_m"] or occupied < cfg["min_bins"] or len(np.unique(source[:, 0])) < cfg["min_frames"]:
            continue
        # Fit only to observed points; never extrapolate to an assumed rope length.
        center = np.mean(p, axis=0)
        _, _, vt = np.linalg.svd(p - center, full_matrices=False)
        fit_dir = vt[0]
        if abs(fit_dir @ direction) < cfg["min_direction_cos"]:
            continue
        along = (p - center) @ fit_dir
        ends = np.array([center + np.quantile(along, .05) * fit_dir,
                         center + np.quantile(along, .95) * fit_dir])
        residual = np.linalg.norm(np.cross(p - center, fit_dir), axis=1)
        options.append((occupied, len(p), dict(status="CANDIDATE_FIT", points=len(p),
            frames=len(np.unique(source[:, 0])), occupied_bins=int(occupied), span_m=float(span),
            center_m=center.tolist(), endpoints_m=ends.tolist(), rms_m=float(np.sqrt(np.mean(residual**2))),
            mean_range_m=float(np.linalg.norm(center)), refs=source.tolist())))
    return max(options, key=lambda item: (item[0], item[1]))[2] if options else None


def track_window(candidate_result, previous, missed, cfg):
    """Associate a current fit or hold one bounded, explicitly stale estimate."""
    if candidate_result is not None:
        center = np.asarray(candidate_result["center_m"])
        if previous is None or np.linalg.norm(center - previous["center_m"]) <= cfg["track_max_step_m"]:
            return {"status": "CANDIDATE_CURRENT", "endpoints_m": candidate_result["endpoints_m"],
                    "center_m": candidate_result["center_m"], "missed_windows": 0}, 0
    if previous is not None and missed < cfg["track_max_gap_windows"]:
        return {"status": "HELD_STALE_NO_CURRENT_SUPPORT", "endpoints_m": previous["endpoints_m"],
                "center_m": previous["center_m"], "missed_windows": missed + 1}, missed + 1
    return None, 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(); cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    bounds = np.array(cfg["roi_m"], dtype=float); paths = sorted((ROOT / cfg["sessions_dir"]).glob("*/raw/lidar.pcap"))
    if len(paths) != 9: raise ValueError(f"expected nine sessions, found {len(paths)}")
    scans = [decoder.scan_pcap(p) for p in paths]
    background = []
    with paths[0].open("rb") as source:
        for i in range(0, min(cfg["background_train_frames"], len(scans[0].frames)), cfg["background_stride"]):
            if scans[0].frames[i]["complete"]:
                background.append(read_frame(paths[0], scans[0], i, source, bounds)[0])
    bg = np.concatenate(background); tree = cKDTree(bg)
    metadata = {"config":cfg,"inputs":[{"path":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"frames":len(s.frames),"warnings":s.warnings} for p,s in zip(paths,scans)],"background_points":len(bg),"status":"DEVELOPMENT_DIAGNOSTIC"}
    (args.output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "windows.jsonl").open("w", encoding="utf-8") as output:
        for session,(path,scan) in enumerate(zip(paths,scans)):
            start = cfg["background_train_frames"] if session == 0 else 0
            previous = None; missed = 0
            with path.open("rb") as source:
                for begin in range(start, len(scan.frames) - cfg["window_frames"] + 1, cfg["window_frames"]):
                    clock = time.perf_counter(); pts=[]; refs=[]
                    for i in range(begin, begin + cfg["window_frames"]):
                        if not scan.frames[i]["complete"]: continue
                        p, ids = read_frame(path, scan, i, source, bounds); pts.append(p); refs.append(np.column_stack((np.full(len(ids),i),ids)))
                    if not pts: continue
                    pts=np.concatenate(pts); refs=np.concatenate(refs)
                    dist,_=tree.query(pts,workers=-1); keep=dist > cfg["background_radius_m"]
                    result=candidate(pts[keep],refs[keep],cfg)
                    previous, missed = track_window(result, previous, missed, cfg)
                    row={"session":session+1,"file":str(path),"first_frame":begin,"last_frame":begin+cfg["window_frames"]-1,
                         "start_capture_s":scan.frames[begin]["time"],"end_capture_s":scan.frames[begin+cfg["window_frames"]-1]["time"],
                         "roi_points":len(pts),"foreground_points":int(keep.sum()),"result":result,"track":previous,
                         "processing_s":time.perf_counter()-clock}
                    output.write(json.dumps(row,ensure_ascii=False)+"\n"); output.flush()
            print(f"session {session+1} complete",flush=True)


if __name__ == "__main__": main()
