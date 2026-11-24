"""Build a self-contained dynamic point-cloud tracking HTML for 20261116 session 9."""
from __future__ import annotations

import base64
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]
from backend import decoder  # noqa: E402
import rope_live_track_20261116 as rt  # noqa: E402

OUT_DIR = ROOT / "Plan/evidence/thin-wire/20261116-tracking-html"
BUILD_DIR = OUT_DIR / "_build"
HTML_OUT = OUT_DIR / "动态点云跟踪回放.html"
TEMPLATE = BUILD_DIR / "dynamic_pointcloud_template.html"
DATA_OUT = BUILD_DIR / "dynamic_pointcloud_data.json"
F5_TRACKS = ROOT / "Plan/evidence/thin-wire/20261116-moving-window-sweep-v1/f05/tracks.json"
V4_MARKS = ROOT / "Plan/evidence/thin-wire/20261116-single-line-marks-v1/marks.json"
POINT_SCALE = 10  # decimetres
BOX_SCALE = 100  # centimetres
BACKGROUND_RADIUS_M = 0.25
STATIC_CELL_M = 0.8


def encode_int16(values: np.ndarray, scale: int) -> str:
    numbers = np.rint(np.asarray(values, dtype=float).reshape(-1) * scale).astype(np.int64)
    if numbers.size and (numbers.min() < -32768 or numbers.max() > 32767):
        raise ValueError(f"int16 range exceeded: {numbers.min()}..{numbers.max()}")
    raw = numbers.astype("<i2").tobytes()
    return base64.b64encode(raw).decode("ascii")


def encode_uint8(values: np.ndarray) -> str:
    raw = np.asarray(values, dtype=np.uint8).reshape(-1).tobytes()
    return base64.b64encode(raw).decode("ascii")


def voxel_centres(points: np.ndarray, cell_m: float) -> np.ndarray:
    if not len(points):
        return points
    keys = np.floor(points / cell_m).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    accum = np.zeros((counts.size, 3), dtype=float)
    np.add.at(accum, inverse, points)
    return accum / counts[:, None]


def build_data() -> dict:
    paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
    background_path = paths[0]
    run_path = paths[8]
    background_scan = decoder.scan_pcap(background_path)
    background_indices = range(0, min(300, len(background_scan.frames)), 2)
    background_raw = rt.read_road(background_path, background_scan, background_indices)
    background_tree = cKDTree(background_raw)
    background_display = voxel_centres(background_raw, STATIC_CELL_M)
    static_mask = (
        (background_display[:, 0] >= 19.0) & (background_display[:, 0] <= 93.0)
        & (background_display[:, 1] >= -32.0) & (background_display[:, 1] <= 0.0)
        & (background_display[:, 2] >= 2.0) & (background_display[:, 2] <= 37.0)
    )
    background_display = background_display[static_mask]

    run_scan = decoder.scan_pcap(run_path)
    frame_count = len(run_scan.frames)
    frame_points: list[str] = []
    raw_frame_points: list[str] = []
    raw_frame_intensity: list[str] = []
    dynamic_total = 0
    raw_total = 0
    display_mask_counts: list[int] = []
    raw_mask_counts: list[int] = []
    display_bounds = []
    with run_path.open("rb") as stream:
        for frame in range(frame_count):
            if not run_scan.frames[frame]["complete"]:
                frame_points.append("")
                raw_frame_points.append("")
                raw_frame_intensity.append("")
                display_mask_counts.append(0)
                raw_mask_counts.append(0)
                continue
            points4 = decoder.decode_frame(run_path, run_scan.frames[frame], 1, source=stream)
            xyz = points4[:, :3]
            sector = rt.sector_mask(xyz)
            raw_visible = (
                (xyz[:, 0] >= 19.0) & (xyz[:, 0] <= 93.0)
                & (xyz[:, 1] >= -32.0) & (xyz[:, 1] <= 0.0)
                & (xyz[:, 2] >= 2.0) & (xyz[:, 2] <= 37.0)
            )
            raw_index = sector & raw_visible
            raw_pts = xyz[raw_index]
            raw_intensity = points4[raw_index, 3]
            raw_total += len(raw_pts)
            raw_mask_counts.append(int(len(raw_pts))
                                   )
            raw_frame_points.append(encode_int16(raw_pts, POINT_SCALE) if len(raw_pts) else "")
            raw_frame_intensity.append(encode_uint8(raw_intensity) if len(raw_intensity) else "")

            pts = xyz[sector]
            if len(pts):
                distance, _ = background_tree.query(pts, workers=-1)
                pts = pts[distance > BACKGROUND_RADIUS_M]
            display_mask = (
                (pts[:, 0] >= 19.0) & (pts[:, 0] <= 93.0)
                & (pts[:, 1] >= -32.0) & (pts[:, 1] <= 0.0)
                & (pts[:, 2] >= 2.0) & (pts[:, 2] <= 37.0)
            )
            pts = pts[display_mask]
            if len(pts):
                display_bounds.append([pts.min(axis=0).tolist(), pts.max(axis=0).tolist()])
            dynamic_total += len(pts)
            display_mask_counts.append(int(len(pts)))
            frame_points.append(encode_int16(pts, POINT_SCALE) if len(pts) else "")
            if frame % 50 == 0:
                print("decoded frame", frame, "dynamic", len(pts), "raw", len(raw_pts), flush=True)

    five_payload = json.loads(F5_TRACKS.read_text(encoding="utf8"))
    five_session = next(item for item in five_payload["sessions"] if item["session"].endswith("跑动"))
    five_rows = []
    for row in five_session["track_rows"]:
        box = row.get("box_corners")
        centre = row.get("centre_m")
        span = row.get("span_m")
        distance = row.get("range_m")
        role = "current" if row["status"] in {"ACQUIRED", "REACQUIRED", "TRACKING"} else (
            "history" if row["status"] == "SPARSE_FIT_HISTORY" else "none"
        )
        five_rows.append({
            "f": int(row["frame"]),
            "s": row["status"],
            "role": role,
            "d": round(float(distance), 1) if distance is not None else None,
            "sp": round(float(span), 2) if span is not None else None,
            "c": [round(float(v), 2) for v in centre] if centre is not None else None,
            "b": [[round(float(v), 2) for v in corner] for corner in box] if box else None,
        })

    marks_payload = json.loads(V4_MARKS.read_text(encoding="utf8"))
    marks_session = next(item for item in marks_payload["sessions"] if item["session"].endswith("跑动"))
    v4_meta = []
    v4_boxes = []
    v4_centre_path = []
    for record in marks_session["records"]:
        track = record["tracks"][0] if record.get("tracks") else None
        if track is None:
            v4_meta.append(None)
            v4_boxes.append([0.0] * 24)
        else:
            v4_meta.append({
                "d": round(float(track["nearest_distance_m"]), 1),
                "sp": round(float(track["span_m"]), 2),
                "s": track["state"],
                "r": "M" if track["evidence_role"] == "MEASURED_CURRENT" else "P",
                "a": round(float(record.get("age_s", 0.0)), 2),
                "c": [round(float(v), 2) for v in track["centre_m"]],
            })
            v4_boxes.append([float(v) for corner in track["box_corners"] for v in corner])
            v4_centre_path.append({
                "f": int(record["frame"]),
                "c": [round(float(v), 2) for v in track["centre_m"]],
            })
    # Keep one slot per exact frame; protect against records shorter than the scan.
    if len(v4_meta) < frame_count:
        v4_meta.extend([None] * (frame_count - len(v4_meta)))
        v4_boxes.extend([[0.0] * 24] * (frame_count - len(v4_boxes)))
    elif len(v4_meta) > frame_count:
        v4_meta = v4_meta[:frame_count]
        v4_boxes = v4_boxes[:frame_count]

    start_frame = min(300, frame_count - 1)
    data = {
        "meta": {
            "label": "REAL_PCAP_DIAGNOSTIC",
            "capture": "20261116-142124-303700跑动",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "frame_count": frame_count,
            "fps": 10,
            "start_frame": start_frame,
            "background": "20261116-141154-803200 (声明无绳)",
            "background_radius_m": BACKGROUND_RADIUS_M,
            "static_cell_m": STATIC_CELL_M,
            "static_points": int(len(background_display)),
            "dynamic_points": int(dynamic_total),
            "dynamic_frame_mean": round(float(np.mean(display_mask_counts)), 2),
            "dynamic_frame_max": int(np.max(display_mask_counts)),
            "raw_points": int(raw_total),
            "raw_frame_mean": round(float(np.mean(raw_mask_counts)), 2),
            "raw_frame_max": int(np.max(raw_mask_counts)),
            "point_scale": POINT_SCALE,
            "box_scale": BOX_SCALE,
            "scene": {"x": [19.0, 93.0], "y": [-32.0, 0.0], "z": [0.0, 37.0]},
            "five_summary": {
                "current": 77, "direct": 69, "history": 8, "held": 12,
                "lost": 0, "boxed": 89, "updates": 93,
            },
            "v4_summary": {
                "current": 27, "held": 57, "lost": 6, "boxed": 84,
                "updates": 93,
            },
            "boundary": "固定扇区动态回波；无逐点/逐帧真值。5帧窗口为开发诊断，不是正式验收。",
        },
        "static_points": encode_int16(background_display, POINT_SCALE),
        "frame_points": frame_points,
        "raw_frame_points": raw_frame_points,
        "raw_frame_intensity": raw_frame_intensity,
        "five": five_rows,
        "v4": {
            "meta": v4_meta,
            "boxes": encode_int16(np.asarray(v4_boxes, dtype=float), BOX_SCALE),
            "centre_path": v4_centre_path,
        },
    }
    if display_bounds:
        lows = np.min(np.asarray([item[0] for item in display_bounds]), axis=0)
        highs = np.max(np.asarray([item[1] for item in display_bounds]), axis=0)
        print("dynamic bounds", lows.tolist(), highs.tolist(), flush=True)
    print("background raw", len(background_raw), "display", len(background_display), flush=True)
    print("dynamic total", dynamic_total, "frame mean/max", data["meta"]["dynamic_frame_mean"],
          data["meta"]["dynamic_frame_max"], flush=True)
    print("raw total", raw_total, "frame mean/max", data["meta"]["raw_frame_mean"],
          data["meta"]["raw_frame_max"], flush=True)
    print("start frame", start_frame, "five row",
          next((row for row in five_rows if row["f"] == start_frame), None), flush=True)
    return data


def build_html(data: dict) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf8")
    marker = "__DATA_JSON__"
    if marker not in template:
        raise RuntimeError(f"Template marker missing: {marker}")
    html = template.replace(marker, data_json)
    HTML_OUT.write_text(html, encoding="utf8")
    DATA_OUT.write_text(data_json, encoding="utf8")
    print("wrote", HTML_OUT, HTML_OUT.stat().st_size, "bytes", flush=True)
    print("wrote", DATA_OUT, DATA_OUT.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    build_html(build_data())
