"""Pure-Python ROS2 message extraction and RViz2 marker specification helpers.

Kept independent of ``rclpy`` runtime so unit tests execute identically on
Windows offline environments and ROS2 Humble (WSL2 / Jetson Orin Nano).
"""
from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np

from . import ensure_na70_core_on_path

ensure_na70_core_on_path()
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    compute_packet_time_offsets,
)

BOX_EDGE_PAIRS = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def header_stamp_to_seconds(header: Any) -> float:
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return 0.0
    sec = float(getattr(stamp, "sec", 0))
    nsec = float(getattr(stamp, "nanosec", 0))
    val = sec + nsec * 1e-9
    return val if math.isfinite(val) else 0.0


def extract_points_from_custom_msg(
    msg: Any,
    *,
    nominal_frame_dt_s: float = 0.1,
    max_intra_frame_span_s: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract ``(xyz, point_time_offsets_s, frame_time_s)`` from ``CustomMsg``.

    ``CustomPoint.offset_time`` is nanoseconds relative to ``timebase``.
    Offsets are converted to strictly causal ``t_pt - t_frame_end <= 0`` seconds.
    """
    pts = getattr(msg, "points", None) or []
    n = len(pts)
    base_t = header_stamp_to_seconds(getattr(msg, "header", None))
    if base_t <= 0.0:
        tb = float(getattr(msg, "timebase", 0))
        if tb > 0.0:
            base_t = tb * 1e-9
    if n == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64), base_t

    xyz = np.empty((n, 3), dtype=np.float64)
    raw_off_ns = np.empty((n,), dtype=np.float64)
    for i, p in enumerate(pts):
        xyz[i, 0] = float(p.x)
        xyz[i, 1] = float(p.y)
        xyz[i, 2] = float(p.z)
        raw_off_ns[i] = float(getattr(p, "offset_time", 0.0))

    max_span = max(0.0, float(max_intra_frame_span_s))
    off_s = raw_off_ns * 1e-9
    t_end_off = float(off_s.max()) if np.isfinite(off_s).all() else 0.0
    if t_end_off > 1e-4 and t_end_off <= max_span:
        rel_offsets = np.clip(off_s - t_end_off, -max_span, 0.0)
        frame_end_t = base_t + t_end_off
    else:
        rel_offsets = compute_packet_time_offsets(
            n,
            nominal_frame_dt_s=nominal_frame_dt_s,
            max_intra_frame_span_s=max_span,
        )
        frame_end_t = base_t

    valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0.0, axis=1)
    return xyz[valid], rel_offsets[valid], frame_end_t


def extract_points_from_pointcloud2(
    msg: Any,
    *,
    nominal_frame_dt_s: float = 0.1,
    max_intra_frame_span_s: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast vectorized extraction from ``sensor_msgs/msg/PointCloud2``."""
    base_t = header_stamp_to_seconds(getattr(msg, "header", None))
    n = int(getattr(msg, "width", 0)) * int(getattr(msg, "height", 0))
    data = bytes(getattr(msg, "data", b""))
    point_step = int(getattr(msg, "point_step", 0))
    if n <= 0 or point_step < 12 or len(data) < n * point_step:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64), base_t

    fields = {f.name: f for f in getattr(msg, "fields", ())}
    if not all(k in fields for k in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64), base_t

    endian = ">" if getattr(msg, "is_bigendian", False) else "<"
    names = ["x", "y", "z"]
    formats = [f"{endian}f4", f"{endian}f4", f"{endian}f4"]
    offsets = [int(fields["x"].offset), int(fields["y"].offset), int(fields["z"].offset)]
    time_field = None
    for cand in ("offset_time", "t", "time"):
        if cand in fields:
            f_t = fields[cand]
            # PointField datatype: 6=UINT32, 7=FLOAT32, 8=FLOAT64
            if f_t.datatype in (6, 7, 8):
                dt_map = {6: f"{endian}u4", 7: f"{endian}f4", 8: f"{endian}f8"}
                names.append(cand)
                formats.append(dt_map[f_t.datatype])
                offsets.append(int(f_t.offset))
                time_field = (cand, f_t.datatype)
                break

    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    arr = np.frombuffer(data, dtype=dtype, count=n)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64, copy=False)

    max_span = max(0.0, float(max_intra_frame_span_s))
    rel_offsets = None
    frame_end_t = base_t
    if time_field is not None:
        fname, ftype = time_field
        raw_t = arr[fname].astype(np.float64, copy=False)
        if np.isfinite(raw_t).all():
            if ftype == 6:  # uint32 ns
                t_s = raw_t * 1e-9
            else:
                t_s = raw_t
            if float(t_s.max()) <= 1e-4 and float(t_s.min()) >= -max_span:
                # Already causal negative offset <= 0
                rel_offsets = np.clip(t_s, -max_span, 0.0)
            elif float(t_s.max()) > 1e-4 and float(t_s.max() - t_s.min()) <= max_span:
                t_max = float(t_s.max())
                rel_offsets = np.clip(t_s - t_max, -max_span, 0.0)
                frame_end_t = base_t + t_max
    if rel_offsets is None:
        rel_offsets = compute_packet_time_offsets(
            n,
            nominal_frame_dt_s=nominal_frame_dt_s,
            max_intra_frame_span_s=max_span,
        )

    valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0.0, axis=1)
    return xyz[valid], rel_offsets[valid], frame_end_t


def build_marker_specs(row: dict, *, frame_id: str = "lidar_frame") -> list[dict]:
    """Convert a PlaygroundWireEngine output row into pure-Python RViz2 marker specs.

    Always prepends a ``DELETEALL`` action so expired/LOST frames never leave
    ghost wire segments in RViz2.
    """
    specs: list[dict] = [{"action": "DELETEALL", "frame_id": frame_id, "ns": "na70_wire", "id": 0}]
    tracks = row.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        tracks = [row]

    mid = 1
    for ti, trk in enumerate(tracks):
        st = trk.get("status")
        is_primary = ti == 0
        if st == PLAYGROUND_STATUS_MEASURED and trk.get("measured_segment_m"):
            p0, p1 = trk["measured_segment_m"]
            line_rgba = (0.13, 0.83, 0.93, 1.0) if is_primary else (0.91, 0.47, 0.98, 1.0)
            box_rgba = (1.0, 0.44, 0.32, 0.9) if is_primary else (0.75, 0.52, 0.99, 0.85)
            specs.append({
                "action": "ADD", "type": "LINE_STRIP", "frame_id": frame_id,
                "ns": "na70_wire_body", "id": mid,
                "points": [list(p0), list(p1)], "scale": (0.06, 0.0, 0.0), "rgba": line_rgba,
            })
            mid += 1
            corners = trk.get("box_corners")
            if corners and len(corners) == 8:
                edge_pts = []
                for a, b in BOX_EDGE_PAIRS:
                    edge_pts.append(list(corners[a]))
                    edge_pts.append(list(corners[b]))
                specs.append({
                    "action": "ADD", "type": "LINE_LIST", "frame_id": frame_id,
                    "ns": "na70_wire_box", "id": mid,
                    "points": edge_pts, "scale": (0.025, 0.0, 0.0), "rgba": box_rgba,
                })
                mid += 1
            if trk.get("forecast_endpoints_m"):
                f0, f1 = trk["forecast_endpoints_m"]
                specs.append({
                    "action": "ADD", "type": "LINE_STRIP", "frame_id": frame_id,
                    "ns": "na70_wire_forecast", "id": mid,
                    "points": [list(f0), list(f1)], "scale": (0.04, 0.0, 0.0), "rgba": (0.29, 0.87, 0.50, 0.9),
                })
                mid += 1
            for h in trk.get("holder_candidates") or ():
                c = h.get("centroid_m")
                if c:
                    specs.append({
                        "action": "ADD", "type": "SPHERE", "frame_id": frame_id,
                        "ns": "na70_wire_holders", "id": mid,
                        "position": list(c), "scale": (0.55, 0.55, 0.55), "rgba": (0.96, 0.62, 0.04, 0.85),
                    })
                    mid += 1
        elif st == PLAYGROUND_STATUS_PREDICTED and trk.get("predicted_segment_m"):
            p0, p1 = trk["predicted_segment_m"]
            specs.append({
                "action": "ADD", "type": "LINE_STRIP", "frame_id": frame_id,
                "ns": "na70_wire_predicted", "id": mid,
                "points": [list(p0), list(p1)], "scale": (0.05, 0.0, 0.0), "rgba": (0.96, 0.77, 0.33, 0.85),
            })
            mid += 1

    # Status HUD text marker above the primary center when present
    center = row.get("center_m")
    if center and row.get("status") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED):
        rng = row.get("center_range_m")
        spd = row.get("deskew_speed_perp_mps")
        txt = (
            f"{row.get('status')} | {rng:.1f}m | v_perp={spd:.2f}m/s | "
            f"dsk={bool(row.get('deskew_applied'))} | NOT_EVALUATED"
            if (rng is not None and spd is not None)
            else f"{row.get('status')} | NOT_EVALUATED"
        )
        specs.append({
            "action": "ADD", "type": "TEXT_VIEW_FACING", "frame_id": frame_id,
            "ns": "na70_wire_hud", "id": mid,
            "position": [float(center[0]), float(center[1]), float(center[2]) + 1.2],
            "scale": (0.0, 0.0, 0.65),
            "rgba": (0.92, 0.96, 1.0, 0.95),
            "text": txt,
        })
    return specs
