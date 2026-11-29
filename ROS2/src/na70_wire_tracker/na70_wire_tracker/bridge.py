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
    return_intensity: bool = False,
) -> tuple[np.ndarray, np.ndarray, float] | tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Extract ``(xyz, point_time_offsets_s, frame_time_s)`` (or with ``intensity``) from ``CustomMsg``.

    ``CustomPoint.offset_time`` is nanoseconds relative to ``timebase``.
    Offsets are converted to strictly causal ``t_pt - t_frame_end <= 0`` seconds.
    When ``return_intensity=True``, also extracts ``CustomPoint.reflectivity`` (or ``intensity``)
    as ``float32`` so ``fg_gbdt_v2.npz`` receives full radiometric features.
    """
    pts = getattr(msg, "points", None) or []
    n = len(pts)
    base_t = header_stamp_to_seconds(getattr(msg, "header", None))
    if base_t <= 0.0:
        tb = float(getattr(msg, "timebase", 0))
        if tb > 0.0:
            base_t = tb * 1e-9
    if n == 0:
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, np.empty((0,), dtype=np.float32), empty_off, base_t
        return empty_xyz, empty_off, base_t

    xyz = np.empty((n, 3), dtype=np.float64)
    raw_off_ns = np.empty((n,), dtype=np.float64)
    has_refl = hasattr(pts[0], "reflectivity") or hasattr(pts[0], "intensity")
    inten = np.empty((n,), dtype=np.float32) if (return_intensity and has_refl) else None
    for i, p in enumerate(pts):
        xyz[i, 0] = float(p.x)
        xyz[i, 1] = float(p.y)
        xyz[i, 2] = float(p.z)
        raw_off_ns[i] = float(getattr(p, "offset_time", 0.0))
        if inten is not None:
            rv = getattr(p, "reflectivity", getattr(p, "intensity", 0.0))
            inten[i] = float(rv)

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
    if return_intensity:
        inten_out = inten[valid] if inten is not None else None
        return xyz[valid], inten_out, rel_offsets[valid], frame_end_t
    return xyz[valid], rel_offsets[valid], frame_end_t


def extract_points_from_pointcloud2(
    msg: Any,
    *,
    nominal_frame_dt_s: float = 0.1,
    max_intra_frame_span_s: float = 0.20,
    return_intensity: bool = False,
) -> tuple[np.ndarray, np.ndarray, float] | tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Fast vectorized extraction from ``sensor_msgs/msg/PointCloud2``."""
    base_t = header_stamp_to_seconds(getattr(msg, "header", None))
    n = int(getattr(msg, "width", 0)) * int(getattr(msg, "height", 0))
    data = bytes(getattr(msg, "data", b""))
    point_step = int(getattr(msg, "point_step", 0))
    if n <= 0 or point_step < 12 or len(data) < n * point_step:
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, None, empty_off, base_t
        return empty_xyz, empty_off, base_t

    fields = {f.name: f for f in getattr(msg, "fields", ())}
    if not all(k in fields for k in ("x", "y", "z")):
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, None, empty_off, base_t
        return empty_xyz, empty_off, base_t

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

    intensity_field = None
    if return_intensity:
        # PointField datatype: 2=UINT8, 4=UINT16, 6=UINT32, 7=FLOAT32, 8=FLOAT64
        i_dt_map = {
            2: "u1",
            4: f"{endian}u2",
            6: f"{endian}u4",
            7: f"{endian}f4",
            8: f"{endian}f8",
        }
        for cand in ("intensity", "reflectivity"):
            if cand in fields and cand not in names:
                f_i = fields[cand]
                if f_i.datatype in i_dt_map:
                    names.append(cand)
                    formats.append(i_dt_map[f_i.datatype])
                    offsets.append(int(f_i.offset))
                    intensity_field = cand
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
    if return_intensity:
        inten_out = (
            arr[intensity_field][valid].astype(np.float32, copy=True)
            if intensity_field is not None
            else None
        )
        return xyz[valid], inten_out, rel_offsets[valid], frame_end_t
    return xyz[valid], rel_offsets[valid], frame_end_t


_HUMAN_CLASS_RGBA = {
    "pedestrian_runner": (0.98, 0.45, 0.09, 0.95),
    "wire_holder": (0.98, 0.80, 0.08, 0.95),
    "UNKNOWN_MOVING": (0.91, 0.47, 0.98, 0.95),
}
_STOPPED_HUMAN_RGBA = (0.22, 0.74, 0.97, 0.95)


def _oriented_3d_box_corners_sensor(
    obj: dict,
    level_rotation: Any = None,
) -> list[list[float]] | None:
    """Compute 8 3D bounding-box corners in sensor (`lidar_frame`) coordinates."""
    b3 = obj.get("bbox_3d_leveled")
    if isinstance(b3, dict) and b3.get("center_m") and b3.get("size_lwh_m"):
        c_lvl = np.asarray(b3["center_m"], dtype=np.float64).reshape(3)
        l_m, w_m, h_m = [max(0.15, float(v)) for v in b3["size_lwh_m"]]
        yaw = float(b3.get("yaw_rad", obj.get("yaw_rad", 0.0)) or 0.0)
        hl, hw, hh = 0.5 * l_m, 0.5 * w_m, 0.5 * h_m
        local = np.array([
            [-hl, -hw, -hh], [hl, -hw, -hh], [hl, hw, -hh], [-hl, hw, -hh],
            [-hl, -hw, hh], [hl, -hw, hh], [hl, hw, hh], [-hl, hw, hh],
        ], dtype=np.float64)
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        rot_z = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        corners_lvl = local @ rot_z.T + c_lvl[None, :]
        if level_rotation is not None:
            R = np.asarray(level_rotation, dtype=np.float64).reshape(3, 3)
            if np.isfinite(R).all():
                corners_sensor = corners_lvl @ R
                return corners_sensor.tolist()
        # Fallback: rotate around sensor center_m when level_rotation was not attached
        c_sen = obj.get("center_m")
        if c_sen is not None:
            c_sen_arr = np.asarray(c_sen, dtype=np.float64).reshape(3)
            return (local @ rot_z.T + c_sen_arr[None, :]).tolist()
        return corners_lvl.tolist()

    bmin = obj.get("bbox_min_m")
    bmax = obj.get("bbox_max_m")
    if bmin is not None and bmax is not None and len(bmin) == 3 and len(bmax) == 3:
        x0, y0, z0 = [float(v) for v in bmin]
        x1, y1, z1 = [float(v) for v in bmax]
        return [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ]
    return None


def build_moving_object_marker_specs(
    row: dict,
    *,
    frame_id: str = "lidar_frame",
    start_id: int = 1000,
    level_rotation: Any = None,
) -> list[dict]:
    """Convert ``row['moving_objects']`` into 3D RViz2 marker specs (boxes, velocity arrows, trails, labels)."""
    objs = row.get("moving_objects")
    if not isinstance(objs, list) or not objs:
        return []
    rot = level_rotation if level_rotation is not None else row.get("ground_level_rotation")
    specs: list[dict] = []
    mid = int(start_id)
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        lbl = str(obj.get("semantic_label") or "UNKNOWN_MOVING")
        mstate = str(obj.get("motion_state") or "MOVING")
        if lbl == "pedestrian_runner" and mstate == "STOPPED_HUMAN":
            rgba = _STOPPED_HUMAN_RGBA
        else:
            rgba = _HUMAN_CLASS_RGBA.get(lbl, (0.65, 0.72, 0.80, 0.90))

        corners = _oriented_3d_box_corners_sensor(obj, level_rotation=rot)
        if corners and len(corners) == 8:
            edge_pts = []
            for a, b in BOX_EDGE_PAIRS:
                edge_pts.append(list(corners[a]))
                edge_pts.append(list(corners[b]))
            specs.append({
                "action": "ADD",
                "type": "LINE_LIST",
                "frame_id": frame_id,
                "ns": "na70_human_box",
                "id": mid,
                "points": edge_pts,
                "scale": (0.04, 0.0, 0.0),
                "rgba": rgba,
            })
            mid += 1

        center = obj.get("center_m")
        spd = float(obj.get("speed_mps", 0.0) or 0.0)
        fc05 = obj.get("forecast_05s_m")
        if center and len(center) == 3 and fc05 and len(fc05) == 3 and spd >= 0.35:
            specs.append({
                "action": "ADD",
                "type": "ARROW",
                "frame_id": frame_id,
                "ns": "na70_human_vel",
                "id": mid,
                "points": [[float(v) for v in center], [float(v) for v in fc05]],
                "scale": (0.06, 0.14, 0.22),
                "rgba": rgba,
            })
            mid += 1

        hist = obj.get("history_centers_m")
        if isinstance(hist, list) and len(hist) >= 2:
            trail_pts = [[float(p[0]), float(p[1]), float(p[2])] for p in hist if len(p) == 3]
            if len(trail_pts) >= 2:
                specs.append({
                    "action": "ADD",
                    "type": "LINE_STRIP",
                    "frame_id": frame_id,
                    "ns": "na70_human_trail",
                    "id": mid,
                    "points": trail_pts,
                    "scale": (0.03, 0.0, 0.0),
                    "rgba": (rgba[0], rgba[1], rgba[2], 0.65),
                })
                mid += 1

        if center and len(center) == 3:
            oid = str(obj.get("object_id") or "obj")
            h_rob = float(obj.get("body_height_robust_m", 0.0) or 0.0)
            tier = str(obj.get("size_tier") or "")
            z_top = max((p[2] for p in corners), default=float(center[2]) + 0.9)
            short_lbl = "RUN" if lbl == "pedestrian_runner" else ("HLD" if lbl == "wire_holder" else f"UNK[{tier}]")
            if mstate == "STOPPED_HUMAN":
                short_lbl = "STOP_H"
            specs.append({
                "action": "ADD",
                "type": "TEXT_VIEW_FACING",
                "frame_id": frame_id,
                "ns": "na70_human_label",
                "id": mid,
                "position": [float(center[0]), float(center[1]), float(z_top) + 0.35],
                "scale": (0.0, 0.0, 0.42),
                "rgba": (1.0, 1.0, 1.0, 0.95),
                "text": f"{oid} | {short_lbl} | {spd:.1f}m/s | H={h_rob:.2f}m | NOT_EVALUATED",
            })
            mid += 1
    return specs


def build_marker_specs(
    row: dict,
    *,
    frame_id: str = "lidar_frame",
    include_moving_objects: bool = True,
    level_rotation: Any = None,
) -> list[dict]:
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
        mid += 1

    if include_moving_objects:
        specs.extend(
            build_moving_object_marker_specs(
                row,
                frame_id=frame_id,
                start_id=max(1000, mid + 10),
                level_rotation=level_rotation,
            )
        )
    return specs
