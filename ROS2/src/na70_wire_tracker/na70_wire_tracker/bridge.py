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
    AVOIDANCE_READINESS_LABEL,
    EgoPoseSample,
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
    """Fast vectorized extraction from ``sensor_msgs/msg/PointCloud2``.

    Supports ``FLOAT32`` (datatype 7) and ``FLOAT64`` (datatype 8) XYZ layouts as well
    as organized clouds with non-trivial ``row_step`` padding, and explicitly rejects
    unsupported XYZ datatypes or invalid ``row_step`` layouts.
    """
    base_t = header_stamp_to_seconds(getattr(msg, "header", None))
    width = int(getattr(msg, "width", 0))
    height = int(getattr(msg, "height", 0))
    n = width * height
    data = bytes(getattr(msg, "data", b""))
    point_step = int(getattr(msg, "point_step", 0))
    row_step_raw = int(getattr(msg, "row_step", 0))
    if width <= 0 or height <= 0 or point_step < 12:
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, None, empty_off, base_t
        return empty_xyz, empty_off, base_t

    min_row_step = width * point_step
    row_step = min_row_step if row_step_raw == 0 else row_step_raw
    if row_step < min_row_step:
        raise ValueError(
            f"Invalid PointCloud2 row_step={row_step} < width*point_step={min_row_step}"
        )
    min_bytes = (height - 1) * row_step + min_row_step
    if len(data) < min_bytes:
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
    xyz_dt_map = {7: (f"{endian}f4", 4), 8: (f"{endian}f8", 8)}
    names = ["x", "y", "z"]
    formats: list[str] = []
    offsets: list[int] = []
    for axis in ("x", "y", "z"):
        f_ax = fields[axis]
        dt_code = int(getattr(f_ax, "datatype", -1))
        off_ax = int(getattr(f_ax, "offset", -1))
        if dt_code not in xyz_dt_map:
            raise ValueError(
                f"Unsupported PointCloud2 XYZ field {axis!r} datatype={dt_code}; expected FLOAT32 (7) or FLOAT64 (8)"
            )
        fmt_ax, sz_ax = xyz_dt_map[dt_code]
        if off_ax < 0 or off_ax + sz_ax > point_step:
            raise ValueError(
                f"PointCloud2 XYZ field {axis!r} offset={off_ax} size={sz_ax} exceeds point_step={point_step}"
            )
        formats.append(fmt_ax)
        offsets.append(off_ax)
    time_field = None
    for cand in ("offset_time", "t", "time"):
        if cand in fields:
            f_t = fields[cand]
            # PointField datatype: 6=UINT32, 7=FLOAT32, 8=FLOAT64
            if f_t.datatype in (6, 7, 8):
                dt_map = {6: (f"{endian}u4", 4), 7: (f"{endian}f4", 4), 8: (f"{endian}f8", 8)}
                fmt_t, sz_t = dt_map[f_t.datatype]
                off_t = int(f_t.offset)
                if 0 <= off_t and off_t + sz_t <= point_step:
                    names.append(cand)
                    formats.append(fmt_t)
                    offsets.append(off_t)
                    time_field = (cand, f_t.datatype)
                    break

    intensity_field = None
    if return_intensity:
        # PointField datatype: 2=UINT8, 4=UINT16, 6=UINT32, 7=FLOAT32, 8=FLOAT64
        i_dt_map = {
            2: ("u1", 1),
            4: (f"{endian}u2", 2),
            6: (f"{endian}u4", 4),
            7: (f"{endian}f4", 4),
            8: (f"{endian}f8", 8),
        }
        for cand in ("intensity", "reflectivity"):
            if cand in fields and cand not in names:
                f_i = fields[cand]
                if f_i.datatype in i_dt_map:
                    fmt_i, sz_i = i_dt_map[f_i.datatype]
                    off_i = int(f_i.offset)
                    if 0 <= off_i and off_i + sz_i <= point_step:
                        names.append(cand)
                        formats.append(fmt_i)
                        offsets.append(off_i)
                        intensity_field = cand
                        break

    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    if height == 1 or row_step == min_row_step:
        arr = np.frombuffer(data, dtype=dtype, count=n)
    else:
        arr_2d = np.ndarray(shape=(height, width), dtype=dtype, buffer=data, strides=(row_step, point_step))
        arr = arr_2d.reshape(-1)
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


def extract_points_from_scan_bundle(
    msg: Any,
    *,
    nominal_frame_dt_s: float = 0.1,
    max_intra_frame_span_s: float = 0.20,
    return_intensity: bool = False,
) -> tuple[np.ndarray, np.ndarray, float] | tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Zero-per-point-loop vectorized extraction from ``double_wedge_driver/msg/LidarScanBundle``.

    Reads each packet ``sensor_msgs/PointCloud2`` in ``msg.clouds`` directly via
    ``np.frombuffer`` (avoiding 20,000-element Python object loops) and produces
    strictly causal packet time offsets ``<= 0`` relative to the bundle end stamp.
    """
    clouds = getattr(msg, "clouds", None) or []
    header_t = header_stamp_to_seconds(getattr(msg, "header", None))
    if not clouds:
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, None, empty_off, header_t
        return empty_xyz, empty_off, header_t

    xyz_chunks: list[np.ndarray] = []
    inten_chunks: list[np.ndarray] = []
    pkt_stamps: list[float] = []
    pkt_counts: list[int] = []
    has_any_intensity = False
    all_have_intensity = True

    for cld in clouds:
        if return_intensity:
            c_xyz, c_int, _, c_t = extract_points_from_pointcloud2(
                cld,
                nominal_frame_dt_s=nominal_frame_dt_s,
                max_intra_frame_span_s=max_intra_frame_span_s,
                return_intensity=True,
            )
            if len(c_xyz) == 0:
                continue
            xyz_chunks.append(c_xyz)
            if c_int is not None:
                inten_chunks.append(c_int)
                has_any_intensity = True
            else:
                all_have_intensity = False
            pkt_stamps.append(float(c_t))
            pkt_counts.append(len(c_xyz))
        else:
            c_xyz, _, c_t = extract_points_from_pointcloud2(
                cld,
                nominal_frame_dt_s=nominal_frame_dt_s,
                max_intra_frame_span_s=max_intra_frame_span_s,
                return_intensity=False,
            )
            if len(c_xyz) == 0:
                continue
            xyz_chunks.append(c_xyz)
            pkt_stamps.append(float(c_t))
            pkt_counts.append(len(c_xyz))

    if not xyz_chunks:
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_off = np.empty((0,), dtype=np.float64)
        if return_intensity:
            return empty_xyz, None, empty_off, header_t
        return empty_xyz, empty_off, header_t

    xyz_all = np.vstack(xyz_chunks)
    n_total = len(xyz_all)
    max_span = max(0.0, float(max_intra_frame_span_s))
    stamps_arr = np.asarray(pkt_stamps, dtype=np.float64)
    counts_arr = np.asarray(pkt_counts, dtype=np.int64)
    t_span = float(stamps_arr.max() - stamps_arr.min()) if len(stamps_arr) > 1 else 0.0
    if np.isfinite(stamps_arr).all() and float(stamps_arr.max()) > 0.0 and 1e-4 < t_span <= max_span:
        frame_end_t = float(stamps_arr.max())
        pkt_rel = np.clip(stamps_arr - frame_end_t, -max_span, 0.0)
        rel_offsets = np.repeat(pkt_rel, counts_arr)
    else:
        frame_end_t = float(stamps_arr.max()) if (np.isfinite(stamps_arr).all() and float(stamps_arr.max()) > 0.0) else header_t
        rel_offsets = compute_packet_time_offsets(
            n_total,
            nominal_frame_dt_s=nominal_frame_dt_s,
            max_intra_frame_span_s=max_span,
        )

    if return_intensity:
        inten_out = (
            np.concatenate(inten_chunks)
            if (has_any_intensity and all_have_intensity and len(inten_chunks) == len(xyz_chunks))
            else None
        )
        return xyz_all, inten_out, rel_offsets, frame_end_t
    return xyz_all, rel_offsets, frame_end_t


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


def _quaternion_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray | None:
    """Convert unit quaternion (x, y, z, w) into a 3x3 SO(3) rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(n) or n <= 1e-9:
        return None
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def parse_ego_pose_msg(
    msg: Any,
    *,
    time_grade: str = "C",
    extrinsic_calibrated: bool = False,
    sync_error_s: float = 0.0,
    pose_rms_m: float = 0.0,
    return_angular_rate: bool = False,
) -> (
    tuple[float, EgoPoseSample, tuple[float, float, float] | None]
    | tuple[float, EgoPoseSample, tuple[float, float, float] | None, tuple[float, float, float] | None]
    | None
):
    """Parse ROS2 Odometry / PoseWithCovarianceStamped / PoseStamped into a P6 EgoPoseSample.

    Defaults to honest fail-safe ``time_grade='C'`` and ``extrinsic_calibrated=False`` so
    uncalibrated or unsynchronized pose streams are strictly rejected by P6 gating.
    """
    stamp_s = header_stamp_to_seconds(getattr(msg, "header", None))
    pose_container = getattr(msg, "pose", None)
    if pose_container is None:
        return None
    pose_obj = getattr(pose_container, "pose", pose_container)
    pos = getattr(pose_obj, "position", None)
    ori = getattr(pose_obj, "orientation", None)
    if pos is None or ori is None:
        return None
    R = _quaternion_xyzw_to_rotmat(
        float(getattr(ori, "x", 0.0)),
        float(getattr(ori, "y", 0.0)),
        float(getattr(ori, "z", 0.0)),
        float(getattr(ori, "w", 1.0)),
    )
    if R is None:
        return None
    t_vec = np.array([
        float(getattr(pos, "x", 0.0)),
        float(getattr(pos, "y", 0.0)),
        float(getattr(pos, "z", 0.0)),
    ], dtype=np.float64)
    if not np.isfinite(t_vec).all():
        return None

    # Optional position RMS from 6x6 pose covariance diagonal when pose_rms_m <= 0
    rms_eff = float(pose_rms_m)
    cov = getattr(pose_container, "covariance", None)
    if rms_eff <= 0.0 and cov is not None and len(cov) >= 15:
        v_xyz = [float(cov[0]), float(cov[7]), float(cov[14])]
        if all(math.isfinite(v) and v > 0.0 for v in v_xyz):
            rms_eff = math.sqrt(sum(v_xyz))

    vel_sensor: tuple[float, float, float] | None = None
    ang_rate_sensor: tuple[float, float, float] | None = None
    twist_container = getattr(msg, "twist", None)
    if twist_container is not None:
        twist_obj = getattr(twist_container, "twist", twist_container)
        lin = getattr(twist_obj, "linear", None)
        if lin is not None:
            vx, vy, vz = float(getattr(lin, "x", 0.0)), float(getattr(lin, "y", 0.0)), float(getattr(lin, "z", 0.0))
            if all(math.isfinite(v) for v in (vx, vy, vz)):
                vel_sensor = (vx, vy, vz)
        ang = getattr(twist_obj, "angular", None)
        if ang is not None:
            wx, wy, wz = float(getattr(ang, "x", 0.0)), float(getattr(ang, "y", 0.0)), float(getattr(ang, "z", 0.0))
            if all(math.isfinite(v) for v in (wx, wy, wz)):
                ang_rate_sensor = (wx, wy, wz)

    sample = EgoPoseSample.from_matrix(
        R,
        t_vec,
        time_grade=str(time_grade).strip().upper(),
        extrinsic_calibrated=bool(extrinsic_calibrated),
        sync_error_bound_s=float(sync_error_s),
        pose_rms_m=rms_eff,
        source="ROS2_EGO_POSE",
        timestamp_s=stamp_s,
    )
    if return_angular_rate:
        return stamp_s, sample, vel_sensor, ang_rate_sensor
    return stamp_s, sample, vel_sensor


def build_avoidance_marker_specs(
    row: dict,
    *,
    frame_id: str = "lidar_frame",
    start_id: int = 500,
) -> list[dict]:
    """Emit RViz2 markers for airborne multi-wire catenary curves, red clearance ray, and TTC HUD."""
    adv = row.get("avoidance_advisory")
    if not isinstance(adv, dict):
        return []
    specs: list[dict] = []
    mid = int(start_id)
    cat_palette = [
        (0.13, 0.83, 0.93, 1.0),
        (0.91, 0.47, 0.98, 1.0),
        (0.98, 0.80, 0.08, 1.0),
    ]
    for wi, w in enumerate(adv.get("wires") or ()):
        cpts = w.get("curve_points_m")
        if isinstance(cpts, list) and len(cpts) >= 2:
            rgba = (0.96, 0.62, 0.04, 0.90) if w.get("is_tentative") else cat_palette[wi % len(cat_palette)]
            specs.append({
                "action": "ADD",
                "type": "LINE_STRIP",
                "frame_id": frame_id,
                "ns": "na70_wire_catenary",
                "id": mid,
                "points": [[float(p[0]), float(p[1]), float(p[2])] for p in cpts if len(p) == 3],
                "scale": (0.14, 0.0, 0.0),
                "rgba": rgba,
            })
            mid += 1

    haz = adv.get("primary_hazard")
    alert_lvl = str(adv.get("alert_level") or "CLEAR")
    health_st = str(adv.get("system_health_state") or (row.get("system_health") or {}).get("health_state") or "HEALTHY")
    if isinstance(haz, dict) and isinstance(haz.get("closest_point_sensor_m"), list) and len(haz["closest_point_sensor_m"]) == 3:
        cp = [float(v) for v in haz["closest_point_sensor_m"]]
        ray_rgba = (0.94, 0.27, 0.27, 0.95) if alert_lvl in ("WARNING", "CAUTION") else (0.98, 0.57, 0.24, 0.90)
        specs.append({
            "action": "ADD",
            "type": "LINE_STRIP",
            "frame_id": frame_id,
            "ns": "na70_avoidance_ray",
            "id": mid,
            "points": [[0.0, 0.0, 0.0], cp],
            "scale": (0.18, 0.0, 0.0),
            "rgba": ray_rgba,
        })
        mid += 1
        specs.append({
            "action": "ADD",
            "type": "SPHERE",
            "frame_id": frame_id,
            "ns": "na70_avoidance_closest",
            "id": mid,
            "position": cp,
            "scale": (1.6, 1.6, 1.6),
            "rgba": (0.94, 0.27, 0.27, 1.0),
        })
        mid += 1
        ttc = haz.get("conservative_ttc_s")
        ttc_str = f"{float(ttc):.1f}s" if ttc is not None else "inf"
        clr = float(haz.get("conservative_clearance_m", 0.0))
        rng = float(haz.get("closest_range_m", 0.0))
        cpa_clr = haz.get("conservative_cpa_clearance_m")
        tcpa = haz.get("tcpa_s")
        geom = haz.get("conflict_geometry")
        cpa_part = (
            f" CPA={float(cpa_clr):.1f}m"
            + (f" TCPA={float(tcpa):.1f}s" if tcpa is not None else "")
            + (f" GEOM={geom}" if geom else "")
            if cpa_clr is not None
            else ""
        )
        specs.append({
            "action": "ADD",
            "type": "TEXT_VIEW_FACING",
            "frame_id": frame_id,
            "ns": "na70_avoidance_ttc",
            "id": mid,
            "position": [0.5 * cp[0], 0.5 * cp[1], 0.5 * cp[2] + 3.0],
            "scale": (0.0, 0.0, 2.2),
            "rgba": (1.0, 0.92, 0.88, 1.0),
            "text": f"{alert_lvl} | RNG={rng:.1f}m CLR={clr:.1f}m TTC={ttc_str}{cpa_part} | BIT={health_st} | {AVOIDANCE_READINESS_LABEL}",
        })
        mid += 1
    elif alert_lvl == "UNOBSERVABLE":
        faults = ",".join(adv.get("fault_codes") or adv.get("system_fault_codes") or []) or "FAULT"
        specs.append({
            "action": "ADD",
            "type": "TEXT_VIEW_FACING",
            "frame_id": frame_id,
            "ns": "na70_avoidance_ttc",
            "id": mid,
            "position": [15.0, 0.0, 5.0],
            "scale": (0.0, 0.0, 2.2),
            "rgba": (0.85, 0.55, 1.0, 1.0),
            "text": f"UNOBSERVABLE ({faults}) | {AVOIDANCE_READINESS_LABEL}",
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

    if row.get("avoidance_advisory"):
        specs.extend(
            build_avoidance_marker_specs(
                row,
                frame_id=frame_id,
                start_id=max(500, mid + 10),
            )
        )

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
