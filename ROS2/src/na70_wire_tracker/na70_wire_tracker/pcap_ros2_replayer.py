"""Offline PCAP -> ROS2 Humble topic replayer for deterministic WSL2 integration checks.

Reuses ``web/backend/decoder.py`` as the sole formal PCAP parser.
Publishes ``sensor_msgs/msg/PointCloud2`` (with per-point ``offset_time`` float32
seconds <= 0) or ``double_wedge_driver/msg/CustomMsg``.
"""
from __future__ import annotations

import argparse
import array
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

from . import ensure_na70_core_on_path

ensure_na70_core_on_path()
from na70_core.wire import compute_packet_time_offsets  # noqa: E402


def _ensure_decoder():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "web" / "backend" / "decoder.py").is_file():
            web_dir = str(parent / "web")
            if web_dir not in sys.path:
                sys.path.insert(0, web_dir)
            break
    from backend import decoder
    return decoder


def make_pointcloud2_with_offsets(xyz: np.ndarray, offsets_s: np.ndarray, frame_id: str, stamp_s: float) -> PointCloud2:
    n = len(xyz)
    arr = np.empty((n, 4), dtype="<f4")
    if n > 0:
        arr[:, :3] = xyz.astype(np.float32, copy=False)
        arr[:, 3] = offsets_s.astype(np.float32, copy=False)
    msg = PointCloud2()
    msg.header = Header()
    msg.header.frame_id = frame_id
    sec = int(stamp_s)
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = int(round((stamp_s - sec) * 1e9))
    msg.height = 1
    msg.width = n
    msg.is_bigendian = False
    msg.is_dense = True
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="offset_time", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.data = array.array("B", arr.tobytes())
    return msg


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay NA70 PCAP to ROS2 Humble PointCloud2 / CustomMsg")
    ap.add_argument("pcap", type=Path)
    ap.add_argument("--mode", choices=("pointcloud2", "custom_msg"), default="pointcloud2")
    ap.add_argument("--topic", default="/na70/points")
    ap.add_argument("--frame-id", default="lidar_frame")
    ap.add_argument("--rate-hz", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    decoder = _ensure_decoder()
    scan = decoder.scan_pcap(args.pcap)
    frames = [f for f in scan.frames if f["complete"]]
    if args.max_frames > 0:
        frames = frames[: args.max_frames]

    rclpy.init()
    node = Node("na70_pcap_replayer")
    if args.mode == "custom_msg":
        from double_wedge_driver.msg import CustomMsg, CustomPoint
        pub = node.create_publisher(CustomMsg, args.topic, qos_profile_sensor_data)
    else:
        qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
        pub = node.create_publisher(PointCloud2, args.topic, qos)

    # Wait briefly for DDS subscriber handshake so initial frames are not dropped.
    t_hand = time.monotonic() + 3.0
    while pub.get_subscription_count() < 1 and time.monotonic() < t_hand:
        rclpy.spin_once(node, timeout_sec=0.05)

    period_s = 1.0 / max(args.rate_hz, 1e-3)
    sent = 0
    try:
        with args.pcap.open("rb") as fh:
            for meta in frames:
                t0 = time.perf_counter()
                xyz = decoder.decode_frame(args.pcap, meta, 1, source=fh)[:, :3]
                pt_off = compute_packet_time_offsets(
                    len(xyz),
                    packet_capture_times=meta.get("packet_capture_times"),
                    nominal_frame_dt_s=0.1,
                )
                t_start = float(meta["time"])
                span = (
                    max(0.0, min(0.20, float(meta["end_time"] - meta["capture_time"])))
                    if ("end_time" in meta and "capture_time" in meta)
                    else 0.0
                )
                t_end = t_start + span
                if args.mode == "pointcloud2":
                    msg = make_pointcloud2_with_offsets(xyz, pt_off, args.frame_id, t_end)
                else:
                    msg = CustomMsg()
                    msg.header.frame_id = args.frame_id
                    sec = int(t_start)
                    msg.header.stamp.sec = sec
                    msg.header.stamp.nanosec = int(round((t_start - sec) * 1e9))
                    msg.timebase = int(t_start * 1e9)
                    valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0.0, axis=1)
                    v_xyz = xyz[valid]
                    v_off = pt_off[valid]
                    t_min = float(v_off.min()) if len(v_off) else 0.0
                    msg.point_num = len(v_xyz)
                    msg.points = [
                        CustomPoint(
                            offset_time=int(max(0.0, (o - t_min) * 1e9)),
                            x=float(p[0]),
                            y=float(p[1]),
                            z=float(p[2]),
                            reflectivity=100,
                            tag=0,
                            line=0,
                        )
                        for p, o in zip(v_xyz, v_off)
                    ]
                pub.publish(msg)
                sent += 1
                rclpy.spin_once(node, timeout_sec=0.0)
                dt = time.perf_counter() - t0
                if dt < period_s:
                    time.sleep(period_s - dt)
    finally:
        node.get_logger().info(f"Replayed {sent} frames to {args.topic} ({args.mode})")
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
