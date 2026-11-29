"""ROS2 Humble node wrapping the unified causal NA70 wire tracker (na70_core.wire).

Subscribes to ``double_wedge_driver/msg/CustomMsg`` (default ``/livox_data``)
or ``sensor_msgs/msg/PointCloud2``, runs ``PlaygroundWireEngine`` strictly
causally, and publishes ``/na70_wire/status_json`` + ``/na70_wire/markers``.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from . import ensure_na70_core_on_path
from .bridge import (
    build_marker_specs,
    extract_points_from_custom_msg,
    extract_points_from_pointcloud2,
)

ensure_na70_core_on_path()
from na70_core.wire import PlaygroundWireEngine, load_playground_wire_config  # noqa: E402


_MARKER_TYPE_MAP = {
    "LINE_STRIP": Marker.LINE_STRIP,
    "LINE_LIST": Marker.LINE_LIST,
    "SPHERE": Marker.SPHERE,
    "ARROW": Marker.ARROW,
    "TEXT_VIEW_FACING": Marker.TEXT_VIEW_FACING,
}


def _specs_to_marker_array(specs: list[dict], stamp_msg) -> MarkerArray:
    arr = MarkerArray()
    for spec in specs:
        m = Marker()
        m.header.frame_id = str(spec["frame_id"])
        m.header.stamp = stamp_msg
        m.ns = str(spec["ns"])
        m.id = int(spec["id"])
        if spec["action"] == "DELETEALL":
            m.action = Marker.DELETEALL
            arr.markers.append(m)
            continue
        m.action = Marker.ADD
        m.type = _MARKER_TYPE_MAP[spec["type"]]
        sx, sy, sz = spec["scale"]
        m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), float(sz)
        r, g, b, a = spec["rgba"]
        m.color.r, m.color.g, m.color.b, m.color.a = float(r), float(g), float(b), float(a)
        if "position" in spec:
            px, py, pz = spec["position"]
            m.pose.position.x = float(px)
            m.pose.position.y = float(py)
            m.pose.position.z = float(pz)
            m.pose.orientation.w = 1.0
        if "points" in spec:
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in spec["points"]]
        if "text" in spec:
            m.text = str(spec["text"])
        arr.markers.append(m)
    return arr


class NA70WireTrackerNode(Node):
    """Causal prior-free thin-wire tracker ROS2 Humble node."""

    def __init__(self) -> None:
        super().__init__("na70_wire_tracker")
        self.declare_parameter("input_mode", "custom_msg")
        self.declare_parameter("input_topic", "/livox_data")
        self.declare_parameter("frame_id", "lidar_frame")
        self.declare_parameter("status_topic", "/na70_wire/status_json")
        self.declare_parameter("moving_objects_topic", "/na70_wire/moving_objects_json")
        self.declare_parameter("marker_topic", "/na70_wire/markers")
        self.declare_parameter("config_path", "")
        self.declare_parameter("bootstrap_frames", 0)
        self.declare_parameter("update_step_frames", 0)
        self.declare_parameter("fixed_window_frames", 0)
        self.declare_parameter("deskew_enabled", True)
        self.declare_parameter("scene_objects_enabled", True)
        self.declare_parameter("seed_bg_pcap", "")
        self.declare_parameter("seed_bg_frames", 300)

        input_mode = str(self.get_parameter("input_mode").value).strip().lower()
        input_topic = str(self.get_parameter("input_topic").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        status_topic = str(self.get_parameter("status_topic").value)
        moving_objects_topic = str(self.get_parameter("moving_objects_topic").value)
        marker_topic = str(self.get_parameter("marker_topic").value)
        config_path_str = str(self.get_parameter("config_path").value).strip()
        boot_n = int(self.get_parameter("bootstrap_frames").value)
        step_n = int(self.get_parameter("update_step_frames").value)
        fixed_win = int(self.get_parameter("fixed_window_frames").value)
        deskew_on = bool(self.get_parameter("deskew_enabled").value)
        scene_objects_on = bool(self.get_parameter("scene_objects_enabled").value)
        seed_bg_pcap = str(self.get_parameter("seed_bg_pcap").value).strip()
        seed_bg_frames = int(self.get_parameter("seed_bg_frames").value)

        overrides: dict = {
            "deskew": {"enabled": deskew_on},
            "semantics": {"scene_objects_enabled": scene_objects_on},
        }
        if boot_n > 0:
            overrides["background"] = {"bootstrap_frames": boot_n}
        if step_n > 0:
            overrides["window"] = {"update_step_frames": step_n}

        cfg = load_playground_wire_config(
            path=Path(config_path_str) if config_path_str else None,
            overrides=overrides,
        )
        self.cfg = cfg
        self.engine = PlaygroundWireEngine(
            cfg,
            fixed_window_frames=fixed_win if fixed_win > 0 else None,
        )
        self._frame_seq = 0
        self._updates_published = 0

        if seed_bg_pcap:
            self._seed_background_from_pcap(Path(seed_bg_pcap), max_frames=seed_bg_frames)

        self.status_pub = self.create_publisher(String, status_topic, 10)
        self.moving_objects_pub = self.create_publisher(String, moving_objects_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, marker_topic, 10)
        self.reset_srv = self.create_service(Trigger, "/na70_wire/reset_background", self._on_reset_bg)

        if input_mode == "custom_msg":
            from double_wedge_driver.msg import CustomMsg
            self.sub = self.create_subscription(
                CustomMsg, input_topic, self._on_custom_msg, qos_profile_sensor_data
            )
        elif input_mode == "pointcloud2":
            qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
            self.sub = self.create_subscription(
                PointCloud2, input_topic, self._on_pointcloud2, qos
            )
        else:
            raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'custom_msg' or 'pointcloud2'")

        self.get_logger().info(
            f"na70_wire_tracker ready | mode={input_mode} topic={input_topic} "
            f"cfg={cfg.schema_version} sha={self.engine.config_sha256[:12]} "
            f"bg_ready={self.engine.background.ready}"
        )

    def _seed_background_from_pcap(self, pcap_path: Path, max_frames: int = 300) -> None:
        repo_root = Path(__file__).resolve()
        for parent in repo_root.parents:
            if (parent / "web" / "backend" / "decoder.py").is_file():
                web_dir = str(parent / "web")
                if web_dir not in sys.path:
                    sys.path.insert(0, web_dir)
                break
        from backend import decoder
        scan = decoder.scan_pcap(pcap_path)
        bg = []
        with pcap_path.open("rb") as fh:
            for meta in scan.frames[:max_frames]:
                if meta["complete"]:
                    bg.append(decoder.decode_frame(pcap_path, meta, 1, source=fh))
        info = self.engine.seed_external_background(bg)
        self.get_logger().info(
            f"Pre-seeded background from {pcap_path.name}: {info['background_voxels']} voxels, "
            f"ground={info['ground']['status']}"
        )

    def _on_reset_bg(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        del request
        self.engine.reset()
        self._frame_seq = 0
        response.success = True
        response.message = "Background and wire tracker reset; re-bootstrapping."
        self.get_logger().info(response.message)
        return response

    def _process_frame(
        self,
        xyz: np.ndarray,
        intensity: np.ndarray | None,
        pt_offsets: np.ndarray,
        stamp_s: float,
        header_msg,
    ) -> None:
        frame_idx = self._frame_seq
        self._frame_seq += 1
        t_s = stamp_s if stamp_s > 0.0 else (frame_idx / max(self.cfg.window.nominal_fps, 1e-6))
        row = self.engine.ingest_frame(
            frame_idx,
            t_s,
            xyz,
            intensity=intensity,
            point_time_offsets_s=pt_offsets,
        )
        if row is None:
            return
        self._updates_published += 1
        gm = self.engine.ground_model
        lvl_rot = (
            [list(row_r) for row_r in gm.level_rotation]
            if getattr(gm, "level_rotation", None) is not None
            else None
        )
        row_out = {
            **row,
            "ros_frame_id": header_msg.frame_id or self.frame_id,
            "config_schema_version": self.cfg.schema_version,
            "config_sha256": self.engine.config_sha256,
            "ground_level_rotation": lvl_rot,
        }
        msg = String()
        msg.data = json.dumps(row_out, ensure_ascii=False)
        self.status_pub.publish(msg)

        mov_msg = String()
        mov_msg.data = json.dumps(
            {
                "frame": row.get("frame"),
                "ros_frame_id": row_out["ros_frame_id"],
                "identity_status": "NOT_EVALUATED",
                "is_causal": True,
                "moving_objects": row.get("moving_objects") or [],
                "moving_object_summary": row.get("moving_object_summary"),
            },
            ensure_ascii=False,
        )
        self.moving_objects_pub.publish(mov_msg)

        specs = build_marker_specs(row_out, frame_id=row_out["ros_frame_id"], level_rotation=lvl_rot)
        self.marker_pub.publish(_specs_to_marker_array(specs, header_msg.stamp))

    def _on_custom_msg(self, msg) -> None:
        xyz, intensity, pt_offsets, stamp_s = extract_points_from_custom_msg(
            msg,
            nominal_frame_dt_s=1.0 / max(self.cfg.window.nominal_fps, 1e-6),
            return_intensity=True,
        )
        self._process_frame(xyz, intensity, pt_offsets, stamp_s, msg.header)

    def _on_pointcloud2(self, msg: PointCloud2) -> None:
        xyz, intensity, pt_offsets, stamp_s = extract_points_from_pointcloud2(
            msg,
            nominal_frame_dt_s=1.0 / max(self.cfg.window.nominal_fps, 1e-6),
            return_intensity=True,
        )
        self._process_frame(xyz, intensity, pt_offsets, stamp_s, msg.header)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NA70WireTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
