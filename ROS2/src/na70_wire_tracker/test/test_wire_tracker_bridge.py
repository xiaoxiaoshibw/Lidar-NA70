"""Pure-Python unit tests for na70_wire_tracker ROS2 bridge (Windows + Humble)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]
for p in (PKG_ROOT, REPO_ROOT / "packages/na70_core"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from na70_wire_tracker.bridge import (  # noqa: E402
    build_marker_specs,
    extract_points_from_custom_msg,
    extract_points_from_pointcloud2,
)


@dataclass
class _Stamp:
    sec: int
    nanosec: int


@dataclass
class _Header:
    stamp: _Stamp
    frame_id: str = "lidar_frame"


@dataclass
class _CustomPt:
    offset_time: int
    x: float
    y: float
    z: float
    reflectivity: int = 0


@dataclass
class _CustomMsg:
    header: _Header
    timebase: int
    points: list[_CustomPt]


@dataclass
class _Field:
    name: str
    offset: int
    datatype: int
    count: int = 1


@dataclass
class _PC2:
    header: _Header
    height: int
    width: int
    fields: list[_Field]
    is_bigendian: bool
    point_step: int
    row_step: int
    data: bytes


class TestWireTrackerBridge(unittest.TestCase):
    def test_custom_msg_extracts_causal_offsets_and_filters_zeros(self):
        pts = [
            _CustomPt(offset_time=0, x=30.0, y=1.0, z=2.0),
            _CustomPt(offset_time=50_000_000, x=0.0, y=0.0, z=0.0),  # zero ray dropped
            _CustomPt(offset_time=95_000_000, x=31.0, y=1.5, z=2.1),
        ]
        msg = _CustomMsg(header=_Header(_Stamp(10, 0)), timebase=10_000_000_000, points=pts)
        xyz, off, t_end = extract_points_from_custom_msg(msg)
        self.assertEqual(xyz.shape, (2, 3))
        self.assertAlmostEqual(t_end, 10.095, places=6)
        self.assertTrue(np.all(off <= 0.0))
        self.assertAlmostEqual(float(off[0]), -0.095, places=5)
        self.assertAlmostEqual(float(off[1]), 0.0, places=6)

    def test_pointcloud2_extracts_xyz_and_negative_offsets(self):
        rows = [
            (40.0, -2.0, 1.5, -0.08),
            (41.0, -1.5, 1.5, -0.04),
            (42.0, -1.0, 1.5, 0.0),
        ]
        buf = b"".join(struct.pack("<ffff", *r) for r in rows)
        msg = _PC2(
            header=_Header(_Stamp(5, 500_000_000)),
            height=1,
            width=3,
            fields=[
                _Field("x", 0, 7),
                _Field("y", 4, 7),
                _Field("z", 8, 7),
                _Field("offset_time", 12, 7),
            ],
            is_bigendian=False,
            point_step=16,
            row_step=48,
            data=buf,
        )
        xyz, off, t_end = extract_points_from_pointcloud2(msg)
        self.assertEqual(xyz.shape, (3, 3))
        self.assertAlmostEqual(t_end, 5.5, places=6)
        self.assertAlmostEqual(float(off[0]), -0.08, places=5)
        self.assertAlmostEqual(float(off[2]), 0.0, places=5)

    def test_marker_specs_multi_track_and_lost_deleteall(self):
        row_lost = {"status": "LOST", "tracks": []}
        specs_lost = build_marker_specs(row_lost, frame_id="lidar_frame")
        self.assertEqual(len(specs_lost), 1)
        self.assertEqual(specs_lost[0]["action"], "DELETEALL")

        row_multi = {
            "status": "MEASURED_CURRENT",
            "center_m": [40.0, 0.0, 1.4],
            "center_range_m": 40.0,
            "deskew_speed_perp_mps": 1.2,
            "deskew_applied": True,
            "tracks": [
                {
                    "status": "MEASURED_CURRENT",
                    "measured_segment_m": [[38.0, -3.0, 1.4], [42.0, 3.0, 1.4]],
                    "box_corners": [[0, 0, 0]] * 8,
                    "forecast_endpoints_m": [[37.5, -3.0, 1.4], [41.5, 3.0, 1.4]],
                    "holder_candidates": [{"centroid_m": [38.0, -3.2, 1.0]}],
                },
                {
                    "status": "MEASURED_CURRENT",
                    "measured_segment_m": [[55.0, -4.0, 1.5], [59.0, 2.0, 1.5]],
                    "box_corners": [[1, 1, 1]] * 8,
                },
            ],
        }
        specs = build_marker_specs(row_multi)
        self.assertEqual(specs[0]["action"], "DELETEALL")
        body_markers = [s for s in specs if s.get("ns") == "na70_wire_body"]
        self.assertEqual(len(body_markers), 2)
        hud = [s for s in specs if s.get("ns") == "na70_wire_hud"]
        self.assertEqual(len(hud), 1)
        self.assertIn("NOT_EVALUATED", hud[0]["text"])

    def test_moving_object_3d_marker_specs_boxes_arrows_trails_and_labels(self):
        row = {
            "status": "LOST",
            "tracks": [],
            "moving_objects": [
                {
                    "object_id": "obj-001",
                    "semantic_label": "pedestrian_runner",
                    "motion_state": "MOVING",
                    "track_state": "CONFIRMED",
                    "size_tier": "MEDIUM_UPRIGHT",
                    "center_m": [25.0, -3.0, 0.9],
                    "forecast_05s_m": [26.2, -3.0, 0.9],
                    "speed_mps": 2.4,
                    "body_height_robust_m": 1.65,
                    "yaw_rad": 0.0,
                    "bbox_3d_leveled": {
                        "center_m": [25.0, -3.0, 0.9],
                        "size_lwh_m": [0.75, 0.60, 1.65],
                        "yaw_rad": 0.0,
                        "z_rel_min_m": 0.15,
                        "z_rel_max_m": 1.80,
                    },
                    "history_centers_m": [[23.0, -3.0, 0.9], [24.0, -3.0, 0.9], [25.0, -3.0, 0.9]],
                },
                {
                    "object_id": "obj-002",
                    "semantic_label": "UNKNOWN_MOVING",
                    "motion_state": "MOVING",
                    "track_state": "CONFIRMED",
                    "size_tier": "LARGE",
                    "center_m": [35.0, 4.0, 1.0],
                    "forecast_05s_m": [35.0, 5.5, 1.0],
                    "speed_mps": 3.0,
                    "body_height_robust_m": 1.50,
                    "bbox_min_m": [33.0, 3.0, 0.2],
                    "bbox_max_m": [37.0, 5.0, 1.8],
                    "history_centers_m": [[35.0, 2.5, 1.0], [35.0, 4.0, 1.0]],
                },
            ],
        }
        specs = build_marker_specs(row, frame_id="lidar_frame")
        self.assertEqual(specs[0]["action"], "DELETEALL")
        boxes = [s for s in specs if s.get("ns") == "na70_human_box"]
        arrows = [s for s in specs if s.get("ns") == "na70_human_vel"]
        trails = [s for s in specs if s.get("ns") == "na70_human_trail"]
        labels = [s for s in specs if s.get("ns") == "na70_human_label"]
        self.assertEqual(len(boxes), 2)
        self.assertEqual(len(boxes[0]["points"]), 24)  # 12 box edges * 2 endpoints
        self.assertEqual(len(arrows), 2)
        self.assertEqual(arrows[0]["type"], "ARROW")
        self.assertEqual(len(trails), 2)
        self.assertEqual(len(labels), 2)
        self.assertIn("obj-001", labels[0]["text"])
        self.assertIn("NOT_EVALUATED", labels[0]["text"])
        self.assertIn("UNK[LARGE]", labels[1]["text"])

    def test_custom_msg_and_pointcloud2_extract_4d_intensity(self):
        pts = [
            _CustomPt(offset_time=0, x=30.0, y=1.0, z=2.0, reflectivity=42),
            _CustomPt(offset_time=50_000_000, x=0.0, y=0.0, z=0.0, reflectivity=99),
            _CustomPt(offset_time=95_000_000, x=31.0, y=1.5, z=2.1, reflectivity=185),
        ]
        cmsg = _CustomMsg(header=_Header(_Stamp(10, 0)), timebase=10_000_000_000, points=pts)
        xyz_c, inten_c, off_c, t_end_c = extract_points_from_custom_msg(cmsg, return_intensity=True)
        self.assertEqual(xyz_c.shape, (2, 3))
        self.assertIsNotNone(inten_c)
        self.assertEqual(inten_c.dtype, np.float32)
        np.testing.assert_allclose(inten_c, [42.0, 185.0])
        self.assertAlmostEqual(t_end_c, 10.095, places=6)
        self.assertTrue(np.all(off_c <= 0.0))

        # PointCloud2 with float32 intensity
        rows = [
            (40.0, -2.0, 1.5, 55.5, -0.08),
            (0.0, 0.0, 0.0, 12.0, -0.06),
            (42.0, -1.0, 1.5, 140.0, 0.0),
        ]
        buf = b"".join(struct.pack("<fffff", *r) for r in rows)
        pc2 = _PC2(
            header=_Header(_Stamp(5, 500_000_000)),
            height=1,
            width=3,
            fields=[
                _Field("x", 0, 7),
                _Field("y", 4, 7),
                _Field("z", 8, 7),
                _Field("intensity", 12, 7),
                _Field("offset_time", 16, 7),
            ],
            is_bigendian=False,
            point_step=20,
            row_step=60,
            data=buf,
        )
        xyz_p, inten_p, off_p, t_end_p = extract_points_from_pointcloud2(pc2, return_intensity=True)
        self.assertEqual(xyz_p.shape, (2, 3))
        self.assertIsNotNone(inten_p)
        np.testing.assert_allclose(inten_p, [55.5, 140.0])
        self.assertAlmostEqual(t_end_p, 5.5, places=6)
        self.assertAlmostEqual(float(off_p[0]), -0.08, places=5)

        # PointCloud2 without intensity returns None gracefully
        buf_no_i = b"".join(struct.pack("<fff", r[0], r[1], r[2]) for r in rows)
        pc2_no_i = _PC2(
            header=_Header(_Stamp(5, 0)),
            height=1,
            width=3,
            fields=[_Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7)],
            is_bigendian=False,
            point_step=12,
            row_step=36,
            data=buf_no_i,
        )
        xyz_ni, inten_ni, _, _ = extract_points_from_pointcloud2(pc2_no_i, return_intensity=True)
        self.assertEqual(xyz_ni.shape, (2, 3))
        self.assertIsNone(inten_ni)


if __name__ == "__main__":
    unittest.main()
