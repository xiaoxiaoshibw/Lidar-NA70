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


if __name__ == "__main__":
    unittest.main()
