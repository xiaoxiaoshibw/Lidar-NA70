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
    build_avoidance_marker_specs,
    build_marker_specs,
    extract_points_from_custom_msg,
    extract_points_from_pointcloud2,
    extract_points_from_scan_bundle,
    parse_ego_pose_msg,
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

    def test_parse_ego_pose_msg_and_p6_defaults(self):
        @dataclass
        class _Vec3:
            x: float
            y: float
            z: float

        @dataclass
        class _Quat:
            x: float
            y: float
            z: float
            w: float

        @dataclass
        class _Pose:
            position: _Vec3
            orientation: _Quat

        @dataclass
        class _PoseCov:
            pose: _Pose
            covariance: list[float]

        @dataclass
        class _Twist:
            linear: _Vec3
            angular: _Vec3 | None = None

        @dataclass
        class _TwistCov:
            twist: _Twist

        @dataclass
        class _Odom:
            header: _Header
            pose: _PoseCov
            twist: _TwistCov

        cov = [0.0] * 36
        cov[0] = cov[7] = cov[14] = 0.0004  # sqrt(3*0.0004) = 0.0346 m
        # 90 deg yaw quaternion: qz = sin(pi/4), qw = cos(pi/4)
        odom = _Odom(
            header=_Header(_Stamp(12, 250_000_000)),
            pose=_PoseCov(_Pose(_Vec3(10.0, 2.0, 50.0), _Quat(0.0, 0.0, 0.70710678, 0.70710678)), cov),
            twist=_TwistCov(_Twist(_Vec3(25.0, 0.0, -0.5), _Vec3(0.0, 0.02, 0.21))),
        )
        # Honest default rejects unverified Grade C & uncalibrated extrinsics
        parsed_def = parse_ego_pose_msg(odom)
        self.assertIsNotNone(parsed_def)
        t_s, sample_def, vel = parsed_def
        self.assertAlmostEqual(t_s, 12.25, places=6)
        self.assertEqual(sample_def.time_grade, "C")
        self.assertFalse(sample_def.extrinsic_calibrated)
        self.assertEqual(vel, (25.0, 0.0, -0.5))

        # Optional angular-rate extraction (S0.3) preserves backward compatibility
        parsed_ang = parse_ego_pose_msg(
            odom, time_grade="A", extrinsic_calibrated=True, sync_error_s=0.001, pose_rms_m=0.02, return_angular_rate=True
        )
        self.assertIsNotNone(parsed_ang)
        _, _, vel_a, ang_a = parsed_ang
        self.assertEqual(vel_a, (25.0, 0.0, -0.5))
        self.assertEqual(ang_a, (0.0, 0.02, 0.21))

        # Grade-A verified parse produces orthogonal rotation matrix
        parsed_a = parse_ego_pose_msg(
            odom, time_grade="A", extrinsic_calibrated=True, sync_error_s=0.001, pose_rms_m=0.02
        )
        self.assertIsNotNone(parsed_a)
        _, sample_a, _ = parsed_a
        self.assertEqual(sample_a.time_grade, "A")
        self.assertTrue(sample_a.extrinsic_calibrated)
        np.testing.assert_allclose(
            np.asarray(sample_a.rotation_world_from_sensor, dtype=np.float64) @ np.array([1.0, 0.0, 0.0]),
            [0.0, 1.0, 0.0],
            atol=1e-6,
        )

    def test_airborne_avoidance_markers_catenary_ray_ttc_and_unobservable(self):
        row_adv = {
            "status": "MEASURED_CURRENT",
            "center_m": [210.0, 0.0, 18.0],
            "tracks": [],
            "avoidance_advisory": {
                "readiness_label": "PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED",
                "alert_level": "CAUTION",
                "system_health_state": "HEALTHY",
                "system_fault_codes": [],
                "primary_hazard": {
                    "track_id": "pw-0001",
                    "closest_point_sensor_m": [205.0, 0.0, 14.5],
                    "closest_range_m": 205.5,
                    "conservative_clearance_m": 188.0,
                    "conservative_ttc_s": 5.37,
                    "conservative_cpa_clearance_m": -4.2,
                    "tcpa_s": 5.8,
                    "conflict_geometry": "TURN_CUT_IN_CONFLICT",
                },
                "wires": [
                    {
                        "track_id": "pw-0001",
                        "is_tentative": False,
                        "curve_points_m": [[205.0, -20.0, 18.0], [205.0, 0.0, 14.5], [205.0, 20.0, 18.0]],
                    },
                    {
                        "track_id": "pw-0002",
                        "is_tentative": True,
                        "curve_points_m": [[208.5, -20.0, 18.0], [208.5, 20.0, 18.0]],
                    },
                ],
            },
        }
        specs = build_marker_specs(row_adv, frame_id="lidar_frame")
        cats = [s for s in specs if s.get("ns") == "na70_wire_catenary"]
        rays = [s for s in specs if s.get("ns") == "na70_avoidance_ray"]
        ttcs = [s for s in specs if s.get("ns") == "na70_avoidance_ttc"]
        self.assertEqual(len(cats), 2)
        self.assertEqual(len(cats[0]["points"]), 3)
        self.assertEqual(len(rays), 1)
        self.assertEqual(rays[0]["points"], [[0.0, 0.0, 0.0], [205.0, 0.0, 14.5]])
        self.assertEqual(len(ttcs), 1)
        self.assertIn("CAUTION", ttcs[0]["text"])
        self.assertIn("TTC=5.4s", ttcs[0]["text"])
        self.assertIn("CPA=-4.2m", ttcs[0]["text"])
        self.assertIn("TCPA=5.8s", ttcs[0]["text"])
        self.assertIn("GEOM=TURN_CUT_IN_CONFLICT", ttcs[0]["text"])
        self.assertIn("PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED", ttcs[0]["text"])

        # UNOBSERVABLE fault emits explicit fail-safe text marker
        row_unobs = {
            "status": "NO_TARGET",
            "tracks": [],
            "avoidance_advisory": {
                "alert_level": "UNOBSERVABLE",
                "system_health_state": "UNOBSERVABLE",
                "system_fault_codes": ["EGO_POSE_GRADE_DEGRADED", "STREAM_DROPOUT"],
                "primary_hazard": None,
                "wires": [],
            },
        }
        unobs_specs = build_avoidance_marker_specs(row_unobs)
        self.assertEqual(len(unobs_specs), 1)
        self.assertIn("UNOBSERVABLE", unobs_specs[0]["text"])
        self.assertIn("STREAM_DROPOUT", unobs_specs[0]["text"])

    def test_scan_bundle_extraction_and_20k_pointcloud2_vs_custom_msg_benchmark(self):
        """S2.1: 100-packet LidarScanBundle & packed PointCloud2 match CustomMsg and unpack much faster."""
        import time

        @dataclass
        class _Bundle:
            header: _Header
            clouds: list[_PC2]

        n_pkts = 100
        pts_per_pkt = 200
        n_total = n_pkts * pts_per_pkt
        rng = np.random.default_rng(2026)
        xs = rng.uniform(10.0, 220.0, size=n_total).astype(np.float32)
        ys = rng.uniform(-40.0, 40.0, size=n_total).astype(np.float32)
        zs = rng.uniform(-5.0, 18.0, size=n_total).astype(np.float32)
        refl = rng.integers(10, 220, size=n_total, dtype=np.uint8)
        off_ns = (np.repeat(np.arange(n_pkts, dtype=np.uint32), pts_per_pkt) * 1_000_000)

        # 1. Build packed flat PointCloud2 matching driver publish_flat_pointcloud2 (20 bytes/pt)
        pc2_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("offset_time", "<u4"),
        ])
        pc2_arr = np.empty(n_total, dtype=pc2_dtype)
        pc2_arr["x"] = xs
        pc2_arr["y"] = ys
        pc2_arr["z"] = zs
        pc2_arr["intensity"] = refl.astype(np.float32)
        pc2_arr["offset_time"] = off_ns
        pc2_msg = _PC2(
            header=_Header(_Stamp(20, 0)),
            height=1,
            width=n_total,
            fields=[
                _Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7),
                _Field("intensity", 12, 7), _Field("offset_time", 16, 6),
            ],
            is_bigendian=False,
            point_step=20,
            row_step=n_total * 20,
            data=pc2_arr.tobytes(),
        )

        # 2. Build 100-packet LidarScanBundle (x, y, z, intensity per packet cloud)
        pkt_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
        pkt_clouds: list[_PC2] = []
        for pk in range(n_pkts):
            sl = slice(pk * pts_per_pkt, (pk + 1) * pts_per_pkt)
            pa = np.empty(pts_per_pkt, dtype=pkt_dtype)
            pa["x"] = xs[sl]
            pa["y"] = ys[sl]
            pa["z"] = zs[sl]
            pa["intensity"] = refl[sl].astype(np.float32)
            pkt_clouds.append(
                _PC2(
                    header=_Header(_Stamp(20, pk * 1_000_000)),
                    height=1,
                    width=pts_per_pkt,
                    fields=[_Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7), _Field("intensity", 12, 7)],
                    is_bigendian=False,
                    point_step=16,
                    row_step=pts_per_pkt * 16,
                    data=pa.tobytes(),
                )
            )
        bundle_msg = _Bundle(header=_Header(_Stamp(20, 0)), clouds=pkt_clouds)

        # 3. Build CustomMsg for 1-to-1 equivalence and latency benchmark
        cpts = [
            _CustomPt(int(off_ns[i]), float(xs[i]), float(ys[i]), float(zs[i]), int(refl[i]))
            for i in range(n_total)
        ]
        custom_msg = _CustomMsg(header=_Header(_Stamp(20, 0)), timebase=20_000_000_000, points=cpts)

        t0 = time.perf_counter()
        xyz_c, int_c, off_c, te_c = extract_points_from_custom_msg(custom_msg, return_intensity=True)
        t_custom_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        xyz_p, int_p, off_p, te_p = extract_points_from_pointcloud2(pc2_msg, return_intensity=True)
        t_pc2_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        xyz_b, int_b, off_b, te_b = extract_points_from_scan_bundle(bundle_msg, return_intensity=True)
        t_bundle_ms = (time.perf_counter() - t2) * 1000.0

        np.testing.assert_allclose(xyz_p, xyz_c, atol=1e-5)
        np.testing.assert_allclose(int_p, int_c, atol=1e-5)
        np.testing.assert_allclose(off_p, off_c, atol=1e-7)
        self.assertAlmostEqual(te_p, te_c, places=6)

        np.testing.assert_allclose(xyz_b, xyz_c, atol=1e-5)
        np.testing.assert_allclose(int_b, int_c, atol=1e-5)
        np.testing.assert_allclose(off_b, off_c, atol=1e-7)
        self.assertAlmostEqual(te_b, te_c, places=6)
        self.assertTrue(np.all(off_b <= 0.0))
        # Vectorized PointCloud2 must be dramatically faster than 20k-point CustomMsg Python loop
        self.assertLess(t_pc2_ms, t_custom_ms * 0.40)
        self.assertLess(t_bundle_ms, t_custom_ms * 0.60)

    def test_pointcloud2_float64_row_padded_and_invalid_layout_rejection(self):
        """P1.5: support FLOAT64 XYZ and organized row_step padding; reject unsupported layouts."""
        # 1. FLOAT64 XYZ layout
        rows_f64 = [
            (120.123456789, -15.987654321, 8.25, 95.0, -0.05),
            (121.5, -14.25, 8.75, 110.0, 0.0),
        ]
        buf_f64 = b"".join(struct.pack("<dddff", *r) for r in rows_f64)
        pc2_f64 = _PC2(
            header=_Header(_Stamp(30, 0)),
            height=1,
            width=2,
            fields=[
                _Field("x", 0, 8), _Field("y", 8, 8), _Field("z", 16, 8),
                _Field("intensity", 24, 7), _Field("offset_time", 28, 7),
            ],
            is_bigendian=False,
            point_step=32,
            row_step=64,
            data=buf_f64,
        )
        xyz64, int64, off64, te64 = extract_points_from_pointcloud2(pc2_f64, return_intensity=True)
        self.assertEqual(xyz64.shape, (2, 3))
        self.assertAlmostEqual(float(xyz64[0, 0]), 120.123456789, places=9)
        self.assertAlmostEqual(float(xyz64[0, 1]), -15.987654321, places=9)
        np.testing.assert_allclose(int64, [95.0, 110.0])
        np.testing.assert_allclose(off64, [-0.05, 0.0], atol=1e-6)
        self.assertAlmostEqual(te64, 30.0, places=6)

        # 2. Organized PointCloud2 (height=3, width=4) with 16-byte row padding garbage per row
        height, width, pstep, pad = 3, 4, 20, 16
        rstep = width * pstep + pad
        expected_xyz = []
        expected_i = []
        chunks = []
        for r in range(height):
            for c in range(width):
                px = 20.0 + r * 10.0 + c
                py = -5.0 + c * 1.5
                pz = 2.0 + r * 0.5
                pi = 30.0 + r * 10.0 + c
                pt_ns = (r * width + c) * 1_000_000
                expected_xyz.append([px, py, pz])
                expected_i.append(pi)
                chunks.append(struct.pack("<ffffI", px, py, pz, pi, pt_ns))
            chunks.append(b"\xde\xad\xbe\xef" * 4)  # 16 bytes row-end padding
        pc2_org = _PC2(
            header=_Header(_Stamp(40, 0)),
            height=height,
            width=width,
            fields=[
                _Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7),
                _Field("intensity", 12, 7), _Field("offset_time", 16, 6),
            ],
            is_bigendian=False,
            point_step=pstep,
            row_step=rstep,
            data=b"".join(chunks),
        )
        xyz_o, int_o, off_o, te_o = extract_points_from_pointcloud2(pc2_org, return_intensity=True)
        np.testing.assert_allclose(xyz_o, expected_xyz, atol=1e-5)
        np.testing.assert_allclose(int_o, expected_i, atol=1e-5)
        self.assertAlmostEqual(te_o, 40.011, places=6)
        self.assertTrue(np.all(off_o <= 0.0))

        # 3. Explicit rejection on unsupported XYZ datatype (UINT16 = 4) and invalid row_step
        pc2_bad_dt = _PC2(
            header=_Header(_Stamp(40, 0)),
            height=1,
            width=2,
            fields=[_Field("x", 0, 4), _Field("y", 4, 7), _Field("z", 8, 7)],
            is_bigendian=False,
            point_step=12,
            row_step=24,
            data=b"\x00" * 24,
        )
        with self.assertRaises(ValueError):
            extract_points_from_pointcloud2(pc2_bad_dt)

        pc2_bad_rs = _PC2(
            header=_Header(_Stamp(40, 0)),
            height=2,
            width=4,
            fields=[_Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7)],
            is_bigendian=False,
            point_step=12,
            row_step=36,  # < 4 * 12 = 48
            data=b"\x00" * 96,
        )
        with self.assertRaises(ValueError):
            extract_points_from_pointcloud2(pc2_bad_rs)

    def test_same_source_channels_se3_deskew_parity(self):
        """P1.5: CustomMsg, PointCloud2, and LidarScanBundle produce identical SE(3) deskewed points."""
        from na70_core.wire import EgoPoseBuffer, EgoPoseSample, undistort_frame_points_se3

        @dataclass
        class _Bundle:
            header: _Header
            clouds: list[_PC2]

        n_pkts, pts_per_pkt = 20, 50
        n_total = n_pkts * pts_per_pkt
        rng = np.random.default_rng(1202)
        xs = rng.uniform(50.0, 210.0, size=n_total).astype(np.float32)
        ys = rng.uniform(-30.0, 30.0, size=n_total).astype(np.float32)
        zs = rng.uniform(-2.0, 12.0, size=n_total).astype(np.float32)
        refl = rng.integers(20, 200, size=n_total, dtype=np.uint8)
        off_ns = np.repeat(np.arange(n_pkts, dtype=np.uint32), pts_per_pkt) * 5_000_000  # 0..95 ms

        # Build Grade-A 200 Hz EgoPoseBuffer with 30 m/s forward motion + 10 deg/s yaw
        buf = EgoPoseBuffer(max_samples=200, max_interp_gap_s=0.025)
        for k in range(40):
            t = 50.0 + k * 0.005
            yaw = np.radians(10.0) * (t - 50.0)
            c, s = float(np.cos(yaw)), float(np.sin(yaw))
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            buf.push(
                t,
                EgoPoseSample.from_matrix(
                    R,
                    np.array([30.0 * (t - 50.0), 0.0, 40.0]),
                    time_grade="A",
                    extrinsic_calibrated=True,
                    sync_error_bound_s=0.0005,
                    pose_rms_m=0.01,
                    timestamp_s=t,
                ),
            )

        pc2_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("offset_time", "<u4")])
        pc2_arr = np.empty(n_total, dtype=pc2_dtype)
        pc2_arr["x"], pc2_arr["y"], pc2_arr["z"] = xs, ys, zs
        pc2_arr["intensity"] = refl.astype(np.float32)
        pc2_arr["offset_time"] = off_ns
        pc2_msg = _PC2(
            header=_Header(_Stamp(50, 50_000_000)),
            height=1,
            width=n_total,
            fields=[
                _Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7),
                _Field("intensity", 12, 7), _Field("offset_time", 16, 6),
            ],
            is_bigendian=False,
            point_step=20,
            row_step=n_total * 20,
            data=pc2_arr.tobytes(),
        )
        pkt_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
        pkt_clouds = []
        for pk in range(n_pkts):
            sl = slice(pk * pts_per_pkt, (pk + 1) * pts_per_pkt)
            pa = np.empty(pts_per_pkt, dtype=pkt_dtype)
            pa["x"], pa["y"], pa["z"] = xs[sl], ys[sl], zs[sl]
            pa["intensity"] = refl[sl].astype(np.float32)
            pkt_clouds.append(_PC2(
                header=_Header(_Stamp(50, 50_000_000 + pk * 5_000_000)),
                height=1,
                width=pts_per_pkt,
                fields=[_Field("x", 0, 7), _Field("y", 4, 7), _Field("z", 8, 7), _Field("intensity", 12, 7)],
                is_bigendian=False,
                point_step=16,
                row_step=pts_per_pkt * 16,
                data=pa.tobytes(),
            ))
        bundle_msg = _Bundle(header=_Header(_Stamp(50, 50_000_000)), clouds=pkt_clouds)
        custom_msg = _CustomMsg(
            header=_Header(_Stamp(50, 50_000_000)),
            timebase=50_050_000_000,
            points=[_CustomPt(int(off_ns[i]), float(xs[i]), float(ys[i]), float(zs[i]), int(refl[i])) for i in range(n_total)],
        )

        xyz_c, int_c, off_c, te_c = extract_points_from_custom_msg(custom_msg, return_intensity=True)
        xyz_p, int_p, off_p, te_p = extract_points_from_pointcloud2(pc2_msg, return_intensity=True)
        xyz_b, int_b, off_b, te_b = extract_points_from_scan_bundle(bundle_msg, return_intensity=True)

        d_c, app_c, st_c, _ = undistort_frame_points_se3(xyz_c, off_c, te_c, buf)
        d_p, app_p, st_p, _ = undistort_frame_points_se3(xyz_p, off_p, te_p, buf)
        d_b, app_b, st_b, _ = undistort_frame_points_se3(xyz_b, off_b, te_b, buf)
        self.assertTrue(app_c and app_p and app_b)
        self.assertEqual(st_c, "APPLIED_PACKET_SE3")
        self.assertEqual(st_p, "APPLIED_PACKET_SE3")
        self.assertEqual(st_b, "APPLIED_PACKET_SE3")
        np.testing.assert_allclose(d_p, d_c, atol=1e-4)
        np.testing.assert_allclose(d_b, d_c, atol=1e-4)
        np.testing.assert_allclose(int_p, int_c, atol=1e-5)
        np.testing.assert_allclose(int_b, int_c, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
