"""Stage S5 Unified Full-Stack Software Regression Gate (S0 -> S5).

Orchestrates end-to-end verification in a single command:
  1. Full ``web/tests`` pytest suite (honestly tagging missing ``1.pcap``/``2.pcap`` as
     ``SKIPPED_NO_LOCAL_PCAP`` rather than silently masking unrelated failures)
  2. ROS2 ``na70_wire_tracker`` unit tests (plus optional WSL2 Humble ``WSL2_HUMBLE_X86_64`` check)
  3. 12-scenario airborne 200 m+ SIL benchmark (19/19 hard gates + causality audit + P95 < 25 ms)
  4. C++17 native kernels vs pure-NumPy equivalence (< 1e-6) & single-thread speedup benchmark
     + ROS2 20,000-point CustomMsg vs PointCloud2 vs LidarScanBundle unpack latency benchmark
  5. ``wire_playground.yaml`` SHA-256 zero-regression check + local real PCAP playback smoke
     (auto-detects local PCAPs; honestly reports ``SKIPPED_NO_LOCAL_PCAP`` if absent)
  6. Frontend ``web/frontend`` TypeScript & Vite production build (``npm run build``)
  7. S3 module-size governance (< 1,200 lines) & S4 pure-NumPy Range-View contract verification

Strictly preserves honest evidence discipline:
  * Synthetic benchmarks carry ``SYNTHETIC``
  * Airborne avoidance carries ``PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED``
  * IMU software dejitter carries ``SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC``
  * S4 range-view carries ``RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED``
  * Real 200 m+ airborne echoes, Grade-A hardware sync, frozen extrinsics, surveyed/human GT,
    flight certification, and RK3588/Jetson board perf remain ``NOT_EVALUATED``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
FRONTEND_DIR = WEB_DIR / "frontend"
if str(ROOT / "packages" / "na70_core") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "na70_core"))
if str(ROOT / "ROS2" / "src" / "na70_wire_tracker") not in sys.path:
    sys.path.insert(0, str(ROOT / "ROS2" / "src" / "na70_wire_tracker"))
if str(WEB_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(WEB_DIR / "backend"))

PLAYGROUND_EXPECTED_SHA256 = "8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed"
DEFAULT_REAL_PCAP_BASELINE = ROOT / "Plan" / "evidence" / "software-opt-20261202" / "real_pcap_220f_baseline.json"


def _run_cmd(cmd: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None, timeout_s: int = 360) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    tail = "\n".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-15:])
    return {
        "returncode": int(p.returncode),
        "elapsed_s": elapsed,
        "output_tail": tail,
    }


def _gate_pytest(quick: bool = False) -> dict[str, Any]:
    has_1_2 = (ROOT / "radar_capture_data" / "1.pcap").is_file() and (ROOT / "radar_capture_data" / "2.pcap").is_file()
    cmd = [sys.executable, "-m", "pytest", "tests", "-q"]
    if quick:
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/test_na70_core_airborne_200m.py",
            "tests/test_na70_s1_m3_opt.py",
            "tests/test_na70_s2_native_accel.py",
            "tests/test_na70_s4_range_view.py",
            "-q",
        ]
    elif not has_1_2:
        cmd.extend(["-k", "not test_real_captures_random_access"])
    res = _run_cmd(cmd, cwd=WEB_DIR, timeout_s=600)
    return {
        "status": "PASS" if res["returncode"] == 0 else "FAIL",
        "passed": res["returncode"] == 0,
        "quick_mode": bool(quick),
        "real_1_2_pcap_fixture": "PRESENT" if has_1_2 else "SKIPPED_NO_LOCAL_PCAP",
        **res,
    }


def _gate_ros2_tests(with_wsl2: bool = False) -> dict[str, Any]:
    env = os.environ.copy()
    ros_pkg = str(ROOT / "ROS2" / "src" / "na70_wire_tracker")
    core_pkg = str(ROOT / "packages" / "na70_core")
    env["PYTHONPATH"] = os.pathsep.join([ros_pkg, core_pkg, env.get("PYTHONPATH", "")])
    win_res = _run_cmd(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "ROS2/src/na70_wire_tracker/test"), "-v"],
        cwd=ROOT,
        env=env,
        timeout_s=60,
    )
    out: dict[str, Any] = {
        "status": "PASS" if win_res["returncode"] == 0 else "FAIL",
        "passed": win_res["returncode"] == 0,
        "windows_unittest": win_res,
        "wsl2_humble": {"status": "SKIPPED_BY_FLAG", "platform": "WSL2_HUMBLE_X86_64"},
    }
    if with_wsl2 and shutil.which("wsl"):
        wsl_cmd = [
            "wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc",
            "set -e; source /opt/ros/humble/setup.bash; "
            "cd /mnt/d/Code/radar/ROS2; "
            "python3 -m unittest discover -s src/na70_wire_tracker/test -v; echo WSL2_HUMBLE_X86_64_OK",
        ]
        w_res = _run_cmd(wsl_cmd, cwd=ROOT, timeout_s=120)
        out["wsl2_humble"] = {
            "status": "PASS" if w_res["returncode"] == 0 else "FAIL",
            "platform": "WSL2_HUMBLE_X86_64",
            **w_res,
        }
        out["passed"] = out["passed"] and (w_res["returncode"] == 0)
        out["status"] = "PASS" if out["passed"] else "FAIL"
    return out


def _gate_airborne_sil(out_dir: Path) -> dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="na70_sil_gate_") as tmp_s:
        sil_dir = Path(tmp_s)
        res = _run_cmd(
            [sys.executable, str(ROOT / "tools" / "eval_airborne_200m_sim.py"), "--output-dir", str(sil_dir)],
            cwd=ROOT,
            timeout_s=180,
        )
        metrics_p = sil_dir / "metrics.json"
        passed_flag = res["returncode"] == 0
        summary: dict[str, Any] = {"status": "PASS" if passed_flag else "FAIL", "passed": passed_flag, **res}
        if metrics_p.is_file():
            data = json.loads(metrics_p.read_text(encoding="utf-8"))
            ge = data.get("gate_evaluation", {})
            passed_flag = bool(ge.get("all_passed")) and res["returncode"] == 0
            summary["passed"] = passed_flag
            summary["status"] = "PASS" if passed_flag else "FAIL"
            summary["passed_count"] = ge.get("passed_count")
            summary["total_count"] = ge.get("total_count")
            summary["classification"] = data.get("classification", "SYNTHETIC")
            summary["readiness_label"] = data.get("readiness_label")
            summary["cpu_gate"] = (ge.get("gates") or {}).get("cpu_update_p95_under_25ms")
            summary["causality_gate"] = (ge.get("gates") or {}).get("strict_prefix_causality_zero_violations")
            summary["s5_gate"] = (ge.get("gates") or {}).get("s5_catenary_clearance_improvement")
        return summary


def _gate_native_and_ros2_bench() -> dict[str, Any]:
    from na70_core.native_accel import (
        default_native_lib_path,
        reset_native_loader_cache,
        try_voxel_bg_filter_native,
    )
    from na70_core.wire import EgoPoseBuffer, EgoPoseSample, undistort_frame_points_se3
    from na70_core.wire.background import _pack_points, _valid_range_mask
    from na70_core.wire.fitting import _fit_line_vectorized_ransac
    from na70_wire_tracker.bridge import (
        extract_points_from_custom_msg,
        extract_points_from_pointcloud2,
        extract_points_from_scan_bundle,
    )

    if not default_native_lib_path().is_file():
        return {
            "status": "SKIPPED",
            "passed": False,
            "skip_reason": "SKIPPED_NO_NATIVE_LIB",
            "classification": "SYNTHETIC",
        }

    rng = np.random.default_rng(20261130)
    n_pts = 20000
    pts = rng.uniform([10.0, -30.0, -5.0], [180.0, 30.0, 15.0], size=(n_pts, 3))
    pkt_offsets = np.repeat(np.linspace(-0.099, 0.0, 100), n_pts // 100)

    buf = EgoPoseBuffer(max_samples=500, max_interp_gap_s=0.025)
    for k in range(50):
        t = 10.0 + k * 0.005
        c, s = np.cos(0.18 * (t - 10.0)), np.sin(0.18 * (t - 10.0))
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        buf.push(
            t,
            EgoPoseSample.from_matrix(
                R, np.array([25.0 * (t - 10.0), 0.5, 40.0]),
                time_grade="A", extrinsic_calibrated=True, sync_error_bound_s=0.0005, pose_rms_m=0.01, timestamp_s=t,
            ),
        )

    keys = np.sort(np.unique(_pack_points(pts[:5000], 0.4)))
    act = np.ones(len(keys), dtype=bool)

    def np_vox():
        ir = _valid_range_mask(pts, 7.5, 300.0)
        k_arr = _pack_points(pts[ir], 0.4)
        idx = np.searchsorted(keys, k_arr)
        safe = np.minimum(idx, len(keys) - 1)
        hit = (idx < len(keys)) & (keys[safe] == k_arr) & act[safe]
        out = np.zeros(len(pts), dtype=bool)
        out[ir] = ~hit
        return out

    def cpp_vox():
        return try_voxel_bg_filter_native(pts, 0.4, 7.5, 300.0, keys, act)

    t_line = np.linspace(-25.0, 25.0, 28)
    u_true = np.array([0.25, 0.94, 0.23])
    u_true /= np.linalg.norm(u_true)
    bin_pts = np.vstack([
        np.array([140.0, 0.0, 8.0]) + t_line[:, None] * u_true[None, :] + rng.normal(0.0, 0.03, (28, 3)),
        np.array([140.0, 0.0, 8.0]) + rng.uniform(-6.0, 6.0, (8, 3)),
    ])

    def bench(fn, reps=30):
        fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return {"median_ms": round(float(np.median(ts)), 4), "p95_ms": round(float(np.percentile(ts, 95)), 4)}

    kernels: dict[str, Any] = {}
    res_b: dict[str, Any] = {}
    prev_env = os.environ.get("NA70_NATIVE_BACKEND")
    try:
        for b in ("numpy", "cpp"):
            os.environ["NA70_NATIVE_BACKEND"] = b
            reset_native_loader_cache()
            se3_o, _, _, _ = undistort_frame_points_se3(pts, pkt_offsets, 10.20, buf)
            vox_o = np_vox() if b == "numpy" else cpp_vox()
            u_o, p_o = _fit_line_vectorized_ransac(bin_pts, 0.18, 300, 42)
            res_b[b] = (se3_o, vox_o, u_o, p_o)
            kernels[b] = {
                "undistort_se3_20k": bench(lambda: undistort_frame_points_se3(pts, pkt_offsets, 10.20, buf), 30),
                "voxel_bg_filter_20k": bench(np_vox if b == "numpy" else cpp_vox, 30),
                "line_ransac_36x300": bench(lambda: _fit_line_vectorized_ransac(bin_pts, 0.18, 300, 42), 80),
            }
    finally:
        if prev_env is None:
            os.environ.pop("NA70_NATIVE_BACKEND", None)
        else:
            os.environ["NA70_NATIVE_BACKEND"] = prev_env
        reset_native_loader_cache()

    se3_err = float(np.max(np.abs(res_b["cpp"][0] - res_b["numpy"][0])))
    vox_eq = bool(np.array_equal(res_b["cpp"][1], res_b["numpy"][1]))
    dir_err = float(np.linalg.norm(res_b["cpp"][2] - res_b["numpy"][2]))
    pt_err = float(np.linalg.norm(res_b["cpp"][3] - res_b["numpy"][3]))

    # ROS2 20k-pt unpack benchmark
    dt_pc2 = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("offset_time", "<u4")])
    arr_pc2 = np.empty(n_pts, dtype=dt_pc2)
    arr_pc2["x"], arr_pc2["y"], arr_pc2["z"] = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32), pts[:, 2].astype(np.float32)
    arr_pc2["intensity"] = 42.0
    arr_pc2["offset_time"] = np.repeat(np.arange(100, dtype=np.uint32) * 1_000_000, 200)
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7, count=1),
        SimpleNamespace(name="y", offset=4, datatype=7, count=1),
        SimpleNamespace(name="z", offset=8, datatype=7, count=1),
        SimpleNamespace(name="intensity", offset=12, datatype=7, count=1),
        SimpleNamespace(name="offset_time", offset=16, datatype=6, count=1),
    ]
    pc2_msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=200_000_000)),
        width=n_pts, height=1, point_step=20, row_step=20 * n_pts, is_bigendian=False,
        fields=fields, data=arr_pc2.tobytes(),
    )
    c_pts = [
        SimpleNamespace(
            x=float(arr_pc2["x"][i]), y=float(arr_pc2["y"][i]), z=float(arr_pc2["z"][i]),
            reflectivity=42, offset_time=int(arr_pc2["offset_time"][i]),
        )
        for i in range(n_pts)
    ]
    custom_msg = SimpleNamespace(header=pc2_msg.header, timebase=10_100_000_000, points=c_pts)
    pkt_clouds = [
        SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=100_000_000 + p_i * 1_000_000)),
            width=200, height=1, point_step=20, row_step=4000, is_bigendian=False,
            fields=fields, data=arr_pc2[p_i * 200 : (p_i + 1) * 200].tobytes(),
        )
        for p_i in range(100)
    ]
    bundle_msg = SimpleNamespace(header=pc2_msg.header, clouds=pkt_clouds)

    b_custom = bench(lambda: extract_points_from_custom_msg(custom_msg), 10)
    b_pc2 = bench(lambda: extract_points_from_pointcloud2(pc2_msg), 30)
    b_bundle = bench(lambda: extract_points_from_scan_bundle(bundle_msg), 30)

    passed = (se3_err < 1e-6) and vox_eq and (dir_err < 1e-6) and (pt_err < 1e-6)
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "classification": "SYNTHETIC",
        "kernels": kernels,
        "speedup": {
            k: round(kernels["numpy"][k]["median_ms"] / max(kernels["cpp"][k]["median_ms"], 1e-6), 2)
            for k in kernels["numpy"]
        },
        "accuracy_diff": {
            "undistort_se3_max_abs_err_m": se3_err,
            "voxel_bg_bit_exact": vox_eq,
            "line_ransac_dir_err": dir_err,
            "line_ransac_pt_err_m": pt_err,
        },
        "ros2_unpack_20k": {
            "custom_msg_ms": b_custom,
            "pointcloud2_ms": b_pc2,
            "scan_bundle_100pkt_ms": b_bundle,
            "pc2_vs_custom_speedup": round(b_custom["median_ms"] / max(b_pc2["median_ms"], 1e-6), 2),
            "bundle_vs_custom_speedup": round(b_custom["median_ms"] / max(b_bundle["median_ms"], 1e-6), 2),
        },
    }


def _round_nested(val: Any, ndigits: int = 4) -> Any:
    if isinstance(val, float):
        return round(val, ndigits) if np.isfinite(val) else None
    if isinstance(val, (list, tuple)):
        return [_round_nested(x, ndigits) for x in val]
    if isinstance(val, dict):
        return {str(k): _round_nested(v, ndigits) for k, v in sorted(val.items())}
    return val


def _summarize_latency_ms(samples: list[float]) -> dict[str, float | int | None]:
    if not samples:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _canonical_frame_record(fi: int, row: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic frame-level wire + moving-object fingerprint for golden regression."""
    mos_compact = []
    for mo in row.get("moving_objects") or []:
        b3 = mo.get("bbox_3d_leveled") or {}
        mos_compact.append({
            "id": mo.get("object_id"),
            "ts": mo.get("track_state"),
            "ms": mo.get("motion_state"),
            "cls": mo.get("semantic_label"),
            "tier": mo.get("size_tier"),
            "n": int(mo.get("point_count") or 0),
            "unk": mo.get("unknown_reason"),
            "wire": mo.get("linked_wire_track_id"),
            "box_c": _round_nested(b3.get("center_m"), 3),
            "box_lwh": _round_nested(b3.get("size_lwh_m"), 3),
        })
    mos_compact.sort(key=lambda item: (str(item.get("id")), str(item.get("cls"))))
    return {
        "frame": int(fi),
        "status": str(row.get("status")),
        "transition": row.get("transition"),
        "evidence_role": row.get("evidence_role"),
        "track_id": row.get("track_id"),
        "ground_status": row.get("ground_status"),
        "bg_voxels": int(row.get("background_voxels") or 0),
        "fg_pts": int(row.get("foreground_points") or 0),
        "sup_pts": int(row.get("support_point_count") or 0),
        "seg": _round_nested(row.get("measured_segment_m"), 3),
        "raw_seg": _round_nested(row.get("raw_observed_segment_m"), 3),
        "box": _round_nested(row.get("box_corners"), 3),
        "rms": _round_nested(row.get("rms_orthogonal_m"), 4),
        "win_reason": row.get("window_policy_reason"),
        "deskew_reason": row.get("deskew_fallback_reason"),
        "len_diag": row.get("length_change_diagnosis"),
        "prop_meta": _round_nested(row.get("proposal_meta"), 3),
        "moving_objects": mos_compact,
    }


def _evaluate_local_pcap_session(
    pcap_p: Path,
    pg_cfg: Any,
    *,
    max_frames: int,
    scene_spec: dict[str, Any],
) -> dict[str, Any]:
    import decoder  # web/backend/decoder.py
    from na70_core.wire import PlaygroundWireEngine

    gc.collect()
    scan = decoder.scan_pcap(pcap_p)
    eng = PlaygroundWireEngine(pg_cfg)
    n_f = min(int(max_frames), len(scan.frames))

    warmup_ms: list[float] = []
    finalize_ms: list[float] = []
    steady_non_upd_ms: list[float] = []
    steady_upd_ms: list[float] = []

    bg_ready_frame: int | None = None
    steady_updates = 0
    status_counts: dict[str, int] = {}
    wire_measured_updates = 0
    wire_active_updates = 0
    moving_obj_frames = 0
    moving_obj_total = 0
    frame_records: list[dict[str, Any]] = []

    with pcap_p.open("rb") as fh:
        for fi in range(n_f):
            fr = scan.frames[fi]
            pts = decoder.decode_frame(pcap_p, fr, source=fh).astype(np.float64)
            raw_idx = np.arange(len(pts), dtype=np.int64)
            was_ready = bool(eng.background.ready)
            t0 = time.perf_counter()
            row = eng.ingest_frame(fi, float(fr["time"]), pts, raw_point_indices=raw_idx)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            now_ready = bool(eng.background.ready)

            if (not was_ready) and now_ready:
                bg_ready_frame = fi
                finalize_ms.append(dt_ms)
            elif not now_ready:
                warmup_ms.append(dt_ms)
            elif row is not None:
                steady_upd_ms.append(dt_ms)
            else:
                steady_non_upd_ms.append(dt_ms)

            if row is not None:
                st = str(row.get("status"))
                status_counts[st] = status_counts.get(st, 0) + 1
                if now_ready and st != "BOOTSTRAP":
                    steady_updates += 1
                if st == "MEASURED_CURRENT":
                    wire_measured_updates += 1
                if st in ("MEASURED_CURRENT", "PREDICTED_RECENT"):
                    wire_active_updates += 1
                mos = row.get("moving_objects") or []
                if mos:
                    moving_obj_frames += 1
                    moving_obj_total += len(mos)
                frame_records.append(_canonical_frame_record(fi, row))

    records_json = json.dumps(frame_records, sort_keys=True, separators=(",", ":"))
    frame_digest = hashlib.sha256(records_json.encode("utf-8")).hexdigest()

    # Scene-specific assertions (ground_status asserted only when expected by scene)
    checks: dict[str, bool] = {}
    if max_frames >= int(pg_cfg.background.bootstrap_frames):
        checks["bg_warmup_completed"] = (bg_ready_frame == int(pg_cfg.background.bootstrap_frames) - 1)
        checks["steady_updates_present"] = steady_updates >= int(scene_spec.get("min_steady_updates", 25))
    else:
        checks["smoke_updates_present"] = len(frame_records) >= 1

    if scene_spec.get("expected_ground_status") is not None and max_frames >= int(pg_cfg.background.bootstrap_frames):
        checks["expected_ground_status"] = eng.ground_model.status == scene_spec["expected_ground_status"]
    if "min_wire_active" in scene_spec and max_frames >= int(pg_cfg.background.bootstrap_frames):
        checks["min_wire_active"] = wire_active_updates >= int(scene_spec["min_wire_active"])
    if "max_wire_active" in scene_spec and max_frames >= int(pg_cfg.background.bootstrap_frames):
        checks["max_wire_active"] = wire_active_updates <= int(scene_spec["max_wire_active"])
    if "min_moving_obj_frames" in scene_spec and max_frames >= int(pg_cfg.background.bootstrap_frames):
        checks["min_moving_obj_frames"] = moving_obj_frames >= int(scene_spec["min_moving_obj_frames"])

    return {
        "scene_id": scene_spec["scene_id"],
        "pcap": str(pcap_p.relative_to(ROOT)),
        "frames_processed": n_f,
        "bg_ready_frame": bg_ready_frame,
        "ground_status": eng.ground_model.status,
        "update_rows": len(frame_records),
        "steady_updates": steady_updates,
        "wire_measured_updates": wire_measured_updates,
        "wire_active_updates": wire_active_updates,
        "moving_object_frames": moving_obj_frames,
        "moving_object_total": moving_obj_total,
        "status_counts": status_counts,
        "frame_digest_sha256": frame_digest,
        "latency_buckets_ms": {
            "warmup_f0_f48": _summarize_latency_ms(warmup_ms),
            "finalize_f49": _summarize_latency_ms(finalize_ms),
            "steady_non_update": _summarize_latency_ms(steady_non_upd_ms),
            "steady_update": _summarize_latency_ms(steady_upd_ms),
        },
        "checks": checks,
        "ok": all(checks.values()),
        "_frame_records": frame_records,
    }


def _gate_ground_and_local_pcaps(
    *,
    profile: str = "release",
    baseline_path: Path = DEFAULT_REAL_PCAP_BASELINE,
    write_baseline: bool = False,
) -> dict[str, Any]:
    from na70_core.wire import load_playground_wire_config

    pg_cfg = load_playground_wire_config()
    sha = pg_cfg.sha256()
    sha_ok = sha == PLAYGROUND_EXPECTED_SHA256

    release_scenes = [
        {
            "scene_id": "1125_s2_receding",
            "rel_path": Path("radar_capture_data/1125/20261125-165238-426300往远处走/raw/lidar.pcap"),
            "min_steady_updates": 30,
            "min_wire_active": 20,
            "min_moving_obj_frames": 25,
            "expected_ground_status": "GROUND_RELIABLE",
        },
        {
            "scene_id": "20261116_s9_running",
            "rel_path": Path("radar_capture_data/20261116/20261116-142124-303700跑动/raw/lidar.pcap"),
            "min_steady_updates": 30,
            "min_wire_active": 20,
            "min_moving_obj_frames": 25,
            "expected_ground_status": "GROUND_RELIABLE",
        },
        {
            "scene_id": "20261116_s1_empty_wire_negative",
            "rel_path": Path("radar_capture_data/20261116/20261116-141154-803200/raw/lidar.pcap"),
            "min_steady_updates": 30,
            "max_wire_active": 0,
            "expected_ground_status": "GROUND_RELIABLE",
        },
    ]

    missing_pcaps = [str(s["rel_path"]) for s in release_scenes if not (ROOT / s["rel_path"]).is_file()]
    if missing_pcaps:
        return {
            "status": "SKIPPED" if sha_ok else "FAIL",
            "passed": False,
            "profile": profile,
            "wire_playground_sha256": sha,
            "wire_playground_sha256_exact": sha_ok,
            "local_pcap_regression_status": "SKIPPED_NO_LOCAL_PCAP",
            "missing_pcaps": missing_pcaps,
            "pcaps_evaluated": [],
        }

    max_frames = 35 if profile == "smoke" else 220
    evals: list[dict[str, Any]] = []
    baseline_out: dict[str, Any] = {
        "schema_version": "na70-real-pcap-220f-baseline-v1",
        "wire_playground_sha256": sha,
        "frames_per_scene": max_frames,
        "scenes": {},
    }

    existing_baseline = None
    if profile == "release" and (not write_baseline) and baseline_path.is_file():
        existing_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    all_ok = sha_ok
    baseline_matches: dict[str, Any] = {}
    for spec in release_scenes:
        pcap_p = ROOT / spec["rel_path"]
        ev = _evaluate_local_pcap_session(pcap_p, pg_cfg, max_frames=max_frames, scene_spec=spec)
        records = ev.pop("_frame_records")
        sid = spec["scene_id"]
        if write_baseline and profile == "release":
            baseline_out["scenes"][sid] = {
                "pcap": ev["pcap"],
                "frames_processed": ev["frames_processed"],
                "bg_ready_frame": ev["bg_ready_frame"],
                "ground_status": ev["ground_status"],
                "status_counts": ev["status_counts"],
                "wire_measured_updates": ev["wire_measured_updates"],
                "wire_active_updates": ev["wire_active_updates"],
                "moving_object_frames": ev["moving_object_frames"],
                "moving_object_total": ev["moving_object_total"],
                "frame_digest_sha256": ev["frame_digest_sha256"],
                "frame_records": records,
            }
        elif existing_baseline is not None and sid in (existing_baseline.get("scenes") or {}):
            ref = existing_baseline["scenes"][sid]
            digest_eq = ev["frame_digest_sha256"] == ref.get("frame_digest_sha256")
            first_diff = None
            if not digest_eq:
                ref_recs = ref.get("frame_records") or []
                for idx_r, (cur_r, ref_r) in enumerate(zip(records, ref_recs)):
                    if cur_r != ref_r:
                        first_diff = {"row_index": idx_r, "frame": cur_r.get("frame"), "actual": cur_r, "expected": ref_r}
                        break
                if first_diff is None and len(records) != len(ref_recs):
                    first_diff = {"length_mismatch": [len(records), len(ref_recs)]}
            ev["baseline_digest_exact"] = digest_eq
            if first_diff is not None:
                ev["baseline_first_diff"] = first_diff
            ev["ok"] = bool(ev["ok"]) and digest_eq
            baseline_matches[sid] = digest_eq

        evals.append(ev)
        all_ok = all_ok and bool(ev["ok"])

    if write_baseline and profile == "release":
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baseline_out, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "status": "PASS" if all_ok else "FAIL",
        "passed": all_ok,
        "profile": profile,
        "frames_per_scene": max_frames,
        "wire_playground_sha256": sha,
        "wire_playground_sha256_exact": sha_ok,
        "local_pcap_regression_status": "EVALUATED_LOCAL_REAL_PCAP_STEADY_220F" if profile == "release" else "EVALUATED_LOCAL_REAL_PCAP_SMOKE_35F",
        "baseline_path": str(baseline_path.relative_to(ROOT)) if baseline_path.is_relative_to(ROOT) else str(baseline_path),
        "baseline_checked": bool(baseline_matches),
        "baseline_matches": baseline_matches,
        "pcaps_evaluated": evals,
    }


def _gate_frontend_build() -> dict[str, Any]:
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    res = _run_cmd([npm_exe, "run", "build"], cwd=FRONTEND_DIR, timeout_s=180)
    ok = res["returncode"] == 0
    return {"status": "PASS" if ok else "FAIL", "passed": ok, **res}


def _gate_s3_and_s4_contracts() -> dict[str, Any]:
    wire_dir = ROOT / "packages" / "na70_core" / "na70_core" / "wire"
    split_files = (
        "pipeline.py", "pipeline_window.py", "candidate_refinement.py",
        "pipeline_discovery.py", "pipeline_semantics.py",
        "tracking.py", "multi_target.py", "length_lock.py",
        "track_measurement.py", "track_serialization.py",
    )
    line_counts = {f: len((wire_dir / f).read_text(encoding="utf-8").splitlines()) for f in split_files}
    s3_ok = all(v < 1200 for v in line_counts.values())

    r_train = _run_cmd([sys.executable, str(ROOT / "tools" / "train_range_view_seg.py"), "--check-contract"])
    r_rknn = _run_cmd([sys.executable, str(ROOT / "tools" / "export_semantics_rknn.py")])
    s4_ok = (r_train["returncode"] == 0) and (r_rknn["returncode"] == 0)
    ok = s3_ok and s4_ok
    return {
        "status": "PASS" if ok else "FAIL",
        "passed": ok,
        "s3_all_modules_under_1200_lines": s3_ok,
        "s3_line_counts": line_counts,
        "s4_contract_status": "RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED",
        "s4_train_check_rc": r_train["returncode"],
        "s4_rknn_check_rc": r_rknn["returncode"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NA70 Full-Stack Software Regression Gate (S0-S5 + Release Gate)")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "Plan/evidence/software-opt-20261202")
    ap.add_argument("--profile", choices=("release", "smoke"), default="release",
                    help="release=220f steady-state real-PCAP golden check & strict SKIPPED non-pass; smoke=35f quick check")
    ap.add_argument("--baseline-json", type=Path, default=DEFAULT_REAL_PCAP_BASELINE)
    ap.add_argument("--write-real-pcap-baseline", action="store_true",
                    help="Freeze current 220f real-PCAP frame records into --baseline-json instead of comparing")
    ap.add_argument("--quick-pytest", action="store_true", help="Run targeted S0-S4 pytest subset instead of full web/tests")
    ap.add_argument("--with-wsl2", action="store_true", help="Also execute ROS2 unit tests inside WSL2 Humble")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Run latency-sensitive SIL & native benchmarks first (before WSL2 VM wake-up
    # and the 5-minute full pytest soak can trigger OS memory/thermal throttling).
    gates = {
        "airborne_200m_sil_19_gates": _gate_airborne_sil(out_dir),
        "cpp17_vs_numpy_native_bench": _gate_native_and_ros2_bench(),
        "s3_modules_and_s4_contract": _gate_s3_and_s4_contracts(),
        "ground_config_and_local_pcaps": _gate_ground_and_local_pcaps(
            profile=args.profile,
            baseline_path=args.baseline_json,
            write_baseline=bool(args.write_real_pcap_baseline),
        ),
        "frontend_npm_build": _gate_frontend_build(),
        "ros2_wire_tracker_tests": _gate_ros2_tests(with_wsl2=args.with_wsl2),
        "pytest_web_tests": _gate_pytest(quick=args.quick_pytest),
    }

    passed_cnt = sum(1 for v in gates.values() if v.get("status") == "PASS")
    skipped_cnt = sum(1 for v in gates.values() if v.get("status") == "SKIPPED")
    failed_cnt = sum(1 for v in gates.values() if v.get("status") not in ("PASS", "SKIPPED"))
    # Honest release accounting: SKIPPED gates NEVER count as PASS and block release readiness.
    all_passed = (failed_cnt == 0) and (skipped_cnt == 0 if args.profile == "release" else True)
    payload = {
        "schema_version": "na70-full-software-gate-v2",
        "profile": args.profile,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "all_passed": all_passed,
        "passed_count": passed_cnt,
        "failed_count": failed_cnt,
        "skipped_count": skipped_cnt,
        "total_count": len(gates),
        "honest_labels": {
            "airborne_sil": "SYNTHETIC",
            "avoidance_advisory": "PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED",
            "imu_dejitter": "SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC",
            "ros2_wsl2": "WSL2_HUMBLE_X86_64",
            "range_view_m4": "RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED",
        },
        "not_evaluated": [
            "real_200m_airborne_hv_wire_echoes_w1_w2",
            "w1_point_level_wire_attribution",
            "hardware_ptp_pps_time_sync_grade_a",
            "frozen_extrinsic_calibration_yaml",
            "independent_surveyed_and_human_reviewed_ground_truth",
            "flight_control_obstacle_avoidance_safety_certification",
            "embedded_jetson_orin_nano_rk3588_realtime_acceptance",
        ],
        "gates": gates,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_tag = "ALL PASS" if all_passed else ("INCOMPLETE_SKIPPED" if failed_cnt == 0 else "FAILED")
    print(
        f"=== NA70 Full-Stack Software Gate [{args.profile}] | "
        f"PASS={passed_cnt} FAIL={failed_cnt} SKIP={skipped_cnt} / {len(gates)} -> {summary_tag} | {payload['elapsed_s']}s ==="
    )
    for k, v in gates.items():
        print(f"  [{v.get('status', 'FAIL'):7s}] {k}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
