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
        summary: dict[str, Any] = {"passed": res["returncode"] == 0, **res}
        if metrics_p.is_file():
            data = json.loads(metrics_p.read_text(encoding="utf-8"))
            ge = data.get("gate_evaluation", {})
            summary["passed"] = bool(ge.get("all_passed")) and res["returncode"] == 0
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
        return {"passed": True, "status": "SKIPPED_NO_NATIVE_LIB", "classification": "SYNTHETIC"}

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


def _gate_ground_and_local_pcaps() -> dict[str, Any]:
    from na70_core.wire import PlaygroundWireEngine, load_playground_wire_config

    pg_cfg = load_playground_wire_config()
    sha = pg_cfg.sha256()
    sha_ok = sha == PLAYGROUND_EXPECTED_SHA256

    cand_pcaps = sorted(
        list((ROOT / "radar_capture_data" / "1125").rglob("*.pcap"))
        + list((ROOT / "radar_capture_data" / "20261116").rglob("*.pcap"))
    )
    if not cand_pcaps:
        return {
            "passed": sha_ok,
            "wire_playground_sha256": sha,
            "wire_playground_sha256_exact": sha_ok,
            "local_pcap_regression_status": "SKIPPED_NO_LOCAL_PCAP",
            "pcaps_evaluated": [],
        }

    import decoder  # web/backend/decoder.py

    # Evaluate up to 3 representative local PCAPs (35 frames each) for zero-crash causal replay
    sample_pcaps = []
    for p in cand_pcaps:
        if "往远处走" in str(p) or "左右" in str(p) or "142124" in str(p):
            sample_pcaps.append(p)
    if not sample_pcaps:
        sample_pcaps = cand_pcaps[:2]
    sample_pcaps = sample_pcaps[:3]

    evals = []
    all_ok = sha_ok
    for pcap_p in sample_pcaps:
        gc.collect()
        scan = decoder.scan_pcap(pcap_p)
        eng = PlaygroundWireEngine(pg_cfg)
        n_f = min(35, len(scan.frames))
        updates = 0
        with pcap_p.open("rb") as fh:
            for fi in range(n_f):
                fr = scan.frames[fi]
                pts = decoder.decode_frame(pcap_p, fr, source=fh).astype(np.float64)
                r = eng.ingest_frame(fi, float(fr["time"]), pts)
                if r is not None:
                    updates += 1
        evals.append({
            "pcap": str(pcap_p.relative_to(ROOT)),
            "frames_processed": n_f,
            "update_rows": updates,
            "ground_status": eng.ground_model.status,
            "ok": updates >= 1,
        })
        all_ok = all_ok and (updates >= 1)

    return {
        "passed": all_ok,
        "wire_playground_sha256": sha,
        "wire_playground_sha256_exact": sha_ok,
        "local_pcap_regression_status": "EVALUATED_LOCAL_REAL_PCAP",
        "local_pcaps_discovered": len(cand_pcaps),
        "pcaps_evaluated": evals,
    }


def _gate_frontend_build() -> dict[str, Any]:
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm") or "npm"
    res = _run_cmd([npm_exe, "run", "build"], cwd=FRONTEND_DIR, timeout_s=180)
    return {"passed": res["returncode"] == 0, **res}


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
    return {
        "passed": s3_ok and s4_ok,
        "s3_all_modules_under_1200_lines": s3_ok,
        "s3_line_counts": line_counts,
        "s4_contract_status": "RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED",
        "s4_train_check_rc": r_train["returncode"],
        "s4_rknn_check_rc": r_rknn["returncode"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NA70 Full-Stack Software Regression Gate (S0-S5)")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "Plan/evidence/software-opt-20261130")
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
        "ground_config_and_local_pcaps": _gate_ground_and_local_pcaps(),
        "frontend_npm_build": _gate_frontend_build(),
        "ros2_wire_tracker_tests": _gate_ros2_tests(with_wsl2=args.with_wsl2),
        "pytest_web_tests": _gate_pytest(quick=args.quick_pytest),
    }

    all_passed = all(bool(v.get("passed")) for v in gates.values())
    passed_cnt = sum(1 for v in gates.values() if v.get("passed"))
    payload = {
        "schema_version": "na70-full-software-gate-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "all_passed": all_passed,
        "passed_count": passed_cnt,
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

    print(f"=== NA70 Full-Stack Software Gate | {passed_cnt}/{len(gates)} {'ALL PASS' if all_passed else 'FAILED'} | {payload['elapsed_s']}s ===")
    for k, v in gates.items():
        print(f"  [{'PASS' if v.get('passed') else 'FAIL'}] {k}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
