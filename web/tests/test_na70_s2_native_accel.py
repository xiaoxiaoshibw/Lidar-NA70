"""Stage S2.2 unit tests: optional C++17 ctypes native kernels & silent NumPy fallback."""
from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import pytest

from na70_core.native_accel import (
    default_native_lib_path,
    get_native_backend_info,
    load_native_lib,
    reset_native_loader_cache,
    try_line_ransac_native,
    try_undistort_se3_native,
    try_voxel_bg_filter_native,
)
from na70_core.wire import (
    EgoPoseBuffer,
    EgoPoseSample,
    OnlineVoxelBackground,
    PlaygroundBackgroundConfig,
    load_airborne_wire_config,
    undistort_frame_points_se3,
)
from na70_core.wire.airborne_sim import (
    build_s5_20mps_220m_large_sag_4p5m,
    run_airborne_scenario,
)
from na70_core.wire.fitting import _fit_line_vectorized_ransac


def _rot_z(ang: float) -> np.ndarray:
    c, s = float(np.cos(ang)), float(np.sin(ang))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(ang: float) -> np.ndarray:
    c, s = float(np.cos(ang)), float(np.sin(ang))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _make_pose_buffer(n_poses: int = 40, dt: float = 0.005) -> EgoPoseBuffer:
    buf = EgoPoseBuffer(max_samples=500, max_interp_gap_s=0.025)
    for k in range(n_poses):
        t = 10.0 + k * dt
        R = _rot_z(0.18 * (t - 10.0)) @ _rot_y(0.05 * np.sin(3.0 * (t - 10.0)))
        pos = np.array([25.0 * (t - 10.0), 1.5 * np.sin(2.0 * (t - 10.0)), 40.0 + 0.4 * (t - 10.0)])
        pose = EgoPoseSample.from_matrix(
            R, pos, time_grade="A", extrinsic_calibrated=True,
            sync_error_bound_s=0.0005, pose_rms_m=0.01, source="SYNTHETIC_INS", timestamp_s=t,
        )
        ok, _ = buf.push(t, pose)
        assert ok
    return buf


def test_silent_fallback_when_shared_library_missing(monkeypatch, tmp_path: Path):
    """When shared library is absent, auto mode silently falls back to NumPy with zero error."""
    missing = tmp_path / "does_not_exist.dll"
    reset_native_loader_cache()
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "auto")
    lib = load_native_lib(lib_path=missing)
    assert lib is None

    # Explicit cpp mode must raise clearly when missing
    reset_native_loader_cache()
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "cpp")
    with pytest.raises(RuntimeError):
        load_native_lib(lib_path=missing)

    # Explicit numpy mode always returns None without error
    reset_native_loader_cache()
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "numpy")
    assert load_native_lib() is None
    reset_native_loader_cache()


def test_cpp_vs_numpy_kernel_equivalence_below_1e_6(monkeypatch):
    """All 3 C++17 kernels must match pure NumPy within < 1e-6 and preserve P6 rejections."""
    if not default_native_lib_path().is_file():
        pytest.skip("Native shared library not built; run tools/build_na70_native.py first")

    rng = np.random.default_rng(20261130)

    # 1. SE(3) intra-frame undistortion (20,000 points, 100 unique packet offsets)
    buf = _make_pose_buffer(n_poses=50, dt=0.005)
    t_end = 10.20
    n_pts = 20000
    pts = rng.uniform([-5.0, -40.0, -15.0], [220.0, 40.0, 25.0], size=(n_pts, 3))
    pkt_offsets = np.repeat(np.linspace(-0.099, 0.0, 100), n_pts // 100)

    reset_native_loader_cache()
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "numpy")
    out_np, ok_np, st_np, _ = undistort_frame_points_se3(pts, pkt_offsets, t_end, buf)

    reset_native_loader_cache()
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "cpp")
    assert get_native_backend_info()["active_backend"] == "cpp"
    out_cpp, ok_cpp, st_cpp, _ = undistort_frame_points_se3(pts, pkt_offsets, t_end, buf)

    assert ok_np is True and ok_cpp is True
    assert st_np == st_cpp
    max_err_se3 = float(np.max(np.abs(out_cpp - out_np)))
    assert max_err_se3 < 1e-6, f"SE(3) cpp vs numpy max error {max_err_se3} >= 1e-6"

    # P6 gap rejection parity (query timestamps actually inside the 0.08 s pose gap)
    bad_buf = _make_pose_buffer(n_poses=10, dt=0.005)
    t_gap = 10.125
    bad_buf.push(t_gap, EgoPoseSample.from_matrix(
        np.eye(3), np.array([3.0, 0.0, 40.0]), time_grade="A", extrinsic_calibrated=True,
        sync_error_bound_s=0.0005, pose_rms_m=0.01, timestamp_s=t_gap,
    ))
    gap_offsets = np.linspace(-0.04, 0.0, 400)
    _, ok_g_cpp, st_g_cpp, _ = undistort_frame_points_se3(pts[:400], gap_offsets, t_gap, bad_buf)
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "numpy")
    reset_native_loader_cache()
    _, ok_g_np, st_g_np, _ = undistort_frame_points_se3(pts[:400], gap_offsets, t_gap, bad_buf)
    assert ok_g_cpp is False and ok_g_np is False and st_g_cpp == st_g_np

    # 2. Voxel background filter (20,000 points, seeded background)
    bg_cfg = PlaygroundBackgroundConfig(voxel_size_m=0.4, dilate_neighbors=1, min_range_m=7.5, max_range_m=300.0)
    bg = OnlineVoxelBackground(bg_cfg)
    bg_pts = rng.uniform([10.0, -30.0, -5.0], [180.0, 30.0, 15.0], size=(6000, 3))
    bg.observe_bootstrap(bg_pts)
    bg.finalize_bootstrap()

    frame_pts = np.vstack([bg_pts[:4000], rng.uniform([20.0, -25.0, 2.0], [220.0, 25.0, 20.0], size=(16000, 3))])
    monkeypatch.setenv("NA70_NATIVE_BACKEND", "numpy")
    reset_native_loader_cache()
    fg_np, stats_np = bg.filter_frame(frame_pts, frame_index=1, allow_online_learning=False)

    monkeypatch.setenv("NA70_NATIVE_BACKEND", "cpp")
    reset_native_loader_cache()
    fg_cpp, stats_cpp = bg.filter_frame(frame_pts, frame_index=1, allow_online_learning=False)

    assert np.array_equal(fg_cpp, fg_np), "Voxel bg mask cpp vs numpy mismatch"
    assert stats_cpp.foreground_points == stats_np.foreground_points
    assert stats_cpp.bootstrap_dropped == stats_np.bootstrap_dropped

    # 3. 3D line RANSAC on bin medians
    t_line = np.linspace(-25.0, 25.0, 28)
    true_u = np.array([0.25, 0.94, 0.23], dtype=np.float64)
    true_u /= np.linalg.norm(true_u)
    line_pts = np.array([140.0, 0.0, 8.0]) + t_line[:, None] * true_u[None, :] + rng.normal(0.0, 0.03, (28, 3))
    outliers = np.array([140.0, 0.0, 8.0]) + rng.uniform(-6.0, 6.0, (8, 3))
    bin_pts = np.vstack([line_pts, outliers])

    monkeypatch.setenv("NA70_NATIVE_BACKEND", "numpy")
    reset_native_loader_cache()
    u_np, p_np = _fit_line_vectorized_ransac(bin_pts, thresh_m=0.18, max_iteration=300, fixed_seed=42)

    monkeypatch.setenv("NA70_NATIVE_BACKEND", "cpp")
    reset_native_loader_cache()
    u_cpp, p_cpp = _fit_line_vectorized_ransac(bin_pts, thresh_m=0.18, max_iteration=300, fixed_seed=42)

    assert u_np is not None and u_cpp is not None
    assert float(np.linalg.norm(u_cpp - u_np)) < 1e-6
    assert float(np.linalg.norm(p_cpp - p_np)) < 1e-6
    reset_native_loader_cache()


def test_airborne_sil_cpp_vs_numpy_parity(monkeypatch):
    """Airborne SIL wire perception & catenary sag must match closely between cpp and numpy."""
    if not default_native_lib_path().is_file():
        pytest.skip("Native shared library not built; run tools/build_na70_native.py first")

    cfg = load_airborne_wire_config()
    sc = build_s5_20mps_220m_large_sag_4p5m()

    results = {}
    for backend in ("numpy", "cpp"):
        monkeypatch.setenv("NA70_NATIVE_BACKEND", backend)
        reset_native_loader_cache()
        ev = run_airborne_scenario(sc, cfg=cfg)
        s = ev["summary"]
        results[backend] = (
            int(s["measured_updates"]),
            int(s["catenary_fit_updates"]),
            float(s["mean_catenary_sag_m"] or 0.0),
            float(s["mean_catenary_point_err_m"] or 0.0),
        )

    assert results["cpp"][0] == results["numpy"][0]
    assert results["cpp"][1] == results["numpy"][1]
    assert abs(results["cpp"][2] - results["numpy"][2]) < 1e-4
    assert abs(results["cpp"][3] - results["numpy"][3]) < 1e-4
    reset_native_loader_cache()
