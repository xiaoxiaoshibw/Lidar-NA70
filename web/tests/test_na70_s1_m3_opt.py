"""SYNTHETIC unit tests for Stage S1 (M3 completion):
  - S1.1: Seven-heading GICP local sphericity canopy downweighting & tripod gimbal lever-arm constraint
  - S1.2: Vectorized playground_mesh._voxel_skin_mesh topological equivalence + >=8x speedup + fence refinement
  - S1.3: Strictly causal 53.5 Hz IMU notch filter + monotonic convex-hull host timestamp dejitter + P6 gate rejection
"""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_NA70_PKG = Path(__file__).resolve().parents[2] / "packages" / "na70_core"
if str(_NA70_PKG) not in sys.path:
    sys.path.insert(0, str(_NA70_PKG))

from na70_core import lio_scans, playground_mesh as pm, station_multiview as smv
from na70_core.calibration.imu import (
    SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC,
    CausalHostTimestampDejitter,
    CausalNotchFilter,
    apply_causal_imu_notch,
    dejitter_host_timestamps,
)
from na70_core.wire.ego_motion import EGO_STATUS_UNOBS_TIME, EgoPoseBuffer, EgoPoseSample, validate_ego_pose_sample


def _legacy_voxel_skin_mesh_reference(points: np.ndarray, voxel_m: float, min_count: int = 1):
    """Exact pre-S1.2 Python set/fromiter reference for topological equivalence & speedup benchmark."""
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    grid = np.floor(points / voxel_m).astype(np.int64)
    lo = grid.min(axis=0)
    rel = grid - lo
    span = rel.max(axis=0) + 3
    rel_p = rel + 1
    flat = (rel_p[:, 0] * span[1] + rel_p[:, 1]) * span[2] + rel_p[:, 2]
    uniq, counts = np.unique(flat, return_counts=True)
    kept = uniq[counts >= min_count]
    if len(kept) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    occ_set = set(kept.tolist())
    ix = kept // (span[1] * span[2])
    rem = kept % (span[1] * span[2])
    iy = rem // span[2]
    iz = rem % span[2]
    coords = np.column_stack([ix - 1 + lo[0], iy - 1 + lo[1], iz - 1 + lo[2]])
    faces_spec = [
        ((1, 0, 0),  [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((-1, 0, 0), [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]),
        ((0, 1, 0),  [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 0, 1),  [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        ((0, 0, -1), [(0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)]),
    ]
    sy, sz = int(span[1]), int(span[2])
    quad_corners = []
    for (dx, dy, dz), offsets in faces_spec:
        delta = (dx * sy + dy) * sz + dz
        neigh = kept + delta
        exposed = np.fromiter((int(k) not in occ_set for k in neigh), dtype=bool, count=len(kept))
        if not exposed.any():
            continue
        base = coords[exposed]
        off = np.asarray(offsets, dtype=np.int64)
        quad_corners.append(base[:, None, :] + off[None, :, :])
    if not quad_corners:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    all_quads = np.concatenate(quad_corners, axis=0)
    flat_c = all_quads.reshape(-1, 3)
    clo = flat_c.min(axis=0)
    cr = flat_c - clo
    cspan = cr.max(axis=0) + 1
    ckey = (cr[:, 0] * cspan[1] + cr[:, 1]) * cspan[2] + cr[:, 2]
    _, first_idx, inv = np.unique(ckey, return_index=True, return_inverse=True)
    verts = (flat_c[first_idx].astype(np.float64) * voxel_m).astype(np.float32)
    q_idx = inv.reshape(-1, 4).astype(np.uint32)
    tris = np.vstack([q_idx[:, [0, 1, 2]], q_idx[:, [0, 2, 3]]])
    return verts, tris


def test_s11_gicp_canopy_sphericity_downweighting_and_tripod_lever_arm():
    """S1.1 (SYNTHETIC): sphericity downweights wind-shifted canopy scatter; lever-arm constraint recovers pivot offset."""
    cfg_on, _ = smv.load_config()
    assert cfg_on["registration"]["canopy_sphericity_downweight_enabled"] is True
    cfg_off = copy.deepcopy(cfg_on)
    cfg_off["registration"]["canopy_sphericity_downweight_enabled"] = False

    rng = np.random.default_rng(20261130)
    # Build static planar world: ground + 2 crisp facades + dense volumetric tree canopy
    ground = np.column_stack([rng.uniform(12.0, 85.0, 3000), rng.uniform(-40.0, 40.0, 3000), rng.normal(0.0, 0.015, 3000)])
    wall1 = np.column_stack([np.full(1400, 85.0) + rng.normal(0.0, 0.015, 1400), rng.uniform(-35.0, 35.0, 1400), rng.uniform(0.0, 11.0, 1400)])
    wall2 = np.column_stack([rng.uniform(20.0, 85.0, 1200), np.full(1200, 38.0) + rng.normal(0.0, 0.015, 1200), rng.uniform(0.0, 9.0, 1200)])
    # Dense volumetric canopy blobs (high sphericity) that wind-shift by +0.65 m laterally between two scans!
    canopy_centers = [(42.0, -28.0, 5.5), (56.0, -30.0, 6.2), (68.0, -25.0, 5.8)]
    canopy_tgt = np.vstack([
        np.asarray(c)[None, :] + rng.uniform(-4.5, 4.5, size=(1200, 3)) for c in canopy_centers
    ])
    canopy_src_swayed = canopy_tgt + np.array([0.0, 0.65, 0.0])  # wind sway bias in canopy only

    tgt_cloud = np.vstack([ground, wall1, wall2, canopy_tgt])
    R_true = Rotation.from_euler("ZYX", [0.95, 0.12, -0.08], degrees=True).as_matrix()
    src_world = np.vstack([ground, wall1, wall2, canopy_src_swayed])
    src_cloud = src_world @ R_true  # so R_corr = R_true aligns src -> tgt

    pyr_src = smv.build_gicp_pyramid(src_cloud, cfg_on)
    pyr_tgt = smv.build_gicp_pyramid(tgt_cloud, cfg_on)
    # Verify sphericity distinguishes planar walls from volumetric canopies
    lvl0 = pyr_tgt["levels"][0]
    wall_m = (lvl0["points"][:, 0] > 83.0) & (lvl0["points"][:, 2] > 1.0)
    canopy_m = (lvl0["points"][:, 1] < -18.0) & (lvl0["points"][:, 2] > 2.5)
    assert float(np.median(lvl0["sphericity"][wall_m])) < 0.12
    assert float(np.median(lvl0["sphericity"][canopy_m])) > 0.25

    res_on = smv.register_gicp_pair(pyr_src, pyr_tgt, cfg_on, symmetric_objective=True)
    res_off = smv.register_gicp_pair(pyr_src, pyr_tgt, cfg_off, symmetric_objective=True)
    err_on = smv.rotation_angle_deg(res_on["rotation"] @ R_true.T)
    err_off = smv.rotation_angle_deg(res_off["rotation"] @ R_true.T)
    assert err_on < 0.08, f"Sphericity-weighted GICP error too high: {err_on:.4f} deg"
    assert err_on <= err_off + 1e-4, f"Expected sphericity downweighting ({err_on:.4f}) <= off ({err_off:.4f})"

    # Tripod gimbal eccentric lever-arm constraint recovery (4 headings with yaw + realistic tripod tilt)
    r_arm_true = np.array([0.055, -0.032, 0.018], dtype=np.float64)
    eulers_deg = [(-45.0, 5.0, -3.0), (-15.0, 0.0, 0.0), (15.0, -4.5, 3.5), (45.0, 3.5, -4.0)]
    R_nodes = [Rotation.from_euler("ZYX", e, degrees=True).as_matrix() for e in eulers_deg]
    R_ref = R_nodes[1]
    R_rel_nodes = [R_ref.T @ Rn for Rn in R_nodes]
    edges = []
    for i in range(4):
        for j in range(i + 1, min(4, i + 3)):
            R_ij = R_rel_nodes[j].T @ R_rel_nodes[i]
            t_ij = (np.eye(3) - R_ij) @ r_arm_true
            edges.append({"i": i, "j": j, "rotation": R_ij, "translation": t_ij, "weight": 1.0, "accepted": True})

    opt_arm = smv.optimize_rotation_graph(4, anchor_index=1, edges=edges, cfg=cfg_on, enable_lever_arm=True)
    assert opt_arm["accepted"] is True
    assert opt_arm["lever_arm_enabled"] is True
    # Horizontal XY lever-arm is strongly observable (< 2 mm); full 3D recovers < 5 mm with tilt
    xy_err_m = float(np.linalg.norm(np.asarray(opt_arm["lever_arm_m"])[:2] - r_arm_true[:2]))
    arm_err_m = float(np.linalg.norm(np.asarray(opt_arm["lever_arm_m"]) - r_arm_true))
    assert xy_err_m < 0.002, f"Expected XY lever-arm recovery < 2 mm, got {xy_err_m*1000:.2f} mm"
    assert arm_err_m < 0.006, f"Expected 3D lever-arm recovery < 6 mm, got {arm_err_m*1000:.2f} mm"


def test_s12_voxel_skin_mesh_vectorized_equivalence_and_speedup():
    """S1.2 (SYNTHETIC): searchsorted _voxel_skin_mesh is 100% topologically equivalent and >=8x faster."""
    rng = np.random.default_rng(77)
    # 1. Small/medium cloud: verify 100% bit-exact vertex and triangle equivalence
    pts_small = np.vstack([
        rng.uniform(-5.0, 5.0, size=(3000, 3)),
        rng.uniform(2.0, 6.0, size=(1500, 3)),
    ])
    v_new, f_new = pm._voxel_skin_mesh(pts_small, 0.4, min_count=1)
    v_ref, f_ref = _legacy_voxel_skin_mesh_reference(pts_small, 0.4, min_count=1)
    np.testing.assert_array_equal(v_new, v_ref)
    np.testing.assert_array_equal(f_new, f_ref)

    # 2. Large volumetric cloud (~50k occupied voxels, dense & sparse paths): verify 100% equivalence & >= 8x full speedup
    gx, gy, gz = np.meshgrid(np.arange(52), np.arange(52), np.arange(46), indexing="ij")
    mask = ((gx - 26) ** 2 + (gy - 26) ** 2 + (gz - 23) ** 2) <= 23 ** 2
    pts_large = (np.column_stack([gx[mask], gy[mask], gz[mask]]).astype(np.float64) + 0.5) * 0.25

    # Warm up
    pm._voxel_skin_mesh(pts_small, 0.4, min_count=1)
    t0 = time.perf_counter()
    v_l_ref, f_l_ref = _legacy_voxel_skin_mesh_reference(pts_large, 0.25, min_count=1)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    v_l_new, f_l_new = pm._voxel_skin_mesh(pts_large, 0.25, min_count=1)
    t_new = time.perf_counter() - t1

    np.testing.assert_array_equal(v_l_new, v_l_ref)
    np.testing.assert_array_equal(f_l_new, f_l_ref)
    speedup = t_ref / max(t_new, 1e-6)
    assert speedup >= 8.0, f"Expected >=8x full _voxel_skin_mesh speedup, got {speedup:.2f}x (ref={t_ref*1000:.1f}ms, new={t_new*1000:.1f}ms)"

    # Also test sparse large-bounding-box fallback path (uses np.searchsorted, >8M bounding cells)
    pts_sparse = np.vstack([pts_small, pts_small + np.array([120.0, 120.0, 120.0])])
    v_sp_new, f_sp_new = pm._voxel_skin_mesh(pts_sparse, 0.4, min_count=1)
    v_sp_ref, f_sp_ref = _legacy_voxel_skin_mesh_reference(pts_sparse, 0.4, min_count=1)
    np.testing.assert_array_equal(v_sp_new, v_sp_ref)
    np.testing.assert_array_equal(f_sp_new, f_sp_ref)


def test_s13_causal_imu_53p5hz_notch_and_convex_hull_dejitter_with_p6_gate():
    """S1.3 (SYNTHETIC): 53.5 Hz notch >=15 dB & <3% low-freq distortion; dejitter >=70% reduction, 0 causality viol, P6 rejects Grade-B."""
    fs = 200.0
    n = 2000  # 10 seconds
    t = np.arange(n, dtype=np.float64) / fs

    # 1. Causal 53.5 Hz notch filter: DC gravity (9.81) + 2 Hz motion (1.5) + 53.5 Hz resonance (2.0)
    sig_low = 9.81 + 1.5 * np.sin(2.0 * math.pi * 2.0 * t)
    sig_res = 2.0 * np.sin(2.0 * math.pi * 53.5 * t)
    acc = np.column_stack([
        0.8 * np.cos(2.0 * math.pi * 3.5 * t) + 1.8 * np.sin(2.0 * math.pi * 53.5 * t),
        0.5 * np.sin(2.0 * math.pi * 1.5 * t) + 1.2 * np.cos(2.0 * math.pi * 53.5 * t),
        sig_low + sig_res,
    ])
    filtered = apply_causal_imu_notch(acc, sample_rate_hz=fs, notch_freq_hz=53.5, quality_factor=8.0)
    assert filtered.shape == acc.shape

    # Measure FFT magnitude at 53.5 Hz and 2.0 Hz in steady state (t >= 1.5 s)
    sl = slice(300, n)
    freqs = np.fft.rfftfreq(n - 300, d=1.0 / fs)
    spec_in = np.abs(np.fft.rfft(acc[sl, 2] - np.mean(acc[sl, 2])))
    spec_out = np.abs(np.fft.rfft(filtered[sl, 2] - np.mean(filtered[sl, 2])))
    idx_53 = int(np.argmin(np.abs(freqs - 53.5)))
    idx_2 = int(np.argmin(np.abs(freqs - 2.0)))
    atten_db = 20.0 * math.log10(max(float(spec_in[idx_53]), 1e-12) / max(float(spec_out[idx_53]), 1e-12))
    low_distortion = abs(float(spec_out[idx_2]) - float(spec_in[idx_2])) / max(float(spec_in[idx_2]), 1e-12)
    dc_err = abs(float(np.mean(filtered[sl, 2])) - 9.81)
    assert atten_db >= 15.0, f"Expected >= 15 dB attenuation at 53.5 Hz, got {atten_db:.2f} dB"
    assert low_distortion < 0.03, f"Expected < 3% low-freq distortion, got {low_distortion:.4%}"
    assert dc_err < 0.05

    # Strict causality: prefix truncation bit-exact + streaming step() bit-exact to batch filter()
    cut = 640
    pref_out = apply_causal_imu_notch(acc[:cut], sample_rate_hz=fs, notch_freq_hz=53.5, quality_factor=8.0)
    np.testing.assert_allclose(pref_out, filtered[:cut], rtol=0.0, atol=1e-15)
    flt_stream = CausalNotchFilter(sample_rate_hz=fs, notch_freq_hz=53.5, quality_factor=8.0, channels=3)
    stream_out = np.vstack([flt_stream.step(acc[i]) for i in range(cut)])
    np.testing.assert_allclose(stream_out, filtered[:cut], rtol=0.0, atol=1e-15)

    # 2. Causal monotonic convex-hull host timestamp dejitter on 50 ms USB batching
    rng = np.random.default_rng(1234)
    batch_sz = 10  # 10 samples @ 200 Hz = 50 ms USB burst
    t_host = np.empty(n, dtype=np.float64)
    for b in range(n // batch_sz):
        t_flush = (b + 1) * (batch_sz / fs) + float(rng.normal(0.0, 0.0012))
        for j in range(batch_sz):
            k = b * batch_sz + j
            t_host[k] = t_flush + j * 1e-5  # tiny monotonic host read offset inside batch
    t_host = np.maximum.accumulate(t_host)

    dj = dejitter_host_timestamps(t_host, nominal_hz=fs)
    assert dj["time_sync_grade"] == SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC
    assert dj["hardware_sync_verified"] is False
    assert dj["is_causal"] is True
    assert dj["jitter_reduction_ratio"] >= 0.70, f"Expected >=70% jitter reduction, got {dj['jitter_reduction_ratio']:.2%}"
    t_out = dj["times_s"]
    assert bool(np.all(np.diff(t_out) > 0.0))
    assert abs(dj["dejittered_span_s"] - dj["raw_span_s"]) / dj["raw_span_s"] < 0.02

    # Strict prefix causality: 0 violations
    dj_pref = dejitter_host_timestamps(t_host[:753], nominal_hz=fs)["times_s"]
    np.testing.assert_allclose(dj_pref, t_out[:753], rtol=0.0, atol=1e-15)

    # Gap preservation: genuine 0.6 s dropout triggers gap reset instead of silent interpolation
    t_gap = t_host[:400].copy()
    t_gap[200:] += 0.60
    dj_gap = dejitter_host_timestamps(t_gap, nominal_hz=fs, max_gap_s=0.25)
    assert dj_gap["gap_resets"] == 1
    assert float(dj_gap["times_s"][200] - dj_gap["times_s"][199]) >= 0.55

    # P6 Grade-A safety gate MUST strictly reject SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC!
    pose_grade_b = EgoPoseSample.from_matrix(
        np.eye(3),
        [0.0, 0.0, 0.0],
        time_grade=dj["time_sync_grade"],
        extrinsic_calibrated=True,
        sync_error_bound_s=0.001,
        pose_rms_m=0.01,
    )
    ok_p6, st_p6 = validate_ego_pose_sample(pose_grade_b)
    assert ok_p6 is False
    assert st_p6 == EGO_STATUS_UNOBS_TIME
    pbuf = EgoPoseBuffer()
    ok_buf, st_buf = pbuf.push(float(t_out[100]), pose_grade_b)
    assert ok_buf is False
    assert st_buf == EGO_STATUS_UNOBS_TIME

    # 3. lio_scans.build_scans optional dejitter stamps SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC
    pts_f = np.ones((2000, 4), dtype=np.float32)
    pkt_t0 = np.repeat(np.array([0.005, 0.010]), 5)
    pkt_t1 = np.repeat(np.array([0.015, 0.020]), 5)
    scans_dj = lio_scans.build_scans(
        [(pts_f, pkt_t0), (pts_f, pkt_t1)],
        points_per_packet=200,
        point_time_mode="interpolated",
        dejitter_host_times=True,
        nominal_packet_hz=1000.0,
    )
    tq = lio_scans.time_quality(scans_dj)
    assert tq["time_sync_grade"] == SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC
    assert bool(np.all(np.diff(scans_dj.point_time_s) >= 0.0))
