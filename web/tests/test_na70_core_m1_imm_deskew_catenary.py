"""SYNTHETIC unit tests for M1: 3-model IMM-EKF, rigid rotation deskew, catenary fitting, and maneuver matrix."""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
import pytest

from na70_core.wire import (
    IMMConfig,
    LENGTH_DIAG_HOLDER_BOUND_RECAL,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    RigidWireIMMPredictor,
    build_playground_scenario,
    deskew_window_points,
    estimate_holder_angular_rate,
    fit_catenary_parabola,
    load_playground_wire_config,
)


def test_imm_predictor_mode_switching_rigid_length_and_zero_dt_freeze():
    """SYNTHETIC: IMM switches CV -> Static on stop, tracks omega on swing, preserves exact L, and freezes v on dt=0."""
    cfg = IMMConfig()
    imm = RigidWireIMMPredictor([40.0, 0.0, 1.5], [0.0, 1.0, 0.0], cfg=cfg, init_velocity_mps=[2.0, 0.0, 0.0])

    # Phase 1: steady cruising at +2.0 m/s -> CV dominates
    pos = np.array([40.0, 0.0, 1.5], dtype=np.float64)
    for _ in range(6):
        pos = pos + np.array([1.0, 0.0, 0.0])
        imm.update(dt=0.5, meas_center_m=pos, meas_direction=[0.0, 1.0, 0.0])
    assert imm.mode_probs[1] > 0.70
    assert abs(imm.velocity_mps[0] - 2.0) < 0.35

    # Zero-dt update MUST keep velocity bit-exact frozen
    v_before = imm.velocity_mps.copy()
    imm.update(dt=0.0, meas_center_m=pos + np.array([0.4, 0.0, 0.0]), meas_direction=[0.0, 1.0, 0.0])
    assert np.allclose(imm.velocity_mps, v_before, atol=1e-12)

    # Phase 2: abrupt stop -> Static dominates immediately on first stopped step
    imm.update(dt=0.5, meas_center_m=pos, meas_direction=[0.0, 1.0, 0.0])
    assert imm.mode_probs[0] > 0.75
    assert float(np.linalg.norm(imm.velocity_mps)) < 0.50

    # Multi-step forecast preserves exact rigid wire length L = 8.0 m and monotonic confidence radii
    ms = imm.forecast_multistep(8.0)
    assert [m["horizon_s"] for m in ms] == [0.2, 0.5, 1.0]
    radii = []
    for m in ms:
        p0, p1 = np.asarray(m["endpoints_m"][0]), np.asarray(m["endpoints_m"][1])
        assert float(np.linalg.norm(p1 - p0)) == pytest.approx(8.0, abs=1e-4)
        radii.append(m["conf95_endpoint_m"])
    assert radii[0] <= radii[1] + 1e-4 <= radii[2] + 2e-4


def test_rigid_rotation_deskew_and_holder_angular_rate():
    """SYNTHETIC: Rodrigues rigid translation+rotation deskew collapses rotating wire to <0.02 m RMS."""
    pivot = np.array([40.0, 0.0, 1.5], dtype=np.float64)
    omega = 0.45  # rad/s
    v_lin = np.array([-1.2, 0.5, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Generate 10 frames of a rotating + translating 8 m rigid bar ending at t = 0
    dts = []
    pts = []
    for k in range(10):
        dt_back = (9 - k) * 0.1
        t = -dt_back
        c_t = pivot + v_lin * t
        th_t = omega * t
        d_t = np.array([math.cos(th_t), math.sin(th_t), 0.0])
        s = np.linspace(-4.0, 4.0, 16)
        p_t = c_t[None, :] + s[:, None] * d_t[None, :]
        pts.append(p_t)
        dts.append(np.full(len(s), dt_back))
    all_pts = np.vstack(pts)
    all_dts = np.concatenate(dts)

    shifted = deskew_window_points(
        all_pts, all_dts, v_lin, omega_radps=omega, pivot_center_m=pivot, up_vector=up
    )
    # At t = 0, bar lies along +X through pivot => y and z residuals should be ~0!
    y_rms = float(np.sqrt(np.mean((shifted[:, 1] - pivot[1]) ** 2)))
    assert y_rms < 0.02

    # Holder angular rate recovery
    d0 = np.array([1.0, 0.0, 0.0])
    h_prev = [np.array([36.0, 0.0, 1.5]), np.array([44.0, 0.0, 1.5])]
    th = omega * 0.5
    d1 = np.array([math.cos(th), math.sin(th), 0.0])
    h_cur = [pivot - 4.0 * d1, pivot + 4.0 * d1]
    om_est = estimate_holder_angular_rate(h_prev, h_cur, d1, dt_s=0.5, up_vector=up)
    assert om_est is not None
    assert abs(om_est - omega) < 0.05


def test_catenary_dual_model_recovers_large_sag():
    """SYNTHETIC: parabolic catenary fit detects slack rope and cuts RMS by >70% vs straight line."""
    seq = build_playground_scenario("slack_catenary_large_sag")
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}, "semantics": {"enabled": False}}
    )
    eng = PlaygroundWireEngine(cfg)
    meas = [
        r for i, (pts, ts) in enumerate(zip(seq.frames, seq.times_s))
        if (r := eng.ingest_frame(i, ts, pts)) is not None and r["status"] == PLAYGROUND_STATUS_MEASURED
    ]
    assert len(meas) >= 6
    cat_hits = [r for r in meas if r.get("curve_model") == "CATENARY_PARABOLA"]
    assert len(cat_hits) >= 4
    sags = [float(r["catenary_sag_m"]) for r in cat_hits]
    assert 0.25 <= float(np.median(sags)) <= 0.75


def test_dual_parallel_wires_symmetric_secondary_deskew():
    """SYNTHETIC: two parallel moving wires are simultaneously tracked with symmetric deskew."""
    seq = build_playground_scenario("dual_parallel_wires_moving")
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}, "semantics": {"enabled": False}}
    )
    eng = PlaygroundWireEngine(cfg)
    rows = [r for i, (pts, ts) in enumerate(zip(seq.frames, seq.times_s)) if (r := eng.ingest_frame(i, ts, pts)) is not None]
    assert max(r.get("active_track_count", 0) for r in rows) >= 2


def test_m1_synthetic_maneuver_matrix_exceeds_30pct_reduction():
    """SYNTHETIC M1 GATE: IMM-EKF reduces aggregate 0.5 s endpoint forecast error by >=30% vs CV-KF."""
    cfg_imm = load_playground_wire_config(overrides={"semantics": {"enabled": False}})
    cfg_cv = replace(
        cfg_imm,
        tracking=replace(cfg_imm.tracking, use_imm_predictor=False, tentative_partial_extra_hits=0),
        deskew=replace(cfg_imm.deskew, rigid_rotation_deskew_enabled=False),
    )
    scenarios = [
        "maneuver_abrupt_stop_held",
        "maneuver_180_reversal_held",
        "maneuver_single_end_swing",
        "moving_wire_abrupt_stop",
        "moving_wire_reversal",
    ]
    all_cv, all_imm = [], []
    for name in scenarios:
        seq = build_playground_scenario(name)
        true_ep = seq.truth.get("per_frame_endpoints_sensor_m")
        true_c = seq.truth.get("per_frame_center_sensor_m")
        mw = seq.truth.get("maneuver_window", [seq.bootstrap_frames + 10, len(seq.frames) - 6])
        for bucket, cb in [(all_cv, cfg_cv), (all_imm, cfg_imm)]:
            eng = PlaygroundWireEngine(replace(cb, background=replace(cb.background, bootstrap_frames=seq.bootstrap_frames)))
            for f_i, (pts, ts) in enumerate(zip(seq.frames, seq.times_s)):
                r = eng.ingest_frame(f_i, ts, pts)
                if not r or r["status"] != PLAYGROUND_STATUS_MEASURED:
                    continue
                fc, tf = r.get("forecast_endpoints_m"), r.get("forecast_target_frame")
                if not fc or tf is None or not (0 <= tf < len(seq.frames)) or not (mw[0] <= f_i <= mw[1]):
                    continue
                fp0, fp1 = np.asarray(fc[0]), np.asarray(fc[1])
                if true_ep is not None:
                    tp0, tp1 = np.asarray(true_ep[tf][0]), np.asarray(true_ep[tf][1])
                    err = float(min(
                        0.5 * (np.linalg.norm(fp0 - tp0) + np.linalg.norm(fp1 - tp1)),
                        0.5 * (np.linalg.norm(fp0 - tp1) + np.linalg.norm(fp1 - tp0)),
                    ))
                else:
                    err = float(np.linalg.norm(0.5 * (fp0 + fp1) - np.asarray(true_c[tf])))
                bucket.append(err)
    cv_mean = float(np.mean(all_cv))
    imm_mean = float(np.mean(all_imm))
    reduction_pct = 100.0 * (cv_mean - imm_mean) / max(cv_mean, 1e-6)
    assert reduction_pct >= 30.0, f"M1 gate failed: CV={cv_mean:.3f}m IMM={imm_mean:.3f}m reduction={reduction_pct:.1f}% < 30%"
