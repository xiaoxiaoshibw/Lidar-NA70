"""SYNTHETIC unit, adversarial, and end-to-end tests for thin-wire v7:
  - v7 schema validation & v6 backward compatibility
  - Density-imbalance-guarded voxel-balanced PCA proposals (55:1 holder vs short rope)
  - Spatio-temporal detrended runner-smear filter (single jogger, jogger+bystander,
    static/radial/axial real wires, high-slope Risley petal sweep safety)
  - Short-rope adaptive holder exclusion + gated short-wire acquisition
  - Causal holder-anchored axial velocity tracking & HOLDER_AXIAL_3D deskew (with
    turnaround, zero static false triggers, ego-motion sign preservation, and causal audit)
  - Relock-starvation full-FOV escape for transient lost clutter vs true relock
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V6,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V7,
    evaluate_motion_smear,
    load_playground_wire_config,
    validate_playground_wire_config_dict,
)
from na70_core.wire.holder_separation import separate_holders_and_body
from na70_core.wire.pipeline import detect_playground_foreground_candidates
from na70_core.wire.proposal_pca import propose_pca_foreground

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from run_playground_wire_tracker import audit_causal_invariants  # noqa: E402


def _make_held_wire_frame(
    rng: np.random.Generator,
    center: np.ndarray,
    direction: np.ndarray,
    *,
    bare_span_m: float = 2.4,
    holder_offset_m: float = 1.72,
    n_wire_pts: int = 12,
    n_holder0_pts: int = 40,
    n_holder1_pts: int = 40,
    wire_noise_m: float = 0.015,
    holder_radius_m: float = 0.20,
    holder_height_m: float = 1.45,
) -> np.ndarray:
    """SYNTHETIC single-frame point cloud of a thin horizontal wire held by two vertical holders."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    c = np.asarray(center, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    lat = np.cross(d, up)
    lat /= max(float(np.linalg.norm(lat)), 1e-12)

    parts = []
    # Bare horizontal wire body
    s_vals = np.linspace(-0.5 * bare_span_m, 0.5 * bare_span_m, n_wire_pts)
    wire = (
        c[None, :]
        + s_vals[:, None] * d[None, :]
        + rng.normal(0.0, wire_noise_m, size=(n_wire_pts, 1)) * lat[None, :]
        + rng.normal(0.0, wire_noise_m, size=(n_wire_pts, 1)) * up[None, :]
    )
    parts.append(wire)

    for sign, n_h in ((-1.0, n_holder0_pts), (+1.0, n_holder1_pts)):
        if n_h <= 0:
            continue
        hc = c + sign * holder_offset_m * d
        z_off = rng.uniform(-0.85, holder_height_m - 0.85, size=(n_h, 1))
        a_off = rng.normal(0.0, holder_radius_m * 0.45, size=(n_h, 1))
        l_off = rng.normal(0.0, holder_radius_m * 0.45, size=(n_h, 1))
        h_pts = hc[None, :] + a_off * d[None, :] + l_off * lat[None, :] + z_off * up[None, :]
        parts.append(h_pts)

    return np.vstack(parts)


def test_v7_config_schema_and_v6_backward_compatibility():
    cfg = load_playground_wire_config()
    assert cfg.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG
    d_v7 = cfg.to_dict()
    d_v7["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V7
    assert validate_playground_wire_config_dict(d_v7).schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG_V7
    assert cfg.proposal.pca_balance_voxel_m == pytest.approx(0.25)
    assert cfg.holder_separation.adaptive_exclusion_enabled is True
    assert cfg.support.acquire_short_wire_min_span_m == pytest.approx(1.85)
    assert cfg.support.motion_smear_reject_enabled is True
    assert cfg.support.acquire_max_body_vertical_spread_m == pytest.approx(0.44)
    assert cfg.deskew.holder_axial_deskew_enabled is True

    # v6 payload without v7 fields loads cleanly with v7 defaults
    d_v6 = cfg.to_dict()
    d_v6["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V6
    d_v6["proposal"].pop("pca_balance_voxel_m", None)
    d_v6["holder_separation"].pop("adaptive_exclusion_enabled", None)
    d_v6["holder_separation"].pop("min_holder_exclusion_radius_m", None)
    for k in (
        "acquire_short_wire_min_span_m",
        "acquire_short_wire_min_holder_span_m",
        "acquire_short_wire_max_rms_m",
        "acquire_short_wire_max_vspread_m",
        "acquire_short_wire_clean_max_rms_m",
        "acquire_short_wire_clean_min_linearity",
        "acquire_short_wire_clean_min_coverage",
        "acquire_max_body_vertical_spread_m",
        "motion_smear_reject_enabled",
        "motion_smear_min_dt_span_s",
        "motion_smear_min_unique_frames",
        "motion_smear_min_corr",
        "motion_smear_min_speed_mps",
        "motion_smear_max_speed_mps",
        "motion_smear_max_detrended_span_m",
        "motion_smear_max_span_ratio",
    ):
        d_v6["support"].pop(k, None)
    for k in (
        "holder_axial_deskew_enabled",
        "holder_axial_min_speed_mps",
        "holder_axial_max_speed_mps",
        "holder_axial_min_hits",
        "holder_axial_ema_alpha",
        "holder_match_max_jump_m",
    ):
        d_v6["deskew"].pop(k, None)
    loaded_v6 = validate_playground_wire_config_dict(d_v6)
    assert loaded_v6.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG_V6
    assert loaded_v6.support.motion_smear_reject_enabled is True

    # Legacy override clamping (e.g. caller lowers min_span_m below default short-wire span)
    d_legacy = cfg.to_dict()
    d_legacy["support"].pop("acquire_short_wire_min_span_m", None)
    d_legacy["support"]["min_span_m"] = 1.2
    d_legacy["support"]["acquire_min_span_m"] = 1.6
    loaded_leg = validate_playground_wire_config_dict(d_legacy)
    assert loaded_leg.support.acquire_short_wire_min_span_m <= 1.6

    # Explicit invalid v7 fields raise ValueError
    bad = cfg.to_dict()
    bad["support"]["motion_smear_max_speed_mps"] = 1.0
    with pytest.raises(ValueError, match="motion_smear_max_speed_mps"):
        validate_playground_wire_config_dict(bad)

    bad2 = cfg.to_dict()
    bad2["holder_separation"]["min_holder_exclusion_radius_m"] = 1.5
    with pytest.raises(ValueError, match="min_holder_exclusion_radius_m"):
        validate_playground_wire_config_dict(bad2)


def test_voxel_balanced_pca_recovers_asymmetric_short_rope_and_rejects_pole():
    """SYNTHETIC: 55:1 dense holder blob tilts raw PCA vertically; v7 fallback recovers horizontal axis."""
    rng = np.random.default_rng(701)
    cfg = load_playground_wire_config()
    center = np.array([36.0, 0.0, 1.1], dtype=np.float64)
    direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    # 55:1 extreme point imbalance (185 pts on right holder, 12 pts on left, 14 pts on 2.4 m bare rope)
    cloud = _make_held_wire_frame(
        rng,
        center,
        direction,
        bare_span_m=2.4,
        holder_offset_m=1.72,
        n_wire_pts=14,
        n_holder0_pts=12,
        n_holder1_pts=220,
        holder_height_m=1.65,
    )
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Without voxel balancing, raw PCA is tilted vertically by the dense holder and rejects the cluster
    cfg_raw = replace(cfg.proposal, pca_balance_voxel_m=0.0)
    raw_props, _ = propose_pca_foreground(cloud, cfg_raw, up_vector=up)
    assert len(raw_props) == 0

    # With v7 imbalance-guarded voxel balancing, horizontal rope axis is cleanly recovered
    bal_props, _ = propose_pca_foreground(cloud, cfg.proposal, up_vector=up)
    assert len(bal_props) == 1
    d_est = np.asarray(bal_props[0].axis_direction, dtype=np.float64)
    assert abs(float(d_est @ direction)) >= 0.95
    assert abs(float(d_est @ up)) <= 0.25

    # Adversarial: standalone tall vertical pole / pedestrian with high density MUST still be rejected
    z = rng.uniform(0.0, 3.0, size=(300, 1))
    pole = np.hstack([
        np.full((300, 1), 25.0) + rng.normal(0.0, 0.08, size=(300, 1)),
        rng.normal(0.0, 0.08, size=(300, 1)),
        z,
    ])
    pole_props, _ = propose_pca_foreground(pole, cfg.proposal, up_vector=up)
    assert len(pole_props) == 0


def test_motion_smear_filter_rejects_runners_and_preserves_wires_and_risley_petals():
    """SYNTHETIC: runner trail & runner+bystander rejected; static/radial/axial wires & high-slope petal safe."""
    rng = np.random.default_rng(702)
    cfg = load_playground_wire_config().support
    d_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # 1. Single jogger running along +Y at 3.2 m/s across 10 frames (1.0 s)
    pts_run, ts_run, fid_run = [], [], []
    for f in range(10):
        t = f * 0.1
        y0 = 3.2 * t
        n = 12
        pts_run.append(np.column_stack([
            np.full(n, 20.0) + rng.normal(0.0, 0.06, n),
            y0 + rng.uniform(-0.22, 0.22, n),
            np.full(n, 1.1) + rng.normal(0.0, 0.06, n),
        ]))
        ts_run.append(np.full(n, t))
        fid_run.append(np.full(n, f, dtype=np.int64))
    rep_run = evaluate_motion_smear(np.vstack(pts_run), np.concatenate(ts_run), d_y, cfg, frame_ids=np.concatenate(fid_run))
    assert rep_run.is_smear is True
    assert rep_run.reason == "MOTION_SMEAR_TRAIL"
    assert rep_run.detrended_span_m <= 1.0

    # 2. Adversarial: fast jogger + 2nd bystander on 1 frame stretching q98-q02 (mirrors 20261116 S1 f=530)
    pts_mix, ts_mix, fid_mix = [], [], []
    for f in (0, 2, 3, 6, 7):
        t = f * 0.1
        y0 = -3.8 * t
        n = 15
        pts_mix.append(np.column_stack([
            np.full(n, 27.0) + rng.normal(0.0, 0.05, n),
            y0 + rng.uniform(-0.14, 0.14, n),
            np.full(n, 1.1) + rng.normal(0.0, 0.05, n),
        ]))
        ts_mix.append(np.full(n, t))
        fid_mix.append(np.full(n, f, dtype=np.int64))
        if f == 2:
            # Add a second bystander 3.0 m away on a single frame
            pts_mix.append(np.column_stack([
                np.full(6, 27.0),
                np.full(6, y0 - 3.0) + rng.uniform(-0.1, 0.1, 6),
                np.full(6, 1.1),
            ]))
            ts_mix.append(np.full(6, t))
            fid_mix.append(np.full(6, f, dtype=np.int64))
    rep_mix = evaluate_motion_smear(np.vstack(pts_mix), np.concatenate(ts_mix), d_y, cfg, frame_ids=np.concatenate(fid_mix))
    assert rep_mix.is_smear is True

    # 3. Static, radial-moving, and pure-axial-moving 2.3 m real thin wires MUST ALL PASS
    for mode, v_vec in (("static", [0.0, 0.0, 0.0]), ("radial", [1.5, 0.0, 0.0]), ("axial", [0.0, 1.2, 0.0])):
        v = np.asarray(v_vec, dtype=np.float64)
        pts_w, ts_w, fid_w = [], [], []
        for f in range(10):
            t = f * 0.1
            s = np.linspace(-1.15, 1.15, 8)
            c = np.array([40.0, 0.0, 1.1]) + v * t
            pts_w.append(c[None, :] + s[:, None] * d_y[None, :] + rng.normal(0.0, 0.015, (8, 3)))
            ts_w.append(np.full(8, t))
            fid_w.append(np.full(8, f, dtype=np.int64))
        rep_w = evaluate_motion_smear(np.vstack(pts_w), np.concatenate(ts_w), d_y, cfg, frame_ids=np.concatenate(fid_w))
        assert rep_w.is_smear is False, f"{mode} wire wrongly rejected: {rep_w}"

    # 4. Sparse far-range Risley petal sweep (apparent slope ~10 m/s > max_speed_mps) MUST PASS
    pts_p, ts_p, fid_p = [], [], []
    for idx_f, (f, y_pos) in enumerate(((0, -2.5), (2, -0.5), (5, +2.5))):
        t = f * 0.1
        pts_p.append(np.column_stack([
            np.full(6, 75.0),
            y_pos + rng.uniform(-0.2, 0.2, 6),
            np.full(6, 1.2),
        ]))
        ts_p.append(np.full(6, t))
        fid_p.append(np.full(6, f, dtype=np.int64))
    rep_p = evaluate_motion_smear(np.vstack(pts_p), np.concatenate(ts_p), d_y, cfg, frame_ids=np.concatenate(fid_p))
    assert rep_p.is_smear is False


def test_adaptive_holder_exclusion_and_gated_short_wire_acquisition():
    """SYNTHETIC: short dual-holder wire preserves bare body & acquires; long wire keeps full exclusion; noisy clutter rejected."""
    rng = np.random.default_rng(703)
    cfg = load_playground_wire_config()
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Short 2.4 m bare rope between two holders 3.44 m apart
    frames_short, fids_short, ts_short = [], [], []
    for f in range(10):
        fr = _make_held_wire_frame(
            rng, np.array([36.0, 0.0, 1.1]), d_y,
            bare_span_m=2.45, holder_offset_m=1.72,
            n_wire_pts=8, n_holder0_pts=20, n_holder1_pts=25,
            holder_radius_m=0.18,
        )
        frames_short.append(fr)
        fids_short.append(np.full(len(fr), f, dtype=np.int64))
        ts_short.append(np.full(len(fr), f * 0.1))
    fg_short = np.vstack(frames_short)
    fids_s = np.concatenate(fids_short)
    ts_s = np.concatenate(ts_short)

    cands_short, _ = detect_playground_foreground_candidates(
        fg_short, cfg, is_acquisition=True, window_frames_actual=10,
        fg_frame_ids=fids_s, fg_point_times=ts_s, raw_fg_xyz=fg_short,
    )
    assert len(cands_short) == 1
    assert 2.0 <= cands_short[0]["span_m"] <= 2.9
    assert len(cands_short[0]["holder_candidates"]) == 2

    # Long 8.2 m wire keeps full holder_exclusion_radius_m (does not shrink to min_holder_exclusion_radius_m)
    long_cloud = _make_held_wire_frame(
        rng, np.array([45.0, 0.0, 1.2]), d_y,
        bare_span_m=8.0, holder_offset_m=4.65,
        n_wire_pts=60, n_holder0_pts=45, n_holder1_pts=45,
        holder_radius_m=0.18,
    )
    # Add arm/shoulder clutter 0.55 m inward from holder 0 (between 0.44 and 0.65 m)
    arm_pts = np.column_stack([
        np.full(10, 45.0) + rng.normal(0.0, 0.05, 10),
        np.full(10, -4.65 + 0.55) + rng.normal(0.0, 0.03, 10),
        np.full(10, 1.38) + rng.normal(0.0, 0.04, 10),
    ])
    long_with_arm = np.vstack([long_cloud, arm_pts])
    sep_long = separate_holders_and_body(
        long_with_arm,
        np.arange(len(long_with_arm), dtype=np.int64),
        np.array([45.0, 0.0, 1.2]),
        d_y,
        cfg.holder_separation,
        up_vector=up,
    )
    assert sep_long.ok is True
    assert len(sep_long.holder_candidates) == 2
    # Arm clutter at 0.55 m from holder centroid MUST be stripped on a long wire (excl_rad = 0.65 m)
    arm_start = len(long_cloud)
    assert not np.any(sep_long.body_support_indices >= arm_start)

    # Adversarial: noisy short clutter (2.5 m, high vertical spread / RMS, no dual holders) rejected during acquisition
    noisy_pts, noisy_fids, noisy_ts = [], [], []
    for f in range(10):
        s = rng.uniform(-1.25, 1.25, 12)
        pts = np.column_stack([
            np.full(12, 22.0) + rng.normal(0.0, 0.14, 12),
            s,
            np.full(12, 1.2) + rng.uniform(-0.24, 0.24, 12),
        ])
        noisy_pts.append(pts)
        noisy_fids.append(np.full(12, f, dtype=np.int64))
        noisy_ts.append(np.full(12, f * 0.1))
    fg_noisy = np.vstack(noisy_pts)
    cands_noisy, _ = detect_playground_foreground_candidates(
        fg_noisy, cfg, is_acquisition=True, window_frames_actual=10,
        fg_frame_ids=np.concatenate(noisy_fids), fg_point_times=np.concatenate(noisy_ts),
        raw_fg_xyz=fg_noisy,
    )
    assert len(cands_noisy) == 0


def test_holder_axial_3d_deskew_tracks_pure_axial_motion_and_turnaround_with_zero_static_false_triggers():
    """SYNTHETIC end-to-end PlaygroundWireEngine: pure axial motion + reversal + static hold + causal audit."""
    rng = np.random.default_rng(704)
    cfg = load_playground_wire_config()
    d_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # Ground plane points at z=0 so background & ground finalize cleanly
    gx, gy = np.meshgrid(np.linspace(15.0, 85.0, 20), np.linspace(-20.0, 20.0, 15))
    ground_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    bg_frames = [ground_pts.copy() for _ in range(15)]

    # 1. Purely axial moving short rope at 72 m: static 0..3.5s -> +1.0 m/s 3.5..9.5s -> pause -> -1.0 m/s 10.5..15.5s
    eng = PlaygroundWireEngine(cfg)
    eng.seed_external_background(bg_frames)
    rows = []
    y_pos = 0.0
    for f in range(160):
        t = f * 0.1
        if 35 <= f < 95:
            y_pos += 0.10  # +1.0 m/s along wire axis!
        elif 105 <= f < 155:
            y_pos -= 0.10  # -1.0 m/s reversal along wire axis!
        wire_fr = _make_held_wire_frame(
            rng, np.array([72.0, y_pos, 1.2]), d_y,
            bare_span_m=2.5, holder_offset_m=1.75,
            n_wire_pts=10, n_holder0_pts=24, n_holder1_pts=24,
            wire_noise_m=0.015, holder_radius_m=0.18,
        )
        frame_pts = np.vstack([ground_pts, wire_fr])
        row = eng.ingest_frame(f, t, frame_pts)
        if row is not None:
            rows.append(row)

    audit = audit_causal_invariants(rows, cfg.tracking.max_direct_age_frames, deskew_cfg=cfg.deskew)
    assert audit["passed"] is True, f"Causal violations: {audit['violations']}"

    meas = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
    lost = [r for r in rows if r["status"] == PLAYGROUND_STATUS_LOST]
    ax_rows = [r for r in meas if r.get("deskew_applied") and r.get("deskew_mode") == "HOLDER_AXIAL_3D"]
    assert len(meas) >= 25
    assert len(lost) == 0
    assert len(ax_rows) >= 10
    # Verify both positive outbound (+Y) and negative return (-Y) axial deskew fired
    ax_vals = [float(r["deskew_axial_speed_mps"]) for r in ax_rows if r.get("deskew_axial_speed_mps") is not None]
    assert any(v >= 0.45 for v in ax_vals)
    assert any(v <= -0.45 for v in ax_vals)

    # 2. Static held wire with realistic small holder jitter MUST have 0 HOLDER_AXIAL_3D false triggers
    eng_static = PlaygroundWireEngine(cfg)
    eng_static.seed_external_background(bg_frames)
    static_rows = []
    for f in range(80):
        t = f * 0.1
        jitter = rng.normal(0.0, 0.04)
        wire_fr = _make_held_wire_frame(
            rng, np.array([36.0, jitter, 1.1]), d_y,
            bare_span_m=2.5, holder_offset_m=1.75,
            n_wire_pts=10, n_holder0_pts=24, n_holder1_pts=24,
        )
        row = eng_static.ingest_frame(f, t, np.vstack([ground_pts, wire_fr]))
        if row is not None:
            static_rows.append(row)
    static_audit = audit_causal_invariants(static_rows, cfg.tracking.max_direct_age_frames, deskew_cfg=cfg.deskew)
    assert static_audit["passed"] is True
    assert sum(1 for r in static_rows if r.get("deskew_applied")) == 0
    assert sum(1 for r in static_rows if r["status"] == PLAYGROUND_STATUS_MEASURED) >= 12


def test_ego_pose_delta_transforms_holders_and_relock_escape_prevents_fov_blinding():
    """SYNTHETIC: ego rotation preserves holder_axial_vel sign; transient lost clutter does not blind distant wire."""
    cfg = load_playground_wire_config()
    tracker = CausalVelocityWireTracker(cfg.tracking, nominal_fps=10.0)

    def _mk_cand(cx: float, cy: float, span: float = 4.0):
        p0 = [cx, cy - 0.5 * span, 1.2]
        p1 = [cx, cy + 0.5 * span, 1.2]
        return {
            "center_m": [cx, cy, 1.2],
            "direction": [0.0, 1.0, 0.0],
            "measured_segment_m": [p0, p1],
            "extrapolated_endpoints_m": None,
            "span_m": span,
            "center_range_m": float(np.hypot(cx, cy)),
            "nearest_distance_m": float(np.hypot(cx, cy)),
            "rms_orthogonal_m": 0.05,
            "p95_orthogonal_m": 0.08,
            "coverage_fraction": 0.9,
            "largest_internal_gap_m": 0.3,
            "support_point_count": 40,
            "occupied_bins": 8,
            "linearity": 0.99,
            "holder_candidates": [
                {"centroid_m": [cx, cy - 0.5 * span - 0.5, 1.2]},
                {"centroid_m": [cx, cy + 0.5 * span + 0.5, 1.2]},
            ],
            "outside_box_count": 0,
        }

    # Acquire transient track at x=18 m with 2 hits
    tracker.step(0, 0.0, [_mk_cand(18.0, 0.0)])
    r1 = tracker.step(5, 0.5, [_mk_cand(18.0, 0.5)])
    assert r1["status"] == PLAYGROUND_STATUS_MEASURED
    # Verify holder axial velocity updated positively
    assert tracker.active is not None
    assert tracker.active.holder_axial_vel_mps > 0.3

    # Rotate sensor by 180 deg around Z: direction flips canonical sign -> holder_axial_vel_mps must flip sign too
    R_180 = np.diag([-1.0, -1.0, 1.0])
    v_before = tracker.active.holder_axial_vel_mps
    hc_before = np.asarray(tracker.active.last_holder_centroids_m[0], dtype=np.float64)
    tracker.apply_ego_pose_delta(R_180, np.zeros(3))
    assert tracker.active.holder_axial_vel_mps == pytest.approx(-v_before)
    assert np.allclose(tracker.active.last_holder_centroids_m[0], R_180 @ hc_before)

    # Reset and verify relock-starvation fix: lost track at x=18 m must NOT block acquiring distant wire at x=60 m
    tracker.reset()
    tracker.step(0, 0.0, [_mk_cand(18.0, 0.0)])
    tracker.step(5, 0.5, [_mk_cand(18.0, 0.0)])
    # Expire x=18 m track (> 10 frames without direct measurement)
    tracker.step(10, 1.0, [])
    tracker.step(15, 1.5, [])
    r_lost = tracker.step(20, 2.0, [])
    assert r_lost["status"] == PLAYGROUND_STATUS_LOST

    # Distant real wire at x=60 m appears outside x=18 m's relock envelope -> acquires in 2 hits!
    tracker.step(25, 2.5, [_mk_cand(60.0, 0.0)])
    r_new = tracker.step(30, 3.0, [_mk_cand(60.0, 0.0)])
    assert r_new["status"] == PLAYGROUND_STATUS_MEASURED
    assert r_new["transition"] == "ACQUIRED"
    assert abs(r_new["center_m"][0] - 60.0) < 1.0
