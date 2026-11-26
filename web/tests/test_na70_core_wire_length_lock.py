"""SYNTHETIC unit and end-to-end tests for v6 causal inextensible-length locking and confidence model."""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    LENGTH_DIAG_CLUTTER_ELONGATION,
    LENGTH_DIAG_COASTING_HOLD,
    LENGTH_DIAG_CONSISTENT,
    LENGTH_DIAG_INIT_FULL_REVEAL,
    LENGTH_DIAG_RADAR_PARTIAL_SHORT,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundTrackingConfig,
    PlaygroundWireEngine,
    SCHEMA_VERSION_PLAYGROUND_CONFIG,
    SCHEMA_VERSION_PLAYGROUND_CONFIG_V5,
    load_playground_wire_config,
    validate_playground_wire_config_dict,
)


def _cand(
    p0,
    p1,
    *,
    rms: float = 0.05,
    cov: float = 0.85,
    bins: int = 12,
    pts: int = 60,
    gap: float = 0.4,
    holders: list[dict] | None = None,
):
    a = np.asarray(p0, dtype=float)
    b = np.asarray(p1, dtype=float)
    c = 0.5 * (a + b)
    vec = b - a
    span = float(np.linalg.norm(vec))
    d = vec / max(span, 1e-9)
    return {
        "center_m": c.tolist(),
        "direction": d.tolist(),
        "measured_segment_m": [a.tolist(), b.tolist()],
        "extrapolated_endpoints_m": None,
        "span_m": span,
        "center_range_m": float(np.linalg.norm(c)),
        "nearest_distance_m": float(min(np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c))),
        "rms_orthogonal_m": float(rms),
        "p95_orthogonal_m": float(rms * 1.5),
        "coverage_fraction": float(cov),
        "largest_internal_gap_m": float(gap),
        "support_point_count": int(pts),
        "occupied_bins": int(bins),
        "linearity": 0.99,
        "holder_candidates": holders or [],
        "outside_box_count": 0,
    }


def test_v6_config_schema_and_v5_backward_compatibility():
    cfg = load_playground_wire_config()
    assert cfg.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG
    assert cfg.tracking.length_lock_enabled is True
    assert 0.5 <= cfg.tracking.length_lock_confidence <= 0.9
    assert cfg.tracking.tracking_min_span_ratio == pytest.approx(0.22)

    # Backward compatibility with v5 config dictionaries
    d_v5 = cfg.to_dict()
    d_v5["schema_version"] = SCHEMA_VERSION_PLAYGROUND_CONFIG_V5
    for k in (
        "length_lock_enabled",
        "length_lock_confidence",
        "length_consistent_tol_m",
        "length_consistent_tol_ratio",
        "length_end_anchor_tol_m",
        "length_clean_rms_m",
        "length_init_refine_ratio",
        "length_locked_ema_alpha",
        "length_unlock_grow_hits",
        "length_late_grow_min_coverage",
        "length_late_grow_min_bins",
        "length_holder_anchor_weight",
        "confidence_hits_tau",
        "confidence_miss_decay",
    ):
        d_v5["tracking"].pop(k, None)
    loaded_v5 = validate_playground_wire_config_dict(d_v5)
    assert loaded_v5.schema_version == SCHEMA_VERSION_PLAYGROUND_CONFIG_V5
    assert loaded_v5.tracking.length_lock_enabled is True

    # Invalid v6 parameters rejected cleanly
    bad = cfg.to_dict()
    bad["tracking"]["length_lock_confidence"] = 1.5
    with pytest.raises(ValueError, match="tracking.length_lock_confidence"):
        validate_playground_wire_config_dict(bad)

    bad2 = cfg.to_dict()
    bad2["tracking"]["length_unlock_grow_hits"] = 0
    with pytest.raises(ValueError, match="tracking.length_unlock_grow_hits"):
        validate_playground_wire_config_dict(bad2)


def test_locked_rope_never_shrinks_on_radar_partial_scan_and_anchors_endpoints():
    """SYNTHETIC: locked 8 m rope hit by 5 consecutive single-end radar dropouts holds 8.0 m."""
    cfg = PlaygroundTrackingConfig(confirm_hits=2, max_direct_age_frames=10, tracking_min_span_ratio=0.22)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    # Lock an 8.0 m wire at X=50 m, Y in [-4, +4], Z=1.5 m across 4 clean updates
    rows = []
    for k in range(5):
        f = 10 + k * 5
        r = trk.step(f, f * 0.1, [_cand([50.0, -4.0, 1.5], [50.0, 4.0, 1.5])])
        rows.append(r)

    locked = rows[-1]
    assert locked["status"] == PLAYGROUND_STATUS_MEASURED
    assert locked["length_confidence"] >= cfg.length_lock_confidence
    assert locked["track_confidence"] >= 0.65
    assert locked["span_m"] == pytest.approx(8.0, abs=0.05)

    # Now simulate 5 consecutive radar partial-scan dropouts:
    # - 3 frames only scan left end [-4.0, -0.8] (3.2 m)
    # - 2 frames only scan right end [+1.2, +4.0] (2.8 m)
    dropouts = [
        ([-4.0, -0.8], 3.2),
        ([-4.0, -1.0], 3.0),
        ([-4.0, -0.5], 3.5),
        ([1.2, 4.0], 2.8),
        ([1.0, 4.0], 3.0),
    ]
    for i, ((y0, y1), expected_raw) in enumerate(dropouts, start=1):
        f = 30 + i * 5
        r = trk.step(
            f,
            f * 0.1,
            [_cand([50.0, y0, 1.5], [50.0, y1, 1.5], cov=0.65, bins=5, pts=25, gap=1.4)],
        )
        assert r["status"] == PLAYGROUND_STATUS_MEASURED
        assert r["length_change_diagnosis"] == LENGTH_DIAG_RADAR_PARTIAL_SHORT
        assert r["length_radar_dropout_likely"] is True
        assert r["length_constrained"] is True
        assert r["raw_observed_span_m"] == pytest.approx(expected_raw, abs=0.02)
        # Recognized wire length MUST NOT shrink!
        assert r["span_m"] == pytest.approx(8.0, abs=0.05)
        assert r["locked_length_m"] == pytest.approx(8.0, abs=0.05)
        # Endpoint-anchored placement keeps Y-endpoints accurately at [-4.0, +4.0] (no 2.5 m center jump!)
        seg = np.asarray(r["measured_segment_m"], dtype=float)
        ys = sorted([seg[0, 1], seg[1, 1]])
        assert ys[0] == pytest.approx(-4.0, abs=0.15)
        assert ys[1] == pytest.approx(4.0, abs=0.15)
        assert r["center_m"][1] == pytest.approx(0.0, abs=0.15)


def test_locked_rope_never_stretches_on_clutter_or_unstripped_holder():
    """SYNTHETIC: locked 8 m rope hit by +2.5 m end clutter / unstripped holder stays 8.0 m."""
    cfg = PlaygroundTrackingConfig(confirm_hits=2, max_direct_age_frames=10, tracking_min_span_ratio=0.22)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    for k in range(5):
        f = 10 + k * 5
        trk.step(f, f * 0.1, [_cand([45.0, -4.0, 1.4], [45.0, 4.0, 1.4])])

    # Right end suddenly absorbs unstripped holder/clutter up to Y=+6.5 (raw span = 10.5 m)
    r_clut = trk.step(
        35,
        3.5,
        [_cand([45.0, -4.0, 1.4], [45.0, 6.5, 1.4], rms=0.16, cov=0.70, bins=14, pts=80)],
    )
    assert r_clut["status"] == PLAYGROUND_STATUS_MEASURED
    assert r_clut["length_change_diagnosis"] == LENGTH_DIAG_CLUTTER_ELONGATION
    assert r_clut["length_constrained"] is True
    assert r_clut["raw_observed_span_m"] == pytest.approx(10.5, abs=0.02)
    assert r_clut["span_m"] == pytest.approx(8.0, abs=0.05)
    # Contained interval anchoring trims the contaminated +Y end automatically!
    seg = np.asarray(r_clut["measured_segment_m"], dtype=float)
    ys = sorted([seg[0, 1], seg[1, 1]])
    assert ys[0] == pytest.approx(-4.0, abs=0.15)
    assert ys[1] == pytest.approx(4.0, abs=0.15)


def test_partial_initial_acquisition_converges_upward_then_locks_and_decays_on_coast():
    """SYNTHETIC: early partial scan (4.0 m) reveals full 8.0 m, locks, and decays confidence on coast/LOST."""
    cfg = PlaygroundTrackingConfig(confirm_hits=2, max_direct_age_frames=10, tracking_min_span_ratio=0.22)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    # First 2 frames only scan left half of an 8 m wire ([-4, 0], 4.0 m)
    r1 = trk.step(10, 1.0, [_cand([60.0, -4.0, 1.5], [60.0, 0.0, 1.5], bins=6)])
    assert r1["length_confidence"] < cfg.length_lock_confidence
    r2 = trk.step(15, 1.5, [_cand([60.0, -4.0, 1.5], [60.0, 0.2, 1.5], bins=6)])
    assert r2["status"] == PLAYGROUND_STATUS_MEASURED
    assert r2["length_confidence"] < cfg.length_lock_confidence

    # Frame 20: radar sweeps full 8.0 m wire cleanly -> INITIAL_FULL_REVEAL_GROWTH!
    r3 = trk.step(20, 2.0, [_cand([60.0, -4.0, 1.5], [60.0, 4.0, 1.5], bins=14, cov=0.90)])
    assert r3["length_change_diagnosis"] == LENGTH_DIAG_INIT_FULL_REVEAL
    assert r3["span_m"] == pytest.approx(7.2, abs=1.0)
    assert r3["span_m"] > 6.5

    # Next 3 full scans lock length confidence high around 8.0 m
    for f in (25, 30, 35):
        rl = trk.step(f, f * 0.1, [_cand([60.0, -4.0, 1.5], [60.0, 4.0, 1.5], bins=14, cov=0.90)])
    assert rl["length_change_diagnosis"] == LENGTH_DIAG_CONSISTENT
    assert rl["length_confidence"] >= cfg.length_lock_confidence
    assert rl["span_m"] == pytest.approx(8.0, abs=0.4)
    conf_before_coast = rl["track_confidence"]

    # Missed frame -> COASTING holds locked length and decays track_confidence smoothly
    rc = trk.step(40, 4.0, [])
    assert rc["status"] == PLAYGROUND_STATUS_PREDICTED
    assert rc["measured_segment_m"] is None
    assert rc["raw_observed_segment_m"] is None
    assert rc["length_change_diagnosis"] == LENGTH_DIAG_COASTING_HOLD
    assert rc["span_m"] == pytest.approx(rl["span_m"], abs=1e-4)
    assert rc["track_confidence"] < conf_before_coast

    # Exceed max_direct_age_frames -> LOST drops track_confidence to 0 while retaining locked_length_m in memory
    trk.step(45, 4.5, [])
    r_lost = trk.step(50, 5.0, [])
    assert r_lost["status"] == PLAYGROUND_STATUS_LOST
    assert r_lost["track_confidence"] == 0.0
    assert r_lost["locked_length_m"] == pytest.approx(rl["locked_length_m"], abs=1e-4)


def test_end_to_end_engine_moving_wire_partial_dropout_preserves_constant_length():
    """SYNTHETIC end-to-end: moving 8 m wire with 40%-60% alternating end dropouts keeps stable length."""
    rng = np.random.default_rng(20261125)
    cfg = load_playground_wire_config(overrides={"background": {"bootstrap_frames": 10}})
    eng = PlaygroundWireEngine(cfg)

    # 10 bootstrap empty frames (ground plane only)
    gx = rng.uniform(10.0, 70.0, 800)
    gy = rng.uniform(-25.0, 25.0, 800)
    ground_pts = np.column_stack([gx, gy, np.zeros_like(gx)])
    for f in range(10):
        eng.ingest_frame(f, f * 0.1, ground_pts)

    rows = []
    # 55 frames of an 8.0 m wire moving from X=50 m toward X=42 m at -1.4 m/s
    for k in range(55):
        f = 10 + k
        t_s = f * 0.1
        x = 50.0 - 1.4 * (k * 0.1)
        # First 25 frames: full 8 m wire visible; next 15 frames: right half missing (radar dropout!);
        # final 15 frames: full 8 m visible again.
        if 25 <= k < 40:
            y_lo, y_hi = -4.0, -0.5  # only 3.5 m scanned!
            n_pts = 16
        else:
            y_lo, y_hi = -4.0, 4.0
            n_pts = 32
        ys = np.linspace(y_lo, y_hi, n_pts) + rng.normal(0.0, 0.03, n_pts)
        wire_pts = np.column_stack([
            np.full(n_pts, x) + rng.normal(0.0, 0.015, n_pts),
            ys,
            np.full(n_pts, 1.5) + rng.normal(0.0, 0.015, n_pts),
        ])
        pts = np.vstack([ground_pts, wire_pts])
        row = eng.ingest_frame(f, t_s, pts)
        if row is not None:
            rows.append(row)

    meas = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
    assert len(meas) >= 7
    dropout_rows = [r for r in meas if 35 <= r["frame"] < 50]
    assert len(dropout_rows) >= 2
    assert any(r["length_change_diagnosis"] == LENGTH_DIAG_RADAR_PARTIAL_SHORT for r in dropout_rows)
    # Even during the 3.5 m radar dropout, recognized span stays ~8.0 m (never collapses to 3.5 m!)
    for r in dropout_rows:
        assert r["span_m"] >= 7.2
        assert r["track_confidence"] >= 0.55


def test_expired_primary_never_silently_hands_off_to_coasting_secondary():
    """SYNTHETIC regression: when primary expires in enforce_direct_age(), never emit secondary COASTING."""
    cfg = PlaygroundTrackingConfig(confirm_hits=1, max_direct_age_frames=10, max_tracks=4)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    r10 = trk.step(10, 1.0, [_cand([40.0, -4.0, 1.5], [40.0, 4.0, 1.5])])
    assert r10["status"] == PLAYGROUND_STATUS_MEASURED
    # Frame 15: primary coasts; frame 20: primary coasts while a distant secondary appears
    trk.step(15, 1.5, [])
    r20 = trk.step(20, 2.0, [_cand([70.0, -4.0, 1.5], [70.0, 4.0, 1.5])])
    assert r20["status"] == PLAYGROUND_STATUS_PREDICTED
    assert r20["last_direct_frame"] == 10
    assert r20["active_track_count"] == 2

    # Frame 25: primary expires (25 - 10 = 15 > 10), secondary misses & coasts -> primary MUST emit LOST!
    r25 = trk.step(25, 2.5, [])
    assert r25["status"] == PLAYGROUND_STATUS_LOST
    assert r25["transition"] == "LOST"
    assert r25.get("measured_segment_m") is None
    assert r25.get("predicted_segment_m") is None

    # Frame 30: secondary still coasting -> primary stays LOST (no silent handoff to coasting)
    r30 = trk.step(30, 3.0, [])
    assert r30["status"] == PLAYGROUND_STATUS_LOST

