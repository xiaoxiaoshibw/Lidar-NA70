"""SYNTHETIC unit tests for M3 causal velocity-filtered tracker and hard invariants."""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire import (
    CausalVelocityWireTracker,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
    PlaygroundTrackingConfig,
    PlaygroundWindowConfig,
    PlaygroundWireEngine,
    build_playground_scenario,
    load_playground_wire_config,
    select_dynamic_window_frames,
)


def _cand(center, direction=(0.0, 1.0, 0.0), span=7.0, rms=0.05):
    c = np.asarray(center, dtype=float)
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    p0 = c - 0.5 * span * d
    p1 = c + 0.5 * span * d
    return {
        "center_m": c.tolist(),
        "direction": d.tolist(),
        "measured_segment_m": [p0.tolist(), p1.tolist()],
        "extrapolated_endpoints_m": None,
        "span_m": float(span),
        "center_range_m": float(np.linalg.norm(c)),
        "nearest_distance_m": float(min(np.linalg.norm(p0), np.linalg.norm(p1), np.linalg.norm(c))),
        "rms_orthogonal_m": float(rms),
        "p95_orthogonal_m": float(rms * 1.5),
        "coverage_fraction": 0.9,
        "largest_internal_gap_m": 0.4,
        "support_point_count": 60,
        "occupied_bins": 14,
        "linearity": 0.99,
        "holder_candidates": [],
        "outside_box_count": 0,
    }


def test_causal_tracker_hard_10_frame_direct_age_expiry_and_reacquire():
    """SYNTHETIC: exceeding 10 frames without direct fit forces LOST; recovery emits REACQUIRED."""
    cfg = PlaygroundTrackingConfig(confirm_hits=2, max_direct_age_frames=10)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)

    # Frame 10: tentative (hits=1 < 2)
    r10 = trk.step(10, 1.0, [_cand([50.0, 0.0, 1.3])])
    assert r10["status"] == PLAYGROUND_STATUS_TENTATIVE
    assert r10["evidence_role"] == "UNKNOWN"

    # Frame 15: confirmed ACQUIRED
    r15 = trk.step(15, 1.5, [_cand([49.5, 0.0, 1.3])])
    assert r15["status"] == PLAYGROUND_STATUS_MEASURED
    assert r15["transition"] == "ACQUIRED"
    assert r15["last_direct_frame"] == 15
    assert r15["direct_age_frames"] == 0
    tid = r15["track_id"]

    # Frame 20: direct TRACKING (moving at -1.0 m/s in X)
    r20 = trk.step(20, 2.0, [_cand([49.0, 0.0, 1.3])])
    assert r20["status"] == PLAYGROUND_STATUS_MEASURED
    assert r20["transition"] == "TRACKING"
    assert r20["velocity_mps"][0] < -0.3
    assert r20["forecast_endpoints_m"] is not None

    # Frame 25: missed -> PREDICTED_RECENT (age 5 <= 10), last_direct_frame stays 20!
    r25 = trk.step(25, 2.5, [])
    assert r25["status"] == PLAYGROUND_STATUS_PREDICTED
    assert r25["evidence_role"] == "PREDICTED_RECENT"
    assert r25["last_direct_frame"] == 20
    assert r25["direct_age_frames"] == 5
    assert r25["measured_segment_m"] is None
    assert r25["predicted_segment_m"] is not None
    assert r25["center_m"][0] < 49.0  # extrapolated along learned -X velocity

    # Frame 30: missed -> still age 10 <= 10 -> PREDICTED_RECENT
    r30 = trk.step(30, 3.0, [])
    assert r30["status"] == PLAYGROUND_STATUS_PREDICTED
    assert r30["last_direct_frame"] == 20
    assert r30["direct_age_frames"] == 10

    # Frame 35: age 15 > 10 -> MUST become LOST even if a candidate arrived at frame 35?
    # First check missed at 35 -> LOST, display cleared!
    r35 = trk.step(35, 3.5, [])
    assert r35["status"] == PLAYGROUND_STATUS_LOST
    assert r35["evidence_role"] == "UNKNOWN"
    assert "measured_segment_m" not in r35 and "predicted_segment_m" not in r35

    # Frame 40: target reappears further along trajectory -> REACQUIRED with same track_id!
    r40 = trk.step(40, 4.0, [_cand([47.0, 0.0, 1.3])])
    assert r40["status"] == PLAYGROUND_STATUS_MEASURED
    assert r40["transition"] == "REACQUIRED"
    assert r40["track_id"] == tid
    assert r40["last_direct_frame"] == 40
    assert r40["direct_age_frames"] == 0


def test_tracker_rejects_short_blob_collapse_and_non_causal_frame_order():
    cfg = PlaygroundTrackingConfig(confirm_hits=1, max_direct_age_frames=10, tracking_min_span_ratio=0.5)
    trk = CausalVelocityWireTracker(cfg, nominal_fps=10.0)
    r1 = trk.step(10, 1.0, [_cand([40.0, 0.0, 1.3], span=8.0)])
    assert r1["status"] == PLAYGROUND_STATUS_MEASURED

    # Short 2.5 m blob (< 8.0 * 0.5 = 4.0 m) must NOT replace the 8 m line!
    r2 = trk.step(15, 1.5, [_cand([40.0, 0.0, 1.3], span=2.5)])
    assert r2["status"] == PLAYGROUND_STATUS_PREDICTED
    assert r2["last_direct_frame"] == 10

    # Non-causal backward frame index raises ValueError explicitly
    with pytest.raises(ValueError, match="non-causal"):
        trk.step(12, 1.2, [])


def test_dynamic_window_scheduler_chooses_short_moving_and_longer_far_static():
    wcfg = PlaygroundWindowConfig(
        init_frames=5, moving_frames=5, static_near_frames=5,
        static_far_frames=8, static_far_range_m=60.0, moving_speed_thresh_mps=0.35,
    )
    assert select_dynamic_window_frames(wcfg, is_locked=False) == 5
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=0.05, range_m=35.0) == 5
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=0.05, range_m=75.0) == 8
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=1.2, range_m=75.0) == 5
    assert select_dynamic_window_frames(wcfg, is_locked=True, speed_mps=0.05, range_m=75.0, fixed_window_frames=10) == 10


def test_end_to_end_synthetic_occlusion_and_reacquire_invariants():
    """SYNTHETIC end-to-end: occluded moving held wire expires to LOST (>10f) and reacquires cleanly."""
    seq = build_playground_scenario("moving_wire_occlusion_reacquire")
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}}
    )
    engine = PlaygroundWireEngine(cfg)
    rows = []
    for idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        row = engine.ingest_frame(idx, t_s, pts)
        if row is not None:
            rows.append(row)

    # Audit causal invariants strictly across every single output row
    last_direct = None
    for r in rows:
        st = r["status"]
        tr = r["transition"]
        f = r["frame"]
        assert r["is_causal"] is True
        assert r["window_end_frame"] <= f
        if st == PLAYGROUND_STATUS_MEASURED and tr == "TRACKING":
            assert last_direct is not None and (f - last_direct) <= cfg.tracking.max_direct_age_frames
        if st == PLAYGROUND_STATUS_MEASURED:
            last_direct = f
        if st == PLAYGROUND_STATUS_PREDICTED:
            assert last_direct is not None and (f - last_direct) <= cfg.tracking.max_direct_age_frames
            assert r["last_direct_frame"] == last_direct

    statuses = [r["status"] for r in rows]
    transitions = [r["transition"] for r in rows]
    assert PLAYGROUND_STATUS_LOST in statuses, f"expected LOST during 18-frame occlusion; got {statuses}"
    assert "REACQUIRED" in transitions, f"expected REACQUIRED after occlusion; got {transitions}"
