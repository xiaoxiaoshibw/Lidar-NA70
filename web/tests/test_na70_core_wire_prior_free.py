"""SYNTHETIC adversarial unit tests for M2 prior-free proposals and holder separation."""
from __future__ import annotations

import numpy as np
import pytest

from na70_core.wire import (
    PlaygroundWireEngine,
    build_playground_scenario,
    detect_playground_foreground_candidates,
    fit_line_median_ridge,
    load_playground_wire_config,
    propose_hough_foreground,
    propose_pca_foreground,
    separate_holders_and_body,
)


def _run_sequence(seq_name: str, seed: int | None = None, *, include_refs: bool = False):
    seq = build_playground_scenario(seq_name, seed)
    cfg = load_playground_wire_config(
        overrides={"background": {"bootstrap_frames": seq.bootstrap_frames}}
    )
    engine = PlaygroundWireEngine(cfg, include_refs=include_refs)
    rows = []
    for idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
        row = engine.ingest_frame(idx, t_s, pts)
        if row is not None:
            rows.append(row)
    return seq, engine, rows


def _angle_deg(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a /= max(np.linalg.norm(a), 1e-12)
    b /= max(np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))))


@pytest.mark.parametrize(
    "scenario_name",
    [
        "oblique_wire_30deg_stationary",
        "oblique_wire_60deg_moving",
        "oblique_wire_90deg_far",
    ],
)
def test_prior_free_detects_arbitrary_oblique_wires_without_sector_or_direction_prior(scenario_name):
    """SYNTHETIC: wires at 30/60/90 deg and arbitrary azimuths are detected and tracked."""
    seq, engine, rows = _run_sequence(scenario_name)
    measured = [r for r in rows if r["status"] == "MEASURED_CURRENT"]
    assert len(measured) >= seq.expect["min_measured_updates"], (
        f"{scenario_name}: only {len(measured)} measured updates; statuses={[r['status'] for r in rows]}"
    )

    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=float)
    true_dir_sensor = R @ np.asarray(seq.truth["direction_world"], dtype=float)
    angles = [_angle_deg(r["direction"], true_dir_sensor) for r in measured]
    assert np.median(angles) <= seq.expect["max_angle_err_deg"], (
        f"{scenario_name}: median angle error {np.median(angles):.2f} deg"
    )
    for r in measured:
        assert r["measured_segment_m"] is not None
        assert r["predicted_segment_m"] is None
        assert r["nearest_distance_m"] is not None
        assert r["center_range_m"] is not None
        assert r["nearest_distance_m"] <= r["center_range_m"] + 0.5


def test_holder_separation_strips_endpoint_humans_and_keeps_clean_body():
    """SYNTHETIC: 1.7 m holders on both ends are detected as holder_candidates and stripped from body support."""
    seq, engine, rows = _run_sequence("held_wire_two_holders_45deg", include_refs=True)
    measured = [r for r in rows if r["status"] == "MEASURED_CURRENT"]
    assert len(measured) >= seq.expect["min_measured_updates"]

    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=float)
    true_holders = [R @ np.asarray(h, dtype=float) for h in seq.truth["holder_centroids_world_m"]]

    with_holders = [r for r in measured if len(r["holder_candidates"]) >= 1]
    both_holders = [r for r in measured if len(r["holder_candidates"]) == 2]
    assert len(with_holders) >= len(measured) // 2, "holders should be consistently separated"
    assert len(both_holders) >= 2, "both endpoint holders should be detected on multi-frame windows"

    for r in both_holders:
        # Clean wire body span must exclude the two end torsos (~8.5m total -> ~5.5-7.6m pure body)
        assert seq.truth["expected_body_span_min_m"] <= r["span_m"] <= seq.truth["expected_body_span_max_m"]
        # Holder centroids should sit close to the true human positions
        detected_c = [np.asarray(h["centroid_m"], dtype=float) for h in r["holder_candidates"]]
        for th in true_holders:
            min_err = min(float(np.linalg.norm(dc - th)) for dc in detected_c)
            assert min_err <= 1.2, f"holder centroid error {min_err:.2f} m too large"
        # Body support must have low orthogonal RMS and raw refs
        assert r["rms_orthogonal_m"] <= 0.12
        assert len(r["body_support_refs"]) == r["support_point_count"]


def test_holder_separation_direct_unit_checks_outside_box_and_extrapolation():
    """SYNTHETIC: verify body_support_indices never overlap holder points and extrapolation stays separate."""
    rng = np.random.default_rng(77)
    p0 = np.array([35.0, -4.0, 1.4])
    p1 = np.array([43.0, 0.0, 1.4])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    t = np.linspace(0.0, 1.0, 90)
    wire = p0[None, :] + t[:, None] * (p1 - p0)[None, :] + rng.normal(0, 0.015, (90, 3))
    h0 = np.column_stack([rng.normal(p0[0], 0.14, 120), rng.normal(p0[1], 0.14, 120), rng.uniform(0.1, 1.8, 120)])
    h1 = np.column_stack([rng.normal(p1[0], 0.14, 120), rng.normal(p1[1], 0.14, 120), rng.uniform(0.1, 1.8, 120)])
    stray = np.array([[39.0, -1.6, 1.75], [39.2, -1.5, 1.78]])  # inside wider corridor, outside body radius
    cloud = np.vstack([wire, h0, h1, stray])

    cfg = load_playground_wire_config(overrides={"holder_separation": {"allow_extrapolation": True}})
    fit = fit_line_median_ridge(cloud, np.arange(len(cloud), dtype=np.int64), cfg.refine)
    assert fit.ok
    sep = separate_holders_and_body(
        cloud, np.arange(len(cloud), dtype=np.int64),
        fit.point_on_line, fit.direction, cfg.holder_separation,
    )
    assert sep.ok
    assert len(sep.holder_candidates) == 2
    holder_indices = set()
    for h in sep.holder_candidates:
        holder_indices.update(h.source_indices)
    body_set = set(sep.body_support_indices.tolist())
    assert body_set.isdisjoint(holder_indices), "holder points leaked into wire body support"
    assert sep.measured_segment_m is not None
    assert sep.extrapolated_endpoints_m is not None
    meas_len = float(np.linalg.norm(np.array(sep.measured_segment_m[1]) - np.array(sep.measured_segment_m[0])))
    ext_len = float(np.linalg.norm(np.array(sep.extrapolated_endpoints_m[1]) - np.array(sep.extrapolated_endpoints_m[0])))
    assert ext_len > meas_len, "extrapolated endpoints must extend beyond stripped body segment separately"
    assert sep.outside_box_support_indices.size >= 1


@pytest.mark.parametrize(
    "scenario_name",
    [
        "no_rope_two_runners_negative",
        "no_rope_pedestrian_near_goal_fence_negative",
    ],
)
def test_hard_negative_pedestrians_produce_zero_confirmed_wires(scenario_name):
    """SYNTHETIC adversarial negative: running/walking pedestrians without rope -> 0 confirmed wires."""
    seq, engine, rows = _run_sequence(scenario_name)
    confirmed = [r for r in rows if r["status"] in ("MEASURED_CURRENT", "PREDICTED_RECENT")]
    assert len(confirmed) == 0, (
        f"{scenario_name} produced {len(confirmed)} false locks: {confirmed[:2]}"
    )


def test_vertical_poles_rejected_by_prior_free_proposals():
    """SYNTHETIC: vertical poles spanning 5 m vertically are rejected by both Hough and PCA."""
    rng = np.random.default_rng(55)
    pole1 = np.column_stack([rng.normal(30.0, 0.03, 60), rng.normal(-5.0, 0.03, 60), np.linspace(0.5, 5.5, 60)])
    pole2 = np.column_stack([rng.normal(45.0, 0.03, 60), rng.normal(8.0, 0.03, 60), np.linspace(0.5, 5.5, 60)])
    cloud = np.vstack([pole1, pole2])
    cfg = load_playground_wire_config()
    hough_props = propose_hough_foreground(cloud, cfg.proposal)
    pca_props, _ = propose_pca_foreground(cloud, cfg.proposal)
    cands, _ = detect_playground_foreground_candidates(cloud, cfg, is_acquisition=True, window_frames_actual=5)
    assert len(pca_props) == 0
    assert len(hough_props) == 0
    assert len(cands) == 0
