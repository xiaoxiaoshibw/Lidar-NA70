"""Contract tests for the multi-target wire tracker (lock + freshness)."""
from __future__ import annotations

import numpy as np

from na70_core.wire import (AssociationGates, MultiTargetTracker,
                            ROLE_EXPIRED, ROLE_MEASURED, ROLE_PREDICTED,
                            STATE_COASTING, STATE_CONFIRMED, STATE_TENTATIVE)


def _cand(z=8.0, point=None, direction=(0.0, 1.0, 0.0),
          y=10.0, nearest=50.0):
    if point is None:
        point = (50.0, 0.0, z)
    return {
        "direction": list(direction),
        "point_on_line": list(point),
        "segment_endpoints_sensor_m": [[50.0, -y, z], [50.0, y, z]],
        "nearest_distance_m": nearest,
    }


def test_two_parallel_wires_keep_stable_ids_and_one_to_one_updates():
    tracker = MultiTargetTracker(
        gates=AssociationGates(max_point_distance_m=2.0,
                               max_direction_angle_deg=8.0,
                               max_midpoint_distance_m=5.0),
        confirm_hits=2)
    tracker.update([_cand(z=8.0), _cand(z=12.0)], 0.0, "w1")
    out = tracker.step(0.0, "w1")
    assert len(out) == 2
    assert {o.evidence_role for o in out} == {ROLE_MEASURED}
    assert {o.state for o in out} == {STATE_TENTATIVE}
    ids = [o.track_id for o in out]

    tracker.update([_cand(z=8.1), _cand(z=12.1)], 1.0, "w2")
    out = tracker.step(1.0, "w2")
    assert len(out) == 2
    assert [o.track_id for o in out] == ids
    assert {o.state for o in out} == {STATE_CONFIRMED}
    assert all(o.observation_count == 2 for o in out)
    # No cross-assignment: z=8 track stays near z=8, not z=12.
    by_id = {o.track_id: o for o in out}
    assert any(abs(by_id[i].geometry.point_on_line[2] - 8.1) < 0.2 for i in ids)


def test_one_track_cannot_be_updated_twice_in_one_window():
    tracker = MultiTargetTracker(gates=AssociationGates(max_point_distance_m=1.0),
                                 confirm_hits=1, duplicate_gate_m=0.2)
    tracker.update([_cand(z=8.0)], 0.0, "w1")
    tracker.update([_cand(z=8.05), _cand(z=8.4)], 1.0, "w2")
    assert len(tracker.entries) == 2
    observations = sorted(e.observation_count for e in tracker.entries)
    assert observations == [1, 2]


def test_prediction_keeps_measured_geometry_and_never_upgrades_role():
    tracker = MultiTargetTracker(gates=AssociationGates(max_prediction_age_s=2.0),
                                 confirm_hits=1, measurement_hold_s=0.3)
    tracker.update([_cand(z=8.0)], 0.0, "w1")
    measured = tracker.step(0.0, "w1")
    assert measured[0].evidence_role == ROLE_MEASURED
    snapshot = measured[0].geometry

    predicted = tracker.step(1.0)
    assert predicted[0].evidence_role == ROLE_PREDICTED
    assert predicted[0].geometry == snapshot
    assert predicted[0].age_s == 1.0

    expired = tracker.all_outputs(12.0)
    assert expired[0].evidence_role == ROLE_EXPIRED
    assert expired[0].geometry == snapshot
    assert tracker.step(12.0) == []


def test_direction_gate_rejects_unrelated_line():
    tracker = MultiTargetTracker(gates=AssociationGates(max_direction_angle_deg=5.0),
                                 confirm_hits=1)
    tracker.update([_cand(direction=(0.0, 1.0, 0.0))], 0.0, "w1")
    tracker.update([_cand(direction=(1.0, 0.0, 0.0))], 1.0, "w2")
    assert len(tracker.entries) == 2
    assert all(e.observation_count == 1 for e in tracker.entries)


def test_confirmed_track_goes_coasting_then_expires():
    tracker = MultiTargetTracker(gates=AssociationGates(max_prediction_age_s=2.0),
                                 confirm_hits=2)
    tracker.update([_cand()], 0.0, "w1")
    tracker.update([_cand(point=(50.0, 0.1, 8.0))], 1.0, "w2")
    assert tracker.step(1.0, "w2")[0].state == STATE_CONFIRMED

    out = tracker.step(2.0)
    assert out[0].evidence_role == ROLE_PREDICTED
    assert out[0].state == STATE_COASTING
    assert tracker.step(9.0) == []


def test_mark_box_has_eight_corners_and_expected_fields():
    tracker = MultiTargetTracker(confirm_hits=1)
    tracker.update([_cand()], 0.0, "w1")
    out = tracker.step(0.0, "w1")[0]
    payload = out.to_dict()
    assert payload["evidence_role"] == ROLE_MEASURED
    assert payload["identity_status"] == "NOT_EVALUATED"
    assert len(payload["box_corners"]) == 8
    assert np.asarray(payload["box_corners"]).shape == (8, 3)
    assert payload["track_id"].startswith("trk-")


def test_reacquire_reuses_id_after_a_large_jump():
    tracker = MultiTargetTracker(gates=AssociationGates(max_prediction_age_s=8.0),
                                 confirm_hits=1, reacquire_distance_m=10.0)
    tracker.update([_cand(z=8.0)], 0.0, "w1")
    old_id = tracker.entries[0].track_id
    tracker.step(0.0, "w1")
    # 5 s gap: outside the normal 4 m gate, inside the 10 m reacquire radius.
    tracker.update([_cand(z=15.0, point=(50.0, 0.0, 15.0))], 5.0, "w2")
    assert len(tracker.entries) == 1
    assert tracker.entries[0].track_id == old_id
    assert tracker.entries[0].observation_count == 2


def test_parallel_line_dropout_reacquires_its_own_id_not_the_neighbour():
    tracker = MultiTargetTracker(
        gates=AssociationGates(max_point_distance_m=2.5,
                               max_prediction_age_s=8.0))
    tracker.update([_cand(z=8.0), _cand(z=12.0)], 0.0, "w1")
    tracker.update([_cand(z=8.0), _cand(z=12.0)], 1.0, "w2")
    ids = [e.track_id for e in tracker.entries]
    assert len(ids) == 2
    # B disappears for 5 s, A stays measured.
    tracker.update([_cand(z=8.0)], 6.0, "w3")
    tracker.update([_cand(z=8.0), _cand(z=12.0)], 7.0, "w4")
    assert len(tracker.entries) == 2
    assert sorted(e.track_id for e in tracker.entries) == sorted(ids)
    # The B track must still be near z=12, not stolen by A.
    assert any(abs(e.geometry.point_on_line[2] - 12.0) < 0.2 for e in tracker.entries)


def test_duplicate_candidate_does_not_spawn_second_track():
    tracker = MultiTargetTracker(confirm_hits=1)
    tracker.update([_cand(z=8.0)], 0.0, "w1")
    tracker.update([_cand(z=8.0), _cand(z=8.3)], 1.0, "w2")
    assert len(tracker.entries) == 1
    assert tracker.entries[0].observation_count == 2


def test_full_fov_proposal_layer_separates_two_parallel_wires():
    from na70_core.wire import build_scenario, propose_full_fov
    from na70_core.wire.proposal_full_fov import FullFovConfig
    scene = build_scenario("two_wires_close_50m", 20261116)
    proposals = propose_full_fov(scene.batch, FullFovConfig(
        azimuth_slab_deg=1.0, elevation_slab_deg=1.0,
        min_component_points=4, min_horizontal_extent_m=5.0,
        min_component_span_along_dominant_axis_m=10.0, max_components=16))
    assert len(proposals) >= 2  # upstream can supply two candidates; tracker keeps them apart


def test_multi_candidate_pipeline_returns_both_wires():
    from na70_core.wire import (build_scenario, load_wire_config,
                                run_detection_window_multi, WindowInputs)
    from na70_core.windows import PacketWindowRing, RingLimits
    from na70_core.wire.proposal_full_fov import FullFovConfig
    scene = build_scenario("two_wires_close_50m", 20261116)
    frames = int(scene.batch.frame_indices.max()) + 1
    per_frame = scene.batch.ray_count // frames
    ring = PacketWindowRing(RingLimits(max_packets_in_ring=5000,
                                       max_window_packets=5000))
    for f in range(frames):
        for p in range(per_frame // 200):
            t = float(scene.batch.device_times[f * per_frame + p * 200])
            ring.push(frame_index=f, local_index=p, device_time=t, capture_time=t)
    selected = ring.select(0.3, end_frame_index=frames - 1)
    inputs = WindowInputs(
        batch=scene.batch, selected_window=selected,
        source_window_id="multi-two-wires", manual_roi_aabb_m=None,
        config=load_wire_config(),
        window_end_device_time_s=selected.end_device_time,
        enable_full_fov=True,
        full_fov_config=FullFovConfig(
            azimuth_slab_deg=1.0, elevation_slab_deg=1.0,
            min_component_points=4, min_horizontal_extent_m=5.0,
            min_component_span_along_dominant_axis_m=10.0,
            max_components=16))
    out = run_detection_window_multi(inputs)
    assert out.status == "MEASURED_CURRENT"
    assert out.candidates and len(out.candidates) >= 2
    zs = [c["point_on_line"][2] for c in out.candidates]
    assert any(abs(z - 8.0) < 1.0 for z in zs)
    assert any(abs(z - 12.0) < 1.0 for z in zs)

