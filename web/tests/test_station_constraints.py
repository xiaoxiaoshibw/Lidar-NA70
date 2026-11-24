"""SYNTHETIC solver/constraint checks; no field-accuracy claim."""
import numpy as np
import pytest

from backend import station_constraints as constraints


def _scene():
    rng = np.random.default_rng(27)
    a = rng.uniform([-10, -10, -2], [15, 15, -2], size=(600, 3))
    b = rng.uniform([15, -10, -2], [15, 15, 10], size=(600, 3))
    c = rng.uniform([-10, 15, -2], [15, 15, 10], size=(600, 3))
    return np.vstack((a, b, c))


def _edge(source, target, measurement, **extra):
    return dict(source=source, target=target, measurement=measurement.tolist(), weight=1.0,
                independent=True, accepted=True, geometry_rank=6, forward={"accepted": True}, reverse={"accepted": True},
                evidence="SYNTHETIC_INDEPENDENT_PAIR", **extra)


def test_eccentric_rotation_reuses_existing_axis_expression():
    value = constraints.lever_expected_translation(90, [.5, 0, 0])
    np.testing.assert_allclose(value, [-.5, .5, 0], atol=1e-12)
    np.testing.assert_array_equal(constraints.lever_expected_translation(0, [.5, .2, .1]), np.zeros(3))


def test_station_prior_changes_the_solution_inside_the_objective():
    target = _scene()
    source = target - [.16, .10, .06]
    weak = constraints.constrained_pair(source, target, np.eye(4), {"station_sigma_m": 10.0})
    strong = constraints.constrained_pair(source, target, np.eye(4), {"station_sigma_m": .02})
    assert weak["accepted"]
    assert np.linalg.norm(strong["candidate_transform"][:3, 3]) < np.linalg.norm(weak["candidate_transform"][:3, 3])
    assert all(row["objective_priors_entered"] for row in weak["diagnostics"]["history"])
    assert weak["diagnostics"]["geometry_rank_excludes_priors"]


def test_planar_weak_directions_remain_degenerate_despite_pose_prior():
    rng = np.random.default_rng(5)
    target = rng.uniform([-12, -12, -2], [12, 12, -2], size=(700, 3))
    result = constraints.constrained_pair(target - [0, 0, .1], target, np.eye(4))
    assert not result["accepted"]
    assert result["diagnostics"]["observability"]["rank"] < 6
    assert "degenerate_geometry_prior_does_not_establish_observability" in result["diagnostics"]["reasons"]
    np.testing.assert_array_equal(result["final_transform"], np.eye(4))
    geometric = constraints.geometry_observability(target, target, np.eye(4))
    assert geometric["rank"] < 6
    assert geometric["rank_excludes_priors"]


def test_boundary_saturation_rejects_and_preserves_initial_pose():
    target = _scene()
    result = constraints.constrained_pair(target - [.25, .15, .1], target, np.eye(4),
        {"increment_translation_bound_m": .03})
    assert not result["accepted"]
    assert result["diagnostics"]["boundary_saturated"]
    np.testing.assert_array_equal(result["final_transform"], np.eye(4))


def test_bad_graph_edge_is_revoked_and_disconnected_graph_is_not_joined():
    bad = np.eye(4); bad[0, 3] = 100
    result = constraints.optimize_station_graph([np.eye(4), np.eye(4)], [_edge(0, 1, bad)])
    assert not result["accepted"]
    assert result["edges"][0]["status"] == "revoked"
    assert result["components"] == [[0], [1]]
    np.testing.assert_array_equal(result["final_poses"], [np.eye(4), np.eye(4)])
    node = np.eye(4); node[0, 3] = 9.0
    disconnected = constraints.optimize_station_graph([np.eye(4), np.eye(4), node], [])
    assert not disconnected["accepted"]
    assert disconnected["components"] == [[0], [1], [2]]
    np.testing.assert_array_equal(disconnected["candidate_poses"][2], node)


def test_graph_requires_reviewed_independent_geometry_and_preserves_reference():
    node = np.eye(4); node[0, 3] = .11
    measurement = np.eye(4); measurement[0, 3] = -.1
    result = constraints.optimize_station_graph([np.eye(4), node], [_edge(0, 1, measurement)])
    assert result["accepted"]
    np.testing.assert_array_equal(result["candidate_poses"][0], np.eye(4))
    assert result["loop_closure_used"] is False
    unreviewed = constraints.optimize_station_graph([np.eye(4), node],
        [dict(source=0, target=1, measurement=measurement.tolist(), accepted=True, weight=1.0)])
    assert not unreviewed["accepted"]
    assert "independent_geometry_evidence_missing" in unreviewed["edges"][0]["reasons"]
    weak = _edge(0, 1, measurement)
    weak["geometry_rank"] = 3
    degenerate = constraints.optimize_station_graph([np.eye(4), node], [weak])
    assert "geometry_edge_rank_unknown_or_degenerate" in degenerate["edges"][0]["reasons"]


def test_malformed_inputs_fail_without_silent_pose_repair():
    with pytest.raises(ValueError, match="finite Nx3"):
        constraints.constrained_pair([[np.nan, 0, 0]], _scene(), np.eye(4))
    bad = np.eye(4); bad[0, 0] = 2
    with pytest.raises(ValueError, match="rigid"):
        constraints.optimize_station_graph([bad], [])
    with pytest.raises(ValueError, match="Unknown"):
        constraints.configuration({"arbitrary": 2})
