"""SYNTHETIC E1 grouping/selection, not a field static-label accuracy test."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from backend.station_enhancements import configuration, organize_submaps, multiscale_pair, single_scale_pair


def fixture():
    time = np.linspace(0, 10, 51)
    points = np.column_stack((10 + time, np.sin(time), np.cos(time))).astype(np.float32)
    item = dict(index=0, session_id="s", points=points.copy(), time_absolute=time)
    session = SimpleNamespace(index=0, points=points.copy(), transform=np.eye(4))
    dwells = [dict(id="d0", session="s", start_unix=2., end_unix=8.)]
    return item, session, dwells


def test_all_window_sizes_preserve_same_point_coordinates_and_coverage():
    item, session, dwells = fixture()
    original = session.points.copy()
    result = organize_submaps([item], [session], dwells)
    expected = (item["time_absolute"] >= 2) & (item["time_absolute"] <= 8)
    for name in ("1s", "2s", "5s", "whole_dwell"):
        variant = result["variants"][name]
        np.testing.assert_array_equal(variant["point_submap_ids"][0] >= 0, expected)
        assert sum(len(submap["indices"]) for submap in variant["submaps"]) == expected.sum()
        assert variant["report"]["submaps"][0]["yaw_source"] == "B1_UNCHANGED"
    np.testing.assert_array_equal(session.points, original)
    np.testing.assert_array_equal(item["points"], original)
    assert result["report"]["common_point_geometric_improvement"] == "EXACTLY_ZERO_BY_CONSTRUCTION"


def test_disabled_overlapping_and_unpermitted_yaw_changes():
    item, session, dwells = fixture()
    cfg = configuration()
    cfg["e1"]["enabled"] = False
    assert organize_submaps([item], [session], dwells, cfg)["dwell_masks"][0].all()
    cfg["e1"]["enabled"] = True
    with pytest.raises(ValueError, match="overlapping"):
        organize_submaps([item], [session], dwells + dwells, cfg)
    cfg["e1"]["reestimate_dwell_yaw"] = True
    with pytest.raises(ValueError, match="Y1/Q1"):
        organize_submaps([item], [session], dwells, cfg)


def test_multiscale_changes_actual_resolution_and_preserves_control_and_provenance():
    grid = np.linspace(-3, 3, 31)
    a, b = np.meshgrid(grid, grid)
    zero = np.zeros_like(a)
    source = np.concatenate([np.column_stack((a.ravel(), b.ravel(), zero.ravel())),
        np.column_stack((zero.ravel(), a.ravel(), b.ravel())),
        np.column_stack((a.ravel(), zero.ravel(), b.ravel()))])
    translation = np.array([.05, -.04, .03])
    target = source + translation
    multi = multiscale_pair(source, target)
    fixed = single_scale_pair(source, target)
    np.testing.assert_allclose(multi["candidate_transform"][:3, 3], translation, atol=.01)
    assert len(set(stage["source_points"] for stage in multi["stages"])) == 3
    assert fixed["stages"][0]["source_points"] == fixed["stages"][1]["source_points"]
    assert [stage["normal_radius_m"] for stage in multi["stages"]] == [4., 2., 1.]
    for stage, lineage in zip(multi["stages"], multi["lineage"]):
        assert stage["source_points"] == len(lineage["source_indices"])
        assert stage["target_points"] == len(lineage["target_indices"])
        assert stage["tukey_k"] == .5
    assert not multi["fusion_authorized"] and not fixed["fusion_authorized"]
    cfg = configuration()["e2a"]
    cfg["tukey_k"] = 1.
    with pytest.raises(ValueError, match="Tukey"):
        multiscale_pair(source, target, cfg=cfg)
