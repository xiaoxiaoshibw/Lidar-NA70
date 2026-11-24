"""SYNTHETIC source/time/region separation and honest selection denominators."""
from types import SimpleNamespace
import numpy as np
import pytest
from backend.station_evaluation import freeze_evaluation, evaluate_sessions


def test_global_regions_do_not_follow_each_sensors_rotated_raw_axes(tmp_path):
    times = np.tile(np.array([0., 4., 8., 12.]), 9)
    xyz = np.repeat(np.array([[3., 3., 0.], [23., 3., 0.], [43., 3., 0.],
                             [-3., 3., 0.], [-23., 3., 0.], [-43., 3., 0.],
                             [1.999, 3., 0.], [18.001, 3., 0.], [-20., 3., 0.]]), 4, axis=0)
    a = SimpleNamespace(index=0, name="a", raw_points=xyz, time_s=times)
    b = SimpleNamespace(index=1, name="b", raw_points=-xyz, time_s=times)
    arrays, manifest = freeze_evaluation([a, b], tmp_path, world_points={0: xyz, 1: xyz}, display=np.eye(4))
    np.testing.assert_array_equal(arrays["s0_fit"], arrays["s1_fit"])
    np.testing.assert_array_equal(arrays["s0_validation"], arrays["s1_validation"])
    assert not set(arrays["s0_fit"]) & set(arrays["s0_validation"])
    assert not any(i >= 24 for key, ids in arrays.items() for i in ids)
    assert manifest["region_boundary_buffer_m"] == 2


def test_selected_coverage_does_not_disappear_from_denominator():
    p = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
    idx = {f"s{i}_{split}": np.arange(4) for i in range(2) for split in ("fit", "validation")}
    metrics = evaluate_sessions({0: p, 1: p}, idx, np.eye(4), baseline_points={0:p, 1:p},
                                selected={0: np.array([True, True, False, False]), 1:np.ones(4, bool)})
    pair = metrics["splits"]["validation"][0]
    assert pair["frozen_source_denominator"] == 4 and pair["retained_source_denominator"] == 2
    assert pair["selection_excluded_fraction"] == .5
    assert pair["frozen_B1_common_region_denominator"] == 4
    assert pair["retained_common_region_denominator"] == 2


def test_nonfinite_world_source_is_rejected(tmp_path):
    s = SimpleNamespace(index=0, name="a", raw_points=np.zeros((1,3)), time_s=np.zeros(1))
    with pytest.raises(ValueError, match="match"):
        freeze_evaluation([s], tmp_path, world_points={0:np.full((1,3), np.nan)}, display=np.eye(4))
