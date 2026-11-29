"""SYNTHETIC numerical checks; these do not establish field map accuracy."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pytest

from backend import station_baseline as baseline


def _input(label="正中", index=0):
    rng = np.random.default_rng(102)
    points = rng.uniform([8, -20, -2.04], [40, 20, -1.96], size=(4000, 3)).astype(np.float32)
    points[:1000, 2] += rng.uniform(1, 8, 1000)
    return dict(name=f"synthetic_{index}", label=label, index=index, folder=Path("."),
                points=points, intensity=np.ones(len(points), dtype=np.float32),
                time_s=np.linspace(0, 2.9, len(points), dtype=np.float32),
                imu_t=np.linspace(1000, 1003, 100), imu_yaw=np.full(100, 18.7),
                lidar_start=1000.0, source={"refs": np.arange(len(points))[:, None]})


def test_deskew_and_rot_z_properties():
    item = _input()
    absolute = item["time_s"].astype(np.float64) + item["lidar_start"]
    measured = np.linspace(-4.0, 17.0, len(item["imu_t"]))
    actual = baseline.deskew_yaw(absolute, item["imu_t"], measured)
    assert actual.shape == absolute.shape
    assert np.isfinite(actual).all()
    assert actual[0] == pytest.approx(measured[0], abs=0.5)
    assert actual[-1] == pytest.approx(measured[-1], abs=1.0)
    rotated = baseline.apply_rot_z(item["points"], actual)
    assert rotated.shape == item["points"].shape
    np.testing.assert_allclose(rotated[:, 2], item["points"][:, 2], rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        np.hypot(rotated[:, 0], rotated[:, 1]),
        np.hypot(item["points"][:, 0], item["points"][:, 1]),
        rtol=0, atol=1e-4,
    )


def test_ground_only_repair_uses_final_near_inlier_domain(monkeypatch):
    class Cloud:
        def segment_plane(self, **_):
            return [0.0, 0.0, 1.0, 2.0], [0]
    monkeypatch.setattr(baseline, "to_open3d", lambda _: Cloud())
    points = np.asarray([[0, 0, 99], [10, 0, -2], [20, 0, -2], [30, 0, -2], [300, 0, 88]], dtype=np.float32)
    old, old_stats = baseline.estimate_ground(points, variant="B0")
    fixed, fixed_stats = baseline.estimate_ground(points, variant="B1")
    assert old_stats["ground_z_before_m"] == 99
    assert fixed_stats["ground_z_before_m"] == -2
    np.testing.assert_array_equal(old[:3, :3], fixed[:3, :3])
    assert fixed[2, 3] == 2


def test_scan_icp_and_chain_recomputes(tmp_path):
    inputs = [_input(), _input("左", 1)]
    config = baseline.configuration()
    actual_sessions, reference_yaw = baseline.prepare_sessions(inputs, config)
    assert np.isfinite(reference_yaw)
    observations = {"scan_candidates": [], "icp_candidates": []}
    baseline.align_scans(actual_sessions, config, observations)
    baseline.refine_icp(actual_sessions, config, observations)
    for session in actual_sessions:
        assert session.transform.shape == (4, 4)
        assert np.isfinite(session.transform).all()
    result = baseline.run_baseline(inputs, out_dir=tmp_path)
    offset = 0
    for session, icp in zip(result["sessions"], result["session_icp"]):
        rebuilt = baseline.reconstruct_session(session, result["ground_transform"], icp)
        np.testing.assert_array_equal(rebuilt, result["full_points"][offset:offset+len(rebuilt)])
        saved = np.load(tmp_path / "chain" / f"session_{session.index}.npz")
        np.testing.assert_array_equal(saved["raw_points"], session.raw_points)
        assert "source_refs" in saved
        offset += len(rebuilt)
    assert result["report"]["claims"]["absolute_accuracy_evaluated"] is False
    assert (tmp_path / "scan_candidates.jsonl").stat().st_size > 0


def test_invalid_input_and_unknown_parameter_fail_explicitly():
    with pytest.raises(ValueError, match="Unknown station parameter"):
        baseline.configuration({"icp": {"invented_parameter": 1}})
    item = _input()
    item["points"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid points"):
        baseline.run_baseline([item])
    with pytest.raises(ValueError, match="variant"):
        baseline.run_baseline([_input()], variant="enhanced")


def test_solver_realization_replay_freezes_only_actual_plane_draw(monkeypatch):
    item = _input()
    observations = {}
    first, _ = baseline.estimate_ground(item["points"], observations=observations)
    arrays = observations["ground_arrays"]
    def replay(near, cfg):
        np.testing.assert_array_equal(near, arrays["near"])
        return arrays["plane"], arrays["inliers"]
    monkeypatch.setattr(baseline, "fit_ground_plane", replay)
    second, _ = baseline.estimate_ground(item["points"])
    np.testing.assert_array_equal(first, second)


def test_no_search_windows_and_cancellation_are_visible():
    item = _input("左", 1)
    item["points"] = item["points"][:20]
    item["time_s"] = item["time_s"][:20]
    item["intensity"] = item["intensity"][:20]
    with pytest.raises(ValueError, match="No original"):
        baseline.run_baseline([_input(), item])
    with pytest.raises(InterruptedError, match="cancelled"):
        baseline.run_baseline([_input()], cancelled=lambda: True)
