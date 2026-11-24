"""Small checks for the exploratory track's missing-data semantics."""
import importlib.util
from pathlib import Path

import numpy as np

path = Path(__file__).resolve().parents[2] / "tools" / "rope_fixed_probe_20261116.py"
spec = importlib.util.spec_from_file_location("rope_fixed_probe", path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_track_missing_and_jump():
    cfg = {"track_max_step_m": 2, "track_max_gap_windows": 1}
    fit = {"center_m": [1, 2, 3], "endpoints_m": [[0, 0, 0], [1, 1, 1]]}
    current, missed = probe.track_window(fit, None, 0, cfg)
    assert current["status"] == "CANDIDATE_CURRENT"
    held, missed = probe.track_window(None, current, missed, cfg)
    assert held["status"] == "HELD_STALE_NO_CURRENT_SUPPORT"
    assert probe.track_window(None, held, missed, cfg) == (None, 0)
    distant = {**fit, "center_m": [50, 2, 3]}
    held, _ = probe.track_window(distant, current, 0, cfg)
    assert held["status"] == "HELD_STALE_NO_CURRENT_SUPPORT"
    assert probe.candidate(np.empty((0, 3)), np.empty((0, 2)), cfg) is None
