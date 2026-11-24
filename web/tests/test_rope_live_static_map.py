"""Unit tests for the online static map used by the single-line rope tracker."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "rope_live_track_20261116.py"
spec = importlib.util.spec_from_file_location("rope_live_track_20261116", TOOL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

StaticMap = module.StaticMap
corridor_protect = module.corridor_protect


def _args():
    return argparse.Namespace(radial_gate_min=0.8, radial_gate_per_m=0.03,
                              vertical_gate=0.45)


def test_static_cell_requires_both_hits_and_frame_span():
    sm = StaticMap(cell_m=0.30, min_hits=12, min_span_frames=10)
    p = np.array([[50.0, -8.0, 10.0]])
    protect = np.array([False])
    for frame in range(11):
        sm.observe(p, frame, protect)
    assert not sm.static_cells
    sm.observe(p, 11, protect)
    assert sm.static_cells
    assert len(sm.suppress(p, protect)) == 0


def test_protected_line_cell_is_never_learned_as_background():
    sm = StaticMap(cell_m=0.30, min_hits=4, min_span_frames=3)
    p = np.array([[50.0, -8.0, 10.0]])
    protect = np.array([True])
    sm.mark_protected(p, protect)
    for frame in range(20):
        sm.observe(p, frame, protect)
    assert len(sm.suppress(p, protect)) == 1
    assert len(sm.suppress(p, np.array([True]))) == 1


def test_late_pole_is_suppressed_while_line_corridor_survives():
    sm = StaticMap(cell_m=0.30, min_hits=8, min_span_frames=6)
    line = np.array([[50.0, -8.0, 10.0], [55.0, -8.0, 10.0]])
    pole = np.array([[58.0, -14.0, 6.0]])
    line_protect = np.array([True, True])
    pole_protect = np.array([False])
    sm.mark_protected(line, line_protect)
    for frame in range(20):
        sm.observe(line, frame, line_protect)
        sm.observe(pole, frame, pole_protect)
    left = sm.suppress(np.vstack([line, pole]),
                       np.array([True, True, False]))
    assert len(left) == 2


def test_corridor_protect_widens_around_a_recent_line():
    a = {"s_m": 50.0, "v_m": 10.0, "t_m": 0.0, "range_m": 50.0, "span_m": 6.0}
    inside = a["s_m"] * module.RADIAL + a["v_m"] * module.VERTICAL \
        + a["t_m"] * module.DIRECTION
    outside = (a["s_m"] + 20.0) * module.RADIAL + a["v_m"] * module.VERTICAL
    mask = corridor_protect(np.vstack([inside, outside]), [a], _args())
    assert mask[0] and not mask[1]
