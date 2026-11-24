"""The development filter must preserve source references and reject gaps."""
import importlib.util
from pathlib import Path

import numpy as np


path = Path(__file__).resolve().parents[2] / 'tools/rope_body_review_20261116.py'
spec = importlib.util.spec_from_file_location('rope_body_review', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_interior_line_rejects_gaps_and_preserves_refs():
    config = {'direction':[0,1,0], 'bin_m':1., 'min_bin_points':3, 'trim_m':.75, 'radius_m':.20,
              'min_points':10, 'min_frames':2, 'min_original_span_m':3.,
              'min_interior_span_m':1.5, 'min_direction_cos':.8, 'max_gap_m':2.}
    t = np.linspace(0, 10, 101)
    points = np.column_stack((np.zeros(len(t)), t, np.zeros(len(t))))
    refs = np.column_stack((np.arange(len(t)) % 3, np.arange(len(t))))
    result, reason = module.filter_interior(points, refs, config)
    assert reason is None and result['span_m'] < 10
    assert all(point in set(map(tuple, refs)) for point in map(tuple, result['refs']))
    gap = (t < 3) | (t > 7)
    result, reason = module.filter_interior(points[gap], refs[gap], config)
    assert result is None and reason == 'INSUFFICIENT_INTERIOR_COVERAGE'
