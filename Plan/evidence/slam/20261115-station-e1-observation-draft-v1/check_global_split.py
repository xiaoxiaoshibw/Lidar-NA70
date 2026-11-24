"""SYNTHETIC negative-coordinate/tile/time split audit; no field accuracy claim."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "web"))
from backend.station_evaluation import freeze_evaluation
from backend.station_inputs import sha256

out = Path(__file__).parent / "global_tile_synthetic"
out.mkdir(exist_ok=False)
epsilon = 1e-7
coordinates = np.array([-42, -40, -38-epsilon, -38, -22, -22+epsilon, -20,
                        -18-epsilon, -18, -2, -2+epsilon, 0, 2-epsilon, 2,
                        18, 18+epsilon, 20, 22-epsilon, 22, 38, 42, 58])
times = np.array([0, 4-epsilon, 4, 8-epsilon, 8, 12-epsilon, 12])
x, t = np.meshgrid(coordinates, times)
world = np.column_stack((x.ravel(), np.full(x.size, 8.), np.zeros(x.size)))
t = t.ravel()
raw_a, raw_b = world.copy(), world[:, [1, 0, 2]].copy()
raw_b[:, 0] *= -1
sessions = [SimpleNamespace(index=0, name="synthetic_a", raw_points=raw_a, time_s=t),
            SimpleNamespace(index=1, name="synthetic_b_rotated_raw", raw_points=raw_b, time_s=t)]
arrays, manifest = freeze_evaluation(sessions, out, budget=10000,
                                     world_points={0: world, 1: world}, display=np.eye(4))
tiles = np.floor(world[:, :2]/20).astype(int)
region = (tiles[:, 0]+2*tiles[:, 1]) % 3
offset = world[:, :2]-tiles*20
buffered = np.all((offset >= 2) & (offset <= 18), axis=1)
block = np.floor(t/4).astype(int)
expected_fit = np.flatnonzero((block%3 != 2) & (region != 2) & buffered)
expected_validation = np.flatnonzero((block%3 == 2) & (region == 2) & buffered)
for index in (0, 1):
    np.testing.assert_array_equal(arrays[f"s{index}_fit"], expected_fit)
    np.testing.assert_array_equal(arrays[f"s{index}_validation"], expected_validation)
assert not np.intersect1d(expected_fit, expected_validation).size
fit_tiles = {tuple(value) for value in tiles[expected_fit]}
val_tiles = {tuple(value) for value in tiles[expected_validation]}
assert not fit_tiles.intersection(val_tiles)
report = dict(kind="SYNTHETIC", status="PASSED", point_count_per_session=len(t),
    fit_count=len(expected_fit), validation_count=len(expected_validation),
    cases=["negative coordinates and exact tile boundaries", "2m and18m buffer endpoints ±epsilon",
           "4s time-block endpoints ±epsilon", "different raw orientation same world region",
           "no world tile assigned to fit and validation across sessions"],
    source_sha256=sha256(ROOT / "web/backend/station_evaluation.py"),
    absolute_accuracy="NOT_EVALUATED")
(out / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
