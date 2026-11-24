"""Fit-only freeze, run before any E2a validation or tuning."""
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
from backend.station_baseline import apply_rot_z
from backend.station_enhancements import configuration, scale_basis

out = Path(__file__).parent
started = time.perf_counter()
center = ROOT / "Plan/evidence/slam/20261115-station-r1-center-b1-v1"
chain_path, evaluation_path = center / "chain/session_0.npz", center / "evaluation_indices.npz"
with np.load(chain_path) as chain, np.load(evaluation_path) as evaluation:
    raw, times, yaw = chain["raw_points"], chain["time_s"], chain["deskew_yaw_deg"]
    points = apply_rot_z(raw, yaw)
    result = scale_basis(points, times, evaluation["s0_fit"])
files = [chain_path, evaluation_path, center / "evaluation_contract.json",
         ROOT / "web/backend/station_enhancements.py", ROOT / "web/backend/station_enhancements.yaml", Path(__file__)]
def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
result.update(input_source="REAL_CENTER_SESSION_B1_FROZEN_FIT_ONLY",
              source_hashes={str(path.relative_to(ROOT)): digest(path) for path in files},
              e2a_or_validation_tuning_performed=False)
(out / "scale_basis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
(out / "frozen_config.yaml").write_text(json.dumps(configuration(), indent=2), encoding="utf-8")
(out / "run.json").write_text(json.dumps(dict(command=[sys.executable, str(Path(__file__).relative_to(ROOT))],
    platform=platform.platform(), python=sys.version, elapsed_s=time.perf_counter()-started,
    peak_memory_mb=psutil.Process().memory_info().peak_wset/1024**2,
    memory_scope="entire offline command process Windows peak_wset", status="SCALE_PLAN_FROZEN_BEFORE_E2A"), indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
