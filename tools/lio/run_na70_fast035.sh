#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
source /home/radar/na70_lio_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1
python3 - <<'PY'
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'/mnt/d/Code/radar/tools/lio')
from run_na70_comparison_frontends import fast
root=Path('/mnt/d/Code/radar/Plan/evidence/slam/20261115-slam-method-comparison')
mount=np.array(json.loads((root.parent/'20261115-imu-quaternion-reconstruction/mount_hypothesis.json').read_text())['T_imu_lidar'])
print(fast(root,Path('/home/radar/na70_lio_ws'),mount,'fast_lio2_035',.35))
PY
