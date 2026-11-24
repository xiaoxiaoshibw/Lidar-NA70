#!/usr/bin/env bash
set -eo pipefail
ws=/home/radar/na70_comparison_ws
root=/mnt/d/Code/radar
source /opt/ros/humble/setup.bash
source /home/radar/na70_lio_ws/install/setup.bash
python3 - <<'PY'
from pathlib import Path
p=Path('/home/radar/na70_comparison_ws/src/point_lio/CMakeLists.txt')
s=p.read_text()
if 'find_package(glog REQUIRED)' not in s:
    s=s.replace('find_package(OpenMP QUIET)','find_package(OpenMP QUIET)\nfind_package(glog REQUIRED)')
    s=s.replace('target_link_libraries(pointlio_mapping ${PCL_LIBRARIES} ${PYTHON_LIBRARIES})',
                'target_link_libraries(pointlio_mapping ${PCL_LIBRARIES} ${PYTHON_LIBRARIES} glog::glog)')
    p.write_text(s)
PY
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2
cd "$ws"
colcon build --packages-select point_lio traversability_msgs voxel_slam \
  --symlink-install --executor sequential --parallel-workers 2 \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
