# `na70_wire_tracker` (ROS2 Humble)

ROS2 Humble thin wrapper around the single unified causal core `packages/na70_core/na70_core/wire/` (`PlaygroundWireEngine`). Zero algorithm logic is duplicated here.

## Topics & Services

- **Subscribed**:
  - `/livox_data` (`double_wedge_driver/msg/CustomMsg`, default `input_mode: "custom_msg"`, extracts per-point `offset_time` for packet-level deskew), OR
  - `/na70/points` (`sensor_msgs/msg/PointCloud2`, when `input_mode: "pointcloud2"`).
- **Published**:
  - `/na70_wire/status_json` (`std_msgs/msg/String`): full causal JSON status row (`status`, `transition`, `tracks`, `active_track_count`, `deskew_*`, `sag_amplitude_m`, `ego_motion_status`, `identity_status: "NOT_EVALUATED"`, `processing_ms`).
  - `/na70_wire/markers` (`visualization_msgs/msg/MarkerArray`): 3D RViz2 markers (primary & secondary wire segments, 3D boxes, next-step velocity forecast, stripped holder spheres, HUD text, and `DELETEALL` on `LOST`/`NO_TARGET`).
- **Service**:
  - `/na70_wire/reset_background` (`std_srvs/srv/Trigger`): resets online background & multi-track state.

## Build & Launch (ROS2 Humble)

```bash
cd ROS2
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select double_wedge_driver na70_wire_tracker
source install/setup.bash
ros2 launch na70_wire_tracker wire_tracker.launch.py
```

> Boundary: WSL2 Ubuntu 22.04 / ROS2 Humble verifies build and pub/sub integration only (`WSL2_HUMBLE_INTEGRATION_ONLY`). Final real-time performance acceptance requires Jetson Orin Nano / Humble real hardware (`NOT_EVALUATED`).
