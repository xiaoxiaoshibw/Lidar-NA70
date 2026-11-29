# Repository Guidelines

## Project Structure & Module Organization

- `packages/na70_core/`: pure Python source-preserving observation contract, shared NA70 angular transform, bounded causal packet windows (`windows.py`), radiometric normalization (`radiometry.py`), zero-copy `mmap` `.na70bin` replay (`replay.py`), the wire perception/tracking/IMM-EKF/avoidance-advisory pipeline (`wire/`), SE(2)-invariant 30D/38D pure-NumPy GBDT semantics & 2.5D/3D moving-object/human tracker (`semantics/`), multi-heading fixed-station mapping & 3D mesh modeling (`station_multiview.py`, `playground_mesh.py`), NA70+IMU calibration math (`calibration/`), dual-stream capture (`capture/`), pose-driven scene assembler (`scene.py`), packet-time LIO scan packager (`lio_scans.py`), and map quality checks (`map_quality.py`); `web/backend/decoder.py` remains the sole classic PCAP parser (uint16 range code ×16 mm, up to 1,048.56 m). Wire configs: `na70_core/wire_default.yaml`, `na70_core/wire_playground.yaml` (v9 ground baseline), and `na70_core/wire_airborne_200m.yaml` (v9 open-air 200 m+ airborne preset).
- `ROS2/src/double_wedge_driver/`: C++17 NA70 driver, messages, launch files, and RViz configuration.
- `ROS2/src/na70_wire_tracker/`: ROS2 Humble real-time wire & 3D moving-object tracker node (with 4D intensity pass-through and MarkerArray visualization).
- `ROS2/src/na70_motion_detector/`: historical Python algorithm core, ROS2 wrappers, YAML configuration, and `test/` unit tests.
- `web/backend/`: Python PCAP decoder and FastAPI backend (`wire_api.py`, `wire_playground_api.py`, `station_multiview_api.py`, …); `web/frontend/`: React + TypeScript + Vite + Three.js multi-entry pages (no client router, HTTP polling only, no WebSocket). Tests reside in `web/tests/` and `web/frontend/tests/`.
- `web/backend/wire_api.py` & `wire_playground_api.py`: W1 raw-return diagnostic jobs and real-time playground/wire replay APIs; `web/frontend/src/wire/`: the `/wire/` workbench (3D wire + 3D human/moving-object boxes). W3 is available via `tools/run_wire_w3_offline.py`; real 200 m+ airborne/HV-line echoes and attribution stay `NOT_EVALUATED` until independent reviewed ground truth exists.
- `web/backend/goal_detection/`: historical goal (球门) detection/tracking pipeline package (`bev.py`, `detector.py`, `tracker.py`, `accumulation.py`, `observability.py`, …), configured by `goal_detection.yaml`; `demo_api.py` exposes the Inspector/debug API. `turntable.py` implements the fixed-point turntable stitching route; `mapping.py` is the historical odometry + voxel-map chain (kept, no longer the mainline).
- `docs/`: architecture, calibration/capture workflow, reproducibility, and debug contracts.
- `tools/`: replay, evaluation, training, rendering, and UDP live (`tools/na70_live_web/`) utilities. `radar_capture_data/` holds recordings; PCAPs and raw captures (`20261116/`, `1125/`) are excluded from Git.
- `Plan/`: active plans, acceptance rules, and concise milestone log. Read `Plan/README.md` and `Plan/NA70_机载200m线目标避障融合总览与路线图.md` first. Active plans: `NA70_机载200m线目标避障融合总览与路线图.md`, `NA70_细线识别统一开发计划_20261116.md`, `细线回波验证与逐级开发计划.md`, `NA70_算法全面优化_预测与强语义开发计划_20261128.md`, `NA70_全视场移动物体标记与语义分类开发计划_20261128.md`, `NA70_人体识别3D_25D持续优化与交付计划.md`, `NA70_YESENSE_标定AI执行计划.md`, `NA70_YESENSE_用户采集卡.md`, `NA70_Jetson采集网络部署记录.md`, `NA70_雷达IMU_SLAM开发计划.md`. `05_开发执行规范.md` applies to all work; preserve unrelated working-tree edits. `Plan/evidence/` retains text `REPORT.md`, structured metrics/configs, and compact preview PNGs.

## Current Mainline & Environment

- **Ultimate Mission (2026-11-29 consolidated)**: **airborne (aircraft) forward-looking 200 m+ wire obstacle-avoidance perception** (detecting, fitting, and tracking overhead wires beyond 200 m with conservative clearance/TTC advisory telemetry via `wire_airborne_200m.yaml`, `PlaygroundWireEngine.seed_open_air_background()`, and `na70_core/wire/avoidance.py`; strictly `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`).
- **2026-11-29 latest mainline** (see `Plan/README.md` for full milestone log): **real-time thin-wire detection, 3-model IMM-EKF prediction & 38D SE(2)-invariant semantics + 2.5D/3D human/moving-object tracking** (`packages/na70_core/na70_core/wire/` & `semantics/`, `wire_playground.yaml` v9, `wire_airborne_200m.yaml`, `radiometry.py`, `replay.py`, WebUI `/wire/`, UDP live `tools/na70_live_web/`, ROS2 `ROS2/src/na70_wire_tracker/`) alongside **1125 multi-heading fixed-station playground mapping & 3D mesh modeling** (`station_multiview.py`, `playground_mesh.py`, `StationMultiviewPanel.tsx`) and **NA70+IMU calibration/capture** (`calibration/`, `capture/`, `lio_scans.py`, `map_quality.py`). Near-range floor audit: **closest valid return is 7.488 m (distance code 468; codes 1–467 never appear)** — extrinsic ROT wall must be **≥8 m (9–15 m preferred)**.
- **Strictly `NOT_EVALUATED`**: real 200 m+ airborne/HV-line wire echoes (W1/W2), W1 point-level wire attribution, independent survey & human-reviewed frame ground truth, hardware time sync Grade A (current YESENSE IMU is host-receive Grade C), B1–B5 frozen extrinsics `calibration_frozen.yaml`, real airborne 6-DoF ego-motion compensation, flight-control obstacle-avoidance safety certification, and embedded board real-time acceptance (Jetson Orin Nano 4GB / RK3588).

- Active development is Windows-local offline PCAP analysis + WebUI acceptance, targeting embedded real-time playback/deployment on RK3588 and Jetson Orin Nano/Humble. WSL2/ROS2 is integration validation only.
- Legacy ray-band motion detection (`web/backend/motion.py`, `ROS2/src/na70_motion_detector/`) and pure no-IMU point-cloud odometry (`web/backend/mapping.py`) are historical routes kept as evidence — do not resume them as mainline without a new plan decision in `Plan/`. (Current 2.5D/3D foreground object/human tracking lives strictly inside `na70_core/semantics/` as a zero-regression downstream consumer of `PlaygroundWireEngine`.)
- The shell here is Git Bash on Windows, but project scripts (`start.ps1`, `启动WebUI.bat`) follow PowerShell conventions — run them from PowerShell.

## Build, Test, and Development Commands

Requires Python 3.12 and Node.js 22.12+.

From `web/` in PowerShell:

- `.\start.ps1`: create the virtual environment, install locked dependencies, build, and launch the application.
- `.\.venv\Scripts\python.exe -m pytest tests -q`: run decoder and API tests.
- `.\.venv\Scripts\python.exe tests\benchmark.py`: benchmark playback processing.

From `web/frontend/`:

- `npm run dev`: start Vite with the API proxy targeting port 8765.
- `npm run build`: type-check TypeScript and build production assets.
- `npx playwright install chromium`, then `npm run test:e2e`: run browser tests; backend must run on port 8765.

From `ROS2/` in a Humble shell, run `source /opt/ros/humble/setup.bash`, `colcon build --symlink-install`, then `source install/setup.bash`. Launch detection with `ros2 launch na70_motion_detector motion_detector.launch.py`.

## Coding Style & Naming Conventions

Use four-space Python indentation, snake_case functions/modules, and PascalCase classes. TypeScript uses two spaces, camelCase functions, and PascalCase components. Match surrounding C++ style. No dedicated formatter or linter configuration is present.

Keep algorithms independent of ROS2 wrappers and detection thresholds in YAML. Preserve timestamps, coordinate frames, intensity, and point correspondence. Use the ROS2 driver (`ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp` and `test_lidar_driver.cpp`) as the sole decoding reference: classic PCAP payload is 1410 bytes = 200 points + 10-byte tail; 100 valid packets form one frame (~10 Hz, 20000 rays/frame); distance code ×16 mm, pitch code ×0.0258°, azimuth code ×0.0432°.

## Testing Guidelines

Use pytest for Web API/decoder tests, unittest for motion-core tests, and Playwright for UI tests. Name Python tests `test_*.py` and browser tests `*.spec.ts`. From the motion-detector package directory, run `python -m unittest discover -s test` with NumPy installed.

No coverage threshold is configured. Cover changed behavior and malformed inputs. Browser tests require captures, including `1.pcap` and `2.pcap`. Label synthetic evidence `SYNTHETIC`; final performance acceptance requires Jetson Orin Nano/Humble. WSL2 Ubuntu 22.04/Humble validates integration only.

## Commit & Pull Request Guidelines

Use concise Chinese action summaries, matching existing commits. PRs should describe behavior changes, related tasks, validation commands/environments, and UI screenshots when relevant. Update affected planning and validation documents. Keep credentials, PCAPs, caches, and build outputs out of commits; retain dependency lockfiles. Keep the unauthenticated Web service bound to localhost.
