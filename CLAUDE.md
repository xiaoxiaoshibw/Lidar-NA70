# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

最新路线决策与重要里程碑文字记录见 `Plan/README.md`；工程/测试/证据纪律见 `Plan/05_开发执行规范.md`。近距硬件/数据下限实测为 **7.488 m（距离码 468）**，外参旋转墙距须 ≥8 m（建议 9–15 m）。

## 项目概况

NA70 双楔镜激光雷达感知与建图系统，**终极应用场景为飞机/航空器机载前视 200 m 外线目标避障感知**（融合总览与 A0–A4 演进路线见 `Plan/NA70_机载200m线目标避障融合总览与路线图.md`）。当前主线（2026-11-06 切换，2026-11-29 全仓融合，详见 `Plan/README.md`）为**细线实时检测、IMM-EKF 强预测与 38 维强语义 + 全视场 2.5D/3D 人体/移动目标跟踪**（统一核心 `packages/na70_core/na70_core/wire/` 与 `semantics/`、`radiometry.py`、`replay.py`，配置 `wire_playground.yaml` v9 与机载开放空域 200 m+ 预设 `wire_airborne_200m.yaml` + `avoidance.py`，三端接入 WebUI `/wire/`、实时 UDP `tools/na70_live_web/`、ROS2 Humble `ROS2/src/na70_wire_tracker/`），并行维护 **1125 多朝向固定站位操场建图与三维表面建模**（`na70_core/station_multiview.py`、`playground_mesh.py`）以及 **NA70＋YESENSE 双流采集与标定工具链**（`na70_core/calibration/`、`capture/`）。动工前先读 `Plan/README.md`、`Plan/NA70_机载200m线目标避障融合总览与路线图.md` 与 `Plan/05_开发执行规范.md`。

已退出近期主线的历史路线（核心后端代码与测试保留，过时计划与截图已清理）：足球门检测与跟踪（`web/backend/goal_detection/`）、无 IMU 点云里程计（`web/backend/mapping.py`，真实操场数据正式配准成功帧为 0）、固定点转台拼接（`web/backend/turntable.py`）、旧射线点带运动检测（`web/backend/motion.py`、`ROS2/src/na70_motion_detector/`；当前 2.5D/3D 全视场人体/动态体感知已独立沉淀在 `na70_core/semantics/`，与细线主线零退化隔离）。

部署目标：Windows 本机负责研发、离线 PCAP 回放与 WebUI 验收；WSL2/ROS2 仅作集成验证；板端实时部署面向 **RK3588 与 Jetson Orin Nano 4GB + ROS2 Humble**。真实 200 m+ 机载导线回波（W1/W2）、W1 点级细线归属、独立测绘与人工逐帧真值、硬件时间同步等级 A（当前 IMU 为主机接收等级 C）、冻结外参 `calibration_frozen.yaml`、真实机载 6-DoF 自运动补偿、避障飞控安全认证与嵌入式真机实时性能均严格保持 `NOT_EVALUATED`。

## 常用命令

需要 Python 3.12（start.ps1 强制校验）、Node.js 22.12+。shell 是 bash（Git Bash on Windows），但项目脚本按 PowerShell/Windows 约定运行。

### WebUI（`web/`，以下命令均在 `web/` 目录下运行）

```powershell
# 一键启动（建 venv、装锁依赖、构建前端、起服务、开浏览器，默认 127.0.0.1:8765）
.\start.ps1                 # 参数：-SkipBuild / -Port / -Python / -NoBrowser；或直接运行仓库根目录 启动WebUI.bat

# 后端测试（decoder/API/mapping/goal_detection/motion/preflight 等）
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m pytest tests\test_goal_accumulation.py -q  # 单文件
.\.venv\Scripts\python.exe -m pytest tests\test_mapping.py::test_synthetic_rigid_transform_is_recovered -q  # 单用例（测试均为模块级函数，无测试类）
.\.venv\Scripts\python.exe tests\benchmark.py                        # 解码吞吐量/内存峰值基准（写 web/test-results/benchmark.json）

# 后端单独跑（已装依赖时；--port 默认 8765、--no-browser）
.\.venv\Scripts\python.exe -m backend.run
```

### 球门离线工具（在仓库根目录，用 web venv 运行）

```powershell
# 全片离线运行：逐帧检测 JSONL + summary 落盘 Plan/evidence/goal-demo/<run>/
.\web\.venv\Scripts\python.exe tools\run_goal_demo_offline.py --pcap radar_capture_data\<路径>.pcap [--capture-id <id>] [--run <名>] [--max-frames N] [--no-roi] [--strategy staged|poles|facade]

# 标注对账评分：命中率/precision/recall、首个命中帧、中心误差、误检清单，产物写 <run>-validation/
.\web\.venv\Scripts\python.exe tools\score_goal_detection.py --run <run目录> --annotations <标注.jsonl> [--capture <id>]
```

旧标注行（无 capture_id）评分时必须显式 `--capture` 指定归属；`--annotations` 可重复，缺省扫描 `Plan/evidence/goal-demo/annotations{,-reviewed}` 与 `web/data/annotations`；评分默认配置 `tools/goal_eval_config.yaml`（可用 `--hit-radius`/`--min-confidence` 覆盖）。`--no-roi` 忽略 `goal_detection.yaml` 的 `webui.demo_roi` 做全图运行（与 `--roi` 互斥）；`--pcap` 可重复以顺序跑多个 PCAP。

### 前端（`web/frontend/`）

```powershell
npm run dev          # Vite dev server（绑定 127.0.0.1），/api 代理到 8765
npm run build        # tsc -b && vite build（类型检查 + 生产构建）
npx playwright install chromium   # 首次
npm run test:e2e     # 需要 8765 后端已在运行；产物在 web/test-results/
```

E2E 用例在 `web/frontend/tests/`，需要 `radar_capture_data/1.pcap`、`2.pcap`。

### ROS2（`ROS2/`，WSL2 Ubuntu 22.04 + Humble，仅用于验证）

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install && source install/setup.bash
ros2 launch na70_motion_detector motion_detector.launch.py
```

`na70_motion_detector` 内单测（在包目录 `ROS2/src/na70_motion_detector/` 下运行）：`python -m unittest discover -s test`。

## 架构

### web/（Windows 本机 WebUI，独立可运行）

- `backend/decoder.py`：NA70 PCAP 解码。协议唯一参考是 `ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp` 与合帧节点 `test_lidar_driver.cpp`。关键事实：1410 字节载荷 = 200 点（每点 7 字节）+ 10 字节尾部（8 字节设备时间 + 2 字节出厂状态）；距离码 ×16 mm、俯仰 ×0.0258°、航向 ×0.0432°；UDP 端口 2368；每 100 个有效包组成一帧（~10 Hz、20000 射线/帧）；初始轴映射按 `install_direction` 取 `(z, -x, -y)`（正向安装）或 `(z, x, y)` + Rx(180°)，再按 `Ry(pitch_offset) × Rz(yaw_offset)` 旋转。
- `backend/goal_detection/`：球门检测/跟踪算法核心（当前主线），仅依赖 numpy/scipy、自身不做 I/O。`pipeline.py` 组装累积器（`accumulation.py`/`buffer.py`）、检测器（`detector.py`）、跟踪器（`tracker.py`，SEARCHING→CANDIDATE→LOCKING→LOCKED→TRACKING→LOST→REACQUIRE 状态机）；三种策略：`staged`（BEV 纯 XY 提议 → 锁定后 FOV 收缩 → FOV 内 z 分析修高度，`bev.py`/`focus.py`/`ground.py`）、`poles`（单帧与叠加云各自全图检测）、`facade`（人工 ROI 内立面测量，G2 实现，`facade.py`）。`observability.py` 记录逐帧 Stage 结果与点可见性掩码；`synthetic.py` 是带真值的确定性合成夹具（改阈值须同步）；`window_annotation.py` 校验窗口真值标注。分层固定：算法核心 / `demo_api.py` / 前端 `DemoApp.tsx`，阈值唯一来源 `backend/goal_detection.yaml`。
- `backend/demo_api.py`：`/api/demo/*` 路由——回放会话（最多 2 个并发；`PUT .../config` 白名单校验后覆盖配置并重算 config_version）、accumulated cloud、stage/溯源/快照等 debug 端点、标注工作台端点（`annotate/cloud|timeline|analyze`）、标注读写（`/api/demo/annotations`，存 `web/data/annotations/`）。标注与评分数据契约见 `docs/GOAL_DEBUG_CONTRACT.md`（标注 v1 / 运行行 v1（兼容 goal-run-v1.1）/ eval-v1），当前架构详见 `docs/GOAL_TRACKING_CURRENT_ARCHITECTURE.md`。
- `backend/mapping.py` + `mapping_jobs.py`：无 IMU 点云里程计 + 体素地图融合的完整实现，经 `POST /api/mapping/jobs` 使用，已非主线，保留用于回放/验收视图与失败证据。任务结果全部落盘 `web/data/<uuid>/mapping/<job_id>/`，服务重启后直接读取不重算；`registration.py` 已被取代，仅供历史合成测试；`registration_se2.py` 是独立的 SE(2) 配准候选实现（配合 `cross_capture.py` 做跨捕获验证）。
- `backend/mapping.yaml` / `goal_detection.yaml`：阈值集中于此。**尽管扩展名是 .yaml，内容是 JSON，用 `json.loads` 解析——不能写注释或 YAML 专有语法**；`config_version` 是配置内容 sha256 前 16 位，随会话/任务/标注记录。**这些数值是可运行基线，不是验收阈值。**
- 前端四个页面（Vite 多入口，React 19 + Three.js + lucide-react）：`index.html` 主回放/验收，`demo.html`（DemoApp：球门 Demo、实时标注对比、跟随镜头），`annotate.html`（AnnotateApp 标注工作台），`wire.html`（W1 原始回波工作台）。无路由库、仅 HTTP 轮询、无 WebSocket。
- 其他保留模块：`sweeps.py`（逐 sweep 组装，里程计生产扫描模型）、`turntable.py`+`turntable.yaml`+`turntable_jobs.py`（转台路线及持久化任务，`POST /api/mapping/turntable/jobs`）、`thin_wire.py`+`thin_wire_plot.py`+`wire_scene.py`（细线 W1 证据）、`motion.py`+`bands.py`+`spatial.py`（历史运动分析：射线历史、距离众数背景、4D 体素化加权 DBSCAN、点带判别；点带数 ≠ 人数，点带长度 ≠ 人体尺寸）、`preflight.py`+`preflight.yaml`（采集预检工作台）、`capture_validation.py`/`geometry_validation.py`/`temporal_yaw.py`（证据与校验）。
- `backend/app.py`：FastAPI 入口，**只绑定 127.0.0.1**（单用户本地服务，无认证）；独立启动入口是 `backend/run.py`。帧二进制格式 v1 见 `web/README.md`。
- 缓存目录 `web/data/<uuid>/`（可由 `NA70_DATA_DIR` 重定向）仅由本应用管理，已导入的捕获视为不可变。`radar_capture_data/` 存放录制，PCAP 不入 Git。

### ROS2/

- `double_wedge_driver/`：C++17 NA70 驱动、消息、launch、RViz 配置——是解码协议的权威参考（另有毫米波串口节点 `inno_device_radar_node.cpp`）。
- `na70_motion_detector/`：Python 算法核心（`motion_core.py`，仅 numpy + 标准库）与 ROS2 封装（`motion_detector_node.py`）分离，核心可离线单测。
- 工作区附属：`ROS2/config/`（CycloneDDS/QoS 配置）、`ROS2/scripts/`（DDS/E2E 探针脚本）。

### Plan/ 与证据纪律

- 先读 `Plan/README.md`（当前主线与浓缩里程碑记录）及 `Plan/NA70_机载200m线目标避障融合总览与路线图.md`。有效执行计划：`NA70_机载200m线目标避障融合总览与路线图.md`、`NA70_细线识别统一开发计划_20261116.md`、`细线回波验证与逐级开发计划.md`、`NA70_算法全面优化_预测与强语义开发计划_20261128.md`、`NA70_全视场移动物体标记与语义分类开发计划_20261128.md`、`NA70_人体识别3D_25D持续优化与交付计划.md`、`NA70_YESENSE_标定AI执行计划.md`、`NA70_YESENSE_用户采集卡.md`、`NA70_Jetson采集网络部署记录.md`、`NA70_雷达IMU_SLAM开发计划.md`。
- `05_开发执行规范.md` 对所有工作生效：保留无关的工作区改动、阈值进 YAML 不硬编码、证据诚实标记（SYNTHETIC/WSL2、失败事实保留）。
- `Plan/evidence/` 保留各阶段文字 `REPORT.md` 与结构化指标/配置（历史截图、视频、HTML、点云与压缩包已于 2026-11-27 清理）；严格区分「已运行」「已输出」「指标达标」「阶段通过」，测试失败必须保留失败事实。

## 代码与提交约定

- Python 四空格、snake_case；TS 两空格、camelCase；C++ 随周边风格。无 formatter/linter 配置。
- 所有检测/配准阈值进 YAML，不硬编码；PointCloud2 字段按名称和 datatype 查找，不假定固定 offset；保留 header stamp、frame_id、intensity 与点索引对应。
- 空输入、NaN/Inf、乱序时间、参数非法必须有明确处理。
- 提交信息用简洁中文动作总结（如「实现十帧点云缓存与叠加」「更新球门叠加全片验收证据」）。
- PCAP、缓存、构建产物不入库；保留 `web/requirements.lock` 与 `web/frontend/package-lock.json`。
- 根目录 `AGENTS.md` 是内容重叠的英文版仓库指南；修改结构/约定/主线状态时两份同步更新。
