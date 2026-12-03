# NA70 当前开发计划与里程碑文字记录

> 本文档浓缩记录 NA70 激光雷达项目的当前主线、路线决策、重要步骤结果与未验收边界。各阶段细节报告保留在 `Plan/evidence/**/REPORT.md`（截图、视频、HTML 回放、点云与压缩包已于 2026-11-27 清理，文字报告与结构化指标保留）。

## 当前主线与硬边界

- **终极应用场景定位**：**飞机 / 航空器机载前视激光雷达 200 m 外线目标避障感知**（及早发现、拟合、跟踪架空导线/细线并输出保守净距与 TTC 感知告警；融合总览与 A0–A4 演进路线见 [NA70_机载200m线目标避障融合总览与路线图.md](NA70_机载200m线目标避障融合总览与路线图.md)）。
- **当前算法与工程主线（2026-11-06 起持续演进）**：NA70 **细线实时检测、IMM 强预测与全视场 2.5D/3D 感知跟踪**（统一核心 `packages/na70_core/na70_core/wire/` + 开放空域 200 m+ 预设 `wire_airborne_200m.yaml` & `avoidance.py` + 强语义/3D 人体模块 `na70_core/semantics/` + 辐射归一化 `na70_core/radiometry.py` + mmap 回放 `na70_core/replay.py`，地面操场主配置 `wire_playground.yaml` v9；三端交付：WebUI `/wire/`、本机 UDP 2368 `tools/na70_live_web/`、ROS2 Humble `ROS2/src/na70_wire_tracker/`）。
- **并行支撑路线**：
  1. **固定站位操场多朝向点云拼接与三维网格建模**（`na70_core/station_multiview.py`、`na70_core/playground_mesh.py`、`tools/build_na70_seven_heading_map.py`、`tools/build_na70_playground_model.py`，WebUI 接入 `station_multiview_api.py` 与 `StationMultiviewPanel.tsx`）。
  2. **NA70 + YESENSE IMU 双流采集与标定工具链**（`na70_core/capture/`、`na70_core/calibration/`、`na70_core/lio_scans.py`、`tools/na70_qt_capture.py`、`开始外参采集.bat` / `开始全量标定采集.bat`）。
- **严格保持 `NOT_EVALUATED` 的边界**：真实 200 m+ 机载/高压线回波（W1/W2）、W1 真实点级细线归属、独立测绘与人工逐帧真值精度、硬件时间同步（当前 IMU 仍为主机接收时间等级 C）、B1–B5 现场冻结外参 `calibration_frozen.yaml`、真实机载 6-DoF 高速自运动补偿、避障飞控安全认证、以及 Jetson Orin Nano 4GB / RK3588 嵌入式真机实时性能验收。
- **关键硬件约束（实测确认）**：
  - 协议唯一参考：`ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp`（1410 字节 = 200 点 + 10 字节尾，100 包 = 1 帧 ~10 Hz；uint16 距离码 ×16 mm，协议支持至 1,048.56 m；俯仰 ×0.0258°、航向 ×0.0432°；实测 pitch FOV `34.959°`）。
  - **近距硬件/数据下限**：四段独立 PCAP 实测最近有效回波一致为 **`7.488 m`（距离码 468，码 1–467 从不出现）**；外参旋转标定墙距须 **≥8 m（建议 9–15 m）**。

## 有效文档入口

| 类别 | 文件 | 用途 |
|---|---|---|
| 执行规范 | [05_开发执行规范.md](05_开发执行规范.md) | 代码分层、YAML 阈值、测试层级与诚实证据规则 |
| 机载总体计划 | [NA70_机载200m避障系统总体开发计划.md](NA70_机载200m避障系统总体开发计划.md)、[NA70_机载200m线目标避障融合总览与路线图.md](NA70_机载200m线目标避障融合总览与路线图.md)、[NA70_软件全栈深度优化计划_20261130.md](NA70_软件全栈深度优化计划_20261130.md) | 机载 200 m+ 避障系统总体架构、误差预算、Stage 0–5 路线图、G1–G5 与 S0–S5 软件全栈深度优化验收 |
| 细线主线 | [NA70_细线识别统一开发计划_20261116.md](NA70_细线识别统一开发计划_20261116.md)、[细线回波验证与逐级开发计划.md](细线回波验证与逐级开发计划.md)、[NA70_算法全面优化_预测与强语义开发计划_20261128.md](NA70_算法全面优化_预测与强语义开发计划_20261128.md)、[NA70_全视场移动物体标记与语义分类开发计划_20261128.md](NA70_全视场移动物体标记与语义分类开发计划_20261128.md)、[NA70_人体识别3D_25D持续优化与交付计划.md](NA70_人体识别3D_25D持续优化与交付计划.md)、[NA70_动态目标与细线全量交互展示优化计划_20261129.md](NA70_动态目标与细线全量交互展示优化计划_20261129.md) | P0–P6 / W1–W5 / M0–M4、全视场 2.5D/3D 人体感知交付与 `/wire/` 全量交互展示工作台计划 |
| 标定与采集 | [NA70_YESENSE_标定AI执行计划.md](NA70_YESENSE_标定AI执行计划.md)、[NA70_YESENSE_用户采集卡.md](NA70_YESENSE_用户采集卡.md)、[NA70_Jetson采集网络部署记录.md](NA70_Jetson采集网络部署记录.md) | 双流采集、六面/平面外参求解、Jetson 双网配置 |
| 移动 SLAM | [NA70_雷达IMU_SLAM开发计划.md](NA70_雷达IMU_SLAM开发计划.md) | NA70 + IMU LIO 路线与门禁 |
| 架构与用法 | [docs/ALGORITHM_PROGRESS.md](../docs/ALGORITHM_PROGRESS.md)、[docs/NA70_CALIBRATION_WORKFLOW.md](../docs/NA70_CALIBRATION_WORKFLOW.md)、[docs/NA70_QT_CAPTURE.md](../docs/NA70_QT_CAPTURE.md)、[docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md) | 模块索引、工具链与复现说明 |

---

## 重要步骤文字记录（按时间倒序）

### 2026-12-02 · P0/P1 定向安全与实采收口优化闭环（Codex CLI 决策落地，发布级 7/7 门禁全过）

- **P0 避障安全边界与发布级门禁升级（`5271ca2`、`e5faf06`、`9668348`）**：
  - 冻结 S0–S5 基线并完成独立干净 worktree 复验；
  - `wire/avoidance.py` 补齐 CPA 告警降级几何分类与运动假设守门：强制 `OVERHEAD_FLYOVER` 满足 `flyover_min_vertical_clearance_m`，严禁对下穿（`UNDERPASS`）、未建模非偏航俯仰/滚转角速率、转弯圆弧截断、超可信前瞻时域（`> 8.0 s`）或缺失/不可信速度执行安全降级，引入随时间增长的 IMM 包络 $R_{\text{eff}}(\tau)$ 并对齐单/多线 API；
  - 修复 `wire/ground.py` CZM `< 250` 点在 `R_lvl` 旋平前误用未旋平 X 跨度早退缺陷，以及 `wire/imm_predictor.py` `id(cfg)` 全局缓存键复用隐患；
  - `tools/run_full_software_gate.py` 拆分为 `--profile release`（锁定 3 段实采 PCAP 220 帧稳态 + 逐帧黄金指纹 `real_pcap_220f_baseline.json` + 4 桶耗时统计）与 `--profile smoke`（35 帧），修正缺失数据/库时 `SKIPPED` 严禁计入 `PASS` 且在 `release` 模式下阻断发布通过（新增 `test_software_gate_contract.py` 2/2）。
- **P1 启动尖峰消除、稳态热点提速、1125 实采 A/B 与 ROS2 契约（`454f39c`、`4c6f4ff`、`924450a`、`d77db27`、`1aae51d`、`cc6ceed`）**：
  - **启动尖峰消除**：预热期分块摊平 3×3×3 背景膨胀、移除冗余邻接构建、向量化 `finalize_bootstrap` 与地面去重，并在 `na70_kernels.cpp` 新增 C++17 线性排序膨胀/归并核；实采 1125 S2 连续 5 次运行第 50 帧 `f49_finalize` 由 `172–211 ms` 降至 **`cpp` `61.9–65.5 ms`（中位 `63.59 ms`）/ `numpy` `94.9–96.3 ms`（中位 `95.05 ms`）**，5/5 全部 `< 100 ms` 且 220 帧实采 3/3 黄金指纹 100% 比特一致；
  - **稳态热点与原生后端**：消除原生体素背景过滤每帧 50.3 MB/170f 拷贝并增加 `< 4096` 点 NumPy 回退；IMM 只读预测标量闭式化 + 零临时分配 3×3 协方差混合（`s2+s4+s12` 累计耗时 `-62.7%`）；CZM 旋平后严格径向早退 + `bincount`/`np.partition` 替代全局排序；12 场景机载 200 m+ SIL（`SYNTHETIC`）19/19 全过，单线程总体 P95 由 `18.532 ms` 降至 **`7.330 ms`**（最慢 `s4` **`9.124 ms`**，因果 `0/282`）；
  - **1125 真实 A/B（`RELATIVE_CONSISTENCY_ONLY_NO_SURVEYED_GT`）**：7 方向固定站 PCAP 下 S1.1 树冠球度降权开启使 3-cycle 闭环最大误差降至 **`0.0256°`**（`-61.0%`），稳定非树冠刚体重叠前 5 对均值保持 `0.1376 m` 零回退（`S5-S6 最右` 仍为 `DEGRADED`）；4.84M 操场点云下 S1.2 `_voxel_skin_mesh` 实采全云提速 `1.24×` 且拓扑 100% 比特一致，护栏细化使外圈点云-网格一致性 **`p50 0.4139 → 0.3761 m`、`p95 1.0973 → 0.8794 m`（`-19.9%`）、`within_0.40m 47.17% → 55.86%`**；
  - **ROS2 契约**：`na70_wire_tracker/bridge.py` 补齐 `FLOAT32`/`FLOAT64` 与 `row_step` 填充支持及非法布局拒收，`wire_tracker.launch.py` 暴露 `input_mode`/`input_topic`，同源三通道 SE(3) 去畸变等价验证通过（Windows **10/10** + WSL2 Humble **10/10**，`WSL2_HUMBLE_X86_64`）。
- **发布级全量门禁与纯软件止损**：`tools/run_full_software_gate.py --profile release --with-wsl2` 达成 **`PASS=7 / FAIL=0 / SKIP=0`**（`256.386 s`：`pytest` **816 passed**、`wire_playground.yaml` SHA-256 `8e6e246b121d...` 精确一致）。详见 [Plan/evidence/software-opt-20261202/REPORT.md](evidence/software-opt-20261202/REPORT.md)。纯软件优化至此止损，后续转入真实 200 m+ 外场采集与 RK3588 / Jetson Orin Nano 真机测试（仍严格 `NOT_EVALUATED`）。

### 2026-11-30 · NA70 软件全栈深度优化完整闭环（Stage S0 → S5，全栈 7/7 守门通过）

- **S0 机载 200 m+ 算法深水区（`SYNTHETIC` / `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`）**：
  - `wire/ground.py` 矢量化 RANSAC 并新增 INS 重力对齐同心环×方位扇区 `ConcentricZoneGroundModel`（`wire_airborne_200m.yaml` 开启、`wire_playground.yaml` 默认 `czm_enabled: false` 零影响），过滤斜坡/山脊同时零误删悬空导线；
  - `wire/fitting.py` 新增两步宽竖向走廊重收与曲线正交残差校验 `fit_two_stage_catenary_corridor`：SIL S5（4.5 m 真值垂度）拟合垂度由 `2.904 m` 提升至 **`4.209 m`** 且 3D 最近点误差 **`0.0763 m`**（`< 0.12 m`，vs 直线弦 `1.4832 m`），S4 杂波悬链线有效触发率 **`100%`（19/19）**，S2 3.5 m 三相线 **3 轨零串扰**；
  - `wire/avoidance.py` 在保持旧字段 100% 兼容基础上新增 3D 航迹 CPA/TCPA、转弯圆弧冲突与飞越净距（`cpa_miss_distance_m`、`conservative_cpa_clearance_m`、`tcpa_s`、`flyover_vertical_clearance_m`、`conflict_geometry`），联动更新 WebUI `/wire/`（`AirborneAvoidanceReplay.tsx`）与 ROS2 `/na70_wire/avoidance_advisory_json`；
  - `wire/airborne_sim.py` 与 `tools/eval_airborne_200m_sim.py` 扩充 S9–S12 极限 SIL 矩阵：**19/19 硬门禁全过**（S10 35 m 飞越 `0` 次 `WARNING` 误报、S11 `12°/s` 转弯切入及时预警、S12 双层交叉并发 `2` 轨零串扰、前缀因果 **`0/282` 违例**、单线程 P95 总体 **`18.532 ms`** / 最慢 **`21.541 ms < 25 ms`**）。
- **S1 M3 建图 / 网格 / IMU 收尾**：
  - `station_multiview.py` 新增 GICP 局部球度树冠降权（合成树冠摆动旋转误差 `0.0193° → 0.0059°`）与云台偏心杆臂约束开关（入 `station_multiview.yaml`）；
  - `playground_mesh.py` 将 `_voxel_skin_mesh` 升级为 O(N) 位栅格 + `np.searchsorted` 全矢量化（50,882 体素 `49.5 ms → 5.49 ms`，**`9.02×` 提速**且拓扑 100% 比特等价）并细化护栏薄板；
  - `calibration/imu.py` & `lio_scans.py` 新增严格因果 53.5 Hz 二阶陷波（衰减 **`201.11 dB`**、2 Hz 失真 **`0.004%`**）与主机时间单调凸包去抖（降抖 **`98.06%`**、因果 0 违例，强制标 `SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC` 并经单测验证被 P6 Grade-A 门禁拒收）。
- **S2 嵌入式加速（`WSL2_HUMBLE_X86_64` + 零依赖 C++17 `ctypes`）**：
  - `double_wedge_driver` 新增可选紧致 20 B/点 `sensor_msgs/PointCloud2` 发布，`na70_wire_tracker` 新增 `input_mode="scan_bundle"` 矢量化解包（20k 点解包：`CustomMsg` `15.35 ms` → `PointCloud2` **`1.65 ms`（`9.32×`）** / `LidarScanBundle` **`6.37 ms`（`2.41×`）**），WSL2 Humble `colcon build` 与 **8/8** 单测全过；
  - 新增 `packages/na70_core/native/na70_kernels.cpp`、`na70_core/native_accel.py` 与 `tools/build_na70_native.py`（纯 C++17 + `ctypes`，`NA70_NATIVE_BACKEND=auto|cpp|numpy`，缺库静默回退纯 NumPy）：`na70_undistort_se3_f64` **`9.90×`**（误差 `0.0 m`）、`na70_voxel_bg_filter_f64` **`1.78×`**（比特等价）、`na70_line_ransac_f64` **`3.72×`**（误差 `0.0`）。
- **S3 零漂移模块化拆解 + S4 M4 球面角图底座 + S5 全栈守门**：
  - `wire/pipeline.py`（4,152 行 → 5 模块）与 `wire/tracking.py`（2,671 行 → 5 模块）全部拆至 **`< 1,200` 行**，100% API 兼容，12 场景机载 SIL 与本地 1125 实采 PCAP 拆解前后 **100% 比特等价（0 漂移）**；
  - 新增纯 NumPy `semantics/range_view.py`（`128×256×8` 因果滑窗球面角图投影/无损反投影、30–280 m Copy-Paste 细线增强、`RangeViewSegmenter`）与离线隔离脚本 `tools/train_range_view_seg.py` / `tools/export_semantics_rknn.py`（**4/4** 单测通过，`RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED`）；
  - 完善 `.gitignore` 阻止大视频与原生库产物误提交，新增 `tools/run_full_software_gate.py` 一键跑通全栈 **7/7 ALL PASS**（`web/tests` **810 passed** + ROS2 Windows/WSL2 **8/8** + 机载 SIL **19/19** + C++17 基准 + `wire_playground.yaml` 位级零退化 `8e6e246b121d...` + 本地实采 PCAP + 前端 `npm run build`）。详见总报告 [Plan/evidence/software-opt-20261130/REPORT.md](evidence/software-opt-20261130/REPORT.md)。

### 2026-11-29 · NA70 机载 200 m+ 线目标避障感知系统全链路 SIL 闭环与三端交付（G1–G5）

- **G1 帧内逐包 SE(3) 去畸变与驱动同步修复**：
  - `packages/na70_core/na70_core/wire/ego_motion.py` 新增严格因果高频位姿缓冲器 `EgoPoseBuffer`（SO(3) 测地 SLERP + 线性平移、P6 Grade-A/外参/缺口/单调回退拦截、严禁未来外推）与帧内去畸变 `undistort_frame_points_se3()`；`pipeline.py` 接入可选 `ego_pose_buffer` 并记录 `intra_frame_ego_deskew_applied` / `intra_frame_ego_status`；
  - 审计并修复 `ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp` L360 `is_sync_time_ok` 内部反相与断线/上电默认误报正常缺陷（保持 `LidarStatus.msg` `0=正常, 1=异常` 协议兼容）。
- **G2 多线悬链线避障引擎与 BIT 故障安全状态机**：
  - `wire/avoidance.py` 兼容保留原有接口，新增 `closest_point_on_catenary_to_origin()` 与 `summarize_multi_wire_avoidance()`（聚合主轨/副轨/试探轨、分级告警 `CLEAR/ADVISORY/CAUTION/WARNING/UNOBSERVABLE`、`primary_hazard`，强制带 `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`）；
  - 新建 `wire/health.py`（`AirborneHealthMonitor`）监控帧间隔、断流、时间回退/跳变、P6 同步退化、外参失效与近距强遮挡，凡 `UNOBSERVABLE` 强制清除活跃轨且禁止输出 `CLEAR`；全部新增阈值入 `wire_airborne_200m.yaml` 的 `airborne` 节（地面 `wire_playground.yaml` 保持 100% 位级不变，SHA-256 `56601def...`）。
- **G3 6-DoF 200 m+ SIL 仿真基准与 14/14 门禁全过（`SYNTHETIC`）**：
  - 新建 `wire/airborne_sim.py` 与 `tools/eval_airborne_200m_sim.py`（支持标准 `.na70bin` 离线回放包导出），冻结 S1–S8 八场景（标称飞行器 15–40 m/s、≤15°/s、200 Hz Grade-A INS）：S1/S2/S4/S5/S8 均于 `217–259 m` 捕获跟踪（S2 同时稳定跟踪 **`3` 根** 3.5 m 三相导线）；S3 `10°/s` 大机动同源 A/B 消融开启帧内 SE(3) 去畸变 **`>200 m` 检出率 `75.0%`（RMS `0.0577 m`）** vs 关闭 **`0.0%`**；S5 `4.5 m` 垂度悬链线 3D 最近点误差 **`0.187 m`** vs 直线弦 `1.154 m`；S6 负样本误报率 **`0.0%`**；S7 故障注入 **`100%`** `UNOBSERVABLE` / `0` 伪锁 / 恢复重捕；S8 `40 m/s` 单调触发 `ADVISORY→CAUTION→WARNING`；严格因果前缀审计 **`0/182` 违例**；Windows CPU 单线程 BLAS P95 总体 **`13.58 ms`** / 最慢场景 **`14.80 ms`**（`< 25 ms`）。
- **G4 三端全链路接入与 G5 回归归档**：
  - WebUI `/wire/`（`wire_playground_api.py` + `CloudView.tsx` + `AirborneAvoidanceReplay.tsx`）新增 8 场景 300 m 3D 悬链线/IMM 95% 包络/红线净距射线/BIT HUD 交互回放（HTTP 轮询、localhost）；本机 UDP 2368 实况页（`tools/na70_live_web/`）新增 `--mode airborne`；ROS2 Humble（`ROS2/src/na70_wire_tracker/`）新增 `mode` 参数、位姿订阅、`/na70_wire/avoidance_advisory_json`、`/na70_wire/health_json` 与悬链线/净距红线/TTC Marker（WSL2 Humble `colcon build` 与单测通过，`WSL2_HUMBLE_X86_64`）。
  - 详见 [机载 200 m+ 避障系统总体开发计划](NA70_机载200m避障系统总体开发计划.md) 与 [SIL 验证报告](evidence/thin-wire/20261129-airborne-200m-sil/REPORT.md)。真实 200 m+ 机载回波、硬件同步 Grade A、外参冻结、真实挂飞补偿、适航认证及板端真机性能继续严格保持 `NOT_EVALUATED`。

### 2026-11-29 · 动态目标与细线全量交互展示工作台优化（2.5D 语义 SLAM 底图 + 60 FPS 固定/可变跟踪 + Showcase API v2）

- **后端全量展示接口与 2.5D SLAM/静态底图光栅底座（`web/backend/wire_showcase_api.py`、`web/tests/test_wire_showcase_api.py`）**：
  - 统一接入全部 **12 段实采会话**（`1125 S1–S3` Mode M SLAM 静态地图背景 / Mode B 50f、`20261116 S1–S9` Mode A / Mode B 50f）与 **3 组确定性 `SYNTHETIC` 演示**（235 m 机载 200 m+ 前飞避障逼近、P6 Grade-C / 未标定外参安全拒绝、全要素 IMM 机动 + 3D 人体与非人负样本基准），直连统一 v9 `PlaygroundWireEngine` 并经 `web/data/wire_showcase_cache/` 按配置与输入哈希原子缓存；
  - 新增 `GET /api/wire/showcase/basemap/{kind}`（`1125_slam` 将已配准的 **4,838,821 点**七朝向语义操场地图光栅为 `1840×1600`、`0.125 m/px` 无损 PNG；`20261116_static` 光栅 300 帧地面拉平静态底图）与 `/timeline` `map_frame` 精确配准外参契约（`R_map_from_sensor` / `t_map_from_sensor`）；支持轻量 4D XYZI 实时点云叠加、自动高光帧提取、单窗即时 A/B 复算及白名单防穿越评测视频/图片流；100% 保持旧 `/api/wire/playground/*` 与 `wire_playground.yaml`（`config_sha256` `56601def...`）零退化。
- **60 FPS 2.5D SLAM 战术地图与固定/可变自适应跟踪（`TacticalMap25D.tsx`、`ShowcaseWorkbench.tsx`、`TacticalTelemetryPanel.tsx`、`EvidenceGalleryPanel.tsx`、`WireWorkbench.tsx`、`tools/na70_live_web/index.html`）**：
  - 针对 Three.js 3D WebGL 卡顿痛点，主工作台全面改用**纯 HTML5 2D Canvas 2.5D 战术地图 + 底部同步 `R vs Z` 距离–高度剖面**，默认铺底 484 万点语义 SLAM 操场图，实测活跃渲染 **`53–85 FPS`**（`/` 主工作台与旧诊断中的 `CloudView.tsx` 完整兼容保留）；
  - 交付 **`固定全景`**（拖拽平移 + 非被动滚轮缩放）、**`可变 · 跟细线`**（阻尼自适应视场跟踪）与 **`可变 · 跟目标`**（点击任意动态目标平滑锁定跟随）三模式切换，叠加细线辉光、IMM 多步预测与 95% 置信走廊、机载净距/TTC 红线、定向 2.5D 目标框+身高柱+尾迹+12 槽位零重叠标签与两点测距；`/wire/` 四标签工作区（**2.5D SLAM 全景工作台**、**机载 200m+ 避障仿真**、**全量评测与视频对照**、**W1/W3/W4 原始诊断**）+ 全屏演示模式，同步微调本机 UDP 实况页。
- **回归与视觉验收**：后端 pytest **`17 passed, 1 skipped`**、`npm run build` 零错（4.78 s）、Playwright E2E（`wire` + `wire-showcase`）**`2/2 passed`**（12.6 s），本机 `127.0.0.1:8765/wire/` 真实浏览器目视复核 `0` 控制台/网络报错、`53–85 FPS` 丝滑渲染且标签零重叠。详见 [动态目标与细线全量交互展示优化计划](NA70_动态目标与细线全量交互展示优化计划_20261129.md)。真实 200 m+ 机载回波、人工逐帧真值、硬件时间同步等级 A 与嵌入式板端性能仍严格保持 `NOT_EVALUATED`。

### 2026-11-29 · 全仓库进度完整融合与机载 200 m 开放空域避障接入（`A0` 软件底座收敛）

- **开放空域 200 m+ 线目标避障感知底座（`SYNTHETIC / REAL_200M_AIRBORNE_NOT_EVALUATED`）**：
  - 在 `PlaygroundWireEngine` 新增 `seed_open_air_background()`（`MODE_AIRBORNE_OPEN_AIR`）：零 50 帧静止自建背景等待、自动禁止机体系 `OnlineStaticMap` 静态烘焙（`allow_online_learning=False`），严格保留地面 Mode A / B / M 与 `wire_playground.yaml`（SHA-256 `56601def...`）100% 位级不变；
  - 新增 200 m+ 机载开放空域预设 `packages/na70_core/na70_core/wire_airborne_200m.yaml`（复用 `na70-wire-playground-config-v9` schema，覆盖 `7.4–300 m` 4 层重叠距离搜索、远距断线桥接 `80–295 m`、悬链线垂度拟合、`0.2/0.5/1.0/2.0 s` IMM-EKF 多步预测、关闭地面操场训练的 GBDT/持线人先验、强制 P6 SE(3) 自运动门禁）及 `load_airborne_wire_config()`；
  - 新增只读避障感知遥测模块 `packages/na70_core/na70_core/wire/avoidance.py`（`closest_point_on_segment_to_origin` / `summarize_wire_avoidance`，计算最近点、95% 置信半径+安全裕度膨胀净距、径向逼近速度与保守 TTC，明确标注 `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`）；
  - 新增 `web/tests/test_na70_core_airborne_200m.py`（`SYNTHETIC`）：验证 25 m/s 机载前飞逼近 235 m 架空导线在 Grade-A SE(3) 位姿下于 `>200 m` 成功捕获、持续跟踪与保守 TTC 输出，并验证 Grade-C 主机时间与未标定外参被严格拒绝。
- **跨分支增量补丁与全仓成果统一融合**：
  - 合入 `TrackMicroCloud3D.rotate_xy()` 与 `CausalMovingObjectTracker.apply_ego_pose_delta()` 的 3D 微云/航向/地面配平联动旋转补丁、ROS2 `na70_wire_tracker` 4D `intensity/reflectivity` 全链路透传、`tools/na70_live_web/index.html` Three.js 纹理释放修复、以及 1125 操场三维网格（`playground_mesh.py`）+ WebUI `StationMultiviewPanel.tsx` 接入与 2026-11-27 历史文件清理；
  - 统一更新 [NA70_机载200m线目标避障融合总览与路线图.md](NA70_机载200m线目标避障融合总览与路线图.md)、`Plan/README.md`、`AGENTS.md`、`CLAUDE.md` 与 `.gitignore`（排除 `radar_capture_data/1125/` 原始采集与 30+ MB 生成网格文件），完成全量回归与远程仓库推送。

### 2026-11-28 · 全视场 2.5D/3D 人体感知与多目标跟踪交付版（H0–H5 完整闭环，细线零退化）

- **2.5D/3D 核心算法与去循环 38 维强语义（`SYNTHETIC + REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`）**：
  - 新建 `packages/na70_core/na70_core/semantics/human_3d.py`（分距各向异性体素连通 + 2.5D 高度-密度栅格峰值分裂、因果帧内水平去畸变、O(1) 扁平零拷贝有界轨迹 3D 速度补偿微云 `TrackMicroCloud3D`（硬上限 `<=256` 点/轨、`max_tracks=24`、`split_max_cells=2500`）、定向 3D 包围盒 `bbox_3d_leveled` 与 4 层垂向剖面/贴地率、统一 `classify_size_tier_3d` 与 `check_human_envelope_3d` 口径彻底消除 `ped+LARGE` 矛盾），升级 `moving_objects.py`（双端持线人保护、滞回抗闪烁、`STOPPED_HUMAN` 短暂停顿保活、方向一致匈牙利关联与 `2.30 s` 静默短遮挡重连、实测位移判定消除滑行短碎片）。纯 NumPy/SciPy，全部新增阈值入 `wire_playground.yaml` / `semantics_default.yaml` 并纳入严格校验与 `config_sha256`。
  - 在 `features.py` 新增严格 SE(2) 不变 38 维特征（彻底剥离 `nearby_upright_count` 捷径），新增 `tools/build_human_3d_dataset.py` 与 `tools/train_human_gbdt_v2.py` 在 5 帧短窗 + 3D 微云真实推理分布上重建去循环数据集并 12-Fold LOSO + OOD 负样本 + OOF 温度标定（`T*=0.892`, ECE `0.0145`）导出 `semantics/models/fg_gbdt_v2.npz`（保留 `fg_gbdt_v1.npz` 供细线主线与 A/B 对比）。
- **防作弊双轨基准与两轮视觉揪错迭代（`v1 → Iter-1 → Iter-2 → Iter-3e`）**：
  - 新增 `tools/eval_human_perception.py`、`na70_core/semantics/human_benchmark.py`（8 类合成真值 MOT 难例）与 `web/tests/test_na70_core_human_3d.py`；经历 H3 两轮 Top-10 失败案例 2.5D/3D 看图揪错与 `cProfile` 零损耗工程提速，全部 H5 硬门禁 100% 达标：
  - **细线零退化与严格因果**：12 段全模式细线 **`17/17` 位级一致**，因果审计 **`37/37` 0 违例**（含实测+合成 3D 微云前缀截断），`20261116 S1` 无人/静物误报 **`0.00% / 0.00%`**。
  - **实测跃升（`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`）**：`1125 S2 / S3`（Mode M）与 `20261116 S9`（Mode A）非持线 `UNKNOWN_MOVING` 占比由 v1 `54.34% / 48.31% / 69.21%` 降至 **`1.56% / 2.11% / 2.41%`**；同轨语义闪烁率由 `0.1874` 降至 **`0.0218`（`-88.4%`）**；`ped+LARGE` 矛盾 **`31 → 0`**；双端持线人 `>=2H` 覆盖由 `31.4% / 16.5% / 1.1%` 跃升至 **`93.0% / 67.0% / 84.3%`**（`1125 S1 = 100.0%`）；短碎片轨（`<15f`）由 `12.01%` 降至 **`9.25%`**（`1125 S2 = 0.0%`）；全 12 段汇总增量 CPU 耗时（Windows CPU，单线程 BLAS）**P50 `2.436 ms` / P95 `4.001 ms` / P99 `4.770 ms`**（全 17 跑单段 P95 均 `< 5.0 ms`）。
  - **合成 8 场景真值 MOT（`SYNTHETIC`）**：`Human F1` 由 `0.7795` 升至 **`0.9829`**，并排双人分离率 `0% → 100.0%`，远距稀疏半身召回 `0% → 95.0%`，短暂停顿保持 `50% → 100.0%`，双端持线人 `100.0%`，非人动态负样本诚实 `UNKNOWN_MOVING` **`100.0%`（0 FP）**，`MOTA = 0.9716` / `IDF1 = 0.9858` / `IDSW = 0` / 围栏误报 `0` / 细线串扰 `0`。
- **全链路 2.5D/3D 可视化交付与 HD 视频验收**：
  - WebUI `/wire/`（`CloudView.tsx` + `RopeReplay.tsx` + `wire_playground_api.py`）接入 Three.js 3D 定向人体半透明立体框、速度箭头、3D 尾迹、悬浮标签、图层开关与实时 3D 目标清单（`npm run build` 零错）；
  - 本机 UDP 2368 实况页（`tools/na70_live_web/`）接入 4D 强度透传、Three.js 3D 人体立体框与侧栏清单；
  - ROS2 Humble（`ROS2/src/na70_wire_tracker/`）新增 `build_moving_object_marker_specs()`（3D `LINE_LIST` 框 + `ARROW` 速度 + `LINE_STRIP` 尾迹 + `TEXT_VIEW_FACING` 标签 + `DELETEALL`）与 `/na70_wire/moving_objects_json`（Windows 单测 + WSL2 Humble `colcon build` 与单测全过，`WSL2_HUMBLE_X86_64`）；
  - 新建 `tools/render_human_3d_demo_mp4.py` 渲染 4 段 `1600×900 @ 10 Hz` 2.5D+3D 高清验证视频（含 `1125 S2` `v1 vs v2` 同期对比）并逐张目视验收关键帧/总结图。详见 [2.5D/3D 人体感知交付报告](evidence/thin-wire/20261128-human-3d-delivery/REPORT.md) 与 [迭代账本](evidence/thin-wire/20261128-human-3d-delivery/ITERATION_LEDGER.md)。独立人工逐帧真值、硬件同步自运动补偿及 Jetson Orin Nano / RK3588 实机性能仍严格标为 `NOT_EVALUATED`。

### 2026-11-28 · 全视场移动物体标记、因果多目标跟踪与诚实语义分类 v1（零退化扩展 + HD 视频验证闭环）

- **核心模块与配置沉淀（`SYNTHETIC + REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`）**：
  - 新建 `packages/na70_core/na70_core/semantics/moving_objects.py`（全视场独立 trailing 5 帧短窗 3D 体素预聚合 + `cKDTree` 连通聚类 `extract_scene_foreground_clusters()`、速度感知活跃细线线身剔除与端点 `wire_holder` 关联、复用 `extract_batch_cluster_features_30d()` + `PureNumpyGBDT` (`fg_gbdt_v1.npz`) 批量分类、静物/高背景残余抑制、未训练/超人体尺寸/低置信高熵诚实 `UNKNOWN_MOVING` + 纯几何 `size_tier` 规则、6D 因果 CV 多目标跟踪器 `CausalMovingObjectTracker` 含匈牙利关联、`TENTATIVE/CONFIRMED/COASTING`、`MOVING/QUASI_STATIC`、每轨 `CausalSemanticSmoother`、`+0.5 s` 预测矢量与 `max_tracks=24` 上限）；全部 22 项 `scene_objects_*` 阈值进入 `wire_playground.yaml` / `semantics_default.yaml` 并纳入严格校验与 `config_sha256`；纯 NumPy/SciPy，零 PyTorch/ROS2 依赖。
  - 在 `PlaygroundWireEngine.ingest_frame()` 细线 `self.tracker.step(...)` 之后只读接入，输出结构化 `moving_objects` 与 `moving_object_summary`（兼容保留 `tracked_runner_count`），严格满足三档开关隔离（`semantics.enabled=False` 与 M1 位级一致，`scene_objects_enabled=False` 与 v9 位级一致，`scene_objects_enabled=True` 细线零退化）；同步修复 `wire/imm_predictor.py` `_FQ_CACHE` 微小量化非确定性。
  - 新增 `web/tests/test_na70_core_moving_objects.py`（`SYNTHETIC` 6 组单测覆盖复合场景、三档开关隔离、边界鲁棒性与前缀截断严格因果性）。
- **12 段实测联合回归与 S2 门禁全过（`tools/eval_moving_objects_v1.py`）**：
  - **细线零退化**：12 段全模式 `17/17` 细线输出 100% 位级一致；**因果审计**：`36/36` 0 违例（含 `1125 S2` 与 `20261116 S9` 实测前缀截断一致检验）。
  - **`20261116 S1 空场`（Mode A）**：无人静场区间（`300–405f`）与全段静物/高背景邻接误报为 `MOVING` 帧占比均为 **`0.00%`**（`< 2%`），`410–595f` 抽帧核查证实为 9 条真实操场跑道行人/跑者轨迹（位移 `3.9–29.9 m`，见 `s1_empty_field_audit.png`）。
  - **`1125 S2 / S3`（Mode M）**：分别稳定检出并持续跟踪 **`39 / 60` 条**非持线移动轨迹（均存活 **`92.2 / 96.1` 帧**，最长 **`211 / 356` 帧**；非持线速度 P50 `1.50 / 1.51 m/s`、P95 `3.28 / 3.89 m/s`；诚实 `UNKNOWN_MOVING` 占非持线移动观测 `54.3% / 48.3%`）。
  - **增量 CPU 耗时（Windows CPU，Python 3.12.10 / NumPy 2.5.3 / SciPy 1.17.1）**：全 12 段汇总 **P50 `2.282 ms` / P95 `3.655 ms`**（`< 4.0 ms` 门禁达标；RK3588 / Jetson 实机实时性能仍为 `NOT_EVALUATED`）。
- **HD 视频验证与完整证据包（`tools/render_moving_objects_demo_mp4.py`）**：
  - 渲染 3 段 1.0× 实时 `1600×900 @ 10 Hz` HD MP4（`1125_s2_mode_m` / `1125_s3_mode_m` / `20261116_s9_running`）及 6 张关键帧/总结预览图，经两轮视觉核查与避障标签/细线高对比渲染迭代后全部达标（零静态背景误框、标签零重叠、诚实水印完整）。详见 [全视场移动体 v1 验证报告](evidence/thin-wire/20261128-moving-objects-v1/REPORT.md)。

### 2026-11-28 · 算法全面优化 v9：M0 数据底座 + M1 IMM-EKF 强预测 + M2 Stage A 纯 NumPy 强语义闭环

- **M0 数据底座与 Mode B 性能根治（`na70-wire-playground-config-v9`，`REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：
  - 打通 `PlaygroundWireEngine` 全链路 4 维 `(x, y, z, intensity)` 透传与 `na70_core/radiometry.py`（地物同质面距离衰减拟合与入射角归一化，向后兼容 3 维输入）；
  - 新增 `na70_core/replay.py`、`tools/pack_na70_replay.py` 与 `tools/benchmark_rk3588_replay.py`（零拷贝 `mmap` `.na70bin` 回放：1125 S2 `529` 帧读帧 P95 `0.0898 ms`、更新帧 P95 `16.302 ms`、等效吞吐 `324.1 fps`），并将 `Mode M` 外部静态地图初始化正式封装为 `PlaygroundWireEngine.seed_static_map_background()`；
  - 重构 `wire/background.py`：`carve` 改局部增量更新消除全量重建尖峰、`OnlineStaticMap` 改双 `OrderedDict` `O(1)` 淘汰、新增 `>90 m` 球面角格自适应背景膨胀与开场悬空细线豁免。1125 S2/S3 Mode B 50f Windows CPU P95 由 v8 `51.8–71.0 ms` 降至 **`15.0 / 15.66 ms`**（`<20 ms`），20261116 S1 Mode B 50f/100f 远墙误锁由 `6` 降至 **`0 / 0`**。
- **M1 IMM-EKF 强预测与刚体几何去畸变升级（`SYNTHETIC + REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：
  - 新建 `na70_core/wire/imm_predictor.py`（11 维 3 模型 Static / CV-CT / Singer CA，刚体定长+持线人耦合+4D 速度微调伪观测回灌，输出 `0.2 / 0.5 / 1.0 s` 多步预测、模型概率与 95% 置信半径）；
  - 升级 `wire/deskew.py` 与 `wire/pipeline.py` 为 Rodrigues 刚体平动+旋转去畸变与全活跃副轨对称去畸变；修复 `wire/tracking.py` `or True` 死逻辑并加入双持线人净距物理上界与受控回调；在 `wire/proposal_pca.py` 增加远距短绳共线碎团桥接，在 `wire/fitting.py` 增加直线/垂向抛物悬链线双模型拟合；扩充 `wire/synthetic.py` 5 类机动/大垂度/双并行场景。
  - **门禁全过**：合成机动矩阵 0.5 s 端点误差较原 CV-KF 降 **`34.07%`**（`1.1313 → 0.7459 m`，`>=30%`）；实测 20261116 S9 Mode A 0.5 s 法向误差由 `0.129 m` 降至 **`0.105 m`**（`<0.11 m`，中位数 `0.067 m`），S3/S4 绳长标准差 **`0.055 / 0.016 m`**（`<0.15 m`）；1125 S2 Mode M 掉轨由 `3` 降至 **`0 LOST`（连续率 `96.2%`，`0` 误锁）**，1125 S2 Mode B 50f 连续率由 `82.3% (L=8)` 升至 **`88.5% (L=1, 0 误锁)`**。
- **M2 Stage A 场地无关 30 维强语义与预测×语义闭环（`PSEUDO_LABELED + REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：
  - 新建 `packages/na70_core/na70_core/semantics/`（SE(2) 不变 30 维多尺度几何+归一化反射率+空壳上下文+时空动力学特征提取器、纯 NumPy/SciPy 轻量 GBDT 分类器含温度缩放校准与 `UNKNOWN` 拒识、因果时序贝叶斯平滑器 `CausalSemanticSmoother`、跑者独立跟踪器 `CausalRunnerTracker`、高置信静态语义掩膜 `StaticSemanticSuppressMask` 及 `semantics_default.yaml`）；
  - 新增 `tools/build_semantic_weak_dataset.py` 与 `tools/train_semantic_gbdt.py`，基于 20261116 + 1125 实采自动构建 `PSEUDO_LABELED` 弱监督数据集，按严格整段 Leave-One-Session-Out（12 折 FG 7 类 `7,362` 簇、7 折 Static 7 类 `11,290` 斑块）训练并导出纯 NumPy 权重（`semantics/models/{fg,static}_gbdt_v1.npz`）：FG Macro-F1 由硬阈值基线 `0.5953` 升至 **`0.8177`（`+22.2 pts`，`thin_wire` F1 `0.9619`，ECE `0.0044`）**，Static Macro-F1 经补齐连续围挡距离/12 m 地面开阔度/22 m 局部相对反射率对比度并修正草坪弱标签后由 `0.2670` 升至 **`0.8211`（`+55.4 pts`，Acc `88.1%`，`grass_infield` F1 `0.952`、`track_apron` F1 `0.806`）**；纯 NumPy CPU 推理 batch=40 P95 `0.692–1.183 ms`、在线全流程语义 P95 最大 `1.29–2.17 ms`（`<3 ms`）；
  - 接入 `PlaygroundWireEngine`（`semantics.enabled=False` 与 M1 位级等价，12 段联合回归零退化、1125 静止 Mode B 50f 跑者误锁 `27 → 24`、因果审计 **35/35 0 违例**）与 `station_multiview.py`（新增无硬编码场地先验 `mode="semantic"`，`+113°` 旋转 + `[220, -135] m` 平移 SE(2) 类别最大漂移由旧版 `35.15%` 降至 **`0.20%`**）。详见 [v9 综合优化证据报告](evidence/thin-wire/20261128-imm-semantics-v9/REPORT.md)。

### 2026-11-27 · 操场三维表面建模（方案 A）与 SLAM × 细线 v8 融合

- **1125 操场完整三维表面建模（`REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION / NOT_EVALUATED`）**：基于 1125 七朝向 484 万点静态融合云，新增 `na70_core/playground_mesh.py`（`na70-playground-mesh-v1`）与 `tools/build_na70_playground_model.py`。拟合 400 m 跑道/球场坐标系（中心 `(59.56, -15.28) m`、`yaw = -19.83°`，6 处球门横向对称差 `0.003 m`）；输出 8 个纯实测层 `MEASURED`（`132,614` 面，操场实测覆盖 `78.9%` / 11,723 m²，远处建筑立面/屋面 91 片 / 16,878 m²）与 6 个盲区拟合补全层 `FITTED_COMPLETION`（`12,978` 面，操场盲区 `21.1%` / 3,129 m²），严格分层导出 `OBJ/GLB` 并接入 `station_multiview_api.py` 与 `StationMultiviewPanel.tsx`。实测地面垂向残差 `|ΔZ|` P50 `0.034 m` / P95 `0.149 m`（`95.1% ≤ 0.15 m`）。详见 [1125 操场三维网格建模报告](evidence/slam/20261127-1125-playground-mesh-v1/REPORT.md)。
- **七朝向 SLAM 地图 × 细线 v8 融合验证（`REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：新增 `tools/eval_wire_slam_fusion.py`，以 IMU + 共享候选 `R_IL` 为初值执行双向 SO(3) GICP 将 1125 三段细线对齐到操场地图（ΔR `0.066°–0.173°`，对齐 P50 `0.197–0.205 m`），并将去跑者静态地图反投作为 `Mode M` 外部背景（无需空场 PCAP 或 Mode B 50f 等待）：因果审计 888 次 0 违例，S1 静止 `109+8/120 (97.5%, 0 LOST)`、S2 远离 `81+18/106 (93.4%, 3 LOST)`、S3 横移 `102+6/110 (98.2%, 0 LOST)`，全程 0 跑道误锁。详见 [融合验证报告](evidence/thin-wire/20261127-slam-wire-fusion-v1/REPORT.md)。
- **操场细线算法 v8（`na70-wire-playground-config-v8`，`REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：
  - **P1** Mode B 自建背景新增严格因果球面射线穿透清空（`0.30°` 角格、身后 ≥2 m 连续穿透 ≥5 帧、离地 >0.4 m、≤85 m），消除开场静止绳残留，同步开启走廊外在线静物学习；
  - **P2** `[62, 95 m]` 远距扩窗重捕（15f + 5f 短窗复试）、持线人近距去重（`<1.0 m`）、卡尔曼垂直速度限幅（`<=0.45 m/s`）与副轨接管强制 `ACQUIRED` 修复；
  - **P3** 径向远离自适应去畸变窗长（`DESKEW_FAR_MEDIUM` / `DESKEW_RECEDING_MID` / `DESKEW_SPARSE_EXPAND`）；新增人工待复核端点辅助工具 `tools/eval_wire_annotate_endpoints.py`（仅输出 `PENDING_MANUAL_REVIEW`，绝非真值）。
  - **12 段联合回归**：因果审计 **7,319 次 0 违例**；1125 短绳 Mode B 50f S3 由 v7 `55.0% (13 LOST)` 升至 **`71.0% (0 LOST, 0 误锁)`**、S2 由 `76.0% (14 LOST)` 升至 **`82.3% (8 LOST, 0 误锁)`**，CleanBG S1/S2/S3 达 `97.5% / 96.2% / 98.2%`（全 0 LOST / 0 误锁）；20261116 全部 9 段零退化（S1 `0/60`、S2–S8 `406/428`、S9 2 Hz `89/93` RMS `0.0852 m`、S9 5 Hz `223/232` P95 `15.25 ms`）。详见 [v8 报告](evidence/thin-wire/20261127-modeb-far-v8/REPORT.md)、[1125 消融报告](evidence/thin-wire/20261127-modeb-far-v8/1125_REPORT.md)。
- **仓库清理**：删除 `Plan/evidence/` 下历史截图/视频/HTML/点云/压缩包与临时运行缓存（释放约 9.6 GB，保留全部文字 `REPORT.md`、结构化指标及并行建模任务产物），清理 `tools/` 117 项无用历史探索/录屏脚本、`文档/` 纯截图目录、旧 `build_lidar_slam.py` 及 18 份过时计划/交接提示词。

### 2026-11-26 · 1125 七朝向操场建图与细线 v7

- **1125 七朝向固定站位操场拼接（`na70-station-multiview-v1`，`REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）**：新增 `na70_core/station_multiview.py`、`tools/build_na70_seven_heading_map.py` 与 WebUI `station_multiview_api.py`。7 段 60 s 扫描覆盖 ~131°，人高带持久性过滤剔除跑者/行人 `836,535` 点（`4.19%`），融合 `4,838,821` 静态点；联立 IMU 四元数与地面法向求得共享候选 `R_IL`（重力对齐 RMS `0.109°`），多尺度双向 SO(3) GICP + 13 边全局优化使 5 个 3-cycle 闭合误差 `0.0021°–0.0656°`、前 5 组相邻对 P50 `0.127–0.143 m`；地面平面 P50 `0.0576 m`（93.6% ≤0.15 m），门禁 **6 PASS / 1 DEGRADED**（`最右` S6 稀疏边缘诚实标为 `DEGRADED`）。详见 [七朝向建图报告](evidence/slam/20261126-1125-seven-heading-v1/REPORT.md)。
- **操场细线算法 v7（`na70-wire-playground-config-v7`）**：新增时空去趋势跑者拖尾过滤 `evaluate_motion_smear()`、失衡体素均衡短绳起批与持线人锚定轴向 3D 去畸变 `HOLDER_AXIAL_3D`。1125 短绳 CleanBG S1/S2/S3 由 v6 `0 / 0 / 76` 跃升至 **`105 / 73 / 92`（全 0 跑道误锁）**，20261116 9 段零退化（S2–S8 `406/428`、S9 2 Hz `88/93`、5 Hz `223/232` P95 `22.3 ms`）。详见 [v7 报告](evidence/thin-wire/20261126-short-axial-v7/REPORT.md)、[1125 报告](evidence/thin-wire/20261126-short-axial-v7/1125_REPORT.md)。

### 2026-11-24 ~ 11-25 · 操场无先验细线核心 v1 → v6 演进

- **v6 因果绳长恒定锁定与双置信度（2026-11-25）**：引入 `track_confidence` / `length_confidence` 与不可伸长约束，局部漏扫不缩水绳长（`RADAR_PARTIAL_SCAN_SHORT`）、端杂点自动裁除；S2–S8 绳长标准差降至 `0.004–0.047 m`，S9 绳长稳在 `8.12–8.23 m`（拦截 67 次漏扫），沿轴中点预测偏移由 `0.833 m` 降至 **`0.111 m`**（7.5× 提升）。详见 [v6 报告](evidence/thin-wire/20261125-length-lock-v6/REPORT.md)。
- **v5 热路径提速 + 垂度/SE(3) 自运动合同 + ROS2 Humble 集成（2026-11-25）**：新增 `ego_motion.py`（严格拒绝主机时间等级 C / 未标定外参，仅在验证同步位姿下执行 SE(3) 变换）与正式 ROS2 包 `ROS2/src/na70_wire_tracker/`。Mode A 全 9 段 CPU P50/P95/P99 = **`4.97 / 17.18 / 32.44 ms`**；Windows UDP 2368 1.0× 463 帧 0 丢包（5 Hz E2E P95 `11.90 ms`）；WSL2 Humble 200 帧实况话题闭环 40/40 零丢包（P95 `21.51 ms`，`WSL2_HUMBLE_INTEGRATION_ONLY`）。详见 [v5 报告](evidence/thin-wire/20261125-opt-v5/REPORT.md)。
- **v4 矢量化加速 + Mode B 远墙根治 + 4D 去畸变 + 卡尔曼多目标（2026-11-25）**：矢量化 RANSAC（提速 ~22×）与 1D 打包键背景加速使全 9 段 P95 提速 **6.6×**（116→17.7 ms）、峰值 RSS 降 52%；120 m 地面击穿门禁+远场背景邻接使 Mode B 远墙误锁降 **88.2%**；接入 100 包级帧内时间偏移、4D 时空速度微调与卡尔曼+匈牙利多目标（`max_tracks=8`），S9 RMS 降至 `0.0795 m`。详见 [v4 报告](evidence/thin-wire/20261125-opt-v4/REPORT.md)。
- **v1 → v3 无先验统一追踪、速度去畸变与自适应滑窗（2026-11-24）**：
  - **v1** 去固定扇区/高度/方向先验，建立 `OnlineVoxelBackground` + 球面 Hough/PCA 融合 + 持线人剥离 + 因果跟踪统一核心，接入 WebUI `/wire/` 与本机 UDP 2368 实时页（S1 空场 `0/60` 误锁）。详见 [v1 报告](evidence/thin-wire/20261124-prior-free-ab-v1/REPORT.md)。
  - **v2** 新增纯因果点级速度去畸变 `deskew.py`（仅用 `frame < current` 法向速度），S9 直接拟合由 `40/93` 升至 `76/93`、0.5 s 法向误差降至 `0.122 m`。详见 [v2 报告](evidence/thin-wire/20261124-velocity-deskew-v1/REPORT.md)。
  - **v3** 经 216 组实测 + 21 组合成窗长对照证实无单一固定窗可通吃，合入速度+距离联合因果调窗与 `10f→5f` 双尺度回退，全 9 段 Mode A 实现 **0 LOST**（S2–S8 `387/428`、S9 `83/2/0`）。详见 [v3 报告](evidence/thin-wire/20261124-adaptive-window-v1/REPORT.md)。

### 2026-11-11 ~ 11-19 · 固定站位建图对照、立面建模与早期细线探索

- **2026-11-19 操场仿真与实测远处高层立面建模**：两版 SYNTHETIC 操场/楼群仿真后，在 11-11 真实四段点云中定位斜距 299–325 m 远处高层片区，按奇偶帧交叉支撑生成局部竖直立面网格（1,628 网格，奇数帧 P95 残差 0.67–0.71 m，`REAL_DATA_LOCAL_FACADE_MESH_DIAGNOSTIC`）。详见 [立面模型报告](evidence/slam/20261119-real-facade-model-v1/REPORT.md)。
- **2026-11-16 ~ 11-18 九段细线开发基线与因果修复**：冻结 `20261116` 九段数据（S1 空场、S2–S8 静止 31–82 m、S9 跑动），记录第 3/8 段设备时间回退，修复超 10 帧限龄必须走 `LOST/REACQUIRED` 与背景训练隔离，并做 1–20 帧窗口对照及匀速端点外推。详见 [因果修复报告](evidence/thin-wire/20261117-causal-fix-v1/REPORT.md)、[端点预测报告](evidence/thin-wire/20261118-endpoint-forecast/REPORT.md)。
- **2026-11-15 固定站位配准基线与多方法 SLAM 对照**：完成 11-11 四段同站位转动数据的 `station_baseline`（13,155,394 源点 B0/B1 复现与 API 数值等价），多尺度 E2a/E2b/E3 均未获采纳，正式默认保留 B1；同日第三方实跑对照中 FAST-LIO2 / GLIM CPU / Point-LIO 在固定位置录制上分别出现 `19.52 / 16.18 / 2.75 m` 估计漂移、Voxel-SLAM 超时，均不可作精度验收。详见 [固定站位报告](evidence/slam/20261115-station-f0-v1/REPORT.md)、[多方法对照](evidence/slam/20261115-slam-method-comparison/REPORT.md)。
- **2026-11-11 Jetson 实时观察**：在 Orin 部署 `tools/na70_live_web/` 监听 UDP 2368，现场验证 1/5/10/20/30 帧滑动叠加显示（无运动补偿/检测）。详见 [现场记录](evidence/slam/20261111-jetson-live-view/REPORT.md)。

### 2026-10-29 ~ 11-06 · 细线主线切换、标定工具链与 LIO 预研

- **2026-11-06 路线决策**：感知主线正式切换为**移动载体细线实时检测与持续跟踪**，取代 2026-09-21 足球门近期优先级。
- **2026-11-04 ~ 11-05 LIO 插值、FOV 实测与 Qt 双流录制**：`lio_scans.py` 新增声明式逐点时间插值（默认包时间不变）；实测 pitch FOV `34.959°`，修正 `tools/lio/na70_fast_lio.yaml`（`fov_degree: 35.0`、`blind: 7.4`）；新增 `启动雷达IMU录制.bat` / `tools/na70_qt_capture.py` 与逐包主机时间关联。详见 [LIO 修正报告](evidence/slam/20261105-lio-point-time-and-config/REPORT.md)、[Qt 录制报告](evidence/slam/20261105-qt-capture/REPORT.md)。
- **2026-10-29 ~ 10-30 标定工具链、双流采集与近距下限审计**：
  - 交付 `na70_core/calibration/`（静置/Allan、六面、平面法向 `R_IL` + 时间偏移）、`scene.py`、`lio_scans.py`、`map_quality.py`、`na70_core/capture/` 与 `开始外参采集.bat` / `开始全量标定采集.bat`。
  - 实测 YESENSE IMU 约 200 Hz，**无设备采样时间戳**、主机批量到达（最大间隔 ~53 ms，时间等级 **C**）；工作状态存在 ~53.5 Hz 振动名义峰与温升，静置多窗口超历史阈值。
  - **近距下限审计**：四段 PCAP 最小有效距离一致为 **`7.488 m`（码 468）**，确定外参旋转标定墙距须 **≥8 m（建议 9–15 m）**。详见 [近距审计](evidence/slam/20261030-near-range-floor/REPORT.md)。
  - WSL2/Humble 完成 FAST-LIO2 与 GLIM CPU 构建及 50 帧真实包原型跑通（`DIAGNOSTIC_TRAJECTORY_ONLY / ACCURACY_NOT_EVALUATED`）。详见 [原型报告](evidence/slam/20261030-na70-fastlio-prototype/REPORT.md)。

### 2026-09-10 ~ 10-03 · 历史路线与失败证据归档

- **2026-10-03 高压线 W3/W4 分支**：建成 `na70_core/windows.py` 增量因果包窗、`na70_core/wire/` 线段拟合/有限支持验证、12 场景合成矩阵与 reviewed-only 一对一评分器；证实真实点云下 `angular-slab` 连通体模型失效（连成巨团），转向 Hough/PCA 提议对照；真实 200 m 高压线归属保持 `NOT_EVALUATED`。详见 [W3 评估报告](evidence/hv-line/20261003-p0/W3_EVAL_REPORT.md)。
- **2026-09-21 ~ 09-27 足球门路线与 WebUI 重构**：定位真实球门检测三项阻断（绝对高度截断、BEV 口径、球网宽连通）；`facade` 策略在静止段可锁定跟踪两处真实球门（2026-09-23 更正对面 `(92.7, +29.1)` 同为球门），但无 IMU 运动段均失锁（G4 FAIL）；完成 WebUI 四工作台重构（`/`、`/annotate/`、`/demo/`、`/wire/`）与固定传感器静态体素原型。详见 [根因报告](evidence/goal-demo/20260920-root-cause-audit-final/REPORT.md)、[无 IMU 预开发报告](evidence/goal-demo/20260924-noimu-calibration/REPORT.md)。
- **2026-09-10 ~ 09-15 已退出主线的历史路线（保留失败证据）**：
  - **纯无 IMU 点云里程计**（`web/backend/mapping.py`）：2026-09-14 真实操场旋转/平移数据正式配准成功帧为 **0**，证实 100 包成帧假设与短窗稀疏覆盖无法支撑无 IMU 移动配准，退出主线。
  - **固定点转台拼接**（`web/backend/turntable.py`）：停稳扫描 + 估计角度开发原型（`ESTIMATED_ANGLE / DIAGNOSTIC`），后由 2026-11-26 多朝向固定站位方案取代。
  - **早期运动物体检测与射线点带**（`web/backend/motion.py`、`bands.py`、`ROS2/src/na70_motion_detector/`）：完成射线历史差分、4D 点带聚类与合成单测，MapMOS 官方预训练在 NA70 上失败并退出主线（代码保留，入口移出）。
