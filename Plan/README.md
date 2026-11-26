# NA70 当前开发计划与路线记录

2026-11-27 操场细线算法 v8（Mode B 因果射线清空 + 远距走廊重捕与径向远离自适应去畸变，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：针对 `radar_capture_data/1125` 短绳实测在无外部背景（Mode B 50f）下 S3 折返连续率偏低（v7 仅 `47+8/100 = 55.0%`，13 LOST）及 S2 往远处走反复失锁（CleanBG 12 LOST / Mode B 14 LOST），先完成逐帧失败根因归类（开场静止绳体固化背景导致折返 `bg_adj > 0.45`、远距提议因持线人扫描空洞断裂、60–73 m 径向远离窗长骤缩、同端重复持线人与垂直速度尖峰），随后在统一核心 `packages/na70_core/na70_core/wire/` 升级独立配置至 `wire_playground.yaml` `na70-wire-playground-config-v8`（SHA-256 `dcc4604ecf5dca8d…`，完全向后兼容 `v1`–`v7`）并逐柱消融验证：① **P1 Mode B 因果背景清空与在线邻接增强**：`OnlineVoxelBackground` 仅在自建背景模式（绝不影响 Mode A 外部空场背景）执行严格因果球面射线穿透清空（`0.30°` 角格、身后 `>=2.0 m` 连续穿透 `>=5` 帧、离地 `>0.40 m`、`<=85 m`），自动清除离开后的开场静止绳体残留并联动重建水平邻接表；同步启用运动态走廊外在线静物学习与 `OnlineStaticMap` 水平邻接校验；② **P2 远距稀疏重捕与跟踪稳健化**：在 `[62, 95 m]` 区间（排除 `>95 m` 远墙）启用 `RELOCK_FAR` / `TENTATIVE_FAR` 15 帧扩窗及 `controlled_relock_corridor`（含 5f 短窗重捕复试），补齐持线人近距去重（`<1.0 m`）、卡尔曼垂直速度限幅（`<=0.45 m/s`）、跟踪期远距稀疏垂直壳层/高展宽容与主轨过期后副轨接管强制 `ACQUIRED` 审计修复；③ **P3 S2 径向远离去畸变调窗与新鲜度保底**：`deskew.py` 新增 `DESKEW_FAR_MEDIUM`（`>=60 m, <=1.65 m/s` 且径向速度 `>=-0.25 m/s`，避免误伤高速逼近段）、`DESKEW_RECEDING_MID`（`>=42 m, v_rad>=0.40 m/s -> 12f`）、带当窗新鲜度门禁的 `DESKEW_SPARSE_EXPAND`（14f）及 `[62, 95 m]` `STATIC_FAR_MID_FALLBACK`（10f）；同步更新 `wire_playground_api.py`（优先发现 `-modeb-far-v8`）、前端 `RopeReplay.tsx` 策略标签，并新增人工复核用绳端标注辅助工具 `tools/eval_wire_annotate_endpoints.py`（仅导出 `PENDING_MANUAL_REVIEW / is_ground_truth=false` 待复核模板与三视图，绝不自动当真值）。完整 12 段联合回归与五变体消融证据包落盘至 [v8 全 9 段验证报告](evidence/thin-wire/20261127-modeb-far-v8/REPORT.md) 与 [1125 短绳 v8 消融报告](evidence/thin-wire/20261127-modeb-far-v8/1125_REPORT.md)（未覆盖 v7 及更早历史证据目录）：**全量因果不变量审计 0 违例**（`20261116` 4,127 次 + `1125` 3,192 次 = 7,319 次更新 0 违例）；**`1125` 短绳 3 段**——Mode B 50f S3 左右横移由 v7 `47+8/100 (55.0%, 13 LOST)` 跃升至 **`67+4/100 (71.0%, 0 LOST, 0 跑道误锁)`**，Mode B 50f S2 往远处走由 `53+20/96 (76.0%, 14 LOST)` 提升至 **`66+13/96 (82.3%, 8 LOST, 0 跑道误锁)`**，CleanBG S2 由 `73+17/106 (12 LOST)` 提升至 **`89+13/106 (96.2%, 0 LOST, 0 误锁)`**，CleanBG S3 由 `92+14/110 (2 LOST)` 提升至 **`98+10/110 (98.2%, 0 LOST, 0 误锁)`**，CleanBG S1 保持 **`105+12/120 (97.5%, 0 LOST, 0 误锁)`**；**`20261116` 全部 9 段零退化且 S9 小幅提升**——Mode A S1 保持 **`0/60` 误锁**，S2–S8 保持 **`406/428`（远距 S6–S8 `175/187`，0 LOST）**，S9 2 Hz 增至 **`89/93`（1P、0 LOST、RMS 降至 `0.0852 m`）**，S9 5 Hz 达 **`223/232`（0 LOST、CPU P95 降至 `15.25 ms`）**，Mode B S1 (50/100/150f) 保持 **`6 / 6 / 0`**、S9 保持 **`73/2/0`**。自动化回归：定向细线 pytest **167 passed / 2 skipped / 0 failed**（含新增 8 项 `SYNTHETIC` 专项对抗测试 `test_na70_core_wire_v8_modeb_far.py`）、ROS2 桥接单测 **3/3 passed**、前端 `npm run build` 通过。`1125` 场景分区诊断不代表独立真值精度；W1 真实点级归属、独立测绘端点真值、硬件时间同步与 Jetson Orin Nano 真机实时性能均严格保持 `NOT_EVALUATED`。

2026-11-26 1125 七朝向固定站位真实操场点云拼接与地面/结构建模（`REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED`）：使用 `radar_capture_data/1125` 中 7 段 60 s 固定站位静止扫描（最左 `-20.60°`、边边左 `-43.53°`、偏左 `-61.69°`、正中 `-85.09°`、偏右 `-108.60°`、偏偏右 `-128.29°`、最右 `-151.27°`，覆盖约 131°，未触碰同目录 3 段细线数据），统一经 `web/backend/decoder.py` 解码并复用 `na70_core` 既有核心与 `map_quality.py`，新增可复用多朝向模块 `packages/na70_core/na70_core/station_multiview.py`（配置 `station_multiview.yaml` `na70-station-multiview-v1`）与离线构建工具 `tools/build_na70_seven_heading_map.py`：① **单段静态累积去移动目标**：在地面法向 `[0.15, 2.50 m]` 人高带做距离自适应 30×2 s 分箱持久性过滤，共剔除跑道跑者与场内移动行人 `836,535` 点（`4.19%`），7 段 0.10 m 静态融合共 **4,838,821 点**；② **IMU 3D 初值 + 多尺度纯旋转 SO(3) GICP + 7 段全局联合优化**：联立 7 段静止 IMU 四元数与确定性 RANSAC 地面法向求得共享候选安装旋转 `R_IL`（7 段重力对齐 RMS **`0.109°`**，含 `最左` 7.3° 俯仰/横滚偏斜），在 `1.0→0.5→0.25 m` 金字塔执行同步双向解析 SO(3) GICP（附 `|t|<=0.10 m` 近零平移 SE(3) 消融对照）并以 `正中` 为锚点做 13 条多跳边全局联合优化——6 组相邻对重叠 P50 全部改善，其中 `偏右↔偏偏右` P50 由 `0.355→0.143 m`、P95 由 `1.491→0.578 m`、`≤0.30 m` 占比由 `45.5%→84.1%`；前 5 组相邻对达 P50 `0.127–0.143 m` / P95 `0.405–0.578 m` / 双向角差 `0.019°–0.056°`；**全部 5 个 3-cycle 闭合环路误差 `0.0021°–0.0656°`**；③ **地面/结构建模与 `map_quality` 质量门禁**：全局地面平面倾斜 `0.0797°`（三脚架离地 `2.233 m`，`map_quality.plane_evaluation` P50 `0.0576 m` / 93.6% ≤0.15 m），2 m DEM 覆盖 `17,308 m²`（σ `0.0657 m`），结合相对高度与回波强度完成草坪/跑道/南北球门候选/护栏/看台/远处高层立面候选分区；门禁判定 **6 PASS / 1 DEGRADED**——`最右`（S6）因原始回波仅约 `正中` 28%、重叠区以树冠与稀疏边缘为主（P50 `0.219 m` / P95 `1.166 m` / 双向 `0.306°`）诚实标为 **`DEGRADED`** 且不静默丢弃；④ **证据包与 WebUI 接入**：完整证据包（`REPORT.md`、`metrics.json`、`manifest.json`、源码快照、5 张高清 BEV/诊断图、零 CDN 离线 WebGL2 `viewer.html` 及本地 PLY/NPZ）落盘至 [1125 七朝向操场建图报告](evidence/slam/20261126-1125-seven-heading-v1/REPORT.md)；新增 `web/backend/station_multiview_api.py` 与前端 `StationMultiviewPanel.tsx` 接入主站位建图页。回归验证：`npm run build` 通过，建图与站位相关 pytest **73 passed / 0 failed**（含新增 6 项 `SYNTHETIC` 与 API 专项测试 `test_na70_station_multiview.py`），实盘 FastAPI 探活通过。绝对三维精度、独立测绘真值、硬件时间同步（当前 IMU 为主机接收等级 C）、冻结外参 `calibration_frozen.yaml` 与 Jetson 实时性能均严格保持 `NOT_EVALUATED`。

2026-11-26 操场细线算法 v7（时空去趋势跑者拖尾过滤 + 失衡体素均衡短绳起批 + 持线人锚定轴向 3D 去畸变，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：针对 `radar_capture_data/1125` 新采集的 3 段短绳实测（裸绳仅约 2.25–2.50 m、持线人间距 ~3.45 m、单端持线人与绳体点数失衡达 55:1、近/远跑道密集跑者拖尾与 S3 纯沿轴左右横移导致长窗拖尾失效），在统一核心 `packages/na70_core/na70_core/wire/` 升级独立配置至 `wire_playground.yaml` `na70-wire-playground-config-v7`（SHA-256 `c83fcb5eee96dfc4…`，向后兼容 `v1`–`v6`）：① **时空去趋势跑者拖尾过滤**：`validation.py` 新增 `evaluate_motion_smear()`（对未平移原始支撑沿轴拟合 `s(t)`，综合 `1.25–6.50 m/s` 速度带、相关性 `>=0.78`、去趋势跨度 `<=1.45 m` / 比值 `<=0.52` 及抗旁人离群核与单帧紧凑度，彻底拦截近/远跑道跑者拖尾，同时完整保留静止/径向/沿轴真绳及高视速度 `>7 m/s` Risley 扫描瓣）；② **失衡体素均衡提议与门控短绳起批**：`proposal_pca.py`/`proposal_hough.py` 仅在原始 PCA 失败且体素密度失衡 `>=4×` 时触发 `0.25 m` 体素均衡回退（防 55:1 持线人拉竖主轴而不引入空场误提），`holder_separation.py` 仅在短双持线人（间距 `<=5.5 m`）或短单持线人核心（`<=3.5 m`）启用自适应收紧剥离半径（`0.44–0.65 m`，长绳维持全半径零退化），`pipeline.py` 新增 `acquire_max_body_vertical_spread_m=0.44` 及双持线人/成熟窗超净短绳（`>=1.85 m`）门控起批，并修复 `tracking.py` 短命失锁轨阻塞全 FOV 重捕问题；③ **持线人锚定因果轴向速度估计与 `HOLDER_AXIAL_3D` 去畸变**：`tracking.py` 通过 1 对 1 持线人质心匹配（双人一致性校验 `<=1.2 m`）因果估计 `holder_axial_vel_mps`（同步支持 `apply_ego_pose_delta()` 符号与质心变换），`deskew.py` 激活 `HOLDER_AXIAL_3D` 3D 去畸变（保留 4D 精修垂直分量并与轴向合成），`pipeline.py` 在静止长窗转运动瞬间新增因果 `STATIC_SHORT_FALLBACK` 打破折返重捕循环；`wire_playground_api.py` 同步优先发现 `-short-axial-v7` 证据包。12 段实测联合无退化证据包落盘至 [v7 全 9 段验证报告](evidence/thin-wire/20261126-short-axial-v7/REPORT.md) 与 [1125 短绳 3 段对照报告](evidence/thin-wire/20261126-short-axial-v7/1125_REPORT.md)（未覆盖任何历史证据目录）：**全部因果不变量审计 0 违例**（`20261116` 4,127 次 + `1125` 1,104 次 = 5,231 次更新 0 违例）；**`1125` 短绳 3 段**（`CleanBG` 跨段持久静态背景诊断）——S1 静止真绳由 v6 `0/120`（45 次跑道误锁、55 LOST）跃升至 **`105/120`（+12P = 97.5%、0 跑道误锁、0 LOST、RMS `0.071 m`）**，S2 往远处走由 v6 `0/106`（67 次误锁）跃升至 **`73/106`（+17P = 84.9%、0 跑道误锁、`36.0–74.8 m`、`PERP` 去畸变 28 次）**，S3 左右纯沿轴横移由 v6 `76/110` 提升至 **`92/110`（+14P = 96.4%、0 跑道误锁、`HOLDER_AXIAL_3D` 触发 33 次覆盖去返双向）**，Mode B 50f 零外部背景 S2/S3 同样实现 **0 跑道误锁**（S2 `53+20P`、S3 `47+8P`）；**`20261116` 全部 9 段零退化且多项提升**——Mode A S1 空场 6 套件全为 **`0/60` 误锁**，S2–S8 静止合计由 v6 `401/428` 增至 **`406/428`（94.9%，远距 S6–S8 `175/187` = 93.6%，0 LOST，0 误触发去畸变，全段绳长锁定准确保持 7.6–8.5 m）**，S9 跑动 2 Hz 增至 **`88/93`（仅 1P、0 LOST、0 REACQUIRED）**、5 Hz `223/232`（0 LOST，CPU P95 降至 **`22.3 ms`**），Mode B S1 (50f/100f/150f) 远墙误锁降至 **`6 / 6 / 0`**、S9 增至 **`73/2/0`**。自动化回归：定向细线/v7/API/实时流 pytest **162 passed / 2 skipped / 0 failed**（含新增 6 项 `SYNTHETIC` 专项对抗测试 `test_na70_core_wire_v7_short_axial.py`）、ROS2 桥接单测 **3/3 passed**、前端 `npm run build` 通过、后端全量 pytest **739 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境性失败，0 新增回归）。W1 真实点级归属、独立测绘真值端点精度、`1125` 场景分区诊断外推泛化性、硬件时间同步（当前 IMU 为主机接收等级 C）与 Jetson Orin Nano 真机实时性能仍严格保持 `NOT_EVALUATED`。

2026-11-25 操场细线算法 v6 因果绳长恒定锁定与双置信度模型（`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：针对用户提出的物理不变量要求（绳子不会变长、不会变短；锁定需给出置信度，长度变化优先判别是否为雷达局部漏扫、不贸然缩减识别绳长），在统一核心 `packages/na70_core/na70_core/wire/` 升级配置至 `wire_playground.yaml` `na70-wire-playground-config-v6`（SHA-256 `c185ebea1c973ff1…`，向后兼容 `v1`–`v5`）：① `CausalVelocityWireTracker` 新增严格因果双置信度（`track_confidence` 目标锁定置信度与 `length_confidence` 绳长置信度，滑行衰减、失锁清零同时保留重锁长度记忆）及不可伸长/不可缩短约束引擎 `_resolve_inextensible_length()`；② 当窗实测跨度偏离锁定绳长时，优先依据端点内缩、预测区间子集、双持线人间距与扫描稀疏度判别为雷达局部漏扫（`RADAR_PARTIAL_SCAN_SHORT`）并保持锁定绳长不缩水，通过闭式端点锚定区间 `clip(anchor_s_lo, min(a,b), max(a,b))` 与短窗方向角阻尼将完整绳段精确落位到当窗实测 3D 线上；已锁定后出现异常拉长则判别为端杂点/未剥离持线人（`CLUTTER_OR_HOLDER_ELONGATION`）并自动裁除污染端（仅初期低置信未扫全阶段允许 `INITIAL_FULL_REVEAL_GROWTH` 向上收敛），同时每帧诚实保留 `raw_observed_segment_m` / `raw_observed_span_m` 原始支撑；③ 同步修复多目标主轨在 `enforce_direct_age()` 过期时不静默切至滑行副轨的因果边界问题，并全链路透传至 WebUI `/wire/`（自动优先加载 `20261125-length-lock-v6` 并叠加显示原始漏扫局部段）、实时 UDP 页与 ROS2 节点。新证据包与 1.0× 实时 HD 对比视频落盘至 [v6 绳长锁定验证报告](evidence/thin-wire/20261125-length-lock-v6/REPORT.md) 与 [S9 v6 对比效果 MP4](evidence/thin-wire/20261125-length-lock-v6/figures/s9_length_lock_v6_demo.mp4)（未覆盖任何历史证据）：全 9 段 7 套件因果审计 **4,127 次更新 0 违例**；Mode A S1 空场保持 **`0/60` 误锁**，S2–S8 静止段直接拟合由 v5 `387/428` 增至 **`401/428`（93.7%，+14 帧、0 LOST，远距 S6–S8 `169/187`）**、绳长标准差由 `1.54–2.26 m` 降至 **`0.004–0.047 m`**（S3/S4 含初捕扫全收敛）；S9 跑动 2 Hz 保持 **`86/3/0`（0 LOST，RMS `0.0780 m`，0.5 s 法向预测由 `0.121 m` 降至 `0.112 m`）**，识别绳长标准差由 `1.907 m` 降至 **`0.092 m`（锁定后恒稳 `8.12–8.23 m`，拦截 67 次局部漏扫）**，**沿轴中点预测偏移由 `0.833 m` 暴降至 `0.111 m`（7.5× 提升）**；S9 5 Hz 达 **`226/232`（97.4%，0 LOST）**；Mode B S1 (50f/150f) 误锁降至 **`8 / 0`**，S9 增至 **`72/3/0`**。自动化回归：定向细线/v6/API/实时流 pytest **120 passed / 1 skipped / 0 failed**（含新增 6 项 `SYNTHETIC` 专项测试 `test_na70_core_wire_length_lock.py`）、ROS2 桥接单测 **3/3 passed**、前端 `npm run build` 通过。W1 真实点级归属、独立测绘端点精度、未见场景泛化 FPR、Jetson Orin Nano 真机实时性能与真实硬件移动自运动补偿仍严格保持 `NOT_EVALUATED`。

2026-11-25 操场细线算法 v5 全链路优化与 ROS2 Humble 集成（热路径加速 + 垂度/P6 SE(3) 自运动合同 + 多目标可视化 + WSL2 Humble 实况闭环，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：在 v4 基础上推进四条主线（独立配置升级为 `wire_playground.yaml` `na70-wire-playground-config-v5` / SHA-256 `1554b0acba78f667…`，向后兼容 `v1`–`v4`）：① **热路径进一步加速**：`background.py` 新增 `_fast_unique_int64`（避开 NumPy 2.5 `_unique_hash`，提速 ~3.7×）、3D AABB 走廊预过滤与 `assume_finite` 零拷贝路径，`holder_separation.py` 实现小簇直算 + 大簇体素压缩连通分量，`validation.py` 单次排序同算横向/竖向扩展并直接解 2×2 垂度正规方程，`pipeline.py` 去重连续重叠走廊锚点，Mode A 全 9 段总墙钟耗时再降 42%（17.5→10.0 s），P50/P95/P99 达 **`4.97 / 17.18 / 32.44 ms`（较 v3 P95 6.8×、P99 7.3× 提速）**；② **P2 垂度透传与 P6 严格质量门控自运动补偿合同**：全链路输出重力对齐抛物线垂度 `sag_amplitude_m`（新增 `sagging_catenary_wire_50m` `SYNTHETIC` 夹具验证），新增 `packages/na70_core/na70_core/wire/ego_motion.py` 与 `CausalVelocityWireTracker.apply_ego_pose_delta()`，严格拒绝主机时间等级 C（`UNOBSERVABLE_TIME_GRADE`）、未标定外参（`UNOBSERVABLE_EXTRINSIC`）或超预算位姿，仅在验证通过的硬件同步位姿下对因果窗口点云与跟踪器状态同步实施 SE(3) 刚体变换（`COMPENSATED_SE3`，经 `SYNTHETIC` 俯仰/偏航移动雷达测试验证）；③ **WebUI `/wire/` 与实时 UDP 页多目标/亚毫秒 E2E 升级**：`tools/na70_live_web/server.py` 改用 `perf_counter()` 消除 Windows 15.6 ms E2E 量化并新增 `--update-step`（支持 2 Hz / 5 Hz），`index.html` 与 `RopeReplay.tsx` 补齐多目标轨迹绘制、垂度、`4D 精修` 与 `E2E P50/P95`；④ **正式 ROS2 Humble 封装包与 WSL2 实况验证**：新增零重复封装包 `ROS2/src/na70_wire_tracker/`（支持 `double_wedge_driver/msg/CustomMsg` 与 `PointCloud2`，发布 `/na70_wire/status_json`、RViz2 `/na70_wire/markers` 与 `/na70_wire/reset_background`），WSL2 Ubuntu 22.04 / ROS2 Humble `colcon build` 与 1.0× S9 200 帧实况话题闭环通过（**40/40 零丢包、35 次 `MEASURED`、32 次去畸变、0 LOST、WSL2 P50/P95 = `6.97 / 21.51 ms`**，`WSL2_HUMBLE_INTEGRATION_ONLY`）。新证据包落盘至 [v5 全链路验证报告](evidence/thin-wire/20261125-opt-v5/REPORT.md)（未覆盖任何历史证据）：全 9 段因果审计 **4,127 次更新 0 违例**，Mode A 精度零退化（S1 `0/60`、S2–S8 `387/428`、S9 `86/3/0` RMS `0.0795 m`），Mode B S1 误锁 `9`（150f 归零）、S2–S8 远墙误锁 `11`（-88.2%）、S9 `71/4/0`；1.0× S9 UDP 2368 闭环压测（`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`）均 463/463 零丢包、0 LOST——2 Hz 处理 P50/P95/P99 = **`6.96 / 17.18 / 28.13 ms`**、亚毫秒 E2E P50/P95 = **`7.05 / 17.24 ms`**（峰值 RSS `161.67 MB`），5 Hz 处理 P50/P95/P99 = **`7.58 / 11.81 / 15.64 ms`**、E2E P95 = **`11.90 ms`**（提前锁定至 81.69 m）；真实 Chrome 双页校验（`/wire/` 自动加载 `20261125-opt-v5` 与实时 UDP 2368 页）均 **0 `pageerror` / 0 `console.error` / 0 HTTP 错误**；自动化回归定向细线/v5/实时流 pytest **69 passed / 0 failed**、ROS2 桥接单测 Windows & WSL2 均 **3/3 passed**、后端全量 pytest **727 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境失败，0 新增回归）、前端 `npm run build` 通过。W1 真实点级归属、独立测绘端点精度、未见场景泛化 FPR、Jetson Orin Nano 真机实时性能与真实硬件移动自运动补偿仍严格保持 `NOT_EVALUATED`。

2026-11-25 操场细线算法 v4 综合优化（极速矢量化 + Mode B 远墙根治 + 包级/4D 去畸变 + 卡尔曼多目标，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：在统一核心 `packages/na70_core/na70_core/wire/` 完成三阶段算法与工程优化（独立配置升级为 `wire_playground.yaml` `na70-wire-playground-config-v4` / SHA-256 `ab6894e3529b0555…`，向后兼容 `v1`/`v2`/`v3`）：① **P0 算力与长尾延迟优化**：用确定性矢量化 NumPy RANSAC 与单次 `argsort` 分箱替代 `pyransac3d` Python 循环（`fit_line_median_ridge` 单项提速约 22×），连通分量升级为 `cKDTree.query_pairs` + `scipy.sparse.csgraph.connected_components`（超 200 点体素加速），`OnlineVoxelBackground` 改用 1D 打包键位运算膨胀、平方范数距离过滤与排序数组 `searchsorted` 查询，`pipeline.py` 增加局部走廊命中短路与空场 `10f→5f` 预剪枝；② **Mode B 远墙误锁根治**：地面 RANSAC 拟合保持 `[8, 95 m]` 零退化，而范围一致性验证剖面扩至 `profile_max_range_m=120.0 m`，在可靠距离内强制候选中值/端点击穿地面门禁（拒绝擦地斜射线），叠加 `>=85 m` 非地面高处体素 3D 远场背景邻接与保守未锁定在线静物学习（`hits>=18, span>=22f`）；③ **动态精度与多目标架构升级**：全链路接入 100 包级帧内时间偏移（PCAP 捕获时间 / UDP 单调到达时间，严格 `<= 0`）、因果贝叶斯岭正则 Huber-IRLS 4D 时空速度微调（`min_rms_gain=0.025 m`）、修复锐利去畸变剥离持线人导致的 `SPAN_COLLAPSED` 误回退，并将 `CausalVelocityWireTracker` 升级为 2×2 垂直轴自适应卡尔曼滤波（`2.5σ` 机动新息膨胀）+ 匈牙利 1 对 1 关联多目标槽位（`max_tracks=8`）。全 9 段新证据包落盘至 [v4 综合优化验证报告](evidence/thin-wire/20261125-opt-v4/REPORT.md)（未覆盖既有历史证据）：因果审计 **4,127 次更新 0 违例**；Mode A 全 9 段 Windows 离线 CPU 耗时由 v3 `16.37 / 116.43 / 236.47 ms` 降至 **P50/P95/P99 = `4.77 / 17.72 / 40.73 ms`（P95 6.6× 提速）**，S9 P95 由 `152.6 ms` 降至 **`16.6 ms`（9.2× 提速）**；Mode A S1 保持 **0/60 误锁**，S2–S8 静止保持 **`387/428`（远距 S6–S8 `164/187`、0 LOST、0 误触发）**，S9 跑动由 v3 `83/2/0` 增至 **`86/3/0`（0 LOST，去畸变 81/86）**、正交 RMS 中位由 `0.0924 m` 降至 **`0.0795 m`（-14.0%）**、0.5 s 法向预测 `0.121 / 0.072 m`（同起跑段 `f>=35` 为 `0.111 / 0.069 m`，RMS `0.0781 m`）；S9 5 Hz 高频诊断（`update_step_frames=2`）达 **`223/232`（96.1%，0 LOST，P95 `9.6 ms`，因果审计通过）**；Mode B 50 帧自建背景 S1 远墙误锁由 `40` 降至 **`9`（-77.5%，150 帧归零）**，S2–S8 远墙（≥93 m）误锁合计由 `93` 降至 **`11`（-88.2%）**，S9 真实目标由 `68/0/0` 增至 **`71/4/0`**。1.0× S9 PCAP → 本机 UDP 2368 闭环压测（`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`）463/463 帧 **0 丢帧、0 LOST**，处理耗时 P50/P95/P99 = **`7.45 / 17.22 / 31.04 ms`（P95 6.2× 提速）**、E2E P95 **`16.0 ms`**、峰值 RSS 由 `336.38 MB` 降至 **`160.04 MB`（-52.4%）**。自动化回归：定向细线/实时流 pytest **63 passed / 0 failed**（含 `test_na70_core_wire_v4_optimizations.py` 6 项 `SYNTHETIC` 专项测试）；后端全量 pytest **721 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境失败，0 新增回归）；前端 `npm run build` 与 WebUI 自动发现 `20261125-opt-v4` 通过。W1 真实点级归属、独立测绘端点精度、未见场景泛化 FPR、Jetson Orin Nano 真机性能及移动载体自运动补偿仍严格保持 `NOT_EVALUATED`。

2026-11-24 操场细线速度+距离因果自适应滑窗与双尺度未锁定回退（v3，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：先完成固定叠加帧数（`W = 1..25` 帧 × 去畸变开/关，全 9 段实测 216 组 / 13,944 次更新 + 按 NA70 点密度标定的 21 组 `SYNTHETIC` 速度 0–3.5 m/s × 距离 × 加减速/急停/急反折压测）与 8 套因果动态调窗策略正面对照（见 [多帧叠加窗长实验报告](evidence/thin-wire/20261124-window-frames-sweep-v1/REPORT.md)），证实无单一固定窗可通吃全场景（`W ≥ 12` 引入 S1 空场 2–7 次误锁且高速/机动退化；无去畸变纯按速度缩窗在 S9 爆发 17 次 LOST），随后将帕累托最优的「速度+距离联合因果调窗 + 未锁定双尺度回退（`10f → 5f`）」合入统一核心 `packages/na70_core/na70_core/wire/`：独立配置升级为 `wire_playground.yaml` `na70-wire-playground-config-v3` / SHA-256 `19c31f205bdf912d…`（向后兼容 `v1`/`v2`），未锁定 `init=10f`（0 候选时同帧因果回退 5f）、静止按距 `5/10/15f`（`<45 / <62 / ≥62 m`）、去畸变移动按速+距 `14/10/8/6f`（远距保底 `8f`），并全链路透传 `window_policy_reason`。同步更新 `wire_playground_api.py`、`RopeReplay.tsx`、`tools/na70_live_web/`、`tools/run_playground_wire_tracker.py` 及 `test_na70_core_wire_deskew.py`：定向细线/实时流 pytest **138 passed / 2 skipped / 0 failed**；后端全量 pytest **715 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境失败，0 新增回归）；前端 `npm run build` 通过。全 9 段新证据包落盘至 [自适应滑窗验证报告](evidence/thin-wire/20261124-adaptive-window-v1/REPORT.md)（未覆盖既有历史证据）：因果审计 **4,127 次更新 0 违例**；Mode A 全部组合 S1 空场保持 **0/60 误锁**，S2–S8 静止段 0 次误触发去畸变、合计直接拟合由 v2 `339/428`（22 次 LOST）提升至 **`387/428`（90.4%，0 LOST，远距 S6–S8 由 123 增至 164/+33%）**；S9 跑动由 v2 `76/7/4` 提升至 **`83/2/0`（0 次 LOST，去畸变触发 77/83）**，全 9 段 Mode A 动态实现 **0 LOST**，S9 RMS 中位 **0.0924 m**、0.5 s 法向预测均值/中位 **0.113 / 0.066 m**、斜距均值 **0.154 m**、沿轴中点偏移 **0.770 m**；Mode B 50 帧自建背景 S9 由 `61/4/2` 提升至 **`68/0/0`**；Windows 离线 CPU 全 9 段 P50 降至 **16.37 ms**（P95/P99 = 116.43 / 236.47 ms）。1.0× S9 PCAP → 本机 UDP 2368 闭环压测（`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`）463/463 帧 **0 丢帧**、采样 **0 次 LOST**（`MEASURED=160 / PRED=4`）、去畸变激活 146 次、P50/P95 = **22.50 / 106.18 ms**（E2E P50/P95 = 32.0 / 100.0 ms）、RSS `76.15→119.88 MB`；真实 Chrome 双页校验 WebUI `/wire/`（自动加载 `20261124-adaptive-window-v1`，S9 14f 远慢扩窗 / 10f 中速、S8 15f 远距扩窗、S2 5f 配平复算、S1 空场）与实时 UDP 页均 **0 `pageerror` / 0 `console.error` / 0 HTTP 错误**。W1 真实点级归属、独立测绘端点精度、未见场景泛化 FPR、Jetson Orin Nano 真机性能及移动载体自运动补偿仍严格保持 `NOT_EVALUATED`。

2026-11-24 操场细线因果点级速度去畸变（Point-Level Velocity De-skewing，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：在无先验核心 `packages/na70_core/na70_core/wire/` 上新增严格因果点级速度去畸变能力（独立配置升级为 `wire_playground.yaml` `na70-wire-playground-config-v2` / SHA-256 `915df67e0025a0ee…`，兼容 `v1`）：新增纯因果模块 `deskew.py`（仅取 `frame < current_frame` 已锁定跟踪器的垂直绳轴法向速度 `v_perp`，配置门限 `min_speed_mps=0.35` / `max_speed_mps=3.5` / `axial_vel_weight=0.0`，防御时间戳倒退/跳变/NaN 而不改写缓冲区原始坐标与 `raw_point_indices`）、`CausalVelocityWireTracker` 区分 `measurement_time_s` 并在去畸变↔未去畸变切换及重捕时按真实时间差更新避免速度尖峰、`PlaygroundWireEngine` 实施双假设搜索（10 帧去畸变 vs 原点云）+ 急停/折返 5 帧回退 + 展开窗跨帧唯一帧数新鲜度门禁 + 原始坐标背景邻接校验。补充 5 类 `SYNTHETIC` 夹具（30°/60°/90° 高速斜向移动、急停与折返对抗）及 `web/tests/test_na70_core_wire_deskew.py`：定向细线/实时流 pytest **119 passed / 2 skipped / 0 failed**；后端全量 pytest **712 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境失败，0 新增回归）；前端 `npm run build` 通过。`radar_capture_data/20261116` 全 9 段同口径消融对比落盘至新目录 [速度去畸变验证报告](evidence/thin-wire/20261124-velocity-deskew-v1/REPORT.md)（未覆盖既有 `20261124-prior-free-ab-v1`）：因果不变量审计 **4,127 次更新 0 违例**；Mode A 全部消融组合在 S1 空场留出保持 **0/60 误锁**，S2–S8 静止段 **0 次**错误触发去畸变、连续性零回退；S9 跑动段动态模式由基线（5f/动态 40/93、失锁 15、RMS 0.1029 m、0.5 s 法向误差 0.212 m；10f 69/93、RMS 0.1371 m、法向误差 0.349 m）提升至 **76/93 直接拟合（仅 7 次预测、4 次失锁，去畸变触发 69/76）**，线身正交 RMS 中位降至 **0.0926 m**，0.5 s 法向预测均值/中位降至 **0.122 / 0.080 m**（原地保持 0.646 m）、斜距均值 **0.173 m**、滑行重锁法向 **0.118 m**（n=3）；客观保留单段扫窗下的沿轴孔径中点偏移均值 **0.832 m**；Windows 本机 CPU 耗时全 9 段 P50/P95/P99 = **23.78 / 104.68 / 209.54 ms**。WebUI `/wire/` 与 `tools/na70_live_web/` 已透传 `deskew_*` 状态并完成 1.0× S9 PCAP → UDP 2368 闭环压测（463/463 帧、**0 丢帧**、采样去畸变激活 133 次、RSS 76.12→120.97 MB、P50/P95=32.64/105.46 ms，`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`）与真实 Chrome 验证（WebUI `/wire/` 与实时 UDP 页均 **0 `pageerror` / 0 `console.error` / 0 HTTP 错误**）。W1 真实点级归属、独立测绘端点精度、未见场景泛化 FPR、Jetson Orin Nano 真机性能及移动载体自运动补偿仍严格保持 `NOT_EVALUATED`。

2026-11-24 操场细线无先验统一追踪系统（M0→M5，`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`）：在 `packages/na70_core/na70_core/wire/` 完成去固定方位扇区、固定高度带与固定线方向先验的统一因果追踪核心（独立配置 `wire_playground.yaml`、`OnlineVoxelBackground`/`OnlineStaticMap` + 任意方向 3D 走廊保护 + 水平背景邻接防远墙泄漏、无先验候选地面 `GROUND_RELIABLE/DEGRADED_FAR/UNKNOWN`、分层球面 Hough + 3D-CC PCA 融合提议、抗偏置中位数脊线 pyRANSAC、端部持线人团块剥离、严格 10 帧限龄阻尼 α-β 速度滤波跟踪器与 5/8 帧动态切窗）。合成对抗矩阵（含斜向 30°/60°/90° 静止/移动、双持线人剥离、无绳双跑者与近球门/围网行人负例及遮挡重捕，标注 `SYNTHETIC`）与定向细线/实时流 pytest **109 passed / 2 skipped**；后端全量 pytest **702 passed / 3 skipped / 2 failed**（仅缺本地 `1.pcap`/`2.pcap` 的既有环境失败，0 新增回归）；前端 `npm run build` 通过。`radar_capture_data/20261116` 全 9 段离线 A/B 对照落盘至新目录 [无先验对照报告](evidence/thin-wire/20261124-prior-free-ab-v1/REPORT.md)（未覆盖旧证据）：因果不变量审计 **2,384 次更新 0 违例**；Mode A 彻底移除扇区/方向先验后 S1 无绳留出（300–595）**0/60 误锁**，S2–S8 自动锁定 31.2–82.0 m 且 77%–100% 直接拟合分离持线人，S9 跑动 5 帧/动态直接拟合 41/93（预测 32、失锁 14，移除了旧基线 30 帧历史补拟合，诚实保留短窗稀疏缺口差距）、10 帧达 71/93（高于旧固定先验 10 帧 54/93，仅 2 次失锁），Windows CPU 耗时 P50/P95/P99 = 16.74/73.06/139.81 ms；Mode B 无空场 PCAP 50 帧自建背景在 S9 自动捕获跟踪 72.7→25.0 m，S1 收敛扫描确认 150 帧（15 s）空场可使 104–116 m 远墙误锁归零。同一 `PlaygroundWireEngine` 核心已接入 WebUI `/wire/`（`/api/wire/playground/*` + `PlaygroundWireReplay`，顺修 `WireDetectionPanel.tsx` 双 `/api/api` 路径缺陷）与本机回环 `tools/na70_live_web/server.py`（UDP 2368 双线程，严格绑定 `127.0.0.1`，配 `tools/replay_pcap_to_udp.py`）：1.0× 回放第 9 段全片 463 帧零丢包（P50 13.54 ms / P95 78.86 ms / P99 91.75 ms，RSS 106.6→120.6 MB，`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`），真实 Chrome 校验 `/wire/` 与实时 UDP 页均为 **0 `pageerror` / 0 `console.error`**。同步输出一页现场补采与真机部署指引 [操场细线泛化采集卡](evidence/thin-wire/20261124-prior-free-ab-v1/操场细线泛化采集卡.md)。W1 真实点级归属、独立未见场景泛化 FPR 与测绘端点误差、Jetson Orin Nano 真机实时性能及移动载体自运动补偿（待 IMU-雷达硬件同步与 `calibration_frozen.yaml`）均严格保持 `NOT_EVALUATED`。

2026-11-19 操场仿真与实测远处高层立面建模：先完成两版 **SYNTHETIC** 双楔非重复扫描操场与后方楼群多站覆盖及补全仿真（重放真实角码序列，区分模拟回波、拟合地面与结构先验，见 [操场仿真](evidence/slam/20261119-playground-synthetic-v1/REPORT.md)、[校园楼群仿真](evidence/slam/20261119-playground-campus-synthetic-v2/REPORT.md)）。随后针对 2026-11-11 真实固定点四段合并点云开展斜距 ≥190 m 远处高层回波诊断，定位 F1/F2/F3/R1 四个片区（斜距中位 299.1–324.7 m，见 [远处高层诊断](evidence/slam/20261119-real-far-facades-v1/REPORT.md)），并分别从单一停留段按奇偶帧交叉支撑生成实测局部竖直立面网格（1,628 个 1 m 支撑网格 / 3,256 三角面，奇数帧 0.75 m 门内 P95 残差 0.67–0.71 m，导出 OBJ 与逐点来源 NPZ），配套整理主席台单站前方 180° 补采方案，见 [实测立面模型报告](evidence/slam/20261119-real-facade-model-v1/REPORT.md) 与 [单站现场采集卡](evidence/slam/20261119-real-facade-model-v1/现场采集卡.md)。状态为 `REAL_DATA_LOCAL_FACADE_MESH_DIAGNOSTIC`，楼栋真实归属与绝对精度未独立核对，不改变细线感知主线。

2026-11-18 动态警戒线下一更新端点预测与全场配平回放：回放 API 在连续两次直接拟合且当前为 `TRACKING` 时按帧匀速外推下一更新端点；第 9 段跑动开发数据 5 帧窗（42 次可比更新）外推平均端点差 0.533 m，低于沿用上一位置 0.626 m，10 帧窗（31 次）为 0.370 m 对 0.444 m，第 1 段无绳两档均 0 次预测；`test_rope_demo_api.py` 3 项通过、前端构建通过，见 [端点预测报告](evidence/thin-wire/20261118-endpoint-forecast/REPORT.md)。同日另导出基于 5 帧结果的持线人/绳形候选探索回放（`tools/rope_holder_shape_probe.py`）与配平全场点云+预测离线 HTML（`tools/rope_full_scene_replay.py`）。数值仅衡量与后续拟合一致性，不代表真实端点误差、独立人员关联或现场实时性能。

2026-11-17 细线因果跟踪修复与六档窗口对照：修复跟踪器限龄与回放因果问题——超 10 帧无直接拟合改走 `LOST/REACQUIRED`（历史补拟合不重置漏测计数）、第 1 段前 300 帧背景训练与评测隔离、前端按帧响应推进；第 9 段 5 帧 93 次更新为 1 ACQUIRED / 59 TRACKING / 10 历史 / 11 预测 / 3 LOST / 5 REACQUIRED，第 1 段 300–595 共 60 次更新均为 BOOTSTRAP/NO_TARGET，6 项测试、不变量审计与 Chrome 实测通过，见 [因果修复报告](evidence/thin-wire/20261117-causal-fix-v1/REPORT.md)。同日以修复后跟踪器重跑第 2 段近距静止、第 8 段远距静止和第 9 段移动的 **1/3/5/8/10/20 帧**六档对照，输出同步交互 HTML、录屏 MP4 及无框点云对照：移动段 5 帧直接拟合最多（59/83），近距 5 帧 49/49，远距 8 帧 51/51；仍存在固定扇区、方向和第 1 段背景先验，为 `REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`，不代表真实识别率或通用最短帧数。见 [六档窗口对照报告](evidence/thin-wire/20261117-window-demo-v1/REPORT.md) 与 [无框对照报告](evidence/thin-wire/20261117-window-demo-nobox-v1/REPORT.md)。

2026-11-16 细线 P0/P3 补档、配平复核与因果回放接入：冻结九段开发清单并发现第 3 段帧 303/包 14、第 8 段帧 191/包 48 设备时间回退；复核第 2 段 5%/95% 框外候选；Web 显示改为整体旋转配平（状态 `GROUND_UNKNOWN`，不作高度硬过滤），见 [P0/Web 配平与端点复核](evidence/thin-wire/20261116-p0-ui-level-audit-v1/REPORT.md)。补齐 2/3/4/6/7/8/9/15 帧窗口对照（静止段 8 帧首次各段均达事后 90% 口径，跑动 5 帧 63/83 最高），统计第 2–8 段绳长约 8.6 m 及 5 s ±0.10 m 走廊每米点数（31 m 中位 42 点/米、82 m 中位 19 点/米，第 1 段 0 点），并把第 1/9 段 f05/f10 因果离线结果接入 WebUI 滚动回放，见 [窗口补档报告](evidence/thin-wire/20261116-window-increment-v1/REPORT.md)、[绳长与每米点数报告](evidence/thin-wire/20261116-rope-length-permetre-v1/REPORT.md) 与 [因果回放接入报告](evidence/thin-wire/20261116-causal-ui-v1/REPORT.md)。仍无独立真值，W1 真实归属保持 `NOT_EVALUATED`。

2026-11-16 细线路线重新整理：新增 [细线识别统一开发计划](NA70_细线识别统一开发计划_20261116.md) 和 [开发 AI 执行提示词](NA70_细线开发AI执行提示词_20261116.md)。本次仅整理计划，未执行新的识别实验或阶段验收；原 W1–W5 与历史证据保留，后续细线任务按统一计划的 P0–P6 和证据边界执行。

2026-11-16 用户建议地面拟合与离地高度筛选：第一包拟合候选平面，用户标注的第二、第三包端点到该面的法向距离约 1.07–1.48 m；探索性 0.5–2 m 筛选减少无绳背景候选，但 5/5 个无绳窗口仍有候选，远距平面一致性下降，未做物理地面或重力标定。见 [地面报告](evidence/thin-wire/20261116-rope-ground-plane/REPORT.md)。WebUI 提供显示层高度筛选和独立中段候选复核；中段筛选未应用地面门限，第9包仅 8/46 窗有足够支撑，余为 UNKNOWN，不能当作实时识别或人员分割。见 [中段报告](evidence/thin-wire/20261116-body-review-v1/REPORT.md)。

2026-11-16 硬件原始回波对照：用户说明绳径约2–3 cm，按第2/3段人工点击参考轴做2/3 cm假设投影带、1 m宽带的原始记录统计；真实发射方向缺失与中心轴厘米级位置不确定，均匀扫描数字只是未经验证的反事实模型，不能用于硬件检出率。第3段先前引导拟合中心相对点击轴横向约−0.398 m，窄带0点不代表无绳回波。结果及两张PNG见[采样与回波审计](evidence/thin-wire/20261116-sampling-opportunity-v1/REPORT.md)。

2026-11-16 八段窗口复核：固定扇区和线方向先验下，静止第2–8段按统一时段统计，10帧是所测1/5/10/20/30/50帧中首个使各段直接当前拟合比例均≥90%的档位（实际96%–100%）；第9段跑动5帧为63/83次、长窗明显下降。该阈值为事后描述，统计不等于识别准确率，未证明绳体归属、全视场检测或最少帧数。逐段原始回波PNG、状态和复现见[八段窗口报告](evidence/thin-wire/20261116-all-session-window-audit-v1/REPORT.md)。

2026-11-16 警戒绳逐包开发复核：用户更正第一包为无绳背景，其余有绳。第 2–8 包各一个 5 秒开发窗口出现约 30.6、39.8、47.6、55.7、64.8、73.3、81.9 m 的线形候选；搜索区域逐包事后选定，候选可能包含人员和背景，尚非独立真值或量程验收。跑动包 1 秒窗口按全片事后轨迹引导筛选 38/46 个候选，无绳宽区域 26/30 窗出现假候选，不是实时检测。第二、三包的单帧/0.5/1/2/5 秒走廊对照见 [时长报告](evidence/thin-wire/20261116-window-duration-compare-v2/REPORT.md)，逐包及跑动见 [逐包报告](evidence/thin-wire/20261116-far-rope-exploration/REPORT.md)、[跑动报告](evidence/thin-wire/20261116-running-wide-exploration/REPORT.md)。原 WebUI 导线工作台提供事后引导复核及该时长对照；2 秒不是已证明的最低时长。

2026-11-15 固定站位任务已实际执行：R0输入合同、B0/B1完整四段、R2共享正式API及持久化/重启/导出完成；完整13,155,394源点API与离线B1最大坐标差0、姿态差5.75e-14、ICP决策一致。E1比较217/110/46/12子图并报告覆盖损失；E2a真正多尺度相对同fit固定尺度对照无获采用候选，E2b全部拒绝，E3的66条候选没有可靠边、保持12组件并回退。正式默认保留B1。39项关键测试、前端构建和实际完整任务MAP浏览通过。见[冻结交付报告](evidence/slam/20261115-station-f0-v1/REPORT.md)与[运行指南](../docs/NA70_FIXED_STATION_MAPPING.md)。原脚本未改、原录制/失败/旧图保留；原PLY等价、物理安装/yaw轴/杆臂/硬件同步、独立结构真值及绝对精度均未验收。此前“尚未重建”记录仅作为当时历史状态保留。

2026-11-15 后续路线决定（原算法优先）：用户明确选择以 `build_lidar_slam.py` 为主，**先复现，再逐项补强**。已完成源码/输入/正式入口审查及官方资料复核，确认原脚本已有Tukey点到面ICP和两级对应门限，地面inlier索引错误已用SYNTHETIC最小检查复现；当前归档无原始PLY，输入等价性仍待核对。执行顺序更新为 R0输入合同 → R1原样/最小修复基线 → R2数值等价正式接入 → 静止子图、真正多尺度、求解内站位约束及联合图优化。详见[修订执行计划](NA70_固定点几何配准与SLAM升级计划_20261115.md)与[复现前审查](evidence/slam/20261115-original-baseline-review/REPORT.md)。本次仅完成计划与审查，原算法文件未改、新基线和增强尚未重建；以下同日第三方实跑与此前路线记录保留为历史证据。

2026-11-15 多方法实际出图：按用户要求，在同一末段往返录制上运行 FAST-LIO2、GLIM CPU 和两个 ROS2 社区移植版 Point-LIO/Voxel-SLAM。前三者有轨迹并统一重建/出图；Voxel-SLAM 仅收到 6 个不在源时轴内的姿态、finish 超时，没有可比地图。消除 0.15 m 前端的 PCL 索引溢出后，0.35 m FAST-LIO2 最大/末端估计位移 19.52/15.36 m，GLIM 16.18/9.87 m，Point-LIO 2.75/0.89 m；设备固定位置，均不能作精度验收。完整四元数 IMU 固定原点基线保留；不把该基线零位移冒充性能。见[实跑对照](evidence/slam/20261115-slam-method-comparison/REPORT.md)。固定点几何配准正式任务仍按升级计划推进，不因本次第三方试验自动完成。

2026-11-15 本轮建图方法升级决策：按用户明确要求及官方非重复扫描 SLAM 资料复核，这批同位置转动数据从 IMU 姿态叠加升级为“IMU 先验/静止段修正＋子图粗航向匹配＋多尺度精配准＋多子图一致性与联合优化”，以[固定点几何配准与 SLAM 升级计划](NA70_固定点几何配准与SLAM升级计划_20261115.md)为执行入口。原始 ZIP 标签已核实为正中/左/右/左到右到左。未来移动路线仍为 FAST-LIO2 ROS2 局部前端与 GLIM CPU 全局对照；本轮未运行新配准算法或完成 SLAM 验收。官方出处和选择依据见[20261115 联网复核](../docs/NA70_NONREPETITIVE_SLAM_ROUTE_20261115.md)。旧图和 10/100 帧基线保留，细线感知总体主线不变。

2026-11-15 同日 IMU 建模对照：按用户进一步要求，以末段一分钟的完整 IMU 四元数逐包驱动固定点重建，包含转动过程，输出 1,858,137 点；不运行点云配准、不积分位移。使用单个初始地面平面及假设安装航向产生固定安装旋转候选，明确 `ASSUMED_NOT_CALIBRATED`；时间仍为主机接收近似。7 项合成/场景测试通过，实际预览已检查，现场精度未验收。见[IMU 四元数建模报告](evidence/slam/20261115-imu-quaternion-reconstruction/REPORT.md)。

2026-11-15 用户提供四段同位置、只转动、安装与开机状态未变的录制，完成独立固定点离线重建实验：12 个停留区间、四段固定航向合并 3,985,733 点、最后一分钟往返扫描独立版本 1,113,413 点；均保留实测点来源。采用逐停留主导平面调平与 IMU 航向先验，转动过程排除；两段静置 IMU 航向分别变化约 -1.62° / +2.69°，不能假设远场角误差可忽略。原始朝向、固定朝向及既有转台受约束微调均有对照；微调拒绝项保留。本轮是 `FIXED_ORIGIN_RECONSTRUCTION / DIAGNOSTIC_ONLY`，不是移动 LIO 或完整 SLAM 验收，未改变细线主线和既有标定门禁。见[重建报告](evidence/slam/20261115-step-scan-reconstruction/REPORT.md)。

2026-11-11 Jetson 实时点云观察：在 Orin 的 `~/na70-live-web` 部署本机监听的 NA70 Web 页面，通过 SSH 转发访问；UDP 2368 接收连续 100 包组成一帧，支持最近 1/5/10/20/30 帧滑动叠加，默认 10 帧。现场浏览器已显示真实回波并验证叠加切换；先前 30 秒录制的真实 PCAP 因回波极少不代表后续可见点云。该工具未做运动补偿或检测，不能作为细线识别、定位同步或 Jetson 性能验收。部署、数据位置和验证边界见[现场记录](evidence/slam/20261111-jetson-live-view/REPORT.md)，使用方式见[工具说明](../tools/na70_live_web/README.md)。

2026-11-06 新路线决策：按用户最新目标，当前感知主线切换为 **NA70 搭载移动载体时实时检测并持续跟踪细线**，以[细线回波验证与逐级开发计划](细线回波验证与逐级开发计划.md)为执行入口；这覆盖并取代 2026-09-21 的足球门近期优先级。阶段门仍按 W1 真实细线回波与独立真值 → W2 可用距离/时长 → W3 线段提取 → W4 全视场提议 → W5 运动补偿、连续跟踪和实时部署推进。现有 W1 真实细线归属仍为 `NOT_EVALUATED`，W2–W5 未通过。运动识别的关键前置条件是可信逐点时间、雷达/IMU 外参和同步位姿；目前 IMU 只有主机接收时间（时间等级 C）、陀螺单位和真实外参未确认，动态 LIO 仍 `DIAGNOSTIC_ONLY`。因此本次切换是目标/路线决策，不是实时运动识别已实现或已验收。首轮应使用有独立位置真值的受控细线场景，先核实其真实回波和距离/积累窗口，再开展移动测试；最终实时性能仍需 Jetson Orin Nano/Humble 实测。

2026-11-05 执行 [NA70 LIO 算法优化 AI 执行计划](NA70_LIO算法优化AI执行计划.md)（T1–T3 全部交付）：`lio_scans.py` 新增声明式逐点时间插值模式 `POINT_INTERPOLATED_UNIFORM_PACKET_GAP`（`--point-time-mode interpolated`，默认 packet 行为回归不变，gap≤0 退化共享、末包 fallback 计数）；新增 FOV 实测工具 `tools/measure_na70_fov.py`，两个独立工程会话实测 pitch 跨度一致为 34.959°（码 2133–3488）、azimuth ~360°，据此把 `tools/lio/na70_fast_lio.yaml` 修正为 `fov_degree: 35.0`、`filter_size_surf/map: 0.15`、`blind: 7.4`（近距下限证据），WSL2 同段数据新配置重放对比仅记录内部统计（路径 43.5→30.3 m 等，不归因）。SYNTHETIC 全量回归 590 passed / 2 failed（缺 `1.pcap`/`2.pcap` 环境性预存）/ 3 skipped。**插值是声明近似非实测逐点时间；设备时间戳、陀螺单位、外参未解决；动态 LIO 保持 `DIAGNOSTIC_ONLY`**。证据 [20261105-lio-point-time-and-config](evidence/slam/20261105-lio-point-time-and-config/REPORT.md)、[重放对比](evidence/slam/20261105-lio-config-replay/REPORT.md)。

2026-11-05 新增 [NA70 LIO 算法优化 AI 执行计划](NA70_LIO算法优化AI执行计划.md)（PLAN_READY，未执行）：两项纯软件任务——`lio_scans.py` 声明式逐点时间插值（`POINT_INTERPOLATED_UNIFORM_PACKET_GAP`，默认 packet 行为不变）与 FOV 实测工具＋FAST-LIO 配置修正（fov_degree/filter_size/blind）。不解决设备时间戳、陀螺单位、外参；动态 LIO 保持 `DIAGNOSTIC_ONLY`。

2026-11-05 Qt 本机录制入口：按用户要求新增 `启动雷达IMU录制.bat`，独立 Qt 窗口复用已有双流采集核心，支持串口枚举、定时/手动停止、安全退出、质量提示与录完自动逐包主机时间关联；不需启动 Web 服务。`packet_imu.csv` 保留每包源索引与前后 IMU 完整接收批次的行号，间隔过大、序号中断、跨 segment 与范围外均标记，时间倒退拒绝。设备采样同步、真实外参仍未验证；未知矩阵与误差界保持 null。用法见 [Qt 录制说明](../docs/NA70_QT_CAPTURE.md)，测试及旧真实会话复核见 [Qt 证据](evidence/slam/20261105-qt-capture/REPORT.md)。

2026-11-04 后续离线复核：没有更新的现场会话；修复 LIO 包审计遗漏帧边界包间隔的问题，合成回归及真实包复算见[连续性复核](evidence/slam/20261104-lio-continuity-audit/REPORT.md)。全 FF 原码与回放突发风险分别保存在该报告引用的独立证据中；厂家语义、实际 FAST-LIO 接收完整性、真实同步与外参仍未验证，动态 LIO 保持 `DIAGNOSTIC_ONLY`。

2026-11-04 会话 `20261104-170341` 审计与采集修复：有效雷达包 83,351，IMU 20,052 帧，主机数据端点交叠 99.640 s；IMU 无设备采样时间且批量到达，动态同步、真实外参与 LIO 精度仍未通过。修复未来串口读取与合成 UDP 头的未知目标地址记录；真实硬件复测仍待进行。详见[会话工作流报告](evidence/slam/20261104-session-workflow/REPORT.md)。更正下文及历史报告将“最大主机批次间隔”称为采样时间误差上界的说法：缺少缓冲和传输延迟界时该上界未知；旧 53 ms 只是观察到的批次间隔，不是经验证的时间误差上界。

2026-11-04 本机最小双流接收：按用户要求，WebUI 提供 IMU 串口与 NA70 UDP 2368 的开始、停止及状态，数据写本机会话目录，后续处理另行进行。原始 IMU 字节与雷达 UDP 载荷保留；本机 PCAP 帧头为合成，UDP 内核丢包数未知，质量记录为 `degraded` 而非零丢包。SYNTHETIC 采集与浏览器模拟测试已运行；真实连接短录会话 `20261104-161220` 保存了 IMU 2078 帧和雷达 9552 包。时间同步和现场验收尚未验证。使用说明见 [标定与场景工具链](../docs/NA70_CALIBRATION_WORKFLOW.md#01-windows-本机双流接收)。

2026-10-30 近距下限审计（22:20 补充）：实测四段不同来源的 PCAP（60 s 工程会话、a2 会话、151019 会话、经典户外 `1.pcap`，各 40 帧 80 万射线）**最小有效距离一致为 7.488 m，距离码 1–467 从未出现**（码 468 = 7.488 m）；60 s 会话全量 600 帧直方图在 6 m 以下同样 0 点。该下限属于数据/设备侧，不是解码器或工具的过滤（`decoder.py` 只按 `距离码 × 16 mm` 换算，`calibrate_na70_rotation_planes.py` 的 `min_range=1.0 m` 不构成门槛）。**影响：外参 ROT 的墙距指导由 2–5 m 改为至少 8 m、建议 9–15 m**（2–5 m 会零回波，平面求解必失败）；STATIC 与六面批次不受影响。已同步采集卡、两个采集脚本的屏幕提示、工作流文档（0.1/4.1 节）。证据 [近距下限审计](evidence/slam/20261030-near-range-floor/REPORT.md)；另补 60 s 会话全帧叠加三视图 [20261030-v4-60s-fullstack](evidence/slam/20261030-v4-60s-fullstack/REPORT.md)（有效回波 1,241,651 点，场景静止、无正对平墙）。是否可配置（起始距离 vs 固件下限）未判定，未向设备发送任何配置命令。

接续 19:45 条目：

2026-10-30 一键标定批采与本地批处理（19:45 补充）：新增 `开始外参采集.bat`→`tools/capture_na70_rotation.ps1`（单次 80 s CAL-ROT：正对大平墙慢速三轴转动、录完自动 scp 回本机）与 `开始全量标定采集.bat`→`tools/capture_na70_calibration_batch.ps1`（CAL-STATIC 120 s＋CAL-ROT 80 s＋六面各 25 s，统一写 `na70-calibration-batch-v1` 批次清单）；新增 `tools/solve_na70_six_face_sessions.py`（分会话六面 `M,b`）与 `tools/report_na70_calibration_batch.py`（本地整批处理：静置/六面/旋转三阶段，状态 INVALID / ROTATION_READY_TRANSLATION_PENDING / PARTIAL，平移一律不填）。修复两个采集脚本在服务端 `failed` 终态挂死的问题（现在立即报错并保留 Jetson 会话；duration 上限 1800 s）。新增 SYNTHETIC 测试 `web/tests/test_na70_six_face_sessions.py`、`web/tests/test_na70_calibration_batch_report.py`——后者含平面法向 `calibrate()` 端到端用例（合成墙面＋真值 R_IL/零偏移恢复：R 角误差 <0.5°、时间偏移在网格步长内）；标定子集 45 passed / 1 skipped，全量后端 547 passed / 3 skipped。用法见 [标定与场景工具链](../docs/NA70_CALIBRATION_WORKFLOW.md)（0.1/4.1/4.2 节），采集操作见 [用户采集卡](NA70_YESENSE_用户采集卡.md)。以上均为 SYNTHETIC/工程验证；仍等待现场批采数据，B1–B5、真实外参、时间同步与 Jetson 验收结论不变。

2026-10-30 标定与场景离线工具链：新增 `na70_core/calibration/`（静置/Allan、六面加速度计、平面测距、`R_IL`＋时间偏移、外参候选合成）、`na70_core/scene.py`（位姿插值、逐点变换、体素地图、PLY 导出）及 6 个 CLI；SYNTHETIC 回归通过，见[标定证据](evidence/slam/20261030-calibration-synthetic/REPORT.md)与[场景证据](evidence/slam/20261030-scene-synthetic/REPORT.md)（10 Hz 位姿插值＋合成噪声下，地图到已知平面 P95 约 1.1 cm）。工具用法见 [标定与场景工具链](../docs/NA70_CALIBRATION_WORKFLOW.md)。真实会话 smoke 另发现 12,018 帧中 10,838 个相邻主机时刻相同、正间隔中位 50.9 ms（约 19.6 次到达/秒），主机接收时间不能用于毫秒级 IMU—LiDAR 对齐，见 [smoke 报告](evidence/slam/20261030-calibration-tools-smoke/REPORT.md)。新增时间基审计：该会话 1,180 批、每批 10–11 帧、批次间隔最大 53.0 ms、无设备时间字段，时间等级 **C**；53 ms 上界在 0.5 m/s、50 m、10°/s 下约 0.49 m，动态 B5/SLAM 时间门禁不能通过，见 [时间基报告](evidence/slam/20261030-timebase-audit/REPORT.md)。采集质量报告改为动态识别 0x51（出现时标 `device_field_present_unverified`），新增设备时间 CSV 导出（缺字段/倒退拒绝，处理 32 位回绕）。新增一键会话诊断，汇总时间基/量程/静置/PCAP 端点重叠：该会话判 `REJECTED_NOT_STATIC`、时间等级 C、端点重叠 59.977 s、6 窗口全拒绝，见 [会话报告](evidence/slam/20261030-session-report/REPORT.md)。新增 LIO 扫描包导出（保留包级时间与帧/包/点源引用，`lio_ready` 恒 false）；真实前 5 帧 smoke 为 100,000 点、最大包间隔 1.147 ms，IMU 首样本比首雷达包晚 19.204 ms，判不覆盖，见 [LIO 包 smoke](evidence/slam/20261030-lio-package-smoke/REPORT.md)。新增陀螺单位自检：用设备四元数增量对照陀螺，60 s 振动会话 `INCONCLUSIVE`（比例 0.284、余弦 0.269），融合姿态被平滑，陀螺单位仍为推断 deg/s，见 [单位检查](evidence/slam/20261030-gyro-unit/REPORT.md)。静置分析增加主机批次平均 Allan（只报告批次尺度慢漂移）；10 分钟长录 120,017 帧的 60 个窗口全拒绝、无饱和，见 [长录审计](evidence/slam/20261030-long-imu-audit/REPORT.md)。新增地图质量工具：对参考地图/已知平面/控制点做距离统计，不做配准、不宣称绝对准确度；场景构建同时落盘 `map.ply` 与实际使用的 `trajectory.csv`。WSL2 原型已把 LIO 包接到固定 FAST-LIO：50 帧（5 s、1,000,000 点）真实包被连续处理约 45 次更新，记录 27 个位姿（最大半径 0.199 m）与 1,326 点最新配准云；但时间等级 C、单位外参、无独立真值、无完整 PCD，轨迹只作诊断，状态 `PROTOTYPE_CONSUMED_50_FRAMES / DIAGNOSTIC_TRAJECTORY_ONLY / ACCURACY_NOT_EVALUATED`，见 [原型报告](evidence/slam/20261030-na70-fastlio-prototype/REPORT.md)。v4 60 秒会话已 scp 回本地：PCAP 600 帧/59.996 s、0 无效包；IMU 12,020 帧、时间 C、6 窗口全拒绝、无饱和；场景无大平面（残差 P95 1.52 m），不能用于外参，见 [v4 审计](evidence/slam/20261030-session-audit-v4/REPORT.md)。Windows 平面法向 `R_IL`/时间偏移求解器已就绪，等待正对大平墙的慢速三轴转动采集。仍无同步现场数据：B1–B5、真实外参、真实操场重建与 Jetson 验收均未通过，未生成冻结标定。

2026-10-30 修复版 10 分钟工程会话 IMU JSONL 回传哈希对账通过，60 个 10 秒窗口均超出历史静置开发阈值；无温度记录、无外部姿态真值，不能从该结果归因热漂移或判硬件故障。详见 [长录证据](evidence/slam/20261030-capture-fixed-long/REPORT.md)。依用户说明保留工作振动和热态，后续用可控条件和实测温度评估可用性，不放宽阈值冒充验证。

2026-10-30 用户明确雷达工作会振动、升温会影响 IMU；标定应覆盖工作条件而非假设完全无振动或冷态长期有效。新增 [IMU 波动频谱诊断](evidence/slam/20261030-imu-vibration-diagnostic/REPORT.md)，两段工程数据均有约 53.52 Hz 的名义峰（按 200 Hz 帧率估计、设备采样时间未知，不可归因或排除混叠）。采集页新增可选实测温度、测点和工具说明，不把外壳温度冒充芯片温度；SYNTHETIC 页面测试通过。温度系数、同步与标定均未验证。

2026-10-30 修复版长录 PCAP 解码补验：Jetson 用经源码哈希对账的唯一解码器完整扫描会话 `20261030-160920`，599950 有效包、0 异常、0 忽略、6000 帧（1 帧不完整），结果见 [长录报告](evidence/slam/20261030-capture-fixed-long/REPORT.md)。计数差和同步仍未定论。V4 60 秒工程录制文件审计通过，但静置诊断六窗口均拒绝，已询问用户当时是否振动或运动。

2026-10-30 V4 接入与实机浏览器：Jetson 8792 切换至 V4，60 秒双流工程会话 `20261030-163303` 采集报告、文件审计及 IMU 原始重放均为 `ok`；含 36 未解析字节、计数差 108 包未定因。静置诊断六窗口被拒绝，是否振动/运动未知；工程数据不是 B1。新增 B1 俯视摆放示意并暂禁后续批次，生产 WebUI 在 Windows 本机启动；详见 [V4 证据](evidence/slam/20261030-capture-v4-browser/REPORT.md)。A2 其他动作卡、用户操作闭环及设备时间/标定仍未验收。

2026-10-30 静置分析准备：新增 `tools/check_na70_imu_static.py` 与开发阈值配置 `tools/lio/static_check.yaml`，分窗口检查加速度、角速度和主机时间，短尾合并、异常字段拒绝；SYNTHETIC 相关测试 3 passed。实际 60 秒工程会话 `20261030-155552` 的 6 个窗口均超出历史静置开发阈值，数据不作静置标定基线；原因未确认，详见 [报告](evidence/slam/20261030-capture-a2-browser/REPORT.md)。结果不证明同步、标定或真实物理静止，B1 尚未派发。

2026-10-30 Jetson V4 录制中 SIGTERM 实测：工程会话 `20261030-162935` 收尾落盘、提前停止判 `degraded`，无遗留 tcpdump，文件审计通过；详见 [退出测试](evidence/slam/20261030-sigterm-test/REPORT.md)。已增加正常信号退出收尾和提前停止降级；不证明 SIGKILL、断电或磁盘满时完整性。V4 为独立测试实例，原 8792 服务尚未升级。

2026-10-30 新增 `tools/audit_na70_overlap.py`：用实际 PCAP 包和 IMU 接收块的主机时间检查端点重叠与最大间隔，拒绝时间倒退；SYNTHETIC 测试通过。对工程会话 `20261030-155552` 两个已核对哈希的文件复查，端点重叠 59.976969 s，最大雷达包接收间隔 0.001411 s，最大 IMU 接收块间隔 0.053003 s，详见 [证据](evidence/slam/20261030-capture-a2-browser/host-overlap.json)。主机接收时间不能证明设备采样时间、同步或端点间数据持续有效。

2026-10-30 IMU 启动异常复测：Jetson V3 连续三次 5 秒双流工程采集，质量与原始字节重放均未再发现校验错误；一次起始有 49 字节未解析。详见 [重复诊断](evidence/slam/20261030-imu-startup-repeat/REPORT.md)。样本不足以确定先前校验错误原因，不能宣称零丢帧；B1 尚未派发。

2026-10-30 V3 Jetson 真实浏览器工程测试：两旧服务空闲后停止，部署 V3；60 秒浏览器录制/刷新流程通过，同根目录第二进程锁争用被拒绝。但会话 `20261030-162203` 质量 **degraded**：首个接收块 1 次 IMU 校验错误，原始字节审计复现；首个有效帧起于原始偏移 78，原因尚不确定。文件哈希与 12026 帧对账通过。详见 [V3 浏览器证据](evidence/slam/20261030-capture-v3-browser/REPORT.md)。不能把 UI 测试通过当采集质量通过；B1 暂不派发。

2026-10-30 修复版 10 分钟长录 `20261030-160920` 已完成：120017 IMU 帧、PCAP 880726624 字节；文件哈希、IMU 块/帧对账与原始字节重放审计均为 `ok`。未解码长录 PCAP，captured/received 差 169 包未定因，时间仍 `host_receive_only`。详见 [长录证据](evidence/slam/20261030-capture-fixed-long/REPORT.md)。该实例不含后续锁、恢复、倒计时和刷盘错误修复；B1、同步与标定状态不变。

2026-10-30 写盘故障注入：针对真实采集线程与 runner（SYNTHETIC 串口）分别注入原始字节写入失败和结束刷盘失败；两种情况均生成 failed 会话。修复结束时 flush/close 错误被忽略的问题，错误写入质量报告；Windows 采集相关测试 46 passed。此为模拟文件错误，不等同于 Jetson 实际磁盘写满；正在运行的 `20261030-160920` 不含该新修复。

2026-10-30 增加 Windows 采集连接脚本 `tools/start_capture_tunnel.ps1` 与双击入口 `启动标定连接.bat`：通过 SSH 将本地端口转发至 Jetson 采集服务，默认候选 Wi-Fi/有线地址，既有本地端口被占用时拒绝并保留原进程。实测独立本地 18791 到 Jetson 8792 可读取进行中的长录；占用 8791 拒绝分支通过，未影响长录。该入口依赖已有 SSH 密钥、Jetson 服务和独立启动的 WebUI，地址可能随 DHCP 变化；当前仍为工程入口，未开放现场 B1。

2026-10-30 增加采集前 3 秒可取消倒计时；启动请求网络异常时提示检查会话状态，避免假定请求未到达。Playwright SYNTHETIC 验证取消后立即重启只发一次请求，1 passed。增加 SYNTHETIC 进程强杀测试：已写入的测试字节保留、未完成会话可见、进程锁释放；Windows 44 项采集测试通过，WSL2 同项 1 passed。首次 Windows 测试因换行符假设失败，修正后重跑通过。这不是 Jetson 真实断电或持续采集强杀测试，界面和锁尚未部署到运行中的长录实例。

2026-10-30 会话恢复界面：没有完整 manifest 但留有会话证据的目录现在列为 `unfinalized`，不将它误判为已完成；由于其他进程可能仍在录制，页面明确写“可能中断或仍在录制”。可点击历史会话查看文件。Windows 采集相关测试 43 passed，Playwright 模拟浏览器 1 passed；尚未部署到正在运行的 Jetson 长录，也没有完成真实断电/强杀验证。

2026-10-30 增加 `tools/audit_na70_imu.py`，按原始接收块重放帧解析并与 JSONL 的时间、段号、序号及数值逐项对账，能检测分片和导出错配；合成故障检查及 Windows 32 项采集核心测试通过。Jetson 原旧版 10 分钟会话 120016 帧、修复版 20 秒会话 4023 帧均逐项一致，证据见各自报告。此工具复用采集解析器，不独立验证协议或同步。修复版长录 `20261030-160920` 仍在运行，待结束后执行同样检查。

2026-10-30 修复版 10 分钟长录 `20261030-160920` 已启动，尚未结束；启动后双流持续写盘。并行开发跨进程采集锁：相同会话根目录下的新版本采集器互斥，释放进程后可重试，Windows 41 项采集测试通过，WSL2 Ubuntu 22.04 跨进程锁测试 1 passed。首次 Windows 测试因错误假定 stderr UTF-8 而失败，修正断言后通过。锁未部署至正在运行的实例，且不同根目录或不遵守锁的旧进程不受其保护；部署前须统一入口并停止旧版，不能宣称已解决所有串口争用。

2026-10-30 修复版 Jetson 20 秒双流工程会话 `20261030-160803`：所有清单文件的哈希及 IMU 4023 帧对账通过，备注已持久化，独立审计 `ok`；仍不代表同步或标定通过。见 [修复版验证](evidence/slam/20261030-capture-fixed/REPORT.md)。修复版尚未完成长录、浏览器和故障注入验收，B1 暂不派发。

2026-10-30 10 分钟工程长录完成：120016 IMU 帧、880726624 字节 PCAP。旧版报告降级的 2 次断号均为实测 `60000→1` 回绕；独立审计仍因旧版 events.jsonl 哈希错误而失败，其他文件哈希和 IMU 块/帧对账通过。详情见 [长录报告](evidence/slam/20261030-capture-long/REPORT.md)。修复版已在独立端口启动短录验证，未改变标定或 B1 状态。

2026-10-30 浏览器工程会话回放检查：PCAP 回传哈希与清单一致，解码 59995 有效包、0 异常包、600 帧；与 tcpdump captured 相符，但 captured/received 差异仍未解释。真实 host-receive IMU CSV 被 LIO 预检正确拒绝为缺少设备时间，见 [预检报告](evidence/slam/20261030-lio-host-time-rejection/REPORT.md)。发现旧服务未保存操作备注，现已修复并测试；此前 session 标记 B1 只是工程测试，不作现场 B1。长录仍运行旧版，未覆盖。

2026-10-30 IMU 序号实测：长录 `20261030-155659` 中同一 segment 相邻帧 `60000→1`，共享主机接收时间 1793347166.123712；历史监视器亦接受此回绕。旧采集器按 16 位回绕误记一次 sequence_break，新版识别该已观察边界，同时保留常规 16 位回绕及其他断号检查；这不是零丢帧证明。只读审计增加块/帧单调时间和段号检查、序号异常及该回绕计数。Windows 采集测试 39 passed。长录仍运行旧代码，完成后保留原有错误计数并进行独立审计，不修改原始证据。

2026-10-30 会话完整性审计：发现旧版在计算文件清单后写入结束事件，导致 `events.jsonl` 哈希必然失配；已修正结束顺序并添加只读 `tools/audit_na70_session.py`。对 60 秒浏览器工程会话独立审计结果为 **failed**，仅 events 日志大小/哈希不符，IMU 原始块覆盖和 12018 帧对账通过；未检查 PCAP 解码或时间同步，旧 manifest 不改写。Windows 采集测试 **38 passed**。正在运行的长录仍用旧版，预计同样会暴露该问题，须实测确认；B1 不派发。

2026-10-30 长录期间本地可靠性修复：IMU 接收窗口的读写增加同步；质量检查纳入载荷错误、重连和停止异常；采集过程中抓包进程提前退出或 IMU 工作线程故障将提前收尾并判失败。页面显示设备状态，报告明确进程窗口重叠不证明数据连续重叠，并将角速度/欧拉角单位标为推断。Windows 采集测试 **37 passed**。这些更改尚未部署到正在运行的长录实例；长录 `20261030-155659` 继续使用此前版本，不能用新检查追溯判定。

2026-10-30 A2 真实浏览器工程诊断：通过 SSH 本地转发和 Chromium 实际启动 Jetson 60 秒双流录制、刷新并观察完成，1 项浏览器测试通过；IMU 12018 帧、PCAP 88,072,684 字节，tcpdump captured/received 差 94 包未解释。详见 [浏览器诊断](evidence/slam/20261030-capture-a2-browser/REPORT.md)。10 分钟长录 `20261030-155659` 已启动，尚未完成验证；B1 仍未派发。

2026-10-30 A2 更新版经 Wi-Fi 在 Jetson 独立端口做 15 秒双流工程诊断，IMU 3014 帧、199.8 Hz，PCAP 22,080,212 字节；captured/received 差 26 包未解释。新增 IMU 工作线程异常传播并通过 35 项相关测试。详细数据、哈希、失败测试记录见 [A2 诊断](evidence/slam/20261030-capture-a2-stage/REPORT.md)。此结果不代替真实浏览器闭环、长录、时间同步与标定验收；B1 仍未派发。

2026-10-30 A2 入口开发：主工作台新增“标定采集”导航及页面，通过本机 8791 端口转发嵌入 Jetson 采集控制台；新增 B1 静置提示，页面明确仍处于开发验证。`npm run build` 通过，采集 Python 测试 33 passed；Playwright **SYNTHETIC** 模拟状态与请求验证入口、开始录制及刷新后恢复，1 passed。此验证不连接真实 Jetson，不代表采集、长录或标定通过；实际设备和浏览器闭环仍未完成，B1 暂不可派发。

2026-10-30 采集可靠性续修：控制台支持启动期间请求停止，并在收尾完成前阻止新会话；sudo 抓包停止仅向当前采集进程的 tcpdump 子进程发信号。空 PCAP、未知内核丢包计数和磁盘不足提前停止不再判为正常。Windows `web/.venv` 执行 `pytest tests/test_na70_capture_service.py tests/test_na70_capture.py -q` 为 **33 passed**，包含模拟启动停止和质量边界，尚未验证真实设备长录与浏览器闭环，A2/B1 状态不变。

2026-10-30 采集入口核查：工作区已有独立 A2 控制台原型，尚未完成主 WebUI 集成、动作卡及真实浏览器采集验收。修复采集任务异常时的设备回收和失败会话落盘，并约束文件读取的会话路径；Windows `web/.venv` 执行 `pytest tests/test_na70_capture_service.py tests/test_na70_capture.py -q` 为 29 passed。该测试使用模拟采集服务，不证明实际设备或浏览器闭环；B1 仍待 A0–A2 门禁完成。

2026-10-30 标定 A0/A1 进展：两路发流实测（雷达 `192.168.1.66:7000 → 192.168.1.129:2368`、1410 字节、1000 包/秒、10 Hz；IMU 67 字节 YESENSE 帧、199.8 Hz、加速度 m/s² 已核实、角速度 deg/s 为推断、**无设备采样时间戳**），硬件事实写入 [hardware_contract.json](evidence/slam/20261030-hardware-contract/hardware_contract.json)。新增 `na70_core/capture/` 与 `tools/na70_capture_session.py` 实现持续双流落盘，20 项测试通过；Jetson 15 秒真实会话 `20261030-151019` 判为 ok（IMU 3015 帧、PCAP 22 MB、回传哈希 MATCH、解码 151 帧 0 异常包）。证据与缺陷修复见 [A1 REPORT](evidence/slam/20261030-capture-a1/REPORT.md)。**未升级**：时间仍 `host_receive_only`、雷达工厂状态字 -20.48° 语义未核实、captured 与 received 差 66 包未定位、A2 用户入口与 B1 未开始；同步/标定/SLAM/球门/导线/转台结论一律不变。

2026-10-30 路由器侧补充确认：用户提供 yahboom 已连 Xiaomi 网络，当前 Wi-Fi DHCP 地址 192.168.31.168、路由器显示 MAC DC:4A:9E:DF:DC:AA，观察时连接 3 分 23 秒。已补入[部署记录](NA70_Jetson采集网络部署记录.md)及独立 router-observation.json；本次仅记录，未修改网络或升级采集/标定验收。

2026-10-30 Jetson 采集网络已配置：按用户授权，enP8p1s0 经交换机保留雷达接收地址 192.168.1.129/24 与 192.168.127.100/24，新增 192.168.3.129/24，默认网关 192.168.3.1；wlP1p1s0 已连 Xiaomi_52BF，当前 DHCP 地址 192.168.31.168/24，仅作管理链路。两侧网关与新有线 SSH 已验证，自动连接已保存，旧配置保留；未重启验证。详见[部署记录](NA70_Jetson采集网络部署记录.md)。Jetson USB 已识别 ttyACM0，但用户权限待处理；5 秒 UDP2368 监听 0 包，实际雷达发流/持续双流采集尚未验收。标定计划后续以 Jetson 同机采集、Windows 控制分析推进 A0–A2，不升级同步/标定/性能状态。

2026-10-30 标定分工与执行入口：用户明确“AI 干软件与计算，用户负责测数据”。新增[NA70＋YESENSE 标定 AI 执行计划](NA70_YESENSE_标定AI执行计划.md)与[用户采集卡](NA70_YESENSE_用户采集卡.md)，作为本轮 S0–S2 标定任务入口。AI 先完成 A0–A2（硬件合同、持续原始双流采集、用户入口），实际闭环验证后才派发 B1 的 60 秒静置试录；之后逐批进行静置/六面、雷达测量几何、时空外参与留出验证。当前为 PLAN_READY，A0–A8 未因本计划创建而完成；不把独立原型的有限 CSV 缓冲当持续录制，不升级同步、标定或 SLAM 状态。

2026-10-30 YESENSE 本机接入与安装布局：已记录用户确认的 90×130×110 mm 外壳、尾部顶面中线 IMU 和 +Y 侧视右下角大接口；COM12/460800/8N1 实测约 200 Hz。保存[布局与原始证据](evidence/slam/20261030-imu-mounting/REPORT.md)及[内外参测试指南](../docs/NA70_YESENSE_CALIBRATION_GUIDE.md)，保留串口失败、静置一致性符合和运动干扰拒绝。模型坐标不是实测外参，T_IL/时间偏移未知，雷达内参、同步、完整标定及 NA70 LIO 仍 NOT_EVALUATED；本地监视器是独立工具，未集成主 WebUI。

2026-10-30 SLAM 软件准备首批开发：按用户“列出任务直接开发”完成[任务清单](NA70_SLAM无数据开发任务.md) T1–T7 的软件准备范围。新增 `na70_core/lio.py`、PCAP＋规范化 IMU CSV 输入预检/导出 CLI、13 项输入契约测试和固定版本构建/公开回放工具。Windows 全量后端 **420 passed / 2 skipped**；WSL2/Humble 完成 FAST-LIO2 与 GLIM CPU/ROS2 构建，GLIM 作者 Ouster＋IMU 公开数据前 30 s 输出 270 行轨迹、11 子地图。1 条 IMU 覆盖警告与初次构建/下载失败均保留，准确度 `NOT_EVALUATED`。旧 `1.pcap` 缺同步 IMU/标定时正确拒绝。详见[开发报告](evidence/slam/20261030-development/REPORT.md)和[用法](../docs/NA70_LIO_INPUT_PREPARATION.md)。NA70 专用 ROS2 时间 handler、实际 USB 驱动、同步标定、真实移动 SLAM 和 Jetson 验收尚未完成。

2026-10-30 非重复扫描 SLAM 代码调研：用户说明暂无新数据，要求先搜索相关开源实现。已核对 FAST-LIO2、GLIM、Point-LIO、Voxel-SLAM 等项目及选定源码，保存[代码调研](../docs/NA70_NONREPETITIVE_SLAM_CODE_SURVEY.md)和[固定版本清单](evidence/slam/20261030-code-survey/source-manifest.json)。保留 FAST-LIO2 ROS2 为局部前端候选，新增 GLIM CPU 为完整建图对照；先评估现成后端再决定是否开发回环。可先做独立 Humble 构建、作者公开数据回放和输入契约验证，**本轮未构建、未运行、未下载数据**；现场同步、标定及 NA70/Jetson 验收状态不变。

2026-10-29 雷达＋IMU SLAM 设计：用户确认 **NA70＋USB 输出的 IMU，手持或小车在操场/室外建图**，要求先设计下一步 SLAM 计划。新增本轮执行入口 [NA70＋IMU SLAM 开发计划](NA70_雷达IMU_SLAM开发计划.md)，状态 **DESIGN / NOT_RUN**。移动建图采用“同步采集与标定 → NA70 时序适配/运动补偿 → FAST-LIO2 ROS2 局部里程计 → 回环验证与位姿图优化 → WebUI/Jetson 验收”，首批实施仅 S0–S2；IMU 型号、USB 协议、原始输出与采样时间及同步能力待核实，USB 连接本身不作为同步证据。允许 WSL2/Humble 做 LIO 离线算法验证，Jetson/Humble 仍是最终性能目标；不恢复无 IMU 点云里程计，不将现有推算 offset_time 当实测逐点时间。本轮只更新设计，未接入或运行 SLAM；球门、导线和转台的既有状态及证据保留，以下旧“当前主线”表述按其记录日期理解。

2026-10-03 高压线分支启动：按用户「在静止 PCAP 中识别 200 m 外高压线」新增[执行计划](高压线识别执行计划.md)，作为独立候选路线并行；**足球门 G0/G1 仍是当前主线**，原有路线决策不变。本日已交付：
- **P0** 候选 catalog + S0 150/200 m 扫描-机会扩展（`Plan/evidence/hv-line/20261003-p0/`），明确 catalog 不是真值。
- **P1** `packages/na70_core/na70_core/windows.py` 增量因果包级时间窗，与 `thin_wire.select_window` 字节级一致；10 项契约 tests。
- **P2** `packages/na70_core/na70_core/wire/` 手动 ROI 线段提取 pipeline（拟合固定 seed、退化过滤、有限支持验证、evidence 分桶），独立 `wire_default.yaml`，10 项 tests；离线运行器 `tools/run_wire_w3_offline.py` 落盘 manifest/stages/candidate/REPORT。
- **W3 受控 smoke**：8 个真实 PCAP + 合成 fixture 通过流程并产生 6 个 MEASURED_CURRENT 候选 + 2 个 INSUFFICIENT_SUPPORT 拒绝；评估报告 [W3_EVAL_REPORT.md](evidence/hv-line/20261003-p0/W3_EVAL_REPORT.md) 明确这些**不是**高压线身份（几何更符合场景物体），wire_return_status 保持 NOT_EVALUATED。
- **依赖**：新增 `pyransac3d==0.7.0`（Apache-2.0），numpy2 兼容、`warnings.catch_warnings` 屏蔽其空样本除零警告。全量后端 tests 381 passed；前端 `npm run build` 通过。
- **合成矩阵**：`na70_core/wire/synthetic.py` 12 场景确定性夹具（真线/稀疏 200 m 线/垂度/交叉/遮挡 + 树冠/围栏/屋檐负例/时间跳变）+ runner `tools/run_wire_synthetic_matrix.py`，证据 `Plan/evidence/hv-line/20261003-synthetic-matrix-v2/`（首轮 10/12 锁定两弱点：树冠团块伪线、150 m 垂度直线接受；均已记录，无阈值放松）。8 项契约测试加入全量。
- **弱点加固（同日第二轮）**：`validation.py` 增 SPARSE_SUPPORT/EXCESSIVE_SAG 两个真实测量门（新拒绝码在 `constants.py` 显式注册，`min_support_density_per_m` / `max_sag_m` 入 `wire_default.yaml`），`proposal_full_fov.py` 全 FOV angular-slab 连通体管道（起 `--enable-full-fov` 开关），离线 runner `tools/run_wire_w4_full_fov_offline.py`。真实 zhong2 1 s 窗 full-FOV smoke：`NO_CURRENT_MEASUREMENT`——78k 点在 2°×2° slab 上 6-邻接连成 682×393×63 m 大连通体，**angular-slab 模型在真实薄回波上不工作**，已如实记录 `20261003-w4-zhong2-f600-fullfov/W4_FINDINGS.md`，P4 改走 Hough/PCA 对照。合成矩阵 `20261003-synthetic-matrix-v3` strict 全过（含两弱点被新门拒绝）。全量测试 392 passed。
- **W4-A 提案对照（同日第三轮）**：新依赖 `opencv-python-headless==4.10.0.84`；新增 `na70_core/wire/proposal_hough.py`、`na70_core/wire/proposal_pca.py`、统一对照 runner `tools/run_wire_w4_proposal_compare.py`、SYNTHETIC 两新场景 `two_wires_close_50m`/`wire_in_canopy_100m`、离线 W4 实测路径 `--enable-full-fov`。真实 zhong2 f600/1 s 对照：**slab 0 提案（基线出局）、hough 25 提案/18 评估/一个 MEASURED_CURRENT（span 20.36 m，nearest 76.53 m，UNKNOWN_LINE）、pca 2 提案全被 finite_support 拒（INSUFFICIENT_SUPPORT/LOW_COVERAGE/SPARSE_SUPPORT）**。SYNTHETIC 五场景三方各有胜负（hough 在 syn 默认参数下 0 evaluated 是参数粒度问题，非 bug，如实记录）。证据 `Plan/evidence/hv-line/20261003-w4a-compare-{synth,real-zhong2}/`（含 W4A_FINDINGS.md）。`tests/test_na70_core_wire_w4a.py` 6 项加入全量（**398 passed**）。
- **本轮收尾（同日第四轮）**：`na70_core/wire/tracking.py` 预测/测量/历史分桶占位补完；`validation.py` 结构化 `reject_counts`；pipeline `source_ids_sha256` 填充；`na70_core/evidence/scoring.py` reviewed-only 评分器 + 离线 `tools/score_wire_run.py`（unreviewed truth → 如实 NOT_EVALUATED）；`/api/wire/detect/runs` W3/W4 REST 服务（`WireDetectionRuns` 持久化、restarted 状态恢复、资源上限 400k 点/运行）+ 前端 `/wire/` 工作台 W3/W4 面板（`WireDetectionPanel.tsx`）；`requirements.lock` 插入 pyansac3d/opencv 保持字母序；新增 evidence/W4-A/detect API 测试，全量 **406 passed**（1 个 integration skip）。
- **二次 review 收尾（同日第五轮）**：W1 scorer 一对一契约修复（同一 detection 不再重复 TP；同 truth 命中多 detection 取最佳仅 1 个 TP、其余 FP，`detectio_detections.index(row)` 绕 index 全程）；pipeline 增 `proposals_outcomes` stage（per-proposal reject、reject_counts、category、input_count 全部保留）；前端 `openDetail` 加 try/catch/notice；`pytest_markers` 注册 `evidence_anchored` 并把 W4-A artifact pin 的测试标注。3 个 scorer 一对一新测试全过。全量 **408 passed**（1 integration skip）；前端 build 通过。
- **未实现**：`/api/wire/w5` 运动模式前端/路由（与路线地图一致 NOT_RUN）；P3 200 m 独立实测数据；W4-B 一次 frozen 评分（等 P3 reviewed truth 到位）。按执行计划推进。

2026-09-27 固定传感器静态场景原型：按用户提出的静态环境方向，建立独立固定传感器建图分支；**足球门 G0/G1 仍是当前主线**。Windows 本机 Python 3.12 WebUI（`127.0.0.1:8766`）对 `radar_capture_data/2/9.14_caochangzhong2.pcap`（SHA-256 `2caa68d6491cb2ba6fd9bae86e04104038fbbf4c7a4e349fa6dcc211adc743ce`）完成首 10 秒帧 0–99 的持久化原型任务 `447b6663-e435-4c5c-b9e9-2feea4cd3dd6`：100 固定观测、0 拒绝、0 配准，610,518 个融合回波、114,341 体素、257 地图块、7.533 秒；另有全 1,298 帧未持久化核心冒烟（1,297 固定观测、1 拒绝、7,967,144 融合回波、277,116 体素、0 丢弃）。标记 `DEVELOPMENT / OBSERVED_ONLY`，几何准确度 `NOT_EVALUATED`；没有 IMU 或实测转台角度，不代表完整场景重建或多视角拼接验收。已在 MAP 视图查看体素地图与每体素回波数着色，并导出 5,081,554 字节证据包。Windows Python 3.12 后端全量 `pytest tests -q` 为 361 passed / 2 warnings，前端 `npm run build` 通过；Jetson 未运行。详见 [Web 验证记录](../web/VALIDATION.md)。帧 0–99 与 100–199 的分段一致性观察见[报告](evidence/static-scene/20260928-zhong2-split/REPORT.md)，不构成准确度或 ghosting 验收。

2026-09-26 导线分支前期开发：用户要求在没有新 PCAP 时先完成可独立验证的工程准备，执行[无新 PCAP 前期开发清单](NA70_无新PCAP前期开发清单.md)。已建立 `na70_core` 观测契约并共用正式解码/S0 的角码变换，W1 新运行增加方向质量计数；现有 1/2.pcap 只用于协议回归，不是导线真值。R0/R1/R2 仍部分完成，W1 归属保持 `NOT_EVALUATED`；这项前期开发不改写足球门近期主线。

2026-09-26 WebUI 第一批重构：四工作台导航、主回放与球门 Demo 身份校验、共享点云解析、独立导线 W1 持久化诊断 API 和页面已落地；真实导线归属仍 `NOT_EVALUATED`，W3–W5 接口未启用。后端 356 项通过；真实密集回放与 `2.pcap` 1× 全片播放在预览点数修复后定向通过，初跑失败及复测口径见 [Web 验证记录](../web/VALIDATION.md)。这不代表导线架构计划中的 R1 观测核心迁移或 R3 真实回波门禁完成，也不改变足球门近期主线。

2026-09-25 架空导线分支架构设计：按用户要求，新增[重构执行计划](NA70_架空导线感知重构执行计划.md)、[软件架构](../docs/NA70_WIRE_ARCHITECTURE.md)、[算法设计](../docs/NA70_WIRE_ALGORITHMS.md)和[调试验收契约](../docs/NA70_WIRE_DEBUG_ACCEPTANCE.md)。这是方案与工作区设计记录；W1 真实回波归属仍 `NOT_EVALUATED`，W2–W5 未运行。既有足球门主线与阶段状态保持原记录，后续实际切换或并行实施时按执行计划更新路线决策。

2026-09-24 无 IMU 移动雷达球门预开发：将当前单帧地面参考范围与人工球门 ROI 分离，静止近侧 reviewed 可见帧的候选命中从 19/77 增至 47/77；仅有 PCAP 的平移录制得到 54 个可复核门形提案，但多帧源坐标未经补偿，现全部由 `motion_window_gate` 拒绝参与跟踪。球门区域外的背景 SE(2) 探针未通过静止残差与运动重合率门禁，G4 移动识别仍 FAIL。见 [无 IMU 标定预开发报告](evidence/goal-demo/20260924-noimu-calibration/REPORT.md)。

2026-09-24 平移雷达录制基线：`9.14_caochangyidong.pcap` 全 944 帧以 `facade --no-roi --motion-status moving` 回放，LOCKED/TRACKING 均为 0；旧 frame 238–257 box-only 标注仍 `PENDING_REVIEW`，该区间无接受候选。已保存逐来源帧三视图、原始引用与 `NOT_EVALUATED` 评分；G0 移动真值和 G4 运动识别仍未通过。见 [平移录制报告](evidence/goal-demo/20260924-yidong-facade-moving-944/REPORT.md)。

2026-09-23 快速移动诊断：用户指出 frame 329–499 运动期间球门失锁，停稳后视觉效果较准确。逐帧 trace 表明地面和区域提案多数仍有效，20 帧叠加后的立边门禁首先失败；5/10 帧短窗在 300–359 帧也没有恢复当前测量，并严重损失静止段覆盖。未更改生产阈值或加入未经验证的 yaw 补偿；G4 运动门禁仍 FAIL。见 [快速移动诊断报告](evidence/goal-demo/20260923-fast-motion-audit/REPORT.md)。

2026-09-23 全片回放更正：先前完整点云视频只叠加了前 210 帧算法结果，后续没有框是运行与渲染帧数不一致。现已对 1211 帧全片重跑并导出带算法框的视频；移动段轨迹身份未核实。见 [全片回放报告](evidence/goal-demo/20260923-two-goals-full-1211/REPORT.md)。

2026-09-23 最新真值更正：用户确认图中红叉 `(92.7,+29.1)` **也是球门**。撤销先前「对面非球门／困难负样本」判断。静止窗口现有近侧与对面两处 reviewed 球门，尚无 reviewed 背景窗口；先前基于一正一负的精度、误检和 G0 门禁结论作废。旧报告保留判断过程，并以本更正为准。修正标注及逐帧证据见 [G0 真值包](evidence/goal-demo/20260923-g0-window-truth/REPORT.md)。

2026-09-23 跟踪修复：全场 `facade` 的 REACQUIRE 曾允许高置信度候选跨越位置门限，使相距约 55 m 的两处球门共用 ID，并产生无观测支持的中间框。现将旧 ID 重获限制在原轨迹门限内；旧版精度对照因对面球门身份更正已撤回。见 [重获门限真实回放报告](evidence/goal-demo/20260923-reacquire-gate-210/REPORT.md)。

2026-09-21 最新路线决策：用户将近期主线恢复为 [足球门识别主线开发计划](足球门识别主线开发计划.md)，目标是先把真实足球门识别成功，用它验证完整感知链。顺序固定为 **G0 可信真值 → G1 高度基准 → G2 人工 ROI 内含网面几何 → G3 全场搜索 → G4 跟踪 → G5 冻结验收**。第一轮只执行 G0–G1；P3 真实算法仍 FAIL / IN_PROGRESS。

2026-09-21 补充（facade 策略尝试）：按 G2 方向实现 `strategy.mode: "facade"`（人工 ROI 内立面几何，不用三维连通），在真实主 PCAP 静止窗口首次获得真实测量驱动的锁定与跟踪（frame 33 锁定，TRACKING 128 帧，LOST 期错误确认 0，ID 唯一），证据见 [facade 运行报告](evidence/goal-demo/20260921-fable-facade/REPORT.md)。评分仍 NOT_EVALUATED（无 reviewed 真值），不改变 G0–G1 优先级，也未宣称 G2 通过。

2026-09-21 补充（facade 全场搜索尝试，2026-09-23 真值更正）：facade 策略在无 ROI 时进入全场提案模式（XY 聚类 → 逐区域立面测量 → NMS）。静止段在近侧 `(94.3,-26.3)` 与对面 `(92.7,+29.1)` 均找到真实球门；先前把对面球门当作背景的结论已撤回。跟踪器跨两处球门错误关联、运动段围栏候选和位姿未证仍需解决；G3/G4 未通过。见 [全场运行报告](evidence/goal-demo/20260921-fable-facade-fullfield/REPORT.md)。

2026-09-23 补充（G0 reviewed 真值包）：近侧球门 51 个可见段、对面球门 40 个可见段（57 帧）已按用户最新身份确认修正；尚无 reviewed 背景。`--reviewed-only` 与 capture_id 对齐机制保留，但旧一正一负评分失效。见 [G0 真值包报告](evidence/goal-demo/20260923-g0-window-truth/REPORT.md)。

2026-09-23 补充（G0/G1 证据）：历史 frame 153/597 复核、近侧球门部件级提案、标注工作台用例和 G1 高度对照证据已完成。因对面结构改判为球门，G0 要求的 reviewed 背景窗口现为 0，G0 门禁重新打开；G1 技术证据保留，阶段退出应待 G0 真值门禁补齐后复核。见 [G1 报告](evidence/goal-demo/20260923-g1-exit-evidence/REPORT.md)。

细线 W1 的工具与证据完整保留：[计划](细线回波验证与逐级开发计划.md)、[工具/验证记录](evidence/thin-wire/20260921-w1-development/REPORT.md)、[现场采集卡](../docs/THIN_WIRE_W1_CAPTURE_CARD.md)。按 2026-11-06 新路线决策，本分支恢复为当前感知主线；W1 真实回波归属仍 `NOT_EVALUATED`，W2–W5 尚未通过，不将足球门或诊断性 LIO 结果外推为运动中细线能力。

足球门当前基线仍为真实全片无 LOCKED/TRACKING、待复核标注 0/11。已确认绝对高度截断、BEV 统计口径和球网宽连通组件三项阻断；第一轮先修真值和高度，不用降低锁定阈值掩盖检测失败。固定点转台保留为独立路线。

## 路线决策与历史记录

2026-09-21 前一版球门分支计划为 [GOAL P3 真实球门检测修复执行计划](GOAL_P3_真实球门检测修复执行计划.md)，继续作为根因细节和历史实验矩阵参考；若与当前执行顺序冲突，以新的足球门主线计划为准。

此前球门计划首轮要求确认雷达与目标静止，对比单帧和 0.5/1/2/5 秒积累，以及原始、过滤、不同体素后的部件支撑。现有按帧工具须扩展时间窗，不能将近似帧数直接当实际秒数。分支交接见 [球门提示词](GOAL_P3_下一窗口交接提示词.md)。运动补偿、处理/显示延迟、观测等待、稳定性与部署分别设门禁；球门通过不代表导线能力通过。

[球门完整开发计划](球门跟踪下一阶段完整开发计划.md)保留 P0–P7 分支安排；[原 P3 计划](GOAL_P3_球门检测与跟踪修复计划.md)保留历史修复与回归记录。下述转台建图为独立路线，不作为当前足球门任务开发顺序。
2026-09-20 补充：加入受限地面平面 z 归一化后，Synthetic `pitch_roll` 双 seed
recall 达到 1.000；真实主 PCAP 标注零命中仍按 FAIL 保留，P3 未退出。

2026-09-20 根因排查补充：[真实球门失败报告](evidence/goal-demo/20260920-root-cause-audit-final/REPORT.md)。已量化绝对高度裁剪、体素后 BEV 密度口径与球网连通组件三处阻断；7.32 米旧框为 UI 默认值，旧“左柱零点”不能单独证明目标缺失或时间错位。修复地面估计裁剪后不足未回退累积云的缺陷，270 项后端测试通过；真实全片仍无锁定，P3 保持 FAIL / IN_PROGRESS。

2026-09-15 路线决策：用户选择“固定点左右扫描操场，采用带角度记录的转台拼接”。当前执行入口改为[固定点转台操场建图实施与验收计划](固定点转台操场建图计划.md)。该路线使用转台实测角度作为位姿来源，只融合停稳后的静止扫描；点云配准仅用于一致性验证和受约束微调，不再以无 IMU 移动雷达纯点云里程计作为近期主线。

历史移动建图状态、失败证据和长期扩展路线仍保留在[MASTER 开发与验收总计划](MASTER_开发与验收总计划.md)。第一至第六阶段的工程修复和回归已完成；2026-09-14 已收到操场旋转/平移 PCAP 与现场照片，移动建图生产链基线正式配准成功帧为 0。覆盖驱动 SweepBuilder 已通过 G1；逐自由度可观测性及受约束 SE(2) 的 ICP/GICP/NDT 在真实数据上未通过 G2。该事实作为转台路线的反向回归和决策依据保留，不再阻塞转台建图 T0–T5。

2026-09-14 补充（诊断）：独立探针实验表明数据本身可用——静止数据 10 s 窗口漂移仅 0.44 m / 0.02°，100 包成帧假设被定量证实为主要失败根因。地面块方位漂移给出 zuo 6.2° / you 10.1° 的航向参考值，但简单 SE(2) 结构探针在多输入对照下噪声地板过高（静止假航向 −2.25°、单窗口跳变 30°），尚不能可靠测出转角；确定结论是结构配准需 ≥1 s 累积覆盖、且接受前必须几何验证。详见 [探针实验证据](evidence/mapping-repair/20260914-playground/kissicp-se2-probe-20260914.md)。

2026-09-11 历史主线调整：当时 WebUI 主流程改为静态环境中移动雷达、无 IMU 的**点云里程计与体素地图融合**，以持久化 mapping job 为唯一实现；移动物体检测退出主验收范围（后端保留、入口移出）。该阶段**不是完整 SLAM**（无回环、无位姿图、无全局优化）。实现边界、真实 PCAP 失败证据和已知限制见 [MASTER_开发与验收总计划.md](MASTER_开发与验收总计划.md)。该记录不再作为当前开发顺序。

> 以下第 1–4 节为旧移动物体检测工作的历史背景，已退出主线，不是当前目标、状态或开发顺序。新增 SLAM 工作按本页顶部 2026-10-29 的雷达＋IMU 计划执行；足球门、细线和固定点转台保留各自路线与门禁。历史采集预检增量见 evidence/mapping-repair/20260911-repair/preflight-delivery-20260912.md。

版本：v2.0
日期：2026-09-10
当前开发环境：Windows 本机 PCAP 离线分析与 WebUI 验收；当前感知目标见本页最新路线决策。

## 1. 历史目标（非当前主线）

从 NA70 连续扫描数据中识别人员移动形成的时空点带，恢复移动时间段、空间路径和速度，并在 WebUI 中进行可复查展示。

```text
NA70 PCAP
  → 正式协议解码
  → 原始扫描射线历史
  → 距离变化候选点
  → 时空点带聚类
  → 时间切片与轨迹拟合
  → 移动点、事件、路径和速度
  → WebUI 叠加显示与导出
```

## 2. 历史进度

- Windows 本机 PCAP 导入、索引、逐帧解码和三维回放已完成。
- 已确认 NA70 的 100 包帧不是完整重复扫描；普通相邻帧体素差分会产生大量扫描伪变化。
- 已实现全片射线历史分析：按原始俯仰码和航向码比较重复扫描方向的历史距离。
- 已实现距离变化候选点、时序窗口、加权 DBSCAN、Kalman／匈牙利关联、事件检测和逐点掩码。
- WebUI 已支持红色移动点、目标框、速度方向、运动事件跳转和 CSV 导出。
- `003.pcap` 已完成首轮分析：44.794 秒数据中识别出 `0.000～26.401 s` 和 `37.101～39.602 s` 两个主要运动时段。
- `003.pcap` 结果已保存到 `../2/analysis_003/`，包括 PLY、CSV、JSON、时间线和分析说明。
- 当前工程测试：Web 后端 20 项测试通过，前端生产构建通过，运动分析浏览器测试通过。

## 3. 历史限制

- 当前结果识别的是移动变化和时空点带，不能直接给出可靠人数。
- 现有轨迹会被双楔镜的稀疏扫描拆成多个片段，需要继续做四维点带合并。
- 尚无逐点人工标注和同步视频时间标注，W2 保持 `PARTIAL`，不能宣称准确率通过。
- 当前分析面向离线 PCAP；实时输入、长期背景更新和断流恢复属于后续工作。

## 4. 历史开发顺序（已停止作为执行依据）

1. 用视频和真实 PCAP 明确拉伸点带的形态与时间对应关系。
2. 将候选点从逐帧聚类升级为 `(x, y, z, t)` 四维点带聚类。
3. 对点带做主方向、时间跨度、位移、连续性和回归误差判定。
4. 沿时间切片恢复瞬时目标位置，合并被扫描稀疏性拆开的轨迹片段。
5. 在 WebUI 中显示完整拉伸轨迹，同时显示当前时间片的位置、速度和目标框。
6. 使用单人、多人、交叉、遮挡、停留和离场数据进行人工标注验收。
7. 再将稳定的离线算法整理为实时接口和嵌入式部署适配层。

## 5. 文档入口

1. [NA70_雷达IMU_SLAM开发计划.md](NA70_雷达IMU_SLAM开发计划.md)：本轮新增 SLAM 工作入口，先设计，首批实施 S0–S2。
2. [足球门识别主线开发计划.md](足球门识别主线开发计划.md)：球门路线入口，G0–G1 门禁和既有状态保留。
3. [GOAL_P3_真实球门检测修复执行计划.md](GOAL_P3_真实球门检测修复执行计划.md)：球门根因细节与历史实验矩阵参考。
4. [GOAL_P3_下一窗口交接提示词.md](GOAL_P3_下一窗口交接提示词.md)：球门分支基线和历史交接。
5. [细线回波验证与逐级开发计划.md](细线回波验证与逐级开发计划.md)：当前运动中细线实时检测路线；W1 工具已完成，真实归属与运动实时能力仍待验证。
6. `固定点转台操场建图计划.md`：独立转台路线、采集、算法、门禁和验收入口。
7. `MASTER_开发与验收总计划.md`：历史移动建图状态、失败证据和后续扩展路线。
8. `当前开发执行手册.md`：无 IMU 移动建图历史执行手册。
9. `05_开发执行规范.md`：代码、测试、证据和表述规则。
10. `evidence/`：历史和当前运行证据，不作为新的开发计划。

当前转台开发版证据：`evidence/turntable/20260915-development-final/`。该目录明确标记 `DEVELOPMENT / DIAGNOSTIC / ESTIMATED_ANGLE`，包含 A 原始基线、B 静止未补偿、C 估计角度、D 受约束微调对照以及 PLY/PCD、来源着色预览和自包含 ZIP。

## 6. 后续部署边界

既有 PCAP 分析、目标检测与 WebUI 工作继续在 Windows 本机完成，WSL2/ROS2 不作为这些任务的前置条件。2026-10-29 新增的雷达＋IMU SLAM 路线允许在 WSL2 Ubuntu 22.04/Humble 上验证 C++ LIO 离线算法；硬件采集在设备访问可靠的 Linux/Jetson 上进行。WSL2 结果不能替代 Jetson Orin Nano/Humble 的 ARM 性能、实时输入和长测验收。
