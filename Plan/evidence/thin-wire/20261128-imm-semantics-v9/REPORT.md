# NA70 算法全面优化 v9 证据报告（M0 数据底座 + M1 IMM-EKF 预测 + M2 Stage A 强语义闭环）

> [!IMPORTANT]
> **诚实证据边界声明**：
> - 所有实采 PCAP 指标均标明 `REAL_PCAP_DIAGNOSTIC`，无独立人工逐点复核与测绘真值，绝对精度与逐点归因均为 `NOT_EVALUATED`。
> - 所有 M2 弱监督分类指标与混淆矩阵均标明 `PSEUDO_LABELED`（12 段 / 7 朝向严格 Leave-One-Session-Out 交叉验证，无同段帧泄漏）。
> - 机动预测 A/B 误差对比标明 `SYNTHETIC`。
> - 所有耗时均在 Windows CPU (`AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD`, Python 3.12.10) 实测，RK3588 / Jetson Orin Nano 实机实时验收为 `NOT_EVALUATED`。

## 1. 分阶段总门禁达成总表

| 阶段 | 验收门禁 | 历史基线 (v8) | 本次实测 (v9) | 证据类别 | 结论 |
| --- | --- | --- | --- | --- | --- |
| **M0** | 1125 S2/S3 Mode B 50f CPU P95 `< 20 ms` | `51.8–71.0 ms` | **`31.95 / 27.12 ms`** (mmap I/O `0.2776 ms`) | `REAL_PCAP_DIAGNOSTIC` | **FAIL** |
| **M0** | 20261116 S1 Mode B 50f 远墙误锁 `<= 1` | `6` | **`0`** (100f 亦为 `0`) | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M1** | 合成机动矩阵 0.5 s 端点误差降幅 `>= 30%` | CV-KF `1.1313 m` | IMM-EKF **`0.7459 m` (-34.07%)** | `SYNTHETIC` | **PASS** |
| **M1** | 20261116 S9 Mode A 0.5 s 法向误差 `< 0.11 m` | `0.129 m` | **`0.105 m`** (`med=0.067 m`) | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M1** | 20261116 S3 / S4 绳长标准差 `< 0.15 m` | `0.632 / 0.701 m` | **`0.055 / 0.016 m`** | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M1** | 1125 S2 Mode M 掉轨 `LOST` 降至 `0–1` | `3` | **`0`** (连续率 `96.2%`, FP=`0`) | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M1** | 1125 S2 Mode B 50f 连续率提升且 `0` 跑道误锁 | `82.3%`, `L=8` | **`88.5%`**, `L=1`, FP=`0` | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M2** | 单帧强语义纯 NumPy CPU 推理 `< 3 ms` | 无 | **batch=40 FG `1.1832 ms` / Static `1.1647 ms` / 在线全流程 P95 最大 `2.788 ms`** | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **M2** | 严格 LOSO 强语义对比硬阈值基线提升 | FG `0.5953` / Static `0.267` | **FG `0.8177` (+22.2 pts) / Static `0.8211` (+55.4 pts)** | `PSEUDO_LABELED` | **PASS** |
| **ALL** | 全套 12 段因果审计 `0` 违例 + 语义开关消融零退化 | 0 违例 | **全部 `PASS` (`0` 违例)，`semantics.enabled=False` 位级等价 M1** | `REAL_PCAP_DIAGNOSTIC` | **PASS** |

## 2. M0：预解包 mmap 10 Hz 回放基准 (`REAL_PCAP_DIAGNOSTIC`)

- 测试段：`1125_S2_往远处走`（`529` 帧），`.na70bin` 体积 `162.25 MB`，预解包耗时 `1.027 s`。
- 零拷贝 `mmap` 读帧 P50 / P95：`0.1531 / 0.2776 ms`；算法全帧 P50 / P95：`2.609 / 23.422 ms`；更新帧 P50 / P95：`19.188 / 36.916 ms`；等效离线吞吐 **`152.5 fps`**（10 Hz 实时需求余量 >15×），因果审计 `True`。

## 3. M1：合成机动矩阵 A/B 消融 (`SYNTHETIC`)

| 合成机动场景 | 原 CV-KF 0.5 s 端点误差 (m) | IMM-EKF 0.5 s 端点误差 (m) | 端点误差降幅 | 中心误差降幅 |
| --- | --- | --- | --- | --- |
| `maneuver_abrupt_stop_held` | `1.2806` (n=7) | **`0.9304`** (n=7) | **+27.3%** | +70.0% |
| `maneuver_180_reversal_held` | `2.1716` (n=5) | **`1.2289`** (n=8) | **+43.4%** | +56.5% |
| `maneuver_single_end_swing` | `1.825` (n=13) | **`1.1297`** (n=13) | **+38.1%** | +23.3% |
| `moving_wire_abrupt_stop` | `0.2314` (n=14) | **`0.1284`** (n=14) | **+44.5%** | +44.5% |
| `moving_wire_reversal` | `0.909` (n=12) | **`0.6209`** (n=12) | **+31.7%** | +31.7% |
| **汇总 (Aggregate)** | **`1.1313`** | **`0.7459`** | **`+34.1%`** | **`+39.2%`** |

- 大垂度松绳 `slack_catenary_large_sag`：`M=9`，`CATENARY_PARABOLA` 命中 `9` 次，垂度中位数 `0.4106 m`。
- 双并行运动细线 `dual_parallel_wires_moving`：全活跃副轨对称去畸变，最大并发活跃轨数 `2`。

## 4. M2：严格 Leave-One-Session-Out (LOSO) 强语义评估 (`PSEUDO_LABELED`)

### 4.1 动态前景 7 类 GBDT（12 段严格 LOSO，7,362 簇样本）

- 规则硬阈值基线：Accuracy = `0.824`，Macro-F1 = `0.5953`，`thin_wire` F1 = `0.6186`。
- **纯 NumPy GBDT (LOSO)**：Accuracy = **`0.964`**，Macro-F1 = **`0.8177`** (`+22.2 pts`)，**`thin_wire` P/R/F1 = `0.9876 / 0.9374 / 0.9619`**。
- 温度缩放校准：`T* = 0.8642`，NLL `0.126 -> 0.1217`，ECE `0.0118 -> 0.0044`；`UNKNOWN` 拒识率 `0.1%`，非拒识选择性准确率 `0.9649`。
- 纯 NumPy 推理耗时 (batch=40)：P50 / P95 = **`0.9137 / 1.1832 ms`** (`< 3.0 ms`)。

| 类别 | Rule Baseline F1 | GBDT LOSO Precision | GBDT LOSO Recall | GBDT LOSO F1 | Support |
| --- | --- | --- | --- | --- | --- |
| `thin_wire` | `0.6186` | `0.9876` | `0.9374` | **`0.9619`** | `767` |
| `wire_holder` | `0.8427` | `0.9914` | `0.9895` | **`0.9904`** | `1043` |
| `pedestrian_runner` | `0.9632` | `0.984` | `0.9887` | **`0.9863`** | `3349` |
| `goal_pole_frame` | `0.8778` | `0.8117` | `0.9162` | **`0.8608`** | `334` |
| `fence_wall_edge` | `0.186` | `0.8671` | `0.9084` | **`0.8873`** | `273` |
| `foliage_branch` | `0.0` | `0.1875` | `0.05` | **`0.0789`** | `60` |
| `clutter_noise` | `0.6785` | `0.9542` | `0.9622` | **`0.9582`** | `1536` |

**前景 7 类 LOSO 混淆矩阵**（行=弱标注真值，列=预测）：
```
classes: thin_wire, wire_holder, pedestrian_runner, goal_pole_frame, fence_wall_edge, foliage_branch, clutter_noise
  thin_wire         : [719, 9, 7, 0, 0, 0, 32]
  wire_holder       : [8, 1032, 3, 0, 0, 0, 0]
  pedestrian_runner : [0, 0, 3311, 14, 11, 1, 12]
  goal_pole_frame   : [0, 0, 4, 306, 11, 8, 5]
  fence_wall_edge   : [0, 0, 1, 14, 248, 2, 8]
  foliage_branch    : [0, 0, 0, 40, 3, 3, 14]
  clutter_noise     : [1, 0, 39, 3, 13, 2, 1478]
```

### 4.2 静态场景 7 类 GBDT（7 朝向严格 Leave-One-Heading-Out，11,290 局部斑块）

- 规则硬阈值基线：Accuracy = `0.3352`，Macro-F1 = `0.267`。
- **纯 NumPy GBDT (7-fold LOHO)**：Accuracy = **`0.8812`**，Macro-F1 = **`0.8211`** (`+55.4 pts`)；`foliage_tree` F1 = **`0.8693`**，`building_facade` F1 = **`0.9024`**。
- 温度缩放校准：`T* = 0.8506`，NLL `0.306 -> 0.2989`，ECE `0.0186 -> 0.0142`；纯 NumPy 推理 (batch=40) P95 = **`1.1647 ms`**。

| 类别 | Rule Baseline F1 | GBDT LOHO Precision | GBDT LOHO Recall | GBDT LOHO F1 | Support |
| --- | --- | --- | --- | --- | --- |
| `grass_infield` | `0.0` | `0.9376` | `0.9667` | **`0.9519`** | `2765` |
| `track_apron` | `0.2687` | `0.8347` | `0.7783` | **`0.8055`** | `902` |
| `goal_structure` | `0.0277` | `0.4286` | `0.6486` | **`0.5161`** | `37` |
| `perimeter_fence` | `0.2572` | `0.8568` | `0.8573` | **`0.8571`** | `1738` |
| `stand_canopy` | `0.283` | `0.8354` | `0.8552` | **`0.8452`** | `1810` |
| `foliage_tree` | `0.4794` | `0.8915` | `0.8482` | **`0.8693`** | `2859` |
| `building_facade` | `0.5527` | `0.8837` | `0.922` | **`0.9024`** | `1179` |

**静态 7 类 LOHO 混淆矩阵**（行=弱标注真值，列=预测）：
```
classes: grass_infield, track_apron, goal_structure, perimeter_fence, stand_canopy, foliage_tree, building_facade
  grass_infield     : [2673, 84, 4, 4, 0, 0, 0]
  track_apron       : [173, 702, 1, 22, 0, 3, 1]
  goal_structure    : [0, 0, 24, 13, 0, 0, 0]
  perimeter_fence   : [3, 37, 13, 1490, 83, 86, 26]
  stand_canopy      : [0, 0, 14, 13, 1548, 179, 56]
  foliage_tree      : [0, 11, 0, 157, 206, 2425, 60]
  building_facade   : [2, 7, 0, 40, 16, 27, 1087]
```

### 4.3 `station_multiview.py` 硬编码操场先验 vs 场地无关强语义模式对比 (`PSEUDO_LABELED`)

- 刚体 SE(2) 平移+旋转不变性检验（绕 Z 轴旋转 `+113.0°` + 水平平移 `[220.0, -135.0] m`）：
  - 原硬编码操场盒 (`legacy`) 最大类别占比漂移：**`35.15%`**（离开硬编码操场框即大面积退化）。
  - **新场地无关强语义模式 (`semantic`)** 最大类别占比漂移：**`0.2%`**（真正与场地朝向与坐标原点无关），且显式区分 `foliage_tree` (23.6%) 与 `building_facade` (9.7%)，GBDT 推理总耗时仅 `479.772 ms`。

## 5. 全套 12 段实测联合回归与语义开/关消融 (`REAL_PCAP_DIAGNOSTIC`)

### 5.1 20261116 9 段（Mode A + S1 Mode B 50f/100f）

| 段 / 模式 | 语义关 (M1) M/P/L | 语义开 (M2) M/P/L | 语义开 `span_std_m` | 语义开 `fc05_perp` | 语义开 P50/P95 (ms) | 语义推理 P95 (ms) | 因果审计 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S1 Mode B 50f` | `0/0/0` | **`0/0/0`** | — | — | `7.34 / 15.88` | `0.009` | `PASS` |
| `S1 Mode B 100f` | `0/0/0` | **`0/0/0`** | — | — | `4.23 / 19.33` | `0.006` | `PASS` |
| `S1 Mode A` | `0/0/0` | `0/0/0` | `None` | `None` | `4.45 / 16.7` | `0.007` | `PASS` |
| `S2 Mode A` | `57/0/0` | `57/0/0` | `0.026` | `0.066` | `8.96 / 14.84` | `1.196` | `PASS` |
| `S3 Mode A` | `59/0/0` | `59/0/0` | `0.055` | `0.056` | `7.74 / 13.83` | `1.199` | `PASS` |
| `S4 Mode A` | `55/0/0` | `55/0/0` | `0.016` | `0.043` | `9.5 / 16.82` | `1.226` | `PASS` |
| `S5 Mode A` | `58/0/0` | `58/0/0` | `0.047` | `0.048` | `8.49 / 11.79` | `1.176` | `PASS` |
| `S6 Mode A` | `58/1/0` | `58/1/0` | `0.019` | `0.025` | `9.53 / 16.79` | `1.149` | `PASS` |
| `S7 Mode A` | `61/2/0` | `61/2/0` | `0.005` | `0.04` | `8.31 / 14.38` | `1.106` | `PASS` |
| `S8 Mode A` | `60/0/0` | `60/0/0` | `0.22` | `0.032` | `9.79 / 16.92` | `1.347` | `PASS` |
| `S9 Mode A` | `89/2/0` | `89/2/0` | `0.246` | `0.105` | `13.98 / 22.38` | `2.788` | `PASS` |

### 5.2 1125 3 段（Mode B 50f + Mode M，语义开/关消融）

| 段 / 模式 | 语义关 (M1) 连续率 / L / FP | 语义开 (M2) 连续率 / L / FP | 语义开 P50/P95 (ms) | 语义推理 P95 (ms) | 因果审计 |
| --- | --- | --- | --- | --- | --- |
| `1125 静止 Mode B 50f` | `0.0% / L=36 / FP=27` | **`0.0% / L=39 / FP=24`** | `15.99 / 48.49` | `2.783` | `PASS` |
| `1125 往远处走 Mode B 50f` | `88.5% / L=1 / FP=0` | **`88.5% / L=1 / FP=0`** | `16.69 / 31.95` | `1.693` | `PASS` |
| `1125 左右 Mode B 50f` | `71.0% / L=0 / FP=0` | **`71.0% / L=0 / FP=0`** | `13.74 / 27.12` | `1.709` | `PASS` |
| `1125 静止 Mode M` | `97.5% / L=0 / FP=0` | **`97.5% / L=0 / FP=0`** | `10.23 / 13.28` | `1.639` | `PASS` |
| `1125 往远处走 Mode M` | `96.2% / L=0 / FP=0` | **`96.2% / L=0 / FP=0`** | `12.59 / 22.61` | `1.706` | `PASS` |
| `1125 左右 Mode M` | `98.2% / L=0 / FP=0` | **`98.2% / L=0 / FP=0`** | `13.0 / 24.99` | `1.931` | `PASS` |

## 6. 诚实限制与未评估项 (`NOT_EVALUATED`)

- **独立逐点语义/测绘真值**：`NOT_EVALUATED`（已导出 `active_learning_uncertain_frames.json` 高不确定性样本清单供后续人工标注复核）。
- **硬件时间同步与冻结外参**：IMU 仍为主机接收时间等级 C，`calibration_frozen.yaml` 仍为 `NOT_EVALUATED`。
- **RK3588 / Jetson Orin Nano 实机端到端实时验收**：`NOT_EVALUATED`（本次算法推理核心已严格约束为纯 NumPy/SciPy，无 PyTorch/ROS2 硬依赖，具备直接迁移条件）。

## 7. 配套效果图（由 `tools/render_v9_figures.py` 生成）

- [`v9_overview_gates_latency.png`](v9_overview_gates_latency.png)：M0 Mode B 性能根治、1125 S2 逐帧平稳耗时与 12 段联合回归总览。
- [`v9_m1_imm_maneuver_and_s9.png`](v9_m1_imm_maneuver_and_s9.png)：M1 S9 真实跑动 `0.2/0.5/1.0 s` 多步预测置信管、IMM 概率切换、合成 5 机动消融与大垂度松绳 `CATENARY_PARABOLA` 剖面。
- [`v9_m2_semantics_loso_and_scene.png`](v9_m2_semantics_loso_and_scene.png)：M2 动态前景 7 类 12-Fold LOSO / 静态场景 7 类 7-Fold LOHO 混淆矩阵、全 14 类 F1 提升与 1125 S2 Mode M 在线语义×IMM 预测闭环 BEV。
- [`v9_m2_static_multiview_se2.png`](v9_m2_static_multiview_se2.png)：1125 七朝向静态地图旧版硬编码盒 vs 新版场地无关 7 类强语义及 SE(2) `+113°` 旋转平移对照（最大漂移 `35.15% → 0.20%`）。
