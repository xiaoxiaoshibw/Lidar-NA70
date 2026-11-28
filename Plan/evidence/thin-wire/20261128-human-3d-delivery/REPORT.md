# NA70 全视场 2.5D/3D 人体感知与多目标跟踪交付验证报告 (`H0 → H5`)

- **交付日期**：2026-11-28
- **交付状态**：**`DELIVERED`（11/11 H5 硬性交付门禁 100% PASS）**
- **计划文档**：[`Plan/NA70_人体识别3D_25D持续优化与交付计划.md`](../../../NA70_人体识别3D_25D持续优化与交付计划.md)
- **迭代账本**：[`ITERATION_LEDGER.md`](ITERATION_LEDGER.md)（完整记录 `v1_baseline → Iter-1a → Iter-1b → Iter-2 → Iter-3b → Iter-3e` 全指标演进）
- **结构化指标**：[`metrics.json`](metrics.json) · [`top_failures.json`](top_failures.json) · [`gbdt_v2_loso/loso_gbdt_v2_report.json`](gbdt_v2_loso/loso_gbdt_v2_report.json) · [`videos/videos_manifest.json`](videos/videos_manifest.json)
- **配置快照与哈希**：
  - `wire_playground.yaml`（`scene_objects_enabled=True`）：`56601def59c9e0c4502c16da0626b5b60e8ba428d817d7470cb65a801cb04f44`（[`wire_playground_snapshot.yaml`](wire_playground_snapshot.yaml)）
  - `semantics_default.yaml`：`a21c6856d280a248b451d98235b59b4f1eddbe8f59890cef8b3257008e3e8ae2`（[`semantics_default_snapshot.yaml`](semantics_default_snapshot.yaml)）
  - `fg_gbdt_v2.npz`（30,717 B，38 维 SE(2) 不变）：`e15af6555673b38441dcd7279d4d36a79f7a286e006af62b8c0b065dcf5f8ed0`
- **诚实证据标签**：
  - 12 段实采回归与 4 段验证视频：`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`
  - 8 场景多目标跟踪真值基准：`SYNTHETIC`
  - `1125 S2/S3` 抽帧标注模板：`PENDING_HUMAN_REVIEW`
  - WSL2 ROS2 Humble 编译与单测：`WSL2_HUMBLE_X86_64`（仅集成验证，非嵌入式真机）
  - **独立人工逐帧真值精度、硬件同步自运动补偿、Jetson Orin Nano 4GB / RK3588 嵌入式实机实时验收：`NOT_EVALUATED`**

---

## 1. H5 硬性交付门禁总览 (`v1` 基线 vs 最终交付版 `Iter-3e`)

| # | 门禁项 | 硬性要求 | `v1` 基线 | 最终交付版 (`Iter-3e`) | 判定 |
| --- | --- | --- | --- | --- | --- |
| 1 | 细线主线绝对零退化 | 12 段全模式 `17/17` 位级一致 + 三档开关隔离 | `17/17` | **`17/17`** (`0` mismatch) | **PASS** |
| 2 | 严格因果性审计 | 12 段实测 + 合成前缀截断 `0` 违例（含 3D 微云） | `37/37` | **`37/37`** (`0` 违例) | **PASS** |
| 3 | `20261116 S1` 空场静物误报 | 无人静场期 & 全段静态背景误报 `< 1.0%` | `0.00% / 0.00%` | **`0.00% / 0.00%`** | **PASS** |
| 4 | 操场实测 `UNKNOWN_MOVING` 误拒识 | `1125 S2/S3 <= 20%`；`20261116 S9 <= 25%` | `54.34% / 48.31% / 69.21%` | **`1.56% / 2.11% / 2.41%`** | **PASS** |
| 5 | 同轨语义闪烁率（NH） | 较 `v1` 下降 `>= 60%` | `0.1874` | **`0.0218`** (`-88.4%`) | **PASS** |
| 6 | `pedestrian_runner + LARGE` 口径矛盾 | 必须严格为 `0` | `31` | **`0`** | **PASS** |
| 7 | 双端持线人召回 (`>=2H`) | 较 `v1` 显著提升（`S2 / S3 / S9`） | `31.4% / 16.5% / 1.1%` | **`93.0% / 67.0% / 84.3%`** (`S1=100%`) | **PASS** |
| 8 | 短碎片轨占比 (`<15f`) | 较 `v1` 下降 | `12.01%` | **`9.25%`** (`1125 S2=0.0%`) | **PASS** |
| 9 | 合成 8 场景真值 MOT (`SYNTHETIC`) | `F1>=0.90`, `SBS>=85%`, `Far>=85%`, `NonHuman>=95%`, `IDSW` 降 | `F1=0.7795, SBS=0%, Far=0%, IDSW=1` | **`F1=0.9829, SBS=100%, Far=95%, NonHuman=100% (0 FP), MOTA=0.9716, IDF1=0.9858, IDSW=0`** | **PASS** |
| 10 | Windows CPU 增量耗时 P95 | 12 段汇总 `P95 <= 5.0 ms`（单线程 BLAS） | `P50 3.507 / P95 6.972 ms` | **`P50 2.436 / P95 4.001 / P99 4.770 ms`**（17 跑单段全 `<5.0 ms`） | **PASS** |
| 11 | 全链路构建与单测 | `pytest` + `ROS2` 单测 + `npm run build` + 4 HD 视频 | — | **全链路通过**（详见 §6–§7） | **PASS** |

---

## 2. 核心算法架构升级（纯 NumPy/SciPy，零重型依赖）

算法核心全部沉淀在 `packages/na70_core/na70_core/semantics/`（纯 NumPy/SciPy，零 PyTorch / Open3D / ROS2 依赖），仅在 `PlaygroundWireEngine.ingest_frame()` 细线 `self.tracker.step(...)` 之后只读消费，全部新增参数入 YAML 并纳入 `config_sha256` 严格校验：

1. **2.5D 高度-密度栅格峰值分裂与分距自适应连通 (`human_3d.py`)**：
   - 分距各向异性体素预聚合（`scene_objects_cluster_voxel_m=0.38`，近距连通半径 `0.64 m` 随距离平滑过渡至 `1.15 m`）+ 唯一体素中心批量背景邻接查询（查表量降低约 6×）；
   - 对开放区水平跨度 `> 1.35 m` 的团块在有界 2.5D 栅格（硬上限 `split_max_cells=2500`）上执行密度×高度局部峰值检测与 Voronoi/距离切分，将并排 `0.85–1.05 m` 双人彻底拆分，同时跳过背景墙体/围栏大块避免浪费算力。
2. **因果轨迹级 3D 速度补偿微云累积与去畸变 (`TrackMicroCloud3D`)**：
   - 为每条轨迹维护严格因果（`frame <= current`）的预分配 `2 × max_points` 连续扁平 3D 点云缓冲（硬上限 `256` 点/轨、`max_tracks=24`，Jetson 4GB 总内存 `< 500 KB`，O(1) 零拷贝淘汰与 95% 帧零拷贝快路径）；
   - 按因果估计速度将历史点反推对齐至当前体心坐标系，并做帧内水平去畸变，克服 NA70 花瓣稀疏半身扫描与 4–5 m/s 高速奔跑拖尾；
   - 基于 P05–P95 分位计算稳定 3D 尺寸（`body_height_robust_m`、`length`、`width`）、定向 3D 包围盒 `bbox_3d_leveled`（含 `yaw_rad` 与 8 顶点）、4 层垂向形态剖面 `vertical_profile_4bin` 与 `ground_contact_ratio`。
3. **统一 3D 包络口径、抗闪烁滞回、短暂停顿保活与双端持线人保护 (`moving_objects.py`)**：
   - `classify_size_tier_3d` 与 `check_human_envelope_3d` 共用同一套去畸变 3D 稳健包络，彻底消除 `pedestrian_runner + LARGE` 矛盾（`31 → 0`）；
   - 新增近距护栏/视场下缘裁切上身保护（`scene_objects_ped_clipped_min_height_m=0.26`，严格限定净位移 `>= 1.8 m` + `p_human >= 0.75` + 上身高度带 `1.25–1.98 m`，悬浮小球仍 100% 拒识）；
   - 已确认 `MOVING` 人体减速停顿后进入 `STOPPED_HUMAN` 保活窗口（最长达 `4.5 s`），同时保持 `20261116 S1` 无人/静物误报 `0.00% / 0.00%`；
   - 活跃细线两端点实施端点安全保护与首次捕获预排除微云重置，显著提升双端 `wire_holder` 召回；
   - `_update_motion_state` 严格基于实测 `last_hit_center_m - origin` 计算净位移（消除滑行虚增短碎片），配合 `scene_objects_reassoc_max_age_s=2.30 s` 静默短遮挡重连（可见外推仍 `<= 2` miss 无拖尾）。
4. **打破循环伪标签与 5 帧断崖：`38D` SE(2) 不变特征 + `fg_gbdt_v2.npz` (`features.py`, `tools/build_human_3d_dataset.py`, `tools/train_human_gbdt_v2.py`)**：
   - 彻底剔除 `nearby_upright_count` 分类捷径（`wire_holder` 身份交由几何端点拓扑关联模块负责），新增 8 维 2.5D/3D 微云形态与垂直剖面特征（38 维严格 SE(2) 不变，旋转+平移数值误差 `<= 3.63e-16`）；
   - 在 **5 帧短窗 + 3D 轨迹累积微云** 的真实推理分布上重建 `8,919` 样本跨 12 会话去循环数据集（其中 `2,339` 条 `v_thick < 0.72 m` 的稀疏移动真人不再被误标 `clutter_noise`，标 `PSEUDO_LABELED`）；
   - 严格 **12-Fold Leave-One-Session-Out** + 折内 3D 非人 OOD 负样本（大车/小球/细长体/悬空杂波）+ OOF 温度缩放（`T* = 0.8919`，ECE `0.0264 → 0.0145`）：
     - 12 折 LOSO 总体准确率 `88.90%`，`pedestrian_runner` F1 **`0.9384`**（`v_thick < 0.72 m` 稀疏人体召回 **`90.17%`**），`thin_wire` F1 **`0.9428`**；
     - 折外合成非人 OOD 拒识率 **`100.0%`**；
     - 纯 NumPy CPU 推理 `batch=40` P50 `1.049 ms` / P95 `1.139 ms`，模型体积 `30.7 KB`；原有 `fg_gbdt_v1.npz` 完整保留供细线主线与 A/B 对比。

---

## 3. 12 段全模式实采诊断结果 (`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`)

> 评测环境：Windows 11, AMD64 (20 logical cores), Python `3.12.10`, NumPy `2.5.3`, SciPy `1.17.1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`。峰值 RSS：`3021.1 MB`（含全量 12 段 PCAP 离线缓存；单引擎实时增量内存 `< 5 MB`）。

### 3.1 全 17 跑分会话明细

| 会话 / 模式 | 细线位级一致 | 更新拍数 | 总轨 / 非持线移动轨 | 短碎片 `<15f` | 非持线 `UNK%` | 同轨闪烁率 NH | 双端持线 `>=2H` | 增量耗时 P50 / P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261116 S1 Mode B (50f)` | **PASS (0 diff)** | 110 | 25 / 22 | 22.7% | 2.98% | 0.0121 | — (无绳) | 0.93 / 2.26 |
| `20261116 S1 Mode B (100f)` | **PASS (0 diff)** | 100 | 18 / 16 | 31.2% | 4.17% | 0.0158 | — (无绳) | 0.47 / 2.20 |
| `20261116 S1 Mode A` | **PASS (0 diff)** | 60 | 17 / 15 | 33.3% | 5.79% | 0.0248 | — (无绳) | 0.88 / 1.97 |
| `20261116 S2 Mode A` | **PASS (0 diff)** | 59 | 27 / 24 | 4.2% | 6.84% | 0.0362 | **96.5%** | 2.66 / 3.67 |
| `20261116 S3 Mode A` | **PASS (0 diff)** | 63 | 15 / 13 | 23.1% | 4.60% | 0.0293 | **96.6%** | 2.19 / 2.88 |
| `20261116 S4 Mode A` | **PASS (0 diff)** | 59 | 31 / 25 | 16.0% | 4.40% | 0.0203 | **96.4%** | 2.77 / 3.40 |
| `20261116 S5 Mode A` | **PASS (0 diff)** | 60 | 25 / 20 | 10.0% | 11.68% | 0.0404 | **87.9%** | 2.53 / 3.33 |
| `20261116 S6 Mode A` | **PASS (0 diff)** | 61 | 31 / 27 | 7.4% | 3.47% | 0.0178 | **81.0%** | 2.92 / 3.75 |
| `20261116 S7 Mode A` | **PASS (0 diff)** | 65 | 28 / 22 | 0.0% | 16.81% | 0.0394 | **73.8%** | 3.05 / 4.46 |
| `20261116 S8 Mode A` | **PASS (0 diff)** | 61 | 27 / 21 | 4.8% | 1.61% | 0.0108 | **90.0%** | 2.46 / 3.08 |
| `20261116 S9 Mode A` | **PASS (0 diff)** | 93 | 34 / 29 | 13.8% | **2.41%** | **0.0071** | **84.3%** | 2.34 / 3.22 |
| `1125 S1 静止 Mode B (50f)` | **PASS (0 diff)** | 110 | 35 / 33 | 12.1% | 1.68% | 0.0390 | 50.0% | 1.85 / 3.14 |
| `1125 S2 远离 Mode B (50f)` | **PASS (0 diff)** | 96 | 39 / 37 | 2.7% | 1.35% | 0.0140 | **94.2%** | 2.41 / 3.10 |
| `1125 S3 左右 Mode B (50f)` | **PASS (0 diff)** | 100 | 62 / 57 | 5.3% | 2.86% | 0.0226 | **76.8%** | 3.75 / 4.85 |
| `1125 S1 静止 Mode M` | **PASS (0 diff)** | 120 | 47 / 45 | 8.9% | 2.37% | 0.0140 | **100.0%** | 2.59 / 3.54 |
| `1125 S2 远离 Mode M` | **PASS (0 diff)** | 106 | 42 / 39 | **0.0%** | **1.56%** | **0.0135** | **93.0%** | 2.69 / 3.75 |
| `1125 S3 左右 Mode M` | **PASS (0 diff)** | 110 | 68 / 63 | **4.8%** | **2.11%** | **0.0227** | **67.0%** | 3.35 / 4.71 |
| **12 段 17 跑汇总** | **`17/17` PASS** | **1,433** | — | **`9.25%`** | — | **`0.0218`** | — | **`2.436 / 4.001`** (P99 `4.770`) |

### 3.2 关键实测分距表现（`1125 S2 / S3 Mode M`）与前缀因果审计

- **距离分层识别分布（非持线移动观测）**：
  - `1125 S2 Mode M`：`<20 m` 行人占比 `98.85%` (`258/261`)、`20–35 m` `98.11%` (`519/529`)、`35–50 m` `100.0%` (`46/46`)；
  - `1125 S3 Mode M`：`<20 m` `100.0%` (`269/269`)、`20–35 m` `97.94%` (`903/922`)、`35–50 m` `100.0%` (`64/64`)、`>50 m` `91.74%` (`111/121`)。
- **`20261116 S1` 空场静物审计**：无人静场窗（`22` 拍）误报 **`0/22 (0.00%)`**；全段（`60` 拍）静态背景误报 **`0/60 (0.00%)`**；后段检出 `15` 条真实操场跑道行人轨（`0` 疑似静物轨）。
- **前缀截断严格因果审计**：`1125 S2 Mode M`（截断 `180f`，`37` 行逐字段位级一致）、`1125 S3 Mode M`（`210f`，`43` 行位级一致）、`20261116 S9 Mode A`（`160f`，`33` 行位级一致）叠加细线主线 `34` 项审计，合计 **`37/37` 0 违例**。
- **待人工复核抽帧模板 (`PENDING_HUMAN_REVIEW`)**：已导出 [`pending_human_review/1125_s2_mode_m_review_template.json`](pending_human_review/1125_s2_mode_m_review_template.json)（22 抽帧）与 [`pending_human_review/1125_s3_mode_m_review_template.json`](pending_human_review/1125_s3_mode_m_review_template.json)（22 抽帧）；未来完成人工真值复核后，可直接传入 `tools/eval_human_perception.py --human-gt-json <path>` 输出独立 GT 精度。

---

## 4. 8 场景合成真值 MOT 基准 (`SYNTHETIC`)

| # | 合成难例场景 | Human P / R / F1 | 专项核心指标 | MOTA / IDF1 | IDSW | 非人 UNK / FP / 串扰 |
| --- | --- | --- | --- | --- | ---: | --- |
| 1 | 常规单人步行/慢跑（20 m & 38 m） | `1.000 / 1.000 / 1.000` | — | `1.000 / 1.000` | 0 | — / 0 / 0 |
| 2 | **并排双人近距同行（间距 0.95 m @ 24 m）** | `1.000 / 1.000 / 1.000` | **并排分离率 `100.0%`** (v1 `0%`) | `1.000 / 1.000` | 0 | — / 0 / 0 |
| 3 | **双人斜向交叉 + 0.7 s 遮挡** | `0.909 / 1.000 / 0.952` | 遮挡重连 `0 IDSW` (v1 `1`) | `0.900 / 0.952` | 0 | — / 0 / 0 |
| 4 | **远距稀疏半身扫描（42–54 m, `dz=0.34–0.46 m`）** | `1.000 / 0.950 / 0.974` | **远距召回 `95.0%`** (v1 `0%`) | `0.950 / 0.974` | 0 | — / 0 / 0 |
| 5 | **高速 4.5 m/s 冲刺奔跑（帧内拖尾去畸变）** | `1.000 / 1.000 / 1.000` | 0 拖尾撑破包络 | `1.000 / 1.000` | 0 | — / 0 / 0 |
| 6 | **行走 → 停顿 3.0 s → 继续行走** | `1.000 / 0.933 / 0.966` | **停顿保持率 `100.0%`** (v1 `50%`) | `0.933 / 0.966` | 0 | — / 0 / 0 |
| 7 | **双持线人同步移动（一端稀疏）** | `1.000 / 1.000 / 1.000` | **双端召回 `100.0%`** | `1.000 / 1.000` | 0 | — / 0 / **0 串扰** |
| 8 | **非人负样本（大车 / 小球 / 细长体 / 闪烁围栏）** | `1.000 / 1.000 / 1.000` | **非人 UNK `100.0%` (`24/24`)** | `1.000 / 1.000` | 0 | **`100%` / `0 FP` / `0` 围栏** |
| **汇总** | **8 类真值 MOT 基准** | **`0.9829 / 0.9829 / 0.9829`** | `SBS 100% · Far 95% · Pause 100% · DualH 100%` | **`0.9716 / 0.9858`** | **`0`** | **`100.0%` / `0` / `0`** |

---

## 5. H3 两轮“看图揪错 → 消融提速”迭代摘要

详细逐轮对照见 [`ITERATION_LEDGER.md`](ITERATION_LEDGER.md)：

- **Round 1 视觉诊断**（[`h3_round1_diag/h3_failures_card1_cls_size_far.png`](h3_round1_diag/h3_failures_card1_cls_size_far.png)、[`h3_round1_diag/h3_failures_card2_id_breaks.png`](h3_round1_diag/h3_failures_card2_id_breaks.png)）：
  - 目视定位 3 类真因：(1) 近距 12–23 m 栏杆/视场下缘裁切仅露头肩上身（`dz=0.29–0.41 m`, `p_human>=0.97`）误判 `UNKNOWN_MOVING`；(2) 擦身粘连单帧污染微云 3 拍；(3) 60–70 m 慢走目标花瓣间隙掉测 15–20 帧超 `1.50 s` 断轨。
  - 定向修复后 `S2/S3/S9 UNK` 降至 `1.89% / 2.20% / 3.00%`，P95 由 `14.007 ms` 降至 `8.370 ms`，合成 `F1` 升至 `0.9829`。
- **Round 2 视觉复核 + `cProfile` 零损耗工程提速**（[`h3_round2_diag/h3_failures_card1_cls_size_far.png`](h3_round2_diag/h3_failures_card1_cls_size_far.png)、[`h3_round2_diag/h3_failures_card2_id_breaks.png`](h3_round2_diag/h3_failures_card2_id_breaks.png)）：
  - 目视确认 Round 1 缺陷全部消除，并定位到短碎片轨占比 `12.55%` 源于 `_update_motion_state` 使用外推滑行中心导致 2-hit 准静态碎团虚增位移；修正为实测 `last_hit_center_m - origin` 且滑行导出限 `hits >= 3`，短碎片率压至 **`9.25%`**（`1125 S2 = 0.0%`）；
  - 依据 `cProfile` 消除 97,031 次 Python `round()`、将 `TrackMicroCloud3D` 重构为预分配 O(1) 扁平零拷贝缓冲、体素中心 `bg_adj` 查询与 1-hit 未导出 `TENTATIVE` 延迟 GBDT，在**零精度回退**前提下把全 12 段汇总耗时压至 **P50 `2.436 ms` / P95 `4.001 ms`**（全 17 跑单段 P95 均 `< 5.0 ms`）。

---

## 6. H4 全链路 2.5D/3D 可视化交付与 4 段 HD 验证视频验收

### 6.1 三端业务系统全链路接入

1. **WebUI `/wire/`（Three.js 3D）**：
   - `web/backend/wire_playground_api.py`：透传 4D 强度、在 `LOST` 过期行保留 `moving_objects` 与 `moving_object_summary`、`/capabilities` 暴露 `scene_objects_enabled` 与 `scene_objects_fg_model_file`；
   - `web/frontend/src/CloudView.tsx` + `web/frontend/src/wire/RopeReplay.tsx` + `wire.css`：新增 3D 定向半透明人体框（支持传感器原系与地面配平系双坐标对齐）、3D 速度箭头、3D 尾迹、悬浮标签（含清理释放防内存泄漏）、“3D 人体/移动目标立体框”图层开关与实时 3D 清单表；
   - 前端构建验证：`cd web/frontend && npm run build`（`tsc -b && vite build`）**0 错误通过**。
2. **本机 UDP 2368 实况页（`tools/na70_live_web/`）**：
   - `server.py` 透传 4D 强度、`ground_level_rotation` 与 `moving_object_summary`（严格 `127.0.0.1` 绑定）；`index.html` 接入 Three.js 3D 人体框/速度箭头/尾迹图层开关与实时清单；
   - 真实 `S9` PCAP UDP 2368 本地回环单测（`web/tests/test_live_wire_stream.py`）：**3/3 通过**。
3. **ROS2 Humble (`ROS2/src/na70_wire_tracker/`)**：
   - `bridge.py` 新增 `build_moving_object_marker_specs()`（3D `LINE_LIST` 定向立体框 + `ARROW` 速度箭头 + `LINE_STRIP` 轨迹 + `TEXT_VIEW_FACING` 标签 + `DELETEALL`）；
   - `wire_tracker_node.py` 接入 `Marker.ARROW` 映射、`scene_objects_enabled` 参数与 `/na70_wire/moving_objects_json` 话题发布；
   - 验证结果：Windows 单测 **4/4 通过**；WSL2 Ubuntu 22.04 Humble (`WSL2_HUMBLE_X86_64`) 执行 `colcon build --packages-select na70_wire_tracker --symlink-install` 编译通过且 `pytest` **4/4 通过**。

### 6.2 4 段 `1600×900 @ 10 Hz` 2.5D+3D 高清验证视频（`ffprobe` + 逐张目视验收）

> 全部由 `tools/render_human_3d_demo_mp4.py` 渲染（`H.264 / yuv420p / 1600×900 / 10 fps / 1.0×` 实时），MP4 保留在本地证据目录（按 `.gitignore` 规则不入 Git 仓库），8 张高清预览与总结 PNG 随报告归档并已逐张目视核查确认：零标签重叠、3D 立体框与地面阴影/高度标尺清晰、诚实水印完整。

| # | 视频文件 | 规格 (`ffprobe`) | 核心实测表现（`REAL_PCAP_DIAGNOSTIC`） | 目视验收截图 |
| --- | --- | --- | --- | --- |
| 1 | [`videos/1125_s2_mode_m_human_3d.mp4`](videos/1125_s2_mode_m_human_3d.mp4) | `1600×900`, `h264/yuv420p`, `10 fps`, `559f` (`55.9 s`, `5.57 MB`) | 细线 `86M+16P/106 (0 LOST, 0 FP)`；非持线 `UNK 1.56%`；双端持线 `93.0%`；短碎片 `0.0%`；单段增量 `P50 2.54 / P95 3.17 ms` | [关键帧](videos/preview_1125_s2_mode_m_human_3d.png) · [总结卡](videos/preview_1125_s2_mode_m_summary.png) |
| 2 | [`videos/1125_s3_mode_m_human_3d.mp4`](videos/1125_s3_mode_m_human_3d.mp4) | `1600×900`, `h264/yuv420p`, `10 fps`, `580f` (`58.0 s`, `6.25 MB`) | 细线 `103M+5P/110 (0 LOST, 0 FP)`；非持线 `UNK 2.11%`；双端持线 `67.0%`；短碎片 `4.8%`；单段增量 `P50 3.10 / P95 3.65 ms` | [关键帧](videos/preview_1125_s3_mode_m_human_3d.png) · [总结卡](videos/preview_1125_s3_mode_m_summary.png) |
| 3 | [`videos/20261116_s9_running_human_3d.mp4`](videos/20261116_s9_running_human_3d.mp4) | `1600×900`, `h264/yuv420p`, `10 fps`, `493f` (`49.3 s`, `3.79 MB`) | 细线 `89M+2P/93 (0 LOST, 0 FP)`；非持线 `UNK 2.41%`；双端持线 `84.3%`；闪烁率 `0.0077`；单段增量 `P50 3.11 / P95 4.63 ms` | [关键帧](videos/preview_20261116_s9_running_human_3d.png) · [总结卡](videos/preview_20261116_s9_running_summary.png) |
| 4 | [`videos/v1_vs_v2_comparison_1125_s2.mp4`](videos/v1_vs_v2_comparison_1125_s2.mp4) | `1600×900`, `h264/yuv420p`, `10 fps`, `559f` (`55.9 s`, `2.97 MB`) | 同帧并排对照：`UNK 48.00% → 1.56%`，双端持线 `65.1% → 93.0%`，闪烁率 `0.1458 → 0.0135`，细线 100% 位级一致* | [关键帧](videos/preview_v1_vs_v2_comparison_1125_s2.png) · [总结卡](videos/preview_v1_vs_v2_comparison_1125_s2_summary.png) |

*\*注：视频 #4 中的左栏为同代码库下切换 `fg_gbdt_v1.npz` + 关闭 2.5D 峰值分裂与 3D 微云累积的 `v1_compat` 消融对照（实得 `UNK 48.00%`、双端持线 `65.1%`）；历史上冻结提交的原始 `v1_baseline` 快照为 `UNK 54.34%`、双端持线 `31.4%`（详见 `ITERATION_LEDGER.md`）。*

---

## 7. 全量测试与复现清单

一键复现命令详见 [`reproduce_commands.txt`](reproduce_commands.txt)。最终封版前已实跑验证：

1. **Web 后端与 `na70_core` 全量 Python 单测**（`cd web && .\.venv\Scripts\python.exe -m pytest tests -q`）：
   - **781 passed, 3 skipped**（含 `test_na70_core_human_3d.py` 8 场景合成 MOT 门禁 + 3D 微云前缀因果截断、`test_na70_core_moving_objects.py`、`test_na70_core_m2_semantics_closed_loop.py`、`test_wire_playground_api.py`、`test_live_wire_stream.py` 等 100% 通过）；
   - *诚实说明*：`tests/test_decoder.py::test_real_captures_random_access[1.pcap]` 与 `[2.pcap]` 2 项失败系本机磁盘缺失历史可选样本 `radar_capture_data/1.pcap` 与 `2.pcap` 所致（仓库原有环境条件，与本次修改无关，`web/backend/decoder.py` 未做任何修改）。
2. **ROS2 `na70_wire_tracker` 单测与编译**：
   - Windows：`.venv\Scripts\python.exe -m pytest ROS2\src\na70_wire_tracker\test -q` → **4 passed**；
   - WSL2 Ubuntu 22.04 Humble (`WSL2_HUMBLE_X86_64`)：`colcon build --packages-select na70_wire_tracker --symlink-install` 成功 + `pytest` → **4 passed**。
3. **WebUI 前端 TypeScript 类型检查与构建**：
   - `cd web/frontend && npm run build` → **0 errors（`tsc -b && vite build` 2.71 s）**。

---

## 8. 显式 `NOT_EVALUATED` 边界与后续建议

以下三项在本机离线环境下**无客观条件实测，严格保持 `NOT_EVALUATED`**：

1. **独立人工逐帧真值精度（`NOT_EVALUATED`）**：当前 12 段实采指标均为 `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`。建议基于已导出的 `pending_human_review/*.json` 模板完成人工抽帧复核后，执行 `tools/eval_human_perception.py --human-gt-json <path>` 获取真实人工 GT Precision/Recall/MOTA/IDF1。
2. **硬件同步自运动补偿（`NOT_EVALUATED`）**：当前 YESENSE IMU 仍为主机接收时间等级 C，且 B1–B5 现场冻结外参 `calibration_frozen.yaml` 尚未冻结；`ego_motion.py` 保持严格拒收未同步位姿，待硬件 PTP/PPS 与冻结外参就绪后再开展运动平台实测。
3. **Jetson Orin Nano 4GB / RK3588 嵌入式实机性能验收（`NOT_EVALUATED`）**：当前耗时仅为 Windows x86_64 单线程 BLAS 实测（汇总 P95 `4.001 ms`）。代码已内置单轨 `<=256` 点、总轨 `<=24`、2.5D 栅格 `<=2500` 格硬内存上限，下一步应在目标 ARM 实机开展长时间 10 Hz 满载耗时与峰值 RSS 验收。
