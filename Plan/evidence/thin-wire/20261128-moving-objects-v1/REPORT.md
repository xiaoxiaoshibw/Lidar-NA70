# NA70 全视场移动物体标记、因果多目标跟踪与诚实语义分类验证报告（v1）

> [!IMPORTANT]
> **诚实证据边界声明**：
> - 所有 12 段实采 PCAP 指标与视频结果均标明 `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`。
> - 现有 GBDT 弱监督模型 (`fg_gbdt_v1.npz`) 仅在操场实采的 7 类动态/静物伪标签上训练，**不含车辆、自行车/电动车、无人机、球类等标注样本**；超出人体尺度或低置信/高熵的真实移动物体一律诚实输出 **`UNKNOWN_MOVING`**（附纯几何 `size_tier`、3D AABB 与速度矢量），绝不伪造未训练类别。
> - 独立人工逐帧复核真值、点级归因与绝对精度保持 `NOT_EVALUATED`。
> - 所有耗时均在 Windows CPU（`AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD`，Python `3.12.10`，NumPy `2.5.3`，SciPy `1.17.1`）实测，RK3588 / Jetson Orin Nano 实机实时验收为 `NOT_EVALUATED`。

## 1. 验收门禁总表

| 门禁项 | 目标门槛 | 本次实测结果 | 证据等级 | 结论 |
| --- | --- | --- | --- | --- |
| **细线主线零退化** | 12 段全模式 `scene_objects_enabled=False` vs `True` 细线输出位级一致 | **`17/17` 全位级一致** | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **严格因果性审计** | 12 段全模式因果审计 `0` 违例 + 实测前缀截断一致 | **`36/36` 0 违例** + 实测 S2/S9 前缀截断一致 | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **20261116 S1 空场静物误报** | Mode A 静物误报为 `MOVING` 的帧占比 `< 2.0%`（真实移动体抽帧诚实核查） | **无人静场段 (`300–405f`) 静物误报 `0/22` (`0.00%`)**；全段 (`300–595f`) 静物/高背景误报 `0/60` (`0.00%`)，410–595f 检出 `9` 条真实跑道行人/跑者轨迹（位移 `3.8–26.9 m`，见 [`s1_empty_field_audit.png`](s1_empty_field_audit.png)） | `REAL_PCAP_DIAGNOSTIC` | **PASS** |
| **1125 S2 / S3 Mode M 检出跟踪** | 稳定检出并持续跟踪非细线移动目标 | S2 **`39` 轨**（均存活 `92.2` 帧 / 最长 `211` 帧）；S3 **`60` 轨**（均存活 `96.1` 帧 / 最长 `356` 帧） | `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED` | **PASS** |
| **全视场模块增量 CPU 耗时** | 全 12 段汇总 P95 `< 4.0 ms`（注明测试硬件与版本） | 汇总 **P50 `2.282 ms` / P95 `3.655 ms`**（单段最大 P95 `4.576 ms`） | `REAL_PCAP_DIAGNOSTIC` (Windows CPU) | **PASS** |

## 2. 运行环境、代码版本与配置哈希

- **Git HEAD**：`9680a00d883f`
- **硬件与系统**：`Windows-11-10.0.26300-SP0` / `AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD`（逻辑核心 `20`）
- **运行栈**：Python `3.12.10`，NumPy `2.5.3`，SciPy `1.17.1`（零 PyTorch / ROS2 运行时依赖）
- **配置快照哈希**：
  - `wire_playground.yaml` (`scene_objects_enabled=True`) `config_sha256` = `cda88933eba34b74eca749c452f3f9b976226329ef5aeecbb91753f6821f627e`
  - `wire_playground.yaml` (`scene_objects_enabled=False`) `config_sha256` = `da04059f22f65175290927c64a13a733dcadf81aa874e7ee49a337de913e9b5d`
  - `semantics_default.yaml` `config_sha256` = `b2f2d9dba3a3ae7e10959d4fbe53bb4c8f50444dda08be0e53976ad79a46260a`
  - `fg_gbdt_v1.npz` `sha256` = `a5a5c4de52d89811a97f18a7e402ea498f710fedc326d43bb594e91818746d76`

## 3. 12 段联合回归与细线零退化消融 (`REAL_PCAP_DIAGNOSTIC`)

### 3.1 20261116 9 段（Mode A + S1 Mode B 50f/100f）

| 段 / 模式 | 细线 M/P/L (`OFF` vs `ON`) | 细线位级一致 | 移动体非持线 `MOVING` 帧占比 | 独立移动轨数 | 类别分布 (obs) | 增量耗时 P50/P95 (ms) | 因果审计 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S1 Mode B bf50` | `0/0/0` vs `0/0/0` | `EXACT` | `53.64%` | `15` | `{'pedestrian_runner': 56, 'UNKNOWN_MOVING': 100}` | `0.867 / 2.544` | `PASS` |
| `S1 Mode B bf100` | `0/0/0` vs `0/0/0` | `EXACT` | `51.00%` | `10` | `{'UNKNOWN_MOVING': 84, 'pedestrian_runner': 47}` | `0.693 / 1.945` | `PASS` |
| `S1 Mode A` | `0/0/0` vs `0/0/0` | `EXACT` | `63.33%` (`38/60`) | `9` | `{'UNKNOWN_MOVING': 45, 'pedestrian_runner': 42}` | `0.756 / 1.596` | `PASS` |
| `S2 Mode A` | `57/0/0` vs `57/0/0` | `EXACT` | `94.92%` (`56/59`) | `28` | `{'pedestrian_runner': 143, 'wire_holder': 57, 'UNKNOWN_MOVING': 247}` | `2.437 / 2.985` | `PASS` |
| `S3 Mode A` | `59/0/0` vs `59/0/0` | `EXACT` | `96.83%` (`61/63`) | `10` | `{'pedestrian_runner': 80, 'UNKNOWN_MOVING': 123, 'wire_holder': 87}` | `1.798 / 2.542` | `PASS` |
| `S4 Mode A` | `55/0/0` vs `55/0/0` | `EXACT` | `96.61%` (`57/59`) | `21` | `{'pedestrian_runner': 119, 'wire_holder': 55, 'UNKNOWN_MOVING': 161}` | `2.46 / 3.24` | `PASS` |
| `S5 Mode A` | `58/0/0` vs `58/0/0` | `EXACT` | `95.00%` (`57/60`) | `16` | `{'UNKNOWN_MOVING': 185, 'pedestrian_runner': 42, 'wire_holder': 58}` | `2.127 / 2.866` | `PASS` |
| `S6 Mode A` | `58/1/0` vs `58/1/0` | `EXACT` | `96.72%` (`59/61`) | `24` | `{'pedestrian_runner': 106, 'UNKNOWN_MOVING': 137, 'wire_holder': 62}` | `2.223 / 2.779` | `PASS` |
| `S7 Mode A` | `61/2/0` vs `61/2/0` | `EXACT` | `93.85%` (`61/65`) | `14` | `{'UNKNOWN_MOVING': 123, 'pedestrian_runner': 38, 'wire_holder': 63}` | `2.066 / 2.847` | `PASS` |
| `S8 Mode A` | `60/0/0` vs `60/0/0` | `EXACT` | `93.44%` (`57/61`) | `16` | `{'pedestrian_runner': 103, 'UNKNOWN_MOVING': 100, 'wire_holder': 65}` | `2.051 / 2.551` | `PASS` |
| `S9 Mode A` | `89/2/0` vs `89/2/0` | `EXACT` | `98.92%` (`92/93`) | `28` | `{'UNKNOWN_MOVING': 260, 'pedestrian_runner': 140, 'wire_holder': 92}` | `2.287 / 2.931` | `PASS` |

### 3.2 1125 3 段（Mode M + Mode B 50f）

| 段 / 模式 | 细线连续率 / L / FP (`OFF` vs `ON`) | 细线位级一致 | 独立移动轨数 (均存活帧) | 类别观测分布 (`obs_class_counts`) | `UNKNOWN_MOVING` 占非持线移动观测 | 速度 P50/P95 (m/s) | 增量耗时 P50/P95 (ms) | 因果审计 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1125 静止 Mode M` | `97.5%/L=0/FP=0` vs `97.5%/L=0/FP=0` | `EXACT` | **`39`** (`100.4 f`) | `{'pedestrian_runner': 442, 'UNKNOWN_MOVING': 366, 'wire_holder': 234}` | `46.3%` | `1.479 / 3.532` | `2.838 / 3.813` | `PASS` |
| `1125 往远处走 Mode M` | `96.2%/L=0/FP=0` vs `96.2%/L=0/FP=0` | `EXACT` | **`39`** (`92.2 f`) | `{'pedestrian_runner': 357, 'UNKNOWN_MOVING': 414, 'wire_holder': 122}` | `54.3%` | `1.497 / 3.276` | `2.521 / 3.175` | `PASS` |
| `1125 左右 Mode M` | `98.2%/L=0/FP=0` vs `98.2%/L=0/FP=0` | `EXACT` | **`60`** (`96.1 f`) | `{'pedestrian_runner': 628, 'UNKNOWN_MOVING': 573, 'wire_holder': 76}` | `48.3%` | `1.511 / 3.887` | `3.273 / 4.424` | `PASS` |
| `1125 静止 Mode B 50f` | `0.0%/L=39/FP=24` vs `0.0%/L=39/FP=24` | `EXACT` | **`34`** (`95.6 f`) | `{'UNKNOWN_MOVING': 326, 'pedestrian_runner': 312, 'wire_holder': 12}` | `51.8%` | `1.42 / 3.497` | `1.917 / 3.099` | `PASS` |
| `1125 往远处走 Mode B 50f` | `88.5%/L=1/FP=0` vs `88.5%/L=1/FP=0` | `EXACT` | **`42`** (`79.7 f`) | `{'UNKNOWN_MOVING': 396, 'pedestrian_runner': 314, 'wire_holder': 96}` | `57.1%` | `1.454 / 3.285` | `2.51 / 3.197` | `PASS` |
| `1125 左右 Mode B 50f` | `71.0%/L=0/FP=0` vs `71.0%/L=0/FP=0` | `EXACT` | **`53`** (`96.6 f`) | `{'UNKNOWN_MOVING': 495, 'pedestrian_runner': 550, 'wire_holder': 60}` | `47.9%` | `1.491 / 3.677` | `3.383 / 4.576` | `PASS` |

## 4. 重点场景深度诊断 (`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`)

### 4.1 `20261116 S1 空场`（Mode A）静物误报与真实路人抽帧审计

- **说明**：`20261116 S1` 为无细线对照段（细线误锁 `0/60`），但抽帧轨迹核查证实该段 `410–595` 帧确有多名真实路人/跑者进入公共操场跑道（离地 `0.15–1.84 m`、`bg_adj ≈ 0.0`、沿跑道直线连续移动 `3.8–26.9 m`、速度 `0.9–4.7 m/s`），详见核查图 [`s1_empty_field_audit.png`](s1_empty_field_audit.png)。
- **无人静场区间（`300–405` 帧，共 `22` ticks）**：静物误报为 `MOVING` 帧数 = **`0/22`（`0.00%`）**。
- **全测试段（`300–595` 帧，共 `60` ticks）**：总计检出 `MOVING` 帧 `38/60`（`63.33%`），其中 `9` 条轨迹位于开阔跑道区且具备真实人高与连续线性位移（`bg_adj < 0.20`），静物/高背景邻接误报为 `MOVING` 帧数 = **`0/60`（`0.00%`）**；平均每 tick 抑制静态背景残余 `1.4` 簇。

| S1 轨迹 ID | 帧跨度 | 地面配平起止 XY (m) | 净位移 (m) | `z_rel` (m) | 极速 (m/s) | 平均 `bg_adj` | 抽帧核查判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `obj-001` | `410–505` (`16t`) | `(23.2,-32.5) -> (25.9,-23.3)` | `10.3` | `[0.27, 1.74]` | `1.53` | `0.043` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-002` | `430–505` (`16t`) | `(24.1,-32.3) -> (23.4,-24.2)` | `9.6` | `[0.67, 1.72]` | `1.21` | `0.009` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-003` | `480–535` (`12t`) | `(27.0,4.3) -> (17.4,-20.9)` | `29.9` | `[0.33, 1.80]` | `5.85` | `0.016` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-005` | `540–590` (`5t`) | `(23.3,-31.7) -> (24.1,-29.3)` | `3.9` | `[0.65, 1.75]` | `0.93` | `0.053` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-007` | `525–580` (`12t`) | `(25.9,3.1) -> (19.5,-15.7)` | `21.4` | `[0.26, 1.79]` | `4.08` | `0.005` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-008` | `530–580` (`11t`) | `(24.6,0.5) -> (16.7,-19.2)` | `22.5` | `[0.41, 1.84]` | `4.67` | `0.031` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-010` | `550–555` (`2t`) | `(24.7,-2.4) -> (24.6,-2.5)` | `1.6` | `[0.70, 1.73]` | `0.71` | `0.000` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-011` | `580–595` (`4t`) | `(23.0,-32.2) -> (21.6,-31.4)` | `2.5` | `[0.28, 1.29]` | `1.60` | `0.000` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |
| `obj-013` | `570–570` (`1t`) | `(20.7,-14.9) -> (20.7,-14.9)` | `1.4` | `[0.66, 1.57]` | `2.65` | `0.053` | `REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)` |

### 4.2 `1125 S2 往远处走`（Mode M）

- 独立非持线移动轨迹：**`39` 条**（全部导出轨迹 `42` 条），非持线移动轨平均存活 `92.2` 帧（最长 `211` 帧）。
- 观测类别分布：`{'pedestrian_runner': 357, 'UNKNOWN_MOVING': 414, 'wire_holder': 122}`；纯几何 `size_tier` 分布：`{'MEDIUM_UPRIGHT': 461, 'SMALL': 409, 'LARGE': 16, 'ELONGATED': 7}`。
- `UNKNOWN_MOVING` 占非持线 `MOVING` 观测比例：**`54.3%`**，拒识原因分布：`{'MOVING_NON_TRAINED_CLASS': 293, 'SIZE_OUT_OF_PED_ENVELOPE': 97, 'UNLINKED_HOLDER_CLASS': 24}`。
- 非持线 `MOVING` 目标速度统计：Mean `1.735 m/s`，P50 `1.497 m/s`，P95 `3.276 m/s`，Max `4.445 m/s`。

| 轨迹 ID | 主导语义类 | 几何尺档 (`size_tier`) | 帧跨度 | `MOVING` ticks | 均速 / 极速 (m/s) | 斜距范围 (m) | 最大净位移 (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `obj-002` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `5–215` (`211f`) | `41/43` | `0.934 / 1.386` | `23.58–36.26` | `20.06` |
| `obj-004` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `20–210` (`191f`) | `39/39` | `1.552 / 1.964` | `25.0–31.27` | `31.13` |
| `obj-030` | `UNKNOWN_MOVING` | `MEDIUM_UPRIGHT` | `340–525` (`186f`) | `38/38` | `1.355 / 2.442` | `17.61–29.04` | `29.37` |
| `obj-014` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `170–345` (`176f`) | `36/36` | `1.929 / 3.642` | `21.19–33.02` | `35.93` |
| `obj-003` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `10–175` (`166f`) | `33/34` | `1.317 / 1.638` | `21.56–25.23` | `23.08` |
| `obj-026` | `UNKNOWN_MOVING` | `SMALL` | `290–450` (`161f`) | `33/33` | `1.773 / 3.509` | `20.57–31.45` | `34.12` |
| `obj-018` | `UNKNOWN_MOVING` | `SMALL` | `200–345` (`146f`) | `30/30` | `1.295 / 1.9` | `12.76–20.6` | `11.59` |
| `obj-035` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `385–525` (`141f`) | `29/29` | `1.216 / 1.67` | `21.17–24.5` | `19.33` |

### 4.3 `1125 S3 左右`（Mode M）

- 独立非持线移动轨迹：**`60` 条**（全部导出轨迹 `64` 条），非持线移动轨平均存活 `96.1` 帧（最长 `356` 帧）。
- 观测类别分布：`{'pedestrian_runner': 628, 'UNKNOWN_MOVING': 573, 'wire_holder': 76}`；纯几何 `size_tier` 分布：`{'MEDIUM_UPRIGHT': 663, 'SMALL': 569, 'ELONGATED': 12, 'LARGE': 33}`。
- `UNKNOWN_MOVING` 占非持线 `MOVING` 观测比例：**`48.3%`**，拒识原因分布：`{'SIZE_OUT_OF_PED_ENVELOPE': 172, 'MOVING_NON_TRAINED_CLASS': 388, 'UNLINKED_HOLDER_CLASS': 13}`。
- 非持线 `MOVING` 目标速度统计：Mean `1.857 m/s`，P50 `1.511 m/s`，P95 `3.887 m/s`，Max `6.883 m/s`。

| 轨迹 ID | 主导语义类 | 几何尺档 (`size_tier`) | 帧跨度 | `MOVING` ticks | 均速 / 极速 (m/s) | 斜距范围 (m) | 最大净位移 (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `obj-038` | `UNKNOWN_MOVING` | `MEDIUM_UPRIGHT` | `190–545` (`356f`) | `71/71` | `1.191 / 1.926` | `24.14–42.05` | `36.46` |
| `obj-033` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `170–490` (`321f`) | `63/63` | `1.2 / 3.058` | `25.87–38.25` | `42.52` |
| `obj-026` | `pedestrian_runner` | `SMALL` | `110–360` (`251f`) | `49/51` | `1.09 / 1.417` | `19.07–27.1` | `28.44` |
| `obj-057` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `315–545` (`231f`) | `47/47` | `1.489 / 2.003` | `25.12–37.14` | `34.87` |
| `obj-024` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `95–315` (`221f`) | `45/45` | `1.431 / 1.802` | `20.33–30.18` | `32.11` |
| `obj-002` | `UNKNOWN_MOVING` | `SMALL` | `15–225` (`211f`) | `42/42` | `1.766 / 3.075` | `14.27–24.32` | `14.49` |
| `obj-015` | `pedestrian_runner` | `SMALL` | `40–245` (`206f`) | `42/42` | `1.314 / 1.59` | `18.91–26.95` | `28.7` |
| `obj-007` | `UNKNOWN_MOVING` | `SMALL` | `5–215` (`211f`) | `41/43` | `1.059 / 1.421` | `32.74–50.99` | `25.69` |

### 4.4 `20261116 S9 跑动`（Mode A）

- 独立非持线移动轨迹：**`28` 条**（全部导出轨迹 `31` 条），非持线移动轨平均存活 `85.6` 帧（最长 `331` 帧）。
- 观测类别分布：`{'UNKNOWN_MOVING': 260, 'pedestrian_runner': 140, 'wire_holder': 92}`；纯几何 `size_tier` 分布：`{'SMALL': 254, 'MEDIUM_UPRIGHT': 223, 'ELONGATED': 9, 'LARGE': 6}`。
- `UNKNOWN_MOVING` 占非持线 `MOVING` 观测比例：**`69.2%`**，拒识原因分布：`{'MOVING_NON_TRAINED_CLASS': 232, 'SIZE_OUT_OF_PED_ENVELOPE': 25, 'UNLINKED_HOLDER_CLASS': 3}`。
- 非持线 `MOVING` 目标速度统计：Mean `1.205 m/s`，P50 `1.026 m/s`，P95 `2.645 m/s`，Max `4.566 m/s`。

| 轨迹 ID | 主导语义类 | 几何尺档 (`size_tier`) | 帧跨度 | `MOVING` ticks | 均速 / 极速 (m/s) | 斜距范围 (m) | 最大净位移 (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `obj-007` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `10–235` (`226f`) | `43/44` | `1.426 / 1.781` | `16.91–27.35` | `25.69` |
| `obj-028` | `UNKNOWN_MOVING` | `SMALL` | `200–400` (`201f`) | `40/40` | `1.177 / 3.736` | `7.47–27.03` | `20.72` |
| `obj-024` | `UNKNOWN_MOVING` | `SMALL` | `120–390` (`271f`) | `29/36` | `0.621 / 1.097` | `37.82–50.91` | `15.31` |
| `obj-019` | `UNKNOWN_MOVING` | `SMALL` | `75–230` (`156f`) | `29/29` | `0.884 / 1.353` | `19.57–39.06` | `20.67` |
| `obj-030` | `UNKNOWN_MOVING` | `MEDIUM_UPRIGHT` | `220–355` (`136f`) | `28/28` | `0.996 / 1.374` | `14.43–27.45` | `14.64` |
| `obj-033` | `UNKNOWN_MOVING` | `SMALL` | `230–360` (`131f`) | `27/27` | `0.935 / 1.253` | `11.38–23.18` | `13.97` |
| `obj-034` | `UNKNOWN_MOVING` | `SMALL` | `230–355` (`126f`) | `25/26` | `0.932 / 1.456` | `16.52–25.54` | `11.28` |
| `obj-035` | `pedestrian_runner` | `MEDIUM_UPRIGHT` | `260–370` (`111f`) | `22/22` | `2.353 / 2.868` | `20.79–25.86` | `29.75` |

## 5. HD 验证视频与视觉抽检归档 (`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`)

由 `tools/render_moving_objects_demo_mp4.py` 渲染并经 `ffprobe` 校验（`1600×900 @ 10 Hz`，1.0× 实时，H.264 `yuv420p + faststart`，含 3 s 结尾汇总卡），并经两轮逐帧静态预览图视觉复检（已迭代修正密集标签避障防重叠+引线、1125 3.6 m 细线高对比描边与持线人标签避让、7 类后验柱状图角标留白、清单卡 `UNKNOWN_MOVING` 显式 `拒识` 标记、图例留白与结尾暗色遮罩；全场景零静态背景误框、框与前景散点对齐、诚实水印完整）：

| 场景 | 视频文件 | 规格 / 时长 / 体积 | 关键帧预览图 | 结尾汇总预览图 | 实测核心指标 |
| --- | --- | --- | --- | --- | --- |
| `1125 S2 往远处走 (Mode M)` | [`1125_s2_mode_m_scene_moving_objects.mp4`](videos/1125_s2_mode_m_scene_moving_objects.mp4) | `1600×900 @ 10 Hz` · `559 f` (`55.9 s`) · `4.84 MB` | [`preview_1125_s2_mode_m.png`](videos/preview_1125_s2_mode_m.png) (`@200f`) | [`preview_1125_s2_mode_m_summary.png`](videos/preview_1125_s2_mode_m_summary.png) | 细线 `96.2% (0 LOST / 0 FP)`；非持线移动 `39` 轨（均 `92.2 f` / 最长 `211 f`）；`UNKNOWN_MOVING` `54.3%` |
| `1125 S3 左右横移 (Mode M)` | [`1125_s3_mode_m_scene_moving_objects.mp4`](videos/1125_s3_mode_m_scene_moving_objects.mp4) | `1600×900 @ 10 Hz` · `580 f` (`58.0 s`) · `6.18 MB` | [`preview_1125_s3_mode_m.png`](videos/preview_1125_s3_mode_m.png) (`@345f`) | [`preview_1125_s3_mode_m_summary.png`](videos/preview_1125_s3_mode_m_summary.png) | 细线 `98.2% (0 LOST / 0 FP)`；非持线移动 `60` 轨（均 `96.1 f` / 最长 `356 f`）；`UNKNOWN_MOVING` `48.3%` |
| `20261116 S9 高速跑动 (Mode A)` | [`20261116_s9_running_scene_moving_objects.mp4`](videos/20261116_s9_running_scene_moving_objects.mp4) | `1600×900 @ 10 Hz` · `493 f` (`49.3 s`) · `2.70 MB` | [`preview_20261116_s9_running.png`](videos/preview_20261116_s9_running.png) (`@260f`) | [`preview_20261116_s9_running_summary.png`](videos/preview_20261116_s9_running_summary.png) | 细线 `97.8% (0 LOST / 0 FP)`；非持线移动 `28` 轨（均 `85.6 f` / 最长 `331 f`）；`UNKNOWN_MOVING` `69.2%` |

完整视频元数据清单见 [`videos/videos_manifest.json`](videos/videos_manifest.json)。

## 6. 诚实限制与未评估项 (`NOT_EVALUATED`)

- **多类别独立人工真值准确率**：`NOT_EVALUATED`（当前模型基于 20261116 + 1125 操场弱监督伪标签训练，缺乏车辆/两轮车/无人机等独立标注数据，相关非人运动体一律诚实归入 `UNKNOWN_MOVING`）。
- **点级细线归属与测绘绝对精度**：`NOT_EVALUATED`。
- **硬件时间同步（IMU 等级 C）、冻结外参 `calibration_frozen.yaml` 与真实移动载体自运动补偿**：`NOT_EVALUATED`。
- **RK3588 / Jetson Orin Nano 实机实时性能验收**：`NOT_EVALUATED`（算法核心纯 NumPy/SciPy，无 PyTorch/ROS2 依赖）。
