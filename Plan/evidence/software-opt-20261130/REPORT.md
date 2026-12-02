# NA70 软件全栈深度优化总验收报告（Stage S0 → S5）

- **执行计划**：[Plan/NA70_软件全栈深度优化计划_20261130.md](../../NA70_软件全栈深度优化计划_20261130.md)
- **分阶段细项证据**：
  - Stage S0 + S1：[s0-s1/REPORT.md](s0-s1/REPORT.md) | [s0-s1/metrics.json](s0-s1/metrics.json) | [s0-s1/s1_metrics.json](s0-s1/s1_metrics.json) | [s0-s1/airborne_200m_sil_summary.png](s0-s1/airborne_200m_sil_summary.png)
  - Stage S2 + S3 + S4 + S5：[s2-s3-s5/REPORT.md](s2-s3-s5/REPORT.md) | [s2-s3-s5/s2_benchmark.json](s2-s3-s5/s2_benchmark.json) | [s2-s3-s5/s3_zero_drift.json](s2-s3-s5/s3_zero_drift.json)
  - 全栈一键守门结构化指标：[metrics.json](metrics.json)

> **诚实证据与安全边界声明**：
> - 所有仿真压测标 **`SYNTHETIC`**；避障遥测强制带 **`PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`**；
> - IMU 软件时间凸包去抖强制带 **`SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC`**，且绝不绕过 `EgoPoseBuffer` P6 Grade-A 门禁；
> - ROS2 构建与单测显式标 **`WSL2_HUMBLE_X86_64`**；
> - M4 球面角图语义底座显式标 **`RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED`**；
> - 以下边界继续严格保持 **`NOT_EVALUATED`**：真实 200 m+ 机载/高压线回波（W1/W2）、W1 真实点级细线归属、硬件 PTP/PPS 时间同步 Grade A、B1–B5 冻结外参 `calibration_frozen.yaml`、独立测绘与人工逐帧真值、避障飞控安全认证，以及 Jetson Orin Nano 4GB / RK3588 嵌入式真机实时性能。

---

## 1. S0 → S5 全阶段核心量化验收总表

| 阶段 | 核心交付 | 关键实测指标 | 硬门禁结论 |
|---|---|---|---|
| **Stage S0（机载 200 m+ 算法深水区）** | `ground.py` 矢量化 RANSAC + INS 重力对齐 CZM 地形；`fitting.py` 两步宽竖向走廊悬链线拟合；`avoidance.py` 3D 航迹 CPA/TCPA + 转弯圆弧 + 飞越净距；WebUI `/wire/` & ROS2 联动；`airborne_sim.py` S9–S12 极限 SIL 矩阵 | S1–S12 **19/19 门禁全过**；S5（4.5 m 真值垂度）拟合垂度 `2.904 m` → **`4.209 m`**（`∈ [3.80, 4.80] m`），3D 最近点误差 **`0.0763 m`**（`< 0.12 m`）vs 直线弦 `1.4832 m`；S4 杂波悬链线触发率 **`100%`（19/19 ≥ 50%）**；S2 3.5 m 三相线 **3 轨零串扰**；S9 极稀疏花瓣盲区持续跟踪；S10 35 m 安全飞越 **0 次 `WARNING` 误报**（`25` 次 `SAFE_PASS_BY`）；S11 `12°/s` 转弯切入及时识别 `TURN_CUT_IN_CONFLICT` 并升级告警；S12 双层交叉线并发 **2 轨零串扰**；前缀因果审计 **`0/282` 违例**；Windows CPU 单线程 P95 总体 **`18.532 ms`** / 最慢场景 **`21.541 ms < 25 ms`** | **PASS (19/19)** |
| **Stage S1（M3 建图 / 网格 / IMU 收尾）** | `station_multiview.py` GICP 局部球度树冠降权 + 云台偏心杆臂约束；`playground_mesh.py` `_voxel_skin_mesh` O(N) 位栅格 + `np.searchsorted` 全矢量化与护栏薄板细化；`calibration/imu.py` & `lio_scans.py` 严格因果 53.5 Hz 二阶陷波 + 主机时间单调凸包去抖 | 树冠干扰合成旋转误差 `0.0193°` → **`0.0059°`**，偏心杆臂 XY 恢复 `< 2 mm`；50,882 体素 `_voxel_skin_mesh` **`49.5 ms → 5.49 ms`（`9.02×` 提速）** 且拓扑 **100% 比特等价**；53.5 Hz 陷波衰减 **`201.11 dB`**、2 Hz 失真 **`0.004%`**、因果 **`0` 违例**；USB 时间抖动 `14.955 ms` → **`0.290 ms`（下降 `98.06%`）**、因果 **`0` 违例** 且严格被 P6 Grade-A 门禁拒收 | **PASS** |
| **Stage S2（ROS2 零拷贝通道 + C++17 `ctypes` 加速）** | `double_wedge_driver` 可选紧致 `PointCloud2` 发布；`na70_wire_tracker` `scan_bundle` 矢量化解包；`packages/na70_core/native/` 零依赖 C++17 `ctypes` 3 热算子与 `tools/build_na70_native.py` | `WSL2_HUMBLE_X86_64` `colcon build` + **8/8** 单测通过；20k 点解包 `CustomMsg` `15.35 ms` → `PointCloud2` **`1.65 ms`（`9.32×`）** / `LidarScanBundle` **`6.37 ms`（`2.41×`）**；C++17 vs NumPy：`undistort_se3` **`9.90×`**（误差 `0.0 m`）、`voxel_bg_filter` **`1.78×`**（比特等价）、`line_ransac` **`3.72×`**（误差 `0.0`）；缺失动态库自动静默回退纯 NumPy | **PASS** |
| **Stage S3（`pipeline.py` & `tracking.py` 零漂移模块化拆解）** | `pipeline.py`（4,152 行 → 5 模块）与 `tracking.py`（2,671 行 → 5 模块）拆解，100% 公开/内部符号向后兼容 | 全部 10 个拆解模块严格 **`< 1,200` 行**（204–1,167 行）；12 场景机载 SIL 与本地 1125 真实操场 PCAP（60 帧）拆解前后 **100% 比特等价（0 漂移）** | **PASS** |
| **Stage S4（M4 面向 RK3588 的球面角图语义底座）** | 纯 NumPy `na70_core/semantics/range_view.py`（`128×256×8` 因果滑窗投影/无损反投影、30–280 m Copy-Paste 细线增强、`RangeViewSegmenter`）+ 离线 `tools/train_range_view_seg.py` & `tools/export_semantics_rknn.py` | 投影/反投影无损单测、前缀截断因果单测、Copy-Paste 几何与遮挡单测、零 PyTorch 环境离线 CLI 契约检查 **4/4 PASS**（`RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED`） | **PASS** |
| **Stage S5（一键守门与工作区治理）** | `.gitignore` 阻止大视频与原生库误提交；`tools/run_full_software_gate.py` 一键串联全栈 7 门禁 | **7/7 ALL PASS**（`391.46 s`）：全量 `web/tests` **810 passed, 3 skipped, 2 deselected**（`1.pcap/2.pcap` 缺失诚实标 `SKIPPED_NO_LOCAL_PCAP`）、ROS2 Windows+WSL2 **8/8**、机载 SIL **19/19**、C++17 vs NumPy、地面 `wire_playground.yaml` SHA-256 exact (`8e6e246b121d...`) + 3 段真实 PCAP、前端 `npm run build` 零错 | **PASS (7/7)** |

---

## 2. 一键全栈复现命令

```powershell
# 1. 编译可选 C++17 ctypes 热路径库（缺失时自动静默回退纯 NumPy）
.\web\.venv\Scripts\python.exe tools\build_na70_native.py --verbose

# 2. 运行统一全栈 7 门禁守门脚本（含 WSL2 Humble 单测）
.\web\.venv\Scripts\python.exe tools\run_full_software_gate.py --with-wsl2 --output-dir Plan\evidence\software-opt-20261130

# 3. 单独复现机载 12 场景 SIL 并渲染总结图
.\web\.venv\Scripts\python.exe tools\eval_airborne_200m_sim.py --output-dir Plan\evidence\software-opt-20261130\s0-s1 --render-summary-png
```
