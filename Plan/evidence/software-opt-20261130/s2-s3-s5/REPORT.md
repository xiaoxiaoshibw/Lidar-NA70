# NA70 Stage S2 + S3 + S4 + S5 验收报告（嵌入式加速 / 零漂移重构 / M4 球面角图底座 / 全栈守门）

> **诚实证据边界声明**：
> - 合成压测与同机微基准均标 `SYNTHETIC`；
> - ROS2 构建与单测环境显式标 `WSL2_HUMBLE_X86_64`；
> - M4 球面角图语义底座显式标 `RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED`；
> - 真实 200 m+ 机载回波、硬件 PTP/PPS Grade-A 同步、B1–B5 冻结外参、独立测绘/人工真值、避障飞控安全认证，以及 Jetson Orin Nano / RK3588 板端实机实时性能均严格保持 **`NOT_EVALUATED`**。

---

## 1. Stage S2.1：ROS2 零逐点循环通道（`WSL2_HUMBLE_X86_64`）

- **驱动层**（`ROS2/src/double_wedge_driver/src/inno_device_lidar_node.cpp`）：100% 保留原有 `/lidar_data`（`LidarScanBundle`）与 `/livox_data`（`CustomMsg`），新增可选参数 `publish_pointcloud2`（默认 `false`）与 `pointcloud2_topic`（默认 `"/na70_lidar/points"`），按 20 字节紧致结构体 `PackedNA70Point{x, y, z, intensity, offset_time}` 发布 `sensor_msgs/PointCloud2`。
- **跟踪节点**（`ROS2/src/na70_wire_tracker/`）：新增 `input_mode="scan_bundle"` 与矢量化解包 `extract_points_from_scan_bundle()`，完整保留 `custom_msg` 与 `pointcloud2` 兼容；新增 CPA/TCPA/`conflict_geometry` 避障遥测与 RViz2 Marker 展示。
- **WSL2 Ubuntu 22.04 Humble 实测（`WSL2_HUMBLE_X86_64`）**：
  - `colcon --log-base /tmp/na70_ros2_ws/log build --base-paths src --packages-select double_wedge_driver na70_wire_tracker --build-base /tmp/na70_ros2_ws/build --install-base /tmp/na70_ros2_ws/install --symlink-install`：**0 错误通过**（产物在 WSL ext4 `/tmp/na70_ros2_ws`，零污染挂载盘）。
  - `python3 -m unittest discover -s src/na70_wire_tracker/test -v`：**8/8 PASS**（Windows 本机 8/8 + WSL2 Humble 8/8）。

### 20,000 点 ROS2 解包同机单线程延迟对比（`SYNTHETIC`，点数校验 `20,000`）

| 通道模式 | 中位耗时 (ms) | P95 耗时 (ms) | 相对 `CustomMsg` 加速比 |
|---|---:|---:|---:|
| `CustomMsg`（历史逐点解包） | 15.3455 | 17.3569 | 1.00× |
| `LidarScanBundle`（100 包 × 200 点矢量化） | **6.3735** | **8.8059** | **2.41×** |
| `PointCloud2`（紧致 20 B/点矢量化） | **1.6467** | **1.7948** | **9.32×** |

---

## 2. Stage S2.2：可选 C++17 `ctypes` 原生热路径加速（零 `pybind11`/`cython`）

- 新增 `packages/na70_core/native/na70_kernels.cpp`、`packages/na70_core/na70_core/native_accel.py` 与一键构建脚本 `tools/build_na70_native.py`，通过 `NA70_NATIVE_BACKEND=auto|cpp|numpy` 切换；缺失 `.dll/.so` 时 `auto` 模式 100% 静默回退纯 NumPy（零报错、零退化，单测已验证）。
- Windows MinGW64 `g++ -O3 -std=c++17 -Wall -Wextra -shared` 与 WSL2 Linux `g++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared` 均 **0 警告**编译通过。

### C++17 vs 纯 NumPy 同机单线程对比（`SYNTHETIC`，来自统一守门 `metrics.json`）

| 热算子 | 纯 NumPy 中位 (ms) | C++17 中位 (ms) | 加速比 | 数值误差 vs NumPy | 门禁 (`< 1e-6`) |
|---|---:|---:|---:|---|---|
| `na70_undistort_se3_f64` (20k 点, 100 包) | 2.9586 | **0.2987** | **9.90×** | `0.0 m` | **PASS** |
| `na70_voxel_bg_filter_f64` (20k 点) | 2.0385 | **1.1454** | **1.78×** | **100% 比特等价** | **PASS** |
| `na70_line_ransac_f64` (36 桶 × 300 迭代) | 0.2993 | **0.0805** | **3.72×** | 方向 `0.0` / 点 `0.0 m` | **PASS** |

- 端到端机载 SIL S5 校验：`cpp` 与 `numpy` 检出帧数、悬链线触发帧数、平均垂度与 3D 最近点误差完全一致（`tests/test_na70_s2_native_accel.py` **3/3 PASS**）。

---

## 3. Stage S3：`pipeline.py` & `tracking.py` 零漂移模块化拆解

| 拆解模块 | 行数 | 门禁 (`< 1,200` 行) | 职责 |
|---|---:|:---:|---|
| `wire/pipeline.py`（原 4,152 行） | **1,107** | PASS | `PlaygroundWireEngine` 编排骨架 + 100% 向后兼容再导出 |
| `wire/pipeline_window.py` | **309** | PASS | 经典 RayBatch 单/多线检测窗入口 |
| `wire/candidate_refinement.py` | **1,167** | PASS | 前景 PCA / 走廊 / 两步悬链线精修与多提议评估 |
| `wire/pipeline_discovery.py` | **1,153** | PASS | 窗口拼接、CZM 地形过滤、活动/次级/全视场多线发现 |
| `wire/pipeline_semantics.py` | **732** | PASS | M2 强语义评分、跑者防抢轨、3D 移动物体与避障汇总组装 |
| `wire/tracking.py`（原 2,671 行） | **1,088** | PASS | `PlaygroundTrackState` + `CausalVelocityWireTracker` 核心 + 100% 再导出 |
| `wire/multi_target.py` | **530** | PASS | 匈牙利 `MultiTargetTracker` 与动态滑窗选择 |
| `wire/length_lock.py` | **459** | PASS | 不可伸长物理绳长锁定、诊断与线段几何辅助 |
| `wire/track_measurement.py` | **600** | PASS | 直接量测融合、IMM 更新与持线人轴向速度估计 |
| `wire/track_serialization.py` | **204** | PASS | 轨迹记录序列化与 IMM 多步预测打包 |

- **拆解前后零漂移实证**（见 `s3_zero_drift.json`）：
  - 12 场景机载 SIL（S1–S12）：全部检出率、RMS、悬链线垂度、最近点误差、轨迹数与告警指标 **12/12 100% 比特等价（0 漂移）**；
  - 本地真实操场 PCAP（`radar_capture_data/1125/20261125-165238-426300往远处走/raw/lidar.pcap`，60 帧 / 12 次更新，`wire_playground.yaml`）：全部状态、中心、方向、长度、RMS 与移动物体计数 **12/12 100% 比特等价（0 漂移）**。

---

## 4. Stage S4：面向 RK3588 NPU（M4）的纯 NumPy 球面角图语义底座

- **纯 NumPy 运行时**（`packages/na70_core/na70_core/semantics/range_view.py`，零 PyTorch / 零 ROS2 依赖）：
  - `RangeViewConfig`（`128×256×8`，覆盖 `35°×70°` FOV，8 通道：`[range_norm, x_norm, y_norm, z_rel, intensity_norm, log1p_hit_count, mean_dt, local_z_diff]`）；
  - `CausalRangeViewProjector`（严格因果 5–10 帧滑窗、最近距离 Z-buffer 保护悬空细线、无损反向点索引 `(px_v, px_u)`、`unproject_labels` / `unproject_probs`）；
  - `augment_copy_paste_thin_wire`（`30–280 m` 距离密度抽稀、悬链线垂度、距离/角度噪声、辐射衰减与 Z-buffer 遮挡一致）；
  - `RangeViewSegmenter`（确定性纯 NumPy 基准后端 + 可选 `onnxruntime` 后端，无 `onnxruntime` 清晰报错/降级）。
- **离线脚手架**（严格隔离在 `tools/`）：`tools/train_range_view_seg.py`（纯 RKNN 友好 2D 算子 + Focal/Lovász-Softmax + 静态 `(1, 8, 128, 256)` ONNX 导出）与 `tools/export_semantics_rknn.py`（RK3588 INT8 `rknn-toolkit2` 校准与配置生成）。
- **验收状态**：`tests/test_na70_s4_range_view.py` **4/4 PASS**，状态诚实标注 **`RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED`**。

---

## 5. Stage S5：工作区忽略治理与统一全栈守门（`7/7 ALL PASS`）

- `.gitignore` 已增补阻止 `Plan/evidence/**/*.mp4`、`*.avi` 与 `packages/na70_core/native/*.dll|*.so|*.dylib|*.o|*.lib|*.exp` 误提交。
- `tools/run_full_software_gate.py --with-wsl2` 一次性串联全栈 7 大门禁全部通过（总耗时 `391.46 s`）：
  1. `airborne_200m_sil_19_gates`：**19/19 PASS**（总体 P95 **`18.532 ms`**，最慢场景 **`21.541 ms < 25 ms`**，因果违例 **`0/282`**）；
  2. `cpp17_vs_numpy_native_bench`：**PASS**（3 算子误差 `0.0` / 比特等价）；
  3. `s3_modules_and_s4_contract`：**PASS**（10 模块均 `< 1,200` 行，S4 契约通过）；
  4. `ground_config_and_local_pcaps`：**PASS**（`wire_playground.yaml` SHA-256 位级一致 `8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed`，3 段本地实采 PCAP 回放通过）；
  5. `frontend_npm_build`：**PASS**（`vite build` 4.44 s，0 报错）；
  6. `ros2_wire_tracker_tests`：**PASS**（Windows 8/8 + `WSL2_HUMBLE_X86_64` 8/8）；
  7. `pytest_web_tests`：**PASS**（**810 passed, 3 skipped, 2 deselected**；缺失的 `1.pcap/2.pcap` 诚实标 `SKIPPED_NO_LOCAL_PCAP`）。

## 6. 复现命令

```powershell
# 1. 编译可选 C++17 原生热路径加速库
.\web\.venv\Scripts\python.exe tools\build_na70_native.py --verbose

# 2. 一键执行全栈 7 门禁回归（含 WSL2 Humble）
.\web\.venv\Scripts\python.exe tools\run_full_software_gate.py --with-wsl2 --output-dir Plan\evidence\software-opt-20261130
```
