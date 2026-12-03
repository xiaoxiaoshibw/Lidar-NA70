# NA70 P0/P1 定向安全与实采收口优化报告（2026-12-02）

- **归类标签**：
  - 机载 200 m+ SIL 评测：`SYNTHETIC`
  - 避障净距与 CPA/TCPA 告警：`PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`
  - IMU 软件去抖：`SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC`
  - ROS2 联调环境：`WSL2_HUMBLE_X86_64`
  - 1125 / 20261116 实采验证：`REAL_PCAP_DIAGNOSTIC / RELATIVE_CONSISTENCY_ONLY_NO_SURVEYED_GT`
- **受保护配置哈希（位级 100% 不变）**：
  - `wire_playground.yaml`：`8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed`
  - `wire_airborne_200m.yaml`：`720e97d6754f48d8fea0fa635e1b82f86bccde5a510deb9f0c6bbbf78f52ce8f`
- **结论摘要**：根据 `codex cli` 独立审计决策，已完成有界、强门禁的 **P0 + P1 纯软件收口优化**。发布级全量软件门禁 **`PASS=7 / FAIL=0 / SKIP=0`**（`256.386 s`），三段锁定实采 PCAP 220 帧稳态逐帧黄金指纹 **3/3 比特一致**。**纯软件优化止损条件已达成，下一阶段应转向真实 200 m+ W1/W2 外场采集与 RK3588 / Jetson Orin Nano 真机部署验收。**

---

## 1. 提交链（Git 原子可追溯）

| Commit | 项 | 摘要 |
|---|---|---|
| `5271ca2` | P0.1 | 冻结机载 200 m SIL、2.5D 交互展示与 S0–S5 基线，并完成独立干净 worktree 验证 |
| `e5faf06` | P0.2/P0.3/P0.4/P1.3 | 修复 CPA 告警降级几何与运动假设边界、CZM 旋平前早退、IMM `id(cfg)` 全局缓存键 |
| `9668348` | P0.5 | 拆分发布级 220 帧实采稳态门禁与 35 帧烟测，冻结 3 段实采黄金基线，修正 `SKIPPED` 诚实计数 |
| `454f39c` | P1.1 | 消除第 50 帧 `f49_finalize` 启动尖峰（预热摊平膨胀 + C++17 线性排序膨胀/归并核） |
| `4c6f4ff` | P1.2 | 消除原生体素背景过滤每帧 50.3 MB/170f 布尔拷贝，小批次（`< 4096` 点）自动回退 NumPy |
| `924450a` | P1.3 #1 | IMM 只读预测标量闭式计算与零临时分配 3×3 协方差混合（`s2+s4+s12` 累计耗时 `-62.7%`） |
| `d77db27` | P1.3 #2 | CZM 地形分区优化：旋平后严格径向早退与 `bincount`/`np.partition` 替代全局排序 |
| `1aae51d` | P1.5 | 补齐 ROS2 `PointCloud2` 布局契约（`FLOAT32`/`FLOAT64`、行步长填充、非法布局拒收）、launch 参数暴露与三通道 SE(3) 去畸变等价验证 |
| `cc6ceed` | P1.4 | 补齐实采 1125 七方向固定站 S1.1 与 4.84M 操场点云 S1.2 真实 A/B 证据 |

---

## 2. P0 安全与门禁整改结果

1. **CPA 告警降级几何与运动假设边界（`wire/avoidance.py`）**：
   - 新增明确通过几何分类（`LATERAL_BYPASS`、`OVERHEAD_FLYOVER`、`UNDERPASS` 等）与运动假设状态（`VALID`、`UNTRUSTED_OR_MISSING_MOTION`、`UNMODELED_NON_YAW_ROTATION`、`TURN_ARC_HORIZON_TRUNCATED`、`LONG_HORIZON_EXCEEDED`）。
   - `OVERHEAD_FLYOVER` 严格要求 `flyover_vertical_clearance_m >= flyover_min_vertical_clearance_m`；**禁止**对下穿（`UNDERPASS`）、未建模俯仰/滚转角速率（不将机体俯仰角速率伪装为航迹倾角变化率）、转弯圆弧地平线截断、超过可信前瞻时域（`tcpa_s > 8.0 s`）或缺失/不可信速度信息的目标执行安全降级。
   - 新增随时间增长的 IMM 置信包络 $R_{\text{eff}}(\tau)$ 评估，并使单线 `summarize_wire_avoidance` 与多线 `summarize_multi_wire_avoidance` 口径完全一致。
2. **CZM 旋平前稀疏早退修复（`wire/ground.py`）**：
   - 移除 `< 250` 点时在 `R_lvl` 旋平前误用未旋平 `xyz_f[:, 0]` 跨度提前退出的逻辑，并在旋平后保持大俯仰/滚转姿态下的地形过滤不变性。
3. **发布级 220 帧实采门禁与诚实 `SKIPPED` 计数（`tools/run_full_software_gate.py`）**：
   - `--profile release`（默认）对 3 段锁定实采 PCAP 跑满 **220 帧**（50 帧预热 + 170 帧稳态），逐帧校验细线状态/支撑点/线段/框/拒因与 3D 移动目标框/类别/运动状态的 SHA-256 指纹（基线文件 [real_pcap_220f_baseline.json](real_pcap_220f_baseline.json)），并分桶记录 `warmup_f0_f48`、`finalize_f49`、`steady_non_update`、`steady_update` 耗时。
   - 缺失实采 PCAP 或原生 DLL 时返回 `status="SKIPPED", passed=False`，在 `release` 模式下严格阻止 `all_passed=true`（契约单测 `web/tests/test_software_gate_contract.py` 2/2 通过）。

---

## 3. P1 性能、实采 A/B 与 ROS2 契约结果

### 3.1 第 50 帧启动尖峰消除（P1.1，实采 1125 S2 连续 5 次实测）

详见 [startup_f49_5runs.json](startup_f49_5runs.json)：

| 后端 | 优化前 `f49_finalize` | 优化后 5 次运行（ms） | 中位数 | 最大值 | `warmup f0–f48` P95 | `< 100 ms` 门禁 | 220 帧实采黄金指纹 |
|---|---:|---|---:|---:|---:|---|---|
| C++17 (`cpp`) | `172–211 ms` | `61.90 / 63.59 / 65.48 / 62.18 / 64.66` | **63.59 ms** | **65.48 ms** | `3.41–3.65 ms` | **5/5 PASS** | **3/3 比特一致** |
| 纯 NumPy (`numpy`) | `172–211 ms` | `94.89 / 94.95 / 95.28 / 95.05 / 96.30` | **95.05 ms** | **96.30 ms** | `7.03–7.46 ms` | **5/5 PASS** | **3/3 比特一致** |

### 3.2 机载 200 m+ SIL 稳态加速（P1.2 + P1.3，`SYNTHETIC`）

基于发布级全量门禁 [metrics.json](metrics.json)（19/19 硬门禁全过，因果违例 **`0/282`**）：

| 指标 | S0–S5 基线 | P0/P1 收口后 | 变化 |
|---|---:|---:|---:|
| 总体单线程 P95 | `18.532 ms` | **`7.330 ms`** | **-60.4%** |
| 最慢场景 P95 | `21.541 ms` (`s12`) | **`9.124 ms`** (`s4`) | **-57.6%** |
| `s2` 三相线 P95 | `14.04–24.51 ms` | **`7.58 ms`** | 稳定 `< 10 ms` |
| `s12` 双层交叉 P95 | `21.54 ms` | **`5.76 ms`** | **-73.3%** |
| C++17 原生核加速（`undistort / bg_filter / ransac`） | `9.90× / 1.78× / 3.72×` | **`9.36× / 2.13× / 3.08×`** | 精度差 `0.0` / 比特一致 |

### 3.3 实采 1125 七方向固定站与 4.84M 操场点云 A/B（P1.4，`RELATIVE_CONSISTENCY_ONLY_NO_SURVEYED_GT`）

详见 [s1_real_1125_ab.json](s1_real_1125_ab.json)（锁定 7 组固定站 PCAP，不含 3 组步行细线采集）：

- **S1.1 树冠球度降权 OFF vs ON**：
  - 接受/拒绝边数：`13 / 1` vs `13 / 1`（`S2-S5` 3-hop 均被拒）。
  - 3-cycle 闭环误差：`max 0.0656° → 0.0256°`（`-61.0%`），`mean 0.0253° → 0.0180°`（`-28.9%`）。
  - 4-cycle 闭环误差：`max 0.4412° → 0.4598°`（`+0.0186°`），主要由弱重叠 `S4-S6` 2-hop 引起（该边重叠 `p50` 反而由 `0.2503 m` 改善至 `0.2472 m`）。
  - 目标函数无关的稳定非树冠刚体重叠（前 5 对均值 `p50`）：**`0.1376 m` vs `0.1376 m`**（零回退）；`S5-S6`（`最右`）保持 `DEGRADED` 预期（全点 `p50 = 0.2194 → 0.2193 m`，刚体 `p50 = 0.2424 → 0.2424 m`，双向误差 `0.3060° → 0.3018°`）。
  - **结论**：默认开启安全无回退，真实场景改善幅度温和，且 `S5-S6` 仍为弱重叠退化对。
- **S1.2 4.84M 操场点云（`4,838,821` 点）网格 A/B**：
  - **Part A（`_voxel_skin_mesh` 等价矢量化，1,627,931 外围点 → 20,657 顶点 / 42,560 三角面）**：`115.860 ms → 93.252 ms`（实采全云提速 **`1.24×`**，低于纯合成微基准因 163 万点坐标量化与网格分配占主导），顶点数组与三角坐标 **100% 比特一致**（`array_bit_exact=true, triangle_coords_bit_exact=true`）。
  - **Part B（护栏内面细化与整网端到端耗时）**：端到端耗时 `4.315 s`（旧护栏） vs `4.401 s`（S1.2 细化）；外圈护栏点云-网格一致性显著改善：**`p50: 0.4139 m → 0.3761 m`**（`-9.1%`，降至 `0.40 m` 门限以内）、**`p95: 1.0973 m → 0.8794 m`**（`-19.9%`）、**`within_0.40m: 47.17% → 55.86%`**（`+8.69 pp`），剔除 2 个径向跳变异常扇区交由 `completed_perimeter_fence` 显式补全；地面高程残差（`p50=0.0340 m`）与建筑立面残差（`p50=0.3477 m`）完全不变。

### 3.4 ROS2 契约与 WSL2 Humble 验证（P1.5，`WSL2_HUMBLE_X86_64`）

- `ROS2/src/na70_wire_tracker/na70_wire_tracker/bridge.py`：显式支持 `FLOAT32`/`FLOAT64` XYZ 与带 `row_step` 填充的有序 `PointCloud2`，对不支持的数据类型或非法 `row_step < width * point_step` 抛出明确 `ValueError`。
- `ROS2/src/na70_wire_tracker/launch/wire_tracker.launch.py` 与 `config/wire_tracker.yaml`：暴露 `input_mode` 与 `input_topic`（默认仍为 `custom_msg` / `/livox_data`，零破坏）。
- 同源 20k 点经 `CustomMsg` / `PointCloud2` / `LidarScanBundle` 解包并输入 `undistort_frame_points_se3()` 实测比特等价；Windows **10/10 PASS**，WSL2 Humble `colcon build` + **10/10 PASS**。

---

## 4. 发布级全量软件门禁汇总（7/7 ALL PASS）

来源：[metrics.json](metrics.json)（耗时 `256.386 s`）：

| 门禁 | 状态 | 关键实测指标 |
|---|---|---|
| `airborne_200m_sil_19_gates` | **PASS** | `19/19` PASS，`overall_p95=7.33 ms`，`worst_p95=9.124 ms`，`causality=0/282`（`SYNTHETIC`） |
| `cpp17_vs_numpy_native_bench` | **PASS** | `9.36× / 2.13× / 3.08×`，误差 `0.0`，ROS2 `PointCloud2` 解包 `11.58×`（`0.483 ms`） |
| `s3_modules_and_s4_contract` | **PASS** | 全部 10 个核心模块 `< 1,200` 行，`RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED` |
| `ground_config_and_local_pcaps` | **PASS** | `wire_playground.yaml` SHA-256 精确一致；3 段实采 PCAP 220 帧黄金指纹 **3/3 精确匹配**，`f49 = 61.1 / 66.8 / 66.9 ms`，`steady_non_update p95 = 1.86–1.98 ms`，`steady_update p95 = 11.0–23.1 ms` |
| `frontend_npm_build` | **PASS** | TypeScript + Vite 生产构建零错（`7.811 s`） |
| `ros2_wire_tracker_tests` | **PASS** | Windows `10/10` + WSL2 Humble `10/10`（`WSL2_HUMBLE_X86_64`） |
| `pytest_web_tests` | **PASS** | `816 passed, 3 skipped, 2 deselected`（`230.60 s`；缺失 `1.pcap/2.pcap` 如实标 `SKIPPED_NO_LOCAL_PCAP`） |

---

## 5. 复现命令

```powershell
# 1. 发布级全量门禁（含 WSL2 Humble）
.\web\.venv\Scripts\python.exe tools\run_full_software_gate.py --profile release --with-wsl2 --output-dir Plan\evidence\software-opt-20261202

# 2. 实采 1125 七方向固定站与 4.84M 操场点云 S1.1/S1.2 真实 A/B
.\web\.venv\Scripts\python.exe tools\eval_s1_real_1125_ab.py
```

---

## 6. 严格保持 `NOT_EVALUATED` 与纯软件止损声明

以下项目无真实外场硬件数据支撑，**严格保持 `NOT_EVALUATED`**：
1. 真实 200 m+ 机载/高压架空导线回波检测与点级归属（W1/W2）；
2. 硬件级 PTP/PPS 时间同步（Grade A，当前仅主机接收时间 Grade C / 软件去抖 Grade B）；
3. 现场冻结外参 `calibration_frozen.yaml`（B1–B5）；
4. 独立测绘真值与人工逐帧审核真值；
5. 机载避障飞控安全适航认证；
6. Jetson Orin Nano 4GB / RK3588 嵌入式真机实测帧率与热稳定性（禁止按 x86 数据外推 ARM FPS）。

> **纯软件优化止损声明**：上述 P0/P1 目标已全部闭环并通过发布级 7/7 门禁，不再继续展开无实采支撑的软件微调、按行数切分剩余大文件或继续扩写合成 SIL 追更高探测距离；下一步优先进入实采与板端验证阶段。
