# NA70 机载 200 m+ 线目标避障感知系统 6-DoF SIL 闭环验证报告

- **数据与证据分类**：`SYNTHETIC` / `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`
- **配置版本与哈希**：`wire_airborne_200m.yaml` (`config_sha256=720e97d6754f48d8fea0fa635e1b82f86bccde5a510deb9f0c6bbbf78f52ce8f`)
- **地面基线保护验证**：`wire_playground.yaml` (`config_sha256=8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed` — 100% 位级不变)
- **运行环境**：`Windows 11 (AMD64)` / Python `3.12.10` / NumPy `2.5.3`（单线程 BLAS）
- **总体门禁结论**：`ALL_PASS` (`19/19`)

> [!IMPORTANT]
> 本报告所有指标均为 **标称假想低空飞行器（15–40 m/s、≤15°/s、200 Hz Grade-A 同步 INS）** 上的软件在环仿真结果（`SYNTHETIC`），所有避障输出严格标注 `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`。
> **严格保持 `NOT_EVALUATED` 的项目**：真实 200 m+ 机载/高压线回波（W1/W2）、硬件级 PTP/PPS 时间同步、现场冻结外参 `calibration_frozen.yaml`、真实挂飞 6-DoF 自运动补偿、飞控避障安全适航认证、以及 Jetson Orin Nano 4GB / RK3588 板端真机实时性能。

## 1. 12 场景机载 200 m+ SIL 基准汇总（`SYNTHETIC`）

| 场景 | 首检距 (m) | >200m 更新帧 | 实测更新帧 | 平均正交 RMS (m) | 最大并发轨 | 悬链线拟合帧 | 误报 / 故障精准率 | 因果违例 | CPU P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `s1_cruise_240m_single` | 230.1 | 7 | 21 | 0.059 | 1 | 21 | ADVISORY→CAUTION | 0/23 | 6.12 / 9.08 |
| `s2_35mps_260m_three_phase` | 249.5 | 8 | 18 | 0.062 | 3 | 18 | ADVISORY→CAUTION→WARNING | 0/20 | 17.89 / 24.51 |
| `s3_20mps_maneuver_10dps_ablation` | 220.1 | 6 | 19 | 0.058 | 1 | 19 | ADVISORY→CAUTION | 0/21 | 7.67 / 13.34 |
| `s4_25mps_230m_tower_terrain_clutter` | 222.2 | 5 | 19 | 0.058 | 1 | 19 | ADVISORY→CAUTION | 0/21 | 8.94 / 14.81 |
| `s5_20mps_220m_large_sag_4p5m` | 217.1 | 5 | 21 | 0.059 | 1 | 21 | ADVISORY→CAUTION | 0/23 | 4.84 / 6.81 |
| `s6_negative_open_sky_clutter` | — | 0 | 0 | — | 0 | 0 | FA=0.0% | 0/23 | 6.54 / 8.28 |
| `s7_fault_injection_grade_c_dropout` | 245.1 | 5 | 15 | 0.054 | 1 | 15 | UNOBS=100%, FL=0, Reacq=True | 0/27 | 4.41 / 8.23 |
| `s8_40mps_highspeed_alert_ladder` | 259.1 | 8 | 22 | 0.057 | 1 | 22 | ADVISORY→CAUTION→WARNING | 0/24 | 5.00 / 6.79 |
| `s9_ultra_sparse_240m_risley` | 228.9 | 7 | 21 | 0.057 | 1 | 21 | ADVISORY→CAUTION | 0/24 | 5.72 / 7.11 |
| `s10_safe_flyover_35m_clearance` | 216.9 | 4 | 26 | 0.053 | 1 | 26 | ADVISORY | 0/28 | 5.78 / 10.75 |
| `s11_turning_cutin_12dps` | 115.4 | 0 | 24 | 0.028 | 1 | 24 | ADVISORY→WARNING | 0/26 | 5.72 / 7.93 |
| `s12_double_layer_crossing_wires` | 211.1 | 3 | 20 | 0.055 | 2 | 20 | ADVISORY→CAUTION | 0/22 | 12.09 / 14.43 |

## 2. S3 大机动（10°/s 偏航 + 6°/s 俯仰）帧内逐包 SE(3) 去畸变同源 A/B 消融

| 配置 | >200 m 检出率 | >200 m 有效更新帧 | 总实测更新帧 | 平均正交 RMS (m) | 中位正交 RMS (m) | CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **开启帧内逐包 SE(3) 去畸变 (`EgoPoseBuffer`)** | 75.0% | 6 | 19 | 0.0577 | 0.0587 | 13.34 |
| 关闭帧内去畸变（仅帧末位姿帧间补偿） | 0.0% | 0 | 0 | — | — | 9.05 |

## 3. S5 大垂度（4.5 m）悬链线最近点 vs 直线弦对比

- 悬链线模型触发帧数：`21`，平均拟合垂度：`4.209 m`（真值 `4.500 m`）
- 3D 最近点位置误差：悬链线曲线 **`0.0763 m`** vs 直线弦 `1.4832 m`
- 最近欧氏距离误差：悬链线曲线 **`0.0067 m`** vs 直线弦 `0.1904 m`

## 4. 硬性门禁验收明细

| 门禁项 | 状态 | 关键数值 |
|---|---|---|
| `ground_playground_sha256_preserved` | **PASS** | `actual=8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed, expected=8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed` |
| `s1_cruise_240m_single_over_200m_lock` | **PASS** | `first_detect_range_m=230.055, over_200m_updates=7, measured_updates=21` |
| `s2_35mps_260m_three_phase_over_200m_lock` | **PASS** | `first_detect_range_m=249.544, over_200m_updates=8, measured_updates=18` |
| `s4_25mps_230m_tower_terrain_clutter_over_200m_lock` | **PASS** | `first_detect_range_m=222.241, over_200m_updates=5, measured_updates=19` |
| `s5_20mps_220m_large_sag_4p5m_over_200m_lock` | **PASS** | `first_detect_range_m=217.062, over_200m_updates=5, measured_updates=21` |
| `s8_40mps_highspeed_alert_ladder_over_200m_lock` | **PASS** | `first_detect_range_m=259.081, over_200m_updates=8, measured_updates=22` |
| `s2_three_phase_concurrent_tracking` | **PASS** | `max_concurrent_tracks=3, concurrent_ge2_updates=18, concurrent_ge3_updates=17, crosstalk_frames=0` |
| `s4_clutter_catenary_trigger_rate` | **PASS** | `catenary_fit_updates=19, measured_updates=19, catenary_fit_ratio=1.0, czm_total_filtered_points=9207` |
| `s3_intra_frame_deskew_ablation` | **PASS** | `over_200m_det_rate_on=0.75, over_200m_det_rate_off=0.0, mean_rms_m_on=0.0577, mean_rms_m_off=None` |
| `s5_catenary_clearance_improvement` | **PASS** | `catenary_fit_updates=21, mean_catenary_sag_m=4.209, mean_catenary_point_err_m=0.0763, mean_chord_point_err_m=1.4832, mean_catenary_range_err_m=0.0067, mean_chord_range_err_m=0.1904` |
| `s6_negative_zero_false_alarm` | **PASS** | `false_alarm_rate=0.0, measured_updates=0` |
| `s7_fault_injection_failsafe_and_recovery` | **PASS** | `fault_ticks_total=9, fault_unobservable_accuracy=1.0, fault_false_locks=0, post_recovery_reacquired=True` |
| `s8_alert_ladder_monotonic` | **PASS** | `stages_hit=['ADVISORY', 'CAUTION', 'WARNING'], monotonic=True` |
| `s9_ultra_sparse_blind_zone_tracking` | **PASS** | `first_detect_range_m=228.893, over_200m_updates=7, active_updates=21, measured_updates=21` |
| `s10_safe_flyover_zero_warning_fp` | **PASS** | `first_detect_range_m=216.89, warning_updates=0, caution_or_warning_updates=0, safe_pass_by_updates=25` |
| `s11_turning_cutin_timely_alert` | **PASS** | `safe_pass_by_updates=4, turn_cutin_updates=10, caution_or_warning_updates=20, warning_updates=20` |
| `s12_double_layer_crossing_zero_crosstalk` | **PASS** | `first_detect_range_m=211.148, max_concurrent_tracks=2, concurrent_ge2_updates=20, crosstalk_frames=0` |
| `strict_prefix_causality_zero_violations` | **PASS** | `total_checks=282, total_violations=0` |
| `cpu_update_p95_under_25ms` | **PASS** | `overall_p95_ms=17.499, worst_scenario_p95_ms=24.513, budget_ms=25.0` |

## 5. 可视化总结对比图

![Airborne 200m SIL Summary](airborne_200m_sil_summary.png)

## 6. 复现命令

```powershell
.\web\.venv\Scripts\python.exe tools\eval_airborne_200m_sim.py --output-dir Plan\evidence\thin-wire\20261129-airborne-200m-sil --render-summary-png
```

---

## 7. Stage S1（M3 收尾：七朝向 GICP 树冠降权 / 网格矢量化 / YESENSE IMU 53.5 Hz 因果陷波与时间凸包去抖）验收摘要

> **证据边界声明**：以下对照均为 `SYNTHETIC` 单元测试与离线基准；IMU 软件时间凸包去抖强制标注 `SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC`，并经单测确认被 `EgoPoseBuffer` P6 Grade-A 门禁严格拒绝；真实 200 m+ 机载回波、人工/测绘真值、硬件 PTP/PPS Grade-A 同步、B1–B5 冻结外参与 RK3588/Jetson 真机性能保持 `NOT_EVALUATED`。

| 子项 | 配置 / 模块 | A/B 对比关键指标 | 门禁要求 | 状态 |
|---|---|---|---|---|
| **S1.1 七朝向 GICP 树冠球度降权 + 云台偏心杆臂** | `station_multiview.yaml` (`8cc11cc083d5`) / `station_multiview.py` | 树冠微风摆动合成旋转误差：`0.0193°`（OFF）→ **`0.0059°`**（ON，`σ=0.25, w_min=0.10`）；云台偏心杆臂 XY 恢复误差 `< 2 mm` | 树冠干扰降权有效 + 杆臂开关入 YAML | **PASS** |
| **S1.2 操场三维网格 `_voxel_skin_mesh` 矢量化 + 护栏薄板细化** | `playground_mesh.yaml` (`4c28a5659780`) / `playground_mesh.py` | 50,882 体素耗时：`49.5 ms` → **`5.49 ms`**（**`9.02×` 提速**）；顶点/三角片拓扑 **100% 比特等价**；护栏薄板与径向毛刺剔除已覆盖单测 | 拓扑等价 + 提速 `>= 8×` | **PASS** |
| **S1.3 YESENSE IMU 53.5 Hz 因果陷波 + 时间凸包去抖** | `calibration/imu.py` / `lio_scans.py` | 53.5 Hz 陷波衰减 **`201.11 dB`**、2 Hz 低频失真 **`0.004%`**、因果违例 **`0`**；USB 抖动 `14.955 ms` → **`0.290 ms`**（下降 **`98.06%`**）、因果违例 **`0`**；P6 门禁严格拒收 `SOFTWARE_DEJITTER_GRADE_B_NOT_HARDWARE_SYNC` | 衰减 `>= 15 dB`、低频失真 `< 3%`、抖动下降 `>= 70%`、因果 0 违例且不绕过 P6 | **PASS** |

复现命令：

```powershell
Push-Location web
.\.venv\Scripts\python.exe -m pytest tests\test_na70_s1_m3_opt.py tests\test_na70_station_multiview.py tests\test_na70_playground_mesh.py tests\test_na70_imu_static.py tests\test_na70_lio_scans.py -q
Pop-Location
```
