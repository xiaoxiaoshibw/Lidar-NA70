# NA70 机载 200 m+ 线目标避障感知系统 6-DoF SIL 闭环验证报告

- **数据与证据分类**：`SYNTHETIC` / `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`
- **配置版本与哈希**：`wire_airborne_200m.yaml` (`config_sha256=376609751754db23975c45478d8118c996b14a91fa2b9099c0d72c271eb73215`)
- **地面基线保护验证**：`wire_playground.yaml` (`config_sha256=56601def59c9e0c4502c16da0626b5b60e8ba428d817d7470cb65a801cb04f44` — 100% 位级不变)
- **运行环境**：`Windows 11 (AMD64)` / Python `3.12.10` / NumPy `2.5.3`（单线程 BLAS）
- **总体门禁结论**：`ALL_PASS` (`14/14`)

> [!IMPORTANT]
> 本报告所有指标均为 **标称假想低空飞行器（15–40 m/s、≤15°/s、200 Hz Grade-A 同步 INS）** 上的软件在环仿真结果（`SYNTHETIC`），所有避障输出严格标注 `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`。
> **严格保持 `NOT_EVALUATED` 的项目**：真实 200 m+ 机载/高压线回波（W1/W2）、硬件级 PTP/PPS 时间同步、现场冻结外参 `calibration_frozen.yaml`、真实挂飞 6-DoF 自运动补偿、飞控避障安全适航认证、以及 Jetson Orin Nano 4GB / RK3588 板端真机实时性能。

## 1. 8 场景机载 200 m+ SIL 基准汇总（`SYNTHETIC`）

| 场景 | 首检距 (m) | >200m 更新帧 | 实测更新帧 | 平均正交 RMS (m) | 最大并发轨 | 悬链线拟合帧 | 误报 / 故障精准率 | 因果违例 | CPU P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `s1_cruise_240m_single` | 230.1 | 7 | 21 | 0.059 | 1 | 21 | ADVISORY→CAUTION | 0/23 | 3.80 / 4.41 |
| `s2_35mps_260m_three_phase` | 249.5 | 8 | 18 | 0.062 | 3 | 18 | ADVISORY→CAUTION→WARNING | 0/20 | 11.79 / 13.78 |
| `s3_20mps_maneuver_10dps_ablation` | 220.1 | 6 | 19 | 0.058 | 1 | 19 | ADVISORY→CAUTION | 0/21 | 4.75 / 6.14 |
| `s4_25mps_230m_tower_terrain_clutter` | 222.2 | 5 | 16 | 0.063 | 1 | 2 | ADVISORY→CAUTION | 0/21 | 5.45 / 13.79 |
| `s5_20mps_220m_large_sag_4p5m` | 217.1 | 5 | 21 | 0.061 | 1 | 21 | ADVISORY→CAUTION | 0/23 | 3.78 / 5.41 |
| `s6_negative_open_sky_clutter` | — | 0 | 0 | — | 0 | 0 | FA=0.0% | 0/23 | 6.65 / 12.64 |
| `s7_fault_injection_grade_c_dropout` | 245.1 | 5 | 15 | 0.054 | 1 | 15 | UNOBS=100%, FL=0, Reacq=True | 0/27 | 5.17 / 8.81 |
| `s8_40mps_highspeed_alert_ladder` | 259.1 | 8 | 22 | 0.056 | 1 | 22 | ADVISORY→CAUTION→WARNING | 0/24 | 5.89 / 13.63 |

## 2. S3 大机动（10°/s 偏航 + 6°/s 俯仰）帧内逐包 SE(3) 去畸变同源 A/B 消融

| 配置 | >200 m 检出率 | >200 m 有效更新帧 | 总实测更新帧 | 平均正交 RMS (m) | 中位正交 RMS (m) | CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **开启帧内逐包 SE(3) 去畸变 (`EgoPoseBuffer`)** | 75.0% | 6 | 19 | 0.0577 | 0.0587 | 6.14 |
| 关闭帧内去畸变（仅帧末位姿帧间补偿） | 0.0% | 0 | 0 | — | — | 9.07 |

## 3. S5 大垂度（4.5 m）悬链线最近点 vs 直线弦对比

- 悬链线模型触发帧数：`21`，平均拟合垂度：`2.904 m`（真值 `4.500 m`）
- 3D 最近点位置误差：悬链线曲线 **`0.1873 m`** vs 直线弦 `1.1542 m`
- 最近欧氏距离误差：悬链线曲线 **`0.0104 m`** vs 直线弦 `0.1175 m`

## 4. 硬性门禁验收明细

| 门禁项 | 状态 | 关键数值 |
|---|---|---|
| `ground_playground_sha256_preserved` | **PASS** | `actual=56601def59c9e0c4502c16da0626b5b60e8ba428d817d7470cb65a801cb04f44, expected=56601def59c9e0c4502c16da0626b5b60e8ba428d817d7470cb65a801cb04f44` |
| `s1_cruise_240m_single_over_200m_lock` | **PASS** | `first_detect_range_m=230.055, over_200m_updates=7, measured_updates=21` |
| `s2_35mps_260m_three_phase_over_200m_lock` | **PASS** | `first_detect_range_m=249.548, over_200m_updates=8, measured_updates=18` |
| `s4_25mps_230m_tower_terrain_clutter_over_200m_lock` | **PASS** | `first_detect_range_m=222.203, over_200m_updates=5, measured_updates=16` |
| `s5_20mps_220m_large_sag_4p5m_over_200m_lock` | **PASS** | `first_detect_range_m=217.061, over_200m_updates=5, measured_updates=21` |
| `s8_40mps_highspeed_alert_ladder_over_200m_lock` | **PASS** | `first_detect_range_m=259.081, over_200m_updates=8, measured_updates=22` |
| `s2_three_phase_concurrent_tracking` | **PASS** | `max_concurrent_tracks=3, concurrent_ge2_updates=18, concurrent_ge3_updates=17` |
| `s3_intra_frame_deskew_ablation` | **PASS** | `over_200m_det_rate_on=0.75, over_200m_det_rate_off=0.0, mean_rms_m_on=0.0577, mean_rms_m_off=None` |
| `s5_catenary_clearance_improvement` | **PASS** | `catenary_fit_updates=21, mean_catenary_sag_m=2.904, mean_catenary_point_err_m=0.1873, mean_chord_point_err_m=1.1542, mean_catenary_range_err_m=0.0104, mean_chord_range_err_m=0.1175` |
| `s6_negative_zero_false_alarm` | **PASS** | `false_alarm_rate=0.0, measured_updates=0` |
| `s7_fault_injection_failsafe_and_recovery` | **PASS** | `fault_ticks_total=9, fault_unobservable_accuracy=1.0, fault_false_locks=0, post_recovery_reacquired=True` |
| `s8_alert_ladder_monotonic` | **PASS** | `stages_hit=['ADVISORY', 'CAUTION', 'WARNING'], monotonic=True` |
| `strict_prefix_causality_zero_violations` | **PASS** | `total_checks=182, total_violations=0` |
| `cpu_update_p95_under_25ms` | **PASS** | `overall_p95_ms=12.652, worst_scenario_p95_ms=13.793, budget_ms=25.0` |

## 5. 可视化总结对比图

![Airborne 200m SIL Summary](airborne_200m_sil_summary.png)

## 6. 复现命令

```powershell
.\web\.venv\Scripts\python.exe tools\eval_airborne_200m_sim.py --output-dir Plan\evidence\thin-wire\20261129-airborne-200m-sil --render-summary-png
```
