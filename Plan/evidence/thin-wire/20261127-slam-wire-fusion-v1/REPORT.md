# NA70 操场七朝向 SLAM 地图 × 细线实时追踪 v8 融合验证报告

- 日期：2026-11-27 10:37:08
- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**
- 细线配置：`na70-wire-playground-config-v8` · SHA-256 `dcc4604ecf5dca8d…`
- 静态地图来源（只读）：`Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz`（`4,838,821` 点，三脚架离地 `2.233 m`）
- 因果不变量审计：**`True`**（共检查 `888` 次更新，违例 `0`）

## 1. 融合架构（算法层 + 三维空间层）

1. **双向 SO(3) GICP 空间对齐**：以 `1125` 细线录制的 IMU 四元数 + SLAM 共享候选 `R_IL` 为 3D 初值，复用 `station_multiview.register_gicp_pair(..., symmetric_objective=True)` 将三段细线坐标系精确对齐到 484 万点操场 SLAM 世界系（`Z = Z_rel`，草坪面为 `0 m`）；
2. **Mode M（SLAM 静态地图充当零跑者背景）**：将已剔除跑者的 484 万点 SLAM 静态操场点云经 `T_sensor_from_map` 反向投影回细线雷达坐标系，直接喂入 `PlaygroundWireEngine.seed_external_background()` —— **无需单独录制空场 PCAP、无需 Mode B 50 帧等待、且可从第 0 帧起直接锁定完全静止的 `S1` 短绳**；
3. **实时三维可视化融合**：产出离线零 CDN 交互 3D WebGL2 查看器（[fused_playground_tracking_viewer.html](fused_playground_tracking_viewer.html)）及 S2/S3 1.0× 高清融合动图（MP4 + GIF）。

## 2. 空间配准精度与 Mode M vs CleanBG vs Mode B 对照

| 录制段 | IMU 航向 | GICP ΔR | 对齐 P50 / ≤0.30m | Mode M (SLAM地图背景) | CleanBG (跨段合成) | Mode B 50f (零背景) | 绳中位离地 `Z_rel` | 跑道误锁 |
|---|---:|---:|---:|---|---|---|---|---:|
| S1 静止 | -70.85° | 0.164° | 0.197 m / 70.1% | **109+8/120 (97.5%, L=0, P95=15.4ms)** | 105+12/120 (97.5%, L=0) | — (全程静止不可自建) | `1.024 m` | **0** |
| S2 往远处走 | -70.64° | 0.066° | 0.205 m / 67.8% | **81+18/106 (93.4%, L=3, P95=44.1ms)** | 89+13/106 (96.2%, L=0) | 66+13/96 (82.3%, L=8) | `1.099 m` | **0** |
| S3 左右 | -70.54° | 0.173° | 0.202 m / 69.0% | **102+6/110 (98.2%, L=0, P95=18.6ms)** | 98+10/110 (98.2%, L=0) | 67+4/100 (71.0%, L=0) | `1.288 m` | **0** |

## 3. 交互 3D 查看器与融合追踪动画

- 离线 3D WebGL2 查看器：[`fused_playground_tracking_viewer.html`](fused_playground_tracking_viewer.html)（`5.59 MB`，含 `210,000` 静态地图点 + 三段动态追踪回放）
- S2 往远处走融合动画：[`figures/1125_slam_fused_s2_receding_demo.mp4`](figures/1125_slam_fused_s2_receding_demo.mp4)（`4.62 MB`） / [`figures/1125_slam_fused_s2_receding_demo.gif`](figures/1125_slam_fused_s2_receding_demo.gif)（`11.19 MB`）
- S3 左右横移融合动画：[`figures/1125_slam_fused_s3_lateral_demo.mp4`](figures/1125_slam_fused_s3_lateral_demo.mp4)（`5.63 MB`） / [`figures/1125_slam_fused_s3_lateral_demo.gif`](figures/1125_slam_fused_s3_lateral_demo.gif)（`11.88 MB`）

## 4. 边界与未验收项（`NOT_EVALUATED`）

- 配准 P50/≤0.30 m 为细线单段静态云与七朝向操场地图的内部几何自洽性，不代表全站仪/RTK 绝对精度；
- `R_IL` 为地面法向与 IMU 重力联合估计的候选安装旋转（IMU 为主机时间等级 C），尚未完成 B1–B5 冻结标定；
- `31–84 m` 场景分区诊断与 `Z_rel` 高度观测不等同于独立测绘真值端点精度；Jetson 实时性能保持 `NOT_EVALUATED`。
