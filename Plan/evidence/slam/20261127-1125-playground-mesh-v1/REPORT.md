# 1125 操场完整三维表面建模报告（方案 A：实测网格 + 盲区几何拟合补全）

- **状态标记**：`REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION`（真实 PCAP 静态融合点云重建 + 显式盲区补全）
- **绝对精度 / 硬件同步 / 冻结外参**：`NOT_EVALUATED`
- **日期**：2026-11-27 · **配置版本**：`na70-playground-mesh-v1`（SHA-256 `d43cd7d099010942…`）
- **输入点云**：`D:\Code\radar\Plan\evidence\slam\20261126-1125-seven-heading-v1\merged_playground.npz`（`4,838,821` 静态 0.10 m 体素点，SHA-256 `917123eab69fed13…`）
- **运行统计**：总耗时 `51.08 s` · 进程峰值常驻内存 `1437.9 MB`

## 1. 操场坐标系拟合与实测覆盖统计

从 1125 七朝向固定站位合并静态点云自动拟合标准 400 m 跑道/球场坐标系（拟合来源：`FITTED_FROM_GOALS_AND_PERIMETER`）：

- **操场中心（调平地图坐标）**：`(59.56, -15.28) m`，短轴朝向 `yaw = -19.83°`
- **跑道几何尺寸**：直道半长 `42.25 m`，跑道内半径 `36.50 m`，跑道外半径 `46.88 m`，东侧外护栏/通道延展至 `u = 54.99 m`
- **球门对称性校验**：检出 `6` 处球门实测槽位（`east_north_small, east_south_small, north_main, south_main, west_north_small, west_south_small`），横向对称差 `0.003 m`；护栏曲线拟合中位残差 `0.318 m`
- **操场椭圆形区域 1 m 地面网格覆盖**：
  - 操场总面积：`14852 m²`
  - **纯实测覆盖（`MEASURED`）**：`11723 m²`（**`78.9%`**；内场 `86.2%`，跑道环 `61.9%`）
  - **盲区拟合补全（`FITTED_COMPLETION`）**：`3129 m²`（**`21.1%`**，集中在站位近场 7.5 m 盲区、西直道下方及西南角立柱遮挡楔）
  - 场外周边纯实测地面：`4704 m²`（不补全）
- **周边护栏实测 vs 补全**：实测 `117/180` 扇区（`65.0%`，约 `327 m`，中位高度 `2.06 m`）；盲区补全 `182 m`。

## 2. 严格分层输出（`MEASURED` vs `FITTED_COMPLETION`）

所有导出文件（`OBJ+MTL`、`GLB` 与离线 `viewer.html`）均按以下独立图层分组，**绝不把盲区拟合补全混充为真实雷达回波**，并同步提供纯实测版本（`playground_measured_only.*`）：

| 图层标识 | 语义说明 | 来源分层 | 顶点数 | 三角面片数 |
|---|---|---|---:|---:|
| `measured_ground_infield` | 实测草坪地面 | **MEASURED** | 9,477 | 17,968 |
| `measured_ground_track` | 实测塑胶跑道 | **MEASURED** | 3,944 | 6,982 |
| `measured_ground_surrounding` | 实测周边地面 | **MEASURED** | 1,900 | 2,352 |
| `measured_goals` | 实测球门表面 | **MEASURED** | 6,325 | 12,796 |
| `measured_perimeter_fence` | 实测周边护栏 | **MEASURED** | 904 | 1,356 |
| `measured_west_canopy` | 实测西侧看台/雨棚 | **MEASURED** | 2,704 | 5,392 |
| `measured_perimeter_foliage_stands` | 实测周边看台与树冠 | **MEASURED** | 20,657 | 42,560 |
| `measured_building_facades` | 实测远处建筑立面 | **MEASURED** | 31,790 | 43,208 |
| `completed_ground_infield` | 补全草坪盲区（拟合） | **FITTED_COMPLETION** | 1,899 | 2,888 |
| `completed_ground_track` | 补全跑道盲区（拟合） | **FITTED_COMPLETION** | 1,978 | 3,370 |
| `completed_pitch_markings` | 拟合跑道与球场标线 | **FITTED_COMPLETION** | 4,100 | 4,068 |
| `completed_goal_frames` | 参数化球门框架（拟合） | **FITTED_COMPLETION** | 996 | 1,728 |
| `completed_perimeter_fence` | 补全盲区护栏（拟合） | **FITTED_COMPLETION** | 536 | 804 |
| `completed_west_grandstand` | 西看台盲区示意包络（拟合） | **FITTED_COMPLETION** | 80 | 120 |
| **实测合计** | 全部 `MEASURED` 图层 | **MEASURED** | **77,701** | **132,614** |
| **补全合计** | 全部 `FITTED_COMPLETION` 图层 | **FITTED_COMPLETION** | **9,589** | **12,978** |
| **完整模型合计** | `MEASURED + FITTED_COMPLETION` | **ALL** | **87,290** | **145,592** |

## 3. 球门实测与参数化补全清单

| 球门槽位 | 观测状态 | 实测点数 | 门线中点 XY (m) | 宽 × 高 × 深 |
|---|---|---:|---|---|
| `north_main_goal` | MEASURED_FULL | 13,174 | (78.1, 35.2) | 7.32 × 2.56 × 2.40 m |
| `south_main_goal` | MEASURED_PARTIAL_COMPLETED | 3,271 | (41.6, -65.1) | 7.32 × 2.58 × 2.40 m |
| `east_north_small_goal` | MEASURED_FULL | 4,822 | (101.2, -0.2) | 5.40 × 1.96 × 1.50 m |
| `west_north_small_goal` | MEASURED_FULL | 4,899 | (37.2, 22.8) | 5.40 × 1.99 × 1.50 m |
| `east_south_small_goal` | MEASURED_FULL | 4,287 | (82.4, -52.2) | 5.40 × 1.98 × 1.50 m |
| `west_south_small_goal` | MEASURED_PARTIAL_COMPLETED | 1,415 | (18.1, -30.1) | 5.40 × 1.93 × 1.50 m |

## 4. 远处高层建筑实测立面与屋面网格（共 `91` 片，总面积 `16878 m²`）

仅在有真实雷达回波的 `1.25 m` 网格单元生成三角面片，保留真实窗洞与遮挡空洞，不脑补建筑背面：

| 片区 | 类型 | 支撑网格 | 实测面积 | 平面残差 P50 / P95 | 中位斜距 | 高度范围 Z |
|---|---|---:|---:|---:|---:|---:|
| `facade_01` | VERTICAL_FACADE | 490 | 765.6 m² | 0.200 / 0.377 m | 300 m | 17.3–49.2 m |
| `facade_02` | VERTICAL_FACADE | 462 | 721.9 m² | 0.164 / 0.349 m | 300 m | 16.5–49.6 m |
| `facade_03` | VERTICAL_FACADE | 361 | 564.1 m² | 0.179 / 0.378 m | 292 m | 16.9–50.0 m |
| `facade_04` | VERTICAL_FACADE | 239 | 373.4 m² | 0.164 / 0.359 m | 287 m | 16.7–49.9 m |
| `facade_05` | VERTICAL_FACADE | 310 | 484.4 m² | 0.201 / 0.381 m | 221 m | 12.1–20.6 m |
| `facade_06` | VERTICAL_FACADE | 247 | 385.9 m² | 0.187 / 0.377 m | 213 m | 12.5–20.1 m |
| `facade_07` | VERTICAL_FACADE | 163 | 254.7 m² | 0.171 / 0.380 m | 196 m | 9.0–24.6 m |
| `facade_08` | VERTICAL_FACADE | 262 | 409.4 m² | 0.120 / 0.347 m | 227 m | 12.3–21.0 m |
| `roof_09` | HORIZONTAL_ROOF | 876 | 1368.8 m² | 0.198 / 0.373 m | 239 m | 18.8–28.9 m |
| `facade_10` | VERTICAL_FACADE | 178 | 278.1 m² | 0.144 / 0.369 m | 228 m | 10.5–24.2 m |
| `facade_11` | VERTICAL_FACADE | 177 | 276.6 m² | 0.197 / 0.384 m | 230 m | 12.7–24.2 m |
| `facade_12` | VERTICAL_FACADE | 92 | 143.8 m² | 0.157 / 0.364 m | 246 m | 13.5–24.9 m |

## 5. 内部几何贴合度与回读验证

1. **点云到实测网格贴合度（内部一致性，非绝对精度）**：
   - 操场实测地面垂向残差 `|ΔZ|`：P50 = **`0.034 m`**，P95 = **`0.1488 m`**，`≤0.15 m` 占比 **`95.1%`**
   - 实测周边护栏点到网格残差：P50 = **`0.3765 m`**，P95 = **`0.86 m`**
   - 远处高层建筑立面匹配点（≤1.2 m）残差：P50 = **`0.3477 m`**，P95 = **`0.8069 m`**（占远场高点 `69.7%`）
2. **导出文件回读验证（glTF 2.0 二进制结构校验 + Open3D 回读）**：
   - `playground_complete.glb`：`['measured_ground_infield', 'measured_ground_track', 'measured_ground_surrounding', 'measured_goals', 'measured_perimeter_fence', 'measured_west_canopy', 'measured_perimeter_foliage_stands', 'measured_building_facades', 'completed_ground_infield', 'completed_ground_track', 'completed_pitch_markings', 'completed_goal_frames', 'completed_perimeter_fence', 'completed_west_grandstand']` 共 `14` 个独立节点、`145,592` 三角面（`3.86 MB`，glTF 标准 Y-up）
   - `playground_measured_only.glb`：`8` 个纯实测节点、`132,614` 三角面（`3.46 MB`）
   - Open3D 回读 `playground_complete.obj`：`145592` 三角面，有限值校验 `True`
   - Open3D 回读 `playground_complete.glb`：`145592` 三角面，有限值校验 `True`

## 6. 产物清单与复现方式

- **完整三维模型（实测 + 补全分层）**：`playground_complete.glb`（可直接拖入 Blender / Unity / Windows 3D 查看器）、`playground_complete.obj` + `playground_complete.mtl`（Z-up 米制）
- **纯实测三维模型（零补全）**：`playground_measured_only.glb`、`playground_measured_only.obj` + `playground_measured_only.mtl`
- **零 CDN 离线交互 3D 查看器**：`viewer.html`（`5.08 MB`，支持 4 种着色模式、14 个独立图层开关、6 个相机预设及原始 1125 实测点云叠加对照）
- **诊断渲染图**：`mesh_provenance_bev.png`, `mesh_3d_views.png`, `mesh_residual_audit.png`

复现命令（仓库根目录 PowerShell）：

```powershell
.\web\.venv\Scripts\python.exe tools\build_na70_playground_model.py --input Plan\evidence\slam\20261126-1125-seven-heading-v1\merged_playground.npz --output Plan\evidence\slam\20261127-1125-playground-mesh-v1-rerun
```

## 7. 诚实边界与未验收项（`NOT_EVALUATED`）

- 模型由单固定站位七朝向点云重建，站位背后及遮挡背面缺乏真实回波
- 所有盲区补全表面显式标记为 FITTED_COMPLETION 并与纯实测面 MEASURED 物理分层，不冒充真实雷达观测
- 跑道标线、球门参数框架与西看台包络为基于实测几何拟合的结构补全，非测绘竣工图纸
- 点到网格残差衡量模型与输入点云的内部几何贴合度，绝对三维测绘精度保持 NOT_EVALUATED
- 输入点云源自主机接收时间等级 C 与候选外参 R_IL，尚未经独立硬件同步或冻结标定验证
