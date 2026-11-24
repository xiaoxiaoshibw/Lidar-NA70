# NA70 固定点分段转动录制重建

日期：2026-11-15。状态：`REAL_DATA / FIXED_ORIGIN_RECONSTRUCTION / DIAGNOSTIC_ONLY`。

已从提供的真实点云复现操场、周边低矮结构与远处建筑的整体布局，并提供可旋转预览和完整点云。最后一分钟单独拼接的部分边缘较清楚；四段合并覆盖更密，但存在跨录制重影。参考材料只有截图，没有原 SLAM 地图、轨迹或控制点，因此“相似”仅是可视化判断，无法证明复现了原算法或达到同等精度。

## 输入与已确认条件

原始压缩包：`D:/Code/radar/radar_capture_data/20261111-162652-675200数据.zip`，保留不变。

解压副本：`radar_capture_data/step_scan_20261111_extracted/`，按会话 ID 建立 ASCII 路径。补充复核：原 ZIP 的 UTF-8 中文目录名完整，先前只是终端显示乱码；实际标签为正中/左/右/左到右到左，映射见 `docs/NA70_NONREPETITIVE_SLAM_ROUTE_20261115.md`。每个会话 manifest 中 9 个文件的 SHA-256 全部核对通过，逐项结果见 `inputs.json`。本轮没有更改设备配置、采集服务、既有运行代码或外参文件。

用户确认四段均在同一位置，仅转动；雷达和 IMU 刚性固定，安装状态和开机状态未变。固定观测原点由此作为实验假设，未测量转轴偏心或雷达与 IMU 测量原点之间的平移。

| 会话 | 有效雷达包 | 兼容帧 | IMU 帧 | 采用停留段数 |
|---|---:|---:|---:|---:|
| 20261111-162048-547700 | 60,042 | 601 | 12,002 | 1 |
| 20261111-162216-840500 | 60,060 | 601 | 12,005 | 1 |
| 20261111-162335-049400 | 60,055 | 601 | 12,007 | 1 |
| 20261111-162652-675200 | 60,017 | 601 | 11,999 | 9 |
| 合计 | 240,174 | 2,404 | 48,013 | 12 |

正式解码器报告无非法雷达包；内核丢包数量仍未知，不能写成零丢包。每段约 60 秒。采用的停留区间共 210.917 秒，区间内 11,822,700 个有效回波进入逐段体素选点。最后一分钟多数采用区间为 3.2～5.45 秒，末段为 9.69 秒。详见 `submaps.json`，其中每个区间保存相对时间、绝对接收时间、平均四元数和姿态散布。

## 处理方法与假设

1. 用仓库唯一经典 PCAP 解析器 `web/backend/decoder.py` 解码，没有重写协议。
2. IMU 四元数按 0.25 秒分箱；相邻箱角速度超过探索阈值 0.6°/s 时排除转动，停留区间两端再各去除 0.65 秒，最短采用 2.5 秒。该规则检测明显转动，不能证明物理完全静止。
3. 每段固定朝向积累，保留距离 7.4～350 米的有限实测点。0.12 米体素选择第一个实测点，保留其强度、会话、兼容帧、帧内点序号和停留段编号。体素大小是采样尺度，不是地图误差。
4. 每段主导平面由 Open3D RANSAC 估计，再将该平面法向调到竖直。主导平面被**假设为地面**，这属于场景几何估计，不是已标定雷达—IMU 三维外参。输出 Z 以雷达观测原点为参考，地面约在 -2.3 米附近。
5. 采用 IMU 每个停留段的平均航向，以第一段为零航向，绕竖直轴拼接。没有对加速度积分，没有估计移动路径；横滚/俯仰未按未经标定的 IMU 轴直接使用。IMU 航向正负号的两种几何对照见 `yaw_sign_diagnostic.json`，使用正号版本；这是同源几何诊断，不是独立方向真值。
6. 额外运行既有 `backend.turntable.constrained_refinement` 作为对照：12 段中首段为基准，其余 11 段仅 1 段通过现有内部留出/幅度门，10 段拒绝。全部修正、拒绝原因与采用矩阵见 `refinements.json`。**推荐查看的 B、D 版本均不采用这些修正**，避免将微调对照误认为已解决重影。

所有探索参数在 `tools/lio/step_scan.yaml`，不是冻结的物理精度验收阈值。主要受约束微调结果使用既有算法，无新建第二套点云配准算法。

## 输出与对照

| 文件 | 点数 | 含义 |
|---|---:|---|
| `A_imu_yaw.ply` | 4,050,961 | 同一批停留段，航向按保留点所属帧起始主机时刻插值；帧级近似，无转动段去畸变承诺 |
| `B_dwell_yaw.ply` | 3,985,733 | 四段合并，每个停留段固定平均航向；推荐完整覆盖版本 |
| `C_refined.ply` | 3,986,681 | 原始航向加既有算法接受的一项小修正；探索对照 |
| `D_last_sweep.ply` | 1,113,413 | 最后一分钟往返扫描独立拼接，九个停留区间；推荐先看 |

`viewer.html` 是自包含本地预览，双击可用，支持旋转、平移、缩放；下拉菜单切换四段/末段，以及高度/来源颜色。每个版本预览 220,000 个代表实测点，完整点云在 PLY 中。无外部 CDN 和数据上传。

`four_sessions_stadium.png`、`last_sweep_stadium.png` 是明确裁剪过的操场近景；`*_overview.png` 是更大范围视图。PNG 的投影视角和颜色范围用于观察，未拉伸坐标、补全场景或移除重影。PLY 和交互预览不应用该操场近景裁剪。

## IMU 与远场误差

两段几乎无明显转动的录制，IMU 航向端点变化分别为 -1.621224° 和 +2.686248°。仅按小角度横向误差 `r × Δθ` 估算，100 米处对应约 2.83 米和 4.69 米。因此“远处点云使 IMU 角度误差可忽略”不成立；远处对角度误差更加敏感。短停留段固定姿态能避免把一段内的航向慢变逐帧写入地图，但不能消除不同停留段之间的累计偏差。

`static_geometry_diagnostic.json` 对相同保留来源的前/后时段作附加检查：调平后施加所测航向变化，最近邻中位距离均增大。该统计受非重复扫描覆盖、体素首次观测保留和非重叠区域影响，只作诊断，不是定位误差、ATE/RPE 或准确率。

## 验证

环境：Windows 本机 Python 3.12.10，NumPy 2.5.3，SciPy 1.17.1，Open3D 0.20.0，Matplotlib 3.11.2。`run.json`、`export_run.json` 保存运行命令、脚本/配置哈希和阶段耗时；准备阶段与组装/导出阶段为多次运行，未将任一阶段耗时冒充完整流水线性能。

```powershell
web/.venv/Scripts/python.exe tools/reconstruct_na70_step_scan.py --sessions radar_capture_data/step_scan_20261111_extracted --output <新的输出目录>

# 已有中间子图，只重做组装与导出
web/.venv/Scripts/python.exe tools/reconstruct_na70_step_scan.py --sessions radar_capture_data/step_scan_20261111_extracted --output Plan/evidence/slam/20261115-step-scan-reconstruction --assemble-only

# 已有组装结果，只重做末段地图与预览
web/.venv/Scripts/python.exe tools/reconstruct_na70_step_scan.py --sessions radar_capture_data/step_scan_20261111_extracted --output Plan/evidence/slam/20261115-step-scan-reconstruction --export-only

web/.venv/Scripts/python.exe -m pytest web/tests/test_na70_step_scan.py web/tests/test_na70_scene.py web/tests/test_turntable.py -q
```

测试：14 passed，2 项已有依赖弃用警告。新增测试为 **SYNTHETIC**，检查停留/转动区间、时间倒退拒绝与地面旋转方向；不证明实地精度。浏览器已用本机 Edge 无头模式实际加载 HTML，确认四组图层、WebGL 画布、默认末段高度图和切换四段图，页面无 JavaScript 错误；实际渲染截图为 `viewer_checked.png`、`viewer_all_checked.png`。Playwright 捆绑 Chromium 可执行文件缺失，使用已有 Edge 完成检查，未安装新浏览器。

## 结论边界

本轮已输出并查看真实固定点场景重建，外观可与参考截图比较；仍有局部重影，尤其四段跨录制合并。没有设备采样时间、已验证的硬同步、完整外参、独立地图真值、回环图优化或移动定位验收。不能将本结果称为完整 SLAM，不能由软件测试推断地图达到厘米/分米精度，也不能据此通过 Jetson 实时验收或细线归属门禁。
