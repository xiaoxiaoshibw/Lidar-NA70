# NA70 多种 LIO/SLAM 方法实跑地图对照

日期：2026-11-15。环境：`WSL2_HUMBLE_X86_64`＋Windows 本机统一渲染。状态：`DIAGNOSTIC_COMPARISON / ACCURACY_NOT_EVALUATED`。

本次实际运行 FAST-LIO2、GLIM CPU、Point-LIO ROS2 社区版、Voxel-SLAM ROS2 社区版。前三套有可重建轨迹；Voxel-SLAM 未形成可与录制时轴关联的地图。总图明确显示该失败，不以其他方法地图或作者示例替代。

## 1. 相同输入与比较口径

输入使用最后一分钟完整往返会话 `20261111-162652-675200`，源 PCAP SHA-256 为 `ed7a245d287eb456c77d9cef25dcdaa72799bb69f4afcc898ec7aa43ad0fc22d`。另外三段录制之间缺失的运动过程没有被拼成连续 LIO 输入。

- 原包为 601 个兼容帧、12,003,400 条射线；按 IMU 首尾覆盖筛选后，共享 ROS2 bag 保留 599 帧，7.4～350 米内有效回波 3,338,126 点。
- 原始 11,999 条 IMU 按相同主机接收时间对原始角速度/加速度取批次均值，保留 5,590 个时间点。角速度按现有推断从 deg/s 转 rad/s；不编造设备时间。批次平均和源输入边界见 `shared_input.json`。
- 点时间采用已有 `PACKET_APPROXIMATION`，同包 200 点共享包时间。硬件同步没有验证。
- 三套方法使用同一 `ASSUMED_NOT_CALIBRATED` 安装旋转候选；GLIM 按官方相反方向取逆。平移外参为固定点实验的零杆臂假设，不是实测。
- 全部在独立 ROS domain 中回放，共用 bag；不修改原录制，不重置既有 FAST-LIO/GLIM 源码。
- 有可比地图的三套方法及 IMU 基线统一取 `1794385616.15098～1794385672.754035`（56.603 秒），同一批 3,124,426 个原始回波进入统一重建。

**图像口径**：使用各算法实际输出的轨迹，把同一批原始回波重新投影成点云，统一 0.12 米体素导出。不是拿各软件不同密度的内部地图截图直接比较。每种方法只用首个姿态与 IMU 基线建立一次刚性坐标对齐，不做后处理 ICP、不按时间段压平地面、不修正算法轨迹。`rendered/alignment.json` 保存该坐标变换。

PNG 使用相同固定投影视角、色标（Z=-4～42 米）和坐标显示范围；完整导出点保留在各 PLY 中。主图范围外的比例见 `render_metrics.json`。交互预览使用固定坐标范围与同一相机，支持切换已有地图。

## 2. 实际结果

| 方法 | 统一导出点数 | 轨迹样本 | 最大估计位移/末端估计位移（米） | 本轮状态 |
|---|---:|---:|---:|---|
| IMU 完整姿态基线 | 1,773,883 | 5,590 | 0 / 0，位置人为固定 | 对照基线，不是位置估计 |
| FAST-LIO2，0.35 m 前端 | 2,052,972 | 570 | 19.52 / 15.36 | 有图，明显漂移，18 次 No Effective Points 警告 |
| GLIM CPU GICP＋位姿图输出 | 2,157,693 | 567 | 16.18 / 9.87 | 有图，明显漂移，8 次 IMU prediction 警告 |
| Point-LIO ROS2 社区版，0.35 m 前端 | 1,996,148 | 571 | 2.75 / 0.89 | 有图，仍有局部重影和位置抖动 |
| Voxel-SLAM ROS2 社区版 | 无可比地图 | 6 | 不作跨时轴统计 | 输出为当前系统时间，未与录制时轴重叠；finish 请求超时 |

用户确认设备固定位置，所以多米级估计位移是明显需处理的诊断现象。上述位移是各算法相对首个发布位姿的估计值，**不是 RTK/控制点测得的误差**。IMU 基线的零位移由假设给定，不能用它证明定位性能更好。点数越多也不代表地图越准确，厚边和重影会增加占用体素。

完整数值和各自时间覆盖见 `rendered/comparison.json`。当前结果不支持任何方法的 NA70 精度或 Jetson 性能验收，也不构成公开算法的通用性能排名。

## 3. 真实执行版本与接入

| 项目 | 源码与版本 | 说明 |
|---|---|---|
| FAST-LIO2 | [hku-mars/FAST_LIO ROS2](https://github.com/hku-mars/FAST_LIO/tree/ROS2)，`cc3c9e8b1469b33b8072764d6db2348ed6dc597f` | 复用原有 NA70 handler，不改估计器 |
| GLIM | [koide3/glim](https://github.com/koide3/glim)，`1a197c999e4865f5cab7c9cd25474128413ebbca` | CPU GICP＋passthrough 子地图＋pose graph；使用最终保存的 `traj_lidar.txt`，不把进程成功当回环验收 |
| Point-LIO ROS2 | [Thetrafficlights/Point-LIO-ros2](https://github.com/Thetrafficlights/Point-LIO-ros2)，`155f46da0b1eb3fc7c7facf43b00cb124631c807` | 社区移植，增加显式 NA70 XYZI/time 输入分支；采用其 IMU-as-output 模式，饱和量程未知故关闭对应检查 |
| Voxel-SLAM ROS2 | [tanakon-apit/Voxel-SLAM-ROS2](https://github.com/tanakon-apit/Voxel-SLAM-ROS2)，`6b2f97c946047b72e72001e8aa375e413904e4a7` | 社区移植，增加同一个 NA70 输入读取器，关闭 LO fallback；尝试静止初始化，没有放宽其静止门限 |

Point-LIO 与 Voxel-SLAM 编译在 `/home/radar/na70_comparison_ws`，原 FAST-LIO/GLIM 工作区保持。输入适配只读取已由正式解码器得到的 XYZ、强度、包时间；不伪装 Velodyne 扫描线，不用方位角生成转镜点时间。Point-LIO curvature 为毫秒，Voxel-SLAM 为秒，分别明确换算。补丁和共享读取器保存在 `ports_sources/`。

为构建 Point-LIO，在 WSL 新装 glog/gflags/unwind 开发依赖（5 个软件包，约 7.7 MB），并补足社区 CMake 的 glog 链接；没有升级系统包。Voxel-SLAM 依赖的 `traversability_msgs` 从其仓库指定子目录构建，未安装整套 traversability 运行系统。

## 4. 初次失败及重试保留

- 初次 GLIM 配置读取没有处理 JSON 块注释，设置阶段失败；修正注释读取后，`glim_cpu_attempt2` 完成。原设置失败与记录保留。
- Point-LIO 初次构建缺 glog，随后安装必要依赖并链接，三包构建完成约 8 分 11 秒（含 Voxel-SLAM）。构建是工程准备，不是地图性能。
- Point-LIO 一次启动因尚未 source 包环境失败；随后 IMU-as-input 试验 0 姿态，保留 `point_lio_attempt2`；改用该移植版默认的 IMU-as-output 模式有 572 姿态，但 0.15 米体素出现 244 次 PCL 溢出警告。
- 初次 FAST-LIO2 的 0.15 米体素也有 244 次溢出警告。在原始范围内抽查 61 帧，25 帧对应栅格容量超过 32 位索引；0.35 米抽查 0 帧超出。因此单独重跑 `fast_lio2_035` 与 `point_lio_035`，PCL 溢出警告均为 0。没有因此放宽几何质量验收门。
- Voxel-SLAM 首次 finish 参数调用超时，录制器被中断未写完；修正录制器受控中断保存，并使其 best-effort 订阅兼容传感器 QoS 后重跑。第二次收到 6 个姿态，但时间范围 `1794725385.8013613～1794725385.900862` 与源录制 `1794385612.958142～1794385672.946752` 不交叠，且 native_map 只有空 edge.txt，没有完整地图。finish 仍超时。没有给这些姿态擅自补时钟偏移，也没有生成替代地图。

## 5. 查看文件

- `rendered/methods_comparison.png`：总对照，包括 Voxel-SLAM 的失败说明。
- `rendered/imu_only.png`、`fast_lio2.png`、`glim_cpu.png`、`point_lio.png`：相同视角单图。
- `rendered/viewer.html`：自包含预览，默认 Point-LIO，菜单切换三套算法及 IMU 基线。
- 同名 PLY：完整统一重建点云；NPZ 额外保留源会话、帧及点序号。
- 各方法目录中的 `run.json`、参数 YAML/JSON、trajectory、日志：实际运行记录。未生成地图的试验也保留。

## 6. 验证与限制

新增输入读取器 SYNTHETIC C++ 检查通过，覆盖具名 float32 字段、秒时间保持、缺 time 字段拒绝。相关 Python 场景/时间读入测试 **8 passed**，额外测试时间倒退拒绝和重复发布时刻处理。渲染以相同源点和相同显示规则完成，浏览器检查结果另见 `viewer_validation.json`。

输入、源码、配置与结果哈希见最终 manifest。原始 ZIP、此前的原图和地图未覆盖。未运行任何新的后台传感器采集；最终检查无残留 SLAM 进程。所有运行只作离线诊断：输入时钟、陀螺单位、安装旋转/杆臂和可观测性没有因此通过。GLIM 的图输出不能证明每个回环都正确，Voxel-SLAM 未完成全局优化。

复现入口：`tools/lio/prepare_na70_comparison_bag.py`、`run_na70_comparison_frontends.py`、`build_na70_comparison_ports.sh`、`run_na70_comparison_port.py`、`run_na70_fast035.sh`、`tools/render_na70_method_comparison.py`；完整参数在各 `run.json`。脚本默认不覆盖已有方法运行目录；重新试验应使用新输出目录。
