# 固定站位复现 R0：输入、坐标和时间合同

2026-11-15，Windows 本机真实四段录制。状态：`R0_INPUT_CONTRACT_COMPLETE / PCAP_ADAPTED_BASELINE / PLY_EQUIVALENCE_UNVERIFIED`。

使用唯一 `backend.decoder` 完整扫描与解码四段 PCAP，核验原采集 manifest 的每个文件内容哈希。原始脚本 SHA-256 仍为 `062cb8c6231fbd1445ed206b37fbf3e7112275620a4fd4f888372358d8e05834`，未改原脚本。输入 ZIP 48 项且无 PLY；仓库中未找到原 PLY 生成器，此范围不代表搜索全部磁盘。

| 会话 | 原始射线 | 原版 2–300 m 内点 | IMU 覆盖外包（前/后） | IMU 覆盖外有效点（前/后） |
|---|---:|---:|---:|---:|
| 正中 | 12,008,400 | 3,075,127 | 1 / 35 | 0 / 2,350 |
| 左 | 12,012,000 | 3,886,939 | 6 / 33 | 169 / 2,385 |
| 右 | 12,011,000 | 2,893,679 | 3 / 21 | 49 / 675 |
| 左到右到左 | 12,003,400 | 3,299,649 | 4 / 18 | 0 / 934 |

共 13,155,394 个范围内点。PCAP 和 IMU 原序均无时间倒退；重复时刻大量存在且已统计。左会话头两个包相对启动事件约 -0.238 µs，均无 2–300 m 范围内点，因此本批有效点没有因负相对时间落出原 1 秒窗口；未截零。往返首包晚于事件 0.998974 ms，未改用首包归零。float32 相对时间最大量化误差四段均为 1.907349 µs。

时间采用 `relative = packet_capture_time_unix - lidar_started_event_unix`，原 float64 捕获时刻保留于 `time_absolute`。基线数值采用 `float64(float32(relative)) + same_start`；200 点共用包时间标为 `PACKET_APPROXIMATION`。IMU 处理完全沿用原顺序 unwrap、稳定排序、重复时刻平均；范围外插值端点保持，作为基线行为保留。

解码单位与工厂修正来自正式解码器及共享 `na70_core.geometry`：距离码 ×0.016 m，pitch ×0.0258°，yaw ×0.0432°，默认正常安装，帧末工厂偏移用于整帧。原脚本旋转绕解码 Z 的数学正方向；正常安装解码的主光轴为 X。物理转轴和 IMU→LiDAR 安装关系没有实测，本轮保持原脚本数学行为，**不把绕 Z 当已验证物理 yaw 轴**。完整外参、杆臂、偏心和硬件同步均未验证。

每点保存 `session/frame/global_valid_packet/point_in_packet` 与帧内射线索引；强度和来源顺序保持。没有捏造原 PLY 的 d/r/f 字段，也没有制造 PLY 等价证据。

复跑（仓库根目录 PowerShell，输出目录必须不存在）：

```powershell
$env:PYTHONPATH='web;packages/na70_core'
& '.\web\.venv\Scripts\python.exe' -m backend.station_inputs --root 'radar_capture_data\step_scan_20261111_extracted' --out 'Plan\evidence\slam\20261115-station-r0-new'
& '.\web\.venv\Scripts\python.exe' -m pytest web/tests/test_station_inputs.py -q
```

本次实际 4.678 s，进程峰值常驻内存 491.23 MiB（Windows `peak_wset`，离线命令进程，非服务/单会话峰值）。2 个输入/时间/来源/非法输入测试通过，测试标记 `SYNTHETIC`，不代表现场地图精度。详细原始时间索引、哈希、工厂角及计数见 `input_contract.json` 和逐会话 JSON；命令、依赖、资源口径见 `run.json`。

此前 `r0-v1`、`r0-v2` 保留。v2 尝试复用正在并行改动的 mapping 模块内存计数器，导入未完成而记录 null 与原因；v3 用已安装 psutil 获取同一 Windows OS 计数器。输入数值与点数未变化。绝对精度保持 `NOT_EVALUATED`。
