# NA70 实时点云与无先验细线追踪原型

此工具监听 NA70 UDP 2368（1410 字节包，每 100 包组成一帧），使用唯一正式几何变换 `na70_core.geometry.points_from_codes`，并通过双线程架构驱动统一核心 `na70_core.wire.PlaygroundWireEngine`：

1. **接收线程**：解码 UDP 2368 帧写入有界 30 帧显示环缓存，并推入有界追踪队列；
2. **追踪线程**：按因果顺序执行体素背景减除、候选地面质量、无先验前景提议、持线人剥离与限龄 10 帧因果速度滤波跟踪器。

## 安全与绑定边界

- HTTP 服务仅绑定 `127.0.0.1:8795`（禁止公网/无认证对外暴露）；
- UDP 默认绑定 `127.0.0.1:2368`（本机回环联调）；部署至 Jetson 连接真实雷达网口时，请显式传入 `--udp-host 0.0.0.0` 并通过 SSH 端口转发访问 HTTP。

## Windows 本机 PCAP → UDP 2368 闭环回放压测

```powershell
# 终端 1：启动实时追踪服务（支持可选空场预建背景或开场自学习）
D:\Code\radar\web\.venv\Scripts\python.exe D:\Code\radar\tools\na70_live_web\server.py --seed-bg-pcap D:\Code\radar\radar_capture_data\20261116\20261116-141154-803200\raw\lidar.pcap

# 终端 2：以 1.0x 实时速率回放第 9 段真实 PCAP 至 127.0.0.1:2368
D:\Code\radar\web\.venv\Scripts\python.exe D:\Code\radar\tools\replay_pcap_to_udp.py D:\Code\radar\radar_capture_data\20261116\20261116-142124-303700跑动\raw\lidar.pcap --rate 1.0
```

随后在浏览器打开 `http://127.0.0.1:8795/`，即可实时查看点云、实测线身（青/红实线框）、预测外推（黄/绿虚线）、持线人标记（橙球），并可点击“开场学习背景 / 重置背景”重新学习背景。

> 本机回放验证标注为 **`WINDOWS_UDP_LOOPBACK_DIAGNOSTIC`**，结果身份与现场实时性能保持 **`NOT_EVALUATED`**，不替代 Jetson Orin Nano / ROS2 Humble 真机验收。

## Jetson Orin Nano 部署与延迟测量

```sh
cd ~/na70-live-web
python3 server.py --udp-host 0.0.0.0 --udp-port 2368 --http-host 127.0.0.1 --http-port 8795
```

在开发机运行 `ssh -N -L 127.0.0.1:8795:127.0.0.1:8795 jetson@192.168.31.168`，浏览器访问 `http://127.0.0.1:8795/`，并通过 `curl -s http://127.0.0.1:8795/api/tracker` 采样处理耗时与端到端延迟 P50/P95/P99。
