# R2 正式 API 小输入数值与持久化验证

本目录是 Windows 本机对四段真实 PCAP 各前 50 帧的正式 API 实跑证据。输入为 `PCAP_ADAPTED_BASELINE / PLY_EQUIVALENCE_UNVERIFIED`，每包 200 点共享包时刻仍为 `PACKET_APPROXIMATION`。没有公网监听；使用 FastAPI TestClient 调用正式 `/api/mapping/jobs` 路由。

## 已运行及门禁

参考为 `../20261115-station-r1-small-b1-v1/` 的冻结 B1：1,103,210 个输出源点。开跑前将逐坐标绝对容差 `5e-5 m`、姿态矩阵逐元素绝对容差 `1e-8`、接受/拒绝完全一致写入 `run.json`。

| 实验 | 正式 job | 坐标最大差 | 姿态矩阵最大差 | ICP 决策 | 结果 |
|---|---|---:|---:|---|---|
| fresh，真实重新拟合地面 | `ed319802-0a51-40d1-afac-b31e1b3af3a8` | 0 m | 2.2426505097428162e-14 | 完全一致 | PASSED |
| fixed，重放已观测 RANSAC 输出 | `12fb43e3-e62d-4c74-85c0-c24cf43651d7` | 0 m | 2.1260770921571748e-14 | 完全一致 | PASSED |

fixed 实验只在验证脚本内替换 `fit_ground_plane`，先逐元素严格断言当前 near 输入与冻结 `ground_fit.npz` 完全相等，再返回已观测 plane/inliers。生产配置没有重放入口。这个实验验证其余数值链与正式入口的等价性，不构成新的地面测量。fresh 这一次的拟合结果也与参考相同；此前独立重复拟合出现的非确定性失败证据仍保留，不能据本次成功消除该风险。

两个任务均实际导出证据 ZIP，并在关闭原 Store 后创建新 Store 验证：恢复状态均为 `ready`，地图 API 均为 HTTP 200。完整点保存在各任务的 `station/full_resolution.npz`，包含 intensity、time_s 和 session_index；逐点原始输入和变换链保存在 `station/chain/`。现有 `map.ply` / `map.pcd` / `map_chunks` 是另行注明的质心显示层，不作为数值等价的比较点。

机器可读门禁为 `validation.json`：`frozen_solver_equivalence.passed=true`、`fresh_solver_equivalence.passed=true`、`engineering_ready=true`。本结论仅覆盖冻结小输入和工程持久化。绝对精度、完整 SLAM、Jetson 性能保持未评估。

## 命令、输入与工程测试

```powershell
.\web\.venv\Scripts\python.exe tools\validate_na70_station_api.py `
  --output Plan\evidence\slam\20261115-station-r2-api-small-v1 `
  --reference Plan\evidence\slam\20261115-station-r1-small-b1-v1 `
  --max-frames 50
```

复跑必须使用新的 `--output` 目录。四份已导入 capture 是原 PCAP 的同盘硬链接，由生产 `Store.index` 解码索引；未生成第二份独立录制副本。API 同时核对原目录 PCAP 与导入 capture 的 SHA-256，`sessions.json` 保存映射。`source/`、`source_manifest.json`、`run.json` 保存执行源码、哈希、依赖版本、线程设置及完整命令。

`engineering_tests.json` 保存本轮 SYNTHETIC 工程测试命令和结果：新旧 API 合计 18 passed（125.29 s），最后 API 参数处理调整后专门重跑新测试 3 passed（5.14 s）。两次均有 2 条依赖弃用警告。覆盖来源错配、非法参数、多来源顺序、真实 claims 字段、完整点来源、证据导出、重启恢复以及失败/取消不发布就绪地图。软件测试不代表现场地图精度达标。
