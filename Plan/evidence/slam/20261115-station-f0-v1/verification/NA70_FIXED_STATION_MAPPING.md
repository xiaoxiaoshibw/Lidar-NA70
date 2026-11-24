# NA70 固定站位多会话重建：复跑与查看

2026-11-15。正式默认是用户原算法的 B1 最小修复版。原 `build_lidar_slam.py` 只读保留。CLI/API 共用 `backend.mapping.run_fixed_station()` → `station_baseline.run_baseline()`；旧 `fixed_sensor` 仍是 identity 静态融合。

这批输入标为 `PCAP_ADAPTED_BASELINE / PLY_EQUIVALENCE_UNVERIFIED / PACKET_APPROXIMATION`。同一站位及刚性安装是用户提供的场景信息；yaw旋转轴、完整外参、杆臂与硬件时间同步没有实测确认。全部结果为内部几何诊断，绝对精度 `NOT_EVALUATED`。

## 正式持久任务

工作目录 `D:\Code\radar`，PowerShell。以下复用已有导入记录，不复制录制；`--output` 必须是尚不存在的新目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& '.\web\.venv\Scripts\python.exe' 'tools\run_na70_fixed_station_job.py' `
  --store 'Plan\evidence\slam\20261115-station-r2-api-small-v1\store' `
  --sessions-json 'Plan\evidence\slam\20261115-station-r2-api-small-v1\sessions.json' `
  --output 'Plan\evidence\slam\station-production-rerun-NEW'
```

省略 `--max-frames` 处理完整四段；加 `--max-frames 10` 跑小片段。`--sessions 1/3/4` 控制正中、前三段或四段。第一次使用全新 store 时省略 `--sessions-json`，从默认录制目录建立字节相同 hardlink，再调用正式 Store.index；PCAP/事件/IMU 原件不改动。不要在已有任务运行期间另启同一 store；该系统会把上次遗留 running 任务标记为中断。

等价核对是独立工具 `tools/validate_na70_station_api.py`。其中 `--experiment fixed` 只用于诊断：重放一次实际 RANSAC 输出并断言 near 输入完全一致，不是生产模式。正常 CLI 没有重放选项。相同种子不能保证本机 Open3D RANSAC 每次返回同一平面。

## WebUI 查看本轮完整正式结果

```powershell
$env:NA70_DATA_DIR='D:\Code\radar\Plan\evidence\slam\20261115-station-r2-api-small-v1\store'
& '.\web\.venv\Scripts\python.exe' -m uvicorn backend.app:app `
  --app-dir web --host 127.0.0.1 --port 8766
```

打开 `http://127.0.0.1:8766/`，选择正中 `20261111-162048-547700.pcap`，在“选择建图结果”选择 `d93fcb20` 开头的完整任务，再点 MAP。界面显示固定站位多会话和实际 IMU/回环状态；ODOMETRY 对此模式禁用，四段之间没有虚构连续运动。

HTTP 地图是 0.5m 体素质心显示层。源点等价结果在首 capture `ce85ea7e-1f49-4aa8-b682-22ef4309d516/mapping/d93fcb20-5695-44a7-be4e-a8b4797820fb/station/full_resolution.npz`。逐点变换链、原始强度、float64包时间和 session/frame/packet/point 引用保留在 `station/chain/`；仅一份 session 矩阵不能复算 raw 点。

## 研究基线与增强

```powershell
& '.\web\.venv\Scripts\python.exe' 'tools\run_na70_station_mapping.py' `
  --variant B1 --sessions 4 --output 'Plan\evidence\slam\station-B1-NEW'

& '.\web\.venv\Scripts\python.exe' 'tools\run_na70_station_enhancements.py' `
  --baseline 'Plan\evidence\slam\20261115-station-r1-four-b1-v1' `
  --r2-validation 'Plan\evidence\slam\20261115-station-r2-api-small-v1\validation.json' `
  --output 'Plan\evidence\slam\station-enhancements-NEW'

& '.\web\.venv\Scripts\python.exe' 'tools\finalize_na70_station_evidence.py' `
  --baseline 'Plan\evidence\slam\20261115-station-r1-four-b1-v1' `
  --enhancements 'Plan\evidence\slam\20261115-station-enhancements-v1' `
  --output 'Plan\evidence\slam\station-review-NEW'
```

第一条是受控离线研究基线，B0保留已知地面索引缺陷，只供诊断。正式任务使用前节 CLI。增强默认不进入生产；E1只组织/筛选，E2a保留固定尺度关闭对照，E2b先验进入求解，E3只有独立双向验证及可观测性通过的边才入图。validation未改善或图断开均回退；本轮多尺度、约束和联合图没有获采用。

## 证据入口与验证

- `Plan/evidence/slam/20261115-station-f0-v1/REPORT.md`：统一交付报告；`viewer.html` 是自包含离线3D查看器，`review-evidence.zip` 是统一评价/配置/源码/预览包。
- `20261115-station-r1-four-b0-v1/`、`20261115-station-r1-four-b1-v1/`：调平前地图、原生PLY/PCD、块、来源链、全部航向候选/ICP轮次及完整证据ZIP。
- `20261115-station-r2-api-small-v1/validation.json`、`20261115-station-r2-api-full-v1/validation.json`：实际API等价、导出、重启恢复；完整正式证据包在上述任务的 `export/mapping-evidence.zip`。
- `20261115-station-enhancements-v1/`：217/110/46/12个子图、各层尺度/法向/来源、全部拒绝候选、杆臂/先验敏感性、66条图边及回退。
- `20261115-station-final-tests.log`：本轮39项关键测试通过。SYNTHETIC 软件验证不等于现场精度验收。

```powershell
$env:PYTHONPATH='web;packages/na70_core'
& '.\web\.venv\Scripts\python.exe' -m pytest `
  web/tests/test_station_baseline.py web/tests/test_station_inputs.py `
  web/tests/test_station_enhancements.py web/tests/test_station_constraints.py `
  web/tests/test_station_evaluation.py web/tests/test_station_mapping.py `
  web/tests/test_mapping_api.py -q
```

地图预览使用同一 B1 固定调平/显示变换和源点预算；B0/B1的调平前图相同，所以统一视图重合，原错误调平结果在B0目录独立保留。世界区域留出依据估计B1坐标，未经过语义审核；建筑/看台真实边缘厚度、物理地面、可靠复访、绝对精度、最终阈值、Jetson与实时性能均未验收。
