# 原始固定站位算法：复现前审查与方法调研

日期：2026-11-15。状态：`REVIEW_COMPLETE / BASELINE_NOT_RUN / ENHANCEMENTS_NOT_RUN`。

用户选择以 `build_lidar_slam.py` 为主，先复现，再逐项验证补强。本轮完成源码、当前输入、正式任务入口和官方资料审查，保存一个最小合成索引检查；没有修改原算法，没有运行新的地图重建，没有安装依赖。执行入口更新为[固定点升级计划](../../../NA70_固定点几何配准与SLAM升级计划_20261115.md)。

## 1. 审查对象与环境

- 原始源码：[`build_lidar_slam.py`](../../../../build_lidar_slam.py)，SHA-256 `062cb8c6231fbd1445ed206b37fbf3e7112275620a4fd4f888372358d8e05834`。
- 输入归档：`radar_capture_data/20261111-162652-675200数据.zip`；当前四段解压副本为 `radar_capture_data/step_scan_20261111_extracted/<session_id>/`。
- 相关实现：`web/backend/decoder.py`、`mapping.py`、`mapping_jobs.py`、`registration_se2.py`、`turntable.py`、`turntable_jobs.py`，及同日停留段、完整四元数和第三方实跑报告。
- Windows 本机 Python 3.12.10，NumPy 2.5.3、SciPy 1.17.1、Open3D 0.20.0、Matplotlib 3.11.2、pytest 9.1.1；以当前 venv 的包元数据读取，未升级环境。
- 工作区已有多份未提交改动。本轮只新增审查证据、更新相关计划/调研记录；不覆盖已有地图、录制、源码或第三方失败记录。

## 2. 原脚本实际具备的能力

行号以本次封存哈希对应源码为准。

| 源码位置 | 已确认行为 | 对复现的影响 |
|---|---|---|
| `45–55,136–156` | 按固定记录结构读取 binary little endian PLY，字段 `x/y/z/i/d/r/t` 为 float32，`f` 为 uint16；未逐项核验 PLY 头字段 | 不能仅凭读入成功认定坐标/时间正确；需要字段、记录长度及来源抽查 |
| `172–181,192–226` | 仅读 Euler yaw；0.25 秒网格、中值平滑速率、默认 0.25°/s、至少 0.75 秒的静止 run 压为 yaw 中位数 | 原基线没有完整四元数或安装外参变换；不要把已有四元数重建直接当原算法 |
| `229–294` | 按正中→左→右→往返排序；`t_abs=PLY.t+lidar_started`；以正中稳定 yaw 中位数定零点；逐点绕 PLY Z 旋转 | 输入目录、时间原点、yaw 轴/正负号和参考 yaw 必须明确 |
| `323–415` | 1 秒窗；普通会话 ±10°、往返 ±25°；0.5°粗搜+0.1°细搜；以 1 m 内命中率及最近邻中位数排序；会话结束后加入增长目标图 | 保留窗口、评分、随机采样及会话顺序；增长目标图有顺序依赖 |
| `424–481` | 固定 0.5 m 体素，1.2/0.7 m 两级对应距离；点到面 ICP、Tukey `k=0.5`、法向半径 2 m、每级最多80次 | 已有鲁棒损失；当前“多尺度”是对应门限收紧，体素/法向尺度没有逐级变化 |
| `459–481` | 全 SE(3) 求解后按 fitness≥0.10、单轮 yaw<5°、单轮平移<1.5 m 接受；仅保存最后一轮统计 | 是事后门控；没有求解内固定站位先验、roll/pitch或累计位移控制，也没有完整拒绝记录 |
| `432–481` | 固定正中，依次将其余会话与其他会话合集匹配，两轮更新 | 不能写成同时优化全部边的位姿图 |
| `546–574` | 中位数/RMSE 只统计 0.02–3 m 的距离，重叠率另报；单向比较 | 是截断内部诊断，不是独立地图误差；必须另报全点分母及被截掉比例 |
| `1076–1077` | 默认距离 2–300 m | 不能静默改为此前重建的7.4–350 m，否则输入和远场覆盖均变化 |

### 已确认的地面索引错误

`estimate_ground()` 在491行从 `sample` 筛出 `near`，493–497行还可能对 `near` 再抽样；499行 RANSAC 的 `inliers` 属于最终的 `near`。530–531行却对 `sample` 旋转后使用该索引，可能选到错误点，即使索引未越界也会算错地面高度。

最小修复候选是把 `transformed = sample @ rotation.T` 改成 `transformed = near @ rotation.T`，确保与 RANSAC 的输入为同一份最终数组。本轮仅在内存 AST 中验证该候选，原脚本保持不变。

[`check_review.py`](check_review.py) 抽取真实原函数，mock RANSAC 返回 `near` 上三个 `z=-2` 的平面内点；在 `sample` 前部放入两个会被水平距离条件排除的点，其 z 为99、100。结果如下，均为 **SYNTHETIC**：

| 版本 | 算出的地面 z | 平移 tz |
|---|---:|---:|
| 原函数 | 99 m | -99 m |
| 仅在内存中修正索引所属数组 | -2 m | +2 m |

该检查证明索引混用和最小候选修复的行为，不证明真实点云的主导平面就是地面，也不证明现场地面估计精度。

### 输出变换目前不能独立复算地图

- 293行已将逐点 IMU yaw 写入 `session.points`，386行又写入逐点粗航向修正；1149行导出的 `world_from_session` 只含之后的 ICP 与全局地面变换。不能用这个矩阵直接变换原 PLY 并期待得到最终地图。
- 实际零航向为290行正中稳定 yaw 中位数，轨迹943–947行却减去正中 `lidar_started` 时刻的原始 yaw 插值。轨迹记录和实际变换不同。
- 复现应保留点云算法，补写实际参考 yaw、逐窗/逐点修正、各变换的作用域及来源引用；轨迹记录修正需单列差异，不能伪称原版输出已自洽。

## 3. 当前输入核对

原 ZIP 实际48项，0个 PLY；当前 `radar_capture_data/` 下也未找到可作为该原脚本输入的 PLY。默认 `--project-root` 指向的旧绝对路径当前不存在。仓库文本搜索只找到该脚本自身的 `RAW_DTYPE/点云_PLY` 读取约定，尚未找到对应 PLY 生成器。此搜索范围不等于用户所有磁盘。

| 会话 ID | 标签 | 当前 PCAP 字节数 |
|---|---|---:|
| 20261111-162048-547700 | 正中 | 88,141,680 |
| 20261111-162216-840500 | 左 | 88,168,104 |
| 20261111-162335-049400 | 右 | 88,160,764 |
| 20261111-162652-675200 | 左到右到左 | 88,104,980 |

四段 `raw/lidar.pcap`、`imu_frames.jsonl`、`events.jsonl` 和 `manifest.json` 均存在。本轮检查验证了存在性、大小和 ZIP 成员，并经唯一 `decoder.scan_pcap` 实际读取四段完整包索引；没有重新计算全部输入内容哈希。此前逐文件哈希核对记录保留在同日停留段报告的 `inputs.json`，正式复现时仍需冻结输入哈希。

可直接推进的路径是复用唯一 `backend.decoder` 生成算法需要的数组，保留 `(session, frame, packet, point)` 来源。没有原 PLY/生成器等价证据时，标签应为 `PCAP_ADAPTED_BASELINE / PLY_EQUIVALENCE_UNVERIFIED`。不能为凑字段而编造 `d/r/f` 的原含义；当前算法只使用 XYZ、强度和 t，可以用有来源的内部数组适配，避免伪造原文件。

时间合同仍需对照：PLY 的 t 原点、`lidar_started` 事件、首个 PCAP 接收时刻与 IMU 覆盖。现有包内200点共用包时间是 `PACKET_APPROXIMATION`；此前停留工具按帧起始时刻插值又是另一口径。二者均不是实测逐点时间。原脚本的范围外端点保持、静止判据也不是已证明正确的现场行为，任何新增拒绝规则应作为显式变化记录。

### 本轮实读包时间结果

PCAP首末时刻取正式解码器 `packet_capture_times` 首尾，事件取 `lidar_started.t_unix`，IMU按原行序读取；四段IMU均无时间倒退。这些是**真实输入的时间统计**，与前节合成地面用例分开解释：

| 会话 | 首PCAP包−启动事件 (ms) | IMU首−PCAP首 (ms) | IMU末−PCAP末 (ms) | IMU覆盖外包数：前/后 |
|---|---:|---:|---:|---:|
| 正中 | +0.000477 | +0.999928 | -40.935993 | 1 / 35 |
| 左 | -0.000238 | +4.997969 | -47.205925 | 6 / 33 |
| 右 | 0.000000 | +3.000021 | -24.235964 | 3 / 21 |
| 往返 | +0.998974 | +3.000021 | -22.289991 | 4 / 18 |

前三段事件与首包在微秒量化/浮点精度内重合，往返首包晚约0.999ms。PCAP适配可以明确定义 `t_relative=packet_capture_time-lidar_started`，但这不能证明缺失PLY采用同一零点；若改为首包归零再加事件，往返会引入约-0.999ms偏移。左段有约-0.24微秒的首相对时间，不可静默截零，需记录原1秒窗对t<0边界的排除行为。覆盖外数量是包数，不能冒充回波点数。原版端点保持和增强版拒绝覆盖外点须分别记录。原始UNIX时刻、包/帧数和IMU不同主机时刻数量见 `review_checks.json`。

## 4. 正式工程接入审查

1. `mapping.py:347–480` 的正式点到面实现是单尺度 SE(3) 最小二乘与距离裁剪，没有原脚本的 Tukey 核。直接换成该求解器会破坏忠实复现。
2. `registration_se2.py:224` 有 SE(2)、Huber 和弱方向处理候选；GICP/NDT 有分辨率层级，point-to-plane没有完整多尺度。它没有接入正式 mapping job。`mapping.yaml` 中 `motion_model=se2` 主要用于配置校验，不能据此认定实际求解已受 SE(2) 约束。
3. `turntable.py:192` 的 `T_map_axis @ Rz(yaw) @ T_axis_lidar` 可复用转轴偏心表达；`:220` 的受约束微调为 yaw/tx/ty 截尾最近邻优化，不是多尺度点到面 ICP。
4. `app.py:303` 的正式 `/api/mapping/jobs` 目前接受单个 `capture_id`，`MappingJobs` 也是单采集 registry。多输入模式可参考 `app.py:338` 与 `turntable_jobs.py:56`，增强仍进入共享 mapping 核心。
5. `mapping.py:714` 的 `fixed_sensor` 模式为真正静止场景 identity 融合，不可静默改成旋转采集。
6. `mapping_jobs.py:379,471–472` 的 `imu_used/loop_closure_used` 目前写死 false；轨迹 CSV 缺多会话来源。必须让这些声明来自实际执行 report，并持久化候选、拒绝、图边和优化前后结果。
7. Open3D 当前安装0.20.0，但不在 `web/requirements.in/requirements.lock` 中。正式化前应记录/锁定复现所用版本，不用最新环境重跑后称旧结果可复现。

本轮用户明确要求原算法先复现，因此计划把封存脚本的复跑限定为受控离线研究基线。通过数值等价门后，正式产品与增强收敛到 `backend.mapping` + mapping job，CLI 只调用同一核心。这不需要另开第二套活跃 ICP 或恢复历史移动里程计主线。

## 5. 官方资料复核与适用边界

访问日期均为2026-11-15。来源支持的是方法/接口，不是本批 NA70 效果。

| 来源 | 确认内容 | 本轮采用范围 |
|---|---|---|
| [FAST-LIO 官方 README](https://github.com/hku-mars/FAST_LIO/blob/main/README.md) | FAST-LIO2 可直接用原始点 scan-to-map，列出多种旋转/固态雷达；强调时间同步和每点时间 | 借鉴直接几何匹配，不在本批先引入完整紧耦合移动估计器；不能把支持 Livox 说成已支持 NA70 |
| [GLIM 官方参数](https://koide3.github.io/glim/parameters.html)与[源码文档](https://github.com/koide3/glim/blob/master/docs/parameters.md) | 分子图及全局优化，支持基于重叠建立配准误差因子 | 借鉴多子图一致性及联合优化；往返朝向相近本身不是可接受图边 |
| [Open3D multiway registration](https://www.open3d.org/docs/release/tutorial/pipelines/multiway_registration.html) | 节点、相对变换边、信息矩阵、uncertain边和全局优化 | 可作小规模普通位姿图诊断；本批相邻节点也可能低重叠，不照抄“相邻即可靠边” |
| [Open3D robust kernels](https://www.open3d.org/docs/release/tutorial/pipelines/robust_kernels.html) | 点到面可用Tukey等核；核尺度与噪声相关 | 原代码已用Tukey；后续只单列核尺度/替换消融，不重复宣称新增鲁棒能力 |
| [Open3D全局优化选项](https://www.open3d.org/docs/latest/python_api/open3d.pipelines.registration.GlobalOptimizationOption.html) | reference_node固定参考，选项含对应距离、坏边裁剪、回环偏好 | 官方接口及本机0.20.0签名未提供直接的逐节点固定站位/杆臂一元先验；固定参考不等于约束每个传感器原点 |
| [SciPy 1.17.1 least_squares](https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.optimize.least_squares.html) | 有界非线性最小二乘、残差权重、鲁棒损失 | 对少量子图，优先评估以现有SciPy表达几何边+姿态/站位先验；这是工程候选，尚未实现 |

基于上述资料的工程判断：不为本次静态多视角复现再移植完整 FAST-LIO/GLIM；先沿用原 Open3D ICP。增强图若要在求解中保留站位先验，需明确定义先验残差/约束求解，不能仅把 Open3D `reference_node=0` 称为“固定站位图优化”。SciPy 是已有通用求解器，仍需实现并验证本项目的因子/尺度/雅可比；它不是现成 NA70 SLAM 后端。

## 6. 验证命令与本轮状态

从 `D:/Code/radar` 在 PowerShell 运行：

```powershell
& '.\web\.venv\Scripts\python.exe' 'Plan\evidence\slam\20261115-original-baseline-review\check_review.py'
```

实际退出码0。结构化输出保存于 [`review_checks.json`](review_checks.json)。该脚本核验源码哈希、复现地面索引错误并验证内存候选、读取环境/输入存在性及四段正式包索引；不运行原脚本 main、不写原始数据、不建图。没有将已有历史测试数字当作本轮重跑结果。

已完成：源码审查、输入缺口识别、官方资料复核、最小合成检查、分期计划修订。尚未完成：原 PLY 输入溯源/等价性、忠实重建、生产 bug修复、数值等价接入、任何新增强或实地精度验收。参考截图没有原地图/轨迹/控制点，当前可计划验证的是复现及相同输入下内部几何一致性，绝对精度保持 `NOT_EVALUATED`。
