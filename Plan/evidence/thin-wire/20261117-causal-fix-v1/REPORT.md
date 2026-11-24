# 因果回放修复与跟踪演示

REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED。固定雷达第9段及第1段无绳留出背景；候选不等于经确认绳体，不测现场实时性能。

## 修复

1. 跟踪器记载最后一次直接拟合帧。超过10帧不接受当前历史身份继续 TRACKING，改走 LOST/REACQUIRED 搜索；历史补拟合不重置该帧或漏测计数。10帧为开发参数，不是独立验收阈值；重新关联只是算法状态，尚未证明身份正确。原结果全部保留。
2. 第1段用于建立背景的前300帧不再显示为因果评测；新运行从第300帧起，检测窗及背景学习也不得读取先前训练帧。仍然只是一段同机位背景，不是独立场景。
3. 播放要等对应帧的点云和跟踪响应完成（或明确失败）后才推进。浏览器测试将跟踪请求额外延迟700ms，仍可显示对应帧的候选状态，未发生连续跳帧取消造成的无结果。

## 两种窗口

相同参数，仅检测窗与历史窗分别固定为5和10帧，每5帧更新；参见各 tracks.json。第9段5帧93次更新：1 ACQUIRED、59 TRACKING、10历史、11预测、3 LOST、5 REACQUIRED、3 BOOTSTRAP、1 NO_TARGET；10帧93次更新：1 ACQUIRED、40 TRACKING、1历史、30预测、5 LOST、13 REACQUIRED、3 BOOTSTRAP。状态不能称识别率，人工/背景误关联无独立真值；相邻窗有重叠。第1段300–595共60次更新，两个窗口均3 BOOTSTRAP、57 NO_TARGET。

5帧第340帧LOST，345帧REACQUIRED、候选中心距48.84m；10帧第100帧75.04m。网页播放检查含两种帧数、配平与慢请求，详见 browser-v2.log、browser-5.png、browser-10.png。位于本机 127.0.0.1:8767；8766既有监听保留。浏览器播放为离线预计算结果，当前现场/Jetson实时未实现，轨迹结果基于既有方向和背景先验，历史拟合仍可能影响关联速度。候选点身份、端点覆盖及误关联未知。

## 验证与边界

Windows项目虚拟环境，pytest tests/test_rope_demo_api.py tests/test_rope_live_static_map.py -q：6 passed；前端生产构建通过；audit_replay.py 对真实两档结果检查超过10帧无直接拟合时不能未经REACQUIRED恢复 TRACKING、背景不早于300帧，结果在 invariant-results.json。浏览器结果 browser-v2.log 无页面异常。初次浏览器测试因尚未载入帧数滑条最大值为0而失败，保留 browser.log；后续等待加载后通过。track-centres.png 的中文字体有缺字警告，不影响JSON。来源/配置哈希、复现命令见 manifest.json；输出包含逐窗状态，未知和失败保留。地面未经标定、候选身份与实际距离精度均未验证。
