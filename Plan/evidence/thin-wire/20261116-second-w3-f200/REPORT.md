# W3 离线运行报告

PCAP：lidar.pcap（SHA-256 194578552435c029…，295 帧）
end_frame=200，请求时长=5.0s；实际 window=5000 packets，quality=ok。
ROI=(26.0, 32.0, -12.0, -1.0, 8.0, 12.0)（sensor frame，单位米）
状态：**UNKNOWN**（geometry=None）
首个阻断阶段：finite_support，拒绝原因：LATERAL_SPREAD

## 阶段执行记录（顺序与 counts 见 stages.jsonl/candidate.json）
- decode: completed
- time_quality: completed
- direction_quality: completed
- motion_gate: skipped
- window_quality: completed
- valid_return: completed
- roi_or_proposal: completed
- proposals_outcomes: completed
- finite_support: rejected

本次运行只反映算法在给定 ROI 与时长下的行为，**不能解释为已识别高压线**。真实身份仍需 independent reviewed truth。
