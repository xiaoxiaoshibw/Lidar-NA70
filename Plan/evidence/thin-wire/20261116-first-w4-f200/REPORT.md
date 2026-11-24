# W4 全场提案离线运行报告（NOT_EVALUATED）

PCAP:lidar.pcap end_frame=200 duration=5.0 s; window quality=ok（5000 packets）
config_sha256 3d575987e91813b1… max_components=16
状态：NO_CURRENT_MEASUREMENT；首个阻断阶段：roi_or_proposal；拒绝原因：NO_PROPOSAL

Full-FOV proposals are UNKNOWN_LINE evidence only; HV-line identity does not follow from a geometric line fit.

## stage trace（顺序与 counts 详 stages.jsonl）
- decode: completed
- time_quality: completed
- direction_quality: completed
- motion_gate: skipped
- window_quality: completed
- valid_return: completed
- roi_or_proposal: completed
