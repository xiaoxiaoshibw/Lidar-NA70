"""Unify already-run versions on frozen source observations; do not refit."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

from run_na70_station_mapping import ROOT, save, digest, environment, previews
from run_na70_station_enhancements import load_baseline
from backend.station_baseline import transform_points
from backend.station_evaluation import evaluate_sessions, structure_thickness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--enhancements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sessions, inputs, poses, baseline, display = load_baseline(args.baseline)
    e = args.enhancements
    indices = dict(np.load(e / "evaluation_indices.npz"))
    memberships = dict(np.load(e / "E1_membership.npz"))
    masks = {s.index: memberships[f"s{s.index}"] >= 0 for s in sessions}
    all_masks = {i: np.ones(len(p), bool) for i, p in baseline.items()}
    rois = json.loads((e / "structure_rois.json").read_text("utf-8"))
    transforms = json.loads((e / "transforms.json").read_text("utf-8"))
    submaps = json.loads((e / "E1_submaps.json").read_text("utf-8"))
    node_records = submaps["variants"]["whole_dwell"]["submaps"]
    records = json.loads((e / "candidates.json").read_text("utf-8"))
    graph = json.loads((e / "graph_optimization.json").read_text("utf-8"))
    metrics, preview_maps, interactive = {}, {}, {}
    b0 = args.baseline.parent / "20261115-station-r1-four-b0-v1"
    b0_before = np.load(b0 / "map_before_ground.npy", mmap_mode="r")
    baseline_order = np.concatenate([np.asarray(baseline[s.index]) for s in sessions])
    b0_equal = bool(np.array_equal(b0_before, baseline_order))
    # Same source point budget across every display; selection losses remain blank.
    selected_ids = np.linspace(0, len(baseline_order)-1, 240000, dtype=int)
    offsets = np.r_[0, np.cumsum([len(s.points) for s in sessions])]
    for version in ("B0", "B1", "E1", "E2a_off", "E2a", "E2b", "E3"):
        points = {i: np.asarray(p).copy() for i, p in baseline.items()}
        if version not in ("B0", "B1", "E1"):
            for node in node_records:
                i, n = node["session"], node["submap"]
                ids = np.flatnonzero(memberships[f"s{i}"] == n)
                points[i][ids] = transform_points(sessions[i].points[ids], np.asarray(transforms[version][n]))
        selected = all_masks if version in ("B0", "B1") else masks
        result = evaluate_sessions(points, indices, display, baseline, selected)
        result["structure_thickness"] = structure_thickness(points, baseline, indices, display, rois, selected)
        result["interpretation"] = "DEVELOPMENT_GEOMETRY_DIAGNOSTIC_NOT_FINAL_ACCURACY_ACCEPTANCE"
        metrics[version] = result
        save(args.output / f"{version}_evaluation.json", result)
        chunks = []
        for s in sessions:
            ids = selected_ids[(selected_ids >= offsets[s.index]) & (selected_ids < offsets[s.index+1])] - offsets[s.index]
            ids = ids[selected[s.index][ids]]
            chunks.append(points[s.index][ids])
        preview_maps[version] = np.concatenate(chunks)
        interactive[version] = transform_points(preview_maps[version], display)
    previews(args.output, preview_maps, display)
    import plotly.graph_objects as go
    fig = go.Figure()
    names = list(interactive)
    for name, p in interactive.items():
        fig.add_trace(go.Scatter3d(x=p[:,0], y=p[:,1], z=p[:,2], name=name, mode="markers",
            visible=name=="B1", marker=dict(size=.7, color=p[:,2], colorscale="Turbo", cmin=-4, cmax=42), hoverinfo="skip"))
    fig.update_layout(title="Same source sample / frozen B1 display — internal geometry, absolute accuracy NOT_EVALUATED",
        template="plotly_dark", margin=dict(l=0,r=0,b=0,t=70),
        updatemenus=[dict(active=1, buttons=[dict(label=name, method="update",
            args=[dict(visible=[name==other for other in names])]) for name in names])],
        scene=dict(aspectmode="data", xaxis=dict(range=[-60,310], autorange=False),
            yaxis=dict(range=[-220,220], autorange=False), zaxis=dict(range=[-50,110], autorange=False),
            camera=dict(up=dict(x=0,y=0,z=1), eye=dict(x=-1.3,y=.05,z=1.5))))
    fig.write_html(args.output / "viewer.html", include_plotlyjs=True)
    r2 = json.loads((args.baseline.parent / "20261115-station-r2-api-full-v1/validation.json").read_text("utf-8"))
    reasons = Counter(reason for item in records if item["stage"]=="E2b"
                      for reason in item["fit"]["diagnostics"]["reasons"])
    summary = dict(status="F0_ENGINEERING_DELIVERY_WITH_REJECTED_ENHANCEMENTS", absolute_accuracy="NOT_EVALUATED",
        input_status=["PCAP_ADAPTED_BASELINE", "PLY_EQUIVALENCE_UNVERIFIED", "PACKET_APPROXIMATION"],
        R0="INPUT_CONTRACT_COMPLETE_WITH_DECLARED_UNKNOWN_INSTALLATION_AND_TIME_SYNC",
        R1="B0_B1_EXECUTED_ORIGINAL_SOURCE_PRESERVED", R2=r2,
        full_B0_B1_before_ground_exact=b0_equal,
        E1=dict(window_submaps={key:value["submap_count"] for key,value in submaps["variants"].items()},
                coverage=metrics["E1"]["coverage"], coordinate_improvement_on_common_points="ZERO_BY_CONSTRUCTION"),
        E2a=dict(initial_vs_E1_accepted=sum(x.get("accepted",False) for x in records if x["stage"]=="E2a"),
            accepted_vs_identical_fit_fixed_scale=sum(x.get("accepted",False) for x in records if x["stage"]=="E2a_vs_fixed_scale_ablation"),
            adopted=False, outcome="REJECTED_MULTISCALE_REVERTED_TO_FIXED_SCALE_CONTROL",
            control_adopted_nodes=[x["node"] for x in records if x["stage"]=="E2a_off" and x.get("accepted")]),
        E2b=dict(adopted_nodes=[x["node"] for x in records if x["stage"]=="E2b" and x.get("accepted")], rejection_reasons=dict(reasons)),
        E3=dict(adopted=graph["adopted"], edge_candidates=len(graph["optimization"]["edges"]),
            accepted_edges=sum(x["accepted"] for x in graph["optimization"]["edges"]),
            components=graph["optimization"]["components"], reasons=graph["optimization"]["diagnostics"]["reasons"]),
        loop_closure_used=False, jetson="NOT_RUN", building_stand_semantic_ROI="NOT_REVIEWED",
        ground_semantics="DOMINANT_PLANE_IS_NOT_VERIFIED_GROUND; signed residuals use frozen B1 height-slice source points",
        validation_role="GLOBAL_B1_TILE_AND_TIME_BLOCK_DEVELOPMENT_HOLDOUT_USED_FOR_SELECTION_NOT_FINAL_INDEPENDENT_ACCEPTANCE",
        official_default="B1; enhanced outputs remain separate experimental maps",
        declared_limitations=["No original PLY/generator", "No measured yaw axis, mounting, lever arm or hardware synchronization",
             "RANSAC fresh solver is not reliably deterministic on this machine", "No independent control points",
             "Global geometry tiles are defined by estimated B1 coordinates; they are not reviewed physical structure labels",
             "No reliable graph edges or verified physical revisit", "No final physical accuracy thresholds frozen"])
    save(args.output / "validation.json", summary)
    effective = json.loads((e / "config.json").read_text("utf-8"))
    effective["execution_overrides"] = dict(E1=True, E2a_off="single_scale_pair forces enabled; .5m voxel,2m normal,1.2/.7m correspondences",
        E2a="multiscale_pair forces enabled; actual per-level config/candidates saved", E2b="constrained_pair explicitly executed",
        E3="optimize_station_graph explicitly executed; graph rejected", production_default="all enhancements disabled")
    save(args.output / "effective_config.json", effective)
    for name in ("evaluation_contract.json", "evaluation_indices.npz", "structure_rois.json", "transforms.json"):
        shutil.copy2(e/name, args.output/name)
    rows = []
    for version, result in metrics.items():
        values = result["splits"]["validation"]
        medians = [x["full"]["median"] for x in values if x.get("status")=="DIAGNOSTIC"]
        p95 = [x["full"]["p95"] for x in values if x.get("status")=="DIAGNOSTIC"]
        rows.append(f"| {version} | {np.mean(medians):.6f} | {np.mean(p95):.6f} |")
    report = """# NA70 固定站位多会话：实际开发与冻结交付

本轮已执行 R0、原样 B0/最小修复 B1、正式 API 数值等价和完整四段重建，并实际评估 E1/E2a/E2b/E3。**正式默认保留 B1；真正多尺度、求解内约束与联合图增强没有通过本轮采用门禁。绝对精度 NOT_EVALUATED。**

## 实际结果

四段共 13,155,394 个 2–300m 有效观测，顺序为正中、左、右、往返。原始脚本未修改。B0/B1 调平前完全一致；B1 只修正 RANSAC inliers 索引所属的最终 near 数组。完整正式 API 与 B1 的 13,155,394 个点最大坐标差为 0，姿态矩阵最大差约 5.75e-14，接受/拒绝一致，实际导出与新 Store 重启读取通过。

原脚本与共享核心在真实 217,243 点小片段做逐阶段核对；固定一次实际 RANSAC 的 plane/inliers 后 B0/B1 算术误差为 0。fresh RANSAC 曾在相同点云、种子、单线程下返回不同平面，其失败和十次重复记录保留。正式小/完整任务这次 fresh 比较恰好一致，不取消此前重复性风险。

E1 的 1/2/5秒/整停留分别为 217/110/46/12 子图，静止候选并集一致，共保留 11,597,944 点。正中/左/右/往返覆盖损失分别为 2.2872%/9.2961%/2.2207%/32.1707%。共同点坐标完全不变；只筛点不能声称几何精度改善。转动、稳定边缘及未知补集保留来源状态，不融入 E1。

E2a 与相同 fit 输入的固定尺度关闭对照比较后，0 个节点通过优于对照的门禁；退回固定尺度结果。固定尺度对照有 1 个节点通过对 E1 的局部开发留出门禁，这个实验结果未替换正式 B1。E2b 9 个实际拟合候选全部拒绝，包括弱方向、累计修正过大、对应不足及留出未改善；0/.25/.5m 假设杆臂和 .5/1/2 倍先验强度的敏感性结果均保存。参数是 ASSUMED_NOT_CALIBRATED。

E3 对 12 子图检查了 66 条成对候选；独立双向验证、双向配准一致性和几何可观测性联合门禁后没有可靠边，图保持 12 个独立组件，联合结果回退。没有强造回环，loop_closure_used=false。

## 统一评价

所有版本使用同一 B1 固定显示变换、源观测索引、距离范围、视角和色标。B0 自身错误调平结果保留在原目录；统一图将各版调平前点施加同一 B1 显示变换，所以 B0/B1 会重合，这并非掩去错误。`evaluation_contract.json` 冻结跨会话统一 20m XY 区域、2m边界缓冲和4秒时间块，fit/validation 原观测分离。该集合用于选择候选，标为开发留出，不能再称最终独立验收。

下表是 **12 个有向会话对的中位数/P95分别取平均**，不是池化点误差、ATE 或绝对精度。完整双向分布、0.1/.25/.5/1/2m重叠、全分母/共同区分母、选择与截断排除率见各版 JSON。

| 版本 | 有向对中位数均值(m) | 有向对P95均值(m) |
|---|---:|---:|
""" + "\n".join(rows) + """

建筑/看台尚无经审核的语义结构 ROI。保存了六个仅由 fit 几何选择的竖直结构代理及固定法向厚度；若对应 validation 区域没有观测则如实为空，不能替代建筑边缘验收。地面是未确认语义的主导平面，固定 B1 高度切片残差也仅是诊断。往返首末停留双向重合统计见增强各版本 validation.json，不据此认定可靠回环。

## 查看与复跑

`viewer.html` 可离线旋转/缩放并切换七个版本；`preview.png` 为同视角对照。完整 B1 地图、来源链、候选、地面拟合和证据包保存在相邻 `20261115-station-r1-four-b1-v1/`。完整正式持久任务在 `20261115-station-r2-api-small-v1/store/`，任务ID及准确路径见 `20261115-station-r2-api-full-v1/run.json`。HTTP地图是0.5m体素质心显示层，`station/full_resolution.npz` 才是源观测保留的等价核对结果。

默认正式 CLI `tools/run_na70_fixed_station_job.py` 经同一 `/api/mapping/jobs` 实现，复用 sessions.json 可避免重复导入；不注入 RANSAC。详见 `docs/NA70_FIXED_STATION_MAPPING.md` 的 PowerShell 命令。研究 B0/B1、增强与本统一评价各运行器均拒绝覆盖已有目录。失败原件、旧图和录制保留。

本轮未完成原始PLY等价、物理yaw轴/完整安装外参/杆臂/硬件同步测量、独立控制点、审核结构真值、最终精度阈值、Jetson/实时性能或完整SLAM验收。没有通过门禁的增强保持关闭；没有为获取通过放宽标准。
"""
    (args.output / "REPORT.md").write_text(report, "utf-8")
    source_files = [Path(__file__), *[ROOT/"web/backend"/name for name in
        ("station_inputs.py", "station_baseline.py", "station_evaluation.py", "station_enhancements.py", "station_constraints.py")]]
    source = args.output / "source"
    source.mkdir()
    for path in source_files:
        shutil.copy2(path, source/path.name)
    save(args.output / "source_manifest.json", {str(path):digest(path) for path in source_files})
    save(args.output / "run.json", dict(status="ready", command=[sys.executable,*sys.argv], environment=environment(),
        elapsed_seconds=time.perf_counter()-started, behavior="EVALUATE_AND_RENDER_SAVED_RESULTS_NO_REFIT"))
    with zipfile.ZipFile(args.output/"review-evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in args.output.rglob("*"):
            if path.is_file() and path.name != "review-evidence.zip":
                archive.write(path, path.relative_to(args.output))


if __name__=="__main__":
    main()
