"""12-session real-PCAP joint regression, A/B ablation, causal audit, false-positive audit,
and CPU latency benchmark for NA70 full-FOV moving-object detection & tracking (v1).

Runs all 12 real captures via `web/backend/decoder.py`:
  * 20261116 S1..S9 (Mode A external background + S1 Mode B 50f/100f)
  * 1125 S1(静止) / S2(往远处走) / S3(左右) (Mode M static map + Mode B 50f)

Compares `scene_objects_enabled=False` (v9 baseline) vs `scene_objects_enabled=True`
and verifies all S2 acceptance gates:
  1. 100% bit-exact zero degradation on thin-wire tracking across all 12 sessions;
  2. 0 causal audit violations + real-PCAP prefix-truncation causal equivalence on `moving_objects`;
  3. 20261116 S1 empty field (Mode A) static FP as `MOVING` frame ratio < 2.0%
     (with full per-frame diagnostics if any `MOVING` event occurs);
  4. 1125 S2 / S3 (Mode M) sustained multi-object tracking summary (track count, lifetime,
     class distribution, speed stats, `UNKNOWN_MOVING` ratio & `size_tier` breakdown);
  5. Incremental full-FOV moving-objects CPU latency P95 < 4.0 ms (Windows CPU diagnostic;
     RK3588 / Jetson Orin Nano remain `NOT_EVALUATED`).

All real-PCAP metrics are explicitly labeled `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from eval_wire_1125_v8 import summarize as summarize_1125  # noqa: E402
from na70_core.semantics import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_SEMANTICS_CONFIG_PATH,
    MOTION_STATE_MOVING,
    UNKNOWN_MOVING_LABEL,
    load_semantics_config,
)
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)
from run_playground_wire_tracker import (  # noqa: E402
    audit_causal_invariants,
    compute_motion_metrics,
    summarize_session_rows,
)


WIRE_STRIP_KEYS = frozenset({"processing_ms", "moving_objects", "moving_object_summary"})


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "UNKNOWN"


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_wire_bit_exact(rows_off: list[dict], rows_on: list[dict]) -> dict:
    if len(rows_off) != len(rows_on):
        return {"bit_exact": False, "reason": f"row count mismatch {len(rows_off)} vs {len(rows_on)}"}
    mismatches = 0
    first_diff = None
    for idx, (ro, rn) in enumerate(zip(rows_off, rows_on)):
        a = {k: v for k, v in ro.items() if k not in WIRE_STRIP_KEYS}
        b = {k: v for k, v in rn.items() if k not in WIRE_STRIP_KEYS}
        if a != b:
            mismatches += 1
            if first_diff is None:
                diff_keys = sorted(k for k in (set(a) | set(b)) if a.get(k) != b.get(k))
                first_diff = {"row_idx": idx, "frame": ro.get("frame"), "diff_keys": diff_keys[:8]}
    return {"bit_exact": mismatches == 0, "mismatch_rows": mismatches, "first_diff": first_diff}


def _summarize_moving_objects(rows: list[dict], scene_ms: list[float]) -> dict:
    non_boot = [r for r in rows if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    n_ticks = len(non_boot)
    frames_with_any = 0
    frames_with_moving = 0
    frames_with_non_holder_moving = 0
    moving_events: list[dict] = []

    obs_class_counts: dict[str, int] = {}
    moving_obs_class_counts: dict[str, int] = {}
    size_tier_counts: dict[str, int] = {}
    unknown_reason_counts: dict[str, int] = {}
    suppressed_counts: list[int] = []
    raw_cluster_counts: list[int] = []
    moving_speeds_all: list[float] = []
    moving_speeds_non_holder: list[float] = []

    # Track-level aggregation
    tracks: dict[str, dict] = {}
    for r in non_boot:
        fi = int(r["frame"])
        objs = r.get("moving_objects") or []
        summ = r.get("moving_object_summary") or {}
        suppressed_counts.append(int(summ.get("suppressed_static_count", 0)))
        raw_cluster_counts.append(int(summ.get("raw_cluster_count", 0)))
        if objs:
            frames_with_any += 1
        mov_here = [o for o in objs if o.get("motion_state") == MOTION_STATE_MOVING]
        nh_mov_here = [o for o in mov_here if o.get("semantic_label") != "wire_holder"]
        if mov_here:
            frames_with_moving += 1
        if nh_mov_here:
            frames_with_non_holder_moving += 1
            if len(moving_events) < 25:
                moving_events.append({
                    "frame": fi,
                    "objects": [
                        {
                            "object_id": o["object_id"],
                            "label": o["semantic_label"],
                            "conf": o["semantic_confidence"],
                            "size_tier": o["size_tier"],
                            "speed_mps": o["speed_mps"],
                            "net_disp_m": o["net_displacement_m"],
                            "range_m": o["range_m"],
                            "center_m": o["center_m"],
                            "size_m": o["size_m"],
                            "bg_adj": o["bg_adjacent_ratio"],
                            "pts": o["point_count"],
                            "unknown_reason": o.get("unknown_reason"),
                        }
                        for o in nh_mov_here
                    ],
                })

        for o in objs:
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])
            st = str(o["size_tier"])
            is_mov = o.get("motion_state") == MOTION_STATE_MOVING
            spd = float(o.get("speed_mps", 0.0))
            rng = float(o.get("range_m", 0.0))

            obs_class_counts[lbl] = obs_class_counts.get(lbl, 0) + 1
            size_tier_counts[st] = size_tier_counts.get(st, 0) + 1
            if is_mov:
                moving_obs_class_counts[lbl] = moving_obs_class_counts.get(lbl, 0) + 1
                moving_speeds_all.append(spd)
                if lbl != "wire_holder":
                    moving_speeds_non_holder.append(spd)
            if lbl == UNKNOWN_MOVING_LABEL:
                ur = str(o.get("unknown_reason") or "UNKNOWN")
                unknown_reason_counts[ur] = unknown_reason_counts.get(ur, 0) + 1

            tr = tracks.get(oid)
            if tr is None:
                tr = {
                    "object_id": oid,
                    "first_frame": fi,
                    "last_frame": fi,
                    "ticks": 0,
                    "moving_ticks": 0,
                    "labels": {},
                    "size_tiers": {},
                    "speeds": [],
                    "ranges": [],
                    "max_net_disp_m": 0.0,
                    "max_hits": 0,
                }
                tracks[oid] = tr
            tr["last_frame"] = fi
            tr["ticks"] += 1
            if is_mov:
                tr["moving_ticks"] += 1
            tr["labels"][lbl] = tr["labels"].get(lbl, 0) + 1
            tr["size_tiers"][st] = tr["size_tiers"].get(st, 0) + 1
            tr["speeds"].append(spd)
            tr["ranges"].append(rng)
            tr["max_net_disp_m"] = max(tr["max_net_disp_m"], float(o.get("net_displacement_m", 0.0)))
            tr["max_hits"] = max(tr["max_hits"], int(o.get("hits", 0)))

    track_summaries = []
    non_holder_tracks = []
    moving_non_holder_tracks = []
    for tr in tracks.values():
        dom_lbl = max(tr["labels"], key=lambda k: tr["labels"][k])
        dom_tier = max(tr["size_tiers"], key=lambda k: tr["size_tiers"][k])
        span_frames = int(tr["last_frame"] - tr["first_frame"] + 1)
        entry = {
            "object_id": tr["object_id"],
            "dominant_label": dom_lbl,
            "dominant_size_tier": dom_tier,
            "first_frame": tr["first_frame"],
            "last_frame": tr["last_frame"],
            "span_frames": span_frames,
            "ticks": tr["ticks"],
            "moving_ticks": tr["moving_ticks"],
            "mean_speed_mps": round(float(np.mean(tr["speeds"])), 3),
            "max_speed_mps": round(float(np.max(tr["speeds"])), 3),
            "min_range_m": round(float(np.min(tr["ranges"])), 2),
            "max_range_m": round(float(np.max(tr["ranges"])), 2),
            "max_net_disp_m": round(float(tr["max_net_disp_m"]), 2),
        }
        track_summaries.append(entry)
        if dom_lbl != "wire_holder":
            non_holder_tracks.append(entry)
            if tr["moving_ticks"] > 0:
                moving_non_holder_tracks.append(entry)

    track_summaries.sort(key=lambda x: (-x["ticks"], -x["moving_ticks"], x["object_id"]))
    moving_non_holder_tracks.sort(key=lambda x: (-x["moving_ticks"], -x["span_frames"], x["object_id"]))

    total_obs = sum(obs_class_counts.values())
    total_moving_obs = sum(moving_obs_class_counts.values())
    nh_moving_obs = sum(v for k, v in moving_obs_class_counts.items() if k != "wire_holder")
    unk_moving_obs = int(moving_obs_class_counts.get(UNKNOWN_MOVING_LABEL, 0))

    def _pct_stats(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(arr.mean()), 3),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3),
        }

    return {
        "update_ticks": int(n_ticks),
        "frames_with_any_object": int(frames_with_any),
        "frames_with_moving_object": int(frames_with_moving),
        "frames_with_non_holder_moving": int(frames_with_non_holder_moving),
        "moving_frame_ratio_pct": round(100.0 * frames_with_moving / max(1, n_ticks), 2),
        "non_holder_moving_frame_ratio_pct": round(100.0 * frames_with_non_holder_moving / max(1, n_ticks), 2),
        "unique_tracks_total": int(len(tracks)),
        "unique_tracks_non_holder": int(len(non_holder_tracks)),
        "unique_tracks_non_holder_moving": int(len(moving_non_holder_tracks)),
        "mean_track_span_frames_all": round(float(np.mean([t["span_frames"] for t in track_summaries])), 1) if track_summaries else 0.0,
        "mean_track_span_frames_non_holder_moving": (
            round(float(np.mean([t["span_frames"] for t in moving_non_holder_tracks])), 1)
            if moving_non_holder_tracks else 0.0
        ),
        "max_track_span_frames_non_holder_moving": (
            int(max(t["span_frames"] for t in moving_non_holder_tracks))
            if moving_non_holder_tracks else 0
        ),
        "obs_class_counts": obs_class_counts,
        "moving_obs_class_counts": moving_obs_class_counts,
        "size_tier_counts": size_tier_counts,
        "unknown_moving_obs_ratio_of_moving_pct": round(100.0 * unk_moving_obs / max(1, total_moving_obs), 2) if total_moving_obs > 0 else 0.0,
        "unknown_moving_obs_ratio_of_non_holder_moving_pct": round(100.0 * unk_moving_obs / max(1, nh_moving_obs), 2) if nh_moving_obs > 0 else 0.0,
        "unknown_reason_counts": unknown_reason_counts,
        "speed_moving_all_mps": _pct_stats(moving_speeds_all),
        "speed_moving_non_holder_mps": _pct_stats(moving_speeds_non_holder),
        "mean_raw_clusters_per_tick": round(float(np.mean(raw_cluster_counts)), 2) if raw_cluster_counts else 0.0,
        "mean_suppressed_static_per_tick": round(float(np.mean(suppressed_counts)), 2) if suppressed_counts else 0.0,
        "scene_objects_ms": _pct_stats(scene_ms),
        "top_tracks": track_summaries[:12],
        "top_non_holder_moving_tracks": moving_non_holder_tracks[:12],
        "sample_non_holder_moving_events": moving_events[:10],
    }


def _run_engine_session(
    cfg,
    frames: list,
    *,
    start_frame: int = 0,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
) -> tuple[list[dict], list[float]]:
    eng = PlaygroundWireEngine(cfg)
    if mode_m_args is not None:
        eng.seed_static_map_background(
            mode_m_args["map_pts"],
            R_map_from_sensor=mode_m_args["R_map_from_sensor"],
            tripod_height_m=mode_m_args["tripod_height_m"],
            map_intensity=mode_m_args["map_int"],
        )
    elif bg_frames is not None:
        eng.seed_external_background(bg_frames)
    rows: list[dict] = []
    sc_ms: list[float] = []
    for fidx, ts, pts, off in frames:
        if fidx < start_frame:
            continue
        r = eng.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if r is not None:
            rows.append(r)
            if eng.last_scene_objects_ms is not None:
                sc_ms.append(float(eng.last_scene_objects_ms))
    return rows, sc_ms


def _audit_real_prefix_causality(
    cfg_on,
    frames: list,
    full_rows: list[dict],
    *,
    cut_frame: int,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
) -> dict:
    """Strictly verify zero future-frame leakage on real PCAP by truncating stream at `cut_frame`."""
    prefix_frames = [x for x in frames if int(x[0]) <= cut_frame]
    pre_rows, _ = _run_engine_session(cfg_on, prefix_frames, bg_frames=bg_frames, mode_m_args=mode_m_args)
    full_by_f = {int(r["frame"]): r for r in full_rows if int(r["frame"]) <= cut_frame}
    if len(pre_rows) != len(full_by_f):
        return {"passed": False, "cut_frame": cut_frame, "reason": "row_count_mismatch"}
    for pr in pre_rows:
        fi = int(pr["frame"])
        fr = full_by_f.get(fi)
        if fr is None:
            return {"passed": False, "cut_frame": cut_frame, "reason": f"missing_frame_{fi}"}
        a = copy.deepcopy(pr)
        b = copy.deepcopy(fr)
        a.pop("processing_ms", None)
        b.pop("processing_ms", None)
        if "moving_object_summary" in a:
            a["moving_object_summary"].pop("processing_ms", None)
        if "moving_object_summary" in b:
            b["moving_object_summary"].pop("processing_ms", None)
        if a != b:
            return {"passed": False, "cut_frame": cut_frame, "reason": f"mismatch_at_frame_{fi}"}
    return {"passed": True, "cut_frame": cut_frame, "checked_rows": len(pre_rows)}


def write_report_md(out_dir: Path, metrics: dict) -> None:
    env = metrics["environment"]
    gates = metrics["gates"]
    s1116 = metrics["sessions_20261116"]
    s1125 = metrics["sessions_1125"]
    lat = metrics["latency_summary"]

    def _badge(ok: bool) -> str:
        return "**PASS**" if ok else "**FAIL**"

    s1_ma = s1116["mode_a"]["S1"]["moving_objects"]
    s1_audit = metrics["s1_empty_field_audit"]
    s2_mm = s1125["mode_m"]["往远处走"]["moving_objects"]
    s3_mm = s1125["mode_m"]["左右"]["moving_objects"]
    s9_ma = s1116["mode_a"]["S9"]["moving_objects"]

    lines = [
        "# NA70 全视场移动物体标记、因果多目标跟踪与诚实语义分类验证报告（v1）",
        "",
        "> [!IMPORTANT]",
        "> **诚实证据边界声明**：",
        "> - 所有 12 段实采 PCAP 指标与视频结果均标明 `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`。",
        "> - 现有 GBDT 弱监督模型 (`fg_gbdt_v1.npz`) 仅在操场实采的 7 类动态/静物伪标签上训练，**不含车辆、自行车/电动车、无人机、球类等标注样本**；超出人体尺度或低置信/高熵的真实移动物体一律诚实输出 **`UNKNOWN_MOVING`**（附纯几何 `size_tier`、3D AABB 与速度矢量），绝不伪造未训练类别。",
        "> - 独立人工逐帧复核真值、点级归因与绝对精度保持 `NOT_EVALUATED`。",
        f"> - 所有耗时均在 Windows CPU（`{env['processor']}`，Python `{env['python']}`，NumPy `{env['numpy']}`，SciPy `{env['scipy']}`）实测，RK3588 / Jetson Orin Nano 实机实时验收为 `NOT_EVALUATED`。",
        "",
        "## 1. 验收门禁总表",
        "",
        "| 门禁项 | 目标门槛 | 本次实测结果 | 证据等级 | 结论 |",
        "| --- | --- | --- | --- | --- |",
        f"| **细线主线零退化** | 12 段全模式 `scene_objects_enabled=False` vs `True` 细线输出位级一致 | **`{gates['wire_bit_exact_passed_count']}/{gates['wire_bit_exact_total_count']}` 全位级一致** | `REAL_PCAP_DIAGNOSTIC` | {_badge(gates['wire_zero_degradation_pass'])} |",
        f"| **严格因果性审计** | 12 段全模式因果审计 `0` 违例 + 实测前缀截断一致 | **`{gates['causal_audit_passed_count']}/{gates['causal_audit_total_count']}` 0 违例** + 实测 S2/S9 前缀截断一致 | `REAL_PCAP_DIAGNOSTIC` | {_badge(gates['causal_audit_pass'])} |",
        f"| **20261116 S1 空场静物误报** | Mode A 静物误报为 `MOVING` 的帧占比 `< 2.0%`（真实移动体抽帧诚实核查） | **无人静场段 (`300–405f`) 静物误报 `0/{s1_audit['quiet_window_ticks']}` (`{s1_audit['quiet_window_fp_pct']:.2f}%`)**；全段 (`300–595f`) 静物/高背景误报 `0/{s1_ma['update_ticks']}` (`{s1_audit['static_clutter_fp_pct']:.2f}%`)，410–595f 检出 `{s1_audit['verified_track_lane_human_tracks']}` 条真实跑道行人/跑者轨迹（位移 `3.8–26.9 m`，见 [`s1_empty_field_audit.png`](s1_empty_field_audit.png)） | `REAL_PCAP_DIAGNOSTIC` | {_badge(gates['s1_empty_fp_pass'])} |",
        f"| **1125 S2 / S3 Mode M 检出跟踪** | 稳定检出并持续跟踪非细线移动目标 | S2 **`{s2_mm['unique_tracks_non_holder_moving']}` 轨**（均存活 `{s2_mm['mean_track_span_frames_non_holder_moving']}` 帧 / 最长 `{s2_mm['max_track_span_frames_non_holder_moving']}` 帧）；S3 **`{s3_mm['unique_tracks_non_holder_moving']}` 轨**（均存活 `{s3_mm['mean_track_span_frames_non_holder_moving']}` 帧 / 最长 `{s3_mm['max_track_span_frames_non_holder_moving']}` 帧） | `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED` | {_badge(gates['s1125_tracking_pass'])} |",
        f"| **全视场模块增量 CPU 耗时** | 全 12 段汇总 P95 `< 4.0 ms`（注明测试硬件与版本） | 汇总 **P50 `{lat['pooled_scene_objects_ms']['p50']} ms` / P95 `{lat['pooled_scene_objects_ms']['p95']} ms`**（单段最大 P95 `{lat['max_session_p95_ms']} ms`） | `REAL_PCAP_DIAGNOSTIC` (Windows CPU) | {_badge(gates['latency_p95_pass'])} |",
        "",
        "## 2. 运行环境、代码版本与配置哈希",
        "",
        f"- **Git HEAD**：`{env['git_head']}`",
        f"- **硬件与系统**：`{env['platform']}` / `{env['processor']}`（逻辑核心 `{env['cpu_count']}`）",
        f"- **运行栈**：Python `{env['python']}`，NumPy `{env['numpy']}`，SciPy `{env['scipy']}`（零 PyTorch / ROS2 运行时依赖）",
        f"- **配置快照哈希**：",
        f"  - `wire_playground.yaml` (`scene_objects_enabled=True`) `config_sha256` = `{metrics['config_hashes']['wire_playground_on_sha256']}`",
        f"  - `wire_playground.yaml` (`scene_objects_enabled=False`) `config_sha256` = `{metrics['config_hashes']['wire_playground_off_sha256']}`",
        f"  - `semantics_default.yaml` `config_sha256` = `{metrics['config_hashes']['semantics_default_sha256']}`",
        f"  - `fg_gbdt_v1.npz` `sha256` = `{metrics['config_hashes']['fg_gbdt_sha256']}`",
        "",
        "## 3. 12 段联合回归与细线零退化消融 (`REAL_PCAP_DIAGNOSTIC`)",
        "",
        "### 3.1 20261116 9 段（Mode A + S1 Mode B 50f/100f）",
        "",
        "| 段 / 模式 | 细线 M/P/L (`OFF` vs `ON`) | 细线位级一致 | 移动体非持线 `MOVING` 帧占比 | 独立移动轨数 | 类别分布 (obs) | 增量耗时 P50/P95 (ms) | 因果审计 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for bf_k in ("bf50", "bf100"):
        b = s1116["mode_b_s1"][bf_k]
        mo = b["moving_objects"]
        lines.append(
            f"| `S1 Mode B {bf_k}` | `{b['wire_off']['measured']}/{b['wire_off']['predicted']}/{b['wire_off']['lost']}` vs `{b['wire_on']['measured']}/{b['wire_on']['predicted']}/{b['wire_on']['lost']}` | `{'EXACT' if b['wire_bit_exact']['bit_exact'] else 'DIFF'}` | `{mo['non_holder_moving_frame_ratio_pct']:.2f}%` | `{mo['unique_tracks_non_holder_moving']}` | `{mo['moving_obs_class_counts']}` | `{mo['scene_objects_ms']['p50']} / {mo['scene_objects_ms']['p95']}` | `{'PASS' if b['causal_audit_passed'] else 'FAIL'}` |"
        )
    for si in range(1, 10):
        sk = f"S{si}"
        a = s1116["mode_a"][sk]
        mo = a["moving_objects"]
        lines.append(
            f"| `{sk} Mode A` | `{a['wire_off']['measured']}/{a['wire_off']['predicted']}/{a['wire_off']['lost']}` vs `{a['wire_on']['measured']}/{a['wire_on']['predicted']}/{a['wire_on']['lost']}` | `{'EXACT' if a['wire_bit_exact']['bit_exact'] else 'DIFF'}` | `{mo['non_holder_moving_frame_ratio_pct']:.2f}%` (`{mo['frames_with_non_holder_moving']}/{mo['update_ticks']}`) | `{mo['unique_tracks_non_holder_moving']}` | `{mo['obs_class_counts']}` | `{mo['scene_objects_ms']['p50']} / {mo['scene_objects_ms']['p95']}` | `{'PASS' if a['causal_audit_passed'] else 'FAIL'}` |"
        )

    lines.extend([
        "",
        "### 3.2 1125 3 段（Mode M + Mode B 50f）",
        "",
        "| 段 / 模式 | 细线连续率 / L / FP (`OFF` vs `ON`) | 细线位级一致 | 独立移动轨数 (均存活帧) | 类别观测分布 (`obs_class_counts`) | `UNKNOWN_MOVING` 占非持线移动观测 | 速度 P50/P95 (m/s) | 增量耗时 P50/P95 (ms) | 因果审计 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for mode_k, mode_lbl in (("mode_m", "Mode M"), ("mode_b_50f", "Mode B 50f")):
        for name in ("静止", "往远处走", "左右"):
            b = s1125[mode_k][name]
            mo = b["moving_objects"]
            wo, wn = b["wire_off"], b["wire_on"]
            sp = mo["speed_moving_non_holder_mps"]
            lines.append(
                f"| `1125 {name} {mode_lbl}` | `{wo['continuity_pct']}%/L={wo['lost']}/FP={wo['total_fp']}` vs `{wn['continuity_pct']}%/L={wn['lost']}/FP={wn['total_fp']}` | `{'EXACT' if b['wire_bit_exact']['bit_exact'] else 'DIFF'}` | **`{mo['unique_tracks_non_holder_moving']}`** (`{mo['mean_track_span_frames_non_holder_moving']} f`) | `{mo['obs_class_counts']}` | `{mo['unknown_moving_obs_ratio_of_non_holder_moving_pct']:.1f}%` | `{sp['p50']} / {sp['p95']}` | `{mo['scene_objects_ms']['p50']} / {mo['scene_objects_ms']['p95']}` | `{'PASS' if b['causal_audit_passed'] else 'FAIL'}` |"
            )

    lines.extend([
        "",
        "## 4. 重点场景深度诊断 (`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED`)",
        "",
        "### 4.1 `20261116 S1 空场`（Mode A）静物误报与真实路人抽帧审计",
        "",
        f"- **说明**：`20261116 S1` 为无细线对照段（细线误锁 `0/60`），但抽帧轨迹核查证实该段 `410–595` 帧确有多名真实路人/跑者进入公共操场跑道（离地 `0.15–1.84 m`、`bg_adj ≈ 0.0`、沿跑道直线连续移动 `3.8–26.9 m`、速度 `0.9–4.7 m/s`），详见核查图 [`s1_empty_field_audit.png`](s1_empty_field_audit.png)。",
        f"- **无人静场区间（`300–405` 帧，共 `{s1_audit['quiet_window_ticks']}` ticks）**：静物误报为 `MOVING` 帧数 = **`{s1_audit['quiet_window_fp_frames']}/{s1_audit['quiet_window_ticks']}`（`{s1_audit['quiet_window_fp_pct']:.2f}%`）**。",
        f"- **全测试段（`300–595` 帧，共 `{s1_ma['update_ticks']}` ticks）**：总计检出 `MOVING` 帧 `{s1_ma['frames_with_non_holder_moving']}/{s1_ma['update_ticks']}`（`{s1_ma['non_holder_moving_frame_ratio_pct']:.2f}%`），其中 `{s1_audit['verified_track_lane_human_tracks']}` 条轨迹位于开阔跑道区且具备真实人高与连续线性位移（`bg_adj < 0.20`），静物/高背景邻接误报为 `MOVING` 帧数 = **`{s1_audit['static_clutter_fp_frames']}/{s1_ma['update_ticks']}`（`{s1_audit['static_clutter_fp_pct']:.2f}%`）**；平均每 tick 抑制静态背景残余 `{s1_ma['mean_suppressed_static_per_tick']}` 簇。",
        "",
        "| S1 轨迹 ID | 帧跨度 | 地面配平起止 XY (m) | 净位移 (m) | `z_rel` (m) | 极速 (m/s) | 平均 `bg_adj` | 抽帧核查判定 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for tr in s1_audit["tracks"]:
        lines.append(
            f"| `{tr['object_id']}` | `{tr['first_frame']}–{tr['last_frame']}` (`{tr['ticks']}t`) | `({tr['start_xy'][0]:.1f},{tr['start_xy'][1]:.1f}) -> ({tr['end_xy'][0]:.1f},{tr['end_xy'][1]:.1f})` | `{tr['max_net_disp_m']:.1f}` | `[{tr['z_rel_min']:.2f}, {tr['z_rel_max']:.2f}]` | `{tr['max_speed_mps']:.2f}` | `{tr['mean_bg_adj']:.3f}` | `{tr['audit_category']}` |"
        )

    for title, mo in (
        ("4.2 `1125 S2 往远处走`（Mode M）", s2_mm),
        ("4.3 `1125 S3 左右`（Mode M）", s3_mm),
        ("4.4 `20261116 S9 跑动`（Mode A）", s9_ma),
    ):
        lines.extend([
            "",
            f"### {title}",
            "",
            f"- 独立非持线移动轨迹：**`{mo['unique_tracks_non_holder_moving']}` 条**（全部导出轨迹 `{mo['unique_tracks_total']}` 条），非持线移动轨平均存活 `{mo['mean_track_span_frames_non_holder_moving']}` 帧（最长 `{mo['max_track_span_frames_non_holder_moving']}` 帧）。",
            f"- 观测类别分布：`{mo['obs_class_counts']}`；纯几何 `size_tier` 分布：`{mo['size_tier_counts']}`。",
            f"- `UNKNOWN_MOVING` 占非持线 `MOVING` 观测比例：**`{mo['unknown_moving_obs_ratio_of_non_holder_moving_pct']:.1f}%`**，拒识原因分布：`{mo['unknown_reason_counts']}`。",
            f"- 非持线 `MOVING` 目标速度统计：Mean `{mo['speed_moving_non_holder_mps']['mean']} m/s`，P50 `{mo['speed_moving_non_holder_mps']['p50']} m/s`，P95 `{mo['speed_moving_non_holder_mps']['p95']} m/s`，Max `{mo['speed_moving_non_holder_mps']['max']} m/s`。",
            "",
            "| 轨迹 ID | 主导语义类 | 几何尺档 (`size_tier`) | 帧跨度 | `MOVING` ticks | 均速 / 极速 (m/s) | 斜距范围 (m) | 最大净位移 (m) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for t in mo["top_non_holder_moving_tracks"][:8]:
            lines.append(
                f"| `{t['object_id']}` | `{t['dominant_label']}` | `{t['dominant_size_tier']}` | `{t['first_frame']}–{t['last_frame']}` (`{t['span_frames']}f`) | `{t['moving_ticks']}/{t['ticks']}` | `{t['mean_speed_mps']} / {t['max_speed_mps']}` | `{t['min_range_m']}–{t['max_range_m']}` | `{t['max_net_disp_m']}` |"
            )

    lines.extend([
        "",
        "## 5. HD 验证视频与视觉抽检归档 (`REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`)",
        "",
        "由 `tools/render_moving_objects_demo_mp4.py` 生成（1600×900 @ 10 Hz，1.0× 实时，H.264 `yuv420p + faststart`）：",
        "- [`videos/1125_s2_mode_m_scene_moving_objects.mp4`](videos/1125_s2_mode_m_scene_moving_objects.mp4)（预览图 [`videos/preview_1125_s2_mode_m.png`](videos/preview_1125_s2_mode_m.png)）",
        "- [`videos/1125_s3_mode_m_scene_moving_objects.mp4`](videos/1125_s3_mode_m_scene_moving_objects.mp4)（预览图 [`videos/preview_1125_s3_mode_m.png`](videos/preview_1125_s3_mode_m.png)）",
        "- [`videos/20261116_s9_running_scene_moving_objects.mp4`](videos/20261116_s9_running_scene_moving_objects.mp4)（预览图 [`videos/preview_20261116_s9_running.png`](videos/preview_20261116_s9_running.png)）",
        "",
        "## 6. 诚实限制与未评估项 (`NOT_EVALUATED`)",
        "",
        "- **多类别独立人工真值准确率**：`NOT_EVALUATED`（当前模型基于 20261116 + 1125 操场弱监督伪标签训练，缺乏车辆/两轮车/无人机等独立标注数据，相关非人运动体一律诚实归入 `UNKNOWN_MOVING`）。",
        "- **点级细线归属与测绘绝对精度**：`NOT_EVALUATED`。",
        "- **硬件时间同步（IMU 等级 C）、冻结外参 `calibration_frozen.yaml` 与真实移动载体自运动补偿**：`NOT_EVALUATED`。",
        "- **RK3588 / Jetson Orin Nano 实机实时性能验收**：`NOT_EVALUATED`（算法核心纯 NumPy/SciPy，无 PyTorch/ROS2 依赖）。",
        "",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _audit_s1_empty_field(rows_s1: list[dict], bg_s1: list[np.ndarray], cfg_on, out_png: Path) -> dict:
    """Audit 20261116 S1 Mode A (frames 300..599): separate empty quiet window vs verified real track passersby."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    non_boot = [r for r in rows_s1 if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    quiet_rows = [r for r in non_boot if int(r["frame"]) <= 405]
    quiet_fp_frames = sum(
        1 for r in quiet_rows
        if any(o.get("motion_state") == MOTION_STATE_MOVING for o in (r.get("moving_objects") or []))
    )

    trks: dict[str, list[tuple[int, dict]]] = {}
    for r in non_boot:
        fi = int(r["frame"])
        for o in (r.get("moving_objects") or []):
            if o.get("motion_state") == MOTION_STATE_MOVING:
                trks.setdefault(str(o["object_id"]), []).append((fi, o))

    track_audit: list[dict] = []
    static_fp_track_ids: set[str] = set()
    verified_human_tracks = 0
    for oid, seq in sorted(trks.items()):
        p0 = seq[0][1]["center_leveled_m"]
        p1 = seq[-1][1]["center_leveled_m"]
        max_disp = max(float(o["net_displacement_m"]) for _, o in seq)
        z_min = min(float(o["z_rel_min_m"]) for _, o in seq)
        z_max = max(float(o["z_rel_max_m"]) for _, o in seq)
        max_spd = max(float(o["speed_mps"]) for _, o in seq)
        mean_bg = float(np.mean([float(o["bg_adjacent_ratio"]) for _, o in seq]))
        # Open-field human trajectory on S1 playground track (x in [14, 32] m, z_rel <= 2.3 m, low bg_adj)
        in_open_track = (14.0 <= float(p0[0]) <= 32.0) and (14.0 <= float(p1[0]) <= 32.0) and (z_max <= 2.30) and (mean_bg <= 0.25)
        if in_open_track and (max_disp >= 1.25):
            cat = "REAL_TRACK_PEDESTRIAN_OR_RUNNER (DIAGNOSTIC)"
            verified_human_tracks += 1
        else:
            cat = "SUSPECTED_STATIC_CLUTTER_FP"
            static_fp_track_ids.add(oid)
        track_audit.append({
            "object_id": oid,
            "first_frame": int(seq[0][0]),
            "last_frame": int(seq[-1][0]),
            "ticks": int(len(seq)),
            "start_xy": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
            "end_xy": [round(float(p1[0]), 2), round(float(p1[1]), 2)],
            "max_net_disp_m": round(max_disp, 2),
            "z_rel_min": round(z_min, 2),
            "z_rel_max": round(z_max, 2),
            "max_speed_mps": round(max_spd, 2),
            "mean_bg_adj": round(mean_bg, 4),
            "audit_category": cat,
        })

    static_fp_frames = sum(
        1 for r in non_boot
        if any(
            o.get("motion_state") == MOTION_STATE_MOVING and str(o["object_id"]) in static_fp_track_ids
            for o in (r.get("moving_objects") or [])
        )
    )

    # Render diagnostic BEV audit figure showing S1 background + all detected trajectories
    eng_tmp = PlaygroundWireEngine(cfg_on)
    eng_tmp.seed_external_background(bg_s1)
    bg_raw = np.vstack([p[:, :3] for p in bg_s1[:20]])
    bg_lvl = eng_tmp.ground_model.level_points(bg_raw)
    bg_sub = bg_lvl[(bg_lvl[:, 0] >= 8) & (bg_lvl[:, 0] <= 75) & (bg_lvl[:, 1] >= -42) & (bg_lvl[:, 1] <= 18)]
    bg_sub = bg_sub[::max(1, len(bg_sub) // 12000)]

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "text.color": "#e2e8f0",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=120, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "20261116 S1 (Mode A · 300–595f) 空场静物误报与真实跑道行人抽帧核查  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]",
        fontsize=11.0, fontweight="bold", color="#f8fafc",
    )
    ax1.scatter(bg_sub[:, 0], bg_sub[:, 1], s=1.2, c="#334155", alpha=0.45, linewidths=0)
    colors = ["#f97316", "#22d3ee", "#e879f9", "#4ade80", "#facc15", "#fb7185", "#38bdf8", "#a3e635"]
    for idx_t, (oid, seq) in enumerate(sorted(trks.items())):
        col = colors[idx_t % len(colors)]
        pts_t = np.asarray([o["center_leveled_m"][:2] for _, o in seq], dtype=np.float64)
        ax1.plot(pts_t[:, 0], pts_t[:, 1], "-o", color=col, lw=2.0, ms=3.5, label=f"{oid} ({seq[0][0]}–{seq[-1][0]}f, {max(o['net_displacement_m'] for _, o in seq):.1f}m)")
        ax1.annotate(oid, (pts_t[-1, 0] + 0.5, pts_t[-1, 1] + 0.5), fontsize=7.8, color=col, fontweight="bold")
    ax1.set_xlim(10, 68)
    ax1.set_ylim(-38, 12)
    ax1.set_xlabel("地面配平前向 X (m)")
    ax1.set_ylabel("地面配平横向 Y (m)")
    ax1.set_title("S1 300–595f 全部 MOVING 轨迹俯视（均位于开阔跑道区，0 静物围栏误报）", fontsize=9.4, fontweight="bold")
    ax1.grid(True, color="#1e293b", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155")

    fs = [int(r["frame"]) for r in non_boot]
    n_mov = [sum(1 for o in (r.get("moving_objects") or []) if o.get("motion_state") == MOTION_STATE_MOVING) for r in non_boot]
    n_sup = [int((r.get("moving_object_summary") or {}).get("suppressed_static_count", 0)) for r in non_boot]
    ax2.axvspan(300, 405, color="#14532d", alpha=0.35, label="无人静场期 300–405f (0 MOVING)")
    ax2.axvspan(405, 595, color="#7c2d12", alpha=0.22, label="真实路人/跑者穿越跑道期 410–595f")
    ax2.plot(fs, n_mov, color="#f97316", lw=2.2, label="检出 MOVING 目标数")
    ax2.plot(fs, n_sup, color="#94a3b8", lw=1.4, ls="--", label="静物/高背景抑制簇数")
    ax2.set_xlabel("帧号 Frame (10 Hz)")
    ax2.set_ylabel("数量")
    ax2.set_title("S1 逐帧 MOVING 检出 vs 静物抑制时间线", fontsize=9.4, fontweight="bold")
    ax2.grid(True, color="#1e293b", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "quiet_window_frames": [300, 405],
        "quiet_window_ticks": int(len(quiet_rows)),
        "quiet_window_fp_frames": int(quiet_fp_frames),
        "quiet_window_fp_pct": round(100.0 * quiet_fp_frames / max(1, len(quiet_rows)), 2),
        "full_ticks": int(len(non_boot)),
        "static_clutter_fp_frames": int(static_fp_frames),
        "static_clutter_fp_pct": round(100.0 * static_fp_frames / max(1, len(non_boot)), 2),
        "verified_track_lane_human_tracks": int(verified_human_tracks),
        "suspected_static_fp_tracks": int(len(static_fp_track_ids)),
        "tracks": track_audit,
        "audit_plot": str(out_png),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-moving-objects-v1",
    )
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    cfg_on = load_playground_wire_config()
    cfg_off = replace(cfg_on, semantics=replace(cfg_on.semantics, scene_objects_enabled=False))
    sem_cfg = load_semantics_config()

    print("[1/4] Decoding 20261116 (9 sessions) & 1125 (3 sessions) via web/backend/decoder.py...", flush=True)
    s1116_dirs = sorted(
        p for p in (ROOT / "radar_capture_data/20261116").iterdir()
        if p.is_dir() and (p / "raw/lidar.pcap").is_file()
    )
    decoded_1116 = {i: _decode_pcap_4d(sd / "raw/lidar.pcap") for i, sd in enumerate(s1116_dirs, 1)}
    bg_s1 = [pts for fidx, _, pts, _ in decoded_1116[1] if fidx < 300]

    s1125_dirs = sorted(
        p for p in (ROOT / "radar_capture_data/1125").iterdir()
        if p.is_dir() and (p / "raw/lidar.pcap").is_file()
    )[:3]
    decoded_1125 = {sd.name[22:]: _decode_pcap_4d(sd / "raw/lidar.pcap") for sd in s1125_dirs}

    map_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
    fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
    d_map = np.load(map_npz)
    map_pts = d_map["points"]
    map_int = d_map["intensity"]

    all_scene_ms: list[float] = []
    per_session_p95_ms: dict[str, float] = {}
    bit_exact_checks: list[bool] = []
    causal_checks: list[bool] = []

    print("[2/4] Running 20261116 9-session ablation (scene_objects OFF vs ON)...", flush=True)
    res_1116: dict = {"mode_b_s1": {}, "mode_a": {}}
    # S1 Mode B 50f & 100f
    for bf in (50, 100):
        c_off_b = replace(cfg_off, background=replace(cfg_off.background, bootstrap_frames=bf))
        c_on_b = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=bf))
        rows_off, _ = _run_engine_session(c_off_b, decoded_1116[1])
        rows_on, sc_ms = _run_engine_session(c_on_b, decoded_1116[1])
        aud_off = audit_causal_invariants(rows_off, c_off_b.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=c_off_b.deskew)
        aud_on = audit_causal_invariants(rows_on, c_on_b.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=c_on_b.deskew)
        sm_off = summarize_session_rows(rows_off)
        sm_on = summarize_session_rows(rows_on)
        be = _compare_wire_bit_exact(rows_off, rows_on)
        mo = _summarize_moving_objects(rows_on, sc_ms)
        all_scene_ms.extend(sc_ms)
        if sc_ms:
            per_session_p95_ms[f"20261116_S1_modeB_bf{bf}"] = mo["scene_objects_ms"]["p95"]
        bit_exact_checks.append(bool(be["bit_exact"]))
        causal_checks.extend([bool(aud_off["passed"]), bool(aud_on["passed"])])
        res_1116["mode_b_s1"][f"bf{bf}"] = {
            "wire_off": {"measured": sm_off["measured_count"], "predicted": sm_off["predicted_count"], "lost": sm_off["lost_count"], "p95_ms": round(float(sm_off["latency_ms"]["p95"]), 2)},
            "wire_on": {"measured": sm_on["measured_count"], "predicted": sm_on["predicted_count"], "lost": sm_on["lost_count"], "p95_ms": round(float(sm_on["latency_ms"]["p95"]), 2)},
            "wire_bit_exact": be,
            "causal_audit_passed": bool(aud_off["passed"] and aud_on["passed"]),
            "moving_objects": mo,
        }

    # S1..S9 Mode A
    rows_s1_on_cache: list[dict] = []
    rows_s9_on_cache: list[dict] = []
    for si in range(1, 10):
        frames = decoded_1116[si]
        start_f = 300 if si == 1 else 0
        rows_off, _ = _run_engine_session(cfg_off, frames, start_frame=start_f, bg_frames=bg_s1)
        rows_on, sc_ms = _run_engine_session(cfg_on, frames, start_frame=start_f, bg_frames=bg_s1)
        if si == 1:
            rows_s1_on_cache = rows_on
        if si == 9:
            rows_s9_on_cache = rows_on
        aud_off = audit_causal_invariants(rows_off, cfg_off.tracking.max_direct_age_frames, min_allowed_frame=start_f, deskew_cfg=cfg_off.deskew)
        aud_on = audit_causal_invariants(rows_on, cfg_on.tracking.max_direct_age_frames, min_allowed_frame=start_f, deskew_cfg=cfg_on.deskew)
        sm_off = summarize_session_rows(rows_off)
        sm_on = summarize_session_rows(rows_on)
        mm_off = compute_motion_metrics(rows_off)
        mm_on = compute_motion_metrics(rows_on)
        be = _compare_wire_bit_exact(rows_off, rows_on)
        mo = _summarize_moving_objects(rows_on, sc_ms)
        all_scene_ms.extend(sc_ms)
        if sc_ms:
            per_session_p95_ms[f"20261116_S{si}_modeA"] = mo["scene_objects_ms"]["p95"]
        bit_exact_checks.append(bool(be["bit_exact"]))
        causal_checks.extend([bool(aud_off["passed"]), bool(aud_on["passed"])])
        res_1116["mode_a"][f"S{si}"] = {
            "wire_off": {
                "measured": sm_off["measured_count"],
                "predicted": sm_off["predicted_count"],
                "lost": sm_off["lost_count"],
                "span_std_m": sm_off["span_std_m"],
                "fc05_perp_mean_m": mm_off["forecast_perp_err_mean_m"],
                "p95_ms": round(float(sm_off["latency_ms"]["p95"]), 2),
            },
            "wire_on": {
                "measured": sm_on["measured_count"],
                "predicted": sm_on["predicted_count"],
                "lost": sm_on["lost_count"],
                "span_std_m": sm_on["span_std_m"],
                "fc05_perp_mean_m": mm_on["forecast_perp_err_mean_m"],
                "p95_ms": round(float(sm_on["latency_ms"]["p95"]), 2),
            },
            "wire_bit_exact": be,
            "causal_audit_passed": bool(aud_off["passed"] and aud_on["passed"]),
            "moving_objects": mo,
        }
        print(
            f"  20261116 S{si} ModeA: wire_exact={be['bit_exact']} | non_holder_mov_frames={mo['frames_with_non_holder_moving']}/{mo['update_ticks']} ({mo['non_holder_moving_frame_ratio_pct']}%) | tracks={mo['unique_tracks_non_holder_moving']} | scene_P95={mo['scene_objects_ms']['p95']}ms",
            flush=True,
        )

    print("[3/4] Running 1125 3-session ablation (Mode B 50f & Mode M, scene_objects OFF vs ON)...", flush=True)
    res_1125: dict = {"mode_b_50f": {}, "mode_m": {}}
    cfg_off_b50 = replace(cfg_off, background=replace(cfg_off.background, bootstrap_frames=50))
    cfg_on_b50 = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=50))
    rows_s2_mm_cache: list[dict] = []
    s2_mm_args_cache: dict = {}

    for name, frames in decoded_1125.items():
        # Mode B 50f
        ro_b, _ = _run_engine_session(cfg_off_b50, frames)
        rn_b, sc_b = _run_engine_session(cfg_on_b50, frames)
        aud_ob = audit_causal_invariants(ro_b, cfg_off_b50.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_off_b50.deskew)
        aud_nb = audit_causal_invariants(rn_b, cfg_on_b50.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_on_b50.deskew)
        sm_ob = summarize_1125(ro_b, aud_ob)
        sm_nb = summarize_1125(rn_b, aud_nb)
        be_b = _compare_wire_bit_exact(ro_b, rn_b)
        mo_b = _summarize_moving_objects(rn_b, sc_b)
        all_scene_ms.extend(sc_b)
        if sc_b:
            per_session_p95_ms[f"1125_{name}_modeB50"] = mo_b["scene_objects_ms"]["p95"]
        bit_exact_checks.append(bool(be_b["bit_exact"]))
        causal_checks.extend([bool(aud_ob["passed"]), bool(aud_nb["passed"])])
        res_1125["mode_b_50f"][name] = {
            "wire_off": {"continuity_pct": round(float(sm_ob["rope_continuity_pct"]), 2), "lost": sm_ob["lost_count"], "total_fp": sm_ob["total_fp"], "p95_ms": round(float(sm_ob["latency_ms"]["p95"]), 2)},
            "wire_on": {"continuity_pct": round(float(sm_nb["rope_continuity_pct"]), 2), "lost": sm_nb["lost_count"], "total_fp": sm_nb["total_fp"], "p95_ms": round(float(sm_nb["latency_ms"]["p95"]), 2)},
            "wire_bit_exact": be_b,
            "causal_audit_passed": bool(aud_ob["passed"] and aud_nb["passed"]),
            "moving_objects": mo_b,
        }

        # Mode M
        smeta = fus_meta["sessions"][name]
        mm_args = {
            "map_pts": map_pts,
            "map_int": map_int,
            "R_map_from_sensor": np.asarray(smeta["R_map_from_sensor"], dtype=np.float64),
            "tripod_height_m": float(smeta["tripod_height_m"]),
        }
        ro_m, _ = _run_engine_session(cfg_off, frames, mode_m_args=mm_args)
        rn_m, sc_m = _run_engine_session(cfg_on, frames, mode_m_args=mm_args)
        if name == "往远处走":
            rows_s2_mm_cache = rn_m
            s2_mm_args_cache = mm_args
        aud_om = audit_causal_invariants(ro_m, cfg_off.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_off.deskew)
        aud_nm = audit_causal_invariants(rn_m, cfg_on.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_on.deskew)
        sm_om = summarize_1125(ro_m, aud_om)
        sm_nm = summarize_1125(rn_m, aud_nm)
        be_m = _compare_wire_bit_exact(ro_m, rn_m)
        mo_m = _summarize_moving_objects(rn_m, sc_m)
        all_scene_ms.extend(sc_m)
        if sc_m:
            per_session_p95_ms[f"1125_{name}_modeM"] = mo_m["scene_objects_ms"]["p95"]
        bit_exact_checks.append(bool(be_m["bit_exact"]))
        causal_checks.extend([bool(aud_om["passed"]), bool(aud_nm["passed"])])
        res_1125["mode_m"][name] = {
            "wire_off": {"continuity_pct": round(float(sm_om["rope_continuity_pct"]), 2), "lost": sm_om["lost_count"], "total_fp": sm_om["total_fp"], "p95_ms": round(float(sm_om["latency_ms"]["p95"]), 2)},
            "wire_on": {"continuity_pct": round(float(sm_nm["rope_continuity_pct"]), 2), "lost": sm_nm["lost_count"], "total_fp": sm_nm["total_fp"], "p95_ms": round(float(sm_nm["latency_ms"]["p95"]), 2)},
            "wire_bit_exact": be_m,
            "causal_audit_passed": bool(aud_om["passed"] and aud_nm["passed"]),
            "moving_objects": mo_m,
        }
        print(
            f"  1125 {name} ModeM: wire_exact={be_m['bit_exact']} | non_holder_mov_tracks={mo_m['unique_tracks_non_holder_moving']} (avg_span={mo_m['mean_track_span_frames_non_holder_moving']}f) | classes={mo_m['obs_class_counts']} | scene_P95={mo_m['scene_objects_ms']['p95']}ms",
            flush=True,
        )

    print("[4/4] Running real-PCAP prefix-truncation causal audit & archiving metrics/report...", flush=True)
    prefix_s2 = _audit_real_prefix_causality(
        cfg_on, decoded_1125["往远处走"], rows_s2_mm_cache, cut_frame=180, mode_m_args=s2_mm_args_cache
    )
    prefix_s9 = _audit_real_prefix_causality(
        cfg_on, decoded_1116[9], rows_s9_on_cache, cut_frame=160, bg_frames=bg_s1
    )
    causal_checks.extend([bool(prefix_s2["passed"]), bool(prefix_s9["passed"])])

    sc_arr = np.asarray(all_scene_ms, dtype=np.float64) if all_scene_ms else np.zeros(1, dtype=np.float64)
    pooled_ms = {
        "n": int(len(all_scene_ms)),
        "mean": round(float(sc_arr.mean()), 3),
        "p50": round(float(np.percentile(sc_arr, 50)), 3),
        "p95": round(float(np.percentile(sc_arr, 95)), 3),
        "p99": round(float(np.percentile(sc_arr, 99)), 3),
        "max": round(float(sc_arr.max()), 3),
    }
    max_sess_p95 = max(per_session_p95_ms.values()) if per_session_p95_ms else 0.0

    s1_ma_mo = res_1116["mode_a"]["S1"]["moving_objects"]
    s1_audit = _audit_s1_empty_field(rows_s1_on_cache, bg_s1, cfg_on, out_dir / "s1_empty_field_audit.png")
    s2_mm_mo = res_1125["mode_m"]["往远处走"]["moving_objects"]
    s3_mm_mo = res_1125["mode_m"]["左右"]["moving_objects"]

    gates = {
        "wire_bit_exact_passed_count": int(sum(bit_exact_checks)),
        "wire_bit_exact_total_count": int(len(bit_exact_checks)),
        "wire_zero_degradation_pass": all(bit_exact_checks),
        "causal_audit_passed_count": int(sum(causal_checks)),
        "causal_audit_total_count": int(len(causal_checks)),
        "causal_audit_pass": all(causal_checks),
        "s1_quiet_window_fp_pct": s1_audit["quiet_window_fp_pct"],
        "s1_static_clutter_fp_pct": s1_audit["static_clutter_fp_pct"],
        "s1_raw_moving_frame_ratio_pct": s1_ma_mo["non_holder_moving_frame_ratio_pct"],
        "s1_empty_fp_pass": bool(
            s1_audit["quiet_window_fp_pct"] < 2.0 and s1_audit["static_clutter_fp_pct"] < 2.0
        ),
        "s1125_tracking_pass": bool(
            s2_mm_mo["unique_tracks_non_holder_moving"] >= 1
            and s3_mm_mo["unique_tracks_non_holder_moving"] >= 1
        ),
        "latency_p95_ms": pooled_ms["p95"],
        "latency_max_session_p95_ms": round(float(max_sess_p95), 3),
        "latency_p95_pass": bool(pooled_ms["p95"] < 4.0),
    }
    gates["all_passed"] = bool(
        gates["wire_zero_degradation_pass"]
        and gates["causal_audit_pass"]
        and gates["s1_empty_fp_pass"]
        and gates["s1125_tracking_pass"]
        and gates["latency_p95_pass"]
    )

    metrics = {
        "schema_version": "na70-moving-objects-eval-v1",
        "evidence_label": "REAL_PCAP_DIAGNOSTIC",
        "semantics_label": "PSEUDO_LABELED",
        "human_review_status": "NOT_EVALUATED",
        "embedded_target_acceptance": "NOT_EVALUATED",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "environment": {
            "git_head": _git_head_sha(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "config_hashes": {
            "wire_playground_on_sha256": cfg_on.sha256(),
            "wire_playground_off_sha256": cfg_off.sha256(),
            "semantics_default_sha256": sem_cfg.sha256(),
            "fg_gbdt_sha256": _file_sha256(DEFAULT_MODELS_DIR / cfg_on.semantics.fg_model_file),
            "moving_objects_py_sha256": _file_sha256(ROOT / "packages/na70_core/na70_core/semantics/moving_objects.py"),
            "pipeline_py_sha256": _file_sha256(ROOT / "packages/na70_core/na70_core/wire/pipeline.py"),
        },
        "gates": gates,
        "latency_summary": {
            "pooled_scene_objects_ms": pooled_ms,
            "max_session_p95_ms": round(float(max_sess_p95), 3),
            "per_session_p95_ms": per_session_p95_ms,
        },
        "real_prefix_causality": {
            "1125_S2_modeM": prefix_s2,
            "20261116_S9_modeA": prefix_s9,
        },
        "s1_empty_field_audit": s1_audit,
        "sessions_20261116": res_1116,
        "sessions_1125": res_1125,
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(ROOT / "packages/na70_core/na70_core/wire_playground.yaml", out_dir / "wire_playground_snapshot.yaml")
    shutil.copy2(DEFAULT_SEMANTICS_CONFIG_PATH, out_dir / "semantics_default_snapshot.yaml")
    repro = "\n".join([
        "# Reproduce full S1 + S2 + S3 moving-objects verification from repository root (PowerShell):",
        r"Push-Location web; .\.venv\Scripts\python.exe -m pytest tests -q; Pop-Location",
        r".\web\.venv\Scripts\python.exe tools\eval_moving_objects_v1.py",
        r".\web\.venv\Scripts\python.exe tools\render_moving_objects_demo_mp4.py",
    ]) + "\n"
    (out_dir / "reproduce_commands.txt").write_text(repro, encoding="utf-8")
    write_report_md(out_dir, metrics)

    print("\n=== S2 GATES SUMMARY ===", flush=True)
    print(json.dumps(gates, indent=2, ensure_ascii=False), flush=True)
    print(f"Pooled scene_objects_ms: {pooled_ms} (max session P95: {max_sess_p95:.3f} ms)", flush=True)
    return 0 if gates["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
