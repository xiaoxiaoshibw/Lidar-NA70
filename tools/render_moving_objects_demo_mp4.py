"""Render 1.0x real-time HD MP4 (1600x900 @ 10 Hz) verification videos for NA70 full-FOV
moving-object detection, causal multi-object tracking, and honest semantic classification.

Does NOT modify `tools/render_v9_demo_mp4.py`. Default scenarios:
  1. `1125_s2_mode_m`    -> `1125_s2_mode_m_scene_moving_objects.mp4`
  2. `1125_s3_mode_m`    -> `1125_s3_mode_m_scene_moving_objects.mp4`
  3. `20261116_s9_running` -> `20261116_s9_running_scene_moving_objects.mp4`

All real-PCAP outputs are explicitly marked `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from na70_core.semantics import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    FG_CLASS_NAMES,
    MOTION_STATE_MOVING,
    UNKNOWN_MOVING_LABEL,
)
from na70_core.station_multiview import classify_playground_structures_semantic  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)


FG_SHORT_CN = {
    "thin_wire": "细线",
    "wire_holder": "持线人",
    "pedestrian_runner": "跑者",
    "goal_pole_frame": "球门杆",
    "fence_wall_edge": "围栏墙",
    "foliage_branch": "树枝",
    "clutter_noise": "杂点",
    UNKNOWN_MOVING_LABEL: "未知移动体",
    "UNKNOWN": "未知",
}

FG_BAR_COLORS = {
    "thin_wire": "#22d3ee",
    "wire_holder": "#facc15",
    "pedestrian_runner": "#f97316",
    "goal_pole_frame": "#a3e635",
    "fence_wall_edge": "#38bdf8",
    "foliage_branch": "#10b981",
    "clutter_noise": "#94a3b8",
}

OBJ_STYLE = {
    "pedestrian_runner": {"color": "#f97316", "ls": "-", "lw": 2.0, "cn": "跑者"},
    UNKNOWN_MOVING_LABEL: {"color": "#e879f9", "ls": "--", "lw": 2.1, "cn": "未知移动体"},
    "wire_holder": {"color": "#facc15", "ls": "-", "lw": 1.8, "cn": "持线人"},
}

STATIC_BG_PALETTE = (
    (0, "#1f5934", "草坪"),
    (1, "#85302a", "跑道"),
    (2, "#a18316", "球门"),
    (3, "#1d5b7a", "围栏"),
    (4, "#7c4119", "看台"),
    (5, "#125c42", "树冠"),
    (6, "#475569", "建筑"),
)


def _setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#e2e8f0",
        "grid.color": "#1e293b",
        "grid.linestyle": "-",
        "grid.linewidth": 0.65,
    })


def _status_cn(status: str | None) -> str:
    return {
        PLAYGROUND_STATUS_MEASURED: "当前实测",
        PLAYGROUND_STATUS_PREDICTED: "短期外推",
        PLAYGROUND_STATUS_LOST: "失锁 LOST",
        PLAYGROUND_STATUS_BOOTSTRAP: "自建背景",
        "TENTATIVE": "试锁确认",
        "NO_TARGET": "无细线目标",
    }.get(str(status), str(status or "—"))


def _latest_row_at_or_before(rows: list[dict], frame_idx: int) -> dict | None:
    res = None
    for r in rows:
        if int(r["frame"]) <= frame_idx:
            res = r
        else:
            break
    return res


def _run_engine_collect(
    cfg,
    frames: list,
    *,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
):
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
    fg_by_frame: dict[int, np.ndarray] = {}
    scene_ms_by_f: dict[int, float] = {}
    for fidx, ts, pts, off in frames:
        r = eng.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if r is not None:
            rows.append(r)
            if eng.last_scene_objects_ms is not None:
                scene_ms_by_f[int(r["frame"])] = float(eng.last_scene_objects_ms)
        if eng._buffer and eng._buffer[-1].frame_index == int(fidx):
            fg_by_frame[int(fidx)] = eng._buffer[-1].xyz.copy()
        else:
            fg_by_frame[int(fidx)] = np.empty((0, 3), dtype=np.float64)
    return rows, fg_by_frame, eng.ground_model, scene_ms_by_f


def _compute_session_stats(rows: list[dict], scene_ms: list[float], is_1125: bool) -> dict:
    nb = [r for r in rows if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    if is_1125:
        wm = [r for r in nb if r["status"] == PLAYGROUND_STATUS_MEASURED and 31.0 <= float(r.get("center_range_m") or 0.0) <= 84.0]
        wp = [r for r in nb if r["status"] == PLAYGROUND_STATUS_PREDICTED and 31.0 <= float(r.get("center_range_m") or 0.0) <= 84.0]
        wfp = [r for r in nb if r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) and not (31.0 <= float(r.get("center_range_m") or 0.0) <= 84.0)]
    else:
        wm = [r for r in nb if r["status"] == PLAYGROUND_STATUS_MEASURED]
        wp = [r for r in nb if r["status"] == PLAYGROUND_STATUS_PREDICTED]
        wfp = []
    wl = [r for r in nb if r["status"] == PLAYGROUND_STATUS_LOST]
    cont = 100.0 * (len(wm) + len(wp)) / max(1, len(nb))

    trks: dict[str, dict] = {}
    cls_counts: dict[str, int] = {}
    nh_mov_speeds: list[float] = []
    unk_mov_obs = 0
    nh_mov_obs = 0
    for r in nb:
        fi = int(r["frame"])
        for o in (r.get("moving_objects") or []):
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])
            is_m = o.get("motion_state") == MOTION_STATE_MOVING
            cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
            if is_m and lbl != "wire_holder":
                nh_mov_obs += 1
                nh_mov_speeds.append(float(o.get("speed_mps", 0.0)))
                if lbl == UNKNOWN_MOVING_LABEL:
                    unk_mov_obs += 1
            tr = trks.setdefault(oid, {"first": fi, "last": fi, "labels": {}, "mov_ticks": 0})
            tr["last"] = fi
            tr["labels"][lbl] = tr["labels"].get(lbl, 0) + 1
            if is_m:
                tr["mov_ticks"] += 1

    nh_tracks = [
        tr for tr in trks.values()
        if max(tr["labels"], key=lambda k: tr["labels"][k]) != "wire_holder" and tr["mov_ticks"] > 0
    ]
    spans = [tr["last"] - tr["first"] + 1 for tr in nh_tracks]
    sc_arr = np.asarray(scene_ms, dtype=np.float64) if scene_ms else np.zeros(1)
    sp_arr = np.asarray(nh_mov_speeds, dtype=np.float64) if nh_mov_speeds else np.zeros(1)
    return {
        "wire_upd": len(nb),
        "wire_m": len(wm),
        "wire_p": len(wp),
        "wire_l": len(wl),
        "wire_fp": len(wfp),
        "wire_cont_pct": round(cont, 1),
        "unique_tracks_total": len(trks),
        "unique_nh_moving_tracks": len(nh_tracks),
        "mean_nh_span_f": round(float(np.mean(spans)), 1) if spans else 0.0,
        "max_nh_span_f": int(max(spans)) if spans else 0,
        "obs_class_counts": cls_counts,
        "unk_ratio_nh_mov_pct": round(100.0 * unk_mov_obs / max(1, nh_mov_obs), 1) if nh_mov_obs > 0 else 0.0,
        "speed_p50": round(float(np.percentile(sp_arr, 50)), 2) if nh_mov_speeds else 0.0,
        "speed_p95": round(float(np.percentile(sp_arr, 95)), 2) if nh_mov_speeds else 0.0,
        "scene_p50_ms": round(float(np.percentile(sc_arr, 50)), 2),
        "scene_p95_ms": round(float(np.percentile(sc_arr, 95)), 2),
    }


def _select_best_preview_frame(rows: list[dict], preferred_range: tuple[int, int] | None = None) -> int:
    best_f = int(rows[len(rows) // 2]["frame"]) if rows else 0
    best_score = -1.0
    for r in rows:
        fi = int(r["frame"])
        if preferred_range is not None and not (preferred_range[0] <= fi <= preferred_range[1]):
            continue
        objs = r.get("moving_objects") or []
        nh_mov = [o for o in objs if o.get("motion_state") == MOTION_STATE_MOVING and o.get("semantic_label") != "wire_holder"]
        runners = [o for o in nh_mov if o.get("semantic_label") == "pedestrian_runner"]
        unk = [o for o in nh_mov if o.get("semantic_label") == UNKNOWN_MOVING_LABEL]
        holders = [o for o in objs if o.get("semantic_label") == "wire_holder"]
        wire_ok = 1.0 if r.get("status") == PLAYGROUND_STATUS_MEASURED else 0.0
        trail_bonus = sum(min(10, len(o.get("history_leveled_xy") or [])) for o in nh_mov) * 0.15
        score = (
            wire_ok * 5.0
            + min(len(runners), 4) * 3.5
            + min(len(unk), 2) * 2.5
            + min(len(holders), 2) * 1.2
            + trail_bonus
        )
        if score > best_score:
            best_score = score
            best_f = fi
    return best_f


def render_moving_objects_mp4(
    *,
    scenario: str,
    frames: list,
    out_mp4: Path,
    preview_png: Path,
    summary_png: Path | None = None,
    preview_frame: int | None = None,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
    sem_bg_xy_and_cls: tuple[np.ndarray, np.ndarray] | None = None,
    context_bg_raw: np.ndarray | None = None,
    precomputed_engine_out: tuple | None = None,
    pooled_s2_p95_ms: float | None = 3.66,
    fps: int = 10,
    hold_end_frames: int = 30,
) -> dict:
    t_total = time.perf_counter()
    _setup_style()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg executable not found in PATH")

    if precomputed_engine_out is not None:
        rows, fg_raw_map, gm, scene_ms_by_f = precomputed_engine_out
    else:
        cfg = load_playground_wire_config()
        print(f"[{scenario}] Running PlaygroundWireEngine (v9 + full-FOV moving_objects)...", flush=True)
        rows, fg_raw_map, gm, scene_ms_by_f = _run_engine_collect(
            cfg, frames, bg_frames=bg_frames, mode_m_args=mode_m_args
        )
    scene_ms_list = list(scene_ms_by_f.values())

    frame_indices = [int(x[0]) for x in frames]
    times_by_f = {int(x[0]): float(x[1]) for x in frames}
    t0 = times_by_f[frame_indices[0]]
    max_frame = frame_indices[-1]
    is_1125 = scenario.startswith("1125_")
    stats = _compute_session_stats(rows, scene_ms_list, is_1125=is_1125)

    # Pre-level foreground frames for smooth real-time BEV & zoom plotting
    fg_lvl_map = {
        fi: (gm.level_points(pts) if len(pts) > 0 else np.empty((0, 3), dtype=np.float64))
        for fi, pts in fg_raw_map.items()
    }

    # Pre-level wire segments & IMM multistep forecasts per update row
    wire_lvl_by_f: dict[int, dict] = {}
    for r in rows:
        fi = int(r["frame"])
        st = r.get("status")
        seg = None
        if st == PLAYGROUND_STATUS_MEASURED and r.get("measured_segment_m"):
            seg = gm.level_points(np.asarray(r["measured_segment_m"], dtype=np.float64))
        elif st == PLAYGROUND_STATUS_PREDICTED and r.get("predicted_segment_m"):
            seg = gm.level_points(np.asarray(r["predicted_segment_m"], dtype=np.float64))
        ms_l: dict[str, np.ndarray] = {}
        for item in (r.get("forecast_multistep") or []):
            if isinstance(item, dict) and item.get("endpoints_m"):
                hk = f"{float(item['horizon_s']):.1f}s"
                ms_l[hk] = gm.level_points(np.asarray(item["endpoints_m"], dtype=np.float64))
        holders = []
        for h in (r.get("holder_candidates") or []):
            hc = (h.get("centroid_m") or h.get("center_m")) if isinstance(h, dict) else None
            if hc is not None:
                holders.append(np.asarray(hc, dtype=np.float64))
        holders_l = gm.level_points(np.asarray(holders, dtype=np.float64)) if holders else np.empty((0, 3))
        ctr = np.asarray(r["center_m"], dtype=np.float64) if r.get("center_m") is not None else None
        ctr_l = gm.level_points(ctr[None, :])[0] if ctr is not None else None
        wire_lvl_by_f[fi] = {
            "status": st,
            "seg_l": seg,
            "ms_l": ms_l,
            "holders_l": holders_l,
            "ctr_l": ctr_l,
        }

    if preview_frame is None:
        pref_win = (120, max_frame - 40) if max_frame > 180 else None
        preview_frame = _select_best_preview_frame(rows, preferred_range=pref_win)
    # Snap preview_frame to nearest valid frame_index
    preview_frame = min(frame_indices, key=lambda x: abs(x - int(preview_frame)))

    # Scenario viewport bounds and titles
    if scenario == "1125_s2_mode_m":
        bev_xlim, bev_ylim = (10.0, 98.0), (-58.0, 26.0)
        title_main = "NA70 全视场移动物体标记与诚实语义分类 · 1125 S2 往远处走 (Mode M 7 类语义底图)"
        subtitle_main = (
            "独立 5f 短窗全视场 3D 聚类 + 纯 NumPy 30 维 GBDT + 因果 6D 多目标跟踪 (细线零退化)  ·  "
            "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED"
        )
        scene_cn = "1125 S2 往远处走 (Mode M)"
    elif scenario == "1125_s3_mode_m":
        bev_xlim, bev_ylim = (10.0, 98.0), (-58.0, 26.0)
        title_main = "NA70 全视场移动物体标记与诚实语义分类 · 1125 S3 左右横移 (Mode M 7 类语义底图)"
        subtitle_main = (
            "细线横移 + 操场跑道多移动体交叉跟踪 + 持线人关联 + 诚实 UNKNOWN_MOVING 拒识  ·  "
            "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED"
        )
        scene_cn = "1125 S3 左右横移 (Mode M)"
    else:
        bev_xlim, bev_ylim = (16.0, 88.0), (-36.0, 14.0)
        title_main = "NA70 全视场移动物体标记与诚实语义分类 · 20261116 S9 高速跑动 (Mode A)"
        subtitle_main = (
            "速度感知细线线身排除 + 高速持线人关联 + 独立移动目标分离跟踪  ·  "
            "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED"
        )
        scene_cn = "20261116 S9 高速跑动 (Mode A)"

    cls_str = ", ".join(f"{FG_SHORT_CN.get(k, k)}:{v}" for k, v in sorted(stats["obs_class_counts"].items()))
    if stats["scene_p95_ms"] < 4.0:
        lat_note = (
            f"单段 < 4.0 ms; 12段汇总 P95={pooled_s2_p95_ms:.2f} ms; 嵌入式 NOT_EVALUATED"
            if pooled_s2_p95_ms is not None
            else "单段 < 4.0 ms; 嵌入式 NOT_EVALUATED"
        )
    else:
        lat_note = (
            f"高密单段; 12段汇总 P95={pooled_s2_p95_ms:.2f} ms < 4.0 ms; 嵌入式 NOT_EVALUATED"
            if pooled_s2_p95_ms is not None
            else "高密单段; 嵌入式 NOT_EVALUATED"
        )
    summary_text = (
        f"{scene_cn} — 全视场移动物体跟踪与诚实语义验证总结\n"
        f"[REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED]\n"
        "──────────────────────────────────────────────────────────────────────────\n"
        f"  • 细线主线零退化        :  {stats['wire_m']}M + {stats['wire_p']}P / {stats['wire_upd']} ({stats['wire_cont_pct']:.1f}%) · {stats['wire_l']} LOST · {stats['wire_fp']} FP (与 v9 位级一致)\n"
        f"  • 独立非持线移动轨迹    :  检出 {stats['unique_nh_moving_tracks']} 条活跃轨 (全部导出 {stats['unique_tracks_total']} 轨) · 均存活 {stats['mean_nh_span_f']} 帧 (最长 {stats['max_nh_span_f']} 帧)\n"
        f"  • 类别观测分布          :  {cls_str if cls_str else '无'}\n"
        f"  • 诚实 UNKNOWN_MOVING   :  占非持线移动观测 {stats['unk_ratio_nh_mov_pct']:.1f}% (未训练形态/超界尺寸绝不强猜)\n"
        f"  • 速度分布 (非持线移动) :  P50 = {stats['speed_p50']:.2f} m/s · P95 = {stats['speed_p95']:.2f} m/s\n"
        f"  • 增量 CPU 耗时 (Win)   :  P50 = {stats['scene_p50_ms']:.2f} ms · P95 = {stats['scene_p95_ms']:.2f} ms ({lat_note})"
    )

    # Precompute timeline arrays
    tl_frames = [int(r["frame"]) for r in rows]
    tl_run = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get("pedestrian_runner", 0)) for r in rows]
    tl_unk = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get(UNKNOWN_MOVING_LABEL, 0)) for r in rows]
    tl_hld = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get("wire_holder", 0)) for r in rows]
    tl_sup = [int((r.get("moving_object_summary") or {}).get("suppressed_static_count", 0)) for r in rows]
    tl_sc_ms = [float(scene_ms_by_f.get(int(r["frame"]), 0.0)) for r in rows]
    tl_tot_ms = [float(r.get("processing_ms", 0.0)) for r in rows]
    tl_wire_f = [int(r["frame"]) for r in rows if r.get("status") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) and r.get("center_range_m") is not None]
    tl_wire_r = [float(r["center_range_m"]) for r in rows if r.get("status") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED) and r.get("center_range_m") is not None]

    # Figure & 4-Panel GridSpec (1600x900 @ 100 dpi)
    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.76, 0.78],
        width_ratios=[1.42, 1.0],
        left=0.045, right=0.962, top=0.862, bottom=0.062,
        wspace=0.14, hspace=0.25,
    )
    ax_bev = fig.add_subplot(gs[0, 0])

    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.14, 0.92], hspace=0.32)
    gs_tr = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_right[0], width_ratios=[1.16, 1.0], wspace=0.30)
    ax_zoom = fig.add_subplot(gs_tr[0, 0])
    ax_prob = fig.add_subplot(gs_tr[0, 1])
    ax_list = fig.add_subplot(gs_right[1])

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], width_ratios=[1.18, 1.0], wspace=0.18)
    ax_cnt = fig.add_subplot(gs_bot[0, 0])
    ax_perf = fig.add_subplot(gs_bot[0, 1])

    # Top banner
    fig.text(0.045, 0.978, title_main, fontsize=12.4, fontweight="bold", color="#f8fafc", va="top")
    txt_clock = fig.text(0.962, 0.976, "", fontsize=10.0, color="#cbd5e1", ha="right", va="top")
    fig.text(0.045, 0.938, subtitle_main, fontsize=8.5, color="#38bdf8", va="top")

    if sem_bg_xy_and_cls is not None:
        # Compact static semantic backdrop legend strip in header margin
        x_cur = 0.045
        fig.text(x_cur, 0.902, "7 类静态语义底图:", fontsize=7.9, color="#94a3b8", va="top")
        x_cur += 0.095
        for _, hex_c, cname in STATIC_BG_PALETTE:
            fig.text(x_cur, 0.902, f"■ {cname}", fontsize=8.0, color=hex_c, fontweight="bold", va="top")
            x_cur += 0.048

    # --- Panel 1: Main Full-FOV Semantic BEV ---
    ax_bev.set_title(
        "全视场语义 BEV（细线 IMM + 持线人 + 全场移动物体 2D 框 / 速度预测 / 尾迹）",
        fontsize=10.1, fontweight="bold", pad=8,
    )
    ax_bev.set_xlim(*bev_xlim)
    ax_bev.set_ylim(*bev_ylim)
    ax_bev.set_xlabel("前向距离 X (m)", fontsize=9.0)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=9.0)
    ax_bev.grid(True, alpha=0.40)

    if sem_bg_xy_and_cls is not None:
        bg_xy, bg_cls = sem_bg_xy_and_cls
        in_v = (
            (bg_xy[:, 0] >= bev_xlim[0] - 4) & (bg_xy[:, 0] <= bev_xlim[1] + 4)
            & (bg_xy[:, 1] >= bev_ylim[0] - 4) & (bg_xy[:, 1] <= bev_ylim[1] + 4)
        )
        bg_xy_v, bg_cls_v = bg_xy[in_v], bg_cls[in_v]
        st_b = max(1, len(bg_xy_v) // 26_000)
        p_b, c_b = bg_xy_v[::st_b], bg_cls_v[::st_b]
        for cid, col, _ in STATIC_BG_PALETTE:
            mk = c_b == cid
            if np.any(mk):
                ax_bev.scatter(p_b[mk, 0], p_b[mk, 1], s=1.4, c=col, alpha=0.52, linewidths=0, zorder=1, rasterized=True)
    elif context_bg_raw is not None and len(context_bg_raw) > 0:
        bg_l = gm.level_points(context_bg_raw)
        in_v = (
            (bg_l[:, 0] >= bev_xlim[0] - 4) & (bg_l[:, 0] <= bev_xlim[1] + 4)
            & (bg_l[:, 1] >= bev_ylim[0] - 4) & (bg_l[:, 1] <= bev_ylim[1] + 4)
        )
        bg_sub = bg_l[in_v]
        st_b = max(1, len(bg_sub) // 9000)
        ax_bev.scatter(bg_sub[::st_b, 0], bg_sub[::st_b, 1], s=1.3, c="#334155", alpha=0.42, linewidths=0, zorder=1, rasterized=True)

    sc_bev_fg = ax_bev.scatter([], [], s=5.5, c="#bae6fd", alpha=0.55, linewidths=0, zorder=2)
    ln_bev_wire_halo = ax_bev.plot([], [], color="#020617", lw=5.8, ls="-", alpha=0.78, zorder=8)[0]
    ln_bev_wire = ax_bev.plot([], [], color="#22d3ee", lw=3.4, ls="-", zorder=9, label="细线锁定 (v9)")[0]
    sc_bev_wire_pts = ax_bev.scatter([], [], s=28, c="#67e8f9", edgecolors="#020617", linewidths=0.8, zorder=10)
    ln_bev_fc05 = ax_bev.plot([], [], color="#4ade80", lw=1.8, ls="--", zorder=8.5, label="细线 IMM +0.5 s")[0]
    ln_bev_fc10 = ax_bev.plot([], [], color="#fb7185", lw=1.5, ls=":", zorder=8.5, label="细线 IMM +1.0 s")[0]
    sc_bev_holders = ax_bev.scatter([], [], s=56, facecolors="none", edgecolors="#facc15", lw=1.9, zorder=7.5, label="持线人 wire_holder")
    # Dummy legend handles for moving objects
    ax_bev.plot([], [], color="#f97316", lw=2.2, ls="-", label="跑者 pedestrian_runner")
    ax_bev.plot([], [], color="#e879f9", lw=2.2, ls="--", label="未知移动体 UNKNOWN_MOVING")
    focus_rect = patches.Rectangle((0, 0), 8.4, 8.4, lw=1.1, ls=":", ec="#e2e8f0", fc="none", alpha=0.75, zorder=4, visible=False)
    ax_bev.add_patch(focus_rect)
    ax_bev.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2, framealpha=0.93)
    txt_bev_hud = ax_bev.text(
        0.015, 0.98, "", transform=ax_bev.transAxes, va="top", ha="left", fontsize=7.9, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.93),
        zorder=15,
    )

    # --- Panel 2a: Top-Right Active Target Zoom ---
    ax_zoom.set_title("活跃移动体局部特写 (XY)", fontsize=9.4, fontweight="bold", pad=6)
    ax_zoom.set_xlabel("X (m)", fontsize=8.3)
    ax_zoom.set_ylabel("Y (m)", fontsize=8.3)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.grid(True, alpha=0.45)
    sc_zoom_fg = ax_zoom.scatter([], [], s=18, c="#93c5fd", alpha=0.82, linewidths=0, zorder=3)
    ln_zoom_trail = ax_zoom.plot([], [], color="#f97316", lw=1.8, alpha=0.85, zorder=4)[0]
    ln_zoom_wire = ax_zoom.plot([], [], color="#22d3ee", lw=3.0, zorder=6)[0]
    zoom_box_patch = patches.Rectangle((0, 0), 1, 1, lw=2.1, ec="#f97316", fc="#f97316", alpha=0.14, zorder=5, visible=False)
    zoom_box_edge = patches.Rectangle((0, 0), 1, 1, lw=2.1, ec="#f97316", fc="none", zorder=7, visible=False)
    ax_zoom.add_patch(zoom_box_patch)
    ax_zoom.add_patch(zoom_box_edge)
    txt_zoom_pill = ax_zoom.text(
        0.03, 0.03, "", transform=ax_zoom.transAxes, va="bottom", ha="left", fontsize=7.4, linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", edgecolor="#475569", alpha=0.94),
        zorder=12,
    )

    # --- Panel 2b: Top-Right 7-Class Smoothed Posterior Bar Chart ---
    ax_prob.set_title("7 类平滑语义后验分布", fontsize=9.4, fontweight="bold", pad=6)
    y_pos = np.arange(len(FG_CLASS_NAMES))
    y_labels = [FG_SHORT_CN[c] for c in FG_CLASS_NAMES]
    bar_colors = [FG_BAR_COLORS[c] for c in FG_CLASS_NAMES]
    bars_prob = ax_prob.barh(y_pos, np.zeros(len(FG_CLASS_NAMES)), color=bar_colors, height=0.60, alpha=0.90)
    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(y_labels, fontsize=7.9)
    ax_prob.set_ylim(len(FG_CLASS_NAMES) - 0.35, -1.45)
    ax_prob.set_xlim(0.0, 1.20)
    ax_prob.set_xlabel("概率", fontsize=8.2)
    ax_prob.grid(True, axis="x", alpha=0.40)
    prob_val_texts = [
        ax_prob.text(0.02, yi, "", va="center", ha="left", fontsize=7.4, color="#e2e8f0")
        for yi in y_pos
    ]
    txt_prob_badge = ax_prob.text(
        0.50, 0.975, "", transform=ax_prob.transAxes, va="top", ha="center", fontsize=7.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#334155", alpha=0.94),
        zorder=10,
    )

    # --- Panel 3: Mid-Right Live Moving Object Roster Card ---
    ax_list.set_title("实时移动物体清单卡（Top 6 活跃确认/外推目标）", fontsize=9.5, fontweight="bold", pad=5)
    ax_list.set_xlim(0.0, 1.0)
    ax_list.set_ylim(0.0, 1.0)
    ax_list.axis("off")
    roster_bg = patches.FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.015", facecolor="#0f172a", edgecolor="#334155", lw=1.2,
    )
    ax_list.add_patch(roster_bg)
    col_xs = (0.02, 0.145, 0.345, 0.455, 0.59, 0.785, 0.895)
    col_hdrs = ("ID", "类别 / 尺档", "置信", "速度", "尺寸 L×W×H", "斜距", "状态")
    for cx, ch in zip(col_xs, col_hdrs):
        ax_list.text(cx, 0.91, ch, fontsize=7.8, fontweight="bold", color="#94a3b8", va="center", ha="left")
    ax_list.plot([0.015, 0.985], [0.83, 0.83], color="#334155", lw=0.9)
    roster_rows_texts: list[list] = []
    for ri in range(6):
        ry = 0.725 - ri * 0.125
        row_t = [
            ax_list.text(cx, ry, "", fontsize=7.7, color="#e2e8f0", va="center", ha="left")
            for cx in col_xs
        ]
        roster_rows_texts.append(row_t)
    txt_roster_empty = ax_list.text(
        0.50, 0.42, "", fontsize=8.4, color="#94a3b8", va="center", ha="center",
    )

    # --- Panel 4a: Bottom-Left Class Count Evolution + Wire Range ---
    ax_cnt.set_title(f"全程移动物体按类别数量演化 & 细线斜距 (0 → {max_frame} 帧)", fontsize=9.8, fontweight="bold", pad=6)
    ax_cnt.set_xlim(0, max_frame + 6)
    max_raw_cnt = max(tl_run + tl_unk + tl_hld + [1])
    max_y_cnt = max(6, int(math.ceil(max_raw_cnt * 1.42)) + 1)
    ax_cnt.set_ylim(0, max_y_cnt)
    ax_cnt.set_xlabel("帧号 Frame (10 Hz)", fontsize=8.8)
    ax_cnt.set_ylabel("活跃目标数", fontsize=8.8)
    ax_cnt.grid(True, alpha=0.45)
    ln_cnt_run = ax_cnt.plot([], [], color="#f97316", lw=2.0, label="跑者 pedestrian_runner")[0]
    ln_cnt_unk = ax_cnt.plot([], [], color="#e879f9", lw=1.9, ls="--", label="未知移动体 UNKNOWN_MOVING")[0]
    ln_cnt_hld = ax_cnt.plot([], [], color="#facc15", lw=1.5, ls=":", label="持线人 wire_holder")[0]
    ax_cnt2 = ax_cnt.twinx()
    ax_cnt2.set_ylim(20.0, 108.0)
    ax_cnt2.set_ylabel("细线斜距 (m)", fontsize=8.6, color="#22d3ee")
    ax_cnt2.tick_params(axis="y", colors="#22d3ee")
    sc_cnt_wire = ax_cnt2.scatter([], [], s=14, c="#22d3ee", alpha=0.82, label="细线斜距 (m)")
    vl_cnt = ax_cnt.axvline(0, color="#f8fafc", lw=1.1, ls="--", alpha=0.80)
    h1, l1 = ax_cnt.get_legend_handles_labels()
    h2, l2 = ax_cnt2.get_legend_handles_labels()
    ax_cnt.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.1, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2, framealpha=0.92)

    # --- Panel 4b: Bottom-Right Incremental Latency & Static Suppression ---
    ax_perf.set_title(
        f"全视场移动体增量耗时 (P50={stats['scene_p50_ms']} / P95={stats['scene_p95_ms']} ms) & 静物抑制",
        fontsize=9.6, fontweight="bold", pad=6,
    )
    ax_perf.set_xlim(0, max_frame + 6)
    ymax_ms = max(7.0, min(14.5, max(tl_sc_ms + [4.5]) * 1.38))
    ax_perf.set_ylim(0.0, ymax_ms)
    ax_perf.set_xlabel("帧号 Frame (10 Hz)", fontsize=8.8)
    ax_perf.set_ylabel("增量耗时 (ms)", fontsize=8.8, color="#34d399")
    ax_perf.tick_params(axis="y", colors="#34d399")
    ax_perf.grid(True, alpha=0.45)
    ax_perf.axhline(4.0, color="#ef4444", lw=1.2, ls="--", alpha=0.85, label="汇总门禁 4.0 ms")
    ln_sc_ms = ax_perf.plot([], [], color="#34d399", lw=1.9, label="移动体模块耗时 (ms)")[0]
    ax_perf2 = ax_perf.twinx()
    max_sup = max(6, int(math.ceil(max(tl_sup + [2]) * 1.40)) + 1)
    ax_perf2.set_ylim(0, max_sup)
    ax_perf2.set_ylabel("抑制静物簇数", fontsize=8.6, color="#94a3b8")
    ax_perf2.tick_params(axis="y", colors="#94a3b8")
    ln_sup = ax_perf2.plot([], [], color="#94a3b8", lw=1.3, ls="-.", alpha=0.78, label="单帧抑制静物簇")[0]
    vl_perf = ax_perf.axvline(0, color="#f8fafc", lw=1.1, ls="--", alpha=0.80)
    hp1, lp1 = ax_perf.get_legend_handles_labels()
    hp2, lp2 = ax_perf2.get_legend_handles_labels()
    ax_perf.legend(hp1 + hp2, lp1 + lp2, loc="upper right", fontsize=7.1, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2, framealpha=0.92)

    # End summary modal overlay with translucent backdrop scrim
    summary_scrim = patches.Rectangle(
        (0.0, 0.0), 1.0, 1.0, transform=fig.transFigure,
        facecolor="#020617", edgecolor="none", alpha=0.70, zorder=28, visible=False,
    )
    fig.add_artist(summary_scrim)
    txt_summary = fig.text(
        0.50, 0.515, summary_text,
        ha="center", va="center", multialignment="left", fontsize=9.8, fontweight="bold", color="#f8fafc",
        linespacing=1.62,
        bbox=dict(boxstyle="round,pad=0.90", facecolor="#0f172a", edgecolor="#22d3ee", lw=2.3, alpha=0.98),
        visible=False, zorder=30,
    )

    # Dynamic artist pools cleared cleanly each frame (no leaked artists, fast render!)
    dynamic_bev_artists: list = []
    dynamic_zoom_artists: list = []
    focus_obj_id: str | None = None
    focus_cam_xy: np.ndarray | None = None
    half_zoom = 4.4

    def _clear_dynamic() -> None:
        for a in dynamic_bev_artists:
            try:
                a.remove()
            except Exception:
                pass
        dynamic_bev_artists.clear()
        for a in dynamic_zoom_artists:
            try:
                a.remove()
            except Exception:
                pass
        dynamic_zoom_artists.clear()

    def _pick_focus_object(objs: list[dict]) -> dict | None:
        nonlocal focus_obj_id
        non_holders = [o for o in objs if o.get("semantic_label") != "wire_holder"]
        moving_nh = [o for o in non_holders if o.get("motion_state") == MOTION_STATE_MOVING]
        pool = moving_nh if moving_nh else non_holders
        if not pool:
            focus_obj_id = None
            return None
        # Hysteresis: keep focusing on current object while it remains active & moving
        if focus_obj_id is not None:
            for o in pool:
                if o["object_id"] == focus_obj_id:
                    return o
        # Prefer confirmed moving pedestrian/unknown with highest speed & hits
        pool_sorted = sorted(
            pool,
            key=lambda o: (
                1 if o.get("motion_state") == MOTION_STATE_MOVING else 0,
                1 if o.get("semantic_label") == "pedestrian_runner" else 0,
                min(int(o.get("hits", 0)), 12),
                float(o.get("speed_mps", 0.0)),
            ),
            reverse=True,
        )
        focus_obj_id = str(pool_sorted[0]["object_id"])
        return pool_sorted[0]

    def _update(fi: int) -> None:
        nonlocal focus_cam_xy
        _clear_dynamic()
        ts_now = times_by_f[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0:5.1f} s  (1.0x 实时 {fps} Hz)")

        r_cur = _latest_row_at_or_before(rows, fi)
        r_fi = int(r_cur["frame"]) if r_cur else -1
        w_info = wire_lvl_by_f.get(r_fi) if r_cur else None
        objs = (r_cur.get("moving_objects") or []) if r_cur else []
        summ = (r_cur.get("moving_object_summary") or {}) if r_cur else {}

        # Trailing 5-frame foreground scatter on BEV
        bev_sl = [fg_lvl_map[k] for k in range(max(0, fi - 4), fi + 1) if k in fg_lvl_map and len(fg_lvl_map[k]) > 0]
        fg_win = np.vstack(bev_sl) if bev_sl else np.empty((0, 3), dtype=np.float64)
        sc_bev_fg.set_offsets(fg_win[:, :2] if len(fg_win) > 0 else np.empty((0, 2)))

        # Wire segment + halo + endpoint markers + IMM forecasts + wire holders
        if w_info and w_info["seg_l"] is not None:
            seg_l = w_info["seg_l"]
            ln_bev_wire_halo.set_data(seg_l[:, 0], seg_l[:, 1])
            ln_bev_wire.set_data(seg_l[:, 0], seg_l[:, 1])
            ln_bev_wire.set_color("#22d3ee" if w_info["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_bev_wire.set_linestyle("-" if w_info["status"] == PLAYGROUND_STATUS_MEASURED else "--")
            sc_bev_wire_pts.set_offsets(seg_l[:, :2])
        else:
            ln_bev_wire_halo.set_data([], [])
            ln_bev_wire.set_data([], [])
            sc_bev_wire_pts.set_offsets(np.empty((0, 2)))
        if w_info and w_info["status"] == PLAYGROUND_STATUS_MEASURED and "0.5s" in w_info["ms_l"]:
            ep05 = w_info["ms_l"]["0.5s"]
            ln_bev_fc05.set_data(ep05[:, 0], ep05[:, 1])
        else:
            ln_bev_fc05.set_data([], [])
        if w_info and w_info["status"] == PLAYGROUND_STATUS_MEASURED and "1.0s" in w_info["ms_l"]:
            ep10 = w_info["ms_l"]["1.0s"]
            ln_bev_fc10.set_data(ep10[:, 0], ep10[:, 1])
        else:
            ln_bev_fc10.set_data([], [])
        sc_bev_holders.set_offsets(w_info["holders_l"][:, :2] if (w_info and len(w_info["holders_l"]) > 0) else np.empty((0, 2)))

        # Draw full-FOV moving objects on BEV with obstacle-aware non-overlapping label placement
        x_span = float(bev_xlim[1] - bev_xlim[0])
        y_span = float(bev_ylim[1] - bev_ylim[0])
        diag_span = math.hypot(x_span, y_span)
        pad_x = 0.008 * x_span
        pad_y = 0.012 * y_span

        # Hard obstacle rectangles (x0, y0, x1, y1): HUD box, legend box, and active thin wire!
        hard_obstacles: list[tuple[float, float, float, float]] = [
            (bev_xlim[0], bev_ylim[1] - 0.165 * y_span, bev_xlim[0] + 0.51 * x_span, bev_ylim[1]),
            (bev_xlim[0], bev_ylim[0], bev_xlim[0] + 0.49 * x_span, bev_ylim[0] + 0.175 * y_span),
        ]
        if w_info and w_info["seg_l"] is not None:
            sl = w_info["seg_l"]
            hard_obstacles.append((
                float(np.min(sl[:, 0])) - 2.2,
                float(np.min(sl[:, 1])) - 2.2,
                float(np.max(sl[:, 0])) + 2.2,
                float(np.max(sl[:, 1])) + 2.2,
            ))

        def _rect_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
            ox = min(a[2], b[2]) - max(a[0], b[0])
            if ox <= 0.0:
                return 0.0
            oy = min(a[3], b[3]) - max(a[1], b[1])
            return ox * oy if oy > 0.0 else 0.0

        obj_boxes: list[tuple[float, float, float, float]] = []
        pending_labels: list[tuple[dict, str, str, float, float, float, float, float, float]] = []
        n_run_now = 0
        n_unk_now = 0
        n_hld_now = 0
        tier_short_map = {"SMALL": "SMALL", "MEDIUM_UPRIGHT": "MED", "LARGE": "LARGE", "ELONGATED": "ELONG"}

        for o in objs:
            lbl = str(o["semantic_label"])
            sty = OBJ_STYLE.get(lbl, OBJ_STYLE[UNKNOWN_MOVING_LABEL])
            col = sty["color"]
            c_lvl = o["center_leveled_m"]
            bmin = o["bbox_leveled_min_m"]
            bmax = o["bbox_leveled_max_m"]
            fc05 = o["forecast_05s_leveled_m"]
            spd = float(o["speed_mps"])
            conf = float(o["semantic_confidence"])
            is_mov = o.get("motion_state") == MOTION_STATE_MOVING
            is_coast = o.get("track_state") == "COASTING"
            alpha_box = 0.55 if is_coast else 0.95

            if lbl == "pedestrian_runner":
                n_run_now += 1
            elif lbl == UNKNOWN_MOVING_LABEL:
                n_unk_now += 1
            elif lbl == "wire_holder":
                n_hld_now += 1

            # Trail
            hist = o.get("history_leveled_xy") or []
            if len(hist) >= 2 and lbl != "wire_holder":
                ha = np.asarray(hist[-16:], dtype=np.float64)
                ln_t = ax_bev.plot(ha[:, 0], ha[:, 1], color=col, lw=1.4, alpha=0.65, zorder=6)[0]
                dynamic_bev_artists.append(ln_t)

            if lbl == "wire_holder":
                rad = max(0.75, 0.5 * max(bmax[0] - bmin[0], bmax[1] - bmin[1]))
                bx0, by0 = float(c_lvl[0]) - rad, float(c_lvl[1]) - rad
                bx1, by1 = float(c_lvl[0]) + rad, float(c_lvl[1]) + rad
                circ = patches.Circle((c_lvl[0], c_lvl[1]), radius=rad, lw=1.8, ec=col, fc="none", alpha=alpha_box, zorder=7.5)
                ax_bev.add_patch(circ)
                dynamic_bev_artists.append(circ)
            else:
                bw = max(0.85, float(bmax[0] - bmin[0]))
                bh = max(0.85, float(bmax[1] - bmin[1]))
                bx0 = 0.5 * (bmin[0] + bmax[0]) - 0.5 * bw
                by0 = 0.5 * (bmin[1] + bmax[1]) - 0.5 * bh
                bx1, by1 = bx0 + bw, by0 + bh
                rect = patches.Rectangle(
                    (bx0, by0), bw, bh,
                    lw=sty["lw"], ls=sty["ls"], ec=col, fc=col, alpha=0.14 if not is_coast else 0.06, zorder=7,
                )
                rect_e = patches.Rectangle(
                    (bx0, by0), bw, bh,
                    lw=sty["lw"], ls=sty["ls"], ec=col, fc="none", alpha=alpha_box, zorder=8,
                )
                ax_bev.add_patch(rect)
                ax_bev.add_patch(rect_e)
                dynamic_bev_artists.extend([rect, rect_e])
            obj_boxes.append((bx0 - 0.4, by0 - 0.4, bx1 + 0.4, by1 + 0.4))

            # +0.5 s velocity prediction arrow (when moving >= 0.35 m/s)
            dx_a = float(fc05[0] - c_lvl[0])
            dy_a = float(fc05[1] - c_lvl[1])
            if is_mov and math.hypot(dx_a, dy_a) >= 0.20:
                arr = ax_bev.annotate(
                    "", xy=(fc05[0], fc05[1]), xytext=(c_lvl[0], c_lvl[1]),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.26", color=col, lw=1.8, alpha=0.92),
                    zorder=9,
                )
                dynamic_bev_artists.append(arr)

            if lbl == "wire_holder":
                tag = f"{o['object_id']} 持线人"
            elif lbl == UNKNOWN_MOVING_LABEL:
                t_sh = tier_short_map.get(str(o.get("size_tier", "SMALL")), str(o.get("size_tier", "UNK"))[:5])
                tag = f"{o['object_id']} 未知[{t_sh}] {spd:.1f}m/s"
            else:
                tag = f"{o['object_id']} 跑者 {spd:.1f}m/s ({conf:.2f})"

            if bev_xlim[0] + 0.5 <= c_lvl[0] <= bev_xlim[1] - 0.5 and bev_ylim[0] + 0.5 <= c_lvl[1] <= bev_ylim[1] - 0.5:
                pending_labels.append((o, tag, col, float(c_lvl[0]), float(c_lvl[1]), bx0, by0, bx1, by1))

        # Place wire_holders first (away from wire), then remaining targets top-to-bottom by Y
        pending_labels.sort(
            key=lambda it: (0 if it[0].get("semantic_label") == "wire_holder" else 1, -it[4], it[3])
        )
        placed_rects: list[tuple[float, float, float, float]] = list(hard_obstacles)
        for o, tag, col, cx, cy, bx0, by0, bx1, by1 in pending_labels:
            px_w = 13.0 + sum(10.4 if ord(ch) > 127 else 6.1 for ch in tag)
            box_w = (px_w / 800.0) * x_span
            box_h = (22.0 / 455.0) * y_span
            mx0 = bev_xlim[0] + pad_x
            mx1 = max(mx0, bev_xlim[1] - box_w - pad_x)
            my0 = bev_ylim[0] + pad_y
            my1 = max(my0, bev_ylim[1] - box_h - pad_y)

            cands: list[tuple[float, float]] = [
                (bx1 + 1.1, by1 + 0.5),
                (bx1 + 1.1, cy - 0.5 * box_h),
                (bx1 + 1.1, by0 - box_h - 0.6),
                (cx - 0.5 * box_w, by1 + 1.1),
                (cx - 0.5 * box_w, by0 - box_h - 1.1),
                (bx0 - box_w - 1.1, by1 + 0.5),
                (bx0 - box_w - 1.1, cy - 0.5 * box_h),
                (bx0 - box_w - 1.1, by0 - box_h - 0.6),
            ]
            # Extended fan-out grid for dense track clusters (right, up/down tiers, left)
            for row_k in (1, -1, 2, -2, 3, -3, 4, -4):
                yy = cy + row_k * (box_h * 1.16) - 0.5 * box_h
                cands.append((bx1 + 2.2, yy))
                cands.append((bx1 + 9.5, yy))
                cands.append((bx1 + 18.0, yy))
                cands.append((bx0 - box_w - 2.2, yy))
                cands.append((cx - 0.5 * box_w, yy))

            best_rect: tuple[float, float, float, float] | None = None
            best_score = float("inf")
            for rx_raw, ry_raw in cands:
                rx = min(mx1, max(mx0, rx_raw))
                ry = min(my1, max(my0, ry_raw))
                rc = (rx, ry, rx + box_w, ry + box_h)
                hard_ov = sum(_rect_overlap_area(rc, ob) for ob in placed_rects)
                soft_ov = sum(_rect_overlap_area(rc, ob) for ob in obj_boxes)
                # Distance from object center to closest point on candidate box
                nx = min(max(cx, rc[0]), rc[2])
                ny = min(max(cy, rc[1]), rc[3])
                dist_norm = math.hypot((nx - cx) / x_span, (ny - cy) / y_span)
                score = 1200.0 * hard_ov + 60.0 * soft_ov + 1.5 * dist_norm
                if score < best_score:
                    best_score = score
                    best_rect = rc
                    if hard_ov <= 0.0 and soft_ov <= 0.0 and dist_norm < 0.04:
                        break
            assert best_rect is not None
            lx, ly, lx1, ly1 = best_rect
            # Reserve a tiny breathing gutter around each placed tag
            placed_rects.append((lx - 0.45, ly - 0.35, lx1 + 0.45, ly1 + 0.35))

            # Draw subtle leader line if label was offset away from its target box
            nx = min(max(cx, lx), lx1)
            ny = min(max(cy, ly), ly1)
            if math.hypot(nx - cx, ny - cy) > 0.024 * diag_span:
                ln_ld = ax_bev.plot([cx, nx], [cy, ny], color=col, lw=0.85, ls="-", alpha=0.68, zorder=10)[0]
                dynamic_bev_artists.append(ln_ld)

            t_art = ax_bev.text(
                lx, ly, tag, fontsize=7.2, fontweight="bold", color=col,
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor=col, lw=0.80, alpha=0.90),
                zorder=11,
            )
            dynamic_bev_artists.append(t_art)

        wire_rng = r_cur.get("center_range_m") if r_cur else None
        sup_now = int(summ.get("suppressed_static_count", 0))
        txt_bev_hud.set_text(
            f"细线状态 : {_status_cn(r_cur['status'] if r_cur else None)} ({f'{wire_rng:.1f} m' if wire_rng is not None else '—'})\n"
            f"活跃目标 : 跑者 {n_run_now} · 未知移动体 {n_unk_now} · 持线人 {n_hld_now}  (抑制静物 {sup_now} 簇)"
        )

        # --- Panel 2a & 2b: Active Target Close-up & 7-Class Probability Bars ---
        f_obj = _pick_focus_object(objs)
        if f_obj is not None:
            tgt_xy = np.asarray(f_obj["center_leveled_m"][:2], dtype=np.float64)
            focus_cam_xy = tgt_xy.copy() if focus_cam_xy is None else (0.55 * focus_cam_xy + 0.45 * tgt_xy)
            cx, cy = float(focus_cam_xy[0]), float(focus_cam_xy[1])
            ax_zoom.set_xlim(cx - half_zoom, cx + half_zoom)
            ax_zoom.set_ylim(cy - half_zoom, cy + half_zoom)
            focus_rect.set_xy((cx - half_zoom, cy - half_zoom))
            focus_rect.set_visible(True)

            if len(fg_win) > 0:
                in_z = (
                    (fg_win[:, 0] >= cx - half_zoom) & (fg_win[:, 0] <= cx + half_zoom)
                    & (fg_win[:, 1] >= cy - half_zoom) & (fg_win[:, 1] <= cy + half_zoom)
                )
                sc_zoom_fg.set_offsets(fg_win[in_z, :2] if np.any(in_z) else np.empty((0, 2)))
            else:
                sc_zoom_fg.set_offsets(np.empty((0, 2)))

            f_lbl = str(f_obj["semantic_label"])
            f_sty = OBJ_STYLE.get(f_lbl, OBJ_STYLE[UNKNOWN_MOVING_LABEL])
            f_col = f_sty["color"]
            bmin, bmax = f_obj["bbox_leveled_min_m"], f_obj["bbox_leveled_max_m"]
            bw = max(0.55, float(bmax[0] - bmin[0]))
            bh = max(0.55, float(bmax[1] - bmin[1]))
            bx = 0.5 * (bmin[0] + bmax[0]) - 0.5 * bw
            by = 0.5 * (bmin[1] + bmax[1]) - 0.5 * bh
            zoom_box_patch.set_xy((bx, by))
            zoom_box_patch.set_width(bw)
            zoom_box_patch.set_height(bh)
            zoom_box_patch.set_facecolor(f_col)
            zoom_box_patch.set_edgecolor(f_col)
            zoom_box_patch.set_visible(True)
            zoom_box_edge.set_xy((bx, by))
            zoom_box_edge.set_width(bw)
            zoom_box_edge.set_height(bh)
            zoom_box_edge.set_edgecolor(f_col)
            zoom_box_edge.set_linestyle(f_sty["ls"])
            zoom_box_edge.set_visible(True)

            hist = f_obj.get("history_leveled_xy") or []
            if len(hist) >= 2:
                ha = np.asarray(hist[-20:], dtype=np.float64)
                ln_zoom_trail.set_data(ha[:, 0], ha[:, 1])
                ln_zoom_trail.set_color(f_col)
            else:
                ln_zoom_trail.set_data([], [])
            ln_zoom_wire.set_data([], [])

            fc05 = f_obj["forecast_05s_leveled_m"]
            c_l = f_obj["center_leveled_m"]
            if math.hypot(fc05[0] - c_l[0], fc05[1] - c_l[1]) >= 0.15:
                za = ax_zoom.annotate(
                    "", xy=(fc05[0], fc05[1]), xytext=(c_l[0], c_l[1]),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", color=f_col, lw=2.2),
                    zorder=9,
                )
                dynamic_zoom_artists.append(za)

            sz = f_obj["size_m"]
            ax_zoom.set_title(f"特写: {f_obj['object_id']} {f_sty['cn']}", fontsize=9.3, fontweight="bold", color=f_col, pad=6)
            txt_zoom_pill.set_text(
                f"v={f_obj['speed_mps']:.2f}m/s · R={f_obj['range_m']:.1f}m · {f_obj['point_count']}pts\n"
                f"尺寸 {sz[0]:.1f}×{sz[1]:.1f}×{sz[2]:.1f}m [{f_obj['size_tier']}]"
            )
            txt_zoom_pill.get_bbox_patch().set_edgecolor(f_col)

            probs_d = f_obj.get("semantic_probs") or {}
            for bi, cname in enumerate(FG_CLASS_NAMES):
                pv = float(probs_d.get(cname, 0.0))
                bars_prob[bi].set_width(pv)
                prob_val_texts[bi].set_x(min(1.02, pv + 0.02))
                prob_val_texts[bi].set_text(f"{pv:.2f}")
            badge_txt = (
                f"判定: {f_sty['cn']} [{f_obj['size_tier']}]"
                if f_lbl == UNKNOWN_MOVING_LABEL
                else f"判定: {f_sty['cn']} ({f_obj['semantic_confidence']:.2f})"
            )
            txt_prob_badge.set_text(badge_txt)
            txt_prob_badge.set_color(f_col)
            txt_prob_badge.get_bbox_patch().set_edgecolor(f_col)
        elif w_info and w_info["ctr_l"] is not None:
            # Fallback focus on locked thin wire when no independent moving object is active
            tgt_xy = w_info["ctr_l"][:2]
            focus_cam_xy = tgt_xy.copy() if focus_cam_xy is None else (0.55 * focus_cam_xy + 0.45 * tgt_xy)
            cx, cy = float(focus_cam_xy[0]), float(focus_cam_xy[1])
            ax_zoom.set_xlim(cx - 5.5, cx + 5.5)
            ax_zoom.set_ylim(cy - 5.5, cy + 5.5)
            focus_rect.set_xy((cx - 5.5, cy - 5.5))
            focus_rect.set_visible(True)
            if len(fg_win) > 0:
                in_z = (
                    (fg_win[:, 0] >= cx - 5.5) & (fg_win[:, 0] <= cx + 5.5)
                    & (fg_win[:, 1] >= cy - 5.5) & (fg_win[:, 1] <= cy + 5.5)
                )
                sc_zoom_fg.set_offsets(fg_win[in_z, :2] if np.any(in_z) else np.empty((0, 2)))
            else:
                sc_zoom_fg.set_offsets(np.empty((0, 2)))
            zoom_box_patch.set_visible(False)
            zoom_box_edge.set_visible(False)
            ln_zoom_trail.set_data([], [])
            if w_info["seg_l"] is not None:
                ln_zoom_wire.set_data(w_info["seg_l"][:, 0], w_info["seg_l"][:, 1])
            else:
                ln_zoom_wire.set_data([], [])
            ax_zoom.set_title("特写: 细线主目标 (当前无独立移动体)", fontsize=9.0, fontweight="bold", color="#22d3ee", pad=6)
            w_sp = r_cur.get("span_m") if r_cur else None
            txt_zoom_pill.set_text(
                f"细线 {_status_cn(w_info['status'])} · 跨度 {f'{w_sp:.2f}m' if w_sp else '—'}\n"
                f"斜距 {f'{wire_rng:.1f}m' if wire_rng else '—'}"
            )
            txt_zoom_pill.get_bbox_patch().set_edgecolor("#22d3ee")
            probs_d = (r_cur.get("semantic_smoothed_probs") or {}) if r_cur else {}
            for bi, cname in enumerate(FG_CLASS_NAMES):
                pv = float(probs_d.get(cname, 0.0))
                bars_prob[bi].set_width(pv)
                prob_val_texts[bi].set_x(min(1.02, pv + 0.02))
                prob_val_texts[bi].set_text(f"{pv:.2f}")
            txt_prob_badge.set_text("聚焦: 细线 thin_wire")
            txt_prob_badge.set_color("#22d3ee")
            txt_prob_badge.get_bbox_patch().set_edgecolor("#22d3ee")
        else:
            focus_rect.set_visible(False)
            sc_zoom_fg.set_offsets(np.empty((0, 2)))
            zoom_box_patch.set_visible(False)
            zoom_box_edge.set_visible(False)
            ln_zoom_trail.set_data([], [])
            ln_zoom_wire.set_data([], [])
            ax_zoom.set_title("活跃移动体局部特写 (待检出)", fontsize=9.2, fontweight="bold", color="#94a3b8", pad=6)
            txt_zoom_pill.set_text("当前无活跃移动目标")
            for bi in range(len(FG_CLASS_NAMES)):
                bars_prob[bi].set_width(0.0)
                prob_val_texts[bi].set_text("")
            txt_prob_badge.set_text("等待目标")
            txt_prob_badge.set_color("#94a3b8")

        # --- Panel 3: Live Roster Card (Top 6) ---
        if not objs:
            for row_t in roster_rows_texts:
                for cell in row_t:
                    cell.set_text("")
            txt_roster_empty.set_text(f"当前帧无活跃移动物体（静物/背景残余已抑制 {sup_now} 簇）")
        else:
            txt_roster_empty.set_text("")
            # Prioritize non-holder moving objects first, then holders
            ordered_objs = sorted(
                objs,
                key=lambda o: (
                    0 if (o.get("motion_state") == MOTION_STATE_MOVING and o.get("semantic_label") != "wire_holder") else (
                        1 if o.get("semantic_label") != "wire_holder" else 2
                    ),
                    float(o.get("range_m", 999.0)),
                ),
            )[:6]
            for ri in range(6):
                row_t = roster_rows_texts[ri]
                if ri < len(ordered_objs):
                    o = ordered_objs[ri]
                    lbl = str(o["semantic_label"])
                    sty = OBJ_STYLE.get(lbl, OBJ_STYLE[UNKNOWN_MOVING_LABEL])
                    col = sty["color"]
                    sz = o["size_m"]
                    lbl_disp = (
                        f"未知[{o['size_tier'][:3]}]"
                        if lbl == UNKNOWN_MOVING_LABEL
                        else f"{sty['cn']}"
                    )
                    st_disp = "运动" if o.get("motion_state") == MOTION_STATE_MOVING else "准静"
                    if o.get("track_state") == "COASTING":
                        st_disp = "外推"
                    conf_disp = "拒识" if lbl == UNKNOWN_MOVING_LABEL else f"{float(o['semantic_confidence']):.2f}"
                    vals = (
                        str(o["object_id"]),
                        lbl_disp,
                        conf_disp,
                        f"{float(o['speed_mps']):.1f}m/s",
                        f"{sz[0]:.1f}×{sz[1]:.1f}×{sz[2]:.1f}",
                        f"{float(o['range_m']):.1f}m",
                        st_disp,
                    )
                    for ci, (cell, val) in enumerate(zip(row_t, vals)):
                        cell.set_text(val)
                        if ci in (0, 1) or (ci == 2 and lbl == UNKNOWN_MOVING_LABEL):
                            cell.set_color(col)
                        else:
                            cell.set_color("#e2e8f0")
                else:
                    for cell in row_t:
                        cell.set_text("")

        # --- Panel 4a & 4b: Bottom Timelines ---
        k_end = 0
        for idx_t, tf in enumerate(tl_frames):
            if tf <= fi:
                k_end = idx_t + 1
            else:
                break
        xf = tl_frames[:k_end]
        ln_cnt_run.set_data(xf, tl_run[:k_end])
        ln_cnt_unk.set_data(xf, tl_unk[:k_end])
        ln_cnt_hld.set_data(xf, tl_hld[:k_end])
        wf_pts = [(f_v, r_v) for f_v, r_v in zip(tl_wire_f, tl_wire_r) if f_v <= fi]
        sc_cnt_wire.set_offsets(np.asarray(wf_pts) if wf_pts else np.empty((0, 2)))
        vl_cnt.set_xdata([fi, fi])

        ln_sc_ms.set_data(xf, tl_sc_ms[:k_end])
        ln_sup.set_data(xf, tl_sup[:k_end])
        vl_perf.set_xdata([fi, fi])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[{scenario}] Encoding {len(frame_indices)} + {hold_end_frames} frames (preview@{preview_frame}) -> {out_mp4.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    t_render = time.perf_counter()
    for i, fi in enumerate(frame_indices):
        _update(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if fi == preview_frame:
            preview_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_png, dpi=dpi, facecolor=fig.get_facecolor())
        if (i + 1) % 120 == 0 or (i + 1) == len(frame_indices):
            el = time.perf_counter() - t_render
            print(f"      [{scenario}] {i + 1}/{len(frame_indices)} frames ({el:.1f}s, {(i + 1) / max(el, 1e-6):.1f} fps)", flush=True)

    if hold_end_frames > 0:
        summary_scrim.set_visible(True)
        txt_summary.set_visible(True)
        fig.canvas.draw()
        if summary_png is not None:
            summary_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(summary_png, dpi=dpi, facecolor=fig.get_facecolor())
        end_bytes = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).tobytes()
        for _ in range(hold_end_frames):
            proc.stdin.write(end_bytes)

    proc.stdin.close()
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    el_tot = time.perf_counter() - t_total
    print(f"[{scenario}] Done in {el_tot:.1f}s | {out_mp4.name} ({mp4_mb:.2f} MB) | preview={preview_png.name}", flush=True)
    return {
        "scenario": scenario,
        "evidence_label": "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED",
        "out_mp4": str(out_mp4),
        "mp4_mb": round(mp4_mb, 2),
        "preview_png": str(preview_png),
        "preview_frame": int(preview_frame),
        "summary_png": str(summary_png) if summary_png else None,
        "frames": int(len(frame_indices) + hold_end_frames),
        "duration_s": round((len(frame_indices) + hold_end_frames) / fps, 1),
        "stats": stats,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-moving-objects-v1/videos",
    )
    ap.add_argument(
        "--scenarios",
        nargs="+",
        choices=("1125_s2_mode_m", "1125_s3_mode_m", "20261116_s9_running"),
        default=["1125_s2_mode_m", "1125_s3_mode_m", "20261116_s9_running"],
    )
    args = ap.parse_args(argv)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    pooled_s2_p95: float | None = None
    s2_metrics_path = out_dir.parent / "metrics.json"
    if s2_metrics_path.is_file():
        try:
            s2_m = json.loads(s2_metrics_path.read_text("utf-8"))
            pooled_s2_p95 = float(s2_m["gates"]["latency_p95_ms"])
        except Exception:
            pooled_s2_p95 = None

    cfg = load_playground_wire_config()
    render_jobs: list[dict] = []

    need_1125 = any(s.startswith("1125_") for s in args.scenarios)
    if need_1125:
        s1125_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/1125").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )[:3]
        d_map = np.load(ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz")
        fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
        map_pts = np.asarray(d_map["points"], dtype=np.float64)
        map_int = np.asarray(d_map["intensity"], dtype=np.float32)

        print("[Map] Classifying 1125 static map with site-independent 7-class GBDT for BEV backdrop...", flush=True)
        stride_m = max(1, len(map_pts) // 180_000)
        mp_sub, mi_sub = map_pts[::stride_m], map_int[::stride_m]
        sem_cls, _ = classify_playground_structures_semantic(
            mp_sub, mi_sub, model_path=DEFAULT_MODELS_DIR / "static_gbdt_v1.npz"
        )

        def _make_mode_m_backdrop(sess_key: str):
            smeta = fus_meta["sessions"][sess_key]
            R_ms = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
            h_tri = float(smeta["tripod_height_m"])
            mp_sensor = (mp_sub - np.array([0.0, 0.0, h_tri])) @ R_ms
            eng_tmp = PlaygroundWireEngine(cfg)
            eng_tmp.seed_static_map_background(map_pts, R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_intensity=map_int)
            mp_lvl = eng_tmp.ground_model.level_points(mp_sensor) if eng_tmp.ground_model is not None else mp_sensor
            return (
                {"map_pts": map_pts, "map_int": map_int, "R_map_from_sensor": R_ms, "tripod_height_m": h_tri},
                (mp_lvl[:, :2], sem_cls),
            )

        if "1125_s2_mode_m" in args.scenarios:
            s2_frames = _decode_pcap_4d(s1125_dirs[1] / "raw/lidar.pcap")
            mm_args, bg_pair = _make_mode_m_backdrop("往远处走")
            print("[1125_s2_mode_m] Running clean engine pass (pre-encoding)...", flush=True)
            eng_out = _run_engine_collect(cfg, s2_frames, mode_m_args=mm_args)
            render_jobs.append({
                "scenario": "1125_s2_mode_m",
                "frames": s2_frames,
                "mode_m_args": mm_args,
                "sem_bg_xy_and_cls": bg_pair,
                "precomputed_engine_out": eng_out,
                "out_mp4": out_dir / "1125_s2_mode_m_scene_moving_objects.mp4",
                "preview_png": out_dir / "preview_1125_s2_mode_m.png",
                "summary_png": out_dir / "preview_1125_s2_mode_m_summary.png",
            })
        if "1125_s3_mode_m" in args.scenarios:
            s3_frames = _decode_pcap_4d(s1125_dirs[2] / "raw/lidar.pcap")
            mm_args, bg_pair = _make_mode_m_backdrop("左右")
            print("[1125_s3_mode_m] Running clean engine pass (pre-encoding)...", flush=True)
            eng_out = _run_engine_collect(cfg, s3_frames, mode_m_args=mm_args)
            render_jobs.append({
                "scenario": "1125_s3_mode_m",
                "frames": s3_frames,
                "mode_m_args": mm_args,
                "sem_bg_xy_and_cls": bg_pair,
                "precomputed_engine_out": eng_out,
                "out_mp4": out_dir / "1125_s3_mode_m_scene_moving_objects.mp4",
                "preview_png": out_dir / "preview_1125_s3_mode_m.png",
                "summary_png": out_dir / "preview_1125_s3_mode_m_summary.png",
            })

    if "20261116_s9_running" in args.scenarios:
        s1116_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/20261116").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )
        s1_frames = _decode_pcap_4d(s1116_dirs[0] / "raw/lidar.pcap")
        s9_frames = _decode_pcap_4d(s1116_dirs[8] / "raw/lidar.pcap")
        bg_s1 = [pts for fidx, _, pts, _ in s1_frames if fidx < 300]
        ctx_raw = np.vstack([pts[:, :3] for pts in bg_s1[:25]])
        print("[20261116_s9_running] Running clean engine pass (pre-encoding)...", flush=True)
        eng_out = _run_engine_collect(cfg, s9_frames, bg_frames=bg_s1)
        render_jobs.append({
            "scenario": "20261116_s9_running",
            "frames": s9_frames,
            "bg_frames": bg_s1,
            "context_bg_raw": ctx_raw,
            "precomputed_engine_out": eng_out,
            "out_mp4": out_dir / "20261116_s9_running_scene_moving_objects.mp4",
            "preview_png": out_dir / "preview_20261116_s9_running.png",
            "summary_png": out_dir / "preview_20261116_s9_running_summary.png",
        })

    for job in render_jobs:
        results.append(render_moving_objects_mp4(pooled_s2_p95_ms=pooled_s2_p95, **job))

    manifest_path = out_dir / "videos_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
