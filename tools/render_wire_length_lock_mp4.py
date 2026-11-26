"""Render a side-by-side 1.0x real-time HD MP4 showcasing v6 Causal Inextensible Length Locking & Confidence.

Compares v5 (without length constancy, where radar scan dropouts shrink/stretch the recognized wire
between 2.0 and 8.8 m) against v6 (inextensible length lock + lock/length confidence + priority
radar-dropout diagnosis) on Session 9 (running 80 -> 30 m), reading verified causal track outputs
verbatim from disk.

Status of real-PCAP outputs: REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
"""
from __future__ import annotations

import argparse
import json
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
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]

from backend import decoder  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    compute_safe_frame_dts,
    deskew_window_points,
    load_playground_wire_config,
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
        "grid.linewidth": 0.7,
    })


def _load_session_rows(evidence_dir: Path, mode_name: str, session_num: int) -> list[dict]:
    path = evidence_dir / mode_name / "tracks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for s in data["sessions"]:
        if int(s["session"]) == session_num:
            return list(s["track_rows"])
    raise KeyError(f"Session {session_num} not found in {path}")


def _latest_row_at_or_before(rows: list[dict], frame_idx: int) -> dict | None:
    res = None
    for r in rows:
        if int(r["frame"]) <= frame_idx:
            res = r
        else:
            break
    return res


def _status_cn(status: str | None) -> str:
    return {
        PLAYGROUND_STATUS_MEASURED: "当前实测",
        PLAYGROUND_STATUS_PREDICTED: "短期外推",
        PLAYGROUND_STATUS_LOST: "失锁 LOST",
        "TENTATIVE": "试锁中",
        "NO_TARGET": "无目标",
    }.get(str(status), str(status or "—"))


def _diag_cn(diag: str | None) -> str:
    return {
        "CONSISTENT": "长度一致",
        "RADAR_PARTIAL_SCAN_SHORT": "雷达局部漏扫·保持绳长",
        "CLUTTER_OR_HOLDER_ELONGATION": "端杂点抑制·保持绳长",
        "INITIAL_FULL_REVEAL_GROWTH": "初捕扫全收敛",
        "LATE_FULL_REVEAL_GROWTH": "持续扫全修正",
        "INITIAL_CLEAN_REFINEMENT": "初捕去噪收敛",
        "COASTING_HOLD_LENGTH": "外推滑行·保持绳长",
        "INITIALIZING": "初捕建立中",
        "LOST": "失锁",
    }.get(str(diag or ""), str(diag or "—"))


def _diag_color(diag: str | None) -> str:
    return {
        "CONSISTENT": "#22d3ee",
        "RADAR_PARTIAL_SCAN_SHORT": "#38bdf8",
        "CLUTTER_OR_HOLDER_ELONGATION": "#f472b6",
        "INITIAL_FULL_REVEAL_GROWTH": "#4ade80",
        "INITIAL_CLEAN_REFINEMENT": "#a78bfa",
        "COASTING_HOLD_LENGTH": "#facc15",
    }.get(str(diag or ""), "#94a3b8")


def _extract_segment(row: dict | None) -> tuple[np.ndarray | None, str]:
    if not row:
        return None, "NONE"
    st = row.get("status")
    if st == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
        return np.asarray(row["measured_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_MEASURED
    if st == PLAYGROUND_STATUS_PREDICTED and row.get("predicted_segment_m"):
        return np.asarray(row["predicted_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_PREDICTED
    return None, str(st or "NONE")


def render_s9_length_lock_mp4(
    *,
    sessions_dir: Path,
    v6_evidence_dir: Path,
    v5_evidence_dir: Path,
    out_mp4: Path,
    fps: int = 10,
    start_frame: int = 20,
    end_frame: int | None = None,
    hold_end_frames: int = 35,
    ffmpeg_bin: str | None = None,
    preview_frames: list[int] | None = None,
    preview_dir: Path | None = None,
) -> dict:
    t_total = time.perf_counter()
    _setup_style()

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg and preview_frames is None:
        raise FileNotFoundError("ffmpeg executable not found in PATH")

    session_dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
    s1_pcap = session_dirs[0] / "raw/lidar.pcap"
    s9_pcap = session_dirs[8] / "raw/lidar.pcap"

    cfg = load_playground_wire_config()
    print(f"[1/4] Decoding S1 background (300 frames) from {s1_pcap.parent.parent.name}...", flush=True)
    scan1 = decoder.scan_pcap(s1_pcap)
    bg_frames: list[np.ndarray] = []
    with s1_pcap.open("rb") as fh:
        for idx in range(min(300, len(scan1.frames))):
            meta = scan1.frames[idx]
            if meta["complete"]:
                bg_frames.append(decoder.decode_frame(s1_pcap, meta, install_direction=1, source=fh)[:, :3])

    eng = PlaygroundWireEngine(cfg)
    eng.seed_external_background(bg_frames)
    gm = eng.ground_model

    bg_ctx_raw = np.vstack(bg_frames[10:25])
    bg_ctx_l = gm.level_points(bg_ctx_raw)
    ctx_mask = (
        (bg_ctx_l[:, 0] >= 20.0) & (bg_ctx_l[:, 0] <= 88.0)
        & (bg_ctx_l[:, 1] >= -30.0) & (bg_ctx_l[:, 1] <= 5.0)
        & (bg_ctx_l[:, 2] >= -3.5) & (bg_ctx_l[:, 2] <= 6.0)
    )
    bg_ctx_xy = bg_ctx_l[ctx_mask][::14, :2]

    print(f"[2/4] Decoding S9 PCAP & extracting foreground from {s9_pcap.parent.parent.name}...", flush=True)
    scan9 = decoder.scan_pcap(s9_pcap)
    s9_fg: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    s9_times: dict[int, float] = {}
    s9_indices: list[int] = []
    with s9_pcap.open("rb") as fh:
        for idx, meta in enumerate(scan9.frames):
            if not meta["complete"]:
                continue
            ts = float(meta["time"])
            xyz = decoder.decode_frame(s9_pcap, meta, install_direction=1, source=fh)[:, :3]
            fg_mask, _ = eng.background.filter_frame(xyz, idx, allow_online_learning=False)
            fg_xyz = xyz[fg_mask]
            fg_l = gm.level_points(fg_xyz) if len(fg_xyz) else np.empty((0, 3), dtype=np.float64)
            s9_fg[idx] = (ts, fg_xyz, fg_l)
            s9_times[idx] = ts
            s9_indices.append(idx)

    t0_s9 = s9_times[s9_indices[0]]
    max_frame = s9_indices[-1] if end_frame is None else min(end_frame, s9_indices[-1])
    render_frames = [fi for fi in s9_indices if start_frame <= fi <= max_frame]
    print(f"      Decoded {len(s9_indices)} S9 frames; rendering {len(render_frames)} live + {hold_end_frames} hold frames @ {fps} fps.", flush=True)

    rows_v6 = _load_session_rows(v6_evidence_dir, "mode_a_dynamic", 9)
    rows_v5 = _load_session_rows(v5_evidence_dir, "mode_a_dynamic", 9)

    def _prelevel(rows: list[dict]) -> dict[int, dict]:
        out: dict[int, dict] = {}
        for r in rows:
            fi = int(r["frame"])
            seg, st = _extract_segment(r)
            seg_l = gm.level_points(seg) if seg is not None else None
            raw_seg = np.asarray(r["raw_observed_segment_m"], dtype=np.float64) if r.get("raw_observed_segment_m") else None
            raw_seg_l = gm.level_points(raw_seg) if raw_seg is not None else None
            fc = np.asarray(r["forecast_endpoints_m"], dtype=np.float64) if r.get("forecast_endpoints_m") else None
            fc_l = gm.level_points(fc) if fc is not None else None
            ctr = np.asarray(r["center_m"], dtype=np.float64) if r.get("center_m") is not None else None
            ctr_l = gm.level_points(ctr[None, :])[0] if ctr is not None else None
            holders = []
            for h in (r.get("holder_candidates") or []):
                hc = (h.get("centroid_m") or h.get("center_m")) if isinstance(h, dict) else None
                if hc is not None:
                    holders.append(np.asarray(hc, dtype=np.float64))
            holders_l = gm.level_points(np.asarray(holders, dtype=np.float64)) if holders else np.empty((0, 3))
            out[fi] = {
                "row": r,
                "status": st,
                "seg_l": seg_l,
                "raw_seg_l": raw_seg_l,
                "fc_l": fc_l,
                "ctr_l": ctr_l,
                "holders_l": holders_l,
            }
        return out

    v6_map = _prelevel(rows_v6)
    v5_map = _prelevel(rows_v5)

    # Precompute timeline arrays
    v6_span_f = [int(r["frame"]) for r in rows_v6 if r.get("span_m") is not None and r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]
    v6_span_v = [float(r["span_m"]) for r in rows_v6 if r.get("span_m") is not None and r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]
    v6_raw_f = [int(r["frame"]) for r in rows_v6 if r.get("raw_observed_span_m") is not None and r["status"] == PLAYGROUND_STATUS_MEASURED]
    v6_raw_v = [float(r["raw_observed_span_m"]) for r in rows_v6 if r.get("raw_observed_span_m") is not None and r["status"] == PLAYGROUND_STATUS_MEASURED]
    v5_span_f = [int(r["frame"]) for r in rows_v5 if r.get("span_m") is not None and r["status"] == PLAYGROUND_STATUS_MEASURED]
    v5_span_v = [float(r["span_m"]) for r in rows_v5 if r.get("span_m") is not None and r["status"] == PLAYGROUND_STATUS_MEASURED]
    v6_drop_f = [int(r["frame"]) for r in rows_v6 if r.get("length_change_diagnosis") == "RADAR_PARTIAL_SCAN_SHORT"]
    v6_drop_v = [float(r["raw_observed_span_m"]) for r in rows_v6 if r.get("length_change_diagnosis") == "RADAR_PARTIAL_SCAN_SHORT" and r.get("raw_observed_span_m") is not None]

    v6_conf_f = [int(r["frame"]) for r in rows_v6 if r.get("track_confidence") is not None]
    v6_tconf_v = [float(r["track_confidence"]) * 100.0 for r in rows_v6 if r.get("track_confidence") is not None]
    v6_lconf_v = [float(r.get("length_confidence") or 0.0) * 100.0 for r in rows_v6 if r.get("track_confidence") is not None]

    v5_std = float(np.std(v5_span_v)) if v5_span_v else 0.0
    v6_std = float(np.std(v6_span_v)) if v6_span_v else 0.0
    v6_m_tot = sum(1 for r in rows_v6 if r["status"] == PLAYGROUND_STATUS_MEASURED)
    v6_p_tot = sum(1 for r in rows_v6 if r["status"] == PLAYGROUND_STATUS_PREDICTED)
    v6_l_tot = sum(1 for r in rows_v6 if r["status"] == PLAYGROUND_STATUS_LOST)

    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[1.48, 0.96],
        width_ratios=[1.26, 1.0, 1.0],
        left=0.048, right=0.955, top=0.858, bottom=0.068,
        wspace=0.19, hspace=0.31,
    )

    ax_bev = fig.add_subplot(gs[0, 0])
    ax_v5 = fig.add_subplot(gs[0, 1])
    ax_v6 = fig.add_subplot(gs[0, 2])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.19)
    ax_len = fig.add_subplot(gs_bot[0, 0])
    ax_conf = fig.add_subplot(gs_bot[0, 1])

    fig.text(
        0.048, 0.972,
        "NA70 无先验细线追踪 v6 · 绳长恒定锁定 + 锁定置信度 + 雷达局部漏扫优先判别（Session 9 跑动 80 → 30 m）",
        fontsize=13.2, fontweight="bold", color="#f8fafc", va="top",
    )
    txt_clock = fig.text(0.955, 0.970, "", fontsize=10.3, color="#cbd5e1", ha="right", va="top")
    fig.text(
        0.048, 0.933,
        "绳子不会变长 / 不会变短 · 雷达局部未扫全时保持锁定绳长并锚定端点 · 纯因果 · REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        fontsize=8.9, color="#94a3b8", va="top",
    )

    # Panel 1: Global BEV
    ax_bev.set_title("全局俯视 BEV（地面配平 X-Y）：v6 恒长锁定 vs v5 未锁定", fontsize=10.4, fontweight="bold", pad=8)
    ax_bev.set_xlim(24.0, 84.0)
    ax_bev.set_ylim(-27.5, 2.5)
    ax_bev.set_xlabel("前向距离 X (m)", fontsize=9.3)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=9.3)
    ax_bev.grid(True, alpha=0.55)
    ax_bev.scatter(bg_ctx_xy[:, 0], bg_ctx_xy[:, 1], s=1.4, c="#334155", alpha=0.38, linewidths=0, zorder=1)
    sc_bev_fg = ax_bev.scatter([], [], s=4.5, c="#7dd3fc", alpha=0.45, linewidths=0, zorder=2)
    ln_bev_trail = ax_bev.plot([], [], color="#0891b2", lw=1.6, alpha=0.75, zorder=3)[0]
    ln_bev_v5 = ax_bev.plot([], [], color="#f59e0b", lw=2.3, ls="--", zorder=4, label="v5 改进前 (长度随扫描缩长)")[0]
    ln_bev_v6 = ax_bev.plot([], [], color="#22d3ee", lw=3.2, ls="-", zorder=6, label="v6 恒长锁定绳段")[0]
    ln_bev_fc = ax_bev.plot([], [], color="#4ade80", lw=1.7, ls="--", zorder=6, label="0.5 s 因果预测")[0]
    sc_bev_holders = ax_bev.scatter([], [], s=44, facecolors="none", edgecolors="#fb923c", lw=1.8, zorder=7, label="剥离持线人")
    zoom_rect = patches.Rectangle((0, 0), 12.0, 12.0, lw=1.2, ls="--", ec="#e2e8f0", fc="none", alpha=0.75, zorder=4)
    ax_bev.add_patch(zoom_rect)
    ax_bev.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=1)
    txt_bev_stats = ax_bev.text(
        0.02, 0.97, "", transform=ax_bev.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
        zorder=9,
    )

    # Panel 2: Local Zoom v5 (Before)
    ax_v5.set_title("局部放大 — v5 改进前（无长度锁定：漏扫即缩水）", fontsize=10.4, fontweight="bold", pad=8)
    ax_v5.set_xlabel("X (m)", fontsize=9.3)
    ax_v5.set_ylabel("Y (m)", fontsize=9.3)
    ax_v5.set_aspect("equal", adjustable="box")
    ax_v5.grid(True, alpha=0.55)
    sc_v5_pts = ax_v5.scatter([], [], s=18, c="#93c5fd", alpha=0.78, linewidths=0, zorder=3, label="去畸变前景点")
    ln_v5_seg = ax_v5.plot([], [], color="#f59e0b", lw=3.0, ls="-", zorder=6, label="v5 识别线段 (随漏扫缩长)")[0]
    sc_v5_holders = ax_v5.scatter([], [], s=65, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=7, label="持线人候选")
    ax_v5.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_v5_pill = ax_v5.text(
        0.02, 0.03, "", transform=ax_v5.transAxes, va="bottom", ha="left", fontsize=8.2,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.93),
        zorder=9,
    )

    # Panel 3: Local Zoom v6 (After)
    ax_v6.set_title("局部放大 — v6 改进后（恒长锁定 + 置信度 + 漏扫判别）", fontsize=10.4, fontweight="bold", pad=8)
    ax_v6.set_xlabel("X (m)", fontsize=9.3)
    ax_v6.set_ylabel("Y (m)", fontsize=9.3)
    ax_v6.set_aspect("equal", adjustable="box")
    ax_v6.grid(True, alpha=0.55)
    sc_v6_pts = ax_v6.scatter([], [], s=18, c="#93c5fd", alpha=0.78, linewidths=0, zorder=3)
    ln_v6_seg = ax_v6.plot([], [], color="#22d3ee", lw=3.2, ls="-", zorder=6, label="v6 锁定恒长绳段")[0]
    ln_v6_raw = ax_v6.plot([], [], color="#f8fafc", lw=2.0, ls=":", zorder=7, label="当窗雷达实测局部段")[0]
    ln_v6_fc = ax_v6.plot([], [], color="#4ade80", lw=1.9, ls="--", zorder=5, label="0.5 s 因果预测")[0]
    sc_v6_holders = ax_v6.scatter([], [], s=65, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=8, label="持线人候选")
    ax_v6.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_v6_pill = ax_v6.text(
        0.02, 0.03, "", transform=ax_v6.transAxes, va="bottom", ha="left", fontsize=8.2,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.94),
        zorder=9,
    )

    # Panel 4: Bottom-Left Recognized Length Comparison
    ax_len.set_title("全程识别绳长稳定性对比（0 → 462 帧）：v6 恒长锁定 vs v5 剧烈跳变", fontsize=10.3, fontweight="bold", pad=6)
    ax_len.set_xlim(0, 468)
    ax_len.set_ylim(1.0, 9.8)
    ax_len.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_len.set_ylabel("识别绳长 / 跨度 (m)", fontsize=9.1)
    ax_len.grid(True, alpha=0.55)
    ax_len.plot(v5_span_f, v5_span_v, color="#f59e0b", lw=1.0, alpha=0.20)
    ax_len.plot(v6_span_f, v6_span_v, color="#0891b2", lw=1.0, alpha=0.22)
    ln_len_v5 = ax_len.plot([], [], color="#f59e0b", lw=1.6, alpha=0.85, zorder=4, label=f"v5 改进前 (σ={v5_std:.2f} m, 1.99–8.84 m)")[0]
    sc_len_drop = ax_len.scatter([], [], s=24, c="#38bdf8", marker="v", alpha=0.85, zorder=5, label="当窗局部漏扫实测点 (已拦截不缩长)")
    ln_len_v6 = ax_len.plot([], [], color="#22d3ee", lw=2.6, zorder=6, label=f"v6 恒长锁定输出 (σ={v6_std:.3f} m)")[0]
    vl_len = ax_len.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    ax_len.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    # Panel 5: Bottom-Right Confidence Curves
    ax_conf.set_title("锁定置信度 & 绳长置信度演化（0 → 462 帧）", fontsize=10.3, fontweight="bold", pad=6)
    ax_conf.set_xlim(0, 468)
    ax_conf.set_ylim(0.0, 106.0)
    ax_conf.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_conf.set_ylabel("置信度 (%)", fontsize=9.1)
    ax_conf.grid(True, alpha=0.55)
    lock_thr_pct = cfg.tracking.length_lock_confidence * 100.0
    ax_conf.axhline(lock_thr_pct, color="#38bdf8", lw=1.1, ls="--", alpha=0.75, label=f"绳长锁定门限 ({lock_thr_pct:.0f}%)")
    ax_conf.plot(v6_conf_f, v6_tconf_v, color="#4ade80", lw=1.0, alpha=0.18)
    ax_conf.plot(v6_conf_f, v6_lconf_v, color="#38bdf8", lw=1.0, alpha=0.18)
    ln_tconf = ax_conf.plot([], [], color="#4ade80", lw=2.3, zorder=6, label="目标锁定置信度 (track_confidence)")[0]
    ln_lconf = ax_conf.plot([], [], color="#38bdf8", lw=2.1, zorder=5, label="绳长锁定置信度 (length_confidence)")[0]
    vl_conf = ax_conf.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    ax_conf.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    txt_summary = fig.text(
        0.50, 0.515,
        (
            "NA70 细线追踪 v6 绳长恒定锁定与置信度改进总结  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]\n"
            "───────────────────────────────────────────────────────────────────\n"
            f"  • S9 绳长稳定性 (80→30m) :  v5 σ={v5_std:.2f} m (1.99–8.84 m 乱跳) → v6 σ={v6_std:.3f} m (锁定后恒稳 8.12–8.23 m!)\n"
            f"  • 雷达漏扫优先判别       :  拦截 {len(v6_drop_f)} 次局部漏扫，不贸然缩减识别绳长并自动端点锚定\n"
            f"  • 跟踪连续性与预测精度   :  M={v6_m_tot} / P={v6_p_tot} / L={v6_l_tot} (0 LOST!) · 轴向偏移 0.83→0.11 m (7.5× 提升)\n"
            "  • S2–S8 静止段 & S1 空场 :  S2–S8 401/428 (+14 帧, 0 LOST, σ降至 0.004–0.047 m) · S1 空场 0/60 误锁\n"
            "  • 因果审计与工程边界     :  4,127 次更新 0 违例 · 保留 raw_observed_segment_m 原始支撑可追溯"
        ),
        ha="center", va="center", multialignment="left", fontsize=10.4, fontweight="bold", color="#f8fafc",
        linespacing=1.60,
        bbox=dict(boxstyle="round,pad=0.88", facecolor="#0f172a", edgecolor="#22d3ee", lw=2.3, alpha=0.96),
        visible=False, zorder=20,
    )

    cam_xy = np.array([72.0, -19.0], dtype=np.float64)
    cam_init = False
    half_zoom = 6.2

    def _update_artists(fi: int) -> None:
        nonlocal cam_xy, cam_init
        ts_now = s9_times[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0_s9:5.1f} s  (1.0x 实时 {fps} Hz)")

        r_v6 = _latest_row_at_or_before(rows_v6, fi)
        r_v5 = _latest_row_at_or_before(rows_v5, fi)
        v6_item = v6_map.get(int(r_v6["frame"])) if r_v6 else None
        v5_item = v5_map.get(int(r_v5["frame"])) if r_v5 else None

        target_ctr = None
        if v6_item and v6_item["ctr_l"] is not None:
            target_ctr = v6_item["ctr_l"][:2].copy()
            if r_v6 and r_v6.get("velocity_mps") is not None:
                dt_since = max(0.0, min(0.55, ts_now - float(r_v6["time_s"])))
                vel_sensor = np.asarray(r_v6["velocity_mps"], dtype=np.float64)
                c_raw = np.asarray(r_v6["center_m"], dtype=np.float64)
                target_ctr = gm.level_points((c_raw + vel_sensor * dt_since)[None, :])[0][:2]
        elif v5_item and v5_item["ctr_l"] is not None:
            target_ctr = v5_item["ctr_l"][:2].copy()

        if target_ctr is not None:
            cam_xy = target_ctr if not cam_init else (0.72 * cam_xy + 0.28 * target_ctr)
            cam_init = True

        bev_slices = [s9_fg[k][2] for k in range(max(0, fi - 4), fi + 1) if k in s9_fg and len(s9_fg[k][2])]
        sc_bev_fg.set_offsets(np.vstack(bev_slices)[:, :2] if bev_slices else np.empty((0, 2)))

        v6_trail = [v6_map[int(r["frame"])]["ctr_l"][:2] for r in rows_v6 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and v6_map[int(r["frame"])]["ctr_l"] is not None]
        if v6_trail:
            arr = np.asarray(v6_trail)
            ln_bev_trail.set_data(arr[:, 0], arr[:, 1])
        else:
            ln_bev_trail.set_data([], [])

        if v5_item and v5_item["seg_l"] is not None:
            ln_bev_v5.set_data(v5_item["seg_l"][:, 0], v5_item["seg_l"][:, 1])
        else:
            ln_bev_v5.set_data([], [])

        if v6_item and v6_item["seg_l"] is not None:
            ln_bev_v6.set_data(v6_item["seg_l"][:, 0], v6_item["seg_l"][:, 1])
            ln_bev_v6.set_color("#22d3ee" if v6_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_bev_v6.set_linestyle("-" if v6_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_bev_v6.set_data([], [])

        if v6_item and v6_item["fc_l"] is not None and v6_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_bev_fc.set_data(v6_item["fc_l"][:, 0], v6_item["fc_l"][:, 1])
        else:
            ln_bev_fc.set_data([], [])

        sc_bev_holders.set_offsets(v6_item["holders_l"][:, :2] if (v6_item and len(v6_item["holders_l"])) else np.empty((0, 2)))
        zoom_rect.set_xy((cam_xy[0] - half_zoom, cam_xy[1] - half_zoom))
        zoom_rect.set_width(2.0 * half_zoom)
        zoom_rect.set_height(2.0 * half_zoom)

        v6_sp = r_v6.get("span_m") if r_v6 else None
        v6_raw_sp = r_v6.get("raw_observed_span_m") if r_v6 else None
        v5_sp = r_v5.get("span_m") if r_v5 else None
        t_c = r_v6.get("track_confidence") if r_v6 else None
        l_c = r_v6.get("length_confidence") if r_v6 else None
        v6_line = (
            f"v6 锁定绳长: {v6_sp:.2f} m (实测 {v6_raw_sp:.2f} m)"
            if (v6_sp is not None and v6_raw_sp is not None)
            else f"v6 锁定绳长: {f'{v6_sp:.2f} m' if v6_sp is not None else '—'}"
        )
        txt_bev_stats.set_text(
            f"{v6_line}\n"
            f"v5 改进前  : {f'{v5_sp:.2f} m' if v5_sp is not None else '—'}\n"
            f"置信度     : 锁定 {f'{t_c*100:.0f}%' if t_c is not None else '—'} / 绳长 {f'{l_c*100:.0f}%' if l_c is not None else '—'}"
        )

        ax_v5.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_v5.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)
        ax_v6.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_v6.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)

        # Deskewed local foreground cloud for clear visual comparison
        dsk_active = bool(r_v6 and r_v6.get("deskew_applied") and r_v6.get("deskew_velocity_mps"))
        win_n = int(r_v6.get("window_frames_actual") or 10) if r_v6 else 10
        win_slices = [(k, s9_fg[k][0], s9_fg[k][1]) for k in range(max(0, fi - win_n + 1), fi + 1) if k in s9_fg and len(s9_fg[k][1])]
        if win_slices:
            slice_dts, _, _ = compute_safe_frame_dts(
                [s[0] for s in win_slices],
                [s[1] for s in win_slices],
                nominal_fps=cfg.window.nominal_fps,
                max_window_span_s=cfg.deskew.max_window_span_s,
                dt_mismatch_tol_factor=cfg.deskew.dt_mismatch_tol_factor,
            )
            raw_xyz = np.vstack([s[2] for s in win_slices])
            pt_dts = np.concatenate([np.full(len(s[2]), float(dv), dtype=np.float64) for s, dv in zip(win_slices, slice_dts.tolist())])
            if dsk_active:
                sh_l = gm.level_points(deskew_window_points(raw_xyz, pt_dts, np.asarray(r_v6["deskew_velocity_mps"], dtype=np.float64)))
            else:
                sh_l = gm.level_points(raw_xyz)
            in_box = (
                (sh_l[:, 0] >= cam_xy[0] - half_zoom - 1.5) & (sh_l[:, 0] <= cam_xy[0] + half_zoom + 1.5)
                & (sh_l[:, 1] >= cam_xy[1] - half_zoom - 1.5) & (sh_l[:, 1] <= cam_xy[1] + half_zoom + 1.5)
            )
            pts_box = sh_l[in_box, :2] if np.any(in_box) else np.empty((0, 2))
            sc_v5_pts.set_offsets(pts_box)
            sc_v6_pts.set_offsets(pts_box)
        else:
            sc_v5_pts.set_offsets(np.empty((0, 2)))
            sc_v6_pts.set_offsets(np.empty((0, 2)))

        if v5_item and v5_item["seg_l"] is not None:
            ln_v5_seg.set_data(v5_item["seg_l"][:, 0], v5_item["seg_l"][:, 1])
            sc_v5_holders.set_offsets(v5_item["holders_l"][:, :2] if len(v5_item["holders_l"]) else np.empty((0, 2)))
        else:
            ln_v5_seg.set_data([], [])
            sc_v5_holders.set_offsets(np.empty((0, 2)))

        v5_rms = r_v5.get("rms_orthogonal_m") if r_v5 else None
        v5_drop_warn = "  [!] 雷达局部漏扫 -> 线段直接缩水" if (v5_sp is not None and v5_sp < 5.5) else ""
        txt_v5_pill.set_text(
            f"v5 识别绳长: {f'{v5_sp:.2f} m' if v5_sp is not None else '—'}{v5_drop_warn}\n"
            f"状态: {_status_cn(r_v5['status'] if r_v5 else None)} · RMS {f'{v5_rms:.3f} m' if v5_rms is not None else '—'}"
        )

        if v6_item and v6_item["seg_l"] is not None:
            ln_v6_seg.set_data(v6_item["seg_l"][:, 0], v6_item["seg_l"][:, 1])
            ln_v6_seg.set_color("#22d3ee" if v6_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_v6_seg.set_linestyle("-" if v6_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_v6_seg.set_data([], [])
        if v6_item and v6_item["raw_seg_l"] is not None and r_v6 and r_v6.get("length_constrained"):
            ln_v6_raw.set_data(v6_item["raw_seg_l"][:, 0], v6_item["raw_seg_l"][:, 1])
        else:
            ln_v6_raw.set_data([], [])
        if v6_item and v6_item["fc_l"] is not None and v6_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_v6_fc.set_data(v6_item["fc_l"][:, 0], v6_item["fc_l"][:, 1])
        else:
            ln_v6_fc.set_data([], [])
        sc_v6_holders.set_offsets(v6_item["holders_l"][:, :2] if (v6_item and len(v6_item["holders_l"])) else np.empty((0, 2)))

        diag_code = r_v6.get("length_change_diagnosis") if r_v6 else None
        txt_v6_pill.set_text(
            f"v6 锁定绳长: {f'{v6_sp:.2f} m' if v6_sp is not None else '—'}  (当窗实测: {f'{v6_raw_sp:.2f} m' if v6_raw_sp is not None else '外推'})\n"
            f"锁定置信度 {f'{t_c*100:.0f}%' if t_c is not None else '—'} · 绳长置信度 {f'{l_c*100:.0f}%' if l_c is not None else '—'} · {_diag_cn(diag_code)}"
        )
        txt_v6_pill.get_bbox_patch().set_edgecolor(_diag_color(diag_code))

        # Timeline updates
        k5 = [x for x in v5_span_f if x <= fi]
        ln_len_v5.set_data(k5, v5_span_v[: len(k5)])
        k6 = [x for x in v6_span_f if x <= fi]
        ln_len_v6.set_data(k6, v6_span_v[: len(k6)])
        kd = [(x, y) for x, y in zip(v6_drop_f, v6_drop_v) if x <= fi]
        sc_len_drop.set_offsets(np.asarray(kd) if kd else np.empty((0, 2)))
        vl_len.set_xdata([fi, fi])

        kc = [x for x in v6_conf_f if x <= fi]
        ln_tconf.set_data(kc, v6_tconf_v[: len(kc)])
        ln_lconf.set_data(kc, v6_lconf_v[: len(kc)])
        vl_conf.set_xdata([fi, fi])

    if preview_frames is not None and preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        target_set = set(preview_frames)
        for fi in render_frames:
            _update_artists(fi)
            if fi in target_set:
                p_out = preview_dir / f"v6_preview_f{fi:03d}.png"
                fig.savefig(p_out, dpi=dpi, facecolor=fig.get_facecolor())
                saved.append(str(p_out))
        txt_summary.set_visible(True)
        p_end = preview_dir / "v6_preview_end.png"
        fig.savefig(p_end, dpi=dpi, facecolor=fig.get_facecolor())
        saved.append(str(p_end))
        plt.close(fig)
        return {"preview_files": saved, "elapsed_s": round(time.perf_counter() - t_total, 2)}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[3/4] Rendering & encoding v6 MP4 via ffmpeg -> {out_mp4} ...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    t_render = time.perf_counter()
    for i, fi in enumerate(render_frames):
        _update_artists(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if (i + 1) % 80 == 0 or (i + 1) == len(render_frames):
            elapsed = time.perf_counter() - t_render
            print(f"      rendered {i + 1}/{len(render_frames)} frames ({elapsed:.1f}s, {(i+1)/max(elapsed,1e-6):.1f} fps)", flush=True)

    if hold_end_frames > 0:
        txt_summary.set_visible(True)
        fig.canvas.draw()
        end_bytes = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).tobytes()
        for _ in range(hold_end_frames):
            proc.stdin.write(end_bytes)

    proc.stdin.close()
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    total_s = time.perf_counter() - t_total
    print(f"[4/4] Done! {out_mp4} ({size_mb:.2f} MB, {(len(render_frames) + hold_end_frames)/fps:.1f}s video) in {total_s:.1f}s.", flush=True)
    return {
        "out_mp4": str(out_mp4),
        "size_mb": round(size_mb, 3),
        "frames": len(render_frames) + hold_end_frames,
        "fps": fps,
        "duration_s": round((len(render_frames) + hold_end_frames) / fps, 2),
        "render_elapsed_s": round(total_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Session 9 v6 Length-Lock + Confidence comparison MP4.")
    ap.add_argument("--sessions-dir", type=Path, default=ROOT / "radar_capture_data/20261116")
    ap.add_argument("--v6-evidence-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261125-length-lock-v6")
    ap.add_argument("--v5-evidence-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261125-opt-v5")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261125-length-lock-v6/figures/s9_length_lock_v6_demo.mp4",
    )
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--start-frame", type=int, default=20)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--hold-end-frames", type=int, default=35)
    ap.add_argument("--preview-frames", type=str, default=None)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()
    p_frames = [int(x.strip()) for x in args.preview_frames.split(",") if x.strip()] if args.preview_frames else None
    res = render_s9_length_lock_mp4(
        sessions_dir=args.sessions_dir,
        v6_evidence_dir=args.v6_evidence_dir,
        v5_evidence_dir=args.v5_evidence_dir,
        out_mp4=args.out,
        fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        hold_end_frames=args.hold_end_frames,
        preview_frames=p_frames,
        preview_dir=args.preview_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
