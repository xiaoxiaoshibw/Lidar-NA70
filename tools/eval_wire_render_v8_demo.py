"""Render 1.0x real-time HD MP4 + compact GIF tracking animations comparing thin-wire v7 vs v8
on `radar_capture_data/1125` short-rope recordings:
  1. S2 (`往远处走`, CleanBG): showcases 12 LOST -> 0 LOST (84.9% -> 96.2%) via far relock
     corridor recovery + receding radial deskew windowing (0 track FP);
  2. S3 (`左右`, Mode B 50f zero external background): showcases 55.0% (13 LOST) -> 71.0%
     (0 LOST) via strictly causal free-space background carving + far tentative/relock
     windowing (0 track FP).

Matches the dark-theme multi-panel dashboard layout of `render_wire_length_lock_mp4.py`.
Status of all real-PCAP outputs: REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from eval_wire_1125_v8 import build_cross_session_static_bg, decode_full, make_ablation_cfg  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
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


def _status_cn(status: str | None) -> str:
    return {
        PLAYGROUND_STATUS_MEASURED: "当前实测",
        PLAYGROUND_STATUS_PREDICTED: "短期外推",
        PLAYGROUND_STATUS_LOST: "失锁 LOST",
        PLAYGROUND_STATUS_BOOTSTRAP: "自建背景中",
        "TENTATIVE": "试锁确认中",
        "NO_TARGET": "无目标",
    }.get(str(status), str(status or "—"))


def _policy_cn(reason: str | None) -> str:
    return {
        "UNLOCKED_INIT": "初捕10f",
        "UNLOCKED_SHORT_FALLBACK": "初捕短窗5f",
        "RELOCK_FAR": "远距重捕15f",
        "TENTATIVE_FAR": "远距确认15f",
        "STATIC_NEAR": "静止近距5f",
        "STATIC_MID": "静止中距10f",
        "STATIC_FAR": "静止远距15f",
        "STATIC_FAR_MID_FALLBACK": "远距中窗10f",
        "STATIC_SHORT_FALLBACK": "静止短窗6f",
        "DESKEW_FAR_SLOW": "去畸变远慢14f",
        "DESKEW_FAR_MEDIUM": "去畸变远中速14f",
        "DESKEW_RECEDING_MID": "径向远离12f",
        "DESKEW_SPARSE_EXPAND": "稀疏扩窗14f",
        "DESKEW_MEDIUM": "去畸变中速10f",
        "DESKEW_FAST": "去畸变高速8f",
        "DESKEW_SPRINT": "去畸变冲刺6f",
        "DESKEW_SPRINT_FAR": "去畸变远保底8f",
        "DESKEW_SHORT_FALLBACK": "去畸变短窗5f",
        "BOOTSTRAP": "自建背景",
    }.get(str(reason or ""), str(reason or "—"))


def _latest_row_at_or_before(rows: list[dict], frame_idx: int) -> dict | None:
    res = None
    for r in rows:
        if int(r["frame"]) <= frame_idx:
            res = r
        else:
            break
    return res


def _extract_segment(row: dict | None) -> tuple[np.ndarray | None, str]:
    if not row:
        return None, "NONE"
    st = row.get("status")
    if st == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
        return np.asarray(row["measured_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_MEASURED
    if st == PLAYGROUND_STATUS_PREDICTED and row.get("predicted_segment_m"):
        return np.asarray(row["predicted_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_PREDICTED
    return None, str(st or "NONE")


def _run_with_fg_capture(cfg, frames, *, bg_frames=None):
    """Run PlaygroundWireEngine strictly causally and capture per-frame leveled foreground for display."""
    eng = PlaygroundWireEngine(cfg)
    if bg_frames is not None:
        eng.seed_external_background(bg_frames)
    rows: list[dict] = []
    fg_by_frame: dict[int, tuple[float, np.ndarray]] = {}
    for fidx, ts, xyz, pt_off in frames:
        row = eng.ingest_frame(fidx, ts, xyz, point_time_offsets_s=pt_off)
        if row is not None:
            rows.append(row)
        if eng._buffer and eng._buffer[-1].frame_index == int(fidx):
            fg_by_frame[int(fidx)] = (float(ts), eng._buffer[-1].xyz.copy())
        else:
            fg_by_frame[int(fidx)] = (float(ts), np.empty((0, 3), dtype=np.float64))
    return rows, fg_by_frame, eng.ground_model


def _encode_gif_from_mp4(ffmpeg: str, mp4_path: Path, gif_path: Path, *, width: int = 960, fps: int = 5) -> float:
    """Convert rendered MP4 to a crisp compact GIF via OpenCV/ffmpeg + Pillow adaptive palette."""
    from PIL import Image
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path} for GIF export")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    step = max(1, int(round(src_fps / max(fps, 1))))
    pil_frames: list[Image.Image] = []
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                im = Image.fromarray(rgb)
                h_new = int(round(im.height * (width / max(im.width, 1))))
                im = im.resize((width, h_new), Image.Resampling.LANCZOS)
                pil_frames.append(im.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG))
            idx += 1
    finally:
        cap.release()
    if not pil_frames:
        raise RuntimeError(f"No frames decoded from {mp4_path}")
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000.0 / max(fps, 1))),
        loop=0,
        optimize=True,
    )
    return gif_path.stat().st_size / (1024 * 1024)


def render_v7_vs_v8_demo(
    *,
    scenario: str,
    frames: list,
    bg_frames: list[np.ndarray] | None,
    context_bg_frames: list[np.ndarray],
    out_mp4: Path,
    out_gif: Path | None = None,
    fps: int = 10,
    hold_end_frames: int = 30,
    preview_frame: int | None = None,
    preview_png: Path | None = None,
) -> dict:
    """Render side-by-side v7 vs v8 tracking animation for a 1125 scenario."""
    t_total = time.perf_counter()
    _setup_style()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg executable not found in PATH")

    v8_cfg = load_playground_wire_config()
    v7_cfg = make_ablation_cfg(v8_cfg, p1=False, p2=False, p3=False)
    is_mode_b = bg_frames is None
    if is_mode_b:
        v8_cfg = replace(v8_cfg, background=replace(v8_cfg.background, bootstrap_frames=50))
        v7_cfg = replace(v7_cfg, background=replace(v7_cfg.background, bootstrap_frames=50))

    print(f"[{scenario}] Running v7 & v8 causal engines ({'Mode B 50f' if is_mode_b else 'CleanBG'})...", flush=True)
    rows_v7, fg_v7, _ = _run_with_fg_capture(v7_cfg, frames, bg_frames=bg_frames)
    rows_v8, fg_v8, gm = _run_with_fg_capture(v8_cfg, frames, bg_frames=bg_frames)

    # Background context cloud (leveled X-Y)
    bg_ctx_raw = np.vstack(context_bg_frames[:25])
    bg_ctx_l = gm.level_points(bg_ctx_raw)

    frame_indices = [int(x[0]) for x in frames]
    times_by_f = {int(x[0]): float(x[1]) for x in frames}
    t0 = times_by_f[frame_indices[0]]
    max_frame = frame_indices[-1]
    start_frame = 0

    # Pre-level foreground points for fast rendering
    fg_v8_l = {fi: gm.level_points(pts) if len(pts) else np.empty((0, 3), dtype=np.float64) for fi, (_, pts) in fg_v8.items()}
    fg_v7_l = {fi: gm.level_points(pts) if len(pts) else np.empty((0, 3), dtype=np.float64) for fi, (_, pts) in fg_v7.items()}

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

    v7_map = _prelevel(rows_v7)
    v8_map = _prelevel(rows_v8)

    # Compute summary stats (31-84 m infield scene-zone diagnostic)
    def _stats(rows: list[dict]) -> dict:
        nb = [r for r in rows if r["status"] != PLAYGROUND_STATUS_BOOTSTRAP]
        m = [r for r in nb if r["status"] == PLAYGROUND_STATUS_MEASURED and 31.0 <= float(r["center_range_m"]) <= 84.0]
        p = [r for r in nb if r["status"] == PLAYGROUND_STATUS_PREDICTED and r.get("center_range_m") is not None and 31.0 <= float(r["center_range_m"]) <= 84.0]
        lost = [r for r in nb if r["status"] == PLAYGROUND_STATUS_LOST]
        fp = [
            r for r in nb
            if r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)
            and r.get("center_range_m") is not None
            and not (31.0 <= float(r["center_range_m"]) <= 84.0)
        ]
        cont = 100.0 * (len(m) + len(p)) / max(1, len(nb))
        return {"upd": len(nb), "m": len(m), "p": len(p), "l": len(lost), "fp": len(fp), "cont": cont}

    st7 = _stats(rows_v7)
    st8 = _stats(rows_v8)

    # Scenario-specific camera & BEV bounds
    if scenario == "s2_cleanbg":
        bev_xlim, bev_ylim = (26.0, 72.0), (-42.0, -9.0)
        init_cam = np.array([34.5, -16.5], dtype=np.float64)
        half_zoom = 5.0
        title_main = "NA70 细线追踪 v8 · 1125 S2 往远处走（36 → 75 m · CleanBG 诊断对比：v7 12 LOST → v8 0 LOST）"
        subtitle_main = "径向远离自适应去畸变（12–14f） + 远距走廊重捕 + 持线人去重 + 垂直速限 · 纯因果 0 跑道误锁 · REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED"
        summary_text = (
            "1125 S2 往远处走（36 → 75 m）v7 vs v8 对比总结  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]\n"
            "───────────────────────────────────────────────────────────────────\n"
            f"  • 跟踪连续率 (CleanBG)   :  v7 {st7['m']}+{st7['p']}/{st7['upd']} ({st7['cont']:.1f}%)  →  v8 {st8['m']}+{st8['p']}/{st8['upd']} ({st8['cont']:.1f}%)\n"
            f"  • 失锁次数 LOST          :  v7 {st7['l']} 次失锁  →  v8 {st8['l']} 次失锁（全程 0 LOST！）\n"
            f"  • 跑道/围栏误锁 FP       :  v7 {st7['fp']}  →  v8 {st8['fp']}（0 跑道误锁）\n"
            "  • 关键机制               :  径向远离扩窗（12/14f）+ 远距走廊重捕 + 垂直速限（防 75 m 漂移）\n"
            "  • 因果与历史回归         :  7,319 次更新 0 违例 · 20261116 九段零退化（S1 空场 0/60）"
        )
    else:
        bev_xlim, bev_ylim = (54.0, 80.0), (-44.0, -18.0)
        init_cam = np.array([69.5, -31.0], dtype=np.float64)
        half_zoom = 5.6
        title_main = "NA70 细线追踪 v8 · 1125 S3 左右横移（~75 m · Mode B 50f 零外部背景：v7 55.0% → v8 71.0% / 0 LOST）"
        subtitle_main = "Mode B 因果射线穿透清空开场静止绳体残留 + 远距确认/重捕扩窗（15f） · 纯因果 0 跑道误锁 · REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED"
        max_carved = max((int(r.get("background_carved_voxels") or 0) for r in rows_v8), default=0)
        summary_text = (
            "1125 S3 左右横移（~75 m · 零外部背景 Mode B 50f）v7 vs v8 对比总结  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]\n"
            "─────────────────────────────────────────────────────────────────────────\n"
            f"  • Mode B 连续锁定率      :  v7 {st7['m']}+{st7['p']}/{st7['upd']} ({st7['cont']:.1f}%)  →  v8 {st8['m']}+{st8['p']}/{st8['upd']} ({st8['cont']:.1f}%，+16.0 pp)\n"
            f"  • 折返失锁次数 LOST      :  v7 {st7['l']} 次失锁（回原位被背景吸收） →  v8 {st8['l']} 次失锁（锁后 0 LOST！）\n"
            f"  • 跑道/围栏误锁 FP       :  v7 {st7['fp']}  →  v8 {st8['fp']}（0 跑道误锁）\n"
            f"  • 因果背景清空机制       :  仅 Mode B 生效，背后射线穿透清空残留（累计 {max_carved} 体素），折返不自吸\n"
            "  • 因果与历史回归         :  7,319 次更新 0 违例 · 20261116 九段零退化（Mode B S1 150f = 0 误锁）"
        )

    ctx_mask = (
        (bg_ctx_l[:, 0] >= bev_xlim[0] - 4.0) & (bg_ctx_l[:, 0] <= bev_xlim[1] + 4.0)
        & (bg_ctx_l[:, 1] >= bev_ylim[0] - 4.0) & (bg_ctx_l[:, 1] <= bev_ylim[1] + 4.0)
        & (bg_ctx_l[:, 2] >= -3.5) & (bg_ctx_l[:, 2] <= 6.0)
    )
    ctx_sub = bg_ctx_l[ctx_mask]
    stride = max(1, len(ctx_sub) // 6500)
    bg_ctx_xy = ctx_sub[::stride, :2]

    # Precompute bottom-panel timelines
    def _extract_series(rows: list[dict]):
        mf, mr, pf, pr, lf = [], [], [], [], []
        wf, wv, cf, cv = [], [], [], []
        for r in rows:
            fi = int(r["frame"])
            st = r["status"]
            rng = r.get("center_range_m")
            if st == PLAYGROUND_STATUS_MEASURED and rng is not None:
                mf.append(fi)
                mr.append(float(rng))
            elif st == PLAYGROUND_STATUS_PREDICTED and rng is not None:
                pf.append(fi)
                pr.append(float(rng))
            elif st == PLAYGROUND_STATUS_LOST:
                lf.append(fi)
            if r.get("window_frames_actual") is not None and st != PLAYGROUND_STATUS_BOOTSTRAP:
                wf.append(fi)
                wv.append(int(r["window_frames_actual"]))
            if r.get("background_carved_voxels") is not None:
                cf.append(fi)
                cv.append(int(r["background_carved_voxels"]))
        return mf, mr, pf, pr, lf, wf, wv, cf, cv

    m7f, m7r, p7f, p7r, l7f, w7f, w7v, _, _ = _extract_series(rows_v7)
    m8f, m8r, p8f, p8r, l8f, w8f, w8v, c8f, c8v = _extract_series(rows_v8)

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
    ax_v7 = fig.add_subplot(gs[0, 1])
    ax_v8 = fig.add_subplot(gs[0, 2])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.19)
    ax_rng = fig.add_subplot(gs_bot[0, 0])
    ax_aux = fig.add_subplot(gs_bot[0, 1])

    fig.text(0.048, 0.972, title_main, fontsize=12.6, fontweight="bold", color="#f8fafc", va="top")
    txt_clock = fig.text(0.955, 0.970, "", fontsize=10.2, color="#cbd5e1", ha="right", va="top")
    fig.text(0.048, 0.933, subtitle_main, fontsize=8.8, color="#94a3b8", va="top")

    # Panel 1: Global BEV
    ax_bev.set_title("全局俯视 BEV（地面配平 X-Y）：v8 改进后 vs v7 基线", fontsize=10.3, fontweight="bold", pad=8)
    ax_bev.set_xlim(*bev_xlim)
    ax_bev.set_ylim(*bev_ylim)
    ax_bev.set_xlabel("前向距离 X (m)", fontsize=9.2)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=9.2)
    ax_bev.grid(True, alpha=0.55)
    ax_bev.scatter(bg_ctx_xy[:, 0], bg_ctx_xy[:, 1], s=1.4, c="#334155", alpha=0.40, linewidths=0, zorder=1)
    sc_bev_fg = ax_bev.scatter([], [], s=5.5, c="#7dd3fc", alpha=0.55, linewidths=0, zorder=2)
    ln_bev_trail = ax_bev.plot([], [], color="#0891b2", lw=1.7, alpha=0.78, zorder=3)[0]
    ln_bev_v7 = ax_bev.plot([], [], color="#f59e0b", lw=2.4, ls="--", zorder=4, label="v7 基线线段")[0]
    ln_bev_v8 = ax_bev.plot([], [], color="#22d3ee", lw=3.2, ls="-", zorder=6, label="v8 锁定绳段")[0]
    ln_bev_fc = ax_bev.plot([], [], color="#4ade80", lw=1.7, ls="--", zorder=6, label="0.5 s 因果预测")[0]
    sc_bev_holders = ax_bev.scatter([], [], s=48, facecolors="none", edgecolors="#fb923c", lw=1.8, zorder=7, label="剥离持线人")
    zoom_rect = patches.Rectangle((0, 0), 2 * half_zoom, 2 * half_zoom, lw=1.2, ls="--", ec="#e2e8f0", fc="none", alpha=0.75, zorder=4)
    ax_bev.add_patch(zoom_rect)
    ax_bev.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_bev_stats = ax_bev.text(
        0.02, 0.97, "", transform=ax_bev.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
        zorder=9,
    )

    # Panel 2: Local Zoom v7
    ax_v7.set_title("局部放大 — v7 基线（改进前）", fontsize=10.3, fontweight="bold", pad=8)
    ax_v7.set_xlabel("X (m)", fontsize=9.2)
    ax_v7.set_ylabel("Y (m)", fontsize=9.2)
    ax_v7.set_aspect("equal", adjustable="box")
    ax_v7.grid(True, alpha=0.55)
    sc_v7_pts = ax_v7.scatter([], [], s=20, c="#93c5fd", alpha=0.78, linewidths=0, zorder=3, label="当窗前景点")
    ln_v7_seg = ax_v7.plot([], [], color="#f59e0b", lw=3.0, ls="-", zorder=6, label="v7 识别绳段")[0]
    sc_v7_holders = ax_v7.scatter([], [], s=68, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=7, label="持线人候选")
    ax_v7.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_v7_pill = ax_v7.text(
        0.02, 0.03, "", transform=ax_v7.transAxes, va="bottom", ha="left", fontsize=8.2,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.93),
        zorder=9,
    )

    # Panel 3: Local Zoom v8
    ax_v8.set_title("局部放大 — v8（改进后）", fontsize=10.3, fontweight="bold", pad=8)
    ax_v8.set_xlabel("X (m)", fontsize=9.2)
    ax_v8.set_ylabel("Y (m)", fontsize=9.2)
    ax_v8.set_aspect("equal", adjustable="box")
    ax_v8.grid(True, alpha=0.55)
    sc_v8_pts = ax_v8.scatter([], [], s=20, c="#93c5fd", alpha=0.78, linewidths=0, zorder=3, label="去畸变/当窗前景点")
    ln_v8_seg = ax_v8.plot([], [], color="#22d3ee", lw=3.2, ls="-", zorder=6, label="v8 锁定绳段")[0]
    ln_v8_raw = ax_v8.plot([], [], color="#f8fafc", lw=1.9, ls=":", zorder=7, label="当窗实测局部段")[0]
    ln_v8_fc = ax_v8.plot([], [], color="#4ade80", lw=1.9, ls="--", zorder=5, label="0.5 s 因果预测")[0]
    sc_v8_holders = ax_v8.scatter([], [], s=68, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=8, label="持线人候选")
    ax_v8.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_v8_pill = ax_v8.text(
        0.02, 0.03, "", transform=ax_v8.transAxes, va="bottom", ha="left", fontsize=8.2,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.94),
        zorder=9,
    )

    # Panel 4: Bottom-Left Range + LOST timeline
    ax_rng.set_title(f"全程斜距与连续性对比（0 → {max_frame} 帧）：v8 0 失锁 vs v7 频发 LOST", fontsize=10.2, fontweight="bold", pad=6)
    ax_rng.set_xlim(0, max_frame + 8)
    rng_ylim = (30.0, 82.0) if scenario == "s2_cleanbg" else (65.0, 82.0)
    ax_rng.set_ylim(*rng_ylim)
    ax_rng.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_rng.set_ylabel("绳中心斜距 (m)", fontsize=9.1)
    ax_rng.grid(True, alpha=0.55)
    if is_mode_b:
        ax_rng.axvspan(0, 49, color="#334155", alpha=0.35, label="开场 50f 自建背景 (BOOTSTRAP)")
    sc_rng_v7_m = ax_rng.scatter([], [], s=16, c="#f59e0b", alpha=0.75, zorder=3, label=f"v7 实测 ({st7['m']} M / {st7['l']} LOST)")
    sc_rng_v7_l = ax_rng.scatter([], [], s=34, c="#ef4444", marker="x", lw=1.6, zorder=5, label="v7 失锁 LOST")
    sc_rng_v8_m = ax_rng.scatter([], [], s=22, c="#22d3ee", alpha=0.95, zorder=6, label=f"v8 实测 ({st8['m']} M / {st8['l']} LOST)")
    sc_rng_v8_p = ax_rng.scatter([], [], s=18, c="#facc15", marker="s", alpha=0.85, zorder=5, label=f"v8 外推 ({st8['p']} P)")
    sc_rng_v8_l = ax_rng.scatter([], [], s=34, c="#fb7185", marker="X", zorder=7, label="v8 失锁 LOST" if st8["l"] > 0 else None)
    vl_rng = ax_rng.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    ax_rng.legend(loc="lower right" if scenario == "s2_cleanbg" else "lower left", fontsize=7.5, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    # Panel 5: Bottom-Right Auxiliary diagnostic (S2: Adaptive window size; S3 Mode B: Causal carved voxels + window)
    ax_aux.set_xlim(0, max_frame + 8)
    ax_aux.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_aux.grid(True, alpha=0.55)
    if is_mode_b:
        ax_aux.set_title("Mode B 因果背景清空体素数（累计）与 v8 滑窗长度", fontsize=10.2, fontweight="bold", pad=6)
        ax_aux.axvspan(0, 49, color="#334155", alpha=0.35)
        max_c = max(c8v) if c8v else 100
        ax_aux.set_ylim(0, max(100, int(max_c * 1.15)))
        ax_aux.set_ylabel("因果清空体素数 (voxels)", fontsize=9.1, color="#38bdf8")
        ln_carve = ax_aux.plot([], [], color="#38bdf8", lw=2.5, zorder=6, label="v8 因果射线穿透清空体素（仅 Mode B）")[0]
        ax_aux2 = ax_aux.twinx()
        ax_aux2.set_ylim(3.5, 17.5)
        ax_aux2.set_ylabel("滑窗帧数 (frames)", fontsize=9.0, color="#4ade80")
        ax_aux2.tick_params(axis="y", colors="#4ade80")
        ln_w8 = ax_aux2.step([], [], where="post", color="#4ade80", lw=1.8, alpha=0.85, zorder=4, label="v8 动态窗长")[0]
        ln_w7 = ax_aux2.step([], [], where="post", color="#f59e0b", lw=1.3, ls="--", alpha=0.65, zorder=3, label="v7 动态窗长")[0]
        vl_aux = ax_aux.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
        h1, l1 = ax_aux.get_legend_handles_labels()
        h2, l2 = ax_aux2.get_legend_handles_labels()
        ax_aux.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.5, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    else:
        ax_aux.set_title("自适应滑窗长度对比（v8 径向远离 12–14f + 远距 15f vs v7）", fontsize=10.2, fontweight="bold", pad=6)
        ax_aux.set_ylim(3.5, 17.0)
        ax_aux.set_ylabel("滑窗帧数 (frames)", fontsize=9.1)
        ln_w7 = ax_aux.step([], [], where="post", color="#f59e0b", lw=1.7, ls="--", alpha=0.80, zorder=4, label="v7 窗长 (60 m 超 1.2 m/s 跌回 10f)")[0]
        ln_w8 = ax_aux.step([], [], where="post", color="#22d3ee", lw=2.5, zorder=6, label="v8 窗长 (径向远离 12f / 远中速 14f / 远距 15f)")[0]
        ln_carve = None
        vl_aux = ax_aux.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
        ax_aux.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    txt_summary = fig.text(
        0.50, 0.515, summary_text,
        ha="center", va="center", multialignment="left", fontsize=10.2, fontweight="bold", color="#f8fafc",
        linespacing=1.60,
        bbox=dict(boxstyle="round,pad=0.88", facecolor="#0f172a", edgecolor="#22d3ee", lw=2.3, alpha=0.96),
        visible=False, zorder=20,
    )

    cam_xy = init_cam.copy()
    cam_init = False
    lost_y_v7 = rng_ylim[0] + (rng_ylim[1] - rng_ylim[0]) * 0.06
    lost_y_v8 = rng_ylim[0] + (rng_ylim[1] - rng_ylim[0]) * 0.12

    def _update_artists(fi: int) -> None:
        nonlocal cam_xy, cam_init
        ts_now = times_by_f[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0:5.1f} s  (1.0x 实时 {fps} Hz)")

        r_v8 = _latest_row_at_or_before(rows_v8, fi)
        r_v7 = _latest_row_at_or_before(rows_v7, fi)
        v8_item = v8_map.get(int(r_v8["frame"])) if r_v8 else None
        v7_item = v7_map.get(int(r_v7["frame"])) if r_v7 else None

        target_ctr = None
        if v8_item and v8_item["ctr_l"] is not None:
            target_ctr = v8_item["ctr_l"][:2].copy()
            if r_v8 and r_v8.get("velocity_mps") is not None:
                dt_since = max(0.0, min(0.55, ts_now - float(r_v8["time_s"])))
                vel_s = np.asarray(r_v8["velocity_mps"], dtype=np.float64)
                c_raw = np.asarray(r_v8["center_m"], dtype=np.float64)
                target_ctr = gm.level_points((c_raw + vel_s * dt_since)[None, :])[0][:2]
        elif v7_item and v7_item["ctr_l"] is not None:
            target_ctr = v7_item["ctr_l"][:2].copy()

        if target_ctr is not None:
            cam_xy = target_ctr if not cam_init else (0.72 * cam_xy + 0.28 * target_ctr)
            cam_init = True

        # Global BEV foreground (last 5 frames)
        bev_slices = [fg_v8_l[k] for k in range(max(0, fi - 4), fi + 1) if k in fg_v8_l and len(fg_v8_l[k])]
        sc_bev_fg.set_offsets(np.vstack(bev_slices)[:, :2] if bev_slices else np.empty((0, 2)))

        v8_trail = [
            v8_map[int(r["frame"])]["ctr_l"][:2]
            for r in rows_v8
            if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and v8_map[int(r["frame"])]["ctr_l"] is not None
        ]
        if v8_trail:
            arr_tr = np.asarray(v8_trail)
            ln_bev_trail.set_data(arr_tr[:, 0], arr_tr[:, 1])
        else:
            ln_bev_trail.set_data([], [])

        if v7_item and v7_item["seg_l"] is not None:
            ln_bev_v7.set_data(v7_item["seg_l"][:, 0], v7_item["seg_l"][:, 1])
        else:
            ln_bev_v7.set_data([], [])

        if v8_item and v8_item["seg_l"] is not None:
            ln_bev_v8.set_data(v8_item["seg_l"][:, 0], v8_item["seg_l"][:, 1])
            ln_bev_v8.set_color("#22d3ee" if v8_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_bev_v8.set_linestyle("-" if v8_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_bev_v8.set_data([], [])

        if v8_item and v8_item["fc_l"] is not None and v8_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_bev_fc.set_data(v8_item["fc_l"][:, 0], v8_item["fc_l"][:, 1])
        else:
            ln_bev_fc.set_data([], [])

        sc_bev_holders.set_offsets(v8_item["holders_l"][:, :2] if (v8_item and len(v8_item["holders_l"])) else np.empty((0, 2)))
        zoom_rect.set_xy((cam_xy[0] - half_zoom, cam_xy[1] - half_zoom))

        v8_r = r_v8.get("center_range_m") if r_v8 else None
        v7_r = r_v7.get("center_range_m") if r_v7 else None
        v8_carved = int(r_v8.get("background_carved_voxels") or 0) if r_v8 else 0
        carve_line = f"\n背景清空 : {v8_carved} 体素 (Mode B)" if is_mode_b else ""
        txt_bev_stats.set_text(
            f"v8 状态 : {_status_cn(r_v8['status'] if r_v8 else None)} ({f'{v8_r:.1f} m' if v8_r is not None else '—'})\n"
            f"v7 状态 : {_status_cn(r_v7['status'] if r_v7 else None)} ({f'{v7_r:.1f} m' if v7_r is not None else '—'})"
            f"{carve_line}"
        )

        ax_v7.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_v7.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)
        ax_v8.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_v8.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)

        # Local point clouds for v7 & v8 (show deskewed cloud on v8 when deskew_applied)
        def _local_cloud(fg_raw_map, fg_lvl_map, r_cur):
            wn = int(r_cur.get("window_frames_actual") or 10) if r_cur else 10
            wn = max(1, min(15, wn))
            dsk_on = bool(r_cur and r_cur.get("deskew_applied") and r_cur.get("deskew_velocity_mps"))
            if dsk_on:
                sl = [(k, fg_raw_map[k][0], fg_raw_map[k][1]) for k in range(max(0, fi - wn + 1), fi + 1) if k in fg_raw_map and len(fg_raw_map[k][1])]
                if not sl:
                    return np.empty((0, 2))
                dts, _, _ = compute_safe_frame_dts(
                    [s[0] for s in sl], [s[1] for s in sl],
                    nominal_fps=v8_cfg.window.nominal_fps,
                    max_window_span_s=v8_cfg.deskew.max_window_span_s,
                    dt_mismatch_tol_factor=v8_cfg.deskew.dt_mismatch_tol_factor,
                )
                raw_cat = np.vstack([s[2] for s in sl])
                pt_dts = np.concatenate([np.full(len(s[2]), float(dv)) for s, dv in zip(sl, dts.tolist())])
                lvl = gm.level_points(deskew_window_points(raw_cat, pt_dts, np.asarray(r_cur["deskew_velocity_mps"], dtype=np.float64)))
            else:
                sl = [fg_lvl_map[k] for k in range(max(0, fi - wn + 1), fi + 1) if k in fg_lvl_map and len(fg_lvl_map[k])]
                if not sl:
                    return np.empty((0, 2))
                lvl = np.vstack(sl)
            in_b = (
                (lvl[:, 0] >= cam_xy[0] - half_zoom - 1.2) & (lvl[:, 0] <= cam_xy[0] + half_zoom + 1.2)
                & (lvl[:, 1] >= cam_xy[1] - half_zoom - 1.2) & (lvl[:, 1] <= cam_xy[1] + half_zoom + 1.2)
            )
            return lvl[in_b, :2] if np.any(in_b) else np.empty((0, 2))

        sc_v7_pts.set_offsets(_local_cloud(fg_v7, fg_v7_l, r_v7))
        sc_v8_pts.set_offsets(_local_cloud(fg_v8, fg_v8_l, r_v8))

        if v7_item and v7_item["seg_l"] is not None:
            ln_v7_seg.set_data(v7_item["seg_l"][:, 0], v7_item["seg_l"][:, 1])
            ln_v7_seg.set_color("#f59e0b" if v7_item["status"] == PLAYGROUND_STATUS_MEASURED else "#fbbf24")
            ln_v7_seg.set_linestyle("-" if v7_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
            sc_v7_holders.set_offsets(v7_item["holders_l"][:, :2] if len(v7_item["holders_l"]) else np.empty((0, 2)))
        else:
            ln_v7_seg.set_data([], [])
            sc_v7_holders.set_offsets(np.empty((0, 2)))

        v7_st = r_v7["status"] if r_v7 else None
        v7_pol = _policy_cn(r_v7.get("window_policy_reason") if r_v7 else None)
        v7_warn = "  [!] 失锁" if v7_st == PLAYGROUND_STATUS_LOST else ""
        v7_sp = r_v7.get("span_m") if r_v7 else None
        txt_v7_pill.set_text(
            f"v7 状态: {_status_cn(v7_st)}{v7_warn} · 策略: {v7_pol}\n"
            f"斜距: {f'{v7_r:.1f} m' if v7_r is not None else '—'} · 跨度: {f'{v7_sp:.2f} m' if v7_sp is not None else '—'}"
        )
        txt_v7_pill.get_bbox_patch().set_edgecolor("#ef4444" if v7_st == PLAYGROUND_STATUS_LOST else "#f59e0b")

        if v8_item and v8_item["seg_l"] is not None:
            ln_v8_seg.set_data(v8_item["seg_l"][:, 0], v8_item["seg_l"][:, 1])
            ln_v8_seg.set_color("#22d3ee" if v8_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_v8_seg.set_linestyle("-" if v8_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_v8_seg.set_data([], [])
        if v8_item and v8_item["raw_seg_l"] is not None and r_v8 and r_v8.get("length_constrained"):
            ln_v8_raw.set_data(v8_item["raw_seg_l"][:, 0], v8_item["raw_seg_l"][:, 1])
        else:
            ln_v8_raw.set_data([], [])
        if v8_item and v8_item["fc_l"] is not None and v8_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_v8_fc.set_data(v8_item["fc_l"][:, 0], v8_item["fc_l"][:, 1])
        else:
            ln_v8_fc.set_data([], [])
        sc_v8_holders.set_offsets(v8_item["holders_l"][:, :2] if (v8_item and len(v8_item["holders_l"])) else np.empty((0, 2)))

        v8_st = r_v8["status"] if r_v8 else None
        v8_pol = _policy_cn(r_v8.get("window_policy_reason") if r_v8 else None)
        v8_sp = r_v8.get("span_m") if r_v8 else None
        v8_dmode = f" · {r_v8.get('deskew_mode')}" if (r_v8 and r_v8.get("deskew_applied")) else ""
        txt_v8_pill.set_text(
            f"v8 状态: {_status_cn(v8_st)} · 策略: {v8_pol}{v8_dmode}\n"
            f"斜距: {f'{v8_r:.1f} m' if v8_r is not None else '—'} · 跨度: {f'{v8_sp:.2f} m' if v8_sp is not None else '—'}"
        )
        txt_v8_pill.get_bbox_patch().set_edgecolor("#22d3ee" if v8_st == PLAYGROUND_STATUS_MEASURED else "#facc15")

        # Bottom-Left timeline updates
        def _pts_up_to(xs, ys):
            pts = [(x, y) for x, y in zip(xs, ys) if x <= fi]
            return np.asarray(pts) if pts else np.empty((0, 2))

        sc_rng_v7_m.set_offsets(_pts_up_to(m7f, m7r))
        sc_rng_v7_l.set_offsets(_pts_up_to(l7f, [lost_y_v7] * len(l7f)))
        sc_rng_v8_m.set_offsets(_pts_up_to(m8f, m8r))
        sc_rng_v8_p.set_offsets(_pts_up_to(p8f, p8r))
        sc_rng_v8_l.set_offsets(_pts_up_to(l8f, [lost_y_v8] * len(l8f)))
        vl_rng.set_xdata([fi, fi])

        # Bottom-Right timeline updates
        kw7 = [x for x in w7f if x <= fi]
        ln_w7.set_data(kw7, w7v[: len(kw7)])
        kw8 = [x for x in w8f if x <= fi]
        ln_w8.set_data(kw8, w8v[: len(kw8)])
        if ln_carve is not None:
            kc8 = [x for x in c8f if x <= fi]
            ln_carve.set_data(kc8, c8v[: len(kc8)])
        vl_aux.set_xdata([fi, fi])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[{scenario}] Encoding {len(frame_indices)} + {hold_end_frames} frames -> {out_mp4.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    t_render = time.perf_counter()
    for i, fi in enumerate(frame_indices):
        _update_artists(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if preview_frame is not None and preview_png is not None and fi == preview_frame:
            preview_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_png, dpi=dpi, facecolor=fig.get_facecolor())
        if (i + 1) % 120 == 0 or (i + 1) == len(frame_indices):
            el = time.perf_counter() - t_render
            print(f"      [{scenario}] {i + 1}/{len(frame_indices)} frames ({el:.1f}s, {(i+1)/max(el,1e-6):.1f} fps)", flush=True)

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

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    gif_mb = None
    if out_gif is not None:
        print(f"[{scenario}] Generating compact GIF -> {out_gif.name}...", flush=True)
        gif_mb = _encode_gif_from_mp4(ffmpeg, out_mp4, out_gif, width=960, fps=5)

    elapsed = time.perf_counter() - t_total
    print(f"[{scenario}] Done in {elapsed:.1f}s | MP4={mp4_mb:.2f} MB" + (f" | GIF={gif_mb:.2f} MB" if gif_mb is not None else ""), flush=True)
    return {
        "scenario": scenario,
        "out_mp4": str(out_mp4),
        "mp4_mb": round(mp4_mb, 2),
        "out_gif": str(out_gif) if out_gif else None,
        "gif_mb": round(gif_mb, 2) if gif_mb is not None else None,
        "frames": len(frame_indices) + hold_end_frames,
        "duration_s": round((len(frame_indices) + hold_end_frames) / fps, 1),
        "v7": st7,
        "v8": st8,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render v7 vs v8 1125 tracking animations (MP4 + GIF)")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "radar_capture_data/1125")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261127-modeb-far-v8/figures")
    ap.add_argument("--scenarios", nargs="+", choices=("s2_cleanbg", "s3_modeb"), default=["s2_cleanbg", "s3_modeb"])
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    sdirs = sorted(p for p in args.data_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())[:3]
    dec_by_name = {sd.name: decode_full(sd / "raw/lidar.pcap")[1] for sd in sdirs}
    clean_bg = build_cross_session_static_bg(dec_by_name)

    results = []
    if "s2_cleanbg" in args.scenarios:
        results.append(
            render_v7_vs_v8_demo(
                scenario="s2_cleanbg",
                frames=dec_by_name[sdirs[1].name],
                bg_frames=clean_bg,
                context_bg_frames=clean_bg,
                out_mp4=args.output_dir / "1125_s2_receding_v7_vs_v8_demo.mp4",
                out_gif=args.output_dir / "1125_s2_receding_v7_vs_v8_demo.gif",
                preview_frame=240 if args.preview_dir else None,
                preview_png=(args.preview_dir / "preview_s2_f240.png") if args.preview_dir else None,
            )
        )
    if "s3_modeb" in args.scenarios:
        results.append(
            render_v7_vs_v8_demo(
                scenario="s3_modeb",
                frames=dec_by_name[sdirs[2].name],
                bg_frames=None,
                context_bg_frames=clean_bg,
                out_mp4=args.output_dir / "1125_s3_modeb_v7_vs_v8_demo.mp4",
                out_gif=args.output_dir / "1125_s3_modeb_v7_vs_v8_demo.gif",
                preview_frame=445 if args.preview_dir else None,
                preview_png=(args.preview_dir / "preview_s3_f445.png") if args.preview_dir else None,
            )
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
