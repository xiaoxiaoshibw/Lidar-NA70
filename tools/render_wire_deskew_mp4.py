"""Render a side-by-side 1.0x real-time HD MP4 showcasing Causal Point-Level Velocity De-skewing.

Reads decoded NA70 PCAP frames via `web/backend/decoder.py` (the sole classic decoder)
and pre-verified causal tracker outputs from `Plan/evidence/thin-wire/<evidence-dir>/`
so every displayed status, RMS, v_perp, and segment matches `REPORT.md` verbatim.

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
        "NO_TARGET": "无目标",
    }.get(str(status), str(status or "—"))


def _status_color(status: str | None) -> str:
    return {
        PLAYGROUND_STATUS_MEASURED: "#22d3ee",
        PLAYGROUND_STATUS_PREDICTED: "#facc15",
        PLAYGROUND_STATUS_LOST: "#f87171",
    }.get(str(status), "#94a3b8")


def _extract_segment(row: dict | None) -> tuple[np.ndarray | None, str]:
    if not row:
        return None, "NONE"
    st = row.get("status")
    if st == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
        return np.asarray(row["measured_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_MEASURED
    if st == PLAYGROUND_STATUS_PREDICTED and row.get("predicted_segment_m"):
        return np.asarray(row["predicted_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_PREDICTED
    return None, str(st or "NONE")


def render_s9_mp4(
    *,
    sessions_dir: Path,
    evidence_dir: Path,
    out_mp4: Path,
    fps: int = 10,
    start_frame: int = 20,
    end_frame: int | None = None,
    hold_end_frames: int = 25,
    ffmpeg_bin: str | None = None,
) -> dict:
    t_total = time.perf_counter()
    _setup_style()

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg executable not found in PATH")

    session_dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
    s1_pcap = session_dirs[0] / "raw/lidar.pcap"
    s9_pcap = session_dirs[8] / "raw/lidar.pcap"

    cfg = load_playground_wire_config()
    print(f"[1/4] Decoding S1 background (300 frames) from {s1_pcap.parent.parent.name}...")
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

    # Subsample static playground context in leveled XY for BEV reference
    bg_ctx_raw = np.vstack(bg_frames[10:25])
    bg_ctx_l = gm.level_points(bg_ctx_raw)
    ctx_mask = (
        (bg_ctx_l[:, 0] >= 20.0) & (bg_ctx_l[:, 0] <= 88.0)
        & (bg_ctx_l[:, 1] >= -30.0) & (bg_ctx_l[:, 1] <= 5.0)
        & (bg_ctx_l[:, 2] >= -3.5) & (bg_ctx_l[:, 2] <= 6.0)
    )
    bg_ctx_xy = bg_ctx_l[ctx_mask][::14, :2]

    print(f"[2/4] Decoding S9 PCAP & extracting per-frame foreground from {s9_pcap.parent.parent.name}...")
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
    print(f"      Decoded {len(s9_indices)} S9 frames; rendering {len(render_frames)} live + {hold_end_frames} hold frames @ {fps} fps.")

    # Load verified official tracks (verbatim from 20261124-velocity-deskew-v1)
    rows_deskew = _load_session_rows(evidence_dir, "mode_a_dynamic", 9)
    rows_base_dyn = _load_session_rows(evidence_dir, "mode_a_nodeskew_dynamic", 9)
    rows_base_f10 = _load_session_rows(evidence_dir, "mode_a_f10", 9)

    # Pre-level track geometries
    def _prelevel(rows: list[dict]) -> dict[int, dict]:
        out: dict[int, dict] = {}
        for r in rows:
            fi = int(r["frame"])
            seg, st = _extract_segment(r)
            seg_l = gm.level_points(seg) if seg is not None else None
            fc = np.asarray(r["forecast_endpoints_m"], dtype=np.float64) if r.get("forecast_endpoints_m") else None
            fc_l = gm.level_points(fc) if fc is not None else None
            ctr = np.asarray(r["center_m"], dtype=np.float64) if r.get("center_m") is not None else None
            ctr_l = gm.level_points(ctr[None, :])[0] if ctr is not None else None
            holders = []
            for h in (r.get("holder_candidates") or []):
                hc = h.get("center_m") if isinstance(h, dict) else None
                if hc is not None:
                    holders.append(np.asarray(hc, dtype=np.float64))
            holders_l = gm.level_points(np.asarray(holders, dtype=np.float64)) if holders else np.empty((0, 3))
            out[fi] = {
                "row": r,
                "status": st,
                "seg_l": seg_l,
                "fc_l": fc_l,
                "ctr_l": ctr_l,
                "holders_l": holders_l,
            }
        return out

    deskew_map = _prelevel(rows_deskew)
    base_dyn_map = _prelevel(rows_base_dyn)
    base_f10_map = _prelevel(rows_base_f10)

    # Precompute timeline arrays for bottom charts
    deskew_meas_f = [int(r["frame"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_MEASURED]
    deskew_meas_rng = [float(r["center_range_m"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_MEASURED]
    deskew_pred_f = [int(r["frame"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    deskew_pred_rng = [float(r["center_range_m"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    deskew_lost_f = [int(r["frame"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_LOST]

    base_meas_f = [int(r["frame"]) for r in rows_base_dyn if r["status"] == PLAYGROUND_STATUS_MEASURED]
    base_meas_rng = [float(r["center_range_m"]) for r in rows_base_dyn if r["status"] == PLAYGROUND_STATUS_MEASURED]
    base_lost_f = [int(r["frame"]) for r in rows_base_dyn if r["status"] == PLAYGROUND_STATUS_LOST]

    deskew_rms_f = [int(r["frame"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    deskew_rms_v = [float(r["rms_orthogonal_m"]) for r in rows_deskew if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]

    f10_rms_f = [int(r["frame"]) for r in rows_base_f10 if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    f10_rms_v = [float(r["rms_orthogonal_m"]) for r in rows_base_f10 if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]

    vperp_f = [int(r["frame"]) for r in rows_deskew if r.get("deskew_speed_perp_mps") is not None]
    vperp_v = [float(r["deskew_speed_perp_mps"]) for r in rows_deskew if r.get("deskew_speed_perp_mps") is not None]
    deskew_active_f = [int(r["frame"]) for r in rows_deskew if r.get("deskew_applied")]

    # Build figure (exact 1600 x 900)
    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[1.52, 0.92],
        width_ratios=[1.30, 1.0, 1.0],
        left=0.048, right=0.935, top=0.858, bottom=0.068,
        wspace=0.19, hspace=0.30,
    )

    ax_bev = fig.add_subplot(gs[0, 0])
    ax_raw = fig.add_subplot(gs[0, 1])
    ax_dsk = fig.add_subplot(gs[0, 2])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.19)
    ax_rng = fig.add_subplot(gs_bot[0, 0])
    ax_rms = fig.add_subplot(gs_bot[0, 1])
    ax_vel = ax_rms.twinx()

    # Header artists
    fig.text(
        0.048, 0.968,
        "NA70 无先验操场细线追踪 · 因果点级速度去畸变动态对比（Session 9 持绳跑动 80 → 30 m）",
        fontsize=14.5, fontweight="bold", color="#f8fafc", va="top",
    )
    txt_clock = fig.text(
        0.955, 0.966, "", fontsize=10.5, color="#cbd5e1", ha="right", va="top",
    )
    fig.text(
        0.048, 0.932,
        "严格纯因果（仅用上一更新垂直法向速度 v⊥ 平移历史点） · 同源 PCAP 解码 · 状态声明：REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        fontsize=9.2, color="#94a3b8", va="top",
    )

    # --- Panel 1: Global BEV ---
    ax_bev.set_title("全局俯视 BEV（地面配平 X-Y）：基线关 vs 去畸变开", fontsize=11.0, fontweight="bold", pad=8)
    ax_bev.set_xlim(24.0, 84.0)
    ax_bev.set_ylim(-27.5, 2.5)
    ax_bev.set_xlabel("前向距离 X (m)", fontsize=9.5)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=9.5)
    ax_bev.grid(True, alpha=0.55)
    ax_bev.scatter(bg_ctx_xy[:, 0], bg_ctx_xy[:, 1], s=1.4, c="#334155", alpha=0.38, linewidths=0, zorder=1)

    sc_bev_fg = ax_bev.scatter([], [], s=4.5, c="#7dd3fc", alpha=0.45, linewidths=0, zorder=2)
    ln_bev_trail_dsk, = ax_bev.plot([], [], color="#0891b2", lw=1.4, alpha=0.65, zorder=3)
    sc_bev_trail_base = ax_bev.scatter([], [], s=9, c="#f59e0b", alpha=0.45, linewidths=0, zorder=3)
    ln_bev_base, = ax_bev.plot([], [], color="#f59e0b", lw=2.3, ls="--", zorder=5, label="基线关 (5/8f)")
    ln_bev_dsk, = ax_bev.plot([], [], color="#22d3ee", lw=3.0, ls="-", zorder=6, label="去畸变开 (5/8/10f)")
    ln_bev_fc, = ax_bev.plot([], [], color="#4ade80", lw=1.7, ls="--", zorder=6, label="0.5 s 因果预测")
    sc_bev_holders = ax_bev.scatter([], [], s=42, facecolors="none", edgecolors="#fb923c", lw=1.8, zorder=7, label="剥离持线人")
    zoom_rect = patches.Rectangle((0, 0), 12.0, 12.0, lw=1.2, ls="--", ec="#e2e8f0", fc="none", alpha=0.75, zorder=4)
    ax_bev.add_patch(zoom_rect)
    ax_bev.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    txt_bev_stats = ax_bev.text(
        0.02, 0.97, "", transform=ax_bev.transAxes, va="top", ha="left", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
        zorder=9,
    )
    txt_bev_lost_alert = ax_bev.text(
        0.98, 0.97, "", transform=ax_bev.transAxes, va="top", ha="right", fontsize=8.8, fontweight="bold",
        color="#fecaca",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#7f1d1d", edgecolor="#ef4444", alpha=0.92),
        zorder=10, visible=False,
    )

    # --- Panel 2: Local Raw 10f Smear ---
    ax_raw.set_title("局部放大 — 去畸变前（原始 10 帧滑窗拖影）", fontsize=11.0, fontweight="bold", pad=8)
    ax_raw.set_xlabel("X (m)", fontsize=9.5)
    ax_raw.set_ylabel("Y (m)", fontsize=9.5)
    ax_raw.set_aspect("equal", adjustable="box")
    ax_raw.grid(True, alpha=0.55)
    sc_raw_pts = ax_raw.scatter([], [], s=18, c=[], cmap="coolwarm", vmin=0.0, vmax=0.9, alpha=0.9, linewidths=0, zorder=3)
    ln_raw_f10, = ax_raw.plot([], [], color="#f59e0b", lw=2.3, ls="-", zorder=5, label="未去畸变 10f 拟合 (滞后)")
    ln_raw_ref, = ax_raw.plot([], [], color="#22d3ee", lw=1.5, ls=":", alpha=0.85, zorder=4, label="t_latest 去畸变参考线")
    ax_raw.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_raw_pill = ax_raw.text(
        0.02, 0.03, "", transform=ax_raw.transAxes, va="bottom", ha="left", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.92),
        zorder=9,
    )

    # --- Panel 3: Local After Causal Velocity Deskew ---
    ax_dsk.set_title("局部放大 — 因果速度去畸变后（对齐至 t_latest）", fontsize=11.0, fontweight="bold", pad=8)
    ax_dsk.set_xlabel("X (m)", fontsize=9.5)
    ax_dsk.set_ylabel("Y (m)", fontsize=9.5)
    ax_dsk.set_aspect("equal", adjustable="box")
    ax_dsk.grid(True, alpha=0.55)
    sc_dsk_pts = ax_dsk.scatter([], [], s=18, c=[], cmap="coolwarm", vmin=0.0, vmax=0.9, alpha=0.9, linewidths=0, zorder=3)
    ln_dsk_seg, = ax_dsk.plot([], [], color="#22d3ee", lw=2.8, ls="-", zorder=6, label="去畸变线身 @ t_latest")
    ln_dsk_fc, = ax_dsk.plot([], [], color="#4ade80", lw=1.9, ls="--", zorder=5, label="0.5 s 因果预测")
    sc_dsk_holders = ax_dsk.scatter([], [], s=65, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=7, label="持线人候选")
    ax_dsk.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_dsk_pill = ax_dsk.text(
        0.02, 0.03, "", transform=ax_dsk.transAxes, va="bottom", ha="left", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.92),
        zorder=9,
    )

    # Colorbar for frame age dt
    cax = fig.add_axes([0.945, 0.430, 0.011, 0.425])
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=0.0, vmax=0.9))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("帧龄 Δt = t_latest - t_frame (s)", fontsize=8.8, color="#cbd5e1")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=8)

    # --- Panel 4: Bottom-Left Range & Continuity Timeline ---
    ax_rng.set_title("全程中心距轨迹与连续性对比（0 → 462 帧）", fontsize=10.5, fontweight="bold", pad=6)
    ax_rng.set_xlim(0, 468)
    ax_rng.set_ylim(23.5, 85.0)
    ax_rng.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.2)
    ax_rng.set_ylabel("中心距 (m)", fontsize=9.2)
    ax_rng.grid(True, alpha=0.55)
    # Ghost background trajectories
    ax_rng.plot(deskew_meas_f, deskew_meas_rng, color="#0e7490", lw=1.0, alpha=0.22)
    ax_rng.scatter(base_meas_f, base_meas_rng, s=8, c="#b45309", alpha=0.18, linewidths=0)
    # Progressive artists
    ln_rng_dsk, = ax_rng.plot([], [], color="#22d3ee", lw=2.0, zorder=5, label="去畸变开 实测 (M=76, L=4)")
    sc_rng_dsk_m = ax_rng.scatter([], [], s=16, c="#22d3ee", zorder=6)
    sc_rng_dsk_p = ax_rng.scatter([], [], s=18, c="#facc15", marker="^", zorder=6, label="去畸变开 外推 (P=7)")
    sc_rng_dsk_l = ax_rng.scatter([], [], s=34, c="#fb7185", marker="x", lw=1.8, zorder=7, label="去畸变开 失锁 (L=4)")
    sc_rng_base_m = ax_rng.scatter([], [], s=16, c="#f59e0b", alpha=0.85, zorder=4, label="基线关 实测 (M=40, L=15)")
    sc_rng_base_l = ax_rng.scatter([], [], s=42, c="#ef4444", marker="x", lw=2.0, zorder=7, label="基线关 失锁区间 (底栏)")
    ax_rng.axhline(27.5, color="#334155", lw=0.7, ls=":")
    ax_rng.text(6, 30.8, "去畸变开 LOST", fontsize=7.3, color="#fb7185", alpha=0.9)
    ax_rng.text(6, 24.4, "基线关 LOST", fontsize=7.3, color="#f87171", alpha=0.9)
    vl_rng = ax_rng.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    ax_rng.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    # --- Panel 5: Bottom-Right Orthogonal RMS & Perpendicular Speed v_perp ---
    ax_rms.set_title("线身正交 RMS 收窄与因果法向速度 v⊥", fontsize=10.5, fontweight="bold", pad=6)
    ax_rms.set_xlim(0, 468)
    ax_rms.set_ylim(0.0, 0.30)
    ax_rms.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.2)
    ax_rms.set_ylabel("正交 RMS (m)", fontsize=9.2, color="#38bdf8")
    ax_rms.grid(True, alpha=0.55)
    ax_vel.set_ylim(0.0, 2.45)
    ax_vel.set_ylabel("法向速度 v⊥ (m/s)", fontsize=9.2, color="#4ade80")
    ax_vel.tick_params(axis="y", colors="#86efac")
    ax_vel.spines["right"].set_color("#22c55e")
    ax_vel.spines["top"].set_visible(False)

    # Shade deskew active intervals lightly
    for af in deskew_active_f:
        ax_rms.axvspan(af - 2.5, af + 2.5, color="#06b6d4", alpha=0.08, lw=0)
    ax_vel.axhline(cfg.deskew.min_speed_mps, color="#22c55e", lw=1.0, ls=":", alpha=0.6)
    ax_vel.text(6, cfg.deskew.min_speed_mps + 0.05, f"激活门限 {cfg.deskew.min_speed_mps:.2f} m/s", fontsize=7.5, color="#86efac")

    ln_rms_f10, = ax_rms.plot([], [], color="#f59e0b", lw=1.6, ls="--", alpha=0.9, label="未去畸变 10f RMS (中位 0.137 m)")
    ln_rms_dsk, = ax_rms.plot([], [], color="#22d3ee", lw=2.1, ls="-", label="去畸变开 RMS (中位 0.093 m)")
    ln_vel_perp, = ax_vel.plot([], [], color="#4ade80", lw=1.6, alpha=0.9, label="因果法向速度 v⊥ (m/s)")
    vl_rms = ax_rms.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)

    lines_comb = [ln_rms_f10, ln_rms_dsk, ln_vel_perp]
    ax_rms.legend(
        lines_comb, [l.get_label() for l in lines_comb],
        loc="upper left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155",
    )

    # End summary card (hidden until end hold)
    txt_summary = fig.text(
        0.225, 0.52,
        (
            "Session 9 持绳跑动（80 → 30 m）量化对比总结  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]\n"
            "─────────────────────────────────────────────────────────────\n"
            "  • 直接实测次数 (MEASURED)  :  基线 5/8f 40/93     →  因果去畸变 76/93   (+90%)\n"
            "  • 失锁次数 (LOST)          :  基线 5/8f 15 次     →  因果去畸变  4 次   (-73%)\n"
            "  • 线身正交 RMS 中位        :  10f 未去畸变 0.137 m →  因果去畸变 0.093 m (-32%)\n"
            "  • 0.5 s 因果预测法向误差   :  5f 0.212 m / 10f 0.349 m →  去畸变 0.122 m (中位 0.080 m)\n"
            "  • 安全底线零回退           :  S1 无绳留出 0/60 误锁 · S2–S8 静止段 0 次误触发去畸变"
        ),
        ha="left", va="center", fontsize=11.3, fontweight="bold", color="#f8fafc",
        linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.85", facecolor="#0f172a", edgecolor="#22d3ee", lw=2.2, alpha=0.95),
        visible=False, zorder=20,
    )

    # Start ffmpeg encoder process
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
    print(f"[3/4] Rendering & encoding MP4 via ffmpeg -> {out_mp4} ...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    # Causal camera viewport center (smooth EMA of valid target center)
    cam_xy = np.array([72.0, -19.0], dtype=np.float64)
    cam_init = False
    half_zoom = 6.2

    def _update_artists(fi: int) -> None:
        nonlocal cam_xy, cam_init
        ts_now = s9_times[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0_s9:5.1f} s  (1.0x 实时 {fps} Hz)")

        r_dsk_row = _latest_row_at_or_before(rows_deskew, fi)
        r_base_row = _latest_row_at_or_before(rows_base_dyn, fi)
        r_f10_row = _latest_row_at_or_before(rows_base_f10, fi)

        dsk_item = deskew_map.get(int(r_dsk_row["frame"])) if r_dsk_row else None
        base_item = base_dyn_map.get(int(r_base_row["frame"])) if r_base_row else None
        f10_item = base_f10_map.get(int(r_f10_row["frame"])) if r_f10_row else None

        # Causal running counts up to frame fi
        dsk_m_cnt = sum(1 for r in rows_deskew if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED)
        dsk_p_cnt = sum(1 for r in rows_deskew if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_PREDICTED)
        dsk_l_cnt = sum(1 for r in rows_deskew if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_LOST)
        base_m_cnt = sum(1 for r in rows_base_dyn if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED)
        base_p_cnt = sum(1 for r in rows_base_dyn if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_PREDICTED)
        base_l_cnt = sum(1 for r in rows_base_dyn if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_LOST)

        # Update causal camera center smoothly
        target_ctr = None
        if dsk_item and dsk_item["ctr_l"] is not None:
            target_ctr = dsk_item["ctr_l"][:2].copy()
            # Gently advance viewport with causal velocity between 5f updates
            if r_dsk_row and r_dsk_row.get("velocity_mps") is not None:
                dt_since = max(0.0, min(0.55, ts_now - float(r_dsk_row["time_s"])))
                vel_sensor = np.asarray(r_dsk_row["velocity_mps"], dtype=np.float64)
                c_raw = np.asarray(r_dsk_row["center_m"], dtype=np.float64)
                c_adv = gm.level_points((c_raw + vel_sensor * dt_since)[None, :])[0][:2]
                target_ctr = c_adv
        elif f10_item and f10_item["ctr_l"] is not None:
            target_ctr = f10_item["ctr_l"][:2].copy()
        elif base_item and base_item["ctr_l"] is not None:
            target_ctr = base_item["ctr_l"][:2].copy()

        if target_ctr is not None:
            if not cam_init:
                cam_xy = target_ctr
                cam_init = True
            else:
                cam_xy = 0.72 * cam_xy + 0.28 * target_ctr

        # Rolling 5f foreground for global BEV
        bev_slices = [s9_fg[k][2] for k in range(max(0, fi - 4), fi + 1) if k in s9_fg and len(s9_fg[k][2])]
        if bev_slices:
            bev_pts = np.vstack(bev_slices)
            sc_bev_fg.set_offsets(bev_pts[:, :2])
        else:
            sc_bev_fg.set_offsets(np.empty((0, 2)))

        # Trails on BEV
        dsk_trail = [deskew_map[int(r["frame"])]["ctr_l"][:2] for r in rows_deskew if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and deskew_map[int(r["frame"])]["ctr_l"] is not None]
        if dsk_trail:
            arr = np.asarray(dsk_trail)
            ln_bev_trail_dsk.set_data(arr[:, 0], arr[:, 1])
        else:
            ln_bev_trail_dsk.set_data([], [])

        base_trail = [base_dyn_map[int(r["frame"])]["ctr_l"][:2] for r in rows_base_dyn if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and base_dyn_map[int(r["frame"])]["ctr_l"] is not None]
        sc_bev_trail_base.set_offsets(np.asarray(base_trail) if base_trail else np.empty((0, 2)))

        # Current segments on BEV
        if base_item and base_item["seg_l"] is not None:
            ln_bev_base.set_data(base_item["seg_l"][:, 0], base_item["seg_l"][:, 1])
            ln_bev_base.set_linestyle("--" if base_item["status"] == PLAYGROUND_STATUS_MEASURED else ":")
            ln_bev_base.set_alpha(0.95 if base_item["status"] == PLAYGROUND_STATUS_MEASURED else 0.55)
        else:
            ln_bev_base.set_data([], [])

        if dsk_item and dsk_item["seg_l"] is not None:
            ln_bev_dsk.set_data(dsk_item["seg_l"][:, 0], dsk_item["seg_l"][:, 1])
            ln_bev_dsk.set_color("#22d3ee" if dsk_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_bev_dsk.set_linestyle("-" if dsk_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_bev_dsk.set_data([], [])

        if dsk_item and dsk_item["fc_l"] is not None and dsk_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_bev_fc.set_data(dsk_item["fc_l"][:, 0], dsk_item["fc_l"][:, 1])
        else:
            ln_bev_fc.set_data([], [])

        if dsk_item and len(dsk_item["holders_l"]):
            sc_bev_holders.set_offsets(dsk_item["holders_l"][:, :2])
        else:
            sc_bev_holders.set_offsets(np.empty((0, 2)))

        zoom_rect.set_xy((cam_xy[0] - half_zoom, cam_xy[1] - half_zoom))
        zoom_rect.set_width(2.0 * half_zoom)
        zoom_rect.set_height(2.0 * half_zoom)

        dsk_st_str = _status_cn(r_dsk_row["status"] if r_dsk_row else None)
        base_st_str = _status_cn(r_base_row["status"] if r_base_row else None)
        txt_bev_stats.set_text(
            f"去畸变开 (5/8/10f): M={dsk_m_cnt:2d}  P={dsk_p_cnt:2d}  L={dsk_l_cnt:2d}  [{dsk_st_str}]\n"
            f"基线关   (5/8f)  : M={base_m_cnt:2d}  P={base_p_cnt:2d}  L={base_l_cnt:2d}  [{base_st_str}]"
        )
        if r_base_row and r_base_row["status"] == PLAYGROUND_STATUS_LOST and r_dsk_row and r_dsk_row["status"] == PLAYGROUND_STATUS_MEASURED:
            txt_bev_lost_alert.set_text("▲ 基线(关) 失锁 LOST\n去畸变(开) 持续锁定")
            txt_bev_lost_alert.set_visible(True)
        else:
            txt_bev_lost_alert.set_visible(False)

        # --- Local Zoom Panels (Exact 10-frame raw vs causal deskewed) ---
        ax_raw.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_raw.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)
        ax_dsk.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_dsk.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)

        win_raw_n = 10
        raw_slices = [(k, s9_fg[k][0], s9_fg[k][1]) for k in range(max(0, fi - win_raw_n + 1), fi + 1) if k in s9_fg and len(s9_fg[k][1])]
        if raw_slices:
            slice_dts, _, _ = compute_safe_frame_dts(
                [s[0] for s in raw_slices],
                [s[1] for s in raw_slices],
                nominal_fps=cfg.window.nominal_fps,
                max_window_span_s=cfg.deskew.max_window_span_s,
                dt_mismatch_tol_factor=cfg.deskew.dt_mismatch_tol_factor,
            )
            raw_xyz = np.vstack([s[2] for s in raw_slices])
            pt_dts = np.concatenate([np.full(len(s[2]), float(dv), dtype=np.float64) for s, dv in zip(raw_slices, slice_dts.tolist())])
            raw_l = gm.level_points(raw_xyz)
            in_box = (
                (raw_l[:, 0] >= cam_xy[0] - half_zoom - 1.5) & (raw_l[:, 0] <= cam_xy[0] + half_zoom + 1.5)
                & (raw_l[:, 1] >= cam_xy[1] - half_zoom - 1.5) & (raw_l[:, 1] <= cam_xy[1] + half_zoom + 1.5)
            )
            sc_raw_pts.set_offsets(raw_l[in_box, :2] if np.any(in_box) else np.empty((0, 2)))
            sc_raw_pts.set_array(pt_dts[in_box] if np.any(in_box) else np.empty((0,)))

            # Strictly causal deskew on Panel 3 using velocity from r_dsk_row (frame <= fi)
            dsk_active = bool(r_dsk_row and r_dsk_row.get("deskew_applied") and r_dsk_row.get("deskew_velocity_mps"))
            dsk_win_n = int(r_dsk_row.get("window_frames_actual") or 5) if r_dsk_row else 5
            if dsk_active:
                vel = np.asarray(r_dsk_row["deskew_velocity_mps"], dtype=np.float64)
                sh_xyz = deskew_window_points(raw_xyz, pt_dts, vel)
                sh_l = gm.level_points(sh_xyz)
                sh_dts = pt_dts
            else:
                # Show the actual window used by the tracker unshifted
                dsk_slices = [(k, s9_fg[k][0], s9_fg[k][1]) for k in range(max(0, fi - dsk_win_n + 1), fi + 1) if k in s9_fg and len(s9_fg[k][1])]
                if dsk_slices:
                    d_dts, _, _ = compute_safe_frame_dts(
                        [s[0] for s in dsk_slices],
                        [s[1] for s in dsk_slices],
                        nominal_fps=cfg.window.nominal_fps,
                        max_window_span_s=cfg.deskew.max_window_span_s,
                        dt_mismatch_tol_factor=cfg.deskew.dt_mismatch_tol_factor,
                    )
                    sh_xyz = np.vstack([s[2] for s in dsk_slices])
                    sh_l = gm.level_points(sh_xyz)
                    sh_dts = np.concatenate([np.full(len(s[2]), float(dv), dtype=np.float64) for s, dv in zip(dsk_slices, d_dts.tolist())])
                else:
                    sh_l = np.empty((0, 3))
                    sh_dts = np.empty((0,))

            if len(sh_l):
                in_box_s = (
                    (sh_l[:, 0] >= cam_xy[0] - half_zoom - 1.5) & (sh_l[:, 0] <= cam_xy[0] + half_zoom + 1.5)
                    & (sh_l[:, 1] >= cam_xy[1] - half_zoom - 1.5) & (sh_l[:, 1] <= cam_xy[1] + half_zoom + 1.5)
                )
                sc_dsk_pts.set_offsets(sh_l[in_box_s, :2] if np.any(in_box_s) else np.empty((0, 2)))
                sc_dsk_pts.set_array(sh_dts[in_box_s] if np.any(in_box_s) else np.empty((0,)))
            else:
                sc_dsk_pts.set_offsets(np.empty((0, 2)))
                sc_dsk_pts.set_array(np.empty((0,)))
        else:
            sc_raw_pts.set_offsets(np.empty((0, 2)))
            sc_raw_pts.set_array(np.empty((0,)))
            sc_dsk_pts.set_offsets(np.empty((0, 2)))
            sc_dsk_pts.set_array(np.empty((0,)))

        # Lines on Panel 2
        if f10_item and f10_item["seg_l"] is not None:
            ln_raw_f10.set_data(f10_item["seg_l"][:, 0], f10_item["seg_l"][:, 1])
            ln_raw_f10.set_alpha(0.95 if f10_item["status"] == PLAYGROUND_STATUS_MEASURED else 0.45)
        else:
            ln_raw_f10.set_data([], [])

        if dsk_item and dsk_item["seg_l"] is not None and dsk_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_raw_ref.set_data(dsk_item["seg_l"][:, 0], dsk_item["seg_l"][:, 1])
        else:
            ln_raw_ref.set_data([], [])

        cmp_info = (r_dsk_row.get("deskew_rms_raw_vs_shifted") or {}) if r_dsk_row else {}
        raw_rms_val = cmp_info.get("raw_rms_m")
        if raw_rms_val is None and r_f10_row and r_f10_row.get("rms_orthogonal_m") is not None:
            raw_rms_val = r_f10_row["rms_orthogonal_m"]
        raw_rms_s = f"{float(raw_rms_val):.3f} m" if raw_rms_val is not None else "—"
        txt_raw_pill.set_text(f"原始 10 帧窗 · Raw RMS: {raw_rms_s}（运动拖影 + 半窗滞后）")

        # Lines on Panel 3
        if dsk_item and dsk_item["seg_l"] is not None:
            ln_dsk_seg.set_data(dsk_item["seg_l"][:, 0], dsk_item["seg_l"][:, 1])
            ln_dsk_seg.set_color("#22d3ee" if dsk_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_dsk_seg.set_linestyle("-" if dsk_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_dsk_seg.set_data([], [])

        if dsk_item and dsk_item["fc_l"] is not None and dsk_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_dsk_fc.set_data(dsk_item["fc_l"][:, 0], dsk_item["fc_l"][:, 1])
        else:
            ln_dsk_fc.set_data([], [])

        if dsk_item and len(dsk_item["holders_l"]):
            sc_dsk_holders.set_offsets(dsk_item["holders_l"][:, :2])
        else:
            sc_dsk_holders.set_offsets(np.empty((0, 2)))

        # Panel 3 pill
        if r_dsk_row and r_dsk_row.get("deskew_applied"):
            vp = float(r_dsk_row.get("deskew_speed_perp_mps") or 0.0)
            sh_rms = r_dsk_row.get("rms_orthogonal_m")
            sh_rms_s = f"{float(sh_rms):.3f} m" if sh_rms is not None else "—"
            wn = int(r_dsk_row.get("deskew_window_frames") or 10)
            txt_dsk_pill.set_text(f"去畸变已激活 ({wn}f) · v⊥ = {vp:.2f} m/s · RMS = {sh_rms_s}")
            txt_dsk_pill.get_bbox_patch().set_edgecolor("#22d3ee")
            txt_dsk_pill.set_color("#e0f2fe")
        elif r_dsk_row:
            st_now = r_dsk_row["status"]
            fb = r_dsk_row.get("deskew_fallback_reason") or "—"
            vp_v = r_dsk_row.get("deskew_speed_perp_mps")
            vp_s = f"v⊥={float(vp_v):.2f} m/s · " if vp_v is not None else ""
            if st_now == PLAYGROUND_STATUS_MEASURED:
                rms_s = f"{float(r_dsk_row['rms_orthogonal_m']):.3f} m" if r_dsk_row.get("rms_orthogonal_m") is not None else "—"
                txt_dsk_pill.set_text(f"未激活/安全回退 ({fb}) · {vp_s}RMS={rms_s}")
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#f59e0b")
                txt_dsk_pill.set_color("#fef3c7")
            elif st_now == PLAYGROUND_STATUS_PREDICTED:
                age = int(r_dsk_row.get("direct_age_frames") or 0)
                txt_dsk_pill.set_text(f"短期速度外推 (PREDICTED) · 龄 {age}/10 帧")
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#facc15")
                txt_dsk_pill.set_color("#fef9c3")
            elif st_now == PLAYGROUND_STATUS_LOST:
                txt_dsk_pill.set_text("失锁 LOST（已清空显示线，待重捕获）")
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#ef4444")
                txt_dsk_pill.set_color("#fecaca")
            else:
                txt_dsk_pill.set_text("等待首次锁定 (NO_TARGET)")
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#64748b")
                txt_dsk_pill.set_color("#cbd5e1")

        # --- Bottom-Left Range Timeline ---
        dm_x = [x for x in deskew_meas_f if x <= fi]
        dm_y = deskew_meas_rng[: len(dm_x)]
        ln_rng_dsk.set_data(dm_x, dm_y)
        sc_rng_dsk_m.set_offsets(np.column_stack([dm_x, dm_y]) if dm_x else np.empty((0, 2)))

        dp_x = [x for x in deskew_pred_f if x <= fi]
        dp_y = deskew_pred_rng[: len(dp_x)]
        sc_rng_dsk_p.set_offsets(np.column_stack([dp_x, dp_y]) if dp_x else np.empty((0, 2)))

        dl_x = [x for x in deskew_lost_f if x <= fi]
        sc_rng_dsk_l.set_offsets(np.column_stack([dl_x, [29.8] * len(dl_x)]) if dl_x else np.empty((0, 2)))

        bm_x = [x for x in base_meas_f if x <= fi]
        bm_y = base_meas_rng[: len(bm_x)]
        sc_rng_base_m.set_offsets(np.column_stack([bm_x, bm_y]) if bm_x else np.empty((0, 2)))

        bl_x = [x for x in base_lost_f if x <= fi]
        sc_rng_base_l.set_offsets(np.column_stack([bl_x, [25.2] * len(bl_x)]) if bl_x else np.empty((0, 2)))
        vl_rng.set_xdata([fi, fi])

        # --- Bottom-Right RMS & v_perp Timeline ---
        rf_x = [x for x in f10_rms_f if x <= fi]
        ln_rms_f10.set_data(rf_x, f10_rms_v[: len(rf_x)])
        rd_x = [x for x in deskew_rms_f if x <= fi]
        ln_rms_dsk.set_data(rd_x, deskew_rms_v[: len(rd_x)])
        vp_x = [x for x in vperp_f if x <= fi]
        ln_vel_perp.set_data(vp_x, vperp_v[: len(vp_x)])
        vl_rms.set_xdata([fi, fi])

    t_render = time.perf_counter()
    for i, fi in enumerate(render_frames):
        _update_artists(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if (i + 1) % 80 == 0 or (i + 1) == len(render_frames):
            elapsed = time.perf_counter() - t_render
            print(f"      rendered {i + 1}/{len(render_frames)} frames ({elapsed:.1f}s, {(i+1)/max(elapsed,1e-6):.1f} fps)")

    # End summary scorecard hold
    if hold_end_frames > 0:
        txt_summary.set_visible(True)
        fig.canvas.draw()
        end_bytes = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).tobytes()
        for _ in range(hold_end_frames):
            proc.stdin.write(end_bytes)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}:\n{stderr_out[-1200:]}")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    total_s = time.perf_counter() - t_total
    print(f"[4/4] Done! {out_mp4} ({size_mb:.2f} MB, {(len(render_frames) + hold_end_frames)/fps:.1f}s video) in {total_s:.1f}s.")
    return {
        "out_mp4": str(out_mp4),
        "size_mb": round(size_mb, 3),
        "frames": len(render_frames) + hold_end_frames,
        "fps": fps,
        "duration_s": round((len(render_frames) + hold_end_frames) / fps, 2),
        "render_elapsed_s": round(total_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Session 9 Causal Velocity De-skewing comparison MP4.")
    ap.add_argument("--sessions-dir", type=Path, default=ROOT / "radar_capture_data/20261116")
    ap.add_argument("--evidence-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261124-velocity-deskew-v1")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261124-velocity-deskew-v1/figures/s9_velocity_deskew_demo.mp4",
    )
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--start-frame", type=int, default=20)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--hold-end-frames", type=int, default=25)
    args = ap.parse_args()
    res = render_s9_mp4(
        sessions_dir=args.sessions_dir,
        evidence_dir=args.evidence_dir,
        out_mp4=args.out,
        fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        hold_end_frames=args.hold_end_frames,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
