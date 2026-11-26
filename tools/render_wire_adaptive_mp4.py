"""Render a side-by-side 1.0x real-time HD MP4 showcasing v3 Speed+Range Causal Adaptive Window + Velocity De-skewing.

Reads decoded NA70 PCAP frames via `web/backend/decoder.py` (the sole classic decoder)
and pre-verified causal tracker outputs from `Plan/evidence/thin-wire/20261124-adaptive-window-v1/`
(plus `20261124-velocity-deskew-v1/` for direct v2 flat-10f comparison) so every displayed
status, window size, policy reason, RMS, v_perp, and segment matches `REPORT.md` verbatim.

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


def _policy_cn(reason: str | None) -> str:
    return {
        "DESKEW_FAR_SLOW": "去畸变远慢扩窗",
        "DESKEW_MEDIUM": "去畸变中速",
        "DESKEW_FAST": "去畸变高速缩窗",
        "DESKEW_SPRINT": "去畸变极速缩窗",
        "DESKEW_FAR_FLOOR": "去畸变远距保底",
        "UNLOCKED_INIT": "未锁定初捕",
        "UNLOCKED_SHORT_FALLBACK": "未锁定短窗快捕",
        "STATIC_NEAR": "静止近距",
        "STATIC_MID": "静止中距",
        "STATIC_FAR": "静止远距扩窗",
        "MOVING_RAW": "无去畸变短窗",
        "FIXED_OVERRIDE": "固定窗长",
    }.get(str(reason or ""), str(reason or "—"))


def _policy_color(reason: str | None) -> str:
    return {
        "DESKEW_FAR_SLOW": "#38bdf8",
        "DESKEW_MEDIUM": "#22d3ee",
        "DESKEW_FAST": "#34d399",
        "DESKEW_SPRINT": "#4ade80",
        "UNLOCKED_SHORT_FALLBACK": "#c084fc",
        "UNLOCKED_INIT": "#94a3b8",
    }.get(str(reason or ""), "#22d3ee")


def _extract_segment(row: dict | None) -> tuple[np.ndarray | None, str]:
    if not row:
        return None, "NONE"
    st = row.get("status")
    if st == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
        return np.asarray(row["measured_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_MEASURED
    if st == PLAYGROUND_STATUS_PREDICTED and row.get("predicted_segment_m"):
        return np.asarray(row["predicted_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_PREDICTED
    return None, str(st or "NONE")


def _count_states(rows: list[dict]) -> tuple[int, int, int]:
    m = sum(1 for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED)
    p = sum(1 for r in rows if r["status"] == PLAYGROUND_STATUS_PREDICTED)
    l = sum(1 for r in rows if r["status"] == PLAYGROUND_STATUS_LOST)
    return m, p, l


def render_s9_adaptive_mp4(
    *,
    sessions_dir: Path,
    evidence_dir: Path,
    v2_evidence_dir: Path,
    out_mp4: Path,
    fps: int = 10,
    start_frame: int = 20,
    end_frame: int | None = None,
    hold_end_frames: int = 30,
    ffmpeg_bin: str | None = None,
    preview_frames: list[int] | None = None,
    preview_dir: Path | None = None,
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

    print(f"[2/4] Decoding S9 PCAP & extracting per-frame foreground from {s9_pcap.parent.parent.name}...", flush=True)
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

    # Load verified official tracks (verbatim from disk)
    rows_v3 = _load_session_rows(evidence_dir, "mode_a_dynamic", 9)
    rows_v2 = _load_session_rows(v2_evidence_dir, "mode_a_dynamic", 9)
    rows_base = _load_session_rows(evidence_dir, "mode_a_nodeskew_dynamic", 9)
    rows_f10 = _load_session_rows(evidence_dir, "mode_a_f10", 9)

    v3_tot = _count_states(rows_v3)
    v2_tot = _count_states(rows_v2)
    base_tot = _count_states(rows_base)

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

    v3_map = _prelevel(rows_v3)
    v2_map = _prelevel(rows_v2)
    base_map = _prelevel(rows_base)
    f10_map = _prelevel(rows_f10)

    # Precompute timeline arrays
    v3_meas_f = [int(r["frame"]) for r in rows_v3 if r["status"] == PLAYGROUND_STATUS_MEASURED]
    v3_meas_rng = [float(r["center_range_m"]) for r in rows_v3 if r["status"] == PLAYGROUND_STATUS_MEASURED]
    v3_pred_f = [int(r["frame"]) for r in rows_v3 if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    v3_pred_rng = [float(r["center_range_m"]) for r in rows_v3 if r["status"] == PLAYGROUND_STATUS_PREDICTED]

    v2_lost_f = [int(r["frame"]) for r in rows_v2 if r["status"] == PLAYGROUND_STATUS_LOST]
    base_meas_f = [int(r["frame"]) for r in rows_base if r["status"] == PLAYGROUND_STATUS_MEASURED]
    base_meas_rng = [float(r["center_range_m"]) for r in rows_base if r["status"] == PLAYGROUND_STATUS_MEASURED]
    base_lost_f = [int(r["frame"]) for r in rows_base if r["status"] == PLAYGROUND_STATUS_LOST]

    v3_win_f = [int(r["frame"]) for r in rows_v3 if r.get("window_frames_actual") is not None]
    v3_win_v = [int(r["window_frames_actual"]) for r in rows_v3 if r.get("window_frames_actual") is not None]
    vperp_f = [int(r["frame"]) for r in rows_v3 if r.get("deskew_speed_perp_mps") is not None]
    vperp_v = [float(r["deskew_speed_perp_mps"]) for r in rows_v3 if r.get("deskew_speed_perp_mps") is not None]
    far14_f = [int(r["frame"]) for r in rows_v3 if r.get("window_policy_reason") == "DESKEW_FAR_SLOW"]

    # Build figure (exact 1600 x 900)
    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[1.50, 0.94],
        width_ratios=[1.32, 1.0, 1.0],
        left=0.048, right=0.935, top=0.858, bottom=0.068,
        wspace=0.19, hspace=0.31,
    )

    ax_bev = fig.add_subplot(gs[0, 0])
    ax_raw = fig.add_subplot(gs[0, 1])
    ax_dsk = fig.add_subplot(gs[0, 2])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.19)
    ax_rng = fig.add_subplot(gs_bot[0, 0])
    ax_win = fig.add_subplot(gs_bot[0, 1])
    ax_vel = ax_win.twinx()

    # Header
    fig.text(
        0.048, 0.972,
        "NA70 无先验操场细线追踪 v3 · 速度+距离因果自适应滑窗对比（Session 9 持绳跑动 80 → 30 m）",
        fontsize=13.8, fontweight="bold", color="#f8fafc", va="top",
    )
    txt_clock = fig.text(
        0.955, 0.970, "", fontsize=10.3, color="#cbd5e1", ha="right", va="top",
    )
    fig.text(
        0.048, 0.933,
        "严格纯因果（5–15 帧按速度×距离自适应切窗 + 点级法向速度去畸变）· 同源 PCAP · REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        fontsize=8.9, color="#94a3b8", va="top",
    )

    # --- Panel 1: Global BEV ---
    ax_bev.set_title("全局俯视 BEV（地面配平 X-Y）：v3 自适应 vs v2 固定10f vs 基线", fontsize=10.4, fontweight="bold", pad=8)
    ax_bev.set_xlim(24.0, 84.0)
    ax_bev.set_ylim(-27.5, 2.5)
    ax_bev.set_xlabel("前向距离 X (m)", fontsize=9.3)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=9.3)
    ax_bev.grid(True, alpha=0.55)
    ax_bev.scatter(bg_ctx_xy[:, 0], bg_ctx_xy[:, 1], s=1.4, c="#334155", alpha=0.38, linewidths=0, zorder=1)

    sc_bev_fg = ax_bev.scatter([], [], s=4.5, c="#7dd3fc", alpha=0.45, linewidths=0, zorder=2)
    ln_bev_trail_v3, = ax_bev.plot([], [], color="#0891b2", lw=1.5, alpha=0.70, zorder=3)
    sc_bev_trail_base = ax_bev.scatter([], [], s=8, c="#f59e0b", alpha=0.38, linewidths=0, zorder=3)
    ln_bev_base, = ax_bev.plot([], [], color="#f59e0b", lw=1.9, ls=":", zorder=4, label="去畸变关动态")
    ln_bev_v2, = ax_bev.plot([], [], color="#c084fc", lw=2.2, ls="--", zorder=5, label="v2 固定10f去畸变")
    ln_bev_v3, = ax_bev.plot([], [], color="#22d3ee", lw=3.0, ls="-", zorder=6, label="v3 自适应 5–15f")
    ln_bev_fc, = ax_bev.plot([], [], color="#4ade80", lw=1.7, ls="--", zorder=6, label="0.5 s 因果预测")
    sc_bev_holders = ax_bev.scatter([], [], s=42, facecolors="none", edgecolors="#fb923c", lw=1.8, zorder=7, label="剥离持线人")
    zoom_rect = patches.Rectangle((0, 0), 12.0, 12.0, lw=1.2, ls="--", ec="#e2e8f0", fc="none", alpha=0.75, zorder=4)
    ax_bev.add_patch(zoom_rect)
    ax_bev.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    txt_bev_stats = ax_bev.text(
        0.02, 0.97, "", transform=ax_bev.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
        zorder=9,
    )
    txt_bev_alert = ax_bev.text(
        0.98, 0.97, "", transform=ax_bev.transAxes, va="top", ha="right", fontsize=8.2, fontweight="bold",
        color="#f3e8ff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#581c87", edgecolor="#c084fc", alpha=0.93),
        zorder=10, visible=False,
    )

    # --- Panel 2: Local Raw Same-Window Smear ---
    ax_raw.set_title("局部放大 — 去畸变前（同窗长原始运动拖影）", fontsize=10.6, fontweight="bold", pad=8)
    ax_raw.set_xlabel("X (m)", fontsize=9.3)
    ax_raw.set_ylabel("Y (m)", fontsize=9.3)
    ax_raw.set_aspect("equal", adjustable="box")
    ax_raw.grid(True, alpha=0.55)
    sc_raw_pts = ax_raw.scatter([], [], s=18, c=[], cmap="coolwarm", vmin=0.0, vmax=1.35, alpha=0.9, linewidths=0, zorder=3)
    ln_raw_f10, = ax_raw.plot([], [], color="#f59e0b", lw=2.2, ls="-", zorder=5, label="未去畸变 10f 拟合 (滞后)")
    ln_raw_ref, = ax_raw.plot([], [], color="#22d3ee", lw=1.5, ls=":", alpha=0.85, zorder=4, label="v3 去畸变参考线 @ t_latest")
    ax_raw.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_raw_pill = ax_raw.text(
        0.02, 0.03, "", transform=ax_raw.transAxes, va="bottom", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.92),
        zorder=9,
    )

    # --- Panel 3: Local After v3 Adaptive Window + Causal Deskew ---
    ax_dsk.set_title("局部放大 — v3 因果自适应窗 + 速度去畸变后", fontsize=10.6, fontweight="bold", pad=8)
    ax_dsk.set_xlabel("X (m)", fontsize=9.3)
    ax_dsk.set_ylabel("Y (m)", fontsize=9.3)
    ax_dsk.set_aspect("equal", adjustable="box")
    ax_dsk.grid(True, alpha=0.55)
    sc_dsk_pts = ax_dsk.scatter([], [], s=18, c=[], cmap="coolwarm", vmin=0.0, vmax=1.35, alpha=0.9, linewidths=0, zorder=3)
    ln_dsk_seg, = ax_dsk.plot([], [], color="#22d3ee", lw=2.8, ls="-", zorder=6, label="v3 去畸变线身 @ t_latest")
    ln_dsk_fc, = ax_dsk.plot([], [], color="#4ade80", lw=1.9, ls="--", zorder=5, label="0.5 s 因果预测")
    sc_dsk_holders = ax_dsk.scatter([], [], s=65, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=7, label="持线人候选")
    ax_dsk.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    txt_dsk_pill = ax_dsk.text(
        0.02, 0.03, "", transform=ax_dsk.transAxes, va="bottom", ha="left", fontsize=8.1,
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.93),
        zorder=9,
    )

    # Colorbar for frame age dt (0..1.35 s covers up to 14 frames)
    cax = fig.add_axes([0.945, 0.430, 0.011, 0.425])
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(vmin=0.0, vmax=1.35))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("帧龄 Δt = t_latest - t_frame (s)", fontsize=8.6, color="#cbd5e1")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=8)

    # --- Panel 4: Bottom-Left Range & Zero-LOST Continuity Timeline ---
    ax_rng.set_title("全程中心距轨迹与 0 失锁连续性对比（0 → 462 帧）", fontsize=10.4, fontweight="bold", pad=6)
    ax_rng.set_xlim(0, 468)
    ax_rng.set_ylim(21.5, 85.5)
    ax_rng.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_rng.set_ylabel("中心距 (m)", fontsize=9.1)
    ax_rng.grid(True, alpha=0.55)

    # Subtle vertical highlight on v2 LOST intervals where v3 14f stayed locked
    ax_rng.axvspan(102, 113, color="#a855f7", alpha=0.11, lw=0)
    ax_rng.axvspan(207, 218, color="#a855f7", alpha=0.11, lw=0)

    # Ghost background trajectories
    ax_rng.plot(v3_meas_f, v3_meas_rng, color="#0e7490", lw=1.0, alpha=0.22)
    ax_rng.scatter(base_meas_f, base_meas_rng, s=8, c="#b45309", alpha=0.18, linewidths=0)

    # Progressive artists
    ln_rng_v3, = ax_rng.plot([], [], color="#22d3ee", lw=2.1, zorder=5, label=f"v3 自适应 实测 (M={v3_tot[0]}, L={v3_tot[2]})")
    sc_rng_v3_m = ax_rng.scatter([], [], s=16, c="#22d3ee", zorder=6)
    sc_rng_v3_p = ax_rng.scatter([], [], s=22, c="#facc15", marker="^", zorder=6, label=f"v3 自适应 外推 (P={v3_tot[1]})")
    sc_rng_v2_l = ax_rng.scatter([], [], s=44, c="#c084fc", marker="x", lw=2.0, zorder=7, label=f"v2 固定10f 失锁 (L={v2_tot[2]})")
    sc_rng_base_m = ax_rng.scatter([], [], s=14, c="#f59e0b", alpha=0.82, zorder=4, label=f"基线关 实测 (M={base_tot[0]}, L={base_tot[2]})")
    sc_rng_base_l = ax_rng.scatter([], [], s=42, c="#ef4444", marker="x", lw=2.0, zorder=7, label="基线关 失锁 (底栏)")

    ax_rng.axhline(31.5, color="#334155", lw=0.7, ls=":")
    ax_rng.axhline(26.8, color="#334155", lw=0.7, ls=":")
    ax_rng.text(6, 28.4, "v2 10f LOST", fontsize=7.2, color="#d8b4fe", alpha=0.92)
    ax_rng.text(6, 23.2, "基线关 LOST", fontsize=7.2, color="#f87171", alpha=0.92)
    vl_rng = ax_rng.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    leg_rng = ax_rng.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)
    leg_rng.set_zorder(12)

    # --- Panel 5: Bottom-Right Adaptive Window W(t) & Causal v_perp ---
    ax_win.set_title("因果自适应滑窗长度 W(t) 与法向速度 v⊥ 联动切换", fontsize=10.4, fontweight="bold", pad=6)
    ax_win.set_xlim(0, 468)
    ax_win.set_ylim(0.0, 20.5)
    ax_win.set_yticks([5, 8, 10, 14])
    ax_win.set_xlabel("帧号 Frame（10 Hz）", fontsize=9.1)
    ax_win.set_ylabel("自适应窗长 W(t) (帧)", fontsize=9.1, color="#38bdf8")
    ax_win.tick_params(axis="y", colors="#7dd3fc")
    ax_win.grid(True, alpha=0.55)

    ax_vel.set_ylim(0.0, 2.85)
    ax_vel.set_ylabel("因果法向速度 v⊥ (m/s)", fontsize=9.1, color="#4ade80")
    ax_vel.tick_params(axis="y", colors="#86efac")
    ax_vel.spines["right"].set_color("#22c55e")
    ax_vel.spines["top"].set_visible(False)

    # Light cyan shading for DESKEW_FAR_SLOW (14f) intervals
    for ff in far14_f:
        ax_win.axvspan(ff - 2.5, ff + 2.5, color="#0284c7", alpha=0.10, lw=0)

    # Reference lines
    ln_v2_ref = ax_win.axhline(10.0, color="#c084fc", lw=1.1, ls="--", alpha=0.65, label="v2 固定去畸变 10f")
    ax_vel.axhline(cfg.deskew.min_speed_mps, color="#22c55e", lw=0.9, ls=":", alpha=0.55)
    ax_vel.text(462, cfg.deskew.min_speed_mps + 0.06, f"激活门限 {cfg.deskew.min_speed_mps:.2f} m/s", fontsize=7.2, color="#86efac", ha="right")
    ax_vel.axhline(cfg.deskew.far_slow_max_speed_mps, color="#38bdf8", lw=0.9, ls=":", alpha=0.55)
    ax_vel.text(462, cfg.deskew.far_slow_max_speed_mps - 0.06, f"远慢切窗门限 {cfg.deskew.far_slow_max_speed_mps:.2f} m/s", fontsize=7.2, color="#7dd3fc", ha="right", va="top")

    # Ghost full window curve
    ax_win.step(v3_win_f, v3_win_v, where="post", color="#0284c7", lw=1.0, alpha=0.22)
    ln_win_step, = ax_win.step([], [], where="post", color="#38bdf8", lw=2.3, zorder=5, label="v3 自适应窗 W(t) (5/10/14f)")
    ln_vel_perp, = ax_vel.plot([], [], color="#4ade80", lw=1.8, alpha=0.95, zorder=6, label="因果法向速度 v⊥ (m/s)")
    vl_win = ax_win.axvline(start_frame, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)

    # Single-row legend cleanly in the top 30% band (above W=14 & v=1.79)
    lines_comb = [ln_win_step, ln_v2_ref, ln_vel_perp]
    leg_win = ax_win.legend(
        lines_comb, [l.get_label() for l in lines_comb],
        loc="upper center", fontsize=7.4, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=3,
    )
    leg_win.set_zorder(12)

    # End summary scorecard (hidden until end hold, centered with left-aligned body)
    txt_summary = fig.text(
        0.50, 0.515,
        (
            "NA70 细线追踪 v3 速度+距离因果自适应滑窗量化总结  [REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED]\n"
            "───────────────────────────────────────────────────────────────────\n"
            "  • S9 持绳跑动 (80→30 m)  :  基线关 43/93 (5 LOST) · v2 10f 76/93 (4 LOST) → v3 83/93 (0 LOST!)\n"
            "  • S9 因果切窗与几何精度   :  远慢 14f (0 失锁) → 中高速 10f · RMS 0.092 m · 0.5 s 误差 0.113 m\n"
            "  • S2–S8 静止段全距 (31–82m):  v2 339/428 (22 LOST) → v3 387/428 (90.4%, 0 LOST) · 远距 123→164\n"
            "  • S1 无绳空场安全底线     :  0/60 误锁（全消融组合零误报） · S2–S8 静止 0 次误触发去畸变\n"
            "  • 1.0× UDP 2368 闭环压测  :  463/463 帧零丢帧 · 0 LOST · Windows CPU P50 22.5 ms (非 Jetson)"
        ),
        ha="center", va="center", multialignment="left", fontsize=10.6, fontweight="bold", color="#f8fafc",
        linespacing=1.60,
        bbox=dict(boxstyle="round,pad=0.88", facecolor="#0f172a", edgecolor="#38bdf8", lw=2.3, alpha=0.96),
        visible=False, zorder=20,
    )

    cam_xy = np.array([72.0, -19.0], dtype=np.float64)
    cam_init = False
    half_zoom = 6.2

    def _update_artists(fi: int) -> None:
        nonlocal cam_xy, cam_init
        ts_now = s9_times[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0_s9:5.1f} s  (1.0x 实时 {fps} Hz)")

        r_v3 = _latest_row_at_or_before(rows_v3, fi)
        r_v2 = _latest_row_at_or_before(rows_v2, fi)
        r_base = _latest_row_at_or_before(rows_base, fi)
        r_f10 = _latest_row_at_or_before(rows_f10, fi)

        v3_item = v3_map.get(int(r_v3["frame"])) if r_v3 else None
        v2_item = v2_map.get(int(r_v2["frame"])) if r_v2 else None
        base_item = base_map.get(int(r_base["frame"])) if r_base else None
        f10_item = f10_map.get(int(r_f10["frame"])) if r_f10 else None

        # Causal running counts up to frame fi
        v3_m = sum(1 for r in rows_v3 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED)
        v3_p = sum(1 for r in rows_v3 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_PREDICTED)
        v3_l = sum(1 for r in rows_v3 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_LOST)

        v2_m = sum(1 for r in rows_v2 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED)
        v2_p = sum(1 for r in rows_v2 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_PREDICTED)
        v2_l = sum(1 for r in rows_v2 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_LOST)

        b_m = sum(1 for r in rows_base if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED)
        b_p = sum(1 for r in rows_base if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_PREDICTED)
        b_l = sum(1 for r in rows_base if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_LOST)

        # Smooth causal camera viewport center
        target_ctr = None
        if v3_item and v3_item["ctr_l"] is not None:
            target_ctr = v3_item["ctr_l"][:2].copy()
            if r_v3 and r_v3.get("velocity_mps") is not None:
                dt_since = max(0.0, min(0.55, ts_now - float(r_v3["time_s"])))
                vel_sensor = np.asarray(r_v3["velocity_mps"], dtype=np.float64)
                c_raw = np.asarray(r_v3["center_m"], dtype=np.float64)
                target_ctr = gm.level_points((c_raw + vel_sensor * dt_since)[None, :])[0][:2]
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
            sc_bev_fg.set_offsets(np.vstack(bev_slices)[:, :2])
        else:
            sc_bev_fg.set_offsets(np.empty((0, 2)))

        # Trails on BEV
        v3_trail = [v3_map[int(r["frame"])]["ctr_l"][:2] for r in rows_v3 if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and v3_map[int(r["frame"])]["ctr_l"] is not None]
        if v3_trail:
            arr = np.asarray(v3_trail)
            ln_bev_trail_v3.set_data(arr[:, 0], arr[:, 1])
        else:
            ln_bev_trail_v3.set_data([], [])

        base_trail = [base_map[int(r["frame"])]["ctr_l"][:2] for r in rows_base if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and base_map[int(r["frame"])]["ctr_l"] is not None]
        sc_bev_trail_base.set_offsets(np.asarray(base_trail) if base_trail else np.empty((0, 2)))

        # Current segments on BEV
        if base_item and base_item["seg_l"] is not None:
            ln_bev_base.set_data(base_item["seg_l"][:, 0], base_item["seg_l"][:, 1])
            ln_bev_base.set_alpha(0.90 if base_item["status"] == PLAYGROUND_STATUS_MEASURED else 0.45)
        else:
            ln_bev_base.set_data([], [])

        if v2_item and v2_item["seg_l"] is not None:
            ln_bev_v2.set_data(v2_item["seg_l"][:, 0], v2_item["seg_l"][:, 1])
            ln_bev_v2.set_alpha(0.92 if v2_item["status"] == PLAYGROUND_STATUS_MEASURED else 0.50)
        else:
            ln_bev_v2.set_data([], [])

        if v3_item and v3_item["seg_l"] is not None:
            ln_bev_v3.set_data(v3_item["seg_l"][:, 0], v3_item["seg_l"][:, 1])
            ln_bev_v3.set_color("#22d3ee" if v3_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_bev_v3.set_linestyle("-" if v3_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_bev_v3.set_data([], [])

        if v3_item and v3_item["fc_l"] is not None and v3_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_bev_fc.set_data(v3_item["fc_l"][:, 0], v3_item["fc_l"][:, 1])
        else:
            ln_bev_fc.set_data([], [])

        if v3_item and len(v3_item["holders_l"]):
            sc_bev_holders.set_offsets(v3_item["holders_l"][:, :2])
        else:
            sc_bev_holders.set_offsets(np.empty((0, 2)))

        zoom_rect.set_xy((cam_xy[0] - half_zoom, cam_xy[1] - half_zoom))
        zoom_rect.set_width(2.0 * half_zoom)
        zoom_rect.set_height(2.0 * half_zoom)

        v3_st = _status_cn(r_v3["status"] if r_v3 else None)
        v2_st = _status_cn(r_v2["status"] if r_v2 else None)
        b_st = _status_cn(r_base["status"] if r_base else None)
        txt_bev_stats.set_text(
            f"v3 自适应 5-15f: M={v3_m:2d} P={v3_p:2d} L={v3_l:2d} [{v3_st}]\n"
            f"v2 固定 10f   : M={v2_m:2d} P={v2_p:2d} L={v2_l:2d} [{v2_st}]\n"
            f"基线关动态    : M={b_m:2d} P={b_p:2d} L={b_l:2d} [{b_st}]"
        )

        # Event callout badge (top-right of BEV)
        win_now = int(r_v3.get("window_frames_actual") or 10) if r_v3 else 10
        reason_now = str(r_v3.get("window_policy_reason") or "") if r_v3 else ""
        if r_v2 and r_v2["status"] == PLAYGROUND_STATUS_LOST and r_v3 and r_v3["status"] != PLAYGROUND_STATUS_LOST:
            txt_bev_alert.set_text(f"★ v2 固定10f 失锁 LOST\nv3 {win_now}f 远慢扩窗 持续锁定")
            txt_bev_alert.set_color("#f3e8ff")
            txt_bev_alert.get_bbox_patch().set_facecolor("#581c87")
            txt_bev_alert.get_bbox_patch().set_edgecolor("#c084fc")
            txt_bev_alert.set_visible(True)
        elif r_base and r_base["status"] == PLAYGROUND_STATUS_LOST and r_v3 and r_v3["status"] == PLAYGROUND_STATUS_MEASURED:
            txt_bev_alert.set_text(f"▲ 基线(关) 失锁 LOST\nv3 {win_now}f 去畸变 持续锁定")
            txt_bev_alert.set_color("#fecaca")
            txt_bev_alert.get_bbox_patch().set_facecolor("#7f1d1d")
            txt_bev_alert.get_bbox_patch().set_edgecolor("#ef4444")
            txt_bev_alert.set_visible(True)
        elif 245 <= fi <= 270 and reason_now == "DESKEW_MEDIUM":
            txt_bev_alert.set_text("◆ 因果切窗 14f → 10f\n中高速段自动缩窗保锐度")
            txt_bev_alert.set_color("#e0f2fe")
            txt_bev_alert.get_bbox_patch().set_facecolor("#0c4a6e")
            txt_bev_alert.get_bbox_patch().set_edgecolor("#38bdf8")
            txt_bev_alert.set_visible(True)
        elif 40 <= fi <= 55:
            txt_bev_alert.set_text("◆ 5f 短窗快捕 → 14f 扩窗\n远距慢速段自动增益")
            txt_bev_alert.set_color("#e0f2fe")
            txt_bev_alert.get_bbox_patch().set_facecolor("#0c4a6e")
            txt_bev_alert.get_bbox_patch().set_edgecolor("#38bdf8")
            txt_bev_alert.set_visible(True)
        else:
            txt_bev_alert.set_visible(False)

        # --- Local Zoom Panels (Exact same adaptive window W(t) raw vs deskewed) ---
        ax_raw.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_raw.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)
        ax_dsk.set_xlim(cam_xy[0] - half_zoom, cam_xy[0] + half_zoom)
        ax_dsk.set_ylim(cam_xy[1] - half_zoom, cam_xy[1] + half_zoom)

        dsk_active = bool(r_v3 and r_v3.get("deskew_applied") and r_v3.get("deskew_velocity_mps"))
        win_n = int(r_v3.get("window_frames_actual") or 10) if r_v3 else 10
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
            raw_l = gm.level_points(raw_xyz)
            in_box = (
                (raw_l[:, 0] >= cam_xy[0] - half_zoom - 1.5) & (raw_l[:, 0] <= cam_xy[0] + half_zoom + 1.5)
                & (raw_l[:, 1] >= cam_xy[1] - half_zoom - 1.5) & (raw_l[:, 1] <= cam_xy[1] + half_zoom + 1.5)
            )
            sc_raw_pts.set_offsets(raw_l[in_box, :2] if np.any(in_box) else np.empty((0, 2)))
            sc_raw_pts.set_array(pt_dts[in_box] if np.any(in_box) else np.empty((0,)))

            if dsk_active:
                vel = np.asarray(r_v3["deskew_velocity_mps"], dtype=np.float64)
                sh_xyz = deskew_window_points(raw_xyz, pt_dts, vel)
                sh_l = gm.level_points(sh_xyz)
            else:
                sh_l = raw_l

            in_box_s = (
                (sh_l[:, 0] >= cam_xy[0] - half_zoom - 1.5) & (sh_l[:, 0] <= cam_xy[0] + half_zoom + 1.5)
                & (sh_l[:, 1] >= cam_xy[1] - half_zoom - 1.5) & (sh_l[:, 1] <= cam_xy[1] + half_zoom + 1.5)
            )
            sc_dsk_pts.set_offsets(sh_l[in_box_s, :2] if np.any(in_box_s) else np.empty((0, 2)))
            sc_dsk_pts.set_array(pt_dts[in_box_s] if np.any(in_box_s) else np.empty((0,)))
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

        if v3_item and v3_item["seg_l"] is not None and v3_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_raw_ref.set_data(v3_item["seg_l"][:, 0], v3_item["seg_l"][:, 1])
        else:
            ln_raw_ref.set_data([], [])

        cmp_info = (r_v3.get("deskew_rms_raw_vs_shifted") or {}) if r_v3 else {}
        raw_rms_val = cmp_info.get("raw_rms_m")
        if raw_rms_val is None and r_f10 and r_f10.get("rms_orthogonal_m") is not None:
            raw_rms_val = r_f10["rms_orthogonal_m"]
        raw_rms_s = f"{float(raw_rms_val):.3f} m" if raw_rms_val is not None else "—"
        txt_raw_pill.set_text(f"同窗原始 {win_n:2d} 帧 · Raw RMS: {raw_rms_s}（运动拖影+滞后）")

        # Lines on Panel 3
        if v3_item and v3_item["seg_l"] is not None:
            ln_dsk_seg.set_data(v3_item["seg_l"][:, 0], v3_item["seg_l"][:, 1])
            ln_dsk_seg.set_color("#22d3ee" if v3_item["status"] == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_dsk_seg.set_linestyle("-" if v3_item["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_dsk_seg.set_data([], [])

        if v3_item and v3_item["fc_l"] is not None and v3_item["status"] == PLAYGROUND_STATUS_MEASURED:
            ln_dsk_fc.set_data(v3_item["fc_l"][:, 0], v3_item["fc_l"][:, 1])
        else:
            ln_dsk_fc.set_data([], [])

        if v3_item and len(v3_item["holders_l"]):
            sc_dsk_holders.set_offsets(v3_item["holders_l"][:, :2])
        else:
            sc_dsk_holders.set_offsets(np.empty((0, 2)))

        # Panel 3 two-line telemetry pill (window policy + deskew telemetry)
        pol_cn = _policy_cn(reason_now)
        pol_col = _policy_color(reason_now)
        if r_v3 and r_v3.get("deskew_applied"):
            vp = float(r_v3.get("deskew_speed_perp_mps") or 0.0)
            sh_rms = r_v3.get("rms_orthogonal_m")
            sh_rms_s = f"{float(sh_rms):.3f} m" if sh_rms is not None else "—"
            txt_dsk_pill.set_text(
                f"调窗策略: {pol_cn} [W = {win_n} 帧]\n"
                f"去畸变已激活 · v⊥ = {vp:.2f} m/s · RMS = {sh_rms_s}"
            )
            txt_dsk_pill.get_bbox_patch().set_edgecolor(pol_col)
            txt_dsk_pill.set_color("#e0f2fe")
        elif r_v3:
            st_now = r_v3["status"]
            fb = r_v3.get("deskew_fallback_reason") or "—"
            vp_v = r_v3.get("deskew_speed_perp_mps")
            vp_s = f"v⊥={float(vp_v):.2f} m/s · " if vp_v is not None else ""
            if st_now == PLAYGROUND_STATUS_MEASURED:
                rms_s = f"{float(r_v3['rms_orthogonal_m']):.3f} m" if r_v3.get("rms_orthogonal_m") is not None else "—"
                txt_dsk_pill.set_text(
                    f"调窗策略: {pol_cn} [W = {win_n} 帧]\n"
                    f"直出/安全回退 ({fb}) · {vp_s}RMS = {rms_s}"
                )
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#f59e0b")
                txt_dsk_pill.set_color("#fef3c7")
            elif st_now == PLAYGROUND_STATUS_PREDICTED:
                age = int(r_v3.get("direct_age_frames") or 0)
                txt_dsk_pill.set_text(
                    f"调窗策略: {pol_cn} [W = {win_n} 帧]\n"
                    f"短期速度外推 (PREDICTED) · 龄 {age}/10 帧"
                )
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#facc15")
                txt_dsk_pill.set_color("#fef9c3")
            else:
                txt_dsk_pill.set_text(
                    f"调窗策略: {pol_cn} [W = {win_n} 帧]\n"
                    f"状态: {_status_cn(st_now)}"
                )
                txt_dsk_pill.get_bbox_patch().set_edgecolor("#64748b")
                txt_dsk_pill.set_color("#cbd5e1")

        # --- Bottom-Left Range Timeline ---
        dm_x = [x for x in v3_meas_f if x <= fi]
        dm_y = v3_meas_rng[: len(dm_x)]
        ln_rng_v3.set_data(dm_x, dm_y)
        sc_rng_v3_m.set_offsets(np.column_stack([dm_x, dm_y]) if dm_x else np.empty((0, 2)))

        dp_x = [x for x in v3_pred_f if x <= fi]
        dp_y = v3_pred_rng[: len(dp_x)]
        sc_rng_v3_p.set_offsets(np.column_stack([dp_x, dp_y]) if dp_x else np.empty((0, 2)))

        v2l_x = [x for x in v2_lost_f if x <= fi]
        sc_rng_v2_l.set_offsets(np.column_stack([v2l_x, [29.2] * len(v2l_x)]) if v2l_x else np.empty((0, 2)))

        bm_x = [x for x in base_meas_f if x <= fi]
        bm_y = base_meas_rng[: len(bm_x)]
        sc_rng_base_m.set_offsets(np.column_stack([bm_x, bm_y]) if bm_x else np.empty((0, 2)))

        bl_x = [x for x in base_lost_f if x <= fi]
        sc_rng_base_l.set_offsets(np.column_stack([bl_x, [24.2] * len(bl_x)]) if bl_x else np.empty((0, 2)))
        vl_rng.set_xdata([fi, fi])

        # --- Bottom-Right Adaptive Window & v_perp Timeline ---
        wx = [x for x in v3_win_f if x <= fi]
        wy = v3_win_v[: len(wx)]
        if wx and wx[-1] < fi:
            wx = wx + [fi]
            wy = wy + [wy[-1]]
        ln_win_step.set_data(wx, wy)
        vp_x = [x for x in vperp_f if x <= fi]
        ln_vel_perp.set_data(vp_x, vperp_v[: len(vp_x)])
        vl_win.set_xdata([fi, fi])

    # Fast preview-only mode (renders selected keyframes + end scorecard to PNG without full ffmpeg encode)
    if preview_frames is not None and preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        target_set = set(preview_frames)
        for fi in render_frames:
            _update_artists(fi)
            if fi in target_set:
                p_out = preview_dir / f"preview_f{fi:03d}.png"
                fig.savefig(p_out, dpi=dpi, facecolor=fig.get_facecolor())
                saved.append(str(p_out))
        txt_summary.set_visible(True)
        p_end = preview_dir / "preview_end.png"
        fig.savefig(p_end, dpi=dpi, facecolor=fig.get_facecolor())
        saved.append(str(p_end))
        plt.close(fig)
        return {"preview_files": saved, "elapsed_s": round(time.perf_counter() - t_total, 2)}

    # Start ffmpeg encoder process (DEVNULL stderr avoids pipe deadlock on Windows)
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
    print(f"[3/4] Rendering & encoding v3 MP4 via ffmpeg -> {out_mp4} ...", flush=True)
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
    ap = argparse.ArgumentParser(description="Render Session 9 v3 Speed+Range Adaptive Window comparison MP4.")
    ap.add_argument("--sessions-dir", type=Path, default=ROOT / "radar_capture_data/20261116")
    ap.add_argument("--evidence-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261124-adaptive-window-v1")
    ap.add_argument("--v2-evidence-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261124-velocity-deskew-v1")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261124-adaptive-window-v1/figures/s9_adaptive_window_demo.mp4",
    )
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--start-frame", type=int, default=20)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--hold-end-frames", type=int, default=30)
    ap.add_argument("--preview-frames", type=str, default=None, help="Comma-separated frame indices for fast PNG preview.")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()
    p_frames = [int(x.strip()) for x in args.preview_frames.split(",") if x.strip()] if args.preview_frames else None
    res = render_s9_adaptive_mp4(
        sessions_dir=args.sessions_dir,
        evidence_dir=args.evidence_dir,
        v2_evidence_dir=args.v2_evidence_dir,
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
