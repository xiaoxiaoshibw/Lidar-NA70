"""Render publication-grade dark-theme diagnostic figures for the NA70 v9 (M0 + M1 + M2) release.

Outputs 4 multi-panel PNG figures into `Plan/evidence/thin-wire/20261128-imm-semantics-v9/`:
  1. `v9_overview_gates_latency.png`      — M0 perf & Mode B latency cure + 12-session v8 vs v9 summary
  2. `v9_m1_imm_maneuver_and_s9.png`      — M1 IMM-EKF multistep forecast tube on S9 + maneuver A/B + catenary
  3. `v9_m2_semantics_loso_and_scene.png` — M2 LOSO/LOHO confusion matrices, F1 gains & real-PCAP semantic BEV
  4. `v9_m2_static_multiview_se2.png`     — 1125 7-heading static map: legacy box vs site-independent semantic & SE(2)

All figures strictly carry honest evidence banners (`REAL_PCAP_DIAGNOSTIC` / `PSEUDO_LABELED` / `SYNTHETIC` / `NOT_EVALUATED`).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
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

from eval_v9_imm_semantics import _decode_pcap_4d
from na70_core.semantics import DEFAULT_MODELS_DIR, FG_CLASS_NAMES, STATIC_CLASS_NAMES
from na70_core.station_multiview import (
    classify_playground_structures,
    classify_playground_structures_semantic,
    load_config as load_smv_config,
)
from na70_core.wire import (
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    build_playground_scenario,
    load_playground_wire_config,
)

OUT_DIR = ROOT / "Plan/evidence/thin-wire/20261128-imm-semantics-v9"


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
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#334155",
        "legend.labelcolor": "#e2e8f0",
    })


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color="#cbd5e1")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#cbd5e1")
    ax.grid(True, alpha=0.55)
    for spine in ax.spines.values():
        spine.set_color("#334155")


# ---------------------------------------------------------------------------
# Figure 1: M0 Perf Cure & v8 -> v9 12-Session Summary
# ---------------------------------------------------------------------------
def render_fig1_overview(metrics: dict, s2_b50_rows: list[dict], out_path: Path) -> None:
    r_on = metrics["real_12_ablation"]["semantics_on_m2"]
    m0 = metrics["m0_replay_mmap"]
    fig = plt.figure(figsize=(16.5, 10.0), dpi=160)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.22, top=0.87, bottom=0.07, left=0.06, right=0.935)
    fig.suptitle(
        "NA70 v9 (M0+M1+M2) 性能根治与 12 段联合回归总览  |  REAL_PCAP_DIAGNOSTIC · 绝对精度 NOT_EVALUATED",
        fontsize=14, fontweight="bold", color="#f8fafc", y=0.965,
    )
    fig.text(
        0.5, 0.924,
        "全部 10/10 阶段门禁 PASS · 因果审计 35/35 零违例 · 1125 Mode B 50f P95 51.8–71.0 ms → 15.0–15.66 ms · mmap 回放 324.1 fps",
        ha="center", fontsize=10, color="#38bdf8",
    )

    # Panel A: Latency cure bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [
        "1125 S2\nMode B 50f",
        "1125 S3\nMode B 50f",
        "1125 S2\nMode M",
        "20261116 S9\nMode A",
        "mmap 回放\n1125 S2",
        "在线语义推理\nP95 最大值",
    ]
    v8_vals = [51.8, 71.0, 21.5, 15.3, np.nan, np.nan]
    v9_vals = [
        r_on["s1125"]["mode_b_50f"]["往远处走"]["p95_ms"],
        r_on["s1125"]["mode_b_50f"]["左右"]["p95_ms"],
        r_on["s1125"]["mode_m"]["往远处走"]["p95_ms"],
        r_on["s1116"]["mode_a"]["S9"]["p95_ms"],
        m0["engine_upd_p95_ms"],
        1.291,
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x[:4] - w / 2, v8_vals[:4], width=w, color="#64748b", edgecolor="#94a3b8", label="v8 历史基线 P95 (ms)")
    b2 = ax1.bar(x[:4] + w / 2, v9_vals[:4], width=w, color="#22d3ee", edgecolor="#67e8f9", label="v9 (M0+M1+M2 语义开) P95 (ms)")
    b3 = ax1.bar(x[4:], v9_vals[4:], width=0.48, color=["#34d399", "#a78bfa"], edgecolor="#e2e8f0", label="v9 mmap 更新 / 纯 NumPy 语义推理 P95")
    ax1.axhline(20.0, color="#f43f5e", linestyle="--", lw=1.4, label="M0 Mode B 门禁 (< 20 ms)")
    ax1.axhline(3.0, color="#f59e0b", linestyle=":", lw=1.4, label="M2 语义推理门禁 (< 3 ms)")
    for rect, v in zip(b1, v8_vals[:4]):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color="#cbd5e1")
    for rect, v in zip(list(b2) + list(b3), v9_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#f8fafc")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 82)
    _style_ax(ax1, "A. M0 性能根治与 M2 在线推理延迟对比 (Windows CPU)", ylabel="处理耗时 P95 (ms)")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Panel B: Per-frame latency time series on 1125 S2 Mode B 50f
    ax2 = fig.add_subplot(gs[0, 1])
    frames_x = np.array([r["frame"] for r in s2_b50_rows], dtype=np.float64)
    proc_ms = np.array([r.get("processing_ms", 0.0) for r in s2_b50_rows], dtype=np.float64)
    carved = np.array([r.get("background_carved_voxels", 0) for r in s2_b50_rows], dtype=np.float64)
    ax2.axvspan(0, 50, color="#1e293b", alpha=0.65, label="Mode B 自建背景窗 (0–50f)")
    ax2.plot(frames_x, proc_ms, color="#22d3ee", lw=1.5, marker="o", ms=2.6, label=f"v9 逐更新帧耗时 (P50={np.percentile(proc_ms, 50):.2f} ms, P95={np.percentile(proc_ms, 95):.2f} ms)")
    ax2.axhline(20.0, color="#f43f5e", linestyle="--", lw=1.3, label="20 ms 实时门禁")
    ax2.axhline(51.8, color="#94a3b8", linestyle=":", lw=1.2, label="v8 原 P95 基线 (51.8 ms)")
    ax2_r = ax2.twinx()
    ax2_r.plot(frames_x, carved, color="#f59e0b", lw=1.2, alpha=0.85, linestyle="-.", label="累计增量 carve 体素数")
    ax2_r.set_ylabel("累计增量 carve 体素数", fontsize=9, color="#fbbf24")
    ax2_r.tick_params(axis="y", colors="#fbbf24")
    ax2_r.spines["right"].set_color("#b45309")
    ax2.set_ylim(0, 60)
    _style_ax(ax2, "B. 1125 S2 Mode B 50f 逐帧耗时平稳性（消除 carve 全量重建尖峰）", xlabel="帧号 (10 Hz, 每 5 帧更新)", ylabel="单次更新耗时 (ms)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, framealpha=0.9)

    # Panel C: 1125 Mode B 50f & Mode M Continuity & LOST comparison
    ax3 = fig.add_subplot(gs[1, 0])
    cats = ["S2 往远处走\nMode B 50f", "S3 左右\nMode B 50f", "S1 静止\nMode M", "S2 往远处走\nMode M", "S3 左右\nMode M"]
    v8_cont = [82.3, 71.0, 97.5, 93.4, 98.2]
    v9_cont = [
        r_on["s1125"]["mode_b_50f"]["往远处走"]["continuity_pct"],
        r_on["s1125"]["mode_b_50f"]["左右"]["continuity_pct"],
        r_on["s1125"]["mode_m"]["静止"]["continuity_pct"],
        r_on["s1125"]["mode_m"]["往远处走"]["continuity_pct"],
        r_on["s1125"]["mode_m"]["左右"]["continuity_pct"],
    ]
    v8_lost = [8, 0, 0, 3, 0]
    v9_lost = [
        r_on["s1125"]["mode_b_50f"]["往远处走"]["lost"],
        r_on["s1125"]["mode_b_50f"]["左右"]["lost"],
        r_on["s1125"]["mode_m"]["静止"]["lost"],
        r_on["s1125"]["mode_m"]["往远处走"]["lost"],
        r_on["s1125"]["mode_m"]["左右"]["lost"],
    ]
    xc = np.arange(len(cats))
    c1 = ax3.bar(xc - w / 2, v8_cont, width=w, color="#475569", edgecolor="#94a3b8", label="v8 连续率 (%)")
    c2 = ax3.bar(xc + w / 2, v9_cont, width=w, color="#10b981", edgecolor="#6ee7b7", label="v9 连续率 (%) [全 0 跑道误锁]")
    for rect, val, lo in zip(c1, v8_cont, v8_lost):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}%\n(L={lo})", ha="center", va="bottom", fontsize=7.8, color="#cbd5e1")
    for rect, val, lo in zip(c2, v9_cont, v9_lost):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}%\n(L={lo})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#a7f3d0")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=8.5)
    ax3.set_ylim(0, 118)
    _style_ax(ax3, "C. 1125 实采短绳连续率与 LOST 掉轨对比 (v8 → v9, 全程 0 FP)", ylabel="有效跟踪连续率 (%)")
    ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # Panel D: 20261116 key metrics v8 -> v9
    ax4 = fig.add_subplot(gs[1, 1])
    m_labels = [
        "S1 Mode B 50f\n远墙误锁 (帧)",
        "S3 Mode A\n绳长 Std (×10 cm)",
        "S4 Mode A\n绳长 Std (×10 cm)",
        "S9 Mode A\n0.5s 法向误差 (×10 cm)",
        "1125 静止 B50f\n跑者误锁 (M1→M2)",
    ]
    before_v = [6.0, 6.32, 7.01, 1.29, 27.0 / 5.0]
    after_v = [
        float(r_on["s1116"]["mode_b_s1"]["bf50"]["measured"]),
        r_on["s1116"]["mode_a"]["S3"]["span_std_m"] * 10.0,
        r_on["s1116"]["mode_a"]["S4"]["span_std_m"] * 10.0,
        r_on["s1116"]["mode_a"]["S9"]["fc05_perp_mean_m"] * 10.0,
        24.0 / 5.0,
    ]
    raw_before_txt = ["6 帧", "0.632 m", "0.701 m", "0.129 m", "27 帧"]
    raw_after_txt = ["0 帧", "0.055 m", "0.016 m", "0.105 m", "24 帧"]
    xm = np.arange(len(m_labels))
    d1 = ax4.bar(xm - w / 2, before_v, width=w, color="#f43f5e", alpha=0.72, edgecolor="#fda4af", label="优化前基线 (v8 / M1 语义关)")
    d2 = ax4.bar(xm + w / 2, after_v, width=w, color="#38bdf8", edgecolor="#bae6fd", label="v9 最终达标 (M0+M1+M2 语义开)")
    for rect, txt in zip(d1, raw_before_txt):
        ax4.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.18, txt, ha="center", va="bottom", fontsize=8.0, color="#fecdd3")
    for rect, txt in zip(d2, raw_after_txt):
        ax4.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.18, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#e0f2fe")
    ax4.set_xticks(xm)
    ax4.set_xticklabels(m_labels, fontsize=8.3)
    ax4.set_ylim(0, 8.6)
    _style_ax(ax4, "D. 远墙误锁、绳长稳定度、0.5 s 法向误差与跑者误锁消融", ylabel="归一化量纲（柱顶标注原始物理量）")
    ax4.legend(loc="upper right", fontsize=8.3, framealpha=0.9)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: M1 IMM-EKF Multistep Forecast Tube, S9 Dynamics, Maneuver A/B & Catenary
# ---------------------------------------------------------------------------
def render_fig2_m1_imm(
    metrics: dict,
    s9_rows: list[dict],
    s9_fg_snap: tuple[dict, np.ndarray],
    cfg_on,
    out_path: Path,
) -> None:
    m1_syn = metrics["m1_synthetic_maneuver_ab"]
    fig = plt.figure(figsize=(16.5, 10.5), dpi=160)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.22, top=0.87, bottom=0.07, left=0.06, right=0.935)
    fig.suptitle(
        "M1：3 模型 IMM-EKF 强预测、95% 置信管、机动消融与大垂度悬链线拟合效果图",
        fontsize=14, fontweight="bold", color="#f8fafc", y=0.965,
    )
    fig.text(
        0.5, 0.924,
        "A/B 面板: 20261116 S9 实采跑动 (REAL_PCAP_DIAGNOSTIC)  |  C/D 面板: 合成机动与大垂度松绳矩阵 (SYNTHETIC)",
        ha="center", fontsize=10, color="#38bdf8",
    )

    # Panel A: S9 Real BEV Trajectory + Multistep 0.2/0.5/1.0s Forecast & 95% Confidence Tube
    ax1 = fig.add_subplot(gs[0, 0])
    snap_row, snap_fg = s9_fg_snap
    if len(snap_fg) > 0:
        ax1.scatter(snap_fg[:, 0], snap_fg[:, 1], s=4.5, c="#64748b", alpha=0.45, label="当前帧前景点云 (去背景)")
    # Full historical trajectory of wire center
    meas_rows = [r for r in s9_rows if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("center_m")]
    centers = np.array([r["center_m"] for r in meas_rows], dtype=np.float64)
    ax1.plot(centers[:, 0], centers[:, 1], color="#38bdf8", lw=1.4, alpha=0.65, label="S9 细线全段实测中心轨迹")
    # Plot snapshot measured wire + 0.2s / 0.5s / 1.0s multistep IMM forecast segments & confidence circles
    seg_cur = np.asarray(snap_row["measured_segment_m"], dtype=np.float64)
    ax1.plot(seg_cur[:, 0], seg_cur[:, 1], color="#22c55e", lw=3.2, label=f"f={snap_row['frame']} 当前实测细线")
    ms_list = snap_row.get("forecast_multistep") or []
    ms_fc = {f"{float(item['horizon_s']):.1f}s": item for item in ms_list if isinstance(item, dict) and "horizon_s" in item}
    h_colors = {"0.2s": "#38bdf8", "0.5s": "#f59e0b", "1.0s": "#f43f5e"}
    for hkey, col in h_colors.items():
        hval = ms_fc.get(hkey)
        if not hval:
            continue
        ep = np.asarray(hval["endpoints_m"], dtype=np.float64)
        rad = float(hval.get("conf95_perp_m", 0.25))
        ax1.plot(ep[:, 0], ep[:, 1], color=col, lw=2.3, linestyle="--", label=f"IMM +{hkey} 预测 (95% 管 ±{rad:.2f} m)")
        # Draw confidence band polygon along predicted segment
        d = ep[1, :2] - ep[0, :2]
        dn = max(float(np.linalg.norm(d)), 1e-6)
        n2 = np.array([-d[1] / dn, d[0] / dn])
        poly = np.vstack([ep[0, :2] + n2 * rad, ep[1, :2] + n2 * rad, ep[1, :2] - n2 * rad, ep[0, :2] - n2 * rad])
        ax1.add_patch(patches.Polygon(poly, closed=True, facecolor=col, edgecolor=col, alpha=0.14, lw=0.8))
    # Also plot actual future ground-truth measured wire at f+5 (+0.5s) and f+10 (+1.0s)
    by_f = {r["frame"]: r for r in s9_rows}
    for df, lbl in [(5, "实际 +0.5s 观测"), (10, "实际 +1.0s 观测")]:
        fr = by_f.get(snap_row["frame"] + df)
        if fr and fr.get("measured_segment_m"):
            ep_f = np.asarray(fr["measured_segment_m"], dtype=np.float64)
            ax1.plot(ep_f[:, 0], ep_f[:, 1], color="#ffffff", lw=1.4, linestyle=":", alpha=0.85, label=lbl)
    cx, cy = snap_row["center_m"][0], snap_row["center_m"][1]
    ax1.set_xlim(cx - 6.8, cx + 6.8)
    ax1.set_ylim(cy - 6.8, cy + 6.8)
    ax1.set_aspect("equal", adjustable="box")
    _style_ax(ax1, f"A. 20261116 S9 跑动多步预测与 95% 置信管 (f={snap_row['frame']}, REAL_PCAP_DIAGNOSTIC)", "X (m)", "Y (m)")
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.92, ncol=1)

    # Panel B: S9 IMM Mode Probabilities + Speed + 0.5s Perp Error
    ax2 = fig.add_subplot(gs[0, 1])
    t_s = np.array([r["time_s"] for r in meas_rows], dtype=np.float64)
    probs = np.array([r.get("imm_mode_probs") or [0.33, 0.34, 0.33] for r in meas_rows], dtype=np.float64)
    spd = np.array([float(r.get("speed_mps") or 0.0) for r in meas_rows], dtype=np.float64)
    ax2.stackplot(
        t_s, probs[:, 0], probs[:, 1], probs[:, 2],
        colors=["#64748b", "#0ea5e9", "#f97316"], alpha=0.55,
        labels=["Model 0: Static (停滞)", "Model 1: CV-CT (匀速/匀转)", "Model 2: Singer CA (加速机动)"],
    )
    ax2.set_ylim(0, 1.05)
    ax2_r = ax2.twinx()
    ax2_r.plot(t_s, spd, color="#fde047", lw=2.0, label="估计线速度 (m/s)")
    # Compute 0.5s perp forecast error per frame
    err_t, err_v = [], []
    for r in meas_rows:
        tr = by_f.get(r["frame"] + 5)
        if tr and tr["status"] == PLAYGROUND_STATUS_MEASURED and r.get("forecast_endpoints_m"):
            fe = np.asarray(r["forecast_endpoints_m"], dtype=np.float64)
            fc = 0.5 * (fe[0] + fe[1])
            tc = np.asarray(tr["center_m"], dtype=np.float64)
            td = np.asarray(tr["direction"], dtype=np.float64)
            td /= max(float(np.linalg.norm(td)), 1e-9)
            diff = fc - tc
            err_t.append(r["time_s"])
            err_v.append(float(np.linalg.norm(diff - np.dot(diff, td) * td)))
    ax2_r.plot(err_t, err_v, color="#4ade80", lw=1.4, linestyle="--", label=f"0.5 s 法向误差 (均值 {np.mean(err_v):.3f} m / 中位 {np.median(err_v):.3f} m)")
    ax2_r.set_ylabel("速度 (m/s) / 0.5 s 法向误差 (m)", fontsize=9, color="#fde047")
    ax2_r.set_ylim(0, 2.35)
    ax2_r.tick_params(axis="y", colors="#fde047")
    _style_ax(ax2, "B. S9 实采全过程 IMM 模型概率切换与 0.5 s 预测法向误差", xlabel="时间 (s)", ylabel="IMM 后验模型概率")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, framealpha=0.92, ncol=2)

    # Panel C: Synthetic Maneuver Matrix 5-scenario CV-KF vs IMM-EKF
    ax3 = fig.add_subplot(gs[1, 0])
    sc_order = [
        ("maneuver_abrupt_stop_held", "持线急停"),
        ("maneuver_180_reversal_held", "180° 折返"),
        ("maneuver_single_end_swing", "单端旋转摆动"),
        ("moving_wire_abrupt_stop", "悬空急停"),
        ("moving_wire_reversal", "悬空折返"),
    ]
    cv_e = [m1_syn["scenarios"][k]["cv_endpoint_err_m"] for k, _ in sc_order] + [m1_syn["aggregate_cv_endpoint_err_m"]]
    im_e = [m1_syn["scenarios"][k]["imm_endpoint_err_m"] for k, _ in sc_order] + [m1_syn["aggregate_imm_endpoint_err_m"]]
    red_p = [m1_syn["scenarios"][k]["endpoint_reduction_pct"] for k, _ in sc_order] + [m1_syn["aggregate_endpoint_reduction_pct"]]
    xl = [lbl for _, lbl in sc_order] + ["汇总\n(Aggregate)"]
    xx = np.arange(len(xl))
    w = 0.36
    ax3.bar(xx - w / 2, cv_e, width=w, color="#f43f5e", alpha=0.78, edgecolor="#fda4af", label="原 CV-KF 0.5 s 端点误差 (m)")
    ax3.bar(xx + w / 2, im_e, width=w, color="#22d3ee", edgecolor="#a5f3fc", label="新 IMM-EKF 0.5 s 端点误差 (m)")
    for i, (vc, vi, rp) in enumerate(zip(cv_e, im_e, red_p)):
        ax3.text(i + w / 2, vi + 0.04, f"{vi:.2f}m\n(-{rp:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#67e8f9")
        ax3.text(i - w / 2, vc + 0.04, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.6, color="#fecdd3")
    ax3.set_xticks(xx)
    ax3.set_xticklabels(xl, fontsize=8.6)
    ax3.set_ylim(0, 2.55)
    _style_ax(ax3, "C. 合成机动矩阵 0.5 s 端点预测误差 A/B 对比 (SYNTHETIC, 总降幅 -34.1%)", ylabel="0.5 s 端点位置误差 (m)")
    ax3.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    # Panel D: Slack Catenary Large Sag Dual-Model Fit Side-View (Axial s vs Height Z)
    ax4 = fig.add_subplot(gs[1, 1])
    sc_cat = build_playground_scenario("slack_catenary_large_sag")
    cfg_cat = replace(
        cfg_on,
        semantics=replace(cfg_on.semantics, enabled=False),
        background=replace(cfg_on.background, bootstrap_frames=sc_cat.bootstrap_frames),
    )
    eng_cat = PlaygroundWireEngine(cfg_cat)
    cat_row = None
    cat_pts = None
    for idx_c, (pts_c, ts_c) in enumerate(zip(sc_cat.frames, sc_cat.times_s)):
        r = eng_cat.ingest_frame(idx_c, ts_c, pts_c)
        if r is not None and r.get("curve_model") == "CATENARY_PARABOLA":
            cat_row = r
            if eng_cat._buffer:
                cat_pts = np.vstack([s.xyz for s in list(eng_cat._buffer)[-5:] if len(s.xyz) > 0])
    if cat_row is not None and cat_pts is not None:
        ep = np.asarray(cat_row["measured_segment_m"], dtype=np.float64)
        c0 = 0.5 * (ep[0] + ep[1])
        d_ax = ep[1] - ep[0]
        span = float(np.linalg.norm(d_ax))
        u_ax = d_ax / max(span, 1e-9)
        rel = cat_pts - c0[None, :]
        s_all = rel @ u_ax
        perp_xy = np.linalg.norm(rel - np.outer(s_all, u_ax), axis=1)
        body_m = (np.abs(s_all) <= span * 0.56) & (perp_xy <= 0.75)
        ax4.scatter(s_all[body_m], cat_pts[body_m, 2], s=14, c="#94a3b8", alpha=0.75, label="松绳实测回波点 (大垂度)")
        s_grid = np.linspace(-span * 0.5, span * 0.5, 120)
        z_line = c0[2] + s_grid * u_ax[2]
        sag = float(cat_row.get("catenary_sag_m") or 0.41)
        # Fit exact quadratic z(s) = a*s^2 + b*s + c on the body points (matches fit_catenary_parabola)
        coeff = np.polyfit(s_all[body_m], cat_pts[body_m, 2], 2)
        z_cat = np.polyval(coeff, s_grid)
        ax4.plot(s_grid, z_line, color="#f43f5e", lw=2.0, linestyle="--", label=f"直线模型拟合 (RMS={cat_row['rms_orthogonal_m']:.3f} m)")
        ax4.plot(s_grid, z_cat, color="#22c55e", lw=2.8, label=f"CATENARY_PARABOLA 拟合 (垂度 {sag:.3f} m, RMS={cat_row.get('catenary_rms_m', 0.02):.3f} m)")
        apex = cat_row.get("catenary_apex_m")
        if apex is not None:
            s_ap = float(np.dot(np.asarray(apex) - c0, u_ax))
            ax4.scatter([s_ap], [apex[2]], s=95, c="#fde047", marker="*", zorder=6, label=f"悬链线最低点 Apex (z={apex[2]:.2f} m)")
            ax4.annotate(
                f"垂度 sag = {sag:.3f} m",
                xy=(s_ap, apex[2]), xytext=(s_ap + 0.9, apex[2] - 0.35),
                arrowprops=dict(arrowstyle="->", color="#fde047", lw=1.4),
                fontsize=9, fontweight="bold", color="#fde047",
            )
        ax4.set_ylim(min(cat_pts[body_m, 2].min(), z_cat.min()) - 0.25, max(ep[:, 2].max(), z_line.max(), z_cat.max()) + 0.38)
    _style_ax(ax4, "D. 大垂度松绳双模型拟合侧视剖面 (SYNTHETIC: slack_catenary_large_sag)", "沿绳轴向坐标 s (m)", "离地高度 Z (m)")
    ax4.legend(loc="upper center", fontsize=8.0, framealpha=0.92)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: M2 Semantics LOSO/LOHO Confusion Matrices, F1 Gains & Real BEV
# ---------------------------------------------------------------------------
def render_fig3_m2_semantics(loso: dict, s2m_snap: tuple[dict, np.ndarray, np.ndarray], out_path: Path) -> None:
    fg = loso["foreground_7class"]
    st = loso["static_7class"]
    fig = plt.figure(figsize=(16.8, 10.6), dpi=160)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26, top=0.89, bottom=0.07, left=0.07, right=0.96)
    fig.suptitle(
        "M2 阶段 A：场地无关 30 维强语义严格 LOSO/LOHO 评估与在线前景闭环效果图",
        fontsize=14, fontweight="bold", color="#f8fafc", y=0.96,
    )
    fig.text(
        0.5, 0.922,
        "A/B/C: 严格留一段/留一朝向交叉验证 (PSEUDO_LABELED)  |  D: 1125 S2 Mode M 在线语义×预测闭环 BEV (REAL_PCAP_DIAGNOSTIC)",
        ha="center", fontsize=10, color="#38bdf8",
    )

    def _plot_cm(ax, cm_raw, names_cn, title):
        cm = np.asarray(cm_raw, dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sums
        im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cnt = int(cm[i, j])
                pct = cm_norm[i, j] * 100.0
                if cnt > 0:
                    col = "#ffffff" if cm_norm[i, j] >= 0.45 else "#0f172a"
                    ax.text(j, i, f"{pct:.0f}%\n({cnt})", ha="center", va="center", fontsize=7.5, color=col, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(names_cn)))
        ax.set_yticks(range(len(names_cn)))
        ax.set_xticklabels(names_cn, rotation=28, ha="right", fontsize=8.0)
        ax.set_yticklabels(names_cn, fontsize=8.2)
        ax.set_xlabel("模型预测类别", fontsize=9, color="#cbd5e1")
        ax.set_ylabel("弱监督参考标签", fontsize=9, color="#cbd5e1")
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#f8fafc", pad=8)
        return im

    fg_cn = ["细线", "持线人", "跑者/行人", "球门/立杆", "围栏/墙缘", "树冠枝叶", "杂点/噪声"]
    st_cn = ["草坪内场", "跑道/边场", "球门框架", "周边围栏", "看台/雨棚", "树木/树冠", "建筑立面"]
    _plot_cm(
        fig.add_subplot(gs[0, 0]),
        fg["gbdt_loso_metrics"]["confusion_matrix"],
        fg_cn,
        f"A. 动态前景 7 类 12-Fold LOSO 混淆矩阵 (Acc={fg['gbdt_loso_metrics']['accuracy']:.3f}, Macro-F1={fg['gbdt_loso_metrics']['macro_f1']:.3f})",
    )
    _plot_cm(
        fig.add_subplot(gs[0, 1]),
        st["gbdt_loso_metrics"]["confusion_matrix"],
        st_cn,
        f"B. 静态场景 7 类 7-Fold LOHO 混淆矩阵 (Acc={st['gbdt_loso_metrics']['accuracy']:.3f}, Macro-F1={st['gbdt_loso_metrics']['macro_f1']:.3f})",
    )

    # Panel C: Per-class F1 Rule vs GBDT
    ax3 = fig.add_subplot(gs[1, 0])
    keys_all = [("FG:" + n, fg["rule_baseline_metrics"]["per_class"][k]["f1"], fg["gbdt_loso_metrics"]["per_class"][k]["f1"]) for k, n in zip(FG_CLASS_NAMES, fg_cn)]
    keys_all += [("ST:" + n, st["rule_baseline_metrics"]["per_class"][k]["f1"], st["gbdt_loso_metrics"]["per_class"][k]["f1"]) for k, n in zip(STATIC_CLASS_NAMES, st_cn)]
    names_all = [a for a, _, _ in keys_all]
    f1_rule = [b for _, b, _ in keys_all]
    f1_gbdt = [c for _, _, c in keys_all]
    xi = np.arange(len(names_all))
    w = 0.38
    ax3.bar(xi - w / 2, f1_rule, width=w, color="#64748b", alpha=0.82, label="规则硬阈值基线 F1")
    ax3.bar(xi + w / 2, f1_gbdt, width=w, color="#22d3ee", edgecolor="#a5f3fc", label="纯 NumPy 轻量 GBDT (LOSO/LOHO) F1")
    ax3.axvline(6.5, color="#f59e0b", linestyle="--", lw=1.2)
    fg_gain_pts = float(fg.get("macro_f1_gain", 0.0)) * 100.0
    st_gain_pts = float(st.get("macro_f1_gain", 0.0)) * 100.0
    ax3.text(3.0, 1.03, f"动态前景 7 类 (+{fg_gain_pts:.1f} pts)", ha="center", fontsize=8.6, color="#fbbf24", fontweight="bold")
    ax3.text(10.0, 1.03, f"静态场景 7 类 (+{st_gain_pts:.1f} pts)", ha="center", fontsize=8.6, color="#fbbf24", fontweight="bold")
    ax3.set_xticks(xi)
    ax3.set_xticklabels(names_all, rotation=38, ha="right", fontsize=7.6)
    ax3.set_ylim(0, 1.13)
    _style_ax(ax3, "C. 规则基线 vs 纯 NumPy GBDT 全 14 类严格交叉验证 F1 对比 (PSEUDO_LABELED)", ylabel="F1 分数")
    ax3.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    # Panel D: Real 1125 S2 Mode M live semantic closed-loop BEV snapshot
    ax4 = fig.add_subplot(gs[1, 1])
    row_s2, fg_s2, bg_s2 = s2m_snap
    if len(bg_s2) > 0:
        ax4.scatter(bg_s2[:, 0], bg_s2[:, 1], s=1.2, c="#334155", alpha=0.30, label="静态地图背景 (Mode M)")
    if len(fg_s2) > 0:
        ax4.scatter(fg_s2[:, 0], fg_s2[:, 1], s=7.0, c="#94a3b8", alpha=0.55, label="动态前景窗点云")
    if row_s2.get("measured_segment_m"):
        ep = np.asarray(row_s2["measured_segment_m"], dtype=np.float64)
        p_wire = row_s2.get("semantic_p_thin_wire")
        lbl_w = f"thin_wire 实测 (p={p_wire:.2f}, {row_s2.get('semantic_smoothed_label')})" if p_wire is not None else "thin_wire 实测"
        ax4.plot(ep[:, 0], ep[:, 1], color="#22c55e", lw=3.6, zorder=6, label=lbl_w)
    for idx_h, hc in enumerate(row_s2.get("holder_candidates") or ()):
        cm = hc.get("centroid_m")
        if cm is not None:
            ax4.scatter([cm[0]], [cm[1]], s=95, c="#facc15", edgecolors="#0b1120", linewidths=1.2, zorder=7, label="wire_holder 持线人" if idx_h == 0 else None)
    ms_list2 = row_s2.get("forecast_multistep") or []
    ms_fc = {f"{float(item['horizon_s']):.1f}s": item for item in ms_list2 if isinstance(item, dict) and "horizon_s" in item}
    for hkey, col in [("0.5s", "#38bdf8"), ("1.0s", "#f43f5e")]:
        if hkey in ms_fc:
            ep_f = np.asarray(ms_fc[hkey]["endpoints_m"], dtype=np.float64)
            ax4.plot(ep_f[:, 0], ep_f[:, 1], color=col, lw=2.0, linestyle="--", zorder=5, label=f"IMM +{hkey} 预测")
    # Also draw tracked non-wire runners if any
    runners = row_s2.get("semantic_tracked_runners") or []
    for idx_r, rt in enumerate(runners):
        rc = rt.get("center_m")
        if rc is not None:
            ax4.scatter([rc[0]], [rc[1]], s=80, marker="^", c="#fb7185", edgecolors="#ffffff", lw=0.8, zorder=7, label="pedestrian_runner 独立跟踪" if idx_r == 0 else None)
    c_s2 = row_s2.get("center_m") or [50.0, 0.0, 1.5]
    ax4.set_xlim(c_s2[0] - 9.5, c_s2[0] + 9.5)
    ax4.set_ylim(c_s2[1] - 9.5, c_s2[1] + 9.5)
    ax4.set_aspect("equal", adjustable="box")
    _style_ax(
        ax4,
        f"D. 1125 S2 Mode M 在线语义×IMM 预测闭环俯视图 (f={row_s2['frame']}, r={row_s2.get('center_range_m', 0):.1f} m)",
        "X 前向距离 (m)", "Y 左向距离 (m)",
    )
    ax4.legend(loc="upper right", fontsize=7.7, framealpha=0.92)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 1125 Static Multiview Legacy Box vs Site-Independent Semantic + SE(2)
# ---------------------------------------------------------------------------
def render_fig4_static_multiview_se2(map_pts: np.ndarray, map_int: np.ndarray, metrics: dict, out_path: Path) -> None:
    smv_cfg, _ = load_smv_config()
    stride = max(1, len(map_pts) // 220_000)
    pts = np.asarray(map_pts[::stride], dtype=np.float64)
    inten = np.asarray(map_int[::stride], dtype=np.float32)

    cls_leg, sum_leg = classify_playground_structures(pts, inten, smv_cfg, mode="legacy")
    cls_sem, sum_sem = classify_playground_structures_semantic(pts, inten, model_path=DEFAULT_MODELS_DIR / "static_gbdt_v1.npz")

    yaw = math.radians(113.0)
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([220.0, -135.0, 0.0])
    pts_rot = pts @ R.T + shift[None, :]
    cls_leg_r, sum_leg_r = classify_playground_structures(pts_rot, inten, smv_cfg, mode="legacy")
    cls_sem_r, sum_sem_r = classify_playground_structures_semantic(
        pts_rot, inten, model_path=DEFAULT_MODELS_DIR / "static_gbdt_v1.npz", sensor_origin_xy=(220.0, -135.0)
    )

    se2_info = metrics["static_multiview_comparison"]["se2_transform_test"]
    leg_drift = se2_info["legacy_hardcoded_max_class_fraction_drift"] * 100.0
    sem_drift = se2_info["semantic_site_independent_max_class_fraction_drift"] * 100.0

    # Consistent rich color palettes matching mesh_provenance_bev.png aesthetic
    leg_palette = {
        0: ("#2e7d47", "草坪内场 (硬编码框)"),
        1: ("#b94138", "跑道/地面"),
        2: ("#facc15", "球门候选"),
        3: ("#38bdf8", "周边围栏"),
        4: ("#f97316", "看台/雨棚"),
        5: ("#94a3b8", "远建筑/高物 (含树木混分)"),
    }
    sem_palette = {
        0: ("#2e7d47", "grass_infield (草坪)"),
        1: ("#b94138", "track_apron (跑道/边场)"),
        2: ("#facc15", "goal_structure (球门)"),
        3: ("#38bdf8", "perimeter_fence (围栏)"),
        4: ("#f97316", "stand_canopy (看台/雨棚)"),
        5: ("#10b981", "foliage_tree (独立树木/树冠)"),
        6: ("#cbd5e1", "building_facade (独立建筑立面)"),
        255: ("#475569", "UNKNOWN (低置信拒识)"),
    }

    fig = plt.figure(figsize=(16.5, 13.0), dpi=160)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.25, wspace=0.16, top=0.90, bottom=0.05, left=0.05, right=0.97)
    fig.suptitle(
        "1125 七朝向静态操场点云：旧版硬编码先验 vs M2 场地无关 7 类强语义 & SE(2) 不变性对照",
        fontsize=14, fontweight="bold", color="#f8fafc", y=0.965,
    )
    fig.text(
        0.5, 0.932,
        f"REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / 绝对精度 NOT_EVALUATED  |  SE(2) 旋转 +113° 平移 (+220, -135) m 最大类别漂移：旧版 {leg_drift:.2f}% → 新版 {sem_drift:.2f}%",
        ha="center", fontsize=10, color="#38bdf8",
    )

    def _scatter_bev(ax, p_xyz, cls_arr, palette, title, xlim, ylim, origin_xy):
        from matplotlib.lines import Line2D
        st_s = max(1, len(p_xyz) // 95_000)
        p_s = p_xyz[::st_s]
        c_s = cls_arr[::st_s]
        handles = []
        for cid, (hex_col, lbl) in palette.items():
            m = c_s == cid
            if not np.any(m):
                continue
            frac = float(np.mean(cls_arr == cid)) * 100.0
            ax.scatter(p_s[m, 0], p_s[m, 1], s=1.0, c=hex_col, alpha=0.82, rasterized=True)
            handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=hex_col, markersize=6.0, label=f"{lbl} ({frac:.1f}%)"))
        ax.scatter([origin_xy[0]], [origin_xy[1]], s=95, marker="*", c="#ffffff", edgecolors="#0b1120", lw=0.9, zorder=8)
        handles.append(Line2D([0], [0], marker="*", color="none", markerfacecolor="#ffffff", markeredgecolor="#0b1120", markersize=9.0, label="雷达站位"))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        _style_ax(ax, title, "X (m)", "Y (m)")
        ax.legend(handles=handles, loc="upper right", fontsize=7.3, framealpha=0.92)

    # Display bounds in original frame & transformed frame
    orig_xlim, orig_ylim = (-25, 175), (-125, 95)
    # Transform corners to get clean tight viewport for rotated cloud
    cx_r, cy_r = float(np.median(pts_rot[:, 0])), float(np.median(pts_rot[:, 1]))
    rot_xlim, rot_ylim = (cx_r - 115, cx_r + 115), (cy_r - 110, cy_r + 110)

    _scatter_bev(
        fig.add_subplot(gs[0, 0]), pts, cls_leg, leg_palette,
        "A. 原坐标系 — 旧版硬编码操场盒 (legacy 6类)", orig_xlim, orig_ylim, (0.0, 0.0),
    )
    _scatter_bev(
        fig.add_subplot(gs[0, 1]), pts, cls_sem, sem_palette,
        f"B. 原坐标系 — 新版场地无关 30D+GBDT (semantic 7类, 推理 {sum_sem['gbdt_inference_ms']:.0f} ms)",
        orig_xlim, orig_ylim, (0.0, 0.0),
    )
    _scatter_bev(
        fig.add_subplot(gs[1, 0]), pts_rot, cls_leg_r, leg_palette,
        f"C. SE(2) 旋转+113°平移(+220,-135)m — 旧版硬编码盒崩溃 (最大漂移 {leg_drift:.2f}%)",
        rot_xlim, rot_ylim, (220.0, -135.0),
    )
    _scatter_bev(
        fig.add_subplot(gs[1, 1]), pts_rot, cls_sem_r, sem_palette,
        f"D. SE(2) 旋转+113°平移(+220,-135)m — 新版场地无关强语义稳健 (最大漂移 {sem_drift:.2f}%)",
        rot_xlim, rot_ylim, (220.0, -135.0),
    )

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((OUT_DIR / "metrics.json").read_text("utf-8"))
    loso = json.loads((OUT_DIR / "loso_semantics_report.json").read_text("utf-8"))
    cfg_on = load_playground_wire_config()

    print("[1/4] Decoding S1, S9, 1125 S2 & loading 1125 static map...", flush=True)
    s1116_dirs = sorted(p for p in (ROOT / "radar_capture_data/20261116").iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
    s1_frames = _decode_pcap_4d(s1116_dirs[0] / "raw/lidar.pcap")
    s9_frames = _decode_pcap_4d(s1116_dirs[8] / "raw/lidar.pcap")
    bg_s1 = [pts for fidx, _, pts, _ in s1_frames if fidx < 300]

    s1125_dirs = sorted(p for p in (ROOT / "radar_capture_data/1125").iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())[:3]
    s2_frames = _decode_pcap_4d(s1125_dirs[1] / "raw/lidar.pcap")
    d_map = np.load(ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz")
    fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
    map_pts, map_int = d_map["points"], d_map["intensity"]

    # Run S9 Mode A first (warms NumPy/SciPy caches) with foreground capture around f=260 for Fig 2
    eng_s9 = PlaygroundWireEngine(cfg_on)
    eng_s9.seed_external_background(bg_s1)
    s9_rows = []
    s9_fg_snap = None
    for fidx, ts, pts, off in s9_frames:
        r = eng_s9.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if r is not None:
            s9_rows.append(r)
            if r["frame"] == 260 and r["status"] == PLAYGROUND_STATUS_MEASURED:
                fg_c = np.vstack([s.xyz for s in list(eng_s9._buffer)[-5:] if len(s.xyz) > 0]) if eng_s9._buffer else np.empty((0, 3))
                s9_fg_snap = (r, fg_c)
    if s9_fg_snap is None:
        r_mid = [r for r in s9_rows if r["status"] == PLAYGROUND_STATUS_MEASURED][len(s9_rows) // 2]
        s9_fg_snap = (r_mid, np.empty((0, 3)))

    # Run 1125 S2 Mode B 50f for Fig 1 (warmed cache, excludes bootstrap-only frames from update P95)
    cfg_b50 = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=50))
    eng_b50 = PlaygroundWireEngine(cfg_b50)
    s2_b50_rows = [r for fidx, ts, pts, off in s2_frames if (r := eng_b50.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)) is not None]

    # Run 1125 S2 Mode M with foreground capture around f=175 for Fig 3
    smeta = fus_meta["sessions"]["往远处走"]
    R_ms = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
    eng_s2m = PlaygroundWireEngine(cfg_on)
    eng_s2m.seed_static_map_background(map_pts, R_map_from_sensor=R_ms, tripod_height_m=float(smeta["tripod_height_m"]), map_intensity=map_int)
    s2m_snap = None
    bg_leveled_sample = (map_pts[::80] - np.array([0.0, 0.0, float(smeta["tripod_height_m"])])) @ R_ms
    for fidx, ts, pts, off in s2_frames:
        r = eng_s2m.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if r is not None and r["frame"] == 175 and r["status"] == PLAYGROUND_STATUS_MEASURED:
            fg_c = np.vstack([s.xyz for s in list(eng_s2m._buffer)[-6:] if len(s.xyz) > 0]) if eng_s2m._buffer else np.empty((0, 3))
            bg_disp = bg_leveled_sample
            s2m_snap = (r, fg_c, bg_disp)
            break

    print("[2/4] Rendering Fig 1 (Overview & Latency Cure) and Fig 2 (M1 IMM & Catenary)...", flush=True)
    render_fig1_overview(metrics, s2_b50_rows, OUT_DIR / "v9_overview_gates_latency.png")
    render_fig2_m1_imm(metrics, s9_rows, s9_fg_snap, cfg_on, OUT_DIR / "v9_m1_imm_maneuver_and_s9.png")

    print("[3/4] Rendering Fig 3 (M2 LOSO & Semantic BEV)...", flush=True)
    assert s2m_snap is not None
    render_fig3_m2_semantics(loso, s2m_snap, OUT_DIR / "v9_m2_semantics_loso_and_scene.png")

    print("[4/4] Rendering Fig 4 (1125 Static Multiview Legacy vs Semantic SE(2))...", flush=True)
    render_fig4_static_multiview_se2(map_pts, map_int, metrics, OUT_DIR / "v9_m2_static_multiview_se2.png")

    print(f"[DONE] Rendered 4 v9 figures to {OUT_DIR} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
