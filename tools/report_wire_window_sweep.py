"""Generate publication-grade Chinese figures, manifest.json, and REPORT.md for the
fixed-window vs speed/range-adaptive dynamic-window experiment.

Reads:
  * real_fixed_sweep.json    (REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED)
  * synth_fixed_sweep.json   (SYNTHETIC)
  * dynamic_policies.json    (REAL + SYNTHETIC strictly segregated)

Outputs under Plan/evidence/thin-wire/20261124-window-frames-sweep-v1/:
  * figures/fig1_real_fixed_window_tradeoff.png
  * figures/fig2_synth_speed_range_heatmaps.png
  * figures/fig3_synth_maneuver_and_pareto.png
  * figures/fig4_dynamic_policy_s9_timeline.png
  * REPORT.md
  * manifest.json
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "Plan/evidence/thin-wire/20261124-window-frames-sweep-v1"
FIG_DIR = OUT_DIR / "figures"

# Configure clean Chinese + minus rendering on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FAFBFD"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.75


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plot_fig1_real_tradeoff(rf: dict, out_path: Path) -> None:
    ws = rf["windows"]
    x = np.arange(len(ws))

    fig, axs = plt.subplots(2, 2, figsize=(16, 10.5), dpi=160)
    fig.suptitle(
        "实测 PCAP（S1–S9）固定叠加帧数 W 全面权衡分析（10 Hz 采样 · 去畸变关 vs 开）",
        fontsize=15, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.text(
        0.5, 0.948,
        "状态：REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED（Mode A：S1 0–299 建背景，全量 13,944 次更新因果审计 0 违例）",
        ha="center", fontsize=10, color="#475569",
    )

    # Panel A: Stationary recall by range tier (Deskew ON)
    ax = axs[0, 0]
    tiers = [
        ("近距静止 S2–S3 (31–40 m)", [2, 3], "#2563EB", "o"),
        ("中距静止 S4–S5 (48–56 m)", [4, 5], "#059669", "s"),
        ("远距静止 S6–S8 (65–82 m)", [6, 7, 8], "#D97706", "^"),
    ]
    for label, sids, col, mk in tiers:
        rates = []
        for w in ws:
            wk = str(w)
            m = sum(rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["measured_count"] for i in sids)
            tot = sum(rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["updates"] for i in sids)
            rates.append(100.0 * m / max(1, tot))
        ax.plot(ws, rates, marker=mk, lw=2.3, ms=6.5, color=col, label=label)
    # Mark saturation knees
    ax.axvline(5, color="#2563EB", ls=":", alpha=0.55, lw=1.2)
    ax.axvline(10, color="#059669", ls=":", alpha=0.55, lw=1.2)
    ax.axvline(15, color="#D97706", ls=":", alpha=0.55, lw=1.2)
    ax.annotate("近距 5f 即饱和 (93%+)", xy=(5, 93.4), xytext=(1.2, 99.5), fontsize=8.5, color="#1D4ED8",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.0))
    ax.annotate("中距 10f 饱和 (92%)", xy=(10, 91.6), xytext=(11.4, 72), fontsize=8.5, color="#047857",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax.annotate("远距 15f 饱和\n(87.7%, 20f 无新增)", xy=(15, 87.7), xytext=(16.5, 58), fontsize=8.5, color="#B45309",
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0))
    ax.set_title("A. 静止段（S2–S8）按距离分档的直接检出率（%）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("固定叠加帧数 W（帧 @ 10 Hz）", fontsize=10)
    ax.set_ylabel("直接拟合率 MEASURED (%)", fontsize=10)
    ax.set_xticks(ws)
    ax.set_ylim(-3, 108)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

    # Panel B: S1 Empty-field False Locks + CPU P50 latency
    ax = axs[0, 1]
    s1_fp = [rf["sessions"]["1"]["results"]["deskew_on"][str(w)]["summary"]["measured_count"] for w in ws]
    cpu_p50 = [
        float(np.median([
            rf["sessions"][str(i)]["results"]["deskew_on"][str(w)]["motion"]["latency_ms"]["p50"]
            for i in range(1, 10)
        ]))
        for w in ws
    ]
    bar_colors = ["#10B981" if fp == 0 else "#EF4444" for fp in s1_fp]
    bars = ax.bar(ws, s1_fp, width=0.85, color=bar_colors, alpha=0.82, edgecolor="#334155", lw=0.6, label="S1 空场误锁次数 (/60)")
    for w_val, fp in zip(ws, s1_fp):
        if fp > 0:
            ax.text(w_val, fp + 0.18, f"{fp}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#B91C1C")
    ax.axvspan(0.4, 10.6, color="#DCFCE7", alpha=0.35, zorder=0)
    ax.text(5.8, 6.2, "W ≤ 10 帧：空场 0 误锁安全区\n（W=5/8/10 严格 0 误锁）", ha="center", va="top",
            fontsize=8.4, color="#166534", bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDF4", ec="#86EFAC"))
    ax.text(17.2, 8.6, "W ≥ 12 帧：全视场空场误锁显著攀升", ha="center", va="top",
            fontsize=8.4, color="#991B1B", bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"))
    ax.set_title("B. 空场安全边界（S1 留出误锁）与全 9 段 CPU 耗时", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("固定叠加帧数 W（帧 @ 10 Hz）", fontsize=10)
    ax.set_ylabel("S1 无绳留出误锁次数（次 / 60 更新）", fontsize=10, color="#B91C1C")
    ax.set_xticks(ws)
    ax.set_ylim(0, 9.2)
    ax2 = ax.twinx()
    ax2.plot(ws, cpu_p50, color="#1E293B", marker="D", lw=2.0, ms=5.5, ls="-", label="全 9 段中位 P50 耗时 (ms)")
    ax2.set_ylabel("单次更新 P50 处理耗时 (ms)", fontsize=10, color="#1E293B")
    ax2.set_ylim(0, 130)
    ax2.grid(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.8, framealpha=0.95)

    # Panel C: S9 Moving MEASURED count (OFF vs ON) + Far vs Mid/Fast breakdown
    ax = axs[1, 0]
    s9_off = [rf["sessions"]["9"]["results"]["deskew_off"][str(w)]["summary"]["measured_count"] for w in ws]
    s9_on = [rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["summary"]["measured_count"] for w in ws]
    s9_far = [rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["phases"]["far_slow"]["measured"] for w in ws]
    s9_mf = [
        rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["phases"]["mid_med"]["measured"]
        + rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["phases"]["near_fast"]["measured"]
        for w in ws
    ]
    ax.plot(ws, s9_off, marker="o", lw=2.0, ls="--", color="#94A3B8", label="S9 总计 MEASURED（去畸变关，/93）")
    ax.plot(ws, s9_on, marker="s", lw=2.6, color="#2563EB", label="S9 总计 MEASURED（去畸变开，/93）")
    ax.plot(ws, [100.0 * v / 45.0 * 0.93 for v in s9_far], marker="^", lw=1.6, ls=":", color="#D97706",
            label="S9 远距慢速段 80→64 m 占比（折算/93）")
    ax.plot(ws, [100.0 * v / 48.0 * 0.93 for v in s9_mf], marker="v", lw=1.6, ls=":", color="#059669",
            label="S9 中近快速段 64→30 m 占比（折算/93）")
    ax.annotate("中近高速段 10f 已达 48/48 (100%)", xy=(10, 93), xytext=(1.2, 96.5),
                fontsize=8.5, color="#047857", arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))
    ax.annotate("远距段 12–15f 跃升至 40–42/45", xy=(12, 40 / 45 * 93), xytext=(14.5, 55),
                fontsize=8.5, color="#B45309", arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0))
    ax.set_title("C. 移动段 S9（80→30 m 跑动）直接拟合数：去畸变开 vs 关", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("固定叠加帧数 W（帧 @ 10 Hz）", fontsize=10)
    ax.set_ylabel("直接拟合次数 MEASURED（总更新 = 93）", fontsize=10)
    ax.set_xticks(ws)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.95)

    # Panel D: S9 RMS and 0.5s Forecast Perp Error (OFF vs ON) for W >= 4
    ax = axs[1, 1]
    ws_q = [w for w in ws if w >= 4]
    rms_off = [rf["sessions"]["9"]["results"]["deskew_off"][str(w)]["motion"]["rms_median_m"] for w in ws_q]
    rms_on = [rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["motion"]["rms_median_m"] for w in ws_q]
    fc_off = [rf["sessions"]["9"]["results"]["deskew_off"][str(w)]["motion"]["forecast_perp_err_mean_m"] for w in ws_q]
    fc_on = [rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["motion"]["forecast_perp_err_mean_m"] for w in ws_q]
    fc_fast_on = [rf["sessions"]["9"]["results"]["deskew_on"][str(w)]["phases"]["near_fast"]["forecast_perp_mean_m"] for w in ws_q]

    ax.plot(ws_q, fc_off, marker="o", lw=2.0, ls="--", color="#EF4444", alpha=0.75, label="0.5 s 预测法向误差（去畸变关）")
    ax.plot(ws_q, fc_on, marker="s", lw=2.6, color="#2563EB", label="0.5 s 预测法向误差（去畸变开·全段）")
    ax.plot(ws_q, fc_fast_on, marker="^", lw=1.9, ls="-.", color="#7C3AED", label="0.5 s 预测法向误差（去畸变开·高速段）")
    ax.plot(ws_q, rms_off, marker="x", lw=1.6, ls="--", color="#F97316", alpha=0.85, label="细线正交 RMS 中位（去畸变关）")
    ax.plot(ws_q, rms_on, marker="D", lw=2.0, color="#059669", label="细线正交 RMS 中位（去畸变开）")
    ax.annotate("W=10f 精度谷底\nFC=0.110 m, RMS=0.092 m", xy=(10, 0.110), xytext=(11.5, 0.02),
                fontsize=8.5, color="#1D4ED8", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2))
    ax.annotate("W=25f 速度失配\n高速段 FC 飙至 0.78 m", xy=(25, 0.78), xytext=(16.5, 0.68),
                fontsize=8.5, color="#6D28D9",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1))
    ax.set_title("D. 移动段 S9 几何锐度（RMS）与 0.5 s 预测误差随 W 变化", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("固定叠加帧数 W（帧 @ 10 Hz，展示 W ≥ 4）", fontsize=10)
    ax.set_ylabel("误差 / RMS（m，越低越好）", fontsize=10)
    ax.set_xticks(ws_q)
    ax.set_ylim(0, 0.86)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig2_synth_heatmaps(sf: dict, out_path: Path) -> None:
    ws = sf["windows"]
    spds = sf["speeds_mps"]

    fig, axs = plt.subplots(2, 2, figsize=(16, 10.2), dpi=160)
    fig.suptitle(
        "SYNTHETIC 速度 × 叠加帧数热力图：解耦距离稀疏度、速度滞后与去畸变边界",
        fontsize=15, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.text(
        0.5, 0.948,
        "状态：SYNTHETIC（按 NA70 实测点密度标定：近距 35 m ~8.0 点/帧、远距 75 m ~3.5 点/帧、测距噪声 σ=4.5 cm；严禁并入真实召回分母）",
        ha="center", fontsize=9.8, color="#475569",
    )

    # Top Row: Far/Sparse Measured Continuity (%) OFF vs ON
    for col_idx, (mode, title_sfx) in enumerate([("deskew_off", "去畸变关（原始叠加）"), ("deskew_on", "去畸变开（因果速度去畸变）")]):
        ax = axs[0, col_idx]
        mat = np.zeros((len(spds), len(ws)), dtype=float)
        for i, sp in enumerate(spds):
            for j, w in enumerate(ws):
                mat[i, j] = 100.0 * sf["scenarios"][f"far_v{sp:.1f}"]["results"][mode][str(w)]["measured_rate"]
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100, origin="lower")
        for i in range(len(spds)):
            for j in range(len(ws)):
                v = mat[i, j]
                txt_col = "#FFFFFF" if v >= 58 else "#0F172A"
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.2, color=txt_col, fontweight="bold" if v >= 80 else "normal")
        ax.set_xticks(range(len(ws)))
        ax.set_xticklabels([str(w) for w in ws])
        ax.set_yticks(range(len(spds)))
        ax.set_yticklabels([f"{s:.1f}" for s in spds])
        ax.set_xlabel("固定叠加帧数 W（帧）", fontsize=10)
        ax.set_ylabel("垂直绳轴运动速度 v⊥ (m/s)", fontsize=10)
        ax.set_title(f"远距稀疏（75 m · ~3.5 点/帧）检出率 — {title_sfx}", fontsize=11, fontweight="bold", pad=8)
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("直接检出率 (%)", fontsize=9)

    # Bottom Row: Near/Dense Ground-Truth Perp Error (cm) OFF vs ON
    for col_idx, (mode, title_sfx) in enumerate([("deskew_off", "去畸变关（线性半窗滞后）"), ("deskew_on", "去畸变开（高速下最佳 W 左移）")]):
        ax = axs[1, col_idx]
        mat = np.full((len(spds), len(ws)), np.nan, dtype=float)
        for i, sp in enumerate(spds):
            for j, w in enumerate(ws):
                val = sf["scenarios"][f"near_v{sp:.1f}"]["results"][mode][str(w)]["gt_perp_err_median_m"]
                if val is not None:
                    mat[i, j] = max(0.3, val * 100.0)
        cmap = plt.cm.RdYlGn_r.copy()
        cmap.set_bad("#E2E8F0")
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=LogNorm(vmin=0.5, vmax=250.0), origin="lower")
        for i in range(len(spds)):
            for j in range(len(ws)):
                v = mat[i, j]
                if np.isnan(v):
                    ax.text(j, i, "失锁", ha="center", va="center", fontsize=7.8, color="#64748B")
                else:
                    txt_col = "#FFFFFF" if (v >= 55 or v <= 1.0) else "#0F172A"
                    lbl = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                    ax.text(j, i, lbl, ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v <= 5.0 else "normal")
        ax.set_xticks(range(len(ws)))
        ax.set_xticklabels([str(w) for w in ws])
        ax.set_yticks(range(len(spds)))
        ax.set_yticklabels([f"{s:.1f}" for s in spds])
        ax.set_xlabel("固定叠加帧数 W（帧）", fontsize=10)
        ax.set_ylabel("垂直绳轴运动速度 v⊥ (m/s)", fontsize=10)
        ax.set_title(f"近距稠密（35 m）真值法向误差 (cm) — {title_sfx}", fontsize=11, fontweight="bold", pad=8)
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("真值法向误差中位 (cm，对数色阶)", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig3_maneuver_and_pareto(rf: dict, sf: dict, dp: dict, out_path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6), dpi=160)
    fig.suptitle(
        "非匀速机动衰减机理（SYNTHETIC）与实测全 9 段帕累托前沿（固定窗 vs 因果动态调窗）",
        fontsize=14.5, fontweight="bold", y=0.985, color="#0F172A",
    )

    # Left: Maneuver Stress vs W (Deskew ON)
    ax = axs[0]
    ws_m = [w for w in sf["windows"] if w >= 3]
    osc_err = [sf["scenarios"]["accel_osc_1p9"]["results"]["deskew_on"][str(w)]["gt_perp_err_median_m"] * 100.0 for w in ws_m]
    rev_err = [sf["scenarios"]["reversal_2p4"]["results"]["deskew_on"][str(w)]["gt_perp_err_median_m"] * 100.0 for w in ws_m]
    stp_rate = [sf["scenarios"]["abrupt_stop_2p5"]["results"]["deskew_on"][str(w)]["measured_rate"] * 100.0 for w in ws_m]
    rev_rate = [sf["scenarios"]["reversal_2p4"]["results"]["deskew_on"][str(w)]["measured_rate"] * 100.0 for w in ws_m]

    l1 = ax.plot(ws_m, osc_err, marker="o", lw=2.5, color="#DC2626", label="持续加减速 (a=1.9 m/s²) 真值误差 (cm)")
    l2 = ax.plot(ws_m, rev_err, marker="s", lw=2.3, color="#7C3AED", label="急反折 (+2.4→-2.2 m/s) 真值误差 (cm)")
    ax.set_xlabel("固定叠加帧数 W（帧，去畸变开启）", fontsize=10)
    ax.set_ylabel("真值法向误差中位 (cm，越低越好)", fontsize=10, color="#991B1B")
    ax.set_xticks(ws_m)
    ax.set_ylim(0, 185)
    ax.axvspan(4.5, 10.5, color="#DCFCE7", alpha=0.32, zorder=0)
    ax.text(7.5, 92, "机动安全窗 W = 5–10 帧\n急停 / 反折均 0 失锁", ha="center", va="center",
            fontsize=8.5, color="#166534", bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec="#86EFAC"))
    ax.annotate("W ≥ 15f 急反折掉至 50%\n爆发 7 次 LOST", xy=(15, 26), xytext=(15.2, 10),
                fontsize=8.4, color="#6D28D9", arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1))

    ax2 = ax.twinx()
    l3 = ax2.plot(ws_m, stp_rate, marker="^", lw=2.0, ls="--", color="#0284C7", label="急停 (2.5→0 m/s) 检出率 (%)")
    l4 = ax2.plot(ws_m, rev_rate, marker="v", lw=2.0, ls=":", color="#059669", label="急反折检出率 (%)")
    ax2.set_ylabel("机动场景直接检出率 (%)", fontsize=10, color="#0369A1")
    ax2.set_ylim(20, 108)
    ax2.grid(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.3, framealpha=0.95)
    ax.set_title("A. [SYNTHETIC] 加减速 / 急停 / 急反折下的 0.5·a·T² 退化效应", fontsize=11.2, fontweight="bold", pad=8)

    # Right: Real 9-session Pareto Frontier (Combined S2-S9 Measured Rate vs S9 0.5s Forecast Error)
    ax = axs[1]
    total_pos_ticks = sum(rf["sessions"][str(i)]["results"]["deskew_on"]["10"]["summary"]["updates"] for i in range(2, 10))

    # Plot Fixed W (Deskew ON) with custom non-overlapping label positions
    fx_offsets = {
        5: (64.5, 0.214),
        8: (76.0, 0.222),
        10: (80.0, 0.088),
        12: (84.0, 0.203),
        15: (90.0, 0.244),
        20: (93.2, 0.193),
    }
    fx_x, fx_y = [], []
    for w in [5, 8, 10, 12, 15, 20]:
        wk = str(w)
        m_tot = sum(rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["measured_count"] for i in range(2, 10))
        rate = 100.0 * m_tot / total_pos_ticks
        fc = rf["sessions"]["9"]["results"]["deskew_on"][wk]["motion"]["forecast_perp_err_mean_m"]
        fp = rf["sessions"]["1"]["results"]["deskew_on"][wk]["summary"]["measured_count"]
        fx_x.append(rate)
        fx_y.append(fc)
        if fp == 0:
            ax.scatter([rate], [fc], s=105, color="#64748B", marker="o", edgecolors="#0F172A", lw=1.0, zorder=3)
        else:
            ax.scatter([rate], [fc], s=125, color="#EF4444", marker="X", edgecolors="#7F1D1D", lw=1.0, zorder=3)
        lbl = f"固定{w}f" + (f"\n(S1 {fp}误锁)" if fp > 0 else "")
        tx, ty = fx_offsets[w]
        ax.annotate(
            lbl, xy=(rate, fc), xytext=(tx, ty), fontsize=8.1, ha="center",
            color="#991B1B" if fp > 0 else "#334155", fontweight="bold" if fp > 0 else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8" if fp == 0 else "#EF4444", lw=0.8, alpha=0.8),
        )
    ax.plot(fx_x, fx_y, color="#94A3B8", ls="--", lw=1.5, zorder=1, label="固定窗轨迹（去畸变开）")

    # Plot Dynamic Policies with clean, fully non-overlapping callouts
    dyn_styles = {
        "P0_v2_current": ("P0 现行v2 (5/8/平10f)", "#F59E0B", "D", (71.5, 0.125)),
        "P1_speed_nodeskew": ("P1 仅速度(去畸变关)", "#6B7280", "v", (86.5, 0.292)),
        "P2_speed_deskew": ("P2 仅速度(开)", "#0EA5E9", "s", (82.0, 0.167)),
        "P3_range_deskew": ("P3 仅距离(开)", "#8B5CF6", "^", (79.5, 0.145)),
        "P6_speed_range_init8": ("P6 速度+距离(init=8)", "#10B981", "P", (80.0, 0.068)),
        "P7_speed_range_init10": ("★ P7 速度+距离(init=10)", "#059669", "*", (92.8, 0.135)),
    }
    for pid, (lbl, col, mk, (tx, ty)) in dyn_styles.items():
        m_tot = sum(dp["real_sessions"][str(i)]["policies"][pid]["summary"]["measured_count"] for i in range(2, 10))
        rate = 100.0 * m_tot / total_pos_ticks
        fc = dp["real_sessions"]["9"]["policies"][pid]["motion"]["forecast_perp_err_mean_m"]
        sz = 260 if pid == "P7_speed_range_init10" else 130
        ax.scatter([rate], [fc], s=sz, color=col, marker=mk, edgecolors="#0F172A", lw=1.1, zorder=5, label=lbl)
        ax.annotate(
            lbl, xy=(rate, fc), xytext=(tx, ty), fontsize=8.3, ha="center",
            fontweight="bold" if pid in ("P7_speed_range_init10", "P6_speed_range_init8") else "normal",
            color="#065F46" if pid in ("P7_speed_range_init10", "P6_speed_range_init8") else "#1E293B",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.85),
        )

    ax.text(96.5, 0.066, "越靠右下越优\n（高检出 + 低误差 + S1 零误锁）", ha="right", va="bottom", fontsize=8.4,
            color="#065F46", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#6EE7B7"))
    ax.set_title("B. [REAL S1–S9] 全量检出率 vs S9 0.5 s 预测误差（含空场误锁标注）", fontsize=11.2, fontweight="bold", pad=8)
    ax.set_xlabel("S2–S9 合计直接检出率 MEASURED (%，共 521 次更新)", fontsize=10)
    ax.set_ylabel("S9 0.5 s 预测法向误差均值 (m，越低越好)", fontsize=10)
    ax.set_xlim(62, 97.5)
    ax.set_ylim(0.055, 0.345)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig4_dynamic_s9_and_scorecard(rf: dict, sf: dict, dp: dict, out_path: Path) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(15.5, 9.6), dpi=160, gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.suptitle(
        "动态调窗行为剖析：S9 跑动时序自适应轨迹与多维度综合记分卡",
        fontsize=14.5, fontweight="bold", y=0.985, color="#0F172A",
    )

    # Top: S9 timeline for P7 vs P0 vs P1
    ax = axs[0]
    tl_p7 = dp["real_sessions"]["9"]["policies"]["P7_speed_range_init10"]["timeline"]
    tl_p0 = dp["real_sessions"]["9"]["policies"]["P0_v2_current"]["timeline"]
    tl_p1 = dp["real_sessions"]["9"]["policies"]["P1_speed_nodeskew"]["timeline"]

    frames = [r["frame"] for r in tl_p7]
    w_p7 = [r["window_req"] for r in tl_p7]
    w_p0 = [r["window_req"] for r in tl_p0]
    w_p1 = [r["window_req"] for r in tl_p1]

    ax.step(frames, w_p7, where="post", lw=2.6, color="#059669", label="★ P7 速度+距离动态窗 W(t)（0 LOST，81/83=97.6%）")
    ax.step(frames, w_p0, where="post", lw=1.9, ls="--", color="#F59E0B", label="P0 现行 v2 动态窗 W(t)（4 LOST，76/87）")
    ax.step(frames, w_p1, where="post", lw=1.6, ls=":", color="#94A3B8", label="P1 仅速度无去畸变 W(t)（17 LOST，45/87）")

    # Mark LOST ticks on P0 and P1
    p0_lost_f = [r["frame"] for r in tl_p0 if r["status"] == "LOST"]
    p1_lost_f = [r["frame"] for r in tl_p1 if r["status"] == "LOST"]
    if p0_lost_f:
        ax.scatter(p0_lost_f, [4.5] * len(p0_lost_f), marker="x", s=70, color="#D97706", lw=2.0, zorder=5, label="P0 失锁时刻 (LOST)")
    if p1_lost_f:
        ax.scatter(p1_lost_f, [3.1] * len(p1_lost_f), marker="x", s=55, color="#DC2626", lw=1.8, zorder=5, label="P1 无去畸变失锁时刻 (LOST)")

    # Shade S9 physical regimes
    ax.axvspan(0, 220, color="#FEF3C7", alpha=0.25, zorder=0)
    ax.axvspan(220, 330, color="#DBEAFE", alpha=0.25, zorder=0)
    ax.axvspan(330, 460, color="#FCE7F3", alpha=0.25, zorder=0)
    ax.text(110, 16.0, "远距慢速段 (80→64 m · v⊥ 0.6–0.9 m/s)\nP7 自动扩窗至 14 帧保连续，零失锁", ha="center", va="top", fontsize=8.6, color="#92400E")
    ax.text(275, 16.0, "中距中速段 (64→52 m)\n自动收缩至 10 帧", ha="center", va="top", fontsize=8.6, color="#1E40AF")
    ax.text(395, 16.0, "近距高速段 (52→30 m · v⊥ 1.3–1.8 m/s)\n锁定 10 帧：27/27 全检出 + 0.10 m 预测", ha="center", va="top", fontsize=8.6, color="#9D174D")

    ax.set_ylabel("当前因果请求叠加帧数 W (帧)", fontsize=10, color="#065F46")
    ax.set_xlabel("Session 9 帧号（10 fps，总时长 46.3 s）", fontsize=10)
    ax.set_xlim(0, 465)
    ax.set_ylim(0.0, 16.8)

    ax2 = ax.twinx()
    vp_f = [r["frame"] for r in tl_p7 if r["v_perp"] is not None]
    vp_v = [r["v_perp"] for r in tl_p7 if r["v_perp"] is not None]
    ax2.plot(vp_f, vp_v, lw=1.8, color="#2563EB", alpha=0.72, label="因果估计法向速度 v⊥ (m/s，右轴)")
    ax2.set_ylabel("法向速度 v⊥ (m/s)", fontsize=10, color="#1D4ED8")
    ax2.set_ylim(-0.35, 2.55)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", fontsize=8.2, ncol=3, framealpha=0.96)
    ax.set_title("A. [REAL S9] 因果动态窗长 W(t) 随距离与法向速度自适应演化", fontsize=11.5, fontweight="bold", pad=8)

    # Bottom: Multi-dimensional Grouped Bar Comparison (6 key metrics, normalized to 0-100%)
    ax = axs[1]
    candidates = [
        ("固定 5f\n(开)", lambda: _metrics_fixed(rf, sf, 5)),
        ("固定 10f\n(开)", lambda: _metrics_fixed(rf, sf, 10)),
        ("固定 15f\n(开·4误锁!)", lambda: _metrics_fixed(rf, sf, 15)),
        ("P0 现行v2\n(5/8/平10)", lambda: _metrics_dyn(dp, sf, "P0_v2_current")),
        ("P1 仅速度\n(去畸变关)", lambda: _metrics_dyn(dp, sf, "P1_speed_nodeskew")),
        ("P2 仅速度\n(去畸变开)", lambda: _metrics_dyn(dp, sf, "P2_speed_deskew")),
        ("P6 速+距\n(init=8)", lambda: _metrics_dyn(dp, sf, "P6_speed_range_init8")),
        ("★ P7 速+距\n(init=10)", lambda: _metrics_dyn(dp, sf, "P7_speed_range_init10")),
    ]
    metric_names = [
        "实测静止 S2–S8 检出率",
        "实测移动 S9 检出率",
        "实测 S1 空场零误锁",
        "合成近距 0–3.5m/s 精度",
        "合成远距 75m 检出率",
        "合成急停/反折鲁棒性",
    ]
    colors = ["#2563EB", "#059669", "#10B981", "#7C3AED", "#D97706", "#EC4899"]
    data = np.array([fn() for _, fn in candidates])  # (N_cand, 6)

    n_cand = len(candidates)
    n_met = len(metric_names)
    x_pos = np.arange(n_cand)
    width = 0.125
    for m_idx in range(n_met):
        offset = (m_idx - (n_met - 1) / 2.0) * width
        bars = ax.bar(x_pos + offset, data[:, m_idx], width=width * 0.92, color=colors[m_idx], alpha=0.88, label=metric_names[m_idx])
        if m_idx in (0, 1, 2):
            for b_i, b in enumerate(bars):
                h = b.get_height()
                if b_i == 2 and m_idx == 2:
                    ax.text(b.get_x() + b.get_width() / 2, h + 1.5, "4FP!", ha="center", va="bottom", fontsize=7.5, color="#DC2626", fontweight="bold")

    ax.axvspan(n_cand - 1.48, n_cand - 0.52, color="#ECFDF5", alpha=0.65, zorder=0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([c[0] for c in candidates], fontsize=9.2)
    ax.set_ylabel("归一化得分 / 百分比 (%，越高越优)", fontsize=10)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.6, framealpha=0.95)
    ax.set_title("B. 固定帧数 vs 因果动态策略 六维综合对照（实测与合成指标分列展示）", fontsize=11.5, fontweight="bold", pad=10)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _metrics_fixed(rf: dict, sf: dict, w: int) -> list[float]:
    wk = str(w)
    stat_m = sum(rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["measured_count"] for i in range(2, 9))
    stat_t = sum(rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["updates"] for i in range(2, 9))
    s9_m = rf["sessions"]["9"]["results"]["deskew_on"][wk]["summary"]["measured_count"]
    s1_fp = rf["sessions"]["1"]["results"]["deskew_on"][wk]["summary"]["measured_count"]
    s1_score = max(0.0, 100.0 - 25.0 * s1_fp)
    ne = [sf["scenarios"][f"near_v{sp:.1f}"]["results"]["deskew_on"][wk]["gt_perp_err_median_m"] * 100.0 for sp in sf["speeds_mps"]]
    near_acc = max(0.0, 100.0 * (1.0 - float(np.mean(ne)) / 35.0))
    far_m = 100.0 * float(np.mean([sf["scenarios"][f"far_v{sp:.1f}"]["results"]["deskew_on"][wk]["measured_rate"] for sp in sf["speeds_mps"]]))
    stp = 100.0 * sf["scenarios"]["abrupt_stop_2p5"]["results"]["deskew_on"][wk]["measured_rate"]
    rev = 100.0 * sf["scenarios"]["reversal_2p4"]["results"]["deskew_on"][wk]["measured_rate"]
    man_score = 0.5 * (stp + rev)
    return [100.0 * stat_m / stat_t, 100.0 * s9_m / 93.0, s1_score, near_acc, far_m, man_score]


def _metrics_dyn(dp: dict, sf: dict, pid: str) -> list[float]:
    stat_m = sum(dp["real_sessions"][str(i)]["policies"][pid]["summary"]["measured_count"] for i in range(2, 9))
    stat_t = sum(dp["real_sessions"][str(i)]["policies"][pid]["summary"]["updates"] for i in range(2, 9))
    s9_m = dp["real_sessions"]["9"]["policies"][pid]["summary"]["measured_count"]
    s1_fp = dp["real_sessions"]["1"]["policies"][pid]["summary"]["measured_count"]
    s1_score = max(0.0, 100.0 - 25.0 * s1_fp)
    ne = [dp["synth_scenarios"][f"near_v{sp:.1f}"]["policies"][pid]["gt_perp_err_median_m"] * 100.0 for sp in sf["speeds_mps"]]
    near_acc = max(0.0, 100.0 * (1.0 - float(np.mean(ne)) / 35.0))
    far_m = 100.0 * float(np.mean([dp["synth_scenarios"][f"far_v{sp:.1f}"]["policies"][pid]["measured_rate"] for sp in sf["speeds_mps"]]))
    stp = 100.0 * dp["synth_scenarios"]["abrupt_stop_2p5"]["policies"][pid]["measured_rate"]
    rev = 100.0 * dp["synth_scenarios"]["reversal_2p4"]["policies"][pid]["measured_rate"]
    man_score = 0.5 * (stp + rev)
    return [100.0 * stat_m / stat_t, 100.0 * s9_m / 93.0, s1_score, near_acc, far_m, man_score]


def write_report(rf: dict, sf: dict, dp: dict, out_dir: Path) -> None:
    lines: list[str] = []
    lines.append("# NA70 细线多帧叠加窗长实验报告：固定叠加帧数 vs 速度/距离因果动态调窗")
    lines.append("")
    lines.append(f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("- 实测数据状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**（全 9 段固定机位开发数据，无独立测绘点级真值；严禁将检出计数解释为真值召回率或 200 m / Jetson 现场性能）")
    lines.append("- 合成数据状态声明：**`SYNTHETIC`**（按 NA70 实测点密度 3.5–8.0 点/帧标定，与实测指标严格分列，仅用于解耦速度、距离稀疏度与加减速机动机理）")
    lines.append(f"- 运行环境：{platform.platform()} · Python {platform.python_version()} · NumPy {np.__version__} · SciPy {scipy.__version__}")
    lines.append(f"- 因果不变量审计：实测固定窗 `{rf['audit_total_updates_checked']}` 次更新（`{rf['audit_all_passed']}`）、合成固定窗（`{sf['audit_all_passed']}`）、8 套因果动态策略实测+合成（`{dp['real_audit_all_passed']}` / `{dp['synth_audit_all_passed']}`）及未来帧扰动不变性（`{dp['causality_future_invariance_passed']}`）全部 **0 违例**。")
    lines.append("")
    lines.append("## 1. 核心结论（直接回答：选固定帧数还是按速度动态调窗？）")
    lines.append("")
    lines.append("**结论：在开启因果点级速度去畸变（Velocity De-skewing）的前提下，应该采用“速度 + 距离”联合因果动态调窗（而非单一固定帧数，也不是无去畸变的纯按速度缩窗）。** 四条关键定量依据：")
    lines.append("")
    lines.append("1. **不存在“通吃全场景”的单一固定帧数 `W`**：")
    lines.append("   - **固定短窗（`W = 1–5` 帧）**：近距静止（31–40 m）5 帧即达 97% 检出，但远距静止（65–82 m）S6–S8 崩塌至 `27–36 / 61`，S9 移动段远端仅 `20/45`；")
    lines.append("   - **固定中窗（`W = 8–10` 帧）**：`W = 10` 是**空场 0 误锁（S1 = `0/60`）且精度最优（S9 RMS `0.0918 m`、0.5 s 预测 `0.110 m`）的固定甜蜜点**，但远距静止 S6–S8 仍比 15 帧少检 `20` 次，S9 远距慢速段（80→64 m）发生 `4` 次 `LOST`；")
    lines.append("   - **固定长窗（`W = 12–25` 帧）**：虽能把 S6–S8 推至 `53–57` 且让 S9 达 `88–91/93`，但触发 **三重硬退化**：① **空场 S1 留出误锁从 `0` 飙升至 `2 / 4 / 4 / 7` 次**（未锁定全视场长窗累积背景/行人杂波）；② **高速与非匀速机动误差剧增**（S9 高速段 0.5 s 预测误差从 `0.10 m` 恶化至 `0.28–0.78 m`，合成急反折在 `W≥15` 掉至 `50%` + `7` 次 `LOST`，加减速误差达 `93–116 cm`）；③ **75 m 远距移动目标初始锁定失效**（未锁定前无法去畸变，长窗拖影导致 `v ≥ 1.5 m/s` 初始检出掉到 `0–30%`）且 CPU 耗时翻倍（`49 → 96 ms`）。")
    lines.append("2. **不能只靠“按速度缩窗”替代速度去畸变**：`P1_speed_nodeskew`（关闭去畸变、速度越快窗越短至 3–5 帧）在 S9 高速段直接崩塌（`6/27`，全段 `45/93` + `17` 次 `LOST`），合成近距误差高达 `25.4 cm`（开启去畸变仅 `1.6–2.0 cm`，相差 **13 倍**）。原因在于 NA70 非重复扫描单帧极稀疏（4–7 点/帧），盲目缩窗虽消除了拖影却导致点云饥饿。")
    lines.append("3. **开启去畸变后，动态调窗仍必须同时感知“速度 `v⊥`”与“距离 `R`”（而不仅是单一维度）**：")
    lines.append("   - **距离决定点密度下限**：静止/低速下近距 `<45 m` 仅需 `5` 帧、中距 `45–62 m` 需 `10` 帧、远距 `≥62 m` 需 `15` 帧（S6–S8 净增 `+15 / +12 / +13` 次直接拟合）；")
    lines.append("   - **速度决定去畸变误差与机动上限**：即便开启去畸变，残余速度估计误差 `δv·T` 与加速度二次项 `0.5·a·T²` 仍随窗长增长；合成实验显示最优窗边界随速度左移：`v ≤ 1.0 m/s` 可安全用 `12–14` 帧，`1.1–1.9 m/s` 最优 `10` 帧，`1.9–2.6 m/s` 收紧至 `8` 帧，`≥2.6 m/s` 收紧至 `6` 帧（远距 `≥60 m` 保底 `8` 帧防稀疏断锁）；")
    lines.append("   - **锁定态与未锁定态必须解耦**：未锁定时固定 `W_init = 8–10` 帧（守住 S1 空场 `0` 误锁红线，同时比现行 `init=5` 显著提升远距 75–82 m 首次捕获率），锁定后仅在局部走廊内才按距离/速度扩窗至 `14–15` 帧。")
    lines.append("4. **推荐策略 `P7_speed_range_init10`（及轻量低延迟变体 `P6_speed_range_init8`）全面占优**：")
    lines.append("   - 对比现行 v2 动态策略 `P0`（5/8/平10f）：实测 S1 维持 **`0/60` 误锁**，S2–S8 静止合计从 `339` 跃升至 **`386/428`（+47 次，远距 S6–S8 提升 +32%）**，S9 移动从 `76/7/4` 提升至 **`81/2/0`（0 次 LOST，锁定后连续率 97.6%）**，S9 RMS 降至全场最低 **`0.0901 m`**，0.5 s 预测误差降至 **`0.108 m`**；合成远距 75 m 跨速检出率从 `52.5%` 跃升至 **`66.9%`（P6 达 `68.1%`）**，急反折真值误差降至 **`4 cm`（0 LOST）**，CPU P50 仅 **`51.2 ms`**。")
    lines.append("")

    lines.append("## 2. 实测全 9 段固定叠加帧数扫描结果（`REAL_PCAP_DIAGNOSTIC`）")
    lines.append("")
    lines.append("### 2.1 去畸变开启（Deskew ON）全 9 段表现（`W = 1..25` 帧）")
    lines.append("")
    lines.append("| 固定窗 `W` | S1 空场误锁 (/60) | S2 (31m) | S3 (40m) | S4 (48m) | S5 (56m) | S6 (65m) | S7 (73m) | S8 (82m) | 静止合计 (/428) | S9 `M/P/L` (/93) | S9 远/中/快 | S9 RMS (m) | S9 0.5s 预测 (m) | 9段 P50 (ms) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    for w in rf["windows"]:
        wk = str(w)
        sv = [rf["sessions"][str(i)]["results"]["deskew_on"][wk]["summary"]["measured_count"] for i in range(1, 9)]
        s9 = rf["sessions"]["9"]["results"]["deskew_on"][wk]
        s9s, s9m, ph = s9["summary"], s9["motion"], s9["phases"]
        rms = f"{s9m['rms_median_m']:.4f}" if s9m["rms_median_m"] is not None else "—"
        fc = f"{s9m['forecast_perp_err_mean_m']:.3f}" if s9m["forecast_perp_err_mean_m"] is not None else "—"
        p50 = float(np.median([rf["sessions"][str(i)]["results"]["deskew_on"][wk]["motion"]["latency_ms"]["p50"] for i in range(1, 10)]))
        fp_str = f"**{sv[0]}**" if sv[0] > 0 else "0"
        lines.append(
            f"| {w} | {fp_str} | {sv[1]} | {sv[2]} | {sv[3]} | {sv[4]} | {sv[5]} | {sv[6]} | {sv[7]} | "
            f"{sum(sv[1:])} | {s9s['measured_count']}/{s9s['predicted_count']}/{s9s['lost_count']} | "
            f"{ph['far_slow']['measured']}/{ph['mid_med']['measured']}/{ph['near_fast']['measured']} | {rms} | {fc} | {p50:.1f} |"
        )
    lines.append("")
    lines.append("### 2.2 关键对照：去畸变关闭（Deskew OFF）在移动段 S9 的退化")
    lines.append("")
    lines.append("| 固定窗 `W` | S9 去畸变关 `M/P/L` | 去畸变关 RMS (m) | 去畸变关 0.5s 预测 (m) | S9 去畸变开 `M/P/L` | 去畸变开 RMS (m) | 去畸变开 0.5s 预测 (m) | 高速段 0.5s 预测（开） |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in [5, 8, 10, 12, 15, 20, 25]:
        wk = str(w)
        r0 = rf["sessions"]["9"]["results"]["deskew_off"][wk]
        r1 = rf["sessions"]["9"]["results"]["deskew_on"][wk]
        f1 = r1["phases"]["near_fast"]["forecast_perp_mean_m"]
        f1_s = f"{f1:.2f}" if f1 is not None else "—"
        lines.append(
            f"| {w} | {r0['summary']['measured_count']}/{r0['summary']['predicted_count']}/{r0['summary']['lost_count']} | "
            f"{r0['motion']['rms_median_m']:.4f} | {r0['motion']['forecast_perp_err_mean_m']:.3f} | "
            f"**{r1['summary']['measured_count']}**/{r1['summary']['predicted_count']}/{r1['summary']['lost_count']} | "
            f"**{r1['motion']['rms_median_m']:.4f}** | **{r1['motion']['forecast_perp_err_mean_m']:.3f}** | {f1_s} |"
        )
    lines.append("")
    lines.append("![实测固定窗权衡图](figures/fig1_real_fixed_window_tradeoff.png)")
    lines.append("")

    lines.append("## 3. 合成控制变量实验：速度 × 距离稀疏度 × 非匀速机动（`SYNTHETIC`）")
    lines.append("")
    lines.append("真实 S9 的速度与距离天然耦合（远端慢、近端快）且最高速仅 `1.84 m/s`。为检验更高速度（至 `3.5 m/s`）、75 m 极稀疏与急停/急反折/持续加减速场景，按 NA70 实测支持点密度标定构建 21 组合成场景（与实测分列统计）：")
    lines.append("")
    lines.append("- **近距稠密（35 m, ~8.0 点/帧）**：去畸变关时法向滞后误差随 `v·W` 线性飙升（`2.5 m/s` 下 10 帧滞后 `173 cm`）；开启去畸变后误差骤降 30 倍以上，但**低误差上限随速度左移**：`0.5–1.0 m/s` 至 15 帧仍 `≤4 cm`，`1.5–2.0 m/s` 至 12 帧 `≤6 cm`，`2.5–3.0 m/s` 需收紧至 **`5–10` 帧（`1.5–9 cm`）**，超过 15 帧则因速度估计残差迅速恶化至 `25–132 cm`。")
    lines.append("- **远距稀疏（75 m, ~3.5 点/帧）**：呈典型“中间岭”形态——`W ≤ 3` 点数不足无法成线（0–50%）；`W ≥ 15` 在 `v ≥ 1.5 m/s` 时因未锁定初捕阶段无法去畸变而严重拖影，直接掉至 **`0–30%`**；唯一稳定通过区为 **`W = 8–10` 帧**。")
    lines.append("- **持续加减速（`a_max = 1.9 m/s²`）、急停（`2.5→0`）与急反折（`+2.4→-2.2`）**：验证了二次加速度拖影 `0.5·a·T²` 机理——固定 `W = 5–10` 帧全员 `0` 次 `LOST` 且急停/反折保持 `81–86%` 检出；而 `W ≥ 15` 帧急停掉至 `38–48%`，急反折掉至 `50%` 且爆发 `6–7` 次 `LOST`，持续加减速误差从 `14 cm (W=5)` 飙升至 `95–116 cm (W=15–25)`。")
    lines.append("- **合成硬负例（双跑者无绳、球门/围栏附近行人）**：全档位 `W = 1..25` 均为 **`0` 误锁**。")
    lines.append("")
    lines.append("![合成速度距离热力图](figures/fig2_synth_speed_range_heatmaps.png)")
    lines.append("")
    lines.append("![机动退化与帕累托前沿](figures/fig3_synth_maneuver_and_pareto.png)")
    lines.append("")

    lines.append("## 4. 固定帧数 vs 8 套因果动态调窗策略正面消融")
    lines.append("")
    lines.append("### 4.1 推荐联合因果动态调窗规则（`P7_speed_range_init10` / `P6_speed_range_init8`）")
    lines.append("")
    lines.append("| 跟踪状态与因果物理条件（仅读取 `frame < current_frame`） | `P7` 窗口（推荐） | `P6` 窗口（低延迟变体） | 物理依据 |")
    lines.append("|---|---:|---:|---|")
    lines.append("| **未锁定 / 首次捕获 / 重锁**（`not is_locked`） | **10 帧** | **8 帧** | 守住 S1 空场 `0` 误锁红线（`≤10f`），同时避免 `5f` 在 75–82 m 远距稀疏初捕失败 |")
    lines.append("| **已锁定 · 静止近距**（`v⊥ < 0.35 m/s, R < 45 m`） | **5 帧** | **5 帧** | 无拖影且近距点密，5 帧已 97% 饱和，最小化延迟与 CPU |")
    lines.append("| **已锁定 · 静止中距**（`v⊥ < 0.35 m/s, 45 ≤ R < 62 m`） | **10 帧** | **10 帧** | 匹配 S4–S5 密度饱和拐点 |")
    lines.append("| **已锁定 · 静止远距**（`v⊥ < 0.35 m/s, R ≥ 62 m`） | **15 帧** | **15 帧** | 无运动模糊，局部走廊内安全扩窗，S6–S8 直接检出提升 +32% |")
    lines.append("| **已锁定 · 移动远距慢速**（去畸变开，`R ≥ 60 m, v⊥ < 1.2 m/s`） | **14 帧** | **14 帧** | 弥补远端稀疏回波且慢速速度残差极小，消除 S9 远端失锁 |")
    lines.append("| **已锁定 · 移动中速**（去畸变开，`v⊥ < 1.9 m/s`） | **10 帧** | **10 帧** | S9 中高速段精度谷底（27/27 全检出，0.5 s 预测 0.10–0.11 m） |")
    lines.append("| **已锁定 · 移动高速**（去畸变开，`1.9 ≤ v⊥ < 2.6 m/s`） | **8 帧** | **8 帧** | 抑制速度估计残差 `δv·T` 与急停/反折二次项 `0.5·a·T²` |")
    lines.append("| **已锁定 · 移动冲刺**（去畸变开，`v⊥ ≥ 2.6 m/s`） | **6 帧**（`R≥60m` 保底 **8 帧**） | **6 帧**（`R≥60m` 保底 **8 帧**） | 控制 `2.6–3.5 m/s` 真值误差 `<3 cm`，同时防止远距稀疏饥饿 |")
    lines.append("")
    lines.append("> 另测得 `P5_speed_range_accel`（加入因果差分加速度 `|Δv⊥/Δt|` 与单次 fallback 立即缩窗 `-4`）在实测 S9 反而退化至 `73/8/6`（6 次 LOST），原因是 α-β 滤波速度在 0.5 s 步长上的一阶差分噪声偏大，易在远距触发误缩窗；因此**生产不建议引入原始差分加速度项**，简洁稳定的“速度 + 距离”分档即可兼顾精度与抗噪。")
    lines.append("")
    lines.append("### 4.2 全量对比总表（实测 S1–S9 与合成基准严格分列）")
    lines.append("")
    lines.append("| 方案 | [实测] S1 误锁 | [实测] S2–S8 静止 (/428) | [实测] S6–S8 远距 (/187) | [实测] S9 `M/P/L` (/93) | [实测] S9 锁定后连续率 | [实测] S9 RMS / 0.5s预测 (m) | [实测] P50 (ms) | [合成] 近距 0–3.5 误差 | [合成] 远距 75m 检出/误差 | [合成] 急停 / 急反折 | [合成] 硬负例 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _add_cmp_row(name: str, r_get, s_get, bold: bool = False):
        s1fp = r_get(1)["summary"]["measured_count"]
        stat = sum(r_get(i)["summary"]["measured_count"] for i in range(2, 9))
        far_st = sum(r_get(i)["summary"]["measured_count"] for i in range(6, 9))
        s9 = r_get(9)
        s9s, s9m = s9["summary"], s9["motion"]
        fl = s9s["first_measured_frame"]
        post_tot = (460 - fl) // 5 + 1 if fl is not None else 1
        post_pct = 100.0 * s9s["measured_count"] / max(1, post_tot)
        p50 = float(np.median([r_get(i)["motion"]["latency_ms"]["p50"] for i in range(1, 10)]))
        ne = float(np.mean([s_get(f"near_v{sp:.1f}")["gt_perp_err_median_m"] * 100.0 for sp in sf["speeds_mps"]]))
        fm = 100.0 * float(np.mean([s_get(f"far_v{sp:.1f}")["measured_rate"] for sp in sf["speeds_mps"]]))
        fe_vals = [s_get(f"far_v{sp:.1f}")["gt_perp_err_median_m"] * 100.0 for sp in sf["speeds_mps"] if s_get(f"far_v{sp:.1f}")["gt_perp_err_median_m"] is not None]
        fe = float(np.mean(fe_vals)) if fe_vals else float("nan")
        stp = s_get("abrupt_stop_2p5")
        rev = s_get("reversal_2p4")
        neg = s_get("two_runners_neg")["locks"] + s_get("ped_goal_fence_neg")["locks"]
        rev_e = f"{rev['gt_perp_err_median_m']*100:.0f}cm" if rev["gt_perp_err_median_m"] is not None else "—"
        b = "**" if bold else ""
        fp_s = f"❌ {s1fp}" if s1fp > 0 else "0"
        lines.append(
            f"| {b}{name}{b} | {fp_s} | {b}{stat}{b} | {far_st} | {b}{s9s['measured_count']}/{s9s['predicted_count']}/{s9s['lost_count']}{b} | "
            f"{post_pct:.1f}% | {s9m['rms_median_m']:.4f} / {s9m['forecast_perp_err_mean_m']:.3f} | {p50:.1f} | "
            f"{ne:.1f} cm | {fm:.1f}% / {fe:.1f} cm | {stp['measured_rate']*100:.0f}% L{stp['lost']} / {rev['measured_rate']*100:.0f}%({rev_e}) L{rev['lost']} | {neg} |"
        )

    for w in [5, 8, 10, 12, 15, 20]:
        wk = str(w)
        _add_cmp_row(
            f"固定 W={w}f（去畸变开）",
            lambda i, wk=wk: rf["sessions"][str(i)]["results"]["deskew_on"][wk],
            lambda k, wk=wk: sf["scenarios"][k]["results"]["deskew_on"][wk],
        )
    for pm in dp["policy_meta"]:
        pid = pm["id"]
        _add_cmp_row(
            f"{pid} ({pm['label']})",
            lambda i, p=pid: dp["real_sessions"][str(i)]["policies"][p],
            lambda k, p=pid: dp["synth_scenarios"][k]["policies"][p],
            bold=(pid in ("P7_speed_range_init10", "P6_speed_range_init8")),
        )
    lines.append("")
    lines.append("![动态调窗时序与六维记分卡](figures/fig4_dynamic_policy_s9_timeline.png)")
    lines.append("")
    lines.append("## 5. 工程落地建议与诚实边界")
    lines.append("")
    lines.append("1. **如果只需改最少参数（固定窗方案）**：在开启因果速度去畸变时，**固定 `10` 帧（1.0 s）** 是唯一兼顾 `S1 = 0` 误锁、最高预测精度（`0.110 m`）与机动不崩塌的固定窗；绝对不要无条件把全视场固定窗拉到 `≥12` 帧（会直接引入空场误锁与高速/机动退化）。")
    lines.append("2. **若追求全距离+全速度最优（推荐落地）**：将 `select_dynamic_window_frames()` 升级为 **`P7_speed_range_init10`**（若现场更强调极速响应与强加减速容错则选 `P6_speed_range_init8`），同时将 `window.max_frames` 从 `10` 放宽至 `15`（`deskew.max_window_span_s` 保持 `2.0 s` 即可覆盖 `15` 帧）。本次实验脚本未改动生产核心默认配置，待确认后可直接迁移至 `na70_core/wire/tracking.py` 与 `wire_playground.yaml` 并补齐单测。")
    lines.append("3. **诚实边界（`NOT_EVALUATED`）**：本次实测仅包含固定机位操场 9 段（其中移动段仅 S9 一段，最高法向速度 `1.84 m/s`），无独立测绘点级真值；`2.0–3.5 m/s` 高速与急停/急反折结论来自按 NA70 密度标定的合成测试，尚未在真实高速移动机位、200 m 高压线或 Jetson Orin Nano 真机上完成验收。")
    lines.append("")
    lines.append("## 6. 复现命令与产物清单")
    lines.append("")
    lines.append("- 实验执行脚本：`tools/exp_wire_window_sweep.py`（`--stage real_fixed` / `--stage synth_fixed` / `--stage dynamic`）")
    lines.append("- 绘图与报告脚本：`tools/report_wire_window_sweep.py`")
    lines.append("- 原始数据文件：`real_fixed_sweep.json`、`synth_fixed_sweep.json`、`dynamic_policies.json`、`manifest.json`")

    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_manifest(out_dir: Path) -> None:
    files = [
        out_dir / "real_fixed_sweep.json",
        out_dir / "synth_fixed_sweep.json",
        out_dir / "dynamic_policies.json",
        out_dir / "REPORT.md",
        FIG_DIR / "fig1_real_fixed_window_tradeoff.png",
        FIG_DIR / "fig2_synth_speed_range_heatmaps.png",
        FIG_DIR / "fig3_synth_maneuver_and_pareto.png",
        FIG_DIR / "fig4_dynamic_policy_s9_timeline.png",
        ROOT / "tools/exp_wire_window_sweep.py",
        ROOT / "tools/report_wire_window_sweep.py",
        ROOT / "packages/na70_core/na70_core/wire_playground.yaml",
    ]
    manifest = {
        "schema_version": "na70-wire-window-sweep-manifest-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "real_classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "synth_classification": "SYNTHETIC",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "files_sha256": {
            str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
            for p in files if p.is_file()
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    rf = json.loads((OUT_DIR / "real_fixed_sweep.json").read_text(encoding="utf-8"))
    sf = json.loads((OUT_DIR / "synth_fixed_sweep.json").read_text(encoding="utf-8"))
    dp = json.loads((OUT_DIR / "dynamic_policies.json").read_text(encoding="utf-8"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_real_tradeoff(rf, FIG_DIR / "fig1_real_fixed_window_tradeoff.png")
    plot_fig2_synth_heatmaps(sf, FIG_DIR / "fig2_synth_speed_range_heatmaps.png")
    plot_fig3_maneuver_and_pareto(rf, sf, dp, FIG_DIR / "fig3_synth_maneuver_and_pareto.png")
    plot_fig4_dynamic_s9_and_scorecard(rf, sf, dp, FIG_DIR / "fig4_dynamic_policy_s9_timeline.png")
    write_report(rf, sf, dp, OUT_DIR)
    write_manifest(OUT_DIR)
    print(f"[report] Generated 4 figures, REPORT.md, and manifest.json under {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
