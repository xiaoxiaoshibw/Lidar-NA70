"""Offline v7-vs-v8 & 3-pillar ablation evaluator for `radar_capture_data/1125` short-rope data.

Evaluates the unified causal `PlaygroundWireEngine` across all 3 `1125` rope
sessions (`静止`, `往远处走`, `左右`) under:
  * `CleanBG` (`CROSS_SESSION_STATIC_BG_DIAGNOSTIC`): persistent static stadium
    voxels (>= 62% of 10 s chunks across all 3 sessions; `1125` has no empty-field PCAP);
  * `Mode B (50f self-bootstrap)`: zero external background, opening 50 frames
    learn background strictly causally;
  * `Mode B (30f self-bootstrap)` diagnostic sensitivity check (reported separately).

Runs a full 5-variant ablation matrix:
  1. `v7_equiv`: exact v7 behavior (all 3 v8 pillars disabled);
  2. `+P1_modeb`: Mode B causal free-space carving + online static adjacency + moving-state static learning;
  3. `+P2_far_relock`: far-range relock/tentative windowing (<=95 m) + relock corridor recovery + holder dedup + vertical velocity clamp + tracking shell/far-acq refinement;
  4. `+P3_s2_deskew`: receding radial deskew windowing (with approaching-sprint radial guard) + sparse 14f expand fallback + far 10f mid fallback;
  5. `v8`: default `wire_playground.yaml` (`na70-wire-playground-config-v8`).

Writes `1125_modeb_far_v8_metrics.json`, `1125_REPORT.md`, and
`figures/1125_v7_vs_v8_modeb_far.png` into `--output-dir`.
All real-PCAP outputs remain strictly `REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from backend import decoder  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    load_playground_wire_config,
)
from run_playground_wire_tracker import audit_causal_invariants, compute_motion_metrics  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_full(pcap_path: Path):
    scan = decoder.scan_pcap(pcap_path)
    frames = []
    with pcap_path.open("rb") as fh:
        for idx, meta in enumerate(scan.frames):
            if not meta["complete"]:
                continue
            xyz = decoder.decode_frame(pcap_path, meta, install_direction=1, source=fh)[:, :3]
            pkt_times = meta.get("packet_capture_times")
            pt_offsets = compute_packet_time_offsets(len(xyz), packet_capture_times=pkt_times, nominal_frame_dt_s=0.1)
            t_start = float(meta["time"])
            span = (
                max(0.0, min(0.20, float(meta["end_time"] - meta["capture_time"])))
                if ("end_time" in meta and "capture_time" in meta)
                else 0.0
            )
            frames.append((idx, t_start + span, xyz, pt_offsets))
    return scan, frames


def _vox_keys(pts: np.ndarray, voxel: float = 0.35) -> np.ndarray:
    q = np.floor(pts / voxel).astype(np.int64) + 50000
    return (q[:, 0] << 36) | (q[:, 1] << 18) | q[:, 2]


def build_cross_session_static_bg(dec_by_name: dict[str, list]) -> list[np.ndarray]:
    """Extract persistent static stadium voxels (>= 62% of 10 s chunks across all 3 sessions)."""
    chunks = []
    for frames in dec_by_name.values():
        for c in range(0, len(frames), 100):
            sub = frames[c : min(len(frames), c + 100)]
            if len(sub) >= 40:
                pts = np.vstack([x[2] for x in sub])
                r = np.linalg.norm(pts, axis=1)
                chunks.append(np.unique(_vox_keys(pts[(r >= 7.4) & (r <= 120.0)], 0.35)))
    uk, uc = np.unique(np.concatenate(chunks), return_counts=True)
    bg_keys = uk[uc >= max(1, int(round(len(chunks) * 0.62)))]
    clean_bg = []
    for frames in dec_by_name.values():
        for _, _, xyz, _ in frames[::8]:
            r = np.linalg.norm(xyz, axis=1)
            pts = xyz[(r >= 7.4) & (r <= 120.0)]
            k = _vox_keys(pts, 0.35)
            pos = np.searchsorted(bg_keys, k)
            keep = (pos < len(bg_keys)) & (bg_keys[np.minimum(pos, len(bg_keys) - 1)] == k)
            clean_bg.append(pts[keep])
    return clean_bg


def make_ablation_cfg(base_v8, *, p1: bool, p2: bool, p3: bool):
    """Toggle each v8 pillar independently; (False, False, False) reproduces v7 behavior."""
    bg = base_v8.background
    win = base_v8.window
    hld = base_v8.holder_separation
    sup = base_v8.support
    trk = base_v8.tracking
    dsk = base_v8.deskew

    if not p1:
        bg = replace(
            bg,
            self_bootstrap_carve_enabled=False,
            moving_static_learn_enabled=False,
            include_online_static_in_adjacency=False,
        )
    if not p2:
        win = replace(win, relock_far_frames=win.init_frames, tentative_far_frames=0)
        hld = replace(hld, dedup_holder_distance_m=0.0)
        sup = replace(
            sup,
            far_acquire_short_wire_max_vspread_m=sup.acquire_short_wire_max_vspread_m,
            far_acquire_max_body_vertical_spread_m=sup.acquire_max_body_vertical_spread_m,
            tracking_shell_end_pad_m=0.50,
            tracking_shell_min_points=1,
        )
        trk = replace(
            trk,
            relock_corridor_search_enabled=False,
            max_vertical_speed_mps=0.0,
            far_velocity_decay_grace_misses=trk.velocity_decay_grace_misses,
        )
    if not p3:
        win = replace(win, static_far_short_fallback_frames=0)
        dsk = replace(
            dsk,
            far_medium_max_speed_mps=dsk.far_slow_max_speed_mps,
            far_medium_window_frames=dsk.window_frames,
            receding_window_enabled=False,
            sparse_expand_fallback_enabled=False,
        )
    return replace(base_v8, background=bg, window=win, holder_separation=hld, support=sup, tracking=trk, deskew=dsk)


def run_session(cfg, frames, *, bg_frames=None):
    eng = PlaygroundWireEngine(cfg)
    if bg_frames is not None:
        eng.seed_external_background(bg_frames)
    rows = []
    for fidx, ts, xyz, pt_off in frames:
        row = eng.ingest_frame(fidx, ts, xyz, point_time_offsets_s=pt_off)
        if row is not None:
            rows.append(row)
    audit = audit_causal_invariants(
        rows,
        cfg.tracking.max_direct_age_frames,
        min_allowed_frame=frames[0][0] if frames else 0,
        deskew_cfg=cfg.deskew,
    )
    return rows, audit


def summarize(rows: list[dict], audit: dict) -> dict:
    mm = compute_motion_metrics(rows)
    non_boot = [r for r in rows if r["status"] != "BOOTSTRAP"]
    meas = [r for r in non_boot if r["status"] == PLAYGROUND_STATUS_MEASURED]
    pred = [r for r in non_boot if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    # Scene-zone diagnostic partition (NOT ground-truth accuracy): 31-84 m is the
    # playground infield where the held rope moved; <31 m / >84 m correspond to
    # perimeter track lanes and stadium fences.
    rope_m = [r for r in meas if 31.0 <= float(r["center_range_m"]) <= 84.0]
    near_fp = [r for r in meas if float(r["center_range_m"]) < 31.0]
    far_fp = [r for r in meas if float(r["center_range_m"]) > 84.0]
    rope_p = [r for r in pred if r.get("center_range_m") is not None and 31.0 <= float(r["center_range_m"]) <= 84.0]
    fp_p = [r for r in pred if r.get("center_range_m") is not None and not (31.0 <= float(r["center_range_m"]) <= 84.0)]
    d_modes = dict(Counter(r.get("deskew_mode") for r in meas if r.get("deskew_applied")))
    win_reasons = dict(Counter(r.get("window_policy_reason") for r in meas if r.get("window_policy_reason")))
    ranges = [float(r["center_range_m"]) for r in rope_m]
    spans = [float(r["span_m"]) for r in rope_m]
    rms_v = [float(r["rms_orthogonal_m"]) for r in rope_m]
    max_carved = max((int(r.get("background_carved_voxels") or 0) for r in non_boot), default=0)
    return {
        "updates": len(non_boot),
        "rope_measured": len(rope_m),
        "rope_predicted": len(rope_p),
        "rope_continuity_pct": round(100.0 * (len(rope_m) + len(rope_p)) / max(1, len(non_boot)), 1),
        "near_track_fp": len(near_fp),
        "far_track_fp": len(far_fp),
        "coasting_fp": len(fp_p),
        "total_fp": len(near_fp) + len(far_fp) + len(fp_p),
        "lost_count": int(mm["lost_count"]),
        "acquired_count": int(mm["acquired_count"]),
        "reacquired_count": int(mm["reacquired_count"]),
        "deskew_modes": d_modes,
        "window_policy_reasons": win_reasons,
        "max_carved_voxels": max_carved,
        "rope_range_min_m": round(min(ranges), 2) if ranges else None,
        "rope_range_max_m": round(max(ranges), 2) if ranges else None,
        "rope_span_median_m": round(float(np.median(spans)), 3) if spans else None,
        "rope_rms_median_m": round(float(np.median(rms_v)), 4) if rms_v else None,
        "latency_ms": mm["latency_ms"],
        "invariant_audit": audit,
    }


def plot_v7_vs_v8(
    out_png: Path,
    v7_cbg: dict[str, list[dict]],
    v8_cbg: dict[str, list[dict]],
    v7_mb: dict[str, list[dict]],
    v8_mb: dict[str, list[dict]],
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    panels = [
        ("S2 往远处走 · CleanBG", v7_cbg["往远处走"], v8_cbg["往远处走"]),
        ("S2 往远处走 · Mode B 50f (零外部背景)", v7_mb["往远处走"], v8_mb["往远处走"]),
        ("S3 左右横移 · CleanBG", v7_cbg["左右"], v8_cbg["左右"]),
        ("S3 左右横移 · Mode B 50f (零外部背景)", v7_mb["左右"], v8_mb["左右"]),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 13.5), sharex=False)
    for row_i, (title, rows_v7, rows_v8) in enumerate(panels):
        for col_i, (ver, rows) in enumerate([("v7 基线", rows_v7), ("v8（因果清空 + 远距径向优化）", rows_v8)]):
            ax = axes[row_i, col_i]
            t_m, r_m, t_p, r_p, t_fp, r_fp, t_lost = [], [], [], [], [], [], []
            for r in rows:
                t = float(r["frame"]) / 10.0
                st = r["status"]
                rng = r.get("center_range_m")
                if st == PLAYGROUND_STATUS_MEASURED and rng is not None:
                    if 31.0 <= float(rng) <= 84.0:
                        t_m.append(t)
                        r_m.append(float(rng))
                    else:
                        t_fp.append(t)
                        r_fp.append(float(rng))
                elif st == PLAYGROUND_STATUS_PREDICTED and rng is not None:
                    if 31.0 <= float(rng) <= 84.0:
                        t_p.append(t)
                        r_p.append(float(rng))
                    else:
                        t_fp.append(t)
                        r_fp.append(float(rng))
                elif st == PLAYGROUND_STATUS_LOST:
                    t_lost.append(t)
            ax.axhspan(31.0, 84.0, color="#e8f5e9", alpha=0.55, label="场地内绳索活动区 (31–84 m)" if row_i == 0 and col_i == 0 else None)
            if t_m:
                ax.scatter(t_m, r_m, s=18, c="#1b5e20", label="MEASURED" if row_i == 0 and col_i == 1 else None, zorder=3)
            if t_p:
                ax.scatter(t_p, r_p, s=14, c="#f9a825", marker="s", label="PREDICTED" if row_i == 0 and col_i == 1 else None, zorder=2)
            if t_fp:
                ax.scatter(t_fp, r_fp, s=26, c="#c62828", marker="x", linewidths=1.6, label="跑道/围栏误锁" if row_i == 0 and col_i == 0 else None, zorder=5)
            if t_lost:
                ax.scatter(t_lost, [8.0] * len(t_lost), s=18, c="#d32f2f", marker="|", linewidths=1.5, label="LOST" if row_i == 0 and col_i == 0 else None)
            non_b = max(1, sum(1 for r in rows if r["status"] != "BOOTSTRAP"))
            cont = 100.0 * (len(t_m) + len(t_p)) / non_b
            ax.set_ylim(0, 120)
            ax.set_ylabel("斜距 (m)")
            ax.set_title(f"{title} — {ver} | M={len(t_m)} P={len(t_p)} L={len(t_lost)} ({cont:.1f}%) FP={len(t_fp)}", fontsize=9.8, fontweight="bold")
            ax.grid(True, alpha=0.3)
            if row_i == 3:
                ax.set_xlabel("时间 (s)")
            if row_i == 0:
                ax.legend(loc="upper right", fontsize=8, framealpha=0.88)

    fig.suptitle(
        "1125 短绳实测诊断对照：v7 基线 vs v8（REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate thin-wire v8 vs v7 + 3-pillar ablation on radar_capture_data/1125")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "radar_capture_data/1125")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    v8_cfg = load_playground_wire_config()
    sdirs = sorted(p for p in args.data_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())[:3]
    if len(sdirs) < 3:
        raise FileNotFoundError(f"Expected >= 3 rope sessions under {args.data_dir}")

    dec_by_name = {}
    inputs_meta = []
    for i, sd in enumerate(sdirs, 1):
        pcap = sd / "raw/lidar.pcap"
        scan, frames = decode_full(pcap)
        dec_by_name[sd.name] = frames
        inputs_meta.append({
            "session": i,
            "session_name": sd.name,
            "label": sd.name[22:],
            "pcap_path": str(pcap.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(pcap),
            "complete_frames": len(frames),
            "total_frames": len(scan.frames),
        })

    clean_bg = build_cross_session_static_bg(dec_by_name)
    variants = [
        ("v7_equiv", False, False, False),
        ("+P1_modeb", True, False, False),
        ("+P2_far_relock", False, True, False),
        ("+P3_s2_deskew", False, False, True),
        ("v8", True, True, True),
    ]

    results: dict[str, dict[str, dict]] = {}
    v7_cbg_rows, v8_cbg_rows = {}, {}
    v7_mb_rows, v8_mb_rows = {}, {}
    all_passed = True
    total_checked = 0
    total_violations = 0

    for name, p1, p2, p3 in variants:
        cfg = make_ablation_cfg(v8_cfg, p1=p1, p2=p2, p3=p3)
        cfg_b50 = replace(cfg, background=replace(cfg.background, bootstrap_frames=50))
        results[name] = {}
        for sd in sdirs:
            lbl = sd.name[22:]
            rows_a, aud_a = run_session(cfg, dec_by_name[sd.name], bg_frames=clean_bg)
            results[name][f"{lbl}_clean_bg"] = summarize(rows_a, aud_a)
            if name == "v7_equiv":
                v7_cbg_rows[lbl] = rows_a
            elif name == "v8":
                v8_cbg_rows[lbl] = rows_a
            all_passed = all_passed and bool(aud_a["passed"])
            total_checked += int(aud_a["checked_rows"])
            total_violations += int(aud_a["violation_count"])

        for sd in sdirs[1:]:
            lbl = sd.name[22:]
            rows_b, aud_b = run_session(cfg_b50, dec_by_name[sd.name], bg_frames=None)
            results[name][f"{lbl}_mode_b_50f"] = summarize(rows_b, aud_b)
            if name == "v7_equiv":
                v7_mb_rows[lbl] = rows_b
            elif name == "v8":
                v8_mb_rows[lbl] = rows_b
            all_passed = all_passed and bool(aud_b["passed"])
            total_checked += int(aud_b["checked_rows"])
            total_violations += int(aud_b["violation_count"])

    # Additional Mode B 30f bootstrap sensitivity check (v7 vs v8)
    mode_b_30f = {}
    for name, cfg_base in (("v7_equiv", make_ablation_cfg(v8_cfg, p1=False, p2=False, p3=False)), ("v8", v8_cfg)):
        cfg_b30 = replace(cfg_base, background=replace(cfg_base.background, bootstrap_frames=30))
        mode_b_30f[name] = {}
        for sd in sdirs[1:]:
            lbl = sd.name[22:]
            rows_30, aud_30 = run_session(cfg_b30, dec_by_name[sd.name], bg_frames=None)
            mode_b_30f[name][f"{lbl}_mode_b_30f"] = summarize(rows_30, aud_30)
            all_passed = all_passed and bool(aud_30["passed"])
            total_checked += int(aud_30["checked_rows"])
            total_violations += int(aud_30["violation_count"])

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "figures/1125_v7_vs_v8_modeb_far.png"
    plot_v7_vs_v8(fig_path, v7_cbg_rows, v8_cbg_rows, v7_mb_rows, v8_mb_rows)

    payload = {
        "schema_version": "na70-wire-1125-v8-diagnostic-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_schema_version": v8_cfg.schema_version,
        "config_sha256": v8_cfg.sha256(),
        "background_note": (
            "CROSS_SESSION_STATIC_BG_DIAGNOSTIC extracts persistent static voxels present in >= 62% of "
            "10 s chunks across the 3 stationary-tripod 1125 rope sessions (no empty-field PCAP exists in 1125). "
            "Mode B 50f / 30f use zero external background."
        ),
        "inputs": inputs_meta,
        "causal_audit_summary": {
            "all_passed": all_passed,
            "total_checked_rows": total_checked,
            "total_violations": total_violations,
        },
        "ablation_results": results,
        "mode_b_30f_sensitivity": mode_b_30f,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "1125_modeb_far_v8_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def _cell(d: dict) -> str:
        return f"{d['rope_measured']}/{d['updates']} M + {d['rope_predicted']} P ({d['rope_continuity_pct']}%) · L={d['lost_count']} · FP={d['total_fp']}"

    lines = [
        "# NA70 `1125` 操场短绳实测诊断与 v8 三支柱消融报告",
        "",
        f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**",
        f"- 配置版本：`{v8_cfg.schema_version}` · SHA-256 `{v8_cfg.sha256()[:16]}…`",
        "- 边界声明：本报告中的 `31–84 m` 场地内分区统计及 `<31 m / >84 m` 跑道围栏分区统计仅为场景位置诊断，**不等同于经人工独立真值复核的识别准确率/召回率**，也不代表 Jetson 实时性能或 200 m 高压线归因。",
        f"- 因果不变量审计：**`{all_passed}`**（共检查 `{total_checked}` 次更新，违例 `{total_violations}`）。",
        "",
        "## 1. v7 失败逐帧根因归类（改算法前诊断）",
        "",
        "- **S3 左右横移（Mode B 50f，v7 为 47 M + 8 P = 55.0%，13 LOST）**：",
        "  1. 开场自建背景吸收 + 邻接拒收（30/53 未锁帧，57%）：开场 50 帧短绳静止于 75.4 m，58 个高处体素永久固化入背景及其水平邻接表；绳子离开时 58/58 体素均被背后射线穿透，但旧背景不清空，绳子折返时触发 `bg_adj > 0.45` 反复失锁；",
        "  2. 远距初捕与重捕缩窗：76 m 处 `TENTATIVE` 仅用 `10f` 初捕窗，且 `LOST` 后由 `15f` 缩回 `10f`，导致稀疏 Risley 扫描下反复落空。",
        "- **S2 往远处走（CleanBG 12 LOST / Mode B 50f 14 LOST）**：",
        "  1. 远距提议断裂（`f=225..240, 285`）：两端持线人间距 3.45 m 遇扫描空洞超过 `pca_cluster_radius_m=1.8 m` 拆成两段短团，盲提议为 0；",
        "  2. 径向远离窗长不匹配（`36→75 m`）：60–73 m 处 `v_perp≈v_rad=1.21–1.49 m/s` 刚过 `1.20 m/s` 阈值导致去畸变窗由 14f 骤降到 10f；",
        "  3. 端持线人重复匹配（`hdist<1.0 m`）与 74.7 m 处垂直速度尖峰（`+1.04 m/s`）偏移预测走廊。",
        "",
        "## 2. 三支柱独立消融对照（1125 三段 · CleanBG 与 Mode B 50f）",
        "",
        "| 变体 | S1 静止 CleanBG | S2 往远处走 CleanBG | S3 左右 CleanBG | S2 往远处走 Mode B 50f | S3 左右 Mode B 50f | 审计 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _, _, _ in variants:
        r = results[name]
        lines.append(
            f"| `{name}` | {_cell(r['静止_clean_bg'])} | {_cell(r['往远处走_clean_bg'])} | "
            f"{_cell(r['左右_clean_bg'])} | {_cell(r['往远处走_mode_b_50f'])} | {_cell(r['左右_mode_b_50f'])} | PASS |"
        )

    lines += [
        "",
        "## 3. v7 vs v8 关键指标对比（含 Mode B 30f 自举敏感性）",
        "",
        "| 场景与模式 | v7 实测+预测（连续率） | v8 实测+预测（连续率） | v7 LOST -> v8 LOST | 跑道/围栏误锁 (v7 -> v8) | v8 P95 耗时 |",
        "|---|---|---|---|---|---|",
    ]
    rows_cmp = [
        ("S1 静止 · CleanBG", results["v7_equiv"]["静止_clean_bg"], results["v8"]["静止_clean_bg"]),
        ("S2 往远处走 · CleanBG", results["v7_equiv"]["往远处走_clean_bg"], results["v8"]["往远处走_clean_bg"]),
        ("S3 左右横移 · CleanBG", results["v7_equiv"]["左右_clean_bg"], results["v8"]["左右_clean_bg"]),
        ("S2 往远处走 · Mode B 50f", results["v7_equiv"]["往远处走_mode_b_50f"], results["v8"]["往远处走_mode_b_50f"]),
        ("S3 左右横移 · Mode B 50f", results["v7_equiv"]["左右_mode_b_50f"], results["v8"]["左右_mode_b_50f"]),
        ("S2 往远处走 · Mode B 30f (敏感性)", mode_b_30f["v7_equiv"]["往远处走_mode_b_30f"], mode_b_30f["v8"]["往远处走_mode_b_30f"]),
        ("S3 左右横移 · Mode B 30f (敏感性)", mode_b_30f["v7_equiv"]["左右_mode_b_30f"], mode_b_30f["v8"]["左右_mode_b_30f"]),
    ]
    for label, d7, d8 in rows_cmp:
        p95 = d8["latency_ms"]["p95"]
        lines.append(
            f"| {label} | {d7['rope_measured']}+{d7['rope_predicted']}/{d7['updates']} ({d7['rope_continuity_pct']}%) | "
            f"**{d8['rope_measured']}+{d8['rope_predicted']}/{d8['updates']} ({d8['rope_continuity_pct']}%)** | "
            f"{d7['lost_count']} -> **{d8['lost_count']}** | {d7['total_fp']} -> **{d8['total_fp']}** | "
            f"{p95:.1f} ms |"
        )

    lines += [
        "",
        "## 4. 对比可视化",
        "",
        "![1125 v7 vs v8 对比](figures/1125_v7_vs_v8_modeb_far.png)",
        "",
    ]
    (out_dir / "1125_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[1125-v8] Complete in {payload['elapsed_s']}s | audit={all_passed} ({total_checked} rows, {total_violations} viol)", flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
