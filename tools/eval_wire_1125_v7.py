"""Offline v6-vs-v7 diagnostic evaluator for the 3 rope sessions in `radar_capture_data/1125`.

Runs the unified causal `PlaygroundWireEngine` (both v7 default YAML and v6-equivalent
ablation) across the 3 rope sessions (`静止`, `往远处走`, `左右`) under:
  * `CROSS_SESSION_STATIC_BG_DIAGNOSTIC`: clean static playground background extracted
    from persistent static voxels (>= 62% of 10 s chunks across all 3 sessions, since
    `1125` contains no dedicated empty-field PCAP);
  * `Mode B (50f self-bootstrap)`: zero external background, opening 50 frames learn
    background strictly causally (applicable to moving sessions `往远处走` and `左右`).

Saves `1125_short_axial_metrics.json`, `1125_REPORT.md`, and
`figures/1125_v6_vs_v7_short_axial.png` into the specified evidence directory.

All real-PCAP outputs are strictly `REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`.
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


def make_v6_equiv_cfg(v7_cfg):
    return replace(
        v7_cfg,
        proposal=replace(v7_cfg.proposal, pca_balance_voxel_m=0.0, pca_max_proposals=16, max_total_proposals=28),
        holder_separation=replace(v7_cfg.holder_separation, adaptive_exclusion_enabled=False),
        support=replace(
            v7_cfg.support,
            acquire_short_wire_min_span_m=v7_cfg.support.acquire_min_span_m,
            acquire_max_body_vertical_spread_m=v7_cfg.support.max_body_vertical_spread_m,
            motion_smear_reject_enabled=False,
        ),
        deskew=replace(
            v7_cfg.deskew,
            sharpening_min_span_m=3.0,
            holder_axial_deskew_enabled=False,
        ),
    )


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
    rope_m = [r for r in meas if 31.0 <= float(r["center_range_m"]) <= 84.0]
    near_fp = [r for r in meas if float(r["center_range_m"]) < 31.0]
    far_fp = [r for r in meas if float(r["center_range_m"]) > 84.0]
    rope_p = [r for r in pred if r.get("center_range_m") is not None and 31.0 <= float(r["center_range_m"]) <= 84.0]
    fp_p = [r for r in pred if r.get("center_range_m") is not None and not (31.0 <= float(r["center_range_m"]) <= 84.0)]
    d_modes = dict(Counter(r.get("deskew_mode") for r in meas if r.get("deskew_applied")))
    ranges = [float(r["center_range_m"]) for r in rope_m]
    spans = [float(r["span_m"]) for r in rope_m]
    rms_v = [float(r["rms_orthogonal_m"]) for r in rope_m]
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
        "rope_range_min_m": round(min(ranges), 2) if ranges else None,
        "rope_range_max_m": round(max(ranges), 2) if ranges else None,
        "rope_span_median_m": round(float(np.median(spans)), 3) if spans else None,
        "rope_rms_median_m": round(float(np.median(rms_v)), 4) if rms_v else None,
        "latency_ms": mm["latency_ms"],
        "invariant_audit": audit,
    }


def plot_comparison(out_png: Path, v6_rows_map: dict[str, list[dict]], v7_rows_map: dict[str, list[dict]]) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    sessions = [
        ("S1 静止 (~36 m 短绳)", "静止"),
        ("S2 往远处走 (36→75 m)", "往远处走"),
        ("S3 左右轴向横移 (~75 m)", "左右"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5), sharex=False)
    for row_i, (title, key) in enumerate(sessions):
        for col_i, (ver, rows_map) in enumerate([("v6 基线 (去畸变开)", v6_rows_map), ("v7 短绳/轴向去畸变 (本版)", v7_rows_map)]):
            ax = axes[row_i, col_i]
            rows = rows_map[key]
            t_rope_m, r_rope_m = [], []
            t_rope_ax, r_rope_ax = [], []
            t_rope_p, r_rope_p = [], []
            t_fp, r_fp = [], []
            t_lost = []
            for r in rows:
                t = float(r["frame"]) / 10.0
                st = r["status"]
                rng = r.get("center_range_m")
                if st == PLAYGROUND_STATUS_MEASURED and rng is not None:
                    if 31.0 <= float(rng) <= 84.0:
                        if r.get("deskew_applied") and r.get("deskew_mode") == "HOLDER_AXIAL_3D":
                            t_rope_ax.append(t)
                            r_rope_ax.append(float(rng))
                        else:
                            t_rope_m.append(t)
                            r_rope_m.append(float(rng))
                    else:
                        t_fp.append(t)
                        r_fp.append(float(rng))
                elif st == PLAYGROUND_STATUS_PREDICTED and rng is not None:
                    if 31.0 <= float(rng) <= 84.0:
                        t_rope_p.append(t)
                        r_rope_p.append(float(rng))
                    else:
                        t_fp.append(t)
                        r_fp.append(float(rng))
                elif st == PLAYGROUND_STATUS_LOST:
                    t_lost.append(t)

            ax.axhspan(31.0, 84.0, color="#e8f5e9", alpha=0.55, label="真实短绳区 (31–84 m)" if row_i == 0 and col_i == 0 else None)
            if t_rope_m:
                ax.scatter(t_rope_m, r_rope_m, s=18, c="#1b5e20", label="MEASURED (真绳/PERP)" if row_i == 0 and col_i == 1 else None, zorder=3)
            if t_rope_ax:
                ax.scatter(t_rope_ax, r_rope_ax, s=26, c="#0277bd", marker="^", label="MEASURED (HOLDER_AXIAL_3D)" if row_i == 2 and col_i == 1 else None, zorder=4)
            if t_rope_p:
                ax.scatter(t_rope_p, r_rope_p, s=14, c="#f9a825", marker="s", label="PREDICTED (滑行)" if row_i == 0 and col_i == 1 else None, zorder=2)
            if t_fp:
                ax.scatter(t_fp, r_fp, s=24, c="#c62828", marker="x", linewidths=1.5, label="跑道误锁 FP" if row_i == 0 and col_i == 0 else None, zorder=5)
            if t_lost:
                ax.scatter(t_lost, [8.0] * len(t_lost), s=10, c="#757575", marker="|", label="LOST" if row_i == 0 and col_i == 0 else None)

            ax.set_ylim(0, 120)
            ax.set_ylabel("斜距 (m)")
            ax.set_title(f"{title} — {ver}", fontsize=10.5, fontweight="bold")
            ax.grid(True, alpha=0.3)
            if row_i == 2:
                ax.set_xlabel("时间 (s)")
            if row_i in (0, 2):
                ax.legend(loc="upper right", fontsize=8, framealpha=0.88)

    fig.suptitle(
        "1125 操场短绳 3 段实测对比：v6 基线 vs v7（CleanBG 诊断 · REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate thin-wire v7 vs v6 on radar_capture_data/1125 rope sessions")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "radar_capture_data/1125")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    v7_cfg = load_playground_wire_config()
    v6_cfg = make_v6_equiv_cfg(v7_cfg)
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
    results = {"v6_equiv": {}, "v7": {}}
    v6_rows_clean, v7_rows_clean = {}, {}
    all_passed = True
    total_checked = 0
    total_violations = 0

    for ver, cfg in (("v6_equiv", v6_cfg), ("v7", v7_cfg)):
        for sd in sdirs:
            lbl = sd.name[22:]
            rows_a, aud_a = run_session(cfg, dec_by_name[sd.name], bg_frames=clean_bg)
            results[ver][f"{lbl}_clean_bg"] = summarize(rows_a, aud_a)
            if ver == "v6_equiv":
                v6_rows_clean[lbl] = rows_a
            else:
                v7_rows_clean[lbl] = rows_a
            all_passed = all_passed and bool(aud_a["passed"])
            total_checked += int(aud_a["checked_rows"])
            total_violations += int(aud_a["violation_count"])

        cfg_b50 = replace(cfg, background=replace(cfg.background, bootstrap_frames=50))
        for sd in sdirs[1:]:
            lbl = sd.name[22:]
            rows_b, aud_b = run_session(cfg_b50, dec_by_name[sd.name], bg_frames=None)
            results[ver][f"{lbl}_mode_b_50f"] = summarize(rows_b, aud_b)
            all_passed = all_passed and bool(aud_b["passed"])
            total_checked += int(aud_b["checked_rows"])
            total_violations += int(aud_b["violation_count"])

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "figures/1125_v6_vs_v7_short_axial.png"
    plot_comparison(fig_path, v6_rows_clean, v7_rows_clean)

    payload = {
        "schema_version": "na70-wire-1125-v7-diagnostic-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_schema_version": v7_cfg.schema_version,
        "config_sha256": v7_cfg.sha256(),
        "background_note": (
            "CROSS_SESSION_STATIC_BG_DIAGNOSTIC uses persistent static voxels present in >= 62% of "
            "10 s chunks across the 3 stationary-tripod 1125 rope sessions (no empty-field PCAP exists in 1125). "
            "Mode B 50f uses zero external background."
        ),
        "inputs": inputs_meta,
        "causal_audit_summary": {
            "all_passed": all_passed,
            "total_checked_rows": total_checked,
            "total_violations": total_violations,
        },
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "1125_short_axial_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# NA70 `1125` 操场短绳 3 段实测诊断对照（v6 基线 vs v7 短绳/轴向去畸变）",
        "",
        f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**",
        f"- 配置版本：`{v7_cfg.schema_version}` · SHA-256 `{v7_cfg.sha256()[:16]}…`",
        "- 背景说明：`1125` 批次无单独空场背景采集，因此同时汇报：(1) `CleanBG`（`CROSS_SESSION_STATIC_BG_DIAGNOSTIC`，跨 3 段 10 s 切片 >=62% 持久静态体素，滤除静止短绳与所有移动跑者/持线人）；(2) `Mode B 50f`（零外部背景，前 5 s 因果自建背景）。",
        f"- 因果不变量审计：**`{all_passed}`**（共检查 `{total_checked}` 次更新，违例 `{total_violations}`）。",
        "",
        "## 1. v6 基线 vs v7 核心指标对照",
        "",
        "| 会话与模式 | v6 真绳 `M / P` | v6 跑道误锁 (`近/远/滑`) | v6 `LOST` | **v7 真绳 `M / P` (连续率)** | **v7 跑道误锁 (`近/远/滑`)** | **v7 `LOST`** | v7 距离范围 (m) | v7 绳长/RMS 中位 (m) | v7 去畸变模式统计 | v7 耗时 P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    rows_order = [
        ("静止_clean_bg", "S1 静止 [CleanBG]"),
        ("往远处走_clean_bg", "S2 往远处走 [CleanBG]"),
        ("左右_clean_bg", "S3 左右横移 [CleanBG]"),
        ("往远处走_mode_b_50f", "S2 往远处走 [Mode B 50f]"),
        ("左右_mode_b_50f", "S3 左右横移 [Mode B 50f]"),
    ]
    for key, label in rows_order:
        a = results["v6_equiv"][key]
        b = results["v7"][key]
        rng_str = "—" if b["rope_range_min_m"] is None else f"{b['rope_range_min_m']:.1f}–{b['rope_range_max_m']:.1f}"
        sp_rms = "—" if b["rope_span_median_m"] is None else f"{b['rope_span_median_m']:.2f} / {b['rope_rms_median_m']:.3f}"
        lines.append(
            f"| {label} | {a['rope_measured']}/{a['rope_predicted']} | {a['near_track_fp']}/{a['far_track_fp']}/{a['coasting_fp']} | {a['lost_count']} | "
            f"**{b['rope_measured']}/{b['rope_predicted']} ({b['rope_continuity_pct']}%)** | "
            f"**{b['near_track_fp']}/{b['far_track_fp']}/{b['coasting_fp']}** | **{b['lost_count']}** | "
            f"{rng_str} | {sp_rms} | `{b['deskew_modes']}` | {b['latency_ms']['p95']:.1f} |"
        )
    lines.extend([
        "",
        "## 2. 对比可视化",
        "",
        "- `figures/1125_v6_vs_v7_short_axial.png`：S1 静止、S2 往远处走、S3 左右轴向横移三段在 v6 基线 vs v7 下的斜距轨迹、跑道误锁与 `HOLDER_AXIAL_3D` 触发对比。",
        "",
        "## 3. 诚实边界（`NOT_EVALUATED`）",
        "",
        "- 本批 3 段无独立测绘真值，真实绳区判别按场景物理分区（31–84 m，近跑道 <31 m，远跑道 >84 m）做开发期诊断统计，不构成独立真值精度验收；IMU 仅主机接收时钟同步（Grade C），Jetson Orin Nano 实时性能仍为 `NOT_EVALUATED`。",
    ])
    (out_dir / "1125_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[1125-v7] Done in {payload['elapsed_s']}s (audit={all_passed}, checked={total_checked}, viol={total_violations})")
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
