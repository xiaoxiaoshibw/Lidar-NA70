"""Render 2.5D BEV + 3D isometric point-cloud diagnostic close-up figures for H3 failure cases.

Reads `top_failures.json` from an `eval_human_perception.py` run, replays the target PCAP frames
strictly causally, and renders visual inspection cards showing:
  - Left: local 2.5D BEV foreground point cloud + 2D/3D oriented bbox footprint + velocity vector + trail
  - Right: true 3D isometric micro-cloud + 3D wireframe bounding box + ground height ruler + semantic posteriors
Explicitly watermarked `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from na70_core.wire import PlaygroundWireEngine, load_playground_wire_config  # noqa: E402


LABEL_COLORS = {
    "pedestrian_runner": "#f97316",
    "wire_holder": "#facc15",
    "UNKNOWN_MOVING": "#e879f9",
}


def _box3d_edges(center: list[float], lwh: list[float], yaw: float) -> list[list[list[float]]]:
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    L, W, H = max(0.15, float(lwh[0])), max(0.15, float(lwh[1])), max(0.15, float(lwh[2]))
    hx, hy, hz = 0.5 * L, 0.5 * W, 0.5 * H
    local = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts = local @ R.T + np.array([cx, cy, cz], dtype=np.float64)
    pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [[pts[a].tolist(), pts[b].tolist()] for a, b in pairs]


def _capture_session_frames(
    session_key: str,
    target_frames: set[int],
    cfg,
) -> dict[int, dict]:
    """Replay one session strictly causally and snapshot requested frames (leveled FG cloud + moving_objects)."""
    if not target_frames:
        return {}
    max_f = max(target_frames)
    eng = PlaygroundWireEngine(cfg)
    if session_key == "20261116_s9_mode_a":
        s1116_dirs = sorted(p for p in (ROOT / "radar_capture_data/20261116").iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
        f_s1 = _decode_pcap_4d(s1116_dirs[0] / "raw/lidar.pcap")
        eng.seed_external_background([pts for fi, _, pts, _ in f_s1 if fi < 300])
        frames = _decode_pcap_4d(s1116_dirs[8] / "raw/lidar.pcap")
    else:
        s1125_dirs = sorted(p for p in (ROOT / "radar_capture_data/1125").iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())[:3]
        name = "往远处走" if "s2" in session_key else "左右"
        sd = next(p for p in s1125_dirs if p.name[22:] == name)
        frames = _decode_pcap_4d(sd / "raw/lidar.pcap")
        d_map = np.load(ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz")
        fus = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))["sessions"][name]
        eng.seed_static_map_background(
            d_map["points"],
            R_map_from_sensor=np.asarray(fus["R_map_from_sensor"], dtype=np.float64),
            tripod_height_m=float(fus["tripod_height_m"]),
            map_intensity=d_map["intensity"],
        )

    snaps: dict[int, dict] = {}
    for fi, ts, pts, off in frames:
        r = eng.ingest_frame(fi, ts, pts, point_time_offsets_s=off)
        if fi in target_frames and r is not None:
            sc_slices = [s for s in eng._buffer if (fi - 4) <= s.frame_index <= fi and len(s.xyz) > 0]
            fg_xyz = np.vstack([s.xyz for s in sc_slices]) if sc_slices else np.empty((0, 3))
            if len(fg_xyz) > 0 and eng.ground_model.is_usable:
                fg_lvl = eng.ground_model.level_points(fg_xyz)
                fg_zrel = eng.ground_model.signed_heights(fg_xyz)
            else:
                fg_lvl = fg_xyz
                fg_zrel = fg_xyz[:, 2] if len(fg_xyz) > 0 else np.empty((0,))
            snaps[fi] = {
                "frame": fi,
                "row": r,
                "fg_lvl": fg_lvl,
                "fg_zrel": fg_zrel,
                "ground_offset_m": float(eng.ground_model.offset_m or 0.0) if eng.ground_model.is_usable else 0.0,
            }
        if fi > max_f:
            break
    return snaps


def _render_grid_card(cases: list[dict], snapshots: dict[str, dict[int, dict]], out_png: Path, title: str) -> None:
    n = min(6, len(cases))
    if n == 0:
        return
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
    fig = plt.figure(figsize=(15.5, 4.3 * n), dpi=115)
    fig.suptitle(f"{title}  [REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED]", fontsize=12.0, fontweight="bold", y=0.995)

    for row_i, case in enumerate(cases[:n]):
        sname = case["session"]
        fi = int(case["frame"])
        snap = snapshots.get(sname, {}).get(fi)
        if snap is None:
            continue
        objs = snap["row"].get("moving_objects") or []
        fg_lvl = snap["fg_lvl"]
        fg_zrel = snap["fg_zrel"]
        focus_xy = case["focus_xy"]
        rad = float(case.get("radius_m", 6.5))

        # Left subplot: 2.5D BEV colored by z_rel
        ax2d = fig.add_subplot(n, 2, 2 * row_i + 1)
        if len(fg_lvl) > 0:
            m_loc = (
                (np.abs(fg_lvl[:, 0] - focus_xy[0]) <= rad)
                & (np.abs(fg_lvl[:, 1] - focus_xy[1]) <= rad)
                & (fg_zrel >= 0.12)
            )
            loc_pts = fg_lvl[m_loc]
            loc_z = fg_zrel[m_loc]
            if len(loc_pts) > 0:
                ax2d.scatter(loc_pts[:, 0], loc_pts[:, 1], c=np.clip(loc_z, 0.0, 2.2), cmap="viridis", s=11, alpha=0.85, vmin=0.0, vmax=2.2)

        # Draw nearby objects
        focus_obj = None
        for o in objs:
            oc = o["center_leveled_m"]
            if abs(oc[0] - focus_xy[0]) <= rad + 1.5 and abs(oc[1] - focus_xy[1]) <= rad + 1.5:
                col = LABEL_COLORS.get(o["semantic_label"], "#38bdf8")
                b3 = o.get("bbox_3d_leveled") or {}
                lwh = b3.get("size_lwh_m", o["size_m"])
                yaw = float(b3.get("yaw_rad", o.get("yaw_rad", 0.0)))
                bc = b3.get("center_m", oc)
                L, W = max(0.2, float(lwh[0])), max(0.2, float(lwh[1]))
                hx, hy = 0.5 * L, 0.5 * W
                corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
                c_y, s_y = math.cos(yaw), math.sin(yaw)
                rot = np.column_stack([corners[:, 0] * c_y - corners[:, 1] * s_y + bc[0], corners[:, 0] * s_y + corners[:, 1] * c_y + bc[1]])
                ls = "--" if o["semantic_label"] == "UNKNOWN_MOVING" else "-"
                ax2d.plot(rot[:, 0], rot[:, 1], color=col, lw=2.0, ls=ls)
                fc = o.get("forecast_05s_leveled_m")
                if fc is not None:
                    ax2d.annotate("", xy=(fc[0], fc[1]), xytext=(oc[0], oc[1]), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
                hist = o.get("history_leveled_xy") or []
                if len(hist) >= 2:
                    ha = np.asarray(hist, dtype=np.float64)
                    ax2d.plot(ha[:, 0], ha[:, 1], color=col, lw=1.1, alpha=0.6)
                lbl_s = f"{o['object_id']} {o['semantic_label'][:10]} [{o['size_tier'][:3]}]\n{o['speed_mps']:.1f}m/s h={o.get('body_height_robust_m', o['size_m'][2]):.2f}m"
                ax2d.text(oc[0] + 0.25, oc[1] + 0.25, lbl_s, fontsize=7.5, color=col, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="#0f172a", ec=col, alpha=0.82))
                if o["object_id"] == case.get("object_id") or focus_obj is None:
                    focus_obj = o

        ax2d.set_xlim(focus_xy[0] - rad, focus_xy[0] + rad)
        ax2d.set_ylim(focus_xy[1] - rad, focus_xy[1] + rad)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.grid(True, color="#1e293b", alpha=0.7)
        ax2d.set_title(f"[{row_i+1}] {case['tag']} | {sname} f={fi} | 2.5D BEV (color=z_rel)", fontsize=9.2, fontweight="bold")
        ax2d.set_xlabel("X_lvl (m)")
        ax2d.set_ylabel("Y_lvl (m)")

        # Right subplot: true 3D isometric view with 3D oriented wireframe box & ground plane
        ax3d = fig.add_subplot(n, 2, 2 * row_i + 2, projection="3d")
        ax3d.set_facecolor("#0f172a")
        rad3 = min(rad, 4.2)
        if len(fg_lvl) > 0:
            m3 = (
                (np.abs(fg_lvl[:, 0] - focus_xy[0]) <= rad3)
                & (np.abs(fg_lvl[:, 1] - focus_xy[1]) <= rad3)
                & (fg_zrel >= 0.05)
                & (fg_zrel <= 3.2)
            )
            p3 = fg_lvl[m3]
            z3 = fg_zrel[m3]
            if len(p3) > 0:
                ax3d.scatter(p3[:, 0], p3[:, 1], z3, c=np.clip(z3, 0.0, 2.2), cmap="viridis", s=14, alpha=0.9, vmin=0.0, vmax=2.2)
                # Ground shadow projection
                ax3d.scatter(p3[:, 0], p3[:, 1], np.zeros_like(z3), c="#475569", s=5, alpha=0.35)

        for o in objs:
            oc = o["center_leveled_m"]
            if abs(oc[0] - focus_xy[0]) <= rad3 + 0.8 and abs(oc[1] - focus_xy[1]) <= rad3 + 0.8:
                col = LABEL_COLORS.get(o["semantic_label"], "#38bdf8")
                b3 = o.get("bbox_3d_leveled") or {}
                lwh = b3.get("size_lwh_m", o["size_m"])
                yaw = float(b3.get("yaw_rad", o.get("yaw_rad", 0.0)))
                zmin = float(b3.get("z_rel_min_m", o["z_rel_min_m"]))
                zmax = float(b3.get("z_rel_max_m", o["z_rel_max_m"]))
                bc = b3.get("center_m", oc)
                c_3d = [bc[0], bc[1], 0.5 * (zmin + zmax)]
                edges = _box3d_edges(c_3d, [lwh[0], lwh[1], max(0.15, zmax - zmin)], yaw)
                ax3d.add_collection3d(Line3DCollection(edges, colors=col, linewidths=1.8))

        ax3d.set_xlim(focus_xy[0] - rad3, focus_xy[0] + rad3)
        ax3d.set_ylim(focus_xy[1] - rad3, focus_xy[1] + rad3)
        ax3d.set_zlim(0.0, 2.6)
        ax3d.view_init(elev=24, azim=-52)
        ax3d.set_xlabel("X(m)", fontsize=7.5)
        ax3d.set_ylabel("Y(m)", fontsize=7.5)
        ax3d.set_zlabel("Z_rel(m)", fontsize=7.5)
        info = case.get("note", "")
        if focus_obj is not None:
            info += f" | acc={focus_obj.get('accumulated_3d_points', 0)}pts ur={focus_obj.get('unknown_reason')}"
        ax3d.set_title(f"3D 等轴测特写: {info}", fontsize=8.8, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failures-json", type=Path, required=True)
    parser.add_argument("--fg-model", type=str, default="fg_gbdt_v2.npz")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    data = json.loads(args.failures_json.read_text("utf-8"))
    cfg = load_playground_wire_config(overrides={"semantics": {"scene_objects_fg_model_file": args.fg_model}})

    # Pick diverse worst cases: unknown open-field, oversized/merged, far flickering, ID breaks, missing holder
    cases: list[dict] = []
    for item in (data.get("top10_unknown_open_field_tracks") or [])[:2]:
        sf = (item.get("sample_frames") or [{}])[0]
        if sf.get("center_lvl"):
            cases.append({
                "tag": "UNKNOWN_OPEN_FIELD",
                "session": item["session"],
                "frame": sf["frame"],
                "object_id": item["object_id"],
                "focus_xy": sf["center_lvl"][:2],
                "note": f"{item['object_id']} unk={item['unknown_ticks']}/{item['total_ticks']} disp={item['max_net_disp_m']}m",
            })
    for item in (data.get("top10_oversized_or_merged_tracks") or [])[:2]:
        sf = (item.get("sample_frames") or [{}])[0]
        if sf.get("center_lvl"):
            cases.append({
                "tag": "OVERSIZED_OR_MERGED",
                "session": item["session"],
                "frame": sf["frame"],
                "object_id": item["object_id"],
                "focus_xy": sf["center_lvl"][:2],
                "note": f"{item['object_id']} xy={item['max_xy_span_m']}m spd={item['mean_speed_mps']}m/s",
            })
    for item in (data.get("top10_far_range_flickering_tracks") or [])[:2]:
        sf = (item.get("sample_frames") or [{}])[0]
        if sf.get("center_lvl"):
            cases.append({
                "tag": "FAR_FLICKER",
                "session": item["session"],
                "frame": sf["frame"],
                "object_id": item["object_id"],
                "focus_xy": sf["center_lvl"][:2],
                "note": f"{item['object_id']} r={item['mean_range_m']}m flips={item['flips']}",
            })

    # Also capture a 2nd card for ID-break pairs & missing holder frames
    cases2: list[dict] = []
    for item in (data.get("top10_id_break_pairs") or [])[:3]:
        cases2.append({
            "tag": "ID_BREAK_PAIR",
            "session": item["session"],
            "frame": item["b_start_frame"],
            "object_id": item["track_b"],
            "focus_xy": item["b_start_xy"],
            "note": f"{item['track_a']}->{item['track_b']} gap={item['gap_frames']}f d={item['dist_m']}m",
        })

    by_sess: dict[str, set[int]] = {}
    for c in cases + cases2:
        by_sess.setdefault(c["session"], set()).add(int(c["frame"]))
    snaps = {sk: _capture_session_frames(sk, fset, cfg) for sk, fset in by_sess.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if cases:
        _render_grid_card(cases, snaps, args.out_dir / "h3_failures_card1_cls_size_far.png", "H3 Failure Diagnosis Card 1 (UNKNOWN / Oversized / Far Flicker)")
    if cases2:
        _render_grid_card(cases2, snaps, args.out_dir / "h3_failures_card2_id_breaks.png", "H3 Failure Diagnosis Card 2 (Track ID Breaks & Reconnection)")
    print(f"[DONE] Rendered diagnostic cards into {args.out_dir} (card1={len(cases)}, card2={len(cases2)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
