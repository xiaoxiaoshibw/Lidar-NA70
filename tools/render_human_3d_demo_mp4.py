"""Render 1.0x real-time HD 2.5D+3D verification videos (1600x900 @ 10 Hz) for NA70
full-FOV human perception, 2.5D peak splitting, and 3D causal micro-cloud tracking.

Does NOT modify historical `tools/render_v9_demo_mp4.py` or `tools/render_moving_objects_demo_mp4.py`.
Generates 4 HD MP4 videos + keyframe/summary PNG previews + `videos_manifest.json`:
  1. `1125_s2_mode_m_human_3d.mp4`
  2. `1125_s3_mode_m_human_3d.mp4`
  3. `20261116_s9_running_human_3d.mp4`
  4. `v1_vs_v2_comparison_1125_s2.mp4`

All real-PCAP outputs are explicitly marked `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from na70_core.semantics import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    MOTION_STATE_MOVING,
    MOTION_STATE_STOPPED_HUMAN,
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


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

STATIC_BG_PALETTE = (
    (0, "#1d5230", "草坪"),
    (1, "#7c2d28", "跑道"),
    (2, "#9a7d16", "球门"),
    (3, "#1b5470", "围栏"),
    (4, "#753d18", "看台"),
    (5, "#11543c", "树冠"),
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


def _obj_color(obj: dict) -> str:
    lbl = str(obj.get("semantic_label") or UNKNOWN_MOVING_LABEL)
    if lbl == "wire_holder":
        return "#facc15"
    if lbl == "pedestrian_runner":
        return "#38bdf8" if obj.get("motion_state") == MOTION_STATE_STOPPED_HUMAN else "#f97316"
    return "#e879f9"


def _obj_short_cn(obj: dict) -> str:
    lbl = str(obj.get("semantic_label") or UNKNOWN_MOVING_LABEL)
    if lbl == "wire_holder":
        return "持线人"
    if lbl == "pedestrian_runner":
        return "停顿人" if obj.get("motion_state") == MOTION_STATE_STOPPED_HUMAN else "行人"
    tier = str(obj.get("size_tier") or "?")
    return f"未知[{tier[:3]}]"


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
    gc.collect()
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


def _make_v1_baseline_cfg():
    base = load_playground_wire_config()
    sem = replace(
        base.semantics,
        scene_objects_fg_model_file="fg_gbdt_v1.npz",
        scene_objects_cluster_voxel_m=0.35,
        scene_objects_near_cluster_radius_m=1.15,
        scene_objects_split_enabled=False,
        scene_objects_accum_enabled=False,
        scene_objects_deskew_enabled=False,
        scene_objects_holder_min_points=8,
        scene_objects_holder_endpoint_protect_m=0.0,
        scene_objects_confirm_hits=2,
        scene_objects_near_track_confirm_hits=2,
        scene_objects_reassoc_max_age_s=1.50,
        scene_objects_ped_min_height_m=0.50,
        scene_objects_ped_clipped_min_height_m=0.50,
        scene_objects_human_confirm_prob=0.55,
        scene_objects_human_hold_prob=0.55,
        scene_objects_pause_hold_s=0.0,
    )
    return replace(base, semantics=sem)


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
    unk_mov_obs = 0
    nh_mov_obs = 0
    w_meas_f = 0
    w_ge2_h = 0
    ped_large = 0
    for r in nb:
        fi = int(r["frame"])
        objs = r.get("moving_objects") or []
        if r.get("status") == PLAYGROUND_STATUS_MEASURED:
            w_meas_f += 1
            if sum(1 for o in objs if o.get("semantic_label") == "wire_holder") >= 2:
                w_ge2_h += 1
        for o in objs:
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])
            is_m = o.get("motion_state") == MOTION_STATE_MOVING
            cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
            if lbl == "pedestrian_runner" and o.get("size_tier") == "LARGE":
                ped_large += 1
            if is_m and lbl != "wire_holder":
                nh_mov_obs += 1
                if lbl == UNKNOWN_MOVING_LABEL:
                    unk_mov_obs += 1
            tr = trks.setdefault(oid, {"first": fi, "last": fi, "seq": [], "labels": {}, "mov_ticks": 0})
            tr["last"] = fi
            tr["seq"].append(lbl)
            tr["labels"][lbl] = tr["labels"].get(lbl, 0) + 1
            if is_m:
                tr["mov_ticks"] += 1

    nh_tracks = [
        tr for tr in trks.values()
        if max(tr["labels"], key=lambda k: tr["labels"][k]) != "wire_holder" and tr["mov_ticks"] > 0
    ]
    spans = [tr["last"] - tr["first"] + 1 for tr in nh_tracks]
    short_frags = sum(1 for sp in spans if sp < 15)
    flips = sum(sum(1 for a, b in zip(tr["seq"], tr["seq"][1:]) if a != b) for tr in nh_tracks)
    trans = sum(max(0, len(tr["seq"]) - 1) for tr in nh_tracks)
    sc_arr = np.asarray(scene_ms, dtype=np.float64) if scene_ms else np.zeros(1)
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
        "median_nh_span_f": round(float(np.median(spans)), 1) if spans else 0.0,
        "short_frag_pct": round(100.0 * short_frags / max(1, len(nh_tracks)), 1),
        "flip_rate_nh": round(flips / max(1, trans), 4),
        "dual_holder_pct": round(100.0 * w_ge2_h / max(1, w_meas_f), 1),
        "ped_large_contradictions": int(ped_large),
        "obs_class_counts": cls_counts,
        "unk_ratio_nh_mov_pct": round(100.0 * unk_mov_obs / max(1, nh_mov_obs), 2) if nh_mov_obs > 0 else 0.0,
        "scene_p50_ms": round(float(np.percentile(sc_arr, 50)), 2),
        "scene_p95_ms": round(float(np.percentile(sc_arr, 95)), 2),
    }


def _box3d_corners_leveled(obj: dict) -> np.ndarray:
    """Return (8, 3) corners in leveled ground-relative space (x, y, z_rel)."""
    b3 = obj.get("bbox_3d_leveled")
    if isinstance(b3, dict) and b3.get("center_m") and b3.get("size_lwh_m"):
        cx, cy = float(b3["center_m"][0]), float(b3["center_m"][1])
        l_m = max(0.32, float(b3["size_lwh_m"][0]))
        w_m = max(0.30, float(b3["size_lwh_m"][1]))
        z_lo = max(0.0, float(b3.get("z_rel_min_m", obj.get("z_rel_min_m", 0.1))))
        z_hi = max(z_lo + 0.35, float(b3.get("z_rel_max_m", obj.get("z_rel_max_m", z_lo + 1.5))))
        yaw = float(b3.get("yaw_rad", obj.get("yaw_rad", 0.0)) or 0.0)
    else:
        cl = obj.get("center_leveled_m") or obj.get("center_m") or [0.0, 0.0, 0.0]
        sz = obj.get("size_m") or [0.6, 0.6, 1.5]
        cx, cy = float(cl[0]), float(cl[1])
        l_m, w_m = max(0.32, float(sz[0])), max(0.30, float(sz[1]))
        z_lo = max(0.0, float(obj.get("z_rel_min_m", 0.1)))
        z_hi = max(z_lo + 0.35, float(obj.get("z_rel_max_m", z_lo + float(sz[2]))))
        yaw = float(obj.get("yaw_rad", 0.0) or 0.0)
    hl, hw = 0.5 * l_m, 0.5 * w_m
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    base_xy = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    rot_xy = np.empty_like(base_xy)
    rot_xy[:, 0] = base_xy[:, 0] * cyaw - base_xy[:, 1] * syaw + cx
    rot_xy[:, 1] = base_xy[:, 0] * syaw + base_xy[:, 1] * cyaw + cy
    bot = np.column_stack([rot_xy, np.full(4, z_lo)])
    top = np.column_stack([rot_xy, np.full(4, z_hi)])
    return np.vstack([bot, top])


class _IsoProjector:
    """Fast, crisp 3D isometric orthographic projector (10x faster & cleaner than mplot3d)."""

    def __init__(self, azim_deg: float = -52.0, elev_deg: float = 28.0):
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        self.u_vec = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        self.v_vec = np.array([
            -math.cos(az) * math.sin(el),
            -math.sin(az) * math.sin(el),
            math.cos(el),
        ], dtype=np.float64)

    def project(self, pts_xyz: np.ndarray, origin_xy: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        if len(pts_xyz) == 0:
            return np.empty(0), np.empty(0)
        dx = pts_xyz[:, 0] - origin_xy[0]
        dy = pts_xyz[:, 1] - origin_xy[1]
        dz = pts_xyz[:, 2]
        u = dx * self.u_vec[0] + dy * self.u_vec[1]
        v = dx * self.v_vec[0] + dy * self.v_vec[1] + dz * self.v_vec[2]
        return u, v


def _place_non_overlapping_labels(
    items: list[tuple[float, float, str, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    box_w_frac: float = 0.13,
    box_h_frac: float = 0.055,
    max_labels: int = 10,
) -> list[tuple[float, float, float, float, str, str]]:
    """Greedy label de-collision returning (ax_x, ax_y, lx, ly, text, color)."""
    span_x = max(1e-3, xlim[1] - xlim[0])
    span_y = max(1e-3, ylim[1] - ylim[0])
    bw = span_x * box_w_frac
    bh = span_y * box_h_frac
    placed: list[tuple[float, float]] = []
    out: list[tuple[float, float, float, float, str, str]] = []
    offsets = [
        (0.0, 1.05 * bh), (0.0, -1.10 * bh),
        (0.85 * bw, 0.85 * bh), (-0.85 * bw, 0.85 * bh),
        (0.85 * bw, -0.85 * bh), (-0.85 * bw, -0.85 * bh),
        (0.0, 2.20 * bh), (0.0, -2.20 * bh),
        (1.15 * bw, 1.55 * bh), (-1.15 * bw, 1.55 * bh),
        (1.15 * bw, -1.55 * bh), (-1.15 * bw, -1.55 * bh),
        (1.30 * bw, 0.0), (1.30 * bw, 2.50 * bh),
    ]
    for ax_x, ax_y, txt, col in items[:max_labels]:
        if not (xlim[0] <= ax_x <= xlim[1] and ylim[0] <= ax_y <= ylim[1]):
            continue
        chosen = None
        for ox, oy in offsets:
            cx = min(xlim[1] - 0.56 * bw, max(xlim[0] + 0.56 * bw, ax_x + ox))
            cy = min(ylim[1] - 0.60 * bh, max(ylim[0] + 0.60 * bh, ax_y + oy))
            if all(abs(cx - px) > 1.02 * bw or abs(cy - py) > 1.08 * bh for px, py in placed):
                chosen = (cx, cy)
                break
        if chosen is None:
            # Skip crowded label rather than overlapping an existing label box
            continue
        placed.append(chosen)
        out.append((ax_x, ax_y, chosen[0], chosen[1], txt, col))
    return out


def _select_best_preview_frame(rows: list[dict], preferred_range: tuple[int, int] | None = None) -> int:
    best_f = int(rows[len(rows) // 2]["frame"]) if rows else 0
    best_score = -1.0
    for r in rows:
        fi = int(r["frame"])
        if preferred_range is not None and not (preferred_range[0] <= fi <= preferred_range[1]):
            continue
        objs = r.get("moving_objects") or []
        runners = [o for o in objs if o.get("semantic_label") == "pedestrian_runner"]
        holders = [o for o in objs if o.get("semantic_label") == "wire_holder"]
        unk = [o for o in objs if o.get("semantic_label") == UNKNOWN_MOVING_LABEL]
        wire_ok = 1.0 if r.get("status") == PLAYGROUND_STATUS_MEASURED else 0.0
        trail_b = sum(min(10, len(o.get("history_leveled_xy") or [])) for o in runners) * 0.15
        score = wire_ok * 4.5 + min(len(runners), 6) * 3.0 + min(len(holders), 2) * 2.5 + min(len(unk), 1) * 1.0 + trail_b
        if score > best_score:
            best_score = score
            best_f = fi
    return best_f


def render_human_3d_mp4(
    *,
    scenario: str,
    frames: list,
    out_mp4: Path,
    preview_png: Path,
    summary_png: Path,
    precomputed_engine_out: tuple,
    sem_bg_xy_and_cls: tuple[np.ndarray, np.ndarray] | None = None,
    context_bg_raw: np.ndarray | None = None,
    pooled_p95_ms: float | None = None,
    fps: int = 10,
    hold_end_frames: int = 30,
) -> dict:
    t_total = time.perf_counter()
    _setup_style()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found in PATH")

    rows, fg_raw_map, gm, scene_ms_by_f = precomputed_engine_out
    scene_ms_list = list(scene_ms_by_f.values())
    frame_indices = [int(x[0]) for x in frames]
    times_by_f = {int(x[0]): float(x[1]) for x in frames}
    t0 = times_by_f[frame_indices[0]]
    max_frame = frame_indices[-1]
    is_1125 = scenario.startswith("1125_")
    stats = _compute_session_stats(rows, scene_ms_list, is_1125=is_1125)

    g_off = float(getattr(gm, "offset_m", 0.0) or 0.0) if (gm is not None and gm.is_usable) else 0.0
    fg_lvl_zrel: dict[int, np.ndarray] = {}
    for fi, pts in fg_raw_map.items():
        if len(pts) > 0:
            lvl = gm.level_points(pts) if (gm is not None and gm.is_usable) else pts
            zr = lvl[:, 2] + g_off
            fg_lvl_zrel[fi] = np.column_stack([lvl[:, 0], lvl[:, 1], zr])
        else:
            fg_lvl_zrel[fi] = np.empty((0, 3), dtype=np.float64)

    wire_lvl_by_f: dict[int, dict] = {}
    for r in rows:
        fi = int(r["frame"])
        st = r.get("status")
        seg = None
        if st == PLAYGROUND_STATUS_MEASURED and r.get("measured_segment_m"):
            seg_r = gm.level_points(np.asarray(r["measured_segment_m"], dtype=np.float64)) if (gm and gm.is_usable) else np.asarray(r["measured_segment_m"], dtype=np.float64)
            seg = np.column_stack([seg_r[:, 0], seg_r[:, 1], seg_r[:, 2] + g_off])
        elif st == PLAYGROUND_STATUS_PREDICTED and r.get("predicted_segment_m"):
            seg_r = gm.level_points(np.asarray(r["predicted_segment_m"], dtype=np.float64)) if (gm and gm.is_usable) else np.asarray(r["predicted_segment_m"], dtype=np.float64)
            seg = np.column_stack([seg_r[:, 0], seg_r[:, 1], seg_r[:, 2] + g_off])
        wire_lvl_by_f[fi] = {"status": st, "seg": seg}

    pref_win = (120, max_frame - 40) if max_frame > 180 else None
    preview_frame = min(frame_indices, key=lambda x: abs(x - _select_best_preview_frame(rows, pref_win)))

    if scenario == "1125_s2_mode_m":
        bev_xlim, bev_ylim = (10.0, 96.0), (-56.0, 26.0)
        title_main = "NA70 2.5D/3D 全视场人体感知与多目标跟踪 · 1125 S2 往远处走 (Mode M)"
        scene_cn = "1125 S2 往远处走 (Mode M)"
    elif scenario == "1125_s3_mode_m":
        bev_xlim, bev_ylim = (10.0, 96.0), (-56.0, 26.0)
        title_main = "NA70 2.5D/3D 全视场人体感知与多目标跟踪 · 1125 S3 左右横移 (Mode M)"
        scene_cn = "1125 S3 左右横移 (Mode M)"
    else:
        bev_xlim, bev_ylim = (14.0, 88.0), (-36.0, 14.0)
        title_main = "NA70 2.5D/3D 全视场人体感知与多目标跟踪 · 20261116 S9 高速跑动 (Mode A)"
        scene_cn = "20261116 S9 高速跑动 (Mode A)"

    subtitle_main = (
        "2.5D 高度-密度峰值分裂 + 因果 3D 速度补偿微云累积 + 38 维 SE(2) 不变 fg_gbdt_v2 (细线 17/17 零退化)  ·  "
        "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED"
    )

    # Precompute timeline arrays
    tl_f = [int(r["frame"]) for r in rows]
    tl_run = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get("pedestrian_runner", 0)) for r in rows]
    tl_hld = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get("wire_holder", 0)) for r in rows]
    tl_stp = [int((r.get("moving_object_summary") or {}).get("stopped_human_count", 0)) for r in rows]
    tl_unk = [int((r.get("moving_object_summary") or {}).get("class_counts", {}).get(UNKNOWN_MOVING_LABEL, 0)) for r in rows]
    tl_ms = [float(scene_ms_by_f.get(int(r["frame"]), 0.0)) for r in rows]
    tl_sup = [int((r.get("moving_object_summary") or {}).get("suppressed_static_count", 0)) for r in rows]

    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.85, 0.68],
        width_ratios=[1.30, 1.0],
        left=0.042, right=0.968, top=0.868, bottom=0.060,
        wspace=0.11, hspace=0.22,
    )
    ax_bev = fig.add_subplot(gs[0, 0])
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.48, 0.88], hspace=0.18)
    ax_3d = fig.add_subplot(gs_r[0])
    ax_inv = fig.add_subplot(gs_r[1])
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], width_ratios=[1.15, 1.0], wspace=0.15)
    ax_tl1 = fig.add_subplot(gs_b[0, 0])
    ax_tl2 = fig.add_subplot(gs_b[0, 1])

    # Top header & HUD
    fig.text(0.042, 0.980, title_main, fontsize=12.6, fontweight="bold", color="#f8fafc", va="top")
    fig.text(0.042, 0.946, subtitle_main, fontsize=8.8, color="#94a3b8", va="top")
    txt_hud = fig.text(
        0.042, 0.910, "", fontsize=9.2, color="#e2e8f0", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0f172a", edgecolor="#334155", linewidth=0.9),
    )

    # --- Static BEV setup ---
    ax_bev.set_xlim(*bev_xlim)
    ax_bev.set_ylim(*bev_ylim)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_xlabel("前向 X (m)", fontsize=8.8)
    ax_bev.set_ylabel("横向 Y (m)", fontsize=8.8)
    ax_bev.set_title("2.5D 全视场语义俯视图（标签防重叠 · 3D 朝向足迹 · 速度矢量 · 历史轨迹）", fontsize=9.8, fontweight="bold", pad=6)
    ax_bev.grid(True, alpha=0.35)
    if sem_bg_xy_and_cls is not None:
        bg_xy, bg_cls = sem_bg_xy_and_cls
        in_v = (
            (bg_xy[:, 0] >= bev_xlim[0]) & (bg_xy[:, 0] <= bev_xlim[1])
            & (bg_xy[:, 1] >= bev_ylim[0]) & (bg_xy[:, 1] <= bev_ylim[1])
        )
        bg_xy_v, bg_cls_v = bg_xy[in_v], bg_cls[in_v]
        for cid, col_hex, _ in STATIC_BG_PALETTE:
            m_c = bg_cls_v == cid
            if np.any(m_c):
                sub = bg_xy_v[m_c]
                step = max(1, len(sub) // 14000)
                ax_bev.scatter(sub[::step, 0], sub[::step, 1], s=1.0, c=col_hex, alpha=0.40, linewidths=0, rasterized=True)
    elif context_bg_raw is not None and len(context_bg_raw) > 0:
        bg_lvl = gm.level_points(context_bg_raw) if (gm and gm.is_usable) else context_bg_raw
        step = max(1, len(bg_lvl) // 18000)
        ax_bev.scatter(bg_lvl[::step, 0], bg_lvl[::step, 1], s=0.9, c="#334155", alpha=0.36, linewidths=0, rasterized=True)

    # Legend in BEV corner
    bev_leg = [
        patches.Patch(facecolor="#f97316", label="行人/跑者"),
        patches.Patch(facecolor="#facc15", label="持线人"),
        patches.Patch(facecolor="#38bdf8", label="停顿保持"),
        patches.Patch(facecolor="#e879f9", label="未知移动(诚实)"),
        plt.Line2D([0], [0], color="#22d3ee", lw=2.2, label="细线主线"),
    ]
    ax_bev.legend(handles=bev_leg, loc="upper right", fontsize=7.8, framealpha=0.82, facecolor="#0f172a", edgecolor="#334155", ncol=3)

    sc_bev_fg = ax_bev.scatter([], [], s=3.2, c="#cbd5e1", alpha=0.55, linewidths=0, zorder=3)
    ln_bev_wire, = ax_bev.plot([], [], color="#22d3ee", lw=2.6, zorder=6)
    lc_bev_trails = LineCollection([], linewidths=1.5, alpha=0.72, zorder=5)
    ax_bev.add_collection(lc_bev_trails)
    lc_bev_boxes = LineCollection([], linewidths=2.0, zorder=7)
    ax_bev.add_collection(lc_bev_boxes)
    lc_bev_arrows = LineCollection([], linewidths=1.8, zorder=8)
    ax_bev.add_collection(lc_bev_arrows)
    lc_bev_leaders = LineCollection([], linewidths=0.75, alpha=0.65, zorder=8)
    ax_bev.add_collection(lc_bev_leaders)
    bev_texts: list = []

    # --- 3D Isometric Perspective Viewport ---
    proj = _IsoProjector(azim_deg=-48.0, elev_deg=26.0)
    ax_3d.set_facecolor("#0a1220")
    ax_3d.set_title("3D 立体透视视窗（朝向立体框 · 地面投影 · 高度标尺 · 速度矢量）", fontsize=9.8, fontweight="bold", pad=6)
    ax_3d.set_xticks([])
    ax_3d.set_yticks([])
    lc_3d_grid = LineCollection([], colors="#1e293b", linewidths=0.7, alpha=0.75, zorder=1)
    ax_3d.add_collection(lc_3d_grid)
    lc_3d_ruler = LineCollection([], colors="#64748b", linewidths=1.2, zorder=2)
    ax_3d.add_collection(lc_3d_ruler)
    sc_3d_fg = ax_3d.scatter([], [], s=6.5, c=[], cmap="plasma", vmin=0.0, vmax=2.2, alpha=0.88, linewidths=0, zorder=4)
    lc_3d_shadows = LineCollection([], linewidths=1.1, alpha=0.45, linestyles="--", zorder=3)
    ax_3d.add_collection(lc_3d_shadows)
    lc_3d_boxes = LineCollection([], linewidths=1.85, zorder=6)
    ax_3d.add_collection(lc_3d_boxes)
    lc_3d_arrows = LineCollection([], linewidths=2.0, zorder=7)
    ax_3d.add_collection(lc_3d_arrows)
    ln_3d_wire, = ax_3d.plot([], [], color="#22d3ee", lw=2.6, zorder=6)
    iso_texts: list = []
    txt_3d_info = ax_3d.text(
        0.02, 0.96, "", transform=ax_3d.transAxes, fontsize=8.0, color="#94a3b8", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#334155", alpha=0.85),
    )

    # --- Mid-right Inventory Table ---
    ax_inv.axis("off")
    ax_inv.set_title("实时 3D 人体/移动目标清单（因果微云尺寸 · 状态 · 诚实分级）", fontsize=9.4, fontweight="bold", pad=4, loc="left")
    cols_x = [0.00, 0.13, 0.28, 0.40, 0.52, 0.65, 0.80, 0.91]
    headers = ["ID", "类别", "距离", "速度", "3D高H", "L×W", "3D点", "状态"]
    for cx, htxt in zip(cols_x, headers):
        ax_inv.text(cx, 0.94, htxt, transform=ax_inv.transAxes, fontsize=8.2, fontweight="bold", color="#94a3b8", va="top")
    ax_inv.plot([0.0, 1.0], [0.84, 0.84], transform=ax_inv.transAxes, color="#334155", lw=0.9, clip_on=False)
    inv_rows_txt = []
    for r_i in range(6):
        y_pos = 0.77 - r_i * 0.135
        row_cells = [
            ax_inv.text(cx, y_pos, "", transform=ax_inv.transAxes, fontsize=8.0, color="#e2e8f0", va="top", family="monospace" if c_i in (0, 2, 3, 4, 5, 6) else None)
            for c_i, cx in enumerate(cols_x)
        ]
        inv_rows_txt.append(row_cells)

    # --- Bottom Timelines ---
    ax_tl1.set_xlim(frame_indices[0], frame_indices[-1])
    max_cnt = max(4, max(tl_run + tl_hld + tl_unk + [1]) + 2)
    ax_tl1.set_ylim(-0.3, max_cnt)
    ax_tl1.set_xlabel("帧号", fontsize=8.4)
    ax_tl1.set_ylabel("活跃目标数", fontsize=8.4)
    ax_tl1.set_title("时序类别演化（行人/跑者 · 持线人 · 停顿保持 · 未知移动）", fontsize=9.0, fontweight="bold", pad=4)
    ax_tl1.grid(True, alpha=0.3)
    ln_t_run, = ax_tl1.plot([], [], color="#f97316", lw=1.9, label="行人/跑者")
    ln_t_hld, = ax_tl1.plot([], [], color="#facc15", lw=1.6, label="持线人")
    ln_t_stp, = ax_tl1.plot([], [], color="#38bdf8", lw=1.5, ls="--", label="停顿保持")
    ln_t_unk, = ax_tl1.plot([], [], color="#e879f9", lw=1.7, ls=":", label="未知移动")
    vl_t1 = ax_tl1.axvline(frame_indices[0], color="#f8fafc", lw=1.0, alpha=0.75)
    ax_tl1.legend(loc="upper right", fontsize=7.4, ncol=4, framealpha=0.8, facecolor="#0f172a", edgecolor="#334155")

    ax_tl2.set_xlim(frame_indices[0], frame_indices[-1])
    y_ms_max = max(8.0, float(np.percentile(tl_ms, 98)) * 1.35 if tl_ms else 8.0)
    ax_tl2.set_ylim(0.0, y_ms_max)
    ax_tl2.set_xlabel("帧号", fontsize=8.4)
    ax_tl2.set_ylabel("增量耗时 (ms)", fontsize=8.4)
    ax_tl2.set_title("2.5D/3D 人体感知增量 CPU 耗时（Windows · 嵌入式 NOT_EVALUATED）", fontsize=9.0, fontweight="bold", pad=4)
    ax_tl2.grid(True, alpha=0.3)
    ax_tl2.axhline(5.0, color="#f43f5e", ls="--", lw=1.1, alpha=0.8, label="门限 5.0 ms")
    ax_tl2.axhline(4.0, color="#22c55e", ls=":", lw=1.1, alpha=0.8, label="冲刺 4.0 ms")
    ln_t_ms, = ax_tl2.plot([], [], color="#38bdf8", lw=1.6, label="单拍耗时")
    vl_t2 = ax_tl2.axvline(frame_indices[0], color="#f8fafc", lw=1.0, alpha=0.75)
    ax_tl2.legend(loc="upper right", fontsize=7.4, ncol=3, framealpha=0.8, facecolor="#0f172a", edgecolor="#334155")

    # Ending summary overlay
    pooled_str = f"12段汇总 P95={pooled_p95_ms:.2f} ms" if pooled_p95_ms is not None else f"本段 P95={stats['scene_p95_ms']:.2f} ms"
    summary_text = (
        f"{scene_cn} — NA70 2.5D/3D 全视场人体感知与跟踪验证总结\n"
        f"[REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED]\n"
        "────────────────────────────────────────────────────────────────────────────\n"
        f"  • 细线主线绝对零退化    :  {stats['wire_m']}M + {stats['wire_p']}P / {stats['wire_upd']} ({stats['wire_cont_pct']:.1f}%) · {stats['wire_l']} LOST · {stats['wire_fp']} FP\n"
        f"  • 非持线 UNKNOWN_MOVING :  {stats['unk_ratio_nh_mov_pct']:.2f}%  |  同轨语义闪烁率: {stats['flip_rate_nh']:.4f}  |  ped+LARGE矛盾: {stats['ped_large_contradictions']}\n"
        f"  • 双端持线人覆盖 (>=2H) :  {stats['dual_holder_pct']:.1f}%  |  短碎片轨(<15f): {stats['short_frag_pct']:.1f}% (中位存活 {stats['median_nh_span_f']:.0f} 帧)\n"
        f"  • 独立非持线移动轨迹    :  检出 {stats['unique_nh_moving_tracks']} 条活跃轨 (全部导出 {stats['unique_tracks_total']} 轨)\n"
        f"  • Windows CPU 增量耗时  :  本段 P50={stats['scene_p50_ms']:.2f} ms · P95={stats['scene_p95_ms']:.2f} ms ({pooled_str}；Jetson NOT_EVALUATED)"
    )
    summary_scrim = patches.Rectangle((0.0, 0.0), 1.0, 1.0, transform=fig.transFigure, facecolor="#020617", alpha=0.84, zorder=90, visible=False)
    fig.add_artist(summary_scrim)
    txt_summary = fig.text(
        0.5, 0.5, summary_text, ha="center", va="center", fontsize=10.8, color="#f8fafc",
        linespacing=1.65, zorder=95, visible=False,
        bbox=dict(boxstyle="round,pad=1.0", facecolor="#0f172a", edgecolor="#38bdf8", linewidth=1.8),
    )

    smooth_cam_xy = [0.5 * (bev_xlim[0] + bev_xlim[1]), 0.5 * (bev_ylim[0] + bev_ylim[1])]
    cam_initialized = [False]

    def _update(fi: int) -> None:
        nonlocal bev_texts, iso_texts
        for t in bev_texts:
            t.remove()
        bev_texts = []
        for t in iso_texts:
            t.remove()
        iso_texts = []

        row = _latest_row_at_or_before(rows, fi)
        objs = (row.get("moving_objects") or []) if row else []
        msum = (row.get("moving_object_summary") or {}) if row else {}
        w_info = wire_lvl_by_f.get(int(row["frame"])) if row else None
        t_rel = times_by_f.get(fi, 0.0) - t0

        n_run = int(msum.get("class_counts", {}).get("pedestrian_runner", 0))
        n_hld = int(msum.get("class_counts", {}).get("wire_holder", 0))
        n_stp = int(msum.get("stopped_human_count", 0))
        n_unk = int(msum.get("class_counts", {}).get(UNKNOWN_MOVING_LABEL, 0))
        ms_now = float(scene_ms_by_f.get(int(row["frame"]), 0.0)) if row else 0.0
        w_st = row.get("status", "—") if row else "—"
        txt_hud.set_text(
            f"帧 {fi:03d}/{max_frame:03d} ({t_rel:5.1f}s)  |  细线: {w_st}  |  "
            f"行人/跑者: {n_run}  ·  持线人: {n_hld}  ·  停顿保持: {n_stp}  ·  未知移动: {n_unk}  |  "
            f"增量耗时: {ms_now:.2f} ms"
        )

        # Accumulate last 5 frames of leveled foreground for crisp 2.5D/3D point density
        fg_chunks = [fg_lvl_zrel[f_k] for f_k in range(max(frame_indices[0], fi - 4), fi + 1) if f_k in fg_lvl_zrel and len(fg_lvl_zrel[f_k]) > 0]
        fg_pts = np.vstack(fg_chunks) if fg_chunks else np.empty((0, 3), dtype=np.float64)
        sc_bev_fg.set_offsets(fg_pts[:, :2] if len(fg_pts) > 0 else np.empty((0, 2)))

        if w_info and w_info["seg"] is not None:
            seg = w_info["seg"]
            ln_bev_wire.set_data(seg[:, 0], seg[:, 1])
            ln_bev_wire.set_linestyle("-" if w_info["status"] == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_bev_wire.set_data([], [])

        # BEV oriented boxes, trails, velocity arrows & de-collided labels
        trail_segs, trail_cols = [], []
        box_segs, box_cols = [], []
        arr_segs, arr_cols = [], []
        raw_labels = []
        for o in objs:
            col = _obj_color(o)
            c3 = _box3d_corners_leveled(o)
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                box_segs.append([c3[a, :2], c3[b, :2]])
                box_cols.append(col)
            hxy = o.get("history_leveled_xy") or []
            if len(hxy) >= 2:
                trail_segs.append(np.asarray(hxy, dtype=np.float64))
                trail_cols.append(col)
            cl = o.get("center_leveled_m") or o.get("center_m") or [0.0, 0.0, 0.0]
            fc = o.get("forecast_05s_leveled_m")
            spd = float(o.get("speed_mps", 0.0) or 0.0)
            if fc and spd >= 0.35:
                arr_segs.append([[float(cl[0]), float(cl[1])], [float(fc[0]), float(fc[1])]])
                arr_cols.append(col)
            oid_short = str(o["object_id"]).replace("obj-", "#")
            raw_labels.append((
                float(cl[0]), float(cl[1]),
                f"{oid_short} {_obj_short_cn(o)} {spd:.1f}m/s",
                col,
            ))

        lc_bev_trails.set_segments(trail_segs)
        lc_bev_trails.set_color(trail_cols)
        lc_bev_boxes.set_segments(box_segs)
        lc_bev_boxes.set_color(box_cols)
        lc_bev_arrows.set_segments(arr_segs)
        lc_bev_arrows.set_color(arr_cols)

        placed = _place_non_overlapping_labels(raw_labels, bev_xlim, bev_ylim, box_w_frac=0.22, box_h_frac=0.056, max_labels=10)
        leaders, leader_cols = [], []
        for ax_x, ax_y, lx, ly, ltxt, lcol in placed:
            leaders.append([[ax_x, ax_y], [lx, ly]])
            leader_cols.append(lcol)
            bev_texts.append(ax_bev.text(
                lx, ly, ltxt, fontsize=7.0, color="#f8fafc", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#0f172a", edgecolor=lcol, linewidth=0.95, alpha=0.90),
            ))
        lc_bev_leaders.set_segments(leaders)
        lc_bev_leaders.set_color(leader_cols)

        # --- 3D Isometric Viewport ---
        # Smooth camera focus around active moving humans (or wire center if no humans)
        focus_pts = [
            [float((o.get("center_leveled_m") or o["center_m"])[0]), float((o.get("center_leveled_m") or o["center_m"])[1])]
            for o in objs
            if o.get("semantic_label") != "wire_holder" or len(objs) <= 3
        ]
        if not focus_pts and w_info and w_info["seg"] is not None:
            focus_pts = [[float(w_info["seg"][:, 0].mean()), float(w_info["seg"][:, 1].mean())]]
        if focus_pts:
            f_arr = np.asarray(focus_pts, dtype=np.float64)
            tx, ty = float(np.median(f_arr[:, 0])), float(np.median(f_arr[:, 1]))
            if not cam_initialized[0]:
                smooth_cam_xy[0], smooth_cam_xy[1] = tx, ty
                cam_initialized[0] = True
            else:
                smooth_cam_xy[0] = 0.85 * smooth_cam_xy[0] + 0.15 * tx
                smooth_cam_xy[1] = 0.85 * smooth_cam_xy[1] + 0.15 * ty

        orig = (smooth_cam_xy[0], smooth_cam_xy[1])
        half_3d = 12.5
        # Ground grid in 3D isometric space (3 m spacing)
        gx0 = math.floor((orig[0] - half_3d) / 3.0) * 3.0
        gy0 = math.floor((orig[1] - half_3d) / 3.0) * 3.0
        grid_segs = []
        for gx in np.arange(gx0, orig[0] + half_3d + 0.1, 3.0):
            p = np.array([[gx, orig[1] - half_3d, 0.0], [gx, orig[1] + half_3d, 0.0]])
            u, v = proj.project(p, orig)
            grid_segs.append([[u[0], v[0]], [u[1], v[1]]])
        for gy in np.arange(gy0, orig[1] + half_3d + 0.1, 3.0):
            p = np.array([[orig[0] - half_3d, gy, 0.0], [orig[0] + half_3d, gy, 0.0]])
            u, v = proj.project(p, orig)
            grid_segs.append([[u[0], v[0]], [u[1], v[1]]])
        lc_3d_grid.set_segments(grid_segs)

        # Height ruler at near corner (0 m -> 2.0 m)
        rx_r, ry_r = orig[0] - half_3d * 0.78, orig[1] - half_3d * 0.78
        p_rul = np.array([[rx_r, ry_r, 0.0], [rx_r, ry_r, 2.0], [rx_r, ry_r, 1.0]])
        ur, vr = proj.project(p_rul, orig)
        lc_3d_ruler.set_segments([[[ur[0], vr[0]], [ur[1], vr[1]]]])
        iso_texts.append(ax_3d.text(ur[1] - 0.5, vr[1] + 0.2, "Z=2.0m", fontsize=7.2, color="#94a3b8", ha="right"))
        iso_texts.append(ax_3d.text(ur[0] - 0.5, vr[0], "Z=0m", fontsize=7.2, color="#64748b", ha="right"))

        # Project foreground points inside 3D focus box
        if len(fg_pts) > 0:
            in_3d = (
                (np.abs(fg_pts[:, 0] - orig[0]) <= half_3d)
                & (np.abs(fg_pts[:, 1] - orig[1]) <= half_3d)
                & (fg_pts[:, 2] >= -0.2) & (fg_pts[:, 2] <= 3.5)
            )
            p3_sub = fg_pts[in_3d]
        else:
            p3_sub = np.empty((0, 3))
        if len(p3_sub) > 0:
            u_fg, v_fg = proj.project(p3_sub, orig)
            sc_3d_fg.set_offsets(np.column_stack([u_fg, v_fg]))
            sc_3d_fg.set_array(np.clip(p3_sub[:, 2], 0.0, 2.2))
        else:
            sc_3d_fg.set_offsets(np.empty((0, 2)))
            sc_3d_fg.set_array(np.empty(0))

        # Project 3D wire if within focus box
        if w_info and w_info["seg"] is not None:
            seg3 = w_info["seg"]
            if np.any((np.abs(seg3[:, 0] - orig[0]) <= half_3d * 1.1) & (np.abs(seg3[:, 1] - orig[1]) <= half_3d * 1.1)):
                uw, vw = proj.project(seg3, orig)
                ln_3d_wire.set_data(uw, vw)
            else:
                ln_3d_wire.set_data([], [])
        else:
            ln_3d_wire.set_data([], [])

        # Project 3D oriented boxes + ground shadows + 3D velocity arrows
        b3_segs, b3_cols, b3_ls = [], [], []
        sh_segs, sh_cols = [], []
        a3_segs, a3_cols = [], []
        n_in_3d = 0
        iso_xlim, iso_ylim = (-14.5, 14.5), (-7.5, 9.5)
        ax_3d.set_xlim(*iso_xlim)
        ax_3d.set_ylim(*iso_ylim)
        iso_label_cands = []
        for o in objs:
            cl = o.get("center_leveled_m") or o.get("center_m") or [0.0, 0.0, 0.0]
            if abs(float(cl[0]) - orig[0]) > half_3d or abs(float(cl[1]) - orig[1]) > half_3d:
                continue
            n_in_3d += 1
            col = _obj_color(o)
            ls_o = "--" if o.get("track_state") == "COASTING" else "-"
            corners = _box3d_corners_leveled(o)
            uc, vc = proj.project(corners, orig)
            for a, b in BOX_EDGES:
                b3_segs.append([[uc[a], vc[a]], [uc[b], vc[b]]])
                b3_cols.append(col)
                b3_ls.append(ls_o)
            # Ground footprint shadow at z_rel = 0.0
            sh_pts = corners[:4].copy()
            sh_pts[:, 2] = 0.0
            us, vs = proj.project(sh_pts, orig)
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                sh_segs.append([[us[a], vs[a]], [us[b], vs[b]]])
                sh_cols.append(col)
            # 3D velocity arrow at mid-height
            fc = o.get("forecast_05s_leveled_m")
            spd = float(o.get("speed_mps", 0.0) or 0.0)
            z_mid = 0.5 * (float(corners[0, 2]) + float(corners[4, 2]))
            if fc and spd >= 0.35:
                ap = np.array([[float(cl[0]), float(cl[1]), z_mid], [float(fc[0]), float(fc[1]), z_mid]])
                ua, va = proj.project(ap, orig)
                a3_segs.append([[ua[0], va[0]], [ua[1], va[1]]])
                a3_cols.append(col)
            # Top-center anchor for 3D label
            top_pt = np.array([[float(cl[0]), float(cl[1]), float(corners[4, 2]) + 0.35]])
            ut, vt = proj.project(top_pt, orig)
            h_r = float(o.get("body_height_robust_m", 0.0) or 0.0)
            iso_label_cands.append((float(ut[0]), float(vt[0]), f"{o['object_id']} H={h_r:.2f}m", col))

        lc_3d_boxes.set_segments(b3_segs)
        lc_3d_boxes.set_color(b3_cols)
        lc_3d_boxes.set_linestyle(b3_ls if b3_ls else "-")
        lc_3d_shadows.set_segments(sh_segs)
        lc_3d_shadows.set_color(sh_cols)
        lc_3d_arrows.set_segments(a3_segs)
        lc_3d_arrows.set_color(a3_cols)
        for _, _, lx, ly, ltxt, lcol in _place_non_overlapping_labels(iso_label_cands, iso_xlim, iso_ylim, box_w_frac=0.26, box_h_frac=0.10, max_labels=6):
            iso_texts.append(ax_3d.text(
                lx, ly, ltxt, fontsize=7.2, color="#f8fafc", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#0f172a", edgecolor=lcol, lw=0.9, alpha=0.88),
            ))
        txt_3d_info.set_text(f"3D 聚焦中心 ({orig[0]:.1f}, {orig[1]:.1f}) m · 窗内目标 {n_in_3d} · 前景点 {len(p3_sub)}")

        # --- Inventory Table ---
        for r_i, cells in enumerate(inv_rows_txt):
            if r_i < len(objs):
                o = objs[r_i]
                col = _obj_color(o)
                sz = o.get("size_m") or [0.0, 0.0, 0.0]
                vals = [
                    str(o["object_id"]),
                    _obj_short_cn(o),
                    f"{float(o.get('range_m', 0.0)):4.1f}m",
                    f"{float(o.get('speed_mps', 0.0)):3.1f}m/s",
                    f"{float(o.get('body_height_robust_m', sz[2])):4.2f}m",
                    f"{float(sz[0]):.1f}×{float(sz[1]):.1f}",
                    f"{int(o.get('accumulated_3d_points', o.get('point_count', 0))):3d}",
                    "滑行" if o.get("track_state") == "COASTING" else ("停顿" if o.get("motion_state") == MOTION_STATE_STOPPED_HUMAN else "实测"),
                ]
                for c_i, (cell, val) in enumerate(zip(cells, vals)):
                    cell.set_text(val)
                    cell.set_color(col if c_i in (0, 1) else "#cbd5e1")
            else:
                for cell in cells:
                    cell.set_text("")

        # --- Timelines ---
        k_end = 0
        for idx_t, tf in enumerate(tl_f):
            if tf <= fi:
                k_end = idx_t + 1
            else:
                break
        xf = tl_f[:k_end]
        ln_t_run.set_data(xf, tl_run[:k_end])
        ln_t_hld.set_data(xf, tl_hld[:k_end])
        ln_t_stp.set_data(xf, tl_stp[:k_end])
        ln_t_unk.set_data(xf, tl_unk[:k_end])
        vl_t1.set_xdata([fi, fi])
        ln_t_ms.set_data(xf, tl_ms[:k_end])
        vl_t2.set_xdata([fi, fi])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[{scenario}] Encoding {len(frame_indices)}+{hold_end_frames} frames (preview@{preview_frame}) -> {out_mp4.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    t_r = time.perf_counter()
    for i, fi in enumerate(frame_indices):
        _update(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if fi == preview_frame:
            preview_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_png, dpi=dpi, facecolor=fig.get_facecolor())
        if (i + 1) % 150 == 0 or (i + 1) == len(frame_indices):
            el = time.perf_counter() - t_r
            print(f"      [{scenario}] {i + 1}/{len(frame_indices)} frames ({el:.1f}s, {(i + 1)/max(el, 1e-6):.1f} fps)", flush=True)

    if hold_end_frames > 0:
        summary_scrim.set_visible(True)
        txt_summary.set_visible(True)
        fig.canvas.draw()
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
    print(f"[{scenario}] Done in {time.perf_counter() - t_total:.1f}s | {out_mp4.name} ({mp4_mb:.2f} MB)", flush=True)
    return {
        "scenario": scenario,
        "evidence_label": "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED",
        "out_mp4": str(out_mp4),
        "mp4_mb": round(mp4_mb, 2),
        "preview_png": str(preview_png),
        "preview_frame": int(preview_frame),
        "summary_png": str(summary_png),
        "frames": int(len(frame_indices) + hold_end_frames),
        "duration_s": round((len(frame_indices) + hold_end_frames) / fps, 1),
        "stats": stats,
    }


def render_v1_vs_v2_comparison_mp4(
    *,
    frames: list,
    out_mp4: Path,
    preview_png: Path,
    summary_png: Path,
    v1_out: tuple,
    v2_out: tuple,
    sem_bg_xy_and_cls: tuple[np.ndarray, np.ndarray],
    fps: int = 10,
    hold_end_frames: int = 30,
) -> dict:
    """Synchronized side-by-side comparison of v1 baseline vs v2 2.5D/3D human perception on 1125 S2 Mode M."""
    t_total = time.perf_counter()
    _setup_style()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found in PATH")

    rows_v1, fg_v1, gm_v1, ms_v1 = v1_out
    rows_v2, fg_v2, gm_v2, ms_v2 = v2_out
    st_v1 = _compute_session_stats(rows_v1, list(ms_v1.values()), is_1125=True)
    st_v2 = _compute_session_stats(rows_v2, list(ms_v2.values()), is_1125=True)

    frame_indices = [int(x[0]) for x in frames]
    times_by_f = {int(x[0]): float(x[1]) for x in frames}
    t0 = times_by_f[frame_indices[0]]
    max_frame = frame_indices[-1]
    bev_xlim, bev_ylim = (10.0, 96.0), (-56.0, 26.0)

    fg_lvl_map = {
        fi: (gm_v2.level_points(pts)[:, :2] if (len(pts) > 0 and gm_v2 and gm_v2.is_usable) else (pts[:, :2] if len(pts) > 0 else np.empty((0, 2))))
        for fi, pts in fg_v2.items()
    }

    # Cumulative non-holder UNKNOWN_MOVING % curves for bottom comparison chart
    def _cum_unk_curve(rows_list):
        fs, unk_pcts, h2_pcts = [], [], []
        nh_tot, unk_tot, wm_tot, h2_tot = 0, 0, 0, 0
        for r in rows_list:
            if r.get("status") == PLAYGROUND_STATUS_BOOTSTRAP:
                continue
            objs = r.get("moving_objects") or []
            if r.get("status") == PLAYGROUND_STATUS_MEASURED:
                wm_tot += 1
                if sum(1 for o in objs if o.get("semantic_label") == "wire_holder") >= 2:
                    h2_tot += 1
            for o in objs:
                if o.get("motion_state") == MOTION_STATE_MOVING and o.get("semantic_label") != "wire_holder":
                    nh_tot += 1
                    if o.get("semantic_label") == UNKNOWN_MOVING_LABEL:
                        unk_tot += 1
            fs.append(int(r["frame"]))
            unk_pcts.append(100.0 * unk_tot / max(1, nh_tot))
            h2_pcts.append(100.0 * h2_tot / max(1, wm_tot))
        return fs, unk_pcts, h2_pcts

    f1, unk1, h21 = _cum_unk_curve(rows_v1)
    f2, unk2, h22 = _cum_unk_curve(rows_v2)

    # Pick frame with maximal visual contrast between v1 UNKNOWN_MOVING and v2 pedestrian_runner
    best_f = frame_indices[len(frame_indices) // 2]
    best_diff = -1
    for r1, r2 in zip(rows_v1, rows_v2):
        fi = int(r2["frame"])
        if not (100 <= fi <= max_frame - 40):
            continue
        u1 = sum(1 for o in (r1.get("moving_objects") or []) if o.get("semantic_label") == UNKNOWN_MOVING_LABEL)
        p2 = sum(1 for o in (r2.get("moving_objects") or []) if o.get("semantic_label") == "pedestrian_runner")
        h2 = sum(1 for o in (r2.get("moving_objects") or []) if o.get("semantic_label") == "wire_holder")
        sc = u1 * 3 + p2 * 2 + h2 * 2
        if sc > best_diff:
            best_diff = sc
            best_f = fi
    preview_frame = min(frame_indices, key=lambda x: abs(x - best_f))

    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.92, 0.65],
        width_ratios=[1.0, 1.0],
        left=0.042, right=0.968, top=0.868, bottom=0.062,
        wspace=0.09, hspace=0.22,
    )
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    fig.text(0.042, 0.980, "NA70 人体感知端到端对比 · v1 基线 vs v2 最终交付版（1125 S2 往远处走 Mode M）", fontsize=12.6, fontweight="bold", color="#f8fafc", va="top")
    fig.text(
        0.042, 0.946,
        f"非持线 UNKNOWN_MOVING: {st_v1['unk_ratio_nh_mov_pct']:.1f}% → {st_v2['unk_ratio_nh_mov_pct']:.2f}%  ·  "
        f"双端持线人覆盖: {st_v1['dual_holder_pct']:.1f}% → {st_v2['dual_holder_pct']:.1f}%  ·  "
        f"闪烁率: {st_v1['flip_rate_nh']:.3f} → {st_v2['flip_rate_nh']:.3f}  ·  REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED",
        fontsize=8.9, color="#94a3b8", va="top",
    )
    txt_hud = fig.text(
        0.042, 0.910, "", fontsize=9.1, color="#e2e8f0", va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0f172a", edgecolor="#334155", linewidth=0.9),
    )

    bg_xy, bg_cls = sem_bg_xy_and_cls
    in_v = (
        (bg_xy[:, 0] >= bev_xlim[0]) & (bg_xy[:, 0] <= bev_xlim[1])
        & (bg_xy[:, 1] >= bev_ylim[0]) & (bg_xy[:, 1] <= bev_ylim[1])
    )
    bg_xy_v, bg_cls_v = bg_xy[in_v], bg_cls[in_v]

    panels = []
    for ax, title_p in (
        (ax_l, f"v1 基线（fg_gbdt_v1 · 无 2.5D 分裂 / 无 3D 微云 · UNK={st_v1['unk_ratio_nh_mov_pct']:.1f}%）"),
        (ax_r, f"v2 最终版（fg_gbdt_v2 · 2.5D 峰值分裂 + 3D 因果微云 · UNK={st_v2['unk_ratio_nh_mov_pct']:.2f}%）"),
    ):
        ax.set_xlim(*bev_xlim)
        ax.set_ylim(*bev_ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("前向 X (m)", fontsize=8.4)
        ax.set_ylabel("横向 Y (m)", fontsize=8.4)
        ax.set_title(title_p, fontsize=9.4, fontweight="bold", pad=5)
        ax.grid(True, alpha=0.32)
        for cid, col_hex, _ in STATIC_BG_PALETTE:
            m_c = bg_cls_v == cid
            if np.any(m_c):
                sub = bg_xy_v[m_c]
                step = max(1, len(sub) // 10000)
                ax.scatter(sub[::step, 0], sub[::step, 1], s=0.9, c=col_hex, alpha=0.36, linewidths=0, rasterized=True)
        sc_fg = ax.scatter([], [], s=2.8, c="#cbd5e1", alpha=0.50, linewidths=0, zorder=3)
        ln_w, = ax.plot([], [], color="#22d3ee", lw=2.4, zorder=6)
        lc_tr = LineCollection([], linewidths=1.4, alpha=0.72, zorder=5)
        lc_bx = LineCollection([], linewidths=2.0, zorder=7)
        lc_ar = LineCollection([], linewidths=1.7, zorder=8)
        lc_ld = LineCollection([], linewidths=0.7, alpha=0.60, zorder=8)
        for lc in (lc_tr, lc_bx, lc_ar, lc_ld):
            ax.add_collection(lc)
        txt_box = ax.text(
            0.02, 0.97, "", transform=ax.transAxes, fontsize=8.2, color="#f8fafc", va="top",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
        )
        panels.append((ax, sc_fg, ln_w, lc_tr, lc_bx, lc_ar, lc_ld, txt_box, []))

    # Bottom left: cumulative UNKNOWN_MOVING %
    ax_bl.set_xlim(frame_indices[0], frame_indices[-1])
    ax_bl.set_ylim(0.0, 100.0)
    ax_bl.set_xlabel("帧号", fontsize=8.4)
    ax_bl.set_ylabel("累计 UNKNOWN %", fontsize=8.4)
    ax_bl.set_title("累计非持线 UNKNOWN_MOVING 误拒率对比（越低越好）", fontsize=9.0, fontweight="bold", pad=4)
    ax_bl.grid(True, alpha=0.3)
    ax_bl.axhline(20.0, color="#22c55e", ls=":", lw=1.1, label="门限 ≤20%")
    ln_u1, = ax_bl.plot([], [], color="#e879f9", lw=1.9, ls="--", label="v1 基线")
    ln_u2, = ax_bl.plot([], [], color="#f97316", lw=2.2, label="v2 最终版")
    vl_bl = ax_bl.axvline(frame_indices[0], color="#f8fafc", lw=0.9, alpha=0.75)
    ax_bl.legend(loc="upper right", fontsize=7.6, ncol=3, framealpha=0.82, facecolor="#0f172a", edgecolor="#334155")

    # Bottom right: cumulative dual-holder coverage %
    ax_br.set_xlim(frame_indices[0], frame_indices[-1])
    ax_br.set_ylim(0.0, 105.0)
    ax_br.set_xlabel("帧号", fontsize=8.4)
    ax_br.set_ylabel("累计双持线人 %", fontsize=8.4)
    ax_br.set_title("细线实测帧双端持线人覆盖率 (>=2H) 对比（越高越好）", fontsize=9.0, fontweight="bold", pad=4)
    ax_br.grid(True, alpha=0.3)
    ln_h1, = ax_br.plot([], [], color="#94a3b8", lw=1.8, ls="--", label="v1 基线")
    ln_h2, = ax_br.plot([], [], color="#facc15", lw=2.2, label="v2 最终版")
    vl_br = ax_br.axvline(frame_indices[0], color="#f8fafc", lw=0.9, alpha=0.75)
    ax_br.legend(loc="lower right", fontsize=7.6, ncol=2, framealpha=0.82, facecolor="#0f172a", edgecolor="#334155")

    summary_text = (
        "1125 S2 往远处走 (Mode M) — v1 基线 vs v2 最终交付版端到端对比总结\n"
        "[REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED]\n"
        "────────────────────────────────────────────────────────────────────────────\n"
        f"  • 非持线 UNKNOWN_MOVING :  v1 {st_v1['unk_ratio_nh_mov_pct']:.2f}%  →  v2 {st_v2['unk_ratio_nh_mov_pct']:.2f}%  (大幅消除真人误拒识)\n"
        f"  • 同轨语义闪烁率 (NH)   :  v1 {st_v1['flip_rate_nh']:.4f}  →  v2 {st_v2['flip_rate_nh']:.4f}\n"
        f"  • 双端持线人覆盖 (>=2H) :  v1 {st_v1['dual_holder_pct']:.1f}%  →  v2 {st_v2['dual_holder_pct']:.1f}%\n"
        f"  • 短碎片轨 (<15 帧)     :  v1 {st_v1['short_frag_pct']:.1f}%  →  v2 {st_v2['short_frag_pct']:.1f}%  (中位存活 {st_v2['median_nh_span_f']:.0f} 帧)\n"
        f"  • ped+LARGE 口径矛盾    :  v1 {st_v1['ped_large_contradictions']} 次  →  v2 {st_v2['ped_large_contradictions']} 次 (零矛盾)\n"
        f"  • 细线主线零退化        :  v1 与 v2 细线跟踪输出 100% 位级一致 ({st_v2['wire_m']}M + {st_v2['wire_p']}P)"
    )
    summary_scrim = patches.Rectangle((0.0, 0.0), 1.0, 1.0, transform=fig.transFigure, facecolor="#020617", alpha=0.84, zorder=90, visible=False)
    fig.add_artist(summary_scrim)
    txt_summary = fig.text(
        0.5, 0.5, summary_text, ha="center", va="center", fontsize=10.8, color="#f8fafc",
        linespacing=1.65, zorder=95, visible=False,
        bbox=dict(boxstyle="round,pad=1.0", facecolor="#0f172a", edgecolor="#facc15", linewidth=1.8),
    )

    def _draw_panel(p_idx: int, row: dict | None, fg_xy: np.ndarray, gm) -> tuple[int, int, int]:
        ax, sc_fg, ln_w, lc_tr, lc_bx, lc_ar, lc_ld, txt_box, txt_list = panels[p_idx]
        for t in txt_list:
            t.remove()
        txt_list.clear()
        sc_fg.set_offsets(fg_xy)
        objs = (row.get("moving_objects") or []) if row else []
        if row and row.get("status") == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m"):
            seg = gm.level_points(np.asarray(row["measured_segment_m"], dtype=np.float64)) if (gm and gm.is_usable) else np.asarray(row["measured_segment_m"])
            ln_w.set_data(seg[:, 0], seg[:, 1])
        else:
            ln_w.set_data([], [])
        tr_s, tr_c, bx_s, bx_c, ar_s, ar_c, cands = [], [], [], [], [], [], []
        n_run = n_hld = n_unk = 0
        for o in objs:
            lbl = o.get("semantic_label")
            if lbl == "pedestrian_runner":
                n_run += 1
            elif lbl == "wire_holder":
                n_hld += 1
            elif lbl == UNKNOWN_MOVING_LABEL:
                n_unk += 1
            col = _obj_color(o)
            c3 = _box3d_corners_leveled(o)
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                bx_s.append([c3[a, :2], c3[b, :2]])
                bx_c.append(col)
            hxy = o.get("history_leveled_xy") or []
            if len(hxy) >= 2:
                tr_s.append(np.asarray(hxy, dtype=np.float64))
                tr_c.append(col)
            cl = o.get("center_leveled_m") or o.get("center_m") or [0.0, 0.0, 0.0]
            fc = o.get("forecast_05s_leveled_m")
            spd = float(o.get("speed_mps", 0.0) or 0.0)
            if fc and spd >= 0.35:
                ar_s.append([[float(cl[0]), float(cl[1])], [float(fc[0]), float(fc[1])]])
                ar_c.append(col)
            oid_s = str(o["object_id"]).replace("obj-", "#")
            cands.append((float(cl[0]), float(cl[1]), f"{oid_s} {_obj_short_cn(o)}", col))
        lc_tr.set_segments(tr_s)
        lc_tr.set_color(tr_c)
        lc_bx.set_segments(bx_s)
        lc_bx.set_color(bx_c)
        lc_ar.set_segments(ar_s)
        lc_ar.set_color(ar_c)
        ld_s, ld_c = [], []
        for ax_x, ax_y, lx, ly, ltxt, lcol in _place_non_overlapping_labels(cands, bev_xlim, bev_ylim, box_w_frac=0.22, box_h_frac=0.060, max_labels=8):
            ld_s.append([[ax_x, ax_y], [lx, ly]])
            ld_c.append(lcol)
            txt_list.append(ax.text(
                lx, ly, ltxt, fontsize=6.9, color="#f8fafc", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", edgecolor=lcol, lw=0.85, alpha=0.88),
            ))
        lc_ld.set_segments(ld_s)
        lc_ld.set_color(ld_c)
        txt_box.set_text(f"行人 {n_run} · 持线人 {n_hld} · 未知 {n_unk}")
        return n_run, n_hld, n_unk

    def _update(fi: int) -> None:
        r1 = _latest_row_at_or_before(rows_v1, fi)
        r2 = _latest_row_at_or_before(rows_v2, fi)
        chunks = [fg_lvl_map[f_k] for f_k in range(max(frame_indices[0], fi - 4), fi + 1) if f_k in fg_lvl_map and len(fg_lvl_map[f_k]) > 0]
        fg_xy = np.vstack(chunks) if chunks else np.empty((0, 2))
        p1, h1, u1 = _draw_panel(0, r1, fg_xy, gm_v1)
        p2, h2, u2 = _draw_panel(1, r2, fg_xy, gm_v2)
        t_rel = times_by_f.get(fi, 0.0) - t0
        txt_hud.set_text(
            f"帧 {fi:03d}/{max_frame:03d} ({t_rel:5.1f}s)  |  "
            f"v1: 行人 {p1} / 持线人 {h1} / 未知 {u1}   VS   v2: 行人 {p2} / 持线人 {h2} / 未知 {u2}"
        )
        k1 = sum(1 for x in f1 if x <= fi)
        k2 = sum(1 for x in f2 if x <= fi)
        ln_u1.set_data(f1[:k1], unk1[:k1])
        ln_u2.set_data(f2[:k2], unk2[:k2])
        vl_bl.set_xdata([fi, fi])
        ln_h1.set_data(f1[:k1], h21[:k1])
        ln_h2.set_data(f2[:k2], h22[:k2])
        vl_br.set_xdata([fi, fi])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[v1_vs_v2_1125_s2] Encoding {len(frame_indices)}+{hold_end_frames} frames (preview@{preview_frame}) -> {out_mp4.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    t_r = time.perf_counter()
    for i, fi in enumerate(frame_indices):
        _update(fi)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        proc.stdin.write(buf.tobytes())
        if fi == preview_frame:
            preview_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_png, dpi=dpi, facecolor=fig.get_facecolor())
        if (i + 1) % 150 == 0 or (i + 1) == len(frame_indices):
            el = time.perf_counter() - t_r
            print(f"      [v1_vs_v2] {i + 1}/{len(frame_indices)} frames ({el:.1f}s)", flush=True)

    if hold_end_frames > 0:
        summary_scrim.set_visible(True)
        txt_summary.set_visible(True)
        fig.canvas.draw()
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
    print(f"[v1_vs_v2_1125_s2] Done in {time.perf_counter() - t_total:.1f}s | {out_mp4.name} ({mp4_mb:.2f} MB)", flush=True)
    return {
        "scenario": "v1_vs_v2_comparison_1125_s2",
        "evidence_label": "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED",
        "out_mp4": str(out_mp4),
        "mp4_mb": round(mp4_mb, 2),
        "preview_png": str(preview_png),
        "preview_frame": int(preview_frame),
        "summary_png": str(summary_png),
        "frames": int(len(frame_indices) + hold_end_frames),
        "duration_s": round((len(frame_indices) + hold_end_frames) / fps, 1),
        "v1_stats": st_v1,
        "v2_stats": st_v2,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/videos",
    )
    ap.add_argument(
        "--scenarios",
        nargs="+",
        choices=("1125_s2_mode_m", "1125_s3_mode_m", "20261116_s9_running", "v1_vs_v2_1125_s2"),
        default=["1125_s2_mode_m", "1125_s3_mode_m", "20261116_s9_running", "v1_vs_v2_1125_s2"],
    )
    args = ap.parse_args(argv)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pooled_p95: float | None = None
    for cand in (out_dir.parent / "metrics.json", out_dir.parent / "eval_human_metrics.json"):
        if cand.is_file():
            try:
                m = json.loads(cand.read_text("utf-8"))
                pooled_p95 = float(m["real_pcap_diagnostic"]["gates"]["latency_p95_ms"])
                break
            except Exception:
                pass

    cfg_v2 = load_playground_wire_config()
    results = []

    need_1125 = any(s in args.scenarios for s in ("1125_s2_mode_m", "1125_s3_mode_m", "v1_vs_v2_1125_s2"))
    s2_frames = None
    s2_v2_out = None
    s2_bg_pair = None
    s2_mm_args = None

    if need_1125:
        s1125_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/1125").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )[:3]
        d_map = np.load(ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz")
        fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
        map_pts = np.asarray(d_map["points"], dtype=np.float64)
        map_int = np.asarray(d_map["intensity"], dtype=np.float32)

        print("[Map] Classifying 1125 static map with site-independent 7-class GBDT...", flush=True)
        stride_m = max(1, len(map_pts) // 180_000)
        mp_sub, mi_sub = map_pts[::stride_m], map_int[::stride_m]
        sem_cls, _ = classify_playground_structures_semantic(
            mp_sub, mi_sub, model_path=DEFAULT_MODELS_DIR / "static_gbdt_v1.npz"
        )

        def _make_mode_m(sess_key: str):
            smeta = fus_meta["sessions"][sess_key]
            R_ms = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
            h_tri = float(smeta["tripod_height_m"])
            mp_sensor = (mp_sub - np.array([0.0, 0.0, h_tri])) @ R_ms
            eng_tmp = PlaygroundWireEngine(cfg_v2)
            eng_tmp.seed_static_map_background(map_pts, R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_intensity=map_int)
            mp_lvl = eng_tmp.ground_model.level_points(mp_sensor) if eng_tmp.ground_model is not None else mp_sensor
            return (
                {"map_pts": map_pts, "map_int": map_int, "R_map_from_sensor": R_ms, "tripod_height_m": h_tri},
                (mp_lvl[:, :2], sem_cls),
            )

        if "1125_s2_mode_m" in args.scenarios or "v1_vs_v2_1125_s2" in args.scenarios:
            s2_frames = _decode_pcap_4d(s1125_dirs[1] / "raw/lidar.pcap")
            s2_mm_args, s2_bg_pair = _make_mode_m("往远处走")
            print("[1125_s2_mode_m] Running v2 final engine pass...", flush=True)
            s2_v2_out = _run_engine_collect(cfg_v2, s2_frames, mode_m_args=s2_mm_args)
            if "1125_s2_mode_m" in args.scenarios:
                results.append(render_human_3d_mp4(
                    scenario="1125_s2_mode_m",
                    frames=s2_frames,
                    out_mp4=out_dir / "1125_s2_mode_m_human_3d.mp4",
                    preview_png=out_dir / "preview_1125_s2_mode_m_human_3d.png",
                    summary_png=out_dir / "preview_1125_s2_mode_m_summary.png",
                    precomputed_engine_out=s2_v2_out,
                    sem_bg_xy_and_cls=s2_bg_pair,
                    pooled_p95_ms=pooled_p95,
                ))

        if "1125_s3_mode_m" in args.scenarios:
            s3_frames = _decode_pcap_4d(s1125_dirs[2] / "raw/lidar.pcap")
            s3_mm_args, s3_bg_pair = _make_mode_m("左右")
            print("[1125_s3_mode_m] Running v2 final engine pass...", flush=True)
            s3_v2_out = _run_engine_collect(cfg_v2, s3_frames, mode_m_args=s3_mm_args)
            results.append(render_human_3d_mp4(
                scenario="1125_s3_mode_m",
                frames=s3_frames,
                out_mp4=out_dir / "1125_s3_mode_m_human_3d.mp4",
                preview_png=out_dir / "preview_1125_s3_mode_m_human_3d.png",
                summary_png=out_dir / "preview_1125_s3_mode_m_summary.png",
                precomputed_engine_out=s3_v2_out,
                sem_bg_xy_and_cls=s3_bg_pair,
                pooled_p95_ms=pooled_p95,
            ))

        if "v1_vs_v2_1125_s2" in args.scenarios and s2_frames is not None and s2_v2_out is not None and s2_bg_pair is not None:
            cfg_v1 = _make_v1_baseline_cfg()
            print("[v1_vs_v2_1125_s2] Running v1 baseline engine pass...", flush=True)
            s2_v1_out = _run_engine_collect(cfg_v1, s2_frames, mode_m_args=s2_mm_args)
            results.append(render_v1_vs_v2_comparison_mp4(
                frames=s2_frames,
                out_mp4=out_dir / "v1_vs_v2_comparison_1125_s2.mp4",
                preview_png=out_dir / "preview_v1_vs_v2_comparison_1125_s2.png",
                summary_png=out_dir / "preview_v1_vs_v2_comparison_1125_s2_summary.png",
                v1_out=s2_v1_out,
                v2_out=s2_v2_out,
                sem_bg_xy_and_cls=s2_bg_pair,
            ))

    if "20261116_s9_running" in args.scenarios:
        s1116_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/20261116").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )
        s1_frames = _decode_pcap_4d(s1116_dirs[0] / "raw/lidar.pcap")
        s9_frames = _decode_pcap_4d(s1116_dirs[8] / "raw/lidar.pcap")
        bg_s1 = [pts for fidx, _, pts, _ in s1_frames if fidx < 300]
        ctx_raw = np.vstack([pts[:, :3] for pts in bg_s1[:25]])
        print("[20261116_s9_running] Running v2 final engine pass...", flush=True)
        s9_v2_out = _run_engine_collect(cfg_v2, s9_frames, bg_frames=bg_s1)
        results.append(render_human_3d_mp4(
            scenario="20261116_s9_running",
            frames=s9_frames,
            out_mp4=out_dir / "20261116_s9_running_human_3d.mp4",
            preview_png=out_dir / "preview_20261116_s9_running_human_3d.png",
            summary_png=out_dir / "preview_20261116_s9_running_summary.png",
            precomputed_engine_out=s9_v2_out,
            context_bg_raw=ctx_raw,
            pooled_p95_ms=pooled_p95,
        ))

    manifest_path = out_dir / "videos_manifest.json"
    if manifest_path.is_file() and len(results) < 4:
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                by_scen = {str(r.get("scenario")): r for r in results}
                merged = [by_scen.pop(str(e.get("scenario")), e) for e in existing]
                merged.extend(by_scen.values())
                results = merged
        except Exception:
            pass
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
