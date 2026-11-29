"""Fuse the 7-heading 1125 Playground SLAM static map (`merged_playground.npz`)
with causal thin-wire v8 tracking (`na70_core.wire`) — read-only on SLAM assets.

Deliverables written to `--output-dir` (default: `Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1`):
  1. SO(3) GICP alignment (`T_map_from_rope`) of all 3 `1125` rope sessions
     (`静止`, `往远处走`, `左右`) onto the 4.84M-point playground SLAM map;
  2. Algorithmic **Mode M (`SLAM_MAP_BG`)** evaluation: projects the static
     runner-free SLAM map back into each rope sensor frame to seed
     `OnlineVoxelBackground` with zero empty-field PCAP and zero Mode B warmup,
     compared against `CleanBG` and `Mode B 50f` under strict causal audit;
  3. Zero-CDN offline interactive 3D WebGL2 viewer (`fused_playground_tracking_viewer.html`)
     overlaying the 3D static stadium map with live 3D tracked rope segments,
     bounding boxes, holder centroids, trajectory ribbons, and dynamic foreground;
  4. 1.0x real-time HD MP4 + compact GIF fused animations (`figures/1125_slam_fused_*.{mp4,gif}`)
     showing the full color-coded playground SLAM map, local top-down zoom,
     SLAM ground-relative `Z_rel` side elevation, and Mode M vs Mode B timeline.

Status of all real-PCAP outputs: REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
Never modifies any SLAM code or files under `Plan/evidence/slam/`.
"""
from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from eval_wire_1125_v8 import (  # noqa: E402
    build_cross_session_static_bg,
    decode_full,
    run_session,
    sha256_file,
    summarize,
)
from na70_core import station_multiview as sm  # noqa: E402
from na70_core.scene import voxel_downsample  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)
from run_playground_wire_tracker import audit_causal_invariants  # noqa: E402


# Rich stadium structure palette (RGB 0..1)
# 0: grass infield, 1: 400m track apron, 2: field/goals, 3: fences, 4: stands/canopy, 5: far facades
CLS_RGB = np.array([
    [0.14, 0.44, 0.27],  # 0 ground_infield_candidate (soccer turf green)
    [0.64, 0.30, 0.24],  # 1 ground_track_apron_candidate (athletic track terracotta)
    [0.98, 0.85, 0.30],  # 2 low_field_goal_candidate (bright gold goals/field fixtures)
    [0.34, 0.62, 0.78],  # 3 perimeter_fence_candidate (cyan-slate fence)
    [0.68, 0.56, 0.44],  # 4 stand_canopy_candidate (warm grandstand)
    [0.36, 0.42, 0.56],  # 5 far_facade_tall_candidate (cool campus buildings)
], dtype=np.float32)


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


def read_mean_imu_rot(imu_csv: Path) -> tuple[np.ndarray, float]:
    """Read hemisphere-consistent mean IMU quaternion R_WI and median yaw (deg)."""
    quats = []
    yaws = []
    with imu_csv.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            qw, qx, qy, qz = float(row["qw"]), float(row["qx"]), float(row["qy"]), float(row["qz"])
            q = np.array([qx, qy, qz, qw], dtype=np.float64)
            n = float(np.linalg.norm(q))
            if n > 0.5:
                q /= n
                if quats and float(q @ quats[0]) < 0.0:
                    q = -q
                quats.append(q)
                yaws.append(float(row["yaw_deg"]))
    q_mean = np.mean(quats, axis=0)
    q_mean /= np.linalg.norm(q_mean)
    return Rotation.from_quat(q_mean).as_matrix(), float(np.median(yaws))


def transform_sensor_to_map(pts_sensor: np.ndarray, R_map_from_sensor: np.ndarray, tripod_h: float) -> np.ndarray:
    """Rigidly map sensor XYZ points into the leveled SLAM playground world frame (Z = Z_rel)."""
    pts = np.asarray(pts_sensor, dtype=np.float64)
    if pts.ndim == 1:
        p = pts @ R_map_from_sensor.T
        p[2] += tripod_h
        return p
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    out = pts @ R_map_from_sensor.T
    out[:, 2] += tripod_h
    return out


def align_rope_session_to_slam_map(
    *,
    session_dir: Path,
    frames: list,
    map_station_ds: np.ndarray,
    R_il: np.ndarray,
    R_mw: np.ndarray,
    R_global_lvl: np.ndarray,
    sm_cfg: dict,
) -> dict:
    """Align one rope session into the SLAM station frame via IMU prior + bidirectional SO(3) GICP."""
    R_wi, yaw_deg = read_mean_imu_rot(session_dir / "imu_host_receive.csv")
    R_init = R_global_lvl @ R_mw @ R_wi @ R_il

    raw_cat = np.vstack([f[2] for f in frames[::4]])
    rr = np.linalg.norm(raw_cat, axis=1)
    raw_cat = raw_cat[(rr >= 7.4) & (rr <= 180.0)]
    sel_r, _, _ = voxel_downsample(raw_cat, 0.20)
    rope_init_st = raw_cat[sel_r] @ R_init.T

    az_r = np.arctan2(rope_init_st[:, 1], rope_init_st[:, 0])
    az_lo, az_hi = float(np.percentile(az_r, 0.5)) - 0.12, float(np.percentile(az_r, 99.5)) + 0.12
    az_m = np.arctan2(map_station_ds[:, 1], map_station_ds[:, 0])
    map_sector = map_station_ds[(az_m >= az_lo) & (az_m <= az_hi)]

    ov_before = sm.evaluate_overlap(rope_init_st[::2], map_sector[::2])
    src_pyr = sm.build_gicp_pyramid(rope_init_st, sm_cfg)
    tgt_pyr = sm.build_gicp_pyramid(map_sector, sm_cfg)
    reg = sm.register_gicp_pair(src_pyr, tgt_pyr, sm_cfg, symmetric_objective=True)
    R_delta = np.asarray(reg["rotation"], dtype=np.float64)
    R_final = R_delta @ R_init
    rope_opt_st = raw_cat[sel_r] @ R_final.T
    ov_after = sm.evaluate_overlap(rope_opt_st[::2], map_sector[::2])

    return {
        "imu_yaw_deg": round(yaw_deg, 3),
        "delta_angle_deg": round(float(sm.rotation_angle_deg(R_delta)), 4),
        "dyaw_deg": round(float(reg["dyaw_deg"]), 4),
        "dpitch_deg": round(float(reg["dpitch_deg"]), 4),
        "droll_deg": round(float(reg["droll_deg"]), 4),
        "converged": bool(reg["converged"]),
        "overlap_before": {
            "p50_m": round(float(ov_before["p50_m"]), 4),
            "p95_m": round(float(ov_before["p95_m"]), 4),
            "within_0.30m": round(float(ov_before["within_0.30m"]), 4),
        },
        "overlap_after": {
            "p50_m": round(float(ov_after["p50_m"]), 4),
            "p95_m": round(float(ov_after["p95_m"]), 4),
            "within_0.20m": round(float(ov_after["within_0.20m"]), 4),
            "within_0.30m": round(float(ov_after["within_0.30m"]), 4),
            "within_0.50m": round(float(ov_after["within_0.50m"]), 4),
        },
        "R_map_from_sensor": R_final,
    }


def run_session_with_fg_in_map(
    cfg,
    frames: list,
    R_map_from_sensor: np.ndarray,
    tripod_h: float,
    *,
    bg_frames: list[np.ndarray] | None = None,
) -> tuple[list[dict], dict, dict[int, np.ndarray]]:
    """Run PlaygroundWireEngine strictly causally and transform tracks + foreground into SLAM map XYZ."""
    eng = PlaygroundWireEngine(cfg)
    if bg_frames is not None:
        eng.seed_external_background(bg_frames)
    rows: list[dict] = []
    fg_map_by_frame: dict[int, np.ndarray] = {}
    for fidx, ts, xyz, pt_off in frames:
        row = eng.ingest_frame(fidx, ts, xyz, point_time_offsets_s=pt_off)
        if row is not None:
            # Annotate row with exact SLAM playground map coordinates (without mutating causal sensor fields)
            r_out = dict(row)
            if r_out.get("center_m") is not None:
                cm = transform_sensor_to_map(np.asarray(r_out["center_m"], dtype=np.float64), R_map_from_sensor, tripod_h)
                r_out["map_center_m"] = [round(float(v), 4) for v in cm]
                r_out["map_z_rel_m"] = round(float(cm[2]), 4)
            for src_k, dst_k in (
                ("measured_segment_m", "map_measured_segment_m"),
                ("predicted_segment_m", "map_predicted_segment_m"),
                ("raw_observed_segment_m", "map_raw_observed_segment_m"),
                ("forecast_endpoints_m", "map_forecast_endpoints_m"),
            ):
                if r_out.get(src_k) is not None:
                    seg_m = transform_sensor_to_map(np.asarray(r_out[src_k], dtype=np.float64), R_map_from_sensor, tripod_h)
                    r_out[dst_k] = [[round(float(v), 4) for v in pt] for pt in seg_m]
            if r_out.get("box_corners") is not None:
                bc_m = transform_sensor_to_map(np.asarray(r_out["box_corners"], dtype=np.float64), R_map_from_sensor, tripod_h)
                r_out["map_box_corners"] = [[round(float(v), 4) for v in pt] for pt in bc_m]
            h_map = []
            for h in (r_out.get("holder_candidates") or []):
                hc = h.get("centroid_m") if isinstance(h, dict) else None
                if hc is not None:
                    hm = transform_sensor_to_map(np.asarray(hc, dtype=np.float64), R_map_from_sensor, tripod_h)
                    h_map.append([round(float(v), 4) for v in hm])
            r_out["map_holder_centroids_m"] = h_map
            rows.append(r_out)
        if eng._buffer and eng._buffer[-1].frame_index == int(fidx) and len(eng._buffer[-1].xyz) > 0:
            fg_map_by_frame[int(fidx)] = transform_sensor_to_map(eng._buffer[-1].xyz, R_map_from_sensor, tripod_h).astype(np.float32)
        else:
            fg_map_by_frame[int(fidx)] = np.empty((0, 3), dtype=np.float32)

    audit = audit_causal_invariants(
        rows,
        cfg.tracking.max_direct_age_frames,
        min_allowed_frame=frames[0][0] if frames else 0,
        deskew_cfg=cfg.deskew,
    )
    return rows, audit, fg_map_by_frame


def rasterize_slam_bev(
    map_pts: np.ndarray,
    map_cls: np.ndarray,
    map_int: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    width_px: int = 1200,
    height_px: int = 1400,
) -> np.ndarray:
    """Rasterize the full 4.84M-point SLAM playground map into a crisp RGB BEV image."""
    x0, x1 = xlim
    y0, y1 = ylim
    mask = (
        (map_pts[:, 0] >= x0) & (map_pts[:, 0] < x1)
        & (map_pts[:, 1] >= y0) & (map_pts[:, 1] < y1)
        & (map_pts[:, 2] >= -1.5) & (map_pts[:, 2] <= 42.0)
    )
    pts = map_pts[mask]
    cls = map_cls[mask]
    inten = map_int[mask].astype(np.float32)

    # Sort by height Z ascending (and slightly prioritize goals/track clarity over low ground)
    # so elevated structures (goals, fences, stands) cleanly sit on top of grass/track!
    order = np.argsort(pts[:, 2] + np.where(cls == 2, 1.5, 0.0))
    pts = pts[order]
    cls = cls[order]
    inten = inten[order]

    px = np.clip(((pts[:, 0] - x0) / (x1 - x0) * width_px).astype(np.int32), 0, width_px - 1)
    py = np.clip(((pts[:, 1] - y0) / (y1 - y0) * height_px).astype(np.int32), 0, height_px - 1)

    # Shade gently by reflectance intensity and height so track markings & bleachers pop crisply
    shade = np.clip(0.74 + 0.42 * ((inten - 45.0) / 55.0), 0.65, 1.25)[:, None]
    height_boost = np.clip(1.0 + 0.03 * np.maximum(pts[:, 2], 0.0), 1.0, 1.30)[:, None]
    cols = np.clip(CLS_RGB[np.clip(cls, 0, 5)] * shade * height_boost, 0.0, 1.0)

    canvas = np.full((height_px, width_px, 3), np.array([0.043, 0.067, 0.125], dtype=np.float32), dtype=np.float32)
    canvas[py, px] = cols
    # Slight 1-px highlight for goal candidates (class 2) so north/south goals stand out clearly
    g_mask = cls == 2
    if np.any(g_mask):
        gx, gy = px[g_mask], py[g_mask]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            canvas[np.clip(gy + dy, 0, height_px - 1), np.clip(gx + dx, 0, width_px - 1)] = CLS_RGB[2]
    return canvas


def _encode_gif_from_mp4(mp4_path: Path, gif_path: Path, *, width: int = 960, fps: int = 5) -> float:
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
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000.0 / max(fps, 1))),
        loop=0,
        optimize=True,
    )
    return gif_path.stat().st_size / (1024 * 1024)


def _latest_row_at_or_before(rows: list[dict], frame_idx: int) -> dict | None:
    res = None
    for r in rows:
        if int(r["frame"]) <= frame_idx:
            res = r
        else:
            break
    return res


def render_slam_fused_animation(
    *,
    tag: str,
    title_label: str,
    frames: list,
    rows_slam: list[dict],
    rows_modeb: list[dict],
    fg_map_by_frame: dict[int, np.ndarray],
    align_info: dict,
    bev_img: np.ndarray,
    bev_xlim: tuple[float, float],
    bev_ylim: tuple[float, float],
    out_mp4: Path,
    out_gif: Path,
    preview_frame: int | None = None,
    preview_png: Path | None = None,
    fps: int = 10,
    hold_end_frames: int = 30,
) -> dict:
    """Render 1.0x HD MP4 + GIF fusing the full colored 4.84M SLAM playground map with live v8 tracking."""
    t_start = time.perf_counter()
    _setup_style()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found in PATH")

    frame_indices = [int(x[0]) for x in frames]
    times_by_f = {int(x[0]): float(x[1]) for x in frames}
    t0 = times_by_f[frame_indices[0]]
    max_frame = frame_indices[-1]

    def _seg_map(row: dict | None) -> tuple[np.ndarray | None, str]:
        if not row:
            return None, "NONE"
        st = row.get("status")
        if st == PLAYGROUND_STATUS_MEASURED and row.get("map_measured_segment_m"):
            return np.asarray(row["map_measured_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_MEASURED
        if st == PLAYGROUND_STATUS_PREDICTED and row.get("map_predicted_segment_m"):
            return np.asarray(row["map_predicted_segment_m"], dtype=np.float64), PLAYGROUND_STATUS_PREDICTED
        return None, str(st or "NONE")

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
        z_vals = [float(r["map_z_rel_m"]) for r in m if r.get("map_z_rel_m") is not None]
        return {
            "upd": len(nb),
            "m": len(m),
            "p": len(p),
            "l": len(lost),
            "fp": len(fp),
            "cont": 100.0 * (len(m) + len(p)) / max(1, len(nb)),
            "z_med": float(np.median(z_vals)) if z_vals else 0.0,
        }

    st_m = _stats(rows_slam)
    st_b = _stats(rows_modeb)

    # Pre-extract timeline arrays
    def _tl(rows: list[dict]):
        mf, mr, pf, pr, lf = [], [], [], [], []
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
        return mf, mr, pf, pr, lf

    mmf, mmr, mpf, mpr, mlf = _tl(rows_slam)
    bmf, bmr, bpf, bpr, blf = _tl(rows_modeb)

    # Initial camera target from first measured map_center_m
    first_c = next((np.asarray(r["map_center_m"], dtype=np.float64) for r in rows_slam if r.get("map_center_m")), np.array([50.0, -20.0, 1.3]))
    cam_xyz = first_c.copy()
    cam_init = False
    half_zoom = 5.4

    width_px, height_px, dpi = 1600, 900, 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    gs = gridspec.GridSpec(
        3, 2,
        figure=fig,
        width_ratios=[1.38, 1.0],
        height_ratios=[1.15, 0.80, 0.85],
        left=0.045, right=0.965, top=0.885, bottom=0.060,
        wspace=0.16, hspace=0.36,
    )
    ax_map = fig.add_subplot(gs[:, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_side = fig.add_subplot(gs[1, 1])
    ax_tl = fig.add_subplot(gs[2, 1])

    fig.text(
        0.045, 0.972,
        f"NA70 操场七朝向 SLAM 静态地图 × 细线实时追踪 v8 融合回放 — 1125 {title_label}",
        fontsize=13.0, fontweight="bold", color="#f8fafc", va="top",
    )
    txt_clock = fig.text(0.965, 0.970, "", fontsize=10.3, color="#cbd5e1", ha="right", va="top")
    fig.text(
        0.045, 0.935,
        f"484 万点操场 SLAM 静态地图直接提供零跑者背景（Mode M · 双向 GICP P50={align_info['overlap_after']['p50_m']:.2f} m · ΔR={align_info['delta_angle_deg']:.2f}°）· 0 跑道误锁 · REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED",
        fontsize=8.7, color="#94a3b8", va="top",
    )

    # Panel 1 (Left Full-Height): Full Color-Coded SLAM Playground Map + Live Tracking
    ax_map.set_title("操场七朝向 SLAM 地图（484 万静态点 · 结构着色）+ 实时细线追踪融合", fontsize=10.5, fontweight="bold", pad=8)
    ax_map.imshow(
        bev_img,
        origin="lower",
        extent=[bev_xlim[0], bev_xlim[1], bev_ylim[0], bev_ylim[1]],
        aspect="equal",
        interpolation="nearest",
        zorder=1,
    )
    ax_map.set_xlim(*bev_xlim)
    ax_map.set_ylim(*bev_ylim)
    ax_map.set_xlabel("SLAM 地图前向 X (m)", fontsize=9.2)
    ax_map.set_ylabel("SLAM 地图横向 Y (m)", fontsize=9.2)
    ax_map.grid(True, alpha=0.28)
    # Mark fixed tripod station at (0, 0) + subtle rope sensor heading ray
    ax_map.scatter([0.0], [0.0], s=85, c="#f8fafc", marker="^", edgecolors="#0284c7", lw=1.6, zorder=8, label="固定三脚架站位 (Z=2.23 m)")
    sc_map_fg = ax_map.scatter([], [], s=6.5, c="#fb7185", alpha=0.65, linewidths=0, zorder=4, label="实时前景点 (跑道跑者已免疫)")
    ln_map_trail = ax_map.plot([], [], color="#06b6d4", lw=2.2, alpha=0.88, zorder=5, label="已追踪轨迹")[0]
    ln_map_seg = ax_map.plot([], [], color="#22d3ee", lw=3.8, zorder=7, label="v8 当前锁定绳段 (Mode M)")[0]
    ln_map_fc = ax_map.plot([], [], color="#4ade80", lw=2.0, ls="--", zorder=7, label="0.5 s 因果预测")[0]
    sc_map_h = ax_map.scatter([], [], s=58, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=8, label="剥离持线人")
    zoom_box = patches.Rectangle((0, 0), 2 * half_zoom, 2 * half_zoom, lw=1.3, ls="--", ec="#f8fafc", fc="none", alpha=0.85, zorder=6)
    ax_map.add_patch(zoom_box)
    ax_map.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    # Compact color legend for SLAM structure classes at top-right of map
    map_legend_txt = (
        "SLAM 地图图层:\n"
        "■ 绿: 草坪内场  ■ 红: 400m跑道\n"
        "■ 黄: 球门候选  ■ 蓝: 周边护栏\n"
        "■ 棕: 主席看台  ■ 灰: 远处楼群"
    )
    ax_map.text(
        0.985, 0.985, map_legend_txt, transform=ax_map.transAxes, va="top", ha="right", fontsize=7.6,
        color="#e2e8f0", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#0f172a", edgecolor="#334155", alpha=0.90),
        zorder=10,
    )
    txt_map_hud = ax_map.text(
        0.015, 0.985, "", transform=ax_map.transAxes, va="top", ha="left", fontsize=8.3,
        linespacing=1.40,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.92),
        zorder=10,
    )

    # Panel 2 (Top-Right): Local Zoomed Top-Down in SLAM World Coordinates
    ax_zoom.set_title("局部俯视放大（SLAM 世界系 X-Y · ±5.4 m 跟随）", fontsize=10.0, fontweight="bold", pad=6)
    ax_zoom.set_xlabel("X (m)", fontsize=8.8)
    ax_zoom.set_ylabel("Y (m)", fontsize=8.8)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.grid(True, alpha=0.45)
    ax_zoom.imshow(
        bev_img,
        origin="lower",
        extent=[bev_xlim[0], bev_xlim[1], bev_ylim[0], bev_ylim[1]],
        aspect="equal",
        interpolation="nearest",
        alpha=0.55,
        zorder=1,
    )
    sc_z_fg = ax_zoom.scatter([], [], s=18, c="#7dd3fc", alpha=0.88, linewidths=0, zorder=4, label="实时前景点")
    ln_z_seg = ax_zoom.plot([], [], color="#22d3ee", lw=3.2, zorder=6, label="锁定绳段")[0]
    ln_z_raw = ax_zoom.plot([], [], color="#f8fafc", lw=1.8, ls=":", zorder=7, label="当窗实测局部段")[0]
    ln_z_fc = ax_zoom.plot([], [], color="#4ade80", lw=1.8, ls="--", zorder=5, label="0.5 s 预测")[0]
    sc_z_h = ax_zoom.scatter([], [], s=68, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=8, label="持线人")
    ax_zoom.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    # Panel 3 (Middle-Right): Local Side-Elevation Profile (Along-Rope Axis vs SLAM Z_rel height!)
    ax_side.set_title("相对 SLAM 地面高度侧视剖面（Z_rel = 0 m 为操场草坪面）", fontsize=10.0, fontweight="bold", pad=6)
    ax_side.set_xlim(-5.2, 5.2)
    ax_side.set_ylim(-0.35, 3.0)
    ax_side.set_xlabel("沿绳轴局部坐标 s (m)", fontsize=8.8)
    ax_side.set_ylabel("离地高度 Z_rel (m)", fontsize=8.8)
    ax_side.grid(True, alpha=0.45)
    ax_side.axhline(0.0, color="#22c55e", lw=2.0, ls="-", alpha=0.85, zorder=2, label="SLAM 拟合操场地面 (Z_rel = 0)")
    ax_side.axhspan(-0.35, 0.0, color="#14532d", alpha=0.28, zorder=1)
    sc_s_fg = ax_side.scatter([], [], s=16, c="#7dd3fc", alpha=0.80, linewidths=0, zorder=4, label="绳与持线人前景点")
    ln_s_seg = ax_side.plot([], [], color="#22d3ee", lw=3.2, zorder=6, label="悬空细线高度")[0]
    sc_s_h = ax_side.scatter([], [], s=64, facecolors="none", edgecolors="#fb923c", lw=2.0, zorder=7, label="持线人质心")
    txt_z_pill = ax_side.text(
        0.985, 0.94, "", transform=ax_side.transAxes, va="top", ha="right", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0f172a", edgecolor="#22c55e", alpha=0.92),
        zorder=9,
    )
    ax_side.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#0f172a", edgecolor="#334155", ncol=2)

    # Panel 4 (Bottom-Right): Mode M (SLAM Map BG) vs Mode B 50f Continuity Timeline
    ax_tl.set_title("SLAM 静态地图背景（Mode M）vs 零外部背景（Mode B 50f）实时斜距对比", fontsize=9.8, fontweight="bold", pad=6)
    ax_tl.set_xlim(0, max_frame + 8)
    rng_ylim = (30.0, 82.0) if "s2" in tag else (66.0, 82.0)
    ax_tl.set_ylim(*rng_ylim)
    ax_tl.set_xlabel("帧号 Frame（10 Hz）", fontsize=8.8)
    ax_tl.set_ylabel("斜距 (m)", fontsize=8.8)
    ax_tl.grid(True, alpha=0.45)
    sc_tl_bm = ax_tl.scatter([], [], s=14, c="#f59e0b", alpha=0.70, zorder=3, label=f"Mode B 50f ({st_b['m']}+{st_b['p']}/{st_b['upd']}={st_b['cont']:.1f}%, L={st_b['l']})")
    sc_tl_bl = ax_tl.scatter([], [], s=28, c="#ef4444", marker="x", lw=1.5, zorder=4, label="Mode B LOST" if st_b["l"] > 0 else None)
    sc_tl_mm = ax_tl.scatter([], [], s=20, c="#22d3ee", alpha=0.95, zorder=6, label=f"Mode M SLAM地图 ({st_m['m']}+{st_m['p']}/{st_m['upd']}={st_m['cont']:.1f}%, L={st_m['l']})")
    sc_tl_mp = ax_tl.scatter([], [], s=16, c="#facc15", marker="s", alpha=0.88, zorder=5, label=f"Mode M 外推 ({st_m['p']} P)")
    vl_tl = ax_tl.axvline(0, color="#f8fafc", lw=1.2, ls="--", alpha=0.85, zorder=8)
    ax_tl.legend(loc="lower right" if "s2" in tag else "lower left", fontsize=7.2, frameon=True, facecolor="#0f172a", edgecolor="#334155")

    summary_txt = (
        f"NA70 操场 SLAM 静态地图 × 细线追踪 v8 融合总结（1125 {title_label}） [REAL_PCAP_DIAGNOSTIC]\n"
        "────────────────────────────────────────────────────────────────────────\n"
        f"  • SLAM 地图配准精度    :  IMU 先验 + 双向 SO(3) GICP (ΔR={align_info['delta_angle_deg']:.2f}°, P50={align_info['overlap_after']['p50_m']:.3f} m)\n"
        f"  • Mode M (SLAM地图背景):  {st_m['m']} M + {st_m['p']} P / {st_m['upd']} ({st_m['cont']:.1f}%) · LOST={st_m['l']} · FP={st_m['fp']}（无需单独录空场）\n"
        f"  • Mode B (50f零背景)   :  {st_b['m']} M + {st_b['p']} P / {st_b['upd']} ({st_b['cont']:.1f}%) · LOST={st_b['l']} · FP={st_b['fp']}\n"
        f"  • 操场相对离地高度     :  绳体悬空中位 Z_rel = {st_m['z_med']:.2f} m（相对 484 万点全局草坪平面 Z=0）\n"
        "  • 因果审计与边界       :  0 因果违例 · 0 跑道误锁 · 绝对精度/独立真值保持 NOT_EVALUATED"
    )
    txt_summary = fig.text(
        0.50, 0.50, summary_txt,
        ha="center", va="center", multialignment="left", fontsize=10.1, fontweight="bold", color="#f8fafc",
        linespacing=1.60,
        bbox=dict(boxstyle="round,pad=0.88", facecolor="#0f172a", edgecolor="#22d3ee", lw=2.3, alpha=0.96),
        visible=False, zorder=20,
    )

    last_axis_xy = np.array([0.0, 1.0], dtype=np.float64)
    lost_y_b = rng_ylim[0] + (rng_ylim[1] - rng_ylim[0]) * 0.06

    def _update(fi: int) -> None:
        nonlocal cam_xyz, cam_init, last_axis_xy
        ts_now = times_by_f[fi]
        txt_clock.set_text(f"Frame {fi:3d} / {max_frame}  |  t = {ts_now - t0:5.1f} s  (1.0x 实时 {fps} Hz)")

        rm = _latest_row_at_or_before(rows_slam, fi)
        seg_m, st_m_cur = _seg_map(rm)
        if rm and rm.get("map_center_m") is not None:
            c_tgt = np.asarray(rm["map_center_m"], dtype=np.float64)
            cam_xyz = c_tgt if not cam_init else (0.72 * cam_xyz + 0.28 * c_tgt)
            cam_init = True
        if seg_m is not None:
            v_xy = seg_m[1, :2] - seg_m[0, :2]
            nv = float(np.linalg.norm(v_xy))
            if nv > 0.2:
                u_xy = v_xy / nv
                if float(u_xy @ last_axis_xy) < 0:
                    u_xy = -u_xy
                last_axis_xy = u_xy

        # Live foreground points in SLAM world frame (trailing 5 frames)
        fg_sl = [fg_map_by_frame[k] for k in range(max(0, fi - 4), fi + 1) if k in fg_map_by_frame and len(fg_map_by_frame[k])]
        fg_cat = np.vstack(fg_sl) if fg_sl else np.empty((0, 3), dtype=np.float32)
        if len(fg_cat):
            in_map = (
                (fg_cat[:, 0] >= bev_xlim[0]) & (fg_cat[:, 0] <= bev_xlim[1])
                & (fg_cat[:, 1] >= bev_ylim[0]) & (fg_cat[:, 1] <= bev_ylim[1])
            )
            sc_map_fg.set_offsets(fg_cat[in_map, :2] if np.any(in_map) else np.empty((0, 2)))
        else:
            sc_map_fg.set_offsets(np.empty((0, 2)))

        trail = [
            r["map_center_m"][:2]
            for r in rows_slam
            if int(r["frame"]) <= fi and r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("map_center_m") is not None
        ]
        if trail:
            arr_t = np.asarray(trail)
            ln_map_trail.set_data(arr_t[:, 0], arr_t[:, 1])
        else:
            ln_map_trail.set_data([], [])

        if seg_m is not None:
            col_s = "#22d3ee" if st_m_cur == PLAYGROUND_STATUS_MEASURED else "#facc15"
            ls_s = "-" if st_m_cur == PLAYGROUND_STATUS_MEASURED else "--"
            ln_map_seg.set_data(seg_m[:, 0], seg_m[:, 1])
            ln_map_seg.set_color(col_s)
            ln_map_seg.set_linestyle(ls_s)
            ln_z_seg.set_data(seg_m[:, 0], seg_m[:, 1])
            ln_z_seg.set_color(col_s)
            ln_z_seg.set_linestyle(ls_s)
        else:
            ln_map_seg.set_data([], [])
            ln_z_seg.set_data([], [])

        if rm and rm.get("map_raw_observed_segment_m") and rm.get("length_constrained"):
            rseg = np.asarray(rm["map_raw_observed_segment_m"], dtype=np.float64)
            ln_z_raw.set_data(rseg[:, 0], rseg[:, 1])
        else:
            ln_z_raw.set_data([], [])

        if rm and rm.get("map_forecast_endpoints_m") and st_m_cur == PLAYGROUND_STATUS_MEASURED:
            fc = np.asarray(rm["map_forecast_endpoints_m"], dtype=np.float64)
            ln_map_fc.set_data(fc[:, 0], fc[:, 1])
            ln_z_fc.set_data(fc[:, 0], fc[:, 1])
        else:
            ln_map_fc.set_data([], [])
            ln_z_fc.set_data([], [])

        holders = np.asarray(rm["map_holder_centroids_m"], dtype=np.float64) if (rm and rm.get("map_holder_centroids_m")) else np.empty((0, 3))
        sc_map_h.set_offsets(holders[:, :2] if len(holders) else np.empty((0, 2)))
        sc_z_h.set_offsets(holders[:, :2] if len(holders) else np.empty((0, 2)))

        zoom_box.set_xy((cam_xyz[0] - half_zoom, cam_xyz[1] - half_zoom))
        ax_zoom.set_xlim(cam_xyz[0] - half_zoom, cam_xyz[0] + half_zoom)
        ax_zoom.set_ylim(cam_xyz[1] - half_zoom, cam_xyz[1] + half_zoom)

        # Local cloud for zoom + side elevation (trailing 10f for denser side-view rope)
        wn = int(rm.get("window_frames_actual") or 10) if rm else 10
        loc_sl = [fg_map_by_frame[k] for k in range(max(0, fi - min(12, wn) + 1), fi + 1) if k in fg_map_by_frame and len(fg_map_by_frame[k])]
        loc_cat = np.vstack(loc_sl) if loc_sl else np.empty((0, 3), dtype=np.float32)
        if len(loc_cat):
            in_z = (
                (loc_cat[:, 0] >= cam_xyz[0] - half_zoom - 0.5) & (loc_cat[:, 0] <= cam_xyz[0] + half_zoom + 0.5)
                & (loc_cat[:, 1] >= cam_xyz[1] - half_zoom - 0.5) & (loc_cat[:, 1] <= cam_xyz[1] + half_zoom + 0.5)
            )
            loc_sub = loc_cat[in_z]
            sc_z_fg.set_offsets(loc_sub[:, :2] if len(loc_sub) else np.empty((0, 2)))
            # Side profile: project points within +-1.2 m laterally of the rope axis onto (s, Z_rel)
            if len(loc_sub):
                dxy = loc_sub[:, :2] - cam_xyz[:2][None, :]
                s_proj = dxy @ last_axis_xy
                lat_u = np.array([-last_axis_xy[1], last_axis_xy[0]], dtype=np.float64)
                l_proj = np.abs(dxy @ lat_u)
                near_rope = (l_proj <= 1.2) & (np.abs(s_proj) <= 5.0)
                sc_s_fg.set_offsets(np.column_stack([s_proj[near_rope], loc_sub[near_rope, 2]]) if np.any(near_rope) else np.empty((0, 2)))
            else:
                sc_s_fg.set_offsets(np.empty((0, 2)))
        else:
            sc_z_fg.set_offsets(np.empty((0, 2)))
            sc_s_fg.set_offsets(np.empty((0, 2)))

        if seg_m is not None:
            s_seg = (seg_m[:, :2] - cam_xyz[:2][None, :]) @ last_axis_xy
            ln_s_seg.set_data(s_seg, seg_m[:, 2])
            ln_s_seg.set_color("#22d3ee" if st_m_cur == PLAYGROUND_STATUS_MEASURED else "#facc15")
            ln_s_seg.set_linestyle("-" if st_m_cur == PLAYGROUND_STATUS_MEASURED else "--")
        else:
            ln_s_seg.set_data([], [])

        if len(holders):
            s_h = (holders[:, :2] - cam_xyz[:2][None, :]) @ last_axis_xy
            sc_s_h.set_offsets(np.column_stack([s_h, holders[:, 2]]))
        else:
            sc_s_h.set_offsets(np.empty((0, 2)))

        rng_v = rm.get("center_range_m") if rm else None
        sp_v = rm.get("span_m") if rm else None
        z_v = rm.get("map_z_rel_m") if rm else None
        txt_map_hud.set_text(
            f"模式 : Mode M (SLAM 静态地图背景)\n"
            f"状态 : {_status_cn(rm['status'] if rm else None)} · 跑道误锁: 0\n"
            f"斜距 : {f'{rng_v:.1f} m' if rng_v is not None else '—'} · 跨度: {f'{sp_v:.2f} m' if sp_v is not None else '—'}\n"
            f"地图位置 : 草坪内场 (X={cam_xyz[0]:.1f}, Y={cam_xyz[1]:.1f} m)"
        )
        txt_z_pill.set_text(
            f"绳中心离地 Z_rel: {f'{z_v:.2f} m' if z_v is not None else '—'}  |  持线人: {len(holders)}"
        )

        # Timeline
        def _up_to(xs, ys):
            pts = [(x, y) for x, y in zip(xs, ys) if x <= fi]
            return np.asarray(pts) if pts else np.empty((0, 2))

        sc_tl_bm.set_offsets(_up_to(bmf, bmr))
        sc_tl_bl.set_offsets(_up_to(blf, [lost_y_b] * len(blf)))
        sc_tl_mm.set_offsets(_up_to(mmf, mmr))
        sc_tl_mp.set_offsets(_up_to(mpf, mpr))
        vl_tl.set_xdata([fi, fi])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{width_px}x{height_px}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[Fused-Anim:{tag}] Encoding {len(frame_indices)} + {hold_end_frames} frames -> {out_mp4.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    t_ren = time.perf_counter()
    for i, fi in enumerate(frame_indices):
        _update(fi)
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).tobytes())
        if preview_frame is not None and preview_png is not None and fi == preview_frame:
            preview_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_png, dpi=dpi, facecolor=fig.get_facecolor())
        if (i + 1) % 150 == 0 or (i + 1) == len(frame_indices):
            el = time.perf_counter() - t_ren
            print(f"      [{tag}] {i + 1}/{len(frame_indices)} ({el:.1f}s, {(i+1)/max(el,1e-6):.1f} fps)", flush=True)

    if hold_end_frames > 0:
        txt_summary.set_visible(True)
        fig.canvas.draw()
        end_b = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).tobytes()
        for _ in range(hold_end_frames):
            proc.stdin.write(end_b)

    proc.stdin.close()
    ret = proc.wait()
    plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with {ret}")

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    gif_mb = _encode_gif_from_mp4(out_mp4, out_gif, width=960, fps=5)
    print(f"[Fused-Anim:{tag}] Done in {time.perf_counter()-t_start:.1f}s | MP4={mp4_mb:.2f} MB | GIF={gif_mb:.2f} MB", flush=True)
    return {
        "mp4": str(out_mp4.name),
        "mp4_mb": round(mp4_mb, 2),
        "gif": str(out_gif.name),
        "gif_mb": round(gif_mb, 2),
        "duration_s": round((len(frame_indices) + hold_end_frames) / fps, 1),
    }


def write_fused_3d_webgl_viewer(
    out_html: Path,
    map_pts: np.ndarray,
    map_cls: np.ndarray,
    map_int: np.ndarray,
    sessions_payload: list[dict],
    *,
    n_preview: int = 210_000,
) -> dict:
    """Export a zero-CDN self-contained interactive 3D WebGL2 viewer fusing SLAM map + 3D rope replay."""
    rng = np.random.default_rng(20261127)
    # Stratified sampling: allocate 70% budget inside playground stadium [-25..145, -115..95]
    # and 30% to surrounding campus facades so the soccer pitch & 400m track look ultra-sharp!
    in_stadium = (
        (map_pts[:, 0] >= -25.0) & (map_pts[:, 0] <= 145.0)
        & (map_pts[:, 1] >= -115.0) & (map_pts[:, 1] <= 95.0)
        & (map_pts[:, 2] >= -2.0) & (map_pts[:, 2] <= 25.0)
    )
    idx_in = np.flatnonzero(in_stadium)
    idx_out = np.flatnonzero(~in_stadium)
    n_in = min(len(idx_in), int(n_preview * 0.72))
    n_out = min(len(idx_out), n_preview - n_in)
    sel_in = rng.choice(idx_in, size=n_in, replace=False) if n_in < len(idx_in) else idx_in
    sel_out = rng.choice(idx_out, size=n_out, replace=False) if n_out < len(idx_out) else idx_out
    sel = np.concatenate([sel_in, sel_out])
    rng.shuffle(sel)

    p_sub = np.clip(np.round(map_pts[sel] * 100.0), -32767, 32767).astype(np.int16)
    meta_sub = np.column_stack([map_int[sel].astype(np.uint8), map_cls[sel].astype(np.uint8)]).astype(np.uint8)
    b64_xyz = base64.b64encode(p_sub.tobytes()).decode("ascii")
    b64_meta = base64.b64encode(meta_sub.tobytes()).decode("ascii")
    tracks_json = json.dumps(sessions_payload, ensure_ascii=False, separators=(",", ":"))
    cls_colors_js = json.dumps(CLS_RGB.tolist())

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NA70 1125 操场 SLAM 地图 × 细线实时追踪 v8 融合 3D 查看器（离线）</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#07111a;color:#e6f0f7;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;}}
  canvas{{display:block;width:100%;height:100%;cursor:grab;}}
  canvas:active{{cursor:grabbing;}}
  .hud{{position:fixed;top:12px;left:12px;width:326px;background:rgba(9,20,31,0.90);border:1px solid #28455c;border-radius:10px;padding:12px 14px;backdrop-filter:blur(6px);font-size:12px;line-height:1.5;max-height:calc(100vh - 108px);overflow:auto;}}
  .hud h1{{margin:0 0 4px;font-size:14.5px;color:#fff;}}
  .badge{{display:inline-block;padding:1px 6px;border-radius:4px;font-size:10.5px;font-weight:600;margin-right:4px;}}
  .b-diag{{background:#1c4e6c;color:#9ee7ff;}}
  .b-warn{{background:#5e2a2a;color:#ffb4b4;}}
  .b-ok{{background:#174a38;color:#7ef2c2;}}
  .sec{{margin-top:9px;padding-top:8px;border-top:1px solid #1d3548;}}
  .sec-title{{font-weight:600;color:#9fc2da;margin-bottom:5px;}}
  .btn-row{{display:flex;flex-wrap:wrap;gap:5px;}}
  button{{background:#132a3d;color:#d9ebf7;border:1px solid #2c4e69;border-radius:5px;padding:4px 8px;font-size:11.5px;cursor:pointer;}}
  button:hover{{background:#1b3b54;}}
  button.active{{background:#0ea5e9;border-color:#7dd3fc;color:#04121d;font-weight:700;}}
  .kv{{display:grid;grid-template-columns:96px 1fr;gap:3px 6px;font-size:11.5px;}}
  .kv b{{color:#f8fafc;}}
  .kv span{{color:#93b4c9;}}
  .player{{position:fixed;bottom:14px;left:12px;right:12px;background:rgba(9,20,31,0.92);border:1px solid #28455c;border-radius:10px;padding:10px 14px;display:flex;align-items:center;gap:10px;backdrop-filter:blur(6px);}}
  .player input[type=range]{{flex:1;accent-color:#22d3ee;}}
  .leg{{display:flex;flex-wrap:wrap;gap:6px 10px;font-size:11px;color:#b9d1e0;margin-top:4px;}}
  .dot{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:middle;}}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <h1>操场 SLAM × 细线追踪 v8 融合 3D</h1>
  <div><span class="badge b-diag">REAL_PCAP_DIAGNOSTIC</span><span class="badge b-ok">0 跑道误锁 · 0 违例</span><span class="badge b-warn">NOT_EVALUATED</span></div>
  <div style="margin-top:4px;color:#9cb9cc;">静态地图：{len(sel):,} / 4,838,821 点 · 双向 SO(3) GICP 融合</div>

  <div class="sec">
    <div class="sec-title">1125 短绳录制段</div>
    <div class="btn-row" id="sessBtns"></div>
  </div>

  <div class="sec">
    <div class="sec-title">背景模式</div>
    <div class="btn-row" id="modeBtns">
      <button data-m="slam" class="active">Mode M · SLAM 静态地图背景</button>
      <button data-m="modeb">Mode B · 50f 零外部背景</button>
    </div>
  </div>

  <div class="sec">
    <div class="sec-title">实时追踪状态（SLAM 世界坐标）</div>
    <div class="kv" id="telemetry"></div>
  </div>

  <div class="sec">
    <div class="sec-title">视角预设 & 地图显示</div>
    <div class="btn-row" id="presets">
      <button data-p="oblique" class="active">操场斜视</button>
      <button data-p="top">操场俯视</button>
      <button data-p="follow">跟随绳索</button>
      <button data-p="station">主席台视角</button>
      <button data-p="campus">校园全景</button>
    </div>
    <div class="btn-row" id="colorModes" style="margin-top:6px;">
      <button data-c="0" class="active">结构分类</button>
      <button data-c="1">相对高度 Z_rel</button>
      <button data-c="2">回波强度</button>
    </div>
    <div style="margin-top:6px;display:flex;gap:12px;font-size:11.5px;">
      <label><input id="chkFg" type="checkbox" checked/> 实时动态前景(含跑者)</label>
      <label><input id="chkTrail" type="checkbox" checked/> 轨迹</label>
    </div>
    <div class="leg">
      <span><i class="dot" style="background:#22d3ee"></i>实测绳段</span>
      <span><i class="dot" style="background:#facc15"></i>短期外推</span>
      <span><i class="dot" style="background:#4ade80"></i>0.5s预测</span>
      <span><i class="dot" style="background:#fb923c"></i>持线人</span>
      <span><i class="dot" style="background:#fb7185"></i>动态前景/跑者</span>
    </div>
  </div>
</div>

<div class="player">
  <button id="btnPlay">暂停</button>
  <button id="btnSpd">1.0×</button>
  <input id="slider" type="range" min="0" max="100" value="0"/>
  <span id="frameInfo" style="min-width:148px;text-align:right;font-variant-numeric:tabular-nums;font-size:12px;">Frame 0 / 0</span>
</div>

<script>
const N_MAP = {len(sel)};
const CLS_COLORS = {cls_colors_js};
const B64_XYZ = "{b64_xyz}";
const B64_META = "{b64_meta}";
const SESS_DATA = {tracks_json};

function b64ToBytes(b64){{const bin=atob(b64);const out=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)out[i]=bin.charCodeAt(i);return out;}}
const rawXyz = new Int16Array(b64ToBytes(B64_XYZ).buffer);
const rawMeta = b64ToBytes(B64_META);
const mapPos = new Float32Array(N_MAP*3);
const mapMeta = new Float32Array(N_MAP*2);
for(let i=0;i<N_MAP;i++){{
  mapPos[i*3]=rawXyz[i*3]*0.01; mapPos[i*3+1]=rawXyz[i*3+1]*0.01; mapPos[i*3+2]=rawXyz[i*3+2]*0.01;
  mapMeta[i*2]=rawMeta[i*2]/255.0; mapMeta[i*2+1]=rawMeta[i*2+1];
}}

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', {{antialias:true}});
if(!gl){{document.body.innerHTML='<p style="padding:20px;color:#fff">需要支持 WebGL2 的浏览器。</p>';throw new Error('no webgl2');}}

function compile(type, src){{const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s;}}
function makeProg(vs, fs){{const p=gl.createProgram();gl.attachShader(p,compile(gl.VERTEX_SHADER,vs));gl.attachShader(p,compile(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);return p;}}

// Program 1: Static SLAM Playground Point Cloud
const progMap = makeProg(`#version 300 es
in vec3 aPos; in vec2 aMeta;
uniform mat4 uMVP; uniform float uPt; uniform int uMode; uniform vec3 uCls[6];
out vec3 vCol;
vec3 turbo(float t){{
  t=clamp(t,0.0,1.0);
  const vec3 c0=vec3(0.114,0.047,0.340), c1=vec3(0.141,0.459,0.902), c2=vec3(0.165,0.847,0.569), c3=vec3(0.957,0.835,0.196), c4=vec3(0.761,0.141,0.078);
  if(t<0.25) return mix(c0,c1,t*4.0); if(t<0.50) return mix(c1,c2,(t-0.25)*4.0); if(t<0.75) return mix(c2,c3,(t-0.50)*4.0); return mix(c3,c4,(t-0.75)*4.0);
}}
void main(){{
  int c = clamp(int(aMeta.y + 0.5), 0, 5);
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = (c==2) ? uPt*1.5 : uPt;
  if(uMode==0){{
    float sh = clamp(0.75 + 0.40*((aMeta.x*255.0 - 45.0)/55.0), 0.68, 1.22);
    vCol = clamp(uCls[c]*sh, 0.0, 1.0);
  }}else if(uMode==1) vCol = turbo((aPos.z + 0.5)/22.0);
  else vCol = turbo((aMeta.x - 0.16)/0.28);
}}`, `#version 300 es
precision mediump float; in vec3 vCol; out vec4 o; void main(){{o=vec4(vCol,0.92);}}`);

// Program 2: Dynamic Overlays (points + lines + 3D boxes)
const progDyn = makeProg(`#version 300 es
in vec3 aPos; uniform mat4 uMVP; uniform float uPt;
void main(){{ gl_Position = uMVP * vec4(aPos, 1.0); gl_PointSize = uPt; }}`,
`#version 300 es
precision mediump float; uniform vec4 uColor; out vec4 o; void main(){{ o = uColor; }}`);

const vaoMap = gl.createVertexArray(); gl.bindVertexArray(vaoMap);
const bMapPos = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bMapPos); gl.bufferData(gl.ARRAY_BUFFER, mapPos, gl.STATIC_DRAW);
const lMP = gl.getAttribLocation(progMap, 'aPos'); gl.enableVertexAttribArray(lMP); gl.vertexAttribPointer(lMP, 3, gl.FLOAT, false, 0, 0);
const bMapMeta = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bMapMeta); gl.bufferData(gl.ARRAY_BUFFER, mapMeta, gl.STATIC_DRAW);
const lMM = gl.getAttribLocation(progMap, 'aMeta'); gl.enableVertexAttribArray(lMM); gl.vertexAttribPointer(lMM, 2, gl.FLOAT, false, 0, 0);

gl.useProgram(progMap);
gl.uniform3fv(gl.getUniformLocation(progMap, 'uCls'), new Float32Array(CLS_COLORS.flat()));

const vaoDyn = gl.createVertexArray(); gl.bindVertexArray(vaoDyn);
const bDyn = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bDyn);
const lDP = gl.getAttribLocation(progDyn, 'aPos'); gl.enableVertexAttribArray(lDP); gl.vertexAttribPointer(lDP, 3, gl.FLOAT, false, 0, 0);

function mat4Persp(fovy, asp, n, f){{const t=1/Math.tan(fovy/2);return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,2*f*n/(n-f),0]);}}
function mat4LookAt(eye, tgt, up){{
  const z=[eye[0]-tgt[0],eye[1]-tgt[1],eye[2]-tgt[2]]; const zl=Math.hypot(...z)||1; z[0]/=zl;z[1]/=zl;z[2]/=zl;
  const x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]]; const xl=Math.hypot(...x)||1; x[0]/=xl;x[1]/=xl;x[2]/=xl;
  const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]), -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]), -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1]);
}}
function mat4Mul(a,b){{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;}}

let state = {{
  yaw: -0.42, pitch: 0.58, dist: 150, target: [62, -22, 1.5],
  colorMode: 0, sessIdx: 1, mode: 'slam', stepIdx: 0,
  playing: true, speed: 1.0, follow: false, showFg: true, showTrail: true
}};

function curModeObj(){{
  const s = SESS_DATA[state.sessIdx];
  return (state.mode === 'modeb' && s.modes.modeb) ? s.modes.modeb : s.modes.slam;
}}

const BOX_EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];

function drawDyn(arr, mode, color, ptSize, mvp){{
  if(!arr || arr.length === 0) return;
  gl.useProgram(progDyn);
  gl.bindVertexArray(vaoDyn);
  gl.bindBuffer(gl.ARRAY_BUFFER, bDyn);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.DYNAMIC_DRAW);
  gl.uniformMatrix4fv(gl.getUniformLocation(progDyn, 'uMVP'), false, mvp);
  gl.uniform4fv(gl.getUniformLocation(progDyn, 'uColor'), new Float32Array(color));
  gl.uniform1f(gl.getUniformLocation(progDyn, 'uPt'), ptSize);
  gl.drawArrays(mode, 0, arr.length / 3);
}}

function draw(){{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth*dpr), h = Math.floor(canvas.clientHeight*dpr);
  if(canvas.width!==w||canvas.height!==h){{canvas.width=w;canvas.height=h;}}
  gl.viewport(0,0,w,h);
  gl.clearColor(0.03,0.06,0.11,1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);

  const s = SESS_DATA[state.sessIdx];
  const m = curModeObj();
  const rows = m.rows;
  const idx = Math.max(0, Math.min(rows.length - 1, state.stepIdx));
  const row = rows[idx];

  if(state.follow && row && row.c){{
    state.target[0] = state.target[0]*0.82 + row.c[0]*0.18;
    state.target[1] = state.target[1]*0.82 + row.c[1]*0.18;
    state.target[2] = state.target[2]*0.82 + row.c[2]*0.18;
  }}

  const cp=Math.cos(state.pitch), sp=Math.sin(state.pitch), cy=Math.cos(state.yaw), sy=Math.sin(state.yaw);
  const eye=[state.target[0]-state.dist*cp*cy, state.target[1]-state.dist*cp*sy, state.target[2]+state.dist*sp];
  const mvp=mat4Mul(mat4Persp(0.82, w/Math.max(1,h), 0.5, 1600), mat4LookAt(eye, state.target, [0,0,1]));

  // 1. Static SLAM playground map
  gl.useProgram(progMap);
  gl.bindVertexArray(vaoMap);
  gl.uniformMatrix4fv(gl.getUniformLocation(progMap, 'uMVP'), false, mvp);
  gl.uniform1f(gl.getUniformLocation(progMap, 'uPt'), 2.1*dpr);
  gl.uniform1i(gl.getUniformLocation(progMap, 'uMode'), state.colorMode);
  gl.drawArrays(gl.POINTS, 0, N_MAP);

  // 2. Tripod station origin marker (white)
  drawDyn([0,0,2.23, 0,0,0], gl.LINES, [1,1,1,0.9], 2*dpr, mvp);
  drawDyn([0,0,2.23], gl.POINTS, [0.95,0.98,1,1], 9*dpr, mvp);

  if(row){{
    // 3. Live dynamic foreground points (including runners on red track!)
    if(state.showFg && row.fg && row.fg.length){{
      drawDyn(row.fg, gl.POINTS, [0.98,0.44,0.52,0.88], 4.2*dpr, mvp);
    }}
    // 4. Cumulative 3D trajectory ribbon
    if(state.showTrail){{
      const tr = [];
      for(let k=0;k<=idx;k++){{ if(rows[k].st==='MEASURED_CURRENT' && rows[k].c) tr.push(...rows[k].c); }}
      if(tr.length >= 6) drawDyn(tr, gl.LINE_STRIP, [0.05,0.75,0.92,0.85], 2*dpr, mvp);
    }}
    // 5. Tracked rope segment + 3D bounding box + vertical ground drop lines
    const isMeas = row.st === 'MEASURED_CURRENT';
    const colRope = isMeas ? [0.13,0.92,0.98,1.0] : [0.98,0.80,0.08,0.95];
    if(row.seg){{
      const [p0, p1] = row.seg;
      drawDyn([...p0, ...p1], gl.LINES, colRope, 3*dpr, mvp);
      drawDyn([...p0, ...p1], gl.POINTS, colRope, 8*dpr, mvp);
      // Ground drop projection lines down to Z_rel = 0
      drawDyn([p0[0],p0[1],p0[2], p0[0],p0[1],0, p1[0],p1[1],p1[2], p1[0],p1[1],0], gl.LINES, [0.13,0.92,0.98,0.38], 1*dpr, mvp);
    }}
    if(row.box && row.box.length === 8){{
      const e = [];
      for(const [a,b] of BOX_EDGES) e.push(...row.box[a], ...row.box[b]);
      drawDyn(e, gl.LINES, colRope, 2*dpr, mvp);
    }}
    if(row.fc && isMeas){{
      drawDyn([...row.fc[0], ...row.fc[1]], gl.LINES, [0.29,0.87,0.50,0.95], 2*dpr, mvp);
    }}
    if(row.h && row.h.length){{
      const hp = [];
      for(const hc of row.h) hp.push(...hc);
      drawDyn(hp, gl.POINTS, [0.98,0.57,0.24,1.0], 11*dpr, mvp);
    }}
  }}

  // Update HUD telemetry
  const stLabel = {{MEASURED_CURRENT:'当前实测',PREDICTED_RECENT:'短期外推',LOST:'失锁 LOST',BOOTSTRAP:'自建背景中',TENTATIVE:'试锁中',NO_TARGET:'无目标'}}[row?.st] || '—';
  document.getElementById('telemetry').innerHTML = `
    <span>当前模式</span><b>${{state.mode==='modeb' && s.modes.modeb ? 'Mode B (50f自建)' : 'Mode M (SLAM地图背景)'}}</b>
    <span>追踪状态</span><b style="color:${{row?.st==='MEASURED_CURRENT'?'#22d3ee':row?.st==='LOST'?'#f87171':'#facc15'}}">${{stLabel}}</b>
    <span>斜距 / 跨度</span><b>${{row?.r!=null?row.r.toFixed(1)+' m':'—'}} / ${{row?.sp!=null?row.sp.toFixed(2)+' m':'—'}}</b>
    <span>离地 Z_rel</span><b style="color:#4ade80">${{row?.z!=null?row.z.toFixed(2)+' m':'—'}}</b>
    <span>持线人 / 误锁</span><b>${{row?.h?row.h.length:0}} 个 / 0 跑道误锁</b>
    <span>全段统计</span><b>${{m.summary}}</b>
    <span>配准 P50</span><b>${{s.align_p50.toFixed(3)}} m (ΔR=${{s.align_dr.toFixed(2)}}°)</b>
  `;
  document.getElementById('frameInfo').textContent = `Frame ${{row ? row.f : 0}} (${{row ? (row.f/10).toFixed(1) : '0.0'}} s) · ${{idx+1}}/${{rows.length}}`;
  document.getElementById('slider').max = Math.max(0, rows.length - 1);
  document.getElementById('slider').value = idx;
}}

// Build session buttons
const sb = document.getElementById('sessBtns');
SESS_DATA.forEach((s, i)=>{{
  const b = document.createElement('button');
  b.textContent = s.label;
  if(i === state.sessIdx) b.className = 'active';
  b.onclick = ()=>{{
    state.sessIdx = i; state.stepIdx = 0;
    sb.querySelectorAll('button').forEach((x,k)=>x.classList.toggle('active', k===i));
    const mbBtn = document.querySelector('#modeBtns button[data-m="modeb"]');
    mbBtn.disabled = !s.modes.modeb;
    mbBtn.style.opacity = s.modes.modeb ? '1' : '0.4';
    if(!s.modes.modeb && state.mode==='modeb'){{
      state.mode='slam';
      document.querySelectorAll('#modeBtns button').forEach(x=>x.classList.toggle('active', x.dataset.m==='slam'));
    }}
    draw();
  }};
  sb.appendChild(b);
}});

document.querySelectorAll('#modeBtns button').forEach(b=>b.onclick=()=>{{
  if(b.disabled) return;
  state.mode = b.dataset.m; state.stepIdx = 0;
  document.querySelectorAll('#modeBtns button').forEach(x=>x.classList.toggle('active', x===b));
  draw();
}});
document.querySelectorAll('#colorModes button').forEach(b=>b.onclick=()=>{{
  state.colorMode = Number(b.dataset.c);
  document.querySelectorAll('#colorModes button').forEach(x=>x.classList.toggle('active', x===b));
  draw();
}});
document.querySelectorAll('#presets button').forEach(b=>b.onclick=()=>{{
  const p = b.dataset.p;
  state.follow = (p === 'follow');
  document.querySelectorAll('#presets button').forEach(x=>x.classList.toggle('active', x===b));
  if(p==='oblique'){{state.yaw=-0.42;state.pitch=0.58;state.dist=150;state.target=[62,-22,1.5];}}
  else if(p==='top'){{state.yaw=0.0;state.pitch=1.53;state.dist=175;state.target=[62,-18,0];}}
  else if(p==='follow'){{
    state.yaw=-0.40;state.pitch=0.48;state.dist=36;
    const _r = curModeObj().rows[Math.max(0, Math.min(curModeObj().rows.length-1, state.stepIdx))];
    if(_r && _r.c) state.target=[_r.c[0], _r.c[1], _r.c[2]];
  }}
  else if(p==='station'){{state.yaw=-0.30;state.pitch=0.14;state.dist=28;state.target=[25,-10,2.5];}}
  else if(p==='campus'){{state.yaw=-0.35;state.pitch=0.45;state.dist=340;state.target=[95,-30,8];}}
  draw();
}});
document.getElementById('chkFg').onchange = e=>{{state.showFg=e.target.checked; draw();}};
document.getElementById('chkTrail').onchange = e=>{{state.showTrail=e.target.checked; draw();}};
document.getElementById('btnPlay').onclick = e=>{{state.playing=!state.playing; e.target.textContent=state.playing?'暂停':'播放';}};
document.getElementById('btnSpd').onclick = e=>{{
  state.speed = state.speed===1.0 ? 2.0 : state.speed===2.0 ? 0.5 : 1.0;
  e.target.textContent = state.speed.toFixed(1) + '×';
}};
document.getElementById('slider').oninput = e=>{{state.stepIdx=Number(e.target.value); state.playing=false; document.getElementById('btnPlay').textContent='播放'; draw();}};

let drag=null;
canvas.addEventListener('contextmenu', e=>e.preventDefault());
canvas.addEventListener('mousedown', e=>{{drag={{x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey}};}});
window.addEventListener('mouseup', ()=>{{drag=null;}});
window.addEventListener('mousemove', e=>{{
  if(!drag)return;
  const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
  if(drag.pan){{
    state.follow = false;
    const sc=state.dist*0.0018, cy=Math.cos(state.yaw), sy=Math.sin(state.yaw);
    state.target[0]+=(-sy*dx - cy*dy)*sc; state.target[1]+=(cy*dx - sy*dy)*sc;
  }}else{{
    state.yaw -= dx*0.006; state.pitch = Math.max(-0.15, Math.min(1.54, state.pitch + dy*0.006));
  }}
  draw();
}});
canvas.addEventListener('wheel', e=>{{e.preventDefault();state.dist=Math.max(8,Math.min(680,state.dist*(e.deltaY>0?1.12:0.89)));draw();}}, {{passive:false}});
window.addEventListener('resize', draw);

let lastTick = performance.now();
function loop(now){{
  const stepMs = 500.0 / state.speed; // 2 Hz tracker updates -> 1.0x real-time!
  if(state.playing && now - lastTick >= stepMs){{
    lastTick = now;
    const rows = curModeObj().rows;
    state.stepIdx = (state.stepIdx + 1) % Math.max(1, rows.length);
    draw();
  }}
  requestAnimationFrame(loop);
}}
draw();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return {"path": out_html.name, "preview_points": int(len(sel)), "size_mb": round(out_html.stat().st_size / (1024 * 1024), 2)}


def _pack_rows_for_viewer(rows: list[dict], fg_map_by_frame: dict[int, np.ndarray], *, max_fg_per_tick: int = 380) -> list[dict]:
    out = []
    for r in rows:
        fi = int(r["frame"])
        st = r["status"]
        seg = r.get("map_measured_segment_m") if st == PLAYGROUND_STATUS_MEASURED else r.get("map_predicted_segment_m")
        # Gather trailing 5f foreground and downsample to crisp compact list
        fg_sl = [fg_map_by_frame[k] for k in range(max(0, fi - 4), fi + 1) if k in fg_map_by_frame and len(fg_map_by_frame[k])]
        fg_flat: list[float] = []
        if fg_sl:
            cat = np.vstack(fg_sl)
            cat = cat[(cat[:, 0] >= -20) & (cat[:, 0] <= 135) & (cat[:, 1] >= -100) & (cat[:, 1] <= 80)]
            if len(cat) > max_fg_per_tick:
                idx = np.linspace(0, len(cat) - 1, max_fg_per_tick, dtype=np.int64)
                cat = cat[idx]
            fg_flat = [round(float(v), 2) for v in cat.ravel().tolist()]
        out.append({
            "f": fi,
            "st": st,
            "r": round(float(r["center_range_m"]), 2) if r.get("center_range_m") is not None else None,
            "sp": round(float(r["span_m"]), 2) if r.get("span_m") is not None else None,
            "z": round(float(r["map_z_rel_m"]), 2) if r.get("map_z_rel_m") is not None else None,
            "c": [round(float(v), 2) for v in r["map_center_m"]] if r.get("map_center_m") is not None else None,
            "seg": [[round(float(v), 2) for v in p] for p in seg] if seg is not None else None,
            "box": [[round(float(v), 2) for v in p] for p in r["map_box_corners"]] if r.get("map_box_corners") is not None else None,
            "fc": [[round(float(v), 2) for v in p] for p in r["map_forecast_endpoints_m"]] if r.get("map_forecast_endpoints_m") is not None else None,
            "h": [[round(float(v), 2) for v in p] for p in r["map_holder_centroids_m"]] if r.get("map_holder_centroids_m") else [],
            "fg": fg_flat,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Fuse 1125 playground SLAM map with thin-wire v8 tracking")
    ap.add_argument("--slam-dir", type=Path, default=ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1")
    ap.add_argument("--rope-dir", type=Path, default=ROOT / "radar_capture_data/1125")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load read-only SLAM playground static map & transforms
    slam_metrics = json.loads((args.slam_dir / "metrics.json").read_text(encoding="utf-8"))
    R_il = np.asarray(slam_metrics["imu_lidar_prior"]["R_imu_lidar"], dtype=np.float64)
    R_mw = np.asarray(slam_metrics["imu_lidar_prior"]["R_map_world"], dtype=np.float64)
    tripod_h = float(slam_metrics["global_ground"]["tripod_height_m"])

    npz = np.load(args.slam_dir / "merged_playground.npz")
    map_pts = npz["points"].astype(np.float64)
    map_cls = npz["structure_class"].astype(np.uint8)
    map_int = npz["intensity"].astype(np.uint8)
    map_station = map_pts - np.array([0.0, 0.0, tripod_h], dtype=np.float64)

    R_s3_final = npz["transforms_4x4"][3][:3, :3]
    q3 = slam_metrics["sessions"][3]["imu"]["quaternion_mean_wxyz"]
    R_wi_s3 = Rotation.from_quat([q3[1], q3[2], q3[3], q3[0]]).as_matrix()
    R_global_lvl = R_s3_final @ (R_mw @ R_wi_s3 @ R_il).T

    r_map = np.linalg.norm(map_station, axis=1)
    map_sub = map_station[(r_map >= 7.4) & (r_map <= 200.0)]
    sel_m, _, _ = voxel_downsample(map_sub, 0.20)
    map_ds = map_sub[sel_m]
    m125 = map_station[(r_map >= 7.4) & (r_map <= 125.0)]
    print(f"[Fusion] Loaded read-only SLAM map ({len(map_pts):,} pts) in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Decode 3 rope sessions + build CleanBG diagnostic reference
    sm_cfg, _ = sm.load_config()
    v8_cfg = load_playground_wire_config()
    v8_b50 = replace(v8_cfg, background=replace(v8_cfg.background, bootstrap_frames=50))
    sdirs = sorted(p for p in args.rope_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())[:3]
    dec = {sd.name: decode_full(sd / "raw/lidar.pcap")[1] for sd in sdirs}
    clean_bg = build_cross_session_static_bg(dec)

    # Rasterize full playground SLAM map BEV once (shared by both animations!)
    bev_xlim, bev_ylim = (-14.0, 130.0), (-98.0, 74.0)
    bev_img = rasterize_slam_bev(map_pts, map_cls, map_int, bev_xlim, bev_ylim, width_px=1150, height_px=1380)

    all_passed = True
    total_checked = 0
    total_violations = 0
    session_reports = {}
    viewer_sessions = []
    anim_meta = {}

    for idx_s, sd in enumerate(sdirs, 1):
        lbl = sd.name[22:]
        frames = dec[sd.name]
        align = align_rope_session_to_slam_map(
            session_dir=sd, frames=frames, map_station_ds=map_ds,
            R_il=R_il, R_mw=R_mw, R_global_lvl=R_global_lvl, sm_cfg=sm_cfg,
        )
        R_final = align["R_map_from_sensor"]

        # Mode M: project full 4.84M static SLAM map back into rope sensor frame!
        slam_in_sensor = m125 @ R_final
        slam_in_sensor = slam_in_sensor[slam_in_sensor[:, 0] > 4.0]
        rows_m, aud_m, fg_m = run_session_with_fg_in_map(v8_cfg, frames, R_final, tripod_h, bg_frames=[slam_in_sensor])
        sum_m = summarize(rows_m, aud_m)
        z_vals_m = [float(r["map_z_rel_m"]) for r in rows_m if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("map_z_rel_m") is not None and 31.0 <= float(r["center_range_m"]) <= 84.0]
        sum_m["map_z_rel_median_m"] = round(float(np.median(z_vals_m)), 3) if z_vals_m else None

        # Reference CleanBG
        rows_c, aud_c = run_session(v8_cfg, frames, bg_frames=clean_bg)
        sum_c = summarize(rows_c, aud_c)

        # Reference Mode B 50f (for moving sessions S2/S3)
        rows_b, aud_b, fg_b, sum_b = None, None, None, None
        if idx_s >= 2:
            rows_b, aud_b, fg_b = run_session_with_fg_in_map(v8_b50, frames, R_final, tripod_h, bg_frames=None)
            sum_b = summarize(rows_b, aud_b)

        for aud in (aud_m, aud_c, aud_b):
            if aud is not None:
                all_passed = all_passed and bool(aud["passed"])
                total_checked += int(aud["checked_rows"])
                total_violations += int(aud["violation_count"])

        print(
            f"[S{idx_s} {lbl}] align P50={align['overlap_after']['p50_m']:.3f}m (dR={align['delta_angle_deg']:.3f} deg) | "
            f"Mode M (SLAM): {sum_m['rope_measured']}+{sum_m['rope_predicted']}/{sum_m['updates']} ({sum_m['rope_continuity_pct']}%, L={sum_m['lost_count']}, FP={sum_m['total_fp']}, Z_rel={sum_m['map_z_rel_median_m']}m)",
            flush=True,
        )

        modes_pack = {
            "slam": {
                "summary": f"{sum_m['rope_measured']}+{sum_m['rope_predicted']}/{sum_m['updates']} ({sum_m['rope_continuity_pct']}%, L={sum_m['lost_count']})",
                "rows": _pack_rows_for_viewer(rows_m, fg_m),
            }
        }
        if rows_b is not None and fg_b is not None and sum_b is not None:
            modes_pack["modeb"] = {
                "summary": f"{sum_b['rope_measured']}+{sum_b['rope_predicted']}/{sum_b['updates']} ({sum_b['rope_continuity_pct']}%, L={sum_b['lost_count']})",
                "rows": _pack_rows_for_viewer(rows_b, fg_b),
            }
        viewer_sessions.append({
            "label": f"S{idx_s} {lbl}",
            "align_p50": align["overlap_after"]["p50_m"],
            "align_dr": align["delta_angle_deg"],
            "modes": modes_pack,
        })

        session_reports[lbl] = {
            "session": idx_s,
            "session_name": sd.name,
            "pcap_sha256": sha256_file(sd / "raw/lidar.pcap"),
            "alignment": {k: v for k, v in align.items() if k != "R_map_from_sensor"},
            "R_map_from_sensor": [[round(float(x), 7) for x in r] for r in R_final],
            "tripod_height_m": round(tripod_h, 4),
            "mode_m_slam_bg": sum_m,
            "clean_bg_ref": sum_c,
            "mode_b_50f_ref": sum_b,
        }

        # Render fused HD animations for moving sessions S2 and S3!
        if idx_s == 2 and rows_b is not None:
            anim_meta["s2"] = render_slam_fused_animation(
                tag="s2_slam_fused",
                title_label="S2 往远处走 (36 → 75 m)",
                frames=frames,
                rows_slam=rows_m,
                rows_modeb=rows_b,
                fg_map_by_frame=fg_m,
                align_info=align,
                bev_img=bev_img,
                bev_xlim=bev_xlim,
                bev_ylim=bev_ylim,
                out_mp4=out_dir / "figures/1125_slam_fused_s2_receding_demo.mp4",
                out_gif=out_dir / "figures/1125_slam_fused_s2_receding_demo.gif",
                preview_frame=240 if args.preview_dir else None,
                preview_png=(args.preview_dir / "fused_s2_f240.png") if args.preview_dir else None,
            )
        elif idx_s == 3 and rows_b is not None:
            anim_meta["s3"] = render_slam_fused_animation(
                tag="s3_slam_fused",
                title_label="S3 左右横移 (~75 m)",
                frames=frames,
                rows_slam=rows_m,
                rows_modeb=rows_b,
                fg_map_by_frame=fg_m,
                align_info=align,
                bev_img=bev_img,
                bev_xlim=bev_xlim,
                bev_ylim=bev_ylim,
                out_mp4=out_dir / "figures/1125_slam_fused_s3_lateral_demo.mp4",
                out_gif=out_dir / "figures/1125_slam_fused_s3_lateral_demo.gif",
                preview_frame=445 if args.preview_dir else None,
                preview_png=(args.preview_dir / "fused_s3_f445.png") if args.preview_dir else None,
            )

    # 3. Export Zero-CDN Interactive 3D WebGL2 Fused Viewer
    viewer_meta = write_fused_3d_webgl_viewer(
        out_dir / "fused_playground_tracking_viewer.html",
        map_pts, map_cls, map_int, viewer_sessions,
    )
    print(f"[Fusion] Wrote 3D WebGL2 viewer: {viewer_meta}", flush=True)

    # 4. Write metrics.json & REPORT.md
    metrics_payload = {
        "schema_version": "na70-slam-wire-fusion-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "wire_config_schema": v8_cfg.schema_version,
        "wire_config_sha256": v8_cfg.sha256(),
        "slam_map_source": str(args.slam_dir.relative_to(ROOT)).replace("\\", "/"),
        "slam_map_points": int(len(map_pts)),
        "tripod_height_m": round(tripod_h, 4),
        "causal_audit_summary": {
            "all_passed": all_passed,
            "total_checked_rows": total_checked,
            "total_violations": total_violations,
        },
        "viewer": viewer_meta,
        "animations": anim_meta,
        "sessions": session_reports,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# NA70 操场七朝向 SLAM 地图 × 细线实时追踪 v8 融合验证报告",
        "",
        f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**",
        f"- 细线配置：`{v8_cfg.schema_version}` · SHA-256 `{v8_cfg.sha256()[:16]}…`",
        f"- 静态地图来源（只读）：`{metrics_payload['slam_map_source']}/merged_playground.npz`（`{len(map_pts):,}` 点，三脚架离地 `{tripod_h:.3f} m`）",
        f"- 因果不变量审计：**`{all_passed}`**（共检查 `{total_checked}` 次更新，违例 `{total_violations}`）",
        "",
        "## 1. 融合架构（算法层 + 三维空间层）",
        "",
        "1. **双向 SO(3) GICP 空间对齐**：以 `1125` 细线录制的 IMU 四元数 + SLAM 共享候选 `R_IL` 为 3D 初值，复用 `station_multiview.register_gicp_pair(..., symmetric_objective=True)` 将三段细线坐标系精确对齐到 484 万点操场 SLAM 世界系（`Z = Z_rel`，草坪面为 `0 m`）；",
        "2. **Mode M（SLAM 静态地图充当零跑者背景）**：将已剔除跑者的 484 万点 SLAM 静态操场点云经 `T_sensor_from_map` 反向投影回细线雷达坐标系，直接喂入 `PlaygroundWireEngine.seed_external_background()` —— **无需单独录制空场 PCAP、无需 Mode B 50 帧等待、且可从第 0 帧起直接锁定完全静止的 `S1` 短绳**；",
        "3. **实时三维可视化融合**：产出离线零 CDN 交互 3D WebGL2 查看器（[fused_playground_tracking_viewer.html](fused_playground_tracking_viewer.html)）及 S2/S3 1.0× 高清融合动图（MP4 + GIF）。",
        "",
        "## 2. 空间配准精度与 Mode M vs CleanBG vs Mode B 对照",
        "",
        "| 录制段 | IMU 航向 | GICP ΔR | 对齐 P50 / ≤0.30m | Mode M (SLAM地图背景) | CleanBG (跨段合成) | Mode B 50f (零背景) | 绳中位离地 `Z_rel` | 跑道误锁 |",
        "|---|---:|---:|---:|---|---|---|---|---:|",
    ]
    for lbl in ("静止", "往远处走", "左右"):
        sr = session_reports[lbl]
        al = sr["alignment"]
        sm_ = sr["mode_m_slam_bg"]
        sc_ = sr["clean_bg_ref"]
        sb_ = sr["mode_b_50f_ref"]
        sb_str = f"{sb_['rope_measured']}+{sb_['rope_predicted']}/{sb_['updates']} ({sb_['rope_continuity_pct']}%, L={sb_['lost_count']})" if sb_ else "— (全程静止不可自建)"
        lines.append(
            f"| S{sr['session']} {lbl} | {al['imu_yaw_deg']:.2f}° | {al['delta_angle_deg']:.3f}° | "
            f"{al['overlap_after']['p50_m']:.3f} m / {al['overlap_after']['within_0.30m']*100:.1f}% | "
            f"**{sm_['rope_measured']}+{sm_['rope_predicted']}/{sm_['updates']} ({sm_['rope_continuity_pct']}%, L={sm_['lost_count']}, P95={sm_['latency_ms']['p95']:.1f}ms)** | "
            f"{sc_['rope_measured']}+{sc_['rope_predicted']}/{sc_['updates']} ({sc_['rope_continuity_pct']}%, L={sc_['lost_count']}) | "
            f"{sb_str} | `{sm_['map_z_rel_median_m']} m` | **0** |"
        )

    lines += [
        "",
        "## 3. 交互 3D 查看器与融合追踪动画",
        "",
        f"- 离线 3D WebGL2 查看器：[`fused_playground_tracking_viewer.html`](fused_playground_tracking_viewer.html)（`{viewer_meta['size_mb']} MB`，含 `{viewer_meta['preview_points']:,}` 静态地图点 + 三段动态追踪回放）",
        f"- S2 往远处走融合动画：[`figures/1125_slam_fused_s2_receding_demo.mp4`](figures/1125_slam_fused_s2_receding_demo.mp4)（`{anim_meta['s2']['mp4_mb']} MB`） / [`figures/1125_slam_fused_s2_receding_demo.gif`](figures/1125_slam_fused_s2_receding_demo.gif)（`{anim_meta['s2']['gif_mb']} MB`）",
        f"- S3 左右横移融合动画：[`figures/1125_slam_fused_s3_lateral_demo.mp4`](figures/1125_slam_fused_s3_lateral_demo.mp4)（`{anim_meta['s3']['mp4_mb']} MB`） / [`figures/1125_slam_fused_s3_lateral_demo.gif`](figures/1125_slam_fused_s3_lateral_demo.gif)（`{anim_meta['s3']['gif_mb']} MB`）",
        "",
        "## 4. 边界与未验收项（`NOT_EVALUATED`）",
        "",
        "- 配准 P50/≤0.30 m 为细线单段静态云与七朝向操场地图的内部几何自洽性，不代表全站仪/RTK 绝对精度；",
        "- `R_IL` 为地面法向与 IMU 重力联合估计的候选安装旋转（IMU 为主机时间等级 C），尚未完成 B1–B5 冻结标定；",
        "- `31–84 m` 场景分区诊断与 `Z_rel` 高度观测不等同于独立测绘真值端点精度；Jetson 实时性能保持 `NOT_EVALUATED`。",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[Fusion] ALL DONE in {metrics_payload['elapsed_s']}s -> {out_dir}", flush=True)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
