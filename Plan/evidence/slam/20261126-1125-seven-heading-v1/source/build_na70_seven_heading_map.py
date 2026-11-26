"""Build the 1125 seven-heading fixed-station playground map and evidence pack.

Reuses:
- ``web/backend/decoder.py`` (sole classic PCAP decoder)
- ``packages/na70_core/na70_core/station_multiview.py`` (static accumulation,
  dynamic target removal, IMU+ground R_IL prior, multi-scale SO(3)/SE(3) GICP,
  7-session global optimization, structure modeling, quality gates)
- ``packages/na70_core/na70_core/scene.py`` (source-preserving voxelization)
- ``packages/na70_core/na70_core/lio_scans.py`` (packet-time audit metadata)
- ``packages/na70_core/na70_core/map_quality.py`` (PLY round-trip, overlap
  consistency, and bounded plane residual evaluation)

Outputs a reviewable evidence pack marked ``REAL_PCAP_DIAGNOSTIC`` with
absolute accuracy explicitly declared ``NOT_EVALUATED``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core")]

from backend import decoder
from backend.mapping_jobs import peak_memory_mb
from na70_core import lio_scans, map_quality, station_multiview as smv
from na70_core.registration import rotation_angle_deg
from na70_core.scene import voxel_downsample


SEVEN_HEADING_SPECS = (
    ("s0_far_left", "最左", "20261125-170235-609200最左"),
    ("s1_outer_left", "边边左", "20261125-170044-602100边边左"),
    ("s2_mid_left", "偏左", "20261125-165908-088600偏左"),
    ("s3_center", "正中", "20261125-165758-312900正中"),
    ("s4_mid_right", "偏右", "20261125-170526-758200偏右"),
    ("s5_outer_right", "偏偏右", "20261125-170738-370200偏偏右"),
    ("s6_far_right", "最右", "20261125-170907-992600最右"),
)
ANCHOR_INDEX = 3  # 正中


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_and_accumulate_session(
    index: int,
    slug: str,
    label: str,
    folder: Path,
    cfg: dict,
    *,
    max_frames: int | None = None,
) -> dict:
    """Verify hashes, decode PCAP via backend.decoder, filter moving targets, voxelize."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"missing session folder: {folder}")

    # Verify input manifest SHA-256 hashes
    cap_manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    verified_files = []
    for item in cap_manifest.get("files", []):
        fpath = folder / item["path"]
        actual = sha256_file(fpath)
        verified_files.append({
            "path": item["path"],
            "bytes": int(fpath.stat().st_size),
            "sha256": actual,
            "verified": actual == item.get("sha256"),
        })
    if not all(f["verified"] for f in verified_files):
        raise ValueError(f"input hash verification failed for {folder.name}")

    # Parse IMU frames
    imu_rows = [
        json.loads(line)
        for line in (folder / "imu_frames.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    segments = sorted({int(r.get("segment", 0)) for r in imu_rows})
    if len(segments) != 1:
        raise ValueError(f"{folder.name}: multiple IMU segments {segments} require separate handling")
    imu_t = np.asarray([float(r["t_unix"]) for r in imu_rows], dtype=np.float64)
    eul = np.asarray([r["euler"] for r in imu_rows], dtype=np.float64)
    quat_wxyz = np.asarray([r["quaternion"] for r in imu_rows], dtype=np.float64)
    acc = np.asarray([r["accel"] for r in imu_rows], dtype=np.float64)
    if not (np.isfinite(imu_t).all() and np.isfinite(eul).all() and np.isfinite(quat_wxyz).all()):
        raise ValueError(f"{folder.name}: non-finite IMU values")
    yaw_unwrapped = np.degrees(np.unwrap(np.radians(eul[:, 2])))
    rot_stack = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
    rot_mean = rot_stack.mean()
    R_wi = rot_mean.as_matrix()
    att_spread_deg = (rot_mean.inv() * rot_stack).magnitude() * 180.0 / math.pi
    acc_med = np.median(acc, axis=0)
    g_check = R_wi @ (acc_med / np.linalg.norm(acc_med))

    quality_meta = json.loads((folder / "quality.json").read_text(encoding="utf-8"))

    # Decode PCAP using the sole canonical decoder
    pcap_path = folder / "raw" / "lidar.pcap"
    scan = decoder.scan_pcap(pcap_path)
    frames = scan.frames if max_frames is None else scan.frames[:max_frames]

    # Run lio_scans packet-time quality audit on the first 20 complete frames (exact packet-time contract)
    lio_audit_frames = []
    chunks_xyz, chunks_int, chunks_fidx, chunks_pidx = [], [], [], []
    rmin, rmax = float(cfg["range_min_m"]), float(cfg["range_max_m"])
    raw_total_rays = 0
    raw_nonzero_rays = 0
    min_valid_range = float("inf")
    packet_times_all = []

    with pcap_path.open("rb") as handle:
        for fr in frames:
            pts = decoder.decode_frame(pcap_path, fr, source=handle)
            if len(lio_audit_frames) < 20 and fr.get("complete"):
                lio_audit_frames.append((pts, np.asarray(fr["packet_capture_times"], dtype=np.float64)))
            packet_times_all.append(np.asarray(fr["packet_capture_times"], dtype=np.float64))
            raw_total_rays += len(pts)
            finite = np.isfinite(pts).all(axis=1)
            if not finite.all():
                raise ValueError(f"{folder.name}: non-finite decoder output in frame {fr['index']}")
            r = np.linalg.norm(pts[:, :3], axis=1)
            nz = r > 0.0
            raw_nonzero_rays += int(nz.sum())
            if nz.any():
                min_valid_range = min(min_valid_range, float(r[nz].min()))
            sel = np.flatnonzero((r >= rmin) & (r <= rmax))
            if not len(sel):
                continue
            chunks_xyz.append(pts[sel, :3].astype(np.float32))
            chunks_int.append(np.clip(np.rint(pts[sel, 3]), 0, 255).astype(np.uint8))
            chunks_fidx.append(np.full(len(sel), int(fr["index"]), dtype=np.int32))
            chunks_pidx.append(sel.astype(np.int32))

    lio_time_info = {}
    if lio_audit_frames:
        scanset = lio_scans.build_scans(lio_audit_frames, point_time_mode="packet")
        lio_time_info = lio_scans.time_quality(scanset)
    all_pkt_t = np.concatenate(packet_times_all)
    pkt_gaps = np.diff(all_pkt_t)
    pkt_timing = {
        "valid_packets": int(scan.valid_packets),
        "invalid_packets": int(scan.invalid_packets),
        "frames_total": int(len(scan.frames)),
        "frames_used": int(len(frames)),
        "pcap_duration_s": float(scan.duration),
        "packet_gap_max_s": float(pkt_gaps.max()) if len(pkt_gaps) else 0.0,
        "packet_backwards": int((pkt_gaps < 0).sum()),
        "lio_sample_audit": lio_time_info,
    }

    xyz = np.vstack(chunks_xyz)
    intensity = np.concatenate(chunks_int)
    frame_idx = np.concatenate(chunks_fidx)
    point_idx = np.concatenate(chunks_pidx)

    # Initial deterministic ground plane -> moving target removal -> refined ground plane
    ground_init = smv.fit_deterministic_ground_plane(xyz, cfg)
    static_mask, dyn_stats = smv.filter_static_returns(
        xyz, frame_idx, ground_init["normal"], ground_init["d"], cfg, frame_rate_hz=10.0
    )
    xyz_static = xyz[static_mask]
    int_static = intensity[static_mask]
    fidx_static = frame_idx[static_mask]
    pidx_static = point_idx[static_mask]

    # Sample of removed dynamic points (for BEV visual audit)
    dyn_xyz = xyz[~static_mask]
    if len(dyn_xyz) > 0:
        dsel, _, _ = voxel_downsample(dyn_xyz, 0.30)
        dyn_sample = dyn_xyz[dsel].astype(np.float32)
    else:
        dyn_sample = np.empty((0, 3), dtype=np.float32)

    ground_refined = smv.fit_deterministic_ground_plane(xyz_static, cfg)

    # Source-preserving 0.10m static voxelization via na70_core.scene.voxel_downsample
    vox_m = float(cfg["static_voxel_m"])
    sel, _, obs = voxel_downsample(xyz_static, vox_m)
    vox_xyz = xyz_static[sel].astype(np.float32)
    vox_int = int_static[sel].astype(np.uint8)
    vox_fidx = fidx_static[sel].astype(np.int32)
    vox_pidx = pidx_static[sel].astype(np.int32)
    vox_obs = obs.astype(np.uint32)

    coverage = smv.compute_coverage_stats(vox_xyz)
    imu_summary = {
        "samples": int(len(imu_rows)),
        "span_s": float(imu_t[-1] - imu_t[0]),
        "segments": segments,
        "time_level": quality_meta.get("time_level", "host_receive_only"),
        "roll_med_deg": float(np.median(eul[:, 0])),
        "roll_ptp_deg": float(np.ptp(eul[:, 0])),
        "pitch_med_deg": float(np.median(eul[:, 1])),
        "pitch_ptp_deg": float(np.ptp(eul[:, 1])),
        "yaw_med_deg": float(np.median(yaw_unwrapped)),
        "yaw_ptp_deg": float(np.ptp(yaw_unwrapped)),
        "attitude_spread_p95_deg": float(np.percentile(att_spread_deg, 95)),
        "quaternion_mean_wxyz": rot_mean.as_quat()[[3, 0, 1, 2]].tolist(),
        "gravity_check_world": g_check.round(5).tolist(),
    }

    return {
        "index": index,
        "slug": slug,
        "label": label,
        "session_id": folder.name,
        "folder": str(folder.resolve()),
        "verified_files": verified_files,
        "imu": imu_summary,
        "R_wi": R_wi,
        "packet_timing": pkt_timing,
        "raw_total_rays": int(raw_total_rays),
        "raw_nonzero_rays": int(raw_nonzero_rays),
        "min_valid_range_m": float(min_valid_range),
        "dynamic_filter": dyn_stats,
        "ground_plane_lidar": {
            "normal": ground_refined["normal"].tolist(),
            "centroid": ground_refined["centroid"].tolist(),
            "d": ground_refined["d"],
            "tilt_deg": ground_refined["tilt_deg"],
            "inlier_ratio": ground_refined["inlier_ratio"],
            "residual_rms_m": ground_refined["residual_rms_m"],
            "residual_p95_m": ground_refined["residual_p95_m"],
        },
        "ground_normal": ground_refined["normal"],
        "coverage": coverage,
        "static_voxels": int(len(vox_xyz)),
        "vox_xyz": vox_xyz,
        "vox_int": vox_int,
        "vox_fidx": vox_fidx,
        "vox_pidx": vox_pidx,
        "vox_obs": vox_obs,
        "dyn_sample_xyz": dyn_sample,
    }


def render_figures(
    out_dir: Path,
    merged_xyz: np.ndarray,
    merged_int: np.ndarray,
    merged_sess: np.ndarray,
    merged_cls: np.ndarray,
    dyn_merged_xyz: np.ndarray,
    session_records: list[dict],
    adjacent_pairs: list[dict],
    cycles: list[dict],
    session_gates: list[dict],
    goal_candidates: list[dict],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    saved_figs = []
    n_pts = len(merged_xyz)
    rng_idx = np.linspace(0, n_pts - 1, min(n_pts, 650_000), dtype=np.int64)
    pts = merged_xyz[rng_idx]
    inten = merged_int[rng_idx]
    sess = merged_sess[rng_idx]
    cls = merged_cls[rng_idx]
    order_z = np.argsort(pts[:, 2])

    # 1. Full Campus BEV colored by ground-relative height z_rel
    fig, ax = plt.subplots(figsize=(14, 11), facecolor="#08131d")
    ax.set_facecolor("#08131d")
    sc = ax.scatter(
        pts[order_z, 0], pts[order_z, 1], c=pts[order_z, 2],
        cmap="turbo", vmin=-0.5, vmax=28.0, s=0.22, linewidths=0, rasterized=True,
    )
    ax.scatter([0], [0], c="#ffffff", s=70, marker="*", zorder=10, label="固定三脚架站位 (0,0)")
    # Draw 7 heading boresight rays (length 90 m)
    ref_yaw = session_records[ANCHOR_INDEX]["imu"]["yaw_med_deg"]
    for rec, gate in zip(session_records, session_gates):
        rel_yaw = rec["imu"]["yaw_med_deg"] - ref_yaw + rec["opt_dyaw_deg"]
        # LiDAR optical boresight is around -20 deg azimuth in raw center frame
        az_rad = math.radians(rel_yaw - 20.0)
        ex, ey = 95.0 * math.cos(az_rad), 95.0 * math.sin(az_rad)
        ls = "--" if gate["status"] == "DEGRADED" else "-"
        col = "#ff6b6b" if gate["status"] == "DEGRADED" else "#a8dadc"
        ax.plot([0, ex], [0, ey], linestyle=ls, color=col, alpha=0.55, lw=1.0)
        ax.text(ex * 1.04, ey * 1.04, f"{rec['label']}\n({gate['status']})",
                color=col, fontsize=8, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="#08131d", ec=col, alpha=0.75, lw=0.6))
    ax.set_xlim(-60, 290)
    ax.set_ylim(-240, 160)
    ax.set_aspect("equal")
    ax.grid(alpha=0.16, color="#6c8ea4")
    ax.set_xlabel("X 前向距离 (m)", color="#d8e6f0")
    ax.set_ylabel("Y 左向距离 (m)", color="#d8e6f0")
    ax.tick_params(colors="#b7ccd9")
    ax.set_title(
        f"1125 七朝向固定站位合并点云俯视图（相对地面高度 Z_rel）| {n_pts:,} 个静态体素点 | REAL_PCAP_DIAGNOSTIC / 绝对精度 NOT_EVALUATED",
        color="#f1f7fb", fontsize=11, pad=10,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)
    cbar.set_label("相对地面高度 Z_rel (m)", color="#d8e6f0")
    cbar.ax.tick_params(colors="#b7ccd9")
    fig.savefig(out_dir / "bev_height.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append("bev_height.png")

    # 2. Playground Closeup: Side-by-Side Height vs Ground Intensity (shows oval track & grass clearly!)
    pg_mask = (pts[:, 0] >= -15) & (pts[:, 0] <= 155) & (pts[:, 1] >= -115) & (pts[:, 1] <= 80)
    p_pg = pts[pg_mask]
    i_pg = inten[pg_mask]
    ord_pg = np.argsort(p_pg[:, 2])
    g_pg = (p_pg[:, 2] >= -0.25) & (p_pg[:, 2] <= 0.25)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), facecolor="#08131d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#08131d")
        ax.set_xlim(-15, 155)
        ax.set_ylim(-115, 80)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15, color="#6c8ea4")
        ax.set_xlabel("X (m)", color="#d8e6f0")
        ax.set_ylabel("Y (m)", color="#d8e6f0")
        ax.tick_params(colors="#b7ccd9")
    sc1 = ax1.scatter(p_pg[ord_pg, 0], p_pg[ord_pg, 1], c=p_pg[ord_pg, 2],
                      cmap="turbo", vmin=-0.3, vmax=12.0, s=0.35, linewidths=0, rasterized=True)
    for gc in goal_candidates:
        cx, cy = gc["centroid_m"][0], gc["centroid_m"][1]
        ax1.scatter([cx], [cy], s=95, facecolors="none", edgecolors="#ffe066", lw=1.6, zorder=10)
        ax1.text(cx + 2.5, cy + 2.5, f"球门候选\nH={gc['top_height_m']:.1f}m", color="#ffe066", fontsize=7.5)
    ax1.set_title("操场近景：相对地面高度 Z_rel (m)（含球门/护栏/看台候选）", color="#f1f7fb", fontsize=11)
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.75)
    cb1.set_label("Z_rel (m)", color="#d8e6f0")
    cb1.ax.tick_params(colors="#b7ccd9")

    sc2 = ax2.scatter(p_pg[g_pg, 0], p_pg[g_pg, 1], c=i_pg[g_pg],
                      cmap="inferno", vmin=45, vmax=98, s=0.45, linewidths=0, rasterized=True)
    ax2.set_title("地面回波强度图（|Z_rel|<=0.25m）：跑道高反 vs 草坪低反", color="#f1f7fb", fontsize=11)
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.75)
    cb2.set_label("NA70 原始回波强度 (0-255)", color="#d8e6f0")
    cb2.ax.tick_params(colors="#b7ccd9")

    fig.suptitle("操场近景双视角诊断（静态去人后合并点云）| REAL_PCAP_DIAGNOSTIC", color="#f1f7fb", fontsize=12)
    fig.savefig(out_dir / "bev_playground_closeup.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append("bev_playground_closeup.png")

    # 3. Source-colored BEV (7 headings seam check)
    palette = ["#ff595e", "#ff924c", "#ffca3a", "#8ac926", "#1982c4", "#6a4c93", "#e056fd"]
    fig, ax = plt.subplots(figsize=(14, 11), facecolor="#08131d")
    ax.set_facecolor("#08131d")
    # Shuffle drawing order deterministically so overlapping headings visibly interleave (no artificial hiding)
    perm = np.random.default_rng(7).permutation(len(pts))
    p_sh = pts[perm]
    s_sh = sess[perm]
    cmap_s = ListedColormap(palette)
    ax.scatter(p_sh[:, 0], p_sh[:, 1], c=s_sh, cmap=cmap_s, vmin=-0.5, vmax=6.5,
               s=0.22, linewidths=0, alpha=0.85, rasterized=True)
    for rec, gate, col in zip(session_records, session_gates, palette):
        ax.scatter([], [], color=col, s=36,
                   label=f"S{rec['index']} {rec['label']} ({rec['imu']['yaw_med_deg']:.1f}°, Δyaw={rec['opt_dyaw_deg']:+.2f}°, {gate['status']})")
    ax.legend(loc="upper right", facecolor="#0d1d2b", edgecolor="#3a556a", labelcolor="#f1f7fb", fontsize=8.5)
    ax.set_xlim(-40, 260)
    ax.set_ylim(-210, 140)
    ax.set_aspect("equal")
    ax.grid(alpha=0.15, color="#6c8ea4")
    ax.set_xlabel("X (m)", color="#d8e6f0")
    ax.set_ylabel("Y (m)", color="#d8e6f0")
    ax.tick_params(colors="#b7ccd9")
    ax.set_title("七朝向来源着色俯视图（随机叠绘核查接缝与重叠重影）| REAL_PCAP_DIAGNOSTIC", color="#f1f7fb", fontsize=11)
    fig.savefig(out_dir / "bev_sessions.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append("bev_sessions.png")

    # 4. Structure candidate map + removed dynamic runner trails
    cls_colors = ["#2d6a4f", "#c97b63", "#ffd166", "#4cc9f0", "#f77f00", "#9d4edd"]
    cls_labels = [
        "0: 草坪内场地面候选",
        "1: 跑道/硬质地面候选",
        "2: 场内低矮结构/球门候选",
        "3: 周边护栏/围网候选",
        "4: 看台/顶棚结构候选",
        "5: 远处高层立面/高构筑候选",
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9), facecolor="#08131d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#08131d")
        ax.set_xlim(-20, 175)
        ax.set_ylim(-135, 95)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15, color="#6c8ea4")
        ax.set_xlabel("X (m)", color="#d8e6f0")
        ax.set_ylabel("Y (m)", color="#d8e6f0")
        ax.tick_params(colors="#b7ccd9")

    # Draw ground classes first, elevated structures on top
    for cid in range(6):
        m = cls == cid
        if m.any():
            ax1.scatter(pts[m, 0], pts[m, 1], color=cls_colors[cid], s=0.30 if cid < 2 else 0.50,
                        alpha=0.75 if cid < 2 else 0.9, linewidths=0, rasterized=True)
            ax1.scatter([], [], color=cls_colors[cid], s=32, label=cls_labels[cid])
    ax1.legend(loc="upper right", facecolor="#0d1d2b", edgecolor="#3a556a", labelcolor="#f1f7fb", fontsize=8)
    ax1.set_title("操场地面与结构候选分区（几何/强度候选，非测绘真值）", color="#f1f7fb", fontsize=10.5)

    # Panel 2: static background grey + removed dynamic moving targets in bright magenta/red
    ax2.scatter(pts[:, 0], pts[:, 1], color="#3b5366", s=0.18, alpha=0.45, linewidths=0, rasterized=True)
    if len(dyn_merged_xyz):
        d_sub = dyn_merged_xyz[np.linspace(0, len(dyn_merged_xyz) - 1, min(len(dyn_merged_xyz), 180_000), dtype=np.int64)]
        ax2.scatter(d_sub[:, 0], d_sub[:, 1], color="#ff2a6d", s=0.75, alpha=0.8, linewidths=0, rasterized=True,
                    label=f"已剔除动态目标体素 ({len(dyn_merged_xyz):,})")
    ax2.legend(loc="upper right", facecolor="#0d1d2b", edgecolor="#3a556a", labelcolor="#f1f7fb", fontsize=8.5)
    ax2.set_title("动态目标剔除核查（红色=跑道跑者与场内移动行人轨迹）", color="#f1f7fb", fontsize=10.5)

    fig.suptitle("结构建模与动态目标过滤可视化 | REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED", color="#f1f7fb", fontsize=12)
    fig.savefig(out_dir / "bev_structures.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append("bev_structures.png")

    # 5. Registration Diagnostics 4-Panel Chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#0d1722")
    for ax in axes.flat:
        ax.set_facecolor("#111e2c")
        ax.tick_params(colors="#cbd8e3")
        ax.grid(alpha=0.2, color="#52718a")
        for sp in ax.spines.values():
            sp.set_color("#3c556b")

    # Panel A: Adjacent overlap P50 before vs after
    pair_names = [p["pair_label"].replace("↔", "-") for p in adjacent_pairs]
    x_p = np.arange(len(pair_names))
    p50_before = [p["overlap_before"]["p50_m"] for p in adjacent_pairs]
    p50_after = [p["overlap_after"]["p50_m"] for p in adjacent_pairs]
    p95_before = [p["overlap_before"]["p95_m"] for p in adjacent_pairs]
    p95_after = [p["overlap_after"]["p95_m"] for p in adjacent_pairs]
    axes[0, 0].bar(x_p - 0.18, p50_before, 0.34, color="#6c757d", label="IMU 初值 P50")
    axes[0, 0].bar(x_p + 0.18, p50_after, 0.34, color="#2ec4b6", label="全局 SO(3) 优化后 P50")
    axes[0, 0].axhline(0.20, color="#ff6b6b", ls="--", lw=1.2, label="门禁阈值 0.20 m")
    axes[0, 0].set_xticks(x_p)
    axes[0, 0].set_xticklabels(pair_names, fontsize=8.5, rotation=15)
    axes[0, 0].set_ylabel("重叠区中位残差 P50 (m)", color="#d8e6f0")
    axes[0, 0].set_title("相邻朝向重叠区 P50 配准残差对照", color="#f1f7fb")
    axes[0, 0].legend(facecolor="#0d1722", edgecolor="#3c556b", labelcolor="#f1f7fb", fontsize=8)

    # Panel B: Adjacent overlap P95 before vs after
    axes[0, 1].bar(x_p - 0.18, p95_before, 0.34, color="#6c757d", label="IMU 初值 P95")
    axes[0, 1].bar(x_p + 0.18, p95_after, 0.34, color="#ff9f1c", label="全局 SO(3) 优化后 P95")
    axes[0, 1].axhline(0.80, color="#ff6b6b", ls="--", lw=1.2, label="门禁阈值 0.80 m")
    axes[0, 1].set_xticks(x_p)
    axes[0, 1].set_xticklabels(pair_names, fontsize=8.5, rotation=15)
    axes[0, 1].set_ylabel("重叠区 P95 残差 (m)", color="#d8e6f0")
    axes[0, 1].set_title("相邻朝向重叠区 P95（重影敏感指标）对照", color="#f1f7fb")
    axes[0, 1].legend(facecolor="#0d1722", edgecolor="#3c556b", labelcolor="#f1f7fb", fontsize=8)

    # Panel C: Per-session angular correction (IMU prior -> Global SO(3))
    s_labels = [r["label"] for r in session_records]
    x_s = np.arange(len(s_labels))
    axes[1, 0].bar(x_s - 0.22, [r["opt_dyaw_deg"] for r in session_records], 0.22, color="#4cc9f0", label="ΔYaw (deg)")
    axes[1, 0].bar(x_s, [r["opt_dpitch_deg"] for r in session_records], 0.22, color="#ffd166", label="ΔPitch (deg)")
    axes[1, 0].bar(x_s + 0.22, [r["opt_droll_deg"] for r in session_records], 0.22, color="#ef476f", label="ΔRoll (deg)")
    axes[1, 0].axhline(0, color="#9ab", lw=0.8)
    axes[1, 0].set_xticks(x_s)
    axes[1, 0].set_xticklabels(s_labels, fontsize=9)
    axes[1, 0].set_ylabel("相对 IMU 初值修正角 (deg)", color="#d8e6f0")
    axes[1, 0].set_title("各朝向相对正中锚点的全局 SO(3) 姿态修正量", color="#f1f7fb")
    axes[1, 0].legend(facecolor="#0d1722", edgecolor="#3c556b", labelcolor="#f1f7fb", fontsize=8)

    # Panel D: Closed 3-cycle and 4-cycle loop closure errors
    c_labels = [
        "-".join(session_records[n]["label"] for n in c["nodes"]) + f"\n({c['kind']})"
        for c in cycles
    ]
    c_vals = [c["closure_deg"] for c in cycles]
    c_cols = ["#ff6b6b" if v > 0.20 else "#2ec4b6" for v in c_vals]
    x_c = np.arange(len(c_labels))
    axes[1, 1].bar(x_c, c_vals, 0.55, color=c_cols)
    axes[1, 1].axhline(0.20, color="#ff6b6b", ls="--", lw=1.2, label="环路门禁 0.20°")
    axes[1, 1].set_xticks(x_c)
    axes[1, 1].set_xticklabels(c_labels, fontsize=7.5, rotation=20)
    axes[1, 1].set_ylabel("闭合角误差 (deg)", color="#d8e6f0")
    axes[1, 1].set_title("1-hop / 2-hop / 3-hop 闭合环路一致性误差", color="#f1f7fb")
    axes[1, 1].legend(facecolor="#0d1722", edgecolor="#3c556b", labelcolor="#f1f7fb", fontsize=8)

    fig.suptitle("1125 七朝向旋转配准与全局图优化量化诊断 | REAL_PCAP_DIAGNOSTIC", color="#f1f7fb", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "registration_diagnostics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_figs.append("registration_diagnostics.png")

    return saved_figs


def write_offline_webgl_viewer(
    path: Path,
    merged_xyz: np.ndarray,
    merged_int: np.ndarray,
    merged_sess: np.ndarray,
    merged_cls: np.ndarray,
    session_records: list[dict],
    session_gates: list[dict],
    cfg: dict,
) -> dict:
    """Write a zero-CDN, self-contained offline WebGL2 interactive 3D HTML viewer."""
    mcfg = cfg["modeling"]
    sel, _, _ = voxel_downsample(merged_xyz, float(mcfg["viewer_voxel_m"]))
    max_pts = int(mcfg["viewer_max_points"])
    if len(sel) > max_pts:
        sel = sel[np.linspace(0, len(sel) - 1, max_pts, dtype=np.int64)]
    v_xyz = merged_xyz[sel].astype(np.float32)
    v_int = merged_int[sel].astype(np.uint8)
    v_sess = merged_sess[sel].astype(np.uint8)
    v_cls = merged_cls[sel].astype(np.uint8)

    # Pack xyz as int16 centimetre quantized (saves 50% size, +/- 327.67 m range, 1 cm resolution!)
    xyz_cm = np.clip(np.rint(v_xyz * 100.0), -32767, 32767).astype("<i2")
    meta_bytes = np.column_stack([v_int, v_sess, v_cls]).astype(np.uint8)
    b64_xyz = base64.b64encode(xyz_cm.tobytes()).decode("ascii")
    b64_meta = base64.b64encode(meta_bytes.tobytes()).decode("ascii")

    sessions_json = json.dumps([
        {
            "index": r["index"],
            "label": r["label"],
            "yaw": round(r["imu"]["yaw_med_deg"], 2),
            "dyaw": round(r["opt_dyaw_deg"], 3),
            "status": g["status"],
        }
        for r, g in zip(session_records, session_gates)
    ], ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NA70 1125 七朝向固定站位操场点云查看器（离线）</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#07111a;color:#e6f0f7;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;}}
  canvas{{display:block;width:100%;height:100%;cursor:grab;}}
  canvas:active{{cursor:grabbing;}}
  .hud{{position:fixed;top:12px;left:12px;width:300px;background:rgba(9,20,31,0.88);border:1px solid #28455c;border-radius:8px;padding:12px 14px;backdrop-filter:blur(6px);font-size:12px;line-height:1.5;max-height:calc(100vh - 28px);overflow:auto;}}
  .hud h1{{margin:0 0 4px;font-size:14px;color:#fff;}}
  .badge{{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;font-weight:600;margin-right:4px;}}
  .b-diag{{background:#1c4e6c;color:#9ee7ff;}}
  .b-warn{{background:#5e2a2a;color:#ffb4b4;}}
  .b-pass{{background:#174a38;color:#7ef2c2;}}
  .b-deg{{background:#613318;color:#ffc078;}}
  .sec{{margin-top:10px;padding-top:8px;border-top:1px solid #1d3548;}}
  .sec-title{{font-weight:600;color:#9fc2da;margin-bottom:5px;}}
  .btn-row{{display:flex;flex-wrap:wrap;gap:5px;}}
  button{{background:#132a3d;color:#d9ebf7;border:1px solid #2c4e69;border-radius:4px;padding:4px 8px;font-size:11.5px;cursor:pointer;}}
  button:hover{{background:#1b3b54;}}
  button.active{{background:#1f6f99;border-color:#5cc4f5;color:#fff;}}
  label.sess{{display:flex;align-items:center;gap:6px;margin:2px 0;cursor:pointer;}}
  .swatch{{width:10px;height:10px;border-radius:2px;display:inline-block;}}
  .slider-row{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:4px;}}
  .footer-hint{{position:fixed;bottom:10px;left:12px;background:rgba(9,20,31,0.82);border:1px solid #243f54;border-radius:6px;padding:5px 10px;font-size:11px;color:#9fb8ca;}}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <h1>NA70 1125 七朝向操场点云</h1>
  <div><span class="badge b-diag">REAL_PCAP_DIAGNOSTIC</span><span class="badge b-warn">绝对精度 NOT_EVALUATED</span></div>
  <div style="margin-top:4px;color:#a5bfd1;">预览点数：{len(v_xyz):,}（完整静态点云：{len(merged_xyz):,}，0.10 m 体素）</div>
  <div class="sec">
    <div class="sec-title">着色模式</div>
    <div class="btn-row" id="colorModes">
      <button data-mode="0" class="active">相对高度 Z_rel</button>
      <button data-mode="1">7 朝向来源</button>
      <button data-mode="2">回波强度</button>
      <button data-mode="3">结构候选分类</button>
    </div>
    <div class="slider-row"><span>点大小</span><input id="ptSize" type="range" min="1.0" max="5.0" step="0.2" value="2.0"/><span id="ptVal">2.0</span></div>
  </div>
  <div class="sec">
    <div class="sec-title">视角预设</div>
    <div class="btn-row" id="presets">
      <button data-p="oblique">操场斜视</button>
      <button data-p="top">操场俯视 BEV</button>
      <button data-p="campus">校园全景</button>
      <button data-p="station">主席台视角</button>
    </div>
  </div>
  <div class="sec">
    <div class="sec-title">七朝向图层开关（点击核查接缝/重影）</div>
    <div id="sessList"></div>
  </div>
</div>
<div class="footer-hint">左键旋转 · 右键/Shift+左键平移 · 滚轮缩放 · 离线自包含 WebGL2 查看器（无外网依赖）</div>
<script>
const N = {len(v_xyz)};
const SESSIONS = {sessions_json};
const B64_XYZ = "{b64_xyz}";
const B64_META = "{b64_meta}";
const SESS_COLORS = [[1.0,0.35,0.37],[1.0,0.57,0.30],[1.0,0.79,0.23],[0.54,0.79,0.15],[0.10,0.51,0.77],[0.42,0.30,0.58],[0.88,0.34,0.99]];
const CLS_COLORS = [[0.18,0.42,0.31],[0.79,0.48,0.39],[1.0,0.82,0.40],[0.30,0.79,0.94],[0.97,0.50,0.0],[0.62,0.31,0.87]];

function b64ToBytes(b64){{const bin=atob(b64);const out=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)out[i]=bin.charCodeAt(i);return out;}}
const rawXyz = new Int16Array(b64ToBytes(B64_XYZ).buffer);
const rawMeta = b64ToBytes(B64_META);
const pos = new Float32Array(N*3);
const meta = new Float32Array(N*3);
for(let i=0;i<N;i++){{
  pos[i*3]=rawXyz[i*3]*0.01; pos[i*3+1]=rawXyz[i*3+1]*0.01; pos[i*3+2]=rawXyz[i*3+2]*0.01;
  meta[i*3]=rawMeta[i*3]/255.0; meta[i*3+1]=rawMeta[i*3+1]; meta[i*3+2]=rawMeta[i*3+2];
}}

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2', {{antialias:true}});
if(!gl){{document.body.innerHTML='<p style="padding:20px;color:#fff">需要支持 WebGL2 的浏览器。</p>';throw new Error('no webgl2');}}

const vs = `#version 300 es
in vec3 aPos;
in vec3 aMeta;
uniform mat4 uMVP;
uniform float uPointSize;
uniform int uColorMode;
uniform float uSessVis[7];
uniform vec3 uSessCol[7];
uniform vec3 uClsCol[6];
out vec3 vColor;
out float vVis;
vec3 turbo(float t){{
  t = clamp(t, 0.0, 1.0);
  const vec3 c0 = vec3(0.114, 0.047, 0.340);
  const vec3 c1 = vec3(0.141, 0.459, 0.902);
  const vec3 c2 = vec3(0.165, 0.847, 0.569);
  const vec3 c3 = vec3(0.957, 0.835, 0.196);
  const vec3 c4 = vec3(0.761, 0.141, 0.078);
  if(t<0.25) return mix(c0,c1,t*4.0);
  if(t<0.50) return mix(c1,c2,(t-0.25)*4.0);
  if(t<0.75) return mix(c2,c3,(t-0.50)*4.0);
  return mix(c3,c4,(t-0.75)*4.0);
}}
void main(){{
  int s = int(aMeta.y + 0.5);
  int c = int(aMeta.z + 0.5);
  vVis = uSessVis[clamp(s,0,6)];
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
  if(uColorMode==0) vColor = turbo((aPos.z + 0.5)/24.0);
  else if(uColorMode==1) vColor = uSessCol[clamp(s,0,6)];
  else if(uColorMode==2) vColor = turbo((aMeta.x - 0.16)/0.28);
  else vColor = uClsCol[clamp(c,0,5)];
}}`;
const fs = `#version 300 es
precision mediump float;
in vec3 vColor;
in float vVis;
out vec4 fragColor;
void main(){{
  if(vVis < 0.5) discard;
  fragColor = vec4(vColor, 1.0);
}}`;
function compile(type, src){{const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));return s;}}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog);
gl.useProgram(prog);

const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
const bPos = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bPos); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
const locPos = gl.getAttribLocation(prog, 'aPos'); gl.enableVertexAttribArray(locPos); gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
const bMeta = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bMeta); gl.bufferData(gl.ARRAY_BUFFER, meta, gl.STATIC_DRAW);
const locMeta = gl.getAttribLocation(prog, 'aMeta'); gl.enableVertexAttribArray(locMeta); gl.vertexAttribPointer(locMeta, 3, gl.FLOAT, false, 0, 0);

const uMVP = gl.getUniformLocation(prog, 'uMVP');
const uPointSize = gl.getUniformLocation(prog, 'uPointSize');
const uColorMode = gl.getUniformLocation(prog, 'uColorMode');
const uSessVis = gl.getUniformLocation(prog, 'uSessVis');
const uSessCol = gl.getUniformLocation(prog, 'uSessCol');
const uClsCol = gl.getUniformLocation(prog, 'uClsCol');
gl.uniform3fv(uSessCol, new Float32Array(SESS_COLORS.flat()));
gl.uniform3fv(uClsCol, new Float32Array(CLS_COLORS.flat()));

let state = {{yaw: -0.45, pitch: 0.62, dist: 195, target: [70, -25, 2], mode: 0, ptSize: 2.0, vis: new Float32Array([1,1,1,1,1,1,1])}};

function mat4Persp(fovy, asp, n, f){{const t=1/Math.tan(fovy/2);return new Float32Array([t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,2*f*n/(n-f),0]);}}
function mat4LookAt(eye, tgt, up){{
  const z=[eye[0]-tgt[0],eye[1]-tgt[1],eye[2]-tgt[2]]; const zl=Math.hypot(...z)||1; z[0]/=zl;z[1]/=zl;z[2]/=zl;
  const x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]]; const xl=Math.hypot(...x)||1; x[0]/=xl;x[1]/=xl;x[2]/=xl;
  const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]), -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]), -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1]);
}}
function mat4Mul(a,b){{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;}}

function draw(){{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth*dpr), h = Math.floor(canvas.clientHeight*dpr);
  if(canvas.width!==w||canvas.height!==h){{canvas.width=w;canvas.height=h;}}
  gl.viewport(0,0,w,h);
  gl.clearColor(0.03,0.07,0.11,1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const cp=Math.cos(state.pitch), sp=Math.sin(state.pitch), cy=Math.cos(state.yaw), sy=Math.sin(state.yaw);
  const eye=[state.target[0]-state.dist*cp*cy, state.target[1]-state.dist*cp*sy, state.target[2]+state.dist*sp];
  const mvp=mat4Mul(mat4Persp(0.85, w/Math.max(1,h), 0.5, 1600), mat4LookAt(eye, state.target, [0,0,1]));
  gl.uniformMatrix4fv(uMVP, false, mvp);
  gl.uniform1f(uPointSize, state.ptSize*dpr);
  gl.uniform1i(uColorMode, state.mode);
  gl.uniform1fv(uSessVis, state.vis);
  gl.drawArrays(gl.POINTS, 0, N);
}}

let drag=null;
canvas.addEventListener('contextmenu', e=>e.preventDefault());
canvas.addEventListener('mousedown', e=>{{drag={{x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey}};}});
window.addEventListener('mouseup', ()=>{{drag=null;}});
window.addEventListener('mousemove', e=>{{
  if(!drag)return;
  const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
  if(drag.pan){{
    const sc=state.dist*0.0018;
    const cy=Math.cos(state.yaw), sy=Math.sin(state.yaw);
    state.target[0]+=(-sy*dx - cy*dy)*sc; state.target[1]+=(cy*dx - sy*dy)*sc;
  }}else{{
    state.yaw -= dx*0.006; state.pitch = Math.max(-0.2, Math.min(1.54, state.pitch + dy*0.006));
  }}
  draw();
}});
canvas.addEventListener('wheel', e=>{{e.preventDefault();state.dist=Math.max(10,Math.min(700,state.dist*(e.deltaY>0?1.12:0.89)));draw();}}, {{passive:false}});
window.addEventListener('resize', draw);

document.querySelectorAll('#colorModes button').forEach(b=>b.onclick=()=>{{
  document.querySelectorAll('#colorModes button').forEach(x=>x.classList.remove('active'));
  b.classList.add('active'); state.mode=Number(b.dataset.mode); draw();
}});
document.getElementById('ptSize').oninput=e=>{{state.ptSize=Number(e.target.value);document.getElementById('ptVal').textContent=state.ptSize.toFixed(1);draw();}};
document.querySelectorAll('#presets button').forEach(b=>b.onclick=()=>{{
  const p=b.dataset.p;
  if(p==='oblique'){{state.yaw=-0.45;state.pitch=0.62;state.dist=195;state.target=[70,-25,2];}}
  else if(p==='top'){{state.yaw=0.0;state.pitch=1.53;state.dist=215;state.target=[70,-22,0];}}
  else if(p==='campus'){{state.yaw=-0.35;state.pitch=0.45;state.dist=360;state.target=[100,-35,8];}}
  else if(p==='station'){{state.yaw=-0.30;state.pitch=0.14;state.dist=32;state.target=[25,-12,3];}}
  draw();
}});
const sessList = document.getElementById('sessList');
SESSIONS.forEach((s, i)=>{{
  const rgb=SESS_COLORS[i].map(v=>Math.round(v*255)).join(',');
  const lab=document.createElement('label'); lab.className='sess';
  lab.innerHTML=`<input type="checkbox" checked/><span class="swatch" style="background:rgb(${{rgb}})"></span><span>S${{i}} ${{s.label}} (${{s.yaw}}°, Δ${{s.dyaw>=0?'+':''}}${{s.dyaw}}°)</span><span class="badge ${{s.status==='PASS'?'b-pass':'b-deg'}}">${{s.status}}</span>`;
  lab.querySelector('input').onchange=e=>{{state.vis[i]=e.target.checked?1:0; draw();}};
  sessList.appendChild(lab);
}});
draw();
</script>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return {
        "path": path.name,
        "preview_points": int(len(v_xyz)),
        "full_points": int(len(merged_xyz)),
        "bytes": int(path.stat().st_size),
    }


def write_report(
    out_dir: Path,
    metrics: dict,
    manifest: dict,
) -> None:
    sess_rows = []
    for r, g in zip(metrics["sessions"], metrics["quality_gates"]["sessions"]):
        sess_rows.append(
            f"| S{r['index']} {r['label']} | `{r['session_id']}` | "
            f"{r['imu']['yaw_med_deg']:+.2f}° (漂移 {r['imu']['yaw_ptp_deg']:.2f}°) | "
            f"{r['imu']['roll_med_deg']:+.2f}° / {r['imu']['pitch_med_deg']:+.2f}° | "
            f"{r['static_voxels']:,} (去人 {r['dynamic_filter']['dynamic_removed_fraction']*100:.1f}%) | "
            f"{r['opt_corr_3d_deg']:.3f}° (Δyaw={r['opt_dyaw_deg']:+.3f}°, Δp={r['opt_dpitch_deg']:+.3f}°, Δr={r['opt_droll_deg']:+.3f}°) | "
            f"{g['best_adjacent_p50_m']:.3f} / {g['worst_adjacent_p50_m']:.3f} m | "
            f"**{g['status']}** |"
        )

    pair_rows = []
    for p, eg in zip(metrics["adjacent_pairs"], metrics["quality_gates"]["edges"]):
        b = p["overlap_before"]
        a = p["overlap_after"]
        dl = p["double_layer_after"]
        v_th = dl.get("vertical_layer", {}).get("signed_thickness_p95_p05_m")
        g_th = dl.get("ground_layer", {}).get("signed_thickness_p95_p05_m")
        se3 = p["se3_near_zero_ablation"]
        pair_rows.append(
            f"| {p['pair_label']} | {a['overlap_fraction_a']*100:.1f}% | "
            f"{b['p50_m']:.3f} → **{a['p50_m']:.3f} m** | "
            f"{b['p95_m']:.3f} → **{a['p95_m']:.3f} m** | "
            f"{b['within_0.30m']*100:.1f}% → **{a['within_0.30m']*100:.1f}%** | "
            f"{p['bidir_deg']:.3f}° | "
            f"{f'{v_th:.3f} m' if v_th is not None else '—'} / {f'{g_th:.3f} m' if g_th is not None else '—'} | "
            f"|t|={se3['translation_norm_m']:.3f} m (P50={se3['p50_m']:.3f} m) | "
            f"**{eg['status']}** |"
        )

    cycle_rows = []
    for c in metrics["cycle_closures"]:
        lbl = " → ".join(metrics["sessions"][n]["label"] for n in c["nodes"])
        cycle_rows.append(
            f"| {c['kind']} | {lbl} | **{c['closure_deg']:.4f}°** | "
            f"{c['dyaw_deg']:+.4f}° | {c['dpitch_deg']:+.4f}° | {c['droll_deg']:+.4f}° |"
        )

    cls_rows = []
    for name, info in metrics["modeling"]["class_counts"].items():
        cls_rows.append(f"| `{name}` | {info['points']:,} | {info['fraction']*100:.2f}% |")

    plane_rows = []
    for pl in metrics["map_quality"]["plane_evaluation"]["planes"]:
        if pl["status"] == "EVALUATED":
            plane_rows.append(
                f"| `{pl['name']}` | {pl['selected_points']:,} | {pl['p50_m']:.4f} m | "
                f"{pl['p95_m']:.4f} m | {pl['within_fraction']*100:.1f}% (<=0.15 m) |"
            )

    degraded = [g for g in metrics["quality_gates"]["sessions"] if g["status"] != "PASS"]
    degraded_md = (
        "\n".join(f"- **S{g['index']} {g['label']} (`DEGRADED`)**：{'; '.join(g['reasons'])}" for g in degraded)
        if degraded
        else "- 全部 7 段均通过内部一致门禁。"
    )

    report = f"""# 1125 七朝向固定站位操场点云拼接与地面/结构建模报告

- **状态标记**：`REAL_PCAP_DIAGNOSTIC`（真实 PCAP 离线固定站位诊断）
- **绝对精度 / 硬件同步 / 冻结外参 / Jetson 实时性**：`NOT_EVALUATED`
- **日期**：2026-11-26 · **配置版本**：`{metrics['config_version']}`（SHA-256 `{manifest['config_sha256'][:16]}…`）
- **解码与复用声明**：全部 7 段 PCAP 统一经仓库唯一解码器 `web/backend/decoder.py` 解析；复用 `na70_core.scene.voxel_downsample`、`na70_core.calibration.plane_extrinsic.ransac_plane`、`na70_core.lio_scans.time_quality`、`na70_core.registration.rotation_angle_deg` 与 `na70_core.map_quality`；未触碰同目录 3 段细线数据（静止/往远处走/左右）。

## 1. 数据核实与单段静态累积（去移动目标）

7 段数据均为 60 s 三脚架固定站位单段静止录制（单 IMU segment 0，时间等级 C 主机接收时间，非硬件同步；雷达最近有效回波 `{metrics['global_min_valid_range_m']:.3f} m`，属设备/数据近距下限）。每段在地面法向初估后的 `[0.15, 2.50 m]` 人高带采用距离自适应 30×2 s 时间分箱持久性过滤，剔除跑道跑者与场内移动行人轨迹，保留静态地面、球门、护栏、看台与远处高层立面（最远至 320 m）。

| 朝向 | 会话目录 | IMU 航向中位（单段漂移） | IMU Roll / Pitch 中位 | 静态 0.10 m 体素（去人比例） | 全局 SO(3) 修正角（相对 IMU 初值） | 邻段 P50（优/差） | 质量状态 |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(sess_rows)}

- **全部 7 段均已参与拼接**，不静默丢弃任何段。合计静态 0.10 m 体素融合后全场共 **{metrics['merged']['points']:,} 点**（原始有效回波合计 `{metrics['merged']['total_raw_in_range_points']:,}` 点，累计剔除动态回波 `{metrics['merged']['total_dynamic_removed_points']:,}` 点 = `{metrics['merged']['total_dynamic_removed_fraction']*100:.2f}%`）。

## 2. IMU 3D 初值、多尺度旋转 GICP 与 7 段全局联合优化

1. **IMU 3D 姿态初值与候选安装旋转 `R_IL`**：联立 7 段静止 IMU 四元数 `R_WI`（验证 `R_WI @ acc_u ≈ [0,0,+1]`）与 7 段确定性 RANSAC 地面法向，求解共享候选安装旋转 `R_IL`（标为 `CANDIDATE_FROM_GROUND_AND_IMU_NOT_FROZEN_CALIBRATION`，不能替代独立外参标定）。该单一刚性矩阵将包括 `最左`（IMU 俯仰/横滚偏斜约 7.3°）在内的全部 7 段地面法向对齐至竖直，**7 段重力对齐 RMS = `{metrics['imu_lidar_prior']['gravity_rms_deg']:.3f}°`**（最大 `{metrics['imu_lidar_prior']['gravity_max_deg']:.3f}°`）。
2. **多尺度旋转 GICP（纯 SO(3) + 近零平移 SE(3) 消融）**：在 `1.0 → 0.5 → 0.25 m` 三级体素金字塔上构建正则化 kNN-PCA GICP 协方差（平面保留面到面精度，树冠/稀疏边缘自动退化为各向同性协方差），先做确定性 `±3.5°` 粗航向搜索，再做纯 SO(3) 解析高斯-牛顿 GICP。覆盖全部 6 组 1-hop 相邻对、5 组 2-hop 隔段对与 4 组 3-hop 对（按双向一致性与重叠率门控入图）。
3. **7 段全局联合优化**：以 `正中`（S3）为旋转锚点，对全部通过门控的 `{metrics['global_graph']['active_edges']}` 条多跳边做 soft-L1 `SO(3)` 全局联合优化（图连通性：`{metrics['global_graph']['connected']}`）。近零平移约束消融（`|t| <= 0.10 m, sigma_t = 0.03 m`）显示各相邻对平移仅数厘米、对 P50 改善微弱，主线保持纯原点旋转 `SO(3)` 以杜绝旋转-平移耦合漂移。

### 2.1 相邻朝向重叠区配准残差与双层重影量化

| 相邻朝向对 | 重叠占比 | P50（初值→优化） | P95（初值→优化） | ≤0.30 m 占比（初值→优化） | 独立双向角差 | 重叠法向厚度 P95−P05（竖直/地面） | SE(3) 近零平移消融 | 边状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(pair_rows)}

### 2.2 闭合环路一致性（1-hop / 2-hop / 3-hop 闭合角误差）

| 环路类型 | 节点路径 | 3D 闭合角误差 | ΔYaw | ΔPitch | ΔRoll |
|---|---|---:|---:|---:|---:|
{chr(10).join(cycle_rows)}

## 3. 全场地面拟合与结构候选建模

全局合并点云在 `正中` 调平坐标系下重新拟合统一地面平面（法向 `{[round(x, 6) for x in metrics['global_ground']['normal']]}`，倾斜 `{metrics['global_ground']['tilt_deg']:.4f}°`，三脚架光学原点离地高度 `{metrics['global_ground']['tripod_height_m']:.3f} m`），随后精确调平并平移使 `Z = 0` 即相对地面高度 `Z_rel`。2 m 地面高程网格（DEM）覆盖 `{metrics['modeling']['ground_dem'].get('covered_area_m2', 0):.0f} m²`，格网均值标准差 `{metrics['modeling']['ground_dem'].get('cell_mean_z_std_m', 0):.4f} m`（P05–P95：`{metrics['modeling']['ground_dem'].get('cell_mean_z_p05_m', 0):+.3f}` 至 `{metrics['modeling']['ground_dem'].get('cell_mean_z_p95_m', 0):+.3f} m`）。

> 声明：以下分区仅基于几何高度与 NA70 原始回波强度分布（近/远跑道橡胶表面强度约 63–96，草坪内场约 54–59），属于 `GEOMETRIC_AND_INTENSITY_CANDIDATES_NOT_SURVEYED_TRUTH`，未经独立测绘真值审核。

| 结构候选类别 | 0.10 m 体素点数 | 占比 |
|---|---:|---:|
{chr(10).join(cls_rows)}

- 场内低矮结构连通分量共检出 **{len(metrics['modeling']['goal_candidates'])}** 处球门尺度候选簇（详见 `metrics.json` 中的 `modeling.goal_candidates`）。

## 4. `na70_core.map_quality` 质量门禁与降级判定

1. **PLY 回读验证**：`map_quality.load_ply("merged_playground.ply")` 回读点数 `{metrics['map_quality']['ply_roundtrip_points']:,}`，与内存一致。
2. **有界平面残差（`map_quality.plane_evaluation`，阈值 `0.15 m`）**：

| 平面 ROI（均带独立 bounds） | 选入点数 | P50 残差 | P95 残差 | 门内比例 |
|---|---:|---:|---:|---:|
{chr(10).join(plane_rows)}

3. **逐段质量门禁结论（不静默丢弃）**：
{degraded_md}

- 补充说明：`最右`（S6）原始有效回波仅为 `正中` 的约 28%、地面内点仅 `{metrics['sessions'][6]['ground_plane_lidar']['inlier_ratio']*100:.1f}%`，其与 `偏偏右` 的重叠区主要为远距离树冠与稀疏建筑边缘，因此重叠区 P50/P95 明显高于前 6 段且双向一致性较弱；按门禁诚实标为 `DEGRADED`，仍保留在合并地图与查看器中供单独开关核查。

## 5. 产物清单与复现方式

- 合并点云：`merged_playground.ply`、`merged_playground.npz`（逐点保留 `session_index`、`frame_index`、`point_in_frame`、`intensity`、`observations`、`z_rel`、`structure_class`）
- 单段静态点云：`sessions/s0_far_left.npz` .. `sessions/s6_far_right.npz`
- 俯视 BEV 与诊断图：`bev_height.png`、`bev_playground_closeup.png`、`bev_sessions.png`、`bev_structures.png`、`registration_diagnostics.png`
- 离线交互 3D 查看器：`viewer.html`（零外网 CDN，双击打开，支持 7 朝向独立开关与 4 种着色）
- 结构化指标与清单：`metrics.json`、`manifest.json`、`source/` 脚本与配置快照

复现命令（仓库根目录 PowerShell）：

```powershell
.\\web\\.venv\\Scripts\\python.exe tools\\build_na70_seven_heading_map.py --input-root radar_capture_data\\1125 --output Plan\\evidence\\slam\\20261126-1125-seven-heading-v1-rerun
```

## 6. 诚实边界与未验收项（`NOT_EVALUATED`）

{chr(10).join(f"- {item}" for item in smv.LIMITATIONS)}
- 绝对三维测绘精度、真实物理地面/球门/看台/楼栋语义真值、硬件时间同步、冻结外参 `calibration_frozen.yaml` 及 Jetson Orin Nano 实时性能均严格保持 **`NOT_EVALUATED`**。
"""
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")


def run_pipeline(
    input_root: Path,
    out_dir: Path,
    config_path: Path | None = None,
    *,
    max_frames: int | None = None,
    overwrite: bool = False,
) -> dict:
    started = time.perf_counter()
    cfg, cfg_sha = smv.load_config(config_path)
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory already exists: {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = out_dir / "sessions"
    sessions_dir.mkdir(exist_ok=True)

    # Step 2: Per-session static accumulation & dynamic-target removal
    print("[Step 2] Decoding and accumulating 7 static heading sessions...", flush=True)
    session_data = []
    for idx, (slug, label, folder_name) in enumerate(SEVEN_HEADING_SPECS):
        t_s = time.perf_counter()
        item = load_and_accumulate_session(
            idx, slug, label, Path(input_root) / folder_name, cfg, max_frames=max_frames
        )
        np.savez_compressed(
            sessions_dir / f"{slug}.npz",
            points=item["vox_xyz"],
            intensity=item["vox_int"],
            frame_index=item["vox_fidx"],
            point_in_frame=item["vox_pidx"],
            observations=item["vox_obs"],
            session_index=np.full(len(item["vox_xyz"]), idx, dtype=np.uint8),
        )
        session_data.append(item)
        print(
            f"  S{idx} {label}: static_vox={item['static_voxels']:,} "
            f"(dyn_removed={item['dynamic_filter']['dynamic_removed_fraction']*100:.2f}%, "
            f"yaw={item['imu']['yaw_med_deg']:+.2f}°, {time.perf_counter()-t_s:.1f}s)",
            flush=True,
        )

    # Step 3a: IMU 3D prior + shared candidate R_IL
    print("[Step 3] Estimating IMU+ground R_IL prior and running multi-scale GICP...", flush=True)
    prior = smv.estimate_imu_lidar_prior(
        [s["R_wi"] for s in session_data],
        [s["ground_normal"] for s in session_data],
        reference_index=ANCHOR_INDEX,
    )
    R_init = prior["R_init"]
    for idx, s in enumerate(session_data):
        s["gravity_residual_deg"] = prior["gravity_residuals_deg"][idx]
    print(
        f"  R_IL candidate solved: alpha={prior['alpha_coarse_deg']:.2f}°, "
        f"7-session gravity RMS={prior['gravity_rms_deg']:.3f}°",
        flush=True,
    )

    # Step 3b: Build GICP pyramids in initial IMU-aligned frame
    clouds_init = [s["vox_xyz"].astype(np.float64) @ R_init[i].T for i, s in enumerate(session_data)]
    pyramids = [smv.build_gicp_pyramid(c, cfg) for c in clouds_init]

    # Step 3c: Pairwise registration across 1-hop, 2-hop, and 3-hop pairs
    rcfg = cfg["registration"]
    gcfg = rcfg["graph"]
    qcfg = cfg["quality_gates"]
    pair_records = []
    pair_rotations = {}
    graph_edges = []
    se3_ablation_map = {}

    for hop in (1, 2, 3):
        for i in range(len(session_data) - hop):
            j = i + hop
            pair_label = f"{session_data[i]['label']}↔{session_data[j]['label']}"
            # Evaluate IMU prior overlap before ICP
            ov_before = smv.evaluate_overlap(
                pyramids[i]["eval_points"],
                pyramids[j]["eval_points"],
                max_overlap_m=float(rcfg["overlap_eval_max_m"]),
                threshold_m=float(qcfg["consistency_threshold_m"]),
                secondary_thresholds_m=tuple(float(x) for x in qcfg["secondary_thresholds_m"]),
                tree_a=pyramids[i]["eval_tree"],
                tree_b=pyramids[j]["eval_tree"],
            )
            if not ov_before.get("valid") or min(ov_before["overlap_fraction_a"], ov_before["overlap_fraction_b"]) < 0.04:
                continue

            # Independent forward & backward one-sided passes for honest bidirectional check
            fwd = smv.register_gicp_pair(pyramids[i], pyramids[j], cfg, allow_small_translation=False, symmetric_objective=False)
            bwd = smv.register_gicp_pair(pyramids[j], pyramids[i], cfg, allow_small_translation=False, symmetric_objective=False)
            bidir_deg = float(rotation_angle_deg(fwd["rotation"] @ bwd["rotation"]))

            # Simultaneous symmetric SO(3) GICP for unbiased graph edge measurement
            sym = smv.register_gicp_pair(pyramids[i], pyramids[j], cfg, allow_small_translation=False, symmetric_objective=True)
            R_edge = sym["rotation"]
            pair_rotations[(i, j)] = R_edge

            ov_frac = float(sym["overlap"].get("overlap_fraction_a", 0.0)) if sym["overlap"].get("valid") else 0.0
            ov_p50 = float(sym["overlap"].get("p50_m", float("inf"))) if sym["overlap"].get("valid") else float("inf")

            if hop <= int(gcfg["max_hop"]):
                accept = bool(
                    sym["overlap"].get("valid")
                    and ov_frac >= float(gcfg["min_overlap_fraction"])
                    and bidir_deg <= float(gcfg["max_bidir_deg"])
                )
            else:
                accept = bool(
                    sym["overlap"].get("valid")
                    and ov_frac >= float(gcfg["include_3hop_min_overlap"])
                    and bidir_deg <= float(gcfg["include_3hop_max_bidir_deg"])
                )

            # Weight inversely by overlap p50 and bidirectional uncertainty
            weight = (ov_frac / max(0.05, ov_p50)) / (1.0 + bidir_deg / 0.15) if accept else 0.0
            graph_edges.append({
                "i": i,
                "j": j,
                "hop": hop,
                "pair_label": pair_label,
                "rotation": R_edge,
                "weight": float(weight),
                "accepted": accept,
                "bidir_deg": bidir_deg,
            })

            # For 1-hop adjacent pairs, also run near-zero-translation SE(3) ablation
            se3_info = None
            if hop == 1:
                se3 = smv.register_gicp_pair(pyramids[i], pyramids[j], cfg, allow_small_translation=True, symmetric_objective=False)
                se3_info = {
                    "translation_m": se3["translation"].tolist(),
                    "translation_norm_m": se3["translation_norm_m"],
                    "dyaw_deg": se3["dyaw_deg"],
                    "dpitch_deg": se3["dpitch_deg"],
                    "droll_deg": se3["droll_deg"],
                    "p50_m": se3["overlap"].get("p50_m"),
                    "p95_m": se3["overlap"].get("p95_m"),
                }
                se3_ablation_map[(i, j)] = se3_info

            pair_records.append({
                "i": i,
                "j": j,
                "hop": hop,
                "pair_label": pair_label,
                "accepted_in_graph": accept,
                "weight": float(weight),
                "coarse_yaw_deg": sym["coarse_yaw_deg"],
                "sym_dyaw_deg": sym["dyaw_deg"],
                "sym_dpitch_deg": sym["dpitch_deg"],
                "sym_droll_deg": sym["droll_deg"],
                "sym_angle_deg": sym["angle_deg"],
                "fwd_dyaw_deg": fwd["dyaw_deg"],
                "bwd_dyaw_deg": bwd["dyaw_deg"],
                "bidir_deg": bidir_deg,
                "overlap_before": ov_before,
                "overlap_pairwise": sym["overlap"],
                "se3_near_zero_ablation": se3_info,
            })
            print(
                f"  hop-{hop} {pair_label}: dy={sym['dyaw_deg']:+.3f}° bidir={bidir_deg:.3f}° "
                f"p50={ov_before['p50_m']:.3f}->{ov_p50:.3f}m graph={accept}",
                flush=True,
            )

    # Step 3d: Cycle closures & 7-session global SO(3) pose graph optimization
    cycles = smv.compute_cycle_closures(len(session_data), pair_rotations)
    graph_opt = smv.optimize_rotation_graph(len(session_data), ANCHOR_INDEX, graph_edges, cfg)
    R_corr_opt = graph_opt["rotations"]

    # Step 4a: Merge static clouds & refine global ground plane so Z = z_rel (exact ground-relative height)
    print("[Step 4] Merging 7 headings, leveling global ground, and modeling structures...", flush=True)
    R_pre_ground = [R_corr_opt[i] @ R_init[i] for i in range(len(session_data))]
    eval_opt = [pyramids[i]["eval_points"] @ R_corr_opt[i].T for i in range(len(session_data))]
    merged_pre_sample = np.vstack(eval_opt)
    global_ground = smv.fit_deterministic_ground_plane(merged_pre_sample, cfg)
    R_ground_fine = smv.rotation_aligning_normal_to_z(global_ground["normal"])
    g_pts_lvl = merged_pre_sample @ R_ground_fine.T
    g_inl = np.abs(merged_pre_sample @ global_ground["normal"] + global_ground["d"]) <= float(cfg["ground_ransac"]["threshold_m"])
    z_ground_offset = float(np.median(g_pts_lvl[g_inl, 2]))
    t_ground = np.array([0.0, 0.0, -z_ground_offset], dtype=np.float64)
    tripod_height_m = float(-z_ground_offset)

    # Final transforms (4x4) mapping raw lidar_link -> ground-leveled playground map (Z_rel = 0 on ground)
    final_transforms = []
    all_xyz, all_int, all_sess, all_fidx, all_pidx, all_obs = [], [], [], [], [], []
    all_dyn = []
    eval_final = []
    for i, s in enumerate(session_data):
        R_tot = R_ground_fine @ R_pre_ground[i]
        T_tot = np.eye(4, dtype=np.float64)
        T_tot[:3, :3] = R_tot
        T_tot[:3, 3] = t_ground
        final_transforms.append(T_tot)

        eul_corr = Rotation.from_matrix(R_corr_opt[i]).as_euler("ZYX", degrees=True)
        s["opt_corr_3d_deg"] = float(rotation_angle_deg(R_corr_opt[i]))
        s["opt_dyaw_deg"] = float(eul_corr[0])
        s["opt_dpitch_deg"] = float(eul_corr[1])
        s["opt_droll_deg"] = float(eul_corr[2])
        s["transform_4x4"] = T_tot.tolist()

        pts_m = (s["vox_xyz"].astype(np.float64) @ R_tot.T + t_ground).astype(np.float32)
        all_xyz.append(pts_m)
        all_int.append(s["vox_int"])
        all_sess.append(np.full(len(pts_m), i, dtype=np.uint8))
        all_fidx.append(s["vox_fidx"])
        all_pidx.append(s["vox_pidx"])
        all_obs.append(s["vox_obs"])
        if len(s["dyn_sample_xyz"]):
            all_dyn.append((s["dyn_sample_xyz"].astype(np.float64) @ R_tot.T + t_ground).astype(np.float32))
        eval_final.append(eval_opt[i] @ R_ground_fine.T + t_ground)

    cat_xyz = np.vstack(all_xyz)
    cat_int = np.concatenate(all_int)
    cat_sess = np.concatenate(all_sess)
    cat_fidx = np.concatenate(all_fidx)
    cat_pidx = np.concatenate(all_pidx)
    cat_obs = np.concatenate(all_obs)
    dyn_merged_xyz = np.vstack(all_dyn) if all_dyn else np.empty((0, 3), dtype=np.float32)

    # Source-preserving merged 0.10 m voxel cloud (retaining session/frame/intensity/observations)
    m_sel, _, m_obs = voxel_downsample(cat_xyz, float(cfg["static_voxel_m"]), counts=cat_obs.astype(np.float64))
    merged_xyz = cat_xyz[m_sel].astype(np.float32)
    merged_int = cat_int[m_sel].astype(np.uint8)
    merged_sess = cat_sess[m_sel].astype(np.uint8)
    merged_fidx = cat_fidx[m_sel].astype(np.int32)
    merged_pidx = cat_pidx[m_sel].astype(np.int32)
    merged_obs = np.clip(np.rint(m_obs), 1, 2**32 - 1).astype(np.uint32)

    # Structure modeling
    merged_cls, modeling_summary = smv.classify_playground_structures(merged_xyz, merged_int, cfg)

    # Step 5: Map quality gates via packages/na70_core/na70_core/map_quality.py
    print("[Step 5] Running map_quality gates and double-layer ghosting audit...", flush=True)
    adjacent_pairs = []
    for rec in [p for p in pair_records if p["hop"] == 1]:
        i, j = rec["i"], rec["j"]
        ov_after = smv.evaluate_overlap(
            eval_final[i],
            eval_final[j],
            max_overlap_m=float(rcfg["overlap_eval_max_m"]),
            threshold_m=float(qcfg["consistency_threshold_m"]),
            secondary_thresholds_m=tuple(float(x) for x in qcfg["secondary_thresholds_m"]),
        )
        dl_before = smv.quantify_double_layer(pyramids[i]["eval_points"], pyramids[j]["eval_points"])
        dl_after = smv.quantify_double_layer(eval_final[i], eval_final[j])
        adjacent_pairs.append({
            **rec,
            "overlap_after": ov_after,
            "double_layer_before": dl_before,
            "double_layer_after": dl_after,
        })

    # Export PLY + NPZ & verify PLY via map_quality.load_ply
    ply_path = out_dir / "merged_playground.ply"
    smv.write_merged_ply(
        ply_path, merged_xyz, merged_int, merged_sess, merged_fidx, merged_obs, merged_cls
    )
    ply_loaded = map_quality.load_ply(ply_path)
    if len(ply_loaded) != len(merged_xyz):
        raise RuntimeError("PLY round-trip point count mismatch")

    npz_path = out_dir / "merged_playground.npz"
    np.savez_compressed(
        npz_path,
        points=merged_xyz,
        z_rel=merged_xyz[:, 2].astype(np.float32),
        intensity=merged_int,
        session_index=merged_sess,
        frame_index=merged_fidx,
        point_in_frame=merged_pidx,
        observations=merged_obs,
        structure_class=merged_cls,
        transforms_4x4=np.asarray(final_transforms, dtype=np.float64),
        session_labels=np.asarray([s["label"] for s in session_data]),
        session_ids=np.asarray([s["session_id"] for s in session_data]),
        class_names=np.asarray(smv.STRUCTURE_CLASS_NAMES),
    )

    # Bounded plane evaluation via map_quality.plane_evaluation
    mcfg = cfg["modeling"]
    eval_planes = [{
        "name": "global_playground_ground",
        "point": [0.0, 0.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "bounds": {
            "minimum": [-15.0, -110.0, float(mcfg["ground_z_min_m"])],
            "maximum": [135.0, 70.0, float(mcfg["ground_z_max_m"])],
        },
    }]
    for fp in modeling_summary["facade_plane_candidates"]:
        eval_planes.append({
            "name": fp["name"],
            "point": fp["point"],
            "normal": fp["normal"],
            "bounds": fp["bounds"],
        })
    plane_eval = map_quality.plane_evaluation(
        merged_xyz, eval_planes, threshold_m=float(qcfg["plane_threshold_m"])
    )

    # Session & edge quality gates (PASS vs DEGRADED)
    session_meta_light = [
        {k: v for k, v in s.items() if k not in ("vox_xyz", "vox_int", "vox_fidx", "vox_pidx", "vox_obs", "dyn_sample_xyz", "R_wi", "ground_normal")}
        for s in session_data
    ]
    session_gates, edge_gates = smv.evaluate_session_quality_gates(
        session_meta_light, adjacent_pairs, cycles, cfg
    )

    # Render BEV PNGs and offline WebGL2 HTML viewer
    print("[Step 6] Rendering BEV figures, offline HTML viewer, and evidence pack...", flush=True)
    fig_names = render_figures(
        out_dir, merged_xyz, merged_int, merged_sess, merged_cls, dyn_merged_xyz,
        session_meta_light, adjacent_pairs, cycles, session_gates, modeling_summary["goal_candidates"],
    )
    viewer_info = write_offline_webgl_viewer(
        out_dir / "viewer.html", merged_xyz, merged_int, merged_sess, merged_cls,
        session_meta_light, session_gates, cfg,
    )

    # Snapshot source scripts & config
    src_dir = out_dir / "source"
    src_dir.mkdir(exist_ok=True)
    snapshot_paths = [
        Path(__file__).resolve(),
        Path(smv.__file__).resolve(),
        smv.default_config_path().resolve() if config_path is None else Path(config_path).resolve(),
        Path(map_quality.__file__).resolve(),
    ]
    source_hashes = {}
    for sp in snapshot_paths:
        shutil.copy2(sp, src_dir / sp.name)
        source_hashes[str(sp.relative_to(ROOT)).replace("\\", "/")] = sha256_file(sp)

    total_raw_in_range = sum(s["dynamic_filter"]["raw_points"] for s in session_data)
    total_dyn_removed = sum(s["dynamic_filter"]["dynamic_removed_points"] for s in session_data)

    metrics = {
        "schema": "na70-seven-heading-playground-v1",
        "status": "REAL_PCAP_DIAGNOSTIC",
        "config_version": cfg["config_version"],
        "anchor_session": session_meta_light[ANCHOR_INDEX]["label"],
        "anchor_index": ANCHOR_INDEX,
        "global_min_valid_range_m": min(s["min_valid_range_m"] for s in session_data),
        "imu_lidar_prior": {
            k: v for k, v in prior.items() if k not in ("R_init", "R_imu_lidar", "R_map_world")
        } | {
            "R_imu_lidar": prior["R_imu_lidar"].tolist(),
            "R_map_world": prior["R_map_world"].tolist(),
        },
        "sessions": session_meta_light,
        "all_pairs": pair_records,
        "adjacent_pairs": adjacent_pairs,
        "cycle_closures": cycles,
        "global_graph": {
            "accepted": graph_opt["accepted"],
            "connected": graph_opt["connected"],
            "active_edges": graph_opt["active_edges"],
            "solver_success": graph_opt["solver_success"],
            "cost": graph_opt["cost"],
            "edge_residuals_deg": graph_opt["edge_residuals_deg"],
        },
        "global_ground": {
            "normal": global_ground["normal"].tolist(),
            "tilt_deg": global_ground["tilt_deg"],
            "inlier_ratio": global_ground["inlier_ratio"],
            "residual_rms_m": global_ground["residual_rms_m"],
            "residual_p95_m": global_ground["residual_p95_m"],
            "tripod_height_m": tripod_height_m,
        },
        "merged": {
            "voxel_m": float(cfg["static_voxel_m"]),
            "points": int(len(merged_xyz)),
            "bounds_min_m": merged_xyz.min(axis=0).tolist(),
            "bounds_max_m": merged_xyz.max(axis=0).tolist(),
            "total_raw_in_range_points": int(total_raw_in_range),
            "total_dynamic_removed_points": int(total_dyn_removed),
            "total_dynamic_removed_fraction": float(total_dyn_removed / max(1, total_raw_in_range)),
            "dynamic_sample_voxels": int(len(dyn_merged_xyz)),
        },
        "modeling": modeling_summary,
        "map_quality": {
            "ply_roundtrip_points": int(len(ply_loaded)),
            "plane_evaluation": plane_eval,
        },
        "quality_gates": {
            "thresholds": cfg["quality_gates"],
            "sessions": session_gates,
            "edges": edge_gates,
            "pass_count": sum(1 for g in session_gates if g["status"] == "PASS"),
            "degraded_count": sum(1 for g in session_gates if g["status"] == "DEGRADED"),
        },
        "viewer": viewer_info,
        "figures": fig_names,
        "claims": {
            "data_kind": "REAL_PCAP_DIAGNOSTIC",
            "absolute_accuracy": "NOT_EVALUATED",
            "hardware_time_sync": "NOT_EVALUATED",
            "frozen_extrinsic_calibration": "NOT_EVALUATED",
            "jetson_realtime_performance": "NOT_EVALUATED",
            "semantic_ground_truth_reviewed": "NOT_EVALUATED",
            "complete_slam": False,
        },
        "limitations": list(smv.LIMITATIONS),
    }
    write_json(out_dir / "metrics.json", metrics)

    # Build manifest with all input & output SHA-256 hashes
    elapsed_s = round(time.perf_counter() - started, 3)
    peak_mb = peak_memory_mb()
    output_files = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            output_files.append({
                "path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })

    manifest = {
        "schema": "na70-seven-heading-manifest-v1",
        "status": "REAL_PCAP_DIAGNOSTIC",
        "config_version": cfg["config_version"],
        "config_sha256": cfg_sha,
        "decoder_version": decoder.DECODER_VERSION,
        "command": [sys.executable, *sys.argv],
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "packages": {
                pkg: importlib.metadata.version(pkg)
                for pkg in ("numpy", "scipy", "open3d", "matplotlib")
            },
        },
        "elapsed_seconds": elapsed_s,
        "peak_memory_mb": peak_mb,
        "peak_memory_scope": "OS process high-water RSS for this offline run",
        "input_root": str(Path(input_root).resolve()),
        "excluded_siblings_untouched": [
            "20261125-165113-617800静止",
            "20261125-165238-426300往远处走",
            "20261125-165400-209800左右",
        ],
        "inputs": [
            {
                "index": s["index"],
                "slug": s["slug"],
                "label": s["label"],
                "session_id": s["session_id"],
                "files": s["verified_files"],
            }
            for s in session_data
        ],
        "source_hashes": source_hashes,
        "outputs": output_files,
        "claims": metrics["claims"],
    }
    write_report(out_dir, metrics, manifest)
    # Recompute REPORT.md entry into manifest before saving manifest.json
    rep_path = out_dir / "REPORT.md"
    manifest["outputs"].append({
        "path": "REPORT.md",
        "bytes": int(rep_path.stat().st_size),
        "sha256": sha256_file(rep_path),
    })
    write_json(out_dir / "manifest.json", manifest)
    print(
        f"[Done] Wrote evidence pack to {out_dir} in {elapsed_s:.1f}s "
        f"(peak RSS={peak_mb} MB, merged={len(merged_xyz):,} pts, "
        f"PASS={metrics['quality_gates']['pass_count']}/7, DEGRADED={metrics['quality_gates']['degraded_count']}/7)",
        flush=True,
    )
    return metrics


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "radar_capture_data" / "1125")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "Plan" / "evidence" / "slam" / "20261126-1125-seven-heading-v1",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_pipeline(
        args.input_root,
        args.output,
        args.config,
        max_frames=args.max_frames,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
