"""Build strictly session-tagged PSEUDO_LABELED weak-supervision datasets for M2 GBDT.

Generates two datasets (pure NumPy `.npz` + JSON metadata):
  1. Foreground 7-class cluster dataset (`fg_weak_dataset.npz`) across all 12 real
     NA70 PCAP sessions (9 x 20261116 + 3 x 1125) for 12-fold Leave-One-Session-Out
     (LOSO) cross-validation.
  2. Static 7-class supervoxel-patch dataset (`static_weak_dataset.npz`) from the
     1125 7-heading merged static playground cloud, tagged by heading `0..6` for
     7-fold Leave-One-Heading-Out cross-validation.

HONEST EVIDENCE LABEL:
  * All labels produced by this script are explicitly marked ``PSEUDO_LABELED``
    (generated via multi-source geometric/temporal/static-map cross-verification
    WITHOUT independent human point-by-point review or surveyed ground truth).
  * No XY/yaw site coordinates are ever included in the 30-D feature vectors.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core"), str(ROOT / "tools")]

from backend import decoder
from na70_core.radiometry import RadiometryConfig, fit_radiometric_model, normalize_intensity
from na70_core.semantics import (
    FEATURE_NAMES_30D,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    STATIC_CLASS_NAMES,
    STATIC_CLASS_TO_ID,
    extract_cluster_features_30d,
    extract_static_patch_features_30d,
)
from na70_core.wire import (
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    load_playground_wire_config,
)


def _decode_pcap_4d(pcap: Path) -> list[tuple[int, float, np.ndarray, np.ndarray]]:
    scan = decoder.scan_pcap(pcap)
    out: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    with pcap.open("rb") as fh:
        for idx, m in enumerate(scan.frames):
            if not m["complete"]:
                continue
            pts = decoder.decode_frame(pcap, m, install_direction=1, source=fh)
            off = compute_packet_time_offsets(
                len(pts),
                packet_capture_times=m.get("packet_capture_times"),
                nominal_frame_dt_s=0.1,
            )
            t0 = float(m["time"])
            sp = (
                max(0.0, min(0.20, float(m["end_time"] - m["capture_time"])))
                if ("end_time" in m and "capture_time" in m)
                else 0.0
            )
            out.append((idx, t0 + sp, pts, off))
    return out


def _cluster_points_3d(xyz: np.ndarray, radius_m: float = 1.25, min_pts: int = 8) -> list[np.ndarray]:
    """Fast deterministic spatial clustering via voxel pre-grouping + csgraph."""
    n = len(xyz)
    if n < min_pts:
        return []
    cell = max(0.25, radius_m * 0.45)
    ijk = np.floor(xyz / cell).astype(np.int64)
    sh = np.clip(ijk + (1 << 18), 0, (1 << 19) - 1)
    keys = (sh[:, 0] << 38) | (sh[:, 1] << 19) | sh[:, 2]
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    cuts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1], [True])))
    m = len(cuts) - 1
    if m == 0:
        return []
    rep_pts = np.empty((m, 3), dtype=np.float64)
    groups: list[np.ndarray] = []
    for i in range(m):
        idx = order[cuts[i]:cuts[i + 1]]
        groups.append(idx)
        rep_pts[i] = xyz[idx].mean(axis=0)
    pairs = cKDTree(rep_pts).query_pairs(r=radius_m, output_type="ndarray")
    if len(pairs) > 0:
        adj = csr_matrix(
            (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
            shape=(m, m),
        )
        n_comp, labels = connected_components(adj, directed=False)
    else:
        n_comp = m
        labels = np.arange(m, dtype=np.int64)

    out: list[np.ndarray] = []
    for cid in range(n_comp):
        members = [groups[g] for g in np.flatnonzero(labels == cid).tolist()]
        if not members:
            continue
        cat = np.concatenate(members)
        if len(cat) >= min_pts:
            out.append(cat)
    return out


def _pseudo_label_non_wire_cluster(
    feat: np.ndarray,
    centroid_map: np.ndarray | None = None,
    map_tree: cKDTree | None = None,
    map_classes: np.ndarray | None = None,
) -> int:
    """Assign 7-class PSEUDO_LABELED foreground weak label for a non-wire cluster."""
    lin15 = float(feat[4])
    pla15 = float(feat[5])
    sph15 = float(feat[6])
    e1v05 = float(feat[3])
    e3v15 = float(feat[7])
    z_mean = float(feat[18])
    z_max = float(feat[20])
    v_thick = float(feat[21])
    bg_adj = float(feat[24])
    corr_st = float(feat[25])
    det_r = float(feat[26])
    est_spd = float(feat[28])

    # Open-air dynamic vertical/moving pedestrian or jogger on track/infield
    if bg_adj < 0.30 and (
        (v_thick >= 0.72 and z_mean <= 2.3 and z_max <= 2.6)
        or (corr_st >= 0.68 and det_r <= 0.62 and est_spd >= 0.9)
    ):
        return FG_CLASS_TO_ID["pedestrian_runner"]

    # Cross-check against 1125 static playground map when aligned coordinates are available
    if centroid_map is not None and map_tree is not None and map_classes is not None:
        dist, nn = map_tree.query(centroid_map, k=1)
        if np.isfinite(dist) and float(dist) <= 2.5:
            mc = int(map_classes[int(nn)])
            if mc == 2:  # low_field_goal_candidate
                return FG_CLASS_TO_ID["goal_pole_frame"]
            if mc == 3:  # perimeter_fence_candidate
                return FG_CLASS_TO_ID["fence_wall_edge"]
            if mc == 4:  # stand_canopy_candidate
                return FG_CLASS_TO_ID["foliage_branch"] if (sph15 >= 0.04 or z_mean >= 2.2) else FG_CLASS_TO_ID["fence_wall_edge"]
            if mc == 5:  # far_facade_tall_candidate
                return FG_CLASS_TO_ID["foliage_branch"] if (sph15 >= 0.05 or pla15 < 0.38) else FG_CLASS_TO_ID["fence_wall_edge"]

    # Site-independent geometric & static-adjacency weak labeling
    if (z_mean >= 1.85 and (sph15 >= 0.06 or (pla15 < 0.35 and lin15 < 0.72))) or (z_max >= 3.2 and sph15 >= 0.05):
        return FG_CLASS_TO_ID["foliage_branch"]
    if bg_adj >= 0.32 and (e1v05 >= 0.55 or (1.3 <= z_mean <= 3.2 and lin15 >= 0.58 and v_thick >= 0.45)):
        return FG_CLASS_TO_ID["goal_pole_frame"]
    if bg_adj >= 0.28 and (pla15 >= 0.25 or (z_mean >= 0.5 and e3v15 <= 0.48)):
        return FG_CLASS_TO_ID["fence_wall_edge"]
    if bg_adj >= 0.40 and z_mean >= 1.65:
        return FG_CLASS_TO_ID["foliage_branch"]
    return FG_CLASS_TO_ID["clutter_noise"]


def _harvest_session_fg(
    session_id: str,
    frames: list[tuple[int, float, np.ndarray, np.ndarray]],
    eng: PlaygroundWireEngine,
    *,
    start_frame: int = 0,
    allow_wire_positives: bool = True,
    wire_min_range_m: float = 15.0,
    wire_max_range_m: float = 95.0,
    R_map_from_sensor: np.ndarray | None = None,
    tripod_height_m: float = 0.0,
    map_tree: cKDTree | None = None,
    map_classes: np.ndarray | None = None,
    sample_stride_updates: int = 1,
    max_neg_per_update: int = 6,
) -> list[dict]:
    """Run causal engine on one session and harvest 30-D PSEUDO_LABELED cluster samples."""
    samples: list[dict] = []
    upd_counter = 0
    for fidx, ts, pts, off in frames:
        if fidx < start_frame:
            continue
        row = eng.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if row is None:
            continue
        upd_counter += 1
        if upd_counter % max(1, sample_stride_updates) != 0:
            continue

        # Assemble current trailing foreground window directly from engine buffer
        w_req = int(row.get("window_frames_actual") or 10)
        win_slices = [s for s in eng._buffer if (fidx - w_req + 1) <= s.frame_index <= fidx]
        if not win_slices:
            continue
        win_xyz = np.vstack([s.xyz for s in win_slices if len(s.xyz) > 0]) if any(len(s.xyz) > 0 for s in win_slices) else np.empty((0, 3))
        if len(win_xyz) < 8:
            continue
        win_fids = np.concatenate([np.full(len(s.xyz), s.frame_index, dtype=np.int64) for s in win_slices if len(s.xyz) > 0])
        win_times = np.concatenate([
            np.full(len(s.xyz), float(s.time_s), dtype=np.float64) - (
                0.0 if s.point_time_offsets_s is None else np.maximum(0.0, float(s.point_time_offsets_s.max()) - s.point_time_offsets_s)
            )
            for s in win_slices if len(s.xyz) > 0
        ])
        has_inorm = all(s.intensity_norm is not None for s in win_slices if len(s.xyz) > 0)
        win_inorm = (
            np.concatenate([s.intensity_norm for s in win_slices if len(s.xyz) > 0])
            if has_inorm
            else np.ones(len(win_xyz), dtype=np.float32)
        )
        up = eng.ground_model.up_vector
        bg_mask = eng.background.background_adjacent_mask(win_xyz) if eng.background.ready else np.zeros(len(win_xyz), dtype=bool)
        ctx_tree = cKDTree(win_xyz[::max(1, len(win_xyz) // 4000)])
        ctx_sub = win_xyz[::max(1, len(win_xyz) // 4000)]

        used_mask = np.zeros(len(win_xyz), dtype=bool)

        # 1. Harvest high-confidence thin_wire & wire_holder positives
        if (
            allow_wire_positives
            and row["status"] == PLAYGROUND_STATUS_MEASURED
            and row.get("measured_segment_m") is not None
            and wire_min_range_m <= float(row.get("center_range_m", 0.0)) <= wire_max_range_m
        ):
            p0 = np.asarray(row["measured_segment_m"][0], dtype=np.float64)
            p1 = np.asarray(row["measured_segment_m"][1], dtype=np.float64)
            seg_vec = p1 - p0
            seg_len = max(float(np.linalg.norm(seg_vec)), 1e-6)
            d_u = seg_vec / seg_len
            rel = win_xyz - p0[None, :]
            al = rel @ d_u
            perp = np.linalg.norm(rel - np.outer(al, d_u), axis=1)
            body_m = (al >= -0.25) & (al <= seg_len + 0.25) & (perp <= 0.42)
            # Exclude holder spheres from body
            holders = row.get("holder_candidates") or []
            for h in holders:
                hc = np.asarray(h["centroid_m"], dtype=np.float64)
                hm = np.linalg.norm(win_xyz - hc[None, :], axis=1) <= 0.72
                h_idx = np.flatnonzero(hm)
                if h_idx.size >= 6:
                    used_mask[h_idx] = True
                    body_m[h_idx] = False
                    hf = extract_cluster_features_30d(
                        win_xyz[h_idx],
                        cluster_intensity_norm=win_inorm[h_idx],
                        context_xyz=ctx_sub,
                        context_tree=ctx_tree,
                        point_times_s=win_times[h_idx],
                        frame_ids=win_fids[h_idx],
                        window_frames=w_req,
                        ground_model=eng.ground_model,
                        up_vector=up,
                        bg_adjacent_ratio=float(bg_mask[h_idx].mean()),
                        nearby_upright_count=1,
                        est_speed_override=float(row.get("speed_mps", 0.0)),
                    )
                    samples.append({
                        "x": hf,
                        "y": FG_CLASS_TO_ID["wire_holder"],
                        "session_id": session_id,
                        "frame": int(fidx),
                        "centroid": hc.tolist(),
                        "range_m": float(np.linalg.norm(hc)),
                        "source": "tracked_holder",
                    })
            b_idx = np.flatnonzero(body_m)
            if b_idx.size >= 6:
                used_mask[b_idx] = True
                # Mark extended wire+holder zone as used so fragments aren't mislabeled as clutter
                ext_m = (al >= -2.2) & (al <= seg_len + 2.2) & (perp <= 1.2)
                used_mask[ext_m] = True
                wf = extract_cluster_features_30d(
                    win_xyz[b_idx],
                    cluster_intensity_norm=win_inorm[b_idx],
                    context_xyz=ctx_sub,
                    context_tree=ctx_tree,
                    point_times_s=win_times[b_idx],
                    frame_ids=win_fids[b_idx],
                    window_frames=w_req,
                    ground_model=eng.ground_model,
                    up_vector=up,
                    bg_adjacent_ratio=float(bg_mask[b_idx].mean()),
                    vertical_shell_ratio_override=float(row.get("vertical_shell_ratio", 0.0)),
                    nearby_upright_count=len(holders),
                    est_speed_override=float(row.get("speed_mps", 0.0)),
                )
                c_w = win_xyz[b_idx].mean(axis=0)
                samples.append({
                    "x": wf,
                    "y": FG_CLASS_TO_ID["thin_wire"],
                    "session_id": session_id,
                    "frame": int(fidx),
                    "centroid": c_w.tolist(),
                    "range_m": float(np.linalg.norm(c_w)),
                    "source": "tracked_wire",
                })

        # 2. Harvest non-wire foreground clusters (runners, goal poles, fences, foliage, clutter)
        rem_idx = np.flatnonzero(~used_mask)
        if rem_idx.size >= 8:
            # Cap remaining points for fast deterministic clustering
            if rem_idx.size > 3000:
                rem_idx = rem_idx[::max(1, rem_idx.size // 3000)]
            clusters = _cluster_points_3d(win_xyz[rem_idx], radius_m=1.15, min_pts=8)
            # Prioritize larger / diverse clusters up to max_neg_per_update
            clusters.sort(key=len, reverse=True)
            taken = 0
            for cl in clusters:
                if taken >= max_neg_per_update:
                    break
                g_idx = rem_idx[cl]
                c_pts = win_xyz[g_idx]
                c_cen = c_pts.mean(axis=0)
                cf = extract_cluster_features_30d(
                    c_pts,
                    cluster_intensity_norm=win_inorm[g_idx],
                    context_xyz=ctx_sub,
                    context_tree=ctx_tree,
                    point_times_s=win_times[g_idx],
                    frame_ids=win_fids[g_idx],
                    window_frames=w_req,
                    ground_model=eng.ground_model,
                    up_vector=up,
                    bg_adjacent_ratio=float(bg_mask[g_idx].mean()),
                    nearby_upright_count=0,
                )
                c_map = None
                if R_map_from_sensor is not None:
                    c_map = (R_map_from_sensor @ c_cen) + np.array([0.0, 0.0, tripod_height_m], dtype=np.float64)
                y_neg = _pseudo_label_non_wire_cluster(
                    cf, centroid_map=c_map, map_tree=map_tree, map_classes=map_classes,
                )
                samples.append({
                    "x": cf,
                    "y": int(y_neg),
                    "session_id": session_id,
                    "frame": int(fidx),
                    "centroid": c_cen.tolist(),
                    "range_m": float(np.linalg.norm(c_cen)),
                    "source": "non_wire_cluster",
                })
                taken += 1
    return samples


def build_fg_weak_dataset(out_npz: Path, cfg) -> dict:
    t0 = time.perf_counter()
    all_samples: list[dict] = []

    # --- Part A: 20261116 9 sessions ---
    s1116_dirs = sorted(
        p for p in (ROOT / "radar_capture_data" / "20261116").iterdir()
        if p.is_dir() and (p / "raw" / "lidar.pcap").is_file()
    )
    print(f"[FG] Decoding 20261116 ({len(s1116_dirs)} sessions)...", flush=True)
    f_s1 = _decode_pcap_4d(s1116_dirs[0] / "raw" / "lidar.pcap")
    bg_s1 = [pts for fidx, _, pts, _ in f_s1 if fidx < 300]

    # S1: Mode B 50f (harvests far-wall/fence/foliage/clutter negatives without wire positives)
    eng_s1_b = PlaygroundWireEngine(replace(cfg, background=replace(cfg.background, bootstrap_frames=50)))
    s1_neg = _harvest_session_fg(
        "1116_S1", f_s1, eng_s1_b, allow_wire_positives=False, sample_stride_updates=2, max_neg_per_update=8,
    )
    all_samples.extend(s1_neg)
    print(f"  1116_S1 (Mode B 50f negatives): {len(s1_neg)} samples", flush=True)

    # S2..S9: Mode A (wire + holder + non-wire clusters)
    for si, sd in enumerate(s1116_dirs[1:], 2):
        sid = f"1116_S{si}"
        frames = _decode_pcap_4d(sd / "raw" / "lidar.pcap")
        eng = PlaygroundWireEngine(cfg)
        eng.seed_external_background(bg_s1)
        ss = _harvest_session_fg(
            sid, frames, eng, allow_wire_positives=True, sample_stride_updates=1, max_neg_per_update=5,
        )
        all_samples.extend(ss)
        cnt_w = sum(1 for s in ss if s["y"] == FG_CLASS_TO_ID["thin_wire"])
        cnt_h = sum(1 for s in ss if s["y"] == FG_CLASS_TO_ID["wire_holder"])
        print(f"  {sid} (Mode A): total={len(ss)} wire={cnt_w} holder={cnt_h}", flush=True)

    # --- Part B: 1125 3 rope sessions (Mode M + Mode B 50f with static-map cross-check) ---
    map_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
    fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
    d_map = np.load(map_npz)
    map_pts = d_map["points"]
    map_int = d_map["intensity"] if "intensity" in d_map else None
    map_cls = d_map["structure_class"]
    # Subsample static map for fast O(log N) class lookup
    sub_step = max(1, len(map_pts) // 250_000)
    map_tree = cKDTree(map_pts[::sub_step])
    map_cls_sub = map_cls[::sub_step]

    s1125_dirs = sorted(
        p for p in (ROOT / "radar_capture_data" / "1125").iterdir()
        if p.is_dir() and (p / "raw" / "lidar.pcap").is_file()
    )[:3]
    print(f"[FG] Processing 1125 ({len(s1125_dirs)} rope sessions)...", flush=True)
    for idx_1125, sd in enumerate(s1125_dirs, 1):
        name = sd.name[22:]
        sid = f"1125_S{idx_1125}_{name}"
        frames = _decode_pcap_4d(sd / "raw" / "lidar.pcap")
        smeta = fus_meta["sessions"][name]
        R_ms = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
        h_tri = float(smeta["tripod_height_m"])

        # Mode M: clean infield wires (31-84 m) + holders + track runners
        eng_m = PlaygroundWireEngine(cfg)
        eng_m.seed_static_map_background(map_pts, R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_intensity=map_int)
        ss_m = _harvest_session_fg(
            sid, frames, eng_m,
            allow_wire_positives=True, wire_min_range_m=30.0, wire_max_range_m=86.0,
            R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_tree=map_tree, map_classes=map_cls_sub,
            sample_stride_updates=1, max_neg_per_update=5,
        )
        # Mode B 50f: additional structural leakage negatives (goal, fence, foliage, clutter, joggers)
        eng_b = PlaygroundWireEngine(replace(cfg, background=replace(cfg.background, bootstrap_frames=50)))
        ss_b = _harvest_session_fg(
            sid, frames, eng_b,
            allow_wire_positives=False,
            R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_tree=map_tree, map_classes=map_cls_sub,
            sample_stride_updates=2, max_neg_per_update=6,
        )
        all_samples.extend(ss_m)
        all_samples.extend(ss_b)
        cnt_w = sum(1 for s in ss_m if s["y"] == FG_CLASS_TO_ID["thin_wire"])
        cnt_r = sum(1 for s in (ss_m + ss_b) if s["y"] == FG_CLASS_TO_ID["pedestrian_runner"])
        print(f"  {sid}: ModeM={len(ss_m)} ModeB_neg={len(ss_b)} wire={cnt_w} runner={cnt_r}", flush=True)

    X = np.vstack([s["x"] for s in all_samples]).astype(np.float32)
    y = np.asarray([s["y"] for s in all_samples], dtype=np.int64)
    session_ids = np.asarray([s["session_id"] for s in all_samples], dtype=object)
    frames_arr = np.asarray([s["frame"] for s in all_samples], dtype=np.int64)
    centroids = np.asarray([s["centroid"] for s in all_samples], dtype=np.float32)
    ranges = np.asarray([s["range_m"] for s in all_samples], dtype=np.float32)
    sources = np.asarray([s["source"] for s in all_samples], dtype=object)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X=X,
        y=y,
        session_ids=session_ids.astype(str),
        frames=frames_arr,
        centroids=centroids,
        ranges_m=ranges,
        sources=sources.astype(str),
        feature_names=np.asarray(FEATURE_NAMES_30D, dtype=str),
        class_names=np.asarray(FG_CLASS_NAMES, dtype=str),
    )
    class_dist = {name: int(np.count_nonzero(y == i)) for i, name in enumerate(FG_CLASS_NAMES)}
    sess_dist = {str(s): int(np.count_nonzero(session_ids == s)) for s in sorted(set(session_ids.tolist()))}
    meta = {
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_sessions": len(sess_dist),
        "class_distribution": class_dist,
        "session_distribution": sess_dist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[FG] Saved {len(y)} samples to {out_npz} in {meta['elapsed_s']}s | classes={class_dist}", flush=True)
    return meta


def build_static_weak_dataset(out_npz: Path) -> dict:
    """Build 7-heading Leave-One-Heading-Out 7-class PSEUDO_LABELED static patch dataset."""
    t0 = time.perf_counter()
    map_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
    d = np.load(map_npz)
    pts_full = np.asarray(d["points"], dtype=np.float64)
    int_full = np.asarray(d["intensity"], dtype=np.float32)
    cls_full = np.asarray(d["structure_class"], dtype=np.uint8)
    sess_full = np.asarray(d["session_index"], dtype=np.uint8)

    # Deterministic stride subsample to ~360k points (preserves every structure & all 7 headings)
    stride = max(1, len(pts_full) // 360_000)
    pts = pts_full[::stride]
    inten = int_full[::stride]
    cls_leg = cls_full[::stride]
    sess = sess_full[::stride]

    # Fit range-normalized radiometry on mid/far ground surface (strictly site-independent!)
    rad_cfg = RadiometryConfig(fit_min_range_m=32.0)
    rad_model = fit_radiometric_model(
        pts, inten,
        ground_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        ground_offset_m=0.0,
        cfg=rad_cfg,
    )
    i_norm, _ = normalize_intensity(pts, inten, rad_model)

    # Load fitted physical stadium oval geometry (offline weak-label source ONLY;
    # inference uses strictly site-independent SE(2)-invariant 30D features with ZERO
    # stadium coordinates!). Replaces legacy rectangular `inten < 61` box which
    # mislabeled blotchy far grass (>=61) as track and dim far track (<61) as grass.
    mesh_meta_path = ROOT / "Plan/evidence/slam/20261127-1125-playground-mesh-v1/metrics.json"
    stadium_frame = None
    if mesh_meta_path.is_file():
        stadium_frame = json.loads(mesh_meta_path.read_text("utf-8")).get("stadium_frame")

    X, centroids, patch_indices = extract_static_patch_features_30d(
        pts, i_norm, patch_cell_m=1.6, min_patch_points=10, max_context_points=120_000,
    )
    y = np.zeros(len(patch_indices), dtype=np.int64)
    heading_ids = np.zeros(len(patch_indices), dtype=np.int64)

    for i, pidx in enumerate(patch_indices):
        # Majority legacy class & majority heading session_index
        c_votes = np.bincount(cls_leg[pidx], minlength=6)
        leg_c = int(np.argmax(c_votes))
        h_votes = np.bincount(sess[pidx], minlength=7)
        heading_ids[i] = int(np.argmax(h_votes))

        if leg_c in (0, 1) and stadium_frame is not None:
            # Accurate physical oval grass infield vs running track/apron weak label
            cx_s, cy_s = float(stadium_frame["center_xy_m"][0]), float(stadium_frame["center_xy_m"][1])
            yaw_s = math.radians(float(stadium_frame["yaw_deg"]))
            cs, ss = math.cos(yaw_s), math.sin(yaw_s)
            dx_s = float(centroids[i, 0]) - cx_s
            dy_s = float(centroids[i, 1]) - cy_s
            u_s = dx_s * cs + dy_s * ss
            v_s = -dx_s * ss + dy_s * cs
            dv_s = max(0.0, abs(v_s) - float(stadium_frame["half_straight_m"]))
            rad_oval = math.hypot(u_s, dv_s)
            inner_r = float(stadium_frame["track_inner_radius_m"])
            y[i] = STATIC_CLASS_TO_ID["grass_infield"] if rad_oval <= inner_r else STATIC_CLASS_TO_ID["track_apron"]
        elif leg_c <= 4:
            # 0: grass_infield, 1: track_apron, 2: goal_structure, 3: perimeter_fence, 4: stand_canopy
            y[i] = leg_c
        else:
            # Split legacy `far_facade_tall_candidate` (5) into `foliage_tree` (5) vs `building_facade` (6)
            # using local 1.5 m multi-scale sphericity, planarity, normal verticality, and intensity spread.
            pla15 = float(X[i, 5])
            sph15 = float(X[i, 6])
            e3v15 = float(X[i, 7])
            hi_lo = float(X[i, 17])
            if sph15 >= 0.10 or (pla15 < 0.36 and (sph15 >= 0.06 or hi_lo >= 2.2)):
                y[i] = STATIC_CLASS_TO_ID["foliage_tree"]
            elif pla15 >= 0.36 and e3v15 <= 0.42:
                y[i] = STATIC_CLASS_TO_ID["building_facade"]
            else:
                y[i] = STATIC_CLASS_TO_ID["foliage_tree"] if sph15 >= 0.07 else STATIC_CLASS_TO_ID["building_facade"]

    session_ids = np.asarray([f"1125_heading_{h}" for h in heading_ids.tolist()], dtype=str)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X=X.astype(np.float32),
        y=y,
        session_ids=session_ids,
        heading_ids=heading_ids,
        centroids=centroids.astype(np.float32),
        feature_names=np.asarray(FEATURE_NAMES_30D, dtype=str),
        class_names=np.asarray(STATIC_CLASS_NAMES, dtype=str),
        radiometry_gamma=np.asarray([rad_model.gamma], dtype=np.float32),
    )
    class_dist = {name: int(np.count_nonzero(y == i)) for i, name in enumerate(STATIC_CLASS_NAMES)}
    head_dist = {f"1125_heading_{h}": int(np.count_nonzero(heading_ids == h)) for h in range(7)}
    meta = {
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "n_patches": int(len(y)),
        "n_features": int(X.shape[1]),
        "radiometry_gamma": round(float(rad_model.gamma), 4),
        "class_distribution": class_dist,
        "heading_distribution": head_dist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[STATIC] Saved {len(y)} patches to {out_npz} in {meta['elapsed_s']}s | classes={class_dist}", flush=True)
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-imm-semantics-v9/datasets",
    )
    parser.add_argument("--skip-fg", action="store_true")
    parser.add_argument("--skip-static", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_playground_wire_config()
    summary: dict = {"evidence_label": "PSEUDO_LABELED", "data_kind": "REAL_PCAP_DIAGNOSTIC"}
    if not args.skip_fg:
        summary["foreground"] = build_fg_weak_dataset(args.out_dir / "fg_weak_dataset.npz", cfg)
    if not args.skip_static:
        summary["static"] = build_static_weak_dataset(args.out_dir / "static_weak_dataset.npz")
    (args.out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[DONE] Dataset summary written to {args.out_dir / 'dataset_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
