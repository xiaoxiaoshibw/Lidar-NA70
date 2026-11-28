"""Build non-circular, session-tagged 38-D PSEUDO_LABELED 2.5D/3D foreground dataset (H2).

Fixes the two core failure modes of v1 (`fg_weak_dataset.npz`):
  1. Distribution match: harvests directly from the ACTUAL online 5-frame short-window
     2.5D/3D clustering + causal 3D micro-cloud pipeline (`extract_batch_cluster_features_38d`),
     stripping the `nearby_upright_count` shortcut completely.
  2. Breaks circular pseudo-labeling (`v_thick < 0.72 -> clutter_noise` cliff): labels
     non-wire tracks using independent WHOLE-SESSION TRAJECTORY kinematic verification
     (multi-meter open-field displacement + human speed/envelope) rather than instantaneous
     single-frame `v_thick`, so sparse far-range and FOV-clipped ticks along genuine human
     trajectories receive honest `pedestrian_runner` weak labels while stationary clutter
     (`net_disp < 0.90 m`) remains `clutter_noise` / structural static classes.

HONEST EVIDENCE LABEL:
  * Explicitly marked ``PSEUDO_LABELED / REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED``
    (zero independent human point-by-point ground truth).
  * Strictly session-tagged across all 12 real NA70 sessions for 12-fold LOSO CV.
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
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from na70_core.semantics import (  # noqa: E402
    ActiveWireContext,
    CausalMovingObjectTracker,
    FEATURE_NAMES_38D,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    SceneMovingObjectConfig,
    extract_batch_cluster_features_38d,
    extract_scene_foreground_clusters,
)
from na70_core.semantics.moving_objects import _build_track_feature_item, _get_level_rotation  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)


def _harvest_run_38d(
    session_id: str,
    run_tag: str,
    frames: list,
    cfg,
    *,
    start_frame: int = 0,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
    allow_wire_positives: bool = True,
    wire_min_range_m: float = 15.0,
    wire_max_range_m: float = 95.0,
    R_map_from_sensor: np.ndarray | None = None,
    tripod_height_m: float = 0.0,
    map_tree: cKDTree | None = None,
    map_classes: np.ndarray | None = None,
    quiet_only_max_frame: int | None = None,
) -> list[dict]:
    """Run causal engine & 2.5D/3D tracker, collect 38-D online features per track tick,
    and assign non-circular whole-trajectory weak labels offline."""
    # Disable scene_objects inside engine so we run our own clean harvesting tracker on identical slices
    cfg_eng = replace(cfg, semantics=replace(cfg.semantics, scene_objects_enabled=False))
    eng = PlaygroundWireEngine(cfg_eng)
    if mode_m_args is not None:
        eng.seed_static_map_background(
            mode_m_args["map_pts"],
            R_map_from_sensor=mode_m_args["R_map_from_sensor"],
            tripod_height_m=mode_m_args["tripod_height_m"],
            map_intensity=mode_m_args["map_int"],
        )
    elif bg_frames is not None:
        eng.seed_external_background(bg_frames)

    scfg = SceneMovingObjectConfig.from_semantics_config(cfg.semantics)
    tracker = CausalMovingObjectTracker(scfg)

    wire_samples: list[dict] = []
    # Track-grouped observations for whole-trajectory kinematic verification
    track_obs: dict[str, list[dict]] = {}

    for fidx, ts, pts, off in frames:
        if fidx < start_frame:
            continue
        row = eng.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if row is None or row.get("status") == PLAYGROUND_STATUS_BOOTSTRAP:
            continue

        # Assemble exact trailing 5-frame scene window (identical to PlaygroundWireEngine)
        sc_min_f = int(fidx) - scfg.window_frames + 1
        sc_slices = [s for s in eng._buffer if sc_min_f <= s.frame_index <= fidx]
        nonempty = [s for s in sc_slices if len(s.xyz) > 0]
        if not nonempty:
            continue
        sc_xyz = np.vstack([s.xyz for s in nonempty])
        sc_fids = np.concatenate([np.full(len(s.xyz), s.frame_index, dtype=np.int64) for s in nonempty])
        t_lat = float(sc_slices[-1].time_s)
        sc_times = np.concatenate([
            np.full(len(s.xyz), float(s.time_s), dtype=np.float64) + s.point_time_offsets_s
            for s in nonempty
        ])
        if all(s.intensity_norm is not None for s in nonempty):
            sc_inorm = np.concatenate([s.intensity_norm for s in nonempty]).astype(np.float32)
        else:
            sc_inorm = None

        up = eng.ground_model.up_vector
        R_lvl = _get_level_rotation(eng.ground_model)
        ctx_use = sc_xyz[::max(1, len(sc_xyz) // 420)] if len(sc_xyz) > 420 else sc_xyz

        # 1. Harvest thin_wire positives using 38-D features
        active_wires: list[ActiveWireContext] = []
        if row.get("status") == PLAYGROUND_STATUS_MEASURED and row.get("measured_segment_m") is not None:
            seg = row["measured_segment_m"]
            p0 = np.asarray(seg[0], dtype=np.float64).reshape(3)
            p1 = np.asarray(seg[1], dtype=np.float64).reshape(3)
            w_vel = (
                np.asarray(row["velocity_mps"], dtype=np.float64).reshape(3)
                if row.get("velocity_mps") is not None
                else np.zeros(3, dtype=np.float64)
            )
            w_ref_t = float(row.get("measurement_time_s") or t_lat)
            h_ctrs = tuple(
                np.asarray(hc["centroid_m"], dtype=np.float64).reshape(3)
                for hc in (row.get("holder_candidates") or ())
                if isinstance(hc, dict) and hc.get("centroid_m") is not None and len(hc["centroid_m"]) == 3
            )
            active_wires.append(ActiveWireContext(
                track_id=str(row.get("track_id") or "wire-0"),
                p0_m=p0, p1_m=p1, velocity_mps=w_vel, ref_time_s=w_ref_t, holder_centers_m=h_ctrs,
            ))

            if allow_wire_positives and wire_min_range_m <= float(row.get("center_range_m", 0.0)) <= wire_max_range_m:
                # Harvest from full wire window slices
                w_req = int(row.get("window_frames_actual") or 10)
                w_sl = [s for s in eng._buffer if (fidx - w_req + 1) <= s.frame_index <= fidx and len(s.xyz) > 0]
                if w_sl:
                    w_xyz = np.vstack([s.xyz for s in w_sl])
                    w_fids = np.concatenate([np.full(len(s.xyz), s.frame_index, dtype=np.int64) for s in w_sl])
                    w_times = np.concatenate([np.full(len(s.xyz), float(s.time_s), dtype=np.float64) + s.point_time_offsets_s for s in w_sl])
                    w_inorm = np.concatenate([s.intensity_norm for s in w_sl]).astype(np.float32) if all(s.intensity_norm is not None for s in w_sl) else None
                    ab = p1 - p0
                    L = max(float(np.linalg.norm(ab)), 1e-6)
                    du = ab / L
                    rel = w_xyz - p0[None, :]
                    al = rel @ du
                    perp = np.linalg.norm(rel - np.outer(al, du), axis=1)
                    bm = (al >= -0.20) & (al <= L + 0.20) & (perp <= 0.40)
                    for hc in h_ctrs:
                        bm &= (np.linalg.norm(w_xyz - hc[None, :], axis=1) > 0.72)
                    b_idx = np.flatnonzero(bm)
                    if b_idx.size >= 6:
                        bg_m = eng.background.background_adjacent_mask(w_xyz[b_idx]) if eng.background.ready else np.zeros(b_idx.size, dtype=bool)
                        w_item = {
                            "xyz": w_xyz[b_idx],
                            "intensity_norm": w_inorm[b_idx] if w_inorm is not None else None,
                            "point_times_s": w_times[b_idx],
                            "frame_ids": w_fids[b_idx],
                            "window_frames": w_req,
                            "bg_adjacent_ratio": float(bg_m.mean()),
                            "vertical_shell_ratio": float(row.get("vertical_shell_ratio", 0.0)),
                            "nearby_upright_count": 0,
                            "est_speed_mps": float(row.get("speed_mps", 0.0)),
                        }
                        wf = extract_batch_cluster_features_38d(
                            [w_item], context_xyz=ctx_use, ground_model=eng.ground_model,
                            up_vector=up, window_frames=w_req, scales_m=scfg.feature_scales_m,
                        )[0]
                        cw = w_xyz[b_idx].mean(axis=0)
                        wire_samples.append({
                            "x": wf,
                            "y": FG_CLASS_TO_ID["thin_wire"],
                            "session_id": session_id,
                            "frame": int(fidx),
                            "centroid": cw.tolist(),
                            "range_m": float(np.linalg.norm(cw)),
                            "source": f"{run_tag}:tracked_wire",
                        })

        # 2. Extract 2.5D/3D scene clusters & advance causal tracker to get real online 3D micro-clouds
        clusters = extract_scene_foreground_clusters(
            sc_xyz,
            intensity_norm=sc_inorm,
            frame_ids=sc_fids,
            point_times_s=sc_times,
            cfg=scfg,
            ground_model=eng.ground_model,
            up_vector=up,
            background=eng.background,
            active_wire_segments=active_wires,
        )
        if not clusters:
            tracker.step([], None, frame_index=int(fidx), time_s=float(ts), ground_model=eng.ground_model, window_frames_actual=len(sc_slices))
            continue

        captured_batch: list[tuple] = []

        def _capture_and_dummy_probs(pairs):
            if not pairs:
                return np.empty((0, len(FG_CLASS_NAMES)), dtype=np.float64)
            feat_items = [
                _build_track_feature_item(
                    trk, cl, window_frames=max(1, len(sc_slices)), cfg=scfg,
                    ground_model=eng.ground_model, R_lvl=R_lvl, strip_holder_shortcut=True,
                )
                for trk, cl in pairs
            ]
            X38 = extract_batch_cluster_features_38d(
                feat_items,
                context_xyz=ctx_use if len(ctx_use) > 0 else None,
                ground_model=eng.ground_model,
                up_vector=up,
                window_frames=max(1, len(sc_slices)),
                scales_m=scfg.feature_scales_m,
            )
            for idx_p, (trk, cl) in enumerate(pairs):
                captured_batch.append((trk, cl, X38[idx_p]))
            # Neutral uniform probs so tracker kinematics & micro-cloud updates stay purely geometric
            return np.full((len(pairs), len(FG_CLASS_NAMES)), 1.0 / len(FG_CLASS_NAMES), dtype=np.float64)

        tracker.step(
            clusters,
            None,
            frame_index=int(fidx),
            time_s=float(ts),
            ground_model=eng.ground_model,
            window_frames_actual=len(sc_slices),
            classify_tracks_fn=_capture_and_dummy_probs,
        )

        for trk, cl, x38 in captured_batch:
            if quiet_only_max_frame is not None and fidx > quiet_only_max_frame:
                continue
            near_end = (
                cl.nearest_wire_track_id is not None
                and cl.nearest_wire_endpoint_dist_m <= scfg.holder_link_radius_m
            )
            c_map = None
            if R_map_from_sensor is not None:
                c_map = (R_map_from_sensor @ trk.center_m) + np.array([0.0, 0.0, tripod_height_m], dtype=np.float64)
            track_obs.setdefault(trk.object_id, []).append({
                "x": x38,
                "frame": int(fidx),
                "centroid": trk.center_m.tolist(),
                "centroid_map": c_map,
                "range_m": float(np.linalg.norm(trk.center_m)),
                "bg_adj": float(cl.bg_adjacent_ratio),
                "z_min": float(trk.z_rel_min_m),
                "z_max": float(trk.z_rel_max_m),
                "h_rob": float(trk.body_height_robust_m),
                "xy_span": float(max(trk.size_m[0], trk.size_m[1])),
                "speed_mps": float(np.linalg.norm(trk.velocity_mps)),
                "net_disp_m": float(trk.max_net_disp_m),
                "near_wire_end": bool(near_end),
                "hits": int(trk.hits),
            })

    # 3. Assign non-circular whole-trajectory PSEUDO_LABELED weak labels!
    out_samples: list[dict] = list(wire_samples)
    for oid, seq in track_obs.items():
        n_obs = len(seq)
        max_disp = max(o["net_disp_m"] for o in seq)
        mean_bg = float(np.mean([o["bg_adj"] for o in seq]))
        p80_spd = float(np.percentile([o["speed_mps"] for o in seq], 80)) if n_obs >= 2 else seq[0]["speed_mps"]
        med_xy = float(np.median([o["xy_span"] for o in seq]))
        p90_zmax = float(np.percentile([o["z_max"] for o in seq], 90))
        p10_zmin = float(np.percentile([o["z_min"] for o in seq], 10))
        frac_near_end = float(np.mean([1.0 if o["near_wire_end"] else 0.0 for o in seq]))

        # Decide whole-trajectory identity using kinematic continuity & spatial cross-checks
        traj_label: int | None = None
        traj_src = "unknown"

        if (
            allow_wire_positives
            and frac_near_end >= 0.50
            and 0.85 <= p90_zmax <= 2.40
            and med_xy <= 1.95
            and mean_bg <= 0.45
            and n_obs >= 2
        ):
            traj_label = FG_CLASS_TO_ID["wire_holder"]
            traj_src = f"{run_tag}:traj_wire_holder"
        elif (
            quiet_only_max_frame is None
            and (max_disp >= 2.20 or (max_disp >= 1.50 and n_obs >= 4))
            and mean_bg <= 0.25
            and 0.35 <= p80_spd <= 6.80
            and med_xy <= 2.10
            and 0.85 <= p90_zmax <= 2.45
            and p10_zmin <= 1.45
        ):
            # Whole-trajectory verified open-field moving human (includes ALL sparse & FOV-clipped ticks!)
            traj_label = FG_CLASS_TO_ID["pedestrian_runner"]
            traj_src = f"{run_tag}:traj_human"
        elif max_disp < 0.90:
            # Stationary / zero-displacement track -> structural static or clutter_noise
            # Subsample static tracks to keep dataset balanced and avoid flooding with static repeats
            stride_st = max(1, n_obs // 4)
            for o in seq[::stride_st]:
                feat = o["x"]
                y_st = None
                c_map = o["centroid_map"]
                if c_map is not None and map_tree is not None and map_classes is not None:
                    dist, nn = map_tree.query(c_map, k=1)
                    if np.isfinite(dist) and float(dist) <= 2.5:
                        mc = int(map_classes[int(nn)])
                        if mc == 2:
                            y_st = FG_CLASS_TO_ID["goal_pole_frame"]
                        elif mc == 3:
                            y_st = FG_CLASS_TO_ID["fence_wall_edge"]
                        elif mc in (4, 5):
                            sph15 = float(feat[6])
                            pla15 = float(feat[5])
                            z_m = float(feat[18])
                            y_st = FG_CLASS_TO_ID["foliage_branch"] if (sph15 >= 0.05 or pla15 < 0.36 or z_m >= 2.2) else FG_CLASS_TO_ID["fence_wall_edge"]
                if y_st is None:
                    lin15, pla15, sph15 = float(feat[4]), float(feat[5]), float(feat[6])
                    e1v05, e3v15 = float(feat[3]), float(feat[7])
                    z_mean, z_max, v_thick, bg_a = float(feat[18]), float(feat[20]), float(feat[21]), float(feat[24])
                    if (z_mean >= 1.95 and (sph15 >= 0.06 or (pla15 < 0.35 and lin15 < 0.72))) or (z_max >= 3.2 and sph15 >= 0.05):
                        y_st = FG_CLASS_TO_ID["foliage_branch"]
                    elif bg_a >= 0.32 and (e1v05 >= 0.55 or (1.3 <= z_mean <= 3.2 and lin15 >= 0.58 and v_thick >= 0.45)):
                        y_st = FG_CLASS_TO_ID["goal_pole_frame"]
                    elif bg_a >= 0.28 and (pla15 >= 0.25 or (z_mean >= 0.5 and e3v15 <= 0.48)):
                        y_st = FG_CLASS_TO_ID["fence_wall_edge"]
                    else:
                        y_st = FG_CLASS_TO_ID["clutter_noise"]
                out_samples.append({
                    "x": feat,
                    "y": int(y_st),
                    "session_id": session_id,
                    "frame": o["frame"],
                    "centroid": o["centroid"],
                    "range_m": o["range_m"],
                    "source": f"{run_tag}:stationary_static",
                })
            continue
        else:
            # Ambiguous short/borderline track -> skip rather than mislabel
            continue

        # Emit trajectory-verified human / wire_holder samples (cap per track at <= 18 evenly spaced ticks)
        stride_h = max(1, n_obs // 18)
        for o in seq[::stride_h]:
            if o["xy_span"] > 2.40 or o["z_max"] > 2.65:
                continue
            out_samples.append({
                "x": o["x"],
                "y": int(traj_label),
                "session_id": session_id,
                "frame": o["frame"],
                "centroid": o["centroid"],
                "range_m": o["range_m"],
                "source": traj_src,
            })

    return out_samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/datasets/fg_human_38d_v2_dataset.npz",
    )
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    cfg = load_playground_wire_config()
    all_samples: list[dict] = []

    # Part A: 20261116 9 sessions
    s1116_dirs = sorted(
        p for p in (ROOT / "radar_capture_data/20261116").iterdir()
        if p.is_dir() and (p / "raw/lidar.pcap").is_file()
    )
    print(f"[H2-DATA] Decoding 20261116 ({len(s1116_dirs)} sessions)...", flush=True)
    f_s1 = _decode_pcap_4d(s1116_dirs[0] / "raw/lidar.pcap")
    bg_s1 = [pts for fidx, _, pts, _ in f_s1 if fidx < 300]

    # S1 Mode B 50f (quiet/static negatives + moving track passersby) & S1 Mode A quiet window (300..405)
    cfg_b50 = replace(cfg, background=replace(cfg.background, bootstrap_frames=50))
    ss_s1_b = _harvest_run_38d("1116_S1", "modeB50", f_s1, cfg_b50, allow_wire_positives=False)
    ss_s1_q = _harvest_run_38d(
        "1116_S1", "modeA_quiet", f_s1, cfg, start_frame=300, bg_frames=bg_s1,
        allow_wire_positives=False, quiet_only_max_frame=405,
    )
    all_samples.extend(ss_s1_b)
    all_samples.extend(ss_s1_q)
    print(f"  1116_S1: modeB50={len(ss_s1_b)} quiet={len(ss_s1_q)}", flush=True)

    for si, sd in enumerate(s1116_dirs[1:], 2):
        sid = f"1116_S{si}"
        frames = _decode_pcap_4d(sd / "raw/lidar.pcap")
        ss = _harvest_run_38d(sid, "modeA", frames, cfg, bg_frames=bg_s1, allow_wire_positives=True)
        all_samples.extend(ss)
        c_p = sum(1 for s in ss if s["y"] == FG_CLASS_TO_ID["pedestrian_runner"])
        c_h = sum(1 for s in ss if s["y"] == FG_CLASS_TO_ID["wire_holder"])
        c_w = sum(1 for s in ss if s["y"] == FG_CLASS_TO_ID["thin_wire"])
        print(f"  {sid}: total={len(ss)} ped={c_p} holder={c_h} wire={c_w}", flush=True)

    # Part B: 1125 3 sessions (Mode M + Mode B 50f)
    map_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
    fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
    d_map = np.load(map_npz)
    map_pts = d_map["points"]
    map_int = d_map["intensity"] if "intensity" in d_map else None
    map_cls = d_map["structure_class"]
    sub_step = max(1, len(map_pts) // 250_000)
    map_tree = cKDTree(map_pts[::sub_step])
    map_cls_sub = map_cls[::sub_step]

    s1125_dirs = sorted(
        p for p in (ROOT / "radar_capture_data/1125").iterdir()
        if p.is_dir() and (p / "raw/lidar.pcap").is_file()
    )[:3]
    print(f"[H2-DATA] Processing 1125 ({len(s1125_dirs)} sessions)...", flush=True)
    for idx_1125, sd in enumerate(s1125_dirs, 1):
        name = sd.name[22:]
        sid = f"1125_S{idx_1125}_{name}"
        frames = _decode_pcap_4d(sd / "raw/lidar.pcap")
        smeta = fus_meta["sessions"][name]
        R_ms = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
        h_tri = float(smeta["tripod_height_m"])
        mm_args = {"map_pts": map_pts, "map_int": map_int, "R_map_from_sensor": R_ms, "tripod_height_m": h_tri}

        ss_m = _harvest_run_38d(
            sid, "modeM", frames, cfg, mode_m_args=mm_args, allow_wire_positives=True,
            wire_min_range_m=30.0, wire_max_range_m=86.0,
            R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_tree=map_tree, map_classes=map_cls_sub,
        )
        ss_b = _harvest_run_38d(
            sid, "modeB50", frames, cfg_b50, allow_wire_positives=False,
            R_map_from_sensor=R_ms, tripod_height_m=h_tri, map_tree=map_tree, map_classes=map_cls_sub,
        )
        all_samples.extend(ss_m)
        all_samples.extend(ss_b)
        c_p = sum(1 for s in (ss_m + ss_b) if s["y"] == FG_CLASS_TO_ID["pedestrian_runner"])
        c_h = sum(1 for s in (ss_m + ss_b) if s["y"] == FG_CLASS_TO_ID["wire_holder"])
        print(f"  {sid}: ModeM={len(ss_m)} ModeB={len(ss_b)} ped={c_p} holder={c_h}", flush=True)

    X = np.vstack([s["x"] for s in all_samples]).astype(np.float32)
    y = np.asarray([s["y"] for s in all_samples], dtype=np.int64)
    session_ids = np.asarray([s["session_id"] for s in all_samples], dtype=str)
    frames_arr = np.asarray([s["frame"] for s in all_samples], dtype=np.int64)
    centroids = np.asarray([s["centroid"] for s in all_samples], dtype=np.float32)
    ranges = np.asarray([s["range_m"] for s in all_samples], dtype=np.float32)
    sources = np.asarray([s["source"] for s in all_samples], dtype=str)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        X=X,
        y=y,
        session_ids=session_ids,
        frames=frames_arr,
        centroids=centroids,
        ranges_m=ranges,
        sources=sources,
        feature_names=np.asarray(FEATURE_NAMES_38D, dtype=str),
        class_names=np.asarray(FG_CLASS_NAMES, dtype=str),
    )
    class_dist = {name: int(np.count_nonzero(y == i)) for i, name in enumerate(FG_CLASS_NAMES)}
    ped_m = y == FG_CLASS_TO_ID["pedestrian_runner"]
    ped_dz_lt072 = int(np.count_nonzero(X[ped_m, 21] < 0.72)) if np.any(ped_m) else 0
    meta = {
        "schema_version": "na70-human-38d-dataset-v2",
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "strip_holder_shortcut": True,
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_sessions": int(len(set(session_ids.tolist()))),
        "class_distribution": class_dist,
        "ped_samples_with_vthick_lt_072m": ped_dz_lt072,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    meta_p = args.out_npz.with_suffix(".json")
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {len(y)} 38-D samples -> {args.out_npz} in {meta['elapsed_s']}s")
    print(f"       classes={class_dist} | ped_vthick<0.72m={ped_dz_lt072}/{class_dist['pedestrian_runner']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
