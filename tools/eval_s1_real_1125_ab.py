"""P1.4: Real 1125 seven-heading S1.1 (canopy sphericity GICP) & S1.2 (mesh vectorization + rail) A/B evaluation.

Strictly locks the 7 fixed-station mapping PCAPs (excluding the 3 walking wire captures)
and reports relative consistency metrics only (no surveyed ground truth; absolute accuracy
remains NOT_EVALUATED).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(REPO_ROOT / "web"),
    str(REPO_ROOT / "packages" / "na70_core"),
    str(REPO_ROOT / "tools"),
]

from build_na70_seven_heading_map import (  # noqa: E402
    ANCHOR_INDEX,
    SEVEN_HEADING_SPECS,
    load_and_accumulate_session,
)
from na70_core import playground_mesh as pm  # noqa: E402
from na70_core import station_multiview as smv  # noqa: E402
from na70_core.registration import rotation_angle_deg  # noqa: E402


def _legacy_voxel_skin_mesh(
    points: np.ndarray,
    voxel_m: float,
    min_count: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-S1.2 Python set/fromiter skin-mesh implementation for bit-exact A/B timing."""
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    grid = np.floor(points / voxel_m).astype(np.int64)
    lo = grid.min(axis=0)
    rel = grid - lo
    span = rel.max(axis=0) + 3
    rel_p = rel + 1
    flat = (rel_p[:, 0] * span[1] + rel_p[:, 1]) * span[2] + rel_p[:, 2]
    uniq, counts = np.unique(flat, return_counts=True)
    kept = uniq[counts >= min_count]
    if len(kept) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    occ_set = set(kept.tolist())
    ix = kept // (span[1] * span[2])
    rem = kept % (span[1] * span[2])
    iy = rem // span[2]
    iz = rem % span[2]
    coords = np.column_stack([ix - 1 + lo[0], iy - 1 + lo[1], iz - 1 + lo[2]])

    faces_spec = [
        ((1, 0, 0),  [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((-1, 0, 0), [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]),
        ((0, 1, 0),  [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 0, 1),  [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        ((0, 0, -1), [(0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)]),
    ]
    sy, sz = int(span[1]), int(span[2])
    quad_corners = []
    for (dx, dy, dz), offsets in faces_spec:
        delta = (dx * sy + dy) * sz + dz
        neigh = kept + delta
        exposed = np.fromiter((int(k) not in occ_set for k in neigh), dtype=bool, count=len(kept))
        if not exposed.any():
            continue
        base = coords[exposed]
        off = np.asarray(offsets, dtype=np.int64)
        quad_corners.append(base[:, None, :] + off[None, :, :])

    if not quad_corners:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    all_quads = np.concatenate(quad_corners, axis=0)
    flat_c = all_quads.reshape(-1, 3)
    clo = flat_c.min(axis=0)
    cr = flat_c - clo
    cspan = cr.max(axis=0) + 1
    ckey = (cr[:, 0] * cspan[1] + cr[:, 1]) * cspan[2] + cr[:, 2]
    _, first_idx, inv = np.unique(ckey, return_index=True, return_inverse=True)
    verts = (flat_c[first_idx].astype(np.float64) * voxel_m).astype(np.float32)
    q_idx = inv.reshape(-1, 4).astype(np.uint32)
    tris = np.vstack([q_idx[:, [0, 1, 2]], q_idx[:, [0, 2, 3]]])
    return verts, tris


def _eval_stable_structure_overlap(pts_a: np.ndarray, pts_b: np.ndarray, *, max_dist_m: float = 2.0) -> dict[str, Any]:
    """Objective-independent overlap residual on stable non-canopy structures (ground + rigid band)."""
    if len(pts_a) < 50 or len(pts_b) < 50:
        return {"valid": False, "n_a": int(len(pts_a)), "n_b": int(len(pts_b))}
    ta = cKDTree(pts_a)
    tb = cKDTree(pts_b)
    da, _ = tb.query(pts_a, k=1, distance_upper_bound=max_dist_m)
    db, _ = ta.query(pts_b, k=1, distance_upper_bound=max_dist_m)
    va = da[np.isfinite(da)]
    vb = db[np.isfinite(db)]
    if len(va) < 20 or len(vb) < 20:
        return {"valid": False, "n_a": int(len(pts_a)), "n_b": int(len(pts_b))}
    both = np.concatenate([va, vb])
    return {
        "valid": True,
        "overlap_count": int(len(both)),
        "p50_m": round(float(np.percentile(both, 50)), 4),
        "p95_m": round(float(np.percentile(both, 95)), 4),
        "within_0_30_m": round(float(np.mean(both <= 0.30)), 4),
    }


def _run_s11_variant(session_data: list[dict], prior: dict, cfg: dict) -> dict[str, Any]:
    t0 = time.perf_counter()
    R_init = prior["R_init"]
    clouds_init = [s["vox_xyz"].astype(np.float64) @ R_init[i].T for i, s in enumerate(session_data)]
    pyramids = [smv.build_gicp_pyramid(c, cfg) for c in clouds_init]

    rcfg = cfg["registration"]
    gcfg = rcfg["graph"]
    qcfg = cfg["quality_gates"]

    pair_rotations: dict[tuple[int, int], np.ndarray] = {}
    graph_edges: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    rejected_edges = 0

    for hop in (1, 2, 3):
        for i in range(len(session_data) - hop):
            j = i + hop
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

            fwd = smv.register_gicp_pair(pyramids[i], pyramids[j], cfg, allow_small_translation=False, symmetric_objective=False)
            bwd = smv.register_gicp_pair(pyramids[j], pyramids[i], cfg, allow_small_translation=False, symmetric_objective=False)
            bidir_deg = float(rotation_angle_deg(fwd["rotation"] @ bwd["rotation"]))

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
            if not accept:
                rejected_edges += 1
            weight = (ov_frac / max(0.05, ov_p50)) / (1.0 + bidir_deg / 0.15) if accept else 0.0
            graph_edges.append({
                "i": i, "j": j, "hop": hop,
                "pair_label": f"S{i}-S{j}",
                "rotation": R_edge, "weight": float(weight),
                "accepted": accept, "bidir_deg": bidir_deg,
            })
            within_key = f"within_{float(qcfg['consistency_threshold_m']):.2f}m"
            pair_rows.append({
                "pair": f"S{i}-S{j}",
                "hop": hop,
                "accepted": accept,
                "bidir_deg": round(bidir_deg, 4),
                "p50_m": round(float(ov_p50), 4) if np.isfinite(ov_p50) else None,
                "p95_m": round(float(sym["overlap"].get("p95_m", float("nan"))), 4) if sym["overlap"].get("valid") else None,
                "within_0_30_m": round(float(sym["overlap"].get(within_key, 0.0)), 4) if sym["overlap"].get("valid") else None,
            })

    cycles = smv.compute_cycle_closures(len(session_data), pair_rotations)
    graph_opt = smv.optimize_rotation_graph(len(session_data), ANCHOR_INDEX, graph_edges, cfg)
    R_corr_opt = graph_opt["rotations"]

    # Level merged eval clouds to global ground for objective-independent stable-structure overlap
    eval_opt = [pyramids[i]["eval_points"] @ R_corr_opt[i].T for i in range(len(session_data))]
    merged_pre = np.vstack(eval_opt)
    gg = smv.fit_deterministic_ground_plane(merged_pre, cfg)
    R_gf = smv.rotation_aligning_normal_to_z(gg["normal"])
    g_pts_lvl = merged_pre @ R_gf.T
    g_inl = np.abs(merged_pre @ gg["normal"] + gg["d"]) <= float(cfg["ground_ransac"]["threshold_m"])
    z_off = float(np.median(g_pts_lvl[g_inl, 2]))
    eval_lvl = [pts @ R_gf.T + np.array([0.0, 0.0, -z_off]) for pts in eval_opt]

    within_key = f"within_{float(qcfg['consistency_threshold_m']):.2f}m"
    adj_all: list[dict[str, Any]] = []
    adj_stable_rigid: list[dict[str, Any]] = []
    for i in range(len(session_data) - 1):
        j = i + 1
        ov_all = smv.evaluate_overlap(
            eval_lvl[i], eval_lvl[j],
            max_overlap_m=float(rcfg["overlap_eval_max_m"]),
            threshold_m=float(qcfg["consistency_threshold_m"]),
            secondary_thresholds_m=tuple(float(x) for x in qcfg["secondary_thresholds_m"]),
        )
        adj_all.append({
            "pair": f"S{i}-S{j}",
            "p50_m": round(float(ov_all["p50_m"]), 4) if ov_all.get("valid") else None,
            "p95_m": round(float(ov_all["p95_m"]), 4) if ov_all.get("valid") else None,
            "within_0_30_m": round(float(ov_all[within_key]), 4) if ov_all.get("valid") else None,
        })
        # Objective-independent stable non-canopy structures: ground (|z|<=0.35m) OR far facades (r>=130m) OR low rigid band (z<=2.4m & r<=125m)
        def _rigid_subset(p: np.ndarray) -> np.ndarray:
            r_xy = np.hypot(p[:, 0], p[:, 1])
            return p[(np.abs(p[:, 2]) <= 0.35) | (r_xy >= 130.0) | ((p[:, 2] > 0.35) & (p[:, 2] <= 2.40) & (r_xy <= 125.0))]

        st_ov = _eval_stable_structure_overlap(_rigid_subset(eval_lvl[i]), _rigid_subset(eval_lvl[j]))
        adj_stable_rigid.append({"pair": f"S{i}-S{j}", **st_ov})

    c3_errs = [float(c["closure_deg"]) for c in cycles if c.get("kind") == "3-cycle"]
    c4_errs = [float(c["closure_deg"]) for c in cycles if c.get("kind") == "4-cycle"]
    adj_bidir = [p["bidir_deg"] for p in pair_rows if p["hop"] == 1]

    return {
        "canopy_sphericity_downweight_enabled": bool(rcfg.get("canopy_sphericity_downweight_enabled", False)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "accepted_edges": sum(1 for e in graph_edges if e["accepted"]),
        "rejected_edges": rejected_edges,
        "adj_bidir_max_deg": round(max(adj_bidir), 4) if adj_bidir else None,
        "adj_bidir_mean_deg": round(float(np.mean(adj_bidir)), 4) if adj_bidir else None,
        "cycle3_max_deg": round(max(c3_errs), 4) if c3_errs else None,
        "cycle3_mean_deg": round(float(np.mean(c3_errs)), 4) if c3_errs else None,
        "cycle4_max_deg": round(max(c4_errs), 4) if c4_errs else None,
        "cycle4_mean_deg": round(float(np.mean(c4_errs)), 4) if c4_errs else None,
        "s5_s6_far_right_adj_all": adj_all[-1],
        "s5_s6_far_right_stable_rigid": adj_stable_rigid[-1],
        "s5_s6_far_right_bidir_deg": next((p["bidir_deg"] for p in pair_rows if p["pair"] == "S5-S6"), None),
        "pair_rows": pair_rows,
        "adjacent_all_final": adj_all,
        "adjacent_stable_rigid_final": adj_stable_rigid,
        "first_5_adj_p50_mean_m": round(float(np.mean([a["p50_m"] for a in adj_all[:5] if a["p50_m"] is not None])), 4),
        "first_5_stable_rigid_p50_mean_m": round(float(np.mean([a["p50_m"] for a in adj_stable_rigid[:5] if a.get("valid")])), 4),
    }


def main() -> int:
    t_all = time.perf_counter()
    input_root = REPO_ROOT / "radar_capture_data" / "1125"
    merged_npz = REPO_ROOT / "Plan" / "evidence" / "slam" / "20261126-1125-seven-heading-v1" / "merged_playground.npz"
    out_json = REPO_ROOT / "Plan" / "evidence" / "software-opt-20261202" / "s1_real_1125_ab.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. S1.1 Real 1125 seven-heading A/B (locked 7 fixed-station PCAPs only)
    print("[P1.4 S1.1] Decoding 7 locked 1125 fixed-station PCAPs...", flush=True)
    cfg_base, cfg_smv_sha = smv.load_config()
    session_data = []
    for idx, (slug, label, folder_name) in enumerate(SEVEN_HEADING_SPECS):
        item = load_and_accumulate_session(idx, slug, label, input_root / folder_name, cfg_base)
        session_data.append(item)
        print(f"  Loaded S{idx} {label} ({folder_name}): {item['static_voxels']:,} static vox", flush=True)

    prior = smv.estimate_imu_lidar_prior(
        [s["R_wi"] for s in session_data],
        [s["ground_normal"] for s in session_data],
        reference_index=ANCHOR_INDEX,
    )

    cfg_off = copy.deepcopy(cfg_base)
    cfg_off["registration"]["canopy_sphericity_downweight_enabled"] = False
    cfg_on = copy.deepcopy(cfg_base)
    cfg_on["registration"]["canopy_sphericity_downweight_enabled"] = True

    print("[P1.4 S1.1] Running A (sphericity OFF)...", flush=True)
    res_off = _run_s11_variant(session_data, prior, cfg_off)
    print("[P1.4 S1.1] Running B (sphericity ON)...", flush=True)
    res_on = _run_s11_variant(session_data, prior, cfg_on)

    # 2. S1.2 Real 1125 4.84M-point playground mesh A/B
    print("[P1.4 S1.2] Loading real 4.84M merged_playground.npz...", flush=True)
    with np.load(merged_npz, allow_pickle=False) as arc:
        pts_merged = np.asarray(arc["points"], dtype=np.float64)

    mesh_cfg_on, mesh_sha_on = pm.load_config()
    # Part (a): Pure equivalent vectorization benchmark on real perimeter foliage & outer structures cloud
    sf = pm.fit_stadium_frame(pts_merged, mesh_cfg_on)
    pu, pv = pm.world_to_stadium(pts_merged[:, :2], sf)
    rc = pm.capsule_radius(pu, pv, float(sf["half_straight_m"]))
    scfg = mesh_cfg_on["stands_and_foliage"]
    z = pts_merged[:, 2]
    wc_mask = (
        (pu >= float(scfg["west_canopy_u_min_m"]))
        & (pu <= float(scfg["west_canopy_u_max_m"]))
        & (np.abs(pv) <= float(scfg["west_canopy_v_abs_max_m"]))
        & (z >= float(scfg["west_canopy_z_min_m"]))
        & (z <= float(scfg["west_canopy_z_max_m"]))
    )
    perim_mask = (
        (~wc_mask)
        & (rc >= float(scfg["perimeter_outer_r_min_m"]))
        & (rc <= float(scfg["perimeter_outer_r_max_m"]))
        & (z >= float(scfg["perimeter_z_min_m"]))
        & (z <= float(scfg["perimeter_z_max_m"]))
    )
    perim_pts = pts_merged[perim_mask]

    t_leg0 = time.perf_counter()
    v_leg, f_leg = _legacy_voxel_skin_mesh(
        perim_pts, float(scfg["perimeter_voxel_m"]), min_count=int(scfg["perimeter_min_points_per_voxel"])
    )
    t_leg_ms = (time.perf_counter() - t_leg0) * 1000.0

    t_vec0 = time.perf_counter()
    v_vec, f_vec = pm._voxel_skin_mesh(
        perim_pts,
        float(scfg["perimeter_voxel_m"]),
        min_count=int(scfg["perimeter_min_points_per_voxel"]),
    )
    t_vec_ms = (time.perf_counter() - t_vec0) * 1000.0
    # Verify exact vertex + triangle set equivalence (even if vertex ID order differs between dense grid vs ckey)
    topo_array_equal = bool(np.array_equal(v_vec, v_leg) and np.array_equal(f_vec, f_leg))
    if topo_array_equal:
        topo_geom_equal = True
    else:
        # Compare canonical triangle vertex coordinates (tri_count, 3, 3)
        t_leg_coords = v_leg[f_leg]
        t_vec_coords = v_vec[f_vec]
        topo_geom_equal = bool(
            t_leg_coords.shape == t_vec_coords.shape
            and np.array_equal(t_leg_coords, t_vec_coords)
        )

    # Part (b): End-to-end build_playground_model() A/B: pre-S1.2 fence params vs S1.2 refined rail params
    mesh_cfg_legacy_fence = copy.deepcopy(mesh_cfg_on)
    mesh_cfg_legacy_fence["fence"]["inner_face_percentile"] = 50.0
    mesh_cfg_legacy_fence["fence"]["inner_face_band_m"] = 99.0
    mesh_cfg_legacy_fence["fence"]["max_neighbor_radial_jump_m"] = 999.0
    mesh_cfg_legacy_fence["fence"]["thin_slab_height_quantile"] = 92.0

    t_m_leg0 = time.perf_counter()
    _, sum_leg = pm.build_playground_model(pts_merged, mesh_cfg_legacy_fence)
    t_m_leg_s = time.perf_counter() - t_m_leg0

    t_m_on0 = time.perf_counter()
    _, sum_on = pm.build_playground_model(pts_merged, mesh_cfg_on)
    t_m_on_s = time.perf_counter() - t_m_on0

    report = {
        "schema_version": "na70-s1-real-1125-ab-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / RELATIVE_CONSISTENCY_ONLY_NO_SURVEYED_GT",
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "locked_seven_headings": [f for _, _, f in SEVEN_HEADING_SPECS],
        "s1_1_seven_heading_gicp_ab": {
            "config_sha256": cfg_smv_sha,
            "sphericity_off": res_off,
            "sphericity_on": res_on,
        },
        "s1_2_playground_mesh_ab": {
            "input_cloud_points": int(len(pts_merged)),
            "config_sha256_on": mesh_sha_on,
            "part_a_equivalent_vectorization": {
                "perimeter_input_points": int(len(perim_pts)),
                "vertices_legacy": int(len(v_leg)),
                "vertices_vectorized": int(len(v_vec)),
                "triangles": int(len(f_vec)),
                "legacy_set_ms": round(t_leg_ms, 3),
                "vectorized_fast_ms": round(t_vec_ms, 3),
                "speedup_x": round(t_leg_ms / max(t_vec_ms, 1e-6), 2),
                "array_bit_exact": topo_array_equal,
                "triangle_coords_bit_exact": topo_geom_equal,
            },
            "part_b_rail_refinement_and_e2e_timing": {
                "legacy_fence_e2e_s": round(t_m_leg_s, 3),
                "s12_refined_e2e_s": round(t_m_on_s, 3),
                "legacy_fence_totals": sum_leg.get("totals"),
                "s12_refined_totals": sum_on.get("totals"),
                "legacy_perimeter_fence": sum_leg.get("perimeter_fence"),
                "s12_perimeter_fence": sum_on.get("perimeter_fence"),
                "legacy_fence_evaluation": sum_leg.get("evaluation"),
                "s12_refined_evaluation": sum_on.get("evaluation"),
            },
        },
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== P1.4 S1 REAL 1125 A/B DONE in {report['elapsed_s']}s -> {out_json} ===")
    print("S1.1 OFF vs ON:")
    print(f"  edges accepted:  {res_off['accepted_edges']} vs {res_on['accepted_edges']} (rej {res_off['rejected_edges']} vs {res_on['rejected_edges']})")
    print(f"  adj bidir max:   {res_off['adj_bidir_max_deg']} deg vs {res_on['adj_bidir_max_deg']} deg")
    print(f"  cycle3 max/mean: {res_off['cycle3_max_deg']}/{res_off['cycle3_mean_deg']} vs {res_on['cycle3_max_deg']}/{res_on['cycle3_mean_deg']} deg")
    print(f"  cycle4 max/mean: {res_off['cycle4_max_deg']}/{res_off['cycle4_mean_deg']} vs {res_on['cycle4_max_deg']}/{res_on['cycle4_mean_deg']} deg")
    print(f"  first5 stable p50: {res_off['first_5_stable_rigid_p50_mean_m']} m vs {res_on['first_5_stable_rigid_p50_mean_m']} m")
    print(f"  S5-S6 far-right all p50: {res_off['s5_s6_far_right_adj_all']['p50_m']} vs {res_on['s5_s6_far_right_adj_all']['p50_m']} | stable p50: {res_off['s5_s6_far_right_stable_rigid'].get('p50_m')} vs {res_on['s5_s6_far_right_stable_rigid'].get('p50_m')} | bidir: {res_off['s5_s6_far_right_bidir_deg']} vs {res_on['s5_s6_far_right_bidir_deg']} deg")
    pa = report["s1_2_playground_mesh_ab"]["part_a_equivalent_vectorization"]
    pb = report["s1_2_playground_mesh_ab"]["part_b_rail_refinement_and_e2e_timing"]
    print(f"S1.2 Part A (_voxel_skin_mesh): {pa['legacy_set_ms']}ms -> {pa['vectorized_fast_ms']}ms ({pa['speedup_x']}x), array_exact={pa['array_bit_exact']}, tri_coords_exact={pa['triangle_coords_bit_exact']}, tris={pa['triangles']}")
    print(f"S1.2 Part B (full 4.84M e2e): legacy_fence={pb['legacy_fence_e2e_s']}s vs s12_refined={pb['s12_refined_e2e_s']}s")
    print(f"  legacy fence eval: {pb['legacy_fence_evaluation']['perimeter_fence_proxy']}")
    print(f"  s12    fence eval: {pb['s12_refined_evaluation']['perimeter_fence_proxy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
