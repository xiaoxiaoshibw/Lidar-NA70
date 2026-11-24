"""Frozen E1/E2/E3 experiment over an actually executed B1 source chain."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import shutil
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
from run_na70_station_mapping import save, digest, environment, previews
from backend.station_baseline import apply_rot_z, transform_points, write_cloud_ply
from backend.station_evaluation import (evaluate_sessions, freeze_structure_rois,
    structure_thickness, nearest_metrics, distribution, freeze_evaluation)


def load_baseline(directory):
    report = json.loads((directory / "station_report.json").read_text("utf-8"))
    sessions, inputs, poses = [], [], []
    for item in report["sessions"]:
        data = np.load(directory / "chain" / f"session_{item['index']}.npz")
        raw = data["raw_points"]
        points = apply_rot_z(raw, data["deskew_yaw_deg"])
        if item["label"] != "正中":
            points = apply_rot_z(points, data["coarse_correction_deg"])
        source = {key.removeprefix("source_"): data[key] for key in data.files if key.startswith("source_")}
        s = SimpleNamespace(index=item["index"], name=item["name"], label=item["label"],
            raw_points=raw, points=points, intensity=data["intensity"], time_s=data["time_s"],
            source=source, transform=data["final_transform"], deskew_yaw=data["deskew_yaw_deg"],
            correction=data["coarse_correction_deg"])
        sessions.append(s)
        poses.append(data["session_icp"])
        inputs.append(dict(index=s.index, session_id=s.name, points=raw,
                           time_absolute=source["time_absolute"]))
    before = np.load(directory / "map_before_ground.npy", mmap_mode="r")
    parts = np.split(before, np.cumsum([len(s.points) for s in sessions])[:-1])
    by_session = {s.index: p for s, p in zip(sessions, parts)}
    return sessions, inputs, poses, by_session, np.asarray(report["ground"]["ground_transform"])


def validate_candidate(source, target, before, candidate):
    if min(len(source), len(target)) < 30:
        return dict(accepted=False, reasons=["independent_validation_coverage_insufficient"],
                    source_count=len(source), target_count=len(target))
    old_points, new_points = transform_points(source, before), transform_points(source, candidate)
    old = nearest_metrics(old_points, target)
    new = nearest_metrics(new_points, target)
    reverse_old, reverse_new = nearest_metrics(target, old_points), nearest_metrics(target, new_points)
    # Same observations, no accuracy threshold inferred from an ICP search radius.
    def nonworse(a, b):
        return (b["full"]["median"] <= a["full"]["median"] and b["full"]["p95"] <= a["full"]["p95"] and
                all(b["overlap"][k] >= a["overlap"][k] for k in a["overlap"]))
    accepted = (nonworse(old, new) and nonworse(reverse_old, reverse_new) and
                any(new["overlap"][k] > old["overlap"][k] for k in old["overlap"]))
    return dict(accepted=accepted, before=old, after=new,
        reverse_before=reverse_old, reverse_after=reverse_new,
        reasons=["nonworsening_validation_and_overlap"] if accepted else ["validation_not_improved_or_coverage_worsened"])


def persist_variant(directory, name, points, baseline, sessions, indices, display, rois, masks):
    out = directory / name
    out.mkdir()
    metrics = evaluate_sessions(points, indices, display, baseline, masks)
    metrics["structure_thickness"] = structure_thickness(points, baseline, indices, display, rois, masks)
    revisit_path = directory / "revisit_source_indices.npz"
    if revisit_path.exists():
        with np.load(revisit_path) as revisit:
            i = int(revisit["session"])
            a, b = revisit["first"], revisit["last"]
            metrics["round_trip_candidate"] = dict(status="FIRST_LAST_DWELL_GEOMETRIC_REPEATABILITY_NOT_VERIFIED_LOOP",
                forward=nearest_metrics(points[i][a], points[i][b]), reverse=nearest_metrics(points[i][b], points[i][a]))
    selected_parts, labels, intensity, times, refs = [], [], [], [], []
    for s in sessions:
        ids = np.flatnonzero(masks[s.index])
        selected_parts.append(points[s.index][ids])
        labels.append(np.full(len(ids), s.index, dtype=np.uint8))
        intensity.append(s.intensity[ids]); times.append(s.time_s[ids]); refs.append(s.source["refs"][ids])
    p = np.concatenate(selected_parts)
    np.save(out / "map_before_ground.npy", p)
    q = transform_points(p, display)
    write_cloud_ply(out / "map.ply", q, np.concatenate(intensity), np.concatenate(labels), np.concatenate(times))
    np.savez_compressed(out / "point_sources.npz", refs=np.concatenate(refs), display_transform=display)
    save(out / "validation.json", metrics)
    previews(out, {name: p}, display)
    return metrics, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--r2-validation", type=Path, required=True)
    parser.add_argument("--dwells", type=Path, default=ROOT / "Plan/evidence/slam/20261115-step-scan-reconstruction/submaps.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    r2 = json.loads(args.r2_validation.read_text("utf-8"))
    # No fitting before the independently saved formal-entry equality gate.
    if r2.get("frozen_solver_equivalence", {}).get("passed") is not True:
        raise ValueError("R2 numerical equivalence gate is not passed")
    from backend import station_enhancements as enh
    from backend import station_constraints as con
    from backend.mapping_jobs import peak_memory_mb
    cfg = enh.configuration()
    save(args.output / "run.json", dict(status="running", command=[sys.executable, *sys.argv],
        environment=environment(), baseline=str(args.baseline), r2_gate_sha256=digest(args.r2_validation)))
    frozen = args.output / "source"
    frozen.mkdir()
    source_paths = [Path(__file__), ROOT / "web/backend/station_evaluation.py", ROOT / "web/backend/station_enhancements.py",
        ROOT / "web/backend/station_constraints.py", ROOT / "web/backend/station_enhancements.yaml",
        ROOT / "web/backend/station_constraints.yaml"]
    for path in source_paths:
        shutil.copy2(path, frozen / path.name)
    save(args.output / "source_manifest.json", {str(path): digest(path) for path in source_paths})
    sessions, inputs, base_poses, baseline, display = load_baseline(args.baseline)
    indices, evaluation_contract = freeze_evaluation(sessions, args.output, world_points=baseline, display=display)
    rois = freeze_structure_rois(baseline, indices, display, args.output)
    candidates, candidate_manifest = enh.load_dwell_candidates(args.dwells)
    e1 = enh.organize_submaps(inputs, sessions, candidates, cfg)
    save(args.output / "dwell_source.json", candidate_manifest)
    save(args.output / "E1_submaps.json", dict(summary=e1["report"],
         variants={key: value["report"] for key, value in e1["variants"].items()}))
    memberships = e1["variants"]["whole_dwell"]["point_submap_ids"]
    masks = e1["dwell_masks"]
    np.savez_compressed(args.output / "E1_membership.npz", **{f"s{i}": x for i, x in memberships.items()})
    submaps = e1["variants"]["whole_dwell"]["submaps"]
    revisit_nodes = [node for node in submaps if node["session"] == 3]
    if len(revisit_nodes) >= 2:
        from backend.station_baseline import voxel_downsample
        revisit_ids = []
        for node in (revisit_nodes[0], revisit_nodes[-1]):
            ids = node["indices"]
            _, representative = voxel_downsample(baseline[3][ids], .5)
            ids = ids[representative]
            revisit_ids.append(ids[np.linspace(0, len(ids)-1, min(len(ids), 24000), dtype=int)])
        np.savez_compressed(args.output / "revisit_source_indices.npz", session=3, first=revisit_ids[0], last=revisit_ids[1])
    e1_metrics, e1_map = persist_variant(args.output, "E1", baseline, baseline, sessions, indices, display, rois, masks)
    # These remain raw source point indices; no fitted or merged map is used as an independent target.
    fit, validation = {}, {}
    for node in submaps:
        i, n = node["session"], node["submap"]
        fit[n] = np.intersect1d(node["indices"], indices[f"s{i}_fit"], assume_unique=True)
        validation[n] = np.intersect1d(node["indices"], indices[f"s{i}_validation"], assume_unique=True)
    reference = next(x for x in submaps if x["session"] == 0)
    ref_id = reference["submap"]
    ref_fit = transform_points(sessions[0].points[fit[ref_id]], base_poses[0])
    ref_val = transform_points(sessions[0].points[validation[ref_id]], base_poses[0])
    repeatability = enh.scale_basis(sessions[0].points, sessions[0].time_s, indices["s0_fit"])
    save(args.output / "static_repeatability.json", repeatability)
    save(args.output / "config.json", dict(enhancements=cfg, constraints=con.configuration(),
         selection="whole_dwell", fit_policy="frozen_4s_blocks_and_global_20m_structure_tiles_with_2m_buffers",
         validation_gate="median and P95 no worse; all fixed-distance overlaps no worse and at least one better",
         validation_role="DEVELOPMENT_HOLDOUT_USED_FOR_MODEL_SELECTION_NOT_FINAL_INDEPENDENT_ACCEPTANCE"))
    stage_poses = {"E1": [base_poses[x["session"]] for x in submaps]}
    records = []
    for stage, algorithm, previous in (("E2a_off", enh.single_scale_pair, "E1"),
                                       ("E2a", enh.multiscale_pair, "E1")):
        poses = []
        for node in submaps:
            n, i = node["submap"], node["session"]
            initial = base_poses[i]
            if n == ref_id or min(len(fit[n]), len(ref_fit)) < 30:
                poses.append(initial)
                records.append(dict(stage=stage, node=n, accepted=False, reasons=["reference_or_fit_coverage_insufficient"]))
                continue
            result = algorithm(sessions[i].points[fit[n]], ref_fit, initial)
            review = validate_candidate(sessions[i].points[validation[n]], ref_val, initial, result["candidate_transform"])
            poses.append(result["candidate_transform"] if review["accepted"] else initial)
            arrays = {f"level{k}_{field}": values for k, level in enumerate(result.pop("lineage")) for field, values in level.items()}
            np.savez_compressed(args.output / f"{stage}_node{n}_lineage.npz", fit_ids=fit[n], target_fit_ids=fit[ref_id], **arrays)
            records.append(dict(stage=stage, node=n, fit=result, review=review, accepted=review["accepted"]))
            print(stage, n, review["accepted"], flush=True)
        stage_poses[stage] = poses
    # The scale change must also beat the identical-fit fixed-scale ablation.
    for node in submaps:
        n, i = node["submap"], node["session"]
        if n == ref_id:
            continue
        review = validate_candidate(sessions[i].points[validation[n]], ref_val,
                                    stage_poses["E2a_off"][n], stage_poses["E2a"][n])
        records.append(dict(stage="E2a_vs_fixed_scale_ablation", node=n, review=review, accepted=review["accepted"]))
        if not review["accepted"]:
            stage_poses["E2a"][n] = stage_poses["E2a_off"][n]
    # E2b is solved from the same E2a initial candidates; prior scales/lever assumptions are recorded.
    constrained = []
    for node in submaps:
        n, i = node["submap"], node["session"]
        initial = stage_poses["E2a"][n]
        if n == ref_id or min(len(fit[n]), len(ref_fit)) < 30:
            constrained.append(initial)
            continue
        nominal_yaw = float(np.median(sessions[i].deskew_yaw[node["indices"]] + sessions[i].correction[node["indices"]]))
        result = con.constrained_pair(sessions[i].points[fit[n]], ref_fit, initial, nominal_yaw_deg=nominal_yaw)
        review = validate_candidate(sessions[i].points[validation[n]], ref_val, initial, result["candidate_transform"])
        adopt = review["accepted"] and result.get("accepted", False)
        constrained.append(result["candidate_transform"] if adopt else initial)
        records.append(dict(stage="E2b", node=n, fit=result, review=review, accepted=adopt))
        # Assumed mechanics and prior strength are sensitivity cases, never calibration facts.
        sensitivities = []
        for lever_radius, prior_scale in ((.25, 1.), (.5, 1.), (0., .5), (0., 2.)):
            trial = con.constrained_pair(sessions[i].points[fit[n]], ref_fit, initial,
                    nominal_yaw_deg=nominal_yaw, lever_m=[lever_radius, 0., 0.], prior_scale=prior_scale)
            sensitivities.append(dict(lever_m=[lever_radius, 0., 0.], prior_scale=prior_scale,
                status="ASSUMED_NOT_MEASURED_SENSITIVITY_ONLY", fit=trial,
                review=validate_candidate(sessions[i].points[validation[n]], ref_val, initial, trial["candidate_transform"])))
        save(args.output / f"E2b_node{n}_sensitivity.json", sensitivities)
    stage_poses["E2b"] = constrained
    # Independent source-pair edges are validated before entering the joint objective.
    edges = []
    for a in range(len(submaps)):
        for b in range(a+1, len(submaps)):
            ia, ib = submaps[a]["session"], submaps[b]["session"]
            if min(len(fit[a]), len(fit[b]), len(validation[a]), len(validation[b])) < 30:
                edges.append(dict(source=a, target=b, accepted=False, reason="independent_fit_or_validation_coverage_insufficient"))
                continue
            initial = np.linalg.inv(constrained[b]) @ constrained[a]
            candidate = enh.multiscale_pair(sessions[ia].points[fit[a]], sessions[ib].points[fit[b]], initial)
            review = validate_candidate(sessions[ia].points[validation[a]], sessions[ib].points[validation[b]],
                                        initial, candidate["candidate_transform"])
            reverse_fit = enh.multiscale_pair(sessions[ib].points[fit[b]], sessions[ia].points[fit[a]], np.linalg.inv(initial))
            reverse = validate_candidate(sessions[ib].points[validation[b]], sessions[ia].points[validation[a]],
                                          np.linalg.inv(initial), reverse_fit["candidate_transform"])
            closure = reverse_fit["candidate_transform"] @ candidate["candidate_transform"]
            from scipy.spatial.transform import Rotation
            closure_translation = float(np.linalg.norm(closure[:3, 3]))
            closure_rotation = float(np.degrees(Rotation.from_matrix(closure[:3, :3]).magnitude()))
            observability = con.geometry_observability(sessions[ia].points[fit[a]], sessions[ib].points[fit[b]], candidate["candidate_transform"])
            reverse_observability = con.geometry_observability(sessions[ib].points[fit[b]], sessions[ia].points[fit[a]], reverse_fit["candidate_transform"])
            rank = min(observability["rank"], reverse_observability["rank"])
            # An explicit exploratory consistency envelope, not a physical accuracy claim.
            settings = con.configuration()
            consistent = (closure_translation <= settings["graph_translation_sigma_m"] and
                          closure_rotation <= settings["graph_rotation_sigma_deg"])
            lineage = {f"forward_{k}_{key}": value for k, level in enumerate(candidate.pop("lineage")) for key, value in level.items()}
            lineage.update({f"reverse_{k}_{key}": value for k, level in enumerate(reverse_fit.pop("lineage")) for key, value in level.items()})
            np.savez_compressed(args.output / f"edge_{a}_{b}_lineage.npz", source_fit_ids=fit[a], target_fit_ids=fit[b], **lineage)
            edge = dict(source=a, target=b, measurement=candidate["candidate_transform"].tolist(),
                        accepted=review["accepted"] and reverse["accepted"] and consistent and rank >= 6, forward=review, reverse=reverse,
                        geometry_rank=rank, observability=observability, reverse_observability=reverse_observability,
                        fit=candidate, reverse_fit=reverse_fit, bidirectional_cycle_consistent=consistent,
                        cycle_translation_m=closure_translation, cycle_rotation_deg=closure_rotation,
                        weight=1., weight_source="unit_weight_only_after_independent_geometry_review",
                        independent=True, source_lineage=[ia, ib], kind="GEOMETRY_CANDIDATE_NOT_LABEL_BASED_LOOP")
            edges.append(edge)
    nominal_yaws = [float(np.median(sessions[node["session"]].deskew_yaw[node["indices"]] +
                                   sessions[node["session"]].correction[node["indices"]])) for node in submaps]
    graph = con.optimize_station_graph(constrained, edges, nominal_yaws=nominal_yaws)
    graph_poses = graph["candidate_poses"]
    # Frozen development validation has veto power over the graph, including its prior objective.
    graph_reviews, graph_ok = [], bool(graph.get("accepted", False))
    for node in submaps:
        n, i = node["submap"], node["session"]
        if n == ref_id:
            continue
        review = validate_candidate(sessions[i].points[validation[n]], ref_val, constrained[n], graph_poses[n])
        graph_reviews.append(dict(node=n, **review))
        graph_ok &= review["accepted"]
    stage_poses["E3"] = graph_poses if graph_ok else constrained
    save(args.output / "graph_edges.json", edges)
    save(args.output / "graph_optimization.json", dict(optimization=graph, review=graph_reviews,
         adopted=graph_ok, rollback_reason=None if graph_ok else "graph_gate_or_validation_not_improved"))
    save(args.output / "candidates.json", records)
    save(args.output / "transforms.json", {key: value for key, value in stage_poses.items()})
    summaries = {"E1": e1_metrics}
    comparison = {"B1 common dwell": e1_map}
    for stage in ("E2a_off", "E2a", "E2b", "E3"):
        transformed = {i: np.asarray(p).copy() for i, p in baseline.items()}
        for node in submaps:
            n, i, ids = node["submap"], node["session"], node["indices"]
            transformed[i][ids] = transform_points(sessions[i].points[ids], stage_poses[stage][n])
        metrics, p = persist_variant(args.output, stage, transformed, baseline, sessions, indices, display, rois, masks)
        summaries[stage] = metrics
        if stage in ("E2a", "E3"):
            comparison[stage] = p
    previews(args.output, comparison, display)
    save(args.output / "validation.json", dict(status="EXECUTED_DEVELOPMENT_COMPARISON",
        absolute_accuracy="NOT_EVALUATED", full_slam="NOT_EVALUATED", loop_closure_used=False,
        graph_adopted=graph_ok, e1_coordinate_improvement="ZERO_BY_CONSTRUCTION",
        validation_role="DEVELOPMENT_HOLDOUT_NOT_FINAL_INDEPENDENT_ACCEPTANCE", stages=summaries))
    save(args.output / "run.json", dict(status="ready", command=[sys.executable, *sys.argv], environment=environment(),
         elapsed_seconds=time.perf_counter()-started, peak_memory_mb=peak_memory_mb(),
         memory_scope="entire offline process OS high-water RSS", graph_adopted=graph_ok,
         sources={str(path): digest(path) for path in [Path(__file__), args.r2_validation, args.baseline / "station_report.json"]}))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output")+1])
            if output.is_dir():
                (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
                save(output / "failure.json", dict(status="failed", error=repr(error), command=sys.argv))
        raise
