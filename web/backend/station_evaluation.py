"""Frozen, source-indexed diagnostics for the fixed-station experiment.

These are internal repeatability/coverage statistics, not absolute accuracy.
Evaluation indices are frozen before enhancements; none are ICP centroids.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return dict(count=len(values), median=float(np.median(values)) if len(values) else None,
                p95=float(np.quantile(values, .95)) if len(values) else None,
                rmse=float(np.sqrt(np.mean(values**2))) if len(values) else None)


def freeze_evaluation(sessions, directory, budget=24000, world_points=None, display=None):
    """Split whole time blocks AND azimuth regions, without adjacent random points."""
    if type(budget) is not int or budget < 1:
        raise ValueError("evaluation budget must be a positive integer")
    if world_points is not None:
        display = np.asarray(display, dtype=float)
        if display.shape != (4, 4) or not np.isfinite(display).all():
            raise ValueError("finite 4x4 display transform required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "evaluation_indices.npz"
    if path.exists():
        raise FileExistsError(path)
    arrays, records = {}, []
    for session in sessions:
        p, t = session.raw_points, session.time_s
        azimuth = np.arctan2(p[:, 1], p[:, 0])
        sector = np.floor((azimuth + np.pi) / (np.pi / 6)).astype(int)
        blocks = np.floor(t / 4).astype(int)
        # Reserve entire time blocks and distinct angular regions for validation.
        if world_points is None:
            val = (blocks % 3 == 2) & (sector % 3 == 2)
            fit = (blocks % 3 != 2) & (sector % 3 != 2)
        else:
            mapped = np.asarray(world_points[session.index])
            if mapped.shape != p.shape or not np.isfinite(mapped).all():
                raise ValueError("world source points must match the original observations")
            world = mapped.astype(float) @ display[:3, :3].T + display[:3, 3]
            tiles = np.floor(world[:, :2] / 20).astype(int)
            region = (tiles[:, 0] + 2*tiles[:, 1]) % 3
            boundary = np.mod(world[:, :2], 20)
            buffered = np.all((boundary >= 2) & (boundary <= 18), axis=1)
            val = (blocks % 3 == 2) & (region == 2) & buffered
            fit = (blocks % 3 != 2) & (region != 2) & buffered
        for name, mask in (("fit", fit), ("validation", val)):
            idx = np.flatnonzero(mask)
            if len(idx) > budget:
                idx = idx[np.linspace(0, len(idx)-1, budget, dtype=int)]
            arrays[f"s{session.index}_{name}"] = idx
        records.append(dict(session=session.index, name=session.name, point_count=len(p),
                            fit_count=int(fit.sum()), validation_count=int(val.sum()),
                            excluded_buffer_count=int((~(fit | val)).sum())))
    np.savez_compressed(path, **arrays)
    manifest = dict(version="station-evaluation-v1", status="FROZEN_BEFORE_ENHANCEMENTS",
                    time_block_s=4, angular_sector_deg=30, sample_budget_per_session=budget,
                    fit="time_block%3!=2 AND raw_azimuth_sector%3!=2",
                    validation="time_block%3==2 AND raw_azimuth_sector%3==2",
                    display_transform="B1 ground transform frozen for every version",
                    thresholds_m=[.1, .25, .5, 1., 2.], sessions=records,
                    structure_labels="UNREVIEWED_GEOMETRIC_CANDIDATES",
                    absolute_accuracy="NOT_EVALUATED")
    if world_points is not None:
        manifest.update(version="station-evaluation-global-structure-v2", angular_sector_deg=None,
            spatial_region="20m XY tiles in frozen B1 leveled frame; region=(tileX+2*tileY)%3",
            region_boundary_buffer_m=2,
            fit="time_block%3!=2 AND world_region!=2 AND inside buffered tile",
            validation="time_block%3==2 AND world_region==2 AND inside buffered tile",
            independence="Entire world tiles and source time blocks withheld across ALL sessions; geometric regions unreviewed")
    (directory / "evaluation_contract.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return arrays, manifest


def nearest_metrics(source, target, common_mask=None):
    if not len(source) or not len(target):
        return dict(status="NO_COMMON_COVERAGE", full_denominator=len(source))
    d, _ = cKDTree(target).query(source, workers=-1)
    close = (d > .02) & (d < 3.)
    common_mask = d < 6. if common_mask is None else common_mask
    return dict(status="DIAGNOSTIC", full_denominator=len(d), full=distribution(d),
                common_region_denominator=int(common_mask.sum()), common=distribution(d[common_mask]),
                common_region_rule="B1 nearest distance <6 m, fixed source indices; coverage support only",
                overlap={str(x): float(np.mean(d < x)) for x in (.1, .25, .5, 1., 2.)},
                original_truncated=distribution(d[close]),
                truncation_excluded_fraction=float(np.mean(~close)),
                below_0_02_fraction=float(np.mean(d <= .02)), above_3_fraction=float(np.mean(d >= 3.)))


def evaluate_sessions(points_by_session, indices, ground_transform, baseline_points=None, selected=None):
    result = dict(absolute_accuracy="NOT_EVALUATED", splits={}, coverage={}, ground={},
                  building_stand_edge_thickness=dict(status="NOT_EVALUATED",
                     reason="No independently reviewed building/stand edge ROI in source observations"))
    selected = selected or {i: np.ones(len(p), dtype=bool) for i, p in points_by_session.items()}
    for i, p in points_by_session.items():
        result["coverage"][str(i)] = dict(full_denominator=len(p), retained=int(selected[i].sum()),
                                        coverage_loss=float(np.mean(~selected[i])))
        z = p @ ground_transform[:3, :3].T + ground_transform[:3, 3]
        reference = baseline_points[i] if baseline_points is not None else p
        reference = reference @ ground_transform[:3, :3].T + ground_transform[:3, 3]
        # This fixed height slice is descriptive, not a verified ground annotation.
        mask = (np.abs(reference[:, 2]) < 1) & selected[i]
        result["ground"][str(i)] = dict(status="UNREVIEWED_FIXED_HEIGHT_SLICE",
            selection_fraction=float(mask.mean()), signed=distribution(z[mask, 2]),
            absolute=distribution(np.abs(z[mask, 2])))
    for split in ("fit", "validation"):
        sampled, original, common_ids = {}, {}, {}
        for i, p in points_by_session.items():
            ids = indices[f"s{i}_{split}"]
            common_ids[i] = ids
            sampled[i] = p[ids[selected[i][ids]]]
            original[i] = baseline_points[i][ids] if baseline_points is not None else p[ids]
        pairs = []
        for i in sampled:
            for j in sampled:
                if i == j:
                    continue
                mask = None
                if len(original[j]) and len(original[i]):
                    d, _ = cKDTree(original[j]).query(original[i], workers=-1)
                    mask = (d < 6.)[selected[i][common_ids[i]]]
                metrics = nearest_metrics(sampled[i], sampled[j], mask)
                frozen_common = int((d < 6.).sum()) if len(original[j]) and len(original[i]) else 0
                metrics.update(frozen_source_denominator=len(common_ids[i]),
                    retained_source_denominator=len(sampled[i]),
                    selection_excluded_count=len(common_ids[i])-len(sampled[i]),
                    selection_excluded_fraction=(1-len(sampled[i])/len(common_ids[i])) if len(common_ids[i]) else None,
                    frozen_B1_common_region_denominator=frozen_common,
                    retained_common_region_denominator=metrics.get("common_region_denominator", 0))
                pairs.append(dict(source=i, target=j, **metrics))
        result["splits"][split] = pairs
    return result


def freeze_structure_rois(points_by_session, indices, ground_transform, directory):
    """Freeze geometric facade candidates from FIT only; no semantic label is invented."""
    chunks = []
    for i, p in points_by_session.items():
        q = p[indices[f"s{i}_fit"]].astype(float)
        q = q @ ground_transform[:3, :3].T + ground_transform[:3, 3]
        chunks.append(q[(q[:, 2] > 2) & (q[:, 2] < 42)])
    q = np.concatenate(chunks)
    cells, inv = np.unique(np.floor(q[:, :2] / 10).astype(int), axis=0, return_inverse=True)
    candidates = []
    for k, cell in enumerate(cells):
        p = q[inv == k]
        if len(p) < 100:
            continue
        center = p.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(p-center, rowvar=False))
        normal = eigenvectors[:, 0]
        if abs(normal[2]) > .4 or eigenvalues[0] / max(eigenvalues.sum(), 1e-12) > .05:
            continue
        candidates.append(dict(minimum=[float(cell[0]*10), float(cell[1]*10), 2.],
            maximum=[float((cell[0]+1)*10), float((cell[1]+1)*10), 42.],
            normal=normal.tolist(), center=center.tolist(), fit_count=len(p),
            label="UNREVIEWED_VERTICAL_STRUCTURE_CANDIDATE"))
    candidates.sort(key=lambda item: -item["fit_count"])
    result = dict(status="GEOMETRIC_PROXY_NOT_REVIEWED_BUILDING_OR_STAND_EDGE", rois=candidates[:6],
        policy="10m XY tiles; fixed 2..42m height; FIT PCA minor/trace<.05, abs(normal.z)<.4",
        thickness="P95-P05 signed projection on fixed FIT plane normal; all variants same source ROI")
    Path(directory, "structure_rois.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def structure_thickness(points_by_session, baseline_points, indices, display, rois, selected=None):
    results = []
    for roi in rois["rois"]:
        signed, full_count = [], 0
        for i, p in points_by_session.items():
            ids = indices[f"s{i}_validation"]
            original = baseline_points[i][ids].astype(float) @ display[:3, :3].T + display[:3, 3]
            inside = np.all((original >= roi["minimum"]) & (original <= roi["maximum"]), axis=1)
            full_count += int(inside.sum())
            if selected is not None:
                inside &= selected[i][ids]
            moved = p[ids[inside]].astype(float) @ display[:3, :3].T + display[:3, 3]
            signed.extend(((moved - roi["center"]) @ roi["normal"]).tolist())
        results.append(dict(roi=roi, full_source_denominator=full_count, retained=len(signed),
            thickness_p95_p05_m=float(np.ptp(np.quantile(signed, [.05, .95]))) if signed else None,
            signed=distribution(signed)))
    return dict(status=rois["status"], candidates=results)
