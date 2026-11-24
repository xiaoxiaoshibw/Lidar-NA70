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


def freeze_evaluation(sessions, directory, budget=24000):
    """Split whole time blocks AND azimuth regions, without adjacent random points."""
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
        val = (blocks % 3 == 2) & (sector % 3 == 2)
        fit = (blocks % 3 != 2) & (sector % 3 != 2)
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
        # This fixed height slice is descriptive, not a verified ground annotation.
        mask = (np.abs(z[:, 2]) < 1) & selected[i]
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
                pairs.append(dict(source=i, target=j, **metrics))
        result["splits"][split] = pairs
    return result
