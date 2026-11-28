"""Strict 12-fold LOSO trainer & OOD-calibrated exporter for 38-D `fg_gbdt_v2.npz` (H2).

Discipline:
  * Strict 12-fold Leave-One-Session-Out CV (NEVER splits frames of one session across train/val).
  * In-fold synthetic OOD non-human dynamic negatives (large vehicle-like boxes, small hovering
    balls/drones, flat elongated bars) are generated from real 3D point clouds via
    `extract_batch_cluster_features_38d` STRICTLY inside training folds so OOD moving bodies
    calibrate to `clutter_noise` / high entropy -> honest `UNKNOWN_MOVING` at runtime.
  * Post-hoc temperature scaling fitted strictly on held-out OOF real-PCAP logits.
  * Preserves `fg_gbdt_v1.npz` untouched for strict A/B ablation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "na70_core")]

from na70_core.semantics import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    FEATURE_NAMES_38D,
    FG_CLASS_NAMES,
    FG_CLASS_TO_ID,
    GBDTTrainConfig,
    PureNumpyGBDT,
    compute_ece_and_nll,
    compute_multiclass_metrics,
    extract_batch_cluster_features_38d,
)
from na70_core.semantics.human_3d import compute_3d_human_morphology  # noqa: E402


def _synthesize_ood_non_human_features_38d(n_per_type: int = 90, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Generate physically consistent 38-D features of non-human OOD dynamic bodies strictly for train folds."""
    rng = np.random.default_rng(seed)
    items: list[dict] = []

    def _add_box(size_xyz: tuple[float, float, float], z_center: float, speed: float, n_pts: int) -> None:
        dx, dy, dz = size_xyz
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        cx, cy = rng.uniform(18.0, 55.0), rng.uniform(-15.0, 15.0)
        vx, vy = speed * c, speed * s
        times = np.sort(rng.uniform(0.0, 0.45, size=n_pts))
        fids = np.floor(times / 0.1).astype(np.int64)
        lx = rng.uniform(-0.5 * dx, 0.5 * dx, size=n_pts)
        ly = rng.uniform(-0.5 * dy, 0.5 * dy, size=n_pts)
        lz = np.clip(z_center + rng.uniform(-0.5 * dz, 0.5 * dz, size=n_pts), 0.15, 4.0)
        # Rotate & translate body points (strictly SE(2) randomized)
        rx = cx + lx * c - ly * s + vx * (times - times.max())
        ry = cy + lx * s + ly * c + vy * (times - times.max())
        pts = np.column_stack([rx, ry, lz]).astype(np.float64)
        inorm = np.clip(rng.normal(1.2, 0.35, size=n_pts), 0.2, 4.0).astype(np.float32)
        # Compute morphology on deskewed body (aligned micro-cloud)
        pts_dsk = pts.copy()
        pts_dsk[:, 0] -= vx * (times - times.max())
        pts_dsk[:, 1] -= vy * (times - times.max())
        morph = compute_3d_human_morphology(
            pts_dsk[:, :2], pts_dsk[:, 2], pts_dsk.mean(axis=0),
            vel_lvl_xy=np.array([vx, vy], dtype=np.float64),
        )
        items.append({
            "xyz": pts_dsk,
            "dynamics_xyz": pts,
            "dynamics_times_s": times,
            "intensity_norm": inorm,
            "point_times_s": times,
            "frame_ids": fids,
            "window_frames": 5,
            "bg_adjacent_ratio": float(rng.uniform(0.0, 0.12)),
            "nearby_upright_count": 0,
            "est_speed_mps": float(speed),
            "morphology_3d": {
                "body_height_robust_m": morph.body_height_robust_m,
                "peak_human_height_m": morph.body_height_robust_m,
                "ground_contact_ratio": morph.ground_contact_ratio,
                "vertical_profile_4bin": morph.vertical_profile_4bin,
                "length_m": morph.length_m,
                "width_m": morph.width_m,
                "accumulated_3d_points": morph.accumulated_3d_points,
            },
        })

    # Type 1: Large moving vehicles / carts (2.8-4.8 x 1.5-2.2 x 1.2-2.0 m)
    for _ in range(n_per_type):
        L = rng.uniform(2.8, 4.8)
        W = rng.uniform(1.5, 2.2)
        H = rng.uniform(1.2, 2.0)
        _add_box((L, W, H), 0.30 + 0.5 * H, rng.uniform(1.5, 7.5), int(rng.integers(45, 110)))

    # Type 2: Small hovering balls / drones (0.25-0.46 m at z = 1.55-2.60 m, zero ground contact)
    for _ in range(n_per_type):
        d = rng.uniform(0.25, 0.46)
        _add_box((d, d, d), rng.uniform(1.65, 2.55), rng.uniform(1.5, 7.5), int(rng.integers(14, 36)))

    # Type 3: Flat elongated moving bars / boards (2.5-4.2 x 0.32-0.55 x 0.30-0.55 m)
    for _ in range(n_per_type):
        L = rng.uniform(2.5, 4.2)
        W = rng.uniform(0.32, 0.55)
        H = rng.uniform(0.30, 0.55)
        _add_box((L, W, H), rng.uniform(0.60, 1.35), rng.uniform(1.2, 5.5), int(rng.integers(24, 65)))

    X_ood = extract_batch_cluster_features_38d(items, window_frames=5)
    y_ood = np.full(len(items), FG_CLASS_TO_ID["clutter_noise"], dtype=np.int64)
    return X_ood, y_ood


def _augment_train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    *,
    min_per_class: int = 120,
    ood_per_type: int = 90,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded minority jitter + OOD non-human negatives STRICTLY inside training folds."""
    rng = np.random.default_rng(seed)
    xs = [X_tr]
    ys = [y_tr]
    feat_std = np.std(X_tr, axis=0)
    feat_std = np.where(feat_std > 1e-6, feat_std, 0.01)
    for c in range(n_classes):
        idx = np.flatnonzero(y_tr == c)
        if 0 < idx.size < min_per_class:
            need = min_per_class - idx.size
            pick = rng.choice(idx, size=need, replace=True)
            noise = rng.normal(0.0, 0.04, size=(need, X_tr.shape[1])) * feat_std[None, :]
            x_aug = (X_tr[pick] + noise).astype(np.float32)
            x_aug[:, 0:12] = np.clip(x_aug[:, 0:12], 0.0, 1.0)
            x_aug[:, 24] = np.clip(x_aug[:, 24], 0.0, 1.0)
            x_aug[:, 25] = np.clip(x_aug[:, 25], 0.0, 1.0)
            x_aug[:, 27] = np.clip(x_aug[:, 27], 0.0, 1.0)
            x_aug[:, 33:38] = np.clip(x_aug[:, 33:38], 0.0, 1.0)
            xs.append(x_aug)
            ys.append(np.full(need, c, dtype=np.int64))
    if ood_per_type > 0:
        X_ood, y_ood = _synthesize_ood_non_human_features_38d(n_per_type=ood_per_type, seed=seed + 999)
        xs.append(X_ood)
        ys.append(y_ood)
    return np.vstack(xs), np.concatenate(ys)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-npz",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/datasets/fg_human_38d_v2_dataset.npz",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=DEFAULT_MODELS_DIR / "fg_gbdt_v2.npz",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/gbdt_v2_loso",
    )
    args = parser.parse_args(argv)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    d = np.load(args.dataset_npz, allow_pickle=False)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    session_ids = d["session_ids"]
    k = len(FG_CLASS_NAMES)
    n = len(y)
    unique_sessions = sorted(set(session_ids.tolist()))

    train_cfg = GBDTTrainConfig(
        n_estimators=36,
        max_depth=4,
        learning_rate=0.14,
        reg_lambda=2.0,
        min_child_hess=0.08,
        min_gain=1e-3,
        max_bins=28,
        subsample=0.85,
        colsample=0.82,
        seed=2026,
    )

    oof_logits = np.zeros((n, k), dtype=np.float64)
    oof_probs_raw = np.zeros((n, k), dtype=np.float64)
    oof_preds = np.zeros(n, dtype=np.int64)
    fold_summaries: list[dict] = []

    print(f"[H2-TRAIN] Strict {len(unique_sessions)}-fold LOSO on {n} 38-D samples ({k} classes)...", flush=True)
    for fi, holdout_s in enumerate(unique_sessions):
        val_m = (session_ids == holdout_s)
        tr_m = ~val_m
        X_tr_u, y_tr_u = _augment_train_fold(X[tr_m], y[tr_m], k, min_per_class=120, ood_per_type=90, seed=100 + fi)
        m_f = PureNumpyGBDT(
            class_names=FG_CLASS_NAMES,
            feature_names=FEATURE_NAMES_38D,
            n_estimators=train_cfg.n_estimators,
            max_depth=train_cfg.max_depth,
            learning_rate=train_cfg.learning_rate,
            reg_lambda=train_cfg.reg_lambda,
            min_child_hess=train_cfg.min_child_hess,
            min_gain=train_cfg.min_gain,
            max_bins=train_cfg.max_bins,
            subsample=train_cfg.subsample,
            colsample=train_cfg.colsample,
            seed=train_cfg.seed + fi,
        ).fit(X_tr_u, y_tr_u, class_balanced=True)
        logits_va = m_f.predict_logits(X[val_m])
        probs_va = m_f.predict_proba(X[val_m])
        preds_va = np.argmax(probs_va, axis=1)
        oof_logits[val_m] = logits_va
        oof_probs_raw[val_m] = probs_va
        oof_preds[val_m] = preds_va

        fm = compute_multiclass_metrics(y[val_m], preds_va, FG_CLASS_NAMES)
        present_f1 = float(np.mean([fm["per_class"][c]["f1"] for c in FG_CLASS_NAMES if fm["per_class"][c]["support"] > 0]))
        fold_summaries.append({
            "holdout_session": str(holdout_s),
            "n_val": int(np.count_nonzero(val_m)),
            "accuracy": fm["accuracy"],
            "present_macro_f1": round(present_f1, 4),
            "ped_f1": fm["per_class"]["pedestrian_runner"]["f1"],
        })
        print(
            f"  fold {fi+1:2d}/{len(unique_sessions)} holdout={str(holdout_s):22s} "
            f"n={int(np.count_nonzero(val_m)):4d} acc={fm['accuracy']:.3f} ped_f1={fm['per_class']['pedestrian_runner']['f1']:.3f}",
            flush=True,
        )

    # Temperature scaling strictly on held-out real-PCAP OOF logits
    def _nll(temp: float) -> float:
        sc = oof_logits / max(float(temp), 0.1)
        z = sc - sc.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y], 1e-12, 1.0))))

    opt = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    oof_temp = float(opt.x) if opt.success else 1.0
    sc_oof = oof_logits / oof_temp
    z_cal = sc_oof - sc_oof.max(axis=1, keepdims=True)
    e_cal = np.exp(z_cal)
    oof_probs_cal = e_cal / np.maximum(e_cal.sum(axis=1, keepdims=True), 1e-12)

    cal_before = compute_ece_and_nll(y, oof_probs_raw)
    cal_after = compute_ece_and_nll(y, oof_probs_cal)
    gbdt_metrics = compute_multiclass_metrics(y, oof_preds, FG_CLASS_NAMES)

    # Specifically inspect OOF recall on sparse pedestrian_runner ticks (v_thick < 0.72 m!)
    ped_id = FG_CLASS_TO_ID["pedestrian_runner"]
    hol_id = FG_CLASS_TO_ID["wire_holder"]
    sparse_ped_m = (y == ped_id) & (X[:, 21] < 0.72)
    sparse_ped_human_rec = (
        float(np.mean((oof_preds[sparse_ped_m] == ped_id) | (oof_preds[sparse_ped_m] == hol_id)))
        if np.any(sparse_ped_m) else 0.0
    )

    print(
        f"\n[H2-TRAIN] 12-Fold LOSO OOF: acc={gbdt_metrics['accuracy']:.4f} macro_f1={gbdt_metrics['macro_f1']:.4f} | "
        f"ped_F1={gbdt_metrics['per_class']['pedestrian_runner']['f1']:.4f} | "
        f"sparse_ped(dz<0.72m)_human_recall={sparse_ped_human_rec:.4f} (n={int(np.count_nonzero(sparse_ped_m))}) | "
        f"T*={oof_temp:.3f} ECE={cal_before['ece']:.4f}->{cal_after['ece']:.4f}",
        flush=True,
    )

    # Train final v2 model on all 12 sessions + OOD negatives with OOF-calibrated temperature
    X_all, y_all = _augment_train_fold(X, y, k, min_per_class=120, ood_per_type=110, seed=777)
    final_model = PureNumpyGBDT(
        class_names=FG_CLASS_NAMES,
        feature_names=FEATURE_NAMES_38D,
        n_estimators=train_cfg.n_estimators,
        max_depth=train_cfg.max_depth,
        learning_rate=train_cfg.learning_rate,
        reg_lambda=train_cfg.reg_lambda,
        min_child_hess=train_cfg.min_child_hess,
        min_gain=train_cfg.min_gain,
        max_bins=train_cfg.max_bins,
        subsample=train_cfg.subsample,
        colsample=train_cfg.colsample,
        seed=train_cfg.seed,
    ).fit(X_all, y_all, class_balanced=True)
    final_model.temperature = oof_temp

    # Independent held-out OOD non-human sanity check (fresh seed=8888, never seen in training!)
    X_ood_val, _ = _synthesize_ood_non_human_features_38d(n_per_type=60, seed=8888)
    p_ood = final_model.predict_proba(X_ood_val)
    ood_human_prob = p_ood[:, ped_id] + p_ood[:, hol_id]
    ood_rejected_rate = float(np.mean(ood_human_prob < 0.45))
    print(f"[H2-TRAIN] Held-out OOD non-human rejection rate (p_human < 0.45): {ood_rejected_rate:.4f} (max p_human={float(ood_human_prob.max()):.3f})", flush=True)

    # Benchmark CPU batch=40 latency
    bench = X[:min(40, len(X))]
    if len(bench) < 40:
        bench = np.resize(bench, (40, X.shape[1])).astype(np.float32)
    for _ in range(5):
        final_model.predict_proba(bench)
    tms = []
    for _ in range(100):
        ts0 = time.perf_counter()
        final_model.predict_proba(bench)
        tms.append((time.perf_counter() - ts0) * 1000.0)
    infer_bench = {
        "batch_size": 40,
        "p50_ms": round(float(np.percentile(tms, 50)), 4),
        "p95_ms": round(float(np.percentile(tms, 95)), 4),
    }

    extra_meta = {
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "feature_schema": "FEATURE_NAMES_38D",
        "strip_holder_shortcut": True,
        "loso_folds": len(unique_sessions),
        "loso_accuracy": gbdt_metrics["accuracy"],
        "loso_macro_f1": gbdt_metrics["macro_f1"],
        "loso_ped_f1": gbdt_metrics["per_class"]["pedestrian_runner"]["f1"],
        "sparse_ped_human_recall": round(sparse_ped_human_rec, 4),
        "ood_val_rejected_rate": round(ood_rejected_rate, 4),
        "oof_temperature": round(oof_temp, 4),
    }
    saved_meta = final_model.save(args.out_model, extra_meta=extra_meta)

    report = {
        "schema_version": "na70-human-gbdt-v2-loso-report",
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "model_path": str(args.out_model),
        "model_sha256": saved_meta.get("model_sha256"),
        "model_bytes": int(args.out_model.stat().st_size),
        "n_samples": int(n),
        "n_features": int(X.shape[1]),
        "gbdt_loso_metrics": gbdt_metrics,
        "sparse_ped_dz_lt_072_human_recall": round(sparse_ped_human_rec, 4),
        "ood_synthetic_non_human_rejection_rate": round(ood_rejected_rate, 4),
        "calibration": {"oof_temperature": round(oof_temp, 4), "before": cal_before, "after": cal_after},
        "inference_cpu_benchmark": infer_bench,
        "per_fold_summaries": fold_summaries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rep_path = args.report_dir / "loso_gbdt_v2_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Exported {args.out_model} ({report['model_bytes']} B, batch40 P95={infer_bench['p95_ms']}ms) & report -> {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
