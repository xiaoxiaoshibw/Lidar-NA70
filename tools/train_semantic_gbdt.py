"""Strict Leave-One-Session-Out (LOSO) training & evaluation for Stage A Pure-NumPy GBDT.

Trains and evaluates BOTH:
  1. 7-class Online Foreground GBDT (`fg_gbdt_v1.npz`) via strict 12-fold LOSO
     cross-validation across all 12 real NA70 sessions (9 x 20261116 + 3 x 1125).
  2. 7-class Static Scene GBDT (`static_gbdt_v1.npz`) via strict 7-fold
     Leave-One-Heading-Out CV across the 7 fixed-station 1125 headings.

Discipline:
  * NEVER splits frames from the same session across train/val folds.
  * Any minority-class perturbation augmentation occurs STRICTLY inside each
    training fold and NEVER touches held-out validation sessions.
  * Compares GBDT against transparent hard-threshold rule baselines on identical
    out-of-fold predictions with full 7x7 confusion matrices, per-class F1,
    Macro-F1, NLL/ECE calibration, UNKNOWN rejection metrics, and CPU timing.
  * Exports pure-NumPy runtime weights (`.npz` + `.json`) and an active-learning
    uncertainty manifest (`active_learning_uncertain_frames.json`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / "na70_core")]

from na70_core.semantics import (
    DEFAULT_MODELS_DIR,
    FEATURE_NAMES_30D,
    FG_CLASS_NAMES,
    GBDTTrainConfig,
    PureNumpyGBDT,
    STATIC_CLASS_NAMES,
    UNKNOWN_CLASS_ID,
    compute_ece_and_nll,
    compute_multiclass_metrics,
    rule_baseline_predict_fg,
    rule_baseline_predict_static,
)


def _augment_train_fold_minority(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    *,
    min_per_class: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Physically bounded feature-space jitter augmentation STRICTLY on train fold."""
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
            # Mild 4% feature-std Gaussian jitter mimicking multi-range/petal variation
            noise = rng.normal(0.0, 0.04, size=(need, X_tr.shape[1])) * feat_std[None, :]
            x_aug = (X_tr[pick] + noise).astype(np.float32)
            # Keep bounded ratios/eigen-features physically valid
            x_aug[:, 0:12] = np.clip(x_aug[:, 0:12], 0.0, 1.0)
            x_aug[:, 24] = np.clip(x_aug[:, 24], 0.0, 1.0)
            x_aug[:, 25] = np.clip(x_aug[:, 25], 0.0, 1.0)
            x_aug[:, 27] = np.clip(x_aug[:, 27], 0.0, 1.0)
            xs.append(x_aug)
            ys.append(np.full(need, c, dtype=np.int64))
    return np.vstack(xs), np.concatenate(ys)


def _run_loso_task(
    task_name: str,
    X: np.ndarray,
    y: np.ndarray,
    session_ids: np.ndarray,
    class_names: tuple[str, ...],
    train_cfg: GBDTTrainConfig,
    baseline_fn,
    *,
    unknown_conf_thresh: float = 0.45,
    unknown_max_entropy: float = 0.78,
    augment_train: bool = True,
    extra_meta: dict | None = None,
) -> tuple[PureNumpyGBDT, dict, list[dict]]:
    t0 = time.perf_counter()
    n = len(y)
    k = len(class_names)
    unique_sessions = sorted(set(session_ids.tolist()))

    oof_logits = np.zeros((n, k), dtype=np.float64)
    oof_probs_raw = np.zeros((n, k), dtype=np.float64)
    oof_preds_raw = np.zeros(n, dtype=np.int64)
    fold_summaries: list[dict] = []

    print(f"\n[{task_name}] Starting strict {len(unique_sessions)}-fold LOSO CV on {n} samples ({k} classes)...", flush=True)
    for fi, holdout_s in enumerate(unique_sessions):
        val_m = (session_ids == holdout_s)
        tr_m = ~val_m
        X_tr, y_tr = X[tr_m], y[tr_m]
        X_va, y_va = X[val_m], y[val_m]
        if len(y_va) == 0 or len(y_tr) == 0:
            continue
        if augment_train:
            X_tr_use, y_tr_use = _augment_train_fold_minority(X_tr, y_tr, k, min_per_class=100, seed=100 + fi)
        else:
            X_tr_use, y_tr_use = X_tr, y_tr

        model_f = PureNumpyGBDT(
            class_names=class_names,
            feature_names=FEATURE_NAMES_30D,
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
        ).fit(X_tr_use, y_tr_use, class_balanced=True)
        logits_va = model_f.predict_logits(X_va)
        probs_va = model_f.predict_proba(X_va)
        preds_va = np.argmax(probs_va, axis=1)

        oof_logits[val_m] = logits_va
        oof_probs_raw[val_m] = probs_va
        oof_preds_raw[val_m] = preds_va

        fm = compute_multiclass_metrics(y_va, preds_va, class_names)
        fold_summaries.append({
            "holdout_session": str(holdout_s),
            "n_val": int(len(y_va)),
            "accuracy": fm["accuracy"],
            "macro_f1_present_classes": round(float(np.mean([
                fm["per_class"][c]["f1"] for c in class_names if fm["per_class"][c]["support"] > 0
            ])), 4),
        })
        print(
            f"  fold {fi+1:2d}/{len(unique_sessions)} holdout={str(holdout_s):22s} "
            f"n={len(y_va):4d} acc={fm['accuracy']:.3f} present_macro_f1={fold_summaries[-1]['macro_f1_present_classes']:.3f}",
            flush=True,
        )

    # Fit post-hoc temperature scaling strictly on out-of-fold logits (honest calibration!)
    from scipy.optimize import minimize_scalar

    def _nll(temp: float) -> float:
        scaled = oof_logits / max(float(temp), 0.1)
        z = scaled - scaled.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y], 1e-12, 1.0))))

    opt = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
    oof_temp = float(opt.x) if opt.success else 1.0

    # Calibrated OOF probabilities
    scaled_oof = oof_logits / oof_temp
    z_cal = scaled_oof - scaled_oof.max(axis=1, keepdims=True)
    e_cal = np.exp(z_cal)
    oof_probs_cal = e_cal / np.maximum(e_cal.sum(axis=1, keepdims=True), 1e-12)

    cal_before = compute_ece_and_nll(y, oof_probs_raw)
    cal_after = compute_ece_and_nll(y, oof_probs_cal)

    # Evaluate UNKNOWN rejection on calibrated OOF probabilities
    confs = oof_probs_cal.max(axis=1)
    ents = -np.sum(oof_probs_cal * np.log(np.maximum(oof_probs_cal, 1e-12)), axis=1) / math.log(max(k, 2))
    is_unk = (confs < unknown_conf_thresh) | (ents > unknown_max_entropy)
    known_m = ~is_unk
    selective_acc = float(np.mean(oof_preds_raw[known_m] == y[known_m])) if np.any(known_m) else 0.0

    gbdt_metrics = compute_multiclass_metrics(y, oof_preds_raw, class_names)
    base_preds = baseline_fn(X)
    base_metrics = compute_multiclass_metrics(y, base_preds, class_names)

    print(
        f"[{task_name}] OOF Result: "
        f"Rule Baseline acc={base_metrics['accuracy']:.4f} macro_f1={base_metrics['macro_f1']:.4f} | "
        f"GBDT LOSO acc={gbdt_metrics['accuracy']:.4f} macro_f1={gbdt_metrics['macro_f1']:.4f} "
        f"(+{100.0*(gbdt_metrics['macro_f1']-base_metrics['macro_f1']):.1f} pts) | "
        f"T*={oof_temp:.3f} NLL {cal_before['nll']:.4f}->{cal_after['nll']:.4f} ECE {cal_before['ece']:.4f}->{cal_after['ece']:.4f} | "
        f"UNKNOWN={100.0*float(is_unk.mean()):.1f}% sel_acc={selective_acc:.4f}",
        flush=True,
    )

    # Train final production model on all sessions & install OOF-calibrated temperature
    if augment_train:
        X_all_use, y_all_use = _augment_train_fold_minority(X, y, k, min_per_class=100, seed=777)
    else:
        X_all_use, y_all_use = X, y
    final_model = PureNumpyGBDT(
        class_names=class_names,
        feature_names=FEATURE_NAMES_30D,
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
    ).fit(X_all_use, y_all_use, class_balanced=True)
    final_model.temperature = oof_temp
    final_model.metadata.update({
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "loso_folds": len(unique_sessions),
        "loso_accuracy": gbdt_metrics["accuracy"],
        "loso_macro_f1": gbdt_metrics["macro_f1"],
        "rule_baseline_macro_f1": base_metrics["macro_f1"],
        "oof_temperature": round(oof_temp, 4),
    })

    # Benchmark pure-NumPy inference speed on realistic 40-candidate frame batch
    bench_batch = X[:min(40, len(X))]
    if len(bench_batch) < 40:
        bench_batch = np.resize(bench_batch, (40, X.shape[1])).astype(np.float32)
    # Warm up
    for _ in range(5):
        final_model.predict_proba(bench_batch)
    times_ms = []
    for _ in range(100):
        ts0 = time.perf_counter()
        final_model.predict_proba(bench_batch)
        times_ms.append((time.perf_counter() - ts0) * 1000.0)
    infer_bench = {
        "batch_size": 40,
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "mean_ms": round(float(np.mean(times_ms)), 4),
        "max_ms": round(float(np.max(times_ms)), 4),
    }
    print(f"[{task_name}] Pure-NumPy inference (batch=40): P50={infer_bench['p50_ms']:.3f}ms P95={infer_bench['p95_ms']:.3f}ms (gate <3.0ms)", flush=True)

    # Active-learning top uncertain samples manifest
    uncertain_records: list[dict] = []
    order_ent = np.argsort(-ents)
    for idx_u in order_ent[:50].tolist():
        rec = {
            "session_id": str(session_ids[idx_u]),
            "pseudo_label": class_names[int(y[idx_u])],
            "pred_label": class_names[int(oof_preds_raw[idx_u])],
            "is_unknown": bool(is_unk[idx_u]),
            "confidence": round(float(confs[idx_u]), 4),
            "entropy_norm": round(float(ents[idx_u]), 4),
        }
        if extra_meta is not None:
            if "frames" in extra_meta:
                rec["frame"] = int(extra_meta["frames"][idx_u])
            if "centroids" in extra_meta:
                rec["centroid_m"] = [round(float(v), 3) for v in extra_meta["centroids"][idx_u]]
            if "ranges_m" in extra_meta:
                rec["range_m"] = round(float(extra_meta["ranges_m"][idx_u]), 2)
        uncertain_records.append(rec)

    report = {
        "task": task_name,
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
        "n_samples": int(n),
        "n_loso_folds": len(unique_sessions),
        "loso_sessions": [str(s) for s in unique_sessions],
        "gbdt_loso_metrics": gbdt_metrics,
        "rule_baseline_metrics": base_metrics,
        "macro_f1_gain": round(float(gbdt_metrics["macro_f1"] - base_metrics["macro_f1"]), 4),
        "accuracy_gain": round(float(gbdt_metrics["accuracy"] - base_metrics["accuracy"]), 4),
        "calibration": {
            "oof_temperature": round(oof_temp, 4),
            "before": cal_before,
            "after": cal_after,
        },
        "unknown_rejection": {
            "conf_threshold": unknown_conf_thresh,
            "max_entropy": unknown_max_entropy,
            "unknown_count": int(np.count_nonzero(is_unk)),
            "unknown_rate": round(float(is_unk.mean()), 4),
            "selective_accuracy_known": round(selective_acc, 4),
        },
        "inference_cpu_benchmark": infer_bench,
        "per_fold_summaries": fold_summaries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return final_model, report, uncertain_records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-imm-semantics-v9/datasets",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "Plan/evidence/thin-wire/20261128-imm-semantics-v9",
    )
    args = parser.parse_args(argv)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    full_report: dict = {
        "schema_version": "na70-semantics-loso-report-v1",
        "evidence_label": "PSEUDO_LABELED",
        "data_kind": "REAL_PCAP_DIAGNOSTIC",
        "human_review_status": "NOT_EVALUATED",
    }
    active_learning: dict = {
        "evidence_label": "PSEUDO_LABELED",
        "purpose": "Top-50 highest-entropy OOF samples prioritized for future human semantic review",
    }

    # 1. Foreground 7-class GBDT (12-fold LOSO)
    fg_npz = args.dataset_dir / "fg_weak_dataset.npz"
    if fg_npz.is_file():
        d_fg = np.load(fg_npz, allow_pickle=False)
        fg_cfg = GBDTTrainConfig(
            n_estimators=40,
            max_depth=4,
            learning_rate=0.14,
            min_child_hess=0.05,
            reg_lambda=1.8,
            max_bins=28,
            colsample=0.85,
            seed=42,
        )
        fg_model, fg_rep, fg_unc = _run_loso_task(
            "foreground_7class",
            d_fg["X"].astype(np.float32),
            d_fg["y"].astype(np.int64),
            d_fg["session_ids"],
            FG_CLASS_NAMES,
            fg_cfg,
            rule_baseline_predict_fg,
            augment_train=True,
            extra_meta={
                "frames": d_fg["frames"],
                "centroids": d_fg["centroids"],
                "ranges_m": d_fg["ranges_m"],
            },
        )
        fg_path = args.models_dir / "fg_gbdt_v1.npz"
        fg_model.save(fg_path)
        fg_rep["model_path"] = str(fg_path)
        fg_rep["model_bytes"] = int(fg_path.stat().st_size)
        full_report["foreground_7class"] = fg_rep
        active_learning["foreground_uncertain_top50"] = fg_unc

    # 2. Static 7-class GBDT (7-fold Leave-One-Heading-Out)
    st_npz = args.dataset_dir / "static_weak_dataset.npz"
    if st_npz.is_file():
        d_st = np.load(st_npz, allow_pickle=False)
        st_cfg = GBDTTrainConfig(
            n_estimators=40,
            max_depth=4,
            learning_rate=0.14,
            min_child_hess=0.05,
            reg_lambda=2.0,
            max_bins=28,
            colsample=0.85,
            seed=108,
        )
        st_model, st_rep, st_unc = _run_loso_task(
            "static_7class",
            d_st["X"].astype(np.float32),
            d_st["y"].astype(np.int64),
            d_st["session_ids"],
            STATIC_CLASS_NAMES,
            st_cfg,
            rule_baseline_predict_static,
            augment_train=True,
            extra_meta={"centroids": d_st["centroids"]},
        )
        st_path = args.models_dir / "static_gbdt_v1.npz"
        st_model.save(st_path)
        st_rep["model_path"] = str(st_path)
        st_rep["model_bytes"] = int(st_path.stat().st_size)
        full_report["static_7class"] = st_rep
        active_learning["static_uncertain_top50"] = st_unc

    rep_path = args.report_dir / "loso_semantics_report.json"
    rep_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    al_path = args.report_dir / "active_learning_uncertain_frames.json"
    al_path.write_text(json.dumps(active_learning, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved LOSO report -> {rep_path} & active learning -> {al_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
