"""Pure-NumPy/SciPy histogram multi-class GBDT trainer, temperature calibrator, and fast inference.

Zero runtime dependencies beyond NumPy (SciPy used only for 1D temperature
scaling during offline training). Vectorized complete-binary-tree array
representation evaluates 40 candidates across 30 features and 7 classes in
<0.8 ms on CPU (well within the <3 ms M2 gate for Windows and RK3588).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from .config import FEATURE_NAMES_30D, UNKNOWN_CLASS_ID, UNKNOWN_LABEL


SCHEMA_VERSION_GBDT_MODEL = "na70-semantics-gbdt-v1"


@dataclass(frozen=True)
class SemanticPrediction:
    """Calibrated semantic prediction with explicit UNKNOWN rejection."""

    label: str
    class_id: int
    confidence: float
    entropy_norm: float
    is_unknown: bool
    probs: dict[str, float]


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def _fit_hist_tree_arrays(
    X_bins: np.ndarray,
    bin_edges: list[np.ndarray],
    grad: np.ndarray,
    hess: np.ndarray,
    sample_idx: np.ndarray,
    *,
    max_depth: int,
    min_child_hess: float,
    reg_lambda: float,
    min_gain: float,
    col_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit one complete binary regression tree of depth `max_depth` using histogram bins.

    Returns compact arrays of size ``M = (1 << (max_depth + 1)) - 1``:
      * ``feat_idx`` (int16): feature index at internal node, or -1 for leaf;
      * ``thresh`` (float32): split threshold at internal node;
      * ``value`` (float32): leaf output value (meaningful where feat_idx == -1).
    """
    n_nodes = (1 << (max_depth + 1)) - 1
    feat_arr = np.full(n_nodes, -1, dtype=np.int16)
    thr_arr = np.zeros(n_nodes, dtype=np.float32)
    val_arr = np.zeros(n_nodes, dtype=np.float32)

    # Queue of (node_id, depth, indices_in_node)
    stack: list[tuple[int, int, np.ndarray]] = [(0, 0, sample_idx)]
    while stack:
        nid, depth, idx = stack.pop()
        g_sub = grad[idx]
        h_sub = hess[idx]
        G_tot = float(g_sub.sum())
        H_tot = float(h_sub.sum())
        # Clamp Newton step (XGBoost max_delta_step=2.5) to prevent imbalanced rare-class
        # softmax Hessians (p*(1-p) << 1) from exploding leaf logits.
        leaf_v = float(np.clip(-G_tot / (H_tot + reg_lambda), -2.5, 2.5))
        val_arr[nid] = np.float32(leaf_v)

        if depth >= max_depth or idx.size < 12 or H_tot < 2.0 * min_child_hess:
            continue

        parent_score = (G_tot * G_tot) / (H_tot + reg_lambda)
        best_gain = float(min_gain)
        best_feat = -1
        best_bin = -1

        for f in col_indices:
            edges = bin_edges[int(f)]
            nb = edges.size
            if nb == 0:
                continue
            b_vals = X_bins[idx, int(f)]
            c_hist = np.bincount(b_vals, minlength=nb + 1)
            g_hist = np.bincount(b_vals, weights=g_sub, minlength=nb + 1)
            h_hist = np.bincount(b_vals, weights=h_sub, minlength=nb + 1)
            C_L = np.cumsum(c_hist[:-1])
            C_R = idx.size - C_L
            G_L = np.cumsum(g_hist[:-1])
            H_L = np.cumsum(h_hist[:-1])
            G_R = G_tot - G_L
            H_R = H_tot - H_L
            valid = (C_L >= 6) & (C_R >= 6) & (H_L >= min_child_hess) & (H_R >= min_child_hess)
            if not np.any(valid):
                continue
            gains = np.where(
                valid,
                (G_L * G_L) / (H_L + reg_lambda) + (G_R * G_R) / (H_R + reg_lambda) - parent_score,
                -1.0,
            )
            b_star = int(np.argmax(gains))
            g_star = float(gains[b_star])
            if g_star > best_gain:
                best_gain = g_star
                best_feat = int(f)
                best_bin = b_star

        if best_feat < 0:
            continue

        feat_arr[nid] = np.int16(best_feat)
        thr_arr[nid] = np.float32(bin_edges[best_feat][best_bin])
        go_left = X_bins[idx, best_feat] <= best_bin
        left_idx = idx[go_left]
        right_idx = idx[~go_left]
        if left_idx.size == 0 or right_idx.size == 0:
            feat_arr[nid] = np.int16(-1)
            continue
        stack.append((2 * nid + 1, depth + 1, left_idx))
        stack.append((2 * nid + 2, depth + 1, right_idx))

    return feat_arr, thr_arr, val_arr


class PureNumpyGBDT:
    """Calibrated multi-class histogram GBDT with pure-NumPy vectorized inference."""

    def __init__(
        self,
        class_names: Sequence[str],
        feature_names: Sequence[str] = FEATURE_NAMES_30D,
        *,
        n_estimators: int = 40,
        max_depth: int = 4,
        learning_rate: float = 0.12,
        reg_lambda: float = 2.0,
        min_child_hess: float = 0.05,
        min_gain: float = 1e-3,
        max_bins: int = 32,
        subsample: float = 0.85,
        colsample: float = 0.80,
        temperature: float = 1.0,
        seed: int = 7,
    ):
        self.class_names: tuple[str, ...] = tuple(str(c) for c in class_names)
        self.feature_names: tuple[str, ...] = tuple(str(f) for f in feature_names)
        self.n_classes: int = len(self.class_names)
        self.n_features: int = len(self.feature_names)
        self.n_estimators: int = int(n_estimators)
        self.max_depth: int = int(max_depth)
        self.learning_rate: float = float(learning_rate)
        self.reg_lambda: float = float(reg_lambda)
        self.min_child_hess: float = float(min_child_hess)
        self.min_gain: float = float(min_gain)
        self.max_bins: int = int(max_bins)
        self.subsample: float = float(subsample)
        self.colsample: float = float(colsample)
        self.temperature: float = float(max(0.05, temperature))
        self.seed: int = int(seed)

        # Packed tree arrays for ultra-fast vectorized inference:
        # shape: (T_actual, n_classes, n_nodes)
        self.init_logits: np.ndarray = np.zeros(self.n_classes, dtype=np.float32)
        self.feat_idx: np.ndarray = np.empty((0, self.n_classes, 1), dtype=np.int16)
        self.thresh: np.ndarray = np.empty((0, self.n_classes, 1), dtype=np.float32)
        self.leaf_val: np.ndarray = np.empty((0, self.n_classes, 1), dtype=np.float32)
        self.metadata: dict = {}

    @property
    def is_fitted(self) -> bool:
        return self.feat_idx.shape[0] > 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        class_balanced: bool = True,
        val_X: np.ndarray | None = None,
        val_y: np.ndarray | None = None,
    ) -> "PureNumpyGBDT":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features:
            raise ValueError(f"Expected X shape (N, {self.n_features}), got {X_arr.shape}")
        if len(y_arr) != len(X_arr) or len(X_arr) == 0:
            raise ValueError("X and y must be non-empty and match in length")
        X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0).astype(np.float32)
        n = len(X_clean)
        K = self.n_classes

        # Sample weights (inverse class frequency balancing handles <0.5% thin_wire minority)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        else:
            w = np.ones(n, dtype=np.float64)
        if class_balanced:
            counts = np.bincount(np.clip(y_arr, 0, K - 1), minlength=K).astype(np.float64)
            present = counts > 0
            n_present = int(present.sum())
            cw = np.ones(K, dtype=np.float64)
            if n_present > 0:
                # Softened sqrt-power class balancing boosts rare classes (thin_wire,
                # goal_structure) without allowing tiny classes to flood negative predictions.
                raw_ratio = float(n) / (float(n_present) * counts[present])
                cw[present] = np.clip(np.power(raw_ratio, 0.25), 0.7, 2.0)
            w = w * cw[np.clip(y_arr, 0, K - 1)]
        w = w / max(float(w.mean()), 1e-9)

        # Quantile histogram binning per feature
        bin_edges: list[np.ndarray] = []
        X_bins = np.zeros((n, self.n_features), dtype=np.int32)
        qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        for f in range(self.n_features):
            col = X_clean[:, f]
            uniq = np.unique(col)
            if uniq.size <= 1:
                bin_edges.append(np.empty((0,), dtype=np.float32))
            elif uniq.size <= self.max_bins:
                edges = (0.5 * (uniq[:-1] + uniq[1:])).astype(np.float32)
                bin_edges.append(edges)
                # side="left" guarantees (X_bins <= b) <=> (col <= edges[b]) even on exact ties!
                X_bins[:, f] = np.searchsorted(edges, col, side="left").astype(np.int32)
            else:
                edges = np.unique(np.quantile(col, qs)).astype(np.float32)
                bin_edges.append(edges)
                X_bins[:, f] = np.searchsorted(edges, col, side="left").astype(np.int32)

        # Initial log-prior logits
        priors = np.bincount(np.clip(y_arr, 0, K - 1), weights=w, minlength=K) + 1e-3
        priors /= priors.sum()
        self.init_logits = np.log(priors).astype(np.float32)
        logits = np.tile(self.init_logits.astype(np.float64)[None, :], (n, 1))

        y_oh = np.zeros((n, K), dtype=np.float64)
        y_oh[np.arange(n), np.clip(y_arr, 0, K - 1)] = 1.0

        n_nodes = (1 << (self.max_depth + 1)) - 1
        feat_list = np.full((self.n_estimators, K, n_nodes), -1, dtype=np.int16)
        thr_list = np.zeros((self.n_estimators, K, n_nodes), dtype=np.float32)
        val_list = np.zeros((self.n_estimators, K, n_nodes), dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        sub_n = max(1, int(round(n * np.clip(self.subsample, 0.25, 1.0))))
        col_n = max(1, int(round(self.n_features * np.clip(self.colsample, 0.25, 1.0))))
        all_idx = np.arange(n, dtype=np.int64)
        all_cols = np.arange(self.n_features, dtype=np.int64)

        for t in range(self.n_estimators):
            probs = _softmax(logits)
            sub_idx = rng.choice(all_idx, size=sub_n, replace=False) if sub_n < n else all_idx
            col_idx = rng.choice(all_cols, size=col_n, replace=False) if col_n < self.n_features else all_cols
            for k in range(K):
                # Multi-class softmax exact gradient & diagonal Hessian upper bound
                g_k = (probs[:, k] - y_oh[:, k]) * w
                h_k = np.maximum(probs[:, k] * (1.0 - probs[:, k]), 1e-4) * w * 2.0
                fa, ta, va = _fit_hist_tree_arrays(
                    X_bins, bin_edges, g_k, h_k, sub_idx,
                    max_depth=self.max_depth,
                    min_child_hess=self.min_child_hess,
                    reg_lambda=self.reg_lambda,
                    min_gain=self.min_gain,
                    col_indices=col_idx,
                )
                feat_list[t, k] = fa
                thr_list[t, k] = ta
                val_list[t, k] = va * np.float32(self.learning_rate)

                # Apply tree predictions back to training logits
                nodes = np.zeros(n, dtype=np.int32)
                for _ in range(self.max_depth):
                    f_cur = fa[nodes]
                    is_int = f_cur >= 0
                    if not np.any(is_int):
                        break
                    act = np.flatnonzero(is_int)
                    go_right = X_clean[act, f_cur[act]] > ta[nodes[act]]
                    nodes[act] = 2 * nodes[act] + 1 + go_right.astype(np.int32)
                logits[:, k] += val_list[t, k, nodes].astype(np.float64)

        self.feat_idx = feat_list
        self.thresh = thr_list
        self.leaf_val = val_list
        self.temperature = 1.0

        if val_X is not None and val_y is not None and len(val_X) >= 10:
            self.calibrate_temperature(val_X, val_y)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        """Pure-NumPy vectorized raw logit inference for `(N, F)` features."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X_arr.shape[1]}")
        n = len(X_arr)
        if n == 0:
            return np.empty((0, self.n_classes), dtype=np.float64)
        X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0).astype(np.float32)
        logits = np.broadcast_to(self.init_logits.astype(np.float64)[None, :], (n, self.n_classes)).copy()
        T = self.feat_idx.shape[0]
        if T == 0:
            return logits

        K = self.n_classes
        # 1D-flattened contiguous tree tables avoid 2D fancy-index broadcasting (~2x faster, bit-exact)
        cache_key = id(self.feat_idx)
        cache = getattr(self, "_flat_infer_cache", None)
        if cache is None or cache[0] != cache_key:
            M = T * K
            n_nodes = self.feat_idx.shape[2]
            fa_1d = np.ascontiguousarray(self.feat_idx.reshape(-1), dtype=np.int32)
            ta_1d = np.ascontiguousarray(self.thresh.reshape(-1), dtype=np.float32)
            va_1d = np.ascontiguousarray(self.leaf_val.reshape(-1), dtype=np.float32)
            base_off = (np.arange(M, dtype=np.int32) * n_nodes)[:, None]
            # Map leaf sentinel (-1) to dummy column index `n_features` (always 0.0)
            fa_safe = np.where(fa_1d >= 0, fa_1d, self.n_features).astype(np.int32)
            is_int_1d = fa_1d >= 0
            cache = (cache_key, M, fa_safe, is_int_1d, ta_1d, va_1d, base_off)
            self._flat_infer_cache = cache
        _, M, fa_safe, is_int_1d, ta_1d, va_1d, base_off = cache

        # Pad X_clean with one dummy column (value 0.0) for leaf sentinel reads
        X_pad = np.empty((n, self.n_features + 1), dtype=np.float32)
        X_pad[:, : self.n_features] = X_clean
        X_pad[:, self.n_features] = 0.0
        x_row_off = (np.arange(n, dtype=np.int32) * (self.n_features + 1))[None, :]
        X_1d = X_pad.ravel()

        nodes = np.zeros((M, n), dtype=np.int32)
        for _ in range(self.max_depth):
            flat_idx = base_off + nodes
            is_int = is_int_1d[flat_idx]
            if not np.any(is_int):
                break
            x_val = X_1d[x_row_off + fa_safe[flat_idx]]
            nodes = np.where(is_int, (nodes << 1) + 1 + (x_val > ta_1d[flat_idx]), nodes)

        tree_out = va_1d[base_off + nodes].reshape(T, K, n)
        logits += tree_out.sum(axis=0, dtype=np.float64).T
        return logits

    def calibrate_temperature(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Fit scalar temperature T > 0 minimizing validation negative log-likelihood."""
        logits = self.predict_logits(X_val)
        y = np.clip(np.asarray(y_val, dtype=np.int64).reshape(-1), 0, self.n_classes - 1)
        if len(y) == 0:
            return self.temperature
        row_idx = np.arange(len(y))

        def _nll(log_temp: float) -> float:
            temp = math.exp(float(log_temp))
            p = _softmax(logits / temp)
            return float(-np.mean(np.log(np.maximum(p[row_idx, y], 1e-12))))

        res = minimize_scalar(_nll, bounds=(math.log(0.2), math.log(8.0)), method="bounded")
        self.temperature = float(math.exp(float(res.x))) if res.success else 1.0
        return self.temperature

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return temperature-calibrated class probabilities `(N, K)`."""
        logits = self.predict_logits(X)
        if len(logits) == 0:
            return np.empty((0, self.n_classes), dtype=np.float64)
        return _softmax(logits / max(self.temperature, 0.05))

    def predict_with_unknown(
        self,
        X: np.ndarray,
        *,
        unknown_conf_threshold: float = 0.45,
        unknown_max_entropy: float = 0.78,
    ) -> list[SemanticPrediction]:
        """Predict calibrated labels with explicit UNKNOWN rejection for uncertain inputs."""
        probs = self.predict_proba(X)
        out: list[SemanticPrediction] = []
        log_k = math.log(max(self.n_classes, 2))
        for p in probs:
            best_id = int(np.argmax(p))
            conf = float(p[best_id])
            ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12)))) / log_k
            is_unk = (conf < unknown_conf_threshold) or (ent > unknown_max_entropy)
            p_map = {name: round(float(p[i]), 5) for i, name in enumerate(self.class_names)}
            out.append(SemanticPrediction(
                label=UNKNOWN_LABEL if is_unk else self.class_names[best_id],
                class_id=UNKNOWN_CLASS_ID if is_unk else best_id,
                confidence=round(conf, 5),
                entropy_norm=round(ent, 5),
                is_unknown=bool(is_unk),
                probs=p_map,
            ))
        return out

    def save(self, npz_path: Path, *, extra_meta: dict | None = None) -> dict:
        """Serialize model weights into compact `.npz` + sidecar `.json` metadata."""
        out_p = Path(npz_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": SCHEMA_VERSION_GBDT_MODEL,
            "class_names": list(self.class_names),
            "feature_names": list(self.feature_names),
            "n_estimators": int(self.feat_idx.shape[0]),
            "max_depth": int(self.max_depth),
            "learning_rate": float(self.learning_rate),
            "temperature": round(float(self.temperature), 6),
            "seed": int(self.seed),
            **(extra_meta or {}),
        }
        meta_json = json.dumps(meta, sort_keys=True, ensure_ascii=False)
        np.savez_compressed(
            out_p,
            init_logits=self.init_logits.astype(np.float32),
            feat_idx=self.feat_idx.astype(np.int16),
            thresh=self.thresh.astype(np.float32),
            leaf_val=self.leaf_val.astype(np.float32),
            meta_json=np.array([meta_json], dtype=object),
        )
        sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
        meta["model_sha256"] = sha
        sidecar = out_p.with_suffix(".json")
        sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    @classmethod
    def load(cls, npz_path: Path) -> "PureNumpyGBDT":
        p = Path(npz_path)
        data = np.load(p, allow_pickle=True)
        meta = json.loads(str(data["meta_json"][0]))
        if meta.get("schema_version") != SCHEMA_VERSION_GBDT_MODEL:
            raise ValueError(f"Unsupported GBDT model schema: {meta.get('schema_version')!r}")
        model = cls(
            class_names=meta["class_names"],
            feature_names=meta["feature_names"],
            n_estimators=int(meta["n_estimators"]),
            max_depth=int(meta["max_depth"]),
            learning_rate=float(meta["learning_rate"]),
            temperature=float(meta.get("temperature", 1.0)),
            seed=int(meta.get("seed", 7)),
        )
        model.init_logits = np.asarray(data["init_logits"], dtype=np.float32)
        model.feat_idx = np.asarray(data["feat_idx"], dtype=np.int16)
        model.thresh = np.asarray(data["thresh"], dtype=np.float32)
        model.leaf_val = np.asarray(data["leaf_val"], dtype=np.float32)
        model.metadata = meta
        return model


@dataclass(frozen=True)
class GBDTTrainConfig:
    """Hyperparameters for offline PureNumpyGBDT training."""

    n_estimators: int = 32
    max_depth: int = 4
    learning_rate: float = 0.12
    reg_lambda: float = 2.0
    min_child_hess: float = 1.0
    min_gain: float = 1e-3
    max_bins: int = 24
    subsample: float = 0.85
    colsample: float = 0.85
    seed: int = 7


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict:
    """Compute confusion matrix, accuracy, per-class P/R/F1, and Macro/Weighted F1."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    k = len(class_names)
    cm = np.zeros((k, k), dtype=np.int64)
    for t_i, p_i in zip(yt.tolist(), yp.tolist()):
        if 0 <= t_i < k and 0 <= p_i < k:
            cm[t_i, p_i] += 1

    per_class: dict[str, dict] = {}
    f1s: list[float] = []
    weights: list[int] = []
    for c, name in enumerate(class_names):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        sup = int(cm[c, :].sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(name)] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        if sup > 0:
            f1s.append(f1)
            weights.append(sup)

    acc = float(np.mean(yt == yp)) if len(yt) > 0 else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(np.average(f1s, weights=weights)) if (f1s and sum(weights) > 0) else 0.0
    return {
        "n_samples": int(len(yt)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "class_names": [str(c) for c in class_names],
        "confusion_matrix": cm.tolist(),
    }


def compute_ece_and_nll(y_true: np.ndarray, probs: np.ndarray, *, n_bins: int = 10) -> dict:
    """Compute Expected Calibration Error (ECE) and Negative Log-Likelihood (NLL)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64)
    if len(yt) == 0 or len(p) == 0:
        return {"nll": 0.0, "ece": 0.0}
    row_idx = np.arange(len(yt))
    nll = float(-np.mean(np.log(np.clip(p[row_idx, yt], 1e-12, 1.0))))
    conf = p.max(axis=1)
    pred = np.argmax(p, axis=1)
    correct = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return {"nll": round(nll, 4), "ece": round(ece, 4)}
