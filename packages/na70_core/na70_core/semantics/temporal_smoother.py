"""Causal per-track Bayesian semantic smoother, runner CV tracker, and static semantic mask.

Implements the prediction x semantics bidirectional closed loop (Plan §4.5):
  * ``CausalSemanticSmoother``: exponential Bayesian log-pool smoothing
    ``P_t(c) proportional to P_{t-1}(c)^lambda * p_obs_t(c)`` per track ID,
    suppressing single-frame far-range sparse semantic jitter strictly causally.
  * ``CausalRunnerTracker``: lightweight independent CV tracker for detected
    ``pedestrian_runner`` foreground blobs; activates anti-crossover hijack
    gating whenever a tracked runner enters within ``1.5 m`` of a wire corridor.
  * ``StaticSemanticSuppressMask``: short-TTL causal spatial mask built from
    high-confidence static structural predictions (``goal_pole_frame``,
    ``fence_wall_edge``, ``foliage_branch``) to suppress recurring false locks
    even before Mode B background converges.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import FG_CLASS_NAMES, UNKNOWN_CLASS_ID, UNKNOWN_LABEL


@dataclass
class _TrackSemanticEntry:
    probs: np.ndarray
    last_frame: int
    updates: int = 1


class CausalSemanticSmoother:
    """Strictly causal per-track exponential Bayesian semantic probability smoother."""

    def __init__(
        self,
        class_names: Sequence[str] = FG_CLASS_NAMES,
        *,
        decay_lambda: float = 0.72,
        max_age_frames: int = 30,
        unknown_conf_threshold: float = 0.45,
        unknown_max_entropy: float = 0.78,
    ):
        self.class_names = tuple(str(c) for c in class_names)
        self.n_classes = len(self.class_names)
        self.decay_lambda = float(np.clip(decay_lambda, 0.0, 0.98))
        self.max_age_frames = max(1, int(max_age_frames))
        self.unknown_conf_threshold = float(unknown_conf_threshold)
        self.unknown_max_entropy = float(unknown_max_entropy)
        self._state: dict[str, _TrackSemanticEntry] = {}

    def reset(self) -> None:
        self._state.clear()

    def prune(self, current_frame: int) -> None:
        stale = [
            tid for tid, entry in self._state.items()
            if (int(current_frame) - entry.last_frame) > self.max_age_frames
        ]
        for tid in stale:
            del self._state[tid]

    def update(self, track_id: str, obs_probs: np.ndarray | Sequence[float], frame_index: int) -> dict:
        """Update smoothed distribution for `track_id` strictly causally."""
        k = self.n_classes
        raw_list = obs_probs.tolist() if isinstance(obs_probs, np.ndarray) else list(obs_probs)
        valid_obs = len(raw_list) == k and all(math.isfinite(float(v)) for v in raw_list)
        if not valid_obs:
            inv_k = 1.0 / float(max(k, 1))
            p_obs_l = [inv_k] * k
        else:
            p_obs_l = [1e-5 if v < 1e-5 else (1.0 if v > 1.0 else float(v)) for v in raw_list]
            s_o = sum(p_obs_l)
            inv_so = 1.0 / s_o
            p_obs_l = [v * inv_so for v in p_obs_l]

        f_idx = int(frame_index)
        prev = self._state.get(track_id)
        if prev is None or (f_idx - prev.last_frame) > self.max_age_frames or f_idx < prev.last_frame:
            p_new_l = list(p_obs_l)
            updates = 1
        else:
            # Log-linear Bayesian pool: P_t(c) ∝ P_{t-1}(c)^lambda * p_obs_t(c)
            lam = self.decay_lambda
            prev_l = prev.probs.tolist() if isinstance(prev.probs, np.ndarray) else prev.probs
            log_p = [
                lam * math.log(1e-5 if prev_l[i] < 1e-5 else prev_l[i]) + math.log(p_obs_l[i])
                for i in range(k)
            ]
            m_lp = max(log_p)
            exp_p = [math.exp(v - m_lp) for v in log_p]
            inv_se = 1.0 / max(sum(exp_p), 1e-12)
            p_new_l = [v * inv_se for v in exp_p]
            updates = prev.updates + 1

        self._state[track_id] = _TrackSemanticEntry(probs=p_new_l, last_frame=f_idx, updates=updates)
        if len(self._state) > 32:
            self.prune(f_idx)

        best_id = 0
        conf = p_new_l[0]
        ent_acc = 0.0
        for i in range(k):
            pi = p_new_l[i]
            if pi > conf:
                conf = pi
                best_id = i
            ent_acc -= pi * math.log(pi if pi > 1e-12 else 1e-12)
        ent = ent_acc / math.log(max(k, 2))
        is_unk = (conf < self.unknown_conf_threshold) or (ent > self.unknown_max_entropy)
        return {
            "label": UNKNOWN_LABEL if is_unk else self.class_names[best_id],
            "class_id": UNKNOWN_CLASS_ID if is_unk else best_id,
            "confidence": round(conf, 4),
            "entropy_norm": round(ent, 4),
            "is_unknown": bool(is_unk),
            "updates": int(updates),
            "probs": {self.class_names[i]: round(p_new_l[i], 4) for i in range(k)},
        }


@dataclass
class RunnerTrack:
    runner_id: str
    center_m: np.ndarray
    velocity_mps: np.ndarray
    last_time_s: float
    last_frame: int
    hits: int = 1
    prob: float = 0.0


def _point_segment_distance(pt: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> float:
    ab = p1 - p0
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(pt - p0))
    t = float(np.clip(float((pt - p0) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pt - (p0 + t * ab)))


class CausalRunnerTracker:
    """Lightweight strictly causal CV tracker for independent `pedestrian_runner` clusters."""

    def __init__(
        self,
        *,
        max_assoc_dist_m: float = 3.2,
        max_age_s: float = 1.5,
        max_speed_mps: float = 6.5,
        max_tracks: int = 16,
    ):
        self.max_assoc_dist_m = float(max_assoc_dist_m)
        self.max_age_s = float(max_age_s)
        self.max_speed_mps = float(max_speed_mps)
        self.max_tracks = int(max_tracks)
        self.tracks: list[RunnerTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def update(
        self,
        detections: Sequence[tuple[np.ndarray, float]],
        frame_index: int,
        time_s: float,
    ) -> list[RunnerTrack]:
        """Associate `(center_m, runner_prob)` detections strictly causally."""
        t_now = float(time_s)
        # Drop stale tracks
        self.tracks = [
            trk for trk in self.tracks
            if 0.0 <= (t_now - trk.last_time_s) <= self.max_age_s
        ]
        dets = [(np.asarray(c, dtype=np.float64).reshape(3), float(p)) for c, p in detections]
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if self.tracks and dets:
            cost = np.full((len(self.tracks), len(dets)), 1e9, dtype=np.float64)
            for i, trk in enumerate(self.tracks):
                dt = max(0.0, min(self.max_age_s, t_now - trk.last_time_s))
                pred = trk.center_m + trk.velocity_mps * dt
                gate = self.max_assoc_dist_m + 1.5 * dt
                for j, (c_d, _) in enumerate(dets):
                    d_err = float(np.linalg.norm(c_d - pred))
                    if d_err <= gate:
                        cost[i, j] = d_err
            r_i, c_j = linear_sum_assignment(cost)
            for i, j in zip(r_i.tolist(), c_j.tolist()):
                if cost[i, j] >= 1e8:
                    continue
                trk = self.tracks[i]
                c_d, p_d = dets[j]
                dt = t_now - trk.last_time_s
                if dt >= 0.08:
                    v_obs = (c_d - trk.center_m) / dt
                    vn = float(np.linalg.norm(v_obs))
                    if vn > self.max_speed_mps:
                        v_obs = v_obs * (self.max_speed_mps / vn)
                    trk.velocity_mps = 0.55 * trk.velocity_mps + 0.45 * v_obs
                trk.center_m = 0.35 * (trk.center_m + trk.velocity_mps * max(0.0, dt)) + 0.65 * c_d
                trk.last_time_s = t_now
                trk.last_frame = int(frame_index)
                trk.hits += 1
                trk.prob = 0.5 * trk.prob + 0.5 * p_d
                matched_t.add(i)
                matched_d.add(j)

        for j, (c_d, p_d) in enumerate(dets):
            if j in matched_d or len(self.tracks) >= self.max_tracks:
                continue
            self.tracks.append(RunnerTrack(
                runner_id=f"run-{self._next_id:03d}",
                center_m=c_d.copy(),
                velocity_mps=np.zeros(3, dtype=np.float64),
                last_time_s=t_now,
                last_frame=int(frame_index),
                hits=1,
                prob=p_d,
            ))
            self._next_id += 1
        return list(self.tracks)

    def min_distance_to_segment(
        self,
        p0: Sequence[float] | np.ndarray,
        p1: Sequence[float] | np.ndarray,
        time_s: float,
        *,
        min_hits: int = 1,
    ) -> tuple[float, str | None]:
        """Return `(min_distance_m, nearest_runner_id)` between predicted runners and `[p0, p1]`."""
        if not self.tracks:
            return float("inf"), None
        a = np.asarray(p0, dtype=np.float64).reshape(3)
        b = np.asarray(p1, dtype=np.float64).reshape(3)
        best_d = float("inf")
        best_id = None
        t_now = float(time_s)
        for trk in self.tracks:
            if trk.hits < min_hits:
                continue
            dt = max(0.0, min(self.max_age_s, t_now - trk.last_time_s))
            pred = trk.center_m + trk.velocity_mps * dt
            d = _point_segment_distance(pred, a, b)
            if d < best_d:
                best_d = d
                best_id = trk.runner_id
        return best_d, best_id


class StaticSemanticSuppressMask:
    """Short-TTL voxel mask built from high-confidence static semantic predictions."""

    def __init__(self, cell_m: float = 0.75, ttl_frames: int = 15):
        self.cell_m = float(cell_m)
        self.ttl_frames = max(1, int(ttl_frames))
        self._cells: dict[int, int] = {}  # packed_key -> expire_frame

    def reset(self) -> None:
        self._cells.clear()

    def _pack(self, pts: np.ndarray) -> np.ndarray:
        ijk = np.floor(pts[:, :3] / self.cell_m).astype(np.int64)
        sh = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
        return (sh[:, 0] << 42) | (sh[:, 1] << 21) | sh[:, 2]

    def mark_static(self, pts_xyz: np.ndarray, frame_index: int) -> int:
        if len(pts_xyz) == 0:
            return 0
        exp = int(frame_index) + self.ttl_frames
        keys = np.unique(self._pack(pts_xyz))
        for k in keys.tolist():
            prev = self._cells.get(k)
            if prev is None or exp > prev:
                self._cells[k] = exp
        return int(keys.size)

    def prune(self, frame_index: int) -> None:
        f = int(frame_index)
        dead = [k for k, exp in self._cells.items() if exp < f]
        for k in dead:
            del self._cells[k]

    def suppressed_ratio(self, pts_xyz: np.ndarray, frame_index: int) -> float:
        if len(pts_xyz) == 0 or not self._cells:
            return 0.0
        f = int(frame_index)
        keys = self._pack(pts_xyz)
        hits = sum(1 for k in keys.tolist() if self._cells.get(k, -1) >= f)
        return float(hits) / float(len(keys))
