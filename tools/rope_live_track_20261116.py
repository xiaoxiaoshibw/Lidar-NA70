"""Causal fixed-ROI rope tracker for the 2026-11-16 warning-line recordings.

DEVELOPMENT_DIAGNOSTIC.  The first session is the declared no-rope background.
Each later session is replayed frame by frame; the tracker only sees past frames.
Candidate identity still has no independent point-level review.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
from backend import decoder  # noqa: E402

# One fixed observation sector used by every session.  The rope keeps a nearly
# constant azimuth (-19 deg) while its centre moves outward from ~30 m to ~82 m.
AZIMUTH_DEG = (-32.0, -6.0)
RANGE_M = (20.0, 95.0)
HEIGHT_M = (3.0, 36.0)
DIRECTION = np.array([3.05, 7.92, 1.2], dtype=float)
DIRECTION /= np.linalg.norm(DIRECTION)
RADIAL = np.array([-DIRECTION[0], DIRECTION[1], 0.0], dtype=float)  # placeholder replaced below
# Radial axis is the horizontal unit vector at the rope azimuth.
_az = np.deg2rad((AZIMUTH_DEG[0] + AZIMUTH_DEG[1]) / 2)
RADIAL = np.array([np.cos(_az), np.sin(_az), 0.0])
RADIAL -= DIRECTION * (RADIAL @ DIRECTION)
RADIAL /= np.linalg.norm(RADIAL)
VERTICAL = np.cross(RADIAL, DIRECTION)
VERTICAL /= np.linalg.norm(VERTICAL)


def sector_mask(xyz):
    r = np.linalg.norm(xyz[:, :2], axis=1)
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return (r > RANGE_M[0]) & (r < RANGE_M[1]) & (az > AZIMUTH_DEG[0]) & (az < AZIMUTH_DEG[1]) \
        & (xyz[:, 2] > HEIGHT_M[0]) & (xyz[:, 2] < HEIGHT_M[1])


class StaticMap:
    """Online persistent-return map used to suppress newly appearing static structures.

    The first session's fixed background handles the nominal scene. This map
    handles things that enter later and stay put (posts, parked objects,
    people standing still outside the line corridor). A cell becomes static
    only after it is seen in enough distinct frames over a minimum time span,
    and cells touched by the current/recent line corridor are permanently
    protected so the tracked wire can never learn itself as background.
    """

    def __init__(self, cell_m: float, min_hits: int, min_span_frames: int):
        self.cell_m = float(cell_m)
        self.min_hits = int(min_hits)
        self.min_span_frames = int(min_span_frames)
        self.cells: dict = {}
        self.static_cells: set = set()
        self.protected_cells: set = set()

    def _keys(self, points):
        return np.floor(points / self.cell_m).astype(np.int64)

    def mark_protected(self, points, protect_mask):
        if len(points) == 0 or not np.any(protect_mask):
            return
        for key in self._keys(points)[protect_mask]:
            self.protected_cells.add(tuple(int(v) for v in key))

    def observe(self, points, frame, protect_mask):
        if len(points) == 0:
            return
        for key, xyz, protected in zip(self._keys(points), points, protect_mask):
            if protected:
                continue
            cell = tuple(int(v) for v in key)
            rec = self.cells.get(cell)
            if rec is None:
                rec = [1, int(frame), int(frame), np.asarray(xyz, dtype=float)]
                self.cells[cell] = rec
            else:
                rec[0] += 1
                rec[2] = int(frame)
                rec[3] += (np.asarray(xyz, dtype=float) - rec[3]) / rec[0]
            if rec[0] >= self.min_hits and rec[2] - rec[1] >= self.min_span_frames:
                self.static_cells.add(cell)

    def suppress(self, points, protect_mask):
        if len(points) == 0 or not self.static_cells:
            return points
        drop = np.zeros(len(points), dtype=bool)
        for n, key in enumerate(self._keys(points)):
            cell = tuple(int(v) for v in key)
            if cell in self.static_cells and cell not in self.protected_cells \
                    and not protect_mask[n]:
                drop[n] = True
        return points[~drop]


def corridor_protect(points, anchors, args):
    """Mask points inside a widened corridor around current/recent line states."""
    if len(points) == 0 or not anchors:
        return np.zeros(len(points), dtype=bool)
    s = points @ RADIAL
    v = points @ VERTICAL
    t = points @ DIRECTION
    mask = np.zeros(len(points), dtype=bool)
    for anchor in anchors:
        if not anchor or "s_m" not in anchor:
            continue
        gate_s = max(args.radial_gate_min,
                     args.radial_gate_per_m * float(anchor.get("range_m", 50.0))) * 2.0
        gate_v = args.vertical_gate * 2.0
        half_len = max(8.0, float(anchor.get("span_m", 4.0)) / 2.0 + 6.0)
        mask |= (np.abs(s - anchor["s_m"]) <= gate_s) \
            & (np.abs(v - anchor["v_m"]) <= gate_v) \
            & (np.abs(t - float(anchor.get("t_m", 0.0))) <= half_len)
    return mask



def read_road(path, scan, indices):
    points = []
    with path.open("rb") as f:
        for i in indices:
            if i >= len(scan.frames) or not scan.frames[i]["complete"]:
                continue
            xyz = decoder.decode_frame(path, scan.frames[i], 1, source=f)[:, :3]
            points.append(xyz[sector_mask(xyz)])
    return np.concatenate(points) if points else np.empty((0, 3))


def fit_ridge(points, gate_s=None, gate_v=None, min_bins=4, endpoint_quantile=0.02):
    """Fit a thin horizontal ridge using per-bin medians (suppresses people blobs)."""
    if len(points) < 4:
        return None
    t = points @ DIRECTION
    s = points @ RADIAL
    v = points @ VERTICAL
    if gate_s is not None:
        keep = np.abs(s - gate_s[0]) <= gate_s[1]
        points, t, s, v = points[keep], t[keep], s[keep], v[keep]
    if gate_v is not None:
        keep = np.abs(v - gate_v[0]) <= gate_v[1]
        points, t, s, v = points[keep], t[keep], s[keep], v[keep]
    if len(points) < min_bins:
        return None
    order = np.argsort(t)
    points, t, s, v = points[order], t[order], s[order], v[order]
    lo, hi = np.quantile(t, [0.02, 0.98])
    edges = np.arange(lo, hi + 0.3, 0.3)
    if edges.size < 3:
        return None
    bin_s, bin_v, bin_t, weights = [], [], [], []
    for k in range(edges.size - 1):
        m = (t >= edges[k]) & (t < edges[k + 1])
        if not np.any(m):
            continue
        bin_s.append(np.median(s[m]))
        bin_v.append(np.median(v[m]))
        bin_t.append((edges[k] + edges[k + 1]) / 2)
        weights.append(np.count_nonzero(m))
    if len(bin_s) < min_bins:
        return None
    bin_s, bin_v, bin_t, weights = map(np.asarray, (bin_s, bin_v, bin_t, weights))
    med = np.column_stack((bin_s, bin_v, bin_t))
    centre_m = med.mean(axis=0)
    _, _, vt = np.linalg.svd(med - centre_m, full_matrices=False)
    direction = vt[0]
    if direction[2] < 0:
        direction = -direction
    cos = float(abs(direction[2]))
    if cos < 0.55:
        return None
    along = (med - centre_m) @ direction
    low, high = np.quantile(along, [endpoint_quantile, 1.0 - endpoint_quantile])
    # Rebuild the 3-D ridge direction in world coordinates.  (s, v, t) are
    # orthonormal coordinates, so the conversion is a linear combination.
    world_dir = direction[0] * RADIAL + direction[1] * VERTICAL + direction[2] * DIRECTION
    world_dir /= np.linalg.norm(world_dir)
    centre = centre_m[0] * RADIAL + centre_m[1] * VERTICAL + centre_m[2] * DIRECTION
    ends = np.array([centre + low * world_dir, centre + high * world_dir])
    resid = np.linalg.norm(np.cross(med - centre_m, direction), axis=1)
    return {
        "points": int(len(points)), "occupied_bins": int(len(bin_s)),
        "span_m": float(high - low), "direction_cos": cos,
        "centre_m": centre.tolist(), "endpoints_m": ends.tolist(),
        "rms_m": float(np.sqrt(np.mean(resid ** 2))),
        "range_m": float(np.linalg.norm(centre)),
        "s_m": float(centre_m[0]), "v_m": float(centre_m[1]), "t_m": float(centre_m[2]),
    }


def coarse_candidate(points, min_points=18, min_span=3.0, endpoint_quantile=0.02):
    """Whole-sector ridge search used only for acquisition."""
    if len(points) < min_points:
        return None
    s, v = points @ RADIAL, points @ VERTICAL
    edges_s = np.arange(RANGE_M[0], RANGE_M[1] + 0.25, 0.25)
    edges_v = np.arange(HEIGHT_M[0], HEIGHT_M[1] + 0.25, 0.25)
    hist, _, _ = np.histogram2d(s, v, bins=(edges_s, edges_v))
    score = uniform_filter(hist, size=3, mode="constant") * 9
    peaks = np.argwhere((score == maximum_filter(score, size=5)) & (score >= 6))
    peaks = sorted(peaks, key=lambda ij: score[tuple(ij)], reverse=True)[:24]
    options = []
    for i, j in peaks:
        ss = (edges_s[i] + edges_s[i + 1]) / 2
        vv = (edges_v[j] + edges_v[j + 1]) / 2
        tube = np.hypot(s - ss, v - vv) <= 0.30
        p = points[tube]
        fit = fit_ridge(p, gate_s=(ss, 0.30), gate_v=(vv, 0.30), min_bins=5,
                        endpoint_quantile=endpoint_quantile)
        if fit is None:
            continue
        if fit["points"] < min_points or fit["span_m"] < min_span or fit["occupied_bins"] < 5:
            continue
        if fit["rms_m"] > 0.20 or fit["range_m"] > 88.0 or fit["range_m"] < 26.0:
            continue
        options.append((fit["occupied_bins"] * min(fit["points"], 80), fit))
    if not options:
        return None
    return max(options, key=lambda item: item[0])[1]


def corners(centre, direction, length, half_width=0.12, half_height=0.12):
    centre = np.asarray(centre); direction = np.asarray(direction)
    direction /= np.linalg.norm(direction)
    lat = np.cross(direction, [0, 0, 1]); lat /= np.linalg.norm(lat)
    vert = np.cross(direction, lat)
    out = []
    for a in (-0.5, 0.5):
        for b in (-1, 1):
            for c in (-1, 1):
                out.append((centre + a * length * direction + b * half_width * lat + c * half_height * vert).tolist())
    return out


def _accept(prev, fit, end):
    """Merge a new ridge fit into track state and estimate radial velocity."""
    hist = list(prev.get("_fit_hist", [])) if prev else []
    hist.append((end, fit["s_m"], fit["v_m"], fit["t_m"]))
    hist = hist[-8:]
    vs = vv = vt = 0.0
    if len(hist) >= 3 and hist[-1][0] - hist[0][0] >= 10:
        frames = np.array([h[0] for h in hist], dtype=float)
        vs = float(np.polyfit(frames, [h[1] for h in hist], 1)[0])
        vv = float(np.polyfit(frames, [h[2] for h in hist], 1)[0])
        vt = float(np.polyfit(frames, [h[3] for h in hist], 1)[0])
        vs = float(np.clip(vs, -0.16, 0.16))
        vv = float(np.clip(vv, -0.05, 0.05))
        vt = float(np.clip(vt, -0.16, 0.16))
    return dict(fit, missed=0, last_frame=end, _last_direct_frame=end, _fit_hist=hist, _vs=vs, _vv=vv, _vt=vt)


def _predict(state, end, velocity_decay=0.08, decay_grace=4):
    """Shift a held box by the learned radial velocity (bounded by the miss limit).

    The first few misses keep the full learned velocity so a briefly occluded
    moving line is still followed.  After that the velocity fades, which keeps
    a line that has stopped from overshooting further every update.
    """
    dt = end - state["last_frame"]
    if dt <= 0:
        return state
    decay = 1.0 if state["missed"] <= decay_grace else \
        max(0.0, 1.0 - velocity_decay * (state["missed"] - decay_grace))
    ds = state.get("_vs", 0.0) * dt * decay
    dv = state.get("_vv", 0.0) * dt * decay
    state["s_m"] += ds
    state["v_m"] += dv
    delta = ds * RADIAL + dv * VERTICAL
    state["centre_m"] = (np.array(state["centre_m"]) + delta).tolist()
    state["endpoints_m"] = [(np.array(p) + delta).tolist() for p in state["endpoints_m"]]
    state["range_m"] = float(np.linalg.norm(state["centre_m"]))
    state["last_frame"] = end
    return state


def run_session(path, scan, bg_tree, args):
    t0 = time.perf_counter()
    points_by_frame = {}
    dropped_by_frame = {}
    with path.open("rb") as f:
        for i in range(len(scan.frames)):
            if not scan.frames[i]["complete"]:
                continue
            xyz = decoder.decode_frame(path, scan.frames[i], 1, source=f)[:, :3]
            p = xyz[sector_mask(xyz)]
            if len(p):
                d, _ = bg_tree.query(p, workers=-1)
                p = p[d > args.background_radius]
            points_by_frame[i] = p
    rows = []
    state = None
    lost_state = None
    history = []
    recent_anchors = []
    static_map = StaticMap(args.static_cell_m, args.static_min_hits,
                           args.static_min_span_frames)
    static_enabled = False
    last_complete = max(points_by_frame) if points_by_frame else 0
    step = args.update_step
    miss_limit = args.miss_limit
    last_history_frame = args.start_frame - 1
    for end in range(args.start_frame, last_complete + 1, step):
        if state is not None and end - state["_last_direct_frame"] > args.max_direct_age_frames:
            lost_state = dict(state, last_frame=state["last_frame"])
            state = None
        # Ingest every new frame once. Suppress points learned as new static
        # structures, but permanently protect the current/recent line corridor
        # so the wire can never teach itself into the background.
        for i in range(last_history_frame + 1, end + 1):
            if i not in points_by_frame:
                continue
            raw = points_by_frame[i]
            anchors = ([state] if state is not None else []) \
                + ([lost_state] if lost_state is not None else []) \
                + recent_anchors
            protect = corridor_protect(raw, anchors, args)
            if static_enabled:
                static_map.mark_protected(raw, protect)
                filtered = static_map.suppress(raw, protect)
                # Learn new static structure only while the tracked line is
                # nearly stationary.  A fast-moving line would otherwise teach
                # its own swept path into the background map.
                learn_static = state is not None \
                    and abs(state.get("_vs", 0.0)) <= args.static_learn_max_speed
                if learn_static:
                    static_map.observe(raw, i, protect)
            else:
                filtered = raw
            dropped_by_frame[i] = int(len(raw) - len(filtered))
            points_by_frame[i] = filtered
            history.append(filtered)
        last_history_frame = end
        if len(history) > args.history_frames:
            history = history[-args.history_frames:]

        if state is None:
            window = args.init_frames
        else:
            window = int(np.clip(round(args.window_per_m * state["range_m"]),
                                 args.min_frames, args.max_frames))
        begin = max(args.start_frame, end - window + 1)
        parts = [points_by_frame[i] for i in range(begin, end + 1) if i in points_by_frame]
        buf = np.concatenate(parts) if parts else np.empty((0, 3))
        status = "NO_TARGET"
        fit = None
        if state is None:
            if end - args.start_frame + 1 < args.min_acquire_frames:
                rows.append({"frame": end, "window_frames": window,
                             "window_s": (end - begin + 1) / 10.0,
                             "status": "BOOTSTRAP", "buffered_points": int(len(buf))})
                continue
            search = buf
            was_lost = lost_state is not None
            if lost_state is not None:
                status = "LOST"
                age = end - lost_state["last_frame"]
                if age <= args.relock_memory_frames:
                    vs = lost_state.get("_vs", 0.0)
                    vv = lost_state.get("_vv", 0.0)
                    delta = vs * age * RADIAL + vv * age * VERTICAL
                    pred_centre = np.array(lost_state["centre_m"], dtype=float) + delta
                    pred_range = float(np.linalg.norm(pred_centre))
                    gate_s = max(args.relock_gate_min,
                                 args.relock_gate_per_m * lost_state["range_m"]) \
                        + args.relock_growth_per_s * (age / 10.0)
                    s_pred = float(pred_centre @ RADIAL)
                    v_pred = float(pred_centre @ VERTICAL)
                    search = buf[np.abs(buf @ RADIAL - s_pred) <= gate_s] if len(buf) else buf
                    if len(search):
                        search = search[np.abs(search @ VERTICAL - v_pred)
                                        <= args.vertical_gate * 1.5]
                    fit = coarse_candidate(search, min_points=args.min_points,
                                           min_span=args.min_span,
                                           endpoint_quantile=args.endpoint_quantile)
                    if fit is not None:
                        if abs(fit["range_m"] - pred_range) > args.relock_max_jump:
                            fit = None
                        elif fit["direction_cos"] < args.relock_min_direction_cos:
                            fit = None
                        elif fit["span_m"] < lost_state.get("span_m", 0.0) * args.relock_min_span_ratio:
                            fit = None
                else:
                    # Keep the old identity and corridor; do NOT fall back to a
                    # global search that could lock onto near-range clutter.
                    status = "LOST"
            if fit is None and lost_state is None:
                fit = coarse_candidate(buf, min_points=args.min_points,
                                       min_span=args.min_span,
                                       endpoint_quantile=args.endpoint_quantile)
            if fit is not None:
                available = max(1, min(window, end - args.start_frame + 1))
                density = fit["points"] / available
                need = args.acquire_min_density if lost_state is None else args.relock_min_density
                if density < need:
                    fit = None
            if fit is not None:
                state = _accept(lost_state if was_lost else None, fit, end)
                if was_lost:
                    state["missed"] = 0
                lost_state = None
                static_enabled = True
                status = "REACQUIRED" if was_lost else "ACQUIRED"
                recent_anchors.append(dict(state))
                recent_anchors = recent_anchors[-args.protect_history:]
        else:
            gate_s = max(args.radial_gate_min, args.radial_gate_per_m * state["range_m"]) \
                + args.gate_growth * state["missed"] * 0.1
            gate_v = args.vertical_gate + args.gate_growth * state["missed"] * 0.1
            t_mid = state.get("t_m", 0.0)
            half_len = max(5.0, state.get("span_m", 4.0) / 2 + 2.0)
            local = buf[(np.abs((buf @ DIRECTION) - t_mid) < half_len)] if len(buf) else buf
            if len(local):
                local = local[np.abs(local @ RADIAL - state["s_m"]) <= gate_s]
                local = local[np.abs(local @ VERTICAL - state["v_m"]) <= gate_v]
            fit = fit_ridge(local, gate_s=(state["s_m"], gate_s), gate_v=(state["v_m"], gate_v),
                            min_bins=args.min_bins,
                            endpoint_quantile=args.endpoint_quantile) if len(local) >= args.min_bins else None
            if fit is not None and abs(fit["s_m"] - state["s_m"]) > gate_s * 2:
                fit = None
            if fit is not None and fit["rms_m"] > max(0.20, 0.0035 * state["range_m"]):
                fit = None
            if fit is not None and fit["s_m"] < 26.0:
                fit = None
            if fit is not None and state.get("span_m", 0.0) > 2.0 \
                    and fit["span_m"] < state["span_m"] * args.tracking_min_span_ratio:
                # A short near-range blob can otherwise capture a long line.
                fit = None
            if fit is not None:
                state = _accept(state, fit, end)
                status = "TRACKING"
                recent_anchors.append(dict(state))
                recent_anchors = recent_anchors[-args.protect_history:]
            else:
                state["missed"] += 1
                if state["missed"] > miss_limit:
                    lost_state = dict(state, last_frame=end)
                    state = None
                    status = "LOST"
                else:
                    # Sparse window: fit a bounded history slice inside the predicted gate.
                    hist = np.concatenate(history[-min(len(history), args.history_fit_frames):]) \
                        if history else np.empty((0, 3))
                    if len(hist):
                        hist = hist[np.abs(hist @ RADIAL - state["s_m"]) <= gate_s * 1.5]
                        hist = hist[np.abs(hist @ VERTICAL - state["v_m"]) <= gate_v * 1.5]
                        half_len = max(5.0, state.get("span_m", 4.0) / 2 + 2.5)
                        hist = hist[np.abs(hist @ DIRECTION - state.get("t_m", 0.0)) <= half_len]
                        hist_fit = fit_ridge(hist, gate_s=(state["s_m"], gate_s * 1.5),
                                             gate_v=(state["v_m"], gate_v * 1.5),
                                             min_bins=args.min_bins,
                                             endpoint_quantile=args.endpoint_quantile)
                        if hist_fit is not None and hist_fit["rms_m"] <= 0.20:
                            cap = max(6.0, state.get("span_m", 4.0) * 1.5)
                            if hist_fit["span_m"] > cap:
                                direction = np.array(hist_fit["endpoints_m"][1]) - np.array(hist_fit["endpoints_m"][0])
                                direction /= max(np.linalg.norm(direction), 1e-12)
                                centre = np.array(hist_fit["centre_m"])
                                hist_fit["endpoints_m"] = [centre.tolist(), (centre + cap * direction).tolist()]
                                hist_fit["span_m"] = cap
                            last_direct = state["_last_direct_frame"]
                            missed = state["missed"]
                            state = _accept(state, hist_fit, end)
                            state["_last_direct_frame"] = last_direct
                            state["missed"] = missed
                            status = "SPARSE_FIT_HISTORY"
                            recent_anchors.append(dict(state))
                            recent_anchors = recent_anchors[-args.protect_history:]
                    if status != "SPARSE_FIT_HISTORY":
                        _predict(state, end, args.predict_velocity_decay,
                                 args.predict_decay_grace)
                        status = "HELD_PREDICTED"
                        recent_anchors.append(dict(state))
                        recent_anchors = recent_anchors[-args.protect_history:]
        row = {"frame": end, "window_frames": window,
               "window_s": (end - begin + 1) / 10.0,
               "status": status, "buffered_points": int(len(buf)),
               "static_cells": int(len(static_map.static_cells)) if static_enabled else 0,
               "static_protected_cells": int(len(static_map.protected_cells)) if static_enabled else 0,
               "static_dropped": int(sum(dropped_by_frame.get(i, 0) for i in range(begin, end + 1)))}
        if state is not None:
            row.update({k: state[k] for k in ("points", "occupied_bins", "span_m", "direction_cos",
                                              "centre_m", "endpoints_m", "rms_m", "range_m", "missed")})
            direction = np.array(state["endpoints_m"][1]) - np.array(state["endpoints_m"][0])
            direction /= max(np.linalg.norm(direction), 1e-12)
            row["box_corners"] = corners(state["centre_m"], direction, max(state["span_m"], 1.0),
                                         half_width=args.box_half_width,
                                         half_height=args.box_half_height)
        rows.append(row)
    return {"path": str(path), "session": path.parent.parent.name, "frames": len(scan.frames),
            "track_rows": rows, "decode_and_track_s": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-dir", type=Path, default=ROOT / "radar_capture_data/20261116")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sessions", default="2,3,4,5,6,7,8,9")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--background-radius", type=float, default=0.25)
    ap.add_argument("--init-frames", type=int, default=50)
    ap.add_argument("--update-step", type=int, default=5)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-direct-age-frames", type=int, default=10)
    ap.add_argument("--window-per-m", type=float, default=0.4)
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=50)
    ap.add_argument("--radial-gate-min", type=float, default=0.8)
    ap.add_argument("--radial-gate-per-m", type=float, default=0.03)
    ap.add_argument("--vertical-gate", type=float, default=0.45)
    ap.add_argument("--gate-growth", type=float, default=2.0)
    ap.add_argument("--miss-limit", type=int, default=8)
    ap.add_argument("--min-points", type=int, default=18)
    ap.add_argument("--min-span", type=float, default=3.0)
    ap.add_argument("--min-bins", type=int, default=4)
    ap.add_argument("--history-frames", type=int, default=80)
    ap.add_argument("--history-fit-frames", type=int, default=30)
    ap.add_argument("--min-acquire-frames", type=int, default=15)
    ap.add_argument("--relock-memory-frames", type=int, default=100)
    ap.add_argument("--relock-gate-min", type=float, default=3.0)
    ap.add_argument("--relock-gate-per-m", type=float, default=0.06)
    ap.add_argument("--relock-growth-per-s", type=float, default=1.0)
    ap.add_argument("--relock-max-jump", type=float, default=12.0)
    ap.add_argument("--relock-min-direction-cos", type=float, default=0.70)
    ap.add_argument("--relock-min-span-ratio", type=float, default=0.5)
    ap.add_argument("--acquire-min-density", type=float, default=2.0)
    ap.add_argument("--relock-min-density", type=float, default=0.8)
    ap.add_argument("--static-cell-m", type=float, default=0.30)
    ap.add_argument("--static-min-hits", type=int, default=12)
    ap.add_argument("--static-min-span-frames", type=int, default=10)
    ap.add_argument("--static-learn-max-speed", type=float, default=0.03)
    ap.add_argument("--protect-history", type=int, default=16)
    ap.add_argument("--predict-velocity-decay", type=float, default=0.08)
    ap.add_argument("--predict-decay-grace", type=int, default=4)
    ap.add_argument("--endpoint-quantile", type=float, default=0.02)
    ap.add_argument("--box-half-width", type=float, default=0.12)
    ap.add_argument("--box-half-height", type=float, default=0.12)
    ap.add_argument("--tracking-min-span-ratio", type=float, default=0.5)
    args = ap.parse_args()
    if args.start_frame < 0 or args.max_direct_age_frames < 0:
        ap.error("frame limits must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    paths = sorted((args.sessions_dir).glob("*/raw/lidar.pcap"))
    scans = [decoder.scan_pcap(p) for p in paths]
    bg = read_road(paths[0], scans[0], range(0, 300, 2))
    tree = cKDTree(bg)
    results = []
    for number in [int(x) for x in args.sessions.split(",") if x]:
        path, scan = paths[number - 1], scans[number - 1]
        result = run_session(path, scan, tree, args)
        results.append(result)
        current = [r for r in result["track_rows"] if r["status"] in ("TRACKING", "ACQUIRED", "REACQUIRED", "SPARSE_FIT_HISTORY")]
        print(f"session {number} rows={len(result['track_rows'])} current={len(current)} "
              f"first={current[0]['frame'] if current else None} "
              f"range={current[0]['range_m']:.1f}" if current else f"session {number} no lock", flush=True)
    (args.output / "tracks.json").write_text(json.dumps({
        "label": "DEVELOPMENT_DIAGNOSTIC",
        "background_session": paths[0].parent.parent.name,
        "background_points": int(len(bg)),
        "sector": {"azimuth_deg": AZIMUTH_DEG, "range_m": RANGE_M, "height_m": HEIGHT_M},
        "params": vars(args) | {"sessions_dir": str(args.sessions_dir), "output": str(args.output)},
        "sessions": results,
        "limits": "Causal replay only; first session is the declared no-rope background; no reviewed point labels.",
    }, ensure_ascii=False, indent=2), encoding="utf8")
    fig, axs = plt.subplots(4, 2, figsize=(14, 14))
    for ax, result in zip(axs.ravel(), results):
        rows = result["track_rows"]
        cx = [r["centre_m"][0] for r in rows if "centre_m" in r]
        cy = [r["centre_m"][1] for r in rows if "centre_m" in r]
        st = [r["status"] for r in rows if "centre_m" in r]
        colors = ["tab:green" if s in ("TRACKING", "ACQUIRED") else "tab:orange" for s in st]
        ax.scatter(cx, cy, c=colors, s=8)
        ax.set_title(f"{result['session']}  ({len(rows)} updates)")
        ax.set_aspect("equal"); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(args.output / "track-centres.png", dpi=140)


if __name__ == "__main__":
    main()
