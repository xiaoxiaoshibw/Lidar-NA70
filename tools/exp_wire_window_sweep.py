"""Controlled causal experiment: fixed accumulation frame count vs speed/range-adaptive dynamic windowing.

Answers:
  1. How many overlaid frames (W = 1..25 at 10 Hz) perform best across:
     - REAL PCAPs (Mode A, S1 empty holdout + S2-S8 stationary 31-82 m + S9 moving 80->30 m,
       including S9 Far/Slow, Mid/Med, Near/Fast phase splits), BOTH Deskew OFF and Deskew ON;
     - SYNTHETIC controlled Speed (0.0..3.5 m/s) x Range/Density (Near-Dense vs Far-Sparse)
       and Maneuver (Continuous Accel, Abrupt Stop, Abrupt Reversal, Negatives) grids,
       calibrated to real NA70 support point density (~3.5-8.0 pts/frame).
  2. Whether a strictly causal dynamic window scheduler (speed-only vs range-only vs
     joint speed+range+acceleration adaptive) outperforms every fixed frame count.

Status of real PCAP outputs: REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
Status of synthetic outputs: SYNTHETIC (strictly segregated from real metrics).
Never modifies raw PCAPs, production na70_core defaults, or historical evidence directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    build_playground_scenario,
    load_playground_wire_config,
)
from na70_core.wire.synthetic import (  # noqa: E402
    PlaygroundSyntheticSequence,
    _assemble_playground_sequence,
    _person_blob,
    _sample_wire_frame,
)
from run_playground_wire_tracker import (  # noqa: E402
    audit_causal_invariants,
    compute_motion_metrics,
    decode_session,
    discover_sessions,
    sha256_file,
    summarize_session_rows,
)

DEFAULT_OUT_DIR = ROOT / "Plan/evidence/thin-wire/20261124-window-frames-sweep-v1"
DEFAULT_SESSIONS_DIR = ROOT / "radar_capture_data/20261116"

REAL_WINDOWS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]
SYNTH_WINDOWS = [1, 2, 3, 5, 8, 10, 12, 15, 20, 25]
SYNTH_SPEEDS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]

# S9 natural motion/range sub-phases (determined from physical range/speed timeline):
#   Phase 1 (Far / Slow-Med):   frames 0..220   (~80 -> 64 m, v_perp ~ 0.55-0.95 m/s)
#   Phase 2 (Mid / Medium):     frames 225..325 (~64 -> 52 m, v_perp ~ 0.95-1.25 m/s)
#   Phase 3 (Near / Fast):      frames 330..460 (~52 -> 30 m, v_perp ~ 1.30-1.84 m/s)
S9_PHASES = (
    ("far_slow", 0, 220),
    ("mid_med", 225, 325),
    ("near_fast", 330, 460),
)


# ---------------------------------------------------------------------------
# Causal dynamic window engine wrapper (experiment-only, never mutates na70_core)
# ---------------------------------------------------------------------------

class AdaptiveWindowWireEngine(PlaygroundWireEngine):
    """Subclass of PlaygroundWireEngine with pluggable strictly-causal window policy.

    The policy receives ONLY causal past state (`frame < current_frame`):
      * `is_locked`: bool (active track exists prior to current tick)
      * `speed_perp_mps`: float (prior track perpendicular speed)
      * `accel_perp_mps2`: float (causal finite-difference of prior `speed_perp_mps`)
      * `range_m`: float | None (prior track center range)
      * `deskew_eligible`: bool
      * `miss_count`: int (prior track consecutive misses)
      * `recent_fallback`: bool (whether previous tick had deskew fallback)
      * `no_target_streak`: int (consecutive unlocked ticks without detection)
    """

    def __init__(
        self,
        cfg,
        *,
        policy_fn: Callable[[dict], int] | None = None,
        fixed_window_frames: int | None = None,
    ):
        super().__init__(cfg, fixed_window_frames=fixed_window_frames)
        self._policy_fn = policy_fn
        self._prev_speed_perp: float | None = None
        self._prev_speed_time_s: float | None = None
        self._causal_accel_mps2: float = 0.0
        self._prev_deskew_fallback: bool = False
        self._unlocked_streak: int = 0

    def ingest_frame(self, frame_index: int, time_s: float, points_xyz: np.ndarray, **kwargs):
        if self._policy_fn is None:
            return super().ingest_frame(frame_index, time_s, points_xyz, **kwargs)

        # Peek whether this call will trigger an update tick (matching parent logic).
        step = self.cfg.window.update_step_frames
        force_update = bool(kwargs.get("force_update", False))
        will_tick = force_update or (
            self._last_update_frame is None
            or (frame_index - self._last_update_frame) >= step
        )
        if self.background.ready and will_tick:
            # Compute purely causal policy state BEFORE current frame updates tracker.
            trk = self.tracker.active
            # Account for hard direct-age expiry that parent enforces before window selection.
            if trk is not None and (frame_index - trk.last_direct_frame) > self.cfg.tracking.max_direct_age_frames:
                trk = None
            is_locked = trk is not None
            speed_perp = 0.0
            range_m = None
            miss_count = 0
            deskew_elig = False
            if trk is not None:
                v = np.asarray(trk.velocity_mps, dtype=np.float64)
                d = np.asarray(trk.direction, dtype=np.float64)
                dn = float(np.linalg.norm(d))
                if dn > 1e-9 and np.isfinite(v).all() and np.isfinite(d).all():
                    du = d / dn
                    vp = v - float(v @ du) * du
                    if trk.miss_count > self.cfg.tracking.velocity_decay_grace_misses:
                        dec = max(
                            0.0,
                            1.0 - self.cfg.tracking.velocity_decay_per_miss
                            * (trk.miss_count - self.cfg.tracking.velocity_decay_grace_misses),
                        )
                        vp = vp * dec
                    speed_perp = float(np.linalg.norm(vp))
                range_m = float(trk.center_range_m)
                miss_count = int(trk.miss_count)
                direct_age = int(frame_index) - int(trk.last_direct_frame)
                deskew_elig = bool(
                    self.cfg.deskew.enabled
                    and direct_age <= self.cfg.deskew.max_direct_age_frames
                    and int(trk.direct_hits) >= self.cfg.deskew.min_direct_hits
                    and speed_perp >= self.cfg.deskew.min_speed_mps
                )
            else:
                self._prev_speed_perp = None
                self._prev_speed_time_s = None
                self._causal_accel_mps2 = 0.0

            ctx = {
                "is_locked": is_locked,
                "speed_perp_mps": speed_perp,
                "accel_perp_mps2": float(self._causal_accel_mps2),
                "range_m": range_m,
                "deskew_eligible": deskew_elig,
                "miss_count": miss_count,
                "recent_fallback": bool(self._prev_deskew_fallback),
                "unlocked_streak": int(self._unlocked_streak),
                "deskew_enabled": bool(self.cfg.deskew.enabled),
            }
            chosen_w = max(1, min(self.cfg.window.max_buffered_frames, int(self._policy_fn(ctx))))
            # Pass chosen window via fixed_window_frames for this tick ONLY, keeping
            # parent's short-window safety fallback intact by restoring None if needed?
            # Note: parent checks `self.fixed_window_frames is None` for short-window fallback!
            # So instead of setting fixed_window_frames, we temporarily bind a custom window
            # via cfg override or monkey-safe attribute: wait - parent calls select_dynamic_window_frames
            # using `self.fixed_window_frames`. To preserve short-window fallback cleanly when
            # deskew fails on abrupt stop/reversal, we patch select_dynamic_window_frames ONLY
            # via our tick override helper below.
            self._tick_override_w = chosen_w
        else:
            self._tick_override_w = None

        row = self._ingest_with_tick_window(frame_index, time_s, points_xyz, **kwargs)
        if row is not None and row.get("status") != "BOOTSTRAP":
            # Update causal state from finished tick (only read on FUTURE ticks).
            if row["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED):
                self._unlocked_streak = 0
                vp_now = row.get("deskew_speed_perp_mps")
                if vp_now is None and self.tracker.active is not None:
                    v = np.asarray(self.tracker.active.velocity_mps, dtype=np.float64)
                    d = np.asarray(self.tracker.active.direction, dtype=np.float64)
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-9:
                        du = d / dn
                        vp_now = float(np.linalg.norm(v - float(v @ du) * du))
                if vp_now is not None and math.isfinite(float(vp_now)):
                    vp_f = float(vp_now)
                    if self._prev_speed_perp is not None and self._prev_speed_time_s is not None:
                        dt = float(time_s) - self._prev_speed_time_s
                        if dt >= 0.15:
                            inst_a = abs(vp_f - self._prev_speed_perp) / dt
                            self._causal_accel_mps2 = 0.5 * self._causal_accel_mps2 + 0.5 * inst_a
                    self._prev_speed_perp = vp_f
                    self._prev_speed_time_s = float(time_s)
                self._prev_deskew_fallback = bool(
                    row.get("deskew_eligible") and not row.get("deskew_applied")
                )
            else:
                self._unlocked_streak += 1
                self._prev_speed_perp = None
                self._prev_speed_time_s = None
                self._causal_accel_mps2 = 0.0
                self._prev_deskew_fallback = False
        return row

    def _ingest_with_tick_window(self, frame_index, time_s, points_xyz, **kwargs):
        if self._tick_override_w is None:
            return super().ingest_frame(frame_index, time_s, points_xyz, **kwargs)
        import na70_core.wire.pipeline as _pl
        orig_fn = _pl.select_dynamic_window_frames
        target_w = int(self._tick_override_w)
        _pl.select_dynamic_window_frames = lambda *a, **kw: target_w
        try:
            return super().ingest_frame(frame_index, time_s, points_xyz, **kwargs)
        finally:
            _pl.select_dynamic_window_frames = orig_fn


# ---------------------------------------------------------------------------
# Background cloning helper (100% bit-exact with seed_external_background)
# ---------------------------------------------------------------------------

def build_frozen_bg_blob(bg_frames: list[np.ndarray]) -> dict:
    cfg = load_playground_wire_config()
    tmpl = PlaygroundWireEngine(cfg)
    info = tmpl.seed_external_background(bg_frames)
    b = tmpl.background
    return {
        "bootstrap_frames_observed": b.bootstrap_frames_observed,
        "dilated_keys": b._dilated_keys,
        "raw_voxel_centers": b._raw_voxel_centers,
        "adj_keys": b._adj_keys,
        "adj_rotation": b._adj_rotation,
        "raw_voxel_count": b._raw_voxel_count,
        "ground_model": tmpl.ground_model,
        "info": info,
    }


def apply_frozen_bg(eng: PlaygroundWireEngine, bg_blob: dict) -> None:
    b = eng.background
    b.bootstrap_frames_observed = int(bg_blob["bootstrap_frames_observed"])
    b.ready = True
    b._dilated_keys = bg_blob["dilated_keys"]
    b._raw_voxel_centers = bg_blob["raw_voxel_centers"]
    b._adj_keys = bg_blob["adj_keys"]
    b._adj_rotation = bg_blob["adj_rotation"]
    b._raw_voxel_count = int(bg_blob["raw_voxel_count"])
    eng.ground_model = bg_blob["ground_model"]


def make_config(deskew_enabled: bool, window_frames: int = 10, max_window_span_s: float = 3.5):
    return load_playground_wire_config(
        overrides={
            "window": {
                "max_buffered_frames": 40,
                "min_frames": 1,
                "max_frames": 30,
            },
            "deskew": {
                "enabled": bool(deskew_enabled),
                "window_frames": max(2, int(window_frames)),
                "max_window_span_s": float(max_window_span_s),
            },
        }
    )


def summarize_phase_rows(rows: list[dict], f_lo: int, f_hi: int) -> dict:
    sub = [r for r in rows if f_lo <= int(r["frame"]) <= f_hi]
    meas = [r for r in sub if r["status"] == PLAYGROUND_STATUS_MEASURED]
    pred = [r for r in sub if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    lost = [r for r in sub if r["status"] == PLAYGROUND_STATUS_LOST]
    rms = [float(r["rms_orthogonal_m"]) for r in meas if r.get("rms_orthogonal_m") is not None]
    spans = [float(r["span_m"]) for r in meas if r.get("span_m") is not None]
    bins = [int(r["occupied_bins"]) for r in meas if r.get("occupied_bins") is not None]
    pts = [int(r["support_point_count"]) for r in meas if r.get("support_point_count") is not None]
    dsk_on = [r for r in sub if r.get("deskew_applied")]
    wins = [int(r.get("window_frames_requested", 0)) for r in sub]
    # Sub-phase forecast perp error (target frame may fall in or right after phase)
    by_f = {int(r["frame"]): r for r in rows}
    fc_perp = []
    for r in sub:
        if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("forecast_endpoints_m") and r.get("forecast_target_frame") in by_f:
            nxt = by_f[int(r["forecast_target_frame"])]
            if nxt["status"] == PLAYGROUND_STATUS_MEASURED and nxt.get("measured_segment_m"):
                p0 = np.asarray(nxt["measured_segment_m"][0], dtype=np.float64)
                p1 = np.asarray(nxt["measured_segment_m"][1], dtype=np.float64)
                sd = p1 - p0
                nrm = float(np.linalg.norm(sd))
                if nrm < 1e-9:
                    continue
                sd /= nrm
                nc = 0.5 * (p0 + p1)
                fc = 0.5 * (
                    np.asarray(r["forecast_endpoints_m"][0], dtype=np.float64)
                    + np.asarray(r["forecast_endpoints_m"][1], dtype=np.float64)
                )
                diff = fc - nc
                fc_perp.append(float(np.linalg.norm(diff - float(diff @ sd) * sd)))
    return {
        "updates": len(sub),
        "measured": len(meas),
        "predicted": len(pred),
        "lost": len(lost),
        "measured_rate": round(len(meas) / max(1, len(sub)), 4),
        "rms_median_m": round(float(np.median(rms)), 4) if rms else None,
        "span_median_m": round(float(np.median(spans)), 3) if spans else None,
        "bins_median": round(float(np.median(bins)), 1) if bins else None,
        "support_pts_median": round(float(np.median(pts)), 1) if pts else None,
        "forecast_perp_mean_m": round(float(np.mean(fc_perp)), 3) if fc_perp else None,
        "forecast_perp_median_m": round(float(np.median(fc_perp)), 3) if fc_perp else None,
        "deskew_applied": len(dsk_on),
        "window_mean": round(float(np.mean(wins)), 2) if wins else None,
    }


# ---------------------------------------------------------------------------
# Stage 1: Real PCAP Fixed-Window Sweep (parallelized across 9 sessions)
# ---------------------------------------------------------------------------

def _worker_real_session_fixed(args: tuple) -> dict:
    session_num, session_name, pcap_path_str, bg_blob, windows = args
    pcap_path = Path(pcap_path_str)
    _, frames = decode_session(pcap_path)
    start_frame = 300 if session_num == 1 else 0

    results = {}
    for deskew_on in (False, True):
        mode_key = "deskew_on" if deskew_on else "deskew_off"
        results[mode_key] = {}
        for w in windows:
            cfg = make_config(deskew_enabled=deskew_on, window_frames=max(2, w))
            eng = PlaygroundWireEngine(cfg, fixed_window_frames=w)
            apply_frozen_bg(eng, bg_blob)
            t0 = time.perf_counter()
            rows = []
            for f_idx, t_s, xyz in frames:
                if f_idx < start_frame:
                    continue
                row = eng.ingest_frame(f_idx, t_s, xyz)
                if row is not None:
                    rows.append(row)
            elapsed_s = time.perf_counter() - t0
            audit = audit_causal_invariants(
                rows, cfg.tracking.max_direct_age_frames,
                min_allowed_frame=start_frame, deskew_cfg=cfg.deskew,
            )
            summary = summarize_session_rows(rows)
            motion = compute_motion_metrics(rows, nominal_fps=cfg.window.nominal_fps)
            meas_rows = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
            supp_pts = [int(r["support_point_count"]) for r in meas_rows if r.get("support_point_count") is not None]
            entry = {
                "window_frames": w,
                "deskew_enabled": deskew_on,
                "elapsed_s": round(elapsed_s, 3),
                "summary": summary,
                "motion": motion,
                "support_pts_median": round(float(np.median(supp_pts)), 1) if supp_pts else None,
                "audit_passed": audit["passed"],
                "audit_violations": audit["violation_count"],
                "audit_sample": audit["violations"][:5],
            }
            if session_num == 9:
                entry["phases"] = {
                    pname: summarize_phase_rows(rows, flo, fhi)
                    for pname, flo, fhi in S9_PHASES
                }
            results[mode_key][str(w)] = entry
    return {
        "session": session_num,
        "session_name": session_name,
        "total_frames": len(frames),
        "start_frame": start_frame,
        "results": results,
    }


def run_real_fixed_sweep(out_dir: Path, sessions_dir: Path) -> dict:
    t_start = time.perf_counter()
    dirs = discover_sessions(sessions_dir)
    # Seed S1 0..299 background once in parent process
    _, s1_frames = decode_session(dirs[0] / "raw/lidar.pcap")
    bg_frames = [xyz for f, _, xyz in s1_frames if f < 300]
    bg_blob = build_frozen_bg_blob(bg_frames)
    print(f"[real_fixed] Frozen S1 0..299 background ready ({bg_blob['raw_voxel_count']} voxels). Launching 9 session workers...", flush=True)

    tasks = [
        (idx, d.name, str(d / "raw/lidar.pcap"), bg_blob, REAL_WINDOWS)
        for idx, d in enumerate(dirs, 1)
    ]
    sessions_out = {}
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 4)) as ex:
        fut_map = {ex.submit(_worker_real_session_fixed, t): t[0] for t in tasks}
        for fut in as_completed(fut_map):
            s_num = fut_map[fut]
            res = fut.result()
            sessions_out[str(s_num)] = res
            print(f"[real_fixed] Completed S{s_num} ({res['session_name']})", flush=True)

    # Verify all audits passed
    all_passed = True
    total_checked = 0
    for s_key, s_data in sessions_out.items():
        for m_key, w_dict in s_data["results"].items():
            for w_key, rec in w_dict.items():
                total_checked += rec["summary"]["updates"]
                if not rec["audit_passed"]:
                    all_passed = False
                    print(f"[AUDIT FAIL] S{s_key} {m_key} W={w_key}: {rec['audit_sample']}", flush=True)

    payload = {
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "windows": REAL_WINDOWS,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "audit_all_passed": all_passed,
        "audit_total_updates_checked": total_checked,
        "sessions": {k: sessions_out[k] for k in sorted(sessions_out, key=lambda x: int(x))},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "real_fixed_sweep.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[real_fixed] Saved {out_path} in {payload['elapsed_s']}s (audit_all_passed={all_passed}, updates={total_checked})", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 2: Controlled SYNTHETIC Speed x Range x Maneuver Sweep
# ---------------------------------------------------------------------------

def _build_realistic_const_vel_seq(
    name: str,
    *,
    range_m: float,
    speed_perp_mps: float,
    mean_pts_per_frame: float,
    noise_m: float = 0.045,
    angle_deg: float = 55.0,
    n_frames: int = 115,
    bootstrap_frames: int = 15,
    seed: int = 300,
) -> PlaygroundSyntheticSequence:
    """SYNTHETIC wire calibrated to real NA70 Poisson density & measurement noise."""
    rad = np.deg2rad(angle_deg)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    # Move roughly radially inward/lateral along perpendicular normal so range stays near target
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    vel = float(speed_perp_mps) * n_perp
    # Center the trajectory around x=range_m, y=0 so median range ~ range_m even at 3.5 m/s
    mid_active_s = (n_frames - bootstrap_frames) * 0.05
    c_mid = np.array([float(range_m), 0.0, 1.35], dtype=np.float64)
    c0 = c_mid - vel * mid_active_s

    def center_at(f: int) -> np.ndarray:
        af = max(0, f - bootstrap_frames)
        return c0 + vel * (af * 0.1)

    def fn(f, active_f, t_s, rng):
        c = center_at(f)
        n_pts = int(rng.poisson(mean_pts_per_frame))
        if n_pts <= 0:
            return np.empty((0, 3), dtype=np.float64)
        p0, p1 = c - 4.0 * d, c + 4.0 * d
        return _sample_wire_frame(p0, p1, n_pts, rng, noise_m=noise_m)

    seq = _assemble_playground_sequence(
        name, n_frames=n_frames, bootstrap_frames=bootstrap_frames,
        frame_fn=fn, has_wire=True, truth={}, expect={}, seed=seed, tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ center_at(f)).tolist() for f in range(n_frames)]
    return PlaygroundSyntheticSequence(
        name=seq.name,
        frames=seq.frames,
        times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames,
        has_wire=True,
        truth={
            **seq.truth,
            "range_nominal_m": float(range_m),
            "speed_perp_mps": float(speed_perp_mps),
            "mean_pts_per_frame": float(mean_pts_per_frame),
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": centers_sensor,
        },
        expect={},
    )


def _build_oscillating_accel_seq(
    name: str,
    *,
    range_m: float = 52.0,
    v_mean: float = 1.6,
    v_amp: float = 1.2,
    period_s: float = 4.0,
    mean_pts_per_frame: float = 5.5,
    noise_m: float = 0.045,
    n_frames: int = 135,
    bootstrap_frames: int = 15,
    seed: int = 401,
) -> PlaygroundSyntheticSequence:
    """SYNTHETIC sinusoidal acceleration wire: v(t) = v_mean + v_amp*sin(2*pi*t/T), a_max = 2*pi*v_amp/T."""
    rad = np.deg2rad(50.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    omega = 2.0 * math.pi / period_s
    # Integral of v_mean + v_amp*sin(omega*t) is v_mean*t + (v_amp/omega)*(1 - cos(omega*t))
    t_mid = (n_frames - bootstrap_frames) * 0.05
    s_mid = v_mean * t_mid + (v_amp / omega) * (1.0 - math.cos(omega * t_mid))
    c_mid = np.array([float(range_m), 0.0, 1.35], dtype=np.float64)
    c0 = c_mid - s_mid * n_perp

    def center_at(f: int) -> np.ndarray:
        t = max(0, f - bootstrap_frames) * 0.1
        s = v_mean * t + (v_amp / omega) * (1.0 - math.cos(omega * t))
        return c0 + s * n_perp

    def fn(f, active_f, t_s, rng):
        c = center_at(f)
        n_pts = int(rng.poisson(mean_pts_per_frame))
        if n_pts <= 0:
            return np.empty((0, 3), dtype=np.float64)
        return _sample_wire_frame(c - 4.0 * d, c + 4.0 * d, n_pts, rng, noise_m=noise_m)

    seq = _assemble_playground_sequence(
        name, n_frames=n_frames, bootstrap_frames=bootstrap_frames,
        frame_fn=fn, has_wire=True, truth={}, expect={}, seed=seed, tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    centers_sensor = [(R @ center_at(f)).tolist() for f in range(n_frames)]
    return PlaygroundSyntheticSequence(
        name=seq.name,
        frames=seq.frames,
        times_s=seq.times_s,
        bootstrap_frames=seq.bootstrap_frames,
        has_wire=True,
        truth={
            **seq.truth,
            "range_nominal_m": float(range_m),
            "v_mean_mps": float(v_mean),
            "v_amp_mps": float(v_amp),
            "a_max_mps2": round(float(v_amp * omega), 3),
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": centers_sensor,
        },
        expect={},
    )


def _build_realistic_abrupt_stop_seq(seed: int = 402) -> PlaygroundSyntheticSequence:
    """SYNTHETIC realistic-density wire: 2.5 m/s then abrupt stop to 0 m/s."""
    bootstrap_frames = 15
    n_frames = 120
    stop_af = 45
    c0 = np.array([56.0, -8.0, 1.35], dtype=np.float64)
    rad = np.deg2rad(45.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    vel = 2.5 * n_perp
    c_stop = c0 + vel * (stop_af * 0.1)

    def center_at(f: int) -> np.ndarray:
        af = max(0, f - bootstrap_frames)
        return c0 + vel * (af * 0.1) if af < stop_af else c_stop

    def fn(f, active_f, t_s, rng):
        c = center_at(f)
        n_pts = int(rng.poisson(5.5))
        p0, p1 = c - 4.0 * d, c + 4.0 * d
        wire = _sample_wire_frame(p0, p1, max(1, n_pts), rng, noise_m=0.045)
        h0 = _person_blob((p0[0], p0[1]), 0.0, 1.70, 22, rng)
        h1 = _person_blob((p1[0], p1[1]), 0.0, 1.68, 22, rng)
        return np.vstack([wire, h0, h1])

    seq = _assemble_playground_sequence(
        "realistic_abrupt_stop_2p5", n_frames=n_frames, bootstrap_frames=bootstrap_frames,
        frame_fn=fn, has_wire=True, truth={}, expect={}, seed=seed, tilt_deg=12.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    return PlaygroundSyntheticSequence(
        name=seq.name, frames=seq.frames, times_s=seq.times_s,
        bootstrap_frames=bootstrap_frames, has_wire=True,
        truth={
            **seq.truth,
            "event_frame": bootstrap_frames + stop_af,
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": [(R @ center_at(f)).tolist() for f in range(n_frames)],
        },
        expect={},
    )


def _build_realistic_reversal_seq(seed: int = 403) -> PlaygroundSyntheticSequence:
    """SYNTHETIC realistic-density wire: +2.4 m/s then abrupt reversal to -2.2 m/s."""
    bootstrap_frames = 15
    n_frames = 125
    rev_af = 45
    c0 = np.array([54.0, -8.0, 1.35], dtype=np.float64)
    rad = np.deg2rad(50.0)
    d = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)
    n_perp = np.array([-np.sin(rad), np.cos(rad), 0.0], dtype=np.float64)
    v_fwd = 2.4 * n_perp
    v_rev = -2.2 * n_perp
    c_turn = c0 + v_fwd * (rev_af * 0.1)

    def center_at(f: int) -> np.ndarray:
        af = max(0, f - bootstrap_frames)
        return c0 + v_fwd * (af * 0.1) if af < rev_af else c_turn + v_rev * ((af - rev_af) * 0.1)

    def fn(f, active_f, t_s, rng):
        c = center_at(f)
        n_pts = int(rng.poisson(5.5))
        if n_pts <= 0:
            return np.empty((0, 3), dtype=np.float64)
        return _sample_wire_frame(c - 4.0 * d, c + 4.0 * d, n_pts, rng, noise_m=0.045)

    seq = _assemble_playground_sequence(
        "realistic_reversal_2p4", n_frames=n_frames, bootstrap_frames=bootstrap_frames,
        frame_fn=fn, has_wire=True, truth={}, expect={}, seed=seed, tilt_deg=10.0,
    )
    R = np.asarray(seq.truth["R_world_to_sensor"], dtype=np.float64)
    return PlaygroundSyntheticSequence(
        name=seq.name, frames=seq.frames, times_s=seq.times_s,
        bootstrap_frames=bootstrap_frames, has_wire=True,
        truth={
            **seq.truth,
            "event_frame": bootstrap_frames + rev_af,
            "direction_sensor": (R @ d).tolist(),
            "per_frame_center_sensor_m": [(R @ center_at(f)).tolist() for f in range(n_frames)],
        },
        expect={},
    )


def _eval_synth_rows(seq: PlaygroundSyntheticSequence, rows: list[dict], cfg) -> dict:
    # Exclude bootstrap ticks from post-bootstrap metrics
    post = [r for r in rows if int(r["frame"]) >= seq.bootstrap_frames]
    meas = [r for r in post if r["status"] == PLAYGROUND_STATUS_MEASURED]
    pred = [r for r in post if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    lost = [r for r in post if r["status"] == PLAYGROUND_STATUS_LOST]
    locks = [r for r in post if r["status"] in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]
    audit = audit_causal_invariants(
        post, cfg.tracking.max_direct_age_frames, min_allowed_frame=seq.bootstrap_frames, deskew_cfg=cfg.deskew,
    )

    gt_perp = []
    gt_perp_all_tracked = []
    gt_ang = []
    rms_vals = [float(r["rms_orthogonal_m"]) for r in meas if r.get("rms_orthogonal_m") is not None]
    centers = seq.truth.get("per_frame_center_sensor_m")
    d_true_raw = seq.truth.get("direction_sensor")
    if centers is not None and d_true_raw is not None:
        d_true = np.asarray(d_true_raw, dtype=np.float64)
        d_true /= max(float(np.linalg.norm(d_true)), 1e-12)
        for r in locks:
            f = int(r["frame"])
            if f < len(centers) and r.get("center_m") is not None:
                diff = np.asarray(r["center_m"], dtype=np.float64) - np.asarray(centers[f], dtype=np.float64)
                pe = float(np.linalg.norm(diff - float(diff @ d_true) * d_true))
                gt_perp_all_tracked.append(pe)
                if r["status"] == PLAYGROUND_STATUS_MEASURED:
                    gt_perp.append(pe)
                    if r.get("direction") is not None:
                        de = np.asarray(r["direction"], dtype=np.float64)
                        de /= max(float(np.linalg.norm(de)), 1e-12)
                        gt_ang.append(float(np.degrees(np.arccos(min(1.0, abs(float(de @ d_true)))))))

    # Post-event recovery metrics for abrupt stop / reversal
    event_f = seq.truth.get("event_frame")
    post_event = None
    if event_f is not None:
        ev_rows = [r for r in post if int(r["frame"]) >= int(event_f)]
        ev_meas = [r for r in ev_rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
        ev_lost = [r for r in ev_rows if r["status"] == PLAYGROUND_STATUS_LOST]
        ev_errs = []
        if centers is not None and d_true_raw is not None:
            d_true = np.asarray(d_true_raw, dtype=np.float64)
            d_true /= max(float(np.linalg.norm(d_true)), 1e-12)
            for r in ev_meas:
                f = int(r["frame"])
                if f < len(centers) and r.get("center_m") is not None:
                    diff = np.asarray(r["center_m"], dtype=np.float64) - np.asarray(centers[f], dtype=np.float64)
                    ev_errs.append(float(np.linalg.norm(diff - float(diff @ d_true) * d_true)))
        post_event = {
            "updates": len(ev_rows),
            "measured": len(ev_meas),
            "lost": len(ev_lost),
            "gt_perp_median_m": round(float(np.median(ev_errs)), 4) if ev_errs else None,
            "gt_perp_max_m": round(float(np.max(ev_errs)), 4) if ev_errs else None,
        }

    wins = [int(r.get("window_frames_requested", 0)) for r in post]
    dsk_on = sum(1 for r in post if r.get("deskew_applied"))
    dsk_fb = sum(1 for r in post if r.get("deskew_eligible") and not r.get("deskew_applied"))
    return {
        "updates": len(post),
        "measured": len(meas),
        "predicted": len(pred),
        "lost": len(lost),
        "locks": len(locks),
        "measured_rate": round(len(meas) / max(1, len(post)), 4),
        "rms_median_m": round(float(np.median(rms_vals)), 4) if rms_vals else None,
        "gt_perp_err_median_m": round(float(np.median(gt_perp)), 4) if gt_perp else None,
        "gt_perp_err_p95_m": round(float(np.quantile(gt_perp, 0.95)), 4) if gt_perp else None,
        "gt_perp_all_tracked_median_m": round(float(np.median(gt_perp_all_tracked)), 4) if gt_perp_all_tracked else None,
        "gt_angle_err_median_deg": round(float(np.median(gt_ang)), 3) if gt_ang else None,
        "deskew_applied": int(dsk_on),
        "deskew_fallback": int(dsk_fb),
        "window_mean": round(float(np.mean(wins)), 2) if wins else None,
        "post_event": post_event,
        "audit_passed": audit["passed"],
    }


def _build_all_synth_scenarios() -> list[tuple[str, str, PlaygroundSyntheticSequence]]:
    """Return list of (group, key, sequence)."""
    items: list[tuple[str, str, PlaygroundSyntheticSequence]] = []
    # Grid 2A: Near/Dense (~35 m, Poisson 8.0 pts/f) & Far/Sparse (~75 m, Poisson 3.5 pts/f)
    for idx_s, spd in enumerate(SYNTH_SPEEDS):
        items.append((
            "near_dense",
            f"near_v{spd:.1f}",
            _build_realistic_const_vel_seq(
                f"near_dense_v{spd:.1f}", range_m=35.0, speed_perp_mps=spd,
                mean_pts_per_frame=8.0, seed=310 + idx_s,
            ),
        ))
        items.append((
            "far_sparse",
            f"far_v{spd:.1f}",
            _build_realistic_const_vel_seq(
                f"far_sparse_v{spd:.1f}", range_m=75.0, speed_perp_mps=spd,
                mean_pts_per_frame=3.5, seed=350 + idx_s,
            ),
        ))
    # Grid 2B: Non-constant velocity / maneuver stress + negatives
    items.append(("maneuver", "accel_osc_1p9", _build_oscillating_accel_seq("accel_osc_1p9", seed=401)))
    items.append(("maneuver", "abrupt_stop_2p5", _build_realistic_abrupt_stop_seq(seed=402)))
    items.append(("maneuver", "reversal_2p4", _build_realistic_reversal_seq(seed=403)))
    items.append(("negative", "two_runners_neg", build_playground_scenario("no_rope_two_runners_negative")))
    items.append(("negative", "ped_goal_fence_neg", build_playground_scenario("no_rope_pedestrian_near_goal_fence_negative")))
    return items


def _worker_synth_scenario_fixed(args: tuple) -> dict:
    group, key, seq, windows = args
    out = {}
    for deskew_on in (False, True):
        m_key = "deskew_on" if deskew_on else "deskew_off"
        out[m_key] = {}
        for w in windows:
            cfg = load_playground_wire_config(
                overrides={
                    "background": {"bootstrap_frames": seq.bootstrap_frames},
                    "window": {"max_buffered_frames": 40, "min_frames": 1, "max_frames": 30},
                    "deskew": {
                        "enabled": bool(deskew_on),
                        "window_frames": max(2, int(w)),
                        "max_window_span_s": 3.5,
                    },
                }
            )
            eng = PlaygroundWireEngine(cfg, fixed_window_frames=w)
            rows = []
            for f_idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
                r = eng.ingest_frame(f_idx, t_s, pts)
                if r is not None:
                    rows.append(r)
            out[m_key][str(w)] = _eval_synth_rows(seq, rows, cfg)
    return {
        "group": group,
        "key": key,
        "name": seq.name,
        "has_wire": seq.has_wire,
        "truth_meta": {k: v for k, v in seq.truth.items() if k != "per_frame_center_sensor_m"},
        "results": out,
    }


def run_synth_fixed_sweep(out_dir: Path) -> dict:
    t0 = time.perf_counter()
    scenarios = _build_all_synth_scenarios()
    print(f"[synth_fixed] Launching {len(scenarios)} synthetic scenarios x {len(SYNTH_WINDOWS)} windows x 2 modes...", flush=True)
    tasks = [(g, k, seq, SYNTH_WINDOWS) for g, k, seq in scenarios]
    results = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        fut_map = {ex.submit(_worker_synth_scenario_fixed, t): t[1] for t in tasks}
        for fut in as_completed(fut_map):
            res = fut.result()
            results[res["key"]] = res
            print(f"[synth_fixed] Completed {res['key']} ({res['group']})", flush=True)

    all_passed = all(
        rec["audit_passed"]
        for s in results.values()
        for m in s["results"].values()
        for rec in m.values()
    )
    payload = {
        "classification": "SYNTHETIC",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "windows": SYNTH_WINDOWS,
        "speeds_mps": SYNTH_SPEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "audit_all_passed": all_passed,
        "scenarios": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synth_fixed_sweep.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[synth_fixed] Saved {out_path} in {payload['elapsed_s']}s (audit_all_passed={all_passed})", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stage 3: Strictly Causal Dynamic Window Policies (Real 9 Sessions + Synth)
# ---------------------------------------------------------------------------

def _policy_p0_v2_current(ctx: dict) -> int:
    """Current production v2 scheduler: unlocked=5, static<45=5, static>=45=8, deskew=flat 10."""
    if not ctx["is_locked"]:
        return 5
    if ctx["deskew_eligible"]:
        return 10
    if ctx["speed_perp_mps"] >= 0.35:
        return 5
    r = ctx["range_m"]
    if r is not None and r >= 45.0:
        return 8
    return 5


def _policy_p1_speed_only_nodeskew(ctx: dict) -> int:
    """Speed-only dynamic window WITHOUT velocity deskew (smear budget v*T <= ~0.45 m)."""
    if not ctx["is_locked"]:
        return 5
    v = ctx["speed_perp_mps"]
    if v < 0.35:
        return 12
    if v < 0.90:
        return 8
    if v < 1.50:
        return 5
    return 3


def _policy_p2_speed_only_deskew(ctx: dict) -> int:
    """Speed-only dynamic window WITH velocity deskew (ignores range)."""
    if not ctx["is_locked"]:
        return 5
    v = ctx["speed_perp_mps"]
    if v < 0.35:
        return 12
    if not ctx["deskew_eligible"]:
        return 5
    if v < 1.30:
        return 12
    if v < 2.20:
        return 10
    return 7


def _policy_p3_range_only_deskew(ctx: dict) -> int:
    """Range-only dynamic window WITH velocity deskew (ignores speed magnitude once locked)."""
    if not ctx["is_locked"]:
        return 5
    r = ctx["range_m"]
    if r is None or r < 45.0:
        return 5 if ctx["speed_perp_mps"] < 0.35 else 8
    if r < 62.0:
        return 10
    return 15


def _policy_p4_speed_range_deskew(ctx: dict) -> int:
    """Joint Speed + Range causal scheduler WITH velocity deskew."""
    if not ctx["is_locked"]:
        return 5
    r = ctx["range_m"] if ctx["range_m"] is not None else 50.0
    v = ctx["speed_perp_mps"]
    # Static regime: zero motion smear -> purely range/density driven.
    if v < 0.35:
        if r < 45.0:
            return 5
        if r < 62.0:
            return 10
        return 15
    # Moving but deskew not yet eligible (e.g. 1st hit): keep short un-deskewed window.
    if not ctx["deskew_eligible"]:
        return 5 if r < 62.0 else 8
    # Moving WITH deskew: range sets density need, speed caps velocity-error smear.
    w_base = 8 if r < 45.0 else (10 if r < 60.0 else 14)
    if v < 1.10:
        w_cap = 14
    elif v < 1.80:
        w_cap = 10
    elif v < 2.50:
        w_cap = 8
    else:
        w_cap = 6
    w_floor = 8 if r >= 60.0 else 5
    return int(max(w_floor, min(w_base, w_cap)))


def _policy_p5_joint_speed_range_accel(ctx: dict) -> int:
    """Joint Speed + Range + Causal Acceleration/Fallback maneuver protection WITH deskew."""
    w = _policy_p4_speed_range_deskew(ctx)
    if not ctx["is_locked"] or not ctx["deskew_eligible"]:
        return w
    r = ctx["range_m"] if ctx["range_m"] is not None else 50.0
    a = ctx["accel_perp_mps2"]
    # Under strong causal acceleration (0.5*a*T^2 smear) or recent deskew fallback, shrink window.
    shrink = 0
    if ctx["recent_fallback"] or ctx["miss_count"] >= 1:
        shrink = max(shrink, 4)
    if a >= 1.2:
        shrink = max(shrink, 4)
    elif a >= 0.7:
        shrink = max(shrink, 2)
    w_floor = 8 if r >= 65.0 else 5
    return int(max(w_floor, w - shrink))


def _policy_p6_speed_range_init8(ctx: dict) -> int:
    """Recommended joint Speed + Range causal scheduler (init=8f, deskew ON)."""
    if not ctx["is_locked"]:
        return 8
    r = ctx["range_m"] if ctx["range_m"] is not None else 50.0
    v = ctx["speed_perp_mps"]
    # Static regime: zero motion smear -> range-driven density tiers.
    if v < 0.35:
        if r < 45.0:
            return 5
        if r < 62.0:
            return 10
        return 15
    # Moving before deskew eligible (1st hit): safe medium-short window.
    if not ctx["deskew_eligible"]:
        return 8 if r >= 60.0 else 5
    # Moving WITH deskew: far-slow gets extra density; faster speeds cap residual error & maneuver smear.
    if v >= 2.60:
        return 8 if r >= 60.0 else 6
    if v >= 1.90:
        return 8
    if r >= 60.0 and v < 1.20:
        return 14
    return 10


def _policy_p7_speed_range_init10(ctx: dict) -> int:
    """Variant of P6 with init=10f (tests 8f vs 10f acquisition trade-off)."""
    if not ctx["is_locked"]:
        return 10
    return _policy_p6_speed_range_init8(ctx)


DYNAMIC_POLICIES: list[tuple[str, str, bool, Callable[[dict], int]]] = [
    ("P0_v2_current", "现行 v2 动态 (5/8/平10f)", True, _policy_p0_v2_current),
    ("P1_speed_nodeskew", "仅按速度动态 (去畸变关)", False, _policy_p1_speed_only_nodeskew),
    ("P2_speed_deskew", "仅按速度动态 (去畸变开)", True, _policy_p2_speed_only_deskew),
    ("P3_range_deskew", "仅按距离动态 (去畸变开)", True, _policy_p3_range_only_deskew),
    ("P4_speed_range", "速度+距离动态 init=5f (去畸变开)", True, _policy_p4_speed_range_deskew),
    ("P5_speed_range_accel", "速度+距离+加速度动态 (去畸变开)", True, _policy_p5_joint_speed_range_accel),
    ("P6_speed_range_init8", "速度+距离动态 init=8f (去畸变开)", True, _policy_p6_speed_range_init8),
    ("P7_speed_range_init10", "速度+距离动态 init=10f (去畸变开)", True, _policy_p7_speed_range_init10),
]


def _worker_real_session_dynamic(args: tuple) -> dict:
    session_num, session_name, pcap_path_str, bg_blob = args
    _, frames = decode_session(Path(pcap_path_str))
    start_frame = 300 if session_num == 1 else 0
    out = {}
    for pid, label, deskew_on, fn in DYNAMIC_POLICIES:
        cfg = make_config(deskew_enabled=deskew_on, window_frames=10, max_window_span_s=3.5)
        eng = AdaptiveWindowWireEngine(cfg, policy_fn=fn)
        apply_frozen_bg(eng, bg_blob)
        t0 = time.perf_counter()
        rows = []
        for f_idx, t_s, xyz in frames:
            if f_idx < start_frame:
                continue
            r = eng.ingest_frame(f_idx, t_s, xyz)
            if r is not None:
                rows.append(r)
        elapsed_s = time.perf_counter() - t0
        audit = audit_causal_invariants(
            rows, cfg.tracking.max_direct_age_frames,
            min_allowed_frame=start_frame, deskew_cfg=cfg.deskew,
        )
        summary = summarize_session_rows(rows)
        motion = compute_motion_metrics(rows, nominal_fps=cfg.window.nominal_fps)
        wins = [int(r.get("window_frames_requested", 0)) for r in rows]
        entry = {
            "policy_id": pid,
            "label": label,
            "deskew_enabled": deskew_on,
            "elapsed_s": round(elapsed_s, 3),
            "summary": summary,
            "motion": motion,
            "window_mean": round(float(np.mean(wins)), 2) if wins else None,
            "audit_passed": audit["passed"],
            "audit_violations": audit["violation_count"],
        }
        if session_num == 9:
            entry["phases"] = {
                pname: summarize_phase_rows(rows, flo, fhi)
                for pname, flo, fhi in S9_PHASES
            }
            entry["timeline"] = [
                {
                    "frame": int(r["frame"]),
                    "status": r["status"],
                    "window_req": int(r.get("window_frames_requested", 0)),
                    "window_act": int(r.get("window_frames_actual", 0)),
                    "range_m": r.get("center_range_m"),
                    "v_perp": r.get("deskew_speed_perp_mps"),
                    "rms_m": r.get("rms_orthogonal_m"),
                    "deskew_applied": bool(r.get("deskew_applied", False)),
                }
                for r in rows
            ]
        out[pid] = entry
    return {
        "session": session_num,
        "session_name": session_name,
        "policies": out,
    }


def _worker_synth_scenario_dynamic(args: tuple) -> dict:
    group, key, seq = args
    out = {}
    for pid, label, deskew_on, fn in DYNAMIC_POLICIES:
        cfg = load_playground_wire_config(
            overrides={
                "background": {"bootstrap_frames": seq.bootstrap_frames},
                "window": {"max_buffered_frames": 40, "min_frames": 1, "max_frames": 30},
                "deskew": {
                    "enabled": bool(deskew_on),
                    "window_frames": 10,
                    "max_window_span_s": 3.5,
                },
            }
        )
        eng = AdaptiveWindowWireEngine(cfg, policy_fn=fn)
        rows = []
        for f_idx, (pts, t_s) in enumerate(zip(seq.frames, seq.times_s)):
            r = eng.ingest_frame(f_idx, t_s, pts)
            if r is not None:
                rows.append(r)
        out[pid] = _eval_synth_rows(seq, rows, cfg)
    return {
        "group": group,
        "key": key,
        "name": seq.name,
        "has_wire": seq.has_wire,
        "policies": out,
    }


def run_dynamic_policies(out_dir: Path, sessions_dir: Path) -> dict:
    t0 = time.perf_counter()
    dirs = discover_sessions(sessions_dir)
    _, s1_frames = decode_session(dirs[0] / "raw/lidar.pcap")
    bg_frames = [xyz for f, _, xyz in s1_frames if f < 300]
    bg_blob = build_frozen_bg_blob(bg_frames)

    print(f"[dynamic] Running {len(DYNAMIC_POLICIES)} causal dynamic policies on 9 real sessions...", flush=True)
    real_tasks = [
        (idx, d.name, str(d / "raw/lidar.pcap"), bg_blob)
        for idx, d in enumerate(dirs, 1)
    ]
    real_out = {}
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 4)) as ex:
        fut_map = {ex.submit(_worker_real_session_dynamic, t): t[0] for t in real_tasks}
        for fut in as_completed(fut_map):
            res = fut.result()
            real_out[str(res["session"])] = res
            print(f"[dynamic] Real S{res['session']} done", flush=True)

    print(f"[dynamic] Running {len(DYNAMIC_POLICIES)} causal dynamic policies on 21 synthetic scenarios...", flush=True)
    scenarios = _build_all_synth_scenarios()
    synth_out = {}
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 4)) as ex:
        fut_map = {ex.submit(_worker_synth_scenario_dynamic, s): s[1] for s in scenarios}
        for fut in as_completed(fut_map):
            res = fut.result()
            synth_out[res["key"]] = res

    # Strict causality future-perturbation test on P5 policy
    seq_test = _build_oscillating_accel_seq("causality_check", seed=999)
    cfg_t = load_playground_wire_config(
        overrides={
            "background": {"bootstrap_frames": seq_test.bootstrap_frames},
            "window": {"max_buffered_frames": 40, "min_frames": 1, "max_frames": 30},
            "deskew": {"enabled": True, "window_frames": 10, "max_window_span_s": 3.5},
        }
    )
    cutoff = 65
    e_a = AdaptiveWindowWireEngine(cfg_t, policy_fn=_policy_p5_joint_speed_range_accel)
    e_b = AdaptiveWindowWireEngine(cfg_t, policy_fn=_policy_p5_joint_speed_range_accel)
    ra_list, rb_list = [], []
    for f_idx, (pts, t_s) in enumerate(zip(seq_test.frames, seq_test.times_s)):
        ra = e_a.ingest_frame(f_idx, t_s, pts)
        pts_b = pts if f_idx <= cutoff else np.vstack([pts, np.full((30, 3), 88.0)])
        rb = e_b.ingest_frame(f_idx, t_s, pts_b)
        if ra is not None:
            ra_list.append(ra)
        if rb is not None:
            rb_list.append(rb)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "processing_ms"} for r in rs if r["frame"] <= cutoff]
    future_invariance_ok = (strip(ra_list) == strip(rb_list))
    assert future_invariance_ok, "CAUSALITY VIOLATION: future frames altered past dynamic window output!"

    real_audit_ok = all(
        rec["audit_passed"]
        for s in real_out.values()
        for rec in s["policies"].values()
    )
    synth_audit_ok = all(
        rec["audit_passed"]
        for s in synth_out.values()
        for rec in s["policies"].values()
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "policy_meta": [
            {"id": pid, "label": label, "deskew_enabled": dsk}
            for pid, label, dsk, _ in DYNAMIC_POLICIES
        ],
        "causality_future_invariance_passed": future_invariance_ok,
        "real_audit_all_passed": real_audit_ok,
        "synth_audit_all_passed": synth_audit_ok,
        "real_classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "real_sessions": {k: real_out[k] for k in sorted(real_out, key=lambda x: int(x))},
        "synth_classification": "SYNTHETIC",
        "synth_scenarios": synth_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dynamic_policies.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dynamic] Saved {out_path} in {payload['elapsed_s']}s (real_audit={real_audit_ok}, synth_audit={synth_audit_ok}, future_inv={future_invariance_ok})", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Fixed vs Dynamic Window Frame-Overlay Experiment")
    parser.add_argument("--stage", choices=["real_fixed", "synth_fixed", "all_fixed", "dynamic"], default="all_fixed")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    args = parser.parse_args()

    if args.stage in ("real_fixed", "all_fixed"):
        run_real_fixed_sweep(args.out_dir, args.sessions_dir)
    if args.stage in ("synth_fixed", "all_fixed"):
        run_synth_fixed_sweep(args.out_dir)
    if args.stage == "dynamic":
        run_dynamic_policies(args.out_dir, args.sessions_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
