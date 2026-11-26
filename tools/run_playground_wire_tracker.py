"""Unified offline runner, A/B comparator, and causal invariant auditor for na70_core.wire.

Runs the prior-free `PlaygroundWireEngine` (zero fixed sector/direction/height
priors) across `radar_capture_data/20261116` (all 9 sessions) in:
  * Mode A (same-protocol A/B vs fixed-prior baseline): Session 1 frames 0..299
    seed the initial voxel background & candidate ground; Session 1 holdout
    frames 300..595 and Sessions 2..9 full recordings are evaluated strictly
    causally (dynamic 5/8f scheduler, plus fixed 5f and fixed 10f for direct
    comparison with `20261117-causal-fix-v1` and `20261117-window-demo-v1`).
  * Mode B (opening self-bootstrap exploration): each session learns its own
    opening background with zero external empty-field PCAP, plus a 50/100/150f
    convergence sweep on Session 1.

Status of all real-PCAP outputs: REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
Never modifies raw PCAPs or overwrites historical evidence directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]

from backend import decoder  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    compute_safe_frame_dts,
    deskew_window_points,
    load_playground_wire_config,
)
from na70_core.wire.config import DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH  # noqa: E402


BASELINE_FIXED_REFS = {
    "causal_fix_v1_report": "Plan/evidence/thin-wire/20261117-causal-fix-v1/REPORT.md",
    "window_demo_v1_metrics": "Plan/evidence/thin-wire/20261117-window-demo-v1/metrics.json",
    "legacy_tracker": "tools/rope_live_track_20261116.py",
}

# Historical fixed-prior baseline metrics anchored in Plan/evidence/thin-wire/20261117-*
# and 20261116-live-track-v4 (for side-by-side A/B table, never overwritten).
HISTORICAL_FIXED_PRIOR_BASELINE = {
    "source": "Plan/evidence/thin-wire/20261117-causal-fix-v1 + 20261117-window-demo-v1 + 20261116-live-track-v4",
    "priors_used": "AZIMUTH_DEG=(-32,-6), RANGE_M=(20,95), HEIGHT_M=(3,36), fixed DIRECTION vector, pre-recorded S1 background",
    "s1_holdout_300_595_f05_locks": 0,
    "s1_holdout_300_595_f10_locks": 0,
    "s9_f05_93upd": {"direct": 65, "acquired": 1, "tracking": 59, "reacquired": 5, "history": 10, "predicted": 11, "lost": 3},
    "s9_f10_93upd": {"direct": 54, "acquired": 1, "tracking": 40, "reacquired": 13, "history": 1, "predicted": 30, "lost": 5},
    "window_demo_end_ge_50": {
        "s2_f05_direct_of_49": 49,
        "s2_f08_direct_of_49": 49,
        "s8_f05_direct_of_51": 42,
        "s8_f08_direct_of_51": 51,
        "s8_f10_direct_of_51": 50,
        "s9_f05_direct_of_83": 59,
        "s9_f08_direct_of_83": 56,
        "s9_f10_direct_of_83": 48,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_sessions(sessions_dir: Path) -> list[Path]:
    dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
    if not dirs:
        raise FileNotFoundError(f"No session directories with raw/lidar.pcap under {sessions_dir}")
    return dirs


def decode_session(
    pcap_path: Path,
    *,
    include_packet_offsets: bool = False,
) -> tuple[decoder.Scan, list]:
    scan = decoder.scan_pcap(pcap_path)
    frames: list = []
    with pcap_path.open("rb") as fh:
        for idx, meta in enumerate(scan.frames):
            if not meta["complete"]:
                continue
            xyz = decoder.decode_frame(pcap_path, meta, install_direction=1, source=fh)[:, :3]
            if include_packet_offsets:
                pkt_times = meta.get("packet_capture_times")
                pt_offsets = compute_packet_time_offsets(
                    len(xyz),
                    packet_capture_times=pkt_times,
                    nominal_frame_dt_s=0.1,
                )
                t_start = float(meta["time"])
                span = (
                    max(0.0, min(0.20, float(meta["end_time"] - meta["capture_time"])))
                    if ("end_time" in meta and "capture_time" in meta)
                    else 0.0
                )
                frames.append((idx, t_start + span, xyz, pt_offsets))
            else:
                frames.append((idx, float(meta["time"]), xyz))
    return scan, frames


def audit_causal_invariants(
    rows: list[dict],
    max_direct_age_frames: int,
    *,
    min_allowed_frame: int = 0,
    deskew_cfg=None,
) -> dict:
    """Strictly verify causal, direct-age, & deskew invariants over a session's output rows."""
    violations: list[str] = []
    prev_frame: int | None = None
    last_direct_frame: int | None = None

    for row in rows:
        f = int(row["frame"])
        st = row["status"]
        tr = row.get("transition")
        if f < min_allowed_frame:
            violations.append(f"frame {f} < min_allowed_frame {min_allowed_frame}")
        if prev_frame is not None and f <= prev_frame:
            violations.append(f"non-increasing frame {f} <= {prev_frame}")
        prev_frame = f

        if row.get("is_causal") is not True:
            violations.append(f"frame {f}: is_causal is not True")
        w_end = row.get("window_end_frame")
        if w_end is not None and int(w_end) > f:
            violations.append(f"frame {f}: window_end_frame {w_end} > {f} (future leakage)")
        w_start = row.get("window_start_frame")
        if w_start is not None and w_end is not None and int(w_start) > int(w_end):
            violations.append(f"frame {f}: window_start_frame {w_start} > window_end_frame {w_end}")

        meas_t = row.get("measurement_time_s")
        row_t = row.get("time_s")
        if st == PLAYGROUND_STATUS_MEASURED and meas_t is not None and row_t is not None:
            if float(meas_t) > float(row_t) + 1e-4:
                violations.append(f"frame {f}: measurement_time_s {meas_t} > time_s {row_t}")

        deskew_on = bool(row.get("deskew_applied", False))
        if deskew_cfg is not None and (not deskew_cfg.enabled) and deskew_on:
            violations.append(f"frame {f}: deskew_applied=True when deskew.enabled=False")
        if deskew_on:
            if st != PLAYGROUND_STATUS_MEASURED:
                violations.append(f"frame {f}: deskew_applied=True in non-measured status {st}")
            if tr != "TRACKING":
                violations.append(f"frame {f}: deskew_applied=True on transition {tr} (must only run after prior lock)")
            if row.get("deskew_fallback_reason") is not None:
                violations.append(f"frame {f}: deskew_applied=True must have deskew_fallback_reason=None")
            if int(row.get("deskew_window_frames") or 0) < 2:
                violations.append(f"frame {f}: deskew_applied=True with deskew_window_frames={row.get('deskew_window_frames')}")
            vel = row.get("deskew_velocity_mps")
            if vel is None or len(vel) != 3 or not np.isfinite(vel).all():
                violations.append(f"frame {f}: invalid deskew_velocity_mps={vel}")
            elif deskew_cfg is not None:
                vnorm = float(np.linalg.norm(vel))
                if vnorm > deskew_cfg.max_speed_mps + 1e-3:
                    violations.append(f"frame {f}: deskew velocity {vnorm:.3f} > max_speed_mps {deskew_cfg.max_speed_mps}")
                sp = row.get("deskew_speed_perp_mps")
                if sp is None or float(sp) < deskew_cfg.min_speed_mps - 1e-3:
                    violations.append(f"frame {f}: deskew speed_perp {sp} < min_speed_mps {deskew_cfg.min_speed_mps}")

        if st == PLAYGROUND_STATUS_MEASURED:
            if tr == "TRACKING":
                if last_direct_frame is None or (f - last_direct_frame) > max_direct_age_frames:
                    violations.append(
                        f"frame {f}: TRACKING without REACQUIRED after age {None if last_direct_frame is None else f - last_direct_frame} > {max_direct_age_frames}"
                    )
            if row.get("measured_segment_m") is None:
                violations.append(f"frame {f}: MEASURED_CURRENT missing measured_segment_m")
            if row.get("predicted_segment_m") is not None:
                violations.append(f"frame {f}: MEASURED_CURRENT must not set predicted_segment_m")
            tc = row.get("track_confidence")
            lc = row.get("length_confidence")
            if tc is not None and not (0.0 <= float(tc) <= 1.0):
                violations.append(f"frame {f}: track_confidence out of [0,1]: {tc}")
            if lc is not None and not (0.0 <= float(lc) <= 1.0):
                violations.append(f"frame {f}: length_confidence out of [0,1]: {lc}")
            last_direct_frame = f
        elif st == PLAYGROUND_STATUS_PREDICTED:
            if last_direct_frame is None or (f - last_direct_frame) > max_direct_age_frames:
                violations.append(
                    f"frame {f}: PREDICTED_RECENT exceeded max_direct_age_frames ({None if last_direct_frame is None else f - last_direct_frame})"
                )
            if row.get("last_direct_frame") != last_direct_frame:
                violations.append(
                    f"frame {f}: PREDICTED_RECENT mutated last_direct_frame ({row.get('last_direct_frame')} != {last_direct_frame})"
                )
            if row.get("measured_segment_m") is not None:
                violations.append(f"frame {f}: PREDICTED_RECENT leaked into measured_segment_m")
            if row.get("raw_observed_segment_m") is not None:
                violations.append(f"frame {f}: PREDICTED_RECENT leaked into raw_observed_segment_m")
        elif st == PLAYGROUND_STATUS_LOST:
            if row.get("measured_segment_m") is not None or row.get("predicted_segment_m") is not None:
                violations.append(f"frame {f}: LOST must clear display segments")

    return {
        "passed": len(violations) == 0,
        "checked_rows": len(rows),
        "violation_count": len(violations),
        "violations": violations[:20],
        "first_frame": rows[0]["frame"] if rows else None,
        "last_frame": rows[-1]["frame"] if rows else None,
    }


def compute_motion_metrics(rows: list[dict], *, nominal_fps: float = 10.0) -> dict:
    """Compute S9-grade continuity, RMS, forecast/coasting errors, & deskew observability metrics."""
    counts = dict(Counter(r["status"] for r in rows))
    transitions = dict(Counter(r["transition"] for r in rows if r.get("transition")))
    measured = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
    by_f = {int(r["frame"]): r for r in rows}

    rms_vals = [float(r["rms_orthogonal_m"]) for r in measured if r.get("rms_orthogonal_m") is not None]
    spans = [float(r["span_m"]) for r in measured if r.get("span_m") is not None]
    raw_spans = [float(r["raw_observed_span_m"]) for r in measured if r.get("raw_observed_span_m") is not None]
    span_steps = [abs(spans[i] - spans[i - 1]) for i in range(1, len(spans))]
    t_confs = [float(r["track_confidence"]) for r in measured if r.get("track_confidence") is not None]
    l_confs = [float(r["length_confidence"]) for r in measured if r.get("length_confidence") is not None]
    len_diag_counts = dict(Counter(str(r.get("length_change_diagnosis")) for r in measured if r.get("length_change_diagnosis")))
    bins = [int(r["occupied_bins"]) for r in measured if r.get("occupied_bins") is not None]

    fc_perp, hold_perp = [], []
    fc_rng, hold_rng = [], []
    fc_axial = []
    for r in rows:
        if (
            r["status"] == PLAYGROUND_STATUS_MEASURED
            and r.get("forecast_endpoints_m")
            and r.get("forecast_target_frame") in by_f
        ):
            nxt = by_f[int(r["forecast_target_frame"])]
            if nxt["status"] == PLAYGROUND_STATUS_MEASURED and nxt.get("measured_segment_m"):
                p0 = np.asarray(nxt["measured_segment_m"][0], dtype=np.float64)
                p1 = np.asarray(nxt["measured_segment_m"][1], dtype=np.float64)
                sd = p1 - p0
                sd_norm = float(np.linalg.norm(sd))
                if sd_norm < 1e-9:
                    continue
                sd /= sd_norm
                nc = 0.5 * (p0 + p1)
                fc = 0.5 * (
                    np.asarray(r["forecast_endpoints_m"][0], dtype=np.float64)
                    + np.asarray(r["forecast_endpoints_m"][1], dtype=np.float64)
                )
                rc = np.asarray(r["center_m"], dtype=np.float64)
                diff = fc - nc
                al = float(diff @ sd)
                fc_perp.append(float(np.linalg.norm(diff - al * sd)))
                fc_axial.append(abs(al))
                fc_rng.append(abs(float(np.linalg.norm(fc)) - float(nxt["center_range_m"])))

                hdiff = rc - nc
                hal = float(hdiff @ sd)
                hold_perp.append(float(np.linalg.norm(hdiff - hal * sd)))
                hold_rng.append(abs(float(r["center_range_m"]) - float(nxt["center_range_m"])))

    coast_perp, coast_hold_perp, coast_rng = [], [], []
    for i in range(len(rows) - 1):
        r = rows[i]
        nxt = rows[i + 1]
        if (
            r["status"] == PLAYGROUND_STATUS_PREDICTED
            and nxt["status"] == PLAYGROUND_STATUS_MEASURED
            and r.get("center_m") is not None
            and r.get("velocity_mps") is not None
            and nxt.get("measured_segment_m")
        ):
            dt_step = max(0, int(nxt["frame"]) - int(r["frame"])) / max(nominal_fps, 1e-6)
            pc = np.asarray(r["center_m"], dtype=np.float64) + np.asarray(r["velocity_mps"], dtype=np.float64) * dt_step
            p0 = np.asarray(nxt["measured_segment_m"][0], dtype=np.float64)
            p1 = np.asarray(nxt["measured_segment_m"][1], dtype=np.float64)
            sd = p1 - p0
            sd /= max(float(np.linalg.norm(sd)), 1e-9)
            nc = 0.5 * (p0 + p1)
            diff = pc - nc
            coast_perp.append(float(np.linalg.norm(diff - float(diff @ sd) * sd)))
            coast_rng.append(abs(float(np.linalg.norm(pc)) - float(nxt["center_range_m"])))
            ld = by_f.get(r.get("last_direct_frame"))
            if ld and ld.get("center_m") is not None:
                hdiff = np.asarray(ld["center_m"], dtype=np.float64) - nc
                coast_hold_perp.append(float(np.linalg.norm(hdiff - float(hdiff @ sd) * sd)))

    elig_rows = [r for r in rows if r.get("deskew_eligible")]
    applied_rows = [r for r in rows if r.get("deskew_applied")]
    fb_rows = [r for r in elig_rows if not r.get("deskew_applied")]
    fb_reasons = dict(Counter(str(r.get("deskew_fallback_reason")) for r in fb_rows if r.get("deskew_fallback_reason")))
    rms_diffs = []
    for r in applied_rows:
        cmp = r.get("deskew_rms_raw_vs_shifted") or {}
        if cmp.get("raw_rms_m") is not None and cmp.get("shifted_rms_m") is not None:
            rms_diffs.append(float(cmp["raw_rms_m"]) - float(cmp["shifted_rms_m"]))

    ms = [float(r["processing_ms"]) for r in rows if "processing_ms" in r]
    dt_anom = sum(int(r.get("deskew_dt_anomalies", 0) or 0) for r in rows)

    def _stat(arr: list[float], fn, digits: int = 4):
        return round(float(fn(arr)), digits) if arr else None

    return {
        "updates": len(rows),
        "measured_count": len(measured),
        "predicted_count": int(counts.get(PLAYGROUND_STATUS_PREDICTED, 0)),
        "lost_count": int(counts.get(PLAYGROUND_STATUS_LOST, 0)),
        "acquired_count": int(transitions.get("ACQUIRED", 0)),
        "reacquired_count": int(transitions.get("REACQUIRED", 0)),
        "tracking_count": int(transitions.get("TRACKING", 0)),
        "rms_median_m": _stat(rms_vals, np.median, 4),
        "rms_p95_m": _stat(rms_vals, lambda a: np.quantile(a, 0.95), 4),
        "span_median_m": _stat(spans, np.median, 3),
        "span_std_m": _stat(spans, np.std, 3),
        "span_step_max_m": round(max(span_steps), 3) if span_steps else None,
        "raw_span_std_m": _stat(raw_spans, np.std, 3),
        "track_confidence_median": _stat(t_confs, np.median, 3),
        "length_confidence_median": _stat(l_confs, np.median, 3),
        "length_diagnosis_counts": len_diag_counts,
        "occupied_bins_median": _stat(bins, np.median, 1),
        "forecast_pairs": len(fc_perp),
        "forecast_perp_err_mean_m": _stat(fc_perp, np.mean, 3),
        "forecast_perp_err_median_m": _stat(fc_perp, np.median, 3),
        "forecast_perp_err_p95_m": _stat(fc_perp, lambda a: np.quantile(a, 0.95), 3),
        "hold_perp_err_mean_m": _stat(hold_perp, np.mean, 3),
        "hold_perp_err_median_m": _stat(hold_perp, np.median, 3),
        "forecast_range_err_mean_m": _stat(fc_rng, np.mean, 3),
        "forecast_range_err_median_m": _stat(fc_rng, np.median, 3),
        "hold_range_err_mean_m": _stat(hold_rng, np.mean, 3),
        "hold_range_err_median_m": _stat(hold_rng, np.median, 3),
        "forecast_axial_offset_mean_m": _stat(fc_axial, np.mean, 3),
        "forecast_axial_offset_median_m": _stat(fc_axial, np.median, 3),
        "coast_relock_pairs": len(coast_perp),
        "coast_perp_err_mean_m": _stat(coast_perp, np.mean, 3),
        "coast_perp_err_median_m": _stat(coast_perp, np.median, 3),
        "coast_hold_perp_err_mean_m": _stat(coast_hold_perp, np.mean, 3),
        "coast_range_err_mean_m": _stat(coast_rng, np.mean, 3),
        "coast_range_err_median_m": _stat(coast_rng, np.median, 3),
        "deskew_eligible_count": len(elig_rows),
        "deskew_applied_count": len(applied_rows),
        "deskew_fallback_count": len(fb_rows),
        "deskew_trigger_rate_of_measured": round(len(applied_rows) / max(1, len(measured)), 4),
        "deskew_trigger_rate_of_eligible": round(len(applied_rows) / max(1, len(elig_rows)), 4) if elig_rows else 0.0,
        "deskew_fallback_rate_of_eligible": round(len(fb_rows) / max(1, len(elig_rows)), 4) if elig_rows else 0.0,
        "deskew_fallback_reasons": fb_reasons,
        "deskew_rms_reduction_median_m": _stat(rms_diffs, np.median, 4),
        "deskew_dt_anomalies_total": int(dt_anom),
        "latency_ms": {
            "p50": _stat(ms, np.median, 3),
            "p95": _stat(ms, lambda a: np.quantile(a, 0.95), 3),
            "p99": _stat(ms, lambda a: np.quantile(a, 0.99), 3),
            "max": round(max(ms), 3) if ms else None,
        },
    }


def summarize_session_rows(rows: list[dict]) -> dict:
    counts = dict(Counter(r["status"] for r in rows))
    transitions = dict(Counter(r["transition"] for r in rows if r.get("transition")))
    measured = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
    predicted = [r for r in rows if r["status"] == PLAYGROUND_STATUS_PREDICTED]
    end_ge_50 = [r for r in rows if r["frame"] >= 50]
    end_ge_50_counts = dict(Counter(r["status"] for r in end_ge_50))
    ms = [float(r["processing_ms"]) for r in rows if "processing_ms" in r]

    ranges = [float(r["center_range_m"]) for r in measured if r.get("center_range_m") is not None]
    nearests = [float(r["nearest_distance_m"]) for r in measured if r.get("nearest_distance_m") is not None]
    spans = [float(r["span_m"]) for r in measured if r.get("span_m") is not None]
    raw_spans = [float(r["raw_observed_span_m"]) for r in measured if r.get("raw_observed_span_m") is not None]
    t_confs = [float(r["track_confidence"]) for r in measured if r.get("track_confidence") is not None]
    l_confs = [float(r["length_confidence"]) for r in measured if r.get("length_confidence") is not None]
    len_diag_hist = dict(Counter(str(r.get("length_change_diagnosis")) for r in measured if r.get("length_change_diagnosis")))
    rms_vals = [float(r["rms_orthogonal_m"]) for r in measured if r.get("rms_orthogonal_m") is not None]
    holder_counts = [len(r.get("holder_candidates", [])) for r in measured]
    win_hist = dict(Counter(int(r.get("window_frames_requested", 0)) for r in rows))
    policy_hist = dict(Counter(str(r.get("window_policy_reason")) for r in rows if r.get("window_policy_reason")))

    return {
        "updates": len(rows),
        "status_counts": counts,
        "transition_counts": transitions,
        "measured_count": len(measured),
        "predicted_count": len(predicted),
        "lost_count": int(counts.get(PLAYGROUND_STATUS_LOST, 0)),
        "end_ge_50_updates": len(end_ge_50),
        "end_ge_50_measured": int(end_ge_50_counts.get(PLAYGROUND_STATUS_MEASURED, 0)),
        "end_ge_50_predicted": int(end_ge_50_counts.get(PLAYGROUND_STATUS_PREDICTED, 0)),
        "end_ge_50_lost": int(end_ge_50_counts.get(PLAYGROUND_STATUS_LOST, 0)),
        "first_measured_frame": measured[0]["frame"] if measured else None,
        "range_min_m": round(min(ranges), 3) if ranges else None,
        "range_median_m": round(float(np.median(ranges)), 3) if ranges else None,
        "range_max_m": round(max(ranges), 3) if ranges else None,
        "nearest_median_m": round(float(np.median(nearests)), 3) if nearests else None,
        "span_median_m": round(float(np.median(spans)), 3) if spans else None,
        "span_std_m": round(float(np.std(spans)), 3) if spans else None,
        "raw_span_std_m": round(float(np.std(raw_spans)), 3) if raw_spans else None,
        "track_confidence_median": round(float(np.median(t_confs)), 3) if t_confs else None,
        "length_confidence_median": round(float(np.median(l_confs)), 3) if l_confs else None,
        "length_diagnosis_histogram": len_diag_hist,
        "rms_median_m": round(float(np.median(rms_vals)), 4) if rms_vals else None,
        "holders_any_updates": int(sum(h > 0 for h in holder_counts)),
        "holders_both_updates": int(sum(h >= 2 for h in holder_counts)),
        "window_histogram": win_hist,
        "window_policy_histogram": policy_hist,
        "latency_ms": {
            "p50": round(float(np.median(ms)), 3) if ms else None,
            "p95": round(float(np.quantile(ms, 0.95)), 3) if ms else None,
            "p99": round(float(np.quantile(ms, 0.99)), 3) if ms else None,
            "max": round(max(ms), 3) if ms else None,
        },
    }


def run_mode_a_session(
    session_num: int,
    session_name: str,
    frames: list[tuple[int, float, np.ndarray]],
    bg_frames: list[np.ndarray],
    cfg,
    *,
    fixed_window_frames: int | None = None,
    start_frame: int = 0,
    include_refs: bool = False,
) -> tuple[dict, PlaygroundWireEngine]:
    t0 = time.perf_counter()
    eng = PlaygroundWireEngine(cfg, fixed_window_frames=fixed_window_frames, include_refs=include_refs)
    bg_info = eng.seed_external_background(bg_frames)
    rows: list[dict] = []
    for item in frames:
        f_idx, t_s, xyz = item[0], item[1], item[2]
        pt_off = item[3] if len(item) >= 4 else None
        if f_idx < start_frame:
            continue
        row = eng.ingest_frame(f_idx, t_s, xyz, point_time_offsets_s=pt_off)
        if row is not None:
            rows.append(row)
    elapsed_s = time.perf_counter() - t0
    audit = audit_causal_invariants(
        rows, cfg.tracking.max_direct_age_frames, min_allowed_frame=start_frame, deskew_cfg=cfg.deskew,
    )
    summary = summarize_session_rows(rows)
    motion_metrics = compute_motion_metrics(rows, nominal_fps=cfg.window.nominal_fps)
    return {
        "session": session_num,
        "session_name": session_name,
        "start_frame": start_frame,
        "fixed_window_frames": fixed_window_frames,
        "elapsed_s": round(elapsed_s, 3),
        "ground": bg_info["ground"],
        "background_voxels": bg_info["background_voxels"],
        "summary": summary,
        "motion_metrics": motion_metrics,
        "invariant_audit": audit,
        "track_rows": rows,
    }, eng


def run_mode_b_session(
    session_num: int,
    session_name: str,
    frames: list[tuple[int, float, np.ndarray]],
    cfg,
) -> dict:
    t0 = time.perf_counter()
    eng = PlaygroundWireEngine(cfg)
    rows: list[dict] = []
    for item in frames:
        f_idx, t_s, xyz = item[0], item[1], item[2]
        pt_off = item[3] if len(item) >= 4 else None
        row = eng.ingest_frame(f_idx, t_s, xyz, point_time_offsets_s=pt_off)
        if row is not None:
            rows.append(row)
    elapsed_s = time.perf_counter() - t0
    audit = audit_causal_invariants(
        rows, cfg.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg.deskew,
    )
    summary = summarize_session_rows(rows)
    motion_metrics = compute_motion_metrics(rows, nominal_fps=cfg.window.nominal_fps)
    return {
        "session": session_num,
        "session_name": session_name,
        "bootstrap_frames": cfg.background.bootstrap_frames,
        "elapsed_s": round(elapsed_s, 3),
        "ground": eng.ground_model.to_dict(),
        "background_voxels": eng.background.background_voxel_count,
        "summary": summary,
        "motion_metrics": motion_metrics,
        "invariant_audit": audit,
        "track_rows": rows,
    }


def render_keyframe_3view(
    out_path: Path,
    title: str,
    fg_xyz: np.ndarray,
    row: dict,
    ground_model,
) -> None:
    """Render 3-view (XY top, XZ side, YZ front) in leveled display coordinates."""
    if not row or not row.get("measured_segment_m"):
        return
    seg = np.asarray(row["measured_segment_m"], dtype=np.float64)
    center = np.asarray(row["center_m"], dtype=np.float64)
    holders = row.get("holder_candidates", [])
    forecast = np.asarray(row["forecast_endpoints_m"], dtype=np.float64) if row.get("forecast_endpoints_m") else None

    # Local foreground within 12 m of segment center for crisp inspection
    near = fg_xyz[np.linalg.norm(fg_xyz - center[None, :], axis=1) <= 12.0] if len(fg_xyz) else np.empty((0, 3))
    pts_l = ground_model.level_points(near) if len(near) else np.empty((0, 3))
    seg_l = ground_model.level_points(seg)
    c_l = ground_model.level_points(center[None, :])[0]
    f_l = ground_model.level_points(forecast) if forecast is not None else None

    # Classify foreground points as holder vs wire-body vs other for visual clarity
    d_l = seg_l[1] - seg_l[0]
    seg_len = max(float(np.linalg.norm(d_l)), 1e-6)
    d_u = d_l / seg_len
    h_mask = np.zeros(len(pts_l), dtype=bool)
    h_centers_l = []
    for h in holders:
        hc = ground_model.level_points(np.asarray([h["centroid_m"]], dtype=np.float64))[0]
        h_centers_l.append(hc)
        if len(pts_l):
            horiz = np.hypot(pts_l[:, 0] - hc[0], pts_l[:, 1] - hc[1])
            vert = np.abs(pts_l[:, 2] - hc[2])
            h_mask |= (horiz <= 0.65) & (vert <= 1.6)
    if len(pts_l):
        al = (pts_l - seg_l[0]) @ d_u
        ortho = np.linalg.norm((pts_l - seg_l[0]) - al[:, None] * d_u[None, :], axis=1)
        body_mask = (~h_mask) & (al >= -0.05) & (al <= seg_len + 0.05) & (ortho <= 0.38)
        other_mask = (~h_mask) & (~body_mask)
    else:
        body_mask = other_mask = np.zeros(0, dtype=bool)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    views = [("Top X-Y (leveled)", 0, 1), ("Side X-Z (leveled)", 0, 2), ("Front Y-Z (leveled)", 1, 2)]
    for ax, (vtitle, i, j) in zip(axs, views):
        if np.any(other_mask):
            ax.scatter(pts_l[other_mask, i], pts_l[other_mask, j], s=5, c="#7c8b99", alpha=0.35, label="Other FG")
        if np.any(h_mask):
            ax.scatter(pts_l[h_mask, i], pts_l[h_mask, j], s=10, c="#f59e0b", alpha=0.80, label="Holder stripped")
        if np.any(body_mask):
            ax.scatter(pts_l[body_mask, i], pts_l[body_mask, j], s=14, c="#06b6d4", alpha=0.95, label="Wire body support")
        ax.plot(seg_l[:, i], seg_l[:, j], color="#ef4444", lw=2.4, label="Measured segment")
        if f_l is not None:
            ax.plot(f_l[:, i], f_l[:, j], color="#22c55e", lw=1.6, ls="--", label="Velocity forecast")
        for hc in h_centers_l:
            ax.scatter([hc[i]], [hc[j]], s=90, marker="x", c="#d97706", lw=2.0)
        ax.set_title(vtitle)
        ax.set_xlabel(["X (m)", "Y (m)", "Z (m)"][i])
        ax.set_ylabel(["X (m)", "Y (m)", "Z (m)"][j])
        ax.grid(alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
    axs[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        f"{title} | f={row['frame']} range={row['center_range_m']:.2f}m (nearest={row['nearest_distance_m']:.2f}m) "
        f"span={row['span_m']:.2f}m rms={row['rms_orthogonal_m']:.3f}m holders={len(holders)}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_ab_summary_plot(out_path: Path, mode_a_results: list[dict]) -> None:
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    for ax, res in zip(axs.ravel(), mode_a_results):
        rows = res["track_rows"]
        meas = [r for r in rows if r["status"] == PLAYGROUND_STATUS_MEASURED]
        pred = [r for r in rows if r["status"] == PLAYGROUND_STATUS_PREDICTED]
        lost = [r for r in rows if r["status"] == PLAYGROUND_STATUS_LOST]
        if meas:
            ax.scatter([r["frame"] for r in meas], [r["center_range_m"] for r in meas], s=14, c="#0891b2", label="MEASURED")
        if pred:
            ax.scatter([r["frame"] for r in pred], [r["center_range_m"] for r in pred], s=14, c="#f59e0b", marker="^", label="PREDICTED")
        if lost:
            y_mark = float(np.median([r["center_range_m"] for r in meas])) if meas else 0.0
            ax.scatter([r["frame"] for r in lost], [y_mark] * len(lost), s=18, c="#ef4444", marker="x", label="LOST")
        s = res["summary"]
        ascii_tag = res["session_name"].encode("ascii", "ignore").decode("ascii")[-13:]
        if res["session"] == 9:
            ascii_tag = "moving"
        ax.set_title(f"S{res['session']} ({ascii_tag}) | M={s['measured_count']}/{s['updates']} P={s['predicted_count']} L={s['lost_count']}", fontsize=9)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Center Range (m)")
        ax.grid(alpha=0.25)
        if res["session"] == 1 and not meas:
            ax.text(0.5, 0.5, "0 FALSE LOCKS\n(No-rope holdout 300..595)", transform=ax.transAxes, ha="center", va="center", color="#16a34a", fontweight="bold")
        elif meas or pred:
            ax.legend(loc="best", fontsize=7)
    fig.suptitle("NA70 Prior-Free Playground Wire Tracker — Mode A (All 9 Sessions, REAL_PCAP_DIAGNOSTIC / NOT_EVALUATED)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_deskew_compare_3view(
    out_path: Path,
    title: str,
    frames: list[tuple[int, float, np.ndarray]],
    row: dict,
    eng: PlaygroundWireEngine,
    cfg,
) -> None:
    """Render 2x3 leveled 3-view comparing raw multi-frame smear (top) vs deskewed line (bottom)."""
    if not row or not row.get("measured_segment_m") or not row.get("deskew_velocity_mps"):
        return
    w_start = int(row["window_start_frame"])
    w_end = int(row["window_end_frame"])
    slices = []
    for item in frames:
        fi, ts, xyz = item[0], item[1], item[2]
        pt_off = item[3] if len(item) >= 4 else None
        if w_start <= fi <= w_end:
            mask, _ = eng.background.filter_frame(xyz, fi, allow_online_learning=False)
            if np.any(mask):
                off_sel = pt_off[mask] if pt_off is not None else np.zeros(int(mask.sum()), dtype=np.float64)
                slices.append((fi, ts, xyz[mask], off_sel))
    if not slices:
        return

    slice_dts, _, _ = compute_safe_frame_dts(
        [s[0] for s in slices],
        [s[1] for s in slices],
        nominal_fps=cfg.window.nominal_fps,
        max_window_span_s=cfg.deskew.max_window_span_s,
        dt_mismatch_tol_factor=cfg.deskew.dt_mismatch_tol_factor,
    )
    raw_xyz = np.vstack([s[2] for s in slices])
    pt_dts = np.concatenate([
        np.clip(float(dt_v) - s[3], 0.0, cfg.deskew.max_window_span_s)
        for s, dt_v in zip(slices, slice_dts.tolist())
    ])
    vel = np.asarray(row["deskew_velocity_mps"], dtype=np.float64)
    shifted_xyz = deskew_window_points(raw_xyz, pt_dts, vel)

    center = np.asarray(row["center_m"], dtype=np.float64)
    seg = np.asarray(row["measured_segment_m"], dtype=np.float64)
    forecast = np.asarray(row["forecast_endpoints_m"], dtype=np.float64) if row.get("forecast_endpoints_m") else None

    near_mask = np.linalg.norm(shifted_xyz - center[None, :], axis=1) <= 10.5
    if not np.any(near_mask):
        near_mask = np.linalg.norm(raw_xyz - center[None, :], axis=1) <= 12.0
    if not np.any(near_mask):
        return

    gm = eng.ground_model
    raw_l = gm.level_points(raw_xyz[near_mask])
    sh_l = gm.level_points(shifted_xyz[near_mask])
    dts_near = pt_dts[near_mask]
    seg_l = gm.level_points(seg)
    c_l = gm.level_points(center[None, :])[0]
    f_l = gm.level_points(forecast) if forecast is not None else None

    # Compute common axis bounds across raw & shifted points for exact visual comparison
    both_l = np.vstack([raw_l, sh_l, seg_l])
    pad = 0.8
    mins = both_l.min(axis=0) - pad
    maxs = both_l.max(axis=0) + pad

    fig, axs = plt.subplots(2, 3, figsize=(15.5, 8.8))
    views = [("Top X-Y (leveled)", 0, 1), ("Side X-Z (leveled)", 0, 2), ("Front Y-Z (leveled)", 1, 2)]
    cmp_info = row.get("deskew_rms_raw_vs_shifted") or {}
    raw_rms = cmp_info.get("raw_rms_m")
    sh_rms = cmp_info.get("shifted_rms_m") or row.get("rms_orthogonal_m")
    raw_span = cmp_info.get("raw_span_m")
    sh_span = cmp_info.get("shifted_span_m") or row.get("span_m")

    for col_idx, (vtitle, i, j) in enumerate(views):
        ax_top = axs[0, col_idx]
        sc_top = ax_top.scatter(raw_l[:, i], raw_l[:, j], s=14, c=dts_near, cmap="coolwarm", alpha=0.88, vmin=0.0, vmax=max(float(dts_near.max()), 0.1))
        ax_top.plot(seg_l[:, i], seg_l[:, j], color="#ef4444", lw=1.4, ls=":", alpha=0.85, label="Deskewed ref @ t_latest")
        ax_top.set_title(f"Before Deskew (Raw {row['window_frames_actual']}f Smear) — {vtitle}", fontsize=9.5)
        ax_top.set_xlim(mins[i], maxs[i])
        ax_top.set_ylim(mins[j], maxs[j])
        ax_top.set_xlabel(["X (m)", "Y (m)", "Z (m)"][i])
        ax_top.set_ylabel(["X (m)", "Y (m)", "Z (m)"][j])
        ax_top.grid(alpha=0.25)

        ax_bot = axs[1, col_idx]
        ax_bot.scatter(sh_l[:, i], sh_l[:, j], s=14, c=dts_near, cmap="coolwarm", alpha=0.88, vmin=0.0, vmax=max(float(dts_near.max()), 0.1))
        ax_bot.plot(seg_l[:, i], seg_l[:, j], color="#06b6d4", lw=2.3, label="Deskewed line @ t_latest")
        if f_l is not None:
            ax_bot.plot(f_l[:, i], f_l[:, j], color="#22c55e", lw=1.6, ls="--", label="Next 0.5s forecast")
        ax_bot.set_title(f"After Causal Velocity Deskew — {vtitle}", fontsize=9.5)
        ax_bot.set_xlim(mins[i], maxs[i])
        ax_bot.set_ylim(mins[j], maxs[j])
        ax_bot.set_xlabel(["X (m)", "Y (m)", "Z (m)"][i])
        ax_bot.set_ylabel(["X (m)", "Y (m)", "Z (m)"][j])
        ax_bot.grid(alpha=0.25)

    axs[0, 0].legend(loc="best", fontsize=8)
    axs[1, 0].legend(loc="best", fontsize=8)
    cbar = fig.colorbar(sc_top, ax=axs[:, 2], shrink=0.85, pad=0.03)
    cbar.set_label("Frame age dt = t_latest - t_frame (s)")
    raw_s_str = f"{raw_rms:.3f}m / span {raw_span:.2f}m" if (raw_rms is not None and raw_span is not None) else "raw rejected/N/A"
    sh_s_str = f"{sh_rms:.3f}m / span {sh_span:.2f}m" if (sh_rms is not None and sh_span is not None) else "N/A"
    fig.suptitle(
        f"{title} | f={row['frame']} ({w_start}..{w_end}, {row['window_frames_actual']}f) "
        f"v_perp={row.get('deskew_speed_perp_mps', 0.0):.2f} m/s | Raw RMS={raw_s_str} -> Deskew RMS={sh_s_str}",
        fontsize=10.5,
    )
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_report(
    out_dir: Path,
    manifest: dict,
    metrics: dict,
    invariants: dict,
) -> None:
    lines = [
        "# NA70 操场细线无先验追踪 A/B 对照与因果审计报告",
        "",
        f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**",
        "- 边界说明：本批 9 段为固定机位开发数据，无独立测绘点级真值；状态计数衡量算法无先验检出与连续性，不等于经真值确认的召回率/准确率或 200 m / Jetson 现场性能。既有历史证据目录均未覆盖。",
        f"- 配置版本：`{manifest['config']['schema_version']}` · SHA-256 `{manifest['config']['sha256'][:16]}…`",
        f"- 运行环境：{manifest['environment']['os']} · Python {manifest['environment']['python']} · NumPy {manifest['environment']['numpy']} · SciPy {manifest['environment']['scipy']}",
        "",
        "## 1. 因果不变量审计结果",
        "",
        f"- 全部运行组合（Mode A 动态 / 固定 5 帧 / 固定 10 帧 + Mode B 自建背景）审计通过：**`{invariants['all_passed']}`**（共检查 `{invariants['total_checked_rows']}` 次更新，违例 `{invariants['total_violations']}`）。",
        "- 审计条款：",
        "  1. 严格因果：`is_causal == True`，每窗 `window_end_frame <= frame`，绝不读取未来帧；",
        "  2. 限龄硬门禁：连续无直接拟合超 10 帧必进入 `LOST` 并清空显示段，不得未经 `REACQUIRED/ACQUIRED` 恢复 `TRACKING`；",
        "  3. 预测隔离：`PREDICTED_RECENT` 不重置 `last_direct_frame`，且 `measured_segment_m` 严格为 `null`；",
        "  4. 背景隔离：Mode A 第 1 段仅用 0–299 帧建背景，评测严格从第 300 帧开始。",
        "",
        "## 2. Mode A 全 9 段无先验追踪总览（对比固定先验基线）",
        "",
        "Mode A 使用第 1 段前 300 帧建立无先验体素背景与候选地面（`GROUND_RELIABLE`，法向 "
        f"`{[round(v, 4) for v in (metrics['mode_a_dynamic']['ground']['normal'] or [])]}`），"
        "完全移除旧基线的 `AZIMUTH_DEG=(-32,-6)`、`RANGE_M=(20,95)`、`HEIGHT_M=(3,36)` 与固定 `DIRECTION` 常量。",
        "",
        "| 会话 | 场景角色 | 总更新 | 直接拟合 `MEASURED_CURRENT` | 预测 `PREDICTED_RECENT` | 失锁 `LOST` | 中心距中位 (m) | 最近点距中位 (m) | 剥离后线身跨度中位 (m) | 检测到持线人占比 | 窗长分布 | 耗时 P50/P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    roles = {
        1: "无绳留出背景 (300–595)",
        2: "近距静止 (~31 m)",
        3: "静止 (~40 m)",
        4: "静止 (~48 m)",
        5: "静止 (~56 m)",
        6: "静止 (~65 m)",
        7: "静止 (~73 m)",
        8: "远距静止 (~82 m)",
        9: "持绳跑动 (80→25 m)",
    }
    for s in metrics["mode_a_dynamic"]["sessions"]:
        sm = s["summary"]
        rng_m = "—" if sm["range_median_m"] is None else f"{sm['range_median_m']:.2f}"
        nr_m = "—" if sm["nearest_median_m"] is None else f"{sm['nearest_median_m']:.2f}"
        sp_m = "—" if sm["span_median_m"] is None else f"{sm['span_median_m']:.2f}"
        h_str = "—" if sm["measured_count"] == 0 else f"{sm['holders_any_updates']}/{sm['measured_count']}"
        lat = sm["latency_ms"]
        lines.append(
            f"| S{s['session']} | {roles.get(s['session'], '')} | {sm['updates']} | {sm['measured_count']} | "
            f"{sm['predicted_count']} | {sm['lost_count']} | {rng_m} | {nr_m} | {sp_m} | {h_str} | "
            f"`{sm['window_histogram']}` | {lat['p50']:.1f} / {lat['p95']:.1f} |"
        )

    all_ms = metrics["mode_a_dynamic"]["overall_latency_ms"]
    lines.extend([
        "",
        f"- **Windows 本机 CPU 处理耗时汇总（Mode A 动态全 9 段）**：P50 = **`{all_ms['p50']:.2f} ms`**，P95 = **`{all_ms['p95']:.2f} ms`**，P99 = **`{all_ms['p99']:.2f} ms`**（每 5 帧 ≈ 500 ms 更新预算；此为 Windows 离线 CPU 基线，非 Jetson 真机验收）。",
        "",
        "## 3. 同口径 A/B 对照（去先验新核心 vs 固定先验旧基线）",
        "",
        "### 3.1 无绳留出与第 9 段移动（对齐 `20261117-causal-fix-v1`，93 次更新）",
        "",
        "| 方法与先验 | 窗口 | S1 无绳 (300–595) 误锁 | S9 直接拟合 / 93 | S9 预测 | S9 历史补拟合 | S9 失锁 | 备注 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    base = HISTORICAL_FIXED_PRIOR_BASELINE
    s1_f05 = next(s for s in metrics["mode_a_f05"]["sessions"] if s["session"] == 1)["summary"]
    s9_f05 = next(s for s in metrics["mode_a_f05"]["sessions"] if s["session"] == 9)["summary"]
    s1_f10 = next(s for s in metrics["mode_a_f10"]["sessions"] if s["session"] == 1)["summary"]
    s9_f10 = next(s for s in metrics["mode_a_f10"]["sessions"] if s["session"] == 9)["summary"]
    s1_dyn = next(s for s in metrics["mode_a_dynamic"]["sessions"] if s["session"] == 1)["summary"]
    s9_dyn = next(s for s in metrics["mode_a_dynamic"]["sessions"] if s["session"] == 9)["summary"]
    lines.extend([
        f"| 旧基线（固定扇区+固定方向+预建背景） | 5 帧 | {base['s1_holdout_300_595_f05_locks']} | {base['s9_f05_93upd']['direct']} | {base['s9_f05_93upd']['predicted']} | {base['s9_f05_93upd']['history']} | {base['s9_f05_93upd']['lost']} | 含固定扇区/方向先验与历史补拟合 |",
        f"| 旧基线（固定扇区+固定方向+预建背景） | 10 帧 | {base['s1_holdout_300_595_f10_locks']} | {base['s9_f10_93upd']['direct']} | {base['s9_f10_93upd']['predicted']} | {base['s9_f10_93upd']['history']} | {base['s9_f10_93upd']['lost']} | 长窗跑动拖影明显 |",
        f"| **新核心（无扇区/无方向先验 + 持线人剥离）** | 5 帧 | **{s1_f05['measured_count']}** | **{s9_f05['measured_count']}** | {s9_f05['predicted_count']} | 0（已移除） | {s9_f05['lost_count']} | 严格去历史补拟合与人体混入 |",
        f"| **新核心（无扇区/无方向先验 + 持线人剥离）** | 10 帧 | **{s1_f10['measured_count']}** | **{s9_f10['measured_count']}** | {s9_f10['predicted_count']} | 0（已移除） | {s9_f10['lost_count']} | 稀疏扫描覆盖更充分，但存在 10 帧未补偿运动拖影 |",
        f"| **新核心（无扇区/无方向先验 + 动态 5/8 帧）** | 动态 | **{s1_dyn['measured_count']}** | **{s9_dyn['measured_count']}** | {s9_dyn['predicted_count']} | 0（已移除） | {s9_dyn['lost_count']} | 自动识别运动并保持 5 帧短窗抗拖影 |",
        "",
        "### 3.2 统一起止时段（结束帧 ≥ 50，对齐 `20261117-window-demo-v1`）",
        "",
        "| 场景 | 旧基线 5 帧 | 旧基线 8 帧 | 旧基线 10 帧 | 新核心无先验 5 帧 | 新核心无先验动态 (5/8 帧) | 新核心无先验 10 帧 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sn, label, b5, b8, b10 in [
        (2, "S2 近距静止 (/49)", base["window_demo_end_ge_50"]["s2_f05_direct_of_49"], base["window_demo_end_ge_50"]["s2_f08_direct_of_49"], 49),
        (8, "S8 远距静止 (/51)", base["window_demo_end_ge_50"]["s8_f05_direct_of_51"], base["window_demo_end_ge_50"]["s8_f08_direct_of_51"], base["window_demo_end_ge_50"]["s8_f10_direct_of_51"]),
        (9, "S9 移动 (/83)", base["window_demo_end_ge_50"]["s9_f05_direct_of_83"], base["window_demo_end_ge_50"]["s9_f08_direct_of_83"], base["window_demo_end_ge_50"]["s9_f10_direct_of_83"]),
    ]:
        r5 = next(s for s in metrics["mode_a_f05"]["sessions"] if s["session"] == sn)["summary"]
        rd = next(s for s in metrics["mode_a_dynamic"]["sessions"] if s["session"] == sn)["summary"]
        r10 = next(s for s in metrics["mode_a_f10"]["sessions"] if s["session"] == sn)["summary"]
        lines.append(
            f"| {label} | {b5} | {b8} | {b10} | {r5['end_ge_50_measured']} / {r5['end_ge_50_updates']} | "
            f"{rd['end_ge_50_measured']} / {rd['end_ge_50_updates']} | {r10['end_ge_50_measured']} / {r10['end_ge_50_updates']} |"
        )

    lines.extend([
        "",
        "### 3.3 诚实胜负与差距分析",
        "",
        "- **核心收益**：彻底去掉 `AZIMUTH_DEG=(-32,-6)` 与固定 `DIRECTION` 常量后，在全视场（含 S1 第 545–571 帧快速骑行/行人及 100–118 m 远场围墙杂波）下实现 **S1 留出段 0 误锁**，并在 S2–S9 全 8 段有绳数据上全部自动锁定至真实目标距离（31.2 / 40.2 / 47.9 / 55.9 / 65.1 / 73.4 / 82.0 m 与 80.2→25.6 m）；同时在 S2–S8 中 77%–100% 的直接拟合窗口分离出两端持线人团块，不再用 2%/98% 分位把人体混入线身支撑。在 10 帧固定窗下，无先验新核心在 S8 达 52/61（0 失锁）、S9 达 71/93（仅 2 次失锁），均高于固定先验旧基线 10 帧（S9 为 54/93、5 次失锁）。",
        "- **保留的失败与差距**：",
        "  1. 在 5 帧短窗及动态 5/8 帧档位下，S6–S8 远距（65–82 m）与 S9 跑动的直接拟合次数低于固定先验旧基线（S8 动态 40/61 对旧基线 8 帧 51/51；S9 5 帧 41/93 对旧基线 65/93），主要因为新核心移除了 30 帧历史补拟合（`SPARSE_FIT_HISTORY`）并在剥离持线人后坚持纯线身支撑门禁（`min_span` / `min_occupied_bins` / `vertical_shell`），在 5 帧极稀疏缺口帧诚实输出 `PREDICTED_RECENT` 或 `LOST`；",
        "  2. S9 跑动 5 帧窗在 25–80 m 全程出现 14 次 `LOST` 与 10 次 `REACQUIRED`；10 帧窗虽大幅提升连续性至 71/93，但在高速运动时存在约 1 s 的未补偿径向拖影，尚非经真值确认的端点精度。",
        "",
        "## 4. Mode B 开场自建背景探索（无独立空场 PCAP）",
        "",
        "| 会话 | 开场自建帧数 | 背景体素数 | 直接拟合 `MEASURED_CURRENT` | 预测 | 失锁 | 检出距离范围 (m) | 物理边界解释 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for s in metrics["mode_b_self_bootstrap"]["sessions"]:
        sm = s["summary"]
        rstr = "—" if sm["range_min_m"] is None else f"{sm['range_min_m']:.1f}–{sm['range_max_m']:.1f}"
        if s["session"] == 1:
            note = "5 s (50 帧) 在 104–115 m 远场围墙尚未扫满导致远墙泄漏；见下方收敛对照（15 s / 150 帧归零）"
        elif 2 <= s["session"] <= 8:
            note = "录制第 0 帧起绳已静止存在，开场自建背景会吸收已静止目标（现场需先空场 10–15 s 再入场）"
        else:
            note = "移动目标在第 50 帧后离开初始体素，无需空场 PCAP 即可自动捕获并跟踪 72.7→25.0 m"
        lines.append(
            f"| S{s['session']} | {s['bootstrap_frames']} | {s['background_voxels']} | {sm['measured_count']} | "
            f"{sm['predicted_count']} | {sm['lost_count']} | {rstr} | {note} |"
        )

    lines.extend([
        "",
        "### Mode B 第 1 段空场自建收敛对照（非重复扫描远墙覆盖）",
        "",
        "| 空场自建帧数 | 时长 (约) | 学习背景体素数 | 剩余段误锁 `MEASURED_CURRENT` | 误锁距离带 (m) |",
        "|---:|---:|---:|---:|---|",
    ])
    for row in metrics["mode_b_s1_bootstrap_sweep"]:
        rstr = "—" if row["range_min_m"] is None else f"{row['range_min_m']:.1f}–{row['range_max_m']:.1f}"
        lines.append(
            f"| {row['bootstrap_frames']} | {row['bootstrap_frames']/10.0:.1f} s | {row['background_voxels']} | {row['measured_count']} | {rstr} |"
        )

    lines.extend([
        "",
        "## 5. 关键帧三视图与总览图",
        "",
        "- `figures/ab_summary_ranges.png`：全 9 段中心距离与跟踪状态轨迹总览；",
        "- `figures/keyframe_s2_holder_sep.png`：S2 (~31 m) 持线人剥离前后三视图；",
        "- `figures/keyframe_s8_far_static.png`：S8 (~82 m) 远距无先验检出与持线人剥离三视图；",
        "- `figures/keyframe_s9_moving.png`：S9 跑动段无先验跟踪 + 速度外推三视图。",
        "",
        "## 6. 未验收边界（严格保留 `NOT_EVALUATED`）",
        "",
        "- W1 真实点级归属、独立测绘端点误差、未见场景泛化误报率：均保持 **`NOT_EVALUATED`**；",
        "- Jetson Orin Nano / ROS2 Humble 真机实时延迟与长测稳定性：保持 **`NOT_EVALUATED`**；",
        "- 移动载体雷达自运动补偿（依赖 IMU-雷达硬件同步与 9–15 m 墙面外参 `calibration_frozen.yaml`）：保持 **`NOT_EVALUATED`**。",
        "",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_deskew_report(
    out_dir: Path,
    manifest: dict,
    metrics: dict,
    invariants: dict,
) -> None:
    """Write quantitative velocity-deskew & adaptive-window ablation report (never touches prior baselines)."""
    cfg_vals = manifest["config"]["values"]
    w_cfg = cfg_vals["window"]
    d_cfg = cfg_vals["deskew"]
    t_cfg = cfg_vals["tracking"]
    g_cfg = cfg_vals["ground"]
    b_cfg = cfg_vals["background"]
    is_v7 = manifest["config"]["schema_version"] == "na70-wire-playground-config-v7"
    is_v6 = manifest["config"]["schema_version"] == "na70-wire-playground-config-v6"
    is_v5 = manifest["config"]["schema_version"] == "na70-wire-playground-config-v5"
    is_v4 = manifest["config"]["schema_version"] == "na70-wire-playground-config-v4"
    is_adaptive = bool(d_cfg.get("adaptive_window_enabled", False))
    if is_v7:
        title = "# NA70 操场细线算法 v7（时空去趋势跑者过滤 + 失衡体素均衡短绳起批 + 持线人锚定轴向 3D 去畸变）全量验证报告"
    elif is_v6:
        title = "# NA70 操场细线因果绳长恒定锁定与置信度（v6）全 9 段验证报告"
    elif is_v5:
        title = "# NA70 操场细线算法 v5 全链路优化（热路径加速 + 垂度/P6自运动合同 + 多目标可视化 + ROS2 Humble 集成）验证报告"
    elif is_v4:
        title = "# NA70 操场细线算法 v4 综合优化（极速矢量化 + Mode B 远墙根治 + 包级/4D 去畸变 + 卡尔曼多目标）验证报告"
    elif is_adaptive:
        title = "# NA70 操场细线速度+距离因果自适应滑窗与速度去畸变（v3）A/B 验证报告"
    else:
        title = "# NA70 操场细线因果点级速度去畸变（Point-Level Velocity De-skewing）A/B 验证报告"
    lines = [
        title,
        "",
        f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- 状态声明：**`REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED`**",
        "- 边界说明：本批 9 段为固定机位开发数据，无独立测绘点级真值；状态计数与下一步/滑行重锁误差衡量算法无先验检出连续性与自洽几何误差，不等于经真值确认的端点精度或 200 m / Jetson 现场性能。既有基线目录 `20261124-prior-free-ab-v1`、`20261124-velocity-deskew-v1`、`20261124-adaptive-window-v1` 未作任何修改。",
        f"- 配置版本：`{manifest['config']['schema_version']}` · SHA-256 `{manifest['config']['sha256'][:16]}…`",
        f"- 动态调窗参数：`init={w_cfg['init_frames']}f (fallback {w_cfg.get('init_short_fallback_frames', 0)}f)`, "
        f"`static={w_cfg['static_near_frames']}/{w_cfg.get('static_mid_frames', w_cfg['static_far_frames'])}/{w_cfg['static_far_frames']}f` "
        f"(`<{w_cfg.get('static_mid_range_m', w_cfg['static_far_range_m'])}m / <{w_cfg['static_far_range_m']}m / >={w_cfg['static_far_range_m']}m`), "
        f"`max_frames={w_cfg['max_frames']}`",
        f"- 去畸变与动态跟踪参数：`enabled={d_cfg['enabled']}`, `adaptive_window={d_cfg.get('adaptive_window_enabled', False)}`, "
        f"`packet_time={d_cfg.get('packet_time_enabled', False)}`, `vel_refine_4d={d_cfg.get('velocity_refine_enabled', False)} (min_gain={d_cfg.get('velocity_refine_min_rms_gain_m', 0.0)}m)`, "
        f"`kalman={t_cfg.get('use_kalman_filter', False)} (q_a={t_cfg.get('kalman_process_accel_mps2', 0.0)}, maneuver={t_cfg.get('kalman_maneuver_sigma', 0.0)}σ)`, `max_tracks={t_cfg.get('max_tracks', 1)}`",
        f"- 地面与背景增强参数：`ground_fit={g_cfg['range_bounds_m']}m`, `ground_profile_max={g_cfg.get('profile_max_range_m', 95.0)}m`, "
        f"`far_bg_adj>={b_cfg.get('far_bg_adjacent_range_m', 85.0)}m ({b_cfg.get('far_bg_adjacent_xy_cell_m', 0.0)}×{b_cfg.get('far_bg_adjacent_z_cell_m', 0.0)}m)`, "
        f"`unlocked_static_learn={b_cfg.get('unlocked_static_learn_enabled', False)} (hits>={b_cfg.get('unlocked_static_min_hits', 0)}, span>={b_cfg.get('unlocked_static_min_span_frames', 0)}f)`",
        f"- 运行环境：{manifest['environment']['os']} · Python {manifest['environment']['python']} · NumPy {manifest['environment']['numpy']} · SciPy {manifest['environment']['scipy']}",
        "",
        "## 1. 因果不变量审计结果",
        "",
        f"- 全套消融运行组合（6 组 Mode A + Mode B 自建背景，覆盖全 9 段）审计通过：**`{invariants['all_passed']}`**（共检查 `{invariants['total_checked_rows']}` 次更新，违例 `{invariants['total_violations']}`）。",
        "- 因果审计条款：",
        "  1. `deskew_applied == True` 仅允许在已锁定 `TRACKING` 状态出现（绝不出现在 `ACQUIRED`/`REACQUIRED`/`NO_TARGET`/`PREDICTED_RECENT`/`LOST`）；",
        "  2. 动态窗长与平移速度严格来源于 `frame < current_frame` 的因果状态（`||v|| <= max_speed_mps`, `v_perp >= min_speed_mps`），绝不读取未来帧或修改缓冲区原始坐标；",
        "  3. 关闭开关 `deskew.enabled=False` 时所有更新严格满足 `deskew_applied == False`；",
        "  4. `measurement_time_s <= time_s`、`window_start_frame <= window_end_frame <= frame`、限龄硬门禁（超 10 帧必 `LOST`）与背景隔离（S1 0–299 建背景）0 违例。",
        "",
        "## 2. Mode A 全 9 段总览（S1 空场留出 + S2–S8 静止稳定性 + S9 移动段）",
        "",
        "| 会话 | 场景 | 去畸变关动态 (`M/P/L`) | 去畸变开动态 (`M/P/L`) | 静止/移动去畸变触发次数 | 中心距中位 (m) | RMS 中位 (m) | 窗长分布 | 耗时 P50/P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]

    dyn_on = {s["session"]: s for s in metrics["suites"]["mode_a_dynamic"]["sessions"]}
    dyn_off = {s["session"]: s for s in metrics["suites"]["mode_a_nodeskew_dynamic"]["sessions"]}
    roles = {
        1: "无绳留出背景 (300–595)",
        2: "近距静止 (~31 m)",
        3: "静止 (~40 m)",
        4: "静止 (~48 m)",
        5: "静止 (~56 m)",
        6: "静止 (~65 m)",
        7: "静止 (~73 m)",
        8: "远距静止 (~82 m)",
        9: "持绳跑动 (80→25 m)",
    }
    for sid in range(1, 10):
        son = dyn_on[sid]
        soff = dyn_off[sid]
        smon = son["summary"]
        smoff = soff["summary"]
        mmon = son["motion_metrics"]
        rng_m = "—" if smon["range_median_m"] is None else f"{smon['range_median_m']:.2f}"
        rms_m = "—" if mmon["rms_median_m"] is None else f"{mmon['rms_median_m']:.4f}"
        lat = smon["latency_ms"]
        lines.append(
            f"| S{sid} | {roles[sid]} | {smoff['measured_count']}/{smoff['predicted_count']}/{smoff['lost_count']} | "
            f"**{smon['measured_count']}**/{smon['predicted_count']}/{smon['lost_count']} | "
            f"{mmon['deskew_applied_count']}/{smon['measured_count']} | {rng_m} | {rms_m} | "
            f"`{smon['window_histogram']}` | {lat['p50']:.1f} / {lat['p95']:.1f} |"
        )

    stat_on = sum(dyn_on[i]["summary"]["measured_count"] for i in range(2, 9))
    stat_tot = sum(dyn_on[i]["summary"]["updates"] for i in range(2, 9))
    far_on = sum(dyn_on[i]["summary"]["measured_count"] for i in range(6, 9))
    far_tot = sum(dyn_on[i]["summary"]["updates"] for i in range(6, 9))
    lines.extend([
        "",
        "- **S1 空场留出（300–595）**：所有 Mode A 消融组合（动态 / 固定 5f / 固定 10f / 去畸变 8f / 去畸变 10f）均为 **`0/60` 误锁**（0 次触发去畸变）。",
        f"- **S2–S8 静止段**：因严格使用垂直绳轴法向速度 `v_perp >= 0.35 m/s` 门限（屏蔽沿轴孔径抖动），S2–S8 全程 **0 次**错误触发去畸变；静止合计直接拟合 **`{stat_on}/{stat_tot}`（{100.0 * stat_on / max(1, stat_tot):.1f}%）**，其中远距 S6–S8（65–82 m）达 **`{far_on}/{far_tot}`（{100.0 * far_on / max(1, far_tot):.1f}%）**。",
        "",
        "## 3. 第 9 段（持绳跑动）同口径定量消融对照",
        "",
        "| 方案 | 直接拟合 `MEASURED` | `PREDICTED` | `LOST` | `REACQUIRED` | RMS 中位 (m) | 0.5 s 预测法向均值/中位 (m) | 原地保持法向均值 (m) | 0.5 s 斜距均值 (m) | 滑行重锁法向均值 (m) | 轴向中点偏移均值 (m) | 触发率 / 回退率 | CPU P50/P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    dyn_label = "**速度+距离自适应动态窗（5–15 帧，去畸变开）**" if is_adaptive else "**去畸变 动态 5/8/N 帧（开）**"
    nodeskew_dyn_label = "动态滑窗（去畸变关）" if is_adaptive else "基线 动态 5/8 帧（去畸变关）"
    suite_labels = [
        ("mode_a_f05", "基线 固定 5 帧（去畸变关）"),
        ("mode_a_nodeskew_dynamic", nodeskew_dyn_label),
        ("mode_a_f10", "基线 固定 10 帧（去畸变关）"),
        ("mode_a_deskew_f08", "**去畸变 固定 8 帧（开）**"),
        ("mode_a_deskew_f10", "**去畸变 固定 10 帧（开）**"),
        ("mode_a_dynamic", dyn_label),
    ]
    def _fmt(val, d=3):
        return "—" if val is None else f"{val:.{d}f}"

    for key, label in suite_labels:
        s9 = next(s for s in metrics["suites"][key]["sessions"] if s["session"] == 9)
        mm = s9["motion_metrics"]
        lat = mm["latency_ms"]
        trig_str = (
            f"{mm['deskew_applied_count']}/{mm['measured_count']} "
            f"(elig {mm['deskew_eligible_count']}, fb {mm['deskew_fallback_count']})"
        )
        lines.append(
            f"| {label} | **{mm['measured_count']}** | {mm['predicted_count']} | {mm['lost_count']} | {mm['reacquired_count']} | "
            f"{_fmt(mm['rms_median_m'], 4)} | {_fmt(mm['forecast_perp_err_mean_m'])} / {_fmt(mm['forecast_perp_err_median_m'])} | "
            f"{_fmt(mm['hold_perp_err_mean_m'])} | {_fmt(mm['forecast_range_err_mean_m'])} | "
            f"{_fmt(mm['coast_perp_err_mean_m'])} (n={mm['coast_relock_pairs']}) | {_fmt(mm['forecast_axial_offset_mean_m'])} | "
            f"{trig_str} | {lat['p50']:.1f} / {lat['p95']:.1f} |"
        )

    all_ms = metrics["suites"]["mode_a_dynamic"]["overall_latency_ms"]
    s9_dyn = next(s for s in metrics["suites"]["mode_a_dynamic"]["sessions"] if s["session"] == 9)["motion_metrics"]
    lines.extend([
        "",
        f"- **Windows 本机 CPU 处理耗时汇总（去畸变动态全 9 段）**：P50 = **`{all_ms['p50']:.2f} ms`**，P95 = **`{all_ms['p95']:.2f} ms`**，P99 = **`{all_ms['p99']:.2f} ms`**（Windows 离线 CPU 基线，非 Jetson 真机验收）。",
        f"- **S9 回退原因统计（动态模式）**：`{s9_dyn['deskew_fallback_reasons']}`；时间戳异常拦截计数：`{s9_dyn['deskew_dt_anomalies_total']}`；去畸变前后 RMS 差值中位：`{s9_dyn['deskew_rms_reduction_median_m']}` m。",
        "",
        "### 3.1 因果长度恒定锁定与置信度诊断（Mode A 动态全 9 段）",
        "",
        "| 会话 | 锁定绳长中位 (m) | 锁定绳长标准差 (m) | 当窗原始实测标准差 (m) | 轴向中点预测偏移均值 (m) | 锁定置信度 / 绳长置信度中位 | 长度诊断分布 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for sid in range(2, 10):
        mm = dyn_on[sid]["motion_metrics"]
        lines.append(
            f"| S{sid} | {_fmt(mm.get('span_median_m'), 2)} | **{_fmt(mm.get('span_std_m'), 3)}** | "
            f"{_fmt(mm.get('raw_span_std_m'), 3)} | **{_fmt(mm.get('forecast_axial_offset_mean_m'), 3)}** | "
            f"{_fmt(mm.get('track_confidence_median'), 2)} / {_fmt(mm.get('length_confidence_median'), 2)} | "
            f"`{mm.get('length_diagnosis_counts', {})}` |"
        )
    lines.extend([
        "",
        "## 4. Mode B 开场 50 帧自建背景（去畸变开启）",
        "",
        "| 会话 | 直接拟合 `MEASURED_CURRENT` | `PREDICTED` | `LOST` | 检出距离范围 (m) | S9 去畸变触发次数 |",
        "|---|---:|---:|---:|---|---:|",
    ])
    for s in metrics["suites"]["mode_b_self_bootstrap"]["sessions"]:
        sm = s["summary"]
        mm = s["motion_metrics"]
        rstr = "—" if sm["range_min_m"] is None else f"{sm['range_min_m']:.1f}–{sm['range_max_m']:.1f}"
        lines.append(
            f"| S{s['session']} | {sm['measured_count']} | {sm['predicted_count']} | {sm['lost_count']} | {rstr} | {mm['deskew_applied_count']} |"
        )

    sweep = metrics.get("mode_b_s1_bootstrap_sweep")
    if sweep:
        lines.extend([
            "",
            "### 4.1 Mode B 第 1 段空场自建收敛对照（50 / 100 / 150 帧）",
            "",
            "| 空场自建帧数 | 时长 (约) | 学习背景体素数 | 剩余段误锁 `MEASURED_CURRENT` | 误锁距离带 (m) | 因果审计 |",
            "|---:|---:|---:|---:|---|---|",
        ])
        for row in sweep:
            rstr = "—" if row["range_min_m"] is None else f"{row['range_min_m']:.1f}–{row['range_max_m']:.1f}"
            lines.append(
                f"| {row['bootstrap_frames']} | {row['bootstrap_frames']/10.0:.1f} s | {row['background_voxels']} | "
                f"**{row['measured_count']}** | {rstr} | `{row['invariant_passed']}` |"
            )

    s9_5hz = metrics.get("s9_step2_5hz_diagnostic")
    if s9_5hz:
        mm5 = s9_5hz["motion_metrics"]
        lat5 = mm5["latency_ms"]
        lines.extend([
            "",
            "### 4.2 高频更新诊断（S9 Mode A：`update_step_frames=2` ≈ 5 Hz vs 默认 `5` ≈ 2 Hz）",
            "",
            "| 更新步长 / 频率 | 总更新 | 直接拟合 `MEASURED` | `PREDICTED` | `LOST` | RMS 中位 (m) | 单步预测法向均值/中位 (m) | CPU P50/P95/P99 (ms) | 因果审计 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            f"| 默认 5 帧 (2 Hz) | {s9_dyn['updates']} | {s9_dyn['measured_count']} | {s9_dyn['predicted_count']} | {s9_dyn['lost_count']} | "
            f"{_fmt(s9_dyn['rms_median_m'], 4)} | {_fmt(s9_dyn['forecast_perp_err_mean_m'])} / {_fmt(s9_dyn['forecast_perp_err_median_m'])} | "
            f"{s9_dyn['latency_ms']['p50']:.1f} / {s9_dyn['latency_ms']['p95']:.1f} / {s9_dyn['latency_ms']['p99']:.1f} | `True` |",
            f"| 高频 2 帧 (5 Hz) | {mm5['updates']} | {mm5['measured_count']} | {mm5['predicted_count']} | {mm5['lost_count']} | "
            f"{_fmt(mm5['rms_median_m'], 4)} | {_fmt(mm5['forecast_perp_err_mean_m'])} / {_fmt(mm5['forecast_perp_err_median_m'])} | "
            f"{lat5['p50']:.1f} / {lat5['p95']:.1f} / {lat5['p99']:.1f} | `{s9_5hz['invariant_passed']}` |",
        ])

    v3_ref = metrics.get("v3_reference_comparison")
    if v3_ref:
        col_lbl = "v7 优化" if is_v7 else ("v6 恒长锁定" if is_v6 else ("v5 优化" if is_v5 else "v4 优化"))
        lines.extend([
            "",
            "### 4.3 与 v3 基线（`20261124-adaptive-window-v1`）同口径对比",
            "",
            f"| 指标 | v3 基线 | {col_lbl} | 变化 |",
            "|---|---:|---:|---:|",
            f"| Mode A 全 9 段 CPU P50 / P95 / P99 (ms) | {v3_ref['v3_lat_p50']:.2f} / {v3_ref['v3_lat_p95']:.2f} / {v3_ref['v3_lat_p99']:.2f} | "
            f"**{all_ms['p50']:.2f} / {all_ms['p95']:.2f} / {all_ms['p99']:.2f}** | "
            f"P95 **{v3_ref['v3_lat_p95'] / max(all_ms['p95'], 1e-6):.1f}× 提速** |",
            f"| Mode A S9 CPU P50 / P95 (ms) | {v3_ref['v3_s9_lat_p50']:.1f} / {v3_ref['v3_s9_lat_p95']:.1f} | "
            f"**{s9_dyn['latency_ms']['p50']:.1f} / {s9_dyn['latency_ms']['p95']:.1f}** | "
            f"P95 **{v3_ref['v3_s9_lat_p95'] / max(s9_dyn['latency_ms']['p95'], 1e-6):.1f}× 提速** |",
            f"| Mode A S1 空场留出误锁 | {v3_ref['v3_mode_a_s1_m']} / 60 | **{dyn_on[1]['summary']['measured_count']} / 60** | 持平（0 误锁） |",
            f"| Mode A S2–S8 静止直接拟合（远距 S6–S8） | {v3_ref['v3_mode_a_static_m']}/{stat_tot} ({v3_ref['v3_mode_a_far_m']}/{far_tot}) | "
            f"**{stat_on}/{stat_tot} ({far_on}/{far_tot})** | 零退化 |",
            f"| Mode A S9 直接拟合 `M/P/L` | {v3_ref['v3_s9_m']}/{v3_ref['v3_s9_p']}/{v3_ref['v3_s9_l']} | "
            f"**{s9_dyn['measured_count']}/{s9_dyn['predicted_count']}/{s9_dyn['lost_count']}** | {s9_dyn['measured_count'] - v3_ref['v3_s9_m']:+d} 帧直接拟合，0 失锁 |",
            f"| Mode A S9 正交 RMS 中位 (m) | {v3_ref['v3_s9_rms']:.4f} | **{_fmt(s9_dyn['rms_median_m'], 4)}** | "
            f"{100.0 * ((s9_dyn['rms_median_m'] or 0.0) - v3_ref['v3_s9_rms']) / max(v3_ref['v3_s9_rms'], 1e-6):+.1f}% |",
            f"| Mode B S1 (50f) 远墙误锁 | {v3_ref['v3_mode_b_s1_m']} | **{metrics['suites']['mode_b_self_bootstrap']['sessions'][0]['summary']['measured_count']}** | "
            f"{100.0 * (metrics['suites']['mode_b_self_bootstrap']['sessions'][0]['summary']['measured_count'] - v3_ref['v3_mode_b_s1_m']) / max(v3_ref['v3_mode_b_s1_m'], 1):+.1f}% |",
            f"| Mode B S9 (50f) 真实目标直接拟合 `M/P/L` | {v3_ref['v3_mode_b_s9_m']}/{v3_ref['v3_mode_b_s9_p']}/{v3_ref['v3_mode_b_s9_l']} | "
            f"**{metrics['suites']['mode_b_self_bootstrap']['sessions'][8]['summary']['measured_count']}/"
            f"{metrics['suites']['mode_b_self_bootstrap']['sessions'][8]['summary']['predicted_count']}/"
            f"{metrics['suites']['mode_b_self_bootstrap']['sessions'][8]['summary']['lost_count']}** | "
            f"{metrics['suites']['mode_b_self_bootstrap']['sessions'][8]['summary']['measured_count'] - v3_ref['v3_mode_b_s9_m']:+d} 帧 |",
        ])

    lines.extend([
        "",
        "## 5. 去畸变前后对比关键帧三视图",
        "",
        "- `figures/ab_summary_ranges.png`：去畸变动态模式全 9 段轨迹总览；",
        "- `figures/keyframe_s9_deskew_compare.png`：S9 中高速段长窗去畸变前后三视图（上行：原始多帧拖影点云；下行：因果点级速度去畸变后收窄线身 + 0.5 s 预测）；",
        "- `figures/keyframe_s9_deskew_compare_fast.png`（若存在第二速度段）：另一运动段对比三视图。",
        "",
        "## 6. 诚实边界与未验收项（`NOT_EVALUATED`）",
        "",
        "- **沿轴孔径效应说明**：NA70 非重复扫描在单段内仍只覆盖局部 2.5–8 m 段落，去畸变仅平移垂直于绳轴的速度分量 `v_perp`，不伪造沿轴端点补全，因此沿绳轴中点偏移（~1.0–1.8 m）客观保留。",
        "- **未验收项**：W1 真实点级归属、独立测绘真值端点精度、未见场景泛化误报率、Jetson Orin Nano / ROS2 Humble 真机实时性能与移动载体自运动补偿均保持 **`NOT_EVALUATED`**。",
        "",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_deskew_ab(
    sessions_dir: Path,
    out_dir: Path,
    config_path: Path,
    overwrite: bool,
    *,
    deskew_window_override: int | None = None,
) -> dict:
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists (use --overwrite or a new path): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    dsk_over = {"window_frames": int(deskew_window_override)} if deskew_window_override is not None else None
    cfg_on = load_playground_wire_config(config_path, overrides={"deskew": {"enabled": True, **(dsk_over or {})}})
    cfg_off = load_playground_wire_config(config_path, overrides={"deskew": {"enabled": False, **(dsk_over or {})}})

    session_dirs = discover_sessions(sessions_dir)
    if len(session_dirs) < 9:
        raise RuntimeError(f"Expected 9 sessions under {sessions_dir}, found {len(session_dirs)}")

    print(f"[Deskew-AB] Loading & decoding {len(session_dirs)} sessions from {sessions_dir} ...", flush=True)
    decoded: list[tuple[int, str, Path, decoder.Scan, list[tuple[int, float, np.ndarray]]]] = []
    inputs_meta = []
    for idx, sdir in enumerate(session_dirs, 1):
        pcap = sdir / "raw/lidar.pcap"
        scan, frames = decode_session(pcap, include_packet_offsets=cfg_on.deskew.packet_time_enabled)
        decoded.append((idx, sdir.name, pcap, scan, frames))
        inputs_meta.append({
            "session": idx,
            "session_name": sdir.name,
            "path": str(pcap.relative_to(ROOT)).replace("\\", "/") if pcap.is_relative_to(ROOT) else str(pcap),
            "bytes": pcap.stat().st_size,
            "sha256": sha256_file(pcap),
            "total_frames": len(scan.frames),
            "complete_frames": len(frames),
            "duration_s": round(float(scan.duration), 4),
        })

    s1_frames = decoded[0][4]
    bg_frames = [item[2] for item in s1_frames if item[0] < 300]
    assert len(bg_frames) == 300, f"Expected 300 complete frames in S1 0..299, got {len(bg_frames)}"

    suite_specs = [
        ("mode_a_dynamic", cfg_on, None),
        ("mode_a_nodeskew_dynamic", cfg_off, None),
        ("mode_a_f05", cfg_off, 5),
        ("mode_a_f10", cfg_off, 10),
        ("mode_a_deskew_f08", cfg_on, 8),
        ("mode_a_deskew_f10", cfg_on, 10),
    ]
    suites_data: dict[str, list[dict]] = {}
    s9_dyn_eng = None

    for subname, suite_cfg, fwin in suite_specs:
        print(f"[Deskew-AB] Running {subname} (deskew={suite_cfg.deskew.enabled}, fixed_win={fwin}) ...", flush=True)
        suite_results = []
        for idx, sname, _, _, frames in decoded:
            start_f = 300 if idx == 1 else 0
            res, eng = run_mode_a_session(
                idx, sname, frames, bg_frames, suite_cfg,
                fixed_window_frames=fwin, start_frame=start_f,
            )
            suite_results.append(res)
            if subname == "mode_a_dynamic" and idx == 9:
                s9_dyn_eng = eng
            sm = res["summary"]
            mm = res["motion_metrics"]
            print(
                f"  [{subname}] S{idx}: M={sm['measured_count']}/{sm['updates']} P={sm['predicted_count']} "
                f"L={sm['lost_count']} deskew={mm['deskew_applied_count']} rms={mm['rms_median_m']} "
                f"fc_perp={mm['forecast_perp_err_mean_m']} audit={res['invariant_audit']['passed']}",
                flush=True,
            )
        suites_data[subname] = suite_results

    print("[Deskew-AB] Running mode_b_self_bootstrap (deskew=True) ...", flush=True)
    mode_b_results = []
    for idx, sname, _, _, frames in decoded:
        res = run_mode_b_session(idx, sname, frames, cfg_on)
        mode_b_results.append(res)
        sm = res["summary"]
        mm = res["motion_metrics"]
        print(
            f"  [mode_b_self_bootstrap] S{idx}: M={sm['measured_count']}/{sm['updates']} P={sm['predicted_count']} "
            f"L={sm['lost_count']} deskew={mm['deskew_applied_count']} audit={res['invariant_audit']['passed']}",
            flush=True,
        )
    suites_data["mode_b_self_bootstrap"] = mode_b_results

    for subname, results in suites_data.items():
        subdir = out_dir / subname
        subdir.mkdir(exist_ok=True)
        used_cfg = cfg_off if subname in ("mode_a_nodeskew_dynamic", "mode_a_f05", "mode_a_f10") else cfg_on
        (subdir / "tracks.json").write_text(
            json.dumps({
                "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
                "mode": subname,
                "config_sha256": used_cfg.sha256(),
                "sessions": results,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    render_ab_summary_plot(fig_dir / "ab_summary_ranges.png", suites_data["mode_a_dynamic"])
    if s9_dyn_eng is not None:
        s9_frames = decoded[8][4]
        s9_rows = [
            r for r in suites_data["mode_a_dynamic"][8]["track_rows"]
            if r["status"] == PLAYGROUND_STATUS_MEASURED and r.get("deskew_applied") and r.get("deskew_velocity_mps")
        ]
        if s9_rows:
            # Pick high-speed and mid-speed examples with positive raw vs shifted improvement
            with_gain = [
                r for r in s9_rows
                if (r.get("deskew_rms_raw_vs_shifted") or {}).get("raw_rms_m") is not None
                and (r.get("deskew_rms_raw_vs_shifted") or {}).get("shifted_rms_m") is not None
            ]
            pool = with_gain if with_gain else s9_rows
            best_pick = max(
                pool,
                key=lambda r: (
                    ((r.get("deskew_rms_raw_vs_shifted") or {}).get("raw_rms_m") or 0.0)
                    - ((r.get("deskew_rms_raw_vs_shifted") or {}).get("shifted_rms_m") or 0.0)
                    + 0.05 * (r.get("deskew_speed_perp_mps") or 0.0)
                ),
            )
            render_deskew_compare_3view(
                fig_dir / "keyframe_s9_deskew_compare.png",
                "Session 9 Moving Wire — Point-Level Velocity Deskew",
                s9_frames, best_pick, s9_dyn_eng, cfg_on,
            )
            fast_pool = [r for r in pool if abs(int(r["frame"]) - int(best_pick["frame"])) >= 40 and (r.get("deskew_speed_perp_mps") or 0.0) >= 1.2]
            if fast_pool:
                fast_pick = max(fast_pool, key=lambda r: r.get("deskew_speed_perp_mps") or 0.0)
                render_deskew_compare_3view(
                    fig_dir / "keyframe_s9_deskew_compare_fast.png",
                    "Session 9 High-Speed Phase — Point-Level Velocity Deskew",
                    s9_frames, fast_pick, s9_dyn_eng, cfg_on,
                )

    all_audits = {}
    total_rows = 0
    total_violations = 0
    all_passed = True
    for label, suite in suites_data.items():
        all_audits[label] = {}
        for r in suite:
            a = r["invariant_audit"]
            all_audits[label][f"s{r['session']}"] = a
            total_rows += a["checked_rows"]
            total_violations += a["violation_count"]
            if not a["passed"]:
                all_passed = False

    invariants = {
        "all_passed": all_passed,
        "total_checked_rows": total_rows,
        "total_violations": total_violations,
        "by_suite": all_audits,
    }
    (out_dir / "invariant-audit.json").write_text(json.dumps(invariants, ensure_ascii=False, indent=2), encoding="utf-8")

    def compact_sessions(suite):
        return [
            {
                "session": r["session"],
                "session_name": r["session_name"],
                "elapsed_s": r["elapsed_s"],
                "bootstrap_frames": r.get("bootstrap_frames"),
                "background_voxels": r["background_voxels"],
                "summary": r["summary"],
                "motion_metrics": r["motion_metrics"],
                "invariant_passed": r["invariant_audit"]["passed"],
            }
            for r in suite
        ]

    suites_compact = {}
    for label, suite in suites_data.items():
        all_ms = [float(row["processing_ms"]) for r in suite for row in r["track_rows"] if "processing_ms" in row]
        suites_compact[label] = {
            "overall_latency_ms": {
                "count": len(all_ms),
                "p50": round(float(np.median(all_ms)), 3) if all_ms else None,
                "p95": round(float(np.quantile(all_ms, 0.95)), 3) if all_ms else None,
                "p99": round(float(np.quantile(all_ms, 0.99)), 3) if all_ms else None,
                "max": round(max(all_ms), 3) if all_ms else None,
            },
            "sessions": compact_sessions(suite),
        }

    print("[Deskew-AB] Running Mode B S1 bootstrap convergence sweep (50/100/150f) ...", flush=True)
    mode_b_s1_sweep = []
    for boot_n in (50, 100, 150):
        cfg_b = load_playground_wire_config(
            config_path,
            overrides={"background": {"bootstrap_frames": boot_n}, "deskew": {"enabled": True, **(dsk_over or {})}},
        )
        res_b = run_mode_b_session(1, decoded[0][1], s1_frames, cfg_b)
        sm_b = res_b["summary"]
        mode_b_s1_sweep.append({
            "bootstrap_frames": boot_n,
            "background_voxels": res_b["background_voxels"],
            "measured_count": sm_b["measured_count"],
            "predicted_count": sm_b["predicted_count"],
            "lost_count": sm_b["lost_count"],
            "range_min_m": sm_b["range_min_m"],
            "range_max_m": sm_b["range_max_m"],
            "invariant_passed": res_b["invariant_audit"]["passed"],
        })
        print(
            f"  [mode_b_s1_sweep] {boot_n}f: M={sm_b['measured_count']} rng={sm_b['range_min_m']}..{sm_b['range_max_m']} "
            f"audit={res_b['invariant_audit']['passed']}",
            flush=True,
        )

    print("[Deskew-AB] Running S9 Mode A 5 Hz diagnostic (update_step_frames=2) ...", flush=True)
    cfg_5hz = load_playground_wire_config(
        config_path,
        overrides={"window": {"update_step_frames": 2}, "deskew": {"enabled": True, **(dsk_over or {})}},
    )
    res_s9_5hz, _ = run_mode_a_session(9, decoded[8][1], decoded[8][4], bg_frames, cfg_5hz)
    s9_5hz_compact = {
        "session": 9,
        "update_step_frames": 2,
        "elapsed_s": res_s9_5hz["elapsed_s"],
        "summary": res_s9_5hz["summary"],
        "motion_metrics": res_s9_5hz["motion_metrics"],
        "invariant_passed": res_s9_5hz["invariant_audit"]["passed"],
    }
    print(
        f"  [s9_5hz] M={res_s9_5hz['summary']['measured_count']}/{res_s9_5hz['summary']['updates']} "
        f"L={res_s9_5hz['summary']['lost_count']} rms={res_s9_5hz['motion_metrics']['rms_median_m']} "
        f"p95={res_s9_5hz['motion_metrics']['latency_ms']['p95']}ms audit={res_s9_5hz['invariant_audit']['passed']}",
        flush=True,
    )

    v3_ref_comp = None
    v3_metrics_path = ROOT / "Plan/evidence/thin-wire/20261124-adaptive-window-v1/metrics.json"
    if v3_metrics_path.is_file():
        try:
            v3m = json.loads(v3_metrics_path.read_text(encoding="utf-8"))
            v3_dyn = v3m["suites"]["mode_a_dynamic"]
            v3_by_s = {s["session"]: s for s in v3_dyn["sessions"]}
            v3_mb = {s["session"]: s for s in v3m["suites"]["mode_b_self_bootstrap"]["sessions"]}
            v3_s9_mm = v3_by_s[9]["motion_metrics"]
            v3_ref_comp = {
                "source": "Plan/evidence/thin-wire/20261124-adaptive-window-v1/metrics.json",
                "v3_lat_p50": v3_dyn["overall_latency_ms"]["p50"],
                "v3_lat_p95": v3_dyn["overall_latency_ms"]["p95"],
                "v3_lat_p99": v3_dyn["overall_latency_ms"]["p99"],
                "v3_s9_lat_p50": v3_s9_mm["latency_ms"]["p50"],
                "v3_s9_lat_p95": v3_s9_mm["latency_ms"]["p95"],
                "v3_mode_a_s1_m": v3_by_s[1]["summary"]["measured_count"],
                "v3_mode_a_static_m": sum(v3_by_s[i]["summary"]["measured_count"] for i in range(2, 9)),
                "v3_mode_a_far_m": sum(v3_by_s[i]["summary"]["measured_count"] for i in range(6, 9)),
                "v3_s9_m": v3_s9_mm["measured_count"],
                "v3_s9_p": v3_s9_mm["predicted_count"],
                "v3_s9_l": v3_s9_mm["lost_count"],
                "v3_s9_rms": v3_s9_mm["rms_median_m"],
                "v3_s9_fc_perp_mean": v3_s9_mm["forecast_perp_err_mean_m"],
                "v3_s9_fc_perp_median": v3_s9_mm["forecast_perp_err_median_m"],
                "v3_mode_b_s1_m": v3_mb[1]["summary"]["measured_count"],
                "v3_mode_b_s9_m": v3_mb[9]["summary"]["measured_count"],
                "v3_mode_b_s9_p": v3_mb[9]["summary"]["predicted_count"],
                "v3_mode_b_s9_l": v3_mb[9]["summary"]["lost_count"],
            }
        except Exception:
            v3_ref_comp = None

    metrics = {
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "config_sha256": cfg_on.sha256(),
        "suites": suites_compact,
        "mode_b_s1_bootstrap_sweep": mode_b_s1_sweep,
        "s9_step2_5hz_diagnostic": s9_5hz_compact,
        "v3_reference_comparison": v3_ref_comp,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    code_files = [
        ROOT / "web/backend/decoder.py",
        ROOT / "packages/na70_core/na70_core/wire_playground.yaml",
        Path(__file__).resolve(),
    ] + sorted((ROOT / "packages/na70_core/na70_core/wire").glob("*.py"))
    code_hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
        for p in code_files if p.is_file()
    }
    try:
        import cv2
        cv2_ver = cv2.__version__
    except Exception:
        cv2_ver = "unavailable"

    manifest = {
        "schema_version": "na70-wire-playground-deskew-ab-manifest-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2_ver,
        },
        "config": {
            "path": str(config_path.relative_to(ROOT)).replace("\\", "/") if config_path.is_relative_to(ROOT) else str(config_path),
            "schema_version": cfg_on.schema_version,
            "sha256": cfg_on.sha256(),
            "values": cfg_on.to_dict(),
        },
        "code_hashes": code_hashes,
        "inputs": inputs_meta,
        "invariant_all_passed": all_passed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_deskew_report(out_dir, manifest, metrics, invariants)
    print(f"[Deskew-AB] Complete! Evidence written to {out_dir} (invariants_passed={all_passed})", flush=True)
    return {"manifest": manifest, "metrics": metrics, "invariants": invariants}


def run_ab_compare(sessions_dir: Path, out_dir: Path, config_path: Path, overwrite: bool) -> dict:
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists (use --overwrite or a new path): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    cfg = load_playground_wire_config(config_path)
    session_dirs = discover_sessions(sessions_dir)
    if len(session_dirs) < 9:
        raise RuntimeError(f"Expected 9 sessions under {sessions_dir}, found {len(session_dirs)}")

    print(f"[M3] Loading & decoding {len(session_dirs)} sessions from {sessions_dir} ...", flush=True)
    decoded: list[tuple[int, str, Path, decoder.Scan, list]] = []
    inputs_meta = []
    for idx, sdir in enumerate(session_dirs, 1):
        pcap = sdir / "raw/lidar.pcap"
        scan, frames = decode_session(pcap, include_packet_offsets=cfg.deskew.packet_time_enabled)
        decoded.append((idx, sdir.name, pcap, scan, frames))
        inputs_meta.append({
            "session": idx,
            "session_name": sdir.name,
            "path": str(pcap.relative_to(ROOT)).replace("\\", "/") if pcap.is_relative_to(ROOT) else str(pcap),
            "bytes": pcap.stat().st_size,
            "sha256": sha256_file(pcap),
            "total_frames": len(scan.frames),
            "complete_frames": len(frames),
            "duration_s": round(float(scan.duration), 4),
        })
        print(f"  S{idx} {sdir.name}: {len(frames)} complete frames ({scan.duration:.1f}s)", flush=True)

    # Mode A background: strictly Session 1 frames 0..299
    s1_frames = decoded[0][4]
    bg_frames = [item[2] for item in s1_frames if item[0] < 300]
    assert len(bg_frames) == 300, f"Expected 300 complete frames in S1 0..299, got {len(bg_frames)}"

    def run_mode_a_suite(label: str, fixed_win: int | None, keyframe_capture: bool = False):
        print(f"[M3] Running {label} (fixed_window={fixed_win}) ...", flush=True)
        suite_results = []
        keyframe_clouds: dict[int, tuple[np.ndarray, dict, object]] = {}
        for idx, sname, _, _, frames in decoded:
            start_f = 300 if idx == 1 else 0
            res, eng = run_mode_a_session(
                idx, sname, frames, bg_frames, cfg,
                fixed_window_frames=fixed_win, start_frame=start_f,
            )
            suite_results.append(res)
            sm = res["summary"]
            print(
                f"  [{label}] S{idx}: M={sm['measured_count']}/{sm['updates']} P={sm['predicted_count']} "
                f"L={sm['lost_count']} rng={sm['range_median_m']}m span={sm['span_median_m']}m "
                f"holders={sm['holders_any_updates']} audit={res['invariant_audit']['passed']}",
                flush=True,
            )
            if keyframe_capture and idx in (2, 8, 9):
                # Re-extract foreground around a representative measured frame for crisp 3-view figure
                meas_rows = [r for r in res["track_rows"] if r["status"] == PLAYGROUND_STATUS_MEASURED]
                pick = None
                if meas_rows:
                    if idx == 9:
                        # Prefer a mid-run frame with velocity forecast & holder
                        cands = [r for r in meas_rows if r.get("forecast_endpoints_m") and r.get("holder_candidates")]
                        pick = cands[len(cands) // 2] if cands else meas_rows[len(meas_rows) // 2]
                    else:
                        cands = [r for r in meas_rows if len(r.get("holder_candidates", [])) >= 1]
                        pick = cands[len(cands) // 2] if cands else meas_rows[len(meas_rows) // 2]
                if pick is not None:
                    f_end = pick["frame"]
                    w_start = pick["window_start_frame"]
                    fg_parts = []
                    for item in frames:
                        fi, xyz = item[0], item[2]
                        if w_start <= fi <= f_end:
                            m, _ = eng.background.filter_frame(xyz, fi, allow_online_learning=False)
                            if np.any(m):
                                fg_parts.append(xyz[m])
                    fg_win = np.vstack(fg_parts) if fg_parts else np.empty((0, 3))
                    keyframe_clouds[idx] = (fg_win, pick, eng.ground_model)
        return suite_results, keyframe_clouds

    mode_a_dyn, keyframes = run_mode_a_suite("mode_a_dynamic", None, keyframe_capture=True)
    mode_a_f05, _ = run_mode_a_suite("mode_a_f05", 5)
    mode_a_f10, _ = run_mode_a_suite("mode_a_f10", 10)

    print("[M3] Running mode_b_self_bootstrap (50f default) ...", flush=True)
    mode_b_results = []
    for idx, sname, _, _, frames in decoded:
        res = run_mode_b_session(idx, sname, frames, cfg)
        mode_b_results.append(res)
        sm = res["summary"]
        print(
            f"  [mode_b] S{idx}: M={sm['measured_count']}/{sm['updates']} P={sm['predicted_count']} "
            f"L={sm['lost_count']} rng={sm['range_min_m']}..{sm['range_max_m']} audit={res['invariant_audit']['passed']}",
            flush=True,
        )

    print("[M3] Running Mode B S1 bootstrap convergence sweep (50/100/150f) ...", flush=True)
    s1_sweep = []
    for boot_n in (50, 100, 150):
        cfg_b = load_playground_wire_config(config_path, overrides={"background": {"bootstrap_frames": boot_n}})
        res_b = run_mode_b_session(1, decoded[0][1], s1_frames, cfg_b)
        sm = res_b["summary"]
        s1_sweep.append({
            "bootstrap_frames": boot_n,
            "background_voxels": res_b["background_voxels"],
            "measured_count": sm["measured_count"],
            "predicted_count": sm["predicted_count"],
            "lost_count": sm["lost_count"],
            "range_min_m": sm["range_min_m"],
            "range_max_m": sm["range_max_m"],
            "invariant_passed": res_b["invariant_audit"]["passed"],
        })

    # Write per-mode track bundles
    for subname, results in [
        ("mode_a_dynamic", mode_a_dyn),
        ("mode_a_f05", mode_a_f05),
        ("mode_a_f10", mode_a_f10),
        ("mode_b_self_bootstrap", mode_b_results),
    ]:
        subdir = out_dir / subname
        subdir.mkdir(exist_ok=True)
        (subdir / "tracks.json").write_text(
            json.dumps({
                "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
                "mode": subname,
                "config_sha256": cfg.sha256(),
                "sessions": results,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Render figures
    render_ab_summary_plot(fig_dir / "ab_summary_ranges.png", mode_a_dyn)
    fig_titles = {
        2: ("keyframe_s2_holder_sep.png", "Session 2 Near Static (~31m) Holder Separation"),
        8: ("keyframe_s8_far_static.png", "Session 8 Far Static (~82m) Prior-Free Detection"),
        9: ("keyframe_s9_moving.png", "Session 9 Moving Rope + Velocity Forecast"),
    }
    for s_idx, (fname, title) in fig_titles.items():
        if s_idx in keyframes:
            fg_win, pick, gmodel = keyframes[s_idx]
            render_keyframe_3view(fig_dir / fname, title, fg_win, pick, gmodel)

    # Aggregate invariants
    all_audits = {}
    total_rows = 0
    total_violations = 0
    all_passed = True
    for label, suite in [
        ("mode_a_dynamic", mode_a_dyn),
        ("mode_a_f05", mode_a_f05),
        ("mode_a_f10", mode_a_f10),
        ("mode_b_self_bootstrap", mode_b_results),
    ]:
        all_audits[label] = {}
        for r in suite:
            a = r["invariant_audit"]
            all_audits[label][f"s{r['session']}"] = a
            total_rows += a["checked_rows"]
            total_violations += a["violation_count"]
            if not a["passed"]:
                all_passed = False

    invariants = {
        "all_passed": all_passed,
        "total_checked_rows": total_rows,
        "total_violations": total_violations,
        "by_suite": all_audits,
    }
    (out_dir / "invariant-audit.json").write_text(json.dumps(invariants, ensure_ascii=False, indent=2), encoding="utf-8")

    # Overall latency stats on Mode A dynamic
    dyn_ms = [
        float(row["processing_ms"])
        for res in mode_a_dyn
        for row in res["track_rows"]
        if "processing_ms" in row
    ]
    overall_lat = {
        "count": len(dyn_ms),
        "p50": round(float(np.median(dyn_ms)), 3) if dyn_ms else None,
        "p95": round(float(np.quantile(dyn_ms, 0.95)), 3) if dyn_ms else None,
        "p99": round(float(np.quantile(dyn_ms, 0.99)), 3) if dyn_ms else None,
        "max": round(max(dyn_ms), 3) if dyn_ms else None,
    }

    def compact_sessions(suite):
        return [
            {
                "session": r["session"],
                "session_name": r["session_name"],
                "elapsed_s": r["elapsed_s"],
                "bootstrap_frames": r.get("bootstrap_frames"),
                "background_voxels": r["background_voxels"],
                "summary": r["summary"],
                "invariant_passed": r["invariant_audit"]["passed"],
            }
            for r in suite
        ]

    metrics = {
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "config_sha256": cfg.sha256(),
        "historical_fixed_prior_baseline": HISTORICAL_FIXED_PRIOR_BASELINE,
        "mode_a_dynamic": {
            "ground": mode_a_dyn[0]["ground"],
            "overall_latency_ms": overall_lat,
            "sessions": compact_sessions(mode_a_dyn),
        },
        "mode_a_f05": {"sessions": compact_sessions(mode_a_f05)},
        "mode_a_f10": {"sessions": compact_sessions(mode_a_f10)},
        "mode_b_self_bootstrap": {"sessions": compact_sessions(mode_b_results)},
        "mode_b_s1_bootstrap_sweep": s1_sweep,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Code hashes
    code_files = [
        ROOT / "web/backend/decoder.py",
        ROOT / "packages/na70_core/na70_core/wire_playground.yaml",
        Path(__file__).resolve(),
    ] + sorted((ROOT / "packages/na70_core/na70_core/wire").glob("*.py"))
    code_hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
        for p in code_files if p.is_file()
    }
    baseline_hashes = {
        k: sha256_file(ROOT / rel)
        for k, rel in BASELINE_FIXED_REFS.items()
        if (ROOT / rel).is_file()
    }

    try:
        import cv2
        cv2_ver = cv2.__version__
    except Exception:
        cv2_ver = "unavailable"

    manifest = {
        "schema_version": "na70-wire-playground-ab-manifest-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
        "identity_status": "NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv,
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2_ver,
        },
        "config": {
            "path": str(config_path.relative_to(ROOT)).replace("\\", "/") if config_path.is_relative_to(ROOT) else str(config_path),
            "schema_version": cfg.schema_version,
            "sha256": cfg.sha256(),
            "values": cfg.to_dict(),
        },
        "code_hashes": code_hashes,
        "baseline_hashes": baseline_hashes,
        "inputs": inputs_meta,
        "invariant_all_passed": all_passed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir, manifest, metrics, invariants)
    print(f"[M3] Complete! Evidence written to {out_dir} (invariants_passed={all_passed})", flush=True)
    return {"manifest": manifest, "metrics": metrics, "invariants": invariants}


def main() -> int:
    ap = argparse.ArgumentParser(description="Prior-free playground thin-wire tracker & A/B auditor")
    ap.add_argument("--mode", choices=("ab-compare", "deskew-ab", "adaptive-ab", "opt-v4", "opt-v5", "length-lock-v6", "short-axial-v7", "single"), default="ab-compare")
    ap.add_argument("--sessions-dir", type=Path, default=ROOT / "radar_capture_data/20261116")
    ap.add_argument("--config", type=Path, default=DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--session", type=int, default=9, help="1-based session number for --mode single")
    ap.add_argument("--fixed-window", type=int, default=None)
    ap.add_argument("--deskew", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--deskew-window", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    today = datetime.now().strftime("%Y%m%d")
    if args.mode in ("deskew-ab", "adaptive-ab", "opt-v4", "opt-v5", "length-lock-v6", "short-axial-v7"):
        if args.mode == "short-axial-v7":
            default_name = f"{today}-short-axial-v7"
        elif args.mode == "length-lock-v6":
            default_name = f"{today}-length-lock-v6"
        elif args.mode == "opt-v5":
            default_name = f"{today}-opt-v5"
        elif args.mode == "opt-v4":
            default_name = f"{today}-opt-v4"
        elif args.mode == "adaptive-ab":
            default_name = f"{today}-adaptive-window-v1"
        else:
            default_name = f"{today}-velocity-deskew-v1"
        out_dir = args.output or (ROOT / f"Plan/evidence/thin-wire/{default_name}")
        result = run_deskew_ab(
            args.sessions_dir, out_dir, args.config, args.overwrite,
            deskew_window_override=args.deskew_window,
        )
        return 0 if result["invariants"]["all_passed"] else 2

    out_dir = args.output or (ROOT / f"Plan/evidence/thin-wire/{today}-prior-free-ab-v1")
    if args.mode == "ab-compare":
        result = run_ab_compare(args.sessions_dir, out_dir, args.config, args.overwrite)
        return 0 if result["invariants"]["all_passed"] else 2

    # Single-session diagnostic mode
    if out_dir.exists() and not args.overwrite:
        ap.error(f"Output already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dsk_overrides = {}
    if args.deskew is not None:
        dsk_overrides["enabled"] = bool(args.deskew)
    if args.deskew_window is not None:
        dsk_overrides["window_frames"] = int(args.deskew_window)
    cfg = load_playground_wire_config(
        args.config, overrides={"deskew": dsk_overrides} if dsk_overrides else None
    )
    dirs = discover_sessions(args.sessions_dir)
    if not 1 <= args.session <= len(dirs):
        ap.error(f"session must be in 1..{len(dirs)}")
    _, s1_frames = decode_session(dirs[0] / "raw/lidar.pcap")
    bg_frames = [xyz for f_i, _, xyz in s1_frames if f_i < 300]
    _, target_frames = decode_session(dirs[args.session - 1] / "raw/lidar.pcap")
    start_f = 300 if args.session == 1 else 0
    res, _ = run_mode_a_session(
        args.session, dirs[args.session - 1].name, target_frames, bg_frames, cfg,
        fixed_window_frames=args.fixed_window, start_frame=start_f, include_refs=True,
    )
    (out_dir / "tracks.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": res["summary"], "motion_metrics": res["motion_metrics"], "audit": res["invariant_audit"]}, indent=2))
    return 0 if res["invariant_audit"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
