"""Unified anti-cheating evaluation harness for NA70 2.5D/3D human perception & multi-object tracking.

Evaluates ANY version on TWO strictly separated benchmark tracks:
  1. REAL_PCAP_DIAGNOSTIC (12 sessions, 17 runs: 20261116 S1..S9 Mode A + S1 Mode B 50f/100f
     + 1125 S1/S2/S3 Mode M & Mode B 50f):
     - Thin-wire 17/17 bit-exact zero degradation (`scene_objects_enabled=False` vs `True`)
     - Causal audit + real-PCAP prefix-truncation equivalence (0 violations)
     - 20261116 S1 empty-field static FP rate (< 1.0%, target 0.00%)
     - UNKNOWN_MOVING share of non-holder MOVING observations & root-cause decomposition
       (clutter_noise cliff / dz<0.5 / xy>2.4 smear vs merge / unlinked holder / low-conf)
     - Same-track Semantic Label Flip Rate
     - Short fragment track ratio (span < 15 frames) & mean/median track lifetime
     - Dual-end wire_holder coverage on wire-measured frames
     - Range-stratified detection & classification (<20 m / 20-35 m / 35-50 m / >50 m)
     - `pedestrian_runner` vs `size_tier=LARGE` contradiction audit (must be 0)
     - Windows CPU incremental latency P50/P95/P99/Max + process peak RSS (MB)
     - Optional Top-10 failure cases export (`--export-failures`)
     - Optional 1125 S2/S3 `PENDING_HUMAN_REVIEW` JSON templates (`--export-review-templates`)
     - Optional human-verified GT scoring (`--human-gt-json`)
  2. SYNTHETIC 8-scenario GT MOT benchmark:
     - Human Precision / Recall / F1, Non-human UNKNOWN_MOVING accuracy,
       Side-by-side separation rate, Far-sparse partial-scan recall, Pause retention,
       Dual-holder recall, MOTA, IDF1, IDSW, 0 static fence FP, 0 wire crosstalk.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
from dataclasses import replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Single-stream embedded/Jetson-parity BLAS threading: avoids OpenBLAS multi-thread spin-wait
# jitter on small (<=24 x 128) matrices during real-time per-tick latency benchmarking.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages" / "na70_core"), str(ROOT / "tools")]

from eval_v9_imm_semantics import _decode_pcap_4d  # noqa: E402
from eval_wire_1125_v8 import summarize as summarize_1125  # noqa: E402
from na70_core.semantics import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_SEMANTICS_CONFIG_PATH,
    MOTION_STATE_MOVING,
    SIZE_TIER_LARGE,
    UNKNOWN_MOVING_LABEL,
    load_semantics_config,
)
from na70_core.semantics.human_benchmark import run_synthetic_human_benchmark  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_MEASURED,
    PlaygroundWireEngine,
    load_playground_wire_config,
)
from run_playground_wire_tracker import (  # noqa: E402
    audit_causal_invariants,
    compute_motion_metrics,
    summarize_session_rows,
)


WIRE_STRIP_KEYS = frozenset({"processing_ms", "moving_objects", "moving_object_summary"})
RANGE_BUCKETS = (("<20m", 0.0, 20.0), ("20-35m", 20.0, 35.0), ("35-50m", 35.0, 50.0), (">50m", 50.0, 1e9))


def _get_peak_rss_mb() -> float | None:
    """Measure process peak resident set size honestly (returns None if unavailable, never fakes 0)."""
    if sys.platform == "win32":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = k32.GetCurrentProcess()
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            return None
    else:
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            return round(float(ru.ru_maxrss) / 1024.0, 2)
        except Exception:
            return None
    return None


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "UNKNOWN"


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compare_wire_bit_exact(rows_off: list[dict], rows_on: list[dict]) -> dict:
    if len(rows_off) != len(rows_on):
        return {"bit_exact": False, "reason": f"row count mismatch {len(rows_off)} vs {len(rows_on)}"}
    mismatches = 0
    first_diff = None
    for idx, (ro, rn) in enumerate(zip(rows_off, rows_on)):
        a = {k: v for k, v in ro.items() if k not in WIRE_STRIP_KEYS}
        b = {k: v for k, v in rn.items() if k not in WIRE_STRIP_KEYS}
        if a != b:
            mismatches += 1
            if first_diff is None:
                diff_keys = sorted(k for k in (set(a) | set(b)) if a.get(k) != b.get(k))
                first_diff = {"row_idx": idx, "frame": ro.get("frame"), "diff_keys": diff_keys[:8]}
    return {"bit_exact": mismatches == 0, "mismatch_rows": mismatches, "first_diff": first_diff}


def _run_engine_session(
    cfg,
    frames: list,
    *,
    start_frame: int = 0,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
) -> tuple[list[dict], list[float]]:
    gc.collect()
    eng = PlaygroundWireEngine(cfg)
    if mode_m_args is not None:
        eng.seed_static_map_background(
            mode_m_args["map_pts"],
            R_map_from_sensor=mode_m_args["R_map_from_sensor"],
            tripod_height_m=mode_m_args["tripod_height_m"],
            map_intensity=mode_m_args["map_int"],
        )
    elif bg_frames is not None:
        eng.seed_external_background(bg_frames)
    rows: list[dict] = []
    sc_ms: list[float] = []
    for fidx, ts, pts, off in frames:
        if fidx < start_frame:
            continue
        r = eng.ingest_frame(fidx, ts, pts, point_time_offsets_s=off)
        if r is not None:
            rows.append(r)
            if eng.last_scene_objects_ms is not None:
                sc_ms.append(float(eng.last_scene_objects_ms))
    return rows, sc_ms


def _audit_real_prefix_causality(
    cfg_on,
    frames: list,
    full_rows: list[dict],
    *,
    cut_frame: int,
    bg_frames: list[np.ndarray] | None = None,
    mode_m_args: dict | None = None,
) -> dict:
    prefix_frames = [x for x in frames if int(x[0]) <= cut_frame]
    pre_rows, _ = _run_engine_session(cfg_on, prefix_frames, bg_frames=bg_frames, mode_m_args=mode_m_args)
    full_by_f = {int(r["frame"]): r for r in full_rows if int(r["frame"]) <= cut_frame}
    if len(pre_rows) != len(full_by_f):
        return {"passed": False, "cut_frame": cut_frame, "reason": "row_count_mismatch"}
    for pr in pre_rows:
        fi = int(pr["frame"])
        fr = full_by_f.get(fi)
        if fr is None:
            return {"passed": False, "cut_frame": cut_frame, "reason": f"missing_frame_{fi}"}
        a = copy.deepcopy(pr)
        b = copy.deepcopy(fr)
        a.pop("processing_ms", None)
        b.pop("processing_ms", None)
        if "moving_object_summary" in a:
            a["moving_object_summary"].pop("processing_ms", None)
        if "moving_object_summary" in b:
            b["moving_object_summary"].pop("processing_ms", None)
        if a != b:
            return {"passed": False, "cut_frame": cut_frame, "reason": f"mismatch_at_frame_{fi}"}
    return {"passed": True, "cut_frame": cut_frame, "checked_rows": len(pre_rows)}


def _classify_unknown_fine_reason(o: dict) -> str:
    """Decompose an UNKNOWN_MOVING observation into actionable root-cause buckets."""
    ur = str(o.get("unknown_reason") or "OTHER")
    sz = o.get("size_m") or [0.0, 0.0, 0.0]
    xy_span = max(float(sz[0]), float(sz[1]))
    dz = float(sz[2])
    z_max = float(o.get("z_rel_max_m", dz))
    spd = float(o.get("speed_mps", 0.0))
    probs = o.get("semantic_probs") or {}
    top_cls = max(probs, key=lambda k: float(probs[k])) if probs else str(o.get("semantic_raw_label") or "")

    if ur == "SIZE_OUT_OF_PED_ENVELOPE":
        if dz < 0.50:
            return "envelope_dz_lt_0.50"
        if xy_span > 2.40:
            return "envelope_xy_gt_2.40_fast_smear" if spd >= 3.0 else "envelope_xy_gt_2.40_merged"
        if z_max > 2.65:
            return "envelope_z_gt_2.65"
        return "envelope_other"
    if ur == "UNLINKED_HOLDER_CLASS":
        return "unlinked_holder_class"
    if ur == "LOW_CONFIDENCE_OR_HIGH_ENTROPY":
        return "low_conf_or_high_entropy"
    if top_cls == "clutter_noise":
        return "clutter_noise_cliff_dz_lt_0.72" if dz < 0.72 else "clutter_noise_dz_ge_0.72"
    if top_cls in ("fence_wall_edge", "goal_pole_frame", "foliage_branch"):
        return f"static_class_moving_{top_cls}"
    return f"other_{ur}"


def summarize_human_session(rows: list[dict], scene_ms: list[float], *, session_name: str = "") -> dict:
    """Compute comprehensive H0 human-perception metrics on one session's output rows."""
    non_boot = [r for r in rows if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    n_ticks = len(non_boot)

    obs_class_counts: dict[str, int] = {}
    moving_obs_class_counts: dict[str, int] = {}
    size_tier_counts: dict[str, int] = {}
    class_by_size_tier: dict[str, dict[str, int]] = {}
    unknown_reason_counts: dict[str, int] = {}
    unknown_fine_reason_counts: dict[str, int] = {}
    ped_large_contradictions = 0

    # Dual-end wire_holder coverage on wire MEASURED frames
    wire_measured_frames = 0
    wire_frames_ge1_holder = 0
    wire_frames_ge2_holders = 0
    wire_holder_counts_per_frame: list[int] = []

    # Range-stratified non-holder moving stats
    range_buckets: dict[str, dict] = {
        bname: {"total_nh_moving": 0, "pedestrian_runner": 0, "UNKNOWN_MOVING": 0, "heights": [], "points": []}
        for bname, _, _ in RANGE_BUCKETS
    }

    # Per-track records for flip rate, fragmentation, lifetime, failure extraction
    tracks: dict[str, dict] = {}
    frames_with_nh_moving = 0
    moving_speeds_nh: list[float] = []
    latency_spikes: list[dict] = []

    for idx_r, r in enumerate(non_boot):
        fi = int(r["frame"])
        objs = r.get("moving_objects") or []
        ms_here = scene_ms[idx_r] if idx_r < len(scene_ms) else 0.0
        if ms_here >= 5.0:
            latency_spikes.append({"session": session_name, "frame": fi, "ms": round(float(ms_here), 3), "n_objs": len(objs)})

        # Wire holder coverage when wire is MEASURED
        if r.get("status") == PLAYGROUND_STATUS_MEASURED:
            wire_measured_frames += 1
            n_h = sum(1 for o in objs if o.get("semantic_label") == "wire_holder")
            wire_holder_counts_per_frame.append(n_h)
            if n_h >= 1:
                wire_frames_ge1_holder += 1
            if n_h >= 2:
                wire_frames_ge2_holders += 1

        nh_mov_here = [
            o for o in objs
            if o.get("motion_state") == MOTION_STATE_MOVING and o.get("semantic_label") != "wire_holder"
        ]
        if nh_mov_here:
            frames_with_nh_moving += 1

        for o in objs:
            oid = str(o["object_id"])
            lbl = str(o["semantic_label"])
            st = str(o["size_tier"])
            mstate = str(o.get("motion_state", ""))
            is_mov = mstate == MOTION_STATE_MOVING
            spd = float(o.get("speed_mps", 0.0))
            rng = float(o.get("range_m", 0.0))
            sz = o.get("size_m") or [0.0, 0.0, 0.0]
            h_rob = float(o.get("body_height_robust_m", sz[2]))

            obs_class_counts[lbl] = obs_class_counts.get(lbl, 0) + 1
            size_tier_counts[st] = size_tier_counts.get(st, 0) + 1
            class_by_size_tier.setdefault(lbl, {})
            class_by_size_tier[lbl][st] = class_by_size_tier[lbl].get(st, 0) + 1
            if lbl == "pedestrian_runner" and st == SIZE_TIER_LARGE:
                ped_large_contradictions += 1

            if is_mov:
                moving_obs_class_counts[lbl] = moving_obs_class_counts.get(lbl, 0) + 1
                if lbl != "wire_holder":
                    moving_speeds_nh.append(spd)
                    for bname, lo, hi in RANGE_BUCKETS:
                        if lo <= rng < hi:
                            rb = range_buckets[bname]
                            rb["total_nh_moving"] += 1
                            if lbl == "pedestrian_runner":
                                rb["pedestrian_runner"] += 1
                            elif lbl == UNKNOWN_MOVING_LABEL:
                                rb["UNKNOWN_MOVING"] += 1
                            rb["heights"].append(h_rob)
                            rb["points"].append(int(o.get("point_count", 0)))
                            break

            if lbl == UNKNOWN_MOVING_LABEL:
                ur = str(o.get("unknown_reason") or "UNKNOWN")
                unknown_reason_counts[ur] = unknown_reason_counts.get(ur, 0) + 1
                fr_k = _classify_unknown_fine_reason(o)
                unknown_fine_reason_counts[fr_k] = unknown_fine_reason_counts.get(fr_k, 0) + 1

            tr = tracks.get(oid)
            if tr is None:
                tr = {
                    "object_id": oid,
                    "first_frame": fi,
                    "last_frame": fi,
                    "ticks": 0,
                    "moving_ticks": 0,
                    "label_seq": [],
                    "labels": {},
                    "size_tiers": {},
                    "speeds": [],
                    "ranges": [],
                    "xy_spans": [],
                    "dz_vals": [],
                    "z_max_vals": [],
                    "bg_adjs": [],
                    "unknown_fine": {},
                    "max_net_disp_m": 0.0,
                    "first_center_lvl": o.get("center_leveled_m"),
                    "last_center_lvl": o.get("center_leveled_m"),
                    "sample_frames": [],
                }
                tracks[oid] = tr
            tr["last_frame"] = fi
            tr["ticks"] += 1
            if is_mov:
                tr["moving_ticks"] += 1
            tr["label_seq"].append(lbl)
            tr["labels"][lbl] = tr["labels"].get(lbl, 0) + 1
            tr["size_tiers"][st] = tr["size_tiers"].get(st, 0) + 1
            tr["speeds"].append(spd)
            tr["ranges"].append(rng)
            tr["xy_spans"].append(max(float(sz[0]), float(sz[1])))
            tr["dz_vals"].append(float(sz[2]))
            tr["z_max_vals"].append(float(o.get("z_rel_max_m", sz[2])))
            tr["bg_adjs"].append(float(o.get("bg_adjacent_ratio", 0.0)))
            tr["max_net_disp_m"] = max(tr["max_net_disp_m"], float(o.get("net_displacement_m", 0.0)))
            tr["last_center_lvl"] = o.get("center_leveled_m")
            if lbl == UNKNOWN_MOVING_LABEL:
                fk = _classify_unknown_fine_reason(o)
                tr["unknown_fine"][fk] = tr["unknown_fine"].get(fk, 0) + 1
            if len(tr["sample_frames"]) < 5:
                tr["sample_frames"].append({
                    "frame": fi,
                    "label": lbl,
                    "size_tier": st,
                    "center_lvl": o.get("center_leveled_m"),
                    "size_m": o.get("size_m"),
                    "z_rel_max_m": o.get("z_rel_max_m"),
                    "speed_mps": o.get("speed_mps"),
                    "unknown_reason": o.get("unknown_reason"),
                })

    # Compute label flip rate & track fragmentation
    total_trans_all = 0
    total_flips_all = 0
    total_trans_nh = 0
    total_flips_nh = 0

    nh_moving_tracks: list[dict] = []
    all_track_summaries: list[dict] = []
    for tr in tracks.values():
        seq = tr["label_seq"]
        t_trans = max(0, len(seq) - 1)
        t_flips = sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b)
        total_trans_all += t_trans
        total_flips_all += t_flips
        dom_lbl = max(tr["labels"], key=lambda k: tr["labels"][k])
        dom_tier = max(tr["size_tiers"], key=lambda k: tr["size_tiers"][k])
        span_f = int(tr["last_frame"] - tr["first_frame"] + 1)
        entry = {
            "session": session_name,
            "object_id": tr["object_id"],
            "dominant_label": dom_lbl,
            "dominant_size_tier": dom_tier,
            "first_frame": tr["first_frame"],
            "last_frame": tr["last_frame"],
            "span_frames": span_f,
            "ticks": tr["ticks"],
            "moving_ticks": tr["moving_ticks"],
            "flips": t_flips,
            "flip_rate": round(float(t_flips / max(1, t_trans)), 4),
            "unknown_ticks": int(tr["labels"].get(UNKNOWN_MOVING_LABEL, 0)),
            "ped_ticks": int(tr["labels"].get("pedestrian_runner", 0)),
            "unknown_fine_reasons": tr["unknown_fine"],
            "mean_speed_mps": round(float(np.mean(tr["speeds"])), 3),
            "max_speed_mps": round(float(np.max(tr["speeds"])), 3),
            "mean_range_m": round(float(np.mean(tr["ranges"])), 2),
            "max_xy_span_m": round(float(np.max(tr["xy_spans"])), 3),
            "mean_dz_m": round(float(np.mean(tr["dz_vals"])), 3),
            "max_z_rel_m": round(float(np.max(tr["z_max_vals"])), 3),
            "mean_bg_adj": round(float(np.mean(tr["bg_adjs"])), 4),
            "max_net_disp_m": round(float(tr["max_net_disp_m"]), 2),
            "first_center_lvl": tr["first_center_lvl"],
            "last_center_lvl": tr["last_center_lvl"],
            "sample_frames": tr["sample_frames"],
        }
        all_track_summaries.append(entry)
        if dom_lbl != "wire_holder":
            total_trans_nh += t_trans
            total_flips_nh += t_flips
            if tr["moving_ticks"] > 0:
                nh_moving_tracks.append(entry)

    spans_nh = [t["span_frames"] for t in nh_moving_tracks]
    short_frag_cnt = sum(1 for s in spans_nh if s < 15)
    short_frag_ratio_pct = round(100.0 * short_frag_cnt / max(1, len(spans_nh)), 2) if spans_nh else 0.0

    # Range bucket summaries
    range_summary = {}
    for bname, rb in range_buckets.items():
        tot_b = rb["total_nh_moving"]
        range_summary[bname] = {
            "total_nh_moving": int(tot_b),
            "pedestrian_runner": int(rb["pedestrian_runner"]),
            "UNKNOWN_MOVING": int(rb["UNKNOWN_MOVING"]),
            "ped_share_pct": round(100.0 * rb["pedestrian_runner"] / max(1, tot_b), 2) if tot_b > 0 else 0.0,
            "unknown_share_pct": round(100.0 * rb["UNKNOWN_MOVING"] / max(1, tot_b), 2) if tot_b > 0 else 0.0,
            "mean_height_m": round(float(np.mean(rb["heights"])), 3) if rb["heights"] else 0.0,
            "mean_points": round(float(np.mean(rb["points"])), 1) if rb["points"] else 0.0,
        }

    nh_moving_obs = sum(v for k, v in moving_obs_class_counts.items() if k != "wire_holder")
    unk_moving_obs = int(moving_obs_class_counts.get(UNKNOWN_MOVING_LABEL, 0))
    unk_nh_pct = round(100.0 * unk_moving_obs / max(1, nh_moving_obs), 2) if nh_moving_obs > 0 else 0.0

    def _pct_stats(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(arr.mean()), 3),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(arr.max()), 3),
        }

    return {
        "update_ticks": int(n_ticks),
        "frames_with_non_holder_moving": int(frames_with_nh_moving),
        "non_holder_moving_frame_ratio_pct": round(100.0 * frames_with_nh_moving / max(1, n_ticks), 2),
        "unique_tracks_total": int(len(all_track_summaries)),
        "unique_tracks_non_holder_moving": int(len(nh_moving_tracks)),
        "short_fragment_tracks_lt15f": int(short_frag_cnt),
        "short_fragment_ratio_pct": short_frag_ratio_pct,
        "mean_track_span_frames_nh_moving": round(float(np.mean(spans_nh)), 1) if spans_nh else 0.0,
        "median_track_span_frames_nh_moving": round(float(np.median(spans_nh)), 1) if spans_nh else 0.0,
        "max_track_span_frames_nh_moving": int(max(spans_nh)) if spans_nh else 0,
        "obs_class_counts": obs_class_counts,
        "moving_obs_class_counts": moving_obs_class_counts,
        "size_tier_counts": size_tier_counts,
        "class_by_size_tier": class_by_size_tier,
        "ped_large_contradictions": int(ped_large_contradictions),
        "unknown_moving_obs_ratio_of_non_holder_moving_pct": unk_nh_pct,
        "unknown_reason_counts": unknown_reason_counts,
        "unknown_fine_reason_counts": unknown_fine_reason_counts,
        "label_flip_rate_all": round(float(total_flips_all / max(1, total_trans_all)), 4),
        "label_flips_all": int(total_flips_all),
        "label_transitions_all": int(total_trans_all),
        "label_flip_rate_non_holder": round(float(total_flips_nh / max(1, total_trans_nh)), 4),
        "label_flips_non_holder": int(total_flips_nh),
        "label_transitions_non_holder": int(total_trans_nh),
        "dual_holder_coverage": {
            "wire_measured_frames": int(wire_measured_frames),
            "frames_ge1_holder": int(wire_frames_ge1_holder),
            "frames_ge2_holders": int(wire_frames_ge2_holders),
            "ge1_holder_pct": round(100.0 * wire_frames_ge1_holder / max(1, wire_measured_frames), 2) if wire_measured_frames > 0 else 0.0,
            "ge2_holders_pct": round(100.0 * wire_frames_ge2_holders / max(1, wire_measured_frames), 2) if wire_measured_frames > 0 else 0.0,
            "mean_holders_per_wire_frame": round(float(np.mean(wire_holder_counts_per_frame)), 3) if wire_holder_counts_per_frame else 0.0,
        },
        "range_stratified_nh_moving": range_summary,
        "speed_moving_non_holder_mps": _pct_stats(moving_speeds_nh),
        "scene_objects_ms": _pct_stats(scene_ms),
        "nh_moving_tracks": sorted(nh_moving_tracks, key=lambda x: (-x["moving_ticks"], -x["span_frames"], x["object_id"])),
        "latency_spikes": sorted(latency_spikes, key=lambda x: -x["ms"])[:10],
    }


def _audit_s1_empty_field_metrics(rows_s1: list[dict]) -> dict:
    non_boot = [r for r in rows_s1 if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    quiet_rows = [r for r in non_boot if int(r["frame"]) <= 405]
    quiet_fp_frames = sum(
        1 for r in quiet_rows
        if any(o.get("motion_state") == MOTION_STATE_MOVING for o in (r.get("moving_objects") or []))
    )
    trks: dict[str, list[tuple[int, dict]]] = {}
    for r in non_boot:
        fi = int(r["frame"])
        for o in (r.get("moving_objects") or []):
            if o.get("motion_state") == MOTION_STATE_MOVING:
                trks.setdefault(str(o["object_id"]), []).append((fi, o))
    static_fp_ids: set[str] = set()
    verified_humans = 0
    for oid, seq in sorted(trks.items()):
        p0 = seq[0][1]["center_leveled_m"]
        p1 = seq[-1][1]["center_leveled_m"]
        max_disp = max(float(o["net_displacement_m"]) for _, o in seq)
        z_max = max(float(o["z_rel_max_m"]) for _, o in seq)
        mean_bg = float(np.mean([float(o["bg_adjacent_ratio"]) for _, o in seq]))
        in_open_track = (14.0 <= float(p0[0]) <= 32.0) and (14.0 <= float(p1[0]) <= 32.0) and (z_max <= 2.35) and (mean_bg <= 0.25)
        if in_open_track and max_disp >= 1.25:
            verified_humans += 1
        else:
            static_fp_ids.add(oid)
    static_fp_frames = sum(
        1 for r in non_boot
        if any(
            o.get("motion_state") == MOTION_STATE_MOVING and str(o["object_id"]) in static_fp_ids
            for o in (r.get("moving_objects") or [])
        )
    )
    return {
        "quiet_window_ticks": int(len(quiet_rows)),
        "quiet_window_fp_frames": int(quiet_fp_frames),
        "quiet_window_fp_pct": round(100.0 * quiet_fp_frames / max(1, len(quiet_rows)), 2),
        "full_ticks": int(len(non_boot)),
        "static_clutter_fp_frames": int(static_fp_frames),
        "static_clutter_fp_pct": round(100.0 * static_fp_frames / max(1, len(non_boot)), 2),
        "verified_track_lane_human_tracks": int(verified_humans),
        "suspected_static_fp_tracks": int(len(static_fp_ids)),
    }


def _extract_top_failures(key_sessions: dict[str, tuple[list[dict], dict]]) -> dict:
    """Export ranked Top-10 failure cases across key sessions for H3 visual debugging."""
    unknown_human_cands: list[dict] = []
    oversized_merged: list[dict] = []
    far_flickering: list[dict] = []
    missing_holder_frames: list[dict] = []
    id_break_pairs: list[dict] = []
    latency_spikes: list[dict] = []

    for sname, (rows, summary) in key_sessions.items():
        tracks = summary["nh_moving_tracks"]
        for t in tracks:
            if t["unknown_ticks"] >= 3 and t["max_net_disp_m"] >= 3.0 and t["mean_bg_adj"] <= 0.25:
                unknown_human_cands.append({
                    "session": sname,
                    "object_id": t["object_id"],
                    "unknown_ticks": t["unknown_ticks"],
                    "total_ticks": t["ticks"],
                    "frames": [t["first_frame"], t["last_frame"]],
                    "max_net_disp_m": t["max_net_disp_m"],
                    "mean_range_m": t["mean_range_m"],
                    "mean_speed_mps": t["mean_speed_mps"],
                    "mean_dz_m": t["mean_dz_m"],
                    "max_xy_span_m": t["max_xy_span_m"],
                    "unknown_fine_reasons": t["unknown_fine_reasons"],
                    "sample_frames": t["sample_frames"],
                })
            if t["max_xy_span_m"] >= 1.80 and t["mean_bg_adj"] <= 0.25:
                oversized_merged.append({
                    "session": sname,
                    "object_id": t["object_id"],
                    "max_xy_span_m": t["max_xy_span_m"],
                    "mean_speed_mps": t["mean_speed_mps"],
                    "dominant_label": t["dominant_label"],
                    "dominant_size_tier": t["dominant_size_tier"],
                    "frames": [t["first_frame"], t["last_frame"]],
                    "mean_range_m": t["mean_range_m"],
                    "sample_frames": t["sample_frames"],
                })
            if t["mean_range_m"] >= 35.0 and (t["flips"] >= 2 or t["unknown_ticks"] >= 3):
                far_flickering.append({
                    "session": sname,
                    "object_id": t["object_id"],
                    "mean_range_m": t["mean_range_m"],
                    "flips": t["flips"],
                    "flip_rate": t["flip_rate"],
                    "unknown_ticks": t["unknown_ticks"],
                    "ticks": t["ticks"],
                    "frames": [t["first_frame"], t["last_frame"]],
                    "sample_frames": t["sample_frames"],
                })

        # Track handoff / fragmentation pairs (track A ends near where track B starts within 2.8 m and <= 15 frames)
        sorted_t = sorted(tracks, key=lambda x: x["first_frame"])
        for i, ta in enumerate(sorted_t):
            pa = ta.get("last_center_lvl")
            if not pa:
                continue
            for tb in sorted_t[i + 1:]:
                df = int(tb["first_frame"]) - int(ta["last_frame"])
                if df < 0 or df > 20:
                    continue
                pb = tb.get("first_center_lvl")
                if not pb:
                    continue
                d = math.hypot(float(pa[0]) - float(pb[0]), float(pa[1]) - float(pb[1]))
                if d <= 3.0:
                    id_break_pairs.append({
                        "session": sname,
                        "track_a": ta["object_id"],
                        "track_b": tb["object_id"],
                        "gap_frames": df,
                        "dist_m": round(d, 2),
                        "a_end_frame": ta["last_frame"],
                        "b_start_frame": tb["first_frame"],
                        "a_end_xy": [round(float(pa[0]), 2), round(float(pa[1]), 2)],
                        "b_start_xy": [round(float(pb[0]), 2), round(float(pb[1]), 2)],
                    })

        # Missing wire holder frames
        for r in rows:
            if r.get("status") != PLAYGROUND_STATUS_MEASURED:
                continue
            objs = r.get("moving_objects") or []
            holders = [o for o in objs if o.get("semantic_label") == "wire_holder"]
            if len(holders) < 2:
                missing_holder_frames.append({
                    "session": sname,
                    "frame": int(r["frame"]),
                    "wire_range_m": r.get("center_range_m"),
                    "measured_segment_m": r.get("measured_segment_m"),
                    "detected_holders": len(holders),
                    "wire_holder_candidates": len(r.get("holder_candidates") or []),
                })

        latency_spikes.extend(summary.get("latency_spikes") or [])

    unknown_human_cands.sort(key=lambda x: (-x["unknown_ticks"], -x["max_net_disp_m"]))
    oversized_merged.sort(key=lambda x: -x["max_xy_span_m"])
    far_flickering.sort(key=lambda x: (-x["flips"], -x["unknown_ticks"]))
    id_break_pairs.sort(key=lambda x: (x["dist_m"], x["gap_frames"]))
    latency_spikes.sort(key=lambda x: -x["ms"])

    return {
        "evidence_label": "REAL_PCAP_DIAGNOSTIC",
        "top10_unknown_open_field_tracks": unknown_human_cands[:10],
        "top10_oversized_or_merged_tracks": oversized_merged[:10],
        "top10_far_range_flickering_tracks": far_flickering[:10],
        "top10_id_break_pairs": id_break_pairs[:10],
        "sample_missing_holder_frames": missing_holder_frames[::max(1, len(missing_holder_frames) // 10)][:10] if missing_holder_frames else [],
        "top10_latency_spikes": latency_spikes[:10],
    }


def _export_pending_human_review_templates(
    out_dir: Path,
    sessions_rows: dict[str, list[dict]],
    *,
    stride_ticks: int = 5,
) -> dict:
    """Export lightweight sampled-frame annotation templates for future independent human review."""
    rev_dir = out_dir / "pending_human_review"
    rev_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for sname, rows in sessions_rows.items():
        non_boot = [r for r in rows if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
        sampled = non_boot[::max(1, stride_ticks)]
        frames_out = []
        for r in sampled:
            objs = r.get("moving_objects") or []
            frames_out.append({
                "frame": int(r["frame"]),
                "time_s": r.get("time_s"),
                "wire_status": r.get("status"),
                "objects": [
                    {
                        "object_id": o["object_id"],
                        "center_leveled_m": o["center_leveled_m"],
                        "size_m": o["size_m"],
                        "z_rel_max_m": o["z_rel_max_m"],
                        "range_m": o["range_m"],
                        "speed_mps": o["speed_mps"],
                        "model_label": o["semantic_label"],
                        "model_confidence": o["semantic_confidence"],
                        "model_size_tier": o["size_tier"],
                        "human_verified_label": None,
                        "human_verified_is_human": None,
                        "reviewer_notes": "",
                    }
                    for o in objs
                ],
            })
        payload = {
            "schema_version": "na70-human-review-template-v1",
            "evidence_label": "PENDING_HUMAN_REVIEW",
            "human_review_status": "NOT_EVALUATED",
            "session": sname,
            "allowed_human_labels": [
                "pedestrian_runner",
                "wire_holder",
                "non_human_vehicle",
                "non_human_cyclist",
                "non_human_small_object",
                "static_false_positive",
                "uncertain",
            ],
            "sampled_frames_count": len(frames_out),
            "frames": frames_out,
        }
        fp = rev_dir / f"{sname}_review_template.json"
        fp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest[sname] = {"file": str(fp), "sampled_frames": len(frames_out)}
    return manifest


def _evaluate_human_gt_json(gt_path: Path, sessions_rows: dict[str, list[dict]]) -> dict:
    """If an independent human-reviewed GT file is supplied, score predicted moving_objects against it."""
    data = json.loads(gt_path.read_text("utf-8"))
    sname = str(data.get("session", ""))
    rows = sessions_rows.get(sname)
    if rows is None:
        return {"status": "SESSION_NOT_FOUND", "session": sname}
    by_f = {int(r["frame"]): r for r in rows}
    tp = fp = fn = 0
    reviewed_objs = 0
    for f_entry in data.get("frames", []):
        fi = int(f_entry["frame"])
        gt_objs = [o for o in f_entry.get("objects", []) if o.get("human_verified_is_human") is not None]
        if not gt_objs:
            continue
        reviewed_objs += len(gt_objs)
        pred_objs = list((by_f.get(fi) or {}).get("moving_objects") or [])
        for g in gt_objs:
            gc = g["center_leveled_m"]
            best = None
            best_d = 1.5
            for p in pred_objs:
                pc = p["center_leveled_m"]
                d = math.hypot(float(gc[0]) - float(pc[0]), float(gc[1]) - float(pc[1]))
                if d < best_d:
                    best_d = d
                    best = p
            is_h_gt = bool(g["human_verified_is_human"])
            is_h_pred = best is not None and best["semantic_label"] in ("pedestrian_runner", "wire_holder")
            if is_h_gt and is_h_pred:
                tp += 1
            elif is_h_gt and not is_h_pred:
                fn += 1
            elif (not is_h_gt) and is_h_pred:
                fp += 1
    if reviewed_objs == 0:
        return {"status": "NOT_EVALUATED_NO_REVIEWED_ENTRIES", "session": sname}
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "status": "HUMAN_REVIEWED_GT",
        "session": sname,
        "reviewed_objects": reviewed_objs,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", type=str, default="current", help="Run label for ledger/metrics")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/latest_eval")
    parser.add_argument("--fg-model", type=str, default=None, help="Override semantics.fg_model_file")
    parser.add_argument("--config", type=Path, default=None, help="Optional wire_playground.yaml override path")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--skip-synth", action="store_true")
    parser.add_argument("--export-failures", action="store_true")
    parser.add_argument("--export-review-templates", action="store_true")
    parser.add_argument("--human-gt-json", type=Path, default=None)
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    overrides = {"semantics": {"scene_objects_fg_model_file": args.fg_model}} if args.fg_model else None
    cfg_on = load_playground_wire_config(path=args.config, overrides=overrides)
    cfg_off = replace(cfg_on, semantics=replace(cfg_on.semantics, scene_objects_enabled=False))
    sem_cfg = load_semantics_config()

    synth_report = None
    if not args.skip_synth:
        print(f"[SYNTH] Running 8-scenario GT MOT benchmark ({args.label})...", flush=True)
        def _mk_eng(n_boot: int):
            c = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=n_boot))
            return PlaygroundWireEngine(c)
        synth_report = run_synthetic_human_benchmark(_mk_eng)
        ss = synth_report["summary"]
        print(
            f"  [SYNTH] Human F1={ss['human_f1']:.4f} (P={ss['human_precision']:.4f} R={ss['human_recall']:.4f}) | "
            f"SBS_sep={ss['side_by_side_separation_rate']:.3f} | Far_rec={ss['far_sparse_human_recall']:.3f} | "
            f"Pause_ret={ss['pause_retention_rate']:.3f} | DualH={ss['dual_holder_both_rate']:.3f} | "
            f"NonHuman_UNK={ss['non_human_unknown_acc']:.3f} (H_FP={ss['non_human_human_fp']}) | "
            f"MOTA={ss['mota']:.3f} IDF1={ss['idf1']:.3f} IDSW={ss['idsw_total']} | FenceFP={ss['static_fence_fp_frames']}",
            flush=True,
        )

    real_report = None
    if not args.skip_real:
        print(f"[REAL] Decoding 20261116 (9 sessions) & 1125 (3 sessions) via web/backend/decoder.py...", flush=True)
        s1116_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/20261116").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )
        decoded_1116 = {i: _decode_pcap_4d(sd / "raw/lidar.pcap") for i, sd in enumerate(s1116_dirs, 1)}
        bg_s1 = [pts for fidx, _, pts, _ in decoded_1116[1] if fidx < 300]

        s1125_dirs = sorted(
            p for p in (ROOT / "radar_capture_data/1125").iterdir()
            if p.is_dir() and (p / "raw/lidar.pcap").is_file()
        )[:3]
        decoded_1125 = {sd.name[22:]: _decode_pcap_4d(sd / "raw/lidar.pcap") for sd in s1125_dirs}

        map_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
        fus_meta = json.loads((ROOT / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").read_text("utf-8"))
        d_map = np.load(map_npz)
        map_pts = d_map["points"]
        map_int = d_map["intensity"]

        all_scene_ms: list[float] = []
        per_session_p95: dict[str, float] = {}
        bit_exact_checks: list[bool] = []
        causal_checks: list[bool] = []
        total_ped_large = 0
        pooled_flips_nh = 0
        pooled_trans_nh = 0
        pooled_frag_lt15 = 0
        pooled_nh_tracks = 0

        res_1116: dict = {"mode_b_s1": {}, "mode_a": {}}
        rows_s1_on: list[dict] = []
        rows_s9_on: list[dict] = []

        for bf in (50, 100):
            c_off_b = replace(cfg_off, background=replace(cfg_off.background, bootstrap_frames=bf))
            c_on_b = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=bf))
            ro, _ = _run_engine_session(c_off_b, decoded_1116[1])
            rn, sc = _run_engine_session(c_on_b, decoded_1116[1])
            aud_o = audit_causal_invariants(ro, c_off_b.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=c_off_b.deskew)
            aud_n = audit_causal_invariants(rn, c_on_b.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=c_on_b.deskew)
            be = _compare_wire_bit_exact(ro, rn)
            hm = summarize_human_session(rn, sc, session_name=f"20261116_S1_modeB_bf{bf}")
            all_scene_ms.extend(sc)
            if sc:
                per_session_p95[f"20261116_S1_modeB_bf{bf}"] = hm["scene_objects_ms"]["p95"]
            bit_exact_checks.append(bool(be["bit_exact"]))
            causal_checks.extend([bool(aud_o["passed"]), bool(aud_n["passed"])])
            total_ped_large += hm["ped_large_contradictions"]
            pooled_flips_nh += hm["label_flips_non_holder"]
            pooled_trans_nh += hm["label_transitions_non_holder"]
            pooled_frag_lt15 += hm["short_fragment_tracks_lt15f"]
            pooled_nh_tracks += hm["unique_tracks_non_holder_moving"]
            res_1116["mode_b_s1"][f"bf{bf}"] = {
                "wire_bit_exact": be,
                "causal_audit_passed": bool(aud_o["passed"] and aud_n["passed"]),
                "human_metrics": {k: v for k, v in hm.items() if k != "nh_moving_tracks"},
            }

        s9_hm_full = None
        for si in range(1, 10):
            frames = decoded_1116[si]
            start_f = 300 if si == 1 else 0
            ro, _ = _run_engine_session(cfg_off, frames, start_frame=start_f, bg_frames=bg_s1)
            rn, sc = _run_engine_session(cfg_on, frames, start_frame=start_f, bg_frames=bg_s1)
            if si == 1:
                rows_s1_on = rn
            if si == 9:
                rows_s9_on = rn
            aud_o = audit_causal_invariants(ro, cfg_off.tracking.max_direct_age_frames, min_allowed_frame=start_f, deskew_cfg=cfg_off.deskew)
            aud_n = audit_causal_invariants(rn, cfg_on.tracking.max_direct_age_frames, min_allowed_frame=start_f, deskew_cfg=cfg_on.deskew)
            be = _compare_wire_bit_exact(ro, rn)
            hm = summarize_human_session(rn, sc, session_name=f"20261116_S{si}_modeA")
            if si == 9:
                s9_hm_full = hm
            all_scene_ms.extend(sc)
            if sc:
                per_session_p95[f"20261116_S{si}_modeA"] = hm["scene_objects_ms"]["p95"]
            bit_exact_checks.append(bool(be["bit_exact"]))
            causal_checks.extend([bool(aud_o["passed"]), bool(aud_n["passed"])])
            total_ped_large += hm["ped_large_contradictions"]
            pooled_flips_nh += hm["label_flips_non_holder"]
            pooled_trans_nh += hm["label_transitions_non_holder"]
            pooled_frag_lt15 += hm["short_fragment_tracks_lt15f"]
            pooled_nh_tracks += hm["unique_tracks_non_holder_moving"]
            res_1116["mode_a"][f"S{si}"] = {
                "wire_bit_exact": be,
                "causal_audit_passed": bool(aud_o["passed"] and aud_n["passed"]),
                "human_metrics": {k: v for k, v in hm.items() if k != "nh_moving_tracks"},
            }
            if si in (1, 9):
                print(
                    f"  [REAL] 20261116 S{si} ModeA: wire_exact={be['bit_exact']} | "
                    f"UNK_nh={hm['unknown_moving_obs_ratio_of_non_holder_moving_pct']:.1f}% | "
                    f"flip_nh={hm['label_flip_rate_non_holder']:.3f} | "
                    f"frag<15f={hm['short_fragment_ratio_pct']:.1f}% | "
                    f"2H={hm['dual_holder_coverage']['ge2_holders_pct']:.1f}% | "
                    f"P95={hm['scene_objects_ms']['p95']}ms",
                    flush=True,
                )

        res_1125: dict = {"mode_b_50f": {}, "mode_m": {}}
        cfg_off_b50 = replace(cfg_off, background=replace(cfg_off.background, bootstrap_frames=50))
        cfg_on_b50 = replace(cfg_on, background=replace(cfg_on.background, bootstrap_frames=50))
        rows_s2_mm: list[dict] = []
        rows_s3_mm: list[dict] = []
        s2_mm_args = None
        s3_mm_args = None
        s2_hm_full = None
        s3_hm_full = None

        for name, frames in decoded_1125.items():
            # Mode B 50f
            ro_b, _ = _run_engine_session(cfg_off_b50, frames)
            rn_b, sc_b = _run_engine_session(cfg_on_b50, frames)
            aud_ob = audit_causal_invariants(ro_b, cfg_off_b50.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_off_b50.deskew)
            aud_nb = audit_causal_invariants(rn_b, cfg_on_b50.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_on_b50.deskew)
            be_b = _compare_wire_bit_exact(ro_b, rn_b)
            hm_b = summarize_human_session(rn_b, sc_b, session_name=f"1125_{name}_modeB50")
            all_scene_ms.extend(sc_b)
            if sc_b:
                per_session_p95[f"1125_{name}_modeB50"] = hm_b["scene_objects_ms"]["p95"]
            bit_exact_checks.append(bool(be_b["bit_exact"]))
            causal_checks.extend([bool(aud_ob["passed"]), bool(aud_nb["passed"])])
            total_ped_large += hm_b["ped_large_contradictions"]
            pooled_flips_nh += hm_b["label_flips_non_holder"]
            pooled_trans_nh += hm_b["label_transitions_non_holder"]
            pooled_frag_lt15 += hm_b["short_fragment_tracks_lt15f"]
            pooled_nh_tracks += hm_b["unique_tracks_non_holder_moving"]
            res_1125["mode_b_50f"][name] = {
                "wire_bit_exact": be_b,
                "causal_audit_passed": bool(aud_ob["passed"] and aud_nb["passed"]),
                "human_metrics": {k: v for k, v in hm_b.items() if k != "nh_moving_tracks"},
            }

            # Mode M
            smeta = fus_meta["sessions"][name]
            mm_args = {
                "map_pts": map_pts,
                "map_int": map_int,
                "R_map_from_sensor": np.asarray(smeta["R_map_from_sensor"], dtype=np.float64),
                "tripod_height_m": float(smeta["tripod_height_m"]),
            }
            ro_m, _ = _run_engine_session(cfg_off, frames, mode_m_args=mm_args)
            rn_m, sc_m = _run_engine_session(cfg_on, frames, mode_m_args=mm_args)
            aud_om = audit_causal_invariants(ro_m, cfg_off.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_off.deskew)
            aud_nm = audit_causal_invariants(rn_m, cfg_on.tracking.max_direct_age_frames, min_allowed_frame=0, deskew_cfg=cfg_on.deskew)
            be_m = _compare_wire_bit_exact(ro_m, rn_m)
            hm_m = summarize_human_session(rn_m, sc_m, session_name=f"1125_{name}_modeM")
            if name == "往远处走":
                rows_s2_mm = rn_m
                s2_mm_args = mm_args
                s2_hm_full = hm_m
            elif name == "左右":
                rows_s3_mm = rn_m
                s3_mm_args = mm_args
                s3_hm_full = hm_m
            all_scene_ms.extend(sc_m)
            if sc_m:
                per_session_p95[f"1125_{name}_modeM"] = hm_m["scene_objects_ms"]["p95"]
            bit_exact_checks.append(bool(be_m["bit_exact"]))
            causal_checks.extend([bool(aud_om["passed"]), bool(aud_nm["passed"])])
            total_ped_large += hm_m["ped_large_contradictions"]
            pooled_flips_nh += hm_m["label_flips_non_holder"]
            pooled_trans_nh += hm_m["label_transitions_non_holder"]
            pooled_frag_lt15 += hm_m["short_fragment_tracks_lt15f"]
            pooled_nh_tracks += hm_m["unique_tracks_non_holder_moving"]
            res_1125["mode_m"][name] = {
                "wire_bit_exact": be_m,
                "causal_audit_passed": bool(aud_om["passed"] and aud_nm["passed"]),
                "human_metrics": {k: v for k, v in hm_m.items() if k != "nh_moving_tracks"},
            }
            print(
                f"  [REAL] 1125 {name} ModeM: wire_exact={be_m['bit_exact']} | "
                f"UNK_nh={hm_m['unknown_moving_obs_ratio_of_non_holder_moving_pct']:.1f}% | "
                f"flip_nh={hm_m['label_flip_rate_non_holder']:.3f} | "
                f"frag<15f={hm_m['short_fragment_ratio_pct']:.1f}% (med={hm_m['median_track_span_frames_nh_moving']}f) | "
                f"2H={hm_m['dual_holder_coverage']['ge2_holders_pct']:.1f}% (avg={hm_m['dual_holder_coverage']['mean_holders_per_wire_frame']:.2f}) | "
                f"pedLARGE={hm_m['ped_large_contradictions']} | P95={hm_m['scene_objects_ms']['p95']}ms",
                flush=True,
            )

        # Real-PCAP prefix-truncation causal audit (3 key sessions)
        prefix_s2 = _audit_real_prefix_causality(cfg_on, decoded_1125["往远处走"], rows_s2_mm, cut_frame=180, mode_m_args=s2_mm_args)
        prefix_s3 = _audit_real_prefix_causality(cfg_on, decoded_1125["左右"], rows_s3_mm, cut_frame=210, mode_m_args=s3_mm_args)
        prefix_s9 = _audit_real_prefix_causality(cfg_on, decoded_1116[9], rows_s9_on, cut_frame=160, bg_frames=bg_s1)
        causal_checks.extend([bool(prefix_s2["passed"]), bool(prefix_s3["passed"]), bool(prefix_s9["passed"])])

        s1_audit = _audit_s1_empty_field_metrics(rows_s1_on)
        sc_arr = np.asarray(all_scene_ms, dtype=np.float64) if all_scene_ms else np.zeros(1, dtype=np.float64)
        pooled_ms = {
            "n": int(len(all_scene_ms)),
            "mean": round(float(sc_arr.mean()), 3),
            "p50": round(float(np.percentile(sc_arr, 50)), 3),
            "p95": round(float(np.percentile(sc_arr, 95)), 3),
            "p99": round(float(np.percentile(sc_arr, 99)), 3),
            "max": round(float(sc_arr.max()), 3),
        }

        s2_unk = res_1125["mode_m"]["往远处走"]["human_metrics"]["unknown_moving_obs_ratio_of_non_holder_moving_pct"]
        s3_unk = res_1125["mode_m"]["左右"]["human_metrics"]["unknown_moving_obs_ratio_of_non_holder_moving_pct"]
        s9_unk = res_1116["mode_a"]["S9"]["human_metrics"]["unknown_moving_obs_ratio_of_non_holder_moving_pct"]
        pooled_flip_nh = round(float(pooled_flips_nh / max(1, pooled_trans_nh)), 4)
        pooled_frag_pct = round(100.0 * pooled_frag_lt15 / max(1, pooled_nh_tracks), 2)

        real_gates = {
            "wire_bit_exact_passed": int(sum(bit_exact_checks)),
            "wire_bit_exact_total": int(len(bit_exact_checks)),
            "wire_zero_degradation_pass": all(bit_exact_checks),
            "causal_audit_passed": int(sum(causal_checks)),
            "causal_audit_total": int(len(causal_checks)),
            "causal_audit_pass": all(causal_checks),
            "s1_quiet_fp_pct": s1_audit["quiet_window_fp_pct"],
            "s1_static_fp_pct": s1_audit["static_clutter_fp_pct"],
            "s1_fp_lt_1pct_pass": bool(s1_audit["quiet_window_fp_pct"] < 1.0 and s1_audit["static_clutter_fp_pct"] < 1.0),
            "s2_unknown_pct": s2_unk,
            "s3_unknown_pct": s3_unk,
            "s9_unknown_pct": s9_unk,
            "s2_unknown_le_20_pass": bool(s2_unk <= 20.0),
            "s3_unknown_le_20_pass": bool(s3_unk <= 20.0),
            "s9_unknown_le_25_pass": bool(s9_unk <= 25.0),
            "ped_large_contradictions_total": int(total_ped_large),
            "ped_large_zero_pass": bool(total_ped_large == 0),
            "pooled_label_flip_rate_nh": pooled_flip_nh,
            "pooled_short_frag_ratio_pct": pooled_frag_pct,
            "latency_p50_ms": pooled_ms["p50"],
            "latency_p95_ms": pooled_ms["p95"],
            "latency_max_ms": pooled_ms["max"],
            "latency_p95_le_5ms_pass": bool(pooled_ms["p95"] <= 5.0),
            "latency_p95_le_4ms_stretch": bool(pooled_ms["p95"] <= 4.0),
        }

        key_sessions_map = {}
        if s2_hm_full is not None:
            key_sessions_map["1125_s2_mode_m"] = (rows_s2_mm, s2_hm_full)
        if s3_hm_full is not None:
            key_sessions_map["1125_s3_mode_m"] = (rows_s3_mm, s3_hm_full)
        if s9_hm_full is not None:
            key_sessions_map["20261116_s9_mode_a"] = (rows_s9_on, s9_hm_full)

        if args.export_failures and key_sessions_map:
            failures = _extract_top_failures(key_sessions_map)
            (out_dir / "top_failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

        review_manifest = None
        if args.export_review_templates:
            review_manifest = _export_pending_human_review_templates(
                out_dir,
                {"1125_s2_mode_m": rows_s2_mm, "1125_s3_mode_m": rows_s3_mm},
            )

        human_gt_res = None
        if args.human_gt_json is not None and args.human_gt_json.is_file():
            human_gt_res = _evaluate_human_gt_json(
                args.human_gt_json,
                {"1125_s2_mode_m": rows_s2_mm, "1125_s3_mode_m": rows_s3_mm, "20261116_s9_mode_a": rows_s9_on},
            )

        real_report = {
            "evidence_label": "REAL_PCAP_DIAGNOSTIC",
            "semantics_label": "PSEUDO_LABELED",
            "human_review_status": "NOT_EVALUATED" if human_gt_res is None else human_gt_res.get("status"),
            "gates": real_gates,
            "latency_summary": {
                "pooled_scene_objects_ms": pooled_ms,
                "per_session_p95_ms": per_session_p95,
            },
            "prefix_causality": {
                "1125_S2_modeM": prefix_s2,
                "1125_S3_modeM": prefix_s3,
                "20261116_S9_modeA": prefix_s9,
            },
            "s1_empty_field_audit": s1_audit,
            "key_sessions_summary": {
                "1125_S2_modeM": res_1125["mode_m"]["往远处走"]["human_metrics"],
                "1125_S3_modeM": res_1125["mode_m"]["左右"]["human_metrics"],
                "20261116_S9_modeA": res_1116["mode_a"]["S9"]["human_metrics"],
            },
            "sessions_20261116": res_1116,
            "sessions_1125": res_1125,
            "review_templates": review_manifest,
            "human_gt_evaluation": human_gt_res,
        }

    peak_rss_mb = _get_peak_rss_mb()
    metrics = {
        "schema_version": "na70-human-perception-eval-v1",
        "label": args.label,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "environment": {
            "git_head": _git_head_sha(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "peak_rss_mb": peak_rss_mb,
        },
        "config_hashes": {
            "wire_playground_on_sha256": cfg_on.sha256(),
            "wire_playground_off_sha256": cfg_off.sha256(),
            "semantics_default_sha256": sem_cfg.sha256(),
            "fg_model_file": cfg_on.semantics.fg_model_file,
            "scene_objects_fg_model_file": getattr(cfg_on.semantics, "scene_objects_fg_model_file", cfg_on.semantics.fg_model_file),
            "fg_gbdt_sha256": _file_sha256(DEFAULT_MODELS_DIR / getattr(cfg_on.semantics, "scene_objects_fg_model_file", cfg_on.semantics.fg_model_file)),
        },
        "synthetic_benchmark": synth_report,
        "real_pcap_diagnostic": real_report,
    }
    out_json = out_dir / "eval_human_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved unified human perception metrics -> {out_json} (peak_rss_mb={peak_rss_mb})", flush=True)
    if real_report is not None:
        print("=== REAL PCAP GATES ===", flush=True)
        print(json.dumps(real_report["gates"], indent=2, ensure_ascii=False), flush=True)
    if synth_report is not None:
        print("=== SYNTHETIC 8-SCENARIO SUMMARY ===", flush=True)
        print(json.dumps(synth_report["summary"], indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
