"""10 Hz real-time replay latency & memory benchmark for NA70 (Windows / RK3588).

Streams a pre-unpacked `.na70bin` (zero-copy mmap) or `.na70_replay.npz` replay
container directly into `PlaygroundWireEngine` (with optional paced 10 Hz sleep
or max-throughput mode, and optional Mode M static map or Mode B self-bootstrap),
reporting:
  * Frame I/O slice latency P50/P95/P99 (ms)
  * End-to-end per-frame & per-update processing latency P50/P95/P99/max (ms)
  * Achieved max FPS and 10 Hz deadline miss count (>100 ms per frame)
  * Peak process RSS (MB) via psutil (or None if unavailable)
  * Strictly causal invariant audit pass/fail.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]

from na70_core.replay import ReplayStreamReader  # noqa: E402
from na70_core.wire import (  # noqa: E402
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    load_playground_wire_config,
)
from run_playground_wire_tracker import audit_causal_invariants  # noqa: E402


def _peak_rss_mb() -> float | None:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None) or getattr(mi, "rss", None)
        return round(float(val) / (1024.0 * 1024.0), 2) if val is not None else None
    except Exception:
        return None


def _latency_summary(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


def run_replay_benchmark(
    replay_path: Path,
    *,
    bootstrap_frames: int = 50,
    paced_hz: float = 0.0,
    config_path: Path | None = None,
    semantics_enabled: bool | None = None,
    mode_m_map_npz: Path | None = None,
) -> dict:
    cfg = load_playground_wire_config(config_path)
    cfg = replace(cfg, background=replace(cfg.background, bootstrap_frames=int(bootstrap_frames)))
    if semantics_enabled is not None and hasattr(cfg, "semantics"):
        cfg = replace(cfg, semantics=replace(cfg.semantics, enabled=bool(semantics_enabled)))

    eng = PlaygroundWireEngine(cfg)
    bg_mode = f"MODE_B_{bootstrap_frames}F"

    io_ms: list[float] = []
    frame_ms: list[float] = []
    update_ms: list[float] = []
    rows: list[dict] = []

    with ReplayStreamReader(replay_path) as reader:
        if mode_m_map_npz is not None and Path(mode_m_map_npz).is_file():
            z = np.load(mode_m_map_npz, allow_pickle=False)
            pts_m = z["points"] if "points" in z.files else z["xyz"]
            inten_m = z["intensity"] if "intensity" in z.files else None
            eng.seed_static_map_background(pts_m, map_intensity=inten_m)
            z.close()
            bg_mode = "MODE_M_STATIC_MAP"
        elif reader.map_bg_xyz is not None and len(reader.map_bg_xyz) > 0:
            eng.seed_static_map_background(reader.map_bg_xyz)
            bg_mode = "MODE_M_EMBEDDED_MAP"

        t_wall0 = time.perf_counter()
        period_s = (1.0 / paced_hz) if paced_hz > 0.0 else 0.0
        next_deadline = t_wall0

        for slot in range(len(reader)):
            t_io0 = time.perf_counter()
            fr = reader.get_frame(slot)
            # Touch slice to include page-in I/O in benchmark.
            pts4 = fr.xyz_i
            pt_off = compute_packet_time_offsets(
                len(pts4),
                packet_capture_times=fr.packet_times_s if np.isfinite(fr.packet_times_s).all() else None,
                nominal_frame_dt_s=0.1,
            )
            t_io1 = time.perf_counter()
            io_ms.append((t_io1 - t_io0) * 1000.0)

            t_proc0 = time.perf_counter()
            row = eng.ingest_frame(fr.frame_index, fr.time_s, pts4, point_time_offsets_s=pt_off)
            t_proc1 = time.perf_counter()
            dt_ms = (t_proc1 - t_proc0) * 1000.0
            frame_ms.append(dt_ms)
            if row is not None:
                update_ms.append(dt_ms)
                rows.append(row)

            if period_s > 0.0:
                next_deadline += period_s
                rem = next_deadline - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)

        elapsed_s = time.perf_counter() - t_wall0
        meta = dict(reader.meta)
        is_mmap = bool(reader.is_mmap)
        n_frames = len(reader)

    audit = audit_causal_invariants(
        rows,
        cfg.tracking.max_direct_age_frames,
        min_allowed_frame=int(rows[0]["frame"]) if rows else 0,
        deskew_cfg=cfg.deskew,
    )
    deadline_misses_10hz = int(sum(1 for x in frame_ms if x > 100.0))
    return {
        "schema_version": "na70-replay-benchmark-v1",
        "classification": "REAL_PCAP_DIAGNOSTIC / WINDOWS_OFFLINE_CPU_BASELINE",
        "rk3588_status": "RK3588_ON_DEVICE_NOT_EVALUATED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "config_schema_version": cfg.schema_version,
        "config_sha256": cfg.sha256(),
        "background_mode": bg_mode,
        "replay_path": str(replay_path),
        "is_mmap": is_mmap,
        "frames_processed": int(n_frames),
        "updates_emitted": int(len(rows)),
        "paced_hz": float(paced_hz),
        "elapsed_s": round(elapsed_s, 3),
        "achieved_fps": round(n_frames / max(elapsed_s, 1e-6), 2),
        "deadline_misses_gt_100ms": deadline_misses_10hz,
        "io_slice_ms": _latency_summary(io_ms),
        "per_frame_proc_ms": _latency_summary(frame_ms),
        "per_update_proc_ms": _latency_summary(update_ms),
        "peak_rss_mb": _peak_rss_mb(),
        "radiometry_model": eng.radiometric_model.to_dict(),
        "causal_audit": audit,
        "replay_meta": meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark NA70 10 Hz replay throughput & latency")
    ap.add_argument("replay", type=Path, help="Input .na70bin or .na70_replay.npz path")
    ap.add_argument("--bootstrap-frames", type=int, default=50)
    ap.add_argument("--paced-hz", type=float, default=0.0, help="0 = max throughput; 10.0 = 10 Hz real-time paced")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--map-bg-npz", type=Path, default=None)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    report = run_replay_benchmark(
        args.replay,
        bootstrap_frames=args.bootstrap_frames,
        paced_hz=args.paced_hz,
        config_path=args.config,
        mode_m_map_npz=args.map_bg_npz,
    )
    txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if report["causal_audit"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
