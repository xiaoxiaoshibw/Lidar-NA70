"""Run the shared fixed-station B0/B1 core and preserve versioned evidence."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))


def save(path, value):
    import numpy as np
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment():
    return dict(platform=platform.platform(), python=sys.version,
        cpu_count=os.cpu_count(), packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        threads={name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


def previews(output, variants, display):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from backend.station_baseline import transform_points
    fig, axes = plt.subplots(1, len(variants), figsize=(9*len(variants), 8), squeeze=False)
    for ax, (name, points) in zip(axes.flat, variants.items()):
        ids = np.linspace(0, len(points)-1, min(300000, len(points)), dtype=int)
        p = transform_points(points[ids], display)
        ax.scatter(-p[:, 1], p[:, 0]*np.sin(np.deg2rad(52))+p[:, 2]*np.cos(np.deg2rad(52)),
                   c=p[:, 2], vmin=-4, vmax=42, cmap="turbo", s=.15, linewidths=0)
        ax.set(xlim=(-220, 220), ylim=(-60, 260), aspect="equal", xlabel="Projected X (m)",
               ylabel="Projected distance (m)", title=f"{name} | {len(points):,} source points")
        ax.grid(alpha=.15)
    fig.suptitle("Fixed station diagnostic | same camera, range, colour, source sampling | accuracy NOT_EVALUATED")
    fig.tight_layout()
    fig.savefig(Path(output) / "preview.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "radar_capture_data/step_scan_20261111_extracted")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("B0", "B1"), default="B1")
    parser.add_argument("--sessions", type=int, choices=(1, 3, 4), default=4)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    run = dict(status="running", command=[sys.executable, *sys.argv], args=vars(args), environment=environment(),
               labels=["PCAP_ADAPTED_BASELINE", "PLY_EQUIVALENCE_UNVERIFIED", "PACKET_APPROXIMATION"],
               memory_measurement="OS peak resident memory of this entire offline Python process, not a service job")
    save(args.output / "run.json", run)
    sources = [ROOT / "build_lidar_slam.py", Path(__file__), *[ROOT / "web/backend" / name for name in
               ("station_inputs.py", "station_baseline.py", "station_baseline.yaml", "station_evaluation.py", "decoder.py")]]
    frozen = args.output / "source"
    frozen.mkdir()
    manifest = []
    for path in sources:
        if path.exists():
            shutil.copy2(path, frozen / path.name)
            manifest.append(dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size))
    save(args.output / "source_manifest.json", manifest)
    try:
        import numpy as np
        from backend.station_inputs import load_station_inputs
        from backend.station_baseline import run_baseline, transform_points, write_cloud_ply
        from backend.mapping_jobs import peak_memory_mb
        from backend.station_evaluation import freeze_evaluation, evaluate_sessions
        inputs = load_station_inputs(args.input_root, max_frames=args.max_frames)[:args.sessions]
        save(args.output / "input_manifest.json", [x["manifest"] for x in inputs])
        cfg = json.loads(args.config.read_text("utf-8")) if args.config else None
        result = run_baseline(inputs, config=cfg, variant=args.variant, out_dir=args.output)
        sessions = result["sessions"]
        p = result["full_points"]
        before = result["points_before_ground"]
        np.save(args.output / "map_before_ground.npy", before)
        write_cloud_ply(args.output / "map.ply", p, result["intensity"], result["session_index"], result["time_s"])
        # Use source-preserving PLY for the baseline; formal job also exports voxel-map PCD/chunks.
        arrays, contract = freeze_evaluation(sessions, args.output)
        by_session = {s.index: transform_points(s.points, s.transform) for s in sessions}
        # Session transforms include ground after baseline completion. Invert display once.
        inverse = np.linalg.inv(result["ground_transform"])
        by_session = {i: transform_points(q, inverse) for i, q in by_session.items()}
        metrics = evaluate_sessions(by_session, arrays, result["ground_transform"])
        save(args.output / "evaluation.json", metrics)
        previews(args.output, {args.variant: before}, result["ground_transform"])
        run.update(status="ready", elapsed_seconds=time.perf_counter()-started, peak_memory_mb=peak_memory_mb(),
                   point_count=len(p), report=result["report"])
        save(args.output / "validation.json", dict(status="EXECUTED", absolute_accuracy="NOT_EVALUATED",
             imu_used=True, loop_closure_used=False, labels=run["labels"], evaluation=metrics,
             claims=dict(numerical_reproduction="SEE_SMALL_INPUT_EQUIVALENCE", jetson="NOT_RUN", full_slam="NOT_EVALUATED")))
    except BaseException as error:
        run.update(status="failed", elapsed_seconds=time.perf_counter()-started, error=repr(error))
        (args.output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        save(args.output / "run.json", run)
        bundle = args.output / "evidence.zip"
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in args.output.rglob("*"):
                if path.is_file() and path != bundle:
                    archive.write(path, path.relative_to(args.output))


if __name__ == "__main__":
    main()
