"""Production CLI: submit the shared persistent mapping API without solver replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

from validate_na70_station_api import ROOT, import_links, wait_job
from run_na70_station_mapping import save, environment, digest
from fastapi.testclient import TestClient
from backend.app import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "radar_capture_data/step_scan_20261111_extracted")
    parser.add_argument("--store", type=Path, default=ROOT / "web/data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions-json", type=Path)
    parser.add_argument("--sessions", type=int, choices=(1, 3, 4), default=4)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    run = dict(status="running", command=[sys.executable, *sys.argv], environment=environment(),
               solver_replay=False, api="POST /api/mapping/jobs", store=str(args.store.resolve()),
               source_sha256=digest(__file__))
    save(args.output / "run.json", run)
    try:
        with TestClient(create_app(args.store)) as client:
            if args.sessions_json:
                sources = json.loads(args.sessions_json.read_text("utf-8"))[:args.sessions]
                for source in sources:
                    source.pop("max_frames", None)
                    if args.max_frames is not None:
                        source["max_frames"] = args.max_frames
            else:
                # Byte-identical hardlinks are indexed by the production Store.
                sources = import_links(client.app, args.input_root, args.max_frames)[:args.sessions]
            save(args.output / "sessions.json", sources)
            payload = dict(mode="fixed_station_rotation", sessions=sources)
            if args.config:
                payload["config"] = json.loads(args.config.read_text("utf-8"))
            save(args.output / "request.json", payload)
            created = client.post("/api/mapping/jobs", json=payload)
            created.raise_for_status()
            run["job_id"] = created.json()["job_id"]
            save(args.output / "run.json", run)
            job = wait_job(client, run["job_id"])
            save(args.output / "job.json", job)
            if job["status"] != "ready":
                raise RuntimeError(f"mapping {job['status']}: {job.get('error')}")
            exported = client.post(f"/api/mapping/jobs/{job['job_id']}/export")
            exported.raise_for_status()
            save(args.output / "export_manifest.json", exported.json())
        with TestClient(create_app(args.store)) as client:
            restored = client.get(f"/api/mapping/jobs/{run['job_id']}")
            restored.raise_for_status()
            metadata = client.get(f"/api/mapping/jobs/{run['job_id']}/map")
            metadata.raise_for_status()
            if restored.json()["status"] != "ready":
                raise RuntimeError("persisted result was not restored ready")
        run.update(status="ready", restart_verified=True, map_http_status=metadata.status_code,
                   absolute_accuracy="NOT_EVALUATED", elapsed_seconds=time.perf_counter()-started)
    except BaseException as error:
        run.update(status="failed", error=repr(error), elapsed_seconds=time.perf_counter()-started)
        (args.output / "failure.log").write_text(traceback.format_exc(), "utf-8")
        raise
    finally:
        save(args.output / "run.json", run)


if __name__ == "__main__":
    main()
