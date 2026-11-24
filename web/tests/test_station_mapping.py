"""SYNTHETIC fixed-station API persistence; no field-accuracy claim."""
import json
import struct
import zipfile

import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.mapping import VoxelMap, FIXED_STATION_VERSION, FIXED_STATION_STAGE
from backend.station_inputs import SESSION_SPECS
from test_mapping_api import upload, wait_job


def session_source(tmp_path, client, index=0):
    name, _ = SESSION_SPECS[index]
    folder = tmp_path / name
    (folder / "raw").mkdir(parents=True)
    identifier, meta = upload(client, folder / "raw" / "lidar.pcap", frames=1)
    for filename in ("events.jsonl", "imu_frames.jsonl", "manifest.json"):
        (folder / filename).write_text("{}", "utf-8")
    return dict(capture_id=identifier, station_session_dir=str(folder)), meta


def fake_station(sources, cfg, output_directory, cancelled, progress):
    """A known two-point result isolates storage from numerical registration."""
    if cancelled():
        raise InterruptedError()
    output_directory.mkdir(parents=True)
    (output_directory / "chain").mkdir()
    points = np.array([[10., 20., 30.], [40., 50., 60.]], dtype=np.float32)[:len(sources)]
    labels = np.arange(len(points), dtype=np.uint8)
    intensity = np.full(len(points), 77, dtype=np.float32)
    np.savez_compressed(output_directory / "full_resolution.npz", points=points,
                        intensity=intensity, time_s=labels.astype(np.float32), session_index=labels)
    voxel_map = VoxelMap(.5)
    records = []
    for index, source in enumerate(sources):
        np.savez(output_directory / "chain" / f"session_{index}.npz", source_refs=np.array([[index, 0, 0, 0]]))
        voxel_map.add(points[index:index+1], intensity[index:index+1], 1., index, index)
        records.append(dict(index=index, timestamp=1., state="baseline_observation", reason="SYNTHETIC",
                            record_kind="session_summary", capture_id=source["capture_id"],
                            session_id=source["session_id"], session_index=index, point_count=1,
                            pose=np.eye(4).tolist(), candidate_pose=None, overlap=None, rmse=None,
                            translation_step_m=0., rotation_step_deg=0., iterations=0,
                            segment_id=index, keyframe=False))
    return dict(version=FIXED_STATION_VERSION, stage=FIXED_STATION_STAGE, imu_used=True,
                loop_closure_used=False, frames=records, trajectory=dict(frames=records, segments=[]),
                keyframes=[], map=voxel_map, claims=dict(absolute_accuracy="NOT_EVALUATED"),
                metrics=dict(accepted_frames=len(records), rejected_frames=0, tracking_lost_frames=0,
                             keyframe_count=0, map_point_count=len(points), map_bounds=voxel_map.bounds()))


def test_station_contract_persistence_cloud_and_restart(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.mapping_jobs.run_fixed_station", fake_station)
    root = tmp_path / "store"
    with TestClient(create_app(root)) as client:
        center, _ = session_source(tmp_path, client)
        left, _ = session_source(tmp_path, client, 1)
        body = dict(mode="fixed_station_rotation", sessions=[left, center])
        response = client.post("/api/mapping/jobs", json=body)
        assert response.status_code == 202, response.text
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "ready", job
        assert job["capture_id"] == center["capture_id"]
        assert job["source_capture_ids"] == [center["capture_id"], left["capture_id"]]
        assert job["imu_used"] is True and job["loop_closure_used"] is False
        directory = root / center["capture_id"] / "mapping" / job["job_id"]
        validation = json.loads((directory / "validation.json").read_text("utf-8"))
        assert validation["claims"]["absolute_accuracy"] == "NOT_EVALUATED"
        assert validation["data_source"]["record_kind"] == "session_summary"
        cloud = client.get(f"/api/mapping/jobs/{job['job_id']}/frames/1/cloud")
        assert cloud.status_code == 200
        size = struct.unpack("<I", cloud.content[:4])[0]
        header = json.loads(cloud.content[4:4+size])
        assert header["record_kind"] == "session_summary"
        assert header["source_capture_id"] == left["capture_id"]
        np.testing.assert_array_equal(np.frombuffer(cloud.content[4+size:], dtype="<f4"), [40, 50, 60, 77])
        exported = client.post(f"/api/mapping/jobs/{job['job_id']}/export")
        assert exported.status_code == 200, exported.text
        with zipfile.ZipFile(directory / "export" / "mapping-evidence.zip") as archive:
            assert "station/chain/session_0.npz" in archive.namelist()
            assert "station_sources.json" in archive.namelist()
    with TestClient(create_app(root)) as client:
        restored = client.get(f"/api/mapping/jobs/{job['job_id']}").json()
        assert restored["status"] == "ready" and restored["imu_used"] is True
        assert client.get(f"/api/mapping/jobs/{job['job_id']}/map").json()["imu_used"] is True


def test_station_rejects_wrong_source_and_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.mapping_jobs.run_fixed_station", fake_station)
    with TestClient(create_app(tmp_path / "store")) as client:
        center, _ = session_source(tmp_path, client)
        body = dict(mode="fixed_station_rotation", sessions=[center])
        response = client.post("/api/mapping/jobs", json=body | {"config": {"typo": 5}})
        assert response.status_code == 422 and "Unknown station" in response.text
        response = client.post("/api/mapping/jobs", json=body | {"sessions": [center, center]})
        assert response.status_code == 422
        path = tmp_path / SESSION_SPECS[0][0] / "raw" / "lidar.pcap"
        path.write_bytes(path.read_bytes() + b"changed")
        response = client.post("/api/mapping/jobs", json=body)
        assert response.status_code == 422 and "SHA-256" in response.text


def test_station_failure_and_cancel_survive_restart(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("SYNTHETIC rejected station input")
    monkeypatch.setattr("backend.mapping_jobs.run_fixed_station", fail)
    root = tmp_path / "store"
    with TestClient(create_app(root)) as client:
        center, _ = session_source(tmp_path, client)
        body = dict(mode="fixed_station_rotation", sessions=[center])
        response = client.post("/api/mapping/jobs", json=body)
        failed = wait_job(client, response.json()["job_id"])
        assert failed["status"] == "error" and failed["map_point_count"] == 0
        assert client.post(f"/api/mapping/jobs/{failed['job_id']}/export").status_code == 409
        def cancel(*args, **kwargs):
            raise InterruptedError()
        monkeypatch.setattr("backend.mapping_jobs.run_fixed_station", cancel)
        response = client.post("/api/mapping/jobs", json=body)
        cancelled = wait_job(client, response.json()["job_id"])
        assert cancelled["status"] == "cancelled" and cancelled["map_point_count"] == 0
    with TestClient(create_app(root)) as client:
        assert client.get(f"/api/mapping/jobs/{failed['job_id']}").json()["status"] == "error"
        assert client.get(f"/api/mapping/jobs/{cancelled['job_id']}").json()["status"] == "cancelled"
