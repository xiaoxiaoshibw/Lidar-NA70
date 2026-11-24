import hashlib
import json

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import rope_demo


def test_rope_demo_missing_and_source_integrity(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(rope_demo.create_rope_demo_router(tmp_path))
    client = TestClient(app)
    assert client.get("/api/rope-demo").status_code == 503
    evidence = tmp_path / "Plan/evidence/thin-wire/20261116-fixed-rope-probe-near-v3"
    evidence.mkdir(parents=True)
    base = tmp_path / "radar_capture_data/20261116"
    inputs = []
    for i in range(9):
        directory = base / f"20261116-{i:06d}" / "raw"
        directory.mkdir(parents=True)
        path = directory / "lidar.pcap"
        path.write_bytes(b"recording")
        inputs.append({"path": str(path), "sha256": hashlib.sha256(b"recording").hexdigest()})
    (evidence / "manifest.json").write_text(json.dumps({"inputs": inputs, "config": {"roi_m": [[0, 1]] * 3}}), encoding="utf-8")
    row = {"session": 1, "first_frame": 0, "last_frame": 0, "start_capture_s": 0, "end_capture_s": 1,
           "roi_points": 1, "foreground_points": 1, "track": None,
           "result": {"center_m": [1, 2, 3], "refs": [[0, 0]]}}
    (evidence / "windows.jsonl").write_text(json.dumps(row), encoding="utf-8")
    overview = client.get("/api/rope-demo").json()
    assert overview["identity_status"] == "NOT_EVALUATED"
    assert "refs" not in overview["sessions"][0]["windows"][0]["result"]
    assert client.get("/api/rope-demo?mode=wrong").status_code == 400
    assert client.get("/api/rope-demo?mode=review").status_code == 503
    for folder, session in (("20261116-far-rope-exploration", 2), ("20261116-running-wide-exploration", 9)):
        folder = evidence.parent / folder
        folder.mkdir()
        review_row = {**row, "session": session}
        filename = "review-windows.jsonl" if session == 9 else "windows.jsonl"
        (folder / filename).write_text(json.dumps(review_row), encoding="utf-8")
    review = client.get("/api/rope-demo?mode=review").json()
    assert len(review["sessions"][1]["windows"]) == 1
    assert len(review["sessions"][8]["windows"]) == 1
    assert client.get("/api/rope-demo?mode=body").status_code == 503
    body = evidence.parent / "20261116-body-review-v1"
    body.mkdir()
    body_result = {"center_m": [1, 2, 3], "endpoints_m": [[0, 0, 0], [1, 2, 3]], "refs": [[0, 0]]}
    supported = {**row, "session": 2, "status": "INTERIOR_LINE_CANDIDATE", "result": body_result}
    rejected = {**row, "session": 9, "status": "UNKNOWN", "reason": "INSUFFICIENT_INTERIOR_COVERAGE", "result": None}
    (body / "windows.jsonl").write_text(json.dumps(supported) + "\n" + json.dumps(rejected), encoding="utf-8")
    body_overview = client.get("/api/rope-demo?mode=body").json()["sessions"]
    assert body_overview[0]["windows"][0]["track"] is None
    assert body_overview[1]["windows"][0]["track"]["status"] == "CANDIDATE_CURRENT"
    assert body_overview[8]["windows"][0]["track"] is None
    assert body_overview[8]["windows"][0]["reason"] == "INSUFFICIENT_INTERIOR_COVERAGE"
    assert client.get("/api/rope-demo/9/0/cloud?mode=body").json()["points"] == []
    assert client.get("/api/rope-demo/duration-comparison").status_code == 503
    assert client.get("/api/rope-demo/10/0/cloud").status_code == 404
    monkeypatch.setattr(rope_demo.decoder, "scan_pcap", lambda p: type("Scan", (), {"frames": [{"complete": True}] * 11 + [{"complete": False}]})())
    monkeypatch.setattr(rope_demo.decoder, "decode_frame", lambda *a, **k: np.array([[1, 2, 3, 4]]))
    cloud = client.get("/api/rope-demo/1/0/cloud").json()
    assert cloud["points"] == [[1, 2, 3]] and cloud["refs"] == [[0, 0]]
    rolling = client.get("/api/rope-demo/1/rolling?end_frame=6&count=5")
    assert rolling.status_code == 200
    assert rolling.headers["x-frame-start"] == "2" and rolling.headers["x-frame-end"] == "6"
    assert rolling.headers["x-frame-count"] == "5" and rolling.headers["x-total-frames"] == "12"
    assert client.get("/api/rope-demo/1/rolling?end_frame=12&count=5").status_code == 400
    assert client.get("/api/rope-demo/1/rolling?count=6").status_code == 400
    scene = client.get("/api/rope-demo/1/0/scene")
    assert scene.status_code == 200 and scene.headers["x-point-count"] == "1"
    assert scene.headers["x-sampled"] == "false"
    assert np.frombuffer(scene.content, dtype="<f4").tolist() == [1, 2, 3]
    causal = client.get("/api/rope-demo/1/0/scene?accumulation=10")
    assert causal.headers["x-frame-count"] == "1" and causal.headers["x-window-contains-future"] == "false"
    centered = client.get("/api/rope-demo/1/0/scene?accumulation=10&anchor=center")
    assert centered.headers["x-frame-start"] == "0" and centered.headers["x-frame-end"] == "9"
    assert centered.headers["x-point-count"] == "10" and centered.headers["x-window-contains-future"] == "true"
    entire = client.get("/api/rope-demo/1/0/scene?accumulation=all&anchor=center")
    assert entire.headers["x-frame-count"] == "11" and entire.headers["x-frame-skipped"] == "1"
    assert client.get("/api/rope-demo/1/0/scene?accumulation=10000").status_code == 400
    refs = client.get("/api/rope-demo/1/0/scene?include_refs=true")
    assert np.frombuffer(refs.content, dtype="<f4").tolist() == [1, 2, 3, 0, 0]
    monkeypatch.setattr(rope_demo.decoder, "decode_frame", lambda *a, **k: np.array([[0, 0, 0, 4], [1, 2, 3, 4]]))
    refs = client.get("/api/rope-demo/1/0/scene?include_refs=true")
    assert np.frombuffer(refs.content, dtype="<f4").tolist() == [1, 2, 3, 0, 1]
    (base / "20261116-000000/raw/lidar.pcap").write_bytes(b"changed")
    assert client.get("/api/rope-demo/1/0/cloud").status_code == 409
    assert client.get("/api/rope-demo/1/0/scene").status_code == 409


def test_causal_track_never_uses_future_and_expires():
    fit = {"frame": 20, "status": "TRACKING", "window_frames": 5, "centre_m": [1, 0, 0], "endpoints_m": [[0, 0, 0], [2, 0, 0]], "range_m": 1}
    later = {**fit, "frame": 25, "status": "SPARSE_FIT_HISTORY", "range_m": 2}
    assert rope_demo.select_causal_row([fit, later], 19)["status"] == "UNKNOWN_LINE"
    assert rope_demo.select_causal_row([fit, later], 20)["status"] == "TRACKING"
    assert rope_demo.select_causal_row([fit, later], 24)["status"] == "HELD_LAST_FIT"
    assert rope_demo.select_causal_row([fit, later], 25)["age_frames"] == 5
    assert rope_demo.select_causal_row([fit, later], 31)["status"] == "UNKNOWN_LINE"
    assert rope_demo.select_causal_row([fit, {"frame": 25, "status": "LOST"}], 25)["status"] == "UNKNOWN_LINE"


def test_next_update_forecast_keeps_endpoint_order_and_resets_on_relock():
    first = {"frame": 5, "status": "ACQUIRED", "window_frames": 5, "centre_m": [2, 0, 0],
             "endpoints_m": [[0, 0, 0], [4, 0, 0]], "range_m": 2}
    second = {**first, "frame": 10, "status": "TRACKING", "endpoints_m": [[5, 0, 0], [1, 0, 0]]}
    rows = [first, second, {"frame": 15, "status": "LOST"}, {**second, "frame": 20, "status": "REACQUIRED"}]
    forecast = rope_demo.select_causal_row(rows, 14, update_step=5)["forecast"]
    assert forecast == {"target_frame": 15, "source_frames": [5, 10], "endpoints_m": [[6, 0, 0], [2, 0, 0]]}
    for frame in (5, 15, 20):
        assert not rope_demo.select_causal_row(rows, frame, update_step=5).get("forecast")
