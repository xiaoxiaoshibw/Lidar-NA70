"""Tests for `/api/wire/playground/*` unified prior-free wire API."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from backend import wire_playground_api


ROOT = Path(__file__).resolve().parents[2]


def test_select_playground_causal_row_never_reads_future_and_enforces_expiry():
    rows = [
        {"frame": 10, "status": "MEASURED_CURRENT", "transition": "ACQUIRED", "measured_segment_m": [[0, 0, 0], [5, 0, 0]], "center_m": [2.5, 0, 0], "center_range_m": 2.5},
        {"frame": 15, "status": "PREDICTED_RECENT", "transition": "COASTING", "predicted_segment_m": [[0, 0, 0], [5, 0, 0]], "center_m": [2.5, 0, 0], "center_range_m": 2.5},
        {"frame": 25, "status": "MEASURED_CURRENT", "transition": "REACQUIRED", "measured_segment_m": [[1, 0, 0], [6, 0, 0]], "center_m": [3.5, 0, 0], "center_range_m": 3.5},
    ]
    # Before first update -> NO_TARGET
    r5 = wire_playground_api.select_playground_causal_row(rows, 5, max_direct_age_frames=10)
    assert r5["status"] == "NO_TARGET"
    assert r5["is_causal"] is True

    # At direct update frame 10
    r10 = wire_playground_api.select_playground_causal_row(rows, 10, max_direct_age_frames=10)
    assert r10["status"] == "MEASURED_CURRENT"
    assert r10["direct_age_frames"] == 0

    # Between updates at frame 14 -> held between updates, age 4
    r14 = wire_playground_api.select_playground_causal_row(rows, 14, max_direct_age_frames=10)
    assert r14["status"] == "MEASURED_CURRENT"
    assert r14["direct_age_frames"] == 4
    assert r14["display_note"] == "HELD_BETWEEN_UPDATES"

    # At predicted frame 15 -> age 5, last_direct_frame stays 10
    r15 = wire_playground_api.select_playground_causal_row(rows, 15, max_direct_age_frames=10)
    assert r15["status"] == "PREDICTED_RECENT"
    assert r15["last_direct_frame"] == 10
    assert r15["direct_age_frames"] == 5

    # Exceeds 10-frame direct age at frame 21 -> MUST expire to LOST and clear segments while preserving moving_objects!
    rows_with_humans = [
        {
            "frame": 10, "status": "MEASURED_CURRENT", "transition": "ACQUIRED",
            "measured_segment_m": [[0, 0, 0], [5, 0, 0]], "center_m": [2.5, 0, 0], "center_range_m": 2.5,
            "moving_objects": [{"object_id": "obj-001", "semantic_label": "pedestrian_runner"}],
            "moving_object_summary": {"total_count": 1},
        },
        {
            "frame": 15, "status": "PREDICTED_RECENT", "transition": "COASTING",
            "predicted_segment_m": [[0, 0, 0], [5, 0, 0]], "center_m": [2.5, 0, 0], "center_range_m": 2.5,
            "moving_objects": [{"object_id": "obj-001", "semantic_label": "pedestrian_runner"}],
            "moving_object_summary": {"total_count": 1},
        },
    ]
    r21 = wire_playground_api.select_playground_causal_row(rows_with_humans, 21, max_direct_age_frames=10)
    assert r21["status"] == "LOST"
    assert r21["measured_segment_m"] is None
    assert r21["predicted_segment_m"] is None
    assert r21["direct_age_frames"] == 11
    assert len(r21["moving_objects"]) == 1
    assert r21["moving_object_summary"]["total_count"] == 1

    # Reacquired at frame 25 -> direct age resets to 0
    r25 = wire_playground_api.select_playground_causal_row(rows, 25, max_direct_age_frames=10)
    assert r25["status"] == "MEASURED_CURRENT"
    assert r25["transition"] == "REACQUIRED"
    assert r25["direct_age_frames"] == 0


def test_playground_api_missing_evidence_and_synthetic_bundle(tmp_path: Path):
    app = FastAPI()
    app.include_router(wire_playground_api.create_wire_playground_router(tmp_path))
    client = TestClient(app)

    cap = client.get("/api/wire/playground/capabilities").json()
    assert cap["identity_status"] == "NOT_EVALUATED"
    assert cap["evidence_ready"] is False
    assert isinstance(cap["deskew_enabled"], bool)
    assert cap["deskew_window_frames"] >= 2
    assert cap["window_policy_adaptive"] is True
    assert cap["window_init_frames"] == 10
    assert cap["window_max_frames"] == 15
    assert client.get("/api/wire/playground/overview").status_code == 503

    # Seed minimal synthetic evidence bundle
    edir = tmp_path / "Plan/evidence/thin-wire/20261124-prior-free-ab-v1"
    (edir / "mode_a_dynamic").mkdir(parents=True)
    (edir / "manifest.json").write_text(json.dumps({
        "inputs": [{"session": 1, "total_frames": 400}, {"session": 2, "total_frames": 200}],
    }), encoding="utf-8")
    (edir / "mode_a_dynamic/tracks.json").write_text(json.dumps({
        "config_sha256": "a" * 64,
        "sessions": [
            {
                "session": 1, "session_name": "s1-bg", "start_frame": 300,
                "ground": {"status": "GROUND_RELIABLE", "normal": [0, 0, 1], "offset_m": 0.0, "level_rotation": [[1,0,0],[0,1,0],[0,0,1]], "reliable_max_range_m": 80.0},
                "summary": {"updates": 1, "measured_count": 0, "predicted_count": 0, "lost_count": 0},
                "invariant_audit": {"passed": True},
                "track_rows": [{"frame": 300, "status": "NO_TARGET", "is_causal": True}],
            },
            {
                "session": 2, "session_name": "s2-wire", "start_frame": 0,
                "ground": {"status": "GROUND_RELIABLE", "normal": [0, 0, 1], "offset_m": 0.0, "level_rotation": [[1,0,0],[0,1,0],[0,0,1]], "reliable_max_range_m": 80.0},
                "summary": {"updates": 1, "measured_count": 1, "predicted_count": 0, "lost_count": 0},
                "invariant_audit": {"passed": True},
                "track_rows": [{"frame": 10, "status": "MEASURED_CURRENT", "transition": "ACQUIRED", "is_causal": True,
                                "measured_segment_m": [[30, -3, 1], [30, 3, 1]], "center_m": [30, 0, 1],
                                "center_range_m": 30.0, "nearest_distance_m": 29.8}],
            },
        ],
    }), encoding="utf-8")

    ov = client.get("/api/wire/playground/overview?mode=mode_a_dynamic")
    assert ov.status_code == 200
    assert ov.json()["identity_status"] == "NOT_EVALUATED"
    assert len(ov.json()["sessions"]) == 2
    assert client.get("/api/wire/playground/overview?mode=invalid").status_code == 400

    # Session 1 frame < 300 explicitly returns BACKGROUND_TRAINING
    s1_train = client.get("/api/wire/playground/sessions/1/frame?frame=100&mode=mode_a_dynamic").json()
    assert s1_train["result"]["status"] == "BOOTSTRAP"
    assert s1_train["result"]["reason"] == "BACKGROUND_TRAINING_0_299"

    s2_f10 = client.get("/api/wire/playground/sessions/2/frame?frame=10&mode=mode_a_dynamic").json()
    assert s2_f10["result"]["status"] == "MEASURED_CURRENT"
    assert s2_f10["result"]["nearest_distance_m"] == 29.8

    # Newer bundles take discovery precedence in version order up through modeb-far-v8
    for name in ("20261124-velocity-deskew-v1", "20261124-adaptive-window-v1"):
        d = tmp_path / "Plan/evidence/thin-wire" / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text("{}", encoding="utf-8")
    assert wire_playground_api._find_latest_evidence_dir(tmp_path).name == "20261124-adaptive-window-v1"
    for name in ("20261125-length-lock-v6", "20261126-short-axial-v7"):
        d = tmp_path / "Plan/evidence/thin-wire" / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text("{}", encoding="utf-8")
    assert wire_playground_api._find_latest_evidence_dir(tmp_path).name == "20261126-short-axial-v7"
    d_v8 = tmp_path / "Plan/evidence/thin-wire/20261127-modeb-far-v8"
    d_v8.mkdir(parents=True)
    (d_v8 / "manifest.json").write_text("{}", encoding="utf-8")
    assert wire_playground_api._find_latest_evidence_dir(tmp_path).name == "20261127-modeb-far-v8"


def test_playground_api_real_evidence_and_on_demand_engine_run():
    """Verify live FastAPI endpoints against the generated M3 evidence and real PCAPs (if present)."""
    evidence = ROOT / "Plan/evidence/thin-wire/20261124-prior-free-ab-v1"
    captures = ROOT / "radar_capture_data/20261116"
    if not evidence.is_dir() or not captures.is_dir():
        return
    app = FastAPI()
    app.include_router(wire_playground_api.create_wire_playground_router(ROOT))
    client = TestClient(app)

    cap = client.get("/api/wire/playground/capabilities").json()
    assert cap["evidence_ready"] is True
    assert cap["identity_status"] == "NOT_EVALUATED"

    ov = client.get("/api/wire/playground/overview?mode=mode_a_dynamic").json()
    assert len(ov["sessions"]) == 9
    assert ov["sessions"][0]["summary"]["measured_count"] == 0

    # Binary causal cloud fetch on S2 frame 100
    cloud = client.get("/api/wire/playground/sessions/2/cloud?end_frame=100&count=5")
    assert cloud.status_code == 200
    assert cloud.headers["x-window-contains-future"] == "false"
    n_pts = int(cloud.headers["x-point-count"])
    assert n_pts > 0
    arr = np.frombuffer(cloud.content, dtype="<f4")
    assert arr.size == n_pts * 3

    # Direct on-demand invocation of unified PlaygroundWireEngine on S2
    run = client.post("/api/wire/playground/run", json={"session": 2, "end_frame": 100, "span_frames": 25})
    assert run.status_code == 200
    body = run.json()
    assert body["identity_status"] == "NOT_EVALUATED"
    assert body["deskew_enabled"] is True
    assert body["latest"]["status"] == "MEASURED_CURRENT"
    assert "deskew_applied" in body["latest"]
    assert "window_policy_reason" in body["latest"]
    assert body["latest"]["deskew_applied"] is False  # stationary wire -> v_perp < min_speed_mps
    assert 29.5 <= body["latest"]["center_range_m"] <= 33.0
    assert len(body["body_support_points"]) > 0

    # Validation rejects non-boolean deskew_enabled
    bad_run = client.post("/api/wire/playground/run", json={"session": 2, "end_frame": 100, "deskew_enabled": "yes"})
    assert bad_run.status_code == 422
