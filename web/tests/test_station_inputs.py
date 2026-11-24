"""SYNTHETIC adapter contract; these checks do not establish field accuracy."""
import json
from pathlib import Path

import numpy as np
import pytest

from backend.station_inputs import load_station_inputs, load_station_session, read_imu, sha256
from test_decoder import make_pcap, payload


def session(folder: Path):
    (folder / "raw").mkdir(parents=True)
    make_pcap(folder / "raw/lidar.pcap", [payload(), payload(), payload()], timestamps=[0, .1, .05])
    start = 1700000000.0000002
    (folder / "events.jsonl").write_text(json.dumps(dict(kind="lidar_started", t_unix=start)) + "\n")
    rows = [dict(t_unix=1700000000.02, euler=[0, 0, 179], segment=0),
            dict(t_unix=1700000000.02, euler=[0, 0, -179], segment=0),
            dict(t_unix=1700000000.08, euler=[0, 0, -178], segment=0)]
    (folder / "imu_frames.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    files = [dict(path=name, sha256=sha256(folder / name)) for name in
             ("raw/lidar.pcap", "events.jsonl", "imu_frames.jsonl")]
    (folder / "manifest.json").write_text(json.dumps(dict(files=files)))
    return folder


def test_time_boundary_endpoint_and_source_are_not_silently_repaired(tmp_path):
    data = load_station_session(session(tmp_path / "s"), 2, "右")
    assert data["points"].shape == (600, 3)
    assert data["time_s"][0] < 0
    np.testing.assert_array_equal(data["source"]["refs"][[0, 199, 200, 400]],
                                  [[2, 0, 0, 0], [2, 0, 0, 199], [2, 0, 1, 0], [2, 0, 2, 0]])
    np.testing.assert_array_equal(data["points"][0], [0, -16, 0])
    np.testing.assert_array_equal(data["intensity"], 77)
    assert data["time_absolute"].dtype == np.float64
    assert data["time_s"].dtype == np.float32
    report = data["manifest"]
    assert report["packets_before_imu"] == 1 and report["packets_after_imu"] == 1
    assert report["packet_timeline"]["backwards"] == 1
    assert report["negative_relative_selected_points"] == 200
    assert report["imu_timeline"]["duplicate_rows"] == 1
    np.testing.assert_array_equal(data["imu_yaw"], [180, 182])
    assert report["timing"] == "PACKET_APPROXIMATION"
    assert report["ply_equivalence"] == "PLY_EQUIVALENCE_UNVERIFIED"


def test_invalid_ranges_empty_selection_missing_start_and_modified_source(tmp_path):
    folder = session(tmp_path / "s")
    with pytest.raises(ValueError, match="range"):
        load_station_session(folder, 0, "正中", min_range=np.nan)
    with pytest.raises(ValueError, match="positive integer"):
        load_station_session(folder, 0, "正中", max_frames=0)
    with pytest.raises(ValueError, match="no points"):
        load_station_session(folder, 0, "正中", min_range=20)
    with pytest.raises(ValueError, match="selection"):
        load_station_inputs(tmp_path, session_ids=[])
    (folder / "raw/lidar.pcap").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_station_session(folder, 0, "正中")
    (folder / "events.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="lidar_started"):
        load_station_session(folder, 0, "正中")
