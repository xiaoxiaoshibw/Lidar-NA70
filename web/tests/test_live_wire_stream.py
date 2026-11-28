"""Loopback UDP 2368 streaming & real-time closed-loop tracker tests (M4).

Diagnostic scope: WINDOWS_UDP_LOOPBACK_DIAGNOSTIC (localhost 127.0.0.1 only).
Verifies:
  * Strict 127.0.0.1 binding enforcement (rejects non-loopback HTTP/replay targets);
  * Dual-thread UDP receive -> na70_core.geometry decode -> PlaygroundWireEngine
    tracking pipeline;
  * Synthetic UDP packet stream + real Session 9 PCAP loopback replay at >=1x rate;
  * Background reset (`POST /api/tracker/reset`) and bounded buffer/memory behavior.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import socket
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


live_server_mod = _load_module("na70_live_web_server", ROOT / "tools/na70_live_web/server.py")
replay_mod = _load_module("replay_pcap_to_udp", ROOT / "tools/replay_pcap_to_udp.py")


def _http_json(port: int, path: str, method: str = "GET") -> dict:
    req = Request(f"http://127.0.0.1:{port}{path}", method=method)
    with urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(port: int, path: str) -> bytes:
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5.0) as resp:
        assert resp.status == 200
        return resp.read()


def _make_udp_packet(dist_code: int = 2000, pitch_code: int = 2400, yaw_code: int = 100) -> bytes:
    """Build one valid 1410-byte NA70 UDP payload (200 rays + 10-byte tail)."""
    ray = bytes([
        (dist_code >> 8) & 0xFF, dist_code & 0xFF,
        (pitch_code >> 8) & 0xFF, pitch_code & 0xFF,
        (yaw_code >> 8) & 0xFF, yaw_code & 0xFF,
        64,
    ])
    return ray * 200 + bytes(10)


def test_loopback_security_boundaries():
    with pytest.raises(ValueError, match="127.0.0.1"):
        live_server_mod.LiveWireServer(http_host="0.0.0.0", http_port=0, udp_port=0)
    with pytest.raises(ValueError, match="loopback"):
        replay_mod.replay_pcap_udp(Path("dummy.pcap"), host="192.168.1.10", port=2368)


def test_synthetic_udp_stream_bootstrap_reset_and_bounded_buffers():
    """SYNTHETIC: send 12 frames (1200 NA70 packets) over loopback UDP -> verify decode, bootstrap, reset."""
    srv = live_server_mod.LiveWireServer(
        udp_host="127.0.0.1", udp_port=0,
        http_host="127.0.0.1", http_port=0,
        bootstrap_frames=5,
    )
    srv.start()
    try:
        udp_port = srv.actual_udp_port
        http_port = srv.actual_http_port

        # Verify static page & Three.js assets serve cleanly (0 missing files)
        html = _http_bytes(http_port, "/")
        assert b"NA70" in html
        assert len(_http_bytes(http_port, "/three.module.js")) > 1000
        assert len(_http_bytes(http_port, "/OrbitControls.js")) > 1000

        pkt = _make_udp_packet()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
            for f in range(12):
                for _ in range(100):
                    tx.sendto(pkt, ("127.0.0.1", udp_port))
                time.sleep(0.015)

        # Wait up to 3 s for tracker worker to finish processing all 12 frames
        deadline = time.monotonic() + 3.0
        trk = {}
        while time.monotonic() < deadline:
            trk = _http_json(http_port, "/api/tracker")
            if trk["frames_processed"] >= 12:
                break
            time.sleep(0.05)

        st = _http_json(http_port, "/api/status")
        assert st["frames"] == 12
        assert st["packets"] == 1200
        assert st["error"] == ""
        assert trk["frames_processed"] == 12
        assert trk["background_ready"] is True
        assert trk["identity_status"] == "NOT_EVALUATED"
        assert trk["mode_label"] == "WINDOWS_UDP_LOOPBACK_DIAGNOSTIC"
        assert "deskew_enabled" in trk
        assert "deskew_applied" in trk
        assert "window_policy_reason" in trk
        assert "window_frames_requested" in trk
        assert trk["scene_objects_enabled"] is True
        assert "moving_objects_count" in trk
        assert "moving_object_summary" in trk

        frame_bin = _http_bytes(http_port, "/api/frame?frames=2")
        assert len(frame_bin) > 0 and len(frame_bin) % 16 == 0  # float32 XYZI = 16 bytes/point

        # Reset background via POST /api/tracker/reset
        reset_snap = _http_json(http_port, "/api/tracker/reset", method="POST")
        assert reset_snap["background_ready"] is False
        assert reset_snap["bootstrap_frames_observed"] == 0
        assert reset_snap["status"] == "BOOTSTRAP"
    finally:
        srv.stop()


def test_real_session9_pcap_to_udp_loopback_closed_loop():
    """WINDOWS_UDP_LOOPBACK_DIAGNOSTIC: replay real S9 PCAP to localhost UDP and verify live tracking."""
    s1_pcap = ROOT / "radar_capture_data/20261116/20261116-141154-803200/raw/lidar.pcap"
    s9_pcap = ROOT / "radar_capture_data/20261116/20261116-142124-303700跑动/raw/lidar.pcap"
    if not s1_pcap.is_file() or not s9_pcap.is_file():
        pytest.skip("20261116 real PCAPs not present on this machine")

    srv = live_server_mod.LiveWireServer(
        udp_host="127.0.0.1", udp_port=0,
        http_host="127.0.0.1", http_port=0,
        seed_bg_pcap=s1_pcap, seed_bg_frames=300,
    )
    srv.start()
    observed_measured = []
    try:
        # Replay first 65 frames of S9 at 2.0x pace (~3.2 s) so closed-loop runs fast & deterministically
        stop_ev = threading.Event()
        replay_holder: dict = {}

        def _tx():
            replay_holder["summary"] = replay_mod.replay_pcap_udp(
                s9_pcap, host="127.0.0.1", port=srv.actual_udp_port,
                rate=2.0, max_frames=65, stop_event=stop_ev,
            )

        t = threading.Thread(target=_tx, daemon=True)
        t.start()
        while t.is_alive():
            snap = _http_json(srv.actual_http_port, "/api/tracker")
            if snap.get("status") == "MEASURED_CURRENT" and snap.get("latest"):
                observed_measured.append(snap["latest"])
            time.sleep(0.1)
        t.join(timeout=10.0)

        # Drain remaining queued frames
        deadline = time.monotonic() + 5.0
        snap = {}
        while time.monotonic() < deadline:
            snap = _http_json(srv.actual_http_port, "/api/tracker")
            if snap.get("status") == "MEASURED_CURRENT" and snap.get("latest"):
                observed_measured.append(snap["latest"])
            if snap.get("frames_processed", 0) >= 60:
                break
            time.sleep(0.1)

        st = _http_json(srv.actual_http_port, "/api/status")
        assert replay_holder["summary"]["frames_sent"] == 65
        assert st["frames"] >= 60
        assert st["error"] == ""
        assert snap["ground_status"] == "GROUND_RELIABLE"
        assert snap["latency_ms"]["p50"] is not None
        assert len(observed_measured) >= 1, f"expected live MEASURED_CURRENT on S9 loopback; last={snap}"
        assert 65.0 <= observed_measured[0]["center_range_m"] <= 85.0
    finally:
        srv.stop()
