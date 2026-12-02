"""Local-only NA70 live UDP 2368 point-cloud & prior-free wire tracking server.

Dual-thread architecture:
  1. UDP receiver thread: receives 1410-byte NA70 packets, builds 100-packet
     frames via the sole formal `na70_core.geometry.points_from_codes`, writes
     raw XYZI bytes into a bounded 30-frame ring buffer and enqueues XYZ into a
     bounded tracker queue.
  2. Tracker worker thread: consumes frames strictly causally through the exact
     same `na70_core.wire.PlaygroundWireEngine` used by offline A/B evaluation
     and WebUI `/wire/`.

Security: HTTP binds strictly to `127.0.0.1`; UDP defaults to `127.0.0.1` for
local loopback testing (use `--udp-host 0.0.0.0` explicitly on a dedicated
Jetson sensor interface behind SSH tunneling).
"""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
if str(REPO_ROOT / "packages/na70_core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packages/na70_core"))
if str(REPO_ROOT / "web") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "web"))

from na70_core.geometry import points_from_codes  # noqa: E402
from na70_core.wire import (  # noqa: E402
    AVOIDANCE_READINESS_LABEL,
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_NO_TARGET,
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    load_airborne_wire_config,
    load_playground_wire_config,
)


def _resolve_static_asset(filename: str) -> Path | None:
    local = ROOT / filename
    if local.is_file():
        return local
    three_root = REPO_ROOT / "web/frontend/node_modules/three"
    fallbacks = {
        "three.module.js": three_root / "build/three.module.js",
        "three.core.js": three_root / "build/three.core.js",
        "OrbitControls.js": three_root / "examples/jsm/controls/OrbitControls.js",
    }
    candidate = fallbacks.get(filename)
    if candidate is not None and candidate.is_file():
        return candidate
    return None


class LiveWireServer:
    """Manage dual-thread UDP ingestion, causal PlaygroundWireEngine, and localhost HTTP."""

    def __init__(
        self,
        *,
        udp_host: str = "127.0.0.1",
        udp_port: int = 2368,
        http_host: str = "127.0.0.1",
        http_port: int = 8795,
        bootstrap_frames: int | None = None,
        fixed_window_frames: int | None = None,
        update_step_frames: int | None = None,
        deskew_enabled: bool | None = None,
        seed_bg_pcap: Path | None = None,
        seed_bg_frames: int = 300,
        mode: str = "playground",
    ):
        if http_host not in ("127.0.0.1", "localhost"):
            raise ValueError("HTTP server must bind strictly to 127.0.0.1 / localhost")
        mode_norm = str(mode or "playground").strip().lower()
        if mode_norm not in ("playground", "airborne"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'playground' or 'airborne'")
        self.mode = mode_norm
        self.udp_host = udp_host
        self.udp_port = int(udp_port)
        self.http_host = http_host
        self.http_port = int(http_port)

        overrides: dict = {}
        if bootstrap_frames is not None:
            overrides["background"] = {"bootstrap_frames": int(bootstrap_frames)}
        if update_step_frames is not None:
            overrides["window"] = {"update_step_frames": int(update_step_frames)}
        if deskew_enabled is not None:
            overrides["deskew"] = {"enabled": bool(deskew_enabled)}
        if self.mode == "airborne":
            self.cfg = load_airborne_wire_config(overrides=overrides or None)
        else:
            self.cfg = load_playground_wire_config(overrides=overrides or None)
        self.engine = PlaygroundWireEngine(self.cfg, fixed_window_frames=fixed_window_frames)
        if self.mode == "airborne":
            self.engine.seed_open_air_background()

        self.lock = threading.Lock()
        self.tracker_lock = threading.Lock()
        self._stop = threading.Event()
        self._frame_event = threading.Event()

        self.display_frames: deque[bytes] = deque(maxlen=30)
        self._track_queue: deque[tuple[int, float, float, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=20)
        self._proc_ms_hist: deque[float] = deque(maxlen=200)
        self._e2e_ms_hist: deque[float] = deque(maxlen=200)

        self.state: dict = {
            "packets": 0,
            "frames": 0,
            "buffered_frames": 0,
            "last_packet": None,
            "points": 0,
            "error": "",
            "pitch_offset": 0.0,
            "yaw_offset": 0.0,
            "udp_bind": f"{self.udp_host}:{self.udp_port}",
            "mode": self.mode,
            "mode_label": (
                "AIRBORNE_UDP_LOOPBACK_DIAGNOSTIC"
                if self.mode == "airborne"
                else "WINDOWS_UDP_LOOPBACK_DIAGNOSTIC"
            ),
            "readiness_label": AVOIDANCE_READINESS_LABEL if self.mode == "airborne" else "DEVELOPMENT_DIAGNOSTIC",
        }
        self.tracker_snapshot: dict = {
            "mode": self.mode,
            "mode_label": self.state["mode_label"],
            "readiness_label": self.state["readiness_label"],
            "identity_status": "NOT_EVALUATED",
            "config_sha256": self.engine.config_sha256,
            "status": PLAYGROUND_STATUS_NO_TARGET if self.mode == "airborne" else PLAYGROUND_STATUS_BOOTSTRAP,
            "transition": "OPEN_AIR_READY" if self.mode == "airborne" else "WAITING_FOR_STREAM",
            "evidence_role": "UNKNOWN",
            "is_causal": True,
            "background_ready": self.engine.background.ready,
            "bootstrap_frames_observed": 0,
            "bootstrap_frames_target": self.cfg.background.bootstrap_frames,
            "ground_status": self.engine.ground_model.status,
            "frames_processed": 0,
            "dropped_queue_frames": 0,
            "deskew_enabled": bool(self.cfg.deskew.enabled),
            "deskew_applied": False,
            "deskew_speed_perp_mps": None,
            "deskew_window_frames": 0,
            "deskew_fallback_reason": "OPEN_AIR_READY" if self.mode == "airborne" else "BOOTSTRAP",
            "window_frames_requested": 0,
            "window_frames_actual": 0,
            "window_policy_reason": "OPEN_AIR_READY" if self.mode == "airborne" else "BOOTSTRAP",
            "scene_objects_enabled": bool(self.cfg.semantics.scene_objects_enabled),
            "moving_objects_count": 0,
            "moving_object_summary": None,
            "ground_level_rotation": None,
            "avoidance_advisory": None,
            "system_health": None,
            "intra_frame_ego_deskew_applied": False,
            "intra_frame_ego_status": None,
            "latest": None,
            "latency_ms": {"p50": None, "p95": None, "p99": None, "e2e_p50": None, "e2e_p95": None},
        }
        self._frames_processed = 0
        self._dropped_queue_frames = 0
        self._frame_seq = 0
        self._udp_sock: socket.socket | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._recv_thread: threading.Thread | None = None
        self._track_thread: threading.Thread | None = None
        self._http_thread: threading.Thread | None = None
        self.actual_udp_port: int = self.udp_port
        self.actual_http_port: int = self.http_port

        if seed_bg_pcap is not None and self.mode != "airborne":
            self._seed_background_from_pcap(Path(seed_bg_pcap), max_frames=seed_bg_frames)

    def _seed_background_from_pcap(self, pcap_path: Path, max_frames: int = 300) -> None:
        from backend import decoder
        scan = decoder.scan_pcap(pcap_path)
        bg = []
        with pcap_path.open("rb") as fh:
            for i in range(min(max_frames, len(scan.frames))):
                if scan.frames[i]["complete"]:
                    bg.append(decoder.decode_frame(pcap_path, scan.frames[i], 1, source=fh)[:, :3])
        with self.tracker_lock:
            info = self.engine.seed_external_background(bg)
            self.tracker_snapshot.update({
                "background_ready": True,
                "bootstrap_frames_observed": info["bootstrap_frames"],
                "ground_status": info["ground"]["status"],
                "transition": "EXTERNAL_BG_SEEDED",
            })

    def reset_background(self) -> dict:
        """Reset online background & tracker so the next opening frames self-bootstrap (or re-seed open air)."""
        with self.tracker_lock:
            self.engine.reset()
            if self.mode == "airborne":
                self.engine.seed_open_air_background()
            self._track_queue.clear()
            self._proc_ms_hist.clear()
            self._e2e_ms_hist.clear()
            self._frames_processed = 0
            self._dropped_queue_frames = 0
            self.tracker_snapshot.update({
                "status": PLAYGROUND_STATUS_NO_TARGET if self.mode == "airborne" else PLAYGROUND_STATUS_BOOTSTRAP,
                "transition": "OPEN_AIR_RESET" if self.mode == "airborne" else "RESET_BOOTSTRAP",
                "evidence_role": "UNKNOWN",
                "background_ready": self.engine.background.ready,
                "bootstrap_frames_observed": 0,
                "ground_status": self.engine.ground_model.status,
                "frames_processed": 0,
                "dropped_queue_frames": 0,
                "deskew_enabled": bool(self.cfg.deskew.enabled),
                "deskew_applied": False,
                "deskew_speed_perp_mps": None,
                "deskew_window_frames": 0,
                "deskew_fallback_reason": "OPEN_AIR_RESET" if self.mode == "airborne" else "BOOTSTRAP",
                "window_frames_requested": 0,
                "window_frames_actual": 0,
                "window_policy_reason": "OPEN_AIR_RESET" if self.mode == "airborne" else "BOOTSTRAP",
                "moving_objects_count": 0,
                "moving_object_summary": None,
                "ground_level_rotation": None,
                "avoidance_advisory": None,
                "system_health": None,
                "intra_frame_ego_deskew_applied": False,
                "intra_frame_ego_status": None,
                "latest": None,
                "latency_ms": {"p50": None, "p95": None, "p99": None, "e2e_p50": None, "e2e_p95": None},
            })
            return dict(self.tracker_snapshot)

    def _receive_loop(self) -> None:
        batch: list[bytes] = []
        batch_times: list[float] = []
        pitch = yaw = 0.0
        last_arrival = None
        assert self._udp_sock is not None
        try:
            while not self._stop.is_set():
                try:
                    data, _ = self._udp_sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                if len(data) != 1410:
                    continue
                now = time.perf_counter()
                if last_arrival is not None and now - last_arrival > 1.5:
                    batch.clear()
                    batch_times.clear()
                    with self.lock:
                        self.display_frames.clear()
                        self.state["buffered_frames"] = 0
                last_arrival = now
                factory = int.from_bytes(data[1408:1410], "little")
                if factory >> 12 == 1:
                    pitch = float(np.float32((factory & 4095) - 2048) * np.float32(0.01))
                elif factory >> 12 == 2:
                    yaw = float(np.float32((factory & 4095) - 2048) * np.float32(0.01))
                batch.append(data[:1400])
                batch_times.append(now)
                with self.lock:
                    self.state["packets"] += 1
                    self.state["last_packet"] = time.time()
                if len(batch) < 100:
                    continue

                raw = np.frombuffer(b"".join(batch), dtype=np.uint8).reshape(-1, 7)
                codes = np.empty((len(raw), 4), dtype=np.uint16)
                for i in range(3):
                    codes[:, i] = (raw[:, 2 * i].astype(np.uint16) << 8) | raw[:, 2 * i + 1]
                codes[:, 3] = raw[:, 6]
                all_offsets = compute_packet_time_offsets(
                    len(raw),
                    packet_capture_times=batch_times,
                    nominal_frame_dt_s=1.0 / max(self.cfg.window.nominal_fps, 1e-6),
                )
                valid_mask = codes[:, 0] != 0
                codes = codes[valid_mask]
                pt_offsets = all_offsets[valid_mask]
                points = points_from_codes(codes, pitch, yaw)
                xyz = np.ascontiguousarray(points[:, :3], dtype=np.float64)
                intensity = np.ascontiguousarray(points[:, 3], dtype=np.float32) if points.shape[1] >= 4 else np.empty((0,), dtype=np.float32)
                frame_mono = time.perf_counter()
                with self.lock:
                    self._frame_seq += 1
                    seq = self._frame_seq
                    self.display_frames.append(points.tobytes())
                    self.state.update(
                        frames=self.state["frames"] + 1,
                        buffered_frames=len(self.display_frames),
                        points=len(points),
                        pitch_offset=pitch,
                        yaw_offset=yaw,
                    )
                    if len(self._track_queue) == self._track_queue.maxlen:
                        self._dropped_queue_frames += 1
                    self._track_queue.append((seq, seq / self.cfg.window.nominal_fps, frame_mono, xyz, intensity, pt_offsets))
                self._frame_event.set()
                batch.clear()
                batch_times.clear()
        except Exception as exc:
            with self.lock:
                self.state["error"] = str(exc)

    def _track_loop(self) -> None:
        while not self._stop.is_set():
            self._frame_event.wait(timeout=0.1)
            self._frame_event.clear()
            while not self._stop.is_set():
                with self.lock:
                    if not self._track_queue:
                        break
                    seq, t_s, arrival_mono, xyz, intensity, pt_offsets = self._track_queue.popleft()
                    dropped = self._dropped_queue_frames
                with self.tracker_lock:
                    row = self.engine.ingest_frame(
                        seq,
                        t_s,
                        xyz,
                        intensity=intensity if len(intensity) == len(xyz) else None,
                        point_time_offsets_s=pt_offsets,
                    )
                    self._frames_processed += 1
                    if row is not None:
                        proc_ms = float(row.get("processing_ms", 0.0))
                        e2e_ms = (time.perf_counter() - arrival_mono) * 1000.0
                        self._proc_ms_hist.append(proc_ms)
                        self._e2e_ms_hist.append(e2e_ms)
                        p_arr = np.asarray(self._proc_ms_hist, dtype=np.float64)
                        e_arr = np.asarray(self._e2e_ms_hist, dtype=np.float64)
                        gm = self.engine.ground_model
                        lvl_rot = (
                            [list(row_r) for row_r in gm.level_rotation]
                            if getattr(gm, "level_rotation", None) is not None
                            else None
                        )
                        mov_objs = row.get("moving_objects") or []
                        self.tracker_snapshot.update({
                            "status": row["status"],
                            "transition": row.get("transition"),
                            "evidence_role": row.get("evidence_role", "UNKNOWN"),
                            "background_ready": self.engine.background.ready,
                            "bootstrap_frames_observed": self.engine.background.bootstrap_frames_observed,
                            "ground_status": gm.status,
                            "ground_normal": list(gm.normal) if gm.normal else None,
                            "ground_level_rotation": lvl_rot,
                            "frames_processed": self._frames_processed,
                            "dropped_queue_frames": dropped,
                            "deskew_enabled": bool(self.cfg.deskew.enabled),
                            "deskew_applied": bool(row.get("deskew_applied", False)),
                            "deskew_velocity_refined": bool(row.get("deskew_velocity_refined", False)),
                            "active_track_count": int(row.get("active_track_count", 0) or 0),
                            "packet_time_enabled": bool(self.cfg.deskew.packet_time_enabled),
                            "use_kalman_filter": bool(self.cfg.tracking.use_kalman_filter),
                            "ego_motion_status": row.get("ego_motion_status"),
                            "sag_amplitude_m": row.get("sag_amplitude_m"),
                            "track_confidence": row.get("track_confidence"),
                            "length_confidence": row.get("length_confidence"),
                            "locked_length_m": row.get("locked_length_m"),
                            "raw_observed_span_m": row.get("raw_observed_span_m"),
                            "length_change_diagnosis": row.get("length_change_diagnosis"),
                            "length_constrained": bool(row.get("length_constrained", False)),
                            "length_radar_dropout_likely": bool(row.get("length_radar_dropout_likely", False)),
                            "deskew_speed_perp_mps": row.get("deskew_speed_perp_mps"),
                            "deskew_window_frames": int(row.get("deskew_window_frames", 0) or 0),
                            "deskew_fallback_reason": row.get("deskew_fallback_reason"),
                            "window_frames_requested": int(row.get("window_frames_requested", 0) or 0),
                            "window_frames_actual": int(row.get("window_frames_actual", 0) or 0),
                            "window_policy_reason": row.get("window_policy_reason"),
                            "scene_objects_enabled": bool(self.cfg.semantics.scene_objects_enabled),
                            "moving_objects_count": int(len(mov_objs)),
                            "moving_object_summary": row.get("moving_object_summary"),
                            "avoidance_advisory": row.get("avoidance_advisory"),
                            "system_health": row.get("system_health"),
                            "intra_frame_ego_deskew_applied": bool(row.get("intra_frame_ego_deskew_applied", False)),
                            "intra_frame_ego_status": row.get("intra_frame_ego_status"),
                            "latest": row,
                            "e2e_latency_ms": round(e2e_ms, 2),
                            "latency_ms": {
                                "p50": round(float(np.median(p_arr)), 2),
                                "p95": round(float(np.quantile(p_arr, 0.95)), 2),
                                "p99": round(float(np.quantile(p_arr, 0.99)), 2),
                                "e2e_p50": round(float(np.median(e_arr)), 2),
                                "e2e_p95": round(float(np.quantile(e_arr, 0.95)), 2),
                            },
                        })
                    else:
                        self.tracker_snapshot.update({
                            "background_ready": self.engine.background.ready,
                            "bootstrap_frames_observed": self.engine.background.bootstrap_frames_observed,
                            "ground_status": self.engine.ground_model.status,
                            "frames_processed": self._frames_processed,
                            "dropped_queue_frames": dropped,
                        })

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _send(self, code: int, body: bytes, content_type: str):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                url = urlsplit(self.path)
                if url.path == "/api/tracker/reset":
                    snap = srv.reset_background()
                    self._send(200, json.dumps(snap, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                self.send_error(404)

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/api/status":
                    with srv.lock:
                        snapshot = dict(srv.state)
                    snapshot["age_seconds"] = (
                        None if snapshot["last_packet"] is None else max(0.0, time.time() - snapshot["last_packet"])
                    )
                    self._send(200, json.dumps(snapshot, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if url.path == "/api/tracker":
                    with srv.tracker_lock:
                        snap = dict(srv.tracker_snapshot)
                    self._send(200, json.dumps(snap, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if url.path == "/api/frame":
                    try:
                        count = int(parse_qs(url.query).get("frames", ["1"])[0])
                        if not 1 <= count <= 30:
                            raise ValueError()
                    except ValueError:
                        self.send_error(400, "frames must be an integer from 1 to 30")
                        return
                    with srv.lock:
                        body = b"".join(list(srv.display_frames)[-count:])
                    self._send(200, body, "application/octet-stream")
                    return

                if url.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                files = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/three.module.js": ("three.module.js", "text/javascript"),
                    "/three.core.js": ("three.core.js", "text/javascript"),
                    "/OrbitControls.js": ("OrbitControls.js", "text/javascript"),
                }
                if url.path not in files:
                    self.send_error(404)
                    return
                filename, content_type = files[url.path]
                asset = _resolve_static_asset(filename)
                if asset is None:
                    self.send_error(404, f"Missing static asset {filename}")
                    return
                self._send(200, asset.read_bytes(), content_type)

        return Handler

    def start(self) -> None:
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.settimeout(0.2)
        sock.bind((self.udp_host, self.udp_port))
        self._udp_sock = sock
        self.actual_udp_port = int(sock.getsockname()[1])
        with self.lock:
            self.state["udp_bind"] = f"{self.udp_host}:{self.actual_udp_port}"

        self._httpd = ThreadingHTTPServer((self.http_host, self.http_port), self._make_handler())
        self.actual_http_port = int(self._httpd.server_address[1])

        self._recv_thread = threading.Thread(target=self._receive_loop, daemon=True, name="na70-udp-recv")
        self._track_thread = threading.Thread(target=self._track_loop, daemon=True, name="na70-wire-track")
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="na70-live-http")
        self._recv_thread.start()
        self._track_thread.start()
        self._http_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._frame_event.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None
        for t in (self._recv_thread, self._track_thread, self._http_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="NA70 local-only live UDP 2368 wire viewer & tracker")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=2368)
    ap.add_argument("--http-host", default="127.0.0.1")
    ap.add_argument("--http-port", type=int, default=8795)
    ap.add_argument("--bootstrap-frames", type=int, default=None)
    ap.add_argument("--fixed-window", type=int, default=None)
    ap.add_argument("--update-step", type=int, default=None, help="Update interval in frames (5=2Hz default, 2=5Hz)")
    ap.add_argument("--deskew", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--seed-bg-pcap", type=Path, default=None, help="Optional empty-field PCAP to pre-seed background")
    ap.add_argument("--seed-bg-frames", type=int, default=300)
    ap.add_argument(
        "--mode",
        choices=("playground", "airborne"),
        default="playground",
        help="Runtime preset: 'playground' (default ground v9) or 'airborne' (open-air 200 m+ avoidance)",
    )
    args = ap.parse_args()

    srv = LiveWireServer(
        udp_host=args.udp_host,
        udp_port=args.udp_port,
        http_host=args.http_host,
        http_port=args.http_port,
        bootstrap_frames=args.bootstrap_frames,
        fixed_window_frames=args.fixed_window,
        update_step_frames=args.update_step,
        deskew_enabled=args.deskew,
        seed_bg_pcap=args.seed_bg_pcap,
        seed_bg_frames=args.seed_bg_frames,
        mode=args.mode,
    )
    srv.start()
    print(
        f"NA70 Live Wire Server listening HTTP=http://{srv.http_host}:{srv.actual_http_port}/ "
        f"UDP={srv.udp_host}:{srv.actual_udp_port} mode={srv.mode} (config={srv.engine.config_sha256[:12]})",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
