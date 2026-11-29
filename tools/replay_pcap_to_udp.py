"""Local loopback PCAP -> UDP 2368 NA70 packet replayer for real-time closed-loop testing.

Reuses `web/backend/decoder.py` as the sole formal PCAP parser. Streams exact
1410-byte NA70 UDP payloads to `127.0.0.1:2368` (configurable) at 1.0x capture
rate (or faster for stress tests).

Diagnostic label: WINDOWS_UDP_LOOPBACK_DIAGNOSTIC (not Jetson hardware acceptance).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]

from backend import decoder  # noqa: E402


def replay_pcap_udp(
    pcap_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 2368,
    rate: float = 1.0,
    start_frame: int = 0,
    max_frames: int | None = None,
    loop: bool = False,
    stop_event: threading.Event | None = None,
) -> dict:
    """Replay complete NA70 frames from a classic PCAP as 1410-byte UDP packets.

    Paces per-frame (every 100 packets = ~100 ms at 1x) with gentle intra-frame
    batch pacing so OS loopback UDP buffers never overflow.
    """
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("replay_pcap_to_udp only permits loopback targets (127.0.0.1 / localhost)")
    if rate <= 0:
        raise ValueError("rate must be positive")
    pcap_path = Path(pcap_path)
    scan = decoder.scan_pcap(pcap_path)
    frames = [f for f in scan.frames if f["complete"] and f["index"] >= start_frame]
    if max_frames is not None:
        frames = frames[: max(0, int(max_frames))]
    if not frames:
        return {"packets_sent": 0, "frames_sent": 0, "elapsed_s": 0.0, "effective_fps": 0.0}

    packets_sent = 0
    frames_sent = 0
    wall_start = time.perf_counter()

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, pcap_path.open("rb") as fh:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        while True:
            base_t = float(frames[0]["capture_time"])
            pass_start = time.perf_counter()
            for fmeta in frames:
                if stop_event is not None and stop_event.is_set():
                    break
                target_elapsed = max(0.0, (float(fmeta["capture_time"]) - base_t) / rate)
                now_elapsed = time.perf_counter() - pass_start
                wait_s = target_elapsed - now_elapsed
                if wait_s > 0.001:
                    if stop_event is not None:
                        if stop_event.wait(wait_s):
                            break
                    else:
                        time.sleep(wait_s)
                offsets = fmeta["offsets"]
                for k, off in enumerate(offsets):
                    fh.seek(int(off))
                    payload = fh.read(1410)
                    if len(payload) != 1410:
                        continue
                    sock.sendto(payload, (host, int(port)))
                    packets_sent += 1
                    # Yield briefly every 25 packets at high speed to avoid loopback drops.
                    if rate >= 4.0 and (k % 25 == 24):
                        time.sleep(0.0005)
                frames_sent += 1
            if not loop or (stop_event is not None and stop_event.is_set()):
                break

    elapsed_s = max(time.perf_counter() - wall_start, 1e-6)
    return {
        "pcap": str(pcap_path),
        "target": f"{host}:{port}",
        "rate": rate,
        "packets_sent": packets_sent,
        "frames_sent": frames_sent,
        "elapsed_s": round(elapsed_s, 3),
        "effective_fps": round(frames_sent / elapsed_s, 2),
        "label": "WINDOWS_UDP_LOOPBACK_DIAGNOSTIC",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay NA70 PCAP packets to local UDP 2368")
    ap.add_argument("pcap", type=Path, help="Path to classic NA70 .pcap file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2368)
    ap.add_argument("--rate", type=float, default=1.0, help="Replay speed multiplier (1.0 = real-time)")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()

    try:
        summary = replay_pcap_udp(
            args.pcap,
            host=args.host,
            port=args.port,
            rate=args.rate,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            loop=args.loop,
        )
    except KeyboardInterrupt:
        return 0
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
