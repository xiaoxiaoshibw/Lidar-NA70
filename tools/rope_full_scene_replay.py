"""Export the moving-rope recording as a self-contained, leveled full-scene replay."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
from backend import decoder
from backend.rope_demo import select_causal_row


def main():
    evidence = ROOT / "Plan/evidence/thin-wire"
    path, = (ROOT / "radar_capture_data/20261116").glob("*跑动/raw/lidar.pcap")
    scan = decoder.scan_pcap(path)
    ground = json.loads((ROOT / "web/frontend/src/wire/rope-ground-display-20261116.json").read_text(encoding="utf8"))
    n = np.array(ground["normal"])
    n /= np.linalg.norm(n)
    v = np.cross(n, [0, 0, 1])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rot = np.eye(3) + k + k @ k / (1 + n[2])
    assert np.allclose(rot @ n, [0, 0, 1]) and np.allclose(rot.T @ rot, np.eye(3))
    tracks = json.loads((evidence / "20261117-window-demo-v1/f05/tracks.json").read_text(encoding="utf8"))
    session, = [s for s in tracks["sessions"] if s["session"] == path.parent.parent.name]
    old = (evidence / "20261118-holder-shape/持线人与绳形候选回放.html").read_text(encoding="utf8")
    rows, _ = json.JSONDecoder().raw_decode(old.split("const rows=", 1)[1])
    holders = {r["frame"]: r for r in rows}
    frames = []
    extent = 0
    with path.open("rb") as stream:
        for i, frame in enumerate(scan.frames):
            xyz = decoder.decode_frame(path, frame, 1, source=stream)[:, :3]
            valid = np.isfinite(xyz).all(axis=1) & xyz.any(axis=1)
            cloud = np.ascontiguousarray(xyz[valid] @ rot.T, dtype="<f4")
            if len(cloud):
                extent = max(extent, float(np.linalg.norm(cloud, axis=1).max()))
            track = select_causal_row(session["track_rows"], i, update_step=tracks["params"]["update_step"])
            item = dict(t=frame["capture_time"]-scan.frames[0]["capture_time"], complete=frame["complete"],
                        count=len(cloud), xyz=base64.b64encode(cloud).decode(), status=track["status"])
            if "endpoints_m" in track:
                item["ends"] = (np.array(track["endpoints_m"]) @ rot.T).tolist()
                row = holders.get(track["source_frame"])
                if row and "ends" in row:
                    item["holders"] = [[label,(np.array(p) @ rot.T).tolist()] for label,p in zip(row["ids"],row["holders"]) if p]
                    item["nodes"] = [(np.array(p) @ rot.T).tolist() for p in row["nodes"] if p]
                    item["source"] = row["frame"]
                forecast = track.get("forecast")
                if forecast:
                    item["next"] = (np.array(forecast["endpoints_m"]) @ rot.T).tolist()
                    item["target"] = forecast["target_frame"]
            frames.append(item)
    out = evidence / "20261118-full-scene/配平全场点云与警戒线预测.html"
    out.parent.mkdir(exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    out.write_text(template.replace("__EXTENT__", str(extent)).replace("__DATA__",json.dumps(frames,separators=(",",":"))),encoding="utf8")
    print(len(frames),sum(r["count"] for r in frames),extent, out.stat().st_size)
    for i in [25, 100, 355]:
        print(i, sum(r["count"] for r in frames[i-4:i+1]), frames[i]["status"],frames[i].get("target"))


if __name__ == "__main__":
    main()

