"""Render a 10 Hz MP4 of the v4 single-line marks plus raw sector returns."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]
from backend import decoder  # noqa: E402
import rope_live_track_20261116 as rt  # noqa: E402

matplotlib.rcParams["font.family"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

MARKS = ROOT / "Plan/evidence/thin-wire/20261116-single-line-marks-v1/marks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-tracking-html"
ASSETS = OUT / "assets"
FRAME_DIR = OUT / "_frames"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
    bg = rt.read_road(paths[0], decoder.scan_pcap(paths[0]), range(0, 300, 2))
    tree = cKDTree(bg)
    path = paths[8]
    scan = decoder.scan_pcap(path)
    payload = json.loads(MARKS.read_text(encoding="utf8"))
    session = next(s for s in payload["sessions"] if s["session"].endswith("跑动"))
    recs = {int(r["frame"]): r for r in session["records"]}

    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=120)
    with path.open("rb") as f:
        for frame in range(session["frames"]):
            if not scan.frames[frame]["complete"]:
                continue
            xyz = decoder.decode_frame(path, scan.frames[frame], 1, source=f)[:, :3]
            pts = xyz[rt.sector_mask(xyz)]
            if len(pts):
                d, _ = tree.query(pts, workers=-1)
                pts = pts[d > 0.25]
            ax.clear()
            ax.set_facecolor("#0b1417")
            fig.patch.set_facecolor("#0b1417")
            ax.scatter(pts[:, 0], pts[:, 1], s=3.2, c="#8aa8a1", alpha=.52,
                       linewidths=0, rasterized=True)
            rec = recs.get(frame, {})
            track = rec["tracks"][0] if rec.get("tracks") else None
            if track:
                corners = np.asarray(track["box_corners"], float)
                hull = ConvexHull(corners[:, :2])
                colour = "#67dfb2" if track["evidence_role"] == "MEASURED_CURRENT" else "#f0b35b"
                ax.add_patch(Polygon(corners[hull.vertices, :2], closed=True, fill=False,
                                     ec=colour, lw=2.2))
                ax.plot(track["centre_m"][0], track["centre_m"][1], "o", ms=3.4, c=colour)
                ax.text(.02, .955,
                        f"{frame/10:5.1f} s   {track['nearest_distance_m']:4.1f} m",
                        transform=ax.transAxes, color="#e8f2ed", fontsize=11,
                        family="Microsoft YaHei", va="top")
                ax.text(.02, .885,
                        f"{track['state']}   {track['evidence_role']}",
                        transform=ax.transAxes, color=colour, fontsize=8.5,
                        family="Microsoft YaHei", va="top")
            else:
                ax.text(.02, .955, f"{frame/10:5.1f} s   WAIT LOCK",
                        transform=ax.transAxes, color="#e8f2ed", fontsize=11,
                        family="Microsoft YaHei", va="top")
            ax.set_xlim(20, 86); ax.set_ylim(-30, -2)
            ax.set_aspect("equal")
            ax.set_xlabel("X / m", color="#9eb7b0", fontsize=8)
            ax.set_ylabel("Y / m", color="#9eb7b0", fontsize=8)
            ax.tick_params(colors="#65827b", labelsize=7)
            ax.grid(color="#233b36", lw=.5, alpha=.55)
            for spine in ax.spines.values():
                spine.set_color("#233b36")
            fig.tight_layout(pad=.4)
            fig.savefig(FRAME_DIR / f"{frame:04d}.png", facecolor=fig.get_facecolor())
            if frame == 250:
                shutil.copyfile(FRAME_DIR / f"{frame:04d}.png", ASSETS / "poster.png")
            if frame % 50 == 0:
                print("frame", frame, flush=True)
    plt.close(fig)
    mp4 = ASSETS / "tracking.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", "10", "-i", str(FRAME_DIR / "%04d.png"),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)
    ], check=True)
    print("wrote", mp4, mp4.stat().st_size)
    shutil.rmtree(FRAME_DIR)


if __name__ == "__main__":
    main()
