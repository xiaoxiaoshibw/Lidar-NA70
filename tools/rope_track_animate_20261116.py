"""Animate the causal rope track for the running session (2026-11-16)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]
from backend import decoder  # noqa: E402
import rope_live_track_20261116 as rt  # noqa: E402

matplotlib.rcParams["font.family"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

TRACK = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v4/tracks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v4/06-跑动实时跟踪.gif"

paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
bg = rt.read_road(paths[0], decoder.scan_pcap(paths[0]), range(0, 300, 2))
tree = cKDTree(bg)
data = json.loads(TRACK.read_text(encoding="utf8"))
sess = next(s for s in data["sessions"] if s["session"].endswith("跑动"))
rows = [r for r in sess["track_rows"] if "box_corners" in r]
path = paths[8]
scan = decoder.scan_pcap(path)
frames = {}
with path.open("rb") as f:
    for i in range(len(scan.frames)):
        if not scan.frames[i]["complete"]:
            continue
        xyz = decoder.decode_frame(path, scan.frames[i], 1, source=f)[:, :3]
        xyz = xyz[rt.sector_mask(xyz)]
        if len(xyz):
            d, _ = tree.query(xyz, workers=-1)
            xyz = xyz[d > 0.25]
        frames[i] = xyz

fig, ax = plt.subplots(figsize=(7.6, 5.2))
scatter = ax.scatter([], [], s=1.2, c="0.62", alpha=.55)
box = Polygon(np.zeros((4, 2)), closed=True, fc="tab:red", alpha=.16, ec="tab:red", lw=1.8)
ax.add_patch(box)
trail, = ax.plot([], [], c="tab:blue", lw=1.0, alpha=.6)
status = ax.text(.02, .04, "", transform=ax.transAxes, fontsize=9.5, va="bottom")
ax.set_xlim(20, 80); ax.set_ylim(-28, -5); ax.set_aspect("equal")
ax.set_xlabel("X / m"); ax.set_ylabel("Y / m")
ax.grid(alpha=.2)
ax.set_title("第 9 段跑动：0.5 s 因果更新、固定 ROI 跟踪框")


def get_points(row):
    parts = [frames[i] for i in range(max(0, row["frame"] - row["window_frames"] + 1), row["frame"] + 1) if i in frames]
    pts = np.concatenate(parts) if parts else np.empty((0, 3))
    if len(pts):
        c = np.array(row["centre_m"])
        s0, v0, t0 = c @ rt.RADIAL, c @ rt.VERTICAL, c @ rt.DIRECTION
        keep = (np.abs(pts @ rt.RADIAL - s0) < 2.0) & (np.abs(pts @ rt.VERTICAL - v0) < 0.8) \
            & (np.abs(pts @ rt.DIRECTION - t0) < row["span_m"] / 2 + 3.0)
        pts = pts[keep]
    if len(pts) > 2500:
        pts = pts[np.linspace(0, len(pts) - 1, 2500, dtype=int)]
    return pts


def update(k):
    row = rows[k]
    pts = get_points(row)
    scatter.set_offsets(pts[:, :2] if len(pts) else np.empty((0, 2)))
    corners = np.array(row["box_corners"])
    hull = ConvexHull(corners[:, :2])
    box.set_xy(corners[hull.vertices, :2])
    colour = "tab:green" if row["status"] in ("TRACKING", "ACQUIRED", "REACQUIRED", "SPARSE_FIT_HISTORY") else "tab:orange"
    box.set_edgecolor(colour); box.set_facecolor(colour)
    hist = [r for r in rows[:k + 1]]
    trail.set_data([r["centre_m"][0] for r in hist], [r["centre_m"][1] for r in hist])
    status.set_text(f"t = {row['frame']/10:4.1f} s   距离 {row['range_m']:4.1f} m   {row['status']}")
    return scatter, box, trail, status

ani = FuncAnimation(fig, update, frames=len(rows), interval=500, blit=False)
ani.save(OUT, writer=PillowWriter(fps=2), dpi=120)
print("wrote", OUT, "frames", len(rows))
