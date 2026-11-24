"""Render the Chinese evidence figures for the 2026-11-16 rope tracking study."""
from __future__ import annotations

import json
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

TRACK = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v3/tracks.json"
LADDER = ROOT / "Plan/evidence/thin-wire/20261116-distance-ladder-v1/metrics.json"
STACK = ROOT / "Plan/evidence/thin-wire/20261116-stack-short-v1"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-rope-tracking-report"
OUT.mkdir(parents=True, exist_ok=True)

paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
scans = [decoder.scan_pcap(p) for p in paths]
bg = rt.read_road(paths[0], scans[0], range(0, 300, 2))
tree = cKDTree(bg)
data = json.loads(TRACK.read_text(encoding="utf8"))
sessions = {s["session"]: s for s in data["sessions"]}


def decode_window(session_name, frame, window):
    number = next(i for i, p in enumerate(paths) if p.parent.parent.name == session_name)
    path, scan = paths[number], scans[number]
    parts = []
    with path.open("rb") as f:
        for i in range(max(0, frame - window + 1), frame + 1):
            if i >= len(scan.frames) or not scan.frames[i]["complete"]:
                continue
            xyz = decoder.decode_frame(path, scan.frames[i], 1, source=f)[:, :3]
            xyz = xyz[rt.sector_mask(xyz)]
            if len(xyz):
                d, _ = tree.query(xyz, workers=-1)
                xyz = xyz[d > 0.25]
            parts.append(xyz)
    return np.concatenate(parts) if parts else np.empty((0, 3))


# 1. Stacking ladder (session 8, farthest).
z = np.load(STACK / "session8-short-stack-points.npz")
frame = z["frame"]; along = z["along"]; lateral = z["lateral"]
ladder = (1, 5, 10, 20, 30, 50)
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, sharey=True)
for ax, n in zip(axs.ravel(), ladder):
    sel = frame >= frame.max() - n + 1
    ax.scatter(along[sel], lateral[sel], s=3, c=frame[sel], cmap="viridis", alpha=.65, rasterized=True)
    ax.axhline(0, c="tab:red", lw=.6)
    ax.set_title(f"{n} 帧（{n/10:.1f} s）", fontsize=10)
    ax.set_xlabel("沿绳方向 / m"); ax.set_ylabel("横向偏移 / m")
    ax.set_ylim(-1, 1); ax.grid(alpha=.2)
fig.suptitle("第 8 段最远绳线（约 82 m）叠加帧数阶梯", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "01-最远绳索叠加帧数.png", dpi=180)

# 2. Effective returns per frame and acquisition length vs range.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
dist = json.loads(LADDER.read_text(encoding="utf8"))
ranges, ppf, needs = [], [], []
for rec in dist["sessions"]:
    name = paths[rec["session"] - 1].parent.parent.name
    sess = sessions[name]
    tr = [r for r in sess["track_rows"] if r["status"] == "TRACKING"]
    if not tr:
        continue
    ranges.append(float(np.median([r["range_m"] for r in tr])))
    ppf.append(float(np.median([r["points"] / r["window_frames"] for r in tr])))
    needs.append(rec["first_continuous_frames"])
ranges, ppf = np.array(ranges), np.array(ppf)
fit = np.polyfit(np.log(ranges), np.log(ppf), 1)
xx = np.linspace(ranges.min(), ranges.max(), 100)
ax1.plot(ranges, ppf, "o", c="tab:blue", label="实测（各段中位）")
ax1.plot(xx, np.exp(fit[1]) * xx ** fit[0], "--", c="tab:red",
         label=f"拟合 ≈ {np.exp(fit[1]):.0f}/r^{abs(fit[0]):.2f}")
for x, y, rec in zip(ranges, ppf, dist["sessions"]):
    ax1.annotate(f"s{rec['session']}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax1.set_xlabel("绳中心距 / m"); ax1.set_ylabel("每帧有效回波数")
ax1.set_title("绳线有效回波随距离衰减")
ax1.grid(alpha=.2); ax1.legend(fontsize=8)
ax2.plot(ranges, needs, "o-", c="tab:orange")
ax2.set_xlabel("绳中心距 / m"); ax2.set_ylabel("贯通所需帧数")
ax2.set_title("贯通整条线所需叠加帧数（经验阶梯）")
ax2.grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT / "02-距离回波与帧数.png", dpi=180)

# 3. Static snapshots with live boxes.
snapshots = [("20261116-141532-867600", 30.7), ("20261116-141715-133500", 47.8),
             ("20261116-142041-444200", 82.0)]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, (name, label) in zip(axs, snapshots):
    sess = sessions[name]
    candidates = [r for r in sess["track_rows"] if "centre_m" in r and r["frame"] >= 100]
    row = max(candidates, key=lambda r: r["span_m"])
    centre = np.array(row["centre_m"])
    pts = decode_window(name, row["frame"], row["window_frames"])
    if len(pts):
        along = (pts - centre) @ rt.DIRECTION
        lateral = (pts - centre) @ rt.RADIAL
        ax.scatter(along, lateral, s=2, c="0.55", alpha=.5, label="有效回波")
    corners = np.array(row["box_corners"]) - centre
    proj = np.column_stack((corners @ rt.DIRECTION, corners @ rt.RADIAL))
    hull = ConvexHull(proj)
    ax.add_patch(Polygon(proj[hull.vertices], closed=True, fill=False, ec="tab:red", lw=1.6))
    ax.set_title(f"距离 {label:.0f} m  框长 {row['span_m']:.1f} m")
    ax.set_xlabel("沿绳方向 / m"); ax.set_ylabel("横向偏移 / m")
    ax.set_xlim(-6, 6); ax.set_ylim(-1.2, 1.2); ax.grid(alpha=.2)
fig.suptitle("固定 ROI 实时跟踪：近距离 / 中距离 / 最远距离", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "03-实时跟踪框.png", dpi=180)

# 4. Running session boxes in BEV.
run_name = next(name for name in sessions if name.endswith("跑动"))
rows = [r for r in sessions[run_name]["track_rows"] if "box_corners" in r]
picked = [min(rows, key=lambda r: abs(r["frame"] - f)) for f in range(15, 466, 50)]
fig, ax = plt.subplots(figsize=(7.2, 7.2))
cmap = plt.get_cmap("viridis")
for k, row in enumerate(picked):
    corners = np.array(row["box_corners"])
    hull = ConvexHull(corners[:, :2])
    ax.add_patch(Polygon(corners[hull.vertices, :2], closed=True, fill=False,
                         ec=cmap(k / max(1, len(picked) - 1)), lw=1.4))
    ax.plot(np.mean(corners[:, 0]), np.mean(corners[:, 1]), "o", ms=3,
            color=cmap(k / max(1, len(picked) - 1)))
    ax.annotate(f"{row['range_m']:.0f} m", (np.mean(corners[:, 0]), np.mean(corners[:, 1])),
                textcoords="offset points", xytext=(3, 3), fontsize=8)
ax.set_aspect("equal"); ax.grid(alpha=.2)
ax.set_xlabel("X / m"); ax.set_ylabel("Y / m")
ax.set_title("跑动段：跟踪框由约 82 m 向约 34 m 连续移动")
fig.tight_layout(); fig.savefig(OUT / "04-跑动跟踪轨迹.png", dpi=180)

# 5. Range vs time for all sessions.
fig, ax = plt.subplots(figsize=(9, 4.6))
for idx, (name, sess) in enumerate(sessions.items(), 1):
    rows = [r for r in sess["track_rows"] if "range_m" in r]
    if not rows:
        continue
    med = float(np.median([r["range_m"] for r in rows]))
    label = "第9段 跑动" if name.endswith("跑动") else f"第{idx}段 {med:.0f} m"
    ax.plot([r["frame"] / 10 for r in rows], [r["range_m"] for r in rows], lw=1.1, label=label)
ax.set_xlabel("时间 / s"); ax.set_ylabel("绳中心距 / m")
ax.set_title("九段数据实时跟踪距离曲线")
ax.grid(alpha=.2); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "05-距离时间曲线.png", dpi=180)
print("figures written to", OUT)
