"""Animate the 10 Hz multi-target marks for the running session."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import ConvexHull

matplotlib.rcParams["font.family"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
MARKS = ROOT / "Plan/evidence/thin-wire/20261116-wire-track-v1/marks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-wire-track-v1/10-10Hz持续标记.gif"


def main() -> None:
    data = json.loads(MARKS.read_text(encoding="utf8"))
    session = next(s for s in data["records"]["sessions"] if s["session"].endswith("跑动"))
    records = session["records"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    poly = Polygon(np.zeros((4, 2)), closed=True, fc="tab:green", alpha=.18,
                   ec="tab:green", lw=1.8)
    ax.add_patch(poly)
    trail, = ax.plot([], [], c="tab:blue", lw=1.0, alpha=.55)
    status = ax.text(.02, .04, "", transform=ax.transAxes, fontsize=9.5, va="bottom")
    ax.set_xlim(20, 80); ax.set_ylim(-28, -5); ax.set_aspect("equal")
    ax.set_xlabel("X / m"); ax.set_ylabel("Y / m"); ax.grid(alpha=.2)
    ax.set_title("第 9 段跑动：10 Hz 持续标记（同一航迹 ID；绿=实测，橙=预测）")

    def update(k):
        rec = records[k]
        tracks = rec["tracks"]
        if tracks:
            t = tracks[0]
            corners = np.asarray(t["box_corners"])[:, :2]
            poly.set_xy(corners[ConvexHull(corners).vertices])
            colour = "tab:green" if t["evidence_role"] == "MEASURED_CURRENT" else "tab:orange"
            poly.set_edgecolor(colour); poly.set_facecolor(colour)
            status.set_text(f"t={rec['time_s']:5.1f}s  {t['track_id']}  {t['state']}  "
                            f"{t['evidence_role']}  age={t['age_s']:.1f}s  "
                            f"距离={t['nearest_distance_m']:.1f}m")
        else:
            poly.set_xy(np.zeros((4, 2)))
            status.set_text(f"t={rec['time_s']:5.1f}s  无标记")
        hist = [r for r in records[:k + 1] if r["tracks"]]
        trail.set_data([r["tracks"][0]["point_on_line"][0] for r in hist],
                       [r["tracks"][0]["point_on_line"][1] for r in hist])
        return poly, trail, status

    ani = FuncAnimation(fig, update, frames=len(records), interval=100, blit=False)
    ani.save(OUT, writer=PillowWriter(fps=10), dpi=120)
    plt.close(fig)
    print("wrote", OUT, "frames", len(records))


if __name__ == "__main__":
    main()
