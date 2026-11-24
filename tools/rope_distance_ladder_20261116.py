"""Distance ladder: how many accumulated frames populate the rope axis per session.

DEVELOPMENT_DIAGNOSTIC.  Each session uses its own earlier guided 5-second fit;
the ladder itself only measures support along that axis, not blind detection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
from backend import decoder  # noqa: E402

LADDER = (1, 2, 3, 5, 8, 10, 15, 20, 30, 50)
SESSIONS = tuple(range(2, 9))
OUT = ROOT / "Plan/evidence/thin-wire/20261116-distance-ladder-v1"
OUT.mkdir(parents=True, exist_ok=False)

paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
rows = [json.loads(x) for x in (ROOT / "Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl").read_text(encoding="utf8").splitlines()]
records = []

for session in SESSIONS:
    path = paths[session - 1]
    scan = decoder.scan_pcap(path)
    fit = next(r["result"] for r in rows if r["session"] == session)
    A, B = np.array(fit["endpoints_m"])
    axis = B - A
    length = float(np.linalg.norm(axis))
    axis /= length
    lateral = np.cross(axis, [0, 0, 1]); lateral /= np.linalg.norm(lateral)
    vertical = np.cross(axis, lateral)
    centre_range = float(np.linalg.norm((A + B) / 2))
    bounds = np.array([[min(A[0], B[0]) - 3, max(A[0], B[0]) + 3],
                       [min(A[1], B[1]) - 3, max(A[1], B[1]) + 3],
                       [min(A[2], B[2]) - 3, max(A[2], B[2]) + 3]])

    end = len(scan.frames) - 2
    while end >= 0 and not scan.frames[end]["complete"]:
        end -= 1
    points, refs = [], []
    with path.open("rb") as f:
        for i in range(max(0, end - max(LADDER) + 1), end + 1):
            if not scan.frames[i]["complete"]:
                continue
            xyz = decoder.decode_frame(path, scan.frames[i], 1, source=f)[:, :3]
            m = np.isfinite(xyz).all(axis=1) & np.all((xyz >= bounds[:, 0]) & (xyz <= bounds[:, 1]), axis=1)
            points.append(xyz[m]); refs.append(np.column_stack((np.full(m.sum(), i), np.flatnonzero(m))))
    p = np.concatenate(points); r = np.concatenate(refs)
    d = p - A
    t = d @ axis; a = d @ lateral; b = d @ vertical
    slab = (t >= -1) & (t <= length + 1) & (np.abs(a) < 1.0) & (np.abs(b) < 0.35)
    p, r, t, a, b = p[slab], r[slab], t[slab], a[slab], b[slab]

    ladder = []
    for n in LADDER:
        begin = max(0, end - n + 1)
        sel = r[:, 0] >= begin
        core = sel & (np.abs(a) < 0.3) & (t >= 1) & (t <= length - 1)
        counts = np.histogram(t[core], bins=np.linspace(1, length - 1, 7))[0]
        occupied = int(np.count_nonzero(counts))
        fine = np.arange(1, length - 1, 0.25)
        occupied_fine = np.array([np.any(core & (t >= fine[k]) & (t < fine[k + 1])) for k in range(fine.size - 1)])
        gaps = np.diff(np.flatnonzero(occupied_fine))
        longest_gap = float((gaps.max() - 1) * 0.25) if gaps.size else float(length)
        result = None
        if core.sum() >= 3:
            centre = p[core].mean(axis=0)
            _, _, vt = np.linalg.svd(p[core] - centre, full_matrices=False)
            fit_dir = vt[0]
            cos = float(abs(fit_dir @ axis))
            along = (p[core] - centre) @ fit_dir
            span = float(np.quantile(along, .95) - np.quantile(along, .05))
            resid = np.linalg.norm(np.cross(p[core] - centre, fit_dir), axis=1)
            result = {"points": int(core.sum()), "frames_with_points": int(np.unique(r[core, 0]).size),
                      "direction_cos": cos, "pca_span_m": span, "rms_m": float(np.sqrt(np.mean(resid ** 2)))}
        ladder.append({"frames": n, "span_s": float(scan.frames[end]["packet_capture_times"][-1] - scan.frames[begin]["packet_capture_times"][0]),
                       "inner_points": int(core.sum()), "occupied_of_6_bins": occupied,
                       "counts_by_bin": counts.tolist(), "longest_empty_gap_m": longest_gap, "fit": result})

    def visible(entry):
        return entry["occupied_of_6_bins"] == 6 and entry["longest_empty_gap_m"] <= 1.0 and entry["inner_points"] >= 15

    first_full = next((e["frames"] for e in ladder if visible(e)), None)
    first_any_line = next((e["frames"] for e in ladder if e["inner_points"] >= 10 and e["fit"] and e["fit"]["direction_cos"] >= 0.95), None)
    records.append({"session": session, "center_range_m": centre_range, "axis_length_m": length,
                    "end_frame": end, "first_any_line_frames": first_any_line,
                    "first_continuous_frames": first_full, "ladder": ladder})
    print(session, round(centre_range, 1), "any", first_any_line, "continuous", first_full, flush=True)

(OUT / "metrics.json").write_text(json.dumps({
    "label": "REAL_PCAP_DIAGNOSTIC",
    "criterion": "continuous = 6/6 along-axis bins occupied, longest empty gap <=1 m, >=15 inner points",
    "sessions": records,
    "limits": "Axes from earlier guided fits; raw returns may include people/background; not a blind detection benchmark.",
}, ensure_ascii=False, indent=2), encoding="utf8")

fig, ax = plt.subplots(figsize=(9, 5))
for rec in records:
    xs = [e["frames"] for e in rec["ladder"]]
    ys = [e["inner_points"] for e in rec["ladder"]]
    ax.plot(xs, ys, marker="o", label=f"{rec['session']}: {rec['center_range_m']:.0f} m")
ax.set(xscale="log", yscale="log", xlabel="accumulated frames", ylabel="inner corridor points",
       title="Rope support vs accumulation length (guided axes)")
ax.grid(alpha=.2, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "distance-ladder.png", dpi=150)

fig2, ax2 = plt.subplots(figsize=(7, 4))
ranges = [r["center_range_m"] for r in records]
frames = [r["first_continuous_frames"] for r in records]
ax2.plot(ranges, frames, "o-")
for x, y, s in zip(ranges, frames, [r["session"] for r in records]):
    ax2.annotate(f"s{s}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax2.set(xlabel="rope centre range (m)", ylabel="frames for continuous line (6/6 bins, gap<=1 m)",
        title="Accumulation needed vs range (development data)")
ax2.grid(alpha=.2); fig2.tight_layout(); fig2.savefig(OUT / "frames-vs-range.png", dpi=150)
print("done")
