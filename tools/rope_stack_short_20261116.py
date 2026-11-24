"""Short accumulation ladder for the farthest static rope session (session 8).

DEVELOPMENT_DIAGNOSTIC only.  The rope axis comes from the earlier guided
5-second fit; this measures how many frames are needed to populate that axis,
not an independent detection rate.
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

SESSION = 8
LADDER = (1, 2, 3, 5, 8, 10, 15, 20, 30, 50)
OUT = ROOT / "Plan/evidence/thin-wire/20261116-stack-short-v1"
OUT.mkdir(parents=True, exist_ok=False)

paths = sorted((ROOT / "radar_capture_data/20261116").glob("*/raw/lidar.pcap"))
path = paths[SESSION - 1]
scan = decoder.scan_pcap(path)
rows = [json.loads(x) for x in (ROOT / "Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl").read_text(encoding="utf8").splitlines()]
fit = next(r["result"] for r in rows if r["session"] == SESSION)
A, B = np.array(fit["endpoints_m"])
axis = B - A
length = float(np.linalg.norm(axis))
axis /= length
lateral = np.cross(axis, [0, 0, 1]); lateral /= np.linalg.norm(lateral)
vertical = np.cross(axis, lateral)

bounds = np.array([
    [min(A[0], B[0]) - 3, max(A[0], B[0]) + 3],
    [min(A[1], B[1]) - 3, max(A[1], B[1]) + 3],
    [min(A[2], B[2]) - 3, max(A[2], B[2]) + 3],
])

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
t = d @ axis
a = d @ lateral
b = d @ vertical
slab = (t >= -1) & (t <= length + 1) & (np.abs(a) < 1.0) & (np.abs(b) < 0.35)
p, r, t, a, b = p[slab], r[slab], t[slab], a[slab], b[slab]
np.savez_compressed(OUT / "session8-short-stack-points.npz", xyz=p, frame=r[:, 0],
                    point_index=r[:, 1], along=t, lateral=a, other_perpendicular=b)

metrics = []
fig, axs = plt.subplots(2, 5, figsize=(19, 8), sharex=True, sharey=True)
for ax, n in zip(axs.ravel(), LADDER):
    begin = max(0, end - n + 1)
    sel = r[:, 0] >= begin
    core = sel & (np.abs(a) < 0.3) & (t >= 1) & (t <= length - 1)
    bins = np.linspace(1, length - 1, 7)
    counts = np.histogram(t[core], bins=bins)[0]
    occupied = int(np.count_nonzero(counts))
    frames_with = int(np.unique(r[core, 0]).size)
    # Largest empty stretch between populated 0.25 m along-axis bins.
    fine = np.arange(1, length - 1, 0.25)
    occupied_fine = np.zeros(fine.size - 1, dtype=bool)
    for k in range(fine.size - 1):
        occupied_fine[k] = np.any(core & (t >= fine[k]) & (t < fine[k + 1]))
    runs = np.diff(np.flatnonzero(occupied_fine))
    longest_gap = float((runs.max() - 1) * 0.25) if runs.size else float(length)
    result = None
    if core.sum() >= 3:
        centre = p[core].mean(axis=0)
        _, _, vt = np.linalg.svd(p[core] - centre, full_matrices=False)
        fit_dir = vt[0]
        cos = float(abs(fit_dir @ axis))
        along = (p[core] - centre) @ fit_dir
        span = float(np.quantile(along, .95) - np.quantile(along, .05))
        resid = np.linalg.norm(np.cross(p[core] - centre, fit_dir), axis=1)
        result = {"points": int(core.sum()), "frames_with_points": frames_with,
                  "direction_cos": cos, "pca_span_m": span,
                  "rms_m": float(np.sqrt(np.mean(resid ** 2)))}
    span_s = float(scan.frames[end]["packet_capture_times"][-1] - scan.frames[begin]["packet_capture_times"][0])
    metrics.append({"frames": n, "frame_begin": begin, "frame_end": end, "span_s": span_s,
                    "all_slab_points": int(sel.sum()), "inner_corridor_points": int(core.sum()),
                    "occupied_of_6_bins": occupied, "counts_by_bin": counts.tolist(),
                    "longest_empty_gap_m": longest_gap, "fit": result})
    ax.scatter(t[sel], a[sel], s=2, c=r[sel, 0], cmap="viridis", vmin=begin, vmax=end, alpha=.55, rasterized=True)
    ax.axhline(0, c="red", lw=.5)
    ax.axhline(.3, c="red", ls="--", lw=.5); ax.axhline(-.3, c="red", ls="--", lw=.5)
    ax.set_title(f"{n} frames / {span_s:.2f} s\ninner {int(core.sum())} pts, {occupied}/6 bins, gap {longest_gap:.2f} m", fontsize=9)
    ax.set(xlabel="along fitted segment (m)", ylabel="lateral offset (m)", ylim=(-1, 1))
    ax.grid(alpha=.15)
fig.suptitle("Session 8 (farthest, ~81.9 m): raw returns near the guided rope axis, ending at the same last complete frame", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "session8-short-stack.png", dpi=150)

(OUT / "metrics.json").write_text(json.dumps({
    "label": "REAL_PCAP_DIAGNOSTIC",
    "session": SESSION,
    "session_name": path.parent.parent.name,
    "pcap": str(path),
    "axis_endpoints_m": [A.tolist(), B.tolist()],
    "length_m": length,
    "last_complete_frame": end,
    "ladder": metrics,
    "limits": "Axis from the earlier guided 5 s fit; slab includes ground/people; counts are raw returns, not reviewed rope points.",
}, ensure_ascii=False, indent=2), encoding="utf8")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
