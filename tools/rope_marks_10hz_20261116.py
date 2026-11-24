"""10 Hz single-line mark replay for the 2026-11-16 v4 tracks.

The source is the v4 causal 0.5 s single-line tracker.  Between source updates
the box is interpolated/hold-only and is labelled PREDICTED; only the exact
source rows are MEASURED.  Corner smoothing is applied at 10 Hz with a reset
on a large range jump so a re-acquisition is not blended into the old box.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core"), str(ROOT / "tools")]
import rope_live_track_20261116 as rt  # noqa: E402

matplotlib.rcParams["font.family"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

TRACKS = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v4/tracks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-single-line-marks-v1"
CURRENT_STATUSES = {"TRACKING", "ACQUIRED", "REACQUIRED", "SPARSE_FIT_HISTORY"}


def _geom(row):
    if not row or "centre_m" not in row or "endpoints_m" not in row:
        return None
    return {"centre": np.asarray(row["centre_m"], float),
            "ends": np.asarray(row["endpoints_m"], float),
            "range": float(row["range_m"]),
            "span": float(row["span_m"])}


def _lerp(a, b, u):
    return a * (1.0 - u) + b * u


def _corners(centre, ends, span, args):
    direction = ends[1] - ends[0]
    direction /= max(np.linalg.norm(direction), 1e-12)
    return rt.corners(centre.tolist(), direction, max(span, 1.0),
                      half_width=args.box_half_width,
                      half_height=args.box_half_height)


def replay_session(session, args):
    rows = {int(r["frame"]): r for r in session["track_rows"]}
    box_frames = sorted(f for f, r in rows.items() if _geom(r) is not None)
    records = []
    measured = predicted = 0
    smoothed = None
    last_range = None
    for frame in range(int(session["frames"])):
        now = frame / 10.0
        row = rows.get(frame)
        exact = _geom(row) is not None
        if exact:
            g = _geom(row)
            status = row["status"]
            role = "MEASURED_CURRENT" if status in CURRENT_STATUSES else "PREDICTED_RECENT"
            source = "source_update"
            age_s = 0.0 if role == "MEASURED_CURRENT" else 0.0
        else:
            prev = max((f for f in box_frames if f < frame), default=None)
            nxt = min((f for f in box_frames if f > frame), default=None)
            g = None
            status = "LOST"
            role = "PREDICTED_RECENT"
            source = "none"
            age_s = 0.0
            if prev is not None and nxt is not None and nxt - prev <= 5:
                # Interpolate only between adjacent 0.5 s source rows; never
                # bridge a LOST gap.
                rg = rows.get(nxt)
                if rg is not None and rg["status"] != "LOST":
                    gp, gn = _geom(rows[prev]), _geom(rg)
                    if gp is not None and gn is not None:
                        u = (frame - prev) / float(nxt - prev)
                        g = {"centre": _lerp(gp["centre"], gn["centre"], u),
                             "ends": _lerp(gp["ends"], gn["ends"], u),
                             "range": float(_lerp(gp["range"], gn["range"], u)),
                             "span": float(_lerp(gp["span"], gn["span"], u))}
                        status = "INTERPOLATED"
                        source = "between_updates"
                        age_s = abs(frame - prev) / 10.0
            if g is None and prev is not None:
                gp = _geom(rows[prev])
                if gp is not None and rows[prev]["status"] != "LOST":
                    g = gp
                    status = "HELD"
                    source = "last_update"
                    age_s = (frame - prev) / 10.0
        if g is None:
            records.append({"frame": frame, "time_s": round(now, 2),
                            "tracks": [], "source": "none"})
            smoothed = None
            continue
        if smoothed is not None and last_range is not None and abs(g["range"] - last_range) > 3.0:
            smoothed = None
        if smoothed is None:
            smoothed = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in g.items()}
        else:
            u = args.smooth_alpha
            smoothed = {k: _lerp(smoothed[k], g[k], u) for k in ("centre", "ends", "range", "span")}
        last_range = float(smoothed["range"])
        if role == "MEASURED_CURRENT":
            measured += 1
        else:
            predicted += 1
        records.append({
            "frame": frame,
            "time_s": round(now, 2),
            "source": source,
            "age_s": round(age_s, 2),
            "tracks": [{
                "track_id": "L1",
                "state": status,
                "evidence_role": role,
                "geometry_class": "LINE_STRUCTURE",
                "identity_status": "NOT_EVALUATED",
                "nearest_distance_m": round(float(smoothed["range"]), 2),
                "centre_m": [round(float(x), 3) for x in smoothed["centre"]],
                "segment_endpoints": [[round(float(x), 3) for x in p] for p in smoothed["ends"]],
                "span_m": round(float(smoothed["span"]), 2),
                "box_corners": [[round(float(x), 3) for x in p]
                                for p in _corners(smoothed["centre"], smoothed["ends"],
                                                  smoothed["span"], args)],
            }],
        })
    return {
        "session": session["session"],
        "frames": int(session["frames"]),
        "frames_with_marks": sum(bool(r["tracks"]) for r in records),
        "measured_marks": measured,
        "predicted_marks": predicted,
        "records": records,
    }


def make_figure(payload):
    run = next(s for s in payload["sessions"] if s["session"].endswith("跑动"))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    for rec in run["records"]:
        for t in rec["tracks"]:
            colour = "tab:green" if t["evidence_role"] == "MEASURED_CURRENT" else "tab:orange"
            ax0.scatter(rec["time_s"], t["nearest_distance_m"], s=6, c=colour, alpha=.85)
    ax0.set_ylabel("线中心距 / m")
    ax0.set_title("第 9 段跑动：10 Hz 单线标记（绿=0.5 s 实测更新，橙=插值/保持）")
    ax0.grid(alpha=.2); ax0.invert_yaxis()
    times = [r["time_s"] for r in run["records"]]
    measured = [sum(t["evidence_role"] == "MEASURED_CURRENT" for t in r["tracks"]) for r in run["records"]]
    predicted = [sum(t["evidence_role"] != "MEASURED_CURRENT" for t in r["tracks"]) for r in run["records"]]
    ax1.fill_between(times, 0, measured, step="mid", color="tab:green", alpha=.6, label="实测更新")
    ax1.fill_between(times, measured, np.array(measured) + np.array(predicted),
                     step="mid", color="tab:orange", alpha=.6, label="插值/保持")
    ax1.set_ylim(0, 2.2); ax1.set_yticks([0, 1, 2]); ax1.set_ylabel("标记数")
    ax1.set_xlabel("时间 / s"); ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "11-单线10Hz标记.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, default=TRACKS)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--smooth-alpha", type=float, default=0.35)
    ap.add_argument("--box-half-width", type=float, default=0.12)
    ap.add_argument("--box-half-height", type=float, default=0.12)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.tracks.read_text(encoding="utf8"))
    sessions = [replay_session(s, args) for s in source["sessions"]]
    payload = {
        "schema_version": "na70-single-line-marks-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_tracks": str(args.tracks.relative_to(ROOT)),
        "config": {"smooth_alpha": args.smooth_alpha,
                   "box_half_width": args.box_half_width,
                   "box_half_height": args.box_half_height,
                   "note": "only exact 0.5 s source updates are MEASURED; "
                           "interpolated/held 10 Hz boxes are PREDICTED"},
        "sessions": sessions,
    }
    (args.output / "marks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                            encoding="utf8")
    with (args.output / "marks_summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["段", "10Hz帧", "有标记帧", "实测标记", "插值/保持标记"])
        for i, s in enumerate(sessions, 1):
            w.writerow([i, s["frames"], s["frames_with_marks"],
                        s["measured_marks"], s["predicted_marks"]])
    make_figure(payload)
    print("wrote", args.output)
    for i, s in enumerate(sessions, 1):
        print(i, s["frames"], s["frames_with_marks"], s["measured_marks"], s["predicted_marks"])


if __name__ == "__main__":
    main()
