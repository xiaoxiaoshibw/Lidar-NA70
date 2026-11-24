"""10 Hz mark replay for the multi-target wire tracker (2026-11-16).

This consumes the existing causal 0.5 s detections (``tracks.json``), treats
each as a measurement candidate, and runs the new multi-target tracker at
10 Hz. Between measurements the box is a PREDICTED_RECENT mark carrying the
last measured geometry and its age; it never becomes a new measurement.

Also runs a SYNTHETIC two-parallel-wire sequence to exercise one-to-one ID
association, a short dropout and re-acquisition.
"""
from __future__ import annotations

import json
import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages/na70_core")]
from na70_core.wire import (AssociationGates, MultiTargetTracker,  # noqa: E402
                            ROLE_MEASURED, ROLE_PREDICTED)

matplotlib.rcParams["font.family"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

TRACKS = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v3/tracks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-wire-track-v1"

GATES = AssociationGates(max_point_distance_m=4.0,
                         max_direction_angle_deg=10.0,
                         max_prediction_age_s=5.0,
                         max_association_age_s=10.0,
                         max_midpoint_distance_m=8.0)


def _candidate(row: dict) -> dict | None:
    endpoints = row.get("endpoints_m")
    if not endpoints:
        return None
    a = np.asarray(endpoints[0], dtype=float)
    b = np.asarray(endpoints[1], dtype=float)
    d = b - a
    n = float(np.linalg.norm(d))
    if n <= 1e-9:
        return None
    return {
        "direction": (d / n).tolist(),
        "point_on_line": list(row["centre_m"]),
        "segment_endpoints_sensor_m": [a.tolist(), b.tolist()],
        "nearest_distance_m": float(row["range_m"]),
    }


def _new_tracker(confirm_hits: int = 2) -> MultiTargetTracker:
    return MultiTargetTracker(GATES, confirm_hits=confirm_hits,
                              tentative_max_age_s=1.5,
                              measurement_hold_s=0.4,
                              max_coast_s=5.0,
                              box_half_width_m=0.15,
                              box_half_height_m=0.15)


def replay_session(session: dict) -> dict:
    tracker = _new_tracker()
    rows = {int(r["frame"]): r for r in session["track_rows"]}
    records = []
    measured_marks = predicted_marks = 0
    for frame in range(int(session["frames"])):
        now_s = frame / 10.0
        row = rows.get(frame)
        window_id = f"{session['session']}-f{frame}"
        measurement = False
        cand = _candidate(row) if row else None
        if cand is not None:
            tracker.update([cand], now_s, window_id)
            measurement = True
        outs = tracker.step(now_s, window_id if measurement else None)
        measured_marks += sum(o.evidence_role == ROLE_MEASURED for o in outs)
        predicted_marks += sum(o.evidence_role == ROLE_PREDICTED for o in outs)
        records.append({
            "frame": frame,
            "time_s": round(now_s, 2),
            "measurement": measurement,
            "tracks": [o.to_dict() for o in outs],
        })
    ids = sorted({e.track_id for e in tracker.entries})
    return {
        "session": session["session"],
        "frames": int(session["frames"]),
        "detection_updates": sum(1 for r in records if r["measurement"]),
        "frames_with_marks": sum(1 for r in records if r["tracks"]),
        "measured_marks": measured_marks,
        "predicted_marks": predicted_marks,
        "track_ids": ids,
        "track_count": len(ids),
        "records": records,
    }


def _synth_candidate(z: float, t: float, noise: np.ndarray) -> dict:
    a = np.array([50.0, -20.0, z]) + noise
    b = np.array([50.0, 20.0, z]) + noise
    d = b - a
    d /= np.linalg.norm(d)
    return {"direction": d.tolist(),
            "point_on_line": ((a + b) / 2).tolist(),
            "segment_endpoints_sensor_m": [a.tolist(), b.tolist()],
            "nearest_distance_m": 50.0}


def synthetic_two_wire() -> dict:
    """Two parallel lines 4 m apart, with a 1 s dropout on line B."""
    rng = np.random.default_rng(20261116)
    tracker = _new_tracker(confirm_hits=2)
    records = []
    truth_assignments: dict[str, set] = {}
    for frame in range(0, 201):  # 20 s at 10 Hz
        now_s = frame / 10.0
        if frame % 5 == 0:
            noise_a = rng.normal(0.0, 0.03, 3)
            # Drop wire B between 8.0 s and 9.0 s.
            drop_b = 80 <= frame < 90
            candidates = [_synth_candidate(8.0, now_s, noise_a)]
            if not drop_b:
                candidates.append(_synth_candidate(12.0, now_s,
                                                   rng.normal(0.0, 0.03, 3)))
            tracker.update(candidates, now_s, f"synth-f{frame}")
            window_id = f"synth-f{frame}"
        else:
            window_id = None
        outs = tracker.step(now_s, window_id)
        for out in outs:
            z = out.geometry.midpoint[2]
            truth = "A_z8" if abs(z - 8.0) < abs(z - 12.0) else "B_z12"
            truth_assignments.setdefault(truth, set()).add(out.track_id)
        records.append({
            "frame": frame, "time_s": round(now_s, 2),
            "tracks": [o.to_dict() for o in outs],
        })
    ids = sorted({e.track_id for e in tracker.entries})
    switches = sum(max(0, len(v) - 1) for v in truth_assignments.values())
    return {
        "scenario": "SYNTHETIC two_parallel_wires_50m_4m_gap_dropout_1s",
        "truth": {"A_z8": [50, -20, 8, 50, 20, 8],
                  "B_z12": [50, -20, 12, 50, 20, 12]},
        "frames": 201,
        "track_ids": ids,
        "track_count": len(ids),
        "id_switches": switches,
        "truth_assignments": {k: sorted(v) for k, v in truth_assignments.items()},
        "records": records,
    }


def _session_label(name: str, idx: int) -> str:
    if name.endswith("跑动"):
        return "第9段 跑动"
    return f"第{idx}段"


def make_figures(data: dict) -> None:
    sessions = data["sessions"]
    # 07: 10 Hz marks over the running session.
    run = next(s for s in sessions if s["session"].endswith("跑动"))
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    for rec in run["records"]:
        for out in rec["tracks"]:
            colour = "tab:green" if out["evidence_role"] == ROLE_MEASURED else "tab:orange"
            ax0.scatter(rec["time_s"], out["nearest_distance_m"], s=5,
                        c=colour, alpha=.8)
    ax0.set_ylabel("绳线中心距 / m")
    ax0.set_title("第 9 段跑动：10 Hz 持续标记（绿=实测，橙=预测，几何直接复用上一条实测）")
    ax0.grid(alpha=.2)
    ax0.invert_yaxis()
    times = [r["time_s"] for r in run["records"]]
    measured = [sum(t["evidence_role"] == ROLE_MEASURED for t in r["tracks"]) for r in run["records"]]
    predicted = [sum(t["evidence_role"] == ROLE_PREDICTED for t in r["tracks"]) for r in run["records"]]
    ax1.fill_between(times, 0, measured, step="mid", color="tab:green", alpha=.6, label="实测")
    ax1.fill_between(times, measured, np.array(measured) + np.array(predicted),
                     step="mid", color="tab:orange", alpha=.6, label="预测")
    ax1.set_ylim(0, 2.2); ax1.set_yticks([0, 1, 2]); ax1.set_ylabel("标记数")
    ax1.set_xlabel("时间 / s"); ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "07-10Hz持续标记.png", dpi=160)
    plt.close(fig)

    # 08: synthetic dual-line stability.
    syn = data["synthetic"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colours = {"A_z8": "tab:blue", "B_z12": "tab:purple"}
    for track_id in syn["track_ids"]:
        zs, ts = [], []
        for rec in syn["records"]:
            for out in rec["tracks"]:
                if out["track_id"] == track_id:
                    ts.append(rec["time_s"])
                    zs.append(out["point_on_line"][2])
        ax.plot(ts, zs, ".", ms=3, label=f"{track_id}")
    ax.axhline(8.0, color=colours["A_z8"], ls="--", lw=1, label="真值 A（z=8 m）")
    ax.axhline(12.0, color=colours["B_z12"], ls="--", lw=1, label="真值 B（z=12 m）")
    ax.axvspan(8.0, 9.0, color="tab:orange", alpha=.15, label="B 丢失 1 s")
    ax.set_xlabel("时间 / s"); ax.set_ylabel("线中点高度 z / m")
    ax.set_title("合成双线：4 m 间距、两次跟踪 ID、1 s 丢线后保持并重捕")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "08-双线稳定ID.png", dpi=160)
    plt.close(fig)

    # 09: per-session mark completeness.
    labels, measured_pct, predicted_pct, ids = [], [], [], []
    for idx, s in enumerate(sessions, start=1):
        labels.append(_session_label(s["session"], idx))
        total = max(1, s["frames_with_marks"])
        measured_pct.append(100.0 * s["measured_marks"] / total)
        predicted_pct.append(100.0 * s["predicted_marks"] / total)
        ids.append(s["track_count"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x, measured_pct, color="tab:green", label="实测标记占比")
    ax.bar(x, predicted_pct, bottom=measured_pct, color="tab:orange", label="预测标记占比")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("占该段有标记帧 / %")
    ax.set_title("九段数据 10 Hz 标记构成（第 1 段无绳，0 标记）")
    for i, (m, p) in enumerate(zip(measured_pct, predicted_pct)):
        ax.text(i, m + p + 2, f"{m:.0f}%+{p:.0f}%\n{ids[i]} ID", ha="center", fontsize=7)
    ax.set_ylim(0, 118)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "09-标记构成.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source = json.loads(TRACKS.read_text(encoding="utf8"))
    sessions = [replay_session(s) for s in source["sessions"]]
    synthetic = synthetic_two_wire()
    payload = {
        "schema_version": "na70-wire-track-marks-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_tracks": str(TRACKS.relative_to(ROOT)),
        "config": {
            "confirm_hits": 2,
            "measurement_hold_s": 0.4,
            "max_coast_s": 5.0,
            "max_association_age_s": 10.0,
            "gates": GATES.__dict__,
            "box_half_width_m": 0.15,
            "note": "marks are derived from the existing 0.5 s causal detections; "
                    "the tracker does not re-measure",
        },
        "sessions": [{k: v for k, v in s.items() if k != "records"}
                     for s in sessions],
        "synthetic": {k: v for k, v in synthetic.items() if k != "records"},
        "records": {"sessions": sessions, "synthetic": synthetic},
    }
    (OUT / "marks.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                    encoding="utf8")
    with (OUT / "marks_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["段", "场景", "10Hz帧", "有标记帧", "实测标记", "预测标记", "航迹ID", "检测更新"])
        for idx, s in enumerate(payload["sessions"], start=1):
            writer.writerow([idx,
                             "无绳背景" if idx == 1 else ("跑动" if s["session"].endswith("跑动") else "静态"),
                             s["frames"], s["frames_with_marks"], s["measured_marks"],
                             s["predicted_marks"], s["track_count"], s["detection_updates"]])
    make_figures({"sessions": sessions, "synthetic": synthetic})
    print(f"wrote {OUT / 'marks.json'}")
    for s in payload["sessions"]:
        print(s["session"][-18:], "frames", s["frames"], "marks", s["frames_with_marks"],
              "measured", s["measured_marks"], "predicted", s["predicted_marks"],
              "ids", s["track_count"], "detections", s["detection_updates"])
    print("synthetic ids", synthetic["track_count"], "switches", synthetic["id_switches"])


if __name__ == "__main__":
    main()
