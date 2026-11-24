"""Summarize the fixed-window moving-rope sweep without changing source tracks."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
TRACKER = ROOT / "tools/rope_live_track_20261116.py"
ORIGINAL_PATH = ROOT / "Plan/evidence/thin-wire/20261116-live-track-v4/tracks.json"
REVIEW_PATH = ROOT / "Plan/evidence/thin-wire/20261116-running-wide-exploration/review-windows.jsonl"
HTML_PATH = ROOT / "Plan/evidence/thin-wire/20261116-tracking-html/单线跟踪回放.html"
FRAME_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 30, 50)
CURRENT_STATUSES = {"TRACKING", "ACQUIRED", "REACQUIRED", "SPARSE_FIT_HISTORY"}
DIRECT_STATUSES = {"TRACKING", "ACQUIRED", "REACQUIRED"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference():
    rows = [json.loads(line) for line in REVIEW_PATH.read_text(encoding="utf8").splitlines()]
    ref = sorted(
        ((row["first_frame"] + row["last_frame"]) / 2, float(row["result"]["mean_range_m"]))
        for row in rows
        if (row.get("result") or {}).get("mean_range_m") is not None
    )
    return np.array([item[0] for item in ref]), np.array([item[1] for item in ref])


REF_X, REF_Y = load_reference()


def summarize(label: str, frames: int | None, path: Path):
    payload = json.loads(path.read_text(encoding="utf8"))
    run = next(session for session in payload["sessions"] if session["session"].endswith("跑动"))
    background = next(session for session in payload["sessions"] if not session["session"].endswith("跑动"))
    rows = run["track_rows"]
    statuses = Counter(row["status"] for row in rows)
    current = [row for row in rows if row["status"] in CURRENT_STATUSES]
    direct = [row for row in rows if row["status"] in DIRECT_STATUSES]
    boxes = [row for row in rows if row.get("centre_m") is not None]
    compared = [row for row in boxes if REF_X[0] <= row["frame"] <= REF_X[-1]]
    errors = [
        abs(float(row["range_m"]) - float(np.interp(row["frame"], REF_X, REF_Y)))
        for row in compared
    ]
    rms = [float(row["rms_m"]) for row in direct if row.get("rms_m") is not None]
    deltas = [
        abs(float(second["range_m"]) - float(first["range_m"]))
        for first, second in zip(boxes, boxes[1:])
    ]
    longest_no_current = 0
    gap = 0
    started = False
    for row in rows:
        if row["status"] in CURRENT_STATUSES:
            started = True
            gap = 0
        elif started:
            gap += 1
            longest_no_current = max(longest_no_current, gap)
    return {
        "label": label,
        "frames": frames,
        "nominal_window_s": frames / 10 if frames is not None else None,
        "updates": len(rows),
        "current_updates": len(current),
        "direct_current_updates": len(direct),
        "history_fit_updates": statuses["SPARSE_FIT_HISTORY"],
        "held_predicted_updates": statuses["HELD_PREDICTED"],
        "lost_updates": statuses["LOST"],
        "bootstrap_updates": statuses["BOOTSTRAP"],
        "reacquired_updates": statuses["REACQUIRED"],
        "boxed_updates": len(boxes),
        "first_current_frame": current[0]["frame"] if current else None,
        "last_current_frame": current[-1]["frame"] if current else None,
        "longest_no_current_updates_after_first": longest_no_current,
        "fit_rms_median_m": float(np.median(rms)) if rms else None,
        "fit_rms_p95_m": float(np.percentile(rms, 95)) if rms else None,
        "review_compared_updates": len(compared),
        "review_range_abs_error_median_m": float(np.median(errors)) if errors else None,
        "review_range_abs_error_p95_m": float(np.percentile(errors, 95)) if errors else None,
        "review_range_abs_error_max_m": float(np.max(errors)) if errors else None,
        "adjacent_box_range_delta_p95_m": float(np.percentile(deltas, 95)) if deltas else None,
        "adjacent_box_range_delta_max_m": float(np.max(deltas)) if deltas else None,
        "background_boxed_updates": sum(
            row.get("centre_m") is not None for row in background["track_rows"]
        ),
        "decode_and_track_s": run["decode_and_track_s"],
        "_rows": rows,
    }


def write_outputs():
    original = summarize("原v4：距离自适应10–50帧", None, ORIGINAL_PATH)
    variants = [
        summarize(f"{frames}帧", frames, OUT / f"f{frames:02d}/tracks.json")
        for frames in FRAME_COUNTS
    ]
    all_results = [original] + variants
    best = max(
        variants,
        key=lambda row: (
            row["current_updates"],
            row["direct_current_updates"],
            -row["held_predicted_updates"],
        ),
    )
    if best["frames"] != 5:
        raise RuntimeError(f"Expected the inspected optimum to remain 5 frames, got {best['frames']}")

    summary = {
        "label": "REAL_PCAP_DIAGNOSTIC",
        "scope": (
            "20261116 session 9 moving rope and session 1 declared no-rope background; "
            "fixed initial/direct/history-fit accumulation windows."
        ),
        "selection_rule": (
            "Best balance means most current fits first, then direct current fits and fewer "
            "held predictions; trajectory deviation is a diagnostic cross-check, not ground-truth accuracy."
        ),
        "best_fixed_frames": best["frames"],
        "reference": {
            "kind": "OFFLINE_MANUAL_TRAJECTORY_GUIDED_CANDIDATE_NOT_INDEPENDENT_TRUTH",
            "valid_frame_center_range": [float(REF_X[0]), float(REF_X[-1])],
            "note": (
                "Only rows inside the candidate-covered range are compared; interpolation "
                "across missing candidate windows is diagnostic only."
            ),
        },
        "results": [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in all_results
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )

    columns = [
        ("label", "窗口"), ("frames", "帧数"), ("nominal_window_s", "标称时长_s"),
        ("updates", "总更新"), ("current_updates", "当前拟合更新"),
        ("direct_current_updates", "直接当前拟合"), ("history_fit_updates", "历史补拟合"),
        ("held_predicted_updates", "预测保持"), ("lost_updates", "LOST更新"),
        ("reacquired_updates", "重捕"), ("boxed_updates", "有框更新"),
        ("first_current_frame", "首次当前拟合帧"), ("last_current_frame", "末次当前拟合帧"),
        ("longest_no_current_updates_after_first", "首次后最长无当前拟合更新"),
        ("fit_rms_median_m", "拟合RMS中位_m"), ("fit_rms_p95_m", "拟合RMS_P95_m"),
        ("review_compared_updates", "轨迹对照更新数"),
        ("review_range_abs_error_median_m", "候选距离差中位_m"),
        ("review_range_abs_error_p95_m", "候选距离差P95_m"),
        ("review_range_abs_error_max_m", "候选距离差最大_m"),
        ("adjacent_box_range_delta_p95_m", "相邻框距离变化P95_m"),
        ("adjacent_box_range_delta_max_m", "相邻框距离变化最大_m"),
        ("background_boxed_updates", "无绳出框更新"), ("decode_and_track_s", "解码跟踪耗时_s"),
    ]
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([label for _, label in columns])
        for row in all_results:
            writer.writerow([row[key] for key, _ in columns])

    fig = plt.figure(figsize=(14, 12))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.35, 1.0], hspace=0.36)

    ax = fig.add_subplot(grid[0])
    x = np.arange(len(variants))
    direct = np.array([row["direct_current_updates"] for row in variants])
    history = np.array([row["history_fit_updates"] for row in variants])
    colors = ["#2b8a66" if row["frames"] == 5 else "#78958c" for row in variants]
    ax.bar(x, direct, color=colors, label="直接当前拟合")
    ax.bar(x, history, bottom=direct, color="#78a6c9", label="历史补拟合")
    ax.axhline(
        original["current_updates"], color="#d9853b", ls="--", lw=1.6,
        label=f"原v4当前拟合 {original['current_updates']}/93",
    )
    for index, row in enumerate(variants):
        if row["frames"] in (3, 4, 5, 6, 8, 10, 20):
            ax.text(index, row["current_updates"] + 1.5, str(row["current_updates"]), ha="center", fontsize=9)
    ax.set_xticks(x, [str(row["frames"]) for row in variants])
    ax.set_xlabel("固定积累帧数（10 Hz；5 帧 = 0.5 s）")
    ax.set_ylabel("更新数 / 共 93 次")
    ax.set_title("当前拟合能力：5 帧最多，长窗迅速恶化")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3, fontsize=9, loc="upper right")

    ax = fig.add_subplot(grid[1])
    ax.plot(REF_X / 10, REF_Y, color="#202020", ls="--", lw=2.0, label="事后引导候选（非真值）")
    series = [
        (original, "#d9853b", "原v4 10–50帧"),
        (variants[2], "#687c75", "3帧"),
        (variants[4], "#2b8a66", "5帧"),
        (variants[7], "#8064a2", "8帧"),
    ]
    for row, colour, label in series:
        boxes = [record for record in row["_rows"] if record.get("centre_m") is not None]
        times = np.array([record["frame"] / 10 for record in boxes])
        ranges = np.array([record["range_m"] for record in boxes])
        ax.plot(times, ranges, color=colour, lw=1.4, alpha=0.85, label=label)
        current = [record for record in boxes if record["status"] in CURRENT_STATUSES]
        ax.scatter(
            [record["frame"] / 10 for record in current],
            [record["range_m"] for record in current],
            s=11, color=colour, alpha=0.75,
        )
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("线中心距 / m")
    ax.set_title("距离轨迹：5 帧更连续地贴近事后候选")
    ax.invert_yaxis()
    ax.grid(alpha=0.2)
    ax.legend(ncol=3, fontsize=9)

    ax = fig.add_subplot(grid[2])
    selected = [original] + variants
    labels = ["原v4"] + [str(row["frames"]) for row in variants]
    medians = np.array([row["review_range_abs_error_median_m"] for row in selected])
    p95 = np.array([row["review_range_abs_error_p95_m"] for row in selected])
    x = np.arange(len(selected))
    width = 0.38
    ax.bar(x - width / 2, medians, width, color="#78958c", label="距离差中位数")
    ax.bar(x + width / 2, p95, width, color="#d9a25f", label="距离差 P95")
    best_index = 1 + FRAME_COUNTS.index(5)
    ax.axvline(best_index, color="#2b8a66", lw=1.2, ls=":")
    ax.text(best_index, float(np.max(p95)) * 0.93, "5帧", color="#2b8a66", ha="center", fontsize=10, weight="bold")
    ax.set_xticks(x, labels)
    ax.set_xlabel("固定积累帧数（原v4为10–50帧自适应）")
    ax.set_ylabel("绝对距离差 / m")
    ax.set_title("与事后候选的诊断性距离差（仅其覆盖范围；不是精度验收）")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=9)

    fig.suptitle("第 9 段跑动：积累帧数对照（每 0.5 s 更新）", fontsize=17, y=0.98)
    fig.text(
        0.5, 0.008,
        "无绳背景各组均 0 出框；候选来自全片事后轨迹引导，不能当作独立真值。",
        ha="center", fontsize=10, color="#555555",
    )
    fig.savefig(OUT / "window-sweep.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    original_payload = json.loads(ORIGINAL_PATH.read_text(encoding="utf8"))
    run_session = next(session for session in original_payload["sessions"] if session["session"].endswith("跑动"))
    background_session = next(
        session for session in original_payload["sessions"] if not session["session"].endswith("跑动")
    )
    commands = []
    for frames in FRAME_COUNTS:
        commands.append(
            f".\\web\\.venv\\Scripts\\python.exe .\\tools\\rope_live_track_20261116.py --sessions 1,9 "
            f"--output Plan\\evidence\\thin-wire\\20261116-moving-window-sweep-v1\\f{frames:02d} "
            f"--init-frames {frames} --window-per-m 0 --min-frames {frames} "
            f"--max-frames {frames} --history-fit-frames {frames}"
        )
    manifest = {
        "label": "REAL_PCAP_DIAGNOSTIC",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {"os": platform.platform(), "python": sys.version},
        "inputs": {
            "moving_pcap": {"path": run_session["path"], "sha256": sha256(Path(run_session["path"]))},
            "background_pcap": {"path": background_session["path"], "sha256": sha256(Path(background_session["path"]))},
            "original_v4_tracks": {"path": str(ORIGINAL_PATH), "sha256": sha256(ORIGINAL_PATH)},
            "offline_review_candidates": {"path": str(REVIEW_PATH), "sha256": sha256(REVIEW_PATH)},
            "original_html": {"path": str(HTML_PATH), "sha256": sha256(HTML_PATH)},
        },
        "source": {
            "tracker": str(TRACKER),
            "tracker_sha256": sha256(TRACKER),
            "summarizer": str(Path(__file__).resolve()),
            "summarizer_sha256": sha256(Path(__file__).resolve()),
        },
        "original_html_unchanged": True,
        "commands": commands,
        "summary_command": f".\\web\\.venv\\Scripts\\python.exe {Path(__file__).resolve()}",
        "artifacts": {"metrics": "summary.json", "table": "summary.csv", "figure": "window-sweep.png"},
        "limits": (
            "No reviewed point-level truth. The candidate trajectory is offline and manually "
            "trajectory-guided, not independent ground truth. Static far-rope conclusions do "
            "not transfer to this moving session."
        ),
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )

    for row in all_results:
        print(
            row["label"],
            "current", row["current_updates"],
            "direct", row["direct_current_updates"],
            "held", row["held_predicted_updates"],
            "lost", row["lost_updates"],
            "boxes", row["boxed_updates"],
            "error_n", row["review_compared_updates"],
            "error_median_p95_max",
            round(row["review_range_abs_error_median_m"], 3),
            round(row["review_range_abs_error_p95_m"], 3),
            round(row["review_range_abs_error_max_m"], 3),
        )
    print("wrote", OUT / "summary.json")
    print("wrote", OUT / "summary.csv")
    print("wrote", OUT / "window-sweep.png")
    print("wrote", OUT / "manifest.json")


if __name__ == "__main__":
    write_outputs()
