"""沿警戒绳逐米统计原始回波：绳长、每米窗口点数、随距离变化。

REAL_PCAP_DIAGNOSTIC / DEVELOPMENT。绳轴来自既有复核窗口的拟合端点或用户点云
标记端点，二者都不是独立米制真值；计数为原始有效回波，不声称是绳体点。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
sys.path.insert(0, str(ROOT / "packages" / "na70_core"))
from backend import decoder, thin_wire  # noqa: E402

OUT = ROOT / "Plan/evidence/thin-wire/20261116-rope-length-permetre-v1"
DATA = ROOT / "radar_capture_data/20261116"
REVIEW_FILES = [ROOT / "Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl",
                ROOT / "Plan/evidence/thin-wire/20261116-running-wide-exploration/review-windows.jsonl"]
USER_ENDPOINTS = {2: ([27.33, -10.40, 9.27], [30.32, -2.53, 10.56]),
                  3: ([35.28, -12.84, 12.74], [38.39, -4.87, 13.85])}
RADII = (0.05, 0.10, 0.15)
BIN_M = 1.0
EDGE_MARGIN = 1.0
ENDS = (100, 200, 280)

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def axis_from(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = b - a
    return a, v / np.linalg.norm(v), float(np.linalg.norm(v))


def basis(unit):
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(unit, up)
    side /= np.linalg.norm(side)
    vertical = np.cross(side, unit)
    return side, vertical


def review_endpoints():
    result = {}
    for path in REVIEW_FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("first_frame") == 151 and row.get("last_frame") == 200 and row.get("result"):
                result[row["session"]] = row["result"]["endpoints_m"]
    return result


def bin_counts(xyz, valid, frames, axis_a, unit, length, radius):
    """逐 1 m 分箱：在该箱内用中位偏移把走廊对准局部线带，再统计半径 radius 内的点。"""
    side, vertical = basis(unit)
    rel = xyz - axis_a
    t = rel @ unit
    lat = rel @ side
    vert = rel @ vertical
    dist = np.hypot(lat, vert)
    bins = []
    for lo in np.arange(0.0, length + 1e-9, BIN_M):
        inside = valid & (t >= lo) & (t < lo + BIN_M) & (dist <= 0.4)
        if inside.sum() >= 3:
            d_lat = float(np.median(lat[inside]))
            d_vert = float(np.median(vert[inside]))
        else:
            d_lat = d_vert = 0.0
        centre = axis_a + (lo + BIN_M / 2) * unit + d_lat * side + d_vert * vertical
        rel_centre = xyz - centre
        tt = rel_centre @ unit
        dd = np.linalg.norm(rel_centre - tt[:, None] * unit, axis=1)
        mask = valid & (t >= lo) & (t < lo + BIN_M) & (dd <= radius)
        bins.append({"lo_m": float(lo), "hi_m": float(lo + BIN_M),
                     "count": int(mask.sum()),
                     "frames": int(np.unique(frames[mask]).size),
                     "inner": bool(lo >= EDGE_MARGIN - 1e-9 and lo + BIN_M <= length - EDGE_MARGIN + 1e-9),
                     "offset_lat_m": d_lat, "offset_vert_m": d_vert})
    return bins


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    pcaps = sorted(DATA.glob("*/raw/lidar.pcap"), key=lambda p: p.parent.parent.name)
    assert len(pcaps) == 9
    cfg = thin_wire.load_config()
    fit = review_endpoints()
    sessions = []
    manifest_inputs = []

    for session, path in enumerate(pcaps, 1):
        scan = decoder.scan_pcap(path)
        manifest_inputs.append({"session": session, "path": str(path), "sha256": sha256(path),
                                "scan_warnings": scan.warnings})

    for session in range(2, 9):
        path = pcaps[session - 1]
        scan = decoder.scan_pcap(path)
        packets = thin_wire.packet_timeline(scan, cfg)
        a, unit, length = axis_from(*fit[session])
        selected, info = thin_wire.select_window(packets, 200, 5.0, cfg)
        if info["time_quality"] != "ok":
            selected, info = thin_wire.select_window(packets, 250, 5.0, cfg)
        data = thin_wire.decode_window(path, scan, selected, cfg)
        xyz = data["points"][:, :3]
        valid = data["valid_mask"]
        frames = data["frame_indices"]
        centre = np.mean(np.asarray(fit[session], float), axis=0)
        entry = {
            "session": session, "mean_range_m": float(np.linalg.norm(centre)),
            "fit_endpoints_m": fit[session], "fit_length_m": length,
            "user_length_m": (None if session not in USER_ENDPOINTS else float(
                np.linalg.norm(np.asarray(USER_ENDPOINTS[session][1], float) -
                               np.asarray(USER_ENDPOINTS[session][0], float)))),
            "end_frame": info["end_frame"], "actual_span_s": info["actual_span_s"],
            "window_packets": int(info["packet_count"]),
            "window_valid_points": int(valid.sum()),
            "bins": bin_counts(xyz, valid, frames, a, unit, length, RADII[1]),
        }
        for radius in RADII:
            b = bin_counts(xyz, valid, frames, a, unit, length, radius)
            inner = [x["count"] for x in b if x["inner"]]
            entry[f"r{radius:g}_inner_points"] = int(sum(inner))
            span = length - 2 * EDGE_MARGIN
            entry[f"r{radius:g}_per_m_5s"] = float(sum(inner) / span) if span > 0 else None
            entry[f"r{radius:g}_per_m_frame"] = float(sum(inner) / span / max(len(np.unique(frames)), 1))
            entry[f"r{radius:g}_median_bin"] = float(np.median(inner)) if inner else None
            entry[f"r{radius:g}_empty_bins"] = int(sum(1 for x in inner if x == 0))
            entry[f"r{radius:g}_inner_bins"] = len(inner)
            entry[f"r{radius:g}_bins"] = b

        # 分时长：同一 1 m 走廊在不同累积时长下的点数
        gaps = []
        for duration in (None, 0.5, 1.0, 2.0, 5.0):
            pkts, meta = thin_wire.select_window(packets, info["end_frame"], duration, cfg)
            ids = np.fromiter((p.index for p in pkts), dtype=np.int64)
            mask = valid & np.isin(data["packet_indices"], ids)
            sub = {"duration": "single_frame" if duration is None else duration,
                   "span_s": meta["actual_span_s"], "packets": int(meta["packet_count"])}
            for radius in RADII:
                b = bin_counts(xyz, mask, frames, a, unit, length, radius)
                inner = [x["count"] for x in b if x["inner"]]
                sub[f"r{radius:g}_per_m"] = float(sum(inner) / (length - 2 * EDGE_MARGIN))
                sub[f"r{radius:g}_median_bin"] = float(np.median(inner)) if inner else None
            gaps.append(sub)
        entry["durations"] = gaps
        sessions.append(entry)
        print(f"session {session} ({entry['mean_range_m']:.1f} m): "
              f"r0.1 {entry['r0.1_per_m_5s']:.1f} pts/m/5s, bins {entry['r0.1_inner_bins']}", flush=True)

    # 固定物理绳长的第二段对照（用户端点）
    s2 = next(s for s in sessions if s["session"] == 2)
    a, unit, length = axis_from(*USER_ENDPOINTS[2])
    path = pcaps[1]
    scan = decoder.scan_pcap(path)
    packets = thin_wire.packet_timeline(scan, cfg)
    selected, info = thin_wire.select_window(packets, 200, 5.0, cfg)
    data = thin_wire.decode_window(path, scan, selected, cfg)
    xyz = data["points"][:, :3]
    valid = data["valid_mask"]
    frames = data["frame_indices"]
    user_axis = {"length_m": length, "endpoints_m": USER_ENDPOINTS[2]}
    for radius in RADII:
        b = bin_counts(xyz, valid, frames, a, unit, length, radius)
        inner = [x["count"] for x in b if x["inner"]]
        user_axis[f"r{radius:g}_inner_points"] = int(sum(inner))
        user_axis[f"r{radius:g}_per_m_5s"] = float(sum(inner) / (length - 2))
        user_axis[f"r{radius:g}_bins"] = b
    s2["user_axis"] = user_axis

    (OUT / "metrics.json").write_text(json.dumps(
        {"sessions": sessions, "bin_m": BIN_M, "radii_m": RADII,
         "edge_margin_m": EDGE_MARGIN, "end_points": list(ENDS)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "label": "REAL_PCAP_DIAGNOSTIC",
        "inputs": manifest_inputs,
        "axis_source": "review-window refits (20261116-far-rope-exploration / running-wide-exploration); "
                       "sessions 2/3 also user point-cloud markings",
        "script_sha256": sha256(Path(__file__)),
        "method": "逐 1 m 分箱；箱内用 0.4 m 管中位偏移把走廊对准局部线带，再统计半径 r 内有效回波；"
                  "两端各排除 1 m（拉绳人员）另给全段计数",
        "notes": "计数含端部人员与背景，不是已确认绳体点、检测率或识别量程验收。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 图 1：第 2 段逐米点数（用户端点轴，8.5 m）
    rows = [b for b in s2["user_axis"]["r0.1_bins"]]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    xs = [b["lo_m"] + 0.5 for b in rows]
    ax.bar(xs, [b["count"] for b in rows], width=0.8, color="#0f9d58", label="±0.10 m 局部走廊")
    ax.axvspan(0, EDGE_MARGIN, color="#999999", alpha=0.18, label="两端各 1 m（人员区）")
    ax.axvspan(s2["user_axis"]["length_m"] - EDGE_MARGIN, s2["user_axis"]["length_m"],
               color="#999999", alpha=0.18)
    ax.set(xlabel="沿绳位置（m，0 = 你标记的端点 A）", ylabel="5 秒窗口内有效回波数",
           title=f"第 2 段（约 {s2['mean_range_m']:.1f} m，绳长 {s2['user_axis']['length_m']:.2f} m）逐米点数")
    ax.grid(alpha=0.2); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "第2段逐米点数.png", dpi=165); plt.close(fig)

    # 图 2：每米点数随距离
    fig, ax = plt.subplots(figsize=(9, 4.2))
    dist = [s["mean_range_m"] for s in sessions]
    for radius, color in zip(RADII, ("#1f6feb", "#0f9d58", "#d98324")):
        vals = [s[f"r{radius:g}_per_m_5s"] for s in sessions]
        ax.plot(dist, vals, "o-", color=color, label=f"±{radius:.2f} m：每米 5 秒点数")
    ax.set(xlabel="绳中心距雷达（m）", ylabel="每米有效回波数 / 5 秒", yscale="log",
           title="同一 1 m 窗口在不同距离的绳上点数")
    ax.grid(alpha=0.2, which="both"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "距离与每米点数.png", dpi=165); plt.close(fig)


if __name__ == "__main__":
    main()

