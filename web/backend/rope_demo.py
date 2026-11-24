"""Read-only playback of the documented fixed-ROI rope experiment.

This is a bounded development-data viewer, not a live detector or a general
filesystem endpoint.  Candidate identity has not been independently reviewed.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from . import decoder


def select_causal_row(rows, frame, max_age_frames=10, update_step=None):
    """Never select future results; age derives only from last direct fit."""
    direct = {"ACQUIRED", "REACQUIRED", "TRACKING"}
    latest = None
    previous = None
    last_direct = None
    for row in rows:
        if row["frame"] > frame:
            break
        previous, latest = latest, row
        if row["status"] in direct:
            last_direct = row["frame"]
    if latest is None or last_direct is None:
        return {"status": "UNKNOWN_LINE", "reason": "NO_CURRENT_FIT"}
    age = frame - last_direct
    if age > max_age_frames or latest["status"] not in direct | {"SPARSE_FIT_HISTORY", "HELD_PREDICTED"}:
        return {"status": "UNKNOWN_LINE", "reason": "LOST_OR_EXPIRED", "last_direct_frame": last_direct, "age_frames": age}
    state = latest["status"]
    if state in direct and frame > latest["frame"]:
        state = "HELD_LAST_FIT"
    forecast = None
    if (update_step and previous and previous["status"] in direct and latest["status"] == "TRACKING"
            and latest["frame"] - previous["frame"] == update_step
            and frame < latest["frame"] + update_step and update_step <= max_age_frames):
        start = np.asarray(previous["endpoints_m"], dtype=float)
        end = np.asarray(latest["endpoints_m"], dtype=float)
        if start.shape == end.shape == (2, 3) and np.isfinite([start, end]).all():
            if np.sum((end - start[::-1]) ** 2) < np.sum((end - start) ** 2):
                start = start[::-1]
            forecast = {"target_frame": latest["frame"] + update_step,
                        "source_frames": [previous["frame"], latest["frame"]],
                        "endpoints_m": (end + (end - start)).tolist()}
    return {"status": state, "source_frame": latest["frame"], "last_direct_frame": last_direct,
            "forecast": forecast,
            "age_frames": age, "window_frames": latest["window_frames"],
            "center_m": latest["centre_m"], "endpoints_m": latest["endpoints_m"],
            "range_m": latest["range_m"]}


def create_rope_demo_router(project_root: Path) -> APIRouter:
    router = APIRouter(prefix="/api/rope-demo")
    project_root = project_root.resolve()
    display_config = json.loads(Path(__file__).with_name("rope_causal_display.yaml").read_text(encoding="utf-8-sig"))
    max_observation_age = display_config["max_observation_age_frames"]
    if not isinstance(max_observation_age, int) or max_observation_age < 0:
        raise ValueError("invalid causal display age")
    evidence = project_root / "Plan/evidence/thin-wire/20261116-fixed-rope-probe-near-v3"
    captures = (project_root / "radar_capture_data/20261116").resolve()

    @lru_cache(maxsize=9)
    def verified_scan(path: Path, size: int, mtime_ns: int, expected_hash: str):
        # The metadata key invalidates cached indexes when a recording changes.
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise HTTPException(409, "采集文件哈希与实验不一致")
        return decoder.scan_pcap(path)

    def load():
        try:
            manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
            rows = [json.loads(line) for line in (evidence / "windows.jsonl").read_text(encoding="utf-8").splitlines() if line]
            if len(manifest["inputs"]) != 9:
                raise ValueError("unexpected input count")
            return manifest, rows
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(503, "绳索实验结果不可用，请检查本机证据目录") from exc

    def session_path(manifest, session):
        if not 1 <= session <= 9:
            raise HTTPException(404, "会话不存在")
        # Only the nine enumerated session directories are allowed.  Do not
        # interpret absolute paths from the experiment JSON as file access.
        dirs = sorted(p for p in captures.iterdir() if p.is_dir() and p.name.startswith("20261116-"))
        if len(dirs) != 9:
            raise HTTPException(503, "原始采集目录不完整")
        path = (dirs[session - 1] / "raw/lidar.pcap").resolve()
        if not path.is_relative_to(captures) or not path.is_file():
            raise HTTPException(503, "原始采集文件不可用")
        recorded_name = Path(manifest["inputs"][session - 1]["path"].replace("\\", "/")).parts[-3]
        if dirs[session - 1].name != recorded_name:
            raise HTTPException(503, "采集文件与实验清单不一致")
        return path

    def rows_for_mode(rows, mode):
        if mode == "near":
            return rows
        if mode == "body":
            path = project_root / "Plan/evidence/thin-wire/20261116-body-review-v1/windows.jsonl"
            try:
                selected = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
                background = [{**r, "result": None, "track": None, "body_status": "BACKGROUND"}
                              for r in rows if r["session"] == 1]
                for row in selected:
                    result = row.get("result")
                    row["body_status"] = row["status"]
                    row["track"] = ({"status": "CANDIDATE_CURRENT", "center_m": result["center_m"],
                                     "endpoints_m": result["endpoints_m"], "missed_windows": 0}
                                    if result else None)
                return background + selected
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise HTTPException(503, "中段候选复核数据不可用") from exc
        if mode != "review":
            raise HTTPException(400, "未知回放模式")
        files = [project_root / "Plan/evidence/thin-wire/20261116-far-rope-exploration/windows.jsonl",
                 project_root / "Plan/evidence/thin-wire/20261116-running-wide-exploration/review-windows.jsonl"]
        try:
            return [r for r in rows if r["session"] == 1] + [json.loads(line) for p in files for line in p.read_text(encoding="utf-8").splitlines() if line]
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "逐包位置复核数据不可用") from exc

    @router.get("")
    def overview(mode: str = "near"):
        manifest, rows = load()
        rows = rows_for_mode(rows, mode)
        sessions = []
        for index, entry in enumerate(manifest["inputs"], 1):
            name = Path(entry["path"].replace("\\", "/")).parts[-3]
            windows = []
            for row in rows:
                if row.get("session") != index:
                    continue
                result = row.get("result")
                if result is not None:
                    result = {k: v for k, v in result.items() if k != "refs"}
                windows.append({k: row.get(k) for k in ("first_frame", "last_frame", "start_capture_s", "end_capture_s", "roi_points", "foreground_points", "track", "body_status", "reason")}
                               | {"result": result})
            sessions.append({"session": index, "name": name, "windows": windows})
        return {"status": "DEVELOPMENT_DIAGNOSTIC", "identity_status": "NOT_EVALUATED",
                "description": "离线固定区域实验，候选可能包含背景和人员，不能作为最远识别距离。",
                "roi_m": manifest["config"]["roi_m"], "sessions": sessions}

    @router.get("/duration-comparison")
    def duration_comparison():
        path = project_root / "Plan/evidence/thin-wire/20261116-window-duration-compare-v2/metrics.json"
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "积累时长对照尚不可用") from exc
        return {"status": "DEVELOPMENT_DIAGNOSTIC", "metrics": metrics}

    @router.get("/{session}/{first_frame}/cloud")
    def cloud(session: int, first_frame: int, mode: str = "near"):
        manifest, rows = load()
        rows = rows_for_mode(rows, mode)
        matches = [row for row in rows if row.get("session") == session and row.get("first_frame") == first_frame]
        if len(matches) != 1:
            raise HTTPException(404, "窗口不存在")
        result = matches[0].get("result")
        if result is None:
            return {"points": [], "refs": [], "total_points": 0, "sampled": False}
        refs = np.asarray(result["refs"], dtype=np.int64)
        if refs.ndim != 2 or refs.shape[1] != 2 or np.any(refs < 0):
            raise HTTPException(503, "候选来源记录无效")
        count = len(refs)
        if count > 5000:
            refs = refs[np.linspace(0, count - 1, 5000, dtype=int)]
        try:
            path = session_path(manifest, session)
            stat = path.stat()
            scan = verified_scan(path, stat.st_size, stat.st_mtime_ns, manifest["inputs"][session - 1]["sha256"])
            points = np.empty((len(refs), 3), dtype=np.float32)
            with path.open("rb") as stream:
                for frame in np.unique(refs[:, 0]):
                    if frame >= len(scan.frames) or not scan.frames[frame]["complete"]:
                        raise HTTPException(503, "来源帧不可用")
                    indices = np.flatnonzero(refs[:, 0] == frame)
                    decoded = decoder.decode_frame(path, scan.frames[frame], 1, source=stream)
                    point_ids = refs[indices, 1]
                    if np.any(point_ids >= len(decoded)):
                        raise HTTPException(503, "来源点索引无效")
                    points[indices] = decoded[point_ids, :3]
            return {"points": points.tolist(), "refs": refs.tolist(), "total_points": count, "sampled": count > len(refs)}
        except OSError as exc:
            raise HTTPException(503, "原始采集文件读取失败") from exc

    @router.get("/{session}/causal-track")
    def causal_track(session: int, frame: int = 0, count: int = 5):
        """Existing fixed-window causal diagnostic results, not live inference."""
        if session not in (1, 9) or count not in (5, 10) or frame < 0:
            raise HTTPException(404, "该录制没有此跟踪实验")
        manifest, _ = load()
        path = session_path(manifest, session)
        stat = path.stat()
        verified_scan(path, stat.st_size, stat.st_mtime_ns, manifest["inputs"][session - 1]["sha256"])
        track_path = project_root / f"Plan/evidence/thin-wire/20261117-causal-fix-v1/f{count:02d}-{'background' if session == 1 else 'moving'}-v2/tracks.json"
        try:
            data = json.loads(track_path.read_text(encoding="utf-8"))
            results = [r for r in data["sessions"] if r["session"] == path.parent.parent.name]
            if len(results) != 1:
                raise ValueError("missing session")
            if frame >= results[0]["frames"]:
                raise HTTPException(400, "播放帧超出录制")
            return {"quality": "DEVELOPMENT_NOT_EVALUATED", "source": "causal_offline_replay",
                    "window_frames": count, "update_step_frames": data["params"]["update_step"],
                    "config_version": display_config["version"], "max_age_frames": max_observation_age,
                    "result": ({"status": "UNKNOWN_LINE", "reason": "BACKGROUND_TRAINING"} if session == 1 and frame < 300 else select_causal_row(results[0]["track_rows"], frame, max_observation_age, data["params"]["update_step"]))}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(503, "因果回放结果不可用") from exc

    @router.get("/{session}/rolling")
    def rolling(session: int, end_frame: int = 0, count: int = 5):
        if count not in (5, 10) or end_frame < 0:
            raise HTTPException(400, "滚动窗口参数无效")
        manifest, _ = load()
        path = session_path(manifest, session)
        stat = path.stat()
        scan = verified_scan(path, stat.st_size, stat.st_mtime_ns, manifest["inputs"][session - 1]["sha256"])
        if end_frame >= len(scan.frames):
            raise HTTPException(400, "播放帧超出录制")
        begin = max(0, end_frame - count + 1)
        frames = [i for i in range(begin, end_frame + 1) if scan.frames[i]["complete"]]
        chunks = []
        with path.open("rb") as stream:
            for i in frames:
                xyz = decoder.decode_frame(path, scan.frames[i], 1, source=stream)[:, :3]
                valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
                chunks.append(np.ascontiguousarray(xyz[valid], dtype="<f4"))
        points = np.concatenate(chunks) if chunks else np.empty((0, 3), dtype="<f4")
        return Response(points.tobytes(), media_type="application/octet-stream", headers={
            "X-Point-Count": str(len(points)), "X-Frame-Start": str(begin),
            "X-Frame-End": str(end_frame), "X-Frame-Count": str(len(frames)),
            "X-Frame-Skipped": str(end_frame - begin + 1 - len(frames)),
            "X-Total-Frames": str(len(scan.frames)), "Cache-Control": "no-store",
        })

    @router.get("/{session}/{first_frame}/scene")
    def scene(session: int, first_frame: int, include_refs: bool = False, mode: str = "near",
              accumulation: str = "window", anchor: str = "causal"):
        """All finite nonzero returns from the window, in original ray order.

        Little-endian float32 XYZ.  Optional frame and point indices follow
        XYZ as float32; these integer values fit exactly in float32.  No ROI,
        downsampling, voxelization, or candidate filter is applied.
        """
        manifest, rows = load()
        rows = rows_for_mode(rows, mode)
        matches = [r for r in rows if r.get("session") == session and r.get("first_frame") == first_frame]
        if len(matches) != 1:
            raise HTTPException(404, "窗口不存在")
        last = matches[0]["last_frame"]
        if first_frame < 0 or not isinstance(last, int) or last < first_frame or last - first_frame >= 50:
            raise HTTPException(503, "窗口帧范围无效")
        if accumulation not in ("window", "1", "10", "50", "100", "200", "all") or anchor not in ("causal", "center"):
            raise HTTPException(400, "无效的叠加帧数或时间范围")
        try:
            path = session_path(manifest, session)
            stat = path.stat()
            scan = verified_scan(path, stat.st_size, stat.st_mtime_ns, manifest["inputs"][session - 1]["sha256"])
            if last >= len(scan.frames):
                raise HTTPException(503, "窗口帧范围超出录制")
            if accumulation == "window":
                begin, end = first_frame, last
            elif accumulation == "all":
                begin, end = 0, len(scan.frames) - 1 if anchor == "center" else last
            elif anchor == "causal":
                begin, end = max(0, last - int(accumulation) + 1), last
            else:
                count = min(int(accumulation), len(scan.frames))
                center = (first_frame + last) // 2
                begin = max(0, min(center - (count - 1) // 2, len(scan.frames) - count))
                end = begin + count - 1
            frames = [i for i in range(begin, end + 1) if scan.frames[i]["complete"]]
            skipped = end - begin + 1 - len(frames)
            if not frames:
                raise HTTPException(503, "所选范围没有完整帧")
            chunks = []
            with path.open("rb") as stream:
                for i in frames:
                    decoded = decoder.decode_frame(path, scan.frames[i], 1, source=stream)
                    xyz = decoded[:, :3]
                    valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
                    if include_refs:
                        ids = np.flatnonzero(valid)
                        chunk = np.column_stack((xyz[valid], np.full(ids.size, i), ids)).astype("<f4")
                    else:
                        chunk = np.ascontiguousarray(xyz[valid], dtype="<f4")
                    chunks.append(chunk)
            stride = 5 if include_refs else 3
            points = np.concatenate(chunks) if chunks else np.empty((0, stride), dtype="<f4")
            return Response(points.tobytes(), media_type="application/octet-stream", headers={
                "X-Point-Count": str(len(points)), "X-Frame-Count": str(len(frames)),
                "X-Frame-Start": str(begin), "X-Frame-End": str(end),
                "X-Frame-Skipped": str(skipped), "X-Window-Contains-Future": str(end > last).lower(),
                "X-Point-Stride": str(stride), "X-Point-Format": "float32-le",
                "X-Sampled": "false", "Cache-Control": "no-store",
            })
        except OSError as exc:
            raise HTTPException(503, "原始采集文件读取失败") from exc

    return router
