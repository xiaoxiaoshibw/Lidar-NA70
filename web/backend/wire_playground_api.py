"""WebUI API for the unified prior-free playground wire core (`na70_core.wire`).

Serves precomputed causal A/B evidence bundles and on-demand single-window /
short-range runs through the exact same `PlaygroundWireEngine` used offline and
in the UDP 2368 live viewer.  Frontend never recomputes detection.

All real-PCAP outputs remain REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading
import time

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
import numpy as np

from na70_core.wire import (
    AIRBORNE_SCENARIO_BUILDERS,
    AIRBORNE_SIM_CLASSIFICATION,
    AVOIDANCE_READINESS_LABEL,
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
    PlaygroundWireEngine,
    build_airborne_scenario,
    compute_packet_time_offsets,
    load_airborne_wire_config,
    load_playground_wire_config,
    run_airborne_scenario,
    transform_points_between_poses,
    undistort_frame_points_se3,
)
from na70_core.wire.ego_motion import EgoPoseBuffer, validate_ego_pose_sample
from . import decoder


SCHEMA_VERSION = "wire-playground-web-v1"
VALID_MODES = (
    "mode_a_dynamic",
    "mode_a_nodeskew_dynamic",
    "mode_a_f05",
    "mode_a_f10",
    "mode_a_deskew_f08",
    "mode_a_deskew_f10",
    "mode_b_self_bootstrap",
)


def select_playground_causal_row(
    rows: list[dict],
    frame: int,
    max_direct_age_frames: int = 10,
) -> dict:
    """Strictly causal per-frame lookup: never reads rows with row['frame'] > frame."""
    latest = None
    last_direct = None
    for row in rows:
        if int(row["frame"]) > frame:
            break
        latest = row
        if row.get("status") == PLAYGROUND_STATUS_MEASURED:
            last_direct = int(row["frame"])

    if latest is None:
        return {
            "status": PLAYGROUND_STATUS_NO_TARGET,
            "transition": None,
            "evidence_role": "UNKNOWN",
            "is_causal": True,
            "query_frame": int(frame),
            "source_frame": None,
            "last_direct_frame": None,
            "direct_age_frames": None,
            "deskew_applied": False,
            "deskew_velocity_mps": None,
            "deskew_speed_perp_mps": None,
            "deskew_window_frames": 0,
            "deskew_fallback_reason": "NO_UPDATE_YET",
            "window_policy_reason": "NO_UPDATE_YET",
            "measurement_time_s": None,
            "reason": "NO_UPDATE_YET",
        }

    st = latest.get("status", PLAYGROUND_STATUS_NO_TARGET)
    if st in (PLAYGROUND_STATUS_BOOTSTRAP, PLAYGROUND_STATUS_NO_TARGET, PLAYGROUND_STATUS_TENTATIVE, PLAYGROUND_STATUS_LOST):
        return {
            **latest,
            "query_frame": int(frame),
            "source_frame": int(latest["frame"]),
            "last_direct_frame": last_direct,
            "direct_age_frames": None if last_direct is None else int(frame - last_direct),
            "is_causal": True,
        }

    if last_direct is None:
        return {
            **latest,
            "status": PLAYGROUND_STATUS_LOST,
            "evidence_role": "UNKNOWN",
            "measured_segment_m": None,
            "predicted_segment_m": None,
            "box_corners": None,
            "query_frame": int(frame),
            "source_frame": int(latest["frame"]),
            "last_direct_frame": None,
            "direct_age_frames": None,
            "reason": "NO_DIRECT_FIT",
            "is_causal": True,
        }

    age = int(frame - last_direct)
    if age > max_direct_age_frames:
        return {
            "schema_version": latest.get("schema_version"),
            "frame": int(frame),
            "query_frame": int(frame),
            "source_frame": int(latest["frame"]),
            "status": PLAYGROUND_STATUS_LOST,
            "transition": "EXPIRED",
            "evidence_role": "UNKNOWN",
            "geometry_class": None,
            "identity_status": "NOT_EVALUATED",
            "is_causal": True,
            "last_direct_frame": last_direct,
            "direct_age_frames": age,
            "window_frames_requested": latest.get("window_frames_requested"),
            "window_frames_actual": latest.get("window_frames_actual"),
            "window_policy_reason": latest.get("window_policy_reason"),
            "window_start_frame": latest.get("window_start_frame"),
            "window_end_frame": latest.get("window_end_frame"),
            "window_span_s": latest.get("window_span_s"),
            "ground_status": latest.get("ground_status"),
            "ground_reliable_max_range_m": latest.get("ground_reliable_max_range_m"),
            "measured_segment_m": None,
            "predicted_segment_m": None,
            "forecast_endpoints_m": None,
            "holder_candidates": [],
            "deskew_applied": False,
            "deskew_velocity_mps": None,
            "deskew_speed_perp_mps": None,
            "deskew_window_frames": 0,
            "deskew_fallback_reason": "DIRECT_AGE_EXCEEDED",
            "measurement_time_s": None,
            "moving_objects": latest.get("moving_objects", []),
            "moving_object_summary": latest.get("moving_object_summary"),
            "reason": "DIRECT_AGE_EXCEEDED",
        }

    # Between two 5-frame updates, mark held direct measurement explicitly so the
    # viewer distinguishes the update tick from inter-tick hold while never
    # inventing a new direct fit.
    out = dict(latest)
    out["query_frame"] = int(frame)
    out["source_frame"] = int(latest["frame"])
    out["last_direct_frame"] = last_direct
    out["direct_age_frames"] = age
    out["is_causal"] = True
    if st == PLAYGROUND_STATUS_MEASURED and frame > int(latest["frame"]):
        out["display_note"] = "HELD_BETWEEN_UPDATES"
    return out


def _find_latest_evidence_dir(project_root: Path) -> Path | None:
    parent = project_root / "Plan/evidence/thin-wire"
    if not parent.is_dir():
        return None
    candidates = []
    for p in parent.iterdir():
        if not p.is_dir() or not (p / "manifest.json").is_file():
            continue
        if p.name.endswith("-modeb-far-v8"):
            candidates.append((p.name[:8], 7, p))
        elif p.name.endswith("-short-axial-v7"):
            candidates.append((p.name[:8], 6, p))
        elif p.name.endswith("-length-lock-v6"):
            candidates.append((p.name[:8], 5, p))
        elif p.name.endswith("-opt-v5"):
            candidates.append((p.name[:8], 4, p))
        elif p.name.endswith("-opt-v4"):
            candidates.append((p.name[:8], 3, p))
        elif p.name.endswith("-adaptive-window-v1"):
            candidates.append((p.name[:8], 2, p))
        elif p.name.endswith("-velocity-deskew-v1"):
            candidates.append((p.name[:8], 1, p))
        elif p.name.endswith("-prior-free-ab-v1"):
            candidates.append((p.name[:8], 0, p))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2].name))
    return candidates[-1][2]


def create_wire_playground_router(project_root: Path) -> APIRouter:
    router = APIRouter(prefix="/api/wire/playground")
    root = project_root.resolve()
    captures_dir = (root / "radar_capture_data/20261116").resolve()
    cfg = load_playground_wire_config()
    bg_lock = threading.Lock()
    cached_bg: dict[str, object] = {}

    def evidence_dir() -> Path:
        found = _find_latest_evidence_dir(root)
        if found is None:
            raise HTTPException(503, "无先验追踪证据目录尚不可用，请先运行 run_playground_wire_tracker.py")
        return found

    @lru_cache(maxsize=8)
    def load_mode_bundle(bundle_path: str, mtime_ns: int) -> dict:
        return json.loads(Path(bundle_path).read_text(encoding="utf-8"))

    @lru_cache(maxsize=9)
    def verified_scan(path_str: str, size: int, mtime_ns: int, expected_sha: str | None):
        path = Path(path_str)
        if expected_sha:
            h = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != expected_sha:
                raise HTTPException(409, "原始采集文件 SHA-256 与清单不一致")
        return decoder.scan_pcap(path)

    def resolve_session_pcap(session: int, manifest: dict | None = None) -> tuple[Path, str | None]:
        if not 1 <= session <= 9:
            raise HTTPException(404, "会话编号必须在 1–9")
        if not captures_dir.is_dir():
            raise HTTPException(503, "原始采集目录不可用")
        dirs = sorted(p for p in captures_dir.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
        if len(dirs) < session:
            raise HTTPException(503, "原始采集目录不完整")
        pcap = (dirs[session - 1] / "raw/lidar.pcap").resolve()
        if not pcap.is_relative_to(captures_dir) or not pcap.is_file():
            raise HTTPException(503, "原始采集文件不可用")
        expected_sha = None
        if manifest and isinstance(manifest.get("inputs"), list) and len(manifest["inputs"]) >= session:
            expected_sha = manifest["inputs"][session - 1].get("sha256")
        return pcap, expected_sha

    def get_mode_data(mode: str) -> tuple[Path, dict, dict]:
        if mode not in VALID_MODES:
            raise HTTPException(400, f"未知模式 {mode}，可选 {VALID_MODES}")
        edir = evidence_dir()
        manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8"))
        tracks_file = edir / mode / "tracks.json"
        if not tracks_file.is_file():
            raise HTTPException(503, f"模式 {mode} 追踪文件缺失")
        stat = tracks_file.stat()
        bundle = load_mode_bundle(str(tracks_file), stat.st_mtime_ns)
        return edir, manifest, bundle

    def get_mode_a_bg_frames(manifest: dict | None) -> list[np.ndarray]:
        with bg_lock:
            if "frames" in cached_bg:
                return cached_bg["frames"]  # type: ignore[return-value]
            s1_pcap, s1_sha = resolve_session_pcap(1, manifest)
            st = s1_pcap.stat()
            scan = verified_scan(str(s1_pcap), st.st_size, st.st_mtime_ns, s1_sha)
            frames = []
            with s1_pcap.open("rb") as fh:
                for i in range(min(300, len(scan.frames))):
                    if scan.frames[i]["complete"]:
                        frames.append(decoder.decode_frame(s1_pcap, scan.frames[i], 1, source=fh)[:, :3])
            cached_bg["frames"] = frames
            return frames

    @router.get("/capabilities")
    def capabilities():
        edir = _find_latest_evidence_dir(root)
        available = [
            m for m in VALID_MODES
            if edir is not None and (edir / m / "tracks.json").is_file()
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "config_schema_version": cfg.schema_version,
            "config_sha256": cfg.sha256(),
            "identity_status": "NOT_EVALUATED",
            "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
            "available_modes": available if available else list(VALID_MODES),
            "evidence_dir": edir.name if edir else None,
            "evidence_ready": edir is not None,
            "max_direct_age_frames": cfg.tracking.max_direct_age_frames,
            "deskew_enabled": cfg.deskew.enabled,
            "deskew_window_frames": cfg.deskew.window_frames,
            "window_policy_adaptive": cfg.deskew.adaptive_window_enabled,
            "packet_time_enabled": cfg.deskew.packet_time_enabled,
            "velocity_refine_enabled": cfg.deskew.velocity_refine_enabled,
            "use_kalman_filter": cfg.tracking.use_kalman_filter,
            "max_tracks": cfg.tracking.max_tracks,
            "ground_profile_max_range_m": cfg.ground.profile_max_range_m,
            "ego_motion_enabled": cfg.ego_motion.enabled,
            "window_init_frames": cfg.window.init_frames,
            "window_init_short_fallback_frames": cfg.window.init_short_fallback_frames,
            "window_max_frames": cfg.window.max_frames,
            "scene_objects_enabled": bool(cfg.semantics.scene_objects_enabled),
            "scene_objects_fg_model_file": str(cfg.semantics.scene_objects_fg_model_file),
        }

    @router.get("/overview")
    def overview(mode: str = Query("mode_a_dynamic")):
        edir, manifest, bundle = get_mode_data(mode)
        sessions_out = []
        for entry in bundle.get("sessions", []):
            s_num = int(entry["session"])
            total_frames = None
            for inp in manifest.get("inputs", []):
                if inp.get("session") == s_num:
                    total_frames = inp.get("total_frames")
                    break
            sessions_out.append({
                "session": s_num,
                "name": entry["session_name"],
                "start_frame": entry.get("start_frame", 0),
                "total_frames": total_frames,
                "background_voxels": entry.get("background_voxels"),
                "ground": entry.get("ground"),
                "summary": entry.get("summary"),
                "invariant_passed": entry.get("invariant_audit", {}).get("passed", False),
                "update_frames": [int(r["frame"]) for r in entry.get("track_rows", [])],
            })
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
            "identity_status": "NOT_EVALUATED",
            "evidence_dir": edir.name,
            "mode": mode,
            "config_sha256": bundle.get("config_sha256", cfg.sha256()),
            "max_direct_age_frames": cfg.tracking.max_direct_age_frames,
            "sessions": sessions_out,
        }

    @router.get("/sessions/{session}/frame")
    def session_frame(
        session: int,
        frame: int = Query(0, ge=0),
        mode: str = Query("mode_a_dynamic"),
    ):
        _, manifest, bundle = get_mode_data(mode)
        matches = [s for s in bundle.get("sessions", []) if int(s["session"]) == session]
        if len(matches) != 1:
            raise HTTPException(404, "会话不存在")
        entry = matches[0]
        rows = entry.get("track_rows", [])
        if mode.startswith("mode_a") and session == 1 and frame < 300:
            result = {
                "status": PLAYGROUND_STATUS_BOOTSTRAP,
                "transition": "BACKGROUND_TRAINING",
                "evidence_role": "UNKNOWN",
                "is_causal": True,
                "query_frame": int(frame),
                "source_frame": None,
                "last_direct_frame": None,
                "direct_age_frames": None,
                "ground_status": entry.get("ground", {}).get("status", "GROUND_UNKNOWN"),
                "reason": "BACKGROUND_TRAINING_0_299",
            }
        else:
            result = select_playground_causal_row(rows, frame, cfg.tracking.max_direct_age_frames)
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
            "identity_status": "NOT_EVALUATED",
            "mode": mode,
            "session": session,
            "session_name": entry["session_name"],
            "ground": entry.get("ground"),
            "max_direct_age_frames": cfg.tracking.max_direct_age_frames,
            "result": result,
        }

    @router.get("/sessions/{session}/cloud")
    def session_cloud(
        session: int,
        end_frame: int = Query(0, ge=0),
        count: int = Query(5, ge=1, le=20),
    ):
        edir = _find_latest_evidence_dir(root)
        manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8")) if edir else None
        pcap, expected_sha = resolve_session_pcap(session, manifest)
        st = pcap.stat()
        scan = verified_scan(str(pcap), st.st_size, st.st_mtime_ns, expected_sha)
        if end_frame >= len(scan.frames):
            raise HTTPException(400, "播放帧超出录制范围")
        begin = max(0, end_frame - count + 1)
        frame_ids = [i for i in range(begin, end_frame + 1) if scan.frames[i]["complete"]]
        chunks = []
        with pcap.open("rb") as fh:
            for i in frame_ids:
                xyz = decoder.decode_frame(pcap, scan.frames[i], 1, source=fh)[:, :3]
                valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
                chunks.append(np.ascontiguousarray(xyz[valid], dtype="<f4"))
        points = np.concatenate(chunks) if chunks else np.empty((0, 3), dtype="<f4")
        return Response(
            points.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Point-Count": str(len(points)),
                "X-Frame-Start": str(begin),
                "X-Frame-End": str(end_frame),
                "X-Frame-Count": str(len(frame_ids)),
                "X-Frame-Skipped": str(end_frame - begin + 1 - len(frame_ids)),
                "X-Total-Frames": str(len(scan.frames)),
                "X-Window-Contains-Future": "false",
                "Cache-Control": "no-store",
            },
        )

    @router.post("/run")
    def run_live_slice(payload: dict):
        """Trigger the unified na70_core.wire engine directly on a bounded causal frame slice."""
        if not isinstance(payload, dict):
            raise HTTPException(422, "请求体必须是 JSON 对象")
        session = payload.get("session")
        end_frame = payload.get("end_frame")
        span_frames = payload.get("span_frames", 25)
        fixed_window = payload.get("fixed_window_frames")
        deskew_enabled = payload.get("deskew_enabled")
        if type(session) is not int or not 1 <= session <= 9:
            raise HTTPException(422, "session 必须是 1–9 的整数")
        if type(end_frame) is not int or end_frame < 0:
            raise HTTPException(422, "end_frame 必须是非负整数")
        if type(span_frames) is not int or not 5 <= span_frames <= 120:
            raise HTTPException(422, "span_frames 必须在 5–120 之间")
        if fixed_window is not None and (type(fixed_window) is not int or not 1 <= fixed_window <= 15):
            raise HTTPException(422, "fixed_window_frames 必须在 1–15 之间")
        if deskew_enabled is not None and type(deskew_enabled) is not bool:
            raise HTTPException(422, "deskew_enabled 必须是布尔值")

        edir = _find_latest_evidence_dir(root)
        manifest = json.loads((edir / "manifest.json").read_text(encoding="utf-8")) if edir else None
        pcap, expected_sha = resolve_session_pcap(session, manifest)
        st = pcap.stat()
        scan = verified_scan(str(pcap), st.st_size, st.st_mtime_ns, expected_sha)
        if end_frame >= len(scan.frames):
            raise HTTPException(400, "end_frame 超出录制长度")

        bg_frames = get_mode_a_bg_frames(manifest)
        start_f = max(300 if session == 1 else 0, end_frame - span_frames + 1)
        run_cfg = cfg if deskew_enabled is None else load_playground_wire_config(
            overrides={"deskew": {"enabled": deskew_enabled}}
        )
        t0 = time.perf_counter()
        eng = PlaygroundWireEngine(run_cfg, fixed_window_frames=fixed_window, include_refs=True)
        eng.seed_external_background(bg_frames)
        rows = []
        frame_cloud_map: dict[int, np.ndarray] = {}
        with pcap.open("rb") as fh:
            for i in range(start_f, end_frame + 1):
                meta = scan.frames[i]
                if not meta["complete"]:
                    continue
                pts4 = decoder.decode_frame(pcap, meta, 1, source=fh)
                xyz = pts4[:, :3]
                intensity = pts4[:, 3] if pts4.shape[1] >= 4 else None
                frame_cloud_map[i] = xyz
                pt_offsets = compute_packet_time_offsets(
                    len(xyz),
                    packet_capture_times=meta.get("packet_capture_times"),
                    nominal_frame_dt_s=0.1,
                )
                t_start = float(meta["time"])
                span = (
                    max(0.0, min(0.20, float(meta["end_time"] - meta["capture_time"])))
                    if ("end_time" in meta and "capture_time" in meta)
                    else 0.0
                )
                row = eng.ingest_frame(
                    i, t_start + span, xyz,
                    intensity=intensity,
                    point_time_offsets_s=pt_offsets,
                    force_update=(i == end_frame),
                )
                if row is not None:
                    rows.append(row)
        latest = rows[-1] if rows else None

        # Materialize outside-box and body support 3D points strictly from raw decoded refs
        body_pts = []
        outside_pts = []
        if latest and latest.get("body_support_refs"):
            for fi, pi in latest["body_support_refs"][:1500]:
                arr = frame_cloud_map.get(fi)
                if arr is not None and 0 <= pi < len(arr):
                    body_pts.append([float(v) for v in arr[pi]])
        if latest and latest.get("outside_box_refs"):
            for fi, pi in latest["outside_box_refs"][:1500]:
                arr = frame_cloud_map.get(fi)
                if arr is not None and 0 <= pi < len(arr):
                    outside_pts.append([float(v) for v in arr[pi]])

        return {
            "schema_version": SCHEMA_VERSION,
            "classification": "REAL_PCAP_DIAGNOSTIC / DEVELOPMENT / NOT_EVALUATED",
            "identity_status": "NOT_EVALUATED",
            "config_sha256": eng.config_sha256,
            "deskew_enabled": run_cfg.deskew.enabled,
            "session": session,
            "start_frame": start_f,
            "end_frame": end_frame,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ground": eng.ground_model.to_dict(),
            "latest": latest,
            "body_support_points": body_pts,
            "outside_box_points": outside_pts,
            "update_count": len(rows),
        }

    # ------------------------------------------------------------------
    # Airborne 200 m+ 6-DoF SIL obstacle-avoidance endpoints (SYNTHETIC)
    # ------------------------------------------------------------------
    airborne_lock = threading.Lock()
    airborne_cache: dict[tuple[str, bool], dict] = {}
    airborne_cfg = load_airborne_wire_config()

    def _get_airborne_run(scenario_id: str, intra_deskew: bool) -> dict:
        if scenario_id not in AIRBORNE_SCENARIO_BUILDERS:
            raise HTTPException(
                404,
                f"未知机载仿真场景 {scenario_id!r}，可选：{list(AIRBORNE_SCENARIO_BUILDERS.keys())}",
            )
        key = (scenario_id, bool(intra_deskew))
        with airborne_lock:
            cached = airborne_cache.get(key)
        if cached is not None:
            return cached
        sc = build_airborne_scenario(scenario_id)
        res = run_airborne_scenario(
            sc,
            cfg=airborne_cfg,
            intra_deskew=bool(intra_deskew),
            audit_prefix_causality=False,
        )
        # Pre-build causal per-frame pose buffer snapshots for cloud rendering
        # (only uses poses up to each frame's own timestamp — strictly causal).
        eff_ab = airborne_cfg.effective_airborne
        pose_buf = EgoPoseBuffer(
            max_samples=eff_ab.pose_buffer_max_samples,
            max_sync_error_s=airborne_cfg.ego_motion.max_sync_error_s,
            max_pose_rms_m=airborne_cfg.ego_motion.max_pose_rms_m,
            max_interp_gap_s=eff_ab.pose_buffer_max_interp_gap_s,
        )
        for t_i, p_i in sc.initial_ins_poses:
            pose_buf.push(t_i, p_i)
        frame_clouds: dict[int, tuple[np.ndarray, object | None, bool]] = {}
        for fr in sc.frames:
            for t_i, p_i in fr.ins_poses_since_prev:
                pose_buf.push(t_i, p_i)
            pts4 = np.asarray(fr.points_xyzi, dtype=np.float32)
            ok_pose, _ = validate_ego_pose_sample(
                fr.ego_pose_end,
                max_sync_error_s=airborne_cfg.ego_motion.max_sync_error_s,
                max_pose_rms_m=airborne_cfg.ego_motion.max_pose_rms_m,
            )
            if bool(intra_deskew) and ok_pose and len(pts4) > 0 and fr.point_time_offsets_s is not None:
                u_xyz, applied, _, _ = undistort_frame_points_se3(
                    pts4[:, :3].astype(np.float64),
                    fr.point_time_offsets_s,
                    fr.time_s,
                    pose_buf,
                    ref_pose=fr.ego_pose_end,
                    max_offset_span_s=eff_ab.intra_frame_max_offset_span_s,
                )
                if applied:
                    pts4 = pts4.copy()
                    pts4[:, :3] = u_xyz.astype(np.float32)
            frame_clouds[int(fr.frame_index)] = (pts4, fr.ego_pose_end if ok_pose else None, bool(ok_pose))

        entry = {
            "scenario": sc,
            "result": res,
            "frame_clouds": frame_clouds,
            "intra_deskew": bool(intra_deskew),
        }
        with airborne_lock:
            if len(airborne_cache) >= 32:
                airborne_cache.pop(next(iter(airborne_cache)))
            airborne_cache[key] = entry
        return entry

    @router.get("/airborne/scenarios")
    def airborne_list_scenarios():
        items = []
        for sid in AIRBORNE_SCENARIO_BUILDERS:
            sc = build_airborne_scenario(sid)
            items.append({
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "description": sc.description,
                "frame_count": len(sc.frames),
                "nominal_fps": sc.nominal_fps,
                "expected_wire_count": len(sc.frames[0].gt_wires_sensor) if sc.frames else 0,
                "has_fault_injection": any(fr.expected_fault_unobservable for fr in sc.frames),
                "classification": AIRBORNE_SIM_CLASSIFICATION,
                "readiness_label": AVOIDANCE_READINESS_LABEL,
            })
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": AIRBORNE_SIM_CLASSIFICATION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "config_sha256": airborne_cfg.sha256(),
            "scenarios": items,
        }

    @router.get("/airborne/scenarios/{scenario_id}/overview")
    def airborne_scenario_overview(
        scenario_id: str,
        intra_deskew: bool = Query(True),
    ):
        entry = _get_airborne_run(scenario_id, intra_deskew)
        sc = entry["scenario"]
        res = entry["result"]
        rows = res["rows"]
        timeline = []
        for r in rows:
            adv = r.get("avoidance_advisory") or {}
            hlth = r.get("system_health") or {}
            haz = adv.get("primary_hazard") or {}
            timeline.append({
                "frame": int(r["frame"]),
                "time_s": r.get("time_s"),
                "status": r.get("status"),
                "active_track_count": int(r.get("active_track_count", 0) or 0),
                "alert_level": adv.get("alert_level"),
                "health_state": hlth.get("health_state"),
                "closest_range_m": haz.get("closest_range_m"),
                "conservative_clearance_m": haz.get("conservative_clearance_m"),
                "conservative_ttc_s": haz.get("conservative_ttc_s"),
                "cpa_miss_distance_m": haz.get("cpa_miss_distance_m"),
                "conservative_cpa_clearance_m": haz.get("conservative_cpa_clearance_m"),
                "tcpa_s": haz.get("tcpa_s"),
                "flyover_vertical_clearance_m": haz.get("flyover_vertical_clearance_m"),
                "conflict_geometry": haz.get("conflict_geometry"),
                "rms_orthogonal_m": r.get("rms_orthogonal_m"),
                "processing_ms": r.get("processing_ms"),
            })
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": AIRBORNE_SIM_CLASSIFICATION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "config_sha256": res["summary"]["config_sha256"],
            "scenario_id": sc.scenario_id,
            "title": sc.title,
            "description": sc.description,
            "intra_deskew": bool(intra_deskew),
            "frame_count": len(sc.frames),
            "frame_indices": [int(fr.frame_index) for fr in sc.frames],
            "nominal_fps": sc.nominal_fps,
            "expected_wire_count": len(sc.frames[0].gt_wires_sensor) if sc.frames else 0,
            "has_fault_injection": any(fr.expected_fault_unobservable for fr in sc.frames),
            "summary": res["summary"],
            "timeline": timeline,
        }

    @router.get("/airborne/scenarios/{scenario_id}/frame")
    def airborne_scenario_frame(
        scenario_id: str,
        frame: int = Query(..., ge=0),
        intra_deskew: bool = Query(True),
    ):
        entry = _get_airborne_run(scenario_id, intra_deskew)
        sc = entry["scenario"]
        if frame >= len(sc.frames):
            raise HTTPException(400, f"frame={frame} 超出场景帧数 {len(sc.frames)}")
        res = entry["result"]
        row = select_playground_causal_row(
            res["rows"],
            frame,
            max_direct_age_frames=airborne_cfg.tracking.max_direct_age_frames,
        )
        fr_obj = sc.frames[frame]
        return {
            "schema_version": SCHEMA_VERSION,
            "classification": AIRBORNE_SIM_CLASSIFICATION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "config_sha256": res["summary"]["config_sha256"],
            "scenario_id": sc.scenario_id,
            "intra_deskew": bool(intra_deskew),
            "frame": int(frame),
            "time_s": round(float(fr_obj.time_s), 6),
            "aircraft_vel_sensor_mps": [round(float(v), 3) for v in fr_obj.aircraft_vel_sensor_mps],
            "expected_fault_unobservable": bool(fr_obj.expected_fault_unobservable),
            "row": row,
        }

    @router.get("/airborne/scenarios/{scenario_id}/cloud")
    def airborne_scenario_cloud(
        scenario_id: str,
        end_frame: int = Query(..., ge=0),
        count: int = Query(3, ge=1, le=10),
        intra_deskew: bool = Query(True),
    ):
        entry = _get_airborne_run(scenario_id, intra_deskew)
        sc = entry["scenario"]
        if end_frame >= len(sc.frames):
            raise HTTPException(400, f"end_frame={end_frame} 超出场景帧数 {len(sc.frames)}")
        start_f = max(0, int(end_frame) - int(count) + 1)
        clouds = entry["frame_clouds"]
        _, dst_pose, dst_ok = clouds[int(end_frame)]
        chunks = []
        for fi in range(start_f, int(end_frame) + 1):
            pts4, src_pose, src_ok = clouds[fi]
            if len(pts4) == 0:
                continue
            if fi != int(end_frame) and dst_ok and src_ok and dst_pose is not None and src_pose is not None:
                c_copy = pts4.copy()
                c_copy[:, :3] = transform_points_between_poses(
                    pts4[:, :3].astype(np.float64), src_pose, dst_pose
                ).astype(np.float32)
                chunks.append(c_copy)
            else:
                chunks.append(pts4)
        stacked = (
            np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)
            if chunks
            else np.empty((0, 4), dtype=np.float32)
        )
        return Response(
            content=stacked.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Point-Count": str(len(stacked)),
                "X-Frame-Start": str(start_f),
                "X-Frame-End": str(int(end_frame)),
                "X-Classification": AIRBORNE_SIM_CLASSIFICATION,
                "X-Readiness-Label": AVOIDANCE_READINESS_LABEL,
                "Cache-Control": "no-store",
            },
        )

    return router
