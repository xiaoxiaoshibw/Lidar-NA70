"""Full-scope showcase & interactive playback API for NA70 thin-wire + 3D dynamic target perception.

Provides unified, strictly causal access to:
  1. All 12 real-PCAP playground sessions:
       - 20261125 short-wire + rich dynamic crowd sessions (`1125_s1_static`,
         `1125_s2_receding`, `1125_s3_lateral`) under Mode M (SLAM static map
         background) and Mode B 50f (online self-bootstrap);
       - 20261116 distance-ladder & running sessions (`20261116_s1`..`s9`) under
         Mode A (empty-field background) and Mode B 50f;
  2. Deterministic SYNTHETIC airborne 200 m+ open-air obstacle-avoidance and
     playground maneuver demos (`wire_airborne_200m.yaml` + `seed_open_air_background()`
     + `summarize_wire_avoidance()`, and v9 playground IMM + 3D human benchmark);
  3. 4D XYZI binary causal point-cloud streaming (preserving true NA70 intensity),
     aligned 1125 SLAM static background context cloud, on-demand single-window
     A/B inspection, and allowlisted evidence metrics & HD comparison media.

Every real-PCAP output is explicitly stamped `REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED`.
Every synthetic scenario is explicitly stamped `SYNTHETIC` and airborne advisory outputs carry
`PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
import numpy as np
from PIL import Image

from na70_core.semantics import load_semantics_config
from na70_core.wire import (
    AVOIDANCE_READINESS_LABEL,
    EgoPoseSample,
    PLAYGROUND_STATUS_BOOTSTRAP,
    PLAYGROUND_STATUS_LOST,
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_NO_TARGET,
    PLAYGROUND_STATUS_PREDICTED,
    PlaygroundWireEngine,
    compute_packet_time_offsets,
    load_airborne_wire_config,
    load_playground_wire_config,
    summarize_wire_avoidance,
)
from . import decoder


SCHEMA_VERSION = "na70-wire-showcase-v2"
CACHE_SCHEMA_VERSION = "showcase-cache-v2"
BASEMAP_CACHE_VERSION = "basemap-v1"
REAL_EVIDENCE_LABEL = "REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED / NOT_EVALUATED"

SLAM_1125_BOUNDS = {"x_min": -28.0, "x_max": 172.0, "y_min": -135.0, "y_max": 95.0}
STATIC_1116_BOUNDS = {"x_min": -5.0, "x_max": 115.0, "y_min": -65.0, "y_max": 65.0}

SLAM_CLASS_LEGEND = [
    {"color": "#236b43", "label": "足球场草坪"},
    {"color": "#a84f3f", "label": "400m 跑道"},
    {"color": "#fde047", "label": "球门/设施"},
    {"color": "#58a4cf", "label": "周边围栏"},
    {"color": "#b49473", "label": "看台/棚架"},
    {"color": "#55688f", "label": "周边建筑"},
]

STATIC_1116_LEGEND = [
    {"color": "#224a42", "label": "操场地面 (Z<0.4m)"},
    {"color": "#4689a8", "label": "低矮围栏/设施 (0.4–2.8m)"},
    {"color": "#9b7e5c", "label": "高层/树冠/看台 (>2.8m)"},
]
SYNTH_EVIDENCE_LABEL = "SYNTHETIC / DEVELOPMENT_ONLY"
AIRBORNE_SYNTH_LABEL = f"SYNTHETIC / {AVOIDANCE_READINESS_LABEL}"

# Allowlisted media packs under Plan/evidence/thin-wire/
ALLOWED_MEDIA_PACKS: dict[str, tuple[str, set[str]]] = {
    "human3d_videos": (
        "Plan/evidence/thin-wire/20261128-human-3d-delivery/videos",
        {".mp4", ".png"},
    ),
    "v9_videos": (
        "Plan/evidence/thin-wire/20261128-imm-semantics-v9/videos",
        {".mp4", ".png"},
    ),
    "v9_charts": (
        "Plan/evidence/thin-wire/20261128-imm-semantics-v9",
        {".png"},
    ),
    "moving_v1_charts": (
        "Plan/evidence/thin-wire/20261128-moving-objects-v1",
        {".png"},
    ),
}

_S1125_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "1125_s2_receding",
        "suffix": "往远处走",
        "title": "1125 S2 · 短绳往远处走 + 全场跑者",
        "short_title": "1125 S2 往远处走",
        "subtitle": "3.45 m 持线短绳径向远离至 65 m+，含 39 条全视场动态人体/跑者轨迹（推荐首选）",
        "default_mode": "mode_m",
        "modes": ("mode_m", "mode_b_50f"),
        "recommended": True,
        "tags": ["细线v9", "3D人体", "IMM预测", "Mode M"],
    },
    {
        "key": "1125_s3_lateral",
        "suffix": "左右",
        "title": "1125 S3 · 短绳左右横移 + 密集人群",
        "short_title": "1125 S3 左右横移",
        "subtitle": "短绳横向机动与 63 条非持线动态轨迹同屏，展示多目标分离、停顿保持与抗闪烁",
        "default_mode": "mode_m",
        "modes": ("mode_m", "mode_b_50f"),
        "recommended": True,
        "tags": ["细线v9", "密集人群", "3D微云", "Mode M"],
    },
    {
        "key": "1125_s1_static",
        "suffix": "静止",
        "title": "1125 S1 · 静止短绳 + 操场背景人群",
        "short_title": "1125 S1 静止短绳",
        "subtitle": "双端持线人 100% 稳定覆盖与背景跑道行人对比",
        "default_mode": "mode_m",
        "modes": ("mode_m", "mode_b_50f"),
        "recommended": False,
        "tags": ["双持线人", "静止对照", "Mode M"],
    },
)

_S1116_META: dict[int, tuple[str, str, list[str], bool]] = {
    1: ("20261116 S1 · 空场无绳对照（0 误报验证）", "前 300 帧无绳建背景，300–595 帧验证空场 0.00% 细线与静物误报", ["空场对照", "0误报"], False),
    2: ("20261116 S2 · 31 m 近距静止长绳", "约 31 m 处约 8 m 细线静止观测，验证刚体绳长锁定", ["31m阶梯", "绳长锁定"], False),
    3: ("20261116 S3 · 40 m 静止长绳", "约 40 m 距离阶梯观测，验证双持线人剥离与低 RMS 拟合", ["40m阶梯"], False),
    4: ("20261116 S4 · 49 m 静止长绳", "约 49 m 中距阶梯观测，绳长标准差 < 0.02 m", ["49m阶梯"], False),
    5: ("20261116 S5 · 57 m 中远距静止长绳", "约 57 m 距离阶梯观测", ["57m阶梯"], False),
    6: ("20261116 S6 · 65 m 远距静止长绳", "约 65 m 远距稀疏回波自适应扩窗观测", ["65m阶梯", "远距扩窗"], False),
    7: ("20261116 S7 · 74 m 远距静止长绳", "约 74 m 远距稀疏回波观测", ["74m阶梯", "远距扩窗"], False),
    8: ("20261116 S8 · 82 m 最远实测静止长绳", "约 82 m 操场实测最远距离阶梯观测", ["82m最远实测", "远距桥接"], True),
    9: ("20261116 S9 · 高速跑动长绳 + 操场动态目标", "双人持 8.2 m 长绳变速跑动，展示 4D 速度去畸变、IMM-EKF 预测与 3D 跑者跟踪", ["高速跑动", "4D去畸变", "IMM预测"], True),
}

_MODE_LABELS: dict[str, str] = {
    "mode_m": "Mode M · SLAM 静态地图背景（零等待，推荐）",
    "mode_a": "Mode A · 同机位无绳空场背景",
    "mode_b_50f": "Mode B · 开场 50 帧纯因果自建背景",
    "mode_airborne_open_air": "Mode Airborne · 200 m+ 开放空域无背景模式",
}


def _sha256_file_fast(path: Path) -> str:
    """Fast deterministic content fingerprint (size + first/last 256 KB + mtime)."""
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    with path.open("rb") as fh:
        h.update(fh.read(262_144))
        if st.st_size > 262_144:
            fh.seek(max(0, st.st_size - 262_144))
            h.update(fh.read(262_144))
    return h.hexdigest()[:24]


def _round_nested(val: Any, ndigits: int = 4) -> Any:
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return round(val, ndigits)
    if isinstance(val, np.floating):
        f = float(val)
        return None if not math.isfinite(f) else round(f, ndigits)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.ndarray):
        return _round_nested(val.tolist(), ndigits)
    if isinstance(val, list):
        return [_round_nested(x, ndigits) for x in val]
    if isinstance(val, tuple):
        return [_round_nested(x, ndigits) for x in val]
    if isinstance(val, dict):
        return {str(k): _round_nested(v, ndigits) for k, v in val.items()}
    return val


def _compact_row(
    row: dict[str, Any],
    *,
    avoidance: dict[str, Any] | None = None,
    scene_objects_ms: float | None = None,
) -> dict[str, Any]:
    """Strip bulky raw-index arrays while keeping every visualization & telemetry field."""
    keep_keys = (
        "frame", "time_s", "status", "transition", "evidence_role", "is_causal",
        "track_id", "last_direct_frame", "direct_age_frames", "direct_hits", "miss_count",
        "track_confidence", "length_confidence", "locked_length_m", "raw_observed_span_m",
        "raw_observed_segment_m", "length_change_diagnosis", "length_constrained",
        "length_radar_dropout_likely", "center_m", "velocity_mps", "speed_mps", "direction",
        "span_m", "center_range_m", "nearest_distance_m", "measured_segment_m",
        "predicted_segment_m", "extrapolated_endpoints_m", "forecast_endpoints_m",
        "forecast_target_frame", "forecast_multistep", "imm_enabled", "imm_mode_probs",
        "imm_omega_rps", "imm_accel_mps2", "conf95_perp_m", "conf95_axial_m",
        "conf95_endpoint_m", "curve_model", "catenary_sag_m", "catenary_rms_m",
        "catenary_apex_m", "box_corners", "rms_orthogonal_m", "p95_orthogonal_m",
        "sag_amplitude_m", "coverage_fraction", "support_point_count", "occupied_bins",
        "linearity", "holder_candidates", "outside_box_count", "active_track_count",
        "ego_motion_status", "ego_motion_compensated", "window_frames_requested",
        "window_frames_actual", "window_policy_reason", "window_start_frame",
        "window_end_frame", "window_span_s", "ground_status", "ground_reliable_max_range_m",
        "foreground_points", "background_voxels", "background_mode", "radiometry_gamma",
        "online_static_cells", "deskew_applied", "deskew_eligible", "deskew_speed_perp_mps",
        "deskew_mode", "deskew_velocity_refined", "deskew_window_frames",
        "deskew_rms_raw_vs_shifted", "deskew_fallback_reason", "processing_ms",
        "semantics_enabled", "semantic_label", "semantic_confidence",
        "semantic_smoothed_label", "semantic_smoothed_confidence",
        "semantic_smoothed_probs", "runner_hijack_guard_active", "tracked_runner_count",
        "moving_objects", "moving_object_summary", "reason",
    )
    out: dict[str, Any] = {}
    for k in keep_keys:
        if k in row:
            out[k] = _round_nested(row[k], 4)
    # Keep compact secondary tracks for multi-wire display
    raw_tracks = row.get("tracks")
    if isinstance(raw_tracks, list) and len(raw_tracks) > 1:
        out["tracks"] = [
            {
                "track_id": t.get("track_id"),
                "status": t.get("status"),
                "measured_segment_m": _round_nested(t.get("measured_segment_m"), 4),
                "predicted_segment_m": _round_nested(t.get("predicted_segment_m"), 4),
                "center_range_m": _round_nested(t.get("center_range_m"), 3),
                "span_m": _round_nested(t.get("span_m"), 3),
            }
            for t in raw_tracks
        ]
    if scene_objects_ms is not None:
        out["scene_objects_ms"] = round(float(scene_objects_ms), 3)
    if avoidance is not None:
        out["avoidance"] = _round_nested(avoidance, 4)
    return out


def _avoidance_for_row(
    row: dict[str, Any],
    *,
    aircraft_velocity_sensor_mps: tuple[float, float, float] | None = None,
    safety_margin_m: float = 15.0,
) -> dict[str, Any]:
    """Compute avoidance advisory while bridging `forecast_multistep` -> `imm_forecasts`."""
    proxy = dict(row)
    if "imm_forecasts" not in proxy and row.get("forecast_multistep"):
        fms = row["forecast_multistep"]
        if isinstance(fms, list) and fms:
            proxy["imm_forecasts"] = {
                f"{item.get('horizon_s', idx)}s": {
                    "normal_conf95_m": item.get("conf95_perp_m"),
                }
                for idx, item in enumerate(fms)
                if isinstance(item, dict)
            }
    return summarize_wire_avoidance(
        proxy,
        aircraft_velocity_sensor_mps=aircraft_velocity_sensor_mps,
        safety_margin_m=safety_margin_m,
    )


def _extract_highlights(rows: list[dict[str, Any]], *, is_airborne: bool = False) -> list[dict[str, Any]]:
    """Automatically identify presentation-ready highlight keyframes from causal rows."""
    highlights: list[dict[str, Any]] = []
    used_frames: set[int] = set()

    def _add(tag: str, label: str, frame: int, detail: str) -> None:
        if frame in used_frames:
            return
        used_frames.add(frame)
        highlights.append({"tag": tag, "label": label, "frame": int(frame), "detail": detail})

    measured = [r for r in rows if r.get("status") == PLAYGROUND_STATUS_MEASURED]
    if measured:
        first_m = measured[0]
        rng = first_m.get("center_range_m")
        _add(
            "first_lock",
            "首次锁定",
            int(first_m["frame"]),
            f"帧 {first_m['frame']} · 距 {rng:.1f} m" if rng is not None else f"帧 {first_m['frame']}",
        )

    if is_airborne:
        over200 = [
            r for r in measured
            if (r.get("avoidance") or {}).get("exceeds_200m_detection")
        ]
        if over200:
            r0 = over200[0]
            adv = r0["avoidance"]
            _add(
                "over_200m",
                ">200m 首次捕获",
                int(r0["frame"]),
                f"最近 {adv['closest_range_m']:.1f} m · 净距 {adv['conservative_clearance_m']:.1f} m",
            )
        ttc_rows = [
            r for r in measured
            if (r.get("avoidance") or {}).get("conservative_ttc_s") is not None
        ]
        if ttc_rows:
            min_ttc = min(ttc_rows, key=lambda r: float(r["avoidance"]["conservative_ttc_s"]))
            adv = min_ttc["avoidance"]
            _add(
                "min_ttc",
                "最近逼近 / 最小 TTC",
                int(min_ttc["frame"]),
                f"最近 {adv['closest_range_m']:.1f} m · TTC {adv['conservative_ttc_s']:.1f} s",
            )
        rejected = [
            r for r in rows
            if str(r.get("ego_motion_status") or "").startswith("UNOBSERVABLE")
        ]
        if rejected:
            _add(
                "p6_reject",
                "P6 安全门禁拒绝",
                int(rejected[0]["frame"]),
                str(rejected[0].get("ego_motion_status")),
            )
        return highlights[:6]

    # Peak dynamic targets frame (prefer frames where wire is also measured!)
    with_objs = [r for r in rows if len(r.get("moving_objects") or ()) > 0]
    if with_objs:
        peak_obj = max(
            with_objs,
            key=lambda r: (
                len(r.get("moving_objects") or ()),
                1 if r.get("status") == PLAYGROUND_STATUS_MEASURED else 0,
            ),
        )
        n_o = len(peak_obj.get("moving_objects") or ())
        _add("peak_crowd", f"峰值动态目标 ({n_o}个)", int(peak_obj["frame"]), f"帧 {peak_obj['frame']} 同屏 {n_o} 目标")

    # Dual wire holders + active runners simultaneously
    dual_h = [
        r for r in measured
        if sum(1 for o in (r.get("moving_objects") or ()) if o.get("semantic_label") == "wire_holder") >= 2
        and int(r["frame"]) not in used_frames
    ]
    if dual_h:
        best_dh = max(dual_h, key=lambda r: len(r.get("moving_objects") or ()))
        n_all = len(best_dh.get("moving_objects") or ())
        _add("dual_holder", "双持线人+细线同框", int(best_dh["frame"]), f"帧 {best_dh['frame']} · 2 持线人 + {max(0, n_all - 2)} 动态体")

    # Stopped human retention moment
    stopped = [
        r for r in rows
        if any(o.get("motion_state") == "STOPPED_HUMAN" for o in (r.get("moving_objects") or ()))
    ]
    if stopped:
        pick_st = stopped[len(stopped) // 2]
        _add("stopped_human", "短暂停顿保持", int(pick_st["frame"]), f"帧 {pick_st['frame']} 触发 STOPPED_HUMAN")

    # Peak IMM Singer-CA / fastest wire motion
    imm_rows = [r for r in measured if isinstance(r.get("imm_mode_probs"), list) and len(r["imm_mode_probs"]) == 3]
    if imm_rows:
        peak_ca = max(imm_rows, key=lambda r: (float(r["imm_mode_probs"][2]), float(r.get("speed_mps") or 0.0)))
        ca_p = float(peak_ca["imm_mode_probs"][2])
        spd = float(peak_ca.get("speed_mps") or 0.0)
        if ca_p >= 0.22 or spd >= 1.2:
            _add("imm_maneuver", "IMM 机动峰值", int(peak_ca["frame"]), f"CA={ca_p*100:.0f}% · 线速 {spd:.2f} m/s")

    # Farthest measured wire frame
    far_rows = [r for r in measured if r.get("center_range_m") is not None]
    if far_rows:
        far_r = max(far_rows, key=lambda r: float(r["center_range_m"]))
        _add("farthest_wire", "最远实测帧", int(far_r["frame"]), f"帧 {far_r['frame']} · 距 {float(far_r['center_range_m']):.1f} m")

    return highlights[:6]


def _summarize_timeline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute concise presentation KPIs for a full session timeline."""
    non_boot = [r for r in rows if r.get("status") != PLAYGROUND_STATUS_BOOTSTRAP]
    n_upd = len(non_boot)
    n_meas = sum(1 for r in non_boot if r.get("status") == PLAYGROUND_STATUS_MEASURED)
    n_pred = sum(1 for r in non_boot if r.get("status") == PLAYGROUND_STATUS_PREDICTED)
    n_lost = sum(1 for r in non_boot if r.get("status") == PLAYGROUND_STATUS_LOST)
    ranges = [float(r["center_range_m"]) for r in non_boot if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("center_range_m") is not None]
    spans = [float(r["span_m"]) for r in non_boot if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("span_m") is not None]
    proc_ms = [float(r["processing_ms"]) for r in non_boot if r.get("processing_ms") is not None]
    sc_ms = [float(r["scene_objects_ms"]) for r in non_boot if r.get("scene_objects_ms") is not None]

    unique_obj_ids: set[str] = set()
    unique_nh_ids: set[str] = set()
    cls_obs: dict[str, int] = {"pedestrian_runner": 0, "wire_holder": 0, "UNKNOWN_MOVING": 0}
    max_concurrent = 0
    for r in non_boot:
        objs = r.get("moving_objects") or []
        max_concurrent = max(max_concurrent, len(objs))
        for o in objs:
            oid = str(o.get("object_id") or "")
            lbl = str(o.get("semantic_label") or "UNKNOWN_MOVING")
            if oid:
                unique_obj_ids.add(oid)
                if lbl != "wire_holder":
                    unique_nh_ids.add(oid)
            cls_obs[lbl] = cls_obs.get(lbl, 0) + 1

    return {
        "updates": n_upd,
        "measured_count": n_meas,
        "predicted_count": n_pred,
        "lost_count": n_lost,
        "continuity_pct": round(100.0 * (n_meas + n_pred) / max(1, n_upd), 1),
        "range_min_m": round(min(ranges), 2) if ranges else None,
        "range_median_m": round(float(np.median(ranges)), 2) if ranges else None,
        "range_max_m": round(max(ranges), 2) if ranges else None,
        "span_median_m": round(float(np.median(spans)), 2) if spans else None,
        "unique_moving_tracks": len(unique_obj_ids),
        "unique_non_holder_tracks": len(unique_nh_ids),
        "max_concurrent_objects": max_concurrent,
        "object_obs_counts": cls_obs,
        "proc_p50_ms": round(float(np.percentile(proc_ms, 50)), 2) if proc_ms else None,
        "proc_p95_ms": round(float(np.percentile(proc_ms, 95)), 2) if proc_ms else None,
        "scene_objects_p50_ms": round(float(np.percentile(sc_ms, 50)), 2) if sc_ms else None,
        "scene_objects_p95_ms": round(float(np.percentile(sc_ms, 95)), 2) if sc_ms else None,
    }


# ---------------------------------------------------------------------------
# Deterministic SYNTHETIC showcase generators (no PCAP required!)
# ---------------------------------------------------------------------------

def _build_synth_airborne_sequence(
    scenario: str,
) -> tuple[list[tuple[int, float, np.ndarray, EgoPoseSample]], dict[str, Any]]:
    """Build deterministic SYNTHETIC 200 m+ airborne open-air overhead wire sequences."""
    rng = np.random.default_rng(20261129 if scenario == "synth_airborne_235m_approach" else 20261130)
    dt_s = 0.1
    frames_out: list[tuple[int, float, np.ndarray, EgoPoseSample]] = []

    if scenario == "synth_airborne_235m_approach":
        cruise_mps = 25.0
        n_frames = 36  # 3.6 s -> aircraft moves 90 m: wire distance 235 m -> 147.5 m
        wire_world_x = 235.0
        wire_half_span_y = 26.0
        wire_world_z = 7.5
        wire_sag_m = 1.05
        # Optional second higher phase conductor at +6 m Z for multi-wire realism
        wire2_world_x = 237.5
        wire2_world_z = 13.5

        for fidx in range(n_frames):
            t_s = fidx * dt_s
            aircraft_x = cruise_mps * t_s
            pitch_deg = 1.1 * math.sin(0.35 * fidx)
            pitch = math.radians(pitch_deg)
            c, s = math.cos(pitch), math.sin(pitch)
            R_w_s = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
            t_w = np.array([aircraft_x, 0.0, 0.0], dtype=np.float64)

            # Primary overhead conductor (catenary sag)
            n_w1 = 16
            ys1 = np.sort(rng.uniform(-wire_half_span_y, wire_half_span_y, size=n_w1))
            xs1 = np.full_like(ys1, wire_world_x) + rng.normal(0.0, 0.04, size=n_w1)
            u1 = ys1 / wire_half_span_y
            zs1 = wire_world_z - wire_sag_m * (1.0 - u1 * u1) + rng.normal(0.0, 0.03, size=n_w1)
            w1_world = np.column_stack([xs1, ys1, zs1])
            i1 = rng.uniform(22.0, 48.0, size=(n_w1, 1))

            # Secondary parallel conductor (visible closer in)
            n_w2 = 12
            ys2 = np.sort(rng.uniform(-22.0, 22.0, size=n_w2))
            xs2 = np.full_like(ys2, wire2_world_x) + rng.normal(0.0, 0.04, size=n_w2)
            u2 = ys2 / 22.0
            zs2 = wire2_world_z - 0.85 * (1.0 - u2 * u2) + rng.normal(0.0, 0.03, size=n_w2)
            w2_world = np.column_stack([xs2, ys2, zs2])
            i2 = rng.uniform(18.0, 40.0, size=(n_w2, 1))

            # Distant tower silhouette far to the right (+32 m Y) + sparse terrain below (-28 m Z)
            tx = np.full(18, wire_world_x) + rng.normal(0.0, 0.35, 18)
            ty = np.full(18, 32.0) + rng.normal(0.0, 0.45, 18)
            tz = np.linspace(-26.0, 16.0, 18)
            tower_world = np.column_stack([tx, ty, tz])
            itw = rng.uniform(55.0, 110.0, size=(18, 1))

            gx = rng.uniform(aircraft_x + 40.0, aircraft_x + 260.0, size=140)
            gy = rng.uniform(-65.0, 65.0, size=140)
            gz = -28.0 + 1.2 * np.sin(0.04 * gx) + rng.normal(0.0, 0.25, size=140)
            gnd_world = np.column_stack([gx, gy, gz])
            ignd = rng.uniform(12.0, 38.0, size=(140, 1))

            pts_world = np.vstack([w1_world, w2_world, tower_world, gnd_world])
            inten = np.vstack([i1, i2, itw, ignd])
            pts_sensor = (pts_world - t_w[None, :]) @ R_w_s
            pts_4d = np.hstack([pts_sensor, inten]).astype(np.float64)

            pose = EgoPoseSample.from_matrix(
                R_w_s,
                t_w,
                time_grade="A",
                extrinsic_calibrated=True,
                sync_error_bound_s=0.001,
                pose_rms_m=0.02,
                source="SYNTHETIC_INS_GRADE_A",
            )
            frames_out.append((fidx, t_s, pts_4d, pose))

        meta = {
            "cruise_speed_mps": cruise_mps,
            "safety_margin_m": 15.0,
            "aircraft_velocity_sensor_mps": (cruise_mps, 0.0, 0.0),
        }
        return frames_out, meta

    # synth_airborne_220m_grade_c_reject: P6 safety gate demonstration
    cruise_mps = 22.0
    n_frames = 20
    for fidx in range(n_frames):
        t_s = fidx * dt_s
        aircraft_x = cruise_mps * t_s
        t_w = np.array([aircraft_x, 0.0, 0.0], dtype=np.float64)
        R_w_s = np.eye(3, dtype=np.float64)
        ys = np.sort(rng.uniform(-20.0, 20.0, size=14))
        xs = np.full_like(ys, 220.0) + rng.normal(0.0, 0.04, size=14)
        zs = 6.5 - 0.75 * (1.0 - (ys / 20.0) ** 2) + rng.normal(0.0, 0.03, size=14)
        pts_world = np.column_stack([xs, ys, zs])
        pts_sensor = pts_world - t_w[None, :]
        inten = rng.uniform(20.0, 45.0, size=(14, 1))
        pts_4d = np.hstack([pts_sensor, inten]).astype(np.float64)

        if fidx < 10:
            pose = EgoPoseSample.from_matrix(
                R_w_s, t_w, time_grade="C", extrinsic_calibrated=True,
                sync_error_bound_s=0.045, pose_rms_m=0.02, source="SYNTHETIC_HOST_TIME_GRADE_C",
            )
        else:
            pose = EgoPoseSample.from_matrix(
                R_w_s, t_w, time_grade="A", extrinsic_calibrated=False,
                sync_error_bound_s=0.001, pose_rms_m=0.02, source="SYNTHETIC_UNCALIBRATED_EXTRINSIC",
            )
        frames_out.append((fidx, t_s, pts_4d, pose))

    return frames_out, {
        "cruise_speed_mps": cruise_mps,
        "safety_margin_m": 15.0,
        "aircraft_velocity_sensor_mps": (cruise_mps, 0.0, 0.0),
    }


def _build_synth_playground_sequence() -> tuple[list[np.ndarray], list[tuple[int, float, np.ndarray]]]:
    """Build deterministic SYNTHETIC v9 playground demo (IMM maneuver + 3D humans + holders + non-human)."""
    rng = np.random.default_rng(20261128)
    # Static ground + perimeter fence
    gx, gy = np.meshgrid(np.linspace(10.0, 75.0, 36), np.linspace(-28.0, 28.0, 30))
    ground_base = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    fx = np.full(60, 72.0)
    fy = np.linspace(-24.0, 24.0, 60)
    fz = rng.uniform(0.2, 2.2, 60)
    fence_base = np.column_stack([fx, fy, fz])
    static_base = np.vstack([ground_base, fence_base])

    bg_frames: list[np.ndarray] = []
    for _ in range(18):
        pts = static_base + rng.normal(0.0, 0.025, static_base.shape)
        inten = np.full((len(pts), 1), 32.0, dtype=np.float64)
        bg_frames.append(np.hstack([pts, inten]))

    def _human_pts(cx: float, cy: float, h: float = 1.72, n: int = 38) -> np.ndarray:
        xs = rng.normal(cx, 0.14, n)
        ys = rng.normal(cy, 0.14, n)
        zs = rng.uniform(0.12, h, n)
        inten = rng.uniform(45.0, 95.0, size=(n, 1))
        return np.hstack([np.column_stack([xs, ys, zs]), inten])

    frames: list[tuple[int, float, np.ndarray]] = []
    n_frames = 140
    for fidx in range(n_frames):
        t_s = fidx * 0.1
        chunks = [np.hstack([static_base + rng.normal(0.0, 0.025, static_base.shape), np.full((len(static_base), 1), 32.0)])]

        # Wire: static (0..35), accelerating forward+lateral swing (35..90), abrupt stop (90..140)
        if fidx < 35:
            wx, wy, yaw = 32.0, 0.0, 0.0
        elif fidx < 90:
            tau = (fidx - 35) * 0.1
            wx = 32.0 + 1.8 * tau + 0.18 * tau * tau
            wy = 2.8 * math.sin(0.65 * tau)
            yaw = 0.24 * math.sin(0.5 * tau)
        else:
            tau = 5.5
            wx = 32.0 + 1.8 * tau + 0.18 * tau * tau
            wy = 2.8 * math.sin(0.65 * tau)
            yaw = 0.24 * math.sin(0.5 * tau)

        half_l = 3.2
        dx, dy = -math.sin(yaw), math.cos(yaw)
        p0 = np.array([wx - half_l * dx, wy - half_l * dy, 1.38])
        p1 = np.array([wx + half_l * dx, wy + half_l * dy, 1.38])
        u = np.linspace(0.08, 0.92, 22)
        wire_xyz = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
        wire_xyz[:, 2] -= 0.14 * 4.0 * u * (1.0 - u)
        wire_xyz += rng.normal(0.0, 0.018, wire_xyz.shape)
        chunks.append(np.hstack([wire_xyz, rng.uniform(28.0, 56.0, size=(len(wire_xyz), 1))]))

        # Dual wire holders at endpoints
        chunks.append(_human_pts(p0[0] - 0.55 * dx, p0[1] - 0.55 * dy, h=1.74, n=42))
        chunks.append(_human_pts(p1[0] + 0.55 * dx, p1[1] + 0.55 * dy, h=1.70, n=42))

        # Two side-by-side joggers crossing foreground (testing 2.5D peak split)
        rx = 22.0 + 0.25 * math.sin(0.2 * t_s)
        ry1 = -16.0 + 2.4 * t_s
        if -22.0 <= ry1 <= 22.0:
            chunks.append(_human_pts(rx, ry1, h=1.76, n=44))
            chunks.append(_human_pts(rx + 1.15, ry1 - 0.3, h=1.68, n=40))

        # Pausing pedestrian (walks, stops 2.5 s -> STOPPED_HUMAN, resumes)
        if t_s < 4.5:
            py = 14.0 - 1.5 * t_s
        elif t_s < 7.5:
            py = 14.0 - 1.5 * 4.5
        else:
            py = 14.0 - 1.5 * 4.5 - 1.5 * (t_s - 7.5)
        if -20.0 <= py <= 20.0:
            chunks.append(_human_pts(27.0, py, h=1.72, n=42))

        # Oversized low moving cart (non-human negative -> honest UNKNOWN_MOVING)
        cy_cart = -14.0 + 1.9 * t_s
        if -18.0 <= cy_cart <= 18.0:
            cx_c = 44.0
            n_c = 65
            cart_xyz = np.column_stack([
                rng.uniform(cx_c - 1.5, cx_c + 1.5, n_c),
                rng.uniform(cy_cart - 0.9, cy_cart + 0.9, n_c),
                rng.uniform(0.18, 0.95, n_c),
            ])
            chunks.append(np.hstack([cart_xyz, rng.uniform(70.0, 120.0, size=(n_c, 1))]))

        frames.append((fidx, t_s, np.vstack(chunks).astype(np.float64)))
    return bg_frames, frames


def create_wire_showcase_router(project_root: Path) -> APIRouter:
    router = APIRouter(prefix="/api/wire/showcase", tags=["wire-showcase"])
    root = project_root.resolve()
    dir_1116 = (root / "radar_capture_data/20261116").resolve()
    dir_1125 = (root / "radar_capture_data/1125").resolve()
    slam_map_npz = (root / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz").resolve()
    fusion_metrics_path = (root / "Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json").resolve()
    cache_dir = (root / "web/data/wire_showcase_cache").resolve()

    pg_cfg = load_playground_wire_config()
    ab_cfg = load_airborne_wire_config()
    sem_cfg = load_semantics_config()

    lock = threading.RLock()
    timeline_mem_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    timeline_mem_limit = 8
    cached_bg_1116: dict[str, list[np.ndarray]] = {}
    cached_slam_map: dict[str, Any] = {}
    cached_synth_clouds: dict[str, list[np.ndarray]] = {}

    @lru_cache(maxsize=16)
    def scan_pcap_cached(path_str: str, size: int, mtime_ns: int):
        return decoder.scan_pcap(Path(path_str))

    def _discover_1125_pcaps() -> dict[str, Path]:
        out: dict[str, Path] = {}
        if not dir_1125.is_dir():
            return out
        for child in sorted(dir_1125.iterdir()):
            pcap = child / "raw/lidar.pcap"
            if not child.is_dir() or not pcap.is_file():
                continue
            for spec in _S1125_SPECS:
                if child.name.endswith(spec["suffix"]):
                    out[spec["key"]] = pcap.resolve()
                    break
        return out

    def _discover_1116_pcaps() -> dict[int, tuple[str, Path]]:
        out: dict[int, tuple[str, Path]] = {}
        if not dir_1116.is_dir():
            return out
        dirs = sorted(p for p in dir_1116.iterdir() if p.is_dir() and (p / "raw/lidar.pcap").is_file())
        for idx, d in enumerate(dirs, 1):
            if idx <= 9:
                out[idx] = (d.name, (d / "raw/lidar.pcap").resolve())
        return out

    def _load_fusion_meta() -> dict[str, Any] | None:
        if not fusion_metrics_path.is_file():
            return None
        try:
            return json.loads(fusion_metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _load_slam_map() -> tuple[np.ndarray, np.ndarray] | None:
        with lock:
            if "pts" in cached_slam_map:
                return cached_slam_map["pts"], cached_slam_map["inten"]
        if not slam_map_npz.is_file():
            return None
        data = np.load(slam_map_npz)
        pts = np.asarray(data["points"], dtype=np.float32)
        inten = np.asarray(data["intensity"], dtype=np.float32)
        z_rel = np.asarray(data["z_rel"], dtype=np.float32) if "z_rel" in data else pts[:, 2].copy()
        s_cls = np.asarray(data["structure_class"], dtype=np.uint8) if "structure_class" in data else np.zeros(len(pts), dtype=np.uint8)
        with lock:
            cached_slam_map["pts"] = pts
            cached_slam_map["inten"] = inten
            cached_slam_map["z_rel"] = z_rel
            cached_slam_map["structure_class"] = s_cls
        return pts, inten

    def _ensure_slam_1125_basemap() -> Path:
        """Rasterize all 4.84M semantic points of merged_playground.npz into a crisp 2.5D PNG basemap."""
        out_png = cache_dir / f"slam_1125_{BASEMAP_CACHE_VERSION}.png"
        if out_png.is_file():
            return out_png
        loaded = _load_slam_map()
        if loaded is None:
            raise HTTPException(404, "1125 SLAM 静态融合地图不可用")
        with lock:
            pts = cached_slam_map["pts"]
            inten = cached_slam_map["inten"]
            z_rel = cached_slam_map["z_rel"]
            s_cls = cached_slam_map["structure_class"]

        x_min, x_max = SLAM_1125_BOUNDS["x_min"], SLAM_1125_BOUNDS["x_max"]
        y_min, y_max = SLAM_1125_BOUNDS["y_min"], SLAM_1125_BOUNDS["y_max"]
        res = 0.125  # 0.125 m/px -> 1840 x 1600 px
        w_px = int(round((y_max - y_min) / res))
        h_px = int(round((x_max - x_min) / res))

        # Deep radar-slate background
        img = np.zeros((h_px, w_px, 3), dtype=np.uint8)
        img[:, :] = (9, 17, 26)

        xs = pts[:, 0]
        ys = pts[:, 1]
        in_box = (xs >= x_min) & (xs < x_max) & (ys >= y_min) & (ys < y_max) & np.isfinite(xs) & np.isfinite(ys)
        xs = xs[in_box]
        ys = ys[in_box]
        zr = np.clip(z_rel[in_box], -0.5, 35.0)
        it = np.clip(inten[in_box].astype(np.float32) / 140.0, 0.0, 1.0)
        cl = s_cls[in_box]

        # Right-handed forward-up projection: u = left(+Y) -> right(-Y), v = top(+X) -> bottom(-X)
        u_all = np.clip(((y_max - ys) / res).astype(np.int32), 0, w_px - 1)
        v_all = np.clip(((x_max - xs) / res).astype(np.int32), 0, h_px - 1)

        # Base semantic palette (RGB 0..255) matching 1125 stadium evidence reports
        palette = {
            0: np.array([29.0, 96.0, 60.0]),     # soccer grass turf
            1: np.array([156.0, 73.0, 58.0]),    # 400m athletic track
            2: np.array([252.0, 224.0, 71.0]),   # golden soccer goals
            3: np.array([82.0, 158.0, 202.0]),   # perimeter fence
            4: np.array([176.0, 144.0, 112.0]),  # grandstands / canopy
            5: np.array([82.0, 102.0, 142.0]),   # campus far facades
        }
        # Painter's priority order: buildings -> turf -> track -> stands -> fence -> golden goals
        for cls_id in (5, 0, 1, 4, 3, 2):
            m = cl == cls_id
            if not np.any(m):
                continue
            uu = u_all[m]
            vv = v_all[m]
            base = palette[cls_id]
            if cls_id in (0, 1):
                # Subtle intensity shading gives turf/track realistic texture
                shade = 0.78 + 0.34 * it[m]
            elif cls_id in (3, 4, 5):
                # 2.5D height relief shading: taller walls/stands glow brighter
                z_norm = np.clip(zr[m] / (24.0 if cls_id == 5 else 8.0), 0.0, 1.0)
                shade = 0.70 + 0.55 * z_norm
            else:
                shade = np.ones(uu.shape[0], dtype=np.float32)

            rgb = np.clip(base[None, :] * shade[:, None], 0.0, 255.0).astype(np.uint8)
            img[vv, uu] = rgb
            # Slight 1px reinforcement on goals & fences so structures stay razor sharp when zoomed out
            if cls_id == 2:
                img[np.clip(vv + 1, 0, h_px - 1), uu] = rgb
                img[vv, np.clip(uu + 1, 0, w_px - 1)] = rgb

        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_png = cache_dir / f"slam_1125_{BASEMAP_CACHE_VERSION}.tmp.png"
        Image.fromarray(img, mode="RGB").save(tmp_png, format="PNG", optimize=True)
        tmp_png.replace(out_png)
        return out_png

    def _ensure_static_1116_basemap(ground_dict: dict[str, Any] | None = None) -> Path:
        """Rasterize 20261116 S1 empty-field 300-frame static scan into a 2.5D height-shaded PNG basemap."""
        out_png = cache_dir / f"static_1116_{BASEMAP_CACHE_VERSION}.png"
        if out_png.is_file():
            return out_png
        bg_frames = _get_1116_mode_a_bg()
        if not bg_frames:
            raise HTTPException(404, "20261116 空场静态底图不可用")

        R_lvl = None
        g_off = 0.0
        if ground_dict and ground_dict.get("level_rotation"):
            R_lvl = np.asarray(ground_dict["level_rotation"], dtype=np.float64)
            g_off = float(ground_dict.get("offset_m") or 0.0)
        else:
            eng = PlaygroundWireEngine(pg_cfg)
            eng.seed_external_background(bg_frames)
            gd = eng.ground_model.to_dict()
            if gd.get("level_rotation"):
                R_lvl = np.asarray(gd["level_rotation"], dtype=np.float64)
                g_off = float(gd.get("offset_m") or 0.0)

        x_min, x_max = STATIC_1116_BOUNDS["x_min"], STATIC_1116_BOUNDS["x_max"]
        y_min, y_max = STATIC_1116_BOUNDS["y_min"], STATIC_1116_BOUNDS["y_max"]
        res = 0.08  # 0.08 m/px -> 1625 x 1500 px
        w_px = int(round((y_max - y_min) / res))
        h_px = int(round((x_max - x_min) / res))
        img = np.zeros((h_px, w_px, 3), dtype=np.uint8)
        img[:, :] = (9, 17, 26)
        z_max_buf = np.full((h_px, w_px), -99.0, dtype=np.float32)

        for fpts in bg_frames:
            xyz = fpts[:, :3]
            valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
            xyz = xyz[valid].astype(np.float64)
            inten = fpts[valid, 3].astype(np.float32) if fpts.shape[1] >= 4 else np.full(len(xyz), 40.0, dtype=np.float32)
            if R_lvl is not None:
                xyz = xyz @ R_lvl.T
                zr = (xyz[:, 2] + g_off).astype(np.float32)
            else:
                zr = xyz[:, 2].astype(np.float32)
            in_box = (xyz[:, 0] >= x_min) & (xyz[:, 0] < x_max) & (xyz[:, 1] >= y_min) & (xyz[:, 1] < y_max)
            if not np.any(in_box):
                continue
            xs = xyz[in_box, 0]
            ys = xyz[in_box, 1]
            z_in = zr[in_box]
            it = np.clip(inten[in_box] / 140.0, 0.0, 1.0)
            uu = np.clip(((y_max - ys) / res).astype(np.int32), 0, w_px - 1)
            vv = np.clip(((x_max - xs) / res).astype(np.int32), 0, h_px - 1)

            # Higher elevation overwrites lower ground so fences/goals/stands stay crisp (2.5D relief)
            higher = z_in >= z_max_buf[vv, uu]
            if not np.any(higher):
                continue
            uu, vv, z_in, it = uu[higher], vv[higher], z_in[higher], it[higher]
            z_max_buf[vv, uu] = z_in

            rgb = np.zeros((len(uu), 3), dtype=np.uint8)
            low = z_in < 0.40
            mid = (z_in >= 0.40) & (z_in < 2.8)
            hi = z_in >= 2.8
            if np.any(low):
                sh = 0.72 + 0.42 * it[low]
                rgb[low] = np.clip(np.array([32.0, 74.0, 66.0]) * sh[:, None], 0, 255).astype(np.uint8)
            if np.any(mid):
                zn = np.clip((z_in[mid] - 0.4) / 2.4, 0.0, 1.0)
                sh = 0.75 + 0.45 * zn
                rgb[mid] = np.clip(np.array([68.0, 138.0, 168.0]) * sh[:, None], 0, 255).astype(np.uint8)
            if np.any(hi):
                zn = np.clip((z_in[hi] - 2.8) / 14.0, 0.0, 1.0)
                sh = 0.78 + 0.45 * zn
                rgb[hi] = np.clip(np.array([156.0, 128.0, 92.0]) * sh[:, None], 0, 255).astype(np.uint8)
            img[vv, uu] = rgb

        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_png = cache_dir / f"static_1116_{BASEMAP_CACHE_VERSION}.tmp.png"
        Image.fromarray(img, mode="RGB").save(tmp_png, format="PNG", optimize=True)
        tmp_png.replace(out_png)
        return out_png

    def _get_1116_mode_a_bg() -> list[np.ndarray]:
        with lock:
            if "frames" in cached_bg_1116:
                return cached_bg_1116["frames"]
        pcaps = _discover_1116_pcaps()
        if 1 not in pcaps:
            raise HTTPException(503, "20261116 S1 无绳背景采集不可用")
        s1_pcap = pcaps[1][1]
        st = s1_pcap.stat()
        scan = scan_pcap_cached(str(s1_pcap), st.st_size, st.st_mtime_ns)
        frames: list[np.ndarray] = []
        with s1_pcap.open("rb") as fh:
            for i in range(min(300, len(scan.frames))):
                if scan.frames[i]["complete"]:
                    frames.append(decoder.decode_frame(s1_pcap, scan.frames[i], 1, source=fh))
        with lock:
            cached_bg_1116["frames"] = frames
        return frames

    def _resolve_session(session_key: str) -> dict[str, Any]:
        # Synthetic airborne & playground scenarios (always available)
        if session_key == "synth_airborne_235m_approach":
            return {
                "key": session_key,
                "group": "synthetic_airborne_200m",
                "is_synthetic": True,
                "is_airborne": True,
                "title": "机载 200 m+ 前飞避障仿真（235 m → 147 m · 25 m/s）",
                "short_title": "机载 235m 逼近 [SYNTHETIC]",
                "subtitle": "SYNTHETIC：Grade-A SE(3) 位姿补偿 + 开放空域零等待 + 悬链线双导线 + 避障保守净距与 TTC",
                "default_mode": "mode_airborne_open_air",
                "modes": ["mode_airborne_open_air"],
                "evidence_label": AIRBORNE_SYNTH_LABEL,
                "has_static_context": False,
                "recommended": True,
                "tags": ["SYNTHETIC", "200m+避障", "开放空域", "TTC告警"],
            }
        if session_key == "synth_airborne_220m_grade_c_reject":
            return {
                "key": session_key,
                "group": "synthetic_airborne_200m",
                "is_synthetic": True,
                "is_airborne": True,
                "title": "P6 安全门禁演示：Grade-C 时间 / 未标定外参严格拒绝",
                "short_title": "P6 安全门禁拒绝 [SYNTHETIC]",
                "subtitle": "SYNTHETIC：展示当 IMU 时间同步为 Grade-C 或外参未标定时，系统拒绝虚假补偿并显式输出 UNOBSERVABLE_*",
                "default_mode": "mode_airborne_open_air",
                "modes": ["mode_airborne_open_air"],
                "evidence_label": AIRBORNE_SYNTH_LABEL,
                "has_static_context": False,
                "recommended": False,
                "tags": ["SYNTHETIC", "P6安全门禁", "诚实降级"],
            }
        if session_key == "synth_playground_maneuver_humans":
            return {
                "key": session_key,
                "group": "synthetic_airborne_200m",
                "is_synthetic": True,
                "is_airborne": False,
                "title": "全要素合成演示：IMM 机动细线 + 并排行人 + 停顿 + 非人负样本",
                "short_title": "全要素合成基准 [SYNTHETIC]",
                "subtitle": "SYNTHETIC：不依赖本地 PCAP，同屏验证 Static/CV/CA 切换、双持线人、并排分离、停顿保持与诚实 UNKNOWN_MOVING",
                "default_mode": "mode_a",
                "modes": ["mode_a"],
                "evidence_label": SYNTH_EVIDENCE_LABEL,
                "has_static_context": False,
                "recommended": True,
                "tags": ["SYNTHETIC", "全要素演示", "IMM切换", "3D人体"],
            }

        # 1125 real sessions
        p1125 = _discover_1125_pcaps()
        fusion = _load_fusion_meta()
        has_slam = slam_map_npz.is_file() and fusion is not None
        for spec in _S1125_SPECS:
            if session_key == spec["key"]:
                pcap = p1125.get(session_key)
                if pcap is None:
                    raise HTTPException(404, f"本地未找到 1125 采集会话 {session_key}")
                modes = ["mode_m", "mode_b_50f"] if has_slam else ["mode_b_50f"]
                return {
                    "key": session_key,
                    "group": "1125_playground",
                    "is_synthetic": False,
                    "is_airborne": False,
                    "pcap": pcap,
                    "suffix": spec["suffix"],
                    "title": spec["title"],
                    "short_title": spec["short_title"],
                    "subtitle": spec["subtitle"],
                    "default_mode": modes[0],
                    "modes": modes,
                    "evidence_label": REAL_EVIDENCE_LABEL,
                    "has_static_context": has_slam,
                    "recommended": spec["recommended"],
                    "tags": list(spec["tags"]),
                }

        # 20261116 real sessions
        if session_key.startswith("20261116_s"):
            try:
                snum = int(session_key.split("20261116_s", 1)[1])
            except ValueError as exc:
                raise HTTPException(404, f"未知会话 {session_key}") from exc
            p1116 = _discover_1116_pcaps()
            if snum not in p1116:
                raise HTTPException(404, f"本地未找到 20261116 S{snum} 采集文件")
            folder_name, pcap = p1116[snum]
            title, sub, tags, rec = _S1116_META.get(snum, (f"20261116 S{snum}", folder_name, [], False))
            return {
                "key": session_key,
                "group": "20261116_ladder",
                "is_synthetic": False,
                "is_airborne": False,
                "pcap": pcap,
                "session_num": snum,
                "folder_name": folder_name,
                "title": title,
                "short_title": f"1116 S{snum}" + (" 跑动" if snum == 9 else " 空场" if snum == 1 else f" 阶梯"),
                "subtitle": sub,
                "default_mode": "mode_a",
                "modes": ["mode_a", "mode_b_50f"],
                "evidence_label": REAL_EVIDENCE_LABEL,
                "has_static_context": False,
                "recommended": rec,
                "tags": list(tags),
            }

        raise HTTPException(404, f"未知场景标识：{session_key}")

    def _compute_or_load_timeline(session_key: str, mode: str) -> dict[str, Any]:
        info = _resolve_session(session_key)
        if mode not in info["modes"]:
            raise HTTPException(400, f"会话 {session_key} 不支持模式 {mode}，可选 {info['modes']}")

        cfg_hash = ab_cfg.sha256() if info["is_airborne"] else pg_cfg.sha256()
        if info["is_synthetic"]:
            input_fp = f"synth:{session_key}"
        else:
            input_fp = _sha256_file_fast(info["pcap"])
        cache_key = f"{CACHE_SCHEMA_VERSION}__{session_key}__{mode}__{input_fp}__{cfg_hash[:12]}"

        with lock:
            if cache_key in timeline_mem_cache:
                timeline_mem_cache.move_to_end(cache_key)
                return timeline_mem_cache[cache_key]

        disk_file = cache_dir / f"{cache_key}.json"
        if disk_file.is_file():
            try:
                loaded = json.loads(disk_file.read_text(encoding="utf-8"))
                if loaded.get("cache_key") == cache_key:
                    with lock:
                        timeline_mem_cache[cache_key] = loaded
                        timeline_mem_cache.move_to_end(cache_key)
                        while len(timeline_mem_cache) > timeline_mem_limit:
                            timeline_mem_cache.popitem(last=False)
                    return loaded
            except (OSError, ValueError):
                pass

        t0 = time.perf_counter()
        rows_compact: list[dict[str, Any]] = []
        ground_dict: dict[str, Any] | None = None
        total_frames = 0
        start_frame = 0
        background_mode = mode
        extra_meta: dict[str, Any] = {}

        if info["is_synthetic"] and info["is_airborne"]:
            seq, smeta = _build_synth_airborne_sequence(session_key)
            total_frames = len(seq)
            with lock:
                cached_synth_clouds[session_key] = [pts.astype(np.float32) for _, _, pts, _ in seq]
            eng = PlaygroundWireEngine(ab_cfg)
            eng.seed_open_air_background()
            background_mode = "MODE_AIRBORNE_OPEN_AIR"
            for fidx, ts, pts_4d, pose in seq:
                row = eng.ingest_frame(fidx, ts, pts_4d, ego_pose=pose, force_update=True)
                if row is not None:
                    adv = _avoidance_for_row(
                        row,
                        aircraft_velocity_sensor_mps=smeta["aircraft_velocity_sensor_mps"],
                        safety_margin_m=smeta["safety_margin_m"],
                    )
                    rows_compact.append(_compact_row(row, avoidance=adv))
            ground_dict = eng.ground_model.to_dict()
            extra_meta = {
                "cruise_speed_mps": smeta["cruise_speed_mps"],
                "safety_margin_m": smeta["safety_margin_m"],
                "readiness_label": AVOIDANCE_READINESS_LABEL,
            }
        elif info["is_synthetic"]:
            bg_frames, seq = _build_synth_playground_sequence()
            total_frames = len(seq)
            with lock:
                cached_synth_clouds[session_key] = [pts.astype(np.float32) for _, _, pts in seq]
            eng = PlaygroundWireEngine(pg_cfg)
            eng.seed_external_background(bg_frames)
            background_mode = "MODE_A_EXTERNAL_BG"
            for fidx, ts, pts_4d in seq:
                row = eng.ingest_frame(fidx, ts, pts_4d)
                if row is not None:
                    adv = _avoidance_for_row(row, safety_margin_m=3.0)
                    rows_compact.append(_compact_row(row, avoidance=adv, scene_objects_ms=eng.last_scene_objects_ms))
            ground_dict = eng.ground_model.to_dict()
        else:
            pcap: Path = info["pcap"]
            st = pcap.stat()
            scan = scan_pcap_cached(str(pcap), st.st_size, st.st_mtime_ns)
            total_frames = len(scan.frames)
            if mode == "mode_b_50f":
                run_cfg = replace(pg_cfg, background=replace(pg_cfg.background, bootstrap_frames=50))
                eng = PlaygroundWireEngine(run_cfg)
                background_mode = "MODE_B_SELF_BOOTSTRAP_50F"
            elif mode == "mode_m":
                slam_loaded = _load_slam_map()
                fusion = _load_fusion_meta()
                if slam_loaded is None or fusion is None or info["suffix"] not in fusion.get("sessions", {}):
                    raise HTTPException(503, "1125 Mode M 静态地图或配准元数据不可用")
                smeta = fusion["sessions"][info["suffix"]]
                eng = PlaygroundWireEngine(pg_cfg)
                eng.seed_static_map_background(
                    slam_loaded[0],
                    R_map_from_sensor=np.asarray(smeta["R_map_from_sensor"], dtype=np.float64),
                    tripod_height_m=float(smeta["tripod_height_m"]),
                    map_intensity=slam_loaded[1],
                )
                background_mode = "MODE_M_STATIC_MAP"
                extra_meta["slam_alignment"] = smeta.get("alignment")
            else:
                bg_frames = _get_1116_mode_a_bg()
                eng = PlaygroundWireEngine(pg_cfg)
                eng.seed_external_background(bg_frames)
                background_mode = "MODE_A_EXTERNAL_BG"
                if info.get("session_num") == 1:
                    start_frame = 300

            with pcap.open("rb") as fh:
                for i, meta in enumerate(scan.frames):
                    if i < start_frame or not meta["complete"]:
                        continue
                    pts4 = decoder.decode_frame(pcap, meta, 1, source=fh)
                    pt_offsets = compute_packet_time_offsets(
                        len(pts4),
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
                        i,
                        t_start + span,
                        pts4,
                        point_time_offsets_s=pt_offsets,
                    )
                    if row is not None:
                        adv = _avoidance_for_row(row, safety_margin_m=3.0)
                        rows_compact.append(_compact_row(row, avoidance=adv, scene_objects_ms=eng.last_scene_objects_ms))
            ground_dict = eng.ground_model.to_dict()

        # Build unified 2.5D map_frame metadata (enables instant SLAM / static basemap overlay)
        map_frame: dict[str, Any]
        if info["is_synthetic"] and info["is_airborne"]:
            map_frame = {
                "kind": "open_air_synthetic",
                "label": "机载 200 m+ 开放空域前视坐标系（SYNTHETIC）",
                "basemap_url": None,
                "bounds": {"x_min": -10.0, "x_max": 265.0, "y_min": -100.0, "y_max": 100.0},
                "default_view": {"cx": 135.0, "cy": 0.0, "span_m": 250.0},
                "R_map_from_sensor": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t_map_from_sensor": [0.0, 0.0, 0.0],
                "sensor_fov_yaw_rad": 0.0,
                "ground_z_offset_m": 0.0,
                "legend": [],
            }
        elif info["is_synthetic"]:
            map_frame = {
                "kind": "playground_synthetic",
                "label": "合成操场 2.5D 基准坐标系（SYNTHETIC）",
                "basemap_url": None,
                "bounds": {"x_min": -5.0, "x_max": 85.0, "y_min": -38.0, "y_max": 38.0},
                "default_view": {"cx": 36.0, "cy": 0.0, "span_m": 78.0},
                "R_map_from_sensor": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t_map_from_sensor": [0.0, 0.0, 0.0],
                "sensor_fov_yaw_rad": 0.0,
                "ground_z_offset_m": 0.0,
                "legend": [],
            }
        elif info["group"] == "1125_playground" and info.get("has_static_context"):
            fusion = _load_fusion_meta() or {}
            smeta = (fusion.get("sessions") or {}).get(info["suffix"], {})
            R_ms = np.asarray(smeta.get("R_map_from_sensor", np.eye(3)), dtype=np.float64)
            tripod_h = float(smeta.get("tripod_height_m", 2.2328))
            fwd_map = np.array([1.0, 0.0, 0.0]) @ R_ms.T
            fov_yaw = float(math.atan2(fwd_map[1], fwd_map[0]))
            align_p50 = (smeta.get("alignment") or {}).get("overlap_after", {}).get("p50_m")
            map_frame = {
                "kind": "slam_1125",
                "label": f"1125 七朝向 484 万点语义 SLAM 操场地图（对齐 P50 {align_p50:.2f} m）" if align_p50 else "1125 七朝向 484 万点语义 SLAM 操场地图",
                "basemap_url": "/api/wire/showcase/basemap/1125_slam",
                "bounds": dict(SLAM_1125_BOUNDS),
                "default_view": {"cx": 62.0, "cy": -18.0, "span_m": 165.0},
                "R_map_from_sensor": _round_nested(R_ms, 6),
                "t_map_from_sensor": [0.0, 0.0, round(tripod_h, 4)],
                "sensor_fov_yaw_rad": round(fov_yaw, 5),
                "ground_z_offset_m": 0.0,
                "legend": SLAM_CLASS_LEGEND,
            }
        elif info["group"] == "20261116_ladder":
            R_lvl = ground_dict.get("level_rotation") if ground_dict else None
            g_off = float(ground_dict.get("offset_m") or 0.0) if ground_dict else 0.0
            map_frame = {
                "kind": "static_20261116",
                "label": "20261116 操场 300 帧配平静态底图（2.5D 高度着色）",
                "basemap_url": "/api/wire/showcase/basemap/20261116_static",
                "bounds": dict(STATIC_1116_BOUNDS),
                "default_view": {"cx": 48.0, "cy": 0.0, "span_m": 96.0},
                "R_map_from_sensor": _round_nested(R_lvl, 6) if R_lvl else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t_map_from_sensor": [0.0, 0.0, round(g_off, 4)],
                "sensor_fov_yaw_rad": 0.0,
                "ground_z_offset_m": round(g_off, 4),
                "legend": STATIC_1116_LEGEND,
            }
        else:
            R_lvl = ground_dict.get("level_rotation") if ground_dict else None
            g_off = float(ground_dict.get("offset_m") or 0.0) if ground_dict else 0.0
            map_frame = {
                "kind": "sensor_leveled",
                "label": "地面配平传感器 2.5D 坐标系",
                "basemap_url": None,
                "bounds": dict(STATIC_1116_BOUNDS),
                "default_view": {"cx": 45.0, "cy": 0.0, "span_m": 90.0},
                "R_map_from_sensor": _round_nested(R_lvl, 6) if R_lvl else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t_map_from_sensor": [0.0, 0.0, round(g_off, 4)],
                "sensor_fov_yaw_rad": 0.0,
                "ground_z_offset_m": round(g_off, 4),
                "legend": [],
            }

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "cache_key": cache_key,
            "session_key": session_key,
            "mode": mode,
            "mode_label": _MODE_LABELS.get(mode, mode),
            "background_mode": background_mode,
            "title": info["title"],
            "short_title": info["short_title"],
            "subtitle": info["subtitle"],
            "is_synthetic": info["is_synthetic"],
            "is_airborne": info["is_airborne"],
            "has_static_context": info["has_static_context"],
            "evidence_label": info["evidence_label"],
            "identity_status": "SYNTHETIC_TRUTH" if info["is_synthetic"] else "NOT_EVALUATED",
            "config_schema_version": ab_cfg.schema_version if info["is_airborne"] else pg_cfg.schema_version,
            "config_sha256": cfg_hash,
            "semantics_config_sha256": sem_cfg.sha256(),
            "start_frame": start_frame,
            "total_frames": total_frames,
            "max_direct_age_frames": ab_cfg.tracking.max_direct_age_frames if info["is_airborne"] else pg_cfg.tracking.max_direct_age_frames,
            "ground": _round_nested(ground_dict, 5),
            "map_frame": map_frame,
            "summary": _summarize_timeline(rows_compact),
            "highlights": _extract_highlights(rows_compact, is_airborne=info["is_airborne"]),
            "compute_wall_s": round(time.perf_counter() - t0, 3),
            "extra_meta": _round_nested(extra_meta, 4),
            "rows": rows_compact,
        }

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_dir / f"{cache_key}.tmp"
            tmp_file.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp_file.replace(disk_file)
        except OSError:
            pass

        with lock:
            timeline_mem_cache[cache_key] = payload
            timeline_mem_cache.move_to_end(cache_key)
            while len(timeline_mem_cache) > timeline_mem_limit:
                timeline_mem_cache.popitem(last=False)
        return payload

    def _ensure_synth_clouds(session_key: str) -> list[np.ndarray]:
        with lock:
            if session_key in cached_synth_clouds:
                return cached_synth_clouds[session_key]
        if session_key in ("synth_airborne_235m_approach", "synth_airborne_220m_grade_c_reject"):
            seq, _ = _build_synth_airborne_sequence(session_key)
            clouds = [pts.astype(np.float32) for _, _, pts, _ in seq]
        elif session_key == "synth_playground_maneuver_humans":
            _, seq = _build_synth_playground_sequence()
            clouds = [pts.astype(np.float32) for _, _, pts in seq]
        else:
            raise HTTPException(404, f"未知合成场景 {session_key}")
        with lock:
            cached_synth_clouds[session_key] = clouds
        return clouds

    # ------------------------------------------------------------------
    # HTTP Endpoints
    # ------------------------------------------------------------------

    @router.get("/catalog")
    def catalog():
        """List every available real-PCAP and synthetic showcase session grouped by dataset."""
        p1125 = _discover_1125_pcaps()
        p1116 = _discover_1116_pcaps()
        fusion = _load_fusion_meta()
        has_slam = slam_map_npz.is_file() and fusion is not None

        groups: list[dict[str, Any]] = []

        # Group 1: 1125 short wire + rich 3D humans
        items_1125 = []
        for spec in _S1125_SPECS:
            if spec["key"] not in p1125:
                continue
            modes = ["mode_m", "mode_b_50f"] if has_slam else ["mode_b_50f"]
            items_1125.append({
                "key": spec["key"],
                "title": spec["title"],
                "short_title": spec["short_title"],
                "subtitle": spec["subtitle"],
                "default_mode": modes[0],
                "modes": [{"id": m, "label": _MODE_LABELS[m]} for m in modes],
                "is_synthetic": False,
                "is_airborne": False,
                "has_static_context": has_slam,
                "evidence_label": REAL_EVIDENCE_LABEL,
                "recommended": spec["recommended"],
                "tags": list(spec["tags"]),
            })
        if items_1125:
            groups.append({
                "id": "1125_playground",
                "label": "1125 操场短绳 + 全视场 3D 人群（推荐全量展示）",
                "sessions": items_1125,
            })

        # Group 2: 20261116 distance ladder & running
        items_1116 = []
        for snum in sorted(p1116.keys()):
            key = f"20261116_s{snum}"
            title, sub, tags, rec = _S1116_META.get(snum, (f"20261116 S{snum}", "", [], False))
            items_1116.append({
                "key": key,
                "title": title,
                "short_title": f"1116 S{snum}" + (" 跑动" if snum == 9 else " 空场" if snum == 1 else ""),
                "subtitle": sub,
                "default_mode": "mode_a",
                "modes": [{"id": m, "label": _MODE_LABELS[m]} for m in ("mode_a", "mode_b_50f")],
                "is_synthetic": False,
                "is_airborne": False,
                "has_static_context": False,
                "evidence_label": REAL_EVIDENCE_LABEL,
                "recommended": rec,
                "tags": list(tags),
            })
        if items_1116:
            groups.append({
                "id": "20261116_ladder",
                "label": "20261116 长绳距离阶梯（31–82 m）与高速跑动",
                "sessions": items_1116,
            })

        # Group 3: Synthetic airborne 200 m+ & full-feature playground maneuver
        synth_keys = (
            "synth_airborne_235m_approach",
            "synth_playground_maneuver_humans",
            "synth_airborne_220m_grade_c_reject",
        )
        items_synth = []
        for sk in synth_keys:
            info = _resolve_session(sk)
            items_synth.append({
                "key": info["key"],
                "title": info["title"],
                "short_title": info["short_title"],
                "subtitle": info["subtitle"],
                "default_mode": info["default_mode"],
                "modes": [{"id": m, "label": _MODE_LABELS[m]} for m in info["modes"]],
                "is_synthetic": True,
                "is_airborne": info["is_airborne"],
                "has_static_context": False,
                "evidence_label": info["evidence_label"],
                "recommended": info["recommended"],
                "tags": info["tags"],
            })
        groups.append({
            "id": "synthetic_airborne_200m",
            "label": "机载 200 m+ 避障仿真与全要素合成基准（SYNTHETIC）",
            "sessions": items_synth,
        })

        # Default recommendation: 1125 S2 Mode M if available, else 20261116 S9, else synthetic
        if items_1125:
            default_session = items_1125[0]["key"]
            default_mode = items_1125[0]["default_mode"]
        elif items_1116:
            s9 = next((x for x in items_1116 if x["key"] == "20261116_s9"), items_1116[0])
            default_session = s9["key"]
            default_mode = s9["default_mode"]
        else:
            default_session = "synth_playground_maneuver_humans"
            default_mode = "mode_a"

        return {
            "schema_version": SCHEMA_VERSION,
            "default_session": default_session,
            "default_mode": default_mode,
            "config_hashes": {
                "wire_playground_v9": pg_cfg.sha256(),
                "wire_airborne_200m": ab_cfg.sha256(),
                "semantics_default": sem_cfg.sha256(),
            },
            "groups": groups,
            "honest_boundaries": [
                "真实 200 m+ 机载/高压线回波（W1/W2）与点级细线归属：NOT_EVALUATED",
                "独立测绘与人工逐帧真值精度（当前实采 3D 人体指标为 REAL_PCAP_DIAGNOSTIC / PSEUDO_LABELED）：NOT_EVALUATED",
                "硬件时间同步等级 A（当前 YESENSE IMU 仍为主机时间等级 C）与冻结外参 calibration_frozen.yaml：NOT_EVALUATED",
                "机载 200 m+ 避障感知仅输出只读净距与 TTC 告警（PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED），非飞控安全认证",
                "Jetson Orin Nano 4GB / RK3588 嵌入式真机 10 Hz 满载实时性能：NOT_EVALUATED",
            ],
        }

    @router.get("/sessions/{session_key}/timeline")
    def session_timeline(
        session_key: str,
        mode: str | None = Query(None),
    ):
        info = _resolve_session(session_key)
        use_mode = mode or info["default_mode"]
        return _compute_or_load_timeline(session_key, use_mode)

    @router.get("/basemap/{kind}")
    def serve_basemap(kind: str):
        """Serve high-resolution pre-rasterized 2.5D SLAM / static playground basemap PNG."""
        if kind == "1125_slam":
            png_path = _ensure_slam_1125_basemap()
            return FileResponse(png_path, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
        if kind == "20261116_static":
            png_path = _ensure_static_1116_basemap()
            return FileResponse(png_path, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
        raise HTTPException(404, f"未知底图类型：{kind}")

    @router.get("/sessions/{session_key}/cloud")
    def session_cloud_4d(
        session_key: str,
        end_frame: int = Query(0, ge=0),
        count: int = Query(5, ge=1, le=20),
        max_points: int = Query(0, ge=0, le=200000),
    ):
        """Return strictly causal 4D XYZI binary float32 cloud (`N * 4` floats, little-endian)."""
        info = _resolve_session(session_key)
        if info["is_synthetic"]:
            clouds = _ensure_synth_clouds(session_key)
            if end_frame >= len(clouds):
                raise HTTPException(400, "播放帧超出合成序列范围")
            begin = max(0, end_frame - count + 1)
            chunks = [np.ascontiguousarray(clouds[i][:, :4], dtype="<f4") for i in range(begin, end_frame + 1)]
            pts4 = np.concatenate(chunks) if chunks else np.empty((0, 4), dtype="<f4")
            if max_points > 0 and len(pts4) > max_points:
                step = max(1, len(pts4) // max_points)
                pts4 = np.ascontiguousarray(pts4[::step][:max_points], dtype="<f4")
            return Response(
                pts4.tobytes(),
                media_type="application/octet-stream",
                headers={
                    "X-Point-Count": str(len(pts4)),
                    "X-Point-Stride": "4",
                    "X-Frame-Start": str(begin),
                    "X-Frame-End": str(end_frame),
                    "X-Frame-Count": str(end_frame - begin + 1),
                    "X-Frame-Skipped": "0",
                    "X-Total-Frames": str(len(clouds)),
                    "X-Window-Contains-Future": "false",
                    "Cache-Control": "no-store",
                },
            )

        pcap: Path = info["pcap"]
        st = pcap.stat()
        scan = scan_pcap_cached(str(pcap), st.st_size, st.st_mtime_ns)
        if end_frame >= len(scan.frames):
            raise HTTPException(400, "播放帧超出录制范围")
        begin = max(0, end_frame - count + 1)
        frame_ids = [i for i in range(begin, end_frame + 1) if scan.frames[i]["complete"]]
        chunks = []
        with pcap.open("rb") as fh:
            for i in frame_ids:
                pts = decoder.decode_frame(pcap, scan.frames[i], 1, source=fh)
                xyz = pts[:, :3]
                valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
                if pts.shape[1] >= 4:
                    out4 = pts[valid, :4]
                else:
                    out4 = np.column_stack([xyz[valid], np.zeros(int(valid.sum()), dtype=np.float32)])
                chunks.append(np.ascontiguousarray(out4, dtype="<f4"))
        pts4 = np.concatenate(chunks) if chunks else np.empty((0, 4), dtype="<f4")
        if max_points > 0 and len(pts4) > max_points:
            step = max(1, len(pts4) // max_points)
            pts4 = np.ascontiguousarray(pts4[::step][:max_points], dtype="<f4")
        return Response(
            pts4.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Point-Count": str(len(pts4)),
                "X-Point-Stride": "4",
                "X-Frame-Start": str(begin),
                "X-Frame-End": str(end_frame),
                "X-Frame-Count": str(len(frame_ids)),
                "X-Frame-Skipped": str(end_frame - begin + 1 - len(frame_ids)),
                "X-Total-Frames": str(len(scan.frames)),
                "X-Window-Contains-Future": "false",
                "Cache-Control": "no-store",
            },
        )

    @router.get("/sessions/{session_key}/static-context")
    def session_static_context(
        session_key: str,
        limit: int = Query(45000, ge=5000, le=120000),
    ):
        """Return aligned 1125 SLAM static playground point cloud transformed into sensor frame (4D XYZI float32)."""
        info = _resolve_session(session_key)
        if not info.get("has_static_context"):
            raise HTTPException(404, "该会话无配准 SLAM 静态地图上下文")
        slam_loaded = _load_slam_map()
        fusion = _load_fusion_meta()
        if slam_loaded is None or fusion is None or info["suffix"] not in fusion.get("sessions", {}):
            raise HTTPException(503, "静态地图或配准参数不可用")
        smeta = fusion["sessions"][info["suffix"]]
        R_map_from_sensor = np.asarray(smeta["R_map_from_sensor"], dtype=np.float64)
        tripod_h = float(smeta["tripod_height_m"])

        map_pts, map_int = slam_loaded
        # Pre-stride gently (4x oversample) before forward-hemisphere culling so
        # the returned static context cloud reaches the requested point density.
        stride = max(1, len(map_pts) // (limit * 4))
        sub_pts = map_pts[::stride].astype(np.float64)
        sub_int = map_int[::stride].astype(np.float32)

        # Inverse of p_map = p_sensor @ R_map_from_sensor.T + [0, 0, tripod_h]
        shifted = sub_pts.copy()
        shifted[:, 2] -= tripod_h
        sensor_pts = shifted @ R_map_from_sensor
        # Keep forward-looking hemisphere within 115 m so scene framing stays crisp
        r2 = np.einsum("ij,ij->i", sensor_pts, sensor_pts)
        mask = (sensor_pts[:, 0] >= 2.0) & (r2 <= 115.0 * 115.0) & np.isfinite(sensor_pts).all(axis=1)
        sensor_pts = sensor_pts[mask]
        sub_int = sub_int[mask]
        if len(sensor_pts) > limit:
            idx = np.linspace(0, len(sensor_pts) - 1, limit, dtype=np.int64)
            sensor_pts = sensor_pts[idx]
            sub_int = sub_int[idx]
        out4 = np.ascontiguousarray(
            np.column_stack([sensor_pts.astype(np.float32), sub_int.astype(np.float32)]),
            dtype="<f4",
        )
        return Response(
            out4.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Point-Count": str(len(out4)),
                "X-Point-Stride": "4",
                "Cache-Control": "public, max-age=300",
            },
        )

    @router.post("/live-inspect")
    def live_inspect(payload: dict[str, Any]):
        """Run bounded causal engine inspection on any real session with optional A/B toggles."""
        if not isinstance(payload, dict):
            raise HTTPException(422, "请求体必须是 JSON 对象")
        session_key = str(payload.get("session_key") or "")
        end_frame = payload.get("end_frame")
        mode = str(payload.get("mode") or "")
        span_frames = int(payload.get("span_frames", 35))
        deskew_enabled = payload.get("deskew_enabled")
        semantics_enabled = payload.get("semantics_enabled")
        fixed_window = payload.get("fixed_window_frames")

        if type(end_frame) is not int or end_frame < 0:
            raise HTTPException(422, "end_frame 必须是非负整数")
        if not 5 <= span_frames <= 600:
            raise HTTPException(422, "span_frames 必须在 5–600 之间")
        if fixed_window is not None and (type(fixed_window) is not int or not 1 <= fixed_window <= 15):
            raise HTTPException(422, "fixed_window_frames 必须在 1–15 之间")

        info = _resolve_session(session_key)
        if info["is_synthetic"]:
            raise HTTPException(400, "合成演示场景已全帧实时运行，无需窗口复算")
        use_mode = mode or info["default_mode"]
        if use_mode not in info["modes"]:
            raise HTTPException(400, f"会话 {session_key} 不支持模式 {use_mode}")

        pcap: Path = info["pcap"]
        st = pcap.stat()
        scan = scan_pcap_cached(str(pcap), st.st_size, st.st_mtime_ns)
        if end_frame >= len(scan.frames):
            raise HTTPException(400, "end_frame 超出录制范围")

        overrides: dict[str, Any] = {}
        if deskew_enabled is not None:
            overrides["deskew"] = {"enabled": bool(deskew_enabled)}
        if semantics_enabled is not None:
            overrides["semantics"] = {"enabled": bool(semantics_enabled)}
        if use_mode == "mode_b_50f":
            overrides["background"] = {"bootstrap_frames": 50}
        run_cfg = load_playground_wire_config(overrides=overrides or None)

        t0 = time.perf_counter()
        eng = PlaygroundWireEngine(run_cfg, fixed_window_frames=fixed_window, include_refs=True)
        if use_mode == "mode_m":
            slam_loaded = _load_slam_map()
            fusion = _load_fusion_meta()
            if slam_loaded is None or fusion is None:
                raise HTTPException(503, "静态地图不可用")
            smeta = fusion["sessions"][info["suffix"]]
            eng.seed_static_map_background(
                slam_loaded[0],
                R_map_from_sensor=np.asarray(smeta["R_map_from_sensor"], dtype=np.float64),
                tripod_height_m=float(smeta["tripod_height_m"]),
                map_intensity=slam_loaded[1],
            )
            start_f = max(0, ((end_frame - span_frames + 1) // 5) * 5)
        elif use_mode == "mode_a":
            eng.seed_external_background(_get_1116_mode_a_bg())
            min_f = 300 if info.get("session_num") == 1 else 0
            start_f = max(min_f, ((end_frame - span_frames + 1) // 5) * 5)
        else:
            start_f = 0

        rows = []
        cloud_map: dict[int, np.ndarray] = {}
        with pcap.open("rb") as fh:
            for i in range(start_f, end_frame + 1):
                meta = scan.frames[i]
                if not meta["complete"]:
                    continue
                pts4 = decoder.decode_frame(pcap, meta, 1, source=fh)
                cloud_map[i] = pts4[:, :3]
                pt_offsets = compute_packet_time_offsets(
                    len(pts4),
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
                    i, t_start + span, pts4, point_time_offsets_s=pt_offsets, force_update=(i == end_frame)
                )
                if row is not None:
                    rows.append(row)

        latest = rows[-1] if rows else None
        body_pts = []
        outside_pts = []
        if latest and latest.get("body_support_refs"):
            for fi, pi in latest["body_support_refs"][:1500]:
                arr = cloud_map.get(fi)
                if arr is not None and 0 <= pi < len(arr):
                    body_pts.append([round(float(v), 4) for v in arr[pi]])
        if latest and latest.get("outside_box_refs"):
            for fi, pi in latest["outside_box_refs"][:1500]:
                arr = cloud_map.get(fi)
                if arr is not None and 0 <= pi < len(arr):
                    outside_pts.append([round(float(v), 4) for v in arr[pi]])

        adv = _avoidance_for_row(latest, safety_margin_m=3.0) if latest else None
        return {
            "schema_version": SCHEMA_VERSION,
            "evidence_label": REAL_EVIDENCE_LABEL,
            "config_sha256": eng.config_sha256,
            "session_key": session_key,
            "mode": use_mode,
            "start_frame": start_f,
            "end_frame": end_frame,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "deskew_enabled": run_cfg.deskew.enabled,
            "semantics_enabled": run_cfg.semantics.enabled,
            "ground": _round_nested(eng.ground_model.to_dict(), 5),
            "latest": _compact_row(latest, avoidance=adv, scene_objects_ms=eng.last_scene_objects_ms) if latest else None,
            "body_support_points": body_pts,
            "outside_box_points": outside_pts,
        }

    @router.get("/evidence")
    def evidence_summary():
        """Serve verified structured metrics, charts, and HD comparison video inventory."""
        def _read_json(rel: str) -> dict[str, Any] | list[Any] | None:
            fp = (root / rel).resolve()
            if not fp.is_relative_to(root) or not fp.is_file():
                return None
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None

        human3d = _read_json("Plan/evidence/thin-wire/20261128-human-3d-delivery/metrics.json")
        v9 = _read_json("Plan/evidence/thin-wire/20261128-imm-semantics-v9/metrics.json")
        fusion = _read_json("Plan/evidence/thin-wire/20261127-slam-wire-fusion-v1/metrics.json")
        vid_manifest = _read_json("Plan/evidence/thin-wire/20261128-human-3d-delivery/videos/videos_manifest.json")

        # Build curated video list with safe relative API URLs
        videos: list[dict[str, Any]] = []
        v_specs = [
            (
                "human3d_videos", "v1_vs_v2_comparison_1125_s2.mp4", "preview_v1_vs_v2_comparison_1125_s2.png",
                "1125 S2 · 3D 人体感知 v1 vs v2 同期对比",
                "非持线 UNKNOWN 由 48.0% 降至 1.56%，同轨闪烁率 -90.7%，双端持线人覆盖 65.1% → 93.0%",
                REAL_EVIDENCE_LABEL,
            ),
            (
                "human3d_videos", "1125_s2_mode_m_human_3d.mp4", "preview_1125_s2_mode_m_human_3d.png",
                "1125 S2 Mode M · 细线 + 3D 人体全景交付演示",
                "55.9 s 全程 0 LOST（细线连续率 96.2%）、39 条动态人体轨、短碎片 0.0%、增量 P95 3.17 ms",
                REAL_EVIDENCE_LABEL,
            ),
            (
                "human3d_videos", "1125_s3_mode_m_human_3d.mp4", "preview_1125_s3_mode_m_human_3d.png",
                "1125 S3 Mode M · 横移细线 + 63 条动态人体轨",
                "58.0 s 全程 0 LOST（细线连续率 98.2%）、63 条非持线动态轨、UNKNOWN 2.11%",
                REAL_EVIDENCE_LABEL,
            ),
            (
                "human3d_videos", "20261116_s9_running_human_3d.mp4", "preview_20261116_s9_running_human_3d.png",
                "20261116 S9 Mode A · 高速跑动长绳 + 3D 跑者",
                "49.3 s 跑动长绳连续率 97.8%（0 LOST）、29 条动态轨迹、同轨闪烁率 0.0077",
                REAL_EVIDENCE_LABEL,
            ),
            (
                "v9_videos", "1125_s2_mode_m_v8_vs_v9_demo.mp4", "preview_s2_mode_m_f245.png",
                "1125 S2 · 细线算法 v8 vs v9 (IMM + 强语义) 对比",
                "展示 v9 IMM-EKF 强预测与 30D 强语义消除 S2 掉轨（3 LOST → 0 LOST）",
                REAL_EVIDENCE_LABEL,
            ),
            (
                "v9_videos", "20261116_s9_running_v8_vs_v9_demo.mp4", "preview_s9_running_f260.png",
                "20261116 S9 · 细线算法 v8 vs v9 跑动对比",
                "展示 S9 0.5 s 法向预测误差降至 0.105 m（中位 0.067 m）",
                REAL_EVIDENCE_LABEL,
            ),
        ]
        for pack, fname, poster, title, desc, label in v_specs:
            rel_dir, _ = ALLOWED_MEDIA_PACKS[pack]
            fp = root / rel_dir / fname
            if fp.is_file():
                poster_fp = root / rel_dir / poster
                videos.append({
                    "id": f"{pack}:{fname}",
                    "title": title,
                    "description": desc,
                    "evidence_label": label,
                    "size_mb": round(fp.stat().st_size / (1024 * 1024), 2),
                    "video_url": f"/api/wire/showcase/media/{pack}/{fname}",
                    "poster_url": f"/api/wire/showcase/media/{pack}/{poster}" if poster_fp.is_file() else None,
                })

        # Curated evaluation charts
        charts: list[dict[str, Any]] = []
        c_specs = [
            ("v9_charts", "v9_overview_gates_latency.png", "v9 全门禁与端到端延迟总览", "Windows CPU 实测 P50/P95/P99 与 12 段联合回归门禁总览"),
            ("v9_charts", "v9_m1_imm_maneuver_and_s9.png", "M1 3 模型 IMM-EKF 机动预测对比", "合成机动矩阵 0.5 s 端点误差 -34.07% 与 S9 实测误差分布"),
            ("v9_charts", "v9_m2_semantics_loso_and_scene.png", "M2 场地无关强语义 12-Fold LOSO 评估", "FG Macro-F1 0.8177、thin_wire F1 0.9619、ECE 0.0044（PSEUDO_LABELED）"),
            ("v9_charts", "v9_m2_static_multiview_se2.png", "静态多朝向 SE(2) 旋转/平移不变性检验", "+113° 旋转 + [220, -135] m 平移类别最大漂移 35.15% → 0.20%"),
            ("moving_v1_charts", "s1_empty_field_audit.png", "20261116 S1 空场 0.00% 误报审计", "无人静场区间 300–405f 0.00% 误报与 410–595f 跑道真实行人抽帧核查"),
            ("human3d_videos", "preview_v1_vs_v2_comparison_1125_s2_summary.png", "1125 S2 v1 vs v2 量化演进总结图", "UNKNOWN 占比、标签闪烁率、双持线人覆盖与时延对比"),
        ]
        for pack, fname, title, desc in c_specs:
            rel_dir, _ = ALLOWED_MEDIA_PACKS[pack]
            fp = root / rel_dir / fname
            if fp.is_file():
                charts.append({
                    "id": f"{pack}:{fname}",
                    "title": title,
                    "description": desc,
                    "url": f"/api/wire/showcase/media/{pack}/{fname}",
                })

        # Trim heavy fields from metrics so payload stays snappy
        h3_trimmed = None
        if isinstance(human3d, dict):
            rp = human3d.get("real_pcap_diagnostic") or {}
            sb = human3d.get("synthetic_benchmark") or {}
            h3_trimmed = {
                "schema_version": human3d.get("schema_version"),
                "environment": human3d.get("environment"),
                "config_hashes": human3d.get("config_hashes"),
                "synthetic_summary": sb.get("summary"),
                "synthetic_gates": sb.get("gates"),
                "synthetic_scenarios": sb.get("per_scenario"),
                "real_gates": rp.get("gates"),
                "latency_summary": rp.get("latency_summary"),
                "key_sessions_summary": rp.get("key_sessions_summary"),
                "s1_empty_field_audit": rp.get("s1_empty_field_audit"),
                "prefix_causality": rp.get("prefix_causality"),
            }

        v9_trimmed = None
        if isinstance(v9, dict):
            v9_trimmed = {
                "schema_version": v9.get("schema_version"),
                "config_sha256": v9.get("config_sha256"),
                "all_causal_audits_passed": v9.get("all_causal_audits_passed"),
                "causal_audit_count": v9.get("causal_audit_count"),
                "m0_replay_mmap": v9.get("m0_replay_mmap"),
                "m1_synthetic_maneuver_ab": v9.get("m1_synthetic_maneuver_ab"),
                "static_multiview_comparison": v9.get("static_multiview_comparison"),
                "claims": v9.get("claims"),
            }

        fusion_trimmed = None
        if isinstance(fusion, dict):
            fusion_trimmed = {
                "slam_map_points": fusion.get("slam_map_points"),
                "causal_audit_summary": fusion.get("causal_audit_summary"),
                "sessions": {
                    k: {
                        "alignment": v.get("alignment"),
                        "mode_m_slam_bg": v.get("mode_m_slam_bg"),
                        "mode_b_50f_ref": v.get("mode_b_50f_ref"),
                    }
                    for k, v in (fusion.get("sessions") or {}).items()
                },
            }

        return {
            "schema_version": SCHEMA_VERSION,
            "human_3d": h3_trimmed,
            "v9_imm_semantics": v9_trimmed,
            "slam_wire_fusion": fusion_trimmed,
            "video_manifest": vid_manifest if isinstance(vid_manifest, list) else [],
            "videos": videos,
            "charts": charts,
        }

    @router.get("/media/{pack}/{filename}")
    def serve_media(pack: str, filename: str):
        """Serve allowlisted PNG charts and HD MP4 comparison videos safely (with Range support)."""
        if pack not in ALLOWED_MEDIA_PACKS:
            raise HTTPException(404, "未知媒体包")
        safe_name = Path(filename).name
        if safe_name != filename or safe_name in ("", ".", ".."):
            raise HTTPException(400, "非法文件名")
        rel_dir, allowed_exts = ALLOWED_MEDIA_PACKS[pack]
        base_dir = (root / rel_dir).resolve()
        target = (base_dir / safe_name).resolve()
        if not target.is_relative_to(base_dir) or target.suffix.lower() not in allowed_exts or not target.is_file():
            raise HTTPException(404, "媒体文件不存在")
        media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "image/png"
        return FileResponse(target, media_type=media_type)

    return router
