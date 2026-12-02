"""One-click 8-scenario airborne 200 m+ 6-DoF SIL benchmark, S3 A/B ablation & evidence generator.

Usage (PowerShell):
  .\\web\\.venv\\Scripts\\python.exe tools\\eval_airborne_200m_sim.py
  .\\web\\.venv\\Scripts\\python.exe tools\\eval_airborne_200m_sim.py \\
      --output-dir Plan\\evidence\\thin-wire\\20261129-airborne-200m-sil \\
      --render-summary-png

All simulation outputs are explicitly marked ``SYNTHETIC`` and
``PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED``. Real 200 m+ airborne wire echoes,
hardware synchronization, frozen extrinsics, and embedded board real-time acceptance
remain strictly ``NOT_EVALUATED``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any

# Prevent OpenBLAS multi-thread oversubscription so CPU latency matches embedded single-thread budgets.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "packages/na70_core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packages/na70_core"))

from na70_core.wire import (  # noqa: E402
    AIRBORNE_SCENARIO_BUILDERS,
    AIRBORNE_SIM_CLASSIFICATION,
    AIRBORNE_SIM_SCHEMA_VERSION,
    ALERT_ADVISORY,
    ALERT_CAUTION,
    ALERT_WARNING,
    AVOIDANCE_READINESS_LABEL,
    DEFAULT_AIRBORNE_WIRE_CONFIG_PATH,
    DEFAULT_PLAYGROUND_WIRE_CONFIG_PATH,
    PLAYGROUND_STATUS_MEASURED,
    build_airborne_scenario,
    export_airborne_replay_bundle,
    load_airborne_wire_config,
    load_playground_wire_config,
    run_airborne_scenario,
)

SCENARIO_ORDER = (
    "s1_cruise_240m_single",
    "s2_35mps_260m_three_phase",
    "s3_20mps_maneuver_10dps_ablation",
    "s4_25mps_230m_tower_terrain_clutter",
    "s5_20mps_220m_large_sag_4p5m",
    "s6_negative_open_sky_clutter",
    "s7_fault_injection_grade_c_dropout",
    "s8_40mps_highspeed_alert_ladder",
    "s9_ultra_sparse_240m_risley",
    "s10_safe_flyover_35m_clearance",
    "s11_turning_cutin_12dps",
    "s12_double_layer_crossing_wires",
)


def evaluate_gates(
    results_by_id: dict[str, dict[str, Any]],
    s3_off_summary: dict[str, Any],
    pg_sha256: str,
) -> dict[str, Any]:
    gates: dict[str, dict[str, Any]] = {}

    # Gate 0: Ground playground config bit-exact SHA-256 unchanged
    expected_pg_sha = "8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed"
    gates["ground_playground_sha256_preserved"] = {
        "passed": pg_sha256 == expected_pg_sha,
        "actual": pg_sha256,
        "expected": expected_pg_sha,
    }

    # Gate 1: S1/S2/S4/S5/S8 >200 m acquisition & continuous tracking
    for sid in (
        "s1_cruise_240m_single",
        "s2_35mps_260m_three_phase",
        "s4_25mps_230m_tower_terrain_clutter",
        "s5_20mps_220m_large_sag_4p5m",
        "s8_40mps_highspeed_alert_ladder",
    ):
        s = results_by_id[sid]["summary"]
        passed = (
            s["first_detect_range_m"] is not None
            and float(s["first_detect_range_m"]) >= 200.0
            and int(s["over_200m_updates"]) >= 3
            and int(s["measured_updates"]) >= 6
        )
        gates[f"{sid}_over_200m_lock"] = {
            "passed": passed,
            "first_detect_range_m": s["first_detect_range_m"],
            "over_200m_updates": s["over_200m_updates"],
            "measured_updates": s["measured_updates"],
        }

    # Gate 2: S2 3-phase concurrent multi-wire tracking (>= 2-3 wires, zero cross-talk)
    s2 = results_by_id["s2_35mps_260m_three_phase"]["summary"]
    gates["s2_three_phase_concurrent_tracking"] = {
        "passed": (
            int(s2["max_concurrent_tracks"]) >= 2
            and int(s2["concurrent_ge2_updates"]) >= 5
            and int(s2.get("crosstalk_frames", 0)) == 0
        ),
        "max_concurrent_tracks": s2["max_concurrent_tracks"],
        "concurrent_ge2_updates": s2["concurrent_ge2_updates"],
        "concurrent_ge3_updates": s2["concurrent_ge3_updates"],
        "crosstalk_frames": s2.get("crosstalk_frames", 0),
    }

    # Gate 2b (S0.2): S4 cluttered scene catenary trigger rate >= 50%
    s4 = results_by_id["s4_25mps_230m_tower_terrain_clutter"]["summary"]
    gates["s4_clutter_catenary_trigger_rate"] = {
        "passed": float(s4.get("catenary_fit_ratio", 0.0)) >= 0.50 and int(s4["catenary_fit_updates"]) >= 8,
        "catenary_fit_updates": s4["catenary_fit_updates"],
        "measured_updates": s4["measured_updates"],
        "catenary_fit_ratio": s4.get("catenary_fit_ratio", 0.0),
        "czm_total_filtered_points": s4.get("czm_total_filtered_points", 0),
    }

    # Gate 3: S3 intra-frame SE(3) deskew A/B ablation improvement
    s3_on = results_by_id["s3_20mps_maneuver_10dps_ablation"]["summary"]
    det_on = float(s3_on["over_200m_detection_rate"] or 0.0)
    det_off = float(s3_off_summary["over_200m_detection_rate"] or 0.0)
    rms_on = s3_on["mean_rms_orthogonal_m"]
    rms_off = s3_off_summary["mean_rms_orthogonal_m"]
    rms_improved = (
        rms_on is not None
        and (rms_off is None or float(rms_on) < float(rms_off) * 0.85)
    )
    gates["s3_intra_frame_deskew_ablation"] = {
        "passed": det_on > det_off + 0.15 and det_on >= 0.70 and rms_improved,
        "over_200m_det_rate_on": det_on,
        "over_200m_det_rate_off": det_off,
        "mean_rms_m_on": rms_on,
        "mean_rms_m_off": rms_off,
    }

    # Gate 4: S5 large-sag catenary accuracy improvement vs straight chord (S0.2 hard target: sag in [3.80, 4.80] m & pt_err < 0.12 m)
    s5 = results_by_id["s5_20mps_220m_large_sag_4p5m"]["summary"]
    s5_sag = s5["mean_catenary_sag_m"]
    s5_pt_err = s5["mean_catenary_point_err_m"]
    cat_better = (
        int(s5["catenary_fit_updates"]) >= 5
        and s5_sag is not None
        and 3.80 <= float(s5_sag) <= 4.80
        and s5_pt_err is not None
        and float(s5_pt_err) < 0.12
        and s5["mean_chord_point_err_m"] is not None
        and float(s5_pt_err) < float(s5["mean_chord_point_err_m"]) * 0.60
    )
    gates["s5_catenary_clearance_improvement"] = {
        "passed": cat_better,
        "catenary_fit_updates": s5["catenary_fit_updates"],
        "mean_catenary_sag_m": s5["mean_catenary_sag_m"],
        "mean_catenary_point_err_m": s5["mean_catenary_point_err_m"],
        "mean_chord_point_err_m": s5["mean_chord_point_err_m"],
        "mean_catenary_range_err_m": s5["mean_catenary_range_err_m"],
        "mean_chord_range_err_m": s5["mean_chord_range_err_m"],
    }

    # Gate 5: S6 negative sample 0% false alarm rate
    s6 = results_by_id["s6_negative_open_sky_clutter"]["summary"]
    gates["s6_negative_zero_false_alarm"] = {
        "passed": float(s6["false_alarm_rate"] or 0.0) == 0.0,
        "false_alarm_rate": s6["false_alarm_rate"],
        "measured_updates": s6["measured_updates"],
    }

    # Gate 6: S7 fault injection 100% UNOBSERVABLE + 0 false locks + recovery reacquire
    s7 = results_by_id["s7_fault_injection_grade_c_dropout"]["summary"]
    gates["s7_fault_injection_failsafe_and_recovery"] = {
        "passed": (
            int(s7["fault_ticks_total"]) >= 5
            and float(s7["fault_unobservable_accuracy"] or 0.0) == 1.0
            and int(s7["fault_false_locks"]) == 0
            and bool(s7["post_recovery_reacquired"])
        ),
        "fault_ticks_total": s7["fault_ticks_total"],
        "fault_unobservable_accuracy": s7["fault_unobservable_accuracy"],
        "fault_false_locks": s7["fault_false_locks"],
        "post_recovery_reacquired": s7["post_recovery_reacquired"],
    }

    # Gate 7: S8 40 m/s smooth monotonic alert ladder ADVISORY -> CAUTION -> WARNING
    s8 = results_by_id["s8_40mps_highspeed_alert_ladder"]["summary"]
    gates["s8_alert_ladder_monotonic"] = {
        "passed": (
            s8["alert_ladder_stages_hit"] == [ALERT_ADVISORY, ALERT_CAUTION, ALERT_WARNING]
            and bool(s8["alert_ladder_monotonic"])
        ),
        "stages_hit": s8["alert_ladder_stages_hit"],
        "monotonic": s8["alert_ladder_monotonic"],
    }

    # Gate 7b (S0.4): S9 ultra-sparse Risley blind-zone continuous tracking
    if "s9_ultra_sparse_240m_risley" in results_by_id:
        s9 = results_by_id["s9_ultra_sparse_240m_risley"]["summary"]
        gates["s9_ultra_sparse_blind_zone_tracking"] = {
            "passed": (
                s9["first_detect_range_m"] is not None
                and float(s9["first_detect_range_m"]) >= 200.0
                and int(s9["over_200m_updates"]) >= 3
                and int(s9["active_updates"]) >= 12
            ),
            "first_detect_range_m": s9["first_detect_range_m"],
            "over_200m_updates": s9["over_200m_updates"],
            "active_updates": s9["active_updates"],
            "measured_updates": s9["measured_updates"],
        }

    # Gate 7c (S0.4): S10 safe flyover (35 m above wire) zero WARNING false positives
    if "s10_safe_flyover_35m_clearance" in results_by_id:
        s10 = results_by_id["s10_safe_flyover_35m_clearance"]["summary"]
        gates["s10_safe_flyover_zero_warning_fp"] = {
            "passed": (
                s10["first_detect_range_m"] is not None
                and float(s10["first_detect_range_m"]) >= 200.0
                and int(s10.get("warning_updates", 0)) == 0
                and int(s10.get("safe_pass_by_updates", 0)) >= 5
            ),
            "first_detect_range_m": s10["first_detect_range_m"],
            "warning_updates": s10.get("warning_updates", 0),
            "caution_or_warning_updates": s10.get("caution_or_warning_updates", 0),
            "safe_pass_by_updates": s10.get("safe_pass_by_updates", 0),
        }

    # Gate 7d (S0.4): S11 12 deg/s turning cut-in detects TURN_CUT_IN_CONFLICT and escalates timely
    if "s11_turning_cutin_12dps" in results_by_id:
        s11 = results_by_id["s11_turning_cutin_12dps"]["summary"]
        gates["s11_turning_cutin_timely_alert"] = {
            "passed": (
                int(s11.get("safe_pass_by_updates", 0)) >= 2
                and int(s11.get("turn_cutin_updates", 0)) >= 3
                and int(s11.get("caution_or_warning_updates", 0)) >= 5
            ),
            "safe_pass_by_updates": s11.get("safe_pass_by_updates", 0),
            "turn_cutin_updates": s11.get("turn_cutin_updates", 0),
            "caution_or_warning_updates": s11.get("caution_or_warning_updates", 0),
            "warning_updates": s11.get("warning_updates", 0),
        }

    # Gate 7e (S0.4): S12 double-layer crossing wires (4.5 m height diff, 22 deg angle) >= 2 tracks zero cross-talk
    if "s12_double_layer_crossing_wires" in results_by_id:
        s12 = results_by_id["s12_double_layer_crossing_wires"]["summary"]
        gates["s12_double_layer_crossing_zero_crosstalk"] = {
            "passed": (
                s12["first_detect_range_m"] is not None
                and float(s12["first_detect_range_m"]) >= 200.0
                and int(s12["max_concurrent_tracks"]) >= 2
                and int(s12["concurrent_ge2_updates"]) >= 6
                and int(s12.get("crosstalk_frames", 0)) == 0
            ),
            "first_detect_range_m": s12["first_detect_range_m"],
            "max_concurrent_tracks": s12["max_concurrent_tracks"],
            "concurrent_ge2_updates": s12["concurrent_ge2_updates"],
            "crosstalk_frames": s12.get("crosstalk_frames", 0),
        }

    # Gate 8: Strict causal prefix-truncation audit (0 violations)
    total_checks = sum(int(results_by_id[sid]["summary"]["causality_checks"]) for sid in SCENARIO_ORDER)
    total_viol = sum(int(results_by_id[sid]["summary"]["causality_violations"]) for sid in SCENARIO_ORDER)
    gates["strict_prefix_causality_zero_violations"] = {
        "passed": total_checks > 0 and total_viol == 0,
        "total_checks": total_checks,
        "total_violations": total_viol,
    }

    # Gate 9: Windows CPU single-frame update P95 < 25 ms
    max_p95 = max(float(results_by_id[sid]["summary"]["processing_ms_p95"]) for sid in SCENARIO_ORDER)
    all_proc = [
        float(r["processing_ms"])
        for sid in SCENARIO_ORDER
        for r in results_by_id[sid]["rows"]
        if r.get("processing_ms") is not None
    ]
    overall_p95 = round(float(np.quantile(all_proc, 0.95)), 3) if all_proc else 0.0
    gates["cpu_update_p95_under_25ms"] = {
        "passed": max_p95 < 25.0 and overall_p95 < 25.0,
        "overall_p95_ms": overall_p95,
        "worst_scenario_p95_ms": round(max_p95, 3),
        "budget_ms": 25.0,
    }

    all_passed = all(g["passed"] for g in gates.values())
    return {
        "all_passed": all_passed,
        "passed_count": sum(1 for g in gates.values() if g["passed"]),
        "total_count": len(gates),
        "gates": gates,
    }


def render_summary_png(
    scenarios: dict[str, Any],
    results_by_id: dict[str, dict[str, Any]],
    s3_off_run: dict[str, Any],
    out_png: Path,
) -> Path | None:
    """Render a compact 2x2 diagnostic comparison figure for the SIL evidence bundle."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    fig = plt.figure(figsize=(15, 9.5), dpi=130, facecolor="#0b131e")
    fig.suptitle(
        "NA70 Airborne 200 m+ Wire Obstacle-Avoidance SIL Benchmark  |  SYNTHETIC  |  PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED",
        color="#f1f5f9",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )

    # Panel 1: S2 3-phase 260 m parallel HV corridor (3D view)
    ax1 = fig.add_subplot(2, 2, 1, projection="3d", facecolor="#0f1a29")
    sc2 = scenarios["s2_35mps_260m_three_phase"]
    res2 = results_by_id["s2_35mps_260m_three_phase"]
    best_r2 = max(res2["rows"], key=lambda r: (int(r.get("active_track_count", 0) or 0), int(r["frame"])), default=None)
    if best_r2 is not None:
        f2 = int(best_r2["frame"])
        win_pts = [fr.points_xyzi[:, :3] for fr in sc2.frames if f2 - 3 <= fr.frame_index <= f2 and len(fr.points_xyzi)]
        if win_pts:
            pts_c = np.vstack(win_pts)
            ax1.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2], s=3, c="#64748b", alpha=0.55, label="4-frame pts")
        adv2 = best_r2.get("avoidance_advisory") or {}
        colors = ["#22d3ee", "#e879f9", "#facc15"]
        for wi, w in enumerate(adv2.get("wires") or []):
            cpts = np.asarray(w.get("curve_points_m") or [], dtype=np.float64)
            if len(cpts) >= 2:
                ax1.plot(cpts[:, 0], cpts[:, 1], cpts[:, 2], color=colors[wi % len(colors)], lw=2.4,
                         label=f"{w['track_id']} ({w['closest_range_m']:.1f}m)")
        haz2 = adv2.get("primary_hazard")
        if haz2 and haz2.get("closest_point_sensor_m"):
            cp = haz2["closest_point_sensor_m"]
            ax1.plot([0.0, cp[0]], [0.0, cp[1]], [0.0, cp[2]], color="#ef4444", lw=2.0, ls="--",
                     label=f"Min CLR={haz2['conservative_clearance_m']:.1f}m TTC={haz2['conservative_ttc_s']}s")
    ax1.set_title("S2: 35 m/s 3-Phase Corridor (3.5 m spacing, >200 m)", color="#e2e8f0", fontsize=10.5)
    ax1.set_xlabel("X (m)", color="#94a3b8", fontsize=8)
    ax1.set_ylabel("Y (m)", color="#94a3b8", fontsize=8)
    ax1.set_zlabel("Z (m)", color="#94a3b8", fontsize=8)
    ax1.tick_params(colors="#94a3b8", labelsize=7)
    ax1.legend(loc="upper left", fontsize=7, facecolor="#101d2b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 2: S3 10 deg/s Maneuver A/B Ablation (Intra-Frame SE(3) Deskew ON vs OFF)
    ax2 = fig.add_subplot(2, 2, 2, facecolor="#0f1a29")
    r3_on = results_by_id["s3_20mps_maneuver_10dps_ablation"]["rows"]
    r3_off = s3_off_run["rows"]
    t_on = [r["time_s"] for r in r3_on if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    rms_on = [r["rms_orthogonal_m"] for r in r3_on if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    t_off = [r["time_s"] for r in r3_off if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    rms_off = [r["rms_orthogonal_m"] for r in r3_off if r.get("status") == PLAYGROUND_STATUS_MEASURED and r.get("rms_orthogonal_m") is not None]
    ax2.plot(t_on, rms_on, "-o", color="#22d3ee", lw=2.0, ms=4, label=f"Intra-SE(3) ON (>200m det={results_by_id['s3_20mps_maneuver_10dps_ablation']['summary']['over_200m_detection_rate']*100:.0f}%)")
    if t_off:
        ax2.plot(t_off, rms_off, "--s", color="#f97316", lw=1.8, ms=4, label=f"Intra-SE(3) OFF (>200m det={s3_off_run['summary']['over_200m_detection_rate']*100:.0f}%)")
    else:
        ax2.text(0.5, 0.16, f"Intra-SE(3) OFF: 0 measured fits (>200m det={s3_off_run['summary']['over_200m_detection_rate']*100:.0f}%)",
                 transform=ax2.transAxes, color="#f97316", ha="center", fontsize=9.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#101d2b", edgecolor="#f97316", alpha=0.88))
    ax2.set_title("S3: 20 m/s + 10°/s Maneuver A/B Ablation (Orthogonal RMS)", color="#e2e8f0", fontsize=10.5)
    ax2.set_xlabel("Time (s)", color="#94a3b8", fontsize=8.5)
    ax2.set_ylabel("Fit Orthogonal RMS (m)", color="#94a3b8", fontsize=8.5)
    ax2.grid(color="#1e293b", alpha=0.8)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    ax2.legend(loc="upper right", fontsize=8, facecolor="#101d2b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 3: S5 4.5 m Large-Sag Catenary vs Straight Chord Profile (Y-Z Front View)
    ax3 = fig.add_subplot(2, 2, 3, facecolor="#0f1a29")
    sc5 = scenarios["s5_20mps_220m_large_sag_4p5m"]
    res5 = results_by_id["s5_20mps_220m_large_sag_4p5m"]
    cat_r5 = next((r for r in res5["rows"] if r.get("curve_model") == "CATENARY_PARABOLA"), None)
    if cat_r5 is not None:
        f5 = int(cat_r5["frame"])
        fr5 = next(fr for fr in sc5.frames if fr.frame_index == f5)
        if len(fr5.points_xyzi):
            ax3.scatter(fr5.points_xyzi[:, 1], fr5.points_xyzi[:, 2], s=14, c="#94a3b8", alpha=0.75, label="Wire returns")
        seg5 = cat_r5.get("measured_segment_m")
        if seg5:
            ax3.plot([seg5[0][1], seg5[1][1]], [seg5[0][2], seg5[1][2]], "--", color="#f97316", lw=1.8, label="Straight chord")
        haz5 = (cat_r5.get("avoidance_advisory") or {}).get("primary_hazard")
        if haz5 and haz5.get("curve_points_m"):
            cp5 = np.asarray(haz5["curve_points_m"], dtype=np.float64)
            ax3.plot(cp5[:, 1], cp5[:, 2], "-", color="#22d3ee", lw=2.4, label=f"Catenary fit (sag={cat_r5['catenary_sag_m']:.2f}m)")
            p_cl = haz5["closest_point_sensor_m"]
            p_ch = haz5["chord_closest_point_sensor_m"]
            ax3.scatter([p_cl[1]], [p_cl[2]], s=70, c="#ef4444", zorder=5, label=f"Catenary closest (err={res5['summary']['mean_catenary_point_err_m']:.2f}m)")
            ax3.scatter([p_ch[1]], [p_ch[2]], s=60, c="#facc15", marker="x", zorder=5, label=f"Chord closest (err={res5['summary']['mean_chord_point_err_m']:.2f}m)")
    ax3.set_title("S5: 4.5 m Cross-Valley Catenary vs Straight Chord (Y-Z)", color="#e2e8f0", fontsize=10.5)
    ax3.set_xlabel("Lateral Y (m)", color="#94a3b8", fontsize=8.5)
    ax3.set_ylabel("Sensor Z (m)", color="#94a3b8", fontsize=8.5)
    ax3.grid(color="#1e293b", alpha=0.8)
    ax3.tick_params(colors="#94a3b8", labelsize=8)
    ax3.legend(loc="upper center", fontsize=7.5, facecolor="#101d2b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: S7 Fault Injection + S8 40 m/s Alert Ladder Timeline
    ax4 = fig.add_subplot(2, 2, 4, facecolor="#0f1a29")
    r7 = results_by_id["s7_fault_injection_grade_c_dropout"]["rows"]
    r8 = results_by_id["s8_40mps_highspeed_alert_ladder"]["rows"]
    lvl_map = {"CLEAR": 0, "ADVISORY": 1, "CAUTION": 2, "WARNING": 3, "UNOBSERVABLE": -1}
    t8 = [r["time_s"] for r in r8]
    l8 = [lvl_map.get((r.get("avoidance_advisory") or {}).get("alert_level", "CLEAR"), 0) for r in r8]
    t7 = [r["time_s"] for r in r7]
    l7 = [lvl_map.get((r.get("avoidance_advisory") or {}).get("alert_level", "CLEAR"), 0) for r in r7]
    ax4.step(t8, l8, where="post", color="#ef4444", lw=2.2, label="S8 (40 m/s): ADVISORY → CAUTION → WARNING")
    ax4.step(t7, l7, where="post", color="#a855f7", lw=2.0, ls="--", label="S7 (Fault): Grade-C + 1.5s Dropout → UNOBSERVABLE → Reacquire")
    ax4.set_yticks([-1, 0, 1, 2, 3])
    ax4.set_yticklabels(["UNOBS", "CLEAR", "ADVISORY", "CAUTION", "WARNING"], color="#cbd5e1", fontsize=8)
    ax4.set_title("S7 BIT Fail-Safe & S8 40 m/s Monotonic Alert Ladder", color="#e2e8f0", fontsize=10.5)
    ax4.set_xlabel("Time (s)", color="#94a3b8", fontsize=8.5)
    ax4.grid(color="#1e293b", alpha=0.8)
    ax4.tick_params(colors="#94a3b8", labelsize=8)
    ax4.legend(loc="lower right", fontsize=7.5, facecolor="#101d2b", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.945])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def write_report_md(
    out_path: Path,
    payload: dict[str, Any],
    summary_png_name: str | None,
) -> None:
    lines: list[str] = [
        "# NA70 机载 200 m+ 线目标避障感知系统 6-DoF SIL 闭环验证报告",
        "",
        f"- **数据与证据分类**：`{AIRBORNE_SIM_CLASSIFICATION}` / `{AVOIDANCE_READINESS_LABEL}`",
        f"- **配置版本与哈希**：`wire_airborne_200m.yaml` (`config_sha256={payload['airborne_config_sha256']}`)",
        f"- **地面基线保护验证**：`wire_playground.yaml` (`config_sha256={payload['playground_config_sha256']}` — 100% 位级不变)",
        f"- **运行环境**：`{payload['environment']['os']}` / Python `{payload['environment']['python']}` / NumPy `{payload['environment']['numpy']}`（单线程 BLAS）",
        f"- **总体门禁结论**：`{'ALL_PASS' if payload['gate_evaluation']['all_passed'] else 'FAIL'}` (`{payload['gate_evaluation']['passed_count']}/{payload['gate_evaluation']['total_count']}`)",
        "",
        "> [!IMPORTANT]",
        "> 本报告所有指标均为 **标称假想低空飞行器（15–40 m/s、≤15°/s、200 Hz Grade-A 同步 INS）** 上的软件在环仿真结果（`SYNTHETIC`），所有避障输出严格标注 `PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED`。",
        "> **严格保持 `NOT_EVALUATED` 的项目**：真实 200 m+ 机载/高压线回波（W1/W2）、硬件级 PTP/PPS 时间同步、现场冻结外参 `calibration_frozen.yaml`、真实挂飞 6-DoF 自运动补偿、飞控避障安全适航认证、以及 Jetson Orin Nano 4GB / RK3588 板端真机实时性能。",
        "",
        "## 1. 12 场景机载 200 m+ SIL 基准汇总（`SYNTHETIC`）",
        "",
        "| 场景 | 首检距 (m) | >200m 更新帧 | 实测更新帧 | 平均正交 RMS (m) | 最大并发轨 | 悬链线拟合帧 | 误报 / 故障精准率 | 因果违例 | CPU P50 / P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for sid in SCENARIO_ORDER:
        s = payload["scenarios"][sid]
        fd = "—" if s["first_detect_range_m"] is None else f"{s['first_detect_range_m']:.1f}"
        rms = "—" if s["mean_rms_orthogonal_m"] is None else f"{s['mean_rms_orthogonal_m']:.3f}"
        if s["false_alarm_rate"] is not None:
            sp = f"FA={s['false_alarm_rate']*100:.1f}%"
        elif s["fault_unobservable_accuracy"] is not None:
            sp = f"UNOBS={s['fault_unobservable_accuracy']*100:.0f}%, FL={s['fault_false_locks']}, Reacq={s['post_recovery_reacquired']}"
        elif s["alert_ladder_stages_hit"]:
            sp = "→".join(s["alert_ladder_stages_hit"])
        else:
            sp = "—"
        lines.append(
            f"| `{sid}` | {fd} | {s['over_200m_updates']} | {s['measured_updates']} | {rms} | "
            f"{s['max_concurrent_tracks']} | {s['catenary_fit_updates']} | {sp} | "
            f"{s['causality_violations']}/{s['causality_checks']} | "
            f"{s['processing_ms_p50']:.2f} / {s['processing_ms_p95']:.2f} |"
        )

    s3_on = payload["scenarios"]["s3_20mps_maneuver_10dps_ablation"]
    s3_off = payload["s3_ablation_intra_deskew_off"]
    lines.extend([
        "",
        "## 2. S3 大机动（10°/s 偏航 + 6°/s 俯仰）帧内逐包 SE(3) 去畸变同源 A/B 消融",
        "",
        "| 配置 | >200 m 检出率 | >200 m 有效更新帧 | 总实测更新帧 | 平均正交 RMS (m) | 中位正交 RMS (m) | CPU P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **开启帧内逐包 SE(3) 去畸变 (`EgoPoseBuffer`)** | {(s3_on['over_200m_detection_rate'] or 0)*100:.1f}% | {s3_on['over_200m_updates']} | {s3_on['measured_updates']} | {s3_on['mean_rms_orthogonal_m'] if s3_on['mean_rms_orthogonal_m'] is not None else '—'} | {s3_on['median_rms_orthogonal_m'] if s3_on['median_rms_orthogonal_m'] is not None else '—'} | {s3_on['processing_ms_p95']:.2f} |",
        f"| 关闭帧内去畸变（仅帧末位姿帧间补偿） | {(s3_off['over_200m_detection_rate'] or 0)*100:.1f}% | {s3_off['over_200m_updates']} | {s3_off['measured_updates']} | {s3_off['mean_rms_orthogonal_m'] if s3_off['mean_rms_orthogonal_m'] is not None else '—'} | {s3_off['median_rms_orthogonal_m'] if s3_off['median_rms_orthogonal_m'] is not None else '—'} | {s3_off['processing_ms_p95']:.2f} |",
        "",
        "## 3. S5 大垂度（4.5 m）悬链线最近点 vs 直线弦对比",
        "",
    ])
    s5 = payload["scenarios"]["s5_20mps_220m_large_sag_4p5m"]
    lines.extend([
        f"- 悬链线模型触发帧数：`{s5['catenary_fit_updates']}`，平均拟合垂度：`{s5['mean_catenary_sag_m']} m`（真值 `4.500 m`）",
        f"- 3D 最近点位置误差：悬链线曲线 **`{s5['mean_catenary_point_err_m']} m`** vs 直线弦 `{s5['mean_chord_point_err_m']} m`",
        f"- 最近欧氏距离误差：悬链线曲线 **`{s5['mean_catenary_range_err_m']} m`** vs 直线弦 `{s5['mean_chord_range_err_m']} m`",
        "",
        "## 4. 硬性门禁验收明细",
        "",
        "| 门禁项 | 状态 | 关键数值 |",
        "|---|---|---|",
    ])
    for gname, gval in payload["gate_evaluation"]["gates"].items():
        st_lbl = "PASS" if gval["passed"] else "FAIL"
        brief = ", ".join(f"{k}={v}" for k, v in gval.items() if k != "passed")
        lines.append(f"| `{gname}` | **{st_lbl}** | `{brief}` |")

    if summary_png_name:
        lines.extend([
            "",
            "## 5. 可视化总结对比图",
            "",
            f"![Airborne 200m SIL Summary]({summary_png_name})",
        ])

    lines.extend([
        "",
        "## 6. 复现命令",
        "",
        "```powershell",
        ".\\web\\.venv\\Scripts\\python.exe tools\\eval_airborne_200m_sim.py --output-dir Plan\\evidence\\thin-wire\\20261129-airborne-200m-sil --render-summary-png",
        "```",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="NA70 airborne 200 m+ 8-scenario SIL benchmark (SYNTHETIC)")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional evidence output directory")
    ap.add_argument("--export-replay-dir", type=Path, default=None, help="Optional directory to export .na70bin replay bundles")
    ap.add_argument("--render-summary-png", action="store_true", help="Render compact 2x2 summary comparison PNG")
    ap.add_argument("--skip-causality-audit", action="store_true", help="Skip prefix-truncation causality re-runs")
    args = ap.parse_args()

    t_start = time.perf_counter()
    pg_cfg = load_playground_wire_config()
    ab_cfg = load_airborne_wire_config()

    scenarios: dict[str, Any] = {}
    results_by_id: dict[str, dict[str, Any]] = {}
    for sid in SCENARIO_ORDER:
        scen = build_airborne_scenario(sid)
        scenarios[sid] = scen
        gc.collect()
        results_by_id[sid] = run_airborne_scenario(
            scen,
            cfg=ab_cfg,
            intra_deskew=True,
            audit_prefix_causality=not args.skip_causality_audit,
        )

    # S3 same-source A/B ablation with intra-frame packet-level SE(3) deskew OFF
    s3_off_run = run_airborne_scenario(
        scenarios["s3_20mps_maneuver_10dps_ablation"],
        cfg=ab_cfg,
        intra_deskew=False,
        audit_prefix_causality=False,
    )

    gate_eval = evaluate_gates(results_by_id, s3_off_run["summary"], pg_cfg.sha256())
    elapsed_s = round(time.perf_counter() - t_start, 3)

    payload = {
        "schema_version": AIRBORNE_SIM_SCHEMA_VERSION,
        "classification": AIRBORNE_SIM_CLASSIFICATION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "airborne_config_sha256": ab_cfg.sha256(),
        "playground_config_sha256": pg_cfg.sha256(),
        "elapsed_s": elapsed_s,
        "environment": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "scenarios": {sid: results_by_id[sid]["summary"] for sid in SCENARIO_ORDER},
        "s3_ablation_intra_deskew_off": s3_off_run["summary"],
        "gate_evaluation": gate_eval,
        "not_evaluated": [
            "real_200m_airborne_hv_wire_echoes_w1_w2",
            "hardware_ptp_pps_time_sync_grade_a",
            "frozen_extrinsic_calibration_yaml",
            "real_flight_6dof_ego_motion_compensation",
            "flight_control_obstacle_avoidance_certification",
            "embedded_jetson_orin_nano_rk3588_realtime_acceptance",
        ],
    }

    # Print concise console table
    print(f"=== NA70 Airborne 200 m+ SIL Benchmark ({AIRBORNE_SIM_CLASSIFICATION}) | {elapsed_s}s ===")
    print(f"airborne_sha={ab_cfg.sha256()[:12]}  playground_sha={pg_cfg.sha256()[:12]}")
    for sid in SCENARIO_ORDER:
        s = results_by_id[sid]["summary"]
        print(
            f"  {sid:38s} | first={str(s['first_detect_range_m']):>6s}m | >200m={s['over_200m_updates']:2d} "
            f"| meas={s['measured_updates']:2d} | rms={str(s['mean_rms_orthogonal_m']):>6s}m "
            f"| trks={s['max_concurrent_tracks']} | cat={s['catenary_fit_updates']:2d} "
            f"| P95={s['processing_ms_p95']:5.2f}ms | caus={s['causality_violations']}/{s['causality_checks']}"
        )
    s3_on_s = results_by_id["s3_20mps_maneuver_10dps_ablation"]["summary"]
    s3_off_s = s3_off_run["summary"]
    print(
        f"  S3 A/B ablation: ON(>200m_det={s3_on_s['over_200m_detection_rate']}, rms={s3_on_s['mean_rms_orthogonal_m']}) "
        f"vs OFF(>200m_det={s3_off_s['over_200m_detection_rate']}, rms={s3_off_s['mean_rms_orthogonal_m']})"
    )
    print(f"Gates: {gate_eval['passed_count']}/{gate_eval['total_count']} -> {'ALL PASS' if gate_eval['all_passed'] else 'FAILED'}")
    for gname, gval in gate_eval["gates"].items():
        if not gval["passed"]:
            print(f"  [FAIL] {gname}: {gval}")

    if args.export_replay_dir is not None:
        args.export_replay_dir.mkdir(parents=True, exist_ok=True)
        for sid in SCENARIO_ORDER:
            export_airborne_replay_bundle(scenarios[sid], args.export_replay_dir / sid, cfg=ab_cfg, intra_deskew=True)
        print(f"Exported {len(SCENARIO_ORDER)} offline replay bundles to {args.export_replay_dir}")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(DEFAULT_AIRBORNE_WIRE_CONFIG_PATH, args.output_dir / "wire_airborne_200m.yaml")
        png_name = None
        if args.render_summary_png:
            png_path = render_summary_png(scenarios, results_by_id, s3_off_run, args.output_dir / "airborne_200m_sil_summary.png")
            if png_path is not None:
                png_name = png_path.name
        write_report_md(args.output_dir / "REPORT.md", payload, png_name)
        print(f"Evidence bundle written to {args.output_dir}")

    return 0 if gate_eval["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
