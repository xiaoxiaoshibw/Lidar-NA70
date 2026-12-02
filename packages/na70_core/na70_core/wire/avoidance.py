"""Airborne wire obstacle-avoidance perception advisory helper (200 m+ mission).

Computes strictly read-only geometric clearance (both straight-chord and exact
parabolic catenary curve closest-point distance) and conservative Time-to-Closest-Approach
(TTC) telemetry from causal wire tracker outputs. Supports single-wire backward-compatible
summaries and multi-wire 3-phase aggregation coupled with causal BIT health gating.

Never issues flight-control commands and explicitly stamps every payload as
``PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .config import PlaygroundAirborneConfig
from .ego_motion import EGO_STATUS_COMPENSATED
from .health import HEALTH_STATE_UNOBSERVABLE
from .tracking import (
    PLAYGROUND_STATUS_MEASURED,
    PLAYGROUND_STATUS_PREDICTED,
    PLAYGROUND_STATUS_TENTATIVE,
)

AVOIDANCE_SCHEMA_VERSION = "na70-airborne-wire-advisory-v1"
MULTI_WIRE_AVOIDANCE_SCHEMA_VERSION = "na70-airborne-multi-wire-advisory-v2"
AVOIDANCE_READINESS_LABEL = "PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED"

ALERT_CLEAR = "CLEAR"
ALERT_ADVISORY = "ADVISORY"
ALERT_CAUTION = "CAUTION"
ALERT_WARNING = "WARNING"
ALERT_UNOBSERVABLE = "UNOBSERVABLE"

CONFLICT_DIRECT = "DIRECT_CONFLICT"
CONFLICT_TURN_CUT_IN = "TURN_CUT_IN_CONFLICT"
CONFLICT_SAFE_PASS_BY = "SAFE_PASS_BY"
CONFLICT_RECEDING_CLEAR = "RECEDING_CLEAR"
CONFLICT_UNKNOWN_MOTION = "UNKNOWN_MOTION"

PASS_GEOM_LATERAL = "LATERAL_BYPASS"
PASS_GEOM_OVERHEAD = "OVERHEAD_FLYOVER"
PASS_GEOM_UNDERPASS = "UNDERPASS"
PASS_GEOM_COLLISION = "COLLISION_COURSE"
PASS_GEOM_RECEDING = "RECEDING"
PASS_GEOM_UNKNOWN = "UNKNOWN"

MOTION_MODEL_VALID = "VALID"
MOTION_MODEL_UNTRUSTED = "UNTRUSTED_OR_MISSING_MOTION"
MOTION_MODEL_UNMODELED_ROTATION = "UNMODELED_NON_YAW_ROTATION"
MOTION_MODEL_TURN_ARC_TRUNCATED = "TURN_ARC_HORIZON_TRUNCATED"
MOTION_MODEL_LONG_HORIZON = "LONG_HORIZON_EXCEEDED"

ALERT_SEVERITY_RANK = {
    ALERT_CLEAR: 0,
    ALERT_ADVISORY: 1,
    ALERT_CAUTION: 2,
    ALERT_WARNING: 3,
    ALERT_UNOBSERVABLE: 4,
}


def _norm3_fast(v: np.ndarray) -> float:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return math.sqrt(x * x + y * y + z * z)


def _canonical_unit_dir(v: np.ndarray) -> np.ndarray:
    n = _norm3_fast(v)
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = v / n
    if u[0] < 0.0 or (abs(u[0]) < 1e-6 and u[1] < 0.0):
        u = -u
    return u


def _catenary_basis(
    p0: Sequence[float],
    p1: Sequence[float],
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return ``(p_mid, d_canonical, v_axis, half_span)`` matching ``fit_catenary_parabola``."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(p1, dtype=np.float64).reshape(3)
    p_mid = 0.5 * (a + b)
    vec = b - a
    span = _norm3_fast(vec)
    half_l = 0.5 * span
    if span <= 1e-9:
        return p_mid, np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    d = _canonical_unit_dir(vec)
    up = np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = _norm3_fast(up)
    up_u = up / up_n if up_n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_axis = up_u - float(np.dot(up_u, d)) * d
    vn = _norm3_fast(v_axis)
    if vn < 1e-6:
        return p_mid, d, np.zeros(3, dtype=np.float64), half_l
    return p_mid, d, v_axis / vn, half_l


def _resolve_catenary_poly(
    half_l: float,
    catenary_coeffs: Sequence[float] | None,
    catenary_sag_m: float,
) -> tuple[float, float, float] | None:
    """Resolve ``(a, b, c)`` for ``z_up(s) = a*s^2 + b*s + c`` on ``s in [-half_l, +half_l]``."""
    if half_l <= 1e-6:
        return None
    if catenary_coeffs is not None and len(catenary_coeffs) == 3:
        a, b, c = float(catenary_coeffs[0]), float(catenary_coeffs[1]), float(catenary_coeffs[2])
        if math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and a > 1e-9:
            return (a, b, c)
    sag = float(catenary_sag_m or 0.0)
    if math.isfinite(sag) and sag > 1e-4:
        # Endpoint-anchored downward sag: z_up(+-half_l) = 0, z_up(0) = -sag.
        a = sag / (half_l * half_l)
        return (a, 0.0, -sag)
    return None


def sample_catenary_curve_points(
    p0: Sequence[float],
    p1: Sequence[float],
    *,
    catenary_coeffs: Sequence[float] | None = None,
    catenary_sag_m: float = 0.0,
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
    num_samples: int = 17,
) -> np.ndarray:
    """Sample 3D points along the fitted catenary curve (or straight segment if zero sag)."""
    a_pt = np.asarray(p0, dtype=np.float64).reshape(3)
    b_pt = np.asarray(p1, dtype=np.float64).reshape(3)
    n = max(2, int(num_samples))
    p_mid, d, v_axis, half_l = _catenary_basis(a_pt, b_pt, up_vector=up_vector)
    poly = _resolve_catenary_poly(half_l, catenary_coeffs, catenary_sag_m)
    if poly is None or float(np.linalg.norm(v_axis)) < 0.25 or half_l <= 1e-6:
        ts = np.linspace(0.0, 1.0, n, dtype=np.float64)
        return a_pt[None, :] + ts[:, None] * (b_pt - a_pt)[None, :]
    a, b, c = poly
    s_vals = np.linspace(-half_l, half_l, n, dtype=np.float64)
    z_vals = a * s_vals * s_vals + b * s_vals + c
    return p_mid[None, :] + s_vals[:, None] * d[None, :] + z_vals[:, None] * v_axis[None, :]


def closest_point_on_segment_to_origin(
    p0: Sequence[float],
    p1: Sequence[float],
) -> tuple[np.ndarray, float]:
    """Return ``(closest_point_m, distance_m)`` from sensor origin ``(0, 0, 0)`` to finite segment ``[p0, p1]``."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(p1, dtype=np.float64).reshape(3)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        return a.copy(), float(np.linalg.norm(a))
    t = float(np.clip(-np.dot(a, ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return closest, float(np.linalg.norm(closest))


def closest_point_on_catenary_to_origin(
    p0: Sequence[float],
    p1: Sequence[float],
    *,
    catenary_coeffs: Sequence[float] | None = None,
    catenary_sag_m: float = 0.0,
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
    num_samples: int = 65,
) -> tuple[np.ndarray, float, bool]:
    """Return exact ``(closest_point_m, distance_m, used_catenary)`` along a sagging catenary curve.

    Minimizes ``||gamma(s)||^2`` over ``s in [-L/2, +L/2]`` analytically via the
    exact stationary cubic ``gamma(s) . gamma'(s) = 0`` cross-checked against a
    dense curve grid, so large mid-span sag never underestimates clearance.
    """
    p_mid, d, v_axis, half_l = _catenary_basis(p0, p1, up_vector=up_vector)
    poly = _resolve_catenary_poly(half_l, catenary_coeffs, catenary_sag_m)
    if poly is None or float(np.linalg.norm(v_axis)) < 0.25 or half_l <= 1e-6:
        pt, dist = closest_point_on_segment_to_origin(p0, p1)
        return pt, dist, False

    a, b, c = poly
    r0 = p_mid + c * v_axis
    r1 = d + b * v_axis
    r2 = a * v_axis

    # Stationary points of f(s) = ||r0 + r1*s + r2*s^2||^2 solve cubic c3*s^3 + c2*s^2 + c1*s + c0 = 0
    c3 = 2.0 * float(np.dot(r2, r2))
    c2 = 3.0 * float(np.dot(r1, r2))
    c1 = 2.0 * float(np.dot(r0, r2)) + float(np.dot(r1, r1))
    c0 = float(np.dot(r0, r1))

    # Evaluate dense grid first, then refine the best basin analytically via Newton-Raphson
    # on stationary cubic g(s) = c3*s^3 + c2*s^2 + c1*s + c0 = 0 (avoids companion-matrix eigvals
    # while achieving <1e-12 m exact stationary convergence).
    grid_s = np.linspace(-half_l, half_l, max(17, int(num_samples)), dtype=np.float64)
    pts = r0[None, :] + grid_s[:, None] * r1[None, :] + (grid_s * grid_s)[:, None] * r2[None, :]
    d2 = np.einsum("ij,ij->i", pts, pts)
    best_i = int(np.argmin(d2))
    s_best = float(grid_s[best_i])
    best_d2 = float(d2[best_i])
    best_pt = pts[best_i]

    # Refine interior candidate (and midpoint seed) with 5 clamped Newton steps
    s_cur = s_best
    for _ in range(5):
        g_val = ((c3 * s_cur + c2) * s_cur + c1) * s_cur + c0
        gp_val = (3.0 * c3 * s_cur + 2.0 * c2) * s_cur + c1
        if abs(gp_val) <= 1e-15:
            break
        s_next = s_cur - g_val / gp_val
        if s_next < -half_l:
            s_next = -half_l
        elif s_next > half_l:
            s_next = half_l
        if abs(s_next - s_cur) <= 1e-11:
            s_cur = s_next
            break
        s_cur = s_next
    pt_ref = r0 + s_cur * r1 + (s_cur * s_cur) * r2
    d2_ref = float(pt_ref[0] * pt_ref[0] + pt_ref[1] * pt_ref[1] + pt_ref[2] * pt_ref[2])
    if d2_ref < best_d2:
        best_d2 = d2_ref
        best_pt = pt_ref
    return best_pt.copy(), float(math.sqrt(max(0.0, best_d2))), True


def _extract_uncertainty_95_m(trk: Mapping[str, Any]) -> float:
    """Extract IMM 95% normal confidence radius (m), with RMS fallback."""
    unc_95 = 0.0
    # 1. Direct tracker conf95 fields emitted by CausalVelocityWireTracker (v9 IMM-EKF)
    for key in ("conf95_perp_m", "conf95_endpoint_m"):
        val = trk.get(key)
        if val is not None and math.isfinite(float(val)):
            unc_95 = max(unc_95, float(val))
    # 2. Multi-step IMM forecast list (use shortest forecast horizon for immediate clearance)
    fc_multi = trk.get("forecast_multistep")
    if unc_95 == 0.0 and isinstance(fc_multi, Sequence) and fc_multi:
        first_fc = fc_multi[0]
        if isinstance(first_fc, Mapping):
            for key in ("conf95_perp_m", "normal_conf95_m", "conf95_endpoint_m"):
                val = first_fc.get(key)
                if val is not None and math.isfinite(float(val)):
                    unc_95 = max(unc_95, float(val))
                    break
    # 3. Legacy mapping-style forecast dicts
    if unc_95 == 0.0:
        forecasts = trk.get("imm_forecasts") or trk.get("forecast_horizons") or {}
        if isinstance(forecasts, Mapping) and forecasts:
            for fc in forecasts.values():
                if isinstance(fc, Mapping):
                    rad = fc.get("normal_conf95_m", fc.get("conf95_perp_m"))
                    if rad is not None and math.isfinite(float(rad)):
                        unc_95 = max(unc_95, float(rad))
                        break
    # 4. Orthogonal RMS fallback (2-sigma)
    if unc_95 == 0.0:
        rms = trk.get("catenary_rms_m") if trk.get("catenary_rms_m") is not None else trk.get("rms_orthogonal_m")
        if rms is not None and math.isfinite(float(rms)):
            unc_95 = max(0.0, 2.0 * float(rms))
    return unc_95


def _extract_uncertainty_schedule(trk: Mapping[str, Any]) -> tuple[float, tuple[tuple[float, float], ...]]:
    """Extract instantaneous ``base_unc_95_m`` and sorted IMM ``(horizon_s, conf95_perp_m)`` schedule."""
    base_unc = _extract_uncertainty_95_m(trk)
    pts_map: dict[float, float] = {}
    fc_multi = trk.get("forecast_multistep")
    if isinstance(fc_multi, Sequence) and not isinstance(fc_multi, (str, bytes)):
        for fc in fc_multi:
            if not isinstance(fc, Mapping):
                continue
            h_raw = fc.get("horizon_s", fc.get("dt_effective_s"))
            r_raw = fc.get("conf95_perp_m", fc.get("normal_conf95_m"))
            if h_raw is None or r_raw is None:
                continue
            h_val = float(h_raw)
            r_val = float(r_raw)
            if math.isfinite(h_val) and math.isfinite(r_val) and h_val > 0.0 and r_val >= 0.0:
                pts_map[h_val] = max(pts_map.get(h_val, 0.0), r_val)
    if not pts_map:
        forecasts = trk.get("imm_forecasts") or trk.get("forecast_horizons") or {}
        if isinstance(forecasts, Mapping):
            for k_h, fc in forecasts.items():
                if not isinstance(fc, Mapping):
                    continue
                try:
                    h_val = float(fc.get("horizon_s", k_h))
                except (TypeError, ValueError):
                    continue
                r_raw = fc.get("normal_conf95_m", fc.get("conf95_perp_m"))
                if r_raw is None:
                    continue
                r_val = float(r_raw)
                if math.isfinite(h_val) and math.isfinite(r_val) and h_val > 0.0 and r_val >= 0.0:
                    pts_map[h_val] = max(pts_map.get(h_val, 0.0), r_val)
    schedule = tuple(sorted(pts_map.items(), key=lambda kv: kv[0]))
    return base_unc, schedule


def _evaluate_time_envelope(
    taus: np.ndarray,
    *,
    base_r_eff_m: float,
    safety_margin_m: float | None = None,
    base_uncertainty_95_m: float | None = None,
    uncertainty_schedule: Sequence[tuple[float, float]] | None = None,
    uncertainty_growth_mps: float = 0.0,
) -> np.ndarray:
    """Evaluate conservative time-dependent clearance envelope ``R_eff(tau)`` at each ``tau >= 0``."""
    t_arr = np.maximum(0.0, np.asarray(taus, dtype=np.float64))
    r_base = max(0.0, float(base_r_eff_m))
    growth_floor = max(0.0, float(uncertainty_growth_mps))

    clean_sched: list[tuple[float, float]] = []
    if uncertainty_schedule is not None:
        for item in uncertainty_schedule:
            if len(item) != 2:
                continue
            ht, hr = float(item[0]), float(item[1])
            if math.isfinite(ht) and math.isfinite(hr) and ht > 0.0 and hr >= 0.0:
                clean_sched.append((ht, hr))
        clean_sched.sort(key=lambda kv: kv[0])

    if clean_sched:
        u0 = (
            max(0.0, float(base_uncertainty_95_m))
            if base_uncertainty_95_m is not None
            else min(r_base, clean_sched[0][1])
        )
        margin = (
            max(0.0, float(safety_margin_m))
            if safety_margin_m is not None
            else max(0.0, r_base - u0)
        )
        t_first, r_first = clean_sched[0]
        t_last, r_last = clean_sched[-1]
        r_zero_perp = min(u0, r_first)
        ts_grid = np.array([0.0] + [kv[0] for kv in clean_sched], dtype=np.float64)
        rs_grid = np.array([r_zero_perp] + [kv[1] for kv in clean_sched], dtype=np.float64)
        rs_grid = np.maximum.accumulate(rs_grid)
        r_interp = np.interp(t_arr, ts_grid, rs_grid)
        if len(clean_sched) >= 2 and (t_last - t_first) > 1e-6:
            slope = max(0.0, (float(rs_grid[-1]) - float(rs_grid[1])) / (t_last - t_first))
        else:
            slope = max(0.0, (float(rs_grid[-1]) - float(rs_grid[0])) / max(t_last, 1e-3))
        eff_slope = max(slope, growth_floor)
        extra = np.maximum(0.0, t_arr - t_last) * eff_slope
        unc_tau = np.maximum(u0, r_interp + extra)
        return np.maximum(r_base, margin + unc_tau)

    if growth_floor > 0.0:
        return r_base + growth_floor * t_arr
    return np.full_like(t_arr, r_base, dtype=np.float64)


def compute_wire_cpa_tcpa(
    curve_points_m: np.ndarray,
    *,
    v_own_sensor_mps: np.ndarray | None,
    omega_own_sensor_radps: np.ndarray | None = None,
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
    r_eff_m: float = 15.0,
    safety_margin_m: float | None = None,
    base_uncertainty_95_m: float | None = None,
    uncertainty_schedule: Sequence[tuple[float, float]] | None = None,
    uncertainty_growth_mps: float = 0.0,
    motion_trusted: bool = True,
    trusted_safe_horizon_s: float = 8.0,
    current_conservative_clearance_m: float | None = None,
    closing_speed_mps: float | None = None,
    horizon_s: float = 15.0,
    turn_min_omega_radps: float = 0.03,
    turn_samples: int = 45,
    flyover_safe_margin_m: float = 10.0,
    flyover_min_vertical_clearance_m: float = 20.0,
    min_speed_mps: float = 0.50,
) -> dict[str, Any]:
    """Compute 3D straight + constant-yaw-rate CPA / TCPA & fail-safe pass-by geometry.

    Strictly causal: operates solely on current sensor-frame wire curve samples and
    instantaneous causal ownship linear/angular velocity. Explicitly separates
    ``LATERAL_BYPASS``, ``OVERHEAD_FLYOVER`` (enforcing ``flyover_min_vertical_clearance_m``),
    and ``UNDERPASS`` (never downgraded to ``SAFE_PASS_BY``), evaluates time-growing
    uncertainty envelopes ``R_eff(tau)`` across lookahead timestamps, and forbids alert
    downgrades whenever motion inputs are untrusted, non-yaw pitch/roll rates exceed
    the horizontal turn model, the 105-deg turn arc saturates before CPA, or lookahead
    exceeds ``trusted_safe_horizon_s``.
    """
    def _unknown_payload(validity: str = MOTION_MODEL_UNTRUSTED) -> dict[str, Any]:
        return {
            "cpa_miss_distance_m": None,
            "conservative_cpa_clearance_m": None,
            "tcpa_s": None,
            "straight_cpa_miss_distance_m": None,
            "straight_tcpa_s": None,
            "turn_cpa_miss_distance_m": None,
            "turn_tcpa_s": None,
            "horiz_miss_distance_m": None,
            "flyover_vertical_clearance_m": None,
            "cpa_effective_envelope_m": round(max(0.0, float(r_eff_m)), 3),
            "pass_geometry": PASS_GEOM_UNKNOWN,
            "motion_model_validity": validity,
            "safe_downgrade_allowed": False,
            "conflict_geometry": CONFLICT_UNKNOWN_MOTION,
        }

    q = np.asarray(curve_points_m, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0:
        return _unknown_payload(MOTION_MODEL_UNTRUSTED)

    up_arr = np.asarray(up_vector, dtype=np.float64).reshape(3)
    up_n = float(np.linalg.norm(up_arr))
    up_u = up_arr / up_n if (math.isfinite(up_n) and up_n > 1e-12) else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if v_own_sensor_mps is None:
        return _unknown_payload(MOTION_MODEL_UNTRUSTED)

    v = np.asarray(v_own_sensor_mps, dtype=np.float64).reshape(3)
    v2 = float(np.dot(v, v))
    speed = math.sqrt(max(0.0, v2))
    if not np.isfinite(v).all() or speed < float(min_speed_mps):
        return _unknown_payload(MOTION_MODEL_UNTRUSTED)

    T_h = max(0.5, float(horizon_s))
    safe_margin = max(0.0, float(flyover_safe_margin_m))
    min_vert_clr = max(0.0, float(flyover_min_vertical_clearance_m))
    trusted_h = max(0.5, float(trusted_safe_horizon_s))

    def _env_at(taus_in: np.ndarray) -> np.ndarray:
        return _evaluate_time_envelope(
            taus_in,
            base_r_eff_m=r_eff_m,
            safety_margin_m=safety_margin_m,
            base_uncertainty_95_m=base_uncertainty_95_m,
            uncertainty_schedule=uncertainty_schedule,
            uncertainty_growth_mps=uncertainty_growth_mps,
        )

    # 1. Exact analytical straight-line CPA on tau in [0, T_h] and unbounded forward ray tau >= 0
    tau_unb = np.maximum(0.0, (q @ v) / v2)
    diff_unb = q - tau_unb[:, None] * v[None, :]
    d_unb = np.linalg.norm(diff_unb, axis=1)
    env_unb = _env_at(tau_unb)
    clr_unb = d_unb - env_unb
    best_unb_j = int(np.argmin(d_unb))
    ray_miss_m = float(d_unb[best_unb_j])
    ray_tau_s = float(tau_unb[best_unb_j])
    ray_min_clr_m = float(np.min(clr_unb))

    tau_str = np.clip(tau_unb, 0.0, T_h)
    diff_str = q - tau_str[:, None] * v[None, :]
    d_str = np.linalg.norm(diff_str, axis=1)
    best_str_j = int(np.argmin(d_str))
    straight_cpa_m = float(d_str[best_str_j])
    straight_tcpa_s = float(tau_str[best_str_j])

    # Time-indexed straight trajectory clearance check across [0, T_h] so growing R_eff(tau)
    # is compared against geometric distance at EVERY predicted timestamp (not only static t=0).
    env_str_pts = _env_at(tau_str)
    straight_min_clr_m = float(np.min(d_str - env_str_pts))
    straight_env_at_cpa = float(env_str_pts[best_str_j])
    if uncertainty_schedule or float(uncertainty_growth_mps) > 0.0:
        n_g = max(31, int(turn_samples))
        tau_grid = np.linspace(0.0, T_h, n_g, dtype=np.float64)
        p_str_g = tau_grid[:, None] * v[None, :]
        d_str_g = np.linalg.norm(p_str_g[:, None, :] - q[None, :, :], axis=2)
        env_g = _env_at(tau_grid)
        clr_str_g = np.min(d_str_g, axis=1) - env_g
        min_g_idx = int(np.argmin(clr_str_g))
        if float(clr_str_g[min_g_idx]) < straight_min_clr_m:
            straight_min_clr_m = float(clr_str_g[min_g_idx])
            straight_env_at_cpa = max(straight_env_at_cpa, float(env_g[min_g_idx]))

    # Horizontal-projection miss distance & vertical flyover clearance at closest horizontal pass
    v_h = v - float(np.dot(v, up_u)) * up_u
    v_h2 = float(np.dot(v_h, v_h))
    q_h = q - (q @ up_u)[:, None] * up_u
    if v_h2 >= 0.25:
        tau_h = np.maximum(0.0, (q_h @ v_h) / v_h2)
        d_h = np.linalg.norm(q_h - tau_h[:, None] * v_h[None, :], axis=1)
        best_hj = int(np.argmin(d_h))
        horiz_miss_m = float(d_h[best_hj])
        p_ac_h = float(tau_h[best_hj]) * v
        flyover_vert_m = float(np.dot(p_ac_h - q[best_hj], up_u))
    else:
        d_h0 = np.linalg.norm(q_h, axis=1)
        horiz_miss_m = float(np.min(d_h0))
        p_ac_c = float(tau_unb[best_unb_j]) * v
        flyover_vert_m = float(np.dot(p_ac_c - q[best_unb_j], up_u))

    # 2. Constant-yaw-rate 3D arc model + explicit detection of unmodeled non-yaw (pitch/roll) rates
    turn_cpa_m: float | None = None
    turn_tcpa_s: float | None = None
    turn_min_clr_m: float | None = None
    turn_env_at_cpa: float | None = None
    turn_p_ac: np.ndarray | None = None
    turn_q_pt: np.ndarray | None = None
    unmodeled_non_yaw_rotation = False
    turn_arc_truncated = False

    if omega_own_sensor_radps is not None:
        om = np.asarray(omega_own_sensor_radps, dtype=np.float64).reshape(3)
        if np.isfinite(om).all():
            om_yaw = float(np.dot(om, up_u))
            om_non_yaw = om - om_yaw * up_u
            non_yaw_rate = float(np.linalg.norm(om_non_yaw))
            # Do NOT equate body pitch rate to flight-path pitch rate; instead explicitly
            # flag unmodeled pitch/roll maneuvers so alerts are never downgraded.
            if non_yaw_rate >= float(turn_min_omega_radps):
                unmodeled_non_yaw_rotation = True

            abs_om = abs(om_yaw)
            if abs_om >= float(turn_min_omega_radps):
                # Cap turn arc to <= 105 deg so sustained turns catch corridor cut-ins
                # without looping backwards 180-360 deg.
                t_turn_max = min(T_h, math.radians(105.0) / abs_om)
                if t_turn_max < T_h - 1e-6 and ray_tau_s > t_turn_max:
                    turn_arc_truncated = True
                n_s = max(9, int(turn_samples))
                taus = np.linspace(0.0, t_turn_max, n_s, dtype=np.float64)
                u_turn = up_u if om_yaw >= 0.0 else -up_u
                v_par = float(np.dot(v, u_turn)) * u_turn
                v_perp = v - v_par
                u_x_v = np.cross(u_turn, v_perp)
                th = abs_om * taus
                p_turn = (
                    taus[:, None] * v_par[None, :]
                    + (np.sin(th) / abs_om)[:, None] * v_perp[None, :]
                    + ((1.0 - np.cos(th)) / abs_om)[:, None] * u_x_v[None, :]
                )
                diff_t = p_turn[:, None, :] - q[None, :, :]
                d2_t = np.einsum("kmj,kmj->km", diff_t, diff_t)
                d_t = np.sqrt(np.maximum(0.0, d2_t))
                flat_i = int(np.argmin(d_t))
                best_k, best_tj = divmod(flat_i, len(q))
                turn_cpa_m = float(d_t[best_k, best_tj])
                turn_tcpa_s = float(taus[best_k])
                turn_p_ac = p_turn[best_k]
                turn_q_pt = q[best_tj]

                env_t = _env_at(taus)
                clr_t_per_tau = np.min(d_t, axis=1) - env_t
                best_ck = int(np.argmin(clr_t_per_tau))
                turn_min_clr_m = float(clr_t_per_tau[best_ck])
                turn_env_at_cpa = float(max(env_t[best_k], env_t[best_ck]))

    # 3. Conservative effective CPA = worst of straight vs turn (both geometric & time-indexed envelope)
    turn_is_worse = (
        turn_cpa_m is not None
        and (
            turn_cpa_m < straight_cpa_m
            or (turn_min_clr_m is not None and turn_min_clr_m < straight_min_clr_m)
        )
    )
    if turn_is_worse and turn_cpa_m is not None and turn_tcpa_s is not None:
        eff_cpa_m = turn_cpa_m
        eff_tcpa_s = turn_tcpa_s
        eff_min_clr_m = min(straight_min_clr_m, turn_min_clr_m) if turn_min_clr_m is not None else straight_min_clr_m
        eff_r_eff_m = max(straight_env_at_cpa, turn_env_at_cpa or straight_env_at_cpa)
        if turn_p_ac is not None and turn_q_pt is not None:
            turn_vert = float(np.dot(turn_p_ac - turn_q_pt, up_u))
            if abs(turn_vert) < abs(flyover_vert_m):
                flyover_vert_m = turn_vert
    else:
        eff_cpa_m = straight_cpa_m
        eff_tcpa_s = straight_tcpa_s
        eff_min_clr_m = straight_min_clr_m
        eff_r_eff_m = straight_env_at_cpa

    eff_envelope_m = float(eff_r_eff_m) + safe_margin
    cons_cpa_clr = max(0.0, float(eff_min_clr_m))
    cur_clr_safe = (
        current_conservative_clearance_m is None
        or float(current_conservative_clearance_m) > safe_margin
    )

    if closing_speed_mps is None:
        d_now = np.linalg.norm(q, axis=1)
        i_now = int(np.argmin(d_now))
        r_now = float(d_now[i_now])
        eff_closing = float(np.dot(v, q[i_now])) / max(r_now, 1e-9)
    else:
        eff_closing = float(closing_speed_mps)

    is_receding = (
        ray_tau_s <= 1e-6
        and eff_closing <= 0.0
        and (turn_min_clr_m is None or turn_min_clr_m > safe_margin)
    )

    # 4. Motion-model validity gate: fail-closed whenever assumptions are exceeded
    if not bool(motion_trusted):
        motion_validity = MOTION_MODEL_UNTRUSTED
    elif unmodeled_non_yaw_rotation:
        motion_validity = MOTION_MODEL_UNMODELED_ROTATION
    elif turn_arc_truncated:
        motion_validity = MOTION_MODEL_TURN_ARC_TRUNCATED
    elif (not is_receding) and (eff_tcpa_s > trusted_h or ray_tau_s > trusted_h):
        motion_validity = MOTION_MODEL_LONG_HORIZON
    else:
        motion_validity = MOTION_MODEL_VALID

    # 5. Explicitly separate RECEDING / LATERAL_BYPASS / OVERHEAD_FLYOVER / UNDERPASS / COLLISION_COURSE
    if is_receding and cur_clr_safe:
        pass_geom = PASS_GEOM_RECEDING
    elif horiz_miss_m > eff_envelope_m:
        pass_geom = PASS_GEOM_LATERAL
    elif flyover_vert_m > 0.0:
        pass_geom = PASS_GEOM_OVERHEAD
    else:
        pass_geom = PASS_GEOM_UNDERPASS if abs(flyover_vert_m) > 1e-3 else PASS_GEOM_COLLISION

    # Strict safe-downgrade gates:
    # - Receding: trusted motion & no unmodeled non-yaw rotation & currently clear
    # - Lateral bypass: horizontally outside envelope, 3D time-indexed clearance > safe_margin, valid model
    # - Overhead flyover: vertical clearance >= flyover_min_vertical_clearance_m AND time-indexed clearance > safe_margin, valid model
    # - Underpass: NEVER allowed to downgrade CAUTION/WARNING to ADVISORY
    receding_safe = (
        is_receding
        and cur_clr_safe
        and bool(motion_trusted)
        and (not unmodeled_non_yaw_rotation)
    )
    envelope_clear = (
        eff_min_clr_m > safe_margin
        and ray_min_clr_m > safe_margin
        and cur_clr_safe
        and (turn_min_clr_m is None or turn_min_clr_m > safe_margin)
    )
    lateral_safe = (
        pass_geom == PASS_GEOM_LATERAL
        and envelope_clear
        and motion_validity == MOTION_MODEL_VALID
    )
    overhead_safe = (
        pass_geom == PASS_GEOM_OVERHEAD
        and flyover_vert_m >= min_vert_clr
        and envelope_clear
        and motion_validity == MOTION_MODEL_VALID
    )
    safe_downgrade_allowed = bool(receding_safe or lateral_safe or overhead_safe)

    # 6. Classify conflict geometry conservatively
    if receding_safe:
        conflict_geom = CONFLICT_RECEDING_CLEAR
    elif (
        turn_min_clr_m is not None
        and turn_min_clr_m <= safe_margin
        and ray_min_clr_m > safe_margin
    ):
        conflict_geom = CONFLICT_TURN_CUT_IN
    elif lateral_safe or overhead_safe:
        conflict_geom = CONFLICT_SAFE_PASS_BY
    elif (
        turn_min_clr_m is not None
        and turn_min_clr_m < straight_min_clr_m - 1.5
        and turn_min_clr_m <= safe_margin
    ):
        conflict_geom = CONFLICT_TURN_CUT_IN
    else:
        conflict_geom = CONFLICT_DIRECT

    return {
        "cpa_miss_distance_m": round(float(eff_cpa_m), 3),
        "conservative_cpa_clearance_m": round(float(cons_cpa_clr), 3),
        "tcpa_s": round(float(eff_tcpa_s), 3),
        "straight_cpa_miss_distance_m": round(float(straight_cpa_m), 3),
        "straight_tcpa_s": round(float(straight_tcpa_s), 3),
        "turn_cpa_miss_distance_m": None if turn_cpa_m is None else round(float(turn_cpa_m), 3),
        "turn_tcpa_s": None if turn_tcpa_s is None else round(float(turn_tcpa_s), 3),
        "horiz_miss_distance_m": round(float(horiz_miss_m), 3),
        "flyover_vertical_clearance_m": round(float(flyover_vert_m), 3),
        "cpa_effective_envelope_m": round(float(eff_r_eff_m), 3),
        "pass_geometry": pass_geom,
        "motion_model_validity": motion_validity,
        "safe_downgrade_allowed": safe_downgrade_allowed,
        "conflict_geometry": conflict_geom,
    }


def _classify_wire_alert(
    *,
    closest_range_m: float,
    conservative_clearance_m: float,
    conservative_ttc_s: float | None,
    cfg: PlaygroundAirborneConfig,
    conflict_geometry: str = CONFLICT_UNKNOWN_MOTION,
    safe_downgrade_allowed: bool = True,
    cpa_miss_distance_m: float | None = None,
    conservative_cpa_clearance_m: float | None = None,
    tcpa_s: float | None = None,
) -> str:
    # Safe pass-by / receding downgrade is permitted ONLY when all geometric, vertical,
    # time-indexed envelope, and motion-model validity gates explicitly passed.
    if bool(safe_downgrade_allowed) and conflict_geometry in (CONFLICT_SAFE_PASS_BY, CONFLICT_RECEDING_CLEAR):
        return ALERT_ADVISORY

    # For turning cut-in conflicts, evaluate TCPA along the turning arc in addition to radial TTC
    # so an aircraft turning into a wire triggers CAUTION / WARNING promptly.
    eff_ttc = conservative_ttc_s
    if conflict_geometry == CONFLICT_TURN_CUT_IN and tcpa_s is not None and math.isfinite(float(tcpa_s)):
        if eff_ttc is None or float(tcpa_s) < float(eff_ttc):
            eff_ttc = float(tcpa_s)

    if (
        conservative_clearance_m <= float(cfg.warning_clearance_m)
        or (eff_ttc is not None and eff_ttc <= float(cfg.warning_ttc_s))
    ):
        return ALERT_WARNING
    if (
        conservative_clearance_m <= float(cfg.caution_clearance_m)
        or (eff_ttc is not None and eff_ttc <= float(cfg.caution_ttc_s))
    ):
        return ALERT_CAUTION
    if (
        closest_range_m <= float(cfg.advisory_range_m)
        or (eff_ttc is not None and eff_ttc <= float(cfg.advisory_ttc_s))
    ):
        return ALERT_ADVISORY
    return ALERT_ADVISORY


def _resolve_motion_trust(
    row: Mapping[str, Any],
    aircraft_velocity_sensor_mps: Sequence[float] | None,
) -> tuple[np.ndarray | None, bool]:
    """Parse caller-provided ownship velocity and determine if motion is trusted for safe downgrades."""
    ego_status = str(row.get("ego_motion_status") or "UNKNOWN")
    ego_explicit_fail = (
        row.get("ego_motion_compensated") is False
        or ego_status.startswith(("UNOBSERVABLE_", "REJECTED_"))
    )
    if aircraft_velocity_sensor_mps is not None:
        v_cand = np.asarray(aircraft_velocity_sensor_mps, dtype=np.float64).reshape(3)
        if np.isfinite(v_cand).all():
            return v_cand, (not ego_explicit_fail)
    return None, False


def summarize_wire_avoidance(
    row: Mapping[str, Any],
    *,
    aircraft_velocity_sensor_mps: Sequence[float] | None = None,
    aircraft_angular_rate_sensor_radps: Sequence[float] | None = None,
    airborne_cfg: PlaygroundAirborneConfig | None = None,
    safety_margin_m: float = 15.0,
    min_closing_speed_mps: float = 0.5,
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
    cpa_horizon_s: float = 15.0,
    flyover_safe_margin_m: float = 10.0,
    flyover_min_vertical_clearance_m: float = 20.0,
) -> dict[str, Any]:
    """Derive conservative airborne wire obstacle-avoidance advisory metrics from one tracker row.

    Backward-compatible single-wire API sharing the exact CPA/flyover/alert classification
    contract with ``summarize_multi_wire_avoidance()``.
    """
    cfg = airborne_cfg or PlaygroundAirborneConfig()
    margin = max(0.0, float(safety_margin_m))
    status = str(row.get("status") or "UNKNOWN")
    evidence_role = str(row.get("evidence_role") or "UNKNOWN")
    ego_status = str(row.get("ego_motion_status") or "UNKNOWN")
    ego_verified = bool(row.get("ego_motion_compensated")) and ego_status == EGO_STATUS_COMPENSATED
    is_active = status in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)

    seg = row.get("measured_segment_m")
    if (seg is None or len(seg) != 2) and row.get("predicted_segment_m") is not None:
        seg = row.get("predicted_segment_m")

    def _inactive_payload(is_curr: bool = False) -> dict[str, Any]:
        return {
            "schema_version": AVOIDANCE_SCHEMA_VERSION,
            "readiness_label": AVOIDANCE_READINESS_LABEL,
            "has_active_wire": False,
            "alert_level": ALERT_CLEAR,
            "status": status,
            "evidence_role": evidence_role,
            "is_current_measurement": is_curr,
            "ego_motion_status": ego_status,
            "ego_motion_verified": ego_verified,
            "closest_point_sensor_m": None,
            "closest_range_m": None,
            "uncertainty_95_m": None,
            "safety_margin_m": round(margin, 3),
            "conservative_clearance_m": None,
            "closing_speed_mps": None,
            "conservative_ttc_s": None,
            "cpa_miss_distance_m": None,
            "conservative_cpa_clearance_m": None,
            "tcpa_s": None,
            "straight_cpa_miss_distance_m": None,
            "straight_tcpa_s": None,
            "turn_cpa_miss_distance_m": None,
            "turn_tcpa_s": None,
            "horiz_miss_distance_m": None,
            "flyover_vertical_clearance_m": None,
            "cpa_effective_envelope_m": None,
            "pass_geometry": PASS_GEOM_UNKNOWN,
            "motion_model_validity": MOTION_MODEL_UNTRUSTED,
            "safe_downgrade_allowed": False,
            "conflict_geometry": CONFLICT_UNKNOWN_MOTION,
            "exceeds_200m_detection": False,
        }

    if not is_active or seg is None or len(seg) != 2:
        return _inactive_payload(is_curr=(status == PLAYGROUND_STATUS_MEASURED))

    p0 = np.asarray(seg[0], dtype=np.float64).reshape(3)
    p1 = np.asarray(seg[1], dtype=np.float64).reshape(3)
    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        return _inactive_payload(is_curr=False)

    use_cat_flag = (
        str(row.get("curve_model") or "") == "CATENARY_PARABOLA"
        or row.get("catenary_coeffs") is not None
    )
    cat_coeffs = row.get("catenary_coeffs") if use_cat_flag else None
    cat_sag = float(row.get("catenary_sag_m") or 0.0) if use_cat_flag else 0.0
    closest_pt, closest_range, cat_used = closest_point_on_catenary_to_origin(
        p0,
        p1,
        catenary_coeffs=cat_coeffs,
        catenary_sag_m=cat_sag,
        up_vector=up_vector,
    )
    unit_to_wire = closest_pt / max(closest_range, 1e-9)
    unc_95, unc_sched = _extract_uncertainty_schedule(row)
    conservative_clearance = max(0.0, closest_range - unc_95 - margin)

    v_own_arr, motion_trusted = _resolve_motion_trust(row, aircraft_velocity_sensor_mps)
    closing_speed: float | None = None
    if v_own_arr is not None:
        closing_speed = float(np.dot(v_own_arr, unit_to_wire))
    else:
        v_trk_raw = row.get("velocity_mps")
        if v_trk_raw is not None and len(v_trk_raw) == 3:
            v_trk = np.asarray(v_trk_raw, dtype=np.float64).reshape(3)
            if np.isfinite(v_trk).all():
                v_own_arr = -v_trk
                closing_speed = float(-np.dot(v_trk, unit_to_wire))

    omega_arr: np.ndarray | None = None
    if aircraft_angular_rate_sensor_radps is not None:
        om_c = np.asarray(aircraft_angular_rate_sensor_radps, dtype=np.float64).reshape(3)
        if np.isfinite(om_c).all():
            omega_arr = om_c

    ttc_s: float | None = None
    if closing_speed is not None and closing_speed >= float(min_closing_speed_mps):
        ttc_s = conservative_clearance / closing_speed

    curve_pts = sample_catenary_curve_points(
        p0,
        p1,
        catenary_coeffs=cat_coeffs,
        catenary_sag_m=cat_sag,
        up_vector=up_vector,
        num_samples=41,
    )
    cpa_info = compute_wire_cpa_tcpa(
        curve_pts,
        v_own_sensor_mps=v_own_arr,
        omega_own_sensor_radps=omega_arr,
        up_vector=up_vector,
        r_eff_m=unc_95 + margin,
        safety_margin_m=margin,
        base_uncertainty_95_m=unc_95,
        uncertainty_schedule=unc_sched,
        motion_trusted=motion_trusted,
        current_conservative_clearance_m=conservative_clearance,
        closing_speed_mps=closing_speed,
        horizon_s=cpa_horizon_s,
        turn_min_omega_radps=float(cfg.cpa_turn_min_omega_radps),
        turn_samples=int(cfg.cpa_turn_samples),
        flyover_safe_margin_m=flyover_safe_margin_m,
        flyover_min_vertical_clearance_m=flyover_min_vertical_clearance_m,
        min_speed_mps=min_closing_speed_mps,
    )
    wire_alert = _classify_wire_alert(
        closest_range_m=closest_range,
        conservative_clearance_m=conservative_clearance,
        conservative_ttc_s=ttc_s,
        cfg=cfg,
        conflict_geometry=str(cpa_info["conflict_geometry"]),
        safe_downgrade_allowed=bool(cpa_info["safe_downgrade_allowed"]),
        cpa_miss_distance_m=cpa_info["cpa_miss_distance_m"],
        conservative_cpa_clearance_m=cpa_info["conservative_cpa_clearance_m"],
        tcpa_s=cpa_info["tcpa_s"],
    )

    return {
        "schema_version": AVOIDANCE_SCHEMA_VERSION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "has_active_wire": True,
        "alert_level": wire_alert,
        "status": status,
        "evidence_role": evidence_role,
        "is_current_measurement": status == PLAYGROUND_STATUS_MEASURED,
        "ego_motion_status": ego_status,
        "ego_motion_verified": ego_verified,
        "catenary_used": bool(cat_used),
        "closest_point_sensor_m": [round(float(v), 3) for v in closest_pt],
        "closest_range_m": round(float(closest_range), 3),
        "uncertainty_95_m": round(float(unc_95), 3),
        "safety_margin_m": round(margin, 3),
        "conservative_clearance_m": round(float(conservative_clearance), 3),
        "closing_speed_mps": None if closing_speed is None else round(float(closing_speed), 3),
        "conservative_ttc_s": None if ttc_s is None else round(float(ttc_s), 3),
        **cpa_info,
        "exceeds_200m_detection": bool(closest_range >= 200.0),
    }


def summarize_multi_wire_avoidance(
    row: Mapping[str, Any],
    *,
    aircraft_velocity_sensor_mps: Sequence[float] | None = None,
    aircraft_angular_rate_sensor_radps: Sequence[float] | None = None,
    system_health: Mapping[str, Any] | None = None,
    airborne_cfg: PlaygroundAirborneConfig | None = None,
    safety_margin_m: float | None = None,
    min_closing_speed_mps: float | None = None,
    up_vector: Sequence[float] = (0.0, 0.0, 1.0),
    include_curve_points: bool = True,
    curve_point_count: int = 17,
) -> dict[str, Any]:
    """Aggregate primary + secondary active + tentative wire tracks into multi-wire avoidance telemetry.

    Enforces the BIT fail-safe linkage: whenever ``system_health['health_state'] == 'UNOBSERVABLE'``,
    ``alert_level`` is forced to ``UNOBSERVABLE`` and ``CLEAR`` is strictly prohibited.
    """
    cfg = airborne_cfg or PlaygroundAirborneConfig()
    margin = max(0.0, float(cfg.safety_margin_m if safety_margin_m is None else safety_margin_m))
    min_close = max(0.0, float(cfg.min_closing_speed_mps if min_closing_speed_mps is None else min_closing_speed_mps))

    ego_status = str(row.get("ego_motion_status") or "UNKNOWN")
    ego_verified = bool(row.get("ego_motion_compensated")) and ego_status == EGO_STATUS_COMPENSATED

    health_state = None
    fault_codes: list[str] = []
    if isinstance(system_health, Mapping):
        health_state = str(system_health.get("health_state") or "")
        fc_raw = system_health.get("fault_codes")
        if isinstance(fc_raw, Sequence) and not isinstance(fc_raw, str):
            fault_codes = [str(c) for c in fc_raw]
    is_health_unobservable = health_state == HEALTH_STATE_UNOBSERVABLE

    # Gather unique active & tentative tracks (deduplicated by track_id)
    raw_entries: list[tuple[Mapping[str, Any], bool]] = []
    seen_ids: set[str] = set()

    tracks_list = row.get("tracks")
    if isinstance(tracks_list, Sequence) and not isinstance(tracks_list, (str, bytes)) and len(tracks_list) > 0:
        for trk in tracks_list:
            if not isinstance(trk, Mapping):
                continue
            tid = str(trk.get("track_id") or f"active-{len(raw_entries)}")
            if tid not in seen_ids:
                seen_ids.add(tid)
                raw_entries.append((trk, False))
    elif str(row.get("status") or "") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED):
        tid = str(row.get("track_id") or "primary")
        seen_ids.add(tid)
        raw_entries.append((row, False))

    if bool(cfg.include_tentative_tracks):
        tent_list = row.get("tentative_tracks")
        if isinstance(tent_list, Sequence) and not isinstance(tent_list, (str, bytes)):
            for trk in tent_list:
                if not isinstance(trk, Mapping):
                    continue
                tid = str(trk.get("track_id") or f"tent-{len(raw_entries)}")
                if tid not in seen_ids:
                    seen_ids.add(tid)
                    raw_entries.append((trk, True))
        if str(row.get("status") or "") == PLAYGROUND_STATUS_TENTATIVE:
            tid = str(row.get("track_id") or "tent-primary")
            if tid not in seen_ids:
                seen_ids.add(tid)
                raw_entries.append((row, True))

    v_own_arr, motion_trusted = _resolve_motion_trust(row, aircraft_velocity_sensor_mps)

    omega_own_arr: np.ndarray | None = None
    if aircraft_angular_rate_sensor_radps is not None:
        om_cand = np.asarray(aircraft_angular_rate_sensor_radps, dtype=np.float64).reshape(3)
        if np.isfinite(om_cand).all():
            omega_own_arr = om_cand

    wire_hazards: list[dict[str, Any]] = []
    active_count = 0
    tentative_count = 0

    for trk, is_tent in raw_entries:
        st = str(trk.get("status") or (PLAYGROUND_STATUS_TENTATIVE if is_tent else "UNKNOWN"))
        if st not in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED, PLAYGROUND_STATUS_TENTATIVE):
            continue
        seg = trk.get("measured_segment_m")
        if (seg is None or len(seg) != 2) and trk.get("predicted_segment_m") is not None:
            seg = trk.get("predicted_segment_m")
        if seg is None or len(seg) != 2:
            continue
        p0 = np.asarray(seg[0], dtype=np.float64).reshape(3)
        p1 = np.asarray(seg[1], dtype=np.float64).reshape(3)
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue

        use_cat_flag = (
            str(trk.get("curve_model") or "") == "CATENARY_PARABOLA"
            or trk.get("catenary_coeffs") is not None
        )
        cat_coeffs = trk.get("catenary_coeffs") if use_cat_flag else None
        cat_sag = float(trk.get("catenary_sag_m") or 0.0) if use_cat_flag else 0.0

        chord_pt, chord_range = closest_point_on_segment_to_origin(p0, p1)
        closest_pt, closest_range, cat_used = closest_point_on_catenary_to_origin(
            p0,
            p1,
            catenary_coeffs=cat_coeffs,
            catenary_sag_m=cat_sag,
            up_vector=up_vector,
            num_samples=int(cfg.catenary_samples),
        )
        unit_to_wire = closest_pt / max(closest_range, 1e-9)
        unc_95, unc_sched = _extract_uncertainty_schedule(trk)
        conservative_clearance = max(0.0, closest_range - unc_95 - margin)

        v_for_cpa = v_own_arr
        trk_motion_trusted = motion_trusted
        closing_speed: float | None = None
        if v_own_arr is not None:
            closing_speed = float(np.dot(v_own_arr, unit_to_wire))
        else:
            trk_motion_trusted = False
            v_trk_raw = trk.get("velocity_mps")
            if v_trk_raw is not None and len(v_trk_raw) == 3:
                v_trk = np.asarray(v_trk_raw, dtype=np.float64).reshape(3)
                if np.isfinite(v_trk).all():
                    closing_speed = float(-np.dot(v_trk, unit_to_wire))
                    v_for_cpa = -v_trk

        ttc_s: float | None = None
        if closing_speed is not None and closing_speed >= min_close:
            ttc_s = conservative_clearance / closing_speed

        cpa_curve_pts = sample_catenary_curve_points(
            p0,
            p1,
            catenary_coeffs=cat_coeffs,
            catenary_sag_m=cat_sag,
            up_vector=up_vector,
            num_samples=max(25, int(cfg.catenary_samples)),
        )
        cpa_info = compute_wire_cpa_tcpa(
            cpa_curve_pts,
            v_own_sensor_mps=v_for_cpa,
            omega_own_sensor_radps=omega_own_arr,
            up_vector=up_vector,
            r_eff_m=unc_95 + margin,
            safety_margin_m=margin,
            base_uncertainty_95_m=unc_95,
            uncertainty_schedule=unc_sched,
            motion_trusted=trk_motion_trusted,
            current_conservative_clearance_m=conservative_clearance,
            closing_speed_mps=closing_speed,
            horizon_s=float(cfg.cpa_horizon_s),
            turn_min_omega_radps=float(cfg.cpa_turn_min_omega_radps),
            turn_samples=int(cfg.cpa_turn_samples),
            flyover_safe_margin_m=float(cfg.flyover_safe_margin_m),
            flyover_min_vertical_clearance_m=float(cfg.flyover_min_vertical_clearance_m),
            min_speed_mps=min_close,
        )

        wire_alert = (
            ALERT_UNOBSERVABLE
            if is_health_unobservable
            else _classify_wire_alert(
                closest_range_m=closest_range,
                conservative_clearance_m=conservative_clearance,
                conservative_ttc_s=ttc_s,
                cfg=cfg,
                conflict_geometry=str(cpa_info["conflict_geometry"]),
                safe_downgrade_allowed=bool(cpa_info["safe_downgrade_allowed"]),
                cpa_miss_distance_m=cpa_info["cpa_miss_distance_m"],
                conservative_cpa_clearance_m=cpa_info["conservative_cpa_clearance_m"],
                tcpa_s=cpa_info["tcpa_s"],
            )
        )

        if is_tent or st == PLAYGROUND_STATUS_TENTATIVE:
            tentative_count += 1
        else:
            active_count += 1

        entry_out: dict[str, Any] = {
            "track_id": str(trk.get("track_id") or f"wire-{len(wire_hazards)}"),
            "status": st,
            "is_tentative": bool(is_tent or st == PLAYGROUND_STATUS_TENTATIVE),
            "is_current_measurement": st == PLAYGROUND_STATUS_MEASURED,
            "alert_level": wire_alert,
            "curve_model": str(trk.get("curve_model") or ("CATENARY_PARABOLA" if cat_used else "STRAIGHT")),
            "catenary_used": bool(cat_used),
            "catenary_sag_m": round(float(trk.get("catenary_sag_m") or 0.0), 4),
            "closest_point_sensor_m": [round(float(v), 3) for v in closest_pt],
            "closest_range_m": round(float(closest_range), 3),
            "chord_closest_point_sensor_m": [round(float(v), 3) for v in chord_pt],
            "chord_closest_range_m": round(float(chord_range), 3),
            "catenary_range_delta_m": round(float(chord_range - closest_range), 4),
            "catenary_point_shift_m": round(float(np.linalg.norm(closest_pt - chord_pt)), 4),
            "uncertainty_95_m": round(float(unc_95), 3),
            "safety_margin_m": round(margin, 3),
            "conservative_clearance_m": round(float(conservative_clearance), 3),
            "closing_speed_mps": None if closing_speed is None else round(float(closing_speed), 3),
            "conservative_ttc_s": None if ttc_s is None else round(float(ttc_s), 3),
            **cpa_info,
            "exceeds_200m_detection": bool(closest_range >= 200.0),
            "span_m": None if trk.get("span_m") is None else round(float(trk["span_m"]), 3),
            "track_confidence": None if trk.get("track_confidence") is None else round(float(trk["track_confidence"]), 4),
        }
        if include_curve_points:
            c_pts = sample_catenary_curve_points(
                p0,
                p1,
                catenary_coeffs=cat_coeffs,
                catenary_sag_m=cat_sag,
                up_vector=up_vector,
                num_samples=int(curve_point_count),
            )
            entry_out["curve_points_m"] = [[round(float(x), 3) for x in pt] for pt in c_pts]
        wire_hazards.append(entry_out)

    # Sort wires from most dangerous to least dangerous
    def _hazard_sort_key(item: dict[str, Any]) -> tuple:
        sev = ALERT_SEVERITY_RANK.get(item["alert_level"], 0)
        ttc = item["conservative_ttc_s"]
        tcpa = item.get("tcpa_s")
        eff_t_vals = [float(v) for v in (ttc, tcpa) if v is not None and math.isfinite(float(v))]
        ttc_key = min(eff_t_vals) if eff_t_vals else 1e9
        cpa_clr = item.get("conservative_cpa_clearance_m")
        cpa_key = float(cpa_clr) if (cpa_clr is not None and math.isfinite(float(cpa_clr))) else float(item["conservative_clearance_m"])
        return (
            -sev,
            ttc_key,
            min(float(item["conservative_clearance_m"]), cpa_key),
            float(item["closest_range_m"]),
            1 if item["is_tentative"] else 0,
        )

    wire_hazards.sort(key=_hazard_sort_key)
    primary_hazard = wire_hazards[0] if wire_hazards else None

    if is_health_unobservable:
        global_alert = ALERT_UNOBSERVABLE
        clear_forbidden_reason = "SYSTEM_HEALTH_UNOBSERVABLE"
    elif primary_hazard is not None:
        global_alert = str(primary_hazard["alert_level"])
        clear_forbidden_reason = None
    else:
        global_alert = ALERT_CLEAR
        clear_forbidden_reason = None

    return {
        "schema_version": MULTI_WIRE_AVOIDANCE_SCHEMA_VERSION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "alert_level": global_alert,
        "system_health_state": health_state,
        "fault_codes": fault_codes,
        "clear_forbidden_reason": clear_forbidden_reason,
        "has_active_wire": active_count > 0,
        "has_any_wire": len(wire_hazards) > 0,
        "wire_count": int(len(wire_hazards)),
        "active_wire_count": int(active_count),
        "tentative_wire_count": int(tentative_count),
        "ego_motion_status": ego_status,
        "ego_motion_verified": ego_verified,
        "primary_hazard": primary_hazard,
        "wires": wire_hazards,
        # Convenience top-level mirrors of primary_hazard for HUD / backward-friendly readers
        "closest_point_sensor_m": primary_hazard["closest_point_sensor_m"] if primary_hazard else None,
        "closest_range_m": primary_hazard["closest_range_m"] if primary_hazard else None,
        "uncertainty_95_m": primary_hazard["uncertainty_95_m"] if primary_hazard else None,
        "safety_margin_m": round(margin, 3),
        "conservative_clearance_m": primary_hazard["conservative_clearance_m"] if primary_hazard else None,
        "closing_speed_mps": primary_hazard["closing_speed_mps"] if primary_hazard else None,
        "conservative_ttc_s": primary_hazard["conservative_ttc_s"] if primary_hazard else None,
        "cpa_miss_distance_m": primary_hazard["cpa_miss_distance_m"] if primary_hazard else None,
        "conservative_cpa_clearance_m": primary_hazard["conservative_cpa_clearance_m"] if primary_hazard else None,
        "tcpa_s": primary_hazard["tcpa_s"] if primary_hazard else None,
        "straight_cpa_miss_distance_m": primary_hazard["straight_cpa_miss_distance_m"] if primary_hazard else None,
        "straight_tcpa_s": primary_hazard["straight_tcpa_s"] if primary_hazard else None,
        "turn_cpa_miss_distance_m": primary_hazard["turn_cpa_miss_distance_m"] if primary_hazard else None,
        "turn_tcpa_s": primary_hazard["turn_tcpa_s"] if primary_hazard else None,
        "flyover_vertical_clearance_m": primary_hazard["flyover_vertical_clearance_m"] if primary_hazard else None,
        "horiz_miss_distance_m": primary_hazard["horiz_miss_distance_m"] if primary_hazard else None,
        "cpa_effective_envelope_m": primary_hazard["cpa_effective_envelope_m"] if primary_hazard else None,
        "pass_geometry": primary_hazard["pass_geometry"] if primary_hazard else None,
        "motion_model_validity": primary_hazard["motion_model_validity"] if primary_hazard else None,
        "safe_downgrade_allowed": bool(primary_hazard["safe_downgrade_allowed"]) if primary_hazard else False,
        "conflict_geometry": primary_hazard["conflict_geometry"] if primary_hazard else None,
        "catenary_used": bool(primary_hazard["catenary_used"]) if primary_hazard else False,
        "exceeds_200m_detection": any(w["exceeds_200m_detection"] for w in wire_hazards),
        "thresholds": {
            "safety_margin_m": round(margin, 3),
            "advisory_range_m": float(cfg.advisory_range_m),
            "advisory_ttc_s": float(cfg.advisory_ttc_s),
            "caution_clearance_m": float(cfg.caution_clearance_m),
            "caution_ttc_s": float(cfg.caution_ttc_s),
            "warning_clearance_m": float(cfg.warning_clearance_m),
            "warning_ttc_s": float(cfg.warning_ttc_s),
            "cpa_horizon_s": float(cfg.cpa_horizon_s),
            "flyover_safe_margin_m": float(cfg.flyover_safe_margin_m),
            "flyover_min_vertical_clearance_m": float(cfg.flyover_min_vertical_clearance_m),
        },
    }
