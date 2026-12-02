"""Rigid-body constant-length 3-model IMM-EKF predictor for thin wires.

Implements the M1 strong prediction core specified in
``Plan/NA70_算法全面优化_预测与强语义开发计划_20261128.md`` §3:

* 11-D rigid-segment state vector (coupled with causal inextensible length L_k):
      x = [cx, cy, cz, vx, vy, vz, ax, ay, az, theta, omega]^T
  plus a first-order low-pass filtered vertical pitch angle `phi`.
  `theta` is kept continuously unwrapped to avoid +-pi jumps.
* 3 interacting EKF models (Standard IMM Mixing -> Predict/Update -> Likelihood
  -> Gaussian Mixture Combination):
    - Model 0 (Quasi-Static): damped velocity/omega, tight process noise;
      eliminates overshoot on abrupt stops and stationary hovering.
    - Model 1 (CV-CT): constant linear velocity + constant turn rate;
      smooth low-jitter tracking during cruising and steady swinging.
    - Model 2 (Singer CA): first-order Markov acceleration
      `a_{k+1} = exp(-alpha * dt) * a_k + w_a` with exact continuous-discrete Q;
      rapidly adapts to acceleration, braking, and 180-deg reversals.
* Three strictly causal observation channels:
    1. Anisotropic 3D wire-body geometry (tight perpendicular R_perp, aperture-
       aware axial R_axial, span-scaled heading variance R_theta).
    2. 4D space-time velocity refinement pseudo-observation (`v_ref`).
    3. Dual-holder coupled observation (`v_axial_holder` and angular rate
       `omega_holder = ((v_h1 - v_h0) . n_perp) / ||h1 - h0||`).
* Multi-step analytical rigid forecasts (`[0.2, 0.5, 1.0] s`) preserving exact
  locked wire length `L_k`, IMM mode weights `[mu0, mu1, mu2]`, 95% confidence
  tube radii (`conf95_perp_m`, `conf95_axial_m`, `conf95_endpoint_m`), and
  covariance-driven Mahalanobis association gating.

Pure NumPy/SciPy (runtime uses NumPy only, ~0.18 ms/step on CPU).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

# 11-D state indices
_CX, _CY, _CZ = 0, 1, 2
_VX, _VY, _VZ = 3, 4, 5
_AX, _AY, _AZ = 6, 7, 8
_THETA, _OMEGA = 9, 10
_DIM = 11

# 2-D chi-square 95% radius: sqrt(5.9914645) = 2.4477468
_CHI2_2D_95_R = 2.44774683
_Z_1D_95 = 1.95996398


@dataclass(frozen=True)
class IMMConfig:
    """YAML-configurable parameters for the 3-model rigid-wire IMM-EKF."""

    enabled: bool = True
    # Model 0: Quasi-Static (true zero-velocity stop model: F[pos, vel] = 0)
    static_vel_damp_rate: float = 8.0       # exp(-rate * dt) per step
    static_omega_damp_rate: float = 8.0
    static_q_accel_mps2: float = 0.08
    static_q_omega_radps2: float = 0.04
    # Model 1: CV-CT (Constant Velocity + Constant Turn)
    cv_accel_damp_rate: float = 5.0
    cv_omega_damp_rate: float = 0.25
    cv_q_accel_mps2: float = 0.15
    cv_q_omega_radps2: float = 0.16
    # Model 2: Singer CA (Maneuvering with fast acceleration decorrelation)
    singer_alpha_inv_s: float = 2.8
    singer_sigma_a_mps2: float = 2.4
    singer_q_omega_radps2: float = 0.55
    # Markov transition matrix diagonals (off-diagonals split symmetrically)
    tpm_stay_static: float = 0.88
    tpm_stay_cv: float = 0.90
    tpm_stay_ca: float = 0.82
    min_mode_prob: float = 0.015
    # Physical state clamps
    max_speed_mps: float = 3.5
    max_vertical_speed_mps: float = 0.45
    max_accel_mps2: float = 4.5
    max_omega_radps: float = 1.8
    pitch_ema_alpha: float = 0.25
    # Observation noise parameters
    vel_obs_sigma_perp_mps: float = 0.28
    vel_obs_sigma_axial_mps: float = 2.2
    holder_axial_sigma_pair_mps: float = 0.35
    holder_axial_sigma_single_mps: float = 0.60
    holder_omega_sigma_radps: float = 0.18
    # Forecast horizons (seconds)
    forecast_horizons_s: tuple[float, ...] = (0.2, 0.5, 1.0)
    # Mahalanobis gating
    mahalanobis_gate_sigma: float = 4.5


def _wrap_pi(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    a = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


def _unwrap_angle(meas_angle: float, ref_angle: float) -> float:
    """Unwrap `meas_angle` to be within (-pi, pi] of `ref_angle`."""
    return float(ref_angle) + _wrap_pi(float(meas_angle) - float(ref_angle))


def _dir_to_theta_phi(direction: np.ndarray) -> tuple[float, float]:
    dx = float(direction[0])
    dy = float(direction[1])
    dz = float(direction[2])
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    if n < 1e-12 or not math.isfinite(n):
        return 0.0, 0.0
    uz = dz / n
    if uz > 0.9999:
        uz = 0.9999
    elif uz < -0.9999:
        uz = -0.9999
    return math.atan2(dy, dx), math.asin(uz)


def _theta_phi_to_dir(theta: float, phi: float) -> np.ndarray:
    cp = math.cos(phi)
    return np.array([cp * math.cos(theta), cp * math.sin(theta), math.sin(phi)], dtype=np.float64)


def _singer_block_3x3(dt: float, alpha: float, sigma_a: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-axis (pos, vel, acc) Singer Markov F and Q blocks."""
    a = max(float(alpha), 1e-3)
    at = a * dt
    e = math.exp(-at)
    e2 = e * e

    f_pa = (at - 1.0 + e) / (a * a)
    f_va = (1.0 - e) / a
    F = np.array(
        [
            [1.0, dt, f_pa],
            [0.0, 1.0, f_va],
            [0.0, 0.0, e],
        ],
        dtype=np.float64,
    )

    # Exact closed-form Singer discrete process noise covariance (Bar-Shalom).
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    s2 = 2.0 * a * (float(sigma_a) ** 2)
    if at < 0.05:
        # Small-at Taylor expansion avoids catastrophic cancellation.
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt
        q11 = s2 * (dt5 / 20.0)
        q12 = s2 * (dt4 / 8.0)
        q13 = s2 * (dt3 / 6.0)
        q22 = s2 * (dt3 / 3.0)
        q23 = s2 * (dt2 / 2.0)
        q33 = s2 * dt
    else:
        q11 = (s2 / (2.0 * a5)) * (
            1.0 - e2 + 2.0 * at + (2.0 / 3.0) * (at ** 3) - 2.0 * (at ** 2) - 4.0 * at * e
        )
        q12 = (s2 / (2.0 * a4)) * (e2 + 1.0 - 2.0 * e + 2.0 * at * e - 2.0 * at + (at ** 2))
        q13 = (s2 / (2.0 * a3)) * (1.0 - e2 - 2.0 * at * e)
        q22 = (s2 / (2.0 * a3)) * (4.0 * e - 3.0 - e2 + 2.0 * at)
        q23 = (s2 / (2.0 * a2)) * (e2 + 1.0 - 2.0 * e)
        q33 = (s2 / (2.0 * a)) * (1.0 - e2)

    Q = np.array(
        [
            [max(q11, 1e-9), q12, q13],
            [q12, max(q22, 1e-8), q23],
            [q13, q23, max(q33, 1e-7)],
        ],
        dtype=np.float64,
    )
    return F, Q


def _cv_block_3x3(dt: float, acc_damp: float, q_a: float) -> tuple[np.ndarray, np.ndarray]:
    """1-axis CV with exponentially damped residual acceleration."""
    e_a = math.exp(-max(0.1, float(acc_damp)) * dt)
    F = np.array(
        [
            [1.0, dt, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, e_a],
        ],
        dtype=np.float64,
    )
    qv = float(q_a) ** 2
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    Q = np.array(
        [
            [0.25 * dt4 * qv, 0.5 * dt3 * qv, 0.0],
            [0.5 * dt3 * qv, dt2 * qv, 0.0],
            [0.0, 0.0, 0.05 * qv * dt + 1e-6],
        ],
        dtype=np.float64,
    )
    return F, Q


def _static_block_3x3(dt: float, vel_damp: float, q_a: float) -> tuple[np.ndarray, np.ndarray]:
    """1-axis True Stationary / Stop model: predicts zero displacement (`F[pos, vel] = 0`).

    Setting ``F[0, 1] = 0`` is essential in Bar-Shalom IMM: even when interaction
    mixing injects CV's velocity into Model 0, Model 0 predicts zero position shift
    so (a) abrupt stops yield near-zero innovation and snap `mu[0] -> 0.95+`
    immediately, and (b) moving targets produce large innovation on Model 0 so
    Static never hijacks a cruising wire.
    """
    g = max(1.0, float(vel_damp))
    e_v = math.exp(-g * dt)
    e_a = math.exp(-6.0 * dt)
    F = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, e_v, 0.0],
            [0.0, 0.0, e_a],
        ],
        dtype=np.float64,
    )
    qv = float(q_a) ** 2
    Q = np.array(
        [
            [0.0045 * dt + 0.25 * (dt ** 4) * qv, 0.0, 0.0],
            [0.0, 0.008 * dt + (dt ** 2) * qv, 0.0],
            [0.0, 0.0, 1e-4 * dt + 1e-6],
        ],
        dtype=np.float64,
    )
    return F, Q


_FQ_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_FQ_TRIPLE_CACHE: dict[tuple, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = {}
_FQ_FORECAST_SCALARS_CACHE: dict[tuple, tuple[tuple[float, float, float, float, float, np.ndarray, float], ...]] = {}


def _fq_cfg_key(cfg: IMMConfig) -> tuple[float, ...]:
    """Value-based cache key for F/Q matrices (immune to Python ``id()`` address reuse)."""
    return (
        float(cfg.static_vel_damp_rate),
        float(cfg.static_omega_damp_rate),
        float(cfg.static_q_accel_mps2),
        float(cfg.static_q_omega_radps2),
        float(cfg.cv_accel_damp_rate),
        float(cfg.cv_omega_damp_rate),
        float(cfg.cv_q_accel_mps2),
        float(cfg.cv_q_omega_radps2),
        float(cfg.singer_alpha_inv_s),
        float(cfg.singer_sigma_a_mps2),
        float(cfg.singer_q_omega_radps2),
    )


def _assemble_11d_fq_triple(
    dt: float,
    cfg: IMMConfig,
    *,
    cfg_key: tuple[float, ...] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    dt_c = max(0.0, float(dt))
    dt_key = 0.0 if dt_c <= 1e-9 else (round(dt_c, 4) if dt_c >= 5e-4 else round(dt_c, 7))
    ck = _fq_cfg_key(cfg) if cfg_key is None else cfg_key
    tkey = (dt_key, ck)
    hit = _FQ_TRIPLE_CACHE.get(tkey)
    if hit is not None:
        return hit
    res = (
        _assemble_11d_fq(0, dt_c, cfg),
        _assemble_11d_fq(1, dt_c, cfg),
        _assemble_11d_fq(2, dt_c, cfg),
    )
    if len(_FQ_TRIPLE_CACHE) > 2048:
        _FQ_TRIPLE_CACHE.clear()
        _FQ_FORECAST_SCALARS_CACHE.clear()
    _FQ_TRIPLE_CACHE[tkey] = res
    return res


def _compute_forecast_scalars_closed_form(
    dt_c: float,
    cfg: IMMConfig,
) -> tuple[tuple[float, float, float, float, float, float, float, float], ...]:
    """Exact closed-form forecast scalars ``(f00, f01, f02, ftw, ew, q_xy, q_z, q_th)`` per model.

    Mathematically bit-equivalent to extracting slices from ``_assemble_11d_fq``
    while avoiding six 11x11 matrix allocations on every continuous-dt forecast query.
    """
    if dt_c <= 1e-9:
        return (
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        )
    dt2 = dt_c * dt_c
    dt4 = dt2 * dt2

    # Model 0: Quasi-Static
    g_w0 = max(1.0, float(cfg.static_omega_damp_rate))
    ew0 = math.exp(-g_w0 * dt_c)
    qv0 = float(cfg.static_q_accel_mps2) ** 2
    q0_xy = 0.0045 * dt_c + 0.25 * dt4 * qv0
    q0_th = 0.0004 * dt_c

    # Model 1: CV-CT
    g_w1 = float(cfg.cv_omega_damp_rate)
    ew1 = math.exp(-max(0.0, g_w1) * dt_c)
    ftw1 = dt_c if g_w1 <= 1e-4 else (1.0 - ew1) / g_w1
    qv1 = float(cfg.cv_q_accel_mps2) ** 2
    q1_xy = 0.25 * dt4 * qv1
    qw1 = float(cfg.cv_q_omega_radps2) ** 2
    q1_th = 0.25 * dt4 * qw1 + 1e-5 * dt_c

    # Model 2: Singer CA
    a = max(float(cfg.singer_alpha_inv_s), 1e-3)
    at = a * dt_c
    e = math.exp(-at)
    e2 = e * e
    a2 = a * a
    f02_2 = (at - 1.0 + e) / a2
    ew2 = math.exp(-0.25 * dt_c)
    s2 = 2.0 * a * (float(cfg.singer_sigma_a_mps2) ** 2)
    if at < 0.05:
        q11 = s2 * (dt4 * dt_c / 20.0)
    else:
        a5 = a2 * a2 * a
        at2 = at * at
        q11 = (s2 / (2.0 * a5)) * (
            1.0 - e2 + 2.0 * at + (2.0 / 3.0) * (at2 * at) - 2.0 * at2 - 4.0 * at * e
        )
    q2_xy = q11 if q11 > 1e-9 else 1e-9
    qw2 = float(cfg.singer_q_omega_radps2) ** 2
    q2_th = 0.25 * dt4 * qw2 + 1e-5 * dt_c

    return (
        (1.0, 0.0, 0.0, 0.0, ew0, q0_xy, 0.35 * q0_xy, q0_th),
        (1.0, dt_c, 0.0, ftw1, ew1, q1_xy, 0.35 * q1_xy, q1_th),
        (1.0, dt_c, f02_2, dt_c, ew2, q2_xy, 0.35 * q2_xy, q2_th),
    )


def _get_forecast_scalars_triple(
    dt: float,
    cfg: IMMConfig,
    *,
    cfg_key: tuple[float, ...] | None = None,
) -> tuple[tuple[float, float, float, float, float, np.ndarray, float], ...]:
    dt_c = max(0.0, float(dt))
    dt_key = 0.0 if dt_c <= 1e-9 else (round(dt_c, 4) if dt_c >= 5e-4 else round(dt_c, 7))
    ck = _fq_cfg_key(cfg) if cfg_key is None else cfg_key
    tkey = (dt_key, ck)
    hit = _FQ_FORECAST_SCALARS_CACHE.get(tkey)
    if hit is not None:
        return hit
    cf = _compute_forecast_scalars_closed_form(dt_key, cfg)
    out = tuple(
        (
            f00,
            f01,
            f02,
            ftw,
            ew,
            np.array([[q_xy, 0.0, 0.0], [0.0, q_xy, 0.0], [0.0, 0.0, q_z]], dtype=np.float64),
            q_th,
        )
        for f00, f01, f02, ftw, ew, q_xy, q_z, q_th in cf
    )
    if len(_FQ_FORECAST_SCALARS_CACHE) > 2048:
        _FQ_FORECAST_SCALARS_CACHE.clear()
    _FQ_FORECAST_SCALARS_CACHE[tkey] = out
    return out


def _assemble_11d_fq(
    model_id: int,
    dt: float,
    cfg: IMMConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (cached) 11x11 (F, Q) for model 0 (Static), 1 (CV-CT), or 2 (Singer CA)."""
    dt_c = max(0.0, float(dt))
    if dt_c <= 1e-9:
        return np.eye(_DIM, dtype=np.float64), np.zeros((_DIM, _DIM), dtype=np.float64)

    dt_key = round(dt_c, 4) if dt_c >= 5e-4 else round(dt_c, 7)
    dt_c = dt_key
    if model_id == 0:
        ckey = (0, dt_key, cfg.static_vel_damp_rate, cfg.static_omega_damp_rate, cfg.static_q_accel_mps2, cfg.static_q_omega_radps2)
    elif model_id == 1:
        ckey = (1, dt_key, cfg.cv_accel_damp_rate, cfg.cv_omega_damp_rate, cfg.cv_q_accel_mps2, cfg.cv_q_omega_radps2)
    else:
        ckey = (2, dt_key, cfg.singer_alpha_inv_s, cfg.singer_sigma_a_mps2, cfg.singer_q_omega_radps2)
    cached = _FQ_CACHE.get(ckey)
    if cached is not None:
        return cached

    if model_id == 0:
        f3, q3 = _static_block_3x3(dt_c, cfg.static_vel_damp_rate, cfg.static_q_accel_mps2)
        g_w = max(1.0, float(cfg.static_omega_damp_rate))
        ew = math.exp(-g_w * dt_c)
        f_tw = 0.0
        qw = float(cfg.static_q_omega_radps2) ** 2
    elif model_id == 1:
        f3, q3 = _cv_block_3x3(dt_c, cfg.cv_accel_damp_rate, cfg.cv_q_accel_mps2)
        ew = math.exp(-max(0.0, float(cfg.cv_omega_damp_rate)) * dt_c)
        f_tw = dt_c if cfg.cv_omega_damp_rate <= 1e-4 else (1.0 - ew) / cfg.cv_omega_damp_rate
        qw = float(cfg.cv_q_omega_radps2) ** 2
    else:
        f3, q3 = _singer_block_3x3(dt_c, cfg.singer_alpha_inv_s, cfg.singer_sigma_a_mps2)
        ew = math.exp(-0.25 * dt_c)
        f_tw = dt_c
        qw = float(cfg.singer_q_omega_radps2) ** 2

    F = np.zeros((_DIM, _DIM), dtype=np.float64)
    Q = np.zeros((_DIM, _DIM), dtype=np.float64)
    # Vectorized placement of identical 3x3 blocks onto (pos, vel, acc) for x, y, z
    for r_i, r_off in enumerate((0, 3, 6)):
        for c_i, c_off in enumerate((0, 3, 6)):
            fv = f3[r_i, c_i]
            qv_ij = q3[r_i, c_i]
            if fv != 0.0:
                F[r_off, c_off] = fv
                F[r_off + 1, c_off + 1] = fv
                F[r_off + 2, c_off + 2] = fv
            if qv_ij != 0.0:
                Q[r_off, c_off] = qv_ij
                Q[r_off + 1, c_off + 1] = qv_ij
                Q[r_off + 2, c_off + 2] = qv_ij
    # Vertical axis acceleration/velocity has tighter process noise (wires don't fly vertically)
    Q[2, 2] *= 0.35
    Q[5, 5] *= 0.25
    Q[8, 8] *= 0.20
    Q[2, 5] *= 0.30
    Q[5, 2] = Q[2, 5]
    Q[2, 8] *= 0.25
    Q[8, 2] = Q[2, 8]
    Q[5, 8] *= 0.22
    Q[8, 5] = Q[5, 8]

    # Rotational block (theta, omega)
    F[_THETA, _THETA] = 1.0
    F[_THETA, _OMEGA] = f_tw
    F[_OMEGA, _OMEGA] = ew
    dt2 = dt_c * dt_c
    dt3 = dt2 * dt_c
    dt4 = dt3 * dt_c
    Q[_THETA, _THETA] = (0.0004 * dt_c if model_id == 0 else 0.25 * dt4 * qw + 1e-5 * dt_c)
    Q[_THETA, _OMEGA] = 0.0 if model_id == 0 else 0.5 * dt3 * qw
    Q[_OMEGA, _THETA] = Q[_THETA, _OMEGA]
    Q[_OMEGA, _OMEGA] = dt2 * qw + 1e-4 * dt_c
    if len(_FQ_CACHE) > 2048:
        _FQ_CACHE.clear()
    _FQ_CACHE[ckey] = (F, Q)
    return F, Q


def _joseph_update(
    x: np.ndarray,
    P: np.ndarray,
    H: np.ndarray,
    z: np.ndarray,
    R: np.ndarray,
    *,
    angle_row: int | None = None,
    freeze_kinematics: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Numerically stable Joseph-form EKF measurement update.

    Returns ``(x_upd, P_upd, log_likelihood, mahalanobis_sq)``.
    When ``freeze_kinematics=True`` (used on zero/negative dt measurement-time
    switches), velocity/accel/omega Kalman gains are zeroed so kinematics remain
    bit-exact frozen while position and heading still update safely.
    """
    y = z - H @ x
    if angle_row is not None:
        y[angle_row] = _wrap_pi(float(y[angle_row]))
    PHt = P @ H.T
    S = H @ PHt + R
    S = 0.5 * (S + S.T)
    m = len(z)
    try:
        S_inv = np.linalg.inv(S)
        sign, logdet = np.linalg.slogdet(S)
        if sign <= 0 or not math.isfinite(logdet):
            raise np.linalg.LinAlgError("non-PD S")
    except np.linalg.LinAlgError:
        S = S + np.eye(m, dtype=np.float64) * 1e-4
        S_inv = np.linalg.pinv(S)
        _, logdet = np.linalg.slogdet(S)

    K = PHt @ S_inv
    if freeze_kinematics:
        K = K.copy()
        K[3:9, :] = 0.0
        K[_OMEGA, :] = 0.0
    x_upd = x + K @ y
    I_KH = np.eye(_DIM, dtype=np.float64) - K @ H
    P_upd = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_upd = 0.5 * (P_upd + P_upd.T)
    # Tiny diagonal jitter floor prevents negative rounding eigenvalues
    diag = np.diag(P_upd)
    if np.any(diag < 1e-8):
        P_upd = P_upd + np.diag(np.maximum(0.0, 1e-8 - diag))

    maha_sq = float(y @ S_inv @ y)
    if not math.isfinite(maha_sq) or maha_sq < 0.0:
        maha_sq = 0.0
    # Clamp exponent for numeric stability while preserving relative model ranking
    ll = -0.5 * (m * math.log(2.0 * math.pi) + float(logdet) + min(maha_sq, 80.0))
    return x_upd, P_upd, ll, maha_sq


class RigidWireIMMPredictor:
    """3-model (Static / CV-CT / Singer CA) IMM-EKF for a single rigid thin wire."""

    def __init__(
        self,
        center_m: Sequence[float] | np.ndarray,
        direction: Sequence[float] | np.ndarray,
        cfg: IMMConfig | None = None,
        *,
        init_velocity_mps: Sequence[float] | np.ndarray | None = None,
        init_omega_radps: float = 0.0,
    ):
        self.cfg = cfg or IMMConfig()
        self._fq_cfg_key: tuple[float, ...] = _fq_cfg_key(self.cfg)
        c0 = np.asarray(center_m, dtype=np.float64).reshape(3)
        d0 = np.asarray(direction, dtype=np.float64).reshape(3)
        theta0, phi0 = _dir_to_theta_phi(d0)
        v0 = (
            np.asarray(init_velocity_mps, dtype=np.float64).reshape(3)
            if init_velocity_mps is not None
            else np.zeros(3, dtype=np.float64)
        )
        x0 = np.zeros(_DIM, dtype=np.float64)
        x0[0:3] = c0
        x0[3:6] = v0
        x0[_THETA] = theta0
        x0[_OMEGA] = float(init_omega_radps)

        P0_static = np.diag([
            0.12, 0.12, 0.08,   # pos
            0.35, 0.35, 0.10,   # vel (tighter for quasi-static model)
            0.02, 0.02, 0.01,   # acc
            0.04,               # theta
            0.10,               # omega
        ]).astype(np.float64)
        P0_cv = np.diag([
            0.12, 0.12, 0.08,   # pos
            1.60, 1.60, 0.25,   # vel
            0.04, 0.04, 0.02,   # acc (CV does not pump spurious accel)
            0.04,               # theta
            0.25,               # omega
        ]).astype(np.float64)
        P0_ca = np.diag([
            0.12, 0.12, 0.08,   # pos
            1.60, 1.60, 0.25,   # vel
            0.65, 0.65, 0.12,   # acc
            0.04,               # theta
            0.30,               # omega
        ]).astype(np.float64)

        self.phi: float = float(phi0)
        self.mu: np.ndarray = np.array([0.35, 0.48, 0.17], dtype=np.float64)
        self.xs: list[np.ndarray] = [x0.copy(), x0.copy(), x0.copy()]
        self.Ps: list[np.ndarray] = [P0_static, P0_cv, P0_ca]
        self.x: np.ndarray = x0.copy()
        self.P: np.ndarray = P0_cv.copy()
        self.last_mahalanobis_sq: float = 0.0
        self.update_count: int = 0
        self._tpm = self._build_tpm()
        self._pred_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._mean_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._fc_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]] = {}

    def _build_tpm(self) -> np.ndarray:
        p00 = float(np.clip(self.cfg.tpm_stay_static, 0.5, 0.98))
        p11 = float(np.clip(self.cfg.tpm_stay_cv, 0.5, 0.98))
        p22 = float(np.clip(self.cfg.tpm_stay_ca, 0.5, 0.98))
        # Static -> CV/CA, CV -> Static/CA, CA -> Static/CV
        return np.array(
            [
                [p00, 0.65 * (1.0 - p00), 0.35 * (1.0 - p00)],
                [0.45 * (1.0 - p11), p11, 0.55 * (1.0 - p11)],
                [0.45 * (1.0 - p22), 0.55 * (1.0 - p22), p22],
            ],
            dtype=np.float64,
        )

    def copy(self) -> "RigidWireIMMPredictor":
        dup = RigidWireIMMPredictor.__new__(RigidWireIMMPredictor)
        dup.cfg = self.cfg
        dup._fq_cfg_key = getattr(self, "_fq_cfg_key", _fq_cfg_key(self.cfg))
        dup.phi = float(self.phi)
        dup.mu = self.mu.copy()
        dup.xs = [x.copy() for x in self.xs]
        dup.Ps = [P.copy() for P in self.Ps]
        dup.x = self.x.copy()
        dup.P = self.P.copy()
        dup.last_mahalanobis_sq = float(self.last_mahalanobis_sq)
        dup.update_count = int(self.update_count)
        dup._tpm = self._tpm.copy()
        dup._pred_cache = {}
        dup._mean_cache = {}
        dup._fc_cache = {}
        return dup

    @property
    def center_m(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def velocity_mps(self) -> np.ndarray:
        return self.x[3:6].copy()

    @property
    def accel_mps2(self) -> np.ndarray:
        return self.x[6:9].copy()

    @property
    def theta_rad(self) -> float:
        return float(self.x[_THETA])

    @property
    def omega_radps(self) -> float:
        return float(self.x[_OMEGA])

    @property
    def direction(self) -> np.ndarray:
        return _theta_phi_to_dir(float(self.x[_THETA]), self.phi)

    @property
    def mode_probs(self) -> tuple[float, float, float]:
        return (float(self.mu[0]), float(self.mu[1]), float(self.mu[2]))

    def _clamp_state_inplace(self, x: np.ndarray, up_vector: np.ndarray | None = None) -> None:
        vx, vy, vz = float(x[3]), float(x[4]), float(x[5])
        vn = math.sqrt(vx * vx + vy * vy + vz * vz)
        if not math.isfinite(vn):
            x[3:6] = 0.0
        elif vn > self.cfg.max_speed_mps:
            sc = self.cfg.max_speed_mps / vn
            x[3] = vx * sc
            x[4] = vy * sc
            x[5] = vz * sc

        if up_vector is not None and self.cfg.max_vertical_speed_mps > 0.0:
            ux, uy, uz = float(up_vector[0]), float(up_vector[1]), float(up_vector[2])
            un = math.sqrt(ux * ux + uy * uy + uz * uz)
            if un > 1e-9:
                inv_u = 1.0 / un
                ux *= inv_u
                uy *= inv_u
                uz *= inv_u
                vu = float(x[3]) * ux + float(x[4]) * uy + float(x[5]) * uz
                mv = self.cfg.max_vertical_speed_mps
                if abs(vu) > mv:
                    dv = (mv if vu > mv else -mv) - vu
                    x[3] += dv * ux
                    x[4] += dv * uy
                    x[5] += dv * uz

        ax, ay, az = float(x[6]), float(x[7]), float(x[8])
        an = math.sqrt(ax * ax + ay * ay + az * az)
        if not math.isfinite(an):
            x[6:9] = 0.0
        elif an > self.cfg.max_accel_mps2:
            sa = self.cfg.max_accel_mps2 / an
            x[6] = ax * sa
            x[7] = ay * sa
            x[8] = az * sa

        om = float(x[_OMEGA])
        if not math.isfinite(om):
            x[_OMEGA] = 0.0
        else:
            mo = self.cfg.max_omega_radps
            if om > mo:
                x[_OMEGA] = mo
            elif om < -mo:
                x[_OMEGA] = -mo

    def _combine(self) -> None:
        """Gaussian mixture moment-matching combination across all 3 models."""
        # Align unwrapped theta across models before averaging so no 2*pi drift happens
        ref_th = float(self.xs[int(np.argmax(self.mu))][_THETA])
        for j in range(3):
            self.xs[j][_THETA] = _unwrap_angle(float(self.xs[j][_THETA]), ref_th)
        x_mix = np.zeros(_DIM, dtype=np.float64)
        for j in range(3):
            x_mix += self.mu[j] * self.xs[j]
        P_mix = np.zeros((_DIM, _DIM), dtype=np.float64)
        for j in range(3):
            dx = self.xs[j] - x_mix
            dx[_THETA] = _wrap_pi(float(dx[_THETA]))
            P_mix += self.mu[j] * (self.Ps[j] + np.outer(dx, dx))
        P_mix = 0.5 * (P_mix + P_mix.T)
        self.x = x_mix
        self.P = P_mix
        self._pred_cache.clear()
        self._mean_cache.clear()
        self._fc_cache.clear()

    def _imm_mix(self) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Standard IMM interaction/mixing step."""
        c_bar = self.mu @ self._tpm  # shape (3,)
        c_bar = np.maximum(c_bar, 1e-9)
        x_mix_list: list[np.ndarray] = []
        P_mix_list: list[np.ndarray] = []
        ref_th = float(self.x[_THETA])
        for i in range(3):
            self.xs[i][_THETA] = _unwrap_angle(float(self.xs[i][_THETA]), ref_th)
        for j in range(3):
            w_ij = (self._tpm[:, j] * self.mu) / c_bar[j]
            x0j = np.zeros(_DIM, dtype=np.float64)
            for i in range(3):
                x0j += w_ij[i] * self.xs[i]
            P0j = np.zeros((_DIM, _DIM), dtype=np.float64)
            for i in range(3):
                dx = self.xs[i] - x0j
                dx[_THETA] = _wrap_pi(float(dx[_THETA]))
                P0j += w_ij[i] * (self.Ps[i] + np.outer(dx, dx))
            P0j = 0.5 * (P0j + P0j.T)
            x_mix_list.append(x0j)
            P_mix_list.append(P0j)
        return x_mix_list, P_mix_list, c_bar

    def _predict_state_readonly(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Internal read-only mixture prediction returning cached arrays directly."""
        dt_f = float(dt)
        if abs(dt_f) <= 1e-9:
            return self.x, self.P, self.direction
        dt_key = round(dt_f, 4) if abs(dt_f) >= 5e-4 else round(dt_f, 7)
        cached = self._pred_cache.get(dt_key)
        if cached is not None:
            return cached
        if dt_f < 0.0:
            x_b = self.x.copy()
            x_b[0:3] = x_b[0:3] + x_b[3:6] * dt_f
            x_b[_THETA] = x_b[_THETA] + x_b[_OMEGA] * dt_f
            d_b = _theta_phi_to_dir(float(x_b[_THETA]), self.phi)
            res = (x_b, self.P, d_b)
            if len(self._pred_cache) < 24:
                self._pred_cache[dt_key] = res
            return res

        # Advance each model analytically from current mixed state
        preds_x: list[np.ndarray] = []
        preds_P: list[np.ndarray] = []
        for j in range(3):
            F, Q = _assemble_11d_fq(j, dt_f, self.cfg)
            xj = F @ self.xs[j]
            self._clamp_state_inplace(xj)
            Pj = F @ self.Ps[j] @ F.T + Q
            Pj = 0.5 * (Pj + Pj.T)
            preds_x.append(xj)
            preds_P.append(Pj)

        mu = self.mu
        best_j = 0 if (mu[0] >= mu[1] and mu[0] >= mu[2]) else (1 if mu[1] >= mu[2] else 2)
        ref_th = float(preds_x[best_j][_THETA])
        for j in range(3):
            preds_x[j][_THETA] = _unwrap_angle(float(preds_x[j][_THETA]), ref_th)
        x_mix = mu[0] * preds_x[0] + mu[1] * preds_x[1] + mu[2] * preds_x[2]
        P_mix = np.zeros((_DIM, _DIM), dtype=np.float64)
        for j in range(3):
            dx = preds_x[j] - x_mix
            dx[_THETA] = _wrap_pi(float(dx[_THETA]))
            P_mix += mu[j] * (preds_P[j] + dx[:, None] * dx[None, :])
        P_mix = 0.5 * (P_mix + P_mix.T)
        d_mix = _theta_phi_to_dir(float(x_mix[_THETA]), self.phi)
        res = (x_mix, P_mix, d_mix)
        if len(self._pred_cache) < 24:
            self._pred_cache[dt_key] = res
        return res

    def _predict_mean_readonly(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Fast mean-only mixture prediction (avoids 11x11 covariance multiplies when only center/direction is needed)."""
        dt_f = float(dt)
        if abs(dt_f) <= 1e-9:
            return self.x, self.direction
        dt_key = round(dt_f, 4) if abs(dt_f) >= 5e-4 else round(dt_f, 7)
        cached_full = self._pred_cache.get(dt_key)
        if cached_full is not None:
            return cached_full[0], cached_full[2]
        cached_m = self._mean_cache.get(dt_key)
        if cached_m is not None:
            return cached_m
        if dt_f < 0.0:
            x_b = self.x.copy()
            x_b[0:3] = x_b[0:3] + x_b[3:6] * dt_f
            x_b[_THETA] = x_b[_THETA] + x_b[_OMEGA] * dt_f
            d_b = _theta_phi_to_dir(float(x_b[_THETA]), self.phi)
            res_m = (x_b, d_b)
            if len(self._mean_cache) < 24:
                self._mean_cache[dt_key] = res_m
            return res_m
        fq_triple = _assemble_11d_fq_triple(dt_f, self.cfg, cfg_key=self._fq_cfg_key)
        preds_x: list[np.ndarray] = []
        for j in range(3):
            F, _ = fq_triple[j]
            xj = F @ self.xs[j]
            self._clamp_state_inplace(xj)
            preds_x.append(xj)
        mu = self.mu
        best_j = 0 if (mu[0] >= mu[1] and mu[0] >= mu[2]) else (1 if mu[1] >= mu[2] else 2)
        ref_th = float(preds_x[best_j][_THETA])
        for j in range(3):
            preds_x[j][_THETA] = _unwrap_angle(float(preds_x[j][_THETA]), ref_th)
        x_mix = mu[0] * preds_x[0] + mu[1] * preds_x[1] + mu[2] * preds_x[2]
        d_mix = _theta_phi_to_dir(float(x_mix[_THETA]), self.phi)
        res_m = (x_mix, d_mix)
        if len(self._mean_cache) < 24:
            self._mean_cache[dt_key] = res_m
        return res_m

    def predict_state(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pure non-mutating mixture prediction by `dt` seconds.

        Returns ``(x_pred, P_pred, dir_pred)``. Supports negative small `dt`
        via linear rollback if a measurement time slightly lags state time.
        """
        x_m, P_m, d_m = self._predict_state_readonly(dt)
        return x_m.copy(), P_m.copy(), d_m.copy()

    def predict_in_place(self, dt: float, *, up_vector: np.ndarray | None = None) -> None:
        """Advance internal IMM state during coasting (no measurement)."""
        dt_f = max(0.0, float(dt))
        if dt_f <= 1e-9:
            return
        x_mix_list, P_mix_list, c_bar = self._imm_mix()
        for j in range(3):
            F, Q = _assemble_11d_fq(j, dt_f, self.cfg)
            xj = F @ x_mix_list[j]
            self._clamp_state_inplace(xj, up_vector=up_vector)
            Pj = F @ P_mix_list[j] @ F.T + Q
            self.xs[j] = xj
            self.Ps[j] = 0.5 * (Pj + Pj.T)
        self.mu = c_bar / max(float(c_bar.sum()), 1e-12)
        self._combine()

    def mahalanobis_distance(
        self,
        meas_center_m: np.ndarray,
        meas_direction: np.ndarray,
        dt: float,
        *,
        sigma_perp_m: float = 0.25,
        sigma_axial_m: float = 1.5,
        sigma_theta_rad: float = 0.12,
    ) -> float:
        """Compute covariance-scaled Mahalanobis distance for association gating."""
        c_p, P_pos, P_pt, th_p, _, v_th, d_p = self._predict_forecast_stats_readonly(dt)
        c_m = np.asarray(meas_center_m, dtype=np.float64).reshape(3)
        d_m = np.asarray(meas_direction, dtype=np.float64).reshape(3)
        if float(d_m @ d_p) < 0.0:
            d_m = -d_m
        th_m, _ = _dir_to_theta_phi(d_m)
        y = np.empty(4, dtype=np.float64)
        y[0:3] = c_m - c_p
        y[3] = _wrap_pi(th_m - th_p)
        sp2 = sigma_perp_m * sigma_perp_m
        sa2 = sigma_axial_m * sigma_axial_m
        dd = d_p[:, None] * d_p[None, :]
        S = np.empty((4, 4), dtype=np.float64)
        S[0:3, 0:3] = P_pos + (sa2 - sp2) * dd
        S[0, 0] += sp2
        S[1, 1] += sp2
        S[2, 2] += sp2
        S[0:3, 3] = P_pt
        S[3, 0:3] = P_pt
        S[3, 3] = v_th + sigma_theta_rad * sigma_theta_rad
        S = 0.5 * (S + S.T)
        try:
            d2 = float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            d2 = float(y @ np.linalg.pinv(S) @ y)
        return math.sqrt(max(0.0, d2))

    def update(
        self,
        dt: float,
        meas_center_m: Sequence[float] | np.ndarray,
        meas_direction: Sequence[float] | np.ndarray,
        *,
        rms_orthogonal_m: float = 0.08,
        center_range_m: float = 40.0,
        occupied_bins: int = 8,
        obs_span_m: float = 6.0,
        raw_span_stable: bool = True,
        holder_axial_trusted: bool = False,
        refined_velocity_mps: Sequence[float] | np.ndarray | None = None,
        refined_vel_includes_axial: bool = False,
        holder_axial_vel_mps: float | None = None,
        holder_pair_consistent: bool = False,
        holder_omega_radps: float | None = None,
        up_vector: np.ndarray | None = None,
        is_reacquire: bool = False,
    ) -> None:
        """Execute full causal IMM-EKF cycle with 3 observation sources."""
        c_m = np.asarray(meas_center_m, dtype=np.float64).reshape(3)
        d_m_raw = np.asarray(meas_direction, dtype=np.float64).reshape(3)
        dn = float(np.linalg.norm(d_m_raw))
        d_prev = self.direction
        if dn > 1e-9:
            d_m = d_m_raw / dn
            if float(d_m @ d_prev) < 0.0:
                d_m = -d_m
        else:
            d_m = d_prev

        th_m_raw, phi_m = _dir_to_theta_phi(d_m)
        self.phi = float(
            np.clip(
                (1.0 - self.cfg.pitch_ema_alpha) * self.phi + self.cfg.pitch_ema_alpha * phi_m,
                -0.85,
                0.85,
            )
        )

        # Handle reacquire cleanly: inflate covariance, keep previous direction continuity
        if is_reacquire:
            for j in range(3):
                self.Ps[j] = np.diag([
                    0.35, 0.35, 0.15,
                    2.50, 2.50, 0.35,
                    2.00, 2.00, 0.25,
                    0.08,
                    0.40,
                ]).astype(np.float64)
                self.xs[j][6:9] *= 0.2
                self.xs[j][_OMEGA] *= 0.3
            self.mu = np.array([0.30, 0.40, 0.30], dtype=np.float64)

        dt_f = float(dt)
        freeze_kin = False
        if dt_f <= 1e-9:
            # Zero or tiny rollback dt (e.g. switching deskew t_latest -> raw t_mid):
            # freeze kinematics & mode probabilities and perform position/heading polish only.
            dt_f = 0.0
            freeze_kin = True

        # Step 1: IMM Mixing (skip Markov mixing when zero time elapsed)
        if freeze_kin:
            x_mix_list = [x.copy() for x in self.xs]
            P_mix_list = [P.copy() for P in self.Ps]
            c_bar = self.mu.copy()
        else:
            x_mix_list, P_mix_list, c_bar = self._imm_mix()

        # Build anisotropic Observation 1: H_geom (4 x 11), z_geom (4,), R_geom (4 x 4)
        rms_eff = max(0.06, float(rms_orthogonal_m))
        rng_eff = max(10.0, float(center_range_m))
        bins_eff = max(3.0, float(occupied_bins))
        var_perp = min(0.22, max(0.010, (rms_eff * rms_eff) * (1.0 + 0.018 * rng_eff) * (6.0 / bins_eff)))
        if holder_axial_trusted:
            var_axial = max(var_perp * 3.0, 0.18)
        elif raw_span_stable:
            var_axial = max(var_perp * 6.0, 0.36)
        else:
            # Partial-scan aperture shifts along wire axis must NOT corrupt velocity!
            var_axial = max(var_perp * 35.0, 3.5)
        sigma_th = max(0.025, min(0.25, 0.22 / max(float(obs_span_m), 1.5)))
        var_th = sigma_th * sigma_th

        ddT = np.outer(d_m, d_m)
        R_pos = var_perp * (np.eye(3, dtype=np.float64) - ddT) + var_axial * ddT
        R_geom = np.zeros((4, 4), dtype=np.float64)
        R_geom[0:3, 0:3] = R_pos
        R_geom[3, 3] = var_th

        H_geom = np.zeros((4, _DIM), dtype=np.float64)
        H_geom[0, _CX] = 1.0
        H_geom[1, _CY] = 1.0
        H_geom[2, _CZ] = 1.0
        H_geom[3, _THETA] = 1.0

        # Optional Observation 2: 4D velocity refinement pseudo-observation
        has_v_obs = False
        H_v = None
        z_v = None
        R_v = None
        if refined_velocity_mps is not None and dt_f >= 0.05:
            vr = np.asarray(refined_velocity_mps, dtype=np.float64).reshape(3)
            if np.isfinite(vr).all():
                has_v_obs = True
                H_v = np.zeros((3, _DIM), dtype=np.float64)
                H_v[0, _VX] = 1.0
                H_v[1, _VY] = 1.0
                H_v[2, _VZ] = 1.0
                z_v = vr
                sig_vp = float(self.cfg.vel_obs_sigma_perp_mps)
                sig_va = (
                    float(self.cfg.holder_axial_sigma_pair_mps)
                    if refined_vel_includes_axial
                    else float(self.cfg.vel_obs_sigma_axial_mps)
                )
                R_v = (sig_vp ** 2) * (np.eye(3, dtype=np.float64) - ddT) + (sig_va ** 2) * ddT

        # Optional Observation 3a: holder axial velocity scalar observation
        has_h_ax = (
            holder_axial_vel_mps is not None
            and math.isfinite(float(holder_axial_vel_mps))
            and dt_f >= 0.05
        )
        H_hax = np.zeros((1, _DIM), dtype=np.float64)
        H_hax[0, 3:6] = d_m
        z_hax = np.array([float(holder_axial_vel_mps)], dtype=np.float64) if has_h_ax else None
        sig_hax = (
            float(self.cfg.holder_axial_sigma_pair_mps)
            if holder_pair_consistent
            else float(self.cfg.holder_axial_sigma_single_mps)
        )
        R_hax = np.array([[sig_hax ** 2]], dtype=np.float64)

        # Optional Observation 3b: dual-holder rotational angular velocity omega observation
        has_h_om = (
            holder_omega_radps is not None
            and math.isfinite(float(holder_omega_radps))
            and dt_f >= 0.05
        )
        H_hom = np.zeros((1, _DIM), dtype=np.float64)
        H_hom[0, _OMEGA] = 1.0
        z_hom = np.array(
            [float(np.clip(holder_omega_radps, -self.cfg.max_omega_radps, self.cfg.max_omega_radps))],
            dtype=np.float64,
        ) if has_h_om else None
        R_hom = np.array([[float(self.cfg.holder_omega_sigma_radps) ** 2]], dtype=np.float64)

        # Step 2: Model-Conditioned Predict + Sequential Multi-Source EKF Update
        log_liks = np.zeros(3, dtype=np.float64)
        mahas = np.zeros(3, dtype=np.float64)
        for j in range(3):
            F, Q = _assemble_11d_fq(j, dt_f, self.cfg)
            x_pred = F @ x_mix_list[j]
            P_pred = F @ P_mix_list[j] @ F.T + Q
            P_pred = 0.5 * (P_pred + P_pred.T)

            th_unwrapped = _unwrap_angle(th_m_raw, float(x_pred[_THETA]))
            z_geom = np.array([c_m[0], c_m[1], c_m[2], th_unwrapped], dtype=np.float64)

            x_u, P_u, ll_g, maha_g = _joseph_update(
                x_pred, P_pred, H_geom, z_geom, R_geom, angle_row=3, freeze_kinematics=freeze_kin
            )
            ll_tot = ll_g
            mahas[j] = maha_g

            if has_v_obs and H_v is not None and z_v is not None and R_v is not None:
                x_u, P_u, ll_v, _ = _joseph_update(x_u, P_u, H_v, z_v, R_v)
                ll_tot += 0.5 * ll_v
            if has_h_ax and z_hax is not None:
                x_u, P_u, ll_h, _ = _joseph_update(x_u, P_u, H_hax, z_hax, R_hax)
                ll_tot += 0.25 * ll_h
            if has_h_om and z_hom is not None:
                x_u, P_u, ll_o, _ = _joseph_update(x_u, P_u, H_hom, z_hom, R_hom)
                ll_tot += 0.25 * ll_o

            self._clamp_state_inplace(x_u, up_vector=up_vector)
            self.xs[j] = x_u
            self.Ps[j] = P_u
            log_liks[j] = ll_tot

        # Step 3: IMM Mode Probability Update (log-sum-exp stabilized)
        if dt_f >= 0.05:
            log_post = np.log(np.maximum(c_bar, 1e-12)) + log_liks
            log_post -= float(np.max(log_post))
            post = np.exp(log_post)
            s_post = float(post.sum())
            if s_post > 1e-12 and math.isfinite(s_post):
                mu_new = post / s_post
            else:
                mu_new = c_bar / max(float(c_bar.sum()), 1e-12)
            # Floor each mode probability so IMM can always recover quickly on regime switches
            floor_p = float(self.cfg.min_mode_prob)
            mu_new = np.maximum(mu_new, floor_p)
            self.mu = mu_new / float(mu_new.sum())
        else:
            self.mu = c_bar / max(float(c_bar.sum()), 1e-12)

        self.last_mahalanobis_sq = float(self.mu @ mahas)
        self.update_count += 1
        # Step 4: Gaussian Mixture Combination
        self._combine()

    def _predict_forecast_stats_readonly(
        self,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
        """Exact fast projection returning ``(c_p, P_pos_3x3, P_pos_th_3, theta, omega, var_theta, d_p)``.

        Exploits the exact block-diagonal structure of the 11D F/Q matrices so
        ``forecast_horizon`` and ``mahalanobis_distance`` avoid three full 11x11
        matrix triple products per call while matching ``_predict_state_readonly``
        to machine precision (< 1e-14).
        """
        dt_f = float(dt)
        if abs(dt_f) <= 1e-9:
            return (
                self.x[0:3],
                self.P[0:3, 0:3],
                self.P[0:3, _THETA],
                float(self.x[_THETA]),
                float(self.x[_OMEGA]),
                float(self.P[_THETA, _THETA]),
                self.direction,
            )
        dt_key = round(dt_f, 4) if abs(dt_f) >= 5e-4 else round(dt_f, 7)
        cached_fc = self._fc_cache.get(dt_key)
        if cached_fc is not None:
            return cached_fc
        cached_full = self._pred_cache.get(dt_key)
        if cached_full is not None:
            x_c, P_c, d_c = cached_full
            res_fc = (
                x_c[0:3], P_c[0:3, 0:3], P_c[0:3, _THETA],
                float(x_c[_THETA]), float(x_c[_OMEGA]), float(P_c[_THETA, _THETA]), d_c,
            )
            if len(self._fc_cache) < 24:
                self._fc_cache[dt_key] = res_fc
            return res_fc
        if dt_f < 0.0:
            c_b = self.x[0:3] + self.x[3:6] * dt_f
            th_b = float(self.x[_THETA]) + float(self.x[_OMEGA]) * dt_f
            d_b = _theta_phi_to_dir(th_b, self.phi)
            res_b = (
                c_b, self.P[0:3, 0:3], self.P[0:3, _THETA],
                th_b, float(self.x[_OMEGA]), float(self.P[_THETA, _THETA]), d_b,
            )
            if len(self._fc_cache) < 24:
                self._fc_cache[dt_key] = res_b
            return res_b

        mu = self.mu
        m0, m1, m2 = float(mu[0]), float(mu[1]), float(mu[2])
        mo = self.cfg.max_omega_radps
        cf = _compute_forecast_scalars_closed_form(dt_key, self.cfg)

        # Model 0 (f00=1, f01=0, f02=0, ftw=0), Model 1 (f00=1, f02=0), Model 2 (f00=1)
        xs = self.xs
        Ps = self.Ps
        x0, x1, x2 = xs[0], xs[1], xs[2]
        P0, P1, P2 = Ps[0], Ps[1], Ps[2]

        _, _, _, _, ew0, q0_xy, q0_z, q0_th = cf[0]
        _, f01_1, _, ftw1, ew1, q1_xy, q1_z, q1_th = cf[1]
        _, f01_2, f02_2, ftw2, ew2, q2_xy, q2_z, q2_th = cf[2]

        p0x, p0y, p0z = float(x0[0]), float(x0[1]), float(x0[2])
        p1x = float(x1[0]) + f01_1 * float(x1[3])
        p1y = float(x1[1]) + f01_1 * float(x1[4])
        p1z = float(x1[2]) + f01_1 * float(x1[5])
        p2x = float(x2[0]) + f01_2 * float(x2[3]) + f02_2 * float(x2[6])
        p2y = float(x2[1]) + f01_2 * float(x2[4]) + f02_2 * float(x2[7])
        p2z = float(x2[2]) + f01_2 * float(x2[5]) + f02_2 * float(x2[8])

        th0 = float(x0[_THETA])
        th1 = float(x1[_THETA]) + ftw1 * float(x1[_OMEGA])
        th2 = float(x2[_THETA]) + ftw2 * float(x2[_OMEGA])

        def _clamp_om(val: float) -> float:
            if not math.isfinite(val):
                return 0.0
            if val > mo:
                return mo
            if val < -mo:
                return -mo
            return val

        om0 = _clamp_om(ew0 * float(x0[_OMEGA]))
        om1 = _clamp_om(ew1 * float(x1[_OMEGA]))
        om2 = _clamp_om(ew2 * float(x2[_OMEGA]))

        ref_th = th0 if (m0 >= m1 and m0 >= m2) else (th1 if m1 >= m2 else th2)
        th0 = _unwrap_angle(th0, ref_th)
        th1 = _unwrap_angle(th1, ref_th)
        th2 = _unwrap_angle(th2, ref_th)

        cmx = m0 * p0x + m1 * p1x + m2 * p2x
        cmy = m0 * p0y + m1 * p1y + m2 * p2y
        cmz = m0 * p0z + m1 * p1z + m2 * p2z
        c_mix = np.array([cmx, cmy, cmz], dtype=np.float64)
        th_mix = m0 * th0 + m1 * th1 + m2 * th2
        om_mix = m0 * om0 + m1 * om1 + m2 * om2

        # Exact 3x3 position covariance mix in scalar float64 (zero intermediate 3x3 allocations)
        dp0x, dp0y, dp0z = p0x - cmx, p0y - cmy, p0z - cmz
        dp1x, dp1y, dp1z = p1x - cmx, p1y - cmy, p1z - cmz
        dp2x, dp2y, dp2z = p2x - cmx, p2y - cmy, p2z - cmz
        dth0 = _wrap_pi(th0 - th_mix)
        dth1 = _wrap_pi(th1 - th_mix)
        dth2 = _wrap_pi(th2 - th_mix)

        # Accumulate symmetric 3x3 position covariance: sum_j mu_j * (P_pos_j + dp_j dp_j^T)
        f1_sq = f01_1 * f01_1
        f2_1sq = f01_2 * f01_2
        f2_2sq = f02_2 * f02_2
        f2_12 = f01_2 * f02_2

        # Use .tolist() on the 9x11 covariance rows only via direct scalar indexing (very fast in CPython)
        P_pos_mix = np.empty((3, 3), dtype=np.float64)
        for r in range(3):
            r3 = r + 3
            r6 = r + 6
            for c in range(r, 3):
                c3 = c + 3
                c6 = c + 6
                v0 = float(P0[r, c])
                v1 = (
                    float(P1[r, c])
                    + f01_1 * (float(P1[r, c3]) + float(P1[c, r3]))
                    + f1_sq * float(P1[r3, c3])
                )
                v2 = (
                    float(P2[r, c])
                    + f01_2 * (float(P2[r, c3]) + float(P2[c, r3]))
                    + f02_2 * (float(P2[r, c6]) + float(P2[c, r6]))
                    + f2_1sq * float(P2[r3, c3])
                    + f2_2sq * float(P2[r6, c6])
                    + f2_12 * (float(P2[r3, c6]) + float(P2[c3, r6]))
                )
                if r == c:
                    if r < 2:
                        v0 += q0_xy
                        v1 += q1_xy
                        v2 += q2_xy
                    else:
                        v0 += q0_z
                        v1 += q1_z
                        v2 += q2_z
                dpr0 = dp0x if r == 0 else (dp0y if r == 1 else dp0z)
                dpc0 = dp0x if c == 0 else (dp0y if c == 1 else dp0z)
                dpr1 = dp1x if r == 0 else (dp1y if r == 1 else dp1z)
                dpc1 = dp1x if c == 0 else (dp1y if c == 1 else dp1z)
                dpr2 = dp2x if r == 0 else (dp2y if r == 1 else dp2z)
                dpc2 = dp2x if c == 0 else (dp2y if c == 1 else dp2z)
                val = (
                    m0 * (v0 + dpr0 * dpc0)
                    + m1 * (v1 + dpr1 * dpc1)
                    + m2 * (v2 + dpr2 * dpc2)
                )
                P_pos_mix[r, c] = val
                if r != c:
                    P_pos_mix[c, r] = val

        P_pt_mix = np.empty(3, dtype=np.float64)
        for r in range(3):
            r3 = r + 3
            r6 = r + 6
            pt0 = float(P0[r, _THETA])
            pt1 = (float(P1[r, _THETA]) + f01_1 * float(P1[r3, _THETA])) + ftw1 * (
                float(P1[r, _OMEGA]) + f01_1 * float(P1[r3, _OMEGA])
            )
            pt2 = (
                float(P2[r, _THETA]) + f01_2 * float(P2[r3, _THETA]) + f02_2 * float(P2[r6, _THETA])
            ) + ftw2 * (
                float(P2[r, _OMEGA]) + f01_2 * float(P2[r3, _OMEGA]) + f02_2 * float(P2[r6, _OMEGA])
            )
            dpr0 = dp0x if r == 0 else (dp0y if r == 1 else dp0z)
            dpr1 = dp1x if r == 0 else (dp1y if r == 1 else dp1z)
            dpr2 = dp2x if r == 0 else (dp2y if r == 1 else dp2z)
            P_pt_mix[r] = m0 * (pt0 + dpr0 * dth0) + m1 * (pt1 + dpr1 * dth1) + m2 * (pt2 + dpr2 * dth2)

        vth0 = float(P0[_THETA, _THETA]) + q0_th
        vth1 = (
            float(P1[_THETA, _THETA])
            + 2.0 * ftw1 * float(P1[_THETA, _OMEGA])
            + ftw1 * ftw1 * float(P1[_OMEGA, _OMEGA])
            + q1_th
        )
        vth2 = (
            float(P2[_THETA, _THETA])
            + 2.0 * ftw2 * float(P2[_THETA, _OMEGA])
            + ftw2 * ftw2 * float(P2[_OMEGA, _OMEGA])
            + q2_th
        )
        var_th_mix = m0 * (vth0 + dth0 * dth0) + m1 * (vth1 + dth1 * dth1) + m2 * (vth2 + dth2 * dth2)
        d_mix = _theta_phi_to_dir(th_mix, self.phi)
        res_out = (c_mix, P_pos_mix, P_pt_mix, th_mix, om_mix, var_th_mix, d_mix)
        if len(self._fc_cache) < 24:
            self._fc_cache[dt_key] = res_out
        return res_out

    def forecast_horizon(
        self,
        horizon_s: float,
        length_m: float,
        *,
        base_lag_s: float = 0.0,
    ) -> dict:
        """Analytically forecast rigid constant-length endpoints + 95% confidence tube."""
        dt_total = max(0.0, float(horizon_s) + max(0.0, float(base_lag_s)))
        c_p, P_pos, _, th_p, om_p, v_th, d_p = self._predict_forecast_stats_readonly(dt_total)
        L = max(0.2, float(length_m))
        half_L = 0.5 * L
        p0 = c_p - half_L * d_p
        p1 = c_p + half_L * d_p

        # Project 3x3 position covariance onto wire axis & orthogonal 2D plane
        # using exact closed-form 2x2 symmetric eigenvalue formula (bit-exact to 3x3 eigvalsh).
        Pd = P_pos @ d_p
        var_axial = max(1e-6, float(d_p @ Pd))
        dx0, dy0, dz0 = float(d_p[0]), float(d_p[1]), float(d_p[2])
        if abs(dz0) < 0.9:
            # e1 = normalize(d x z_hat) = (dy, -dx, 0) / hypot(dx, dy)
            h_xy = math.hypot(dx0, dy0)
            e1 = np.array([dy0 / h_xy, -dx0 / h_xy, 0.0], dtype=np.float64)
        else:
            # e1 = normalize(d x x_hat) = (0, dz, -dy) / hypot(dy, dz)
            h_yz = math.hypot(dy0, dz0)
            e1 = np.array([0.0, dz0 / h_yz, -dy0 / h_yz], dtype=np.float64)
        e2 = np.array([
            dy0 * float(e1[2]) - dz0 * float(e1[1]),
            dz0 * float(e1[0]) - dx0 * float(e1[2]),
            dx0 * float(e1[1]) - dy0 * float(e1[0]),
        ], dtype=np.float64)
        Pe1 = P_pos @ e1
        Pe2 = P_pos @ e2
        m_a = float(e1 @ Pe1)
        m_b = float(e1 @ Pe2)
        m_c = float(e2 @ Pe2)
        var_perp_max = max(1e-6, 0.5 * ((m_a + m_c) + math.hypot(m_a - m_c, 2.0 * m_b)))
        var_theta = max(1e-8, float(v_th))

        conf95_perp = _CHI2_2D_95_R * math.sqrt(var_perp_max)
        conf95_axial = _Z_1D_95 * math.sqrt(var_axial)
        rot_end_95 = 0.5 * L * _Z_1D_95 * math.sqrt(var_theta)
        conf95_endpoint = math.hypot(conf95_perp, rot_end_95)

        return {
            "horizon_s": round(float(horizon_s), 3),
            "dt_effective_s": round(float(dt_total), 4),
            "center_m": [float(v) for v in c_p],
            "direction": [float(v) for v in d_p],
            "endpoints_m": [[float(v) for v in p0], [float(v) for v in p1]],
            "length_m": round(float(L), 4),
            "theta_rad": round(float(th_p), 5),
            "omega_radps": round(float(om_p), 5),
            "conf95_perp_m": round(float(conf95_perp), 4),
            "conf95_axial_m": round(float(conf95_axial), 4),
            "conf95_endpoint_m": round(float(conf95_endpoint), 4),
        }

    def forecast_multistep(
        self,
        length_m: float,
        *,
        horizons_s: Sequence[float] | None = None,
        base_lag_s: float = 0.0,
    ) -> list[dict]:
        hs = self.cfg.forecast_horizons_s if horizons_s is None else horizons_s
        return [self.forecast_horizon(float(h), length_m, base_lag_s=base_lag_s) for h in hs]

    def apply_rigid_transform(self, R: np.ndarray, t: np.ndarray) -> None:
        """Transform IMM state & covariance into a new sensor frame (for ego-motion)."""
        R_m = np.asarray(R, dtype=np.float64)
        t_v = np.asarray(t, dtype=np.float64).reshape(3)
        if R_m.shape != (3, 3):
            return
        d_new = R_m @ self.direction
        th_new, phi_new = _dir_to_theta_phi(d_new)
        d_theta = _wrap_pi(th_new - float(self.x[_THETA]))
        self.phi = float(phi_new)

        # Block rotation matrix T for 11D covariance
        T = np.eye(_DIM, dtype=np.float64)
        T[0:3, 0:3] = R_m
        T[3:6, 3:6] = R_m
        T[6:9, 6:9] = R_m
        for j in range(3):
            self.xs[j][0:3] = R_m @ self.xs[j][0:3] + t_v
            self.xs[j][3:6] = R_m @ self.xs[j][3:6]
            self.xs[j][6:9] = R_m @ self.xs[j][6:9]
            self.xs[j][_THETA] = float(self.xs[j][_THETA]) + d_theta
            self.Ps[j] = 0.5 * (T @ self.Ps[j] @ T.T + (T @ self.Ps[j] @ T.T).T)
        self._combine()


def estimate_holder_angular_rate(
    prev_holders: Sequence[Sequence[float]],
    cur_holders: Sequence[Sequence[float]],
    wire_direction: np.ndarray,
    dt_s: float,
    *,
    up_vector: np.ndarray | None = None,
    min_holder_sep_m: float = 2.0,
    max_jump_m: float = 2.5,
    max_omega_radps: float = 1.8,
) -> float | None:
    """Compute rigid angular rate `omega_holder = ((v_h1 - v_h0) . n_perp) / ||h1 - h0||`.

    Sign convention matches right-handed rotation around +Z / `up_vector`
    (i.e. d(theta)/dt > 0 rotates +X toward +Y).
    """
    if len(prev_holders) < 2 or len(cur_holders) < 2 or not math.isfinite(dt_s) or dt_s < 0.12 or dt_s > 1.8:
        return None
    d = np.asarray(wire_direction, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-9:
        return None
    d_u = d / dn
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    un = float(np.linalg.norm(up))
    up_u = up / un if un > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # n_perp = up x d_u points in the +d(theta) direction (counter-clockwise around up)
    n_perp = np.cross(up_u, d_u)
    np_norm = float(np.linalg.norm(n_perp))
    if np_norm < 1e-6:
        return None
    n_perp = n_perp / np_norm

    p_arr = np.asarray(prev_holders[:2], dtype=np.float64)
    c_arr = np.asarray(cur_holders[:2], dtype=np.float64)
    # Optimal 2x2 pairing
    d_same = float(np.linalg.norm(c_arr[0] - p_arr[0]) + np.linalg.norm(c_arr[1] - p_arr[1]))
    d_swap = float(np.linalg.norm(c_arr[1] - p_arr[0]) + np.linalg.norm(c_arr[0] - p_arr[1]))
    if d_swap < d_same:
        c_arr = c_arr[[1, 0]]
    j0 = float(np.linalg.norm(c_arr[0] - p_arr[0]))
    j1 = float(np.linalg.norm(c_arr[1] - p_arr[1]))
    lim = max_jump_m * max(1.0, dt_s / 0.6)
    if j0 > lim or j1 > lim:
        return None

    # Order h0, h1 along +d_u so (h1 - h0) aligns with +d_u
    if float((c_arr[1] - c_arr[0]) @ d_u) < 0.0:
        p_arr = p_arr[[1, 0]]
        c_arr = c_arr[[1, 0]]
    sep_vec = 0.5 * ((c_arr[1] - c_arr[0]) + (p_arr[1] - p_arr[0]))
    sep_horiz = sep_vec - float(sep_vec @ up_u) * up_u
    sep_len = float(np.linalg.norm(sep_horiz))
    if sep_len < min_holder_sep_m:
        return None

    v_h0 = (c_arr[0] - p_arr[0]) / dt_s
    v_h1 = (c_arr[1] - p_arr[1]) / dt_s
    omega = float(((v_h1 - v_h0) @ n_perp) / sep_len)
    if not math.isfinite(omega) or abs(omega) > max_omega_radps * 1.35:
        return None
    return float(np.clip(omega, -max_omega_radps, max_omega_radps))
