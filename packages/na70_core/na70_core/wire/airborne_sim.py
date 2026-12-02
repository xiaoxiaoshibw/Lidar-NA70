"""High-fidelity airborne 6-DoF 200 m+ NA70 SIL simulator & 8-scenario benchmark (G3).

Models a nominal low-altitude aircraft (cruise 15-35 m/s, max 40 m/s, angular rate
<= 15 deg/s, 200 Hz Grade-A synchronized INS) approaching single and 3-phase parallel
200 m+ overhead catenary power lines with:
  * Realistic NA70 100-packet/frame Risley double-wedge sparse non-repetitive sampling
    carrying exact causal packet time offsets ``[-0.099 .. 0.0] s``;
  * True intra-frame 6-DoF motion distortion (each packet projected through its own
    instantaneous pose ``T_WL(t_k)``);
  * Range-dependent sparse return density,测距/angular noise, radiometric attenuation,
    and true downward parabolic catenary sag;
  * Complex airborne clutter: lattice transmission pylons, sloped mountain/terrain,
    forest canopy blobs, birds, and rain/fog flying speckles;
  * Fault injection (Grade A -> C sync loss + 1.5 s stream dropout -> Grade A recovery);
  * Standard offline replay bundle export (``.na70bin`` + ``track_rows.json`` + ``meta.json``).

ALL outputs are explicitly stamped ``SYNTHETIC`` and
``PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED``. Real 200 m+ airborne echoes remain
strictly ``NOT_EVALUATED``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..replay import write_replay_bin
from .avoidance import (
    ALERT_ADVISORY,
    ALERT_CAUTION,
    ALERT_CLEAR,
    ALERT_SEVERITY_RANK,
    ALERT_UNOBSERVABLE,
    ALERT_WARNING,
    AVOIDANCE_READINESS_LABEL,
    CONFLICT_DIRECT,
    CONFLICT_RECEDING_CLEAR,
    CONFLICT_SAFE_PASS_BY,
    CONFLICT_TURN_CUT_IN,
    closest_point_on_catenary_to_origin,
    closest_point_on_segment_to_origin,
)
from .config import PlaygroundWireConfig, load_airborne_wire_config
from .ego_motion import EgoPoseBuffer, EgoPoseSample
from .health import HEALTH_STATE_UNOBSERVABLE
from .pipeline import PlaygroundWireEngine
from .tracking import PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED

AIRBORNE_SIM_SCHEMA_VERSION = "na70-airborne-sil-v1"
AIRBORNE_SIM_CLASSIFICATION = "SYNTHETIC"


@dataclass(frozen=True)
class WireSpec:
    wire_id: str
    p0_world_m: tuple[float, float, float]
    p1_world_m: tuple[float, float, float]
    sag_m: float = 0.0
    base_points_per_frame_200m: float = 12.0
    intensity_base: float = 34.0


@dataclass(frozen=True)
class PylonSpec:
    x_m: float
    y_m: float
    z_base_m: float
    height_m: float
    width_m: float = 4.5
    points_per_frame: int = 38


@dataclass(frozen=True)
class TerrainSlopeSpec:
    x_start_m: float
    x_end_m: float
    y_half_m: float
    z_base_m: float
    slope_dz_dx: float
    roughness_m: float = 0.65
    points_per_frame: int = 120


@dataclass(frozen=True)
class CanopyBlobSpec:
    center_m: tuple[float, float, float]
    radii_m: tuple[float, float, float]
    points_per_frame: int = 28


@dataclass(frozen=True)
class BirdSpec:
    start_world_m: tuple[float, float, float]
    velocity_world_mps: tuple[float, float, float]
    radius_m: float = 0.65
    points_per_frame: int = 6


@dataclass(frozen=True)
class TrajectorySpec:
    start_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_world_mps: tuple[float, float, float] = (25.0, 0.0, 0.0)
    pitch_amp_deg: float = 0.0
    pitch_freq_hz: float = 0.25
    pitch_phase_rad: float = 0.0
    yaw_amp_deg: float = 0.0
    yaw_freq_hz: float = 0.35
    yaw_phase_rad: float = 0.0
    roll_amp_deg: float = 0.0
    roll_freq_hz: float = 0.30
    roll_phase_rad: float = 0.0
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    turn_start_time_s: float = 0.0
    turn_end_time_s: float = 0.0
    turn_yaw_rate_dps: float = 0.0

    def pose_at(self, t_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(R_world_from_sensor, t_world_m, v_world_mps)`` at continuous time ``t_s``."""
        t = float(t_s)
        p0 = np.asarray(self.start_pos_m, dtype=np.float64)
        v0 = np.asarray(self.velocity_world_mps, dtype=np.float64)

        turn_yaw = 0.0
        w_turn = math.radians(float(self.turn_yaw_rate_dps))
        t_st = float(self.turn_start_time_s)
        t_en = float(self.turn_end_time_s)
        if abs(w_turn) > 1e-9 and t_en > t_st and t > t_st:
            tau = min(t, t_en) - t_st
            turn_yaw = w_turn * tau
            c_t, s_t = math.cos(turn_yaw), math.sin(turn_yaw)
            vx0, vy0, vz0 = float(v0[0]), float(v0[1]), float(v0[2])
            p_st = p0 + v0 * t_st
            dx = (vx0 * s_t - vy0 * (1.0 - c_t)) / w_turn
            dy = (vx0 * (1.0 - c_t) + vy0 * s_t) / w_turn
            pos_turn = p_st + np.array([dx, dy, vz0 * tau], dtype=np.float64)
            vel = np.array([vx0 * c_t - vy0 * s_t, vx0 * s_t + vy0 * c_t, vz0], dtype=np.float64)
            if t > t_en:
                pos = pos_turn + vel * (t - t_en)
            else:
                pos = pos_turn
        else:
            pos = p0 + v0 * t
            vel = v0

        pitch = math.radians(self.pitch_offset_deg) + math.radians(self.pitch_amp_deg) * math.sin(
            2.0 * math.pi * self.pitch_freq_hz * t + self.pitch_phase_rad
        )
        yaw = math.radians(self.yaw_offset_deg) + turn_yaw + math.radians(self.yaw_amp_deg) * math.sin(
            2.0 * math.pi * self.yaw_freq_hz * t + self.yaw_phase_rad
        )
        roll = math.radians(self.roll_amp_deg) * math.sin(2.0 * math.pi * self.roll_freq_hz * t + self.roll_phase_rad)

        cz, sz = math.cos(yaw), math.sin(yaw)
        cy, sy = math.cos(pitch), math.sin(pitch)
        cx, sx = math.cos(roll), math.sin(roll)

        Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        R = Rz @ Ry @ Rx
        return R, pos, vel


@dataclass(frozen=True)
class FaultEvent:
    start_time_s: float
    end_time_s: float
    kind: str  # "GRADE_C" | "EXTRINSIC_INVALID" | "DROPOUT" | "NEAR_OCCLUSION"


@dataclass
class AirborneSimFrame:
    frame_index: int
    time_s: float
    points_xyzi: np.ndarray  # (N, 4) float64
    point_time_offsets_s: np.ndarray  # (N,) float64 in [-0.099, 0.0]
    packet_ids: np.ndarray  # (N,) int32 in [0, 99]
    ego_pose_end: EgoPoseSample
    aircraft_vel_sensor_mps: tuple[float, float, float]
    ins_poses_since_prev: list[tuple[float, EgoPoseSample]]
    gt_wires_sensor: list[dict[str, Any]]
    expected_fault_unobservable: bool = False


@dataclass
class AirborneSimScenario:
    scenario_id: str
    title: str
    description: str
    seed: int
    nominal_fps: float
    ins_hz: float
    cruise_speed_mps: float
    initial_wire_range_m: float | None
    frames: list[AirborneSimFrame]
    initial_ins_poses: list[tuple[float, EgoPoseSample]]
    expect: dict[str, Any] = field(default_factory=dict)
    classification: str = AIRBORNE_SIM_CLASSIFICATION
    readiness_label: str = AVOIDANCE_READINESS_LABEL


def _euler_noise_matrix(rng: np.random.Generator, sigma_deg: float) -> np.ndarray:
    if sigma_deg <= 0.0:
        return np.eye(3, dtype=np.float64)
    rx, ry, rz = rng.normal(0.0, math.radians(sigma_deg), size=3)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _fault_at_time(t_s: float, faults: tuple[FaultEvent, ...]) -> str | None:
    for ev in faults:
        if ev.start_time_s - 1e-9 <= t_s <= ev.end_time_s + 1e-9:
            return ev.kind
    return None


def _make_ins_sample(
    traj: TrajectorySpec,
    t_s: float,
    rng: np.random.Generator,
    fault_kind: str | None,
    *,
    pos_noise_m: float = 0.008,
    att_noise_deg: float = 0.008,
) -> EgoPoseSample:
    R_true, pos_true, _ = traj.pose_at(t_s)
    R_meas = R_true @ _euler_noise_matrix(rng, att_noise_deg)
    pos_meas = pos_true + rng.normal(0.0, pos_noise_m, size=3)
    time_grade = "C" if fault_kind == "GRADE_C" else "A"
    ext_ok = fault_kind != "EXTRINSIC_INVALID"
    return EgoPoseSample.from_matrix(
        R_meas,
        pos_meas,
        time_grade=time_grade,
        extrinsic_calibrated=ext_ok,
        sync_error_bound_s=0.025 if fault_kind == "GRADE_C" else 0.001,
        pose_rms_m=0.02,
        source="SYNTHETIC_200HZ_INS_GRADE_C_FAULT" if fault_kind == "GRADE_C" else "SYNTHETIC_200HZ_INS_GRADE_A",
        timestamp_s=t_s,
    )


def _in_na70_fov(pts_sensor: np.ndarray, *, min_range_m: float = 7.488, max_range_m: float = 298.0) -> np.ndarray:
    """NA70 physical field of view: forward +X, horizontal +-30 deg, vertical +-17.5 deg, range >= 7.488 m."""
    if len(pts_sensor) == 0:
        return np.zeros((0,), dtype=bool)
    x = pts_sensor[:, 0]
    y = pts_sensor[:, 1]
    z = pts_sensor[:, 2]
    r = np.linalg.norm(pts_sensor, axis=1)
    az = np.abs(np.arctan2(y, np.maximum(x, 1e-6)))
    el = np.abs(np.arctan2(z, np.maximum(np.hypot(x, y), 1e-6)))
    return (
        (x > min_range_m * 0.7)
        & (r >= min_range_m)
        & (r <= max_range_m)
        & (az <= math.radians(31.0))
        & (el <= math.radians(17.5))
    )


def _project_world_points_with_packet_distortion(
    pts_world: np.ndarray,
    intensities: np.ndarray,
    pkt_ids: np.ndarray,
    frame_end_t: float,
    pkt_R_T: np.ndarray,
    pkt_t: np.ndarray,
    rng: np.random.Generator,
    *,
    quantize_range_16mm: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project each world point through its packet's instantaneous sensor pose ``T_WL(t_k)``."""
    n = len(pts_world)
    if n == 0:
        return (
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    # p_Lk = R_WL(t_k)^T @ (p_W - t_WL(t_k))
    diff = pts_world - pkt_t[pkt_ids]
    p_s = np.einsum("nij,nj->ni", pkt_R_T[pkt_ids], diff)

    keep = _in_na70_fov(p_s)
    if not np.any(keep):
        return (
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    p_s = p_s[keep]
    inten = intensities[keep]
    pk = pkt_ids[keep]

    # Realistic range-dependent noise (radial + tiny angular beam jitter) & 16 mm quantization
    r = np.linalg.norm(p_s, axis=1)
    u_ray = p_s / np.maximum(r[:, None], 1e-9)
    sigma_r = 0.018 + 0.00014 * r
    r_noisy = np.maximum(7.488, r + rng.normal(0.0, sigma_r))
    if quantize_range_16mm:
        r_noisy = np.round(r_noisy / 0.016) * 0.016
    p_noisy = u_ray * r_noisy[:, None]
    # Angular beam jitter (~0.012 deg)
    ang_sigma_m = r_noisy * math.radians(0.012)
    p_noisy += rng.normal(0.0, 1.0, size=p_noisy.shape) * (ang_sigma_m[:, None] * 0.577)

    # Range-attenuated intensity clamped to uint8 [1, 255]
    inten_att = np.clip(inten * np.power(100.0 / np.maximum(r_noisy, 10.0), 0.35) + rng.normal(0.0, 2.5, size=len(r_noisy)), 2.0, 250.0)
    xyzi = np.column_stack([p_noisy, inten_att])
    offsets = -(99.0 - pk.astype(np.float64)) * 0.001
    return xyzi, offsets, pk.astype(np.int32)


def _generate_scenario(
    *,
    scenario_id: str,
    title: str,
    description: str,
    seed: int,
    n_frames: int,
    traj: TrajectorySpec,
    wires: tuple[WireSpec, ...],
    pylons: tuple[PylonSpec, ...] = (),
    terrain: TerrainSlopeSpec | None = None,
    canopy_blobs: tuple[CanopyBlobSpec, ...] = (),
    birds: tuple[BirdSpec, ...] = (),
    rain_fog_speckles_per_frame: int = 0,
    faults: tuple[FaultEvent, ...] = (),
    blind_zone_frames: tuple[int, ...] = (),
    min_wire_pts_clamp: int = 6,
    expect: dict[str, Any] | None = None,
) -> AirborneSimScenario:
    rng = np.random.default_rng(seed)
    blind_set = set(int(f) for f in blind_zone_frames)
    nominal_fps = 10.0
    dt_frame = 1.0 / nominal_fps
    ins_hz = 200.0
    dt_ins = 1.0 / ins_hz

    # Pre-populate 200 Hz INS samples on [-0.15, 0.0] so frame 0 packet offsets [-0.099, 0.0] bracket cleanly.
    initial_ins: list[tuple[float, EgoPoseSample]] = []
    n_pre = int(round(0.15 / dt_ins))
    for k in range(-n_pre, 1):
        t_ins = round(k * dt_ins, 6)
        initial_ins.append((t_ins, _make_ins_sample(traj, t_ins, rng, _fault_at_time(t_ins, faults))))

    frames: list[AirborneSimFrame] = []
    prev_t = 0.0
    logical_fidx = 0
    for step_idx in range(n_frames):
        t_end = round(step_idx * dt_frame, 6)
        fault_kind = _fault_at_time(t_end, faults)
        if fault_kind == "DROPOUT":
            # Stream dropout: no LiDAR frame delivered during this interval (INS continues internally).
            logical_fidx += 1
            continue

        # Generate 200 Hz INS poses in (prev_t, t_end]
        ins_chunk: list[tuple[float, EgoPoseSample]] = []
        if t_end > prev_t + 1e-9:
            n_steps = max(1, int(round((t_end - prev_t) / dt_ins)))
            for m in range(1, n_steps + 1):
                t_ins = round(prev_t + m * dt_ins, 6)
                if t_ins > t_end + 1e-9:
                    break
                fk_ins = _fault_at_time(t_ins, faults)
                # During a LiDAR stream dropout, INS keeps running at Grade A/C; only LiDAR drops packets.
                fk_for_ins = None if fk_ins == "DROPOUT" else fk_ins
                ins_chunk.append((t_ins, _make_ins_sample(traj, t_ins, rng, fk_for_ins)))
        prev_t = t_end

        # Precompute exact true sensor pose for all 100 packets k = 0..99 inside [t_end - 0.099, t_end]
        pkt_R_T = np.empty((100, 3, 3), dtype=np.float64)
        pkt_t = np.empty((100, 3), dtype=np.float64)
        for pk in range(100):
            t_pk = t_end - (99 - pk) * 0.001
            R_pk, pos_pk, _ = traj.pose_at(t_pk)
            pkt_R_T[pk] = R_pk.T
            pkt_t[pk] = pos_pk

        R_end, pos_end, vel_end = traj.pose_at(t_end)
        vel_sensor = R_end.T @ vel_end
        ego_end = ins_chunk[-1][1] if ins_chunk else initial_ins[-1][1]

        world_pts_list: list[np.ndarray] = []
        inten_list: list[np.ndarray] = []
        pkt_list: list[np.ndarray] = []

        # 1. Overhead catenary wires
        gt_wires_sensor: list[dict[str, Any]] = []
        up_sensor = R_end.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for w in wires:
            p0_w = np.asarray(w.p0_world_m, dtype=np.float64)
            p1_w = np.asarray(w.p1_world_m, dtype=np.float64)
            mid_w = 0.5 * (p0_w + p1_w)
            approx_r = float(np.linalg.norm(mid_w - pos_end))
            # Transform endpoints into frame-end sensor frame for ground truth
            p0_s = R_end.T @ (p0_w - pos_end)
            p1_s = R_end.T @ (p1_w - pos_end)
            chord_pt, chord_dist = closest_point_on_segment_to_origin(p0_s, p1_s)
            cat_pt, cat_dist, _ = closest_point_on_catenary_to_origin(
                p0_s, p1_s, catenary_sag_m=w.sag_m, up_vector=up_sensor
            )
            unit_gt = cat_pt / max(cat_dist, 1e-9)
            gt_wires_sensor.append({
                "wire_id": w.wire_id,
                "p0_sensor_m": [round(float(v), 3) for v in p0_s],
                "p1_sensor_m": [round(float(v), 3) for v in p1_s],
                "sag_m": float(w.sag_m),
                "true_closest_point_sensor_m": [round(float(v), 3) for v in cat_pt],
                "true_closest_range_m": round(float(cat_dist), 3),
                "true_chord_closest_range_m": round(float(chord_dist), 3),
                "true_closing_speed_mps": round(float(np.dot(vel_sensor, unit_gt)), 3),
            })
            if approx_r > 305.0 or approx_r < 8.0:
                continue
            if step_idx in blind_set:
                continue
            # Range-dependent sparse return count (Risley non-repetitive density)
            n_exp = w.base_points_per_frame_200m * ((200.0 / max(approx_r, 30.0)) ** 1.05)
            n_pts_w = int(np.clip(round(n_exp + rng.normal(0.0, 1.2)), int(min_wire_pts_clamp), 36))
            # Stratified-jittered u in [0, 1] mimics Risley petal crossings along the span
            u = np.clip(
                (np.arange(n_pts_w, dtype=np.float64) + rng.uniform(0.1, 0.9, size=n_pts_w)) / n_pts_w,
                0.0,
                1.0,
            )
            pts_w = p0_w[None, :] + u[:, None] * (p1_w - p0_w)[None, :]
            if w.sag_m > 0.0:
                pts_w[:, 2] -= 4.0 * u * (1.0 - u) * w.sag_m
            # Spread wire hits across the full 100-packet frame (captures true intra-frame motion distortion)
            pk_w = rng.integers(0, 100, size=n_pts_w, dtype=np.int32)
            world_pts_list.append(pts_w)
            inten_list.append(np.full(n_pts_w, w.intensity_base, dtype=np.float64))
            pkt_list.append(pk_w)

        # 2. Lattice transmission pylons (rich vertical 3D structure at wire ends)
        for py in pylons:
            n_p = int(py.points_per_frame)
            if n_p <= 0:
                continue
            n_legs = int(n_p * 0.72)
            n_arm = n_p - n_legs
            z_legs = rng.uniform(py.z_base_m, py.z_base_m + py.height_m, size=n_legs)
            taper = 1.0 - 0.45 * ((z_legs - py.z_base_m) / max(py.height_m, 1.0))
            x_legs = py.x_m + rng.uniform(-0.5, 0.5, size=n_legs) * py.width_m * taper
            y_legs = py.y_m + rng.uniform(-0.5, 0.5, size=n_legs) * py.width_m * taper
            p_legs = np.column_stack([x_legs, y_legs, z_legs])
            # Crossarm near top with thick vertical truss bracing
            x_arm = py.x_m + rng.uniform(-0.8, 0.8, size=n_arm)
            y_arm = py.y_m + rng.uniform(-py.width_m * 0.8, py.width_m * 0.8, size=n_arm)
            z_arm = py.z_base_m + py.height_m * 0.85 + rng.uniform(-1.8, 1.8, size=n_arm)
            p_arm = np.column_stack([x_arm, y_arm, z_arm])
            p_py = np.vstack([p_legs, p_arm])
            world_pts_list.append(p_py)
            inten_list.append(np.full(len(p_py), 78.0, dtype=np.float64))
            pkt_list.append(rng.integers(0, 100, size=len(p_py), dtype=np.int32))

        # 3. Sloped mountain / hillside terrain
        if terrain is not None and terrain.points_per_frame > 0:
            n_t = int(terrain.points_per_frame)
            tx = rng.uniform(terrain.x_start_m, terrain.x_end_m, size=n_t)
            ty = rng.uniform(-terrain.y_half_m, terrain.y_half_m, size=n_t)
            tz = terrain.z_base_m + terrain.slope_dz_dx * (tx - terrain.x_start_m) + rng.normal(0.0, terrain.roughness_m, size=n_t)
            world_pts_list.append(np.column_stack([tx, ty, tz]))
            inten_list.append(np.full(n_t, 52.0, dtype=np.float64))
            pkt_list.append(rng.integers(0, 100, size=n_t, dtype=np.int32))

        # 4. Forest canopy volumetric blobs
        for cb in canopy_blobs:
            n_c = int(cb.points_per_frame)
            if n_c <= 0:
                continue
            pts_c = np.asarray(cb.center_m, dtype=np.float64)[None, :] + rng.normal(0.0, 1.0, size=(n_c, 3)) * np.asarray(cb.radii_m, dtype=np.float64)[None, :]
            world_pts_list.append(pts_c)
            inten_list.append(np.full(n_c, 40.0, dtype=np.float64))
            pkt_list.append(rng.integers(0, 100, size=n_c, dtype=np.int32))

        # 5. Flying birds (compact moving point clusters)
        for bd in birds:
            n_b = int(bd.points_per_frame)
            if n_b <= 0:
                continue
            bc = np.asarray(bd.start_world_m, dtype=np.float64) + np.asarray(bd.velocity_world_mps, dtype=np.float64) * t_end
            pts_b = bc[None, :] + rng.normal(0.0, bd.radius_m * 0.45, size=(n_b, 3))
            world_pts_list.append(pts_b)
            inten_list.append(np.full(n_b, 26.0, dtype=np.float64))
            pkt_list.append(rng.integers(0, 100, size=n_b, dtype=np.int32))

        # 6. Sparse rain/fog airborne flying speckles
        if rain_fog_speckles_per_frame > 0:
            n_r = int(rain_fog_speckles_per_frame)
            rx = pos_end[0] + rng.uniform(22.0, 265.0, size=n_r)
            ry = pos_end[1] + rng.uniform(-55.0, 55.0, size=n_r)
            rz = pos_end[2] + rng.uniform(-22.0, 26.0, size=n_r)
            world_pts_list.append(np.column_stack([rx, ry, rz]))
            inten_list.append(rng.uniform(8.0, 18.0, size=n_r))
            pkt_list.append(rng.integers(0, 100, size=n_r, dtype=np.int32))

        if world_pts_list:
            all_w = np.vstack(world_pts_list)
            all_i = np.concatenate(inten_list)
            all_pk = np.concatenate(pkt_list)
            xyzi, offsets, pk_out = _project_world_points_with_packet_distortion(
                all_w, all_i, all_pk, t_end, pkt_R_T, pkt_t, rng
            )
        else:
            xyzi = np.empty((0, 4), dtype=np.float64)
            offsets = np.empty((0,), dtype=np.float64)
            pk_out = np.empty((0,), dtype=np.int32)

        # Optional near-range blinding occlusion fault injection
        if fault_kind == "NEAR_OCCLUSION":
            n_occ = 2200
            occ_x = rng.uniform(7.6, 13.5, size=n_occ)
            occ_y = rng.uniform(-4.5, 4.5, size=n_occ)
            occ_z = rng.uniform(-2.5, 2.5, size=n_occ)
            occ_i = rng.uniform(5.0, 14.0, size=n_occ)
            occ_pk = rng.integers(0, 100, size=n_occ, dtype=np.int32)
            occ_xyzi = np.column_stack([occ_x, occ_y, occ_z, occ_i])
            occ_off = -(99.0 - occ_pk.astype(np.float64)) * 0.001
            xyzi = np.vstack([xyzi, occ_xyzi]) if len(xyzi) else occ_xyzi
            offsets = np.concatenate([offsets, occ_off]) if len(offsets) else occ_off
            pk_out = np.concatenate([pk_out, occ_pk]) if len(pk_out) else occ_pk

        # Sort points chronologically by packet_id (mirrors real NA70 100-packet frame layout)
        if len(pk_out) > 1:
            ord_pk = np.argsort(pk_out, kind="mergesort")
            xyzi = xyzi[ord_pk]
            offsets = offsets[ord_pk]
            pk_out = pk_out[ord_pk]

        exp_unobs = fault_kind in ("GRADE_C", "EXTRINSIC_INVALID", "NEAR_OCCLUSION")
        if frames and (t_end - frames[-1].time_s) > 0.60:
            exp_unobs = True

        frames.append(
            AirborneSimFrame(
                frame_index=logical_fidx,
                time_s=t_end,
                points_xyzi=xyzi,
                point_time_offsets_s=offsets,
                packet_ids=pk_out,
                ego_pose_end=ego_end,
                aircraft_vel_sensor_mps=(float(vel_sensor[0]), float(vel_sensor[1]), float(vel_sensor[2])),
                ins_poses_since_prev=ins_chunk,
                gt_wires_sensor=gt_wires_sensor,
                expected_fault_unobservable=exp_unobs,
            )
        )
        logical_fidx += 1

    init_range = None
    if frames and frames[0].gt_wires_sensor:
        init_range = min(float(w["true_closest_range_m"]) for w in frames[0].gt_wires_sensor)

    return AirborneSimScenario(
        scenario_id=scenario_id,
        title=title,
        description=description,
        seed=seed,
        nominal_fps=nominal_fps,
        ins_hz=ins_hz,
        cruise_speed_mps=float(np.linalg.norm(traj.velocity_world_mps)),
        initial_wire_range_m=init_range,
        frames=frames,
        initial_ins_poses=initial_ins,
        expect=dict(expect or {}),
    )


# ---------------------------------------------------------------------------
# The 8 frozen reproducible SYNTHETIC airborne 200 m+ SIL benchmark scenarios
# ---------------------------------------------------------------------------

def build_s1_cruise_240m_single(seed: int = 20261101) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s1_cruise_240m_single",
        title="S1 · 25 m/s 巡航逼近 240 m 单根悬链线（±3°/s 俯仰起伏）",
        description="标称低空巡航 25 m/s，叠加 ±3°/s 俯仰起伏，逼近 240 m 处单根跨度 64 m、垂度 1.6 m 架空导线。",
        seed=seed,
        n_frames=45,
        traj=TrajectorySpec(
            velocity_world_mps=(25.0, 0.0, 0.0),
            pitch_amp_deg=2.0,
            pitch_freq_hz=0.24,  # peak rate = 2*pi*0.24*2.0 = 3.02 deg/s
        ),
        wires=(
            WireSpec(
                wire_id="phase-single",
                p0_world_m=(240.0, -32.0, 7.5),
                p1_world_m=(240.0, 32.0, 7.5),
                sag_m=1.6,
                base_points_per_frame_200m=13.0,
            ),
        ),
        expect={"require_over_200m": True, "min_over_200m_updates": 4, "min_concurrent_tracks": 1},
    )


def build_s2_35mps_260m_three_phase(seed: int = 20261102) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s2_35mps_260m_three_phase",
        title="S2 · 35 m/s 高速逼近 260 m 三相并行高压走廊（间距 3.5 m）",
        description="35 m/s 高速逼近 260 / 263.5 / 267 m 三根平行高压相线（间距 3.5 m），验证多轨并发跟踪与最危险相线 TTC。",
        seed=seed,
        n_frames=40,
        traj=TrajectorySpec(
            velocity_world_mps=(35.0, 0.0, 0.0),
            pitch_amp_deg=1.0,
            pitch_freq_hz=0.24,
        ),
        wires=(
            WireSpec("phase-A-nearest", (260.0, -38.0, 6.5), (260.0, 38.0, 6.5), sag_m=1.5, base_points_per_frame_200m=15.0),
            WireSpec("phase-B-middle", (263.5, -38.0, 6.5), (263.5, 38.0, 6.5), sag_m=1.5, base_points_per_frame_200m=15.0),
            WireSpec("phase-C-far", (267.0, -38.0, 6.5), (267.0, 38.0, 6.5), sag_m=1.5, base_points_per_frame_200m=15.0),
        ),
        expect={"require_over_200m": True, "min_over_200m_updates": 4, "min_concurrent_tracks": 2},
    )


def build_s3_20mps_maneuver_10dps_ablation(seed: int = 20261103) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s3_20mps_maneuver_10dps_ablation",
        title="S3 · 20 m/s 大机动（10°/s 偏航+俯仰）逼近 225 m 导线 A/B 消融",
        description="20 m/s 前飞叠加 90° 正交相位的 10°/s 偏航与 9°/s 俯仰持续机动（帧内横向展宽 ~3.9 m），同源对照开启 vs 关闭帧内逐包 SE(3) 去畸变。",
        seed=seed,
        n_frames=42,
        traj=TrajectorySpec(
            velocity_world_mps=(20.0, 0.0, 0.0),
            yaw_amp_deg=4.5,
            yaw_freq_hz=0.36,   # peak yaw rate = 10.18 deg/s
            pitch_amp_deg=4.0,
            pitch_freq_hz=0.36, # peak pitch rate = 9.05 deg/s, 90-deg quadrature keeps ||omega|| ~ 9-10.2 deg/s <= 15 deg/s
            pitch_phase_rad=math.pi * 0.5,
        ),
        wires=(
            WireSpec("phase-maneuver", (228.0, -32.0, 6.0), (228.0, 32.0, 6.0), sag_m=1.1, base_points_per_frame_200m=14.0),
        ),
        expect={"require_over_200m": True, "is_ablation_scenario": True},
    )


def build_s4_25mps_230m_tower_terrain_clutter(seed: int = 20261104) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s4_25mps_230m_tower_terrain_clutter",
        title="S4 · 25 m/s 逼近 230 m 导线 + 铁塔 + 远山/斜坡树冠杂波",
        description="230 m 架空导线叠加两侧 34 m 钢结构铁塔、远端斜坡山体与林冠杂波，验证抗杂波稳健检出与低误锁。",
        seed=seed,
        n_frames=42,
        traj=TrajectorySpec(
            velocity_world_mps=(25.0, 0.0, 0.0),
            pitch_amp_deg=1.4,
            pitch_freq_hz=0.22,
        ),
        wires=(
            WireSpec("phase-corridor", (232.0, -34.0, 12.0), (232.0, 34.0, 12.0), sag_m=1.7, base_points_per_frame_200m=13.5),
        ),
        pylons=(
            PylonSpec(232.0, -37.0, -18.0, height_m=34.0, width_m=4.6, points_per_frame=45),
            PylonSpec(232.0, 37.0, -18.0, height_m=34.0, width_m=4.6, points_per_frame=45),
        ),
        terrain=TerrainSlopeSpec(
            x_start_m=248.0, x_end_m=296.0, y_half_m=75.0, z_base_m=-22.0, slope_dz_dx=0.14, roughness_m=0.85, points_per_frame=130
        ),
        canopy_blobs=(
            CanopyBlobSpec((218.0, -24.0, -12.0), (6.5, 6.5, 4.0), points_per_frame=28),
            CanopyBlobSpec((222.0, 18.0, -13.0), (7.0, 6.0, 4.2), points_per_frame=28),
            CanopyBlobSpec((195.0, 6.0, -14.0), (6.0, 7.5, 3.8), points_per_frame=24),
        ),
        expect={"require_over_200m": True, "min_over_200m_updates": 4},
    )


def build_s5_20mps_220m_large_sag_4p5m(seed: int = 20261105) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s5_20mps_220m_large_sag_4p5m",
        title="S5 · 20 m/s 逼近 220 m 大垂度（4.5 m）跨谷悬链线",
        description="跨谷 90 m 档距、真实垂度 4.5 m 架空悬链线，验证悬链线曲线拟合与最近点净距相较直线弦的精度提升。",
        seed=seed,
        n_frames=46,
        traj=TrajectorySpec(
            velocity_world_mps=(20.0, 0.0, 0.0),
            pitch_amp_deg=1.0,
            pitch_freq_hz=0.20,
        ),
        wires=(
            WireSpec("phase-valley-sag4p5", (224.0, -45.0, 26.0), (224.0, 45.0, 26.0), sag_m=4.5, base_points_per_frame_200m=16.0),
        ),
        expect={"require_over_200m": True, "require_catenary_fit": True, "true_sag_m": 4.5},
    )


def build_s6_negative_open_sky_clutter(seed: int = 20261106) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s6_negative_open_sky_clutter",
        title="S6 · 纯空域 + 远山/飞鸟/雨雾杂波负样本（零误告警验证）",
        description="无导线开放空域叠加远山斜坡、林冠、三群飞鸟与轻度雨雾飞点，验证 CLEAR 零误告警。",
        seed=seed,
        n_frames=45,
        traj=TrajectorySpec(
            velocity_world_mps=(25.0, 0.0, 0.0),
            pitch_amp_deg=2.0,
            pitch_freq_hz=0.25,
            yaw_amp_deg=1.8,
            yaw_freq_hz=0.20,
        ),
        wires=(),
        terrain=TerrainSlopeSpec(
            x_start_m=225.0, x_end_m=292.0, y_half_m=80.0, z_base_m=-26.0, slope_dz_dx=0.16, roughness_m=1.1, points_per_frame=130
        ),
        canopy_blobs=(
            CanopyBlobSpec((210.0, -25.0, -14.0), (7.0, 7.0, 4.5), points_per_frame=24),
            CanopyBlobSpec((240.0, 22.0, -15.0), (8.0, 7.5, 4.5), points_per_frame=24),
        ),
        birds=(
            BirdSpec((140.0, -18.0, 12.0), (-4.0, 8.5, 0.6), radius_m=0.8, points_per_frame=5),
            BirdSpec((185.0, 14.0, 8.0), (2.0, -7.0, -0.4), radius_m=0.8, points_per_frame=5),
            BirdSpec((215.0, 4.0, 16.0), (-3.0, 5.5, 0.8), radius_m=0.9, points_per_frame=5),
        ),
        rain_fog_speckles_per_frame=24,
        expect={"is_negative_sample": True, "max_false_alarm_rate": 0.0},
    )


def build_s7_fault_injection_grade_c_dropout(seed: int = 20261107) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s7_fault_injection_grade_c_dropout",
        title="S7 · 故障注入闭环（Grade A → C → 1.5 s 断流 → Grade A 恢复重捕）",
        description="飞行中先于 >200 m 稳定锁定，1.4–2.1 s 注入同步退化至 Grade C，2.2–3.6 s 注入 1.5 s 断流，3.7 s 起恢复 Grade A 验证 100% UNOBSERVABLE 与恢复重捕。",
        seed=seed,
        n_frames=60,
        traj=TrajectorySpec(
            velocity_world_mps=(25.0, 0.0, 0.0),
            pitch_amp_deg=1.5,
            pitch_freq_hz=0.24,
        ),
        wires=(
            WireSpec("phase-fault-test", (255.0, -34.0, 7.5), (255.0, 34.0, 7.5), sag_m=1.5, base_points_per_frame_200m=14.0),
        ),
        faults=(
            FaultEvent(1.4, 2.1, "GRADE_C"),
            FaultEvent(2.2, 3.6, "DROPOUT"),
        ),
        expect={"is_fault_injection": True, "require_over_200m": True, "require_post_recovery_reacquire": True},
    )


def build_s8_40mps_highspeed_alert_ladder(seed: int = 20261108) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s8_40mps_highspeed_alert_ladder",
        title="S8 · 40 m/s 极限速度逼近分级告警演进（ADVISORY → CAUTION → WARNING）",
        description="40 m/s 极限前飞逼近 275 m 导线至 83 m，验证保守 TTC 驱动下的 ADVISORY → CAUTION → WARNING 顺滑单调升级。",
        seed=seed,
        n_frames=48,
        traj=TrajectorySpec(
            velocity_world_mps=(40.0, 0.0, 0.0),
            pitch_amp_deg=1.2,
            pitch_freq_hz=0.22,
        ),
        wires=(
            WireSpec("phase-highspeed", (275.0, -38.0, 7.0), (275.0, 38.0, 7.0), sag_m=1.6, base_points_per_frame_200m=14.5),
        ),
        expect={"require_over_200m": True, "require_monotonic_ladder": True},
    )


def build_s9_ultra_sparse_240m_risley(seed: int = 20261109) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s9_ultra_sparse_240m_risley",
        title="S9 · 240 m 极稀疏花瓣盲区导线（3–6 点/帧 + 连续 1–2 帧漏扫）",
        description="22 m/s 巡航逼近 240 m 单根导线，每帧仅 3–6 个 Risley 稀疏回波并在第 12–13 / 24 / 34–35 帧注入花瓣扫描盲区零回波，验证持续锁定与 IMM 预测桥接。",
        seed=seed,
        n_frames=48,
        traj=TrajectorySpec(
            velocity_world_mps=(22.0, 0.0, 0.0),
            pitch_amp_deg=1.2,
            pitch_freq_hz=0.22,
        ),
        wires=(
            WireSpec(
                wire_id="phase-ultra-sparse",
                p0_world_m=(242.0, -34.0, 7.0),
                p1_world_m=(242.0, 34.0, 7.0),
                sag_m=1.6,
                base_points_per_frame_200m=5.0,
            ),
        ),
        blind_zone_frames=(12, 13, 24, 34, 35),
        min_wire_pts_clamp=3,
        expect={"require_over_200m": True, "min_over_200m_updates": 3, "min_active_updates": 12},
    )


def build_s10_safe_flyover_35m_clearance(seed: int = 20261110) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s10_safe_flyover_35m_clearance",
        title="S10 · 28 m/s 正上方 35 m 安全飞越（零 WARNING 误告警验证）",
        description="飞机在导线正上方 35 m 平飞越过 225 m 处架空导线（传感器略微下俯 7.5° 保持全程视场可见），验证 3D 航迹 CPA/飞越垂距识别安全飞越、0 次 WARNING 误报。",
        seed=seed,
        n_frames=56,
        traj=TrajectorySpec(
            start_pos_m=(0.0, 0.0, 35.0),
            velocity_world_mps=(28.0, 0.0, 0.0),
            pitch_offset_deg=7.5,
            pitch_amp_deg=0.4,
            pitch_freq_hz=0.20,
        ),
        wires=(
            WireSpec(
                wire_id="phase-flyover-below",
                p0_world_m=(225.0, -36.0, 0.0),
                p1_world_m=(225.0, 36.0, 0.0),
                sag_m=1.5,
                base_points_per_frame_200m=14.0,
            ),
        ),
        expect={
            "require_over_200m": True,
            "is_safe_flyover": True,
            "max_warning_updates": 0,
            "min_safe_pass_by_updates": 5,
        },
    )


def build_s11_turning_cutin_12dps(seed: int = 20261111) -> AirborneSimScenario:
    return _generate_scenario(
        scenario_id="s11_turning_cutin_12dps",
        title="S11 · 25 m/s 偏置平飞转 12°/s 左转弯切入导线走廊（及时预警）",
        description="初始偏置 36 m 平行安全飞行（SAFE_PASS_BY），1.2 s 起以 12°/s 向左侧架空线走廊转弯切入，验证圆弧 CPA 提前识别 TURN_CUT_IN_CONFLICT 并及时升级 CAUTION/WARNING。",
        seed=seed,
        n_frames=52,
        traj=TrajectorySpec(
            start_pos_m=(0.0, -34.0, 6.5),
            velocity_world_mps=(25.0, 0.0, 0.0),
            turn_start_time_s=1.2,
            turn_end_time_s=4.5,
            turn_yaw_rate_dps=12.0,
        ),
        wires=(
            WireSpec(
                wire_id="phase-turn-cutin",
                p0_world_m=(118.0, 2.0, 6.5),
                p1_world_m=(198.0, 38.0, 6.5),
                sag_m=1.4,
                base_points_per_frame_200m=15.0,
            ),
        ),
        expect={
            "is_turn_cutin": True,
            "require_turn_conflict": True,
            "require_timely_caution_or_warning": True,
        },
    )


def build_s12_double_layer_crossing_wires(seed: int = 20261112) -> AirborneSimScenario:
    half_span = 36.0
    ang = math.radians(11.0)  # +11 deg vs -11 deg => exact 22.0 deg crossing angle
    dx = half_span * math.sin(ang)
    dy = half_span * math.cos(ang)
    return _generate_scenario(
        scenario_id="s12_double_layer_crossing_wires",
        title="S12 · 25 m/s 逼近 225 m 双层交叉导线（4.5 m 高差 / 22° 交角）",
        description="225 m 处上/下两层架空导线高差 4.5 m、水平交角 22°，验证多线并发 >= 2 轨稳定跟踪、零串扰与主威胁精确判定。",
        seed=seed,
        n_frames=44,
        traj=TrajectorySpec(
            velocity_world_mps=(25.0, 0.0, 0.0),
            pitch_amp_deg=1.0,
            pitch_freq_hz=0.22,
        ),
        wires=(
            WireSpec(
                wire_id="cross-lower-4p0m",
                p0_world_m=(225.0 - dx, -dy, 4.0),
                p1_world_m=(225.0 + dx, dy, 4.0),
                sag_m=1.5,
                base_points_per_frame_200m=15.0,
            ),
            WireSpec(
                wire_id="cross-upper-8p5m",
                p0_world_m=(228.0 + dx, -dy, 8.5),
                p1_world_m=(228.0 - dx, dy, 8.5),
                sag_m=1.5,
                base_points_per_frame_200m=15.0,
            ),
        ),
        expect={"require_over_200m": True, "min_over_200m_updates": 3, "min_concurrent_tracks": 2, "is_crossing_wires": True},
    )


AIRBORNE_SCENARIO_BUILDERS: dict[str, Callable[[int], AirborneSimScenario]] = {
    "s1_cruise_240m_single": build_s1_cruise_240m_single,
    "s2_35mps_260m_three_phase": build_s2_35mps_260m_three_phase,
    "s3_20mps_maneuver_10dps_ablation": build_s3_20mps_maneuver_10dps_ablation,
    "s4_25mps_230m_tower_terrain_clutter": build_s4_25mps_230m_tower_terrain_clutter,
    "s5_20mps_220m_large_sag_4p5m": build_s5_20mps_220m_large_sag_4p5m,
    "s6_negative_open_sky_clutter": build_s6_negative_open_sky_clutter,
    "s7_fault_injection_grade_c_dropout": build_s7_fault_injection_grade_c_dropout,
    "s8_40mps_highspeed_alert_ladder": build_s8_40mps_highspeed_alert_ladder,
    "s9_ultra_sparse_240m_risley": build_s9_ultra_sparse_240m_risley,
    "s10_safe_flyover_35m_clearance": build_s10_safe_flyover_35m_clearance,
    "s11_turning_cutin_12dps": build_s11_turning_cutin_12dps,
    "s12_double_layer_crossing_wires": build_s12_double_layer_crossing_wires,
}


def build_airborne_scenario(scenario_id: str, seed: int | None = None) -> AirborneSimScenario:
    if scenario_id not in AIRBORNE_SCENARIO_BUILDERS:
        raise KeyError(f"Unknown airborne scenario {scenario_id!r}; expected one of {sorted(AIRBORNE_SCENARIO_BUILDERS)}")
    builder = AIRBORNE_SCENARIO_BUILDERS[scenario_id]
    return builder() if seed is None else builder(seed)


def run_airborne_scenario(
    scenario: AirborneSimScenario,
    *,
    cfg: PlaygroundWireConfig | None = None,
    intra_deskew: bool = True,
    audit_prefix_causality: bool = False,
) -> dict[str, Any]:
    """Run one ``AirborneSimScenario`` strictly causally through ``PlaygroundWireEngine``."""
    ab_cfg = cfg or load_airborne_wire_config()
    eff_ab = ab_cfg.effective_airborne
    engine = PlaygroundWireEngine(ab_cfg)
    engine.seed_open_air_background()

    pose_buf = EgoPoseBuffer(
        max_samples=eff_ab.pose_buffer_max_samples,
        max_sync_error_s=ab_cfg.ego_motion.max_sync_error_s,
        max_pose_rms_m=ab_cfg.ego_motion.max_pose_rms_m,
        max_interp_gap_s=eff_ab.pose_buffer_max_interp_gap_s,
    )
    for t_i, p_i in scenario.initial_ins_poses:
        pose_buf.push(t_i, p_i)

    rows: list[dict[str, Any]] = []
    rows_by_frame: dict[int, dict[str, Any]] = {}
    proc_ms_list: list[float] = []
    fault_total = 0
    fault_unobs_hits = 0
    fault_false_locks = 0

    for fr in scenario.frames:
        for t_i, p_i in fr.ins_poses_since_prev:
            pose_buf.push(t_i, p_i)
        row = engine.ingest_frame(
            fr.frame_index,
            fr.time_s,
            fr.points_xyzi,
            point_time_offsets_s=fr.point_time_offsets_s,
            ego_pose=fr.ego_pose_end,
            ego_pose_buffer=pose_buf if intra_deskew else None,
            aircraft_velocity_sensor_mps=fr.aircraft_vel_sensor_mps,
            force_update=fr.expected_fault_unobservable,
        )
        if row is not None:
            rows.append(row)
            rows_by_frame[int(fr.frame_index)] = row
            if row.get("processing_ms") is not None:
                proc_ms_list.append(float(row["processing_ms"]))
            if fr.expected_fault_unobservable:
                fault_total += 1
                h_state = (row.get("system_health") or {}).get("health_state")
                a_lvl = (row.get("avoidance_advisory") or {}).get("alert_level")
                if h_state == HEALTH_STATE_UNOBSERVABLE and a_lvl == ALERT_UNOBSERVABLE:
                    fault_unobs_hits += 1
                if int(row.get("active_track_count", 0) or 0) > 0:
                    fault_false_locks += 1

    # Summarize structured metrics
    frame_lookup = {fr.frame_index: fr for fr in scenario.frames}
    measured_rows = [r for r in rows if r.get("status") == PLAYGROUND_STATUS_MEASURED]
    active_rows = [r for r in rows if r.get("status") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]
    over_200m_rows = [
        r for r in active_rows
        if (r.get("avoidance_advisory") or {}).get("exceeds_200m_detection")
    ]
    first_detect_range_m = None
    first_detect_frame = None
    if active_rows:
        first_r = active_rows[0]
        first_detect_frame = int(first_r["frame"])
        adv0 = first_r.get("avoidance_advisory") or {}
        first_detect_range_m = adv0.get("closest_range_m")

    over_200m_opportunity_rows = [
        r for r in rows
        if (fr := frame_lookup.get(int(r["frame"]))) is not None
        and not fr.expected_fault_unobservable
        and fr.gt_wires_sensor
        and min(w["true_closest_range_m"] for w in fr.gt_wires_sensor) >= 200.0
    ]
    over_200m_det_rate = (
        float(len([r for r in over_200m_opportunity_rows if r.get("status") in (PLAYGROUND_STATUS_MEASURED, PLAYGROUND_STATUS_PREDICTED)]) / len(over_200m_opportunity_rows))
        if over_200m_opportunity_rows
        else None
    )

    rms_vals = [float(r["rms_orthogonal_m"]) for r in measured_rows if r.get("rms_orthogonal_m") is not None]
    mean_rms_m = float(np.mean(rms_vals)) if rms_vals else None
    median_rms_m = float(np.median(rms_vals)) if rms_vals else None

    max_concurrent_tracks = max((int(r.get("active_track_count", 0) or 0) for r in rows), default=0)
    concurrent_ge2_rows = sum(1 for r in rows if int(r.get("active_track_count", 0) or 0) >= 2)
    concurrent_ge3_rows = sum(1 for r in rows if int(r.get("active_track_count", 0) or 0) >= 3)

    # Catenary vs chord accuracy against synthetic GT (especially for S5)
    cat_fit_rows = [r for r in measured_rows if r.get("curve_model") == "CATENARY_PARABOLA"]
    cat_range_errs: list[float] = []
    chord_range_errs: list[float] = []
    cat_pt_errs: list[float] = []
    chord_pt_errs: list[float] = []
    cat_sags: list[float] = []
    for r in cat_fit_rows:
        fr = frame_lookup.get(int(r["frame"]))
        adv = r.get("avoidance_advisory") or {}
        haz = adv.get("primary_hazard")
        if fr is None or not fr.gt_wires_sensor or not haz:
            continue
        gt0 = fr.gt_wires_sensor[0]
        gt_r = float(gt0["true_closest_range_m"])
        gt_pt = np.asarray(gt0["true_closest_point_sensor_m"], dtype=np.float64)
        cat_range_errs.append(abs(float(haz["closest_range_m"]) - gt_r))
        chord_range_errs.append(abs(float(haz["chord_closest_range_m"]) - gt_r))
        cat_pt_errs.append(float(np.linalg.norm(np.asarray(haz["closest_point_sensor_m"]) - gt_pt)))
        chord_pt_errs.append(float(np.linalg.norm(np.asarray(haz["chord_closest_point_sensor_m"]) - gt_pt)))
        cat_sags.append(float(r.get("catenary_sag_m", 0.0)))

    # Alert ladder sequence (for S8) & false-alarm rate (for S6)
    alert_seq = [
        str((r.get("avoidance_advisory") or {}).get("alert_level") or ALERT_CLEAR)
        for r in rows
    ]
    non_clear_alerts = [a for a in alert_seq if a not in (ALERT_CLEAR, ALERT_UNOBSERVABLE)]
    ladder_monotonic = True
    if len(non_clear_alerts) >= 2:
        ranks = [ALERT_SEVERITY_RANK[a] for a in non_clear_alerts]
        ladder_monotonic = all(ranks[i + 1] >= ranks[i] for i in range(len(ranks) - 1))
    ladder_stages_hit = [
        stage for stage in (ALERT_ADVISORY, ALERT_CAUTION, ALERT_WARNING)
        if stage in non_clear_alerts
    ]

    false_alarm_rows = sum(
        1 for r in rows
        if (r.get("avoidance_advisory") or {}).get("alert_level") in (ALERT_ADVISORY, ALERT_CAUTION, ALERT_WARNING)
    )
    false_alarm_rate = float(false_alarm_rows / max(len(rows), 1)) if scenario.expect.get("is_negative_sample") else None

    # S0.3/S0.4 CPA/TCPA & extreme-scenario diagnostic counts
    warning_updates = sum(
        1 for r in rows if (r.get("avoidance_advisory") or {}).get("alert_level") == ALERT_WARNING
    )
    caution_or_warning_updates = sum(
        1 for r in rows if (r.get("avoidance_advisory") or {}).get("alert_level") in (ALERT_CAUTION, ALERT_WARNING)
    )
    safe_pass_by_updates = sum(
        1 for r in rows if (r.get("avoidance_advisory") or {}).get("conflict_geometry") == CONFLICT_SAFE_PASS_BY
    )
    turn_cutin_updates = sum(
        1 for r in rows if (r.get("avoidance_advisory") or {}).get("conflict_geometry") == CONFLICT_TURN_CUT_IN
    )
    catenary_fit_ratio = float(len(cat_fit_rows) / max(len(measured_rows), 1)) if measured_rows else 0.0
    czm_total_filtered_pts = sum(int(r.get("czm_terrain_filtered_points", 0) or 0) for r in rows)

    # Multi-wire cross-talk check (for S2 3-phase & S12 double-layer crossing wires):
    # Verify concurrent tracks associate to distinct ground-truth wires (no 2 active tracks duplicating 1 GT wire).
    crosstalk_frames = 0
    for r in rows:
        adv = r.get("avoidance_advisory") or {}
        wires_adv = [w for w in (adv.get("wires") or ()) if not w.get("is_tentative")]
        fr = frame_lookup.get(int(r["frame"]))
        if len(wires_adv) < 2 or fr is None or len(fr.gt_wires_sensor) < 2:
            continue
        matched_gt_ids: list[str] = []
        for w_adv in wires_adv:
            cp_est = np.asarray(w_adv["closest_point_sensor_m"], dtype=np.float64)
            best_gid = None
            best_d = 1e9
            for gtw in fr.gt_wires_sensor:
                p0_g = np.asarray(gtw["p0_sensor_m"], dtype=np.float64)
                p1_g = np.asarray(gtw["p1_sensor_m"], dtype=np.float64)
                ab_g = p1_g - p0_g
                ab_sq = float(ab_g @ ab_g)
                u_g = float(np.clip(((cp_est - p0_g) @ ab_g) / max(ab_sq, 1e-9), 0.0, 1.0))
                pt_g = p0_g + u_g * ab_g
                pt_g[2] -= 4.0 * u_g * (1.0 - u_g) * float(gtw.get("sag_m", 0.0))
                d_g = float(np.linalg.norm(cp_est - pt_g))
                if d_g < best_d:
                    best_d = d_g
                    best_gid = str(gtw["wire_id"])
            if best_gid is not None and best_d <= 2.2:
                matched_gt_ids.append(best_gid)
        if len(matched_gt_ids) != len(set(matched_gt_ids)):
            crosstalk_frames += 1

    # Post-recovery reacquisition check (S7)
    post_recovery_reacquired = False
    if scenario.expect.get("is_fault_injection"):
        last_fault_f = max((fr.frame_index for fr in scenario.frames if fr.expected_fault_unobservable), default=-1)
        post_recovery_reacquired = any(
            int(r["frame"]) > last_fault_f
            and r.get("status") == PLAYGROUND_STATUS_MEASURED
            and (r.get("system_health") or {}).get("health_state") != HEALTH_STATE_UNOBSERVABLE
            for r in rows
        )

    # Optional strict causal prefix-truncation audit (re-run prefix of length K and verify bit-exact match)
    causality_violations = 0
    causality_checks = 0
    if audit_prefix_causality and len(scenario.frames) >= 10:
        checkpoints = sorted({len(scenario.frames) // 3, (2 * len(scenario.frames)) // 3})
        for cut_idx in checkpoints:
            sub_scen = AirborneSimScenario(
                scenario_id=scenario.scenario_id,
                title=scenario.title,
                description=scenario.description,
                seed=scenario.seed,
                nominal_fps=scenario.nominal_fps,
                ins_hz=scenario.ins_hz,
                cruise_speed_mps=scenario.cruise_speed_mps,
                initial_wire_range_m=scenario.initial_wire_range_m,
                frames=scenario.frames[:cut_idx],
                initial_ins_poses=scenario.initial_ins_poses,
                expect=scenario.expect,
            )
            sub_res = run_airborne_scenario(sub_scen, cfg=ab_cfg, intra_deskew=intra_deskew, audit_prefix_causality=False)
            for r_sub in sub_res["rows"]:
                causality_checks += 1
                r_full = rows_by_frame.get(int(r_sub["frame"]))
                if r_full is None:
                    causality_violations += 1
                    continue
                c_sub = {k: v for k, v in r_sub.items() if k != "processing_ms"}
                c_full = {k: v for k, v in r_full.items() if k != "processing_ms"}
                if c_sub != c_full:
                    causality_violations += 1

    proc_arr = np.asarray(proc_ms_list, dtype=np.float64) if proc_ms_list else np.array([0.0])
    summary = {
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "classification": AIRBORNE_SIM_CLASSIFICATION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "config_sha256": engine.config_sha256,
        "intra_deskew_enabled": bool(intra_deskew),
        "frames_total": len(scenario.frames),
        "update_ticks": len(rows),
        "measured_updates": len(measured_rows),
        "active_updates": len(active_rows),
        "first_detect_frame": first_detect_frame,
        "first_detect_range_m": first_detect_range_m,
        "over_200m_updates": len(over_200m_rows),
        "over_200m_opportunity_updates": len(over_200m_opportunity_rows),
        "over_200m_detection_rate": None if over_200m_det_rate is None else round(over_200m_det_rate, 4),
        "mean_rms_orthogonal_m": None if mean_rms_m is None else round(mean_rms_m, 4),
        "median_rms_orthogonal_m": None if median_rms_m is None else round(median_rms_m, 4),
        "max_concurrent_tracks": int(max_concurrent_tracks),
        "concurrent_ge2_updates": int(concurrent_ge2_rows),
        "concurrent_ge3_updates": int(concurrent_ge3_rows),
        "catenary_fit_updates": int(len(cat_fit_rows)),
        "catenary_fit_ratio": round(catenary_fit_ratio, 4),
        "mean_catenary_sag_m": round(float(np.mean(cat_sags)), 3) if cat_sags else None,
        "mean_catenary_range_err_m": round(float(np.mean(cat_range_errs)), 4) if cat_range_errs else None,
        "mean_chord_range_err_m": round(float(np.mean(chord_range_errs)), 4) if chord_range_errs else None,
        "mean_catenary_point_err_m": round(float(np.mean(cat_pt_errs)), 4) if cat_pt_errs else None,
        "mean_chord_point_err_m": round(float(np.mean(chord_pt_errs)), 4) if chord_pt_errs else None,
        "warning_updates": int(warning_updates),
        "caution_or_warning_updates": int(caution_or_warning_updates),
        "safe_pass_by_updates": int(safe_pass_by_updates),
        "turn_cutin_updates": int(turn_cutin_updates),
        "crosstalk_frames": int(crosstalk_frames),
        "czm_total_filtered_points": int(czm_total_filtered_pts),
        "false_alarm_rate": None if false_alarm_rate is None else round(false_alarm_rate, 4),
        "fault_ticks_total": int(fault_total),
        "fault_unobservable_hits": int(fault_unobs_hits),
        "fault_unobservable_accuracy": round(fault_unobs_hits / fault_total, 4) if fault_total > 0 else None,
        "fault_false_locks": int(fault_false_locks),
        "post_recovery_reacquired": bool(post_recovery_reacquired),
        "alert_ladder_stages_hit": ladder_stages_hit,
        "alert_ladder_monotonic": bool(ladder_monotonic),
        "causality_checks": int(causality_checks),
        "causality_violations": int(causality_violations),
        "processing_ms_p50": round(float(np.median(proc_arr)), 3),
        "processing_ms_p95": round(float(np.quantile(proc_arr, 0.95)), 3),
        "processing_ms_max": round(float(np.max(proc_arr)), 3),
    }
    return {
        "summary": summary,
        "rows": rows,
        "rows_by_frame": rows_by_frame,
    }


def export_airborne_replay_bundle(
    scenario: AirborneSimScenario,
    output_dir: Path | str,
    *,
    cfg: PlaygroundWireConfig | None = None,
    intra_deskew: bool = True,
) -> dict[str, Any]:
    """Export a standard offline replay bundle (``.na70bin`` + ``track_rows.json`` + ``meta.json``).

    Usable directly by WebUI ``/wire/``, ``ReplayStreamReader``, and UDP live replay utilities.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_res = run_airborne_scenario(scenario, cfg=cfg, intra_deskew=intra_deskew, audit_prefix_causality=False)

    max_pts = max((len(fr.points_xyzi) for fr in scenario.frames), default=1)
    n_f = len(scenario.frames)
    xyz_i = np.zeros((n_f, max(1, max_pts), 4), dtype=np.float32)
    packet_times = np.zeros((n_f, 100), dtype=np.float64)
    frame_indices = np.zeros((n_f,), dtype=np.int64)
    frame_times = np.zeros((n_f,), dtype=np.float64)

    ins_times: list[float] = []
    ins_R: list[np.ndarray] = []
    ins_t: list[np.ndarray] = []
    ins_grade: list[int] = []
    for t_i, p_i in scenario.initial_ins_poses:
        ins_times.append(float(t_i))
        ins_R.append(np.asarray(p_i.rotation_world_from_sensor, dtype=np.float64))
        ins_t.append(np.asarray(p_i.translation_world_m, dtype=np.float64))
        ins_grade.append(1 if str(p_i.time_grade).upper() == "A" else 0)

    for slot, fr in enumerate(scenario.frames):
        n_p = len(fr.points_xyzi)
        if n_p > 0:
            xyz_i[slot, :n_p, :] = fr.points_xyzi.astype(np.float32)
        packet_times[slot, :] = fr.time_s - (99.0 - np.arange(100, dtype=np.float64)) * 0.001
        frame_indices[slot] = int(fr.frame_index)
        frame_times[slot] = float(fr.time_s)
        for t_i, p_i in fr.ins_poses_since_prev:
            ins_times.append(float(t_i))
            ins_R.append(np.asarray(p_i.rotation_world_from_sensor, dtype=np.float64))
            ins_t.append(np.asarray(p_i.translation_world_m, dtype=np.float64))
            ins_grade.append(1 if str(p_i.time_grade).upper() == "A" else 0)

    meta = {
        "schema_version": AIRBORNE_SIM_SCHEMA_VERSION,
        "classification": AIRBORNE_SIM_CLASSIFICATION,
        "readiness_label": AVOIDANCE_READINESS_LABEL,
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "description": scenario.description,
        "seed": int(scenario.seed),
        "nominal_fps": float(scenario.nominal_fps),
        "ins_hz": float(scenario.ins_hz),
        "cruise_speed_mps": float(scenario.cruise_speed_mps),
        "initial_wire_range_m": scenario.initial_wire_range_m,
        "intra_deskew_enabled": bool(intra_deskew),
        "config_sha256": run_res["summary"]["config_sha256"],
        "summary": run_res["summary"],
    }
    bin_path = write_replay_bin(
        out / f"{scenario.scenario_id}.na70bin",
        xyz_i=xyz_i,
        packet_times_s=packet_times,
        frame_indices=frame_indices,
        frame_times_s=frame_times,
        meta=meta,
        imu_data={
            "pose_times_s": np.asarray(ins_times, dtype=np.float64),
            "pose_R_ws": np.asarray(ins_R, dtype=np.float64),
            "pose_t_w": np.asarray(ins_t, dtype=np.float64),
            "pose_grade_a": np.asarray(ins_grade, dtype=np.int8),
        },
    )
    meta_path = out / "meta.json"
    tracks_path = out / "track_rows.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tracks_path.write_text(
        json.dumps(
            {
                "schema_version": AIRBORNE_SIM_SCHEMA_VERSION,
                "classification": AIRBORNE_SIM_CLASSIFICATION,
                "readiness_label": AVOIDANCE_READINESS_LABEL,
                "scenario_id": scenario.scenario_id,
                "config_sha256": run_res["summary"]["config_sha256"],
                "summary": run_res["summary"],
                "track_rows": run_res["rows"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out),
        "na70bin": str(bin_path),
        "meta_json": str(meta_path),
        "track_rows_json": str(tracks_path),
        "summary": run_res["summary"],
    }
