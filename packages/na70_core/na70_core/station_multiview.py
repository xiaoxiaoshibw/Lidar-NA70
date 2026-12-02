"""Fixed-station multi-heading static accumulation, rotation GICP, and modeling.

Pure Python + NumPy + SciPy implementation (no FastAPI/ROS2 dependency) for
stationary tripod multi-heading NA70 scans with IMU attitude priors.

Design principles:
- Reuses ``na70_core.calibration.plane_extrinsic.ransac_plane`` for bit-exact
  reproducible plane fitting, ``na70_core.scene.voxel_downsample`` for
  source-preserving voxelization, ``na70_core.registration.rotation_angle_deg``,
  and ``na70_core.map_quality`` for overlap consistency and plane residual gates.
- Estimates pure SO(3) rotation around the fixed station origin (plus an
  explicit tightly-constrained near-zero-translation SE(3) ablation).
- Performs multi-hop (1-hop, 2-hop, and gated 3-hop) pairwise registration,
  reports bidirectional consistency and closed-triangle cycle errors, and runs
  joint SO(3) pose-graph optimization.
- Never silently drops degraded headings: failing gates mark sessions DEGRADED
  with explicit reasons while retaining full diagnostic evidence.
- Absolute accuracy without independent surveyed ground truth is always
  declared ``NOT_EVALUATED``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .calibration.plane_extrinsic import ransac_plane
from . import map_quality
from .registration import rotation_angle_deg
from .scene import voxel_downsample


LIMITATIONS = (
    "IMU 时间为主机接收时间（时间等级 C），并非硬件时间同步",
    "IMU-LiDAR 安装旋转矩阵 R_IL 由 7 段静止地面法向与 IMU 重力对齐联合估计，为候选外参而非独立冻结标定",
    "固定站位原点平移假设为零（附 <=0.10 m 近零平移约束消融对照），未实测三脚架转轴偏心杆臂",
    "配准残差、环路一致性与 map_quality 指标反映多朝向内部几何自洽性，绝对精度为 NOT_EVALUATED",
    "跑道/草坪/球门/护栏/看台/远处立面为几何与强度候选分区，未经独立测绘真值语义审核",
)

STRUCTURE_CLASS_NAMES = (
    "ground_infield_candidate",
    "ground_track_apron_candidate",
    "low_field_goal_candidate",
    "perimeter_fence_candidate",
    "stand_canopy_candidate",
    "far_facade_tall_candidate",
)

SEMANTIC_STRUCTURE_CLASS_NAMES = (
    "grass_infield",
    "track_apron",
    "goal_structure",
    "perimeter_fence",
    "stand_canopy",
    "foliage_tree",
    "building_facade",
)


def default_config_path() -> Path:
    return Path(__file__).with_name("station_multiview.yaml")


def load_config(path: Path | None = None) -> tuple[dict, str]:
    target = Path(path) if path else default_config_path()
    raw = target.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    if not isinstance(cfg, dict) or "config_version" not in cfg:
        raise ValueError("invalid station_multiview config")
    if cfg["range_min_m"] < 0 or cfg["range_min_m"] >= cfg["range_max_m"]:
        raise ValueError("invalid range bounds in station_multiview config")
    rcfg = cfg.get("registration") or {}
    if "canopy_sphericity_sigma" in rcfg and float(rcfg["canopy_sphericity_sigma"]) <= 0.0:
        raise ValueError("canopy_sphericity_sigma must be positive")
    if "canopy_sphericity_min_weight" in rcfg and not (0.0 < float(rcfg["canopy_sphericity_min_weight"]) <= 1.0):
        raise ValueError("canopy_sphericity_min_weight must be in (0, 1]")
    g_arm = rcfg.get("gimbal_lever_arm")
    if isinstance(g_arm, dict):
        if float(g_arm.get("prior_sigma_m", 0.03)) <= 0.0 or float(g_arm.get("max_radius_m", 0.12)) <= 0.0:
            raise ValueError("gimbal_lever_arm prior_sigma_m and max_radius_m must be positive")
    return cfg, hashlib.sha256(raw).hexdigest()


def _as_finite_xyz(points, name: str = "points") -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError(f"{name} must be a non-empty (N, 3) array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _pack_voxel_keys(xyz: np.ndarray, voxel_m: float, offset: int = 50_000) -> np.ndarray:
    grid = np.floor(xyz / voxel_m).astype(np.int64) + offset
    if (grid < 0).any() or (grid >= 100_000).any():
        # Fall back safely to larger offset if extreme coordinates occur.
        lo = grid.min(axis=0)
        grid = grid - lo
        span = int(grid.max()) + 1
        return grid[:, 0] * (span * span) + grid[:, 1] * span + grid[:, 2]
    return grid[:, 0] * 10_000_000_000 + grid[:, 1] * 100_000 + grid[:, 2]


def rotation_aligning_normal_to_z(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("plane normal must be finite and non-zero")
    n = n / norm
    if n[2] < 0:
        n = -n
    axis = np.cross(n, np.array([0.0, 0.0, 1.0]))
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        return np.eye(3, dtype=np.float64)
    return Rotation.from_rotvec(axis / s * math.atan2(s, float(n[2]))).as_matrix()


def fit_deterministic_ground_plane(xyz: np.ndarray, cfg: dict) -> dict:
    """Fit dominant ground plane deterministically using na70_core ransac_plane."""
    pts = _as_finite_xyz(xyz, "xyz")
    gcfg = cfg["ground_ransac"]
    r_h = np.linalg.norm(pts[:, :2], axis=1)
    near = pts[r_h <= float(gcfg["max_horizontal_range_m"])]
    if len(near) < 30:
        near = pts
    sel, _, _ = voxel_downsample(near, float(gcfg["voxel_m"]))
    sample = near[sel]
    if len(sample) > 80_000:
        sample = sample[np.linspace(0, len(sample) - 1, 80_000, dtype=np.int64)]
    fit = ransac_plane(
        sample,
        threshold_m=float(gcfg["threshold_m"]),
        iterations=int(gcfg["iterations"]),
        seed=int(gcfg["seed"]),
    )
    normal = np.asarray(fit["normal"], dtype=np.float64)
    if normal[2] < 0:
        normal = -normal
    centroid = np.asarray(fit["centroid"], dtype=np.float64)
    d = float(-np.dot(normal, centroid))
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    return {
        "normal": normal,
        "centroid": centroid,
        "d": d,
        "tilt_deg": tilt_deg,
        "inlier_ratio": float(fit["inlier_ratio"]),
        "inlier_count": int(fit["inlier_count"]),
        "sample_count": int(len(sample)),
        "residual_rms_m": float(fit["residual_rms_m"]),
        "residual_p95_m": float(fit["residual_p95_m"]),
    }


def filter_static_returns(
    xyz: np.ndarray,
    frame_indices: np.ndarray,
    ground_normal: np.ndarray,
    ground_d: float,
    cfg: dict,
    *,
    frame_rate_hz: float = 10.0,
) -> tuple[np.ndarray, dict]:
    """Remove transient moving targets (runners/pedestrians) from a static scan.

    Uses range-adaptive multi-bin temporal persistence inside the human-height
    band above the fitted ground plane, while preserving static ground,
    elevated structures, and sparse far-field facades.
    """
    pts = _as_finite_xyz(xyz, "xyz")
    fidx = np.asarray(frame_indices, dtype=np.int32).reshape(-1)
    if len(fidx) != len(pts):
        raise ValueError("frame_indices length must match xyz")
    gn = np.asarray(ground_normal, dtype=np.float64).reshape(3)
    gn = gn / np.linalg.norm(gn)
    if gn[2] < 0:
        gn = -gn
        ground_d = -float(ground_d)
    dcfg = cfg["dynamic_filter"]
    z_approx = pts @ gn + float(ground_d)
    r_3d = np.linalg.norm(pts, axis=1)

    keep = np.ones(len(pts), dtype=bool)
    zone_stats = {}

    # 1. Human-height dynamic band [human_z_min_m, human_z_max_m] within playground range
    hb = (
        (z_approx >= float(dcfg["human_z_min_m"]))
        & (z_approx <= float(dcfg["human_z_max_m"]))
        & (r_3d < float(dcfg["max_range_m"]))
    )
    if hb.any():
        pb = pts[hb]
        fb = fidx[hb]
        rb = r_3d[hb]
        vox = float(dcfg["voxel_m"])
        bin_frames = max(1, int(dcfg["bin_frames"]))
        max_bins = min(62, max(1, int(dcfg["max_bins"])))
        vkey = _pack_voxel_keys(pb, vox)
        tbin = np.clip((fb - int(fidx.min())) // bin_frames, 0, max_bins - 1).astype(np.int64)

        order = np.argsort(vkey, kind="mergesort")
        vs = vkey[order]
        fs = fb[order]
        bshift = (np.int64(1) << tbin[order])
        splits = np.flatnonzero(np.diff(vs) != 0) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(vs)]
        counts = ends - starts
        f_min = np.minimum.reduceat(fs, starts)
        f_max = np.maximum.reduceat(fs, starts)
        span_s = (f_max - f_min).astype(np.float64) / float(frame_rate_hz)
        bmask = np.bitwise_or.reduceat(bshift, starts)
        nbins = np.zeros(len(bmask), dtype=np.int32)
        for bit in range(max_bins):
            nbins += ((bmask >> np.int64(bit)) & np.int64(1)).astype(np.int32)
        vr = rb[order[starts]]

        near_r = float(dcfg["near_range_m"])
        mid_r = float(dcfg["mid_range_m"])
        near_m = vr < near_r
        mid_m = (vr >= near_r) & (vr < mid_r)
        far_m = vr >= mid_r

        v_static = np.zeros(len(starts), dtype=bool)
        v_static[near_m] = (
            (nbins[near_m] >= int(dcfg["near_min_bins"]))
            & (span_s[near_m] >= float(dcfg["near_min_span_s"]))
        )
        v_static[mid_m] = (
            (nbins[mid_m] >= int(dcfg["mid_min_bins"]))
            & (span_s[mid_m] >= float(dcfg["mid_min_span_s"]))
        )
        v_static[far_m] = (
            (nbins[far_m] >= int(dcfg["far_min_bins"]))
            & (span_s[far_m] >= float(dcfg["far_min_span_s"]))
        )

        # Hysteresis rescue: retain boundary voxels directly adjacent (<= 1.15 * vox)
        # to strongly static core voxels when they appear in >= 2 bins and >= 6 s.
        v_centers = (np.floor(pb[order[starts]] / vox) + 0.5) * vox
        v_core = np.where(
            near_m, (nbins >= int(dcfg["near_min_bins"]) + 4) & (span_s >= float(dcfg["near_min_span_s"])),
            np.where(mid_m, (nbins >= int(dcfg["mid_min_bins"]) + 4) & (span_s >= 20.0),
                     (nbins >= int(dcfg["far_min_bins"]) + 3) & (span_s >= 20.0)),
        )
        candidate_rescue = (~v_static) & (nbins >= 2) & (span_s >= 6.0)
        if v_core.any() and candidate_rescue.any():
            d_core, _ = cKDTree(v_centers[v_core]).query(v_centers[candidate_rescue], k=1, workers=-1)
            rescued = d_core <= (vox * 1.8)
            rescue_idx = np.flatnonzero(candidate_rescue)[rescued]
            v_static[rescue_idx] = True

        inv = np.empty(len(vkey), dtype=np.int64)
        inv[order] = np.repeat(np.arange(len(starts), dtype=np.int64), counts)
        keep[hb] = v_static[inv]

        for zname, zm in (("near_track", near_m), ("mid_field_goals", mid_m), ("far_track_fence", far_m)):
            total_v = int(zm.sum())
            kept_v = int((zm & v_static).sum())
            removed_v = total_v - kept_v
            removed_pts = int(counts[zm & (~v_static)].sum())
            zone_stats[zname] = {
                "voxels_total": total_v,
                "voxels_static": kept_v,
                "voxels_dynamic_removed": removed_v,
                "points_dynamic_removed": removed_pts,
            }

    # 2. Isolated single-burst airborne stray returns above human height in near/mid range
    air = (
        (z_approx > float(dcfg["airborne_noise_z_min_m"]))
        & (r_3d < float(dcfg["airborne_noise_max_range_m"]))
    )
    air_removed = 0
    if air.any():
        pa = pts[air]
        fa = fidx[air]
        akey = _pack_voxel_keys(pa, float(dcfg["airborne_noise_voxel_m"]))
        aord = np.argsort(akey, kind="mergesort")
        as_ = akey[aord]
        af_ = fa[aord]
        asp = np.flatnonzero(np.diff(as_) != 0) + 1
        ast = np.r_[0, asp]
        aen = np.r_[asp, len(as_)]
        acnt = aen - ast
        aspan = (np.maximum.reduceat(af_, ast) - np.minimum.reduceat(af_, ast)) / float(frame_rate_hz)
        a_keep = ~((acnt <= int(dcfg["airborne_noise_max_points"])) & (aspan < 2.0))
        ainv = np.empty(len(akey), dtype=np.int64)
        ainv[aord] = np.repeat(np.arange(len(ast), dtype=np.int64), acnt)
        air_keep_pts = a_keep[ainv]
        air_removed = int((~air_keep_pts).sum())
        keep[air] &= air_keep_pts

    stats = {
        "raw_points": int(len(pts)),
        "static_points": int(keep.sum()),
        "dynamic_removed_points": int((~keep).sum()),
        "dynamic_removed_fraction": float((~keep).mean()),
        "airborne_noise_removed_points": air_removed,
        "zones": zone_stats,
    }
    return keep, stats


def compute_coverage_stats(xyz: np.ndarray, *, angular_bin_deg: float = 1.0) -> dict:
    pts = _as_finite_xyz(xyz, "xyz")
    r = np.linalg.norm(pts, axis=1)
    r_h = np.linalg.norm(pts[:, :2], axis=1)
    az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    el = np.degrees(np.arctan2(pts[:, 2], np.maximum(r_h, 1e-9)))
    bins = np.floor(np.column_stack((az + 180.0, el + 90.0)) / float(angular_bin_deg)).astype(np.int32)
    unique_bins = int(len(np.unique(bins, axis=0)))
    return {
        "points": int(len(pts)),
        "range_min_m": float(r.min()),
        "range_p05_m": float(np.percentile(r, 5)),
        "range_p50_m": float(np.percentile(r, 50)),
        "range_p95_m": float(np.percentile(r, 95)),
        "range_max_m": float(r.max()),
        "azimuth_p01_deg": float(np.percentile(az, 1)),
        "azimuth_p99_deg": float(np.percentile(az, 99)),
        "azimuth_span_deg": float(np.percentile(az, 99) - np.percentile(az, 1)),
        "elevation_p01_deg": float(np.percentile(el, 1)),
        "elevation_p99_deg": float(np.percentile(el, 99)),
        "angular_bins_1deg": unique_bins,
    }


def estimate_imu_lidar_prior(
    imu_rotations_wi: list[np.ndarray],
    ground_normals_l: list[np.ndarray],
    reference_index: int,
) -> dict:
    """Solve shared rigid mounting rotation candidate R_IL from IMU + ground normals.

    Model: for stationary sessions viewing the same flat ground plane,
    ``R_WI[i] @ R_IL @ n_L[i] == [0, 0, 1]^T``.
    The yaw angle ``alpha`` between IMU world North/East and leveled LiDAR +X
    at ``reference_index`` is observable because tripod roll/pitch varies across
    the headings; R_IL is then refined jointly in SO(3) over all sessions.
    """
    n_sess = len(imu_rotations_wi)
    if n_sess < 2 or len(ground_normals_l) != n_sess:
        raise ValueError("need >= 2 matching IMU rotations and ground normals")
    if not (0 <= reference_index < n_sess):
        raise ValueError("reference_index out of range")

    R_wis = [np.asarray(R, dtype=np.float64) for R in imu_rotations_wi]
    gns = [np.asarray(n, dtype=np.float64) / np.linalg.norm(n) for n in ground_normals_l]
    for idx, n in enumerate(gns):
        if n[2] < 0:
            gns[idx] = -n

    R_lvl_ref = rotation_aligning_normal_to_z(gns[reference_index])
    best_rms = float("inf")
    best_alpha = 0.0
    for alpha in np.linspace(-180.0, 180.0, 721):
        Rz = Rotation.from_euler("z", float(alpha), degrees=True).as_matrix()
        R_il = R_wis[reference_index].T @ Rz @ R_lvl_ref
        errs = [
            math.degrees(math.acos(float(np.clip((R_wis[i] @ R_il @ gns[i])[2], -1.0, 1.0))))
            for i in range(n_sess)
        ]
        rms = float(np.sqrt(np.mean(np.square(errs))))
        if rms < best_rms:
            best_rms, best_alpha = rms, float(alpha)

    Rz_init = Rotation.from_euler("z", best_alpha, degrees=True).as_matrix()
    R_il_init = R_wis[reference_index].T @ Rz_init @ R_lvl_ref

    # Refine R_IL jointly on SO(3) across all sessions to minimize gravity alignment error
    # (fixing the gauge yaw at reference_index by penalizing xy components of g_W).
    def residual(omega):
        R_il = R_il_init @ Rotation.from_rotvec(omega).as_matrix()
        out = []
        for i in range(n_sess):
            gw = R_wis[i] @ R_il @ gns[i]
            out.append(gw[:2])  # target is [0, 0, 1]
        return np.concatenate(out)

    sol = least_squares(residual, np.zeros(3), method="lm", max_nfev=200)
    R_il_opt = R_il_init @ Rotation.from_rotvec(sol.x).as_matrix()

    # Define leveled map frame aligned with reference_index forward azimuth:
    # R_map_world maps world -> map such that at reference_index, R_init[ref] has zero yaw shift vs R_lvl_ref.
    R_wl_ref = R_wis[reference_index] @ R_il_opt
    ref_delta_yaw = math.degrees(math.atan2(
        float((R_wl_ref @ R_lvl_ref.T)[1, 0]),
        float((R_wl_ref @ R_lvl_ref.T)[0, 0]),
    ))
    R_map_world = Rotation.from_euler("z", -ref_delta_yaw, degrees=True).as_matrix()
    R_init = [R_map_world @ R_wis[i] @ R_il_opt for i in range(n_sess)]

    residuals_deg = [
        float(math.degrees(math.acos(float(np.clip((R_init[i] @ gns[i])[2], -1.0, 1.0)))))
        for i in range(n_sess)
    ]
    return {
        "status": "CANDIDATE_FROM_GROUND_AND_IMU_NOT_FROZEN_CALIBRATION",
        "usable_as_frozen_calibration": False,
        "alpha_coarse_deg": best_alpha,
        "map_world_yaw_deg": float(-ref_delta_yaw),
        "R_imu_lidar": R_il_opt,
        "R_imu_lidar_euler_zyx_deg": Rotation.from_matrix(R_il_opt).as_euler("ZYX", degrees=True).tolist(),
        "R_map_world": R_map_world,
        "R_init": R_init,
        "gravity_residuals_deg": residuals_deg,
        "gravity_rms_deg": float(np.sqrt(np.mean(np.square(residuals_deg)))),
        "gravity_max_deg": float(max(residuals_deg)),
    }


def _deterministic_subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, int(max_points), dtype=np.int64)
    return points[idx]


def build_gicp_pyramid(
    points: np.ndarray,
    cfg: dict,
    *,
    intensity: np.ndarray | None = None,
) -> dict:
    """Precompute multi-scale voxel clouds, regularized GICP covariances, sphericity, and KDTrees."""
    pts = _as_finite_xyz(points, "points")
    inten = None
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64).reshape(-1)
        if len(inten) != len(pts):
            raise ValueError("intensity length must match points")
    rcfg = cfg["registration"]
    k_nn = int(rcfg["gicp_k_nn"])
    eps = float(rcfg["gicp_reg_eps"])
    max_src = int(rcfg["max_source_points"])
    levels = []
    for level in rcfg["schedule"]:
        vox = float(level["voxel_m"])
        sel, _, _ = voxel_downsample(pts, vox)
        p = pts[sel]
        tree = cKDTree(p)
        k = min(k_nn, len(p))
        if k < 4:
            raise ValueError(f"too few voxels ({len(p)}) at scale {vox} m for GICP")
        _, nn = tree.query(p, k=k, workers=-1)
        nb = p[nn]
        mu = nb.mean(axis=1, keepdims=True)
        d = nb - mu
        cov = np.einsum("nki,nkj->nij", d, d) / float(k)
        eigvals, eigvecs = np.linalg.eigh(cov)
        lmax = np.maximum(eigvals[:, 2:3], 1e-6)
        rel = np.clip(eigvals / lmax, eps, 1.0)
        C = np.einsum("nij,nj,nkj->nik", eigvecs, rel, eigvecs)
        normals = eigvecs[:, :, 0]
        sphericity = rel[:, 0].astype(np.float64)
        is_ground = (np.abs(normals[:, 2]) > 0.88) & (sphericity < 0.15)
        src_idx = (
            np.arange(len(p), dtype=np.int64)
            if len(p) <= max_src
            else np.linspace(0, len(p) - 1, max_src, dtype=np.int64)
        )
        levels.append({
            "voxel_m": vox,
            "correspondence_m": float(level["correspondence_m"]),
            "huber_m": float(level["huber_m"]),
            "points": p,
            "covariances": C,
            "normals": normals,
            "sphericity": sphericity,
            "intensity": inten[sel] if inten is not None else None,
            "tree": tree,
            "is_ground": is_ground,
            "src_idx": src_idx,
        })
    eval_sel, _, _ = voxel_downsample(pts, float(rcfg["eval_voxel_m"]))
    eval_pts = pts[eval_sel]
    return {"levels": levels, "eval_points": eval_pts, "eval_tree": cKDTree(eval_pts)}


def _gicp_accumulate_side(
    ps: np.ndarray,
    Cs: np.ndarray,
    pt: np.ndarray,
    Ct: np.ndarray,
    tree: cKDTree,
    is_ground_tgt: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    corr_m: float,
    huber_m: float,
    eps: float,
    vert_cap: float,
    allow_small_t: bool,
    *,
    sphericity_src: np.ndarray | None = None,
    sphericity_tgt: np.ndarray | None = None,
    canopy_sphericity_sigma: float = 0.0,
    canopy_sphericity_min_weight: float = 0.10,
):
    """Build Gauss-Newton normal equations for one direction (source -> target)."""
    moved = ps @ R.T + t
    dists, idx = tree.query(moved, k=1, workers=-1)
    use = dists < corr_m
    count = int(use.sum())
    if count < 60:
        return None
    p_u = moved[use]
    q_u = pt[idx[use]]
    e = p_u - q_u
    Cs_rot = np.einsum("ab,nbc,dc->nad", R, Cs[use], R)
    S = Ct[idx[use]] + Cs_rot
    Minv = np.linalg.inv(S)
    # Normalize normal-axis scale by eps so Mahalanobis distance equals metres along plane normal.
    Minv_m = Minv * eps
    Me_m = np.einsum("nij,nj->ni", Minv_m, e)
    d2 = np.maximum(np.einsum("ni,ni->n", e, Me_m), 1e-12)
    dm = np.sqrt(d2)
    w = np.where(dm < huber_m, 1.0, huber_m / np.maximum(dm, 1e-9))
    gu = is_ground_tgt[idx[use]]
    ng_cnt = max(1, int((~gu).sum()))
    g_cnt = max(1, int(gu.sum()))
    w = np.where(~gu, w * min(vert_cap, g_cnt / ng_cnt), w)
    # S1.1: Local sphericity downweighting suppresses volumetric wind-swayed tree canopies
    # (sph ~ 0.35-0.85) while keeping planar facades/stands/fences (sph ~ 0.02-0.12) at full weight.
    if canopy_sphericity_sigma > 0.0 and (sphericity_src is not None or sphericity_tgt is not None):
        if sphericity_src is not None and sphericity_tgt is not None:
            sph_pair = np.maximum(sphericity_src[use], sphericity_tgt[idx[use]])
        elif sphericity_tgt is not None:
            sph_pair = sphericity_tgt[idx[use]]
        else:
            sph_pair = sphericity_src[use]
        w_sph = np.maximum(
            float(canopy_sphericity_min_weight),
            np.exp(-((sph_pair / float(canopy_sphericity_sigma)) ** 2)),
        )
        w = np.where(~gu, w * w_sph, w)

    # Jacobian of (R p + t - q) wrt left twist (domega, dt): J_rot = -[p_u]_x
    J_rot = np.zeros((count, 3, 3), dtype=np.float64)
    J_rot[:, 0, 1] = p_u[:, 2]
    J_rot[:, 0, 2] = -p_u[:, 1]
    J_rot[:, 1, 0] = -p_u[:, 2]
    J_rot[:, 1, 2] = p_u[:, 0]
    J_rot[:, 2, 0] = p_u[:, 1]
    J_rot[:, 2, 1] = -p_u[:, 0]

    wMinv = Minv_m * w[:, None, None]
    H_rr = np.einsum("nia,nij,njb->ab", J_rot, wMinv, J_rot)
    g_r = np.einsum("nia,ni->a", J_rot, Me_m * w[:, None])
    if not allow_small_t:
        return H_rr, g_r, float(w.sum()), count
    H_rt = np.einsum("nia,nij->aj", J_rot, wMinv)
    H_tt = wMinv.sum(axis=0)
    g_t = (Me_m * w[:, None]).sum(axis=0)
    H = np.zeros((6, 6), dtype=np.float64)
    H[:3, :3] = H_rr
    H[:3, 3:] = H_rt
    H[3:, :3] = H_rt.T
    H[3:, 3:] = H_tt
    g = np.r_[g_r, g_t]
    return H, g, float(w.sum()), count


def _coarse_yaw_search(src_pyr: dict, tgt_pyr: dict, cfg: dict) -> float:
    rcfg = cfg["registration"]
    span = float(rcfg["coarse_yaw_span_deg"])
    step = float(rcfg["coarse_yaw_step_deg"])
    hit_m = float(rcfg["coarse_hit_m"])
    lvl = src_pyr["levels"][0]
    ps = lvl["points"][lvl["src_idx"]]
    non_g = ~lvl["is_ground"][lvl["src_idx"]]
    query_pts = ps[non_g] if int(non_g.sum()) >= 50 else ps
    tree = tgt_pyr["levels"][0]["tree"]
    n_steps = int(round(2.0 * span / step)) + 1
    best_yaw, best_score = 0.0, -1.0
    for dy in np.linspace(-span, span, n_steps):
        R0 = Rotation.from_euler("z", float(dy), degrees=True).as_matrix()
        d, _ = tree.query(query_pts @ R0.T, k=1, workers=-1)
        score = float((d < hit_m).mean())
        if score > best_score:
            best_score, best_yaw = score, float(dy)
    return best_yaw


def evaluate_overlap(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    max_overlap_m: float = 2.0,
    threshold_m: float = 0.30,
    secondary_thresholds_m: tuple[float, ...] = (0.20, 0.50),
    tree_a: cKDTree | None = None,
    tree_b: cKDTree | None = None,
) -> dict:
    """Quantify bidirectional overlap residuals using na70_core.map_quality."""
    pa = _as_finite_xyz(pts_a, "pts_a")
    pb = _as_finite_xyz(pts_b, "pts_b")
    tb = tree_b if tree_b is not None else cKDTree(pb)
    ta = tree_a if tree_a is not None else cKDTree(pa)
    da, _ = tb.query(pa, k=1, workers=-1)
    db, _ = ta.query(pb, k=1, workers=-1)
    ma = da < max_overlap_m
    mb = db < max_overlap_m
    na, nb = int(ma.sum()), int(mb.sum())
    if na < 30 or nb < 30:
        return {
            "valid": False,
            "overlap_points_a": na,
            "overlap_points_b": nb,
            "overlap_fraction_a": float(na / len(pa)),
            "overlap_fraction_b": float(nb / len(pb)),
        }
    ov_a = pa[ma]
    ov_b = pb[mb]
    # Call canonical map_quality.map_consistency on the mutual overlap region.
    mq = map_quality.map_consistency(ov_a, ov_b, threshold_m=threshold_m)
    combined = np.concatenate([da[ma], db[mb]])
    out = {
        "valid": True,
        "overlap_points_a": na,
        "overlap_points_b": nb,
        "overlap_fraction_a": float(na / len(pa)),
        "overlap_fraction_b": float(nb / len(pb)),
        "p50_m": float(np.percentile(combined, 50)),
        "p90_m": float(np.percentile(combined, 90)),
        "p95_m": float(np.percentile(combined, 95)),
        "rmse_m": float(np.sqrt(np.mean(combined ** 2))),
        f"within_{threshold_m:.2f}m": float((combined <= threshold_m).mean()),
        "map_quality_consistency": mq,
    }
    for thr in secondary_thresholds_m:
        out[f"within_{thr:.2f}m"] = float((combined <= float(thr)).mean())
    return out


def register_gicp_pair(
    src_pyr: dict,
    tgt_pyr: dict,
    cfg: dict,
    *,
    allow_small_translation: bool = False,
    symmetric_objective: bool = False,
) -> dict:
    """Multi-scale analytic SO(3) (or tightly constrained near-zero SE(3)) GICP.

    When ``symmetric_objective=True``, each Gauss-Newton iteration sums both
    ``src -> tgt`` and ``tgt -> src`` residuals simultaneously so asymmetric
    density pairs do not bias toward the sparser cloud.
    """
    rcfg = cfg["registration"]
    eps = float(rcfg["gicp_reg_eps"])
    vert_cap = float(rcfg["vertical_weight_cap"])
    max_iters = int(rcfg["max_iterations_per_level"])
    max_step_rad = math.radians(float(rcfg["max_step_deg"]))
    conv_rad = float(rcfg["convergence_rad"])
    se3_cfg = rcfg["se3_ablation"]
    t_sigma = float(se3_cfg["translation_sigma_m"])
    t_bound = float(se3_cfg["translation_bound_m"])
    sph_enabled = bool(rcfg.get("canopy_sphericity_downweight_enabled", False))
    sph_sigma = float(rcfg.get("canopy_sphericity_sigma", 0.25)) if sph_enabled else 0.0
    sph_min_w = float(rcfg.get("canopy_sphericity_min_weight", 0.10))

    coarse_yaw = _coarse_yaw_search(src_pyr, tgt_pyr, cfg)
    R = Rotation.from_euler("z", coarse_yaw, degrees=True).as_matrix()
    t = np.zeros(3, dtype=np.float64)
    total_iters = 0
    converged = False
    level_history = []

    for slvl, tlvl in zip(src_pyr["levels"], tgt_pyr["levels"]):
        ps = slvl["points"][slvl["src_idx"]]
        Cs = slvl["covariances"][slvl["src_idx"]]
        sph_s = slvl["sphericity"][slvl["src_idx"]] if "sphericity" in slvl else None
        pt = tlvl["points"]
        Ct = tlvl["covariances"]
        sph_t = tlvl.get("sphericity")
        corr_m = slvl["correspondence_m"]
        huber_m = slvl["huber_m"]
        lvl_iters = 0
        lvl_conv = False
        last_pairs = 0

        for _ in range(max_iters):
            total_iters += 1
            lvl_iters += 1
            fwd = _gicp_accumulate_side(
                ps, Cs, pt, Ct, tlvl["tree"], tlvl["is_ground"],
                R, t, corr_m, huber_m, eps, vert_cap, allow_small_translation,
                sphericity_src=sph_s,
                sphericity_tgt=sph_t,
                canopy_sphericity_sigma=sph_sigma,
                canopy_sphericity_min_weight=sph_min_w,
            )
            if fwd is None:
                break
            H, g, wsum, last_pairs = fwd

            if symmetric_objective and not allow_small_translation:
                # Reverse direction: map tgt -> src via R^T, then transform left twist of R^T back to R:
                # d(R^T) = Exp(dw_inv) R^T => R_new = R Exp(-dw_inv) = Exp(-R dw_inv) R => dw = -R dw_inv
                # => dw_inv = -R^T dw. So H_rev_in_dw = R H_inv R^T, g_rev_in_dw = -R g_inv!
                pt_sub = tlvl["points"][tlvl["src_idx"]]
                Ct_sub = tlvl["covariances"][tlvl["src_idx"]]
                sph_t_sub = tlvl["sphericity"][tlvl["src_idx"]] if "sphericity" in tlvl else None
                bwd = _gicp_accumulate_side(
                    pt_sub, Ct_sub, slvl["points"], slvl["covariances"],
                    slvl["tree"], slvl["is_ground"],
                    R.T, np.zeros(3), corr_m, huber_m, eps, vert_cap, False,
                    sphericity_src=sph_t_sub,
                    sphericity_tgt=slvl.get("sphericity"),
                    canopy_sphericity_sigma=sph_sigma,
                    canopy_sphericity_min_weight=sph_min_w,
                )
                if bwd is not None:
                    H_inv, g_inv, wsum_inv, pairs_inv = bwd
                    # Normalize weight balance between forward and backward sides
                    scale = wsum / max(wsum_inv, 1e-9)
                    H = H + scale * (R @ H_inv @ R.T)
                    g = g - scale * (R @ g_inv)
                    last_pairs += pairs_inv

            if not allow_small_translation:
                H_damped = H + 1e-2 * np.eye(3)
                dw = -np.linalg.solve(H_damped, g)
                ang = float(np.linalg.norm(dw))
                if ang > max_step_rad:
                    dw *= max_step_rad / ang
                R = Rotation.from_rotvec(dw).as_matrix() @ R
                if ang < conv_rad:
                    lvl_conv = True
                    break
            else:
                # Weak Gaussian zero-translation prior scaled to ~0.2% of point count so
                # genuine cm-level tripod lever arm can move within t_bound without yaw drift.
                lam_t = max(10.0, wsum * 0.002) / (t_sigma ** 2)
                H_damped = H.copy()
                H_damped[:3, :3] += 1e-2 * np.eye(3)
                H_damped[3:, 3:] += lam_t * np.eye(3)
                g_damped = g.copy()
                g_damped[3:] += lam_t * t
                dx = -np.linalg.solve(H_damped, g_damped)
                dw, dt = dx[:3], dx[3:]
                ang = float(np.linalg.norm(dw))
                if ang > max_step_rad:
                    dw *= max_step_rad / ang
                R = Rotation.from_rotvec(dw).as_matrix() @ R
                t = t + dt
                tn = float(np.linalg.norm(t))
                if tn > t_bound:
                    t *= t_bound / tn
                if ang < conv_rad and float(np.linalg.norm(dt)) < 1e-4:
                    lvl_conv = True
                    break
        converged = lvl_conv
        level_history.append({
            "voxel_m": slvl["voxel_m"],
            "correspondence_m": corr_m,
            "iterations": lvl_iters,
            "converged": lvl_conv,
            "correspondences": int(last_pairs),
        })

    moved_eval = src_pyr["eval_points"] @ R.T + t
    qcfg = cfg["quality_gates"]
    ov = evaluate_overlap(
        moved_eval,
        tgt_pyr["eval_points"],
        max_overlap_m=float(rcfg["overlap_eval_max_m"]),
        threshold_m=float(qcfg["consistency_threshold_m"]),
        secondary_thresholds_m=tuple(float(x) for x in qcfg["secondary_thresholds_m"]),
        tree_b=tgt_pyr["eval_tree"],
    )
    euler_zyx = Rotation.from_matrix(R).as_euler("ZYX", degrees=True)
    return {
        "rotation": R,
        "translation": t,
        "translation_norm_m": float(np.linalg.norm(t)),
        "angle_deg": float(rotation_angle_deg(R)),
        "dyaw_deg": float(euler_zyx[0]),
        "dpitch_deg": float(euler_zyx[1]),
        "droll_deg": float(euler_zyx[2]),
        "coarse_yaw_deg": float(coarse_yaw),
        "iterations": int(total_iters),
        "converged": bool(converged),
        "levels": level_history,
        "overlap": ov,
    }


def optimize_rotation_graph(
    n_nodes: int,
    anchor_index: int,
    edges: list[dict],
    cfg: dict,
    *,
    enable_lever_arm: bool | None = None,
) -> dict:
    """Joint SO(3) (or optional tripod gimbal eccentric lever-arm) pose-graph optimization.

    Each edge dict has ``i``, ``j``, ``rotation`` (mapping node ``i`` into node
    ``j``'s initial frame: ``R_j^T @ R_i == R_meas``), ``weight``, ``accepted``,
    and optionally ``translation`` (from near-zero SE(3) pairwise GICP) used
    only when tripod gimbal lever-arm coupling is enabled.
    """
    if n_nodes < 2 or not (0 <= anchor_index < n_nodes):
        raise ValueError("invalid graph node count or anchor index")
    rcfg = cfg["registration"]
    gcfg = rcfg["graph"]
    arm_cfg = rcfg.get("gimbal_lever_arm") or {}
    use_lever_arm = bool(arm_cfg.get("enabled", False)) if enable_lever_arm is None else bool(enable_lever_arm)
    arm_prior_sigma = float(arm_cfg.get("prior_sigma_m", 0.03))
    arm_max_radius = float(arm_cfg.get("max_radius_m", 0.12))
    active = [e for e in edges if e.get("accepted")]
    free_ids = [idx for idx in range(n_nodes) if idx != anchor_index]
    if not active:
        return {
            "accepted": False,
            "reason": "no_accepted_edges",
            "rotations": [np.eye(3) for _ in range(n_nodes)],
            "translations": [np.zeros(3) for _ in range(n_nodes)],
            "lever_arm_enabled": use_lever_arm,
            "lever_arm_m": [0.0, 0.0, 0.0],
            "lever_arm_norm_m": 0.0,
            "edge_residuals_deg": [],
        }

    # Check graph connectivity
    adj = {i: set() for i in range(n_nodes)}
    for e in active:
        adj[e["i"]].add(e["j"])
        adj[e["j"]].add(e["i"])
    seen = set()
    stack = [anchor_index]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj[cur] - seen)
    connected = len(seen) == n_nodes

    prior_sigma = math.radians(float(gcfg["imu_weak_prior_sigma_deg"]))
    prior_w = float(gcfg["imu_weak_prior_weight"])
    n_rot_params = 3 * len(free_ids)
    has_trans_edges = use_lever_arm and any(e.get("translation") is not None for e in active)

    def residual(x):
        R_map = {anchor_index: np.eye(3)}
        for k, sid in enumerate(free_ids):
            R_map[sid] = Rotation.from_rotvec(x[3 * k : 3 * k + 3]).as_matrix()
        r_arm = x[n_rot_params : n_rot_params + 3] if has_trans_edges else None
        chunks = []
        for e in active:
            R_pred = R_map[e["j"]].T @ R_map[e["i"]]
            err = Rotation.from_matrix(e["rotation"].T @ R_pred).as_rotvec()
            chunks.append(err * float(e["weight"]))
            if r_arm is not None and e.get("translation") is not None:
                # Rigid gimbal pivot model: p_world = R_k (p_k - r_arm) + p_pivot
                # => p_j = R_j^T R_i p_i + (I - R_j^T R_i) r_arm
                t_meas = np.asarray(e["translation"], dtype=np.float64).reshape(3)
                t_pred = (np.eye(3) - R_pred) @ r_arm
                chunks.append(((t_pred - t_meas) / max(arm_prior_sigma, 1e-3)) * float(e["weight"]))
        if prior_w > 0:
            chunks.append((x[:n_rot_params] / prior_sigma) * prior_w)
        if r_arm is not None:
            chunks.append((r_arm / max(arm_prior_sigma, 1e-3)) * 0.05)
        return np.concatenate(chunks)

    if has_trans_edges:
        x0 = np.zeros(n_rot_params + 3, dtype=np.float64)
        lb = np.concatenate([np.full(n_rot_params, -np.inf), np.full(3, -arm_max_radius)])
        ub = np.concatenate([np.full(n_rot_params, np.inf), np.full(3, arm_max_radius)])
        sol = least_squares(residual, x0, bounds=(lb, ub), method="trf", loss="soft_l1")
        r_arm_opt = sol.x[n_rot_params : n_rot_params + 3].copy()
        arm_norm = float(np.linalg.norm(r_arm_opt))
        if arm_norm > arm_max_radius and arm_norm > 1e-12:
            r_arm_opt *= arm_max_radius / arm_norm
            arm_norm = arm_max_radius
    else:
        sol = least_squares(residual, np.zeros(n_rot_params), method="trf", loss="soft_l1")
        r_arm_opt = np.zeros(3, dtype=np.float64)
        arm_norm = 0.0

    R_opt = [np.eye(3) for _ in range(n_nodes)]
    for k, sid in enumerate(free_ids):
        R_opt[sid] = Rotation.from_rotvec(sol.x[3 * k : 3 * k + 3]).as_matrix()
    # Anchor frame translation offset due to shared lever arm: t_k = (I - R_k) r_arm (so anchor has t=0)
    t_opt = [(np.eye(3) - R_opt[idx]) @ r_arm_opt for idx in range(n_nodes)]

    edge_residuals = []
    for e in active:
        R_pred = R_opt[e["j"]].T @ R_opt[e["i"]]
        err_before = float(rotation_angle_deg(e["rotation"].T))
        err_after = float(rotation_angle_deg(e["rotation"].T @ R_pred))
        rec_e = {
            "i": int(e["i"]),
            "j": int(e["j"]),
            "hop": int(e["j"] - e["i"]),
            "weight": float(e["weight"]),
            "residual_before_deg": err_before,
            "residual_after_deg": err_after,
        }
        if has_trans_edges and e.get("translation") is not None:
            t_meas = np.asarray(e["translation"], dtype=np.float64).reshape(3)
            t_pred = (np.eye(3) - R_pred) @ r_arm_opt
            rec_e["translation_residual_m"] = float(np.linalg.norm(t_pred - t_meas))
        edge_residuals.append(rec_e)

    return {
        "accepted": bool(sol.success and connected),
        "connected": bool(connected),
        "active_edges": int(len(active)),
        "solver_success": bool(sol.success),
        "cost": float(sol.cost),
        "rotations": R_opt,
        "translations": t_opt,
        "lever_arm_enabled": bool(has_trans_edges),
        "lever_arm_m": [round(float(v), 5) for v in r_arm_opt],
        "lever_arm_norm_m": round(float(arm_norm), 5),
        "edge_residuals_deg": edge_residuals,
    }


def compute_cycle_closures(
    n_nodes: int,
    pair_rotations: dict[tuple[int, int], np.ndarray],
) -> list[dict]:
    """Compute 3-cycle (i->i+1->i+2->i) and 4-cycle closures on raw pairwise edges."""
    cycles = []
    for i in range(n_nodes - 2):
        keys = ((i, i + 1), (i + 1, i + 2), (i, i + 2))
        if all(k in pair_rotations for k in keys):
            R_err = pair_rotations[(i + 1, i + 2)] @ pair_rotations[(i, i + 1)] @ pair_rotations[(i, i + 2)].T
            eul = Rotation.from_matrix(R_err).as_euler("ZYX", degrees=True)
            cycles.append({
                "kind": "3-cycle",
                "nodes": [i, i + 1, i + 2],
                "closure_deg": float(rotation_angle_deg(R_err)),
                "dyaw_deg": float(eul[0]),
                "dpitch_deg": float(eul[1]),
                "droll_deg": float(eul[2]),
            })
    for i in range(n_nodes - 3):
        keys = ((i, i + 1), (i + 1, i + 2), (i + 2, i + 3), (i, i + 3))
        if all(k in pair_rotations for k in keys):
            R_chain = pair_rotations[(i + 2, i + 3)] @ pair_rotations[(i + 1, i + 2)] @ pair_rotations[(i, i + 1)]
            R_err = R_chain @ pair_rotations[(i, i + 3)].T
            eul = Rotation.from_matrix(R_err).as_euler("ZYX", degrees=True)
            cycles.append({
                "kind": "4-cycle",
                "nodes": [i, i + 1, i + 2, i + 3],
                "closure_deg": float(rotation_angle_deg(R_err)),
                "dyaw_deg": float(eul[0]),
                "dpitch_deg": float(eul[1]),
                "droll_deg": float(eul[2]),
            })
    return cycles


def quantify_double_layer(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    max_overlap_m: float = 2.0,
    normal_k: int = 16,
    sample_budget: int = 40_000,
) -> dict:
    """Quantify ghosting / double-layer separation in the overlap of two headings.

    Separately measures signed surface-normal offsets on ground (|nz| >= 0.85)
    and vertical/non-ground structures (|nz| < 0.75).
    """
    pa = _deterministic_subsample(_as_finite_xyz(pts_a, "pts_a"), sample_budget)
    pb = _deterministic_subsample(_as_finite_xyz(pts_b, "pts_b"), sample_budget)
    tb = cKDTree(pb)
    da, idx = tb.query(pa, k=1, workers=-1)
    use = da < max_overlap_m
    if int(use.sum()) < 50:
        return {"status": "INSUFFICIENT_OVERLAP", "overlap_points": int(use.sum())}

    matched_b_unique = np.unique(idx[use])
    k = min(normal_k, len(pb))
    _, nn = tb.query(pb[matched_b_unique], k=k, workers=-1)
    nb = pb[nn]
    d = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", d, d) / float(k)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals_sub = eigvecs[:, :, 0]
    planarity_sub = (eigvals[:, 1] - eigvals[:, 0]) / np.maximum(eigvals[:, 2], 1e-9)

    remap = np.full(len(pb), -1, dtype=np.int64)
    remap[matched_b_unique] = np.arange(len(matched_b_unique), dtype=np.int64)
    local_idx = remap[idx[use]]
    normals = normals_sub[local_idx]
    planarity = planarity_sub[local_idx]
    signed = np.einsum("ij,ij->i", pa[use] - pb[idx[use]], normals)
    abs_n = np.abs(signed)

    def _band(mask):
        n = int(mask.sum())
        if n < 20:
            return {"count": n, "status": "INSUFFICIENT_POINTS"}
        s = signed[mask]
        a = abs_n[mask]
        p05, p95 = np.percentile(s, [5, 95])
        return {
            "count": n,
            "status": "EVALUATED",
            "abs_normal_p50_m": float(np.percentile(a, 50)),
            "abs_normal_p95_m": float(np.percentile(a, 95)),
            "signed_thickness_p95_p05_m": float(p95 - p05),
            "gt_0_30m_fraction": float((a > 0.30).mean()),
            "gt_0_50m_fraction": float((a > 0.50).mean()),
        }

    planar = planarity > 0.25
    ground_m = planar & (np.abs(normals[:, 2]) >= 0.85)
    vertical_m = planar & (np.abs(normals[:, 2]) < 0.75)
    return {
        "status": "EVALUATED",
        "overlap_points": int(use.sum()),
        "planar_points": int(planar.sum()),
        "ground_layer": _band(ground_m),
        "vertical_layer": _band(vertical_m),
    }


def classify_playground_structures_semantic(
    xyz_leveled: np.ndarray,
    intensity: np.ndarray,
    *,
    model_path: Path | str | None = None,
    patch_cell_m: float = 1.6,
    min_patch_points: int = 8,
    unknown_conf_threshold: float = 0.45,
    unknown_max_entropy: float = 0.78,
    sensor_origin_xy: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Site-independent Stage A strong-semantic static classification (ZERO hardcoded site boxes).

    Uses range-normalized radiometry + SE(2)-invariant 30-D multi-scale patch features
    + pure-NumPy GBDT (`static_gbdt_v1.npz`) with explicit UNKNOWN rejection (`class_id=255`).
    Strictly invariant to arbitrary horizontal translations and yaw rotations around +Z.
    """
    import time as _time
    from .radiometry import (
        RADIOMETRY_STATUS_DEFAULT,
        RadiometricModel,
        RadiometryConfig,
        fit_radiometric_model,
        normalize_intensity,
    )
    from .semantics import (
        DEFAULT_MODELS_DIR,
        PureNumpyGBDT,
        STATIC_CLASS_NAMES,
        UNKNOWN_CLASS_ID,
        extract_static_patch_features_30d,
    )

    t0 = _time.perf_counter()
    pts = _as_finite_xyz(xyz_leveled, "xyz_leveled")
    inten = np.asarray(intensity, dtype=np.float32).reshape(-1)
    if len(inten) != len(pts):
        raise ValueError("intensity length must match xyz_leveled")

    mpath = Path(model_path) if model_path is not None else (DEFAULT_MODELS_DIR / "static_gbdt_v1.npz")
    if not mpath.is_file():
        raise FileNotFoundError(f"Stage A static GBDT model not found at {mpath}")
    model = PureNumpyGBDT.load(mpath)

    # Fit range-normalized radiometry purely from mid/far ground-band geometry
    # (`fit_min_range_m=32.0` avoids near-field apron/track material bias on NA70).
    # If `sensor_origin_xy` is supplied (e.g., after an SE(2) map+station frame
    # transform), evaluate true sensor ranges relative to `sensor_origin_xy`.
    # If the cloud is in an arbitrary shifted world CRS without a known sensor
    # origin (`p01(r_h) > 65 m`), avoid fabricating a bogus distance decay and
    # keep intensity on its native [0, 255] scale (`gamma=0`).
    rad_cfg = RadiometryConfig(fit_min_range_m=32.0)
    if sensor_origin_xy is not None:
        pts_rad = pts.copy()
        pts_rad[:, 0] -= float(sensor_origin_xy[0])
        pts_rad[:, 1] -= float(sensor_origin_xy[1])
        rad_model = fit_radiometric_model(
            pts_rad,
            inten,
            ground_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            ground_offset_m=0.0,
            cfg=rad_cfg,
        )
        i_norm, _ = normalize_intensity(pts_rad, inten, rad_model)
    else:
        r_h_raw = np.linalg.norm(pts[:, :2], axis=1)
        if float(np.percentile(r_h_raw, 1)) > 65.0:
            rad_model = RadiometricModel(
                status=RADIOMETRY_STATUS_DEFAULT,
                gamma=0.0,
                r_ref_m=rad_cfg.r_ref_m,
                cos_min=rad_cfg.cos_min,
                reason="unknown_sensor_origin_shifted_crs",
            )
            i_norm, _ = normalize_intensity(pts, inten, rad_model)
        else:
            rad_model = fit_radiometric_model(
                pts,
                inten,
                ground_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                ground_offset_m=0.0,
                cfg=rad_cfg,
            )
            i_norm, _ = normalize_intensity(pts, inten, rad_model)

    X_patch, centroids, patch_indices = extract_static_patch_features_30d(
        pts,
        i_norm,
        patch_cell_m=patch_cell_m,
        min_patch_points=min_patch_points,
    )
    cls = np.full(len(pts), 255, dtype=np.uint8)  # 255 = UNKNOWN
    patch_confs = np.zeros(len(patch_indices), dtype=np.float64)
    patch_cls = np.full(len(patch_indices), 255, dtype=np.uint8)
    unknown_patches = 0

    t_inf0 = _time.perf_counter()
    if len(X_patch) > 0:
        preds = model.predict_with_unknown(
            X_patch,
            unknown_conf_threshold=unknown_conf_threshold,
            unknown_max_entropy=unknown_max_entropy,
        )
        assigned = np.zeros(len(pts), dtype=bool)
        for i, (pidx, pred) in enumerate(zip(patch_indices, preds)):
            cid = 255 if pred.class_id == UNKNOWN_CLASS_ID else int(pred.class_id)
            patch_cls[i] = np.uint8(cid)
            patch_confs[i] = float(pred.confidence)
            cls[pidx] = np.uint8(cid)
            assigned[pidx] = True
            if cid == 255:
                unknown_patches += 1
        # Assign sparse unpatched outlier points to their nearest patch centroid (SE(2) invariant)
        unassigned = np.flatnonzero(~assigned)
        if unassigned.size > 0 and len(centroids) > 0:
            ptree = cKDTree(centroids)
            _, nn = ptree.query(pts[unassigned], k=1)
            cls[unassigned] = patch_cls[nn]
    infer_ms = (_time.perf_counter() - t_inf0) * 1000.0
    total_ms = (_time.perf_counter() - t0) * 1000.0

    class_counts = {
        name: {
            "class_id": cid,
            "points": int(np.count_nonzero(cls == cid)),
            "fraction": round(float(np.mean(cls == cid)), 5),
        }
        for cid, name in enumerate(STATIC_CLASS_NAMES)
    }
    unk_pts = int(np.count_nonzero(cls == 255))
    class_counts["UNKNOWN"] = {
        "class_id": 255,
        "points": unk_pts,
        "fraction": round(float(unk_pts / max(len(pts), 1)), 5),
    }
    summary = {
        "semantics_status": "PSEUDO_LABELED_STAGE_A_GBDT_SITE_INDEPENDENT",
        "human_review_status": "NOT_EVALUATED",
        "site_independent_se2_invariant": True,
        "model_path": str(mpath),
        "radiometry_gamma": round(float(rad_model.gamma), 4),
        "n_patches": int(len(patch_indices)),
        "unknown_patches": int(unknown_patches),
        "mean_patch_confidence": round(float(patch_confs.mean()), 4) if len(patch_confs) else 0.0,
        "gbdt_inference_ms": round(float(infer_ms), 3),
        "total_elapsed_ms": round(float(total_ms), 2),
        "class_counts": class_counts,
    }
    return cls, summary


def classify_playground_structures(
    xyz_leveled: np.ndarray,
    intensity: np.ndarray,
    cfg: dict,
    *,
    mode: str = "legacy",
    semantic_model_path: Path | str | None = None,
) -> tuple[np.ndarray, dict]:
    """Classify merged playground cloud into structure candidates (`legacy` or site-independent `semantic`)."""
    if mode == "semantic":
        return classify_playground_structures_semantic(
            xyz_leveled,
            intensity,
            model_path=semantic_model_path,
        )
    if mode != "legacy":
        raise ValueError(f"Unsupported classification mode {mode!r}; expected 'legacy' or 'semantic'")
    pts = _as_finite_xyz(xyz_leveled, "xyz_leveled")
    inten = np.asarray(intensity, dtype=np.float64).reshape(-1)
    if len(inten) != len(pts):
        raise ValueError("intensity length must match xyz_leveled")
    mcfg = cfg["modeling"]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r_h = np.linalg.norm(pts[:, :2], axis=1)

    cls = np.full(len(pts), 5, dtype=np.uint8)  # default: far_facade_tall_candidate

    # Ground surface [ground_z_min_m, ground_z_max_m]
    is_ground = (z >= float(mcfg["ground_z_min_m"])) & (z <= float(mcfg["ground_z_max_m"]))
    cx, cy = (float(v) for v in mcfg["pitch_center_xy_m"])
    pyaw = math.radians(float(mcfg["pitch_yaw_deg"]))
    cp, sp = math.cos(pyaw), math.sin(pyaw)
    dx, dy = x - cx, y - cy
    u_short = dx * cp + dy * sp
    v_long = -dx * sp + dy * cp
    in_infield_box = (
        (np.abs(u_short) <= float(mcfg["infield_half_width_m"]))
        & (np.abs(v_long) <= float(mcfg["infield_half_length_m"]))
    )
    track_thr = float(mcfg["track_intensity_threshold"])
    is_infield = is_ground & in_infield_box & (inten < track_thr)
    is_track = is_ground & (~is_infield)
    cls[is_infield] = 0
    cls[is_track] = 1

    # Near grandstand / overhead canopy
    is_near_stand = (~is_ground) & (r_h < float(mcfg["near_stand_max_range_m"])) & (z > float(mcfg["ground_z_max_m"]))
    cls[is_near_stand] = 4

    # Inside playground mid-range low structures (football goal candidates & inner fixtures)
    pg_max_r = float(mcfg["playground_max_range_m"])
    in_goal_zone = (
        (~is_ground)
        & (~is_near_stand)
        & in_infield_box
        & (z >= float(mcfg["goal_z_min_m"]))
        & (z <= float(mcfg["goal_z_max_m"]))
    )
    cls[in_goal_zone] = 2

    # Perimeter fence / guardrail around the track
    is_fence = (
        (~is_ground)
        & (~is_near_stand)
        & (~in_goal_zone)
        & (r_h <= pg_max_r)
        & (z > float(mcfg["ground_z_max_m"]))
        & (z <= float(mcfg["fence_z_max_m"]))
    )
    cls[is_fence] = 3

    # Mid-height stands / bleachers / floodlight lower poles inside playground perimeter
    is_outer_stand = (
        (~is_ground)
        & (~is_near_stand)
        & (~in_goal_zone)
        & (~is_fence)
        & (r_h < float(mcfg["facade_min_range_m"]))
        & (z > float(mcfg["fence_z_max_m"]))
        & (z < float(mcfg["facade_min_height_m"]))
    )
    cls[is_outer_stand] = 4

    # Detect distinct compact clusters inside class 2 (football goal candidates) using 1.5 m grid CC
    goal_clusters = []
    g_pts = pts[cls == 2]
    if len(g_pts) >= 40:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        sel, _, _ = voxel_downsample(g_pts, 0.35)
        gp = g_pts[sel]
        pairs = cKDTree(gp).query_pairs(r=1.5, output_type="ndarray")
        if len(pairs):
            adj = csr_matrix(
                (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                shape=(len(gp), len(gp)),
            )
            n_comp, labels = connected_components(adj, directed=False)
            for cid in range(n_comp):
                cm = labels == cid
                if int(cm.sum()) < 25:
                    continue
                cp = gp[cm]
                lo = cp.min(axis=0)
                hi = cp.max(axis=0)
                ext = hi - lo
                horiz_span = float(max(ext[0], ext[1]))
                if 2.0 <= horiz_span <= 14.0 and 1.2 <= float(hi[2]) <= 3.1:
                    goal_clusters.append({
                        "voxel_count": int(cm.sum()),
                        "centroid_m": cp.mean(axis=0).round(3).tolist(),
                        "bounds_min_m": lo.round(3).tolist(),
                        "bounds_max_m": hi.round(3).tolist(),
                        "extent_m": ext.round(3).tolist(),
                        "horizontal_span_m": round(horiz_span, 3),
                        "top_height_m": round(float(hi[2]), 3),
                        "label": "UNREVIEWED_GOAL_FRAME_CANDIDATE",
                    })
            goal_clusters.sort(key=lambda item: -item["voxel_count"])

    # Compute 2m ground DEM flatness statistics
    grid_m = float(mcfg["ground_grid_m"])
    ground_pts = pts[is_ground]
    dem_summary = {"status": "INSUFFICIENT_GROUND"}
    if len(ground_pts) >= 100:
        gx = np.floor(ground_pts[:, 0] / grid_m).astype(np.int64)
        gy = np.floor(ground_pts[:, 1] / grid_m).astype(np.int64)
        gkey = (gx + 10_000) * 100_000 + (gy + 10_000)
        gord = np.argsort(gkey)
        gs = gkey[gord]
        gz_s = ground_pts[gord, 2]
        gsp = np.flatnonzero(np.diff(gs) != 0) + 1
        gst = np.r_[0, gsp]
        gen = np.r_[gsp, len(gs)]
        gcnt = gen - gst
        valid_cells = gcnt >= 3
        if valid_cells.any():
            cell_z = np.add.reduceat(gz_s, gst)[valid_cells] / gcnt[valid_cells]
            dem_summary = {
                "status": "EVALUATED",
                "grid_size_m": grid_m,
                "covered_cells": int(valid_cells.sum()),
                "covered_area_m2": float(valid_cells.sum() * grid_m * grid_m),
                "cell_mean_z_p05_m": float(np.percentile(cell_z, 5)),
                "cell_mean_z_p50_m": float(np.percentile(cell_z, 50)),
                "cell_mean_z_p95_m": float(np.percentile(cell_z, 95)),
                "cell_mean_z_std_m": float(np.std(cell_z)),
            }

    # Find top vertical facade planar ROIs for map_quality.plane_evaluation
    facade_planes = []
    tall_pts = pts[(z >= 3.0) & (z <= 45.0) & (r_h >= 25.0)]
    if len(tall_pts) >= 500:
        sel, _, _ = voxel_downsample(tall_pts, 0.50)
        tp = tall_pts[sel]
        tx = np.floor(tp[:, 0] / 15.0).astype(np.int64)
        ty = np.floor(tp[:, 1] / 15.0).astype(np.int64)
        tkey = (tx + 1000) * 10_000 + (ty + 1000)
        uniq, inv, cnts = np.unique(tkey, return_inverse=True, return_counts=True)
        for uidx in np.argsort(-cnts):
            if cnts[uidx] < 120 or len(facade_planes) >= 4:
                continue
            tile_pts = tp[inv == uidx]
            try:
                fit = ransac_plane(tile_pts, threshold_m=0.25, iterations=120, seed=42 + int(uidx))
            except ValueError:
                continue
            n = np.asarray(fit["normal"], dtype=np.float64)
            if abs(n[2]) > 0.25 or fit["inlier_ratio"] < 0.45:
                continue
            inl_pts = tile_pts[fit["mask"]]
            lo = inl_pts.min(axis=0) - 0.5
            hi = inl_pts.max(axis=0) + 0.5
            facade_planes.append({
                "name": f"vertical_facade_candidate_{len(facade_planes) + 1}",
                "point": np.asarray(fit["centroid"], dtype=np.float64).tolist(),
                "normal": n.tolist(),
                "bounds": {"minimum": lo.tolist(), "maximum": hi.tolist()},
                "fit_inlier_ratio": float(fit["inlier_ratio"]),
                "range_median_m": float(np.median(np.linalg.norm(inl_pts[:, :2], axis=1))),
            })

    class_counts = {
        name: {
            "class_id": cid,
            "points": int((cls == cid).sum()),
            "fraction": float((cls == cid).mean()),
        }
        for cid, name in enumerate(STRUCTURE_CLASS_NAMES)
    }
    summary = {
        "semantics_status": "GEOMETRIC_AND_INTENSITY_CANDIDATES_NOT_SURVEYED_TRUTH",
        "class_counts": class_counts,
        "ground_dem": dem_summary,
        "goal_candidates": goal_clusters[:6],
        "facade_plane_candidates": facade_planes,
    }
    return cls, summary


def evaluate_session_quality_gates(
    session_records: list[dict],
    adjacent_pairs: list[dict],
    cycles: list[dict],
    cfg: dict,
) -> tuple[list[dict], list[dict]]:
    """Classify each adjacent edge and each heading as PASS or DEGRADED.

    An interior heading is only marked DEGRADED when its own intrinsic health
    (gravity residual / static voxel support) fails, or when ALL incident
    adjacent edges / 3-cycles fail — avoiding false blame on a healthy interior
    heading solely because a degraded endpoint connects to it.
    """
    qcfg = cfg["quality_gates"]
    edge_results = []
    for p in adjacent_pairs:
        reasons = []
        ov = p["overlap_after"]
        if not ov.get("valid"):
            reasons.append("invalid_overlap")
            p50 = p95 = float("inf")
            w030 = 0.0
        else:
            p50 = float(ov["p50_m"])
            p95 = float(ov["p95_m"])
            w030 = float(ov.get("within_0.30m", 0.0))
            if p50 > float(qcfg["max_adjacent_p50_m"]):
                reasons.append(f"p50_{p50:.3f}m_gt_{qcfg['max_adjacent_p50_m']:.2f}m")
            if p95 > float(qcfg["max_adjacent_p95_m"]):
                reasons.append(f"p95_{p95:.3f}m_gt_{qcfg['max_adjacent_p95_m']:.2f}m")
            if w030 < float(qcfg["min_within_0_30_m"]):
                reasons.append(f"within_0_30m_{w030:.3f}_lt_{qcfg['min_within_0_30_m']:.2f}")
        bidir = float(p["bidir_deg"])
        if bidir > float(qcfg["max_bidir_deg"]):
            reasons.append(f"bidir_{bidir:.3f}deg_gt_{qcfg['max_bidir_deg']:.2f}deg")
        edge_results.append({
            "i": int(p["i"]),
            "j": int(p["j"]),
            "pair_label": p["pair_label"],
            "status": "PASS" if not reasons else "DEGRADED",
            "reasons": reasons or ["all_edge_gates_passed"],
            "p50_m": round(p50, 4) if math.isfinite(p50) else None,
            "p95_m": round(p95, 4) if math.isfinite(p95) else None,
            "within_0_30m": round(w030, 4),
            "bidir_deg": round(bidir, 4),
        })

    results = []
    for idx, rec in enumerate(session_records):
        reasons = []
        incident_edges = [e for e in edge_results if e["i"] == idx or e["j"] == idx]
        degraded_edges = [e for e in incident_edges if e["status"] != "PASS"]
        passing_edges = [e for e in incident_edges if e["status"] == "PASS"]
        valid_p50s = [e["p50_m"] for e in incident_edges if e["p50_m"] is not None]
        valid_p95s = [e["p95_m"] for e in incident_edges if e["p95_m"] is not None]
        best_p50 = min(valid_p50s) if valid_p50s else None
        worst_p50 = max(valid_p50s) if valid_p50s else None
        best_p95 = min(valid_p95s) if valid_p95s else None
        worst_p95 = max(valid_p95s) if valid_p95s else None
        max_w030 = max((e["within_0_30m"] for e in incident_edges), default=0.0)
        min_w030 = min((e["within_0_30m"] for e in incident_edges), default=0.0)
        min_bidir = min((e["bidir_deg"] for e in incident_edges), default=0.0)
        max_bidir = max((e["bidir_deg"] for e in incident_edges), default=0.0)

        if incident_edges and not passing_edges:
            # Every adjacent edge of this heading failed (for endpoints: its sole edge;
            # for interior nodes: both left and right adjacent edges).
            for e in degraded_edges:
                reasons.append(f"edge_{e['pair_label']}:{'+'.join(e['reasons'])}")

        node_cycles = [c for c in cycles if c["kind"] == "3-cycle" and idx in c["nodes"]]
        if node_cycles:
            min_cycle = min(float(c["closure_deg"]) for c in node_cycles)
            max_cycle = max(float(c["closure_deg"]) for c in node_cycles)
            if min_cycle > float(qcfg["max_cycle_closure_deg"]):
                reasons.append(
                    f"all_incident_3cycles_exceed_{qcfg['max_cycle_closure_deg']:.2f}deg(min={min_cycle:.3f}deg)"
                )
        else:
            min_cycle = max_cycle = None

        grav = float(rec["gravity_residual_deg"])
        if grav > float(qcfg["max_gravity_residual_deg"]):
            reasons.append(f"gravity_residual_{grav:.3f}deg_exceeds_{qcfg['max_gravity_residual_deg']:.2f}deg")
        if int(rec["static_voxels"]) < int(qcfg["min_static_voxels"]):
            reasons.append(f"static_voxels_{rec['static_voxels']}_below_{qcfg['min_static_voxels']}")

        status = "PASS" if not reasons else "DEGRADED"
        notes = []
        if status == "PASS" and degraded_edges:
            notes.append(
                "boundary_edge_degraded_via_neighbor:" + ",".join(e["pair_label"] for e in degraded_edges)
            )
        results.append({
            "index": idx,
            "label": rec["label"],
            "session_id": rec["session_id"],
            "status": status,
            "reasons": reasons or ["all_internal_consistency_gates_passed"],
            "notes": notes,
            "best_adjacent_p50_m": round(best_p50, 4) if best_p50 is not None else None,
            "worst_adjacent_p50_m": round(worst_p50, 4) if worst_p50 is not None else None,
            "best_adjacent_p95_m": round(best_p95, 4) if best_p95 is not None else None,
            "worst_adjacent_p95_m": round(worst_p95, 4) if worst_p95 is not None else None,
            "max_within_0_30m": round(max_w030, 4),
            "min_within_0_30m": round(min_w030, 4),
            "min_bidir_deg": round(min_bidir, 4),
            "max_bidir_deg": round(max_bidir, 4),
            "min_incident_3cycle_deg": round(min_cycle, 4) if min_cycle is not None else None,
            "max_incident_3cycle_deg": round(max_cycle, 4) if max_cycle is not None else None,
            "gravity_residual_deg": round(grav, 4),
            "static_voxels": int(rec["static_voxels"]),
        })
    return results, edge_results


def write_merged_ply(
    path: Path,
    points: np.ndarray,
    intensity: np.ndarray,
    session_index: np.ndarray,
    frame_index: np.ndarray,
    observations: np.ndarray,
    structure_class: np.ndarray,
    *,
    comment: str = "NA70 seven-heading fixed-station static map (REAL_PCAP_DIAGNOSTIC, accuracy NOT_EVALUATED)",
) -> int:
    """Write binary little-endian PLY compatible with na70_core.map_quality.load_ply."""
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    record = np.empty(
        n,
        dtype=np.dtype([
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "u1"),
            ("session_index", "u1"),
            ("frame_index", "<i4"),
            ("observations", "<u4"),
            ("structure_class", "u1"),
        ]),
    )
    record["x"] = pts[:, 0]
    record["y"] = pts[:, 1]
    record["z"] = pts[:, 2]
    record["intensity"] = np.clip(np.rint(intensity), 0, 255).astype(np.uint8)
    record["session_index"] = np.asarray(session_index, dtype=np.uint8)
    record["frame_index"] = np.asarray(frame_index, dtype=np.int32)
    record["observations"] = np.asarray(observations, dtype=np.uint32)
    record["structure_class"] = np.asarray(structure_class, dtype=np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar intensity\n"
        "property uchar session_index\n"
        "property int frame_index\n"
        "property uint observations\n"
        "property uchar structure_class\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(record.tobytes())
    return n
