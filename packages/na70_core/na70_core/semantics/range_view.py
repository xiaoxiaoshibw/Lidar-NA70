"""Stage S4 / M4 pure-NumPy spherical range-view semantics base for NA70 (RK3588 NPU ready).

Provides strictly zero-PyTorch / zero-ROS2 runtime primitives:
  * ``RangeViewConfig``           - YAML-serializable 128x256x8 projection contract & SHA-256
  * ``CausalRangeViewProjector``  - Strictly causal 5-10 frame sliding-window spherical
                                    projection (35 deg x 70 deg NA70 FOV) + lossless reverse
                                    point index ``(px_v, px_u)`` unprojection
  * ``augment_copy_paste_thin_wire`` - Physically consistent Copy-Paste thin-wire augmentation
                                       over 30-280 m with Risley sparsity, sag, attenuation &
                                       z-buffer occlusion consistency
  * ``RangeViewSegmenter``        - Unified inference abstraction (deterministic pure-NumPy
                                    baseline + optional ``onnxruntime`` backend when installed)

Honest status contract:
  ``RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED``
  (PyTorch training, ONNX export, and RK3588 RKNN INT8 board inference stay strictly
  isolated in offline ``tools/`` scripts and remain ``NOT_EVALUATED`` on this host.)
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


RANGE_VIEW_SCHEMA_VERSION = "na70-range-view-v1"
RANGE_VIEW_CONTRACT_STATUS = "RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED"

RANGE_VIEW_CHANNEL_NAMES: tuple[str, ...] = (
    "range_norm",
    "x_norm",
    "y_norm",
    "z_rel",
    "intensity_norm",
    "log1p_hit_count",
    "mean_dt",
    "local_z_diff",
)

RANGE_VIEW_CLASS_NAMES: tuple[str, ...] = (
    "background_unknown",
    "thin_wire",
    "human_moving",
    "vertical_pole_tower",
    "terrain_ground",
    "canopy_clutter",
)
RANGE_VIEW_CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(RANGE_VIEW_CLASS_NAMES)}


@dataclass(frozen=True)
class RangeViewConfig:
    """Configuration for NA70 128x256x8 causal spherical range-view projection."""

    height: int = 128
    width: int = 256
    az_half_fov_deg: float = 35.0
    el_half_fov_deg: float = 17.5
    window_frames: int = 5
    min_range_m: float = 7.4
    max_range_m: float = 300.0
    z_rel_scale_m: float = 40.0
    intensity_scale: float = 255.0
    max_window_span_s: float = 1.5

    def __post_init__(self) -> None:
        if int(self.height) < 16 or int(self.width) < 32:
            raise ValueError("RangeViewConfig height must be >= 16 and width >= 32")
        if not (1.0 <= float(self.az_half_fov_deg) <= 180.0):
            raise ValueError("az_half_fov_deg must be in [1.0, 180.0]")
        if not (1.0 <= float(self.el_half_fov_deg) <= 89.0):
            raise ValueError("el_half_fov_deg must be in [1.0, 89.0]")
        if not (1 <= int(self.window_frames) <= 20):
            raise ValueError("window_frames must be in [1, 20]")
        if float(self.min_range_m) < 0.0 or float(self.max_range_m) <= float(self.min_range_m):
            raise ValueError("max_range_m must exceed min_range_m >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": RANGE_VIEW_SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RangeViewConfig":
        fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in dict(raw).items() if k in fields}
        return cls(**filtered)

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RangeViewProjection:
    """Output of strictly causal spherical range-view projection with lossless reverse indices."""

    tensor_hwc: np.ndarray  # (H, W, 8) float32
    valid_mask_hw: np.ndarray  # (H, W) bool
    px_v: np.ndarray  # (N_window,) int32, -1 if out of FOV/range
    px_u: np.ndarray  # (N_window,) int32, -1 if out of FOV/range
    in_fov_mask: np.ndarray  # (N_window,) bool
    latest_slice: slice  # slice into window arrays for the latest ingested frame
    frame_indices: tuple[int, ...]
    latest_time_s: float
    window_span_s: float
    channel_names: tuple[str, ...] = RANGE_VIEW_CHANNEL_NAMES
    contract_status: str = RANGE_VIEW_CONTRACT_STATUS

    @property
    def tensor_chw(self) -> np.ndarray:
        """NCHW-ready (8, H, W) contiguous float32 tensor."""
        return np.ascontiguousarray(np.transpose(self.tensor_hwc, (2, 0, 1)), dtype=np.float32)

    @property
    def latest_px_v(self) -> np.ndarray:
        return self.px_v[self.latest_slice]

    @property
    def latest_px_u(self) -> np.ndarray:
        return self.px_u[self.latest_slice]

    @property
    def latest_in_fov_mask(self) -> np.ndarray:
        return self.in_fov_mask[self.latest_slice]


@dataclass
class _RangeViewFrameSlice:
    frame_index: int
    timestamp_s: float
    xyz: np.ndarray  # (N, 3) float64
    intensity: np.ndarray  # (N,) float64
    point_times_s: np.ndarray  # (N,) float64


def _compute_local_z_diff_3x3(z_grid: np.ndarray, valid_hw: np.ndarray) -> np.ndarray:
    """Fast vectorized 3x3 valid-neighbor vertical relief ``z - mean_neighbors(z)``."""
    h, w = z_grid.shape
    z_pad = np.pad(np.where(valid_hw, z_grid, 0.0), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    m_pad = np.pad(valid_hw.astype(np.float32), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    z_sum = np.zeros((h, w), dtype=np.float32)
    m_sum = np.zeros((h, w), dtype=np.float32)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            if dv == 0 and du == 0:
                continue
            z_sum += z_pad[1 + dv : 1 + dv + h, 1 + du : 1 + du + w]
            m_sum += m_pad[1 + dv : 1 + dv + h, 1 + du : 1 + du + w]
    has_nb = valid_hw & (m_sum > 0.5)
    mean_nb = np.where(has_nb, z_sum / np.maximum(m_sum, 1.0), z_grid)
    return np.where(has_nb, z_grid - mean_nb, 0.0).astype(np.float32)


def project_points_to_range_view(
    points_xyz: np.ndarray,
    cfg: RangeViewConfig | None = None,
    *,
    intensity: np.ndarray | None = None,
    point_times_s: np.ndarray | None = None,
    latest_time_s: float = 0.0,
    latest_slice: slice | None = None,
    frame_indices: tuple[int, ...] = (0,),
    window_span_s: float = 0.0,
) -> RangeViewProjection:
    """Project 3D sensor-frame points into an ``(H, W, 8)`` spherical range image.

    Preserves exact per-point pixel coordinates ``(px_v, px_u)`` for lossless
    unprojection and applies deterministic closest-range z-buffering so thin
    foreground wires are never overwritten by distant background returns.
    """
    c = cfg or RangeViewConfig()
    h, w = int(c.height), int(c.width)
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return RangeViewProjection(
            tensor_hwc=np.zeros((h, w, 8), dtype=np.float32),
            valid_mask_hw=np.zeros((h, w), dtype=bool),
            px_v=np.empty((0,), dtype=np.int32),
            px_u=np.empty((0,), dtype=np.int32),
            in_fov_mask=np.empty((0,), dtype=bool),
            latest_slice=slice(0, 0),
            frame_indices=tuple(frame_indices),
            latest_time_s=float(latest_time_s),
            window_span_s=float(window_span_s),
        )

    xyz = pts[:, :3]
    n = len(xyz)
    if intensity is not None and len(intensity) == n:
        inten = np.asarray(intensity, dtype=np.float64).reshape(n)
    elif pts.shape[1] >= 4:
        inten = np.asarray(pts[:, 3], dtype=np.float64).reshape(n)
    else:
        inten = np.zeros(n, dtype=np.float64)
    inten = np.where(np.isfinite(inten), inten, 0.0)

    if point_times_s is not None and len(point_times_s) == n:
        pt_t = np.asarray(point_times_s, dtype=np.float64).reshape(n)
        dt_arr = np.minimum(0.0, pt_t - float(latest_time_s))
        dt_arr = np.where(np.isfinite(dt_arr), dt_arr, 0.0)
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    finite = np.isfinite(xyz).all(axis=1)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    r = np.sqrt(np.maximum(0.0, x * x + y * y + z * z))
    r_safe = np.maximum(r, 1e-6)
    az = np.arctan2(y, x)
    el = np.arcsin(np.clip(z / r_safe, -1.0, 1.0))

    az_lim = math.radians(float(c.az_half_fov_deg))
    el_lim = math.radians(float(c.el_half_fov_deg))
    in_fov = (
        finite
        & (x > 0.0)
        & (r >= float(c.min_range_m))
        & (r <= float(c.max_range_m))
        & (np.abs(az) <= az_lim)
        & (np.abs(el) <= el_lim)
    )

    px_v = np.full(n, -1, dtype=np.int32)
    px_u = np.full(n, -1, dtype=np.int32)
    tensor = np.zeros((h, w, 8), dtype=np.float32)
    valid_hw = np.zeros((h, w), dtype=bool)

    idx_in = np.flatnonzero(in_fov)
    if idx_in.size > 0:
        u_f = (az_lim - az[idx_in]) / (2.0 * az_lim) * float(w)
        v_f = (el_lim - el[idx_in]) / (2.0 * el_lim) * float(h)
        u_i = np.clip(np.floor(u_f).astype(np.int32), 0, w - 1)
        v_i = np.clip(np.floor(v_f).astype(np.int32), 0, h - 1)
        px_u[idx_in] = u_i
        px_v[idx_in] = v_i

        flat_px = v_i.astype(np.int64) * w + u_i.astype(np.int64)
        n_pix = h * w
        hit_counts = np.bincount(flat_px, minlength=n_pix)
        dt_sum = np.bincount(flat_px, weights=dt_arr[idx_in], minlength=n_pix)

        # Closest-return z-buffer: sort by (flat_px, r) and take first occurrence per pixel
        r_in = r[idx_in]
        ord_zr = np.lexsort((r_in, flat_px))
        s_px = flat_px[ord_zr]
        first_mask = np.empty(len(s_px), dtype=bool)
        first_mask[0] = True
        first_mask[1:] = s_px[1:] != s_px[:-1]
        win_loc = ord_zr[first_mask]
        win_pts = idx_in[win_loc]
        win_v = v_i[win_loc]
        win_u = u_i[win_loc]
        win_flat = s_px[first_mask]

        valid_hw[win_v, win_u] = True
        inv_r = 1.0 / max(float(c.max_range_m), 1e-3)
        inv_z = 1.0 / max(float(c.z_rel_scale_m), 1e-3)
        inv_i = 1.0 / max(float(c.intensity_scale), 1e-3)
        z_med = float(np.median(z[idx_in]))

        tensor[win_v, win_u, 0] = (r[win_pts] * inv_r).astype(np.float32)
        tensor[win_v, win_u, 1] = (x[win_pts] * inv_r).astype(np.float32)
        tensor[win_v, win_u, 2] = (y[win_pts] * inv_r).astype(np.float32)
        tensor[win_v, win_u, 3] = np.clip((z[win_pts] - z_med) * inv_z, -2.0, 2.0).astype(np.float32)
        tensor[win_v, win_u, 4] = np.clip(inten[win_pts] * inv_i, 0.0, 1.5).astype(np.float32)
        tensor[win_v, win_u, 5] = np.log1p(hit_counts[win_flat].astype(np.float32))
        tensor[win_v, win_u, 6] = (dt_sum[win_flat] / np.maximum(hit_counts[win_flat], 1)).astype(np.float32)

        z_raw_grid = np.zeros((h, w), dtype=np.float32)
        z_raw_grid[win_v, win_u] = z[win_pts].astype(np.float32)
        tensor[:, :, 7] = np.clip(_compute_local_z_diff_3x3(z_raw_grid, valid_hw) * 0.2, -2.0, 2.0)

    return RangeViewProjection(
        tensor_hwc=tensor,
        valid_mask_hw=valid_hw,
        px_v=px_v,
        px_u=px_u,
        in_fov_mask=in_fov,
        latest_slice=latest_slice if latest_slice is not None else slice(0, n),
        frame_indices=tuple(int(f) for f in frame_indices),
        latest_time_s=float(latest_time_s),
        window_span_s=float(window_span_s),
    )


def unproject_labels(
    label_map_hw: np.ndarray,
    px_v: np.ndarray,
    px_u: np.ndarray,
    in_fov_mask: np.ndarray,
    *,
    default_label: int = 0,
) -> np.ndarray:
    """Lossless O(N) unprojection of 2D range-view pixel labels back to 3D points."""
    lmap = np.asarray(label_map_hw)
    n = len(in_fov_mask)
    out = np.full(n, int(default_label), dtype=lmap.dtype)
    if n == 0 or not np.any(in_fov_mask):
        return out
    m = np.asarray(in_fov_mask, dtype=bool)
    out[m] = lmap[px_v[m], px_u[m]]
    return out


def unproject_probs(
    prob_map_chw: np.ndarray,
    px_v: np.ndarray,
    px_u: np.ndarray,
    in_fov_mask: np.ndarray,
) -> np.ndarray:
    """Lossless O(N) unprojection of ``(C, H, W)`` class probability maps back to ``(N, C)``."""
    pmap = np.asarray(prob_map_chw, dtype=np.float32)
    c = int(pmap.shape[0])
    n = len(in_fov_mask)
    out = np.zeros((n, c), dtype=np.float32)
    if c > 0:
        out[:, 0] = 1.0  # background_unknown default for out-of-FOV points
    if n == 0 or not np.any(in_fov_mask):
        return out
    m = np.asarray(in_fov_mask, dtype=bool)
    out[m] = pmap[:, px_v[m], px_u[m]].T
    return out


class CausalRangeViewProjector:
    """Strictly causal 5-10 frame sliding-window spherical range-view projector."""

    def __init__(self, cfg: RangeViewConfig | None = None):
        self.cfg = cfg or RangeViewConfig()
        self._buf: deque[_RangeViewFrameSlice] = deque(maxlen=int(self.cfg.window_frames))
        self._last_frame_index: int | None = None
        self._last_time_s: float | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._last_frame_index = None
        self._last_time_s = None

    @property
    def buffered_frames(self) -> int:
        return len(self._buf)

    def push_and_project(
        self,
        frame_index: int,
        timestamp_s: float,
        points_xyz: np.ndarray,
        *,
        intensity: np.ndarray | None = None,
        point_time_offsets_s: np.ndarray | None = None,
    ) -> RangeViewProjection:
        """Ingest one frame strictly causally and project the trailing causal window."""
        fi = int(frame_index)
        ts = float(timestamp_s)
        if not math.isfinite(ts):
            raise ValueError("timestamp_s must be finite")
        if self._last_frame_index is not None and fi < self._last_frame_index:
            raise ValueError(f"Non-causal frame rollback: {fi} < {self._last_frame_index}")
        if self._last_time_s is not None and ts < self._last_time_s - 1e-9:
            raise ValueError(f"Non-causal timestamp rollback: {ts} < {self._last_time_s}")

        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3:
            xyz = np.empty((0, 3), dtype=np.float64)
            inten = np.empty((0,), dtype=np.float64)
            pt_t = np.empty((0,), dtype=np.float64)
        else:
            xyz = np.ascontiguousarray(pts[:, :3], dtype=np.float64)
            n = len(xyz)
            if intensity is not None and len(intensity) == n:
                inten = np.asarray(intensity, dtype=np.float64).reshape(n)
            elif pts.shape[1] >= 4:
                inten = np.asarray(pts[:, 3], dtype=np.float64).reshape(n)
            else:
                inten = np.zeros(n, dtype=np.float64)
            if point_time_offsets_s is not None and len(point_time_offsets_s) == n:
                offs = np.asarray(point_time_offsets_s, dtype=np.float64).reshape(n)
                if float(np.nanmax(offs)) > 1e-6:
                    raise ValueError("Non-causal positive point_time_offsets_s rejected")
                pt_t = ts + np.minimum(0.0, offs)
            else:
                pt_t = np.full(n, ts, dtype=np.float64)

        self._buf.append(_RangeViewFrameSlice(fi, ts, xyz, inten, pt_t))
        self._last_frame_index = fi
        self._last_time_s = ts

        # Prune frames older than max_window_span_s strictly causally
        span_lim = float(self.cfg.max_window_span_s)
        active_slices = [s for s in self._buf if (ts - s.timestamp_s) <= span_lim + 1e-9]
        if not active_slices:
            active_slices = [self._buf[-1]]

        total_before_latest = sum(len(s.xyz) for s in active_slices[:-1])
        latest_len = len(active_slices[-1].xyz)
        all_xyz = np.vstack([s.xyz for s in active_slices if len(s.xyz) > 0]) if any(len(s.xyz) > 0 for s in active_slices) else np.empty((0, 3))
        all_int = np.concatenate([s.intensity for s in active_slices if len(s.intensity) > 0]) if len(all_xyz) > 0 else np.empty((0,))
        all_t = np.concatenate([s.point_times_s for s in active_slices if len(s.point_times_s) > 0]) if len(all_xyz) > 0 else np.empty((0,))

        win_span = float(ts - active_slices[0].timestamp_s)
        return project_points_to_range_view(
            all_xyz,
            self.cfg,
            intensity=all_int,
            point_times_s=all_t,
            latest_time_s=ts,
            latest_slice=slice(total_before_latest, total_before_latest + latest_len),
            frame_indices=tuple(s.frame_index for s in active_slices),
            window_span_s=win_span,
        )


def augment_copy_paste_thin_wire(
    base_xyz: np.ndarray,
    *,
    base_intensity: np.ndarray | None = None,
    base_labels: np.ndarray | None = None,
    range_m: float = 180.0,
    span_m: float = 48.0,
    height_z_m: float = 12.0,
    yaw_deg: float = 0.0,
    sag_m: float = 2.5,
    base_points_at_200m: float = 22.0,
    range_density_alpha: float = 1.15,
    range_noise_std_m: float = 0.045,
    angular_noise_deg: float = 0.025,
    enforce_z_buffer_occlusion: bool = True,
    cfg: RangeViewConfig | None = None,
    seed: int = 20261130,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Physically consistent Copy-Paste thin-wire augmentation over 30-280 m.

    Inserts a sagging thin wire with range-dependent Risley sparse thinning,
    radial/angular noise, radiometric attenuation, and optional z-buffer
    occlusion against closer obstacles in ``base_xyz``.
    """
    r_target = float(np.clip(range_m, 30.0, 280.0))
    span_v = max(6.0, float(span_m))
    rng = np.random.default_rng(int(seed))
    c = cfg or RangeViewConfig()

    base_pts = np.asarray(base_xyz, dtype=np.float64)
    if base_pts.ndim != 2 or base_pts.shape[1] < 3:
        base_pts = np.empty((0, 3), dtype=np.float64)
    else:
        base_pts = base_pts[:, :3]
    n_base = len(base_pts)
    if base_intensity is not None and len(base_intensity) == n_base:
        b_int = np.asarray(base_intensity, dtype=np.float64).reshape(n_base)
    else:
        b_int = np.full(n_base, 60.0, dtype=np.float64)
    if base_labels is not None and len(base_labels) == n_base:
        b_lbl = np.asarray(base_labels, dtype=np.int32).reshape(n_base)
    else:
        b_lbl = np.zeros(n_base, dtype=np.int32)

    # Range-dependent sparse density thinning (more sparse at 280 m, denser at 30 m)
    expected_n = float(base_points_at_200m) * ((200.0 / r_target) ** float(range_density_alpha))
    n_wire = int(np.clip(round(expected_n), 6, 360))
    u = np.sort(rng.uniform(0.0, 1.0, size=n_wire))

    yaw = math.radians(float(yaw_deg))
    d_h = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    center = np.array([r_target, 0.0, float(height_z_m)], dtype=np.float64)
    p0 = center - 0.5 * span_v * d_h
    p1 = center + 0.5 * span_v * d_h

    w_pts = p0[None, :] + u[:, None] * (p1 - p0)[None, :]
    w_pts[:, 2] -= 4.0 * u * (1.0 - u) * float(sag_m)

    # Inject NA70-like radial & angular measurement noise
    w_r = np.linalg.norm(w_pts, axis=1)
    u_ray = w_pts / np.maximum(w_r[:, None], 1e-6)
    dr = rng.normal(0.0, float(range_noise_std_m), size=n_wire)
    ang_std = math.radians(float(angular_noise_deg))
    lat_noise = rng.normal(0.0, 1.0, size=(n_wire, 3)) * (w_r[:, None] * ang_std)
    # Remove radial component from angular perturbation
    lat_noise -= np.einsum("ij,ij->i", lat_noise, u_ray)[:, None] * u_ray
    w_pts = w_pts + dr[:, None] * u_ray + lat_noise

    # Range-attenuated intensity (I ~ I_ref * (50 / R)^0.9)
    w_r_noisy = np.linalg.norm(w_pts, axis=1)
    w_int = np.clip(55.0 * ((50.0 / np.maximum(w_r_noisy, 10.0)) ** 0.9) + rng.normal(0.0, 4.0, n_wire), 4.0, 255.0)

    # Z-buffer occlusion check against base cloud
    occluded_count = 0
    if enforce_z_buffer_occlusion and n_base > 0:
        base_proj = project_points_to_range_view(base_pts, c)
        wire_proj = project_points_to_range_view(w_pts, c)
        keep_w = np.ones(n_wire, dtype=bool)
        in_w = wire_proj.in_fov_mask
        if np.any(in_w):
            v_w = wire_proj.px_v[in_w]
            u_w = wire_proj.px_u[in_w]
            base_has = base_proj.valid_mask_hw[v_w, u_w]
            base_r = base_proj.tensor_hwc[v_w, u_w, 0] * float(c.max_range_m)
            # Wire return is occluded if a closer opaque base return occupies the exact same beam pixel
            occl = base_has & (base_r + 0.5 < w_r_noisy[in_w])
            keep_w[np.flatnonzero(in_w)[occl]] = False
            occluded_count = int(np.count_nonzero(occl))
        w_pts = w_pts[keep_w]
        w_int = w_int[keep_w]

    w_lbl = np.full(len(w_pts), RANGE_VIEW_CLASS_TO_ID["thin_wire"], dtype=np.int32)
    aug_xyz = np.vstack([base_pts, w_pts]) if n_base > 0 else w_pts.copy()
    aug_int = np.concatenate([b_int, w_int]) if n_base > 0 else w_int.copy()
    aug_lbl = np.concatenate([b_lbl, w_lbl]) if n_base > 0 else w_lbl.copy()

    meta = {
        "classification": "SYNTHETIC",
        "range_m": r_target,
        "span_m": span_v,
        "sag_m": float(sag_m),
        "yaw_deg": float(yaw_deg),
        "p0_m": [float(v) for v in p0],
        "p1_m": [float(v) for v in p1],
        "generated_wire_points": int(n_wire),
        "kept_wire_points": int(len(w_pts)),
        "occluded_wire_points": int(occluded_count),
    }
    return aug_xyz, aug_int, aug_lbl, meta


@dataclass(frozen=True)
class RangeViewInferenceResult:
    """Output of ``RangeViewSegmenter.predict``."""

    probs_chw: np.ndarray  # (C, H, W) float32
    labels_hw: np.ndarray  # (H, W) int32
    backend_used: str
    contract_status: str
    class_names: tuple[str, ...] = RANGE_VIEW_CLASS_NAMES


class RangeViewSegmenter:
    """Unified range-view segmentation abstraction (pure-NumPy baseline + optional ONNX)."""

    def __init__(
        self,
        *,
        backend: str = "numpy_baseline",
        onnx_model_path: str | Path | None = None,
        cfg: RangeViewConfig | None = None,
    ):
        if backend not in ("numpy_baseline", "onnx", "auto"):
            raise ValueError(f"Unsupported RangeViewSegmenter backend: {backend}")
        self.requested_backend = backend
        self.cfg = cfg or RangeViewConfig()
        self.onnx_model_path = Path(onnx_model_path) if onnx_model_path is not None else None
        self._ort_session: Any = None
        self.active_backend = "numpy_baseline"
        self.contract_status = RANGE_VIEW_CONTRACT_STATUS

        if backend in ("onnx", "auto") and self.onnx_model_path is not None:
            try:
                import onnxruntime as ort  # type: ignore

                if not self.onnx_model_path.is_file():
                    raise FileNotFoundError(f"ONNX model not found: {self.onnx_model_path}")
                self._ort_session = ort.InferenceSession(str(self.onnx_model_path))
                self.active_backend = "onnx"
            except Exception as exc:
                if backend == "onnx":
                    raise RuntimeError(
                        f"RangeViewSegmenter backend='onnx' unavailable ({exc}); "
                        f"status={RANGE_VIEW_CONTRACT_STATUS}"
                    ) from exc
                self._ort_session = None
                self.active_backend = "numpy_baseline"
        elif backend == "onnx":
            raise RuntimeError(
                "RangeViewSegmenter backend='onnx' requires onnx_model_path and onnxruntime; "
                f"status={RANGE_VIEW_CONTRACT_STATUS}"
            )

    def predict(self, proj: RangeViewProjection) -> RangeViewInferenceResult:
        """Predict per-pixel semantic probabilities ``(C, H, W)`` and argmax labels ``(H, W)``."""
        if self.active_backend == "onnx" and self._ort_session is not None:
            inp_name = self._ort_session.get_inputs()[0].name
            x_nchw = proj.tensor_chw[None, :, :, :]
            logits = np.asarray(self._ort_session.run(None, {inp_name: x_nchw})[0][0], dtype=np.float32)
            logits -= np.max(logits, axis=0, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-9)
            labels = np.argmax(probs, axis=0).astype(np.int32)
            return RangeViewInferenceResult(
                probs_chw=probs.astype(np.float32),
                labels_hw=labels,
                backend_used="onnx",
                contract_status=self.contract_status,
            )

        # Deterministic pure-NumPy geometric/radiometric baseline over 8 range-view channels
        t = proj.tensor_hwc  # (H, W, 8)
        valid = proj.valid_mask_hw
        h, w = valid.shape
        c_num = len(RANGE_VIEW_CLASS_NAMES)
        logits = np.zeros((c_num, h, w), dtype=np.float32)
        logits[0, :, :] = 1.2  # background_unknown prior

        # Local horizontal vs vertical valid occupancy (3-pixel window) distinguishes horizontal
        # suspended wires from vertical poles/towers and 2D terrain surfaces.
        v_f = valid.astype(np.float32)
        pad_v = np.pad(v_f, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        horiz_nb = pad_v[1 : 1 + h, 0:w] + pad_v[1 : 1 + h, 2 : 2 + w]
        vert_nb = pad_v[0:h, 1 : 1 + w] + pad_v[2 : 2 + h, 1 : 1 + w]

        r_norm = t[:, :, 0]
        z_rel = t[:, :, 3]
        hit_log = t[:, :, 5]
        z_diff = t[:, :, 7]

        # 1: thin_wire — horizontally connected, vertically isolated (no dense cloud above/below), elevated
        wire_score = (
            1.6 * (horiz_nb >= 1.0).astype(np.float32)
            + 1.4 * (vert_nb <= 0.5).astype(np.float32)
            + 0.8 * (z_rel > -0.05).astype(np.float32)
            + 0.6 * (r_norm > 0.05).astype(np.float32)
            - 1.2 * (vert_nb >= 2.0).astype(np.float32)
        )
        # 2: human_moving — near/mid range, vertically contiguous, moderate height
        human_score = (
            1.2 * (r_norm < 0.45).astype(np.float32)
            + 1.0 * (vert_nb >= 1.5).astype(np.float32)
            + 0.6 * (np.abs(z_rel) < 0.20).astype(np.float32)
        )
        # 3: vertical_pole_tower — vertically contiguous, narrow horizontally
        pole_score = (
            1.6 * (vert_nb >= 2.0).astype(np.float32)
            + 1.0 * (horiz_nb <= 0.5).astype(np.float32)
            + 0.4 * (z_rel > 0.0).astype(np.float32)
        )
        # 4: terrain_ground — low z_rel, dense 2D neighbors, small local z_diff
        ground_score = (
            1.8 * (z_rel < -0.05).astype(np.float32)
            + 1.2 * ((horiz_nb + vert_nb) >= 3.0).astype(np.float32)
            + 0.8 * (np.abs(z_diff) < 0.15).astype(np.float32)
        )
        # 5: canopy_clutter — dense 2D hits with high local z roughness
        canopy_score = (
            1.2 * ((horiz_nb + vert_nb) >= 3.0).astype(np.float32)
            + 1.4 * (np.abs(z_diff) >= 0.15).astype(np.float32)
            + 0.4 * (hit_log > 1.0).astype(np.float32)
        )

        logits[1] = np.where(valid, wire_score, -4.0)
        logits[2] = np.where(valid, human_score, -4.0)
        logits[3] = np.where(valid, pole_score, -4.0)
        logits[4] = np.where(valid, ground_score, -4.0)
        logits[5] = np.where(valid, canopy_score, -4.0)

        logits -= np.max(logits, axis=0, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-9)
        labels = np.argmax(probs, axis=0).astype(np.int32)
        labels = np.where(valid, labels, 0).astype(np.int32)

        return RangeViewInferenceResult(
            probs_chw=probs.astype(np.float32),
            labels_hw=labels,
            backend_used="numpy_baseline",
            contract_status=self.contract_status,
        )
