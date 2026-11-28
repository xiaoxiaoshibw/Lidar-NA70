"""Stage: forward-projection Hough line proposals (W4-A contender).

Valid returns are projected into a normalised forward-angle image
(u = atan2(y,|x|), v = atan2(z,|x|) degrees). HoughLinesP runs on the
occupancy image; every 2-D segment's pixel range is mapped back to the
rays that produced it, and those rays become one Proposal.

Determinism: HoughLinesP is run on a single fixed-seed occupancy image with
no random augmentation; OpenCV's implementation is deterministic for a
given image + parameters. OpenCV is imported lazily so headless/test
environments without it can still use the rest of the package.

Per NA70_WIRE_ALGORITHMS §5, this baseline must be validated against
propose_full_fov on the frozen SYNTHETIC + reviewed sets before replacing
any incumbent behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..observations import RayBatch
from .config import PlaygroundProposalConfig
from .proposals import Proposal


@dataclass(frozen=True)
class HoughConfig:
    bin_deg: float = 0.5
    u_range_deg: tuple = (-45.0, 45.0)
    v_range_deg: tuple = (-30.0, 30.0)
    canny_threshold1: int = 50
    canny_threshold2: int = 150
    hough_threshold: int = 10
    min_line_length_px: int = 6
    max_line_gap_px: int = 3
    dilate_kernel: int = 0  # 0 = no dilation; >0 -> single (k,k) dilation pass
    max_proposals: int = 32


def validate_hough_config(cfg: HoughConfig) -> HoughConfig:
    if cfg.bin_deg <= 0:
        raise ValueError("bin_deg must be positive")
    if len(cfg.u_range_deg) != 2 or cfg.u_range_deg[0] >= cfg.u_range_deg[1]:
        raise ValueError("u_range_deg must be (min,max) with min < max")
    if len(cfg.v_range_deg) != 2 or cfg.v_range_deg[0] >= cfg.v_range_deg[1]:
        raise ValueError("v_range_deg must be (min,max) with min < max")
    for key in ("canny_threshold1", "canny_threshold2", "hough_threshold",
                "min_line_length_px", "max_line_gap_px", "max_proposals"):
        value = getattr(cfg, key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(cfg.dilate_kernel, bool) or not isinstance(cfg.dilate_kernel, int) \
            or cfg.dilate_kernel < 0:
        raise ValueError("dilate_kernel must be a non-negative integer")
    return cfg


def propose_hough(batch: RayBatch, cfg: HoughConfig) -> tuple:
    cfg = validate_hough_config(cfg)
    valid = batch.valid_return & batch.direction_known
    if not valid.any():
        return tuple()

    import cv2  # lazy, optional dependency

    xyz = batch.points[valid, :3]
    x_abs = np.maximum(np.abs(xyz[:, 0]), 1e-6)
    u_deg = np.degrees(np.arctan2(xyz[:, 1], x_abs))
    v_deg = np.degrees(np.arctan2(xyz[:, 2], x_abs))

    u_min, u_max = cfg.u_range_deg
    v_min, v_max = cfg.v_range_deg
    width = max(1, int(np.ceil((u_max - u_min) / cfg.bin_deg)))
    height = max(1, int(np.ceil((v_max - v_min) / cfg.bin_deg)))
    px_u = np.clip(((u_deg - u_min) / cfg.bin_deg).astype(np.int64), 0, width - 1)
    px_v = np.clip(((v_deg - v_min) / cfg.bin_deg).astype(np.int64), 0, height - 1)

    keep = (u_deg >= u_min) & (u_deg < u_max) & (v_deg >= v_min) & (v_deg < v_max)
    if not keep.any():
        return tuple()
    image = np.zeros((height, width), dtype=np.uint8)
    image[px_v[keep], px_u[keep]] = 255
    if cfg.dilate_kernel > 0:
        kernel = np.ones((cfg.dilate_kernel, cfg.dilate_kernel), dtype=np.uint8)
        image = cv2.dilate(image, kernel, iterations=1)
    edged = cv2.Canny(image, cfg.canny_threshold1, cfg.canny_threshold2)
    segments = cv2.HoughLinesP(edged, rho=1, theta=np.pi / 180.0,
                               threshold=cfg.hough_threshold,
                               minLineLength=cfg.min_line_length_px,
                               maxLineGap=cfg.max_line_gap_px)
    if segments is None:
        return tuple()

    batch_positions = np.flatnonzero(valid)[keep]
    u_coords = px_u[keep]
    v_coords = px_v[keep]
    proposals = []
    for line in segments[: cfg.max_proposals]:
        x1, y1, x2, y2 = (int(v) for v in line[0])
        du, dv = x2 - x1, y2 - y1
        line_length = float(np.hypot(du, dv))
        if line_length == 0:
            continue
        tu = (u_coords - x1) * du + (v_coords - y1) * dv
        along = tu / line_length
        within = (along >= 0.0) & (along <= line_length)
        if not within.any():
            continue
        close_x = x1 + along * du
        close_y = y1 + along * dv
        distance = np.hypot(u_coords - close_x, v_coords - close_y)
        sources = within & (distance <= 1.0)
        if not sources.any():
            continue
        member = batch_positions[sources]
        pts = xyz[keep][sources]
        member_mask = np.zeros(batch.ray_count, dtype=bool)
        member_mask[member] = True
        amin = pts.min(axis=0)
        amax = pts.max(axis=0)
        proposals.append(Proposal(kind="hough_line",
                                  aabb_m=np.array([amin[0], amax[0],
                                                   amin[1], amax[1],
                                                   amin[2], amax[2]]),
                                  mask=member_mask))
    return tuple(proposals)


@dataclass(frozen=True)
class ForegroundProposal:
    """Orientation-free 3D candidate proposal referencing raw foreground indices."""
    kind: str
    member_indices: np.ndarray  # indices into the caller's foreground array
    axis_point: tuple[float, float, float]
    axis_direction: tuple[float, float, float]
    range_layer_m: tuple[float, float] | None = None


def _principal_axis_and_verticality(
    xyz: np.ndarray,
    up_vector: np.ndarray,
    *,
    balance_voxel_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    if len(xyz) < 3 or not np.isfinite(xyz).all():
        return None
    pts = xyz
    if balance_voxel_m > 0.0 and len(xyz) > 12:
        ijk = np.floor(xyz / balance_voxel_m).astype(np.int64)
        shifted = np.clip(ijk + (1 << 20), 0, (1 << 21) - 1)
        keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        starts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1])))
        if 6 <= starts.size < len(xyz):
            counts = np.diff(np.append(starts, len(sk)))
            med_c = max(float(np.median(counts)), 1.0)
            if float(counts.max()) / med_c >= 4.0:
                pts = np.add.reduceat(xyz[order], starts, axis=0) / counts[:, None]
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = centered.T @ centered
    tr = float(cov[0, 0] + cov[1, 1] + cov[2, 2])
    if tr < 1e-12:
        return None
    evals, evecs = np.linalg.eigh(cov)
    linearity = float(evals[-1] / tr)
    direction = evecs[:, -1]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    direction = direction / norm
    if direction[0] < 0 or (abs(direction[0]) < 1e-6 and direction[1] < 0):
        direction = -direction
    vertical_cos = abs(float(direction @ up_vector))
    return centroid, direction, vertical_cos, linearity


def _expand_axis_corridor(
    all_xyz: np.ndarray,
    centroid: np.ndarray,
    direction: np.ndarray,
    seed_xyz: np.ndarray,
    radius_m: float,
    half_len_m: float = 9.0,
) -> np.ndarray:
    seed_along = (seed_xyz - centroid) @ direction
    lo = min(float(seed_along.min()) - 2.0, -half_len_m)
    hi = max(float(seed_along.max()) + 2.0, half_len_m)
    p_lo = centroid + lo * direction
    p_hi = centroid + hi * direction
    pad = radius_m + 0.05
    xlo = min(p_lo[0], p_hi[0]) - pad
    xhi = max(p_lo[0], p_hi[0]) + pad
    ylo = min(p_lo[1], p_hi[1]) - pad
    yhi = max(p_lo[1], p_hi[1]) + pad
    zlo = min(p_lo[2], p_hi[2]) - pad
    zhi = max(p_lo[2], p_hi[2]) + pad
    in_box = (
        (all_xyz[:, 0] >= xlo) & (all_xyz[:, 0] <= xhi)
        & (all_xyz[:, 1] >= ylo) & (all_xyz[:, 1] <= yhi)
        & (all_xyz[:, 2] >= zlo) & (all_xyz[:, 2] <= zhi)
    )
    if not in_box.any():
        return np.empty((0,), dtype=np.int64)
    box_idx = np.flatnonzero(in_box)
    diff = all_xyz[box_idx] - centroid[None, :]
    along = diff @ direction
    within = (along >= lo) & (along <= hi)
    if not within.any():
        return np.empty((0,), dtype=np.int64)
    sub_pos = np.flatnonzero(within)
    sub = diff[sub_pos]
    al_sub = along[sub_pos]
    ortho_sq = np.einsum("ij,ij->i", sub, sub) - al_sub * al_sub
    return box_idx[sub_pos[ortho_sq <= (radius_m * radius_m)]]


def propose_hough_foreground(
    fg_xyz: np.ndarray,
    cfg: PlaygroundProposalConfig,
    *,
    up_vector: np.ndarray | None = None,
) -> tuple[ForegroundProposal, ...]:
    """Range-layered spherical-angle HoughLinesP proposals on sparse foreground.

    Uses circular-mean centered azimuth + elevation so there is NO hardcoded
    azimuth sector or line orientation prior (works across the full 360 deg).
    """
    pts = np.asarray(fg_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 4:
        return ()
    xyz = pts[:, :3]
    finite = np.isfinite(xyz).all(axis=1)
    if not finite.any():
        return ()

    import cv2  # lazy optional dependency

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_vector is None else np.asarray(up_vector, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    ranges = np.linalg.norm(xyz, axis=1)
    proposals: list[ForegroundProposal] = []

    for r_lo, r_hi in cfg.range_layers_m:
        layer_mask = finite & (ranges >= r_lo) & (ranges <= r_hi)
        layer_idx = np.flatnonzero(layer_mask)
        if layer_idx.size < max(4, cfg.hough_threshold):
            continue
        sub = xyz[layer_idx]
        az_rad = np.arctan2(sub[:, 1], sub[:, 0])
        # Circular mean centering avoids wrap-around discontinuities at +-180 deg.
        mean_az = float(np.arctan2(np.mean(np.sin(az_rad)), np.mean(np.cos(az_rad))))
        rel_az_deg = np.degrees(np.arctan2(np.sin(az_rad - mean_az), np.cos(az_rad - mean_az)))
        horiz = np.hypot(sub[:, 0], sub[:, 1])
        el_deg = np.degrees(np.arctan2(sub[:, 2], np.maximum(horiz, 1e-6)))

        bin_deg = cfg.hough_bin_deg
        u_min = float(rel_az_deg.min()) - 2.0 * bin_deg
        u_max = float(rel_az_deg.max()) + 2.0 * bin_deg
        v_min = float(el_deg.min()) - 2.0 * bin_deg
        v_max = float(el_deg.max()) + 2.0 * bin_deg
        width = int(np.clip(np.ceil((u_max - u_min) / bin_deg), 4, 2048))
        height = int(np.clip(np.ceil((v_max - v_min) / bin_deg), 4, 1024))

        px_u = np.clip(((rel_az_deg - u_min) / bin_deg).astype(np.int64), 0, width - 1)
        px_v = np.clip(((el_deg - v_min) / bin_deg).astype(np.int64), 0, height - 1)

        image = np.zeros((height, width), dtype=np.uint8)
        image[px_v, px_u] = 255
        if cfg.hough_dilate_kernel > 1:
            k = cfg.hough_dilate_kernel
            kernel = np.ones((k, k), dtype=np.uint8)
            image = cv2.dilate(image, kernel, iterations=1)

        segments = cv2.HoughLinesP(
            image,
            rho=1,
            theta=np.pi / 180.0,
            threshold=cfg.hough_threshold,
            minLineLength=cfg.hough_min_line_length_px,
            maxLineGap=cfg.hough_max_line_gap_px,
        )
        if segments is None:
            continue

        # Sort deterministically by 2D pixel length descending (vectorized).
        seg_arr = segments.reshape(-1, 4)
        dx_s = (seg_arr[:, 2] - seg_arr[:, 0]).astype(np.float64)
        dy_s = (seg_arr[:, 3] - seg_arr[:, 1]).astype(np.float64)
        len_s = np.hypot(dx_s, dy_s)
        valid_s = np.flatnonzero(len_s > 0.0)
        if valid_s.size == 0:
            continue
        ord_s = valid_s[np.lexsort((seg_arr[valid_s, 3], seg_arr[valid_s, 2], seg_arr[valid_s, 1], seg_arr[valid_s, 0], -len_s[valid_s]))]
        ord_s = ord_s[:96]
        seg_list = [
            (float(len_s[i]), int(seg_arr[i, 0]), int(seg_arr[i, 1]), int(seg_arr[i, 2]), int(seg_arr[i, 3]))
            for i in ord_s.tolist()
        ]

        layer_emitted = 0
        kept_2d: list[tuple[float, float, float, float, float]] = []
        kept_3d: list[tuple[np.ndarray, np.ndarray]] = []
        corr_px_sq = cfg.hough_corridor_px * cfg.hough_corridor_px
        pad_px = int(np.ceil(cfg.hough_corridor_px)) + 2
        for length_px, x1, y1, x2, y2 in seg_list:
            if layer_emitted >= cfg.hough_max_proposals_per_layer:
                break
            du, dv = float(x2 - x1), float(y2 - y1)
            ux, uy = du / length_px, dv / length_px
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            # Fast 2D NMS deduplication before 3D PCA / corridor expansion.
            dup_2d = False
            for kmx, kmy, kux, kuy, klen in kept_2d:
                if abs(ux * kux + uy * kuy) >= 0.94:
                    dxm, dym = mx - kmx, my - kmy
                    perp_px = abs(dxm * (-kuy) + dym * kux)
                    along_px = abs(dxm * kux + dym * kuy)
                    if perp_px <= 3.0 and along_px <= 0.5 * (klen + length_px) + 2.5:
                        dup_2d = True
                        break
            if dup_2d:
                continue
            bx_lo = (x1 if x1 < x2 else x2) - pad_px
            bx_hi = (x2 if x1 < x2 else x1) + pad_px
            by_lo = (y1 if y1 < y2 else y2) - pad_px
            by_hi = (y2 if y1 < y2 else y1) + pad_px
            in_2d = (px_u >= bx_lo) & (px_u <= bx_hi) & (px_v >= by_lo) & (px_v <= by_hi)
            if not in_2d.any():
                continue
            b_idx = np.flatnonzero(in_2d)
            dx_pts = px_u[b_idx] - x1
            dy_pts = px_v[b_idx] - y1
            along = dx_pts * ux + dy_pts * uy
            within = (along >= -1.0) & (along <= length_px + 1.0)
            if not within.any():
                continue
            w_sub = np.flatnonzero(within)
            perp_px = dx_pts[w_sub] * (-uy) + dy_pts[w_sub] * ux
            hit_loc = b_idx[w_sub[(perp_px * perp_px) <= corr_px_sq]]
            if hit_loc.size < 4:
                continue
            seed_xyz = sub[hit_loc]
            pca_in = seed_xyz[:: max(1, len(seed_xyz) // 160)] if len(seed_xyz) > 240 else seed_xyz
            pca = _principal_axis_and_verticality(
                pca_in, up, balance_voxel_m=float(getattr(cfg, "pca_balance_voxel_m", 0.0))
            )
            if pca is None:
                continue
            centroid, direction, v_cos, seed_lin = pca
            if v_cos > cfg.max_vertical_cos or seed_lin < 0.58:
                continue
            # 3D axis deduplication BEFORE corridor expansion avoids redundant scans
            dup_3d = False
            for kc, kd in kept_3d:
                if abs(float(direction @ kd)) >= 0.94:
                    dc = centroid - kc
                    if float(dc @ dc) <= 16.0:
                        al_d = float(dc @ kd)
                        perp_sq_d = float(dc @ dc) - al_d * al_d
                        if perp_sq_d <= max(0.36, (cfg.corridor_expand_m * 1.5) ** 2):
                            dup_3d = True
                            break
            if dup_3d:
                continue
            # Reject thick dense vertical slabs/crowds early (middle 40% along axis
            # is >1.15 m thick vertically, far above any valid thin-wire body spread).
            if len(seed_xyz) >= 24:
                s_al = (seed_xyz - centroid[None, :]) @ direction
                s_min_h, s_max_h = float(s_al.min()), float(s_al.max())
                if (s_max_h - s_min_h) >= 1.8:
                    m_lo = s_min_h + 0.28 * (s_max_h - s_min_h)
                    m_hi = s_max_h - 0.28 * (s_max_h - s_min_h)
                    mid_h = (s_al >= m_lo) & (s_al <= m_hi)
                    if int(mid_h.sum()) >= 8 and float(np.ptp(seed_xyz[mid_h] @ up)) > 1.15:
                        continue
            expanded = _expand_axis_corridor(
                xyz, centroid, direction, seed_xyz,
                radius_m=cfg.corridor_expand_m, half_len_m=cfg.axis_expand_half_len_m,
            )
            if expanded.size < 4:
                expanded = layer_idx[hit_loc]
            proposals.append(ForegroundProposal(
                kind="foreground_hough",
                member_indices=expanded,
                axis_point=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                axis_direction=(float(direction[0]), float(direction[1]), float(direction[2])),
                range_layer_m=(float(r_lo), float(r_hi)),
            ))
            kept_2d.append((mx, my, ux, uy, length_px))
            kept_3d.append((centroid, direction))
            layer_emitted += 1
    return tuple(proposals)
