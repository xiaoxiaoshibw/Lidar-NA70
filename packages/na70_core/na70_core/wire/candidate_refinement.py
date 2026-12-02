"""Prior-free playground foreground wire candidate refinement and validation.

Extracted verbatim from ``na70_core.wire.pipeline`` (Stage S3 modular refactor)
with zero behavioral drift. All symbols remain re-exported from ``pipeline.py``.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .background import OnlineVoxelBackground
from .config import PlaygroundWireConfig
from .fitting import (
    _point_line_ortho_dist,
    compute_catenary_curve_residuals,
    fit_catenary_parabola,
    fit_line_median_ridge,
    fit_two_stage_catenary_corridor,
)
from .ground import GroundModel
from .holder_separation import separate_holders_and_body
from .proposal_pca import propose_prior_free_foreground
from .validation import evaluate_motion_smear, evaluate_playground_wire_support


def _extract_orientation_free_corridor(
    fg_xyz: np.ndarray,
    center_m: np.ndarray,
    direction: np.ndarray,
    up_vector: np.ndarray,
    gate_lat_m: float,
    gate_vert_m: float,
    half_len_m: float,
) -> np.ndarray:
    """Extract foreground indices inside an arbitrary-orientation 3D corridor."""
    if len(fg_xyz) == 0:
        return np.empty((0,), dtype=np.int64)
    d = direction / max(float((direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]) ** 0.5), 1e-12)
    up = up_vector / max(float((up_vector[0] * up_vector[0] + up_vector[1] * up_vector[1] + up_vector[2] * up_vector[2]) ** 0.5), 1e-12)
    lat = np.array([
        d[1] * up[2] - d[2] * up[1],
        d[2] * up[0] - d[0] * up[2],
        d[0] * up[1] - d[1] * up[0],
    ], dtype=np.float64)
    lat_n = float((lat[0] * lat[0] + lat[1] * lat[1] + lat[2] * lat[2]) ** 0.5)
    if lat_n < 1e-5:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lat = np.array([
            d[1] * up[2] - d[2] * up[1],
            d[2] * up[0] - d[0] * up[2],
            d[0] * up[1] - d[1] * up[0],
        ], dtype=np.float64)
        lat_n = float((lat[0] * lat[0] + lat[1] * lat[1] + lat[2] * lat[2]) ** 0.5)
    lat /= max(lat_n, 1e-12)
    vert = np.array([
        lat[1] * d[2] - lat[2] * d[1],
        lat[2] * d[0] - lat[0] * d[2],
        lat[0] * d[1] - lat[1] * d[0],
    ], dtype=np.float64)
    vert /= max(float((vert[0] * vert[0] + vert[1] * vert[1] + vert[2] * vert[2]) ** 0.5), 1e-12)

    rel = fg_xyz - center_m[None, :]
    along = rel @ d
    keep_len = np.abs(along) <= half_len_m
    if not keep_len.any():
        return np.empty((0,), dtype=np.int64)
    idx = np.flatnonzero(keep_len)
    sub = rel[idx]
    ok = (np.abs(sub @ lat) <= gate_lat_m) & (np.abs(sub @ vert) <= gate_vert_m)
    return idx[ok]


def _vertical_shell_clutter_ratio(
    all_fg_xyz: np.ndarray,
    body_xyz: np.ndarray,
    body_center: np.ndarray,
    body_dir: np.ndarray,
    up_vector: np.ndarray,
    holder_indices: set[int],
    cfg: PlaygroundWireConfig,
    *,
    is_acquisition: bool = True,
) -> tuple[float, int, int]:
    """Measure raw foreground clutter strictly above/below the mid-wire body.

    A horizontally moving thin wire smears horizontally, NOT vertically; empty
    air remains above and below the mid-wire (`ratio ~ 0.0`). Pedestrians,
    cyclists, crowds, bushes, and walls occupy the vertical shell (`ratio >= 0.5`).
    """
    b_along = (body_xyz - body_center[None, :]) @ body_dir
    s_lo, s_hi = float(b_along.min()), float(b_along.max())
    span = s_hi - s_lo
    center_r = float(np.linalg.norm(body_center))
    in_track_shell_range = center_r <= float(getattr(cfg.window, "relock_far_max_range_m", 95.0))
    if is_acquisition or not in_track_shell_range:
        pad = min(0.5, span * 0.15)
    else:
        end_pad_cfg = float(getattr(cfg.support, "tracking_shell_end_pad_m", 0.5))
        pad = min(end_pad_cfg, span * 0.22)
    if s_hi - s_lo <= 2.0 * pad + 0.1:
        pad = 0.0
    rel = all_fg_xyz - body_center[None, :]
    along = rel @ body_dir
    in_mid = (along >= s_lo + pad) & (along <= s_hi - pad)
    if holder_indices:
        h_mask = np.zeros(len(all_fg_xyz), dtype=bool)
        valid_h = [i for i in holder_indices if 0 <= i < len(all_fg_xyz)]
        if valid_h:
            h_mask[valid_h] = True
        in_mid = in_mid & (~h_mask)
    if not np.any(in_mid):
        return 0.0, 0, 0
    sub_rel = rel[in_mid]
    sub_along = along[in_mid]
    perp = sub_rel - sub_along[:, None] * body_dir[None, :]
    vert_signed = perp @ up_vector
    vert_abs = np.abs(vert_signed)
    horiz_vec = perp - vert_signed[:, None] * up_vector[None, :]
    horiz_abs = np.linalg.norm(horiz_vec, axis=1)

    inner_cnt = int((np.linalg.norm(perp, axis=1) <= cfg.holder_separation.body_radius_m).sum())
    shell_cnt = int((
        (horiz_abs <= cfg.support.shell_horiz_radius_m)
        & (vert_abs > cfg.support.shell_inner_vert_m)
        & (vert_abs <= cfg.support.shell_outer_vert_m)
    ).sum())
    if not is_acquisition and in_track_shell_range:
        min_sh = int(getattr(cfg.support, "tracking_shell_min_points", 1))
        if shell_cnt < min_sh and inner_cnt < 6:
            return 0.0, shell_cnt, inner_cnt
    ratio = float(shell_cnt / max(inner_cnt, 1))
    return ratio, shell_cnt, inner_cnt


def _refine_and_validate_candidate(
    fg_xyz: np.ndarray,
    cand_indices: np.ndarray,
    cfg: PlaygroundWireConfig,
    *,
    init_direction: np.ndarray | None,
    init_point: np.ndarray | None,
    up_vector: np.ndarray,
    is_acquisition: bool,
    window_frames_actual: int,
    proposal_kind: str,
    fg_frame_ids: np.ndarray | None = None,
    fg_point_times: np.ndarray | None = None,
    fg_intensity_raw: np.ndarray | None = None,
    fg_intensity_norm: np.ndarray | None = None,
    background: OnlineVoxelBackground | None = None,
    bg_adj_mask: np.ndarray | None = None,
    raw_fg_xyz: np.ndarray | None = None,
    ground_model: GroundModel | None = None,
) -> dict | None:
    """Run axis expansion -> median-ridge refinement -> holder separation -> finite-support & empty-air gates."""
    # Expand candidate along its initial axis up to +-axis_expand_half_len_m so
    # sparse far-range returns across scan gaps are gathered before refinement.
    expanded_idx = cand_indices
    if init_direction is not None and init_point is not None and len(fg_xyz) > 0:
        d0 = np.asarray(init_direction, dtype=np.float64)
        n0 = float(np.linalg.norm(d0))
        if n0 > 1e-9 and np.isfinite(init_point).all():
            d0 = d0 / n0
            c0 = np.asarray(init_point, dtype=np.float64)
            hl0 = cfg.proposal.axis_expand_half_len_m
            r0 = cfg.proposal.corridor_expand_m
            pa0 = c0 - hl0 * d0
            pb0 = c0 + hl0 * d0
            b0 = (
                (fg_xyz[:, 0] >= min(pa0[0], pb0[0]) - r0) & (fg_xyz[:, 0] <= max(pa0[0], pb0[0]) + r0)
                & (fg_xyz[:, 1] >= min(pa0[1], pb0[1]) - r0) & (fg_xyz[:, 1] <= max(pa0[1], pb0[1]) + r0)
                & (fg_xyz[:, 2] >= min(pa0[2], pb0[2]) - r0) & (fg_xyz[:, 2] <= max(pa0[2], pb0[2]) + r0)
            )
            if np.any(b0):
                b0_idx = np.flatnonzero(b0)
                rel0 = fg_xyz[b0_idx] - c0[None, :]
                al0 = rel0 @ d0
                in_len0 = np.abs(al0) <= hl0
                if np.any(in_len0):
                    sub_pos0 = np.flatnonzero(in_len0)
                    sub0 = rel0[sub_pos0]
                    al_sub0 = al0[sub_pos0]
                    or0_sq = np.einsum("ij,ij->i", sub0, sub0) - al_sub0 * al_sub0
                    wide = b0_idx[sub_pos0[or0_sq <= (r0 * r0)]]
                    if wide.size >= cfg.refine.min_inlier_points:
                        expanded_idx = wide

    # Lossless cheap early gates BEFORE RANSAC median-ridge fitting:
    if is_acquisition and window_frames_actual >= 3 and fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz):
        if len(set(fg_frame_ids[expanded_idx].tolist())) < cfg.support.min_unique_frames:
            return None
    if bg_adj_mask is not None and expanded_idx.size >= 4:
        if float(bg_adj_mask[expanded_idx].mean()) > 0.78:
            return None

    # Fast airborne-only pre-RANSAC lateral empty-air shell pre-filter: drops obvious 2D sloped
    # terrain / canopy surfaces in ~0.05 ms BEFORE expensive RANSAC median-ridge fitting.
    # Ground playground has cfg.airborne is None and bypasses this 100%.
    if (
        cfg.airborne is not None
        and cfg.airborne.lateral_shell_check_enabled
        and is_acquisition
        and init_direction is not None
        and init_point is not None
        and len(fg_xyz) >= 40
        and expanded_idx.size >= 4
    ):
        d_pre = np.asarray(init_direction, dtype=np.float64)
        dn_pre = float(np.linalg.norm(d_pre))
        if dn_pre > 1e-9 and np.isfinite(init_point).all():
            d_pre = d_pre / dn_pre
            c_pre = np.asarray(init_point, dtype=np.float64)
            v_pre0 = up_vector - float(up_vector @ d_pre) * d_pre
            v_pre0_n = float(np.linalg.norm(v_pre0))
            if v_pre0_n >= 0.25:
                v_pre0 = v_pre0 / v_pre0_n
                al_e0 = (fg_xyz[expanded_idx] - c_pre[None, :]) @ d_pre
                s_lo_0, s_hi_0 = float(al_e0.min()), float(al_e0.max())
                if (s_hi_0 - s_lo_0) >= 3.0:
                    ab_pre0 = cfg.airborne
                    p_lo_0 = c_pre + (s_lo_0 + 0.5) * d_pre
                    p_hi_0 = c_pre + (s_hi_0 - 0.5) * d_pre
                    pad0 = max(float(ab_pre0.lateral_shell_outer_m), float(ab_pre0.lateral_shell_vert_m)) + 0.5
                    bx0 = (
                        (fg_xyz[:, 0] >= min(p_lo_0[0], p_hi_0[0]) - pad0) & (fg_xyz[:, 0] <= max(p_lo_0[0], p_hi_0[0]) + pad0)
                        & (fg_xyz[:, 1] >= min(p_lo_0[1], p_hi_0[1]) - pad0) & (fg_xyz[:, 1] <= max(p_lo_0[1], p_hi_0[1]) + pad0)
                        & (fg_xyz[:, 2] >= min(p_lo_0[2], p_hi_0[2]) - pad0) & (fg_xyz[:, 2] <= max(p_lo_0[2], p_hi_0[2]) + pad0)
                    )
                    if np.any(bx0):
                        r0_b = fg_xyz[bx0] - c_pre[None, :]
                        a0_b = r0_b @ d_pre
                        m0_b = (a0_b >= s_lo_0 + 0.5) & (a0_b <= s_hi_0 - 0.5)
                        if np.any(m0_b):
                            rs0 = r0_b[m0_b]
                            as0 = a0_b[m0_b]
                            pp0 = rs0 - as0[:, None] * d_pre[None, :]
                            pv0 = pp0 @ v_pre0
                            ph0 = np.linalg.norm(pp0 - pv0[:, None] * v_pre0[None, :], axis=1)
                            pva0 = np.abs(pv0)
                            in0 = int((np.sqrt(ph0 * ph0 + pva0 * pva0) <= cfg.holder_separation.body_radius_m).sum())
                            sh0 = int((
                                (ph0 >= float(ab_pre0.lateral_shell_inner_m))
                                & (ph0 <= float(ab_pre0.lateral_shell_outer_m))
                                & (pva0 <= float(ab_pre0.lateral_shell_vert_m))
                            ).sum())
                            if sh0 >= 8 and (sh0 / max(in0, 1)) > float(ab_pre0.max_lateral_shell_ratio) * 1.5:
                                return None

    fit = fit_line_median_ridge(
        fg_xyz,
        expanded_idx,
        cfg.refine,
        init_direction=init_direction,
        init_point=init_point,
        up_vector=up_vector,
        max_vertical_cos=cfg.proposal.max_vertical_cos,
    )
    if not fit.ok or fit.direction is None or fit.point_on_line is None or fit.inlier_indices is None:
        return None
    if (
        cfg.airborne is not None
        and fit.rms_orthogonal_m is not None
        and float(fit.rms_orthogonal_m) > 0.34
        and float(np.ptp(fg_xyz[fit.inlier_indices] @ up_vector)) < 0.90
    ):
        return None
    # Fast airborne-only early lateral empty-air shell pre-rejection: rejects dense 2D sloped
    # terrain / canopy surfaces BEFORE running catenary slab fitting, tower trimming, or support
    # validation (ground playground has cfg.airborne is None and skips this completely).
    if (
        cfg.airborne is not None
        and cfg.airborne.lateral_shell_check_enabled
        and len(fg_xyz) >= 30
        and fit.inlier_indices.size >= 4
    ):
        ab_pre = cfg.airborne
        in_al_pre = (fg_xyz[fit.inlier_indices] - fit.point_on_line[None, :]) @ fit.direction
        s_lo_p, s_hi_p = float(in_al_pre.min()), float(in_al_pre.max())
        if (s_hi_p - s_lo_p) >= 3.0:
            v_pre = up_vector - float(up_vector @ fit.direction) * fit.direction
            v_pre_n = float(np.linalg.norm(v_pre))
            if v_pre_n >= 0.25:
                v_pre = v_pre / v_pre_n
                p_lo_p = fit.point_on_line + (s_lo_p + 0.5) * fit.direction
                p_hi_p = fit.point_on_line + (s_hi_p - 0.5) * fit.direction
                pad_pre = max(float(ab_pre.lateral_shell_outer_m), float(ab_pre.lateral_shell_vert_m)) + 0.5
                pre_box = (
                    (fg_xyz[:, 0] >= min(p_lo_p[0], p_hi_p[0]) - pad_pre) & (fg_xyz[:, 0] <= max(p_lo_p[0], p_hi_p[0]) + pad_pre)
                    & (fg_xyz[:, 1] >= min(p_lo_p[1], p_hi_p[1]) - pad_pre) & (fg_xyz[:, 1] <= max(p_lo_p[1], p_hi_p[1]) + pad_pre)
                    & (fg_xyz[:, 2] >= min(p_lo_p[2], p_hi_p[2]) - pad_pre) & (fg_xyz[:, 2] <= max(p_lo_p[2], p_hi_p[2]) + pad_pre)
                )
                if np.any(pre_box):
                    pb_rel = fg_xyz[pre_box] - fit.point_on_line[None, :]
                    pb_al = pb_rel @ fit.direction
                    pb_mid = (pb_al >= s_lo_p + 0.5) & (pb_al <= s_hi_p - 0.5)
                    if np.any(pb_mid):
                        pr_s = pb_rel[pb_mid]
                        pa_s = pb_al[pb_mid]
                        pp_s = pr_s - pa_s[:, None] * fit.direction[None, :]
                        pv_s = pp_s @ v_pre
                        ph_s = np.linalg.norm(pp_s - pv_s[:, None] * v_pre[None, :], axis=1)
                        pva_s = np.abs(pv_s)
                        in_p = int((np.sqrt(ph_s * ph_s + pva_s * pva_s) <= cfg.holder_separation.body_radius_m).sum())
                        lsh_p = int((
                            (ph_s >= float(ab_pre.lateral_shell_inner_m))
                            & (ph_s <= float(ab_pre.lateral_shell_outer_m))
                            & (pva_s <= float(ab_pre.lateral_shell_vert_m))
                        ).sum())
                        if lsh_p >= 6 and (lsh_p / max(in_p, 1)) > float(ab_pre.max_lateral_shell_ratio) * 1.35:
                            return None

    # Re-gather all foreground points along the refined axis up to +-axis_expand_half_len_m.
    # S0.2: when `catenary_two_stage_enabled=True` (airborne preset), use the gravity-horizontal
    # narrow-lateral / wide-vertical two-stage catenary recollection (with pre-fit tower stripping
    # and 3D curve orthogonal residual selection) so large-sag (4.5 m) and tower-cluttered wires
    # are never truncated by the coarse straight chord.
    # Ground playground (`catenary_two_stage_enabled=False`, `catenary_max_sag_m=1.50`) executes
    # the exact original cylindrical path bit-for-bit.
    hl1 = cfg.proposal.axis_expand_half_len_m
    r1 = cfg.refine.corridor_radius_m
    two_stage_cat = (
        bool(getattr(cfg.refine, "catenary_two_stage_enabled", False))
        and bool(getattr(cfg.refine, "catenary_enabled", True))
        and (not bool(cfg.holder_separation.enabled))
    )
    large_sag_airborne_cat = (
        bool(getattr(cfg.refine, "catenary_enabled", True))
        and (not bool(cfg.holder_separation.enabled))
        and float(getattr(cfg.refine, "catenary_max_sag_m", 1.50)) > 2.0
    )
    cat_slab_body_idx: np.ndarray | None = None
    two_stage_res = None
    if two_stage_cat:
        two_stage_res = fit_two_stage_catenary_corridor(
            fg_xyz,
            fit.point_on_line,
            fit.direction,
            cfg.refine,
            up_vector=up_vector,
            axis_expand_half_len_m=hl1,
            body_max_gap_m=cfg.holder_separation.body_max_gap_m,
            strip_vertical_columns=(cfg.airborne is not None),
        )
        if two_stage_res is not None and two_stage_res.inlier_indices.size >= cfg.refine.min_inlier_points:
            cat_slab_body_idx = two_stage_res.inlier_indices
            refined_corridor = two_stage_res.inlier_indices
        else:
            refined_corridor = np.empty((0,), dtype=np.int64)
    if not two_stage_cat or cat_slab_body_idx is None:
        pa1 = fit.point_on_line - hl1 * fit.direction
        pb1 = fit.point_on_line + hl1 * fit.direction
        z_slab = max(r1, 0.80 * float(cfg.refine.catenary_max_sag_m)) if large_sag_airborne_cat else r1
        b1 = (
            (fg_xyz[:, 0] >= min(pa1[0], pb1[0]) - z_slab) & (fg_xyz[:, 0] <= max(pa1[0], pb1[0]) + z_slab)
            & (fg_xyz[:, 1] >= min(pa1[1], pb1[1]) - z_slab) & (fg_xyz[:, 1] <= max(pa1[1], pb1[1]) + z_slab)
            & (fg_xyz[:, 2] >= min(pa1[2], pb1[2]) - z_slab) & (fg_xyz[:, 2] <= max(pa1[2], pb1[2]) + z_slab)
        )
        if np.any(b1):
            b1_idx = np.flatnonzero(b1)
            rel1 = fg_xyz[b1_idx] - fit.point_on_line[None, :]
            al1 = rel1 @ fit.direction
            in_len1 = np.abs(al1) <= hl1
            if np.any(in_len1):
                sub_pos1 = np.flatnonzero(in_len1)
                sub1 = rel1[sub_pos1]
                al_sub1 = al1[sub_pos1]
                or1_sq = np.einsum("ij,ij->i", sub1, sub1) - al_sub1 * al_sub1
                refined_corridor = b1_idx[sub_pos1[or1_sq <= (r1 * r1)]]
                if large_sag_airborne_cat and not two_stage_cat:
                    perp1 = sub1 - al_sub1[:, None] * fit.direction[None, :]
                    v_ax1 = up_vector - float(up_vector @ fit.direction) * fit.direction
                    v_ax1_n = float(np.linalg.norm(v_ax1))
                    if v_ax1_n >= 0.25:
                        v_ax1 = v_ax1 / v_ax1_n
                        v_off1 = perp1 @ v_ax1
                        lat_sq1 = np.maximum(0.0, or1_sq - v_off1 * v_off1)
                        slab_sel = (lat_sq1 <= (r1 * r1)) & (np.abs(v_off1) <= z_slab)
                        slab_idx = b1_idx[sub_pos1[slab_sel]]
                        if slab_idx.size >= max(cfg.refine.min_inlier_points, 8) and float(np.ptp(v_off1[slab_sel])) >= 1.10:
                            slab_pts = fg_xyz[slab_idx]
                            pre_cat = fit_catenary_parabola(
                                slab_pts,
                                slab_pts.mean(axis=0),
                                fit.direction,
                                up_vector=up_vector,
                                min_sag_m=float(cfg.refine.catenary_min_sag_m),
                                max_sag_m=float(cfg.refine.catenary_max_sag_m),
                                min_rms_improvement_ratio=float(cfg.refine.catenary_min_rms_improvement_ratio),
                            )
                            if pre_cat.used_catenary and pre_cat.catenary_coeffs is not None and pre_cat.catenary_sag_m >= 0.65:
                                sl_rel = slab_pts - slab_pts.mean(axis=0)[None, :]
                                d_c = fit.direction if (fit.direction[0] > 0 or (abs(fit.direction[0]) < 1e-6 and fit.direction[1] > 0)) else -fit.direction
                                sl_al = sl_rel @ d_c
                                sl_s_mid = 0.5 * (float(sl_al.min()) + float(sl_al.max()))
                                sl_sc = sl_al - sl_s_mid
                                sl_perp = sl_rel - sl_al[:, None] * d_c[None, :]
                                va_c = up_vector - float(up_vector @ d_c) * d_c
                                va_c = va_c / max(float(np.linalg.norm(va_c)), 1e-12)
                                la_c = np.cross(d_c, va_c)
                                la_c = la_c / max(float(np.linalg.norm(la_c)), 1e-12)
                                ca, cb, cc = pre_cat.catenary_coeffs
                                z_pred = ca * sl_sc * sl_sc + cb * sl_sc + cc
                                dz_curve = (sl_perp @ va_c) - z_pred
                                lat_curve = sl_perp @ la_c
                                curve_dist = np.sqrt(dz_curve * dz_curve + lat_curve * lat_curve)
                                tight_cat = slab_idx[curve_dist <= r1]
                                if tight_cat.size >= cfg.refine.min_inlier_points:
                                    tc_al = (fg_xyz[tight_cat] - fit.point_on_line[None, :]) @ d_c
                                    ord_tc = np.argsort(tc_al)
                                    s_tc = tc_al[ord_tc]
                                    brks = np.flatnonzero(np.diff(s_tc) > cfg.holder_separation.body_max_gap_m) + 1
                                    sts = np.concatenate(([0], brks))
                                    ens = np.concatenate((brks, [len(s_tc)]))
                                    best_seg = max(zip(sts.tolist(), ens.tolist()), key=lambda se: (float(s_tc[se[1] - 1] - s_tc[se[0]]), se[1] - se[0]))
                                    cat_slab_body_idx = tight_cat[ord_tc[best_seg[0]:best_seg[1]]]
                                    if cat_slab_body_idx.size >= cfg.refine.min_inlier_points:
                                        refined_corridor = cat_slab_body_idx
            else:
                refined_corridor = np.empty((0,), dtype=np.int64)
        else:
            refined_corridor = np.empty((0,), dtype=np.int64)
    if refined_corridor.size < cfg.refine.min_inlier_points:
        refined_corridor = fit.inlier_indices

    # Airborne transmission-tower endpoint trimming (airborne preset only; bypassed in ground mode
    # and skipped when two_stage_cat already performed continuous vertical-column tower stripping):
    if (
        cfg.airborne is not None
        and cat_slab_body_idx is None
        and refined_corridor.size >= cfg.refine.min_inlier_points
        and len(fg_xyz) >= 20
        and float(np.ptp(fg_xyz @ up_vector)) > 4.5
    ):
        rc_pts = fg_xyz[refined_corridor]
        rc_al = (rc_pts - fit.point_on_line[None, :]) @ fit.direction
        s_lo_t, s_hi_t = float(rc_al.min()), float(rc_al.max())
        if (s_hi_t - s_lo_t) >= 8.0:
            # Find tall vertical columns in the local neighborhood of the corridor
            fg_rel_t = fg_xyz - fit.point_on_line[None, :]
            fg_al_t = fg_rel_t @ fit.direction
            near_ax_t = (fg_al_t >= s_lo_t - 4.0) & (fg_al_t <= s_hi_t + 4.0)
            if np.any(near_ax_t):
                sub_t_idx = np.flatnonzero(near_ax_t)
                sub_t_rel = fg_rel_t[sub_t_idx]
                sub_t_al = fg_al_t[sub_t_idx]
                sub_t_perp = sub_t_rel - sub_t_al[:, None] * fit.direction[None, :]
                sub_t_v = sub_t_perp @ up_vector
                sub_t_h = np.linalg.norm(sub_t_perp - sub_t_v[:, None] * up_vector[None, :], axis=1)
                near_lat_t = sub_t_h <= 4.0
                if np.any(near_lat_t):
                    t_al = sub_t_al[near_lat_t]
                    t_z = fg_xyz[sub_t_idx[near_lat_t]] @ up_vector
                    bin_w_t = 3.5
                    b_ids_t = np.floor((t_al - (s_lo_t - 4.0)) / bin_w_t).astype(np.int64)
                    tower_bins: set[int] = set()
                    for ub in np.unique(b_ids_t).tolist():
                        bm = b_ids_t == ub
                        if int(np.count_nonzero(bm)) >= 5 and float(np.ptp(t_z[bm])) > 4.5:
                            tower_bins.add(ub - 1)
                            tower_bins.add(ub)
                            tower_bins.add(ub + 1)
                    if tower_bins:
                        rc_bins = np.floor((rc_al - (s_lo_t - 4.0)) / bin_w_t).astype(np.int64)
                        keep_rc = np.array([int(b) not in tower_bins for b in rc_bins.tolist()], dtype=bool)
                        if int(np.count_nonzero(keep_rc)) >= cfg.refine.min_inlier_points:
                            refined_corridor = refined_corridor[keep_rc]
                            if cat_slab_body_idx is not None:
                                cat_al_t = (fg_xyz[cat_slab_body_idx] - fit.point_on_line[None, :]) @ fit.direction
                                cat_bins_t = np.floor((cat_al_t - (s_lo_t - 4.0)) / bin_w_t).astype(np.int64)
                                keep_cat_t = np.array([int(b) not in tower_bins for b in cat_bins_t.tolist()], dtype=bool)
                                if int(np.count_nonzero(keep_cat_t)) >= cfg.refine.min_inlier_points:
                                    cat_slab_body_idx = cat_slab_body_idx[keep_cat_t]
                                else:
                                    cat_slab_body_idx = None

    min_span = (
        min(cfg.support.acquire_min_span_m, cfg.support.acquire_short_wire_min_span_m)
        if is_acquisition
        else cfg.support.min_span_m
    )
    # Lossless cheap early rejections before expensive 3D holder separation:
    # body_support_indices is strictly a subset of refined_corridor (since body_radius_m <= corridor_radius_m).
    if is_acquisition and window_frames_actual >= 3 and fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz):
        if len(set(fg_frame_ids[refined_corridor].tolist())) < cfg.support.min_unique_frames:
            return None
    if refined_corridor.size >= 2:
        al_corr = (fg_xyz[refined_corridor] - fit.point_on_line[None, :]) @ fit.direction
        s_lo_c, s_hi_c = float(al_corr.min()), float(al_corr.max())
        span_c = s_hi_c - s_lo_c
        if span_c < min_span:
            return None
        # Lossless mid-body vertical-air-shell pre-rejection during acquisition:
        # holders reside near [s_lo, s_lo+1.8] and [s_hi-1.8, s_hi], so dense
        # vertical clutter filling the central mid-span (joggers/crowds/trees)
        # cannot pass post-holder vertical_shell_ratio <= max_vertical_shell_ratio.
        if is_acquisition and span_c >= 1.8 and refined_corridor.size >= 12 and cat_slab_body_idx is None:
            pad_c = min(1.5, 0.25 * span_c)
            if (s_hi_c - s_lo_c) > 2.0 * pad_c + 0.35:
                mid_lo_c = s_lo_c + pad_c
                mid_hi_c = s_hi_c - pad_c
                p_ml = fit.point_on_line + mid_lo_c * fit.direction
                p_mh = fit.point_on_line + mid_hi_c * fit.direction
                sh_r = max(cfg.support.shell_horiz_radius_m, cfg.support.shell_outer_vert_m) + 0.1
                m_box = (
                    (fg_xyz[:, 0] >= min(p_ml[0], p_mh[0]) - sh_r) & (fg_xyz[:, 0] <= max(p_ml[0], p_mh[0]) + sh_r)
                    & (fg_xyz[:, 1] >= min(p_ml[1], p_mh[1]) - sh_r) & (fg_xyz[:, 1] <= max(p_ml[1], p_mh[1]) + sh_r)
                    & (fg_xyz[:, 2] >= min(p_ml[2], p_mh[2]) - sh_r) & (fg_xyz[:, 2] <= max(p_ml[2], p_mh[2]) + sh_r)
                )
                if np.any(m_box):
                    mb_rel = fg_xyz[m_box] - fit.point_on_line[None, :]
                    mb_al = mb_rel @ fit.direction
                    in_mid_c = (mb_al >= mid_lo_c) & (mb_al <= mid_hi_c)
                    if np.any(in_mid_c):
                        sr_c = mb_rel[in_mid_c]
                        sa_c = mb_al[in_mid_c]
                        perp_c = sr_c - sa_c[:, None] * fit.direction[None, :]
                        v_s = perp_c @ up_vector
                        v_a = np.abs(v_s)
                        p_n2 = np.einsum("ij,ij->i", perp_c, perp_c)
                        h_a2 = np.maximum(0.0, p_n2 - v_s * v_s)
                        in_cnt_c = int((p_n2 <= (cfg.holder_separation.body_radius_m ** 2)).sum())
                        sh_cnt_c = int((
                            (h_a2 <= (cfg.support.shell_horiz_radius_m ** 2))
                            & (v_a > cfg.support.shell_inner_vert_m)
                            & (v_a <= cfg.support.shell_outer_vert_m)
                        ).sum())
                        if sh_cnt_c >= 8 and (sh_cnt_c / max(in_cnt_c, 1)) > max(0.75, cfg.support.max_vertical_shell_ratio * 2.4):
                            return None
    raw_pts = fg_xyz if raw_fg_xyz is None else np.asarray(raw_fg_xyz, dtype=np.float64)
    if len(raw_pts) != len(fg_xyz):
        raise ValueError("raw_fg_xyz length must match fg_xyz")
    if bg_adj_mask is not None and refined_corridor.size >= 4:
        if float(bg_adj_mask[refined_corridor].mean()) > 0.78:
            return None
    elif background is not None and background.ready and refined_corridor.size >= 4:
        if background.background_adjacent_ratio(raw_pts[refined_corridor]) > 0.88:
            return None

    if cat_slab_body_idx is not None and cat_slab_body_idx.size >= cfg.refine.min_inlier_points:
        from .holder_separation import HolderSeparationResult
        sep = HolderSeparationResult(
            ok=True,
            reject_reason=None,
            measured_segment_m=None,
            extrapolated_endpoints_m=None,
            body_support_indices=cat_slab_body_idx,
            holder_candidates=(),
            outside_box_support_indices=np.empty((0,), dtype=np.int64),
            mid_body_density_per_m=float(cat_slab_body_idx.size),
        )
    else:
        sep = separate_holders_and_body(
            fg_xyz,
            refined_corridor,
            fit.point_on_line,
            fit.direction,
            cfg.holder_separation,
            up_vector=up_vector,
        )
    if not sep.ok or sep.body_support_indices.size < cfg.refine.min_inlier_points:
        return None

    body_xyz = fg_xyz[sep.body_support_indices]
    # Multi-frame persistence gate: a 5+ frame window candidate supported by only
    # a single scan-line streak frame is rejected during acquisition.
    unique_frame_count = 1
    if fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz):
        unique_frame_count = len(set(fg_frame_ids[sep.body_support_indices].tolist()))
        if is_acquisition and window_frames_actual >= 3 and unique_frame_count < cfg.support.min_unique_frames:
            return None

    # Re-polish direction on the pure holder-free wire body so holders never skew the axis.
    body_center = body_xyz.mean(axis=0)
    b_cent = body_xyz - body_center
    _, b_evecs = np.linalg.eigh(b_cent.T @ b_cent)
    polished_dir = b_evecs[:, -1]
    polished_dir /= max(float(np.linalg.norm(polished_dir)), 1e-12)
    if float(polished_dir @ fit.direction) < 0.0:
        polished_dir = -polished_dir
    if abs(float(polished_dir @ up_vector)) > cfg.proposal.max_vertical_cos:
        return None

    min_bins = cfg.support.min_occupied_bins if is_acquisition else cfg.support.tracking_min_occupied_bins
    # During active local-corridor tracking of a confirmed wire, allow modest lateral sway
    # while keeping vertical thickness strictly bounded (prevents 75 m far-range clutter tilt).
    trk_local = (not is_acquisition) and proposal_kind.startswith("local_corridor")
    support = evaluate_playground_wire_support(
        body_xyz,
        body_center,
        polished_dir,
        cfg.support,
        up_vector=up_vector,
        max_vertical_cos=cfg.proposal.max_vertical_cos,
        min_span_override_m=min_span,
        min_occupied_bins_override=min_bins,
        max_lateral_spread_override_m=(max(cfg.support.max_bin_lateral_spread_m, 1.20) if trk_local else None),
        max_vertical_spread_override_m=None,
    )
    cat_fit = None
    if getattr(cfg.refine, "catenary_enabled", True) and support.measured_segment_m is not None and support.center_m is not None:
        if (
            two_stage_res is not None
            and cat_slab_body_idx is not None
            and abs(float(polished_dir @ two_stage_res.direction)) >= 0.9999
        ):
            cat_fit = two_stage_res.catenary
        else:
            min_sag_eff = (
                float(getattr(cfg.refine, "catenary_min_trigger_sag_m", cfg.refine.catenary_min_sag_m))
                if two_stage_cat
                else float(getattr(cfg.refine, "catenary_min_sag_m", 0.08))
            )
            cat_fit = fit_catenary_parabola(
                body_xyz,
                body_center,
                polished_dir,
                up_vector=up_vector,
                min_sag_m=min_sag_eff,
                max_sag_m=float(getattr(cfg.refine, "catenary_max_sag_m", 1.50)),
                min_rms_improvement_ratio=float(getattr(cfg.refine, "catenary_min_rms_improvement_ratio", 0.85)),
                min_points=max(cfg.refine.min_inlier_points, 6) if two_stage_cat else 8,
            )

    if not support.ok or support.measured_segment_m is None or support.center_m is None:
        # Dual straight / parabolic catenary acceptance: if straight-line check
        # rejected ONLY due to RMS/P95/sag (or curve-induced lateral spread when
        # two-stage catenary mode is enabled) on a genuinely sagging thin wire,
        # accept under the catenary curve model when curve-corrected residuals are tight.
        cat_rescued = False
        allowed_cat_rejects = (
            {"FIT_REJECTED", "EXCESSIVE_SAG", "LATERAL_SPREAD"}
            if two_stage_cat
            else {"FIT_REJECTED", "EXCESSIVE_SAG"}
        )
        if (
            cat_fit is not None
            and cat_fit.used_catenary
            and support.measured_segment_m is not None
            and support.center_m is not None
            and support.reject_counts
            and set(support.reject_counts.keys()).issubset(allowed_cat_rejects)
        ):
            rms_lim_cat = max(
                cfg.support.max_rms_orthogonal_m,
                cfg.support.max_rms_per_m * float(support.center_range_m or support.span_m),
            )
            cat_p95_val = (
                float(cat_fit.catenary_p95_m)
                if cat_fit.catenary_p95_m is not None
                else float(cat_fit.catenary_rms_m)
            )
            p95_ok = (not two_stage_cat) or (cat_p95_val <= float(cfg.support.max_p95_orthogonal_m))
            if (
                cat_fit.catenary_rms_m <= rms_lim_cat
                and p95_ok
                and cat_fit.catenary_sag_m <= float(getattr(cfg.refine, "catenary_max_sag_m", 1.50))
                and support.max_bin_vertical_spread_m <= cfg.support.max_body_vertical_spread_m
            ):
                cat_rescued = True
        if not cat_rescued:
            return None

    # Vertical empty-air shell check: kills cyclists/pedestrians/crowds/walls while
    # preserving horizontally running thin wires. When a high-sag airborne catenary
    # is fitted (catenary_max_sag_m > 2.0), evaluate the vertical shell relative to the
    # curved wire profile so a 4.5 m sagging span never flags its own endpoints/apex as clutter.
    holder_idx_set = {i for h in sep.holder_candidates for i in h.source_indices}
    if (
        large_sag_airborne_cat
        and cat_fit is not None
        and cat_fit.used_catenary
        and cat_fit.catenary_coeffs is not None
    ):
        d_sh = polished_dir if (polished_dir[0] > 0 or (abs(polished_dir[0]) < 1e-6 and polished_dir[1] > 0)) else -polished_dir
        b_al_sh = (body_xyz - body_center[None, :]) @ d_sh
        s_lo_sh, s_hi_sh = float(b_al_sh.min()), float(b_al_sh.max())
        s_mid_sh = 0.5 * (s_lo_sh + s_hi_sh)
        v_sh = up_vector - float(up_vector @ d_sh) * d_sh
        v_sh = v_sh / max(float(np.linalg.norm(v_sh)), 1e-12)
        all_rel_sh = fg_xyz - body_center[None, :]
        all_al_sh = all_rel_sh @ d_sh
        in_span_sh = (all_al_sh >= s_lo_sh + 0.5) & (all_al_sh <= s_hi_sh - 0.5)
        if np.any(in_span_sh):
            sub_r_sh = all_rel_sh[in_span_sh]
            sub_al_sh = all_al_sh[in_span_sh]
            sub_sc_sh = sub_al_sh - s_mid_sh
            ca_s, cb_s, cc_s = cat_fit.catenary_coeffs
            z_curve_sh = ca_s * sub_sc_sh * sub_sc_sh + cb_s * sub_sc_sh + cc_s
            perp_sh = sub_r_sh - sub_al_sh[:, None] * d_sh[None, :]
            vert_diff_sh = np.abs((perp_sh @ v_sh) - z_curve_sh)
            horiz_vec_sh = perp_sh - (perp_sh @ v_sh)[:, None] * v_sh[None, :]
            horiz_abs_sh = np.linalg.norm(horiz_vec_sh, axis=1)
            in_cnt_sh = int((np.sqrt(horiz_abs_sh ** 2 + vert_diff_sh ** 2) <= cfg.holder_separation.body_radius_m).sum())
            sh_cnt_sh = int((
                (horiz_abs_sh <= cfg.support.shell_horiz_radius_m)
                & (vert_diff_sh > cfg.support.shell_inner_vert_m)
                & (vert_diff_sh <= cfg.support.shell_outer_vert_m)
            ).sum())
            shell_ratio = float(sh_cnt_sh / max(in_cnt_sh, 1))
            shell_cnt, inner_cnt = sh_cnt_sh, in_cnt_sh
        else:
            shell_ratio, shell_cnt, inner_cnt = 0.0, 0, 0
    else:
        shell_ratio, shell_cnt, inner_cnt = _vertical_shell_clutter_ratio(
            fg_xyz, body_xyz, body_center, polished_dir, up_vector, holder_idx_set, cfg,
            is_acquisition=is_acquisition,
        )
    if shell_ratio > cfg.support.max_vertical_shell_ratio:
        return None

    # Open-air 3D cylindrical lateral empty-air shell check (airborne preset only;
    # bypassed when cfg.airborne is None so ground playground modes stay 100% bit-exact).
    # Rejects 2D sloped mountain ridges / terrain surfaces / canopy tops while keeping
    # 3-phase parallel power lines (3.5 m spacing > lateral_shell_outer_m=2.75 m) untouched.
    if cfg.airborne is not None and cfg.airborne.lateral_shell_check_enabled:
        ab_sh = cfg.airborne
        d_lat = polished_dir if (polished_dir[0] > 0 or (abs(polished_dir[0]) < 1e-6 and polished_dir[1] > 0)) else -polished_dir
        b_al_l = (body_xyz - body_center[None, :]) @ d_lat
        s_lo_l, s_hi_l = float(b_al_l.min()), float(b_al_l.max())
        s_mid_l = 0.5 * (s_lo_l + s_hi_l)
        v_lat = up_vector - float(up_vector @ d_lat) * d_lat
        v_lat_n = float(np.linalg.norm(v_lat))
        if v_lat_n >= 0.25:
            v_lat = v_lat / v_lat_n
            rel_l = fg_xyz - body_center[None, :]
            al_l = rel_l @ d_lat
            in_span_l = (al_l >= s_lo_l + 0.5) & (al_l <= s_hi_l - 0.5)
            if np.any(in_span_l):
                sr_l = rel_l[in_span_l]
                sa_l = al_l[in_span_l]
                perp_l = sr_l - sa_l[:, None] * d_lat[None, :]
                v_off_l = perp_l @ v_lat
                if cat_fit is not None and cat_fit.used_catenary and cat_fit.catenary_coeffs is not None:
                    ca_l, cb_l, cc_l = cat_fit.catenary_coeffs
                    sc_l = sa_l - s_mid_l
                    v_off_l = v_off_l - (ca_l * sc_l * sc_l + cb_l * sc_l + cc_l)
                h_vec_l = perp_l - (perp_l @ v_lat)[:, None] * v_lat[None, :]
                h_dist_l = np.linalg.norm(h_vec_l, axis=1)
                v_abs_l = np.abs(v_off_l)
                inner_l = int((np.sqrt(h_dist_l * h_dist_l + v_abs_l * v_abs_l) <= cfg.holder_separation.body_radius_m).sum())
                lat_sh_cnt = int((
                    (h_dist_l >= float(ab_sh.lateral_shell_inner_m))
                    & (h_dist_l <= float(ab_sh.lateral_shell_outer_m))
                    & (v_abs_l <= float(ab_sh.lateral_shell_vert_m))
                ).sum())
                if lat_sh_cnt >= 4 and (lat_sh_cnt / max(inner_l, 1)) > float(ab_sh.max_lateral_shell_ratio):
                    return None

    # Horizontal static-background adjacency check: MUST run strictly on unshifted
    # raw coordinates so deskewed motion compensation never lets distant static
    # wall/fence leakage escape background voxel adjacency.
    raw_body_pts = raw_pts[sep.body_support_indices]

    # Spatio-temporal detrended runner-smear filter: rejects single moving
    # runners/cyclists whose multi-frame trail mimics a straight line, while
    # preserving static, radial, and axially moving thin wires (whose instantaneous
    # detrended span remains >= physical wire length).
    smear_corr = 0.0
    smear_det_span = float(support.span_m)
    skip_smear_for_tracked_wire = (
        (not is_acquisition)
        and proposal_kind.startswith("local_corridor")
        and (
            len(sep.holder_candidates) >= 1
            or (support.rms_orthogonal_m <= 0.20 and support.linearity >= 0.90)
        )
    )
    if (
        cfg.support.motion_smear_reject_enabled
        and not skip_smear_for_tracked_wire
        and fg_point_times is not None
        and len(fg_point_times) == len(fg_xyz)
    ):
        body_times = fg_point_times[sep.body_support_indices]
        body_fids = (
            fg_frame_ids[sep.body_support_indices]
            if (fg_frame_ids is not None and len(fg_frame_ids) == len(fg_xyz))
            else None
        )
        smear = evaluate_motion_smear(
            raw_body_pts,
            body_times,
            polished_dir,
            cfg.support,
            frame_ids=body_fids,
        )
        if smear.is_smear:
            return None
        smear_corr = smear.abs_corr_st
        smear_det_span = smear.detrended_span_m

    # Candidate-level ground clearance on unshifted body support strictly inside
    # the verified reliable ground range (never filters when GROUND_UNKNOWN).
    if (
        ground_model is not None
        and ground_model.is_usable
        and cfg.ground.apply_ground_clearance_when_reliable
        and cfg.ground.ground_clearance_m > 0.0
    ):
        body_h = ground_model.signed_heights(raw_body_pts)
        if body_h is not None and body_h.size > 0:
            max_rel = ground_model.reliable_max_range_m or cfg.ground.range_bounds_m[1]
            med_r = float(np.median(np.linalg.norm(raw_body_pts, axis=1)))
            if med_r <= max_rel:
                if float(np.median(body_h)) < cfg.ground.ground_clearance_m:
                    return None
                # Reject tilted ground-piercing clutter whose endpoints dip below ground.
                seg_pts = np.asarray(support.measured_segment_m, dtype=np.float64)
                seg_h = ground_model.signed_heights(seg_pts)
                if seg_h is not None and (
                    float(seg_h.mean()) < cfg.ground.ground_clearance_m
                    or float(seg_h.min()) < -0.05
                ):
                    return None

    bg_adj = 0.0
    if bg_adj_mask is not None:
        b_idx_adj = sep.body_support_indices
        bg_adj = float(bg_adj_mask[b_idx_adj].mean()) if b_idx_adj.size > 0 else 0.0
        if bg_adj > cfg.support.max_bg_adjacent_ratio:
            return None
    elif background is not None and background.ready:
        bg_adj = background.background_adjacent_ratio(raw_body_pts)
        if bg_adj > cfg.support.max_bg_adjacent_ratio:
            return None

    if is_acquisition:
        if support.support_point_count < cfg.refine.acquire_min_points:
            return None
        pts_per_frame = support.support_point_count / max(1, window_frames_actual)
        if pts_per_frame < cfg.refine.acquire_min_density_per_frame:
            return None
        # Reject vertically thick multi-pedestrian / near-track clutter during
        # initial acquisition while accounting for far-range beam divergence (>= 60 m).
        far_acq = (
            support.center_range_m is not None
            and float(getattr(cfg.support, "far_acquire_range_m", 60.0))
            <= float(support.center_range_m)
            <= float(getattr(cfg.window, "relock_far_max_range_m", 95.0))
        )
        acq_vsp_cfg = (
            float(getattr(cfg.support, "far_acquire_max_body_vertical_spread_m", cfg.support.acquire_max_body_vertical_spread_m))
            if far_acq
            else cfg.support.acquire_max_body_vertical_spread_m
        )
        if support.max_bin_vertical_spread_m > min(cfg.support.max_body_vertical_spread_m, acq_vsp_cfg):
            return None
        if support.span_m < cfg.support.acquire_min_span_m:
            # Gated short-wire acquisition (e.g. ~2.25 m bare rope between two holders
            # ~3.45 m apart): accept ONLY with dual-holder bracketing OR ultra-clean
            # truly-unheld thin-wire geometry on a mature window (>= 8 frames) so
            # 1-holder partial scans of longer wires (or short clutter) never lock early.
            holder_span_m = 0.0
            if len(sep.holder_candidates) >= 2:
                h_s = sorted(
                    float((np.asarray(h.centroid_m, dtype=np.float64) - body_center) @ polished_dir)
                    for h in sep.holder_candidates
                )
                holder_span_m = h_s[-1] - h_s[0]
            short_vsp_limit = (
                float(getattr(cfg.support, "far_acquire_short_wire_max_vspread_m", cfg.support.acquire_short_wire_max_vspread_m))
                if (far_acq and shell_ratio <= 0.15 and bg_adj <= 0.15)
                else cfg.support.acquire_short_wire_max_vspread_m
            )
            dual_holder_short = (
                len(sep.holder_candidates) >= 2
                and holder_span_m >= cfg.support.acquire_short_wire_min_holder_span_m
                and support.rms_orthogonal_m <= cfg.support.acquire_short_wire_max_rms_m
                and support.max_bin_vertical_spread_m <= short_vsp_limit
                and shell_ratio <= 0.18
                and bg_adj <= 0.25
            )
            min_clean_frames = min(max(1, window_frames_actual), max(cfg.support.min_unique_frames, 3))
            clean_unheld_short = (
                len(sep.holder_candidates) == 0
                and window_frames_actual >= 8
                and support.rms_orthogonal_m <= cfg.support.acquire_short_wire_clean_max_rms_m
                and support.linearity >= cfg.support.acquire_short_wire_clean_min_linearity
                and support.coverage_fraction >= cfg.support.acquire_short_wire_clean_min_coverage
                and support.max_bin_vertical_spread_m <= 0.20
                and shell_ratio <= 0.12
                and bg_adj <= 0.15
                and (fg_frame_ids is None or unique_frame_count >= min_clean_frames)
            )
            if not (dual_holder_short or clean_unheld_short):
                return None

    body_i_raw_med = None
    body_i_norm_med = None
    body_i_norm_std = None
    if fg_intensity_raw is not None and len(fg_intensity_raw) == len(fg_xyz):
        b_ir = fg_intensity_raw[sep.body_support_indices]
        if b_ir.size > 0:
            fin_ir = b_ir[np.isfinite(b_ir)]
            if fin_ir.size > 0:
                s_ir = np.sort(fin_ir)
                m_ir = s_ir.size >> 1
                med_ir = float(s_ir[m_ir]) if (s_ir.size & 1) else 0.5 * float(s_ir[m_ir - 1] + s_ir[m_ir])
                body_i_raw_med = round(med_ir, 3)
    if fg_intensity_norm is not None and len(fg_intensity_norm) == len(fg_xyz):
        b_in = fg_intensity_norm[sep.body_support_indices]
        if b_in.size > 0:
            fin_in = b_in[np.isfinite(b_in)]
            if fin_in.size > 0:
                s_in = np.sort(fin_in)
                m_in = s_in.size >> 1
                med_in = float(s_in[m_in]) if (s_in.size & 1) else 0.5 * float(s_in[m_in - 1] + s_in[m_in])
                body_i_norm_med = round(med_in, 3)
                body_i_norm_std = round(float(np.std(fin_in)), 3)

    return {
        "proposal_kind": proposal_kind,
        "center_m": list(support.center_m),
        "direction": list(support.direction),
        "measured_segment_m": [list(support.measured_segment_m[0]), list(support.measured_segment_m[1])],
        "extrapolated_endpoints_m": (
            [list(sep.extrapolated_endpoints_m[0]), list(sep.extrapolated_endpoints_m[1])]
            if sep.extrapolated_endpoints_m is not None else None
        ),
        "span_m": float(support.span_m),
        "center_range_m": float(support.center_range_m),
        "nearest_distance_m": float(support.nearest_distance_m),
        "rms_orthogonal_m": float(cat_fit.catenary_rms_m if (cat_fit is not None and cat_fit.used_catenary) else support.rms_orthogonal_m),
        "straight_rms_orthogonal_m": float(support.rms_orthogonal_m),
        "p95_orthogonal_m": float(
            cat_fit.catenary_p95_m
            if (two_stage_cat and cat_fit is not None and cat_fit.used_catenary and cat_fit.catenary_p95_m is not None)
            else support.p95_orthogonal_m
        ),
        "sag_amplitude_m": (
            float(cat_fit.catenary_sag_m)
            if (cat_fit is not None and cat_fit.used_catenary)
            else (None if support.sag_amplitude_m is None else float(support.sag_amplitude_m))
        ),
        "curve_model": cat_fit.curve_model if cat_fit is not None else "STRAIGHT",
        "catenary_sag_m": round(float(cat_fit.catenary_sag_m), 4) if cat_fit is not None else 0.0,
        "catenary_rms_m": round(float(cat_fit.catenary_rms_m), 4) if (cat_fit is not None and cat_fit.used_catenary) else None,
        "catenary_apex_m": list(cat_fit.catenary_apex_m) if (cat_fit is not None and cat_fit.catenary_apex_m is not None) else None,
        "catenary_coeffs": list(cat_fit.catenary_coeffs) if (cat_fit is not None and cat_fit.catenary_coeffs is not None) else None,
        "coverage_fraction": float(support.coverage_fraction),
        "largest_internal_gap_m": float(support.largest_internal_gap_m),
        "max_bin_lateral_spread_m": float(support.max_bin_lateral_spread_m),
        "max_bin_vertical_spread_m": float(support.max_bin_vertical_spread_m),
        "support_density_per_m": float(support.support_density_per_m),
        "support_point_count": int(support.support_point_count),
        "occupied_bins": int(support.occupied_bins),
        "unique_frame_count": int(unique_frame_count),
        "vertical_shell_ratio": round(float(shell_ratio), 4),
        "bg_adjacent_ratio": round(float(bg_adj), 4),
        "motion_smear_corr": round(float(smear_corr), 4),
        "motion_smear_detrended_span_m": round(float(smear_det_span), 4),
        "linearity": float(support.linearity),
        "intensity_raw_median": body_i_raw_med,
        "intensity_norm_median": body_i_norm_med,
        "intensity_norm_std": body_i_norm_std,
        "holder_candidates": [h.to_dict() for h in sep.holder_candidates],
        "body_support_fg_indices": sep.body_support_indices,
        "outside_box_fg_indices": sep.outside_box_support_indices,
        "outside_box_count": int(sep.outside_box_support_indices.size),
    }


def detect_playground_foreground_candidates(
    fg_xyz: np.ndarray,
    cfg: PlaygroundWireConfig,
    *,
    ground_model: GroundModel | None = None,
    is_acquisition: bool = True,
    window_frames_actual: int = 5,
    search_subset_mask: np.ndarray | None = None,
    fg_frame_ids: np.ndarray | None = None,
    fg_point_times: np.ndarray | None = None,
    fg_intensity_raw: np.ndarray | None = None,
    fg_intensity_norm: np.ndarray | None = None,
    background: OnlineVoxelBackground | None = None,
    raw_fg_xyz: np.ndarray | None = None,
    precomputed_bg_adj_mask: np.ndarray | None = None,
    disable_hough: bool = False,
) -> tuple[list[dict], dict]:
    """Run prior-free M2 proposals + refinement + holder separation + validation."""
    pts = np.asarray(fg_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < cfg.refine.min_inlier_points:
        return [], {"deduped_proposals": 0, "accepted_candidates": 0}
    xyz = pts[:, :3]
    raw_pts = xyz if raw_fg_xyz is None else np.asarray(raw_fg_xyz, dtype=np.float64)[:, :3]
    if len(raw_pts) != len(xyz):
        raise ValueError("raw_fg_xyz length must match fg_xyz")
    up = ground_model.up_vector if (ground_model is not None and ground_model.is_usable) else np.array([0.0, 0.0, 1.0])

    # Apply optional ground-clearance filter ONLY when ground is usable AND strictly
    # inside reliable_max_range_m (never silently hard-filter when GROUND_UNKNOWN).
    # Evaluate clearance on unshifted raw_pts so shifting never bypasses ground filtering.
    work_mask = np.isfinite(xyz).all(axis=1) & np.isfinite(raw_pts).all(axis=1)
    if search_subset_mask is not None:
        work_mask = work_mask & np.asarray(search_subset_mask, dtype=bool)
    if (
        ground_model is not None
        and ground_model.is_usable
        and cfg.ground.apply_ground_clearance_when_reliable
        and cfg.ground.ground_clearance_m > 0.0
    ):
        heights = ground_model.signed_heights(raw_pts)
        if heights is not None:
            r = np.linalg.norm(raw_pts, axis=1)
            max_rel = ground_model.reliable_max_range_m or cfg.ground.range_bounds_m[1]
            below_ground = (r <= max_rel) & (heights < cfg.ground.ground_clearance_m)
            work_mask = work_mask & (~below_ground)

    work_idx = np.flatnonzero(work_mask)
    if work_idx.size < cfg.refine.min_inlier_points:
        return [], {"deduped_proposals": 0, "accepted_candidates": 0}

    # Precompute static-background adjacency mask ONCE per window (~0.25 ms) so
    # proposal seeding & candidate validation never repeat searchsorted 30x.
    bg_adj_mask: np.ndarray | None = None
    if precomputed_bg_adj_mask is not None and len(precomputed_bg_adj_mask) == len(raw_pts):
        bg_adj_mask = precomputed_bg_adj_mask
    elif background is not None and background.ready:
        bg_adj_mask = background.background_adjacent_mask(raw_pts)

    # On heavy clutter clouds (>450 foreground points, typical of Mode B before
    # OnlineStaticMap converges), strip static-background-adjacent wall/fence/canopy
    # leakage from proposal seeding while retaining the FULL cloud for refinement
    # and holder separation (lossless since valid wires require bg_adj <= 0.45).
    seed_idx = work_idx
    if bg_adj_mask is not None and work_idx.size > 450:
        non_bg = work_idx[~bg_adj_mask[work_idx]]
        if non_bg.size >= cfg.refine.min_inlier_points:
            seed_idx = non_bg

    work_xyz = xyz[seed_idx]
    prop_cfg = (
        replace(cfg.proposal, enable_hough=False)
        if (disable_hough and cfg.proposal.enable_hough)
        else cfg.proposal
    )
    proposals, prop_meta = propose_prior_free_foreground(work_xyz, prop_cfg, up_vector=up)

    # When running acquisition on a dense Mode B cloud with many proposals,
    # prioritize PCA proposals first and cap redundant evaluations after enough
    # high-quality candidates are evaluated.
    accepted: list[dict] = []
    for prop in proposals:
        # Map member indices back into fg_xyz so holder separation sees full foreground.
        global_members = seed_idx[prop.member_indices]
        if bg_adj_mask is not None and global_members.size >= 4:
            if float(bg_adj_mask[global_members].mean()) > 0.72:
                continue
        cand = _refine_and_validate_candidate(
            xyz,
            global_members,
            cfg,
            init_direction=np.asarray(prop.axis_direction, dtype=np.float64),
            init_point=np.asarray(prop.axis_point, dtype=np.float64),
            up_vector=up,
            is_acquisition=is_acquisition,
            window_frames_actual=window_frames_actual,
            proposal_kind=prop.kind,
            fg_frame_ids=fg_frame_ids,
            fg_point_times=fg_point_times,
            fg_intensity_raw=fg_intensity_raw,
            fg_intensity_norm=fg_intensity_norm,
            background=background,
            bg_adj_mask=bg_adj_mask,
            raw_fg_xyz=raw_pts,
            ground_model=ground_model,
        )
        if cand is None:
            continue
        # Deduplicate validated candidates referring to the same physical line.
        c_pt = np.asarray(cand["center_m"], dtype=np.float64)
        c_dir = np.asarray(cand["direction"], dtype=np.float64)
        duplicate_idx = None
        for idx_k, kept in enumerate(accepted):
            k_pt = np.asarray(kept["center_m"], dtype=np.float64)
            k_dir = np.asarray(kept["direction"], dtype=np.float64)
            if abs(float(c_dir @ k_dir)) >= 0.94:
                if cfg.airborne is not None:
                    diff_ck = c_pt - k_pt
                    along_ck = abs(float(diff_ck @ k_dir))
                    perp_ck = float(np.linalg.norm(diff_ck - float(diff_ck @ k_dir) * k_dir))
                    span_sum = 0.5 * (float(cand["span_m"]) + float(kept["span_m"])) + 8.0
                    if perp_ck <= 2.4 and along_ck <= span_sum:
                        duplicate_idx = idx_k
                        break
                elif float(np.linalg.norm(c_pt - k_pt)) <= 2.5:
                    duplicate_idx = idx_k
                    break
        if duplicate_idx is None:
            accepted.append(cand)
        else:
            prev = accepted[duplicate_idx]
            if (cand["occupied_bins"], cand["span_m"]) > (prev["occupied_bins"], prev["span_m"]):
                accepted[duplicate_idx] = cand

    prop_meta["accepted_candidates"] = len(accepted)
    return accepted, prop_meta


def _extract_fast_upright_blobs(
    xyz: np.ndarray,
    inorm: np.ndarray | None,
    fids: np.ndarray,
    pt_times: np.ndarray,
    bg_mask: np.ndarray | None,
    ground_model: GroundModel,
    up: np.ndarray,
    exclude_mask: np.ndarray | None,
    *,
    max_blobs: int = 8,
) -> list[dict]:
    """Fast O(N) 1.25 m XY-grid grouping for non-wire upright runner candidates (<0.3 ms)."""
    n = len(xyz)
    if n < 8:
        return []
    keep = np.ones(n, dtype=bool)
    if bg_mask is not None and len(bg_mask) == n:
        keep &= ~bg_mask
    if exclude_mask is not None and len(exclude_mask) == n:
        keep &= ~exclude_mask
    idx = np.flatnonzero(keep)
    if idx.size < 8:
        return []
    if idx.size > 1600:
        idx = idx[::max(1, idx.size // 1600)]
    sub = xyz[idx]
    cell = 1.35
    ix = np.floor(sub[:, 0] / cell).astype(np.int64)
    iy = np.floor(sub[:, 1] / cell).astype(np.int64)
    keys = ((ix + (1 << 18)) << 20) | (iy + (1 << 18))
    order = np.argsort(keys, kind="quicksort")
    sk = keys[order]
    cuts = np.flatnonzero(np.concatenate(([True], sk[1:] != sk[:-1], [True])))
    lens = np.diff(cuts)
    cand_cells = np.flatnonzero(lens >= 8)
    if cand_cells.size == 0:
        return []
    # Keep top largest blobs
    if cand_cells.size > max_blobs * 2:
        top_o = np.argsort(-lens[cand_cells])[: max_blobs * 2]
        cand_cells = cand_cells[top_o]
    heights = ground_model.signed_heights(sub) if ground_model.is_usable else (sub @ up)
    if heights is None:
        heights = sub @ up
    blobs: list[dict] = []
    for ci in cand_cells.tolist():
        loc = order[cuts[ci]:cuts[ci + 1]]
        h_loc = heights[loc]
        v_span = float(h_loc.max() - h_loc.min())
        z_mean = float(h_loc.mean())
        if v_span < 0.65 or z_mean > 2.6:
            continue
        g_idx = idx[loc]
        blobs.append({
            "xyz": xyz[g_idx],
            "intensity_norm": inorm[g_idx] if inorm is not None else None,
            "point_times_s": pt_times[g_idx],
            "frame_ids": fids[g_idx],
            "bg_adjacent_ratio": float(bg_mask[g_idx].mean()) if bg_mask is not None else 0.0,
            "nearby_upright_count": 0,
            "centroid_m": xyz[g_idx].mean(axis=0),
        })
        if len(blobs) >= max_blobs:
            break
    return blobs
