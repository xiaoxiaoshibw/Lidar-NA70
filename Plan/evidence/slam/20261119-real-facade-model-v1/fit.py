"""Fit one upright facade per selected dwell and mesh only cross-checked cells."""

import numpy as np


def initial_plane(points, xy_step, z_step, min_bands, offset_step):
    """Vote in XY using columns with returns at several distinct elevations."""
    columns = np.floor(points / [xy_step, xy_step, z_step]).astype(np.int64)
    unique = np.unique(columns, axis=0)
    xy, bands = np.unique(unique[:, :2], axis=0, return_counts=True)
    supported = bands >= min_bands
    centers = (xy[supported] + 0.5) * xy_step
    if len(centers) < 3:
        raise ValueError("Too few training columns with distinct vertical bands.")

    # Cap each column's weight so a dense strip cannot dominate the hypothesis.
    weights = np.minimum(bands[supported], 12)
    angles = np.deg2rad(np.arange(180))
    axes = np.column_stack([np.cos(angles), np.sin(angles)])
    best_score = 0
    for normal in axes:
        projected = centers @ normal
        start = projected.min()
        bins = np.rint((projected - start) / offset_step).astype(np.int64)
        votes = np.bincount(bins, weights=weights)
        index = votes.argmax()
        if votes[index] > best_score:
            best_score = votes[index]
            best_normal = normal
            best_offset = start + index * offset_step
    return best_normal, best_offset


def raster_coordinates(points, origin, tangent, step):
    lateral = (points[:, :2] - origin) @ tangent
    return np.floor(np.column_stack([lateral, points[:, 2]]) / step).astype(np.int64)


def supported_cells(cells, frames, min_frames):
    """Keep occupied planar pixels with enough distinct source frames."""
    tagged = np.unique(np.column_stack([cells, frames]), axis=0)
    occupied, frame_counts = np.unique(tagged[:, :2], axis=0, return_counts=True)
    return occupied[frame_counts >= min_frames]


def range_quantiles(points):
    return np.quantile(np.linalg.norm(points, axis=1), [0.02, 0.98]).tolist()


def fit_patch(xyz, frames, spec, config):
    """Fit with even frame IDs, then keep only cells occupied by both frame splits."""
    points = np.asarray(xyz, dtype=np.float64)
    frames = np.asarray(frames)
    if (points.ndim != 2 or points.shape[1] != 3 or frames.shape != (len(points),)
            or not np.issubdtype(frames.dtype, np.integer)):
        raise ValueError("Expected matching XYZ coordinates and integer source frame IDs.")
    bounds = np.asarray(spec["bounds"], dtype=np.float64).reshape(3, 2)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Patch ROI must have finite increasing bounds in XYZ.")
    xy_step = float(config.get("xy_cell_m", 0.7))
    z_step = float(config.get("z_band_m", 2.0))
    offset_step = float(config.get("hough_offset_m", 0.75))
    inlier = float(config.get("inlier_m", 0.75))
    raster = float(config.get("raster_m", 1.0))
    min_bands = int(config.get("min_z_bands", 4))
    min_frames = int(config.get("min_cell_frames_per_split", 1))
    if (not np.isfinite([xy_step, z_step, offset_step, inlier, raster]).all()
            or min(xy_step, z_step, offset_step, inlier, raster) <= 0 or min_bands < 2 or min_frames < 1):
        raise ValueError("Invalid patch fit or raster parameters.")

    inside = np.all((bounds[:, 0] <= points) & (points <= bounds[:, 1]), axis=1)
    train_mask = inside & (frames % 2 == 0)
    test_mask = inside & (frames % 2 != 0)
    train = points[train_mask]
    test = points[test_mask]
    if min(len(train), len(test)) < 20:
        raise ValueError("Too few returns in one frame split.")
    normal, offset = initial_plane(train, xy_step, z_step, min_bands, offset_step)

    for _ in range(2):
        near = train[np.abs(train[:, :2] @ normal - offset) <= inlier, :2]
        if len(near) < 20:
            raise ValueError("Too few training inliers for plane refinement.")
        _, axes = np.linalg.eigh(np.cov(near.T))
        refined = axes[:, 0]
        normal = refined if refined @ normal >= 0 else -refined
        offset = np.median(near @ normal)

    origin = offset * normal
    tangent = np.array([normal[1], -normal[0]])
    train_error = np.abs(train[:, :2] @ normal - offset)
    test_error = np.abs(test[:, :2] @ normal - offset)
    train_ok, test_ok = train_error <= inlier, test_error <= inlier
    train_xyz, test_xyz = train[train_ok], test[test_ok]
    train_frames = frames[train_mask][train_ok]
    test_frames = frames[test_mask][test_ok]
    train_coordinates = raster_coordinates(train_xyz, origin, tangent, raster)
    test_coordinates = raster_coordinates(test_xyz, origin, tangent, raster)
    train_cells = supported_cells(train_coordinates, train_frames, min_frames)
    test_cells = supported_cells(test_coordinates, test_frames, min_frames)
    cross_checked = set(map(tuple, train_cells)) & set(map(tuple, test_cells))
    cells = np.asarray(sorted(cross_checked), dtype=np.int64).reshape(-1, 2)
    if len(cells) < 6 or any(len(np.unique(cells[:, a])) < 2 for a in (0, 1)):
        raise ValueError("No two-dimensional patch passed the repeated-return check.")

    position = (test_xyz[:, :2] - origin) @ tangent
    q50, q95 = np.quantile(test_error[test_ok], [0.5, 0.95])
    supported_test_mask = np.array([tuple(cell) in cross_checked for cell in test_coordinates])
    test_indices = np.flatnonzero(test_mask)[test_ok][supported_test_mask]
    return {
        "origin": origin.tolist(), "tangent": tangent.tolist(), "normal": normal.tolist(),
        "cells": cells.tolist(), "raster_m": raster,
        "train_count": len(train_xyz), "test_count": len(test_xyz),
        "train_roi_count": len(train), "test_roi_count": len(test),
        "train_frame_count": int(np.unique(train_frames).size),
        "test_frame_count": int(np.unique(test_frames).size),
        "train_cell_count": len(train_cells), "test_cell_count": len(test_cells),
        "test_supported_count": len(test_indices), "test_indices": test_indices.tolist(),
        "test_residual_q50_m": float(q50), "test_residual_q95_m": float(q95),
        "test_residual_quantiles_all_m": np.quantile(test_error, [0.5, 0.95]).tolist(),
        "test_range_p02_p98_m": range_quantiles(test_xyz),
        "test_z_p02_p98_m": np.quantile(test_xyz[:, 2], [0.02, 0.98]).tolist(),
        "test_lateral_p02_p98_m": np.quantile(position, [0.02, 0.98]).tolist(),
    }
