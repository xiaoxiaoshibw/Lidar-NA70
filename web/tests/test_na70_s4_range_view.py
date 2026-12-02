"""Stage S4 / M4 unit tests: pure-NumPy 128x256x8 spherical range-view, Copy-Paste & causality."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from na70_core.semantics import (
    RANGE_VIEW_CHANNEL_NAMES,
    RANGE_VIEW_CLASS_NAMES,
    RANGE_VIEW_CLASS_TO_ID,
    RANGE_VIEW_CONTRACT_STATUS,
    CausalRangeViewProjector,
    RangeViewConfig,
    RangeViewSegmenter,
    augment_copy_paste_thin_wire,
    project_points_to_range_view,
    unproject_labels,
    unproject_probs,
)


ROOT = Path(__file__).resolve().parents[2]


def test_range_view_projection_unprojection_lossless_and_zbuffer():
    """Verify 128x256x8 tensor shape, lossless (px_v, px_u) unprojection, and closest-return z-buffer."""
    cfg = RangeViewConfig()
    assert len(RANGE_VIEW_CHANNEL_NAMES) == 8
    assert cfg.height == 128 and cfg.width == 256

    # Generate distinct grid rays inside NA70 35x70 deg FOV (one point per distinct pixel)
    rng = np.random.default_rng(42)
    az_deg = np.linspace(-30.0, 30.0, 40)
    el_deg = np.linspace(-14.0, 14.0, 20)
    pts = []
    gt_ids = []
    for i, a in enumerate(az_deg):
        for j, e in enumerate(el_deg):
            r = 40.0 + 3.0 * i + 0.5 * j
            ar, er = np.radians(a), np.radians(e)
            pts.append([r * np.cos(er) * np.cos(ar), r * np.cos(er) * np.sin(ar), r * np.sin(er)])
            gt_ids.append((i * 20 + j) % 5 + 1)
    pts_arr = np.asarray(pts, dtype=np.float64)
    gt_arr = np.asarray(gt_ids, dtype=np.int32)
    inten = rng.uniform(10.0, 200.0, size=len(pts_arr))

    proj = project_points_to_range_view(pts_arr, cfg, intensity=inten)
    assert proj.tensor_hwc.shape == (128, 256, 8)
    assert proj.tensor_chw.shape == (8, 128, 256)
    assert np.isfinite(proj.tensor_hwc).all()
    assert bool(proj.in_fov_mask.all())

    # Paint pixel label map at (px_v, px_u) and verify 100% lossless round-trip unprojection
    lmap = np.zeros((128, 256), dtype=np.int32)
    lmap[proj.px_v, proj.px_u] = gt_arr
    recovered = unproject_labels(lmap, proj.px_v, proj.px_u, proj.in_fov_mask)
    assert np.array_equal(recovered, gt_arr)

    # Verify closest-return z-buffer keeps foreground thin wire (50 m) over distant background (180 m)
    two_pts = np.array([[180.0, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=np.float64)
    p2 = project_points_to_range_view(two_pts, cfg, intensity=np.array([20.0, 180.0]))
    v0, u0 = int(p2.px_v[1]), int(p2.px_u[1])
    assert abs(float(p2.tensor_hwc[v0, u0, 0]) * cfg.max_range_m - 50.0) < 1e-3
    assert abs(float(p2.tensor_hwc[v0, u0, 5]) - float(np.log1p(2.0))) < 1e-5


def test_causal_range_view_projector_strict_prefix_causality():
    """Prefix truncation must produce bit-exact tensors and reject non-causal rollbacks."""
    cfg = RangeViewConfig(window_frames=6)
    rng = np.random.default_rng(7)
    frames = [
        (i, 1.0 + i * 0.1, rng.uniform([15.0, -20.0, -4.0], [220.0, 20.0, 15.0], size=(400, 3)))
        for i in range(10)
    ]

    full_proj = CausalRangeViewProjector(cfg)
    full_tensors = []
    for fi, ts, pts in frames:
        out = full_proj.push_and_project(fi, ts, pts)
        # mean_dt channel must strictly be <= 0.0 (no future samples)
        assert float(out.tensor_hwc[:, :, 6].max()) <= 1e-7
        full_tensors.append(out.tensor_hwc.copy())

    # Re-run strict prefix (frames 0..5) and verify bit-exact match on every frame
    pref_proj = CausalRangeViewProjector(cfg)
    for k in range(6):
        fi, ts, pts = frames[k]
        out_p = pref_proj.push_and_project(fi, ts, pts)
        assert np.array_equal(out_p.tensor_hwc, full_tensors[k])

    # Non-causal frame rollback and positive future point offset must raise
    with pytest.raises(ValueError):
        pref_proj.push_and_project(3, 1.9, frames[0][2])
    with pytest.raises(ValueError):
        pref_proj.push_and_project(7, 1.7, frames[0][2], point_time_offsets_s=np.full(400, 0.05))


def test_copy_paste_thin_wire_geometric_fidelity_and_occlusion():
    """Copy-Paste augmentation must enforce range density decay, sag geometry, and z-buffer occlusion."""
    cfg = RangeViewConfig()
    rng = np.random.default_rng(123)
    # Near wall patch at x=45 m blocking y in [-4, 4], z in [6, 14]
    wy = rng.uniform(-4.0, 4.0, size=600)
    wz = rng.uniform(6.0, 14.0, size=600)
    wall = np.column_stack([np.full(600, 45.0), wy, wz])

    # Near wire (40 m) vs far wire (260 m) density decay
    _, _, lbl_near, meta_near = augment_copy_paste_thin_wire(
        np.empty((0, 3)), range_m=40.0, span_m=30.0, sag_m=1.2, cfg=cfg, seed=11
    )
    aug_far, aug_int_far, lbl_far, meta_far = augment_copy_paste_thin_wire(
        wall, range_m=240.0, span_m=55.0, height_z_m=11.0, sag_m=3.5, cfg=cfg, seed=12
    )
    assert meta_near["classification"] == "SYNTHETIC"
    assert meta_near["generated_wire_points"] > meta_far["generated_wire_points"] >= 6
    assert np.count_nonzero(lbl_far == RANGE_VIEW_CLASS_TO_ID["thin_wire"]) == meta_far["kept_wire_points"]
    assert len(aug_far) == len(wall) + meta_far["kept_wire_points"]
    assert len(aug_int_far) == len(aug_far)

    # Check sag geometry on an unoccluded 220 m sagging wire (true sag = 4.0 m)
    w_xyz, _, w_lbl, w_meta = augment_copy_paste_thin_wire(
        np.empty((0, 3)), range_m=220.0, span_m=60.0, height_z_m=18.0, sag_m=4.0,
        base_points_at_200m=80.0, range_noise_std_m=0.01, angular_noise_deg=0.005, cfg=cfg, seed=99,
    )
    assert w_meta["kept_wire_points"] >= 50
    # Endpoints near z=18 m, midpoint near z=14 m -> vertical span ~ 4.0 m
    z_span = float(w_xyz[:, 2].max() - w_xyz[:, 2].min())
    assert 3.4 <= z_span <= 4.5, f"Expected sag vertical span near 4.0 m, got {z_span}"


def test_range_view_segmenter_numpy_contract_and_offline_cli_scaffolds(tmp_path: Path):
    """Segmenter numpy baseline + unprojection + offline PyTorch/RKNN CLI scaffolds work without PyTorch."""
    cfg = RangeViewConfig()
    # Synthesize clear horizontal wire at 120 m + ground plane below
    y_w = np.linspace(-25.0, 25.0, 120)
    wire = np.column_stack([np.full(120, 120.0), y_w, np.full(120, 10.0)])
    gx, gy = np.meshgrid(np.linspace(30.0, 160.0, 40), np.linspace(-30.0, 30.0, 30))
    ground = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -8.0)])
    pts = np.vstack([wire, ground])

    proj = project_points_to_range_view(pts, cfg)
    seg = RangeViewSegmenter(backend="numpy_baseline", cfg=cfg)
    assert seg.contract_status == RANGE_VIEW_CONTRACT_STATUS
    res = seg.predict(proj)
    assert res.probs_chw.shape == (len(RANGE_VIEW_CLASS_NAMES), 128, 256)
    assert res.labels_hw.shape == (128, 256)
    assert np.allclose(res.probs_chw.sum(axis=0), 1.0, atol=1e-4)

    pt_probs = unproject_probs(res.probs_chw, proj.px_v, proj.px_u, proj.in_fov_mask)
    pt_lbls = unproject_labels(res.labels_hw, proj.px_v, proj.px_u, proj.in_fov_mask)
    assert pt_probs.shape == (len(pts), len(RANGE_VIEW_CLASS_NAMES))
    # Majority of clear horizontal suspended wire points should classify as thin_wire (class 1)
    wire_recall = float(np.mean(pt_lbls[: len(wire)] == RANGE_VIEW_CLASS_TO_ID["thin_wire"]))
    assert wire_recall >= 0.70, f"NumPy baseline wire recall too low: {wire_recall:.2f}"

    # Explicit onnx backend without onnxruntime/model must fail clearly with honest status
    with pytest.raises(RuntimeError, match="ONNX_RKNN_NOT_EVALUATED"):
        RangeViewSegmenter(backend="onnx", onnx_model_path=tmp_path / "missing.onnx")

    # Smoke-check offline training & RKNN export CLIs work cleanly in zero-PyTorch env
    p_train = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "train_range_view_seg.py"), "--check-contract"],
        capture_output=True, text=True, check=True,
    )
    c_json = json.loads(p_train.stdout)
    assert c_json["contract_status"] == RANGE_VIEW_CONTRACT_STATUS
    assert c_json["input_shape_nchw"] == [1, 8, 128, 256]

    cfg_out = tmp_path / "rknn_cfg.json"
    p_rknn = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "export_semantics_rknn.py"), "--emit-config", str(cfg_out)],
        capture_output=True, text=True, check=True,
    )
    assert cfg_out.is_file()
    r_json = json.loads(cfg_out.read_text(encoding="utf-8"))
    assert r_json["target_platform"] == "rk3588"
    assert r_json["contract_status"] == RANGE_VIEW_CONTRACT_STATUS
    assert r_json["board_perf_status"] == "NOT_EVALUATED"
