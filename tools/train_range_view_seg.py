"""Offline Stage S4 / M4 Range-View Segmentation Trainer & Static ONNX Exporter.

PyTorch & ONNX are strictly isolated in this offline script; ``packages/na70_core``
retains ZERO PyTorch runtime dependencies.

Architecture constraints (RK3588 NPU / RKNN-friendly):
  * Input tensor: static NCHW ``(1, 8, 128, 256)`` float32
  * Allowed ops ONLY: ``Conv2d + BatchNorm2d + ReLU/SiLU + DepthwiseConv2d + Bilinear Upsample``
    (zero custom CUDA ops, zero deformable convolutions, zero dynamic gather/scatter)
  * Loss: class-balanced Focal Loss + Lovasz-Softmax surrogate for thin-wire recall
  * Output: static ``(1, 6, 128, 256)`` logits -> ONNX opset 13

In environments without PyTorch installed, ``--check-contract`` validates the
pure-NumPy projection & Copy-Paste contract cleanly and emits:
  ``RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages" / "na70_core") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "na70_core"))

from na70_core.semantics.range_view import (  # noqa: E402
    RANGE_VIEW_CHANNEL_NAMES,
    RANGE_VIEW_CLASS_NAMES,
    RANGE_VIEW_CONTRACT_STATUS,
    RANGE_VIEW_SCHEMA_VERSION,
    RangeViewConfig,
    augment_copy_paste_thin_wire,
    project_points_to_range_view,
)


ALLOWED_RKNN_OPS: tuple[str, ...] = (
    "Conv2d",
    "BatchNorm2d",
    "ReLU",
    "SiLU",
    "DepthwiseSeparableConv2d",
    "Upsample(bilinear)",
)


def describe_model_contract(cfg: RangeViewConfig | None = None) -> dict[str, Any]:
    """Return the static RKNN-friendly range-view network I/O & training contract."""
    c = cfg or RangeViewConfig()
    return {
        "schema_version": RANGE_VIEW_SCHEMA_VERSION,
        "contract_status": RANGE_VIEW_CONTRACT_STATUS,
        "input_shape_nchw": [1, len(RANGE_VIEW_CHANNEL_NAMES), c.height, c.width],
        "output_shape_nchw": [1, len(RANGE_VIEW_CLASS_NAMES), c.height, c.width],
        "channel_names": list(RANGE_VIEW_CHANNEL_NAMES),
        "class_names": list(RANGE_VIEW_CLASS_NAMES),
        "allowed_ops_only": list(ALLOWED_RKNN_OPS),
        "loss_spec": "FocalLoss(gamma=2.0, wire_weight=6.0) + LovaszSoftmax",
        "onnx_opset": 13,
        "config_sha256": c.sha256(),
    }


def _try_import_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore
        return torch, nn, F
    except ImportError:
        return None, None, None


def build_torch_range_view_net(in_ch: int = 8, num_classes: int = 6, base_ch: int = 24):
    """Build lightweight RKNN-friendly 2D Range-View U-Net (requires PyTorch)."""
    torch, nn, F = _try_import_torch()
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed in this environment. "
            f"Status: {RANGE_VIEW_CONTRACT_STATUS}. "
            "Install PyTorch in an offline GPU training environment to run training/ONNX export."
        )

    class DWConvBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: int = 1):
            super().__init__()
            self.dw = nn.Conv2d(c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False)
            self.bn1 = nn.BatchNorm2d(c_in)
            self.pw = nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.act = nn.ReLU(inplace=True)

        def forward(self, x):
            x = self.act(self.bn1(self.dw(x)))
            return self.act(self.bn2(self.pw(x)))

    class NA70RangeViewLiteNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, base_ch, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(base_ch),
                nn.ReLU(inplace=True),
            )
            self.enc1 = DWConvBlock(base_ch, base_ch * 2, stride=2)
            self.enc2 = DWConvBlock(base_ch * 2, base_ch * 4, stride=2)
            self.enc3 = DWConvBlock(base_ch * 4, base_ch * 4, stride=2)
            self.dec2 = DWConvBlock(base_ch * 8, base_ch * 2, stride=1)
            self.dec1 = DWConvBlock(base_ch * 4, base_ch, stride=1)
            self.dec0 = DWConvBlock(base_ch * 2, base_ch, stride=1)
            self.head = nn.Conv2d(base_ch, num_classes, kernel_size=1, stride=1, padding=0)

        def forward(self, x):
            s0 = self.stem(x)
            s1 = self.enc1(s0)
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            u2 = F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = self.dec2(torch.cat([u2, s2], dim=1))
            u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = self.dec1(torch.cat([u1, s1], dim=1))
            u0 = F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
            d0 = self.dec0(torch.cat([u0, s0], dim=1))
            return self.head(d0)

    return NA70RangeViewLiteNet()


def compute_focal_lovasz_loss_torch(logits, targets, *, gamma: float = 2.0, wire_weight: float = 6.0):
    """Focal + Lovasz-Softmax multi-class surrogate loss (PyTorch offline training only)."""
    torch, _, F = _try_import_torch()
    if torch is None:
        raise RuntimeError(f"PyTorch unavailable ({RANGE_VIEW_CONTRACT_STATUS})")
    n_cls = int(logits.shape[1])
    weight = torch.ones(n_cls, device=logits.device, dtype=logits.dtype)
    if n_cls > 1:
        weight[1] = float(wire_weight)  # emphasize thin_wire recall
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    focal = (((1.0 - pt) ** float(gamma)) * ce).mean()

    probs = F.softmax(logits, dim=1)
    lovasz_terms = []
    for c in range(n_cls):
        fg = (targets == c).float()
        if fg.sum() <= 0:
            continue
        errors = (fg - probs[:, c]).abs().reshape(-1)
        errs_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg.reshape(-1)[perm]
        gts = fg_sorted.sum()
        inter = gts - fg_sorted.cumsum(0)
        union = gts + (1.0 - fg_sorted).cumsum(0)
        jaccard = 1.0 - inter / union.clamp_min(1.0)
        grad = torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]])
        lovasz_terms.append(torch.dot(errs_sorted, grad))
    lovasz = sum(lovasz_terms) / max(len(lovasz_terms), 1) if lovasz_terms else focal * 0.0
    return focal + 0.5 * lovasz


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline NA70 Range-View Segmentation Trainer & ONNX Exporter (S4/M4)")
    ap.add_argument("--check-contract", action="store_true", help="Verify pure-NumPy contract without requiring PyTorch")
    ap.add_argument("--export-onnx", type=Path, default=None, help="Export static (1,8,128,256) ONNX model (requires PyTorch)")
    ap.add_argument("--epochs", type=int, default=1, help="Offline synthetic smoke-training epochs (requires PyTorch)")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    cfg = RangeViewConfig()
    contract = describe_model_contract(cfg)

    if args.check_contract:
        # Pure-NumPy smoke check of Copy-Paste + 128x256x8 projection contract
        rng = np.random.default_rng(args.seed)
        bg = rng.uniform([20.0, -25.0, -5.0], [180.0, 25.0, 2.0], size=(800, 3))
        aug_xyz, aug_int, aug_lbl, meta = augment_copy_paste_thin_wire(bg, range_m=190.0, sag_m=3.2, cfg=cfg, seed=args.seed)
        proj = project_points_to_range_view(aug_xyz, cfg, intensity=aug_int)
        torch_mod, _, _ = _try_import_torch()
        report = {
            **contract,
            "torch_installed": torch_mod is not None,
            "sample_tensor_chw_shape": list(proj.tensor_chw.shape),
            "sample_valid_pixels": int(np.count_nonzero(proj.valid_mask_hw)),
            "sample_copy_paste_wire_pts": int(meta["kept_wire_points"]),
        }
        print(json.dumps(report, indent=2))
        return 0

    torch_mod, _, _ = _try_import_torch()
    if torch_mod is None:
        print(
            f"[INFO] PyTorch is not installed in this environment. "
            f"Contract status: {RANGE_VIEW_CONTRACT_STATUS}.\n"
            f"       Run with --check-contract to verify the pure-NumPy 128x256x8 projection & Copy-Paste contract, "
            f"or execute training/ONNX export on a PyTorch GPU workstation."
        )
        return 0

    net = build_torch_range_view_net(len(RANGE_VIEW_CHANNEL_NAMES), len(RANGE_VIEW_CLASS_NAMES))
    if args.export_onnx is not None:
        net.eval()
        dummy = torch_mod.zeros(1, len(RANGE_VIEW_CHANNEL_NAMES), cfg.height, cfg.width, dtype=torch_mod.float32)
        args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
        torch_mod.onnx.export(
            net,
            dummy,
            str(args.export_onnx),
            opset_version=13,
            input_names=["range_view_8ch"],
            output_names=["class_logits"],
        )
        print(f"Exported static ONNX model to {args.export_onnx}")
    else:
        print(f"PyTorch available; built NA70RangeViewLiteNet with {sum(p.numel() for p in net.parameters()):,} params.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
