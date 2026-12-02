"""Offline Stage S4 / M4 RK3588 NPU RKNN INT8 Quantization & Export Scaffold.

Strictly isolated from ``packages/na70_core`` (zero RKNN/PyTorch runtime dependency).
When ``rknn-toolkit2`` is unavailable (such as on Windows x86_64 development hosts),
this script emits the exact RK3588 INT8 quantization configuration and reports:
  ``RANGE_VIEW_NUMPY_CONTRACT_VERIFIED / ONNX_RKNN_NOT_EVALUATED``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages" / "na70_core") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "na70_core"))

from na70_core.semantics.range_view import (  # noqa: E402
    RANGE_VIEW_CHANNEL_NAMES,
    RANGE_VIEW_CLASS_NAMES,
    RANGE_VIEW_CONTRACT_STATUS,
    RANGE_VIEW_SCHEMA_VERSION,
    RangeViewConfig,
)


def build_rknn_export_config(
    *,
    onnx_path: str = "models/na70_range_view_lite.onnx",
    rknn_path: str = "models/na70_range_view_lite_rk3588_i8.rknn",
    calib_manifest: str = "calibration_dataset.txt",
    cfg: RangeViewConfig | None = None,
) -> dict[str, Any]:
    """Build deterministic RK3588 INT8 calibration & export manifest."""
    c = cfg or RangeViewConfig()
    n_ch = len(RANGE_VIEW_CHANNEL_NAMES)
    return {
        "schema_version": RANGE_VIEW_SCHEMA_VERSION,
        "contract_status": RANGE_VIEW_CONTRACT_STATUS,
        "board_perf_status": "NOT_EVALUATED",
        "target_platform": "rk3588",
        "quantized_dtype": "asymmetric_quantized-8",
        "quantized_algorithm": "mmse",
        "optimization_level": 3,
        "input_name": "range_view_8ch",
        "input_shape_nchw": [1, n_ch, c.height, c.width],
        "output_name": "class_logits",
        "output_shape_nchw": [1, len(RANGE_VIEW_CLASS_NAMES), c.height, c.width],
        "mean_values": [[0.0] * n_ch],
        "std_values": [[1.0] * n_ch],
        "onnx_model": str(onnx_path),
        "rknn_output": str(rknn_path),
        "calibration_manifest": str(calib_manifest),
        "recommended_calibration_frames": 200,
        "range_view_config_sha256": c.sha256(),
    }


def _try_import_rknn():
    try:
        from rknn.api import RKNN  # type: ignore
        return RKNN
    except ImportError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline RK3588 RKNN INT8 export scaffold for NA70 range-view semantics")
    ap.add_argument("--onnx", type=Path, default=Path("models/na70_range_view_lite.onnx"))
    ap.add_argument("--output", type=Path, default=Path("models/na70_range_view_lite_rk3588_i8.rknn"))
    ap.add_argument("--calib-manifest", type=Path, default=Path("calibration_dataset.txt"))
    ap.add_argument("--emit-config", type=Path, default=None, help="Write RK3588 export config JSON without running RKNN")
    args = ap.parse_args()

    spec = build_rknn_export_config(
        onnx_path=str(args.onnx),
        rknn_path=str(args.output),
        calib_manifest=str(args.calib_manifest),
    )

    if args.emit_config is not None:
        args.emit_config.parent.mkdir(parents=True, exist_ok=True)
        args.emit_config.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        print(f"Wrote RK3588 RKNN export config to {args.emit_config}")
        print(json.dumps(spec, indent=2))
        return 0

    RKNN = _try_import_rknn()
    if RKNN is None:
        print(
            f"[INFO] rknn-toolkit2 is not installed in this environment. "
            f"Status: {RANGE_VIEW_CONTRACT_STATUS}.\n"
            f"       Run on an x86_64 Linux host with rknn-toolkit2 to compile {args.onnx} -> {args.output}, "
            f"or pass --emit-config <file.json> to inspect the RK3588 INT8 calibration manifest."
        )
        return 0

    if not args.onnx.is_file():
        print(f"[ERROR] ONNX model not found: {args.onnx}", file=sys.stderr)
        return 2

    rknn = RKNN(verbose=False)
    try:
        rknn.config(
            target_platform="rk3588",
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="mmse",
            optimization_level=3,
        )
        ret = rknn.load_onnx(model=str(args.onnx))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed with code {ret}")
        do_quant = args.calib_manifest.is_file()
        ret = rknn.build(do_quantization=do_quant, dataset=str(args.calib_manifest) if do_quant else None)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed with code {ret}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ret = rknn.export_rknn(str(args.output))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed with code {ret}")
        print(f"Exported RK3588 RKNN model to {args.output} (quantized={do_quant})")
    finally:
        rknn.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
