"""Optional C++17 ctypes native accelerator for na70_core hot paths.

Controlled via environment variable ``NA70_NATIVE_BACKEND=auto|cpp|numpy``:
  * ``auto``  (default): load compiled shared library if present, else silently
    fall back to pure NumPy with zero errors and zero degradation.
  * ``cpp``            : require native shared library (raises RuntimeError if missing).
  * ``numpy``          : force pure NumPy even when native shared library is present.

Zero third-party build/runtime dependencies (Python stdlib ``ctypes`` + NumPy only).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
from typing import Any

import numpy as np

_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)

_LIB_CACHE: dict[str, Any] = {
    "loaded": False,
    "lib": None,
    "path": None,
    "is_default": False,
    "mode": None,
    "error": None,
}


def _compute_default_native_lib_path() -> Path:
    native_dir = Path(__file__).resolve().parents[1] / "native"
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return native_dir / "libna70_kernels.dll"
    if sys_name == "darwin":
        return native_dir / "libna70_kernels.dylib"
    return native_dir / "libna70_kernels.so"


_DEFAULT_LIB_PATH: Path = _compute_default_native_lib_path()
_DEFAULT_LIB_PATH_STR: str = str(_DEFAULT_LIB_PATH)


def default_native_lib_path() -> Path:
    return _DEFAULT_LIB_PATH


def _requested_mode() -> str:
    raw = os.environ.get("NA70_NATIVE_BACKEND", "auto").strip().lower()
    if raw not in ("auto", "cpp", "numpy"):
        return "auto"
    return raw


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.na70_abi_version.argtypes = []
    lib.na70_abi_version.restype = ctypes.c_int

    lib.na70_undistort_se3_f64.argtypes = [
        _C_DOUBLE_P, _C_DOUBLE_P, ctypes.c_int,
        _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, ctypes.c_int,
        _C_DOUBLE_P, _C_DOUBLE_P, ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.na70_undistort_se3_f64.restype = ctypes.c_int

    lib.na70_voxel_bg_filter_f64.argtypes = [
        _C_DOUBLE_P, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _C_INT64_P, _C_UINT8_P, ctypes.c_int,
        _C_UINT8_P,
    ]
    lib.na70_voxel_bg_filter_f64.restype = ctypes.c_int

    lib.na70_line_ransac_f64.argtypes = [
        _C_DOUBLE_P, ctypes.c_int,
        _C_INT32_P, _C_INT32_P, ctypes.c_int,
        ctypes.c_double,
        _C_DOUBLE_P, _C_DOUBLE_P, _C_INT32_P,
    ]
    lib.na70_line_ransac_f64.restype = ctypes.c_int

    if hasattr(lib, "na70_dilate_sorted_1d_i64"):
        lib.na70_dilate_sorted_1d_i64.argtypes = [
            _C_INT64_P, ctypes.c_int, ctypes.c_int64,
            _C_INT64_P, _C_INT32_P,
        ]
        lib.na70_dilate_sorted_1d_i64.restype = ctypes.c_int

    if hasattr(lib, "na70_merge_unique_sorted_i64"):
        lib.na70_merge_unique_sorted_i64.argtypes = [
            _C_INT64_P, ctypes.c_int,
            _C_INT64_P, ctypes.c_int,
            _C_INT64_P, _C_INT32_P,
        ]
        lib.na70_merge_unique_sorted_i64.restype = ctypes.c_int


def reset_native_loader_cache() -> None:
    _LIB_CACHE.update({
        "loaded": False,
        "lib": None,
        "path": None,
        "is_default": False,
        "mode": None,
        "error": None,
    })


def load_native_lib(*, lib_path: Path | None = None) -> ctypes.CDLL | None:
    mode = _requested_mode()
    if mode == "numpy":
        return None
    if lib_path is None:
        if _LIB_CACHE["loaded"] and _LIB_CACHE["is_default"]:
            lib = _LIB_CACHE["lib"]
            if lib is None and mode == "cpp":
                raise RuntimeError(
                    f"NA70_NATIVE_BACKEND=cpp requested but library failed to load: {_LIB_CACHE['error']}"
                )
            return lib
        target = _DEFAULT_LIB_PATH
        target_str = _DEFAULT_LIB_PATH_STR
        is_default = True
    else:
        target = Path(lib_path)
        target_str = str(target)
        is_default = target_str == _DEFAULT_LIB_PATH_STR
        if _LIB_CACHE["loaded"] and _LIB_CACHE["path"] == target_str:
            lib = _LIB_CACHE["lib"]
            if lib is None and mode == "cpp":
                raise RuntimeError(
                    f"NA70_NATIVE_BACKEND=cpp requested but library failed to load: {_LIB_CACHE['error']}"
                )
            return lib

    if not target.is_file():
        _LIB_CACHE.update({
            "loaded": True, "lib": None, "path": target_str,
            "is_default": is_default, "mode": mode, "error": f"missing {target}",
        })
        if mode == "cpp":
            raise RuntimeError(f"NA70_NATIVE_BACKEND=cpp requested but shared library not found at {target}")
        return None

    try:
        if platform.system().lower() == "windows" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(target.parent))
        lib = ctypes.CDLL(target_str)
        _bind_signatures(lib)
        abi = int(lib.na70_abi_version())
        if abi != 1:
            raise RuntimeError(f"unsupported na70 native ABI version {abi}")
        _LIB_CACHE.update({
            "loaded": True, "lib": lib, "path": target_str,
            "is_default": is_default, "mode": mode, "error": None,
        })
        return lib
    except Exception as exc:
        _LIB_CACHE.update({
            "loaded": True, "lib": None, "path": target_str,
            "is_default": is_default, "mode": mode, "error": str(exc),
        })
        if mode == "cpp":
            raise RuntimeError(f"NA70_NATIVE_BACKEND=cpp failed loading {target}: {exc}") from exc
        return None


def get_native_backend_info() -> dict[str, Any]:
    mode = _requested_mode()
    lib = None
    err = None
    try:
        lib = load_native_lib()
    except Exception as exc:
        err = str(exc)
    return {
        "requested_mode": mode,
        "active_backend": "cpp" if lib is not None else "numpy",
        "library_path": str(default_native_lib_path()),
        "library_exists": default_native_lib_path().is_file(),
        "abi_version": int(lib.na70_abi_version()) if lib is not None else None,
        "error": err or _LIB_CACHE.get("error"),
    }


def try_undistort_se3_native(
    pts_xyz: np.ndarray,
    pt_times_s: np.ndarray,
    pose_times_s: np.ndarray,
    pose_R_ws: np.ndarray,
    pose_t_w: np.ndarray,
    ref_R_ws: np.ndarray,
    ref_t_w: np.ndarray,
    max_interp_gap_s: float,
) -> tuple[np.ndarray | None, int]:
    """Run C++17 ``na70_undistort_se3_f64`` if active; returns ``(out_xyz, status_code)`` or ``(None, 0)`` if fallback."""
    lib = load_native_lib()
    if lib is None:
        return None, 0
    pts_c = np.ascontiguousarray(pts_xyz[:, :3], dtype=np.float64)
    pt_t_c = np.ascontiguousarray(pt_times_s, dtype=np.float64).reshape(-1)
    p_t_c = np.ascontiguousarray(pose_times_s, dtype=np.float64).reshape(-1)
    p_R_c = np.ascontiguousarray(pose_R_ws, dtype=np.float64).reshape(-1, 9)
    p_tr_c = np.ascontiguousarray(pose_t_w, dtype=np.float64).reshape(-1, 3)
    ref_R_c = np.ascontiguousarray(ref_R_ws, dtype=np.float64).reshape(9)
    ref_t_c = np.ascontiguousarray(ref_t_w, dtype=np.float64).reshape(3)
    out = np.empty_like(pts_c)
    rc = int(lib.na70_undistort_se3_f64(
        pts_c.ctypes.data_as(_C_DOUBLE_P),
        pt_t_c.ctypes.data_as(_C_DOUBLE_P),
        int(len(pts_c)),
        p_t_c.ctypes.data_as(_C_DOUBLE_P),
        p_R_c.ctypes.data_as(_C_DOUBLE_P),
        p_tr_c.ctypes.data_as(_C_DOUBLE_P),
        int(len(p_t_c)),
        ref_R_c.ctypes.data_as(_C_DOUBLE_P),
        ref_t_c.ctypes.data_as(_C_DOUBLE_P),
        float(max_interp_gap_s),
        out.ctypes.data_as(_C_DOUBLE_P),
    ))
    if rc != 0:
        return None, rc
    return out, 0


def try_voxel_bg_filter_native(
    pts_xyz: np.ndarray,
    voxel_size_m: float,
    min_range_m: float,
    max_range_m: float,
    sorted_bg_keys: np.ndarray,
    bg_active_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Run C++17 ``na70_voxel_bg_filter_f64`` if active; returns bool foreground mask or None on fallback."""
    lib = load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts_xyz[:, :3], dtype=np.float64)
    keys_c = np.ascontiguousarray(sorted_bg_keys, dtype=np.int64).reshape(-1)
    active_c = None
    if bg_active_mask is not None and len(keys_c) > 0:
        if bg_active_mask.dtype == np.bool_ and bg_active_mask.flags["C_CONTIGUOUS"]:
            active_c = bg_active_mask.view(np.uint8).reshape(-1)
        else:
            active_c = np.ascontiguousarray(bg_active_mask, dtype=np.uint8).reshape(-1)
    out_u8 = np.empty(len(pts_c), dtype=np.uint8)
    rc = int(lib.na70_voxel_bg_filter_f64(
        pts_c.ctypes.data_as(_C_DOUBLE_P),
        int(len(pts_c)),
        float(voxel_size_m),
        float(min_range_m),
        float(max_range_m),
        keys_c.ctypes.data_as(_C_INT64_P) if len(keys_c) > 0 else ctypes.cast(0, _C_INT64_P),
        active_c.ctypes.data_as(_C_UINT8_P) if active_c is not None else ctypes.cast(0, _C_UINT8_P),
        int(len(keys_c)),
        out_u8.ctypes.data_as(_C_UINT8_P),
    ))
    if rc != 0:
        return None
    return out_u8.view(np.bool_)


def try_line_ransac_native(
    pts_xyz: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    thresh_m: float,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Run C++17 ``na70_line_ransac_f64`` if active; returns ``(dir_3, pt_3, best_count)`` or None."""
    lib = load_native_lib()
    if lib is None:
        return None
    pts_c = np.ascontiguousarray(pts_xyz[:, :3], dtype=np.float64)
    pi_c = np.ascontiguousarray(pair_i, dtype=np.int32).reshape(-1)
    pj_c = np.ascontiguousarray(pair_j, dtype=np.int32).reshape(-1)
    out_dir = np.empty(3, dtype=np.float64)
    out_pt = np.empty(3, dtype=np.float64)
    out_cnt = ctypes.c_int32(0)
    rc = int(lib.na70_line_ransac_f64(
        pts_c.ctypes.data_as(_C_DOUBLE_P),
        int(len(pts_c)),
        pi_c.ctypes.data_as(_C_INT32_P),
        pj_c.ctypes.data_as(_C_INT32_P),
        int(len(pi_c)),
        float(thresh_m),
        out_dir.ctypes.data_as(_C_DOUBLE_P),
        out_pt.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(out_cnt),
    ))
    if rc == 1:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0
    if rc != 0:
        return None
    return out_dir, out_pt, int(out_cnt.value)


def try_dilate_sorted_1d_native(sorted_keys: np.ndarray, step: int) -> np.ndarray | None:
    """Run C++17 O(N) 3-way sorted merge ``(k - step, k, k + step)`` if active, else None."""
    lib = load_native_lib()
    if lib is None or not hasattr(lib, "na70_dilate_sorted_1d_i64"):
        return None
    k_c = np.ascontiguousarray(sorted_keys, dtype=np.int64).reshape(-1)
    n = int(k_c.size)
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    out = np.empty(3 * n, dtype=np.int64)
    out_n = ctypes.c_int32(0)
    rc = int(lib.na70_dilate_sorted_1d_i64(
        k_c.ctypes.data_as(_C_INT64_P),
        n,
        ctypes.c_int64(int(step)),
        out.ctypes.data_as(_C_INT64_P),
        ctypes.byref(out_n),
    ))
    if rc != 0:
        return None
    return out[: int(out_n.value)].copy()


def try_merge_unique_sorted_native(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Run C++17 O(na + nb) sorted unique union if active, else None."""
    lib = load_native_lib()
    if lib is None or not hasattr(lib, "na70_merge_unique_sorted_i64"):
        return None
    ac = np.ascontiguousarray(a, dtype=np.int64).reshape(-1)
    bc = np.ascontiguousarray(b, dtype=np.int64).reshape(-1)
    na, nb = int(ac.size), int(bc.size)
    if na == 0:
        return bc.copy()
    if nb == 0:
        return ac.copy()
    out = np.empty(na + nb, dtype=np.int64)
    out_n = ctypes.c_int32(0)
    rc = int(lib.na70_merge_unique_sorted_i64(
        ac.ctypes.data_as(_C_INT64_P),
        na,
        bc.ctypes.data_as(_C_INT64_P),
        nb,
        out.ctypes.data_as(_C_INT64_P),
        ctypes.byref(out_n),
    ))
    if rc != 0:
        return None
    return out[: int(out_n.value)].copy()
