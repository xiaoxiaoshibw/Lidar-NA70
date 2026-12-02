"""One-click zero-dependency C++17 shared library builder for na70_core native kernels.

Compiles ``packages/na70_core/native/na70_kernels.cpp`` into:
  * Windows : ``packages/na70_core/native/libna70_kernels.dll`` (via MinGW64 g++)
  * Linux   : ``packages/na70_core/native/libna70_kernels.so``  (via system g++)

Usage:
  .\\web\\.venv\\Scripts\\python.exe tools\\build_na70_native.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "packages" / "na70_core" / "native"
SRC_CPP = NATIVE_DIR / "na70_kernels.cpp"


def find_gxx() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    found = shutil.which("g++")
    if found:
        return found
    if platform.system().lower() == "windows":
        for cand in (
            Path(r"D:\APPS\mingw64\bin\g++.exe"),
            Path(r"C:\msys64\mingw64\bin\g++.exe"),
            Path(r"C:\mingw64\bin\g++.exe"),
        ):
            if cand.is_file():
                return str(cand)
    return None


def target_lib_path() -> Path:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return NATIVE_DIR / "libna70_kernels.dll"
    if sys_name == "darwin":
        return NATIVE_DIR / "libna70_kernels.dylib"
    return NATIVE_DIR / "libna70_kernels.so"


def build_native(*, verbose: bool = False) -> Path:
    if not SRC_CPP.is_file():
        raise FileNotFoundError(f"Native source missing: {SRC_CPP}")
    cxx = find_gxx()
    if not cxx:
        raise RuntimeError("C++17 compiler (g++) not found on PATH or standard MinGW64 locations.")
    out_lib = target_lib_path()
    sys_name = platform.system().lower()
    cmd = [cxx, "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared"]
    if sys_name == "windows":
        cmd.extend(["-static-libgcc", "-static-libstdc++"])
    else:
        cmd.append("-fPIC")
    cmd.extend(["-o", str(out_lib), str(SRC_CPP)])
    if verbose:
        print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Compilation failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    if res.stderr.strip():
        print(res.stderr.strip())
    return out_lib


def main() -> int:
    ap = argparse.ArgumentParser(description="Build optional C++17 native accelerator for na70_core")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    out_lib = build_native(verbose=args.verbose)
    print(f"Built {out_lib} ({out_lib.stat().st_size:,} bytes)")
    # Quick ctypes load smoke check
    sys.path.insert(0, str(REPO_ROOT / "packages" / "na70_core"))
    os.environ["NA70_NATIVE_BACKEND"] = "cpp"
    from na70_core.native_accel import get_native_backend_info, reset_native_loader_cache
    reset_native_loader_cache()
    info = get_native_backend_info()
    print("Smoke check:", info)
    return 0 if info["active_backend"] == "cpp" else 1


if __name__ == "__main__":
    raise SystemExit(main())
