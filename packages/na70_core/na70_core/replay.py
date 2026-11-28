"""Zero-copy memory-mapped replay frame stream container for Windows + RK3588.

Supports two lossless containers generated strictly from the sole PCAP parser
(`web/backend/decoder.py`):
  1. ``.na70bin``: single-file 64-byte-aligned binary stream readable via true
     OS ``np.memmap(..., mode="r")`` (<0.05 ms/frame zero-copy slice).
  2. ``.na70_replay.npz``: uncompressed NumPy archive (``np.savez``) carrying
     identical arrays + JSON metadata for single-file portability.

Both expose the exact same ``ReplayStreamReader`` contract:
  * ``xyz_i``: float32 ``[F, N, 4]`` -> ``(x, y, z, raw_intensity)``
  * ``packet_times_s``: float64 ``[F, 100]`` -> packet capture timestamps
  * ``packet_device_times_s``: float64 ``[F, 100]`` -> device timestamps (NaN if invalid)
  * ``frame_indices``: int64 ``[F]``
  * ``frame_times_s``: float64 ``[F]``
  * optional ``imu_*`` and ``map_bg_xyz`` arrays.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Iterator

import numpy as np


REPLAY_SCHEMA_VERSION = "na70-replay-v1"
_NA70BIN_MAGIC = b"NA70BIN1"
_ALIGN_BYTES = 64


def _align_up(offset: int, align: int = _ALIGN_BYTES) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


@dataclass(frozen=True)
class ReplayFrame:
    slot: int
    frame_index: int
    time_s: float
    xyz_i: np.ndarray  # (N, 4) float32 view (x, y, z, raw_intensity)
    packet_times_s: np.ndarray  # (P,) float64 view
    packet_device_times_s: np.ndarray | None = None


def write_replay_npz(
    output_path: Path,
    *,
    xyz_i: np.ndarray,
    packet_times_s: np.ndarray,
    frame_indices: np.ndarray,
    frame_times_s: np.ndarray,
    meta: dict,
    packet_device_times_s: np.ndarray | None = None,
    imu_data: dict[str, np.ndarray] | None = None,
    map_bg_xyz: np.ndarray | None = None,
) -> Path:
    """Write an uncompressed `.na70_replay.npz` archive."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "xyz_i": np.ascontiguousarray(xyz_i, dtype=np.float32),
        "packet_times_s": np.ascontiguousarray(packet_times_s, dtype=np.float64),
        "frame_indices": np.ascontiguousarray(frame_indices, dtype=np.int64),
        "frame_times_s": np.ascontiguousarray(frame_times_s, dtype=np.float64),
        "frame_meta_json": np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    }
    if packet_device_times_s is not None:
        arrays["packet_device_times_s"] = np.ascontiguousarray(packet_device_times_s, dtype=np.float64)
    if imu_data:
        for k, v in imu_data.items():
            arrays[f"imu_{k}"] = np.ascontiguousarray(v)
    if map_bg_xyz is not None:
        arrays["map_bg_xyz"] = np.ascontiguousarray(map_bg_xyz, dtype=np.float32)
    with out.open("wb") as fh:
        np.savez(fh, **arrays)
    return out


def write_replay_bin(
    output_path: Path,
    *,
    xyz_i: np.ndarray,
    packet_times_s: np.ndarray,
    frame_indices: np.ndarray,
    frame_times_s: np.ndarray,
    meta: dict,
    packet_device_times_s: np.ndarray | None = None,
    imu_data: dict[str, np.ndarray] | None = None,
    map_bg_xyz: np.ndarray | None = None,
) -> Path:
    """Write a 64-byte-aligned single-file `.na70bin` container for zero-copy mmap."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    arrays: list[tuple[str, np.ndarray]] = [
        ("xyz_i", np.ascontiguousarray(xyz_i, dtype="<f4")),
        ("packet_times_s", np.ascontiguousarray(packet_times_s, dtype="<f8")),
        ("frame_indices", np.ascontiguousarray(frame_indices, dtype="<i8")),
        ("frame_times_s", np.ascontiguousarray(frame_times_s, dtype="<f8")),
    ]
    if packet_device_times_s is not None:
        arrays.append(("packet_device_times_s", np.ascontiguousarray(packet_device_times_s, dtype="<f8")))
    if imu_data:
        for k, v in sorted(imu_data.items()):
            arr = np.ascontiguousarray(v)
            if arr.dtype.byteorder == ">":
                arr = arr.astype(arr.dtype.newbyteorder("<"))
            arrays.append((f"imu_{k}", arr))
    if map_bg_xyz is not None:
        arrays.append(("map_bg_xyz", np.ascontiguousarray(map_bg_xyz, dtype="<f4")))

    # Two-pass header sizing so array offsets are exact 64-byte aligned.
    entries_stub = {
        name: {"dtype": arr.dtype.str, "shape": list(arr.shape), "offset": 0, "nbytes": int(arr.nbytes)}
        for name, arr in arrays
    }
    header_obj = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "format": "na70bin",
        "meta": meta,
        "arrays": entries_stub,
    }
    # Reserve generous padding so offset digits never expand past aligned boundary.
    est_bytes = len(json.dumps(header_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")) + 256
    data_start = _align_up(16 + est_bytes, _ALIGN_BYTES)

    cursor = data_start
    entries_final: dict[str, dict] = {}
    for name, arr in arrays:
        cursor = _align_up(cursor, _ALIGN_BYTES)
        entries_final[name] = {
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "offset": int(cursor),
            "nbytes": int(arr.nbytes),
        }
        cursor += int(arr.nbytes)

    header_obj["arrays"] = entries_final
    header_bytes = json.dumps(header_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if 16 + len(header_bytes) > data_start:
        raise RuntimeError("Header exceeded reserved aligned region")

    with out.open("wb") as fh:
        fh.write(_NA70BIN_MAGIC)
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * (data_start - (16 + len(header_bytes))))
        cur_pos = data_start
        for name, arr in arrays:
            target = entries_final[name]["offset"]
            if target > cur_pos:
                fh.write(b"\x00" * (target - cur_pos))
                cur_pos = target
            fh.write(memoryview(arr).cast("B"))
            cur_pos += int(arr.nbytes)
    return out


class ReplayStreamReader:
    """Unified zero-copy reader for `.na70bin` (true mmap) and `.na70_replay.npz`."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Replay file not found: {self.path}")

        self._npz = None
        self._mmaps: dict[str, np.memmap] = {}
        self.is_mmap: bool = False
        self.meta: dict = {}

        with self.path.open("rb") as fh:
            magic = fh.read(8)
        if magic == _NA70BIN_MAGIC:
            self._open_bin()
        else:
            self._open_npz()

    def _open_bin(self) -> None:
        with self.path.open("rb") as fh:
            magic = fh.read(8)
            if magic != _NA70BIN_MAGIC:
                raise ValueError(f"Invalid na70bin magic in {self.path}")
            (hlen,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen).decode("utf-8"))
        self.meta = dict(header.get("meta") or {})
        self.is_mmap = True
        arr_specs = header["arrays"]
        for name, spec in arr_specs.items():
            shape = tuple(int(d) for d in spec["shape"])
            if int(spec["nbytes"]) == 0:
                self._mmaps[name] = np.empty(shape, dtype=np.dtype(spec["dtype"]))
            else:
                self._mmaps[name] = np.memmap(
                    self.path,
                    dtype=np.dtype(spec["dtype"]),
                    mode="r",
                    offset=int(spec["offset"]),
                    shape=shape,
                )
        self.xyz_i = self._mmaps["xyz_i"]
        self.packet_times_s = self._mmaps["packet_times_s"]
        self.frame_indices = self._mmaps["frame_indices"]
        self.frame_times_s = self._mmaps["frame_times_s"]
        self.packet_device_times_s = self._mmaps.get("packet_device_times_s")
        self.map_bg_xyz = self._mmaps.get("map_bg_xyz")

    def _open_npz(self) -> None:
        self._npz = np.load(self.path, allow_pickle=False)
        self.is_mmap = False
        self.meta = json.loads(str(self._npz["frame_meta_json"].item()))
        self.xyz_i = self._npz["xyz_i"]
        self.packet_times_s = self._npz["packet_times_s"]
        self.frame_indices = self._npz["frame_indices"]
        self.frame_times_s = self._npz["frame_times_s"]
        self.packet_device_times_s = self._npz["packet_device_times_s"] if "packet_device_times_s" in self._npz.files else None
        self.map_bg_xyz = self._npz["map_bg_xyz"] if "map_bg_xyz" in self._npz.files else None

    def __len__(self) -> int:
        return int(len(self.frame_indices))

    def get_frame(self, slot: int) -> ReplayFrame:
        i = int(slot)
        return ReplayFrame(
            slot=i,
            frame_index=int(self.frame_indices[i]),
            time_s=float(self.frame_times_s[i]),
            xyz_i=self.xyz_i[i],
            packet_times_s=self.packet_times_s[i],
            packet_device_times_s=None if self.packet_device_times_s is None else self.packet_device_times_s[i],
        )

    def iter_frames(self) -> Iterator[ReplayFrame]:
        for i in range(len(self)):
            yield self.get_frame(i)

    def close(self) -> None:
        if self._npz is not None:
            self._npz.close()
            self._npz = None
        for arr in self._mmaps.values():
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
        self._mmaps.clear()

    def __enter__(self) -> "ReplayStreamReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
