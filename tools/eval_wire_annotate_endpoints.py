"""Manual-review rope endpoint annotation helper (PENDING_MANUAL_REVIEW only).

Exports per-frame 3-view point-cloud inspection sheets (Top X-Y, Side X-Z,
Front Y-Z) plus a structured JSON template for future human G0 ground-truth
review.

STRICT POLICY:
  * Every exported frame starts with ``review_status = "PENDING_MANUAL_REVIEW"``,
    ``is_ground_truth = false``, ``endpoint_a_m = null``, ``endpoint_b_m = null``.
  * Optional tracker outputs are stored strictly under ``tracker_reference_hint``
    as read-only visual context and are NEVER copied into human endpoint fields.
  * ``--validate`` checks human-reviewed files and rejects any unreviewed or
    incomplete template from being treated as ground truth.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]

from backend import decoder  # noqa: E402


SCHEMA_VERSION = "na70-wire-manual-endpoint-review-v1"
STATUS_PENDING = "PENDING_MANUAL_REVIEW"
STATUS_REVIEWED = "HUMAN_REVIEWED"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pending_annotation_template(
    pcap_path: Path,
    frame_indices: list[int],
    *,
    window_frames: int = 10,
    tracker_hints_by_frame: dict[int, dict] | None = None,
) -> dict:
    """Build a strictly pending-review annotation payload (never ground truth)."""
    hints = tracker_hints_by_frame or {}
    rel_pcap = str(pcap_path.relative_to(ROOT)).replace("\\", "/") if pcap_path.is_relative_to(ROOT) else str(pcap_path)
    items = []
    for fidx in sorted(set(int(f) for f in frame_indices)):
        h = hints.get(fidx)
        items.append({
            "frame_index": fidx,
            "window_start_frame": max(0, fidx - window_frames + 1),
            "window_end_frame": fidx,
            "review_status": STATUS_PENDING,
            "is_ground_truth": False,
            "reviewer": None,
            "reviewed_at": None,
            "rope_present": None,
            "endpoint_a_m": None,
            "endpoint_b_m": None,
            "holder_a_visible": None,
            "holder_b_visible": None,
            "notes": "",
            "inspection_sheet": f"sheets/frame_{fidx:04d}_3view.png",
            "tracker_reference_hint": (
                {
                    "warning": "ALGORITHM_HINT_ONLY_NOT_GROUND_TRUTH",
                    "status": h.get("status"),
                    "center_m": h.get("center_m"),
                    "measured_segment_m": h.get("measured_segment_m"),
                    "center_range_m": h.get("center_range_m"),
                }
                if h is not None
                else None
            ),
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_PENDING,
        "is_ground_truth": False,
        "policy_warning": "PENDING MANUAL HUMAN REVIEW ONLY — DO NOT USE AS AUTOMATIC GROUND TRUTH",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_pcap": rel_pcap,
        "source_pcap_sha256": _sha256_file(pcap_path) if pcap_path.is_file() else None,
        "window_frames": int(window_frames),
        "frames": items,
    }


def validate_annotation_payload(payload: dict) -> tuple[bool, list[str]]:
    """Validate whether an annotation file has passed manual human review."""
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {payload.get('schema_version')!r}")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        errors.append("frames must be a non-empty list")
        return False, errors
    for item in frames:
        fidx = item.get("frame_index")
        if item.get("review_status") != STATUS_REVIEWED:
            errors.append(f"frame {fidx}: review_status is {item.get('review_status')!r} (not {STATUS_REVIEWED})")
            continue
        if not item.get("reviewer") or not item.get("reviewed_at"):
            errors.append(f"frame {fidx}: missing reviewer or reviewed_at")
        present = item.get("rope_present")
        if not isinstance(present, bool):
            errors.append(f"frame {fidx}: rope_present must be boolean")
            continue
        if present:
            for key in ("endpoint_a_m", "endpoint_b_m"):
                pt = item.get(key)
                if not (isinstance(pt, list) and len(pt) == 3 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in pt)):
                    errors.append(f"frame {fidx}: invalid {key}")
            if isinstance(item.get("endpoint_a_m"), list) and isinstance(item.get("endpoint_b_m"), list):
                span = float(np.linalg.norm(np.asarray(item["endpoint_b_m"]) - np.asarray(item["endpoint_a_m"])))
                if not (0.5 <= span <= 50.0):
                    errors.append(f"frame {fidx}: implausible reviewed span {span:.2f} m")
    return len(errors) == 0, errors


def render_inspection_sheet(
    out_png: Path,
    pts_xyz: np.ndarray,
    frame_index: int,
    *,
    hint_segment_m: list[list[float]] | None = None,
) -> None:
    """Render 3-view point cloud inspection sheet clearly watermarked PENDING_MANUAL_REVIEW."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))
    views = [("Top X-Y (sensor m)", 0, 1), ("Side X-Z (sensor m)", 0, 2), ("Front Y-Z (sensor m)", 1, 2)]
    if len(pts_xyz) > 0:
        r = np.linalg.norm(pts_xyz, axis=1)
        valid = (r >= 7.4) & (r <= 105.0)
        pts = pts_xyz[valid]
    else:
        pts = np.empty((0, 3), dtype=np.float64)

    seg = np.asarray(hint_segment_m, dtype=np.float64) if hint_segment_m is not None else None
    if seg is not None and seg.shape == (2, 3):
        c = seg.mean(axis=0)
        roi = pts[np.linalg.norm(pts - c[None, :], axis=1) <= 10.0] if len(pts) else pts
    else:
        roi = pts

    for ax, (title, i, j) in zip(axes, views):
        if len(roi) > 0:
            ax.scatter(roi[:, i], roi[:, j], s=8, c="#0284c7", alpha=0.65, label="Raw points")
        if seg is not None and seg.shape == (2, 3):
            ax.plot(seg[:, i], seg[:, j], color="#f97316", lw=1.8, ls="--", label="Tracker hint (NOT GT)")
            ax.scatter(seg[:, i], seg[:, j], s=36, c="#ea580c", marker="x")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(["X (m)", "Y (m)", "Z (m)"][i])
        ax.set_ylabel(["X (m)", "Y (m)", "Z (m)"][j])
        ax.grid(True, alpha=0.35)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        f"Frame {frame_index} — PENDING_MANUAL_REVIEW / NOT_GROUND_TRUTH (verify endpoints in sensor XYZ)",
        fontsize=11,
        fontweight="bold",
        color="#b91c1c",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export pending-review rope endpoint annotation templates (NOT ground truth)")
    ap.add_argument("--pcap", type=Path, help="Input NA70 lidar.pcap file")
    ap.add_argument("--output-dir", type=Path, help="Output directory for template JSON + 3-view PNG sheets")
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="Explicit frame indices to export")
    ap.add_argument("--step", type=int, default=50, help="Frame sampling step if --frames is omitted")
    ap.add_argument("--window-frames", type=int, default=10, help="Causal accumulation frames per inspection sheet")
    ap.add_argument("--validate", type=Path, default=None, help="Validate an existing reviewed annotation JSON")
    args = ap.parse_args()

    if args.validate is not None:
        payload = json.loads(args.validate.read_text(encoding="utf-8"))
        ok, errs = validate_annotation_payload(payload)
        print(json.dumps({"valid_human_reviewed": ok, "error_count": len(errs), "errors": errs[:20]}, ensure_ascii=False, indent=2))
        return 0 if ok else 2

    if args.pcap is None or args.output_dir is None:
        ap.error("--pcap and --output-dir are required unless --validate is used")

    scan = decoder.scan_pcap(args.pcap)
    complete = [(idx, meta) for idx, meta in enumerate(scan.frames) if meta["complete"]]
    if not complete:
        raise RuntimeError(f"No complete frames in {args.pcap}")
    max_f = complete[-1][0]
    target_frames = args.frames if args.frames else list(range(args.window_frames, max_f + 1, max(1, args.step)))

    # Decode only frames needed for requested causal windows
    needed: set[int] = set()
    for tf in target_frames:
        for f in range(max(0, tf - args.window_frames + 1), tf + 1):
            needed.add(f)
    decoded: dict[int, np.ndarray] = {}
    with args.pcap.open("rb") as fh:
        for idx, meta in complete:
            if idx in needed:
                decoded[idx] = decoder.decode_frame(args.pcap, meta, install_direction=1, source=fh)[:, :3]

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for tf in target_frames:
        slices = [decoded[f] for f in range(max(0, tf - args.window_frames + 1), tf + 1) if f in decoded and len(decoded[f]) > 0]
        cloud = np.vstack(slices) if slices else np.empty((0, 3), dtype=np.float64)
        render_inspection_sheet(out_dir / f"sheets/frame_{tf:04d}_3view.png", cloud, tf)

    payload = build_pending_annotation_template(args.pcap, target_frames, window_frames=args.window_frames)
    out_json = out_dir / "pending_endpoint_annotations.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[annotate] Wrote {len(target_frames)} PENDING_MANUAL_REVIEW templates to {out_json} (is_ground_truth=False)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
