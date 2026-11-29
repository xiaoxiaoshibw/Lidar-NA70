"""Read-only FastAPI router surfacing multi-heading fixed-station evidence packs.

Discovers completed ``na70-seven-heading-playground-v1`` runs under
``Plan/evidence/slam/`` (without modifying or fabricating captures), serving
structured metrics, binary point-cloud buffers for the main Three.js viewer,
BEV PNGs, and the self-contained offline HTML viewer.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response


SCHEMA_ID = "na70-seven-heading-playground-v1"
MESH_SCHEMA_ID = "na70-playground-mesh-model-v1"
SAFE_EXTENSIONS = {".png", ".html", ".json", ".md"}
MESH_SAFE_EXTENSIONS = {".png", ".html", ".json", ".md", ".glb", ".obj", ".mtl"}


def _discover_mesh_models(repo_root: Path) -> list[dict]:
    slam_dir = Path(repo_root) / "Plan" / "evidence" / "slam"
    if not slam_dir.is_dir():
        return []
    found = []
    for folder in sorted(slam_dir.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        metrics_path = folder / "metrics.json"
        if not metrics_path.is_file():
            continue
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if metrics.get("schema") != MESH_SCHEMA_ID:
            continue
        found.append({
            "run_id": folder.name,
            "status": metrics.get("status", "REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION"),
            "config_version": metrics.get("config_version"),
            "source_points": metrics.get("source_points", 0),
            "ground_coverage": metrics.get("ground_coverage", {}),
            "totals": metrics.get("totals", {}),
            "evaluation": metrics.get("evaluation", {}),
            "exports": metrics.get("exports", {}),
            "figures": metrics.get("figures", []),
            "has_viewer_html": (folder / "viewer.html").is_file(),
            "has_complete_glb": (folder / "playground_complete.glb").is_file(),
            "has_measured_glb": (folder / "playground_measured_only.glb").is_file(),
            "has_complete_obj": (folder / "playground_complete.obj").is_file(),
            "claims": metrics.get("claims", {}),
        })
    return found


def _discover_runs(repo_root: Path) -> list[dict]:
    slam_dir = Path(repo_root) / "Plan" / "evidence" / "slam"
    if not slam_dir.is_dir():
        return []
    found = []
    for folder in sorted(slam_dir.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        metrics_path = folder / "metrics.json"
        if not metrics_path.is_file():
            continue
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if metrics.get("schema") != SCHEMA_ID:
            continue
        qg = metrics.get("quality_gates", {})
        found.append({
            "run_id": folder.name,
            "status": metrics.get("status", "REAL_PCAP_DIAGNOSTIC"),
            "config_version": metrics.get("config_version"),
            "anchor_session": metrics.get("anchor_session"),
            "session_count": len(metrics.get("sessions", [])),
            "pass_count": qg.get("pass_count", 0),
            "degraded_count": qg.get("degraded_count", 0),
            "merged_points": metrics.get("merged", {}).get("points", 0),
            "has_cloud_npz": (folder / "merged_playground.npz").is_file(),
            "has_viewer_html": (folder / "viewer.html").is_file(),
            "figures": metrics.get("figures", []),
            "claims": metrics.get("claims", {}),
        })
    return found


def create_station_multiview_router(repo_root: Path) -> APIRouter:
    router = APIRouter(prefix="/api/mapping/station-multiview", tags=["station-multiview"])
    slam_dir = (Path(repo_root) / "Plan" / "evidence" / "slam").resolve()

    def _run_dir(run_id: str) -> Path:
        safe_id = Path(run_id).name
        if safe_id != run_id or safe_id in ("", ".", ".."):
            raise HTTPException(400, "非法证据目录编号")
        candidate = (slam_dir / safe_id).resolve()
        if not candidate.is_relative_to(slam_dir) or not (candidate / "metrics.json").is_file():
            raise HTTPException(404, "未找到多朝向固定站位建图结果")
        try:
            metrics = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(500, f"读取指标失败: {exc}") from exc
        if metrics.get("schema") != SCHEMA_ID:
            raise HTTPException(404, "目录不是多朝向固定站位证据包")
        return candidate

    @router.get("/runs")
    def list_runs():
        runs = _discover_runs(repo_root)
        return {"runs": runs, "latest": runs[0]["run_id"] if runs else None}

    @router.get("/runs/{run_id}")
    def get_run(run_id: str):
        folder = _run_dir(run_id)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        return {
            "run_id": folder.name,
            "schema": metrics.get("schema"),
            "status": metrics.get("status"),
            "config_version": metrics.get("config_version"),
            "anchor_session": metrics.get("anchor_session"),
            "imu_lidar_prior": metrics.get("imu_lidar_prior"),
            "global_ground": metrics.get("global_ground"),
            "merged": metrics.get("merged"),
            "modeling": metrics.get("modeling"),
            "sessions": metrics.get("sessions"),
            "adjacent_pairs": metrics.get("adjacent_pairs"),
            "cycle_closures": metrics.get("cycle_closures"),
            "global_graph": metrics.get("global_graph"),
            "quality_gates": metrics.get("quality_gates"),
            "map_quality": metrics.get("map_quality"),
            "figures": metrics.get("figures", []),
            "viewer": metrics.get("viewer"),
            "claims": metrics.get("claims"),
            "limitations": metrics.get("limitations", []),
            "elapsed_seconds": manifest.get("elapsed_seconds"),
            "peak_memory_mb": manifest.get("peak_memory_mb"),
            "has_cloud_npz": (folder / "merged_playground.npz").is_file(),
        }

    @router.get("/runs/{run_id}/cloud")
    def get_cloud(
        run_id: str,
        limit: int = Query(180000, ge=1000, le=600000),
        sessions: str | None = Query(None, description="逗号分隔的会话索引 0..6"),
    ):
        """Return compact binary cloud: uint32 header_len + JSON + Nx5 float32 (x,y,z,intensity,obs)."""
        folder = _run_dir(run_id)
        npz_path = folder / "merged_playground.npz"
        if not npz_path.is_file():
            raise HTTPException(404, "缺少合并点云 NPZ 文件")
        with np.load(npz_path, allow_pickle=False) as archive:
            points = np.asarray(archive["points"], dtype=np.float32)
            intensity = np.asarray(archive["intensity"], dtype=np.float32)
            sess_idx = np.asarray(archive["session_index"], dtype=np.uint8)
            observations = np.asarray(archive["observations"], dtype=np.float32)
        if sessions is not None and sessions.strip():
            try:
                allowed = {int(part.strip()) for part in sessions.split(",") if part.strip()}
            except ValueError as exc:
                raise HTTPException(422, "sessions 必须是整数索引列表") from exc
            mask = np.isin(sess_idx, list(allowed))
            points = points[mask]
            intensity = intensity[mask]
            observations = observations[mask]
        total = len(points)
        if total > limit:
            take = np.linspace(0, total - 1, limit, dtype=np.int64)
            points = points[take]
            intensity = intensity[take]
            observations = observations[take]
        packed = np.column_stack((points, intensity, observations)).astype("<f4", copy=False)
        header = json.dumps({
            "version": 1,
            "run_id": folder.name,
            "total_points": int(total),
            "returned_points": int(len(packed)),
            "stride": 5,
            "fields": ["x", "y", "z", "intensity", "observations"],
            "dtype": "float32-le",
            "status": "REAL_PCAP_DIAGNOSTIC",
            "absolute_accuracy": "NOT_EVALUATED",
        }, ensure_ascii=False).encode("utf-8")
        header += b" " * (-len(header) % 4)
        return Response(
            struct.pack("<I", len(header)) + header + packed.tobytes(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/runs/{run_id}/artifacts/{name}")
    def get_artifact(run_id: str, name: str):
        folder = _run_dir(run_id)
        safe_name = Path(name).name
        if safe_name != name:
            raise HTTPException(400, "非法产物文件名")
        path = (folder / safe_name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or path.suffix.lower() not in SAFE_EXTENSIONS:
            raise HTTPException(404, "产物文件不存在或不允许下载")
        media_map = {
            ".png": "image/png",
            ".html": "text/html; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".md": "text/markdown; charset=utf-8",
        }
        return Response(
            path.read_bytes(),
            media_type=media_map[path.suffix.lower()],
            headers={"Cache-Control": "no-store"},
        )

    def _mesh_dir(run_id: str) -> Path:
        safe_id = Path(run_id).name
        if safe_id != run_id or safe_id in ("", ".", ".."):
            raise HTTPException(400, "非法模型目录编号")
        candidate = (slam_dir / safe_id).resolve()
        if not candidate.is_relative_to(slam_dir) or not (candidate / "metrics.json").is_file():
            raise HTTPException(404, "未找到操场三维网格模型结果")
        try:
            metrics = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(500, f"读取模型指标失败: {exc}") from exc
        if metrics.get("schema") != MESH_SCHEMA_ID:
            raise HTTPException(404, "目录不是操场三维网格模型证据包")
        return candidate

    @router.get("/mesh-models")
    def list_mesh_models():
        models = _discover_mesh_models(repo_root)
        return {"models": models, "latest": models[0]["run_id"] if models else None}

    @router.get("/mesh-models/{run_id}")
    def get_mesh_model(run_id: str):
        folder = _mesh_dir(run_id)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        return {
            "run_id": folder.name,
            **metrics,
            "elapsed_seconds": manifest.get("elapsed_seconds"),
            "peak_memory_mb": manifest.get("peak_memory_mb"),
        }

    @router.get("/mesh-models/{run_id}/artifacts/{name}")
    def get_mesh_artifact(run_id: str, name: str):
        folder = _mesh_dir(run_id)
        safe_name = Path(name).name
        if safe_name != name:
            raise HTTPException(400, "非法模型产物文件名")
        path = (folder / safe_name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or path.suffix.lower() not in MESH_SAFE_EXTENSIONS:
            raise HTTPException(404, "模型产物不存在或不允许下载")
        media_map = {
            ".png": "image/png",
            ".html": "text/html; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".md": "text/markdown; charset=utf-8",
            ".glb": "model/gltf-binary",
            ".obj": "text/plain; charset=utf-8",
            ".mtl": "text/plain; charset=utf-8",
        }
        headers = {"Cache-Control": "no-store"}
        if path.suffix.lower() in {".glb", ".obj", ".mtl"}:
            headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
        return Response(
            path.read_bytes(),
            media_type=media_map[path.suffix.lower()],
            headers=headers,
        )

    return router
