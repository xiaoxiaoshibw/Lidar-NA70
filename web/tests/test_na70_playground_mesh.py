"""SYNTHETIC unit tests and FastAPI integration tests for Scheme A playground 3D mesh modeling."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.station_multiview_api import create_station_multiview_router
from na70_core import playground_mesh as pm


def _make_synthetic_stadium_cloud(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Build a synthetic 400m stadium with an intentional blind wedge, 4 goals, fence, canopy & facade."""
    true_frame = {
        "center_xy_m": [60.0, -15.0],
        "yaw_deg": -19.5,
        "half_straight_m": 42.2,
        "track_inner_radius_m": 36.5,
        "track_outer_radius_m": 46.3,
    }
    parts = []

    # 1. Ground points inside stadium EXCEPT an intentional blind zone (u < -26 or SW wedge)
    uu = rng.uniform(-48.0, 50.0, 95000)
    vv = rng.uniform(-90.0, 90.0, 95000)
    rr = pm.capsule_radius(uu, vv, 42.2)
    visible = (rr <= 46.5) & (~((uu < -24.0) | ((uu < -5.0) & (vv < -35.0))))
    gu, gv = uu[visible], vv[visible]
    gxy = pm.stadium_to_world(gu, gv, true_frame)
    # Gentle realistic drainage crown (0.05 m higher at track outer edge)
    gz = -0.05 + 0.0018 * pm.capsule_radius(gu, gv, 42.2) + rng.normal(0.0, 0.015, len(gu))
    parts.append(np.column_stack([gxy, gz]))

    # 2. Perimeter guardrail around north/east/south (skip west blind arc)
    ang = rng.uniform(-110.0, 125.0, 8000)
    rad = np.radians(ang)
    # Place guardrail at capsule radius 46.4 on curves and 53.5 on east straight
    r_list = []
    for a in rad:
        du, dv = math.cos(a), math.sin(a)
        lo, hi = 10.0, 110.0
        for _ in range(20):
            m = 0.5 * (lo + hi)
            ut, vt = m * du, m * dv
            rt = float(pm.capsule_radius(np.array([ut]), np.array([vt]), 42.2)[0])
            rlim = 53.5 if (ut > 0 and abs(vt) <= 42.2) else 46.4
            if rt < rlim:
                lo = m
            else:
                hi = m
        r_list.append((0.5 * (lo + hi) * du, 0.5 * (lo + hi) * dv))
    r_uv = np.asarray(r_list)
    fxy = pm.stadium_to_world(r_uv[:, 0], r_uv[:, 1], true_frame)
    fz = rng.uniform(0.5, 1.85, len(fxy))
    parts.append(np.column_stack([fxy, fz]))

    # 3. Four symmetric transverse small goals + North main goal
    for u_g, v_g, w_u, w_v, h_g in (
        (0.0, 53.5, 7.3, 2.2, 2.45),
        (34.5, 28.0, 1.5, 5.4, 2.00),
        (-34.5, 28.0, 1.5, 5.4, 2.00),
        (34.5, -28.0, 1.5, 5.4, 2.00),
        (-34.5, -28.0, 1.5, 5.4, 2.00),
    ):
        pts_u = rng.uniform(u_g - w_u * 0.5, u_g + w_u * 0.5, 650)
        pts_v = rng.uniform(v_g - w_v * 0.5, v_g + w_v * 0.5, 650)
        xy = pm.stadium_to_world(pts_u, pts_v, true_frame)
        parts.append(np.column_stack([xy, rng.uniform(0.3, h_g, 650)]))

    # 4. Distant tall building vertical facade at X = 180 m, Y in [-25, +25], Z in [4, 26]
    fx = np.full(3500, 180.0) + rng.normal(0.0, 0.04, 3500)
    fy = rng.uniform(-25.0, 25.0, 3500)
    fz = rng.uniform(4.0, 26.0, 3500)
    parts.append(np.column_stack([fx, fy, fz]))

    return np.vstack(parts), true_frame


def test_scheme_a_end_to_end_separates_measured_and_completed_layers(tmp_path):
    """SYNTHETIC: verifies stadium recovery, C0 boundary continuity, strict provenance, and OBJ/GLB roundtrip."""
    cfg, _ = pm.load_config()
    rng = np.random.default_rng(42)
    pts, true_frame = _make_synthetic_stadium_cloud(rng)

    layers, summary = pm.build_playground_model(pts, cfg)
    assert summary["claims"]["absolute_accuracy"] == "NOT_EVALUATED"
    assert summary["claims"]["completion_separated_from_measured"] is True

    # Stadium frame recovered accurately from symmetric goals & perimeter
    fr = summary["stadium_frame"]
    assert abs(fr["center_xy_m"][0] - true_frame["center_xy_m"][0]) < 1.2
    assert abs(fr["center_xy_m"][1] - true_frame["center_xy_m"][1]) < 1.2
    assert abs(fr["yaw_deg"] - true_frame["yaw_deg"]) < 1.0

    # Strict provenance separation: measured ground has blind hole (< 90% coverage), completion fills remainder
    gc = summary["ground_coverage"]
    assert 0.45 < gc["stadium_oval_measured_fraction"] < 0.90
    assert gc["stadium_oval_completed_area_m2"] > 1000.0
    assert abs(
        gc["stadium_oval_measured_area_m2"] + gc["stadium_oval_completed_area_m2"] - gc["stadium_oval_area_m2"]
    ) < 1.0

    # Measured layers and completed layers are disjoint
    layer_map = {ly.name: ly for ly in layers}
    assert layer_map["measured_ground_infield"].provenance == "MEASURED"
    assert layer_map["completed_ground_infield"].provenance == "FITTED_COMPLETION"
    assert len(layer_map["measured_ground_infield"].triangles) > 1000
    assert len(layer_map["completed_ground_infield"].triangles) > 200
    assert len(layer_map["measured_building_facades"].triangles) > 200
    assert summary["building_facades"]["patch_count"] >= 1

    # Ground vertical fit residual is tight (< 0.08 m on synthetic 1.5 cm noise)
    assert summary["evaluation"]["stadium_ground_vertical_residual"]["p50_m"] < 0.08

    # Export both complete and measured-only OBJ + GLB and verify round-trip integrity
    measured_only = [ly for ly in layers if ly.provenance == "MEASURED"]
    obj_info = pm.write_obj_with_mtl(tmp_path / "complete.obj", layers, cfg["materials"])
    glb_comp = pm.write_glb(tmp_path / "complete.glb", layers, cfg["materials"], y_up_gltf=True)
    glb_meas = pm.write_glb(tmp_path / "measured.glb", measured_only, cfg["materials"], y_up_gltf=True)

    assert obj_info["triangles"] == summary["totals"]["total_triangles"]
    assert glb_comp["triangles"] == summary["totals"]["total_triangles"]
    assert glb_meas["triangles"] == summary["totals"]["measured_triangles"]
    assert glb_meas["triangles"] < glb_comp["triangles"]

    hdr_comp = pm.read_glb_summary(tmp_path / "complete.glb")
    hdr_meas = pm.read_glb_summary(tmp_path / "measured.glb")
    assert hdr_comp["triangles"] == summary["totals"]["total_triangles"]
    assert all(not n.startswith("completed_") for n in hdr_meas["nodes"])
    assert any(n.startswith("completed_") for n in hdr_comp["nodes"])


def test_playground_mesh_rejects_invalid_inputs():
    """SYNTHETIC: non-finite points and empty clouds raise explicit ValueError."""
    cfg, _ = pm.load_config()
    with pytest.raises(ValueError, match="non-finite"):
        pm.build_playground_model(np.array([[np.nan, 0.0, 0.0]]), cfg)
    with pytest.raises(ValueError, match="non-empty"):
        pm.build_playground_model(np.zeros((0, 3)), cfg)


def test_mesh_model_api_discovers_and_serves_glb_obj_viewer(tmp_path):
    """SYNTHETIC: FastAPI router serves mesh-models list, metrics, GLB/OBJ/viewer, and blocks traversal."""
    run_dir = tmp_path / "Plan" / "evidence" / "slam" / "20261127-synthetic-mesh-v1"
    run_dir.mkdir(parents=True)
    cfg, _ = pm.load_config()
    box_v, box_f = pm._box_mesh(np.array([0.0, 0.0, 1.0]), np.array([2.0, 2.0, 2.0]))
    ly = pm.MeshLayer(name="measured_goals", provenance="MEASURED", vertices=box_v, triangles=box_f)
    pm.write_glb(run_dir / "playground_complete.glb", [ly], cfg["materials"])
    pm.write_obj_with_mtl(run_dir / "playground_complete.obj", [ly], cfg["materials"])
    (run_dir / "viewer.html").write_text("<html>ok</html>", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({
        "schema": "na70-playground-mesh-model-v1",
        "status": "REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION",
        "config_version": "na70-playground-mesh-v1",
        "source_points": 100,
        "ground_coverage": {"stadium_oval_measured_fraction": 0.82},
        "totals": {"measured_triangles": 12, "completed_triangles": 4, "total_triangles": 16},
        "evaluation": {},
        "exports": {},
        "figures": [],
        "claims": {"absolute_accuracy": "NOT_EVALUATED"},
    }), encoding="utf-8")

    app = FastAPI()
    app.include_router(create_station_multiview_router(tmp_path))
    with TestClient(app) as client:
        listing = client.get("/api/mapping/station-multiview/mesh-models").json()
        assert listing["latest"] == "20261127-synthetic-mesh-v1"
        assert listing["models"][0]["has_complete_glb"] is True
        detail = client.get("/api/mapping/station-multiview/mesh-models/20261127-synthetic-mesh-v1").json()
        assert detail["claims"]["absolute_accuracy"] == "NOT_EVALUATED"
        glb_resp = client.get("/api/mapping/station-multiview/mesh-models/20261127-synthetic-mesh-v1/artifacts/playground_complete.glb")
        assert glb_resp.status_code == 200
        assert glb_resp.content[:4] == b"glTF"
        assert client.get("/api/mapping/station-multiview/mesh-models/20261127-synthetic-mesh-v1/artifacts/viewer.html").status_code == 200
        assert client.get("/api/mapping/station-multiview/mesh-models/20261127-synthetic-mesh-v1/artifacts/secret.py").status_code == 404
