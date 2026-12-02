"""Tests for `/api/wire/showcase/*` full-scope showcase API."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from backend import wire_showcase_api


ROOT = Path(__file__).resolve().parents[2]


def test_showcase_synthetic_catalog_timeline_and_4d_cloud(tmp_path: Path):
    """Works standalone without PCAPs: serves SYNTHETIC airborne 200 m+ and full-feature playground."""
    app = FastAPI()
    app.include_router(wire_showcase_api.create_wire_showcase_router(tmp_path))
    client = TestClient(app)

    cat = client.get("/api/wire/showcase/catalog")
    assert cat.status_code == 200
    body = cat.json()
    assert body["schema_version"] == wire_showcase_api.SCHEMA_VERSION
    assert body["config_hashes"]["wire_playground_v9"] == "8e6e246b121d8930b544fbdb9778a1cbdb3731d7f4366776d44e76db7a87f8ed"
    assert len(body["groups"]) == 1
    assert body["groups"][0]["id"] == "synthetic_airborne_200m"

    # 1) Airborne 235 m approach synthetic sequence
    ab = client.get("/api/wire/showcase/sessions/synth_airborne_235m_approach/timeline")
    assert ab.status_code == 200
    ab_data = ab.json()
    assert ab_data["is_synthetic"] is True
    assert ab_data["is_airborne"] is True
    assert ab_data["background_mode"] == "MODE_AIRBORNE_OPEN_AIR"
    assert "PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED" in ab_data["evidence_label"]
    assert ab_data["summary"]["measured_count"] >= 5
    over200 = [
        r for r in ab_data["rows"]
        if (r.get("avoidance") or {}).get("has_active_wire")
        and (r.get("avoidance") or {}).get("exceeds_200m_detection")
    ]
    assert len(over200) >= 2
    assert over200[0]["avoidance"]["conservative_ttc_s"] is not None
    assert over200[0]["ego_motion_compensated"] is True
    assert len(ab_data["highlights"]) >= 1

    # 4D XYZI binary cloud check
    cld = client.get("/api/wire/showcase/sessions/synth_airborne_235m_approach/cloud?end_frame=10&count=3")
    assert cld.status_code == 200
    assert cld.headers["x-point-stride"] == "4"
    assert cld.headers["x-window-contains-future"] == "false"
    n_pts = int(cld.headers["x-point-count"])
    arr = np.frombuffer(cld.content, dtype="<f4").reshape(n_pts, 4)
    assert n_pts > 0
    assert float(arr[:, 3].max()) > 0.0  # intensity preserved!

    # 2) P6 Grade-C / uncalibrated rejection demo
    rej = client.get("/api/wire/showcase/sessions/synth_airborne_220m_grade_c_reject/timeline")
    assert rej.status_code == 200
    rej_rows = rej.json()["rows"]
    assert all(r["ego_motion_compensated"] is False for r in rej_rows)
    statuses = {r["ego_motion_status"] for r in rej_rows}
    assert "UNOBSERVABLE_TIME_GRADE" in statuses
    assert "UNOBSERVABLE_EXTRINSIC" in statuses

    # 3) Full-feature playground maneuver + 3D humans + unknown cart synthetic sequence
    pg = client.get("/api/wire/showcase/sessions/synth_playground_maneuver_humans/timeline")
    assert pg.status_code == 200
    pg_data = pg.json()
    assert pg_data["summary"]["measured_count"] >= 5
    assert pg_data["summary"]["unique_moving_tracks"] >= 2
    # Second request hits disk/memory cache identically
    pg2 = client.get("/api/wire/showcase/sessions/synth_playground_maneuver_humans/timeline")
    assert pg2.status_code == 200
    assert pg2.json()["cache_key"] == pg_data["cache_key"]


def test_showcase_media_security_and_evidence_endpoints():
    """Verify allowlist media serving and strict path-traversal rejection."""
    app = FastAPI()
    app.include_router(wire_showcase_api.create_wire_showcase_router(ROOT))
    client = TestClient(app)

    ev = client.get("/api/wire/showcase/evidence")
    assert ev.status_code == 200
    data = ev.json()
    assert data["schema_version"] == wire_showcase_api.SCHEMA_VERSION
    if (ROOT / "Plan/evidence/thin-wire/20261128-human-3d-delivery/metrics.json").is_file():
        assert data["human_3d"]["synthetic_summary"]["human_f1"] > 0.95
    if data["charts"]:
        r_img = client.get(data["charts"][0]["url"])
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/png"

    # Reject unknown pack, path traversal, and non-media extensions
    assert client.get("/api/wire/showcase/media/unknown_pack/a.png").status_code == 404
    assert client.get("/api/wire/showcase/media/v9_charts/..%2F..%2FREADME.md").status_code in (400, 404)
    assert client.get("/api/wire/showcase/media/v9_charts/metrics.json").status_code == 404


def test_showcase_real_1125_mode_m_and_static_context_when_present():
    """Integration check against real 1125 S2 Mode M + aligned SLAM context (skipped if PCAPs absent)."""
    s2_dir = ROOT / "radar_capture_data/1125/20261125-165238-426300往远处走/raw/lidar.pcap"
    slam_npz = ROOT / "Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz"
    if not s2_dir.is_file() or not slam_npz.is_file():
        return

    app = FastAPI()
    app.include_router(wire_showcase_api.create_wire_showcase_router(ROOT))
    client = TestClient(app)

    cat = client.get("/api/wire/showcase/catalog").json()
    assert cat["default_session"] == "1125_s2_receding"
    assert cat["default_mode"] == "mode_m"

    tl = client.get("/api/wire/showcase/sessions/1125_s2_receding/timeline?mode=mode_m")
    assert tl.status_code == 200
    tl_data = tl.json()
    assert tl_data["identity_status"] == "NOT_EVALUATED"
    assert tl_data["background_mode"] == "MODE_M_STATIC_MAP"
    assert tl_data["summary"]["lost_count"] == 0
    assert tl_data["summary"]["measured_count"] >= 80
    assert tl_data["summary"]["unique_non_holder_tracks"] >= 30
    assert any(r.get("imm_mode_probs") is not None for r in tl_data["rows"])
    assert any(len(r.get("moving_objects") or ()) >= 4 for r in tl_data["rows"])

    # Real 4D cloud preserves non-zero intensity
    cld = client.get("/api/wire/showcase/sessions/1125_s2_receding/cloud?end_frame=150&count=5")
    assert cld.status_code == 200
    n_pts = int(cld.headers["x-point-count"])
    arr = np.frombuffer(cld.content, dtype="<f4").reshape(n_pts, 4)
    assert n_pts > 1000
    assert float(arr[:, 3].max()) > 0.0

    # Aligned SLAM static context cloud
    ctx = client.get("/api/wire/showcase/sessions/1125_s2_receding/static-context?limit=15000")
    assert ctx.status_code == 200
    n_ctx = int(ctx.headers["x-point-count"])
    assert 5000 <= n_ctx <= 15000

    # Pre-baked 2.5D SLAM basemap PNG + map_frame transform metadata
    assert tl_data["map_frame"]["kind"] == "slam_1125"
    assert tl_data["map_frame"]["basemap_url"] == "/api/wire/showcase/basemap/1125_slam"
    bm = client.get("/api/wire/showcase/basemap/1125_slam")
    assert bm.status_code == 200
    assert bm.headers["content-type"] == "image/png"
    assert len(bm.content) > 20_000

    # Bounded max_points cloud sampling for lightweight 60fps 2.5D overlay
    cld_sub = client.get("/api/wire/showcase/sessions/1125_s2_receding/cloud?end_frame=150&count=5&max_points=4000")
    assert cld_sub.status_code == 200
    assert int(cld_sub.headers["x-point-count"]) <= 4000

    # On-demand live inspection on a confirmed MEASURED_CURRENT frame returns body support points
    ins = client.post(
        "/api/wire/showcase/live-inspect",
        json={"session_key": "1125_s2_receding", "mode": "mode_m", "end_frame": 60, "span_frames": 61},
    )
    assert ins.status_code == 200
    ins_data = ins.json()
    assert ins_data["latest"] is not None
    assert ins_data["latest"]["status"] == "MEASURED_CURRENT"
    assert len(ins_data["body_support_points"]) > 0
