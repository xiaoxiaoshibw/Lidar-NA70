"""Offline CLI builder for Scheme A NA70 playground 3D mesh modeling (MEASURED + FITTED_COMPLETION).

Consumes an existing leveled static merged cloud (e.g. from
``Plan/evidence/slam/20261126-1125-seven-heading-v1/merged_playground.npz``) and
generates a self-contained evidence pack containing:
  - ``playground_complete.obj`` + ``.mtl`` and ``playground_complete.glb``
  - ``playground_measured_only.obj`` + ``.mtl`` and ``playground_measured_only.glb``
  - ``viewer.html`` (zero-CDN offline WebGL2 3D mesh + point-cloud interactive viewer)
  - ``mesh_provenance_bev.png``, ``mesh_3d_views.png``, ``mesh_residual_audit.png``
  - ``metrics.json``, ``manifest.json``, ``REPORT.md``, and ``source/`` snapshot

All blind-zone geometric completion layers are strictly separated from measured
surfaces; absolute 3D survey accuracy stays ``NOT_EVALUATED``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "packages" / "na70_core"))

from na70_core import playground_mesh as pm  # noqa: E402
from na70_core.scene import voxel_downsample  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_mb() -> float | None:
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        else:
            import resource
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return None
    return None


def verify_exports_with_open3d(out_dir: Path, complete_obj: Path, complete_glb: Path, measured_glb: Path) -> dict:
    """Round-trip read back exported OBJ & GLB files using Open3D + binary GLB parser."""
    result: dict = {
        "glb_complete_header": pm.read_glb_summary(complete_glb),
        "glb_measured_header": pm.read_glb_summary(measured_glb),
    }
    try:
        import open3d as o3d
        m_obj = o3d.io.read_triangle_mesh(str(complete_obj))
        m_glb = o3d.io.read_triangle_mesh(str(complete_glb))
        result["open3d_obj_readback"] = {
            "vertices": int(len(m_obj.vertices)),
            "triangles": int(len(m_obj.triangles)),
            "has_normals": bool(m_obj.has_vertex_normals()),
            "finite": bool(np.isfinite(np.asarray(m_obj.vertices)).all()) if len(m_obj.vertices) else True,
        }
        result["open3d_glb_readback"] = {
            "vertices": int(len(m_glb.vertices)),
            "triangles": int(len(m_glb.triangles)),
            "finite": bool(np.isfinite(np.asarray(m_glb.vertices)).all()) if len(m_glb.vertices) else True,
        }
    except Exception as exc:
        result["open3d_warning"] = str(exc)
    return result


def render_diagnostic_figures(
    out_dir: Path,
    points: np.ndarray,
    layers: list[pm.MeshLayer],
    summary: dict,
    cfg: dict,
) -> list[str]:
    """Generate 3 high-resolution diagnostic PNG figures documenting measured vs completed coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    saved = []
    mats = cfg["materials"]
    layer_map = {ly.name: ly for ly in layers}
    frame = summary["stadium_frame"]

    def _draw_2d_layer(ax, ly: pm.MeshLayer, color, alpha=0.92, max_tris=45000, edgecolor="none", lw=0.0):
        if len(ly.triangles) == 0:
            return
        tris = ly.triangles
        if len(tris) > max_tris:
            tris = tris[np.linspace(0, len(tris) - 1, max_tris, dtype=np.int64)]
        polys = ly.vertices[tris, :2]
        coll = PolyCollection(polys, facecolors=color, edgecolors=edgecolor, linewidths=lw, alpha=alpha, antialiaseds=False)
        ax.add_collection(coll)

    # Figure 1: Provenance BEV comparison (Measured Only vs Complete with Explicit Blind-Zone Highlight)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9.2), facecolor="#0a141f")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0a141f")
        ax.set_xlim(-22, 165)
        ax.set_ylim(-125, 92)
        ax.set_aspect("equal")
        ax.grid(alpha=0.14, color="#6d8ea6")
        ax.set_xlabel("X 前向距离 (m)", color="#d8e6f0")
        ax.set_ylabel("Y 左向距离 (m)", color="#d8e6f0")
        ax.tick_params(colors="#b5cad8")

    # Left: Pure MEASURED layers only (shows real near-field & SW blind holes honestly)
    for lname, alpha in (
        ("measured_ground_surrounding", 0.72),
        ("measured_ground_track", 0.92),
        ("measured_ground_infield", 0.92),
        ("measured_perimeter_foliage_stands", 0.68),
        ("measured_west_canopy", 0.90),
        ("measured_perimeter_fence", 0.96),
        ("measured_goals", 1.0),
        ("measured_building_facades", 0.95),
    ):
        ly = layer_map.get(lname)
        if ly:
            _draw_2d_layer(ax1, ly, mats[lname]["rgba"][:3], alpha=alpha)
    ax1.scatter([0], [0], c="#ffffff", s=80, marker="*", zorder=15, label="雷达固定站位 (0,0)")
    ax1.annotate("站位近场与西侧看台盲区\n（无真实雷达回波）", xy=(12, 5), xytext=(-18, 52),
                 color="#ffb703", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#ffb703", lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#0a141f", ec="#ffb703", lw=0.7))
    ax1.annotate("西南角立柱遮挡楔\n（无真实回波）", xy=(42, -55), xytext=(-18, -95),
                 color="#ffb703", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#ffb703", lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", fc="#0a141f", ec="#ffb703", lw=0.7))
    ax1.legend(loc="upper right", facecolor="#0d1d2b", edgecolor="#3a556a", labelcolor="#f1f7fb", fontsize=8.5)
    gc = summary["ground_coverage"]
    ax1.set_title(
        f"纯实测表面重建层 (MEASURED ONLY)\n操场实测覆盖 {gc['stadium_oval_measured_fraction']*100:.1f}% ({gc['stadium_oval_measured_area_m2']:.0f} m²) · 盲区留空不脑补",
        color="#f1f7fb", fontsize=10.5,
    )

    # Right: Complete model with FITTED_COMPLETION highlighted cleanly!
    for lname, col, alpha in (
        ("measured_ground_surrounding", mats["measured_ground_surrounding"]["rgba"][:3], 0.65),
        ("measured_ground_track", mats["measured_ground_track"]["rgba"][:3], 0.92),
        ("measured_ground_infield", mats["measured_ground_infield"]["rgba"][:3], 0.92),
        ("completed_ground_infield", (0.85, 0.62, 0.16), 0.78),
        ("completed_ground_track", (0.95, 0.45, 0.12), 0.84),
        ("completed_pitch_markings", (0.98, 0.98, 0.96), 0.95),
        ("measured_perimeter_foliage_stands", mats["measured_perimeter_foliage_stands"]["rgba"][:3], 0.60),
        ("measured_west_canopy", mats["measured_west_canopy"]["rgba"][:3], 0.85),
        ("completed_west_grandstand", (0.96, 0.56, 0.24), 0.55),
        ("measured_perimeter_fence", mats["measured_perimeter_fence"]["rgba"][:3], 0.95),
        ("completed_perimeter_fence", (1.0, 0.72, 0.18), 0.98),
        ("measured_goals", (0.45, 0.95, 1.0), 1.0),
        ("completed_goal_frames", (1.0, 0.90, 0.22), 1.0),
        ("measured_building_facades", mats["measured_building_facades"]["rgba"][:3], 0.95),
    ):
        ly = layer_map.get(lname)
        if ly:
            _draw_2d_layer(ax2, ly, col, alpha=alpha)
    ax2.scatter([0], [0], c="#ffffff", s=80, marker="*", zorder=15)
    for col, lbl in (
        (mats["measured_ground_infield"]["rgba"][:3], "实测草坪 (MEASURED)"),
        (mats["measured_ground_track"]["rgba"][:3], "实测跑道 (MEASURED)"),
        ((0.85, 0.62, 0.16), "补全草坪盲区 (FITTED_COMPLETION)"),
        ((0.95, 0.45, 0.12), "补全跑道盲区 (FITTED_COMPLETION)"),
        ((0.96, 0.56, 0.24), "补全护栏/西看台包络 (FITTED)"),
        ((1.0, 0.90, 0.22), "参数化球门框架 (FITTED)"),
    ):
        ax2.scatter([], [], color=col, s=42, marker="s", label=lbl)
    ax2.legend(loc="upper right", facecolor="#0d1d2b", edgecolor="#3a556a", labelcolor="#f1f7fb", fontsize=8.0)
    ax2.set_title(
        f"完整操场网格（实测 + 盲区拟合补全高亮对照）\n拟合补全 {gc['stadium_oval_completed_area_m2']:.0f} m² ({(1-gc['stadium_oval_measured_fraction'])*100:.1f}%) · 拟合中心 ({frame['center_xy_m'][0]:.1f}, {frame['center_xy_m'][1]:.1f}) yaw={frame['yaw_deg']:.1f}°",
        color="#f1f7fb", fontsize=10.5,
    )

    fig.suptitle(
        "方案 A：1125 真实操场三维表面建模与盲区拟合分层对照 | REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION / 绝对精度 NOT_EVALUATED",
        color="#f1f7fb", fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "mesh_provenance_bev.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    saved.append("mesh_provenance_bev.png")

    # Figure 2: 2x2 3D Perspective Renders (Complete Hero, Measured-Only Hero, Goal Detail, Campus Skyline)
    fig = plt.figure(figsize=(17, 12), facecolor="#0a141f")

    def _draw_3d_scene(ax, include_completed: bool, xlim, ylim, zlim, elev, azim, title, highlight_comp=False):
        ax.set_facecolor("#0c1824")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, alpha=0.18)
        for ly in layers:
            if len(ly.triangles) == 0:
                continue
            if ly.provenance != "MEASURED" and not include_completed:
                continue
            tris = ly.triangles
            v = ly.vertices
            # Spatial cull to viewport bounds for crisp detail & fast matplotlib render
            ct = (v[tris[:, 0]] + v[tris[:, 1]] + v[tris[:, 2]]) / 3.0
            in_v = (
                (ct[:, 0] >= xlim[0] - 10) & (ct[:, 0] <= xlim[1] + 10)
                & (ct[:, 1] >= ylim[0] - 10) & (ct[:, 1] <= ylim[1] + 10)
                & (ct[:, 2] >= zlim[0] - 5) & (ct[:, 2] <= zlim[1] + 10)
            )
            tris = tris[in_v]
            if len(tris) == 0:
                continue
            cap = 22000 if "ground" in ly.name else 8000
            if len(tris) > cap:
                tris = tris[np.linspace(0, len(tris) - 1, cap, dtype=np.int64)]
            base_col = np.array(mats[ly.name]["rgba"][:3], dtype=np.float64)
            if highlight_comp and ly.provenance != "MEASURED":
                base_col = np.array([0.96, 0.62, 0.16], dtype=np.float64)
            # Simple directional sun shading per face
            tri_v = v[tris]
            fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn_len[fn_len < 1e-9] = 1.0
            fn = fn / fn_len
            sun = np.array([0.45, 0.35, 0.82])
            sun /= np.linalg.norm(sun)
            shade = np.clip(0.45 + 0.55 * np.abs(fn @ sun), 0.35, 1.05)
            fcols = np.clip(base_col[None, :] * shade[:, None], 0.0, 1.0)
            alpha = 0.72 if ly.name == "completed_west_grandstand" else 0.96
            rgba_arr = np.column_stack([fcols, np.full(len(fcols), alpha)])
            poly = Poly3DCollection(tri_v, facecolors=rgba_arr, edgecolors="none", linewidths=0.0)
            ax.add_collection3d(poly)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(colors="#a7c0d1", labelsize=7.5)
        ax.set_xlabel("X (m)", color="#c5dae8", fontsize=8)
        ax.set_ylabel("Y (m)", color="#c5dae8", fontsize=8)
        ax.set_zlabel("Z (m)", color="#c5dae8", fontsize=8)
        ax.set_title(title, color="#f1f7fb", fontsize=10, pad=6)

    ax_a = fig.add_subplot(2, 2, 1, projection="3d")
    _draw_3d_scene(ax_a, True, (-15, 155), (-115, 85), (-2, 42), elev=28, azim=-142,
                   title="1. 完整操场三维模型（实测 + 盲区补全自然材质）")

    ax_b = fig.add_subplot(2, 2, 2, projection="3d")
    _draw_3d_scene(ax_b, False, (-15, 155), (-115, 85), (-2, 42), elev=28, azim=-142,
                   title="2. 仅纯实测三维表面（盲区与遮挡原样保留）")

    ax_c = fig.add_subplot(2, 2, 3, projection="3d")
    _draw_3d_scene(ax_c, True, (-15, 155), (-115, 85), (-2, 42), elev=34, azim=-118,
                   title="3. 实测 vs 盲区拟合补全高亮（琥珀色 = 拟合补全层）", highlight_comp=True)

    ax_d = fig.add_subplot(2, 2, 4, projection="3d")
    _draw_3d_scene(ax_d, True, (-20, 290), (-240, 140), (-2, 58), elev=22, azim=-150,
                   title="4. 全景操场 + 远处实测高层建筑立面网格（最远 ~310 m）")

    fig.suptitle("方案 A 三维网格多视角渲染核查 | REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION", color="#f1f7fb", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "mesh_3d_views.png", dpi=155, bbox_inches="tight")
    plt.close(fig)
    saved.append("mesh_3d_views.png")

    # Figure 3: Residual & Layer Breakdown Audit
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), facecolor="#0d1722")
    for ax in axes:
        ax.set_facecolor("#111e2c")
        ax.tick_params(colors="#cbd8e3")
        ax.grid(alpha=0.2, color="#52718a")
        for sp in ax.spines.values():
            sp.set_color("#3c556b")

    # Left: Per-layer triangle count bar chart grouped by provenance
    l_names = [f"{it['label']}\n({'实测' if it['provenance']=='MEASURED' else '补全'})" for it in summary["layers"] if it["triangles"] > 0]
    l_tris = [it["triangles"] / 1000.0 for it in summary["layers"] if it["triangles"] > 0]
    l_cols = ["#2ec4b6" if it["provenance"] == "MEASURED" else "#ff9f1c" for it in summary["layers"] if it["triangles"] > 0]
    y_pos = np.arange(len(l_names))
    axes[0].barh(y_pos, l_tris, color=l_cols, height=0.68)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(l_names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("三角面片数（千面 / k triangles）", color="#d8e6f0")
    axes[0].set_title("各语义图层三角面片规模（青绿=实测，琥珀=拟合补全）", color="#f1f7fb", fontsize=10.5)
    for y_i, val in enumerate(l_tris):
        axes[0].text(val + max(l_tris) * 0.015, y_i, f"{val:.1f}k", va="center", color="#e0eef7", fontsize=8)

    # Right: Residual P50 / P95 summary bars across audited surfaces
    ev = summary["evaluation"]
    metrics_rows = []
    if ev["stadium_ground_vertical_residual"].get("status") == "EVALUATED":
        g_ev = ev["stadium_ground_vertical_residual"]
        metrics_rows.append(("操场实测地面\n(垂向 |ΔZ|)", g_ev["p50_m"], g_ev["p95_m"]))
    if ev["perimeter_fence_proxy"].get("status") == "EVALUATED":
        f_ev = ev["perimeter_fence_proxy"]
        metrics_rows.append(("实测周边护栏\n(点到网格)", f_ev["p50_m"], f_ev["p95_m"]))
    if ev["building_facades_matched_proxy"].get("status") == "EVALUATED":
        b_ev = ev["building_facades_matched_proxy"]
        metrics_rows.append(("实测远处楼栋立面\n(匹配点到面)", b_ev["p50_m"], b_ev["p95_m"]))
    if metrics_rows:
        x_m = np.arange(len(metrics_rows))
        p50s = [r[1] for r in metrics_rows]
        p95s = [r[2] for r in metrics_rows]
        axes[1].bar(x_m - 0.17, p50s, 0.32, color="#4cc9f0", label="中位残差 P50 (m)")
        axes[1].bar(x_m + 0.17, p95s, 0.32, color="#f77f00", label="95 分位残差 P95 (m)")
        for i, (v50, v95) in enumerate(zip(p50s, p95s)):
            axes[1].text(i - 0.17, v50 + 0.015, f"{v50:.3f}m", ha="center", color="#9ee7ff", fontsize=8.5)
            axes[1].text(i + 0.17, v95 + 0.015, f"{v95:.3f}m", ha="center", color="#ffd180", fontsize=8.5)
        axes[1].set_xticks(x_m)
        axes[1].set_xticklabels([r[0] for r in metrics_rows], fontsize=9)
        axes[1].set_ylabel("实测点到重建网格残差 (m)", color="#d8e6f0")
        axes[1].set_title("点云-网格内部几何贴合度审计（非绝对测绘精度）", color="#f1f7fb", fontsize=10.5)
        axes[1].legend(facecolor="#0d1722", edgecolor="#3c556b", labelcolor="#f1f7fb", fontsize=8.5)

    fig.suptitle("1125 操场三维建模图层构成与点到网格贴合度诊断 | 绝对精度 NOT_EVALUATED", color="#f1f7fb", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "mesh_residual_audit.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append("mesh_residual_audit.png")

    return saved


def write_offline_mesh_viewer(
    viewer_path: Path,
    layers: list[pm.MeshLayer],
    raw_points: np.ndarray,
    raw_intensity: np.ndarray,
    summary: dict,
    cfg: dict,
) -> dict:
    """Write a zero-CDN, self-contained offline WebGL2 shaded 3D mesh + point-cloud HTML viewer."""
    mats = cfg["materials"]
    frame = summary["stadium_frame"]
    cx, cy = float(frame["center_xy_m"][0]), float(frame["center_xy_m"][1])

    # Pack each non-empty mesh layer compactly:
    # - float32 vertices (exact sub-mm precision for goalposts & markings)
    # - int8 unit normals (3 bytes/vert)
    # - uint32 triangle indices
    packed_layers = []
    for ly in layers:
        if len(ly.triangles) == 0:
            continue
        v32 = np.ascontiguousarray(ly.vertices, dtype="<f4")
        n8 = np.ascontiguousarray(np.clip(np.rint(ly.normals * 127.0), -127, 127), dtype="<i1")
        f32 = np.ascontiguousarray(ly.triangles.reshape(-1), dtype="<u4")
        mat = mats.get(ly.name, {"rgba": [0.7, 0.7, 0.7, 1.0], "label": ly.name})
        packed_layers.append({
            "name": ly.name,
            "label": mat.get("label", ly.name),
            "provenance": ly.provenance,
            "rgba": [round(float(x), 3) for x in mat["rgba"]],
            "vertices": int(len(v32)),
            "triangles": int(len(ly.triangles)),
            "b64v": base64.b64encode(v32.tobytes()).decode("ascii"),
            "b64n": base64.b64encode(n8.tobytes()).decode("ascii"),
            "b64f": base64.b64encode(f32.tobytes()).decode("ascii"),
        })

    # Pack an optional 100k-point real LiDAR overlay (int16 cm-quantized for compact HTML size)
    sel, _, _ = voxel_downsample(raw_points, 0.45)
    if len(sel) > 105_000:
        sel = sel[np.linspace(0, len(sel) - 1, 105_000, dtype=np.int64)]
    ov_pts = np.clip(np.rint(raw_points[sel] * 100.0), -32767, 32767).astype("<i2")
    ov_int = np.clip(np.rint(raw_intensity[sel]), 0, 255).astype(np.uint8)
    b64_pts = base64.b64encode(ov_pts.tobytes()).decode("ascii")
    b64_int = base64.b64encode(ov_int.tobytes()).decode("ascii")

    # Compute camera presets anchored to real stadium coordinates!
    north_g = next((g["mouth_center_xy_m"] for g in summary["goals"] if g["name"] == "north_main_goal"), [78.0, 36.0])
    south_g = next((g["mouth_center_xy_m"] for g in summary["goals"] if g["name"] == "south_main_goal"), [42.0, -64.0])
    presets = [
        {"name": "全景斜视", "target": [cx, cy, 2.0], "dist": 185.0, "yaw": -2.42, "pitch": 0.50},
        {"name": "正顶俯视", "target": [cx, cy, 0.0], "dist": 215.0, "yaw": -1.57, "pitch": 1.48},
        {"name": "主席台视角", "target": [cx + 10.0, cy, 2.0], "dist": 68.0, "yaw": -2.92, "pitch": 0.14},
        {"name": "北球门近景", "target": [north_g[0], north_g[1], 1.5], "dist": 26.0, "yaw": -2.35, "pitch": 0.34},
        {"name": "南球门盲区", "target": [south_g[0], south_g[1], 1.5], "dist": 38.0, "yaw": -2.20, "pitch": 0.46},
        {"name": "远处楼群", "target": [175.0, -55.0, 14.0], "dist": 270.0, "yaw": -2.65, "pitch": 0.28},
    ]

    gc = summary["ground_coverage"]
    ev = summary["evaluation"]
    totals = summary["totals"]
    g_p50 = ev["stadium_ground_vertical_residual"].get("p50_m", 0.0)
    layers_json = json.dumps(packed_layers, ensure_ascii=False)
    presets_json = json.dumps(presets, ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NA70 1125 操场完整三维建模查看器（实测网格 + 盲区补全分层）</title>
<style>
  html,body{{margin:0;height:100%;overflow:hidden;background:#09131e;color:#e8f1f8;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;}}
  canvas{{display:block;width:100%;height:100%;cursor:grab;}}
  canvas:active{{cursor:grabbing;}}
  .hud{{position:fixed;top:12px;left:12px;width:328px;background:rgba(10,20,32,0.90);border:1px solid #2b4860;border-radius:10px;padding:12px 14px;backdrop-filter:blur(8px);font-size:12px;line-height:1.48;max-height:calc(100vh - 28px);overflow:auto;box-shadow:0 8px 28px rgba(0,0,0,0.45);}}
  .hud h1{{margin:0 0 5px;font-size:14.5px;color:#fff;letter-spacing:0.2px;}}
  .badge{{display:inline-block;padding:2px 6px;border-radius:4px;font-size:10.5px;font-weight:600;margin:0 4px 4px 0;}}
  .b-meas{{background:#154a42;color:#7df2d6;}}
  .b-comp{{background:#5c3a12;color:#ffd082;}}
  .b-warn{{background:#572329;color:#ffb4bc;}}
  .sec{{margin-top:9px;padding-top:8px;border-top:1px solid #1e374b;}}
  .sec-title{{font-weight:600;color:#9cc4df;margin-bottom:5px;display:flex;justify-content:space-between;align-items:center;}}
  .btn-row{{display:flex;flex-wrap:wrap;gap:5px;}}
  button{{background:#142c40;color:#d9ecf8;border:1px solid #2d4f6b;border-radius:5px;padding:4px 8px;font-size:11.5px;cursor:pointer;transition:background .12s;}}
  button:hover{{background:#1d3f5a;}}
  button.active{{background:#1d719c;border-color:#66ccff;color:#fff;}}
  label.ly{{display:flex;align-items:center;gap:6px;margin:2.5px 0;cursor:pointer;font-size:11.5px;}}
  label.ly span.cnt{{margin-left:auto;color:#7fa3bd;font-variant-numeric:tabular-nums;font-size:10.5px;}}
  .swatch{{width:10px;height:10px;border-radius:2px;display:inline-block;flex-shrink:0;border:1px solid rgba(255,255,255,0.2);}}
  .stats{{display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;font-size:11px;color:#bfd5e4;}}
  .stats b{{color:#fff;}}
  .footer{{position:fixed;bottom:10px;left:12px;background:rgba(10,20,32,0.84);border:1px solid #264156;border-radius:6px;padding:5px 10px;font-size:11px;color:#9eb9cc;}}
  .slider-row{{display:flex;align-items:center;gap:8px;margin-top:4px;font-size:11px;color:#b8d0e0;}}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div class="hud">
  <h1>NA70 1125 操场完整三维建模（方案 A）</h1>
  <div>
    <span class="badge b-meas">纯实测面 MEASURED</span>
    <span class="badge b-comp">盲区拟合补全 FITTED</span>
    <span class="badge b-warn">绝对精度 NOT_EVALUATED</span>
  </div>
  <div class="stats" style="margin-top:4px;">
    <div>操场实测覆盖：<b>{gc['stadium_oval_measured_fraction']*100:.1f}%</b></div>
    <div>盲区拟合补全：<b>{(1.0-gc['stadium_oval_measured_fraction'])*100:.1f}%</b></div>
    <div>实测三角面：<b>{totals['measured_triangles']:,}</b></div>
    <div>补全三角面：<b>{totals['completed_triangles']:,}</b></div>
    <div>地面垂向 P50：<b>{g_p50:.3f} m</b></div>
    <div>建筑实测立面：<b>{summary['building_facades']['patch_count']} 片</b></div>
  </div>

  <div class="sec">
    <div class="sec-title">快速显示方案</div>
    <div class="btn-row" id="modeBtns">
      <button data-preset="complete" class="active">完整模型（实测+补全）</button>
      <button data-preset="measured">仅纯实测面</button>
      <button data-preset="diff">实测 vs 补全高亮</button>
      <button data-preset="height">相对高度着色</button>
    </div>
  </div>

  <div class="sec">
    <div class="sec-title">视角预设</div>
    <div class="btn-row" id="camBtns"></div>
  </div>

  <div class="sec">
    <div class="sec-title"><span>纯实测重建层（MEASURED）</span><button id="toggleAllMeas" style="padding:1px 6px;font-size:10.5px;">全选/关</button></div>
    <div id="measList"></div>
  </div>

  <div class="sec">
    <div class="sec-title"><span>盲区几何拟合补全层（FITTED）</span><button id="toggleAllComp" style="padding:1px 6px;font-size:10.5px;">全选/关</button></div>
    <div id="compList"></div>
  </div>

  <div class="sec">
    <div class="sec-title">原始实测点云对照叠加（{len(ov_pts):,} 点）</div>
    <label class="ly"><input type="checkbox" id="chkCloud"/><span>叠加 1125 实测点云核查网格贴合度</span></label>
    <div class="slider-row"><span>点大小</span><input id="ptSize" type="range" min="1" max="5" step="0.5" value="2.0" style="flex:1"/><span id="ptSizeVal">2.0</span></div>
  </div>
</div>
<div class="footer">左键拖拽旋转 · 右键/Shift拖拽平移 · 滚轮缩放 · 白色十字为雷达固定三脚架站位 (0,0,2.23m)</div>

<script>
const LAYERS_RAW = {layers_json};
const PRESETS = {presets_json};
const CLOUD_XYZ_B64 = "{b64_pts}";
const CLOUD_INT_B64 = "{b64_int}";
const CLOUD_COUNT = {len(ov_pts)};

function b64ToBytes(b64) {{
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", {{ antialias: true, preserveDrawingBuffer: true }});
if (!gl) {{
  document.body.innerHTML = "<h2 style='padding:24px;color:#ff9b9b'>浏览器不支持 WebGL2</h2>";
  throw new Error("WebGL2 unavailable");
}}

const meshVS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
uniform mat4 uMVP;
out vec3 vPos;
out vec3 vNorm;
void main() {{
  vPos = aPos;
  vNorm = normalize(aNorm);
  gl_Position = uMVP * vec4(aPos, 1.0);
}}`;

const meshFS = `#version 300 es
precision highp float;
in vec3 vPos;
in vec3 vNorm;
uniform vec4 uColor;
uniform int uShadeMode; // 0=material, 1=provenance-diff, 2=height
uniform int uIsCompleted;
out vec4 outColor;

vec3 turbo(float x) {{
  x = clamp(x, 0.0, 1.0);
  vec4 r = vec4(0.1357, 4.6153, -42.6603, 132.1310);
  vec4 g = vec4(0.0914, 2.1941, 4.8429, -14.1850);
  vec4 b = vec4(0.1066, 12.6419, -60.5820, 110.3627);
  vec2 r2 = vec2(-152.9423, 59.2863);
  vec2 g2 = vec2(4.2772, 2.8295);
  vec2 b2 = vec2(-89.9031, 27.3482);
  vec4 v4 = vec4(1.0, x, x*x, x*x*x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(dot(v4,r)+dot(v2,r2), dot(v4,g)+dot(v2,g2), dot(v4,b)+dot(v2,b2)), 0.0, 1.0);
}}

void main() {{
  vec3 n = normalize(vNorm);
  if (!gl_FrontFacing) n = -n;
  vec3 sunDir = normalize(vec3(0.45, 0.32, 0.83));
  vec3 fillDir = normalize(vec3(-0.6, -0.4, 0.45));
  float diff = max(dot(n, sunDir), 0.0);
  float fill = max(dot(n, fillDir), 0.0) * 0.25;
  float hemi = 0.34 + 0.14 * (n.z * 0.5 + 0.5);
  float light = clamp(hemi + 0.62 * diff + fill, 0.28, 1.12);

  vec3 base = uColor.rgb;
  float alpha = uColor.a;
  if (uShadeMode == 1) {{
    if (uIsCompleted == 1) {{
      base = vec3(0.98, 0.60, 0.14);
      alpha = min(alpha, 0.86);
    }} else {{
      base = mix(base, vec3(0.16, 0.72, 0.76), 0.38);
    }}
  }} else if (uShadeMode == 2) {{
    base = turbo((vPos.z + 0.3) / 30.0);
  }}
  outColor = vec4(base * light, alpha);
}}`;

const ptVS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in float aInt;
uniform mat4 uMVP;
uniform float uPtSize;
out float vInt;
void main() {{
  vInt = aInt;
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = uPtSize;
}}`;

const ptFS = `#version 300 es
precision highp float;
in float vInt;
out vec4 outColor;
void main() {{
  float t = clamp((vInt - 40.0) / 70.0, 0.0, 1.0);
  vec3 c = mix(vec3(0.20, 0.85, 1.0), vec3(1.0, 0.95, 0.45), t);
  outColor = vec4(c, 0.72);
}}`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
function link(vs, fs) {{
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}

const meshProg = link(meshVS, meshFS);
const ptProg = link(ptVS, ptFS);

// Upload mesh buffers
const meshItems = LAYERS_RAW.map(item => {{
  const vBufData = new Float32Array(b64ToBytes(item.b64v).buffer);
  const nRaw = new Int8Array(b64ToBytes(item.b64n).buffer);
  const nBufData = new Float32Array(nRaw.length);
  for (let i = 0; i < nRaw.length; i++) nBufData[i] = nRaw[i] / 127.0;
  const iBufData = new Uint32Array(b64ToBytes(item.b64f).buffer);

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, vBufData, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  const nbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, nbo);
  gl.bufferData(gl.ARRAY_BUFFER, nBufData, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, iBufData, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  return {{
    name: item.name,
    label: item.label,
    provenance: item.provenance,
    isCompleted: item.provenance !== "MEASURED",
    rgba: item.rgba,
    triangles: item.triangles,
    indexCount: iBufData.length,
    vao,
    visible: true,
  }};
}});

// Upload raw LiDAR point-cloud overlay
const ptRaw16 = new Int16Array(b64ToBytes(CLOUD_XYZ_B64).buffer);
const ptPos = new Float32Array(CLOUD_COUNT * 3);
for (let i = 0; i < ptPos.length; i++) ptPos[i] = ptRaw16[i] * 0.01;
const ptIntU8 = b64ToBytes(CLOUD_INT_B64);
const ptInt = new Float32Array(CLOUD_COUNT);
for (let i = 0; i < CLOUD_COUNT; i++) ptInt[i] = ptIntU8[i];

const ptVao = gl.createVertexArray();
gl.bindVertexArray(ptVao);
const ptVbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, ptVbo);
gl.bufferData(gl.ARRAY_BUFFER, ptPos, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
const ptIbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, ptIbo);
gl.bufferData(gl.ARRAY_BUFFER, ptInt, gl.STATIC_DRAW);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

// Station origin cross marker at (0, 0, 2.23)
const markerVerts = new Float32Array([
  -2.5,0,2.23, 2.5,0,2.23,  0,-2.5,2.23, 0,2.5,2.23,  0,0,0, 0,0,4.5
]);
const markerVao = gl.createVertexArray();
gl.bindVertexArray(markerVao);
const mVbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, mVbo);
gl.bufferData(gl.ARRAY_BUFFER, markerVerts, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

// Camera & matrix helpers (Z-up right-handed)
let target = [...PRESETS[0].target];
let dist = PRESETS[0].dist;
let yaw = PRESETS[0].yaw;
let pitch = PRESETS[0].pitch;
let shadeMode = 0;
let showCloud = false;
let ptSize = 2.0;

function perspective(fov, asp, near, far) {{
  const f = 1.0 / Math.tan(fov * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}}
function lookAt(eye, ctr, up) {{
  let zx = eye[0]-ctr[0], zy = eye[1]-ctr[1], zz = eye[2]-ctr[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
    1
  ]);
}}
function mul4(a, b) {{
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return out;
}}

let dirty = true;
function render() {{
  if (dirty) {{
    dirty = false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.045, 0.085, 0.135, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const eye = [target[0] + dist*cp*Math.cos(yaw), target[1] + dist*cp*Math.sin(yaw), target[2] + dist*sp];
    const mvp = mul4(perspective(0.78, w / Math.max(h, 1), 0.5, 1600.0), lookAt(eye, target, [0, 0, 1]));

    gl.useProgram(meshProg);
    const uMVP = gl.getUniformLocation(meshProg, "uMVP");
    const uCol = gl.getUniformLocation(meshProg, "uColor");
    const uMode = gl.getUniformLocation(meshProg, "uShadeMode");
    const uComp = gl.getUniformLocation(meshProg, "uIsCompleted");
    gl.uniformMatrix4fv(uMVP, false, mvp);
    gl.uniform1i(uMode, shadeMode);

    // Draw opaque layers first, semi-transparent completion envelopes last
    const ordered = [...meshItems].sort((a, b) => (a.name === "completed_west_grandstand" ? 1 : 0) - (b.name === "completed_west_grandstand" ? 1 : 0));
    for (const item of ordered) {{
      if (!item.visible) continue;
      const alpha = item.name === "completed_west_grandstand" ? 0.65 : item.rgba[3];
      gl.uniform4f(uCol, item.rgba[0], item.rgba[1], item.rgba[2], alpha);
      gl.uniform1i(uComp, item.isCompleted ? 1 : 0);
      gl.bindVertexArray(item.vao);
      gl.drawElements(gl.TRIANGLES, item.indexCount, gl.UNSIGNED_INT, 0);
    }}

    // Draw tripod station origin cross
    gl.uniform1i(uMode, 0);
    gl.uniform1i(uComp, 0);
    gl.uniform4f(uCol, 1.0, 1.0, 1.0, 1.0);
    gl.bindVertexArray(markerVao);
    gl.drawArrays(gl.LINES, 0, 6);

    if (showCloud) {{
      gl.useProgram(ptProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, "uMVP"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(ptProg, "uPtSize"), ptSize);
      gl.bindVertexArray(ptVao);
      gl.drawArrays(gl.POINTS, 0, CLOUD_COUNT);
    }}
    gl.bindVertexArray(null);
  }}
  requestAnimationFrame(render);
}}
requestAnimationFrame(render);

// Build HUD controls
const measList = document.getElementById("measList");
const compList = document.getElementById("compList");
const checkboxes = new Map();

function syncCheckboxes() {{
  for (const item of meshItems) {{
    const cb = checkboxes.get(item.name);
    if (cb) cb.checked = item.visible;
  }}
  dirty = true;
}}

for (const item of meshItems) {{
  const lbl = document.createElement("label");
  lbl.className = "ly";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = item.visible;
  cb.onchange = () => {{ item.visible = cb.checked; dirty = true; }};
  checkboxes.set(item.name, cb);
  const sw = document.createElement("span");
  sw.className = "swatch";
  sw.style.background = `rgb(${{Math.round(item.rgba[0]*255)}},${{Math.round(item.rgba[1]*255)}},${{Math.round(item.rgba[2]*255)}})`;
  const txt = document.createElement("span");
  txt.textContent = item.label;
  const cnt = document.createElement("span");
  cnt.className = "cnt";
  cnt.textContent = `${{(item.triangles/1000).toFixed(1)}}k`;
  lbl.append(cb, sw, txt, cnt);
  (item.isCompleted ? compList : measList).appendChild(lbl);
}}

document.getElementById("toggleAllMeas").onclick = () => {{
  const meas = meshItems.filter(x => !x.isCompleted);
  const next = !meas.every(x => x.visible);
  meas.forEach(x => x.visible = next);
  syncCheckboxes();
}};
document.getElementById("toggleAllComp").onclick = () => {{
  const comp = meshItems.filter(x => x.isCompleted);
  const next = !comp.every(x => x.visible);
  comp.forEach(x => x.visible = next);
  syncCheckboxes();
}};

document.querySelectorAll("#modeBtns button").forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll("#modeBtns button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const p = btn.dataset.preset;
    if (p === "complete") {{
      shadeMode = 0;
      meshItems.forEach(x => x.visible = true);
    }} else if (p === "measured") {{
      shadeMode = 0;
      meshItems.forEach(x => x.visible = !x.isCompleted);
    }} else if (p === "diff") {{
      shadeMode = 1;
      meshItems.forEach(x => x.visible = true);
    }} else if (p === "height") {{
      shadeMode = 2;
      meshItems.forEach(x => x.visible = true);
    }}
    syncCheckboxes();
  }};
}});

const camBtns = document.getElementById("camBtns");
PRESETS.forEach((pr, idx) => {{
  const b = document.createElement("button");
  b.textContent = pr.name;
  if (idx === 0) b.classList.add("active");
  b.onclick = () => {{
    camBtns.querySelectorAll("button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    target = [...pr.target]; dist = pr.dist; yaw = pr.yaw; pitch = pr.pitch;
    dirty = true;
  }};
  camBtns.appendChild(b);
}});

document.getElementById("chkCloud").onchange = e => {{ showCloud = e.target.checked; dirty = true; }};
const ptSlider = document.getElementById("ptSize");
ptSlider.oninput = () => {{ ptSize = parseFloat(ptSlider.value); document.getElementById("ptSizeVal").textContent = ptSize.toFixed(1); dirty = true; }};

// Pointer orbit / pan / zoom
let dragMode = 0, lx = 0, ly = 0;
canvas.oncontextmenu = e => e.preventDefault();
canvas.onpointerdown = e => {{ dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); }};
canvas.onpointerup = () => {{ dragMode = 0; }};
canvas.onpointermove = e => {{
  if (!dragMode) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (dragMode === 1) {{
    yaw -= dx * 0.006;
    pitch = Math.max(-0.08, Math.min(1.52, pitch + dy * 0.006));
  }} else {{
    const panScale = dist * 0.0014;
    const rx = -Math.sin(yaw), ry = Math.cos(yaw);
    const fx = -Math.cos(yaw), fy = -Math.sin(yaw);
    target[0] += (-dx * rx + dy * fx) * panScale;
    target[1] += (-dx * ry + dy * fy) * panScale;
  }}
  dirty = true;
}};
canvas.onwheel = e => {{ e.preventDefault(); dist = Math.max(8.0, Math.min(650.0, dist * Math.exp(e.deltaY * 0.0012))); dirty = true; }};
window.onresize = () => {{ dirty = true; }};
window.__NA70_VIEWER_READY__ = true;
</script>
</body>
</html>
"""
    viewer_path.write_text(html, encoding="utf-8")
    return {
        "path": viewer_path.name,
        "bytes": viewer_path.stat().st_size,
        "mesh_layers": len(packed_layers),
        "overlay_points": int(len(ov_pts)),
    }


def write_report(
    report_path: Path,
    summary: dict,
    exports: dict,
    verification: dict,
    figures: list[str],
    viewer_info: dict,
    input_npz: Path,
    input_sha: str,
    elapsed_s: float,
    peak_mb: float | None,
) -> None:
    """Write human-readable Chinese engineering report with honest boundaries."""
    fr = summary["stadium_frame"]
    gc = summary["ground_coverage"]
    ev = summary["evaluation"]
    totals = summary["totals"]
    fence = summary["perimeter_fence"]
    facades = summary["building_facades"]

    layer_rows = "\n".join(
        f"| `{it['name']}` | {it['label']} | **{it['provenance']}** | {it['vertices']:,} | {it['triangles']:,} |"
        for it in summary["layers"]
    )
    goal_rows = "\n".join(
        f"| `{g['name']}` | {g['observation_status']} | {g['measured_points']:,} | ({g['mouth_center_xy_m'][0]:.1f}, {g['mouth_center_xy_m'][1]:.1f}) | {g['width_m']:.2f} × {g['height_m']:.2f} × {g['depth_m']:.2f} m |"
        for g in summary["goals"]
    )
    facade_top = "\n".join(
        f"| `{p['patch_id']}` | {p['kind']} | {p['supported_cells']} | {p['area_m2']:.1f} m² | {p['residual_p50_m']:.3f} / {p['residual_p95_m']:.3f} m | {p['range_median_m']:.0f} m | {p['z_range_m'][0]:.1f}–{p['z_range_m'][1]:.1f} m |"
        for p in facades["patches"][:12]
    )

    g_v = ev["stadium_ground_vertical_residual"]
    f_p = ev["perimeter_fence_proxy"]
    b_p = ev["building_facades_matched_proxy"]

    md = f"""# 1125 操场完整三维表面建模报告（方案 A：实测网格 + 盲区几何拟合补全）

- **状态标记**：`{summary['status']}`（真实 PCAP 静态融合点云重建 + 显式盲区补全）
- **绝对精度 / 硬件同步 / 冻结外参**：`NOT_EVALUATED`
- **日期**：{datetime.now().strftime('%Y-%m-%d')} · **配置版本**：`{summary['config_version']}`（SHA-256 `{summary['config_sha256'][:16]}…`）
- **输入点云**：`{input_npz}`（`{summary['source_points']:,}` 静态 0.10 m 体素点，SHA-256 `{input_sha[:16]}…`）
- **运行统计**：总耗时 `{elapsed_s:.2f} s` · 进程峰值常驻内存 `{f'{peak_mb:.1f} MB' if peak_mb is not None else 'null'}`

## 1. 操场坐标系拟合与实测覆盖统计

从 1125 七朝向固定站位合并静态点云自动拟合标准 400 m 跑道/球场坐标系（拟合来源：`{fr['status']}`）：

- **操场中心（调平地图坐标）**：`({fr['center_xy_m'][0]:.2f}, {fr['center_xy_m'][1]:.2f}) m`，短轴朝向 `yaw = {fr['yaw_deg']:.2f}°`
- **跑道几何尺寸**：直道半长 `{fr['half_straight_m']:.2f} m`，跑道内半径 `{fr['track_inner_radius_m']:.2f} m`，跑道外半径 `{fr['track_outer_radius_m']:.2f} m`，东侧外护栏/通道延展至 `u = {fr['east_apron_u_max_m']:.2f} m`
- **球门对称性校验**：检出 `{len(fr['detected_goal_slots'])}` 处球门实测槽位（`{', '.join(fr['detected_goal_slots'])}`），横向对称差 `{fr['goal_symmetry_diff_m']} m`；护栏曲线拟合中位残差 `{fr['guardrail_fit_p50_m']} m`
- **操场椭圆形区域 1 m 地面网格覆盖**：
  - 操场总面积：`{gc['stadium_oval_area_m2']:.0f} m²`
  - **纯实测覆盖（`MEASURED`）**：`{gc['stadium_oval_measured_area_m2']:.0f} m²`（**`{gc['stadium_oval_measured_fraction']*100:.1f}%`**；内场 `{gc['infield_measured_fraction']*100:.1f}%`，跑道环 `{gc['track_oval_measured_fraction']*100:.1f}%`）
  - **盲区拟合补全（`FITTED_COMPLETION`）**：`{gc['stadium_oval_completed_area_m2']:.0f} m²`（**`{(1.0-gc['stadium_oval_measured_fraction'])*100:.1f}%`**，集中在站位近场 7.5 m 盲区、西直道下方及西南角立柱遮挡楔）
  - 场外周边纯实测地面：`{gc['surrounding_measured_area_m2']:.0f} m²`（不补全）
- **周边护栏实测 vs 补全**：实测 `{fence['measured_bins']}/{fence['total_bins']}` 扇区（`{fence['measured_fraction']*100:.1f}%`，约 `{fence['measured_length_m']:.0f} m`，中位高度 `{fence['median_fence_height_m']:.2f} m`）；盲区补全 `{fence['completed_length_m']:.0f} m`。

## 2. 严格分层输出（`MEASURED` vs `FITTED_COMPLETION`）

所有导出文件（`OBJ+MTL`、`GLB` 与离线 `viewer.html`）均按以下独立图层分组，**绝不把盲区拟合补全混充为真实雷达回波**，并同步提供纯实测版本（`playground_measured_only.*`）：

| 图层标识 | 语义说明 | 来源分层 | 顶点数 | 三角面片数 |
|---|---|---|---:|---:|
{layer_rows}
| **实测合计** | 全部 `MEASURED` 图层 | **MEASURED** | **{totals['measured_vertices']:,}** | **{totals['measured_triangles']:,}** |
| **补全合计** | 全部 `FITTED_COMPLETION` 图层 | **FITTED_COMPLETION** | **{totals['completed_vertices']:,}** | **{totals['completed_triangles']:,}** |
| **完整模型合计** | `MEASURED + FITTED_COMPLETION` | **ALL** | **{totals['total_vertices']:,}** | **{totals['total_triangles']:,}** |

## 3. 球门实测与参数化补全清单

| 球门槽位 | 观测状态 | 实测点数 | 门线中点 XY (m) | 宽 × 高 × 深 |
|---|---|---:|---|---|
{goal_rows}

## 4. 远处高层建筑实测立面与屋面网格（共 `{facades['patch_count']}` 片，总面积 `{facades['total_area_m2']:.0f} m²`）

仅在有真实雷达回波的 `1.25 m` 网格单元生成三角面片，保留真实窗洞与遮挡空洞，不脑补建筑背面：

| 片区 | 类型 | 支撑网格 | 实测面积 | 平面残差 P50 / P95 | 中位斜距 | 高度范围 Z |
|---|---|---:|---:|---:|---:|---:|
{facade_top}

## 5. 内部几何贴合度与回读验证

1. **点云到实测网格贴合度（内部一致性，非绝对精度）**：
   - 操场实测地面垂向残差 `|ΔZ|`：P50 = **`{g_v.get('p50_m', 'N/A')} m`**，P95 = **`{g_v.get('p95_m', 'N/A')} m`**，`≤0.15 m` 占比 **`{g_v.get('within_0_15m', 0)*100:.1f}%`**
   - 实测周边护栏点到网格残差：P50 = **`{f_p.get('p50_m', 'N/A')} m`**，P95 = **`{f_p.get('p95_m', 'N/A')} m`**
   - 远处高层建筑立面匹配点（≤1.2 m）残差：P50 = **`{b_p.get('p50_m', 'N/A')} m`**，P95 = **`{b_p.get('p95_m', 'N/A')} m`**（占远场高点 `{b_p.get('matched_fraction_of_far_tall', 0)*100:.1f}%`）
2. **导出文件回读验证（glTF 2.0 二进制结构校验 + Open3D 回读）**：
   - `playground_complete.glb`：`{verification['glb_complete_header']['nodes']}` 共 `{len(verification['glb_complete_header']['nodes'])}` 个独立节点、`{verification['glb_complete_header']['triangles']:,}` 三角面（`{exports['complete_glb']['glb_bytes']/1e6:.2f} MB`，glTF 标准 Y-up）
   - `playground_measured_only.glb`：`{len(verification['glb_measured_header']['nodes'])}` 个纯实测节点、`{verification['glb_measured_header']['triangles']:,}` 三角面（`{exports['measured_glb']['glb_bytes']/1e6:.2f} MB`）
   - Open3D 回读 `playground_complete.obj`：`{verification.get('open3d_obj_readback', {}).get('triangles', 'N/A')}` 三角面，有限值校验 `{verification.get('open3d_obj_readback', {}).get('finite', 'N/A')}`
   - Open3D 回读 `playground_complete.glb`：`{verification.get('open3d_glb_readback', {}).get('triangles', 'N/A')}` 三角面，有限值校验 `{verification.get('open3d_glb_readback', {}).get('finite', 'N/A')}`

## 6. 产物清单与复现方式

- **完整三维模型（实测 + 补全分层）**：`playground_complete.glb`（可直接拖入 Blender / Unity / Windows 3D 查看器）、`playground_complete.obj` + `playground_complete.mtl`（Z-up 米制）
- **纯实测三维模型（零补全）**：`playground_measured_only.glb`、`playground_measured_only.obj` + `playground_measured_only.mtl`
- **零 CDN 离线交互 3D 查看器**：`{viewer_info['path']}`（`{viewer_info['bytes']/1e6:.2f} MB`，支持 4 种着色模式、14 个独立图层开关、6 个相机预设及原始 1125 实测点云叠加对照）
- **诊断渲染图**：{', '.join(f'`{f}`' for f in figures)}

复现命令（仓库根目录 PowerShell）：

```powershell
.\\web\\.venv\\Scripts\\python.exe tools\\build_na70_playground_model.py --input Plan\\evidence\\slam\\20261126-1125-seven-heading-v1\\merged_playground.npz --output Plan\\evidence\\slam\\20261127-1125-playground-mesh-v1-rerun
```

## 7. 诚实边界与未验收项（`NOT_EVALUATED`）

""" + "\n".join(f"- {lim}" for lim in summary["limitations"]) + "\n"
    report_path.write_text(md, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Scheme A NA70 playground 3D mesh model (OBJ/GLB/viewer)")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "Plan" / "evidence" / "slam" / "20261126-1125-seven-heading-v1" / "merged_playground.npz",
        help="Path to leveled merged_playground.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "Plan" / "evidence" / "slam" / "20261127-1125-playground-mesh-v1",
        help="Output evidence directory (created cleanly)",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional custom playground_mesh.yaml")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tracemalloc.start()

    input_npz = args.input.resolve()
    if not input_npz.is_file():
        raise FileNotFoundError(f"Input cloud NPZ not found: {input_npz}")
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg, cfg_sha = pm.load_config(args.config)
    input_sha = _sha256_file(input_npz)

    print(f"[1/6] Loading {input_npz} ...")
    with np.load(input_npz, allow_pickle=False) as archive:
        points = np.asarray(archive["points"], dtype=np.float64)
        intensity = np.asarray(archive["intensity"], dtype=np.uint8)

    print(f"[2/6] Building Scheme A playground meshes from {len(points):,} static points ...")
    layers, summary = pm.build_playground_model(points, cfg)
    measured_layers = [ly for ly in layers if ly.provenance == "MEASURED"]

    print(
        f"      Stadium center={summary['stadium_frame']['center_xy_m']} yaw={summary['stadium_frame']['yaw_deg']} deg "
        f"| oval measured={summary['ground_coverage']['stadium_oval_measured_fraction']*100:.1f}% "
        f"| tris measured={summary['totals']['measured_triangles']:,} completed={summary['totals']['completed_triangles']:,}"
    )

    print("[3/6] Exporting OBJ+MTL and glTF 2.0 GLB (complete + measured_only) ...")
    mats = cfg["materials"]
    complete_obj = out_dir / "playground_complete.obj"
    measured_obj = out_dir / "playground_measured_only.obj"
    complete_glb = out_dir / "playground_complete.glb"
    measured_glb = out_dir / "playground_measured_only.glb"

    exports = {
        "complete_obj": pm.write_obj_with_mtl(complete_obj, layers, mats),
        "measured_obj": pm.write_obj_with_mtl(measured_obj, measured_layers, mats,
                                              comment="NA70 playground MEASURED-ONLY 3D mesh (Z-up meters, zero completion)"),
        "complete_glb": pm.write_glb(complete_glb, layers, mats, y_up_gltf=True,
                                     extras={"mode": "COMPLETE_MEASURED_AND_FITTED_COMPLETION", "source_sha256": input_sha}),
        "measured_glb": pm.write_glb(measured_glb, measured_layers, mats, y_up_gltf=True,
                                     extras={"mode": "MEASURED_ONLY", "source_sha256": input_sha}),
    }

    print("[4/6] Round-trip verifying OBJ & GLB exports ...")
    verification = verify_exports_with_open3d(out_dir, complete_obj, complete_glb, measured_glb)

    print("[5/6] Rendering diagnostic PNG figures & offline WebGL2 3D viewer ...")
    figures = render_diagnostic_figures(out_dir, points, layers, summary, cfg)
    viewer_info = write_offline_mesh_viewer(out_dir / "viewer.html", layers, points, intensity, summary, cfg)

    print("[6/6] Saving metrics.json, manifest.json, source snapshot, and REPORT.md ...")
    src_dir = out_dir / "source"
    src_dir.mkdir(exist_ok=True)
    for src_file in (
        REPO_ROOT / "packages" / "na70_core" / "na70_core" / "playground_mesh.py",
        REPO_ROOT / "packages" / "na70_core" / "na70_core" / "playground_mesh.yaml",
        Path(__file__).resolve(),
    ):
        shutil.copy2(src_file, src_dir / src_file.name)

    elapsed_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()
    tracemalloc.stop()

    summary["input"] = {
        "path": str(input_npz),
        "sha256": input_sha,
        "points": int(len(points)),
    }
    summary["exports"] = {
        k: {ek: (Path(ev_).name if ek.endswith("_path") else ev_) for ek, ev_ in v.items()}
        for k, v in exports.items()
    }
    summary["verification"] = verification
    summary["figures"] = figures
    summary["viewer"] = viewer_info

    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema": "na70-playground-mesh-manifest-v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "command": " ".join(sys.argv),
        "config_version": cfg["config_version"],
        "config_sha256": cfg_sha,
        "input_npz_sha256": input_sha,
        "elapsed_seconds": round(elapsed_s, 3),
        "peak_memory_mb": peak_mb,
        "artifacts": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_report(
        out_dir / "REPORT.md",
        summary, exports, verification, figures, viewer_info,
        input_npz, input_sha, elapsed_s, peak_mb,
    )
    print(f"Done in {elapsed_s:.2f}s (peak RSS {peak_mb} MB) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
