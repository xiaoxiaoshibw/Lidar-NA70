"""Scheme A playground 3D mesh reconstruction with explicit blind-zone completion.

Pure Python + NumPy + SciPy implementation (no FastAPI/ROS2 dependency) that
reconstructs a multi-layer 3D surface model (OBJ+MTL and glTF 2.0 GLB) from a
leveled NA70 playground point cloud while strictly separating:

- ``MEASURED`` layers: surfaces directly supported by real LiDAR returns
  (ground height fields, observed goal voxel-skins, observed perimeter fence,
  observed west canopy, perimeter stands/foliage, and RANSAC building facades).
- ``FITTED_COMPLETION`` layers: deterministic geometric completion filling ONLY
  unobserved blind zones (near-field wedge, southwest occlusion shadow, missing
  fence arcs, parametric goal frames anchored to measured clusters, lane/pitch
  markings, and conservative west grandstand envelope).

Honesty boundaries:
- Measured and completed geometries are emitted in distinct named groups/nodes
  and exported both as ``measured_only`` and ``complete`` models.
- Absolute 3D survey accuracy remains ``NOT_EVALUATED`` without independent
  external control measurements.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .calibration.plane_extrinsic import ransac_plane
from .scene import voxel_downsample


LIMITATIONS = (
    "模型由单固定站位七朝向点云重建，站位背后及遮挡背面缺乏真实回波",
    "所有盲区补全表面显式标记为 FITTED_COMPLETION 并与纯实测面 MEASURED 物理分层，不冒充真实雷达观测",
    "跑道标线、球门参数框架与西看台包络为基于实测几何拟合的结构补全，非测绘竣工图纸",
    "点到网格残差衡量模型与输入点云的内部几何贴合度，绝对三维测绘精度保持 NOT_EVALUATED",
    "输入点云源自主机接收时间等级 C 与候选外参 R_IL，尚未经独立硬件同步或冻结标定验证",
)


@dataclass
class MeshLayer:
    """Single semantic mesh layer with explicit provenance tag."""

    name: str
    provenance: str  # "MEASURED" or "FITTED_COMPLETION"
    vertices: np.ndarray  # (V, 3) float32 in Z-up meters
    triangles: np.ndarray  # (F, 3) uint32
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3)
        self.triangles = np.asarray(self.triangles, dtype=np.uint32).reshape(-1, 3)
        if len(self.vertices) > 0 and not np.isfinite(self.vertices).all():
            raise ValueError(f"mesh layer {self.name!r} contains non-finite vertices")
        if len(self.triangles) > 0 and int(self.triangles.max()) >= len(self.vertices):
            raise ValueError(f"mesh layer {self.name!r} triangle index out of range")
        if len(self.normals) != len(self.vertices):
            self.normals = compute_vertex_normals(self.vertices, self.triangles)


def default_config_path() -> Path:
    return Path(__file__).with_name("playground_mesh.yaml")


def load_config(path: Path | None = None) -> tuple[dict, str]:
    target = Path(path) if path else default_config_path()
    raw = target.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    if not isinstance(cfg, dict) or "config_version" not in cfg:
        raise ValueError("invalid playground_mesh config")
    if cfg["ground_mesh"]["stadium_grid_m"] <= 0 or cfg["ground_mesh"]["surrounding_grid_m"] <= 0:
        raise ValueError("grid sizes must be positive")
    return cfg, hashlib.sha256(raw).hexdigest()


def _as_finite_xyz(points: np.ndarray, name: str = "points") -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError(f"{name} must be a non-empty (N, 3) array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def compute_vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals deterministically."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(v) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    normals = np.zeros_like(v)
    if len(f) > 0:
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(normals, f[:, 0], fn)
        np.add.at(normals, f[:, 1], fn)
        np.add.at(normals, f[:, 2], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-12
    normals[good] /= norms[good]
    normals[~good] = np.array([0.0, 0.0, 1.0])
    return normals.astype(np.float32)


def remove_degenerate_triangles(vertices: np.ndarray, triangles: np.ndarray, min_area: float = 1e-8) -> np.ndarray:
    """Filter zero-area or duplicate-vertex triangles."""
    if len(triangles) == 0:
        return np.zeros((0, 3), dtype=np.uint32)
    f = np.asarray(triangles, dtype=np.int64)
    distinct = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    v = np.asarray(vertices, dtype=np.float64)
    area2 = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    keep = distinct & (area2 >= 2.0 * min_area)
    return f[keep].astype(np.uint32)


def merge_mesh_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate multiple (vertices, triangles) chunks into one indexed mesh."""
    verts_list, tris_list = [], []
    offset = 0
    for v, f in parts:
        v_arr = np.asarray(v, dtype=np.float32).reshape(-1, 3)
        f_arr = np.asarray(f, dtype=np.uint32).reshape(-1, 3)
        if len(v_arr) == 0 or len(f_arr) == 0:
            continue
        verts_list.append(v_arr)
        tris_list.append(f_arr + np.uint32(offset))
        offset += len(v_arr)
    if not verts_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    verts = np.vstack(verts_list)
    tris = remove_degenerate_triangles(verts, np.vstack(tris_list))
    return verts, tris


def world_to_stadium(xy: np.ndarray, frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """Transform world XY (N, 2) into stadium local (u=short east, v=long north)."""
    cx, cy = float(frame["center_xy_m"][0]), float(frame["center_xy_m"][1])
    rad = math.radians(float(frame["yaw_deg"]))
    c, s = math.cos(rad), math.sin(rad)
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    return dx * c + dy * s, -dx * s + dy * c


def stadium_to_world(u: np.ndarray, v: np.ndarray, frame: dict) -> np.ndarray:
    """Transform stadium local (u, v) arrays back to world XY (N, 2)."""
    cx, cy = float(frame["center_xy_m"][0]), float(frame["center_xy_m"][1])
    rad = math.radians(float(frame["yaw_deg"]))
    c, s = math.cos(rad), math.sin(rad)
    x = cx + u * c - v * s
    y = cy + u * s + v * c
    return np.column_stack([x, y])


def capsule_radius(u: np.ndarray, v: np.ndarray, half_straight_m: float) -> np.ndarray:
    """Euclidean distance from stadium central spine (u=0, |v|<=half_straight_m)."""
    dv = np.maximum(0.0, np.abs(v) - half_straight_m)
    return np.hypot(u, dv)


def _box_mesh(
    center: np.ndarray,
    size: np.ndarray,
    yaw_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed oriented 3D box (8 verts, 12 outward triangles)."""
    hx, hy, hz = 0.5 * size[0], 0.5 * size[1], 0.5 * size[2]
    local = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    verts = (local @ rot.T) + np.asarray(center, dtype=np.float64)
    tris = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom (-Z)
        [4, 5, 6], [4, 6, 7],  # top (+Z)
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [1, 2, 6], [1, 6, 5],  # +X
        [3, 0, 4], [3, 4, 7],  # -X
    ], dtype=np.uint32)
    return verts.astype(np.float32), tris


def _tube_segment_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    sides: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed cylinder prism between 3D points p0 and p1."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-6 or radius <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    d = axis / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = radius * (np.cos(ang)[:, None] * e1[None, :] + np.sin(ang)[:, None] * e2[None, :])
    verts = np.vstack([a[None, :] + ring, b[None, :] + ring, a[None, :], b[None, :]])
    c0, c1 = 2 * sides, 2 * sides + 1
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append([i, j, sides + j])
        tris.append([i, sides + j, sides + i])
        tris.append([c0, j, i])
        tris.append([c1, sides + i, sides + j])
    return verts.astype(np.float32), np.asarray(tris, dtype=np.uint32)


def _voxel_skin_mesh(points: np.ndarray, voxel_m: float, min_count: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Convert occupied 3D voxels into an exposed-face surface-skin mesh (no interior faces)."""
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    inv_v = 1.0 / float(voxel_m)
    grid = np.floor(points * inv_v).astype(np.int64)
    lo = grid.min(axis=0)
    rel = grid - lo
    span = rel.max(axis=0) + 3  # +1 pad on both sides
    sx, sy, sz = int(span[0]), int(span[1]), int(span[2])
    syz = sy * sz
    flat = ((rel[:, 0] + 1) * sy + (rel[:, 1] + 1)) * sz + (rel[:, 2] + 1)

    total_cells = sx * sy * sz
    occ_grid: np.ndarray | None = None
    if 0 < total_cells <= 8_000_000:
        if min_count <= 1:
            occ_grid = np.zeros(total_cells, dtype=bool)
            occ_grid[flat] = True
        else:
            occ_grid = np.bincount(flat, minlength=total_cells) >= min_count
        kept = np.flatnonzero(occ_grid)
    else:
        uniq, counts = np.unique(flat, return_counts=True)
        kept = uniq[counts >= min_count]
    if len(kept) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # Six face directions: (neighbor delta, 4 corner offsets in outward CCW order)
    faces_spec = (
        ((1, 0, 0),  ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((-1, 0, 0), ((0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1))),
        ((0, 1, 0),  ((1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 0, 1),  ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        ((0, 0, -1), ((0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0))),
    )

    # Fast O(N) direct flat corner-key path when bounding volume <= 8M cells:
    # avoids decoding (ix, iy, iz) on interior voxels and avoids (Q, 4, 3) 3D corner allocations.
    if occ_grid is not None:
        # Corner grid has exact shape (sx, sy, sz) in padded voxel coords [1..sx-1, 1..sy-1, 1..sz-1]
        # Note: a voxel at padded (ix, iy, iz) with ix in [1, sx-2] has corners in [1, sx-1] < sx!
        # So flat corner index in (sx, sy, sz) NEVER overflows and shares the exact stride (syz, sz, 1)!
        quad_keys: list[np.ndarray] = []
        for (dx, dy, dz), offsets in faces_spec:
            delta = (dx * sy + dy) * sz + dz
            exposed = ~occ_grid[kept + delta]
            if not np.any(exposed):
                continue
            exp_k = kept[exposed]
            c_deltas = np.array([(ox * sy + oy) * sz + oz for ox, oy, oz in offsets], dtype=np.int64)
            quad_keys.append(exp_k[:, None] + c_deltas[None, :])
        if not quad_keys:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
        all_qk = np.concatenate(quad_keys, axis=0)  # (Q, 4) flat corner indices
        used_c = np.zeros(total_cells, dtype=bool)
        used_c[all_qk.ravel()] = True
        u_keys = np.flatnonzero(used_c)
        vid = np.empty(total_cells, dtype=np.uint32)
        vid[u_keys] = np.arange(len(u_keys), dtype=np.uint32)
        q_idx = vid[all_qk]
        ux = (u_keys // syz) - 1 + lo[0]
        urem = u_keys % syz
        uy = (urem // sz) - 1 + lo[1]
        uz = (urem % sz) - 1 + lo[2]
        verts = (np.column_stack([ux, uy, uz]).astype(np.float64) * float(voxel_m)).astype(np.float32)
        tris = np.empty((len(q_idx) * 2, 3), dtype=np.uint32)
        tris[: len(q_idx), 0] = q_idx[:, 0]
        tris[: len(q_idx), 1] = q_idx[:, 1]
        tris[: len(q_idx), 2] = q_idx[:, 2]
        tris[len(q_idx) :, 0] = q_idx[:, 0]
        tris[len(q_idx) :, 1] = q_idx[:, 2]
        tris[len(q_idx) :, 2] = q_idx[:, 3]
        return verts, tris

    # Sparse unbounded-span fallback: vectorized np.searchsorted on sorted `kept` (zero Python loops).
    n_kept = len(kept)
    ix = kept // syz
    rem = kept % syz
    iy = rem // sz
    iz = rem % sz
    coords = np.column_stack([ix - 1 + lo[0], iy - 1 + lo[1], iz - 1 + lo[2]])
    quad_corners = []
    for (dx, dy, dz), offsets in faces_spec:
        delta = (dx * sy + dy) * sz + dz
        neigh = kept + delta
        pos = np.searchsorted(kept, neigh)
        in_bounds = pos < n_kept
        found = np.zeros(n_kept, dtype=bool)
        if np.any(in_bounds):
            found[in_bounds] = kept[pos[in_bounds]] == neigh[in_bounds]
        exposed = ~found
        if not np.any(exposed):
            continue
        base = coords[exposed]
        off = np.asarray(offsets, dtype=np.int64)
        quad_corners.append(base[:, None, :] + off[None, :, :])

    if not quad_corners:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    all_quads = np.concatenate(quad_corners, axis=0)
    flat_c = all_quads.reshape(-1, 3)
    clo = flat_c.min(axis=0)
    cr = flat_c - clo
    cspan = cr.max(axis=0) + 1
    ckey = (cr[:, 0] * cspan[1] + cr[:, 1]) * cspan[2] + cr[:, 2]
    _, first_idx, inv = np.unique(ckey, return_index=True, return_inverse=True)
    verts = (flat_c[first_idx].astype(np.float64) * float(voxel_m)).astype(np.float32)
    q_idx = inv.reshape(-1, 4).astype(np.uint32)
    tris = np.vstack([q_idx[:, [0, 1, 2]], q_idx[:, [0, 2, 3]]])
    return verts, tris


def fit_stadium_frame(points: np.ndarray, cfg: dict) -> dict:
    """Fit stadium coordinate frame (center, yaw, straight length, track radii) from point cloud.

    Combines observed perimeter guardrail curves and symmetric transverse/main goal
    candidates via bounded soft-L1 least squares.
    """
    pts = _as_finite_xyz(points, "points")
    scfg = cfg["stadium_fit"]
    cx0, cy0 = float(scfg["seed_center_xy_m"][0]), float(scfg["seed_center_xy_m"][1])
    yaw0 = float(scfg["seed_yaw_deg"])
    hL0 = float(scfg["seed_half_straight_m"])
    r_out0 = float(scfg["seed_track_outer_radius_m"])
    r_in0 = float(scfg["seed_track_inner_radius_m"])

    # Stage 1: Detect compact low-structure goal clusters inside approximate pitch
    z = pts[:, 2]
    rad0 = math.radians(yaw0)
    c0, s0 = math.cos(rad0), math.sin(rad0)
    u0 = (pts[:, 0] - cx0) * c0 + (pts[:, 1] - cy0) * s0
    v0 = -(pts[:, 0] - cx0) * s0 + (pts[:, 1] - cy0) * c0

    low_mask = (
        (z >= float(scfg["goal_search_z_min_m"]))
        & (z <= float(scfg["goal_search_z_max_m"]))
        & (np.abs(u0) <= 44.0)
        & (np.abs(v0) <= 62.0)
    )
    detected_goals: list[dict] = []
    if int(low_mask.sum()) >= 50:
        lp = pts[low_mask]
        sel, _, _ = voxel_downsample(lp, float(scfg["goal_cluster_voxel_m"]))
        gp = lp[sel]
        pairs = cKDTree(gp).query_pairs(float(scfg["goal_cluster_radius_m"]), output_type="ndarray")
        if len(pairs):
            adj = csr_matrix(
                (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                shape=(len(gp), len(gp)),
            )
            n_comp, labels = connected_components(adj, directed=False)
            for cid in range(n_comp):
                cm = labels == cid
                if int(cm.sum()) < int(scfg["goal_min_voxels"]):
                    continue
                cp_pts = gp[cm]
                ext = cp_pts.max(axis=0) - cp_pts.min(axis=0)
                span_h = float(max(ext[0], ext[1]))
                top_z = float(np.percentile(cp_pts[:, 2], 98))
                if 1.6 <= span_h <= 14.0 and 1.35 <= top_z <= 2.95:
                    detected_goals.append({
                        "voxel_count": int(cm.sum()),
                        "centroid": cp_pts.mean(axis=0),
                        "bounds_min": cp_pts.min(axis=0),
                        "bounds_max": cp_pts.max(axis=0),
                        "top_z": top_z,
                    })

    # Stage 2: Fit center & yaw from guardrail north/south curves (and transverse small goals if symmetric)
    gmask = (
        (z >= float(scfg["guardrail_z_min_m"]))
        & (z <= float(scfg["guardrail_z_max_m"]))
        & (np.abs(u0) <= 64.0)
        & (np.abs(v0) <= 105.0)
    )
    gp_rail = pts[gmask]
    fit_status = "SEED_FALLBACK"
    rail_p50 = None
    cx, cy, yaw_d, hL, r_out = cx0, cy0, yaw0, hL0, r_out0

    if len(gp_rail) >= 300:
        sel, _, _ = voxel_downsample(gp_rail, 0.5)
        rp = gp_rail[sel, :2]
        # Iterative capsule fit anchored on north/south curves + outer track ring
        params = np.array([cx0, cy0, yaw0, hL0, r_out0], dtype=np.float64)
        pad_c = float(scfg["fit_bounds_center_pad_m"])
        pad_y = float(scfg["fit_bounds_yaw_pad_deg"])
        lo_b = [cx0 - pad_c, cy0 - pad_c, yaw0 - pad_y, float(scfg["fit_bounds_half_straight_m"][0]), float(scfg["fit_bounds_radius_m"][0])]
        hi_b = [cx0 + pad_c, cy0 + pad_c, yaw0 + pad_y, float(scfg["fit_bounds_half_straight_m"][1]), float(scfg["fit_bounds_radius_m"][1])]
        for it in range(4):
            rad = math.radians(params[2])
            cc, ss = math.cos(rad), math.sin(rad)
            dx, dy = rp[:, 0] - params[0], rp[:, 1] - params[1]
            uu = dx * cc + dy * ss
            vv = -dx * ss + dy * cc
            rr = np.hypot(uu, np.maximum(0.0, np.abs(vv) - params[3]))
            tol = 4.0 if it == 0 else 1.8
            # Focus on north/south curved ends where fence hugs track outer radius tightly
            curve_ring = (np.abs(rr - params[4]) < tol) & (np.abs(vv) >= params[3] - 4.0)
            if int(curve_ring.sum()) < 80:
                curve_ring = np.abs(rr - params[4]) < tol
            if int(curve_ring.sum()) < 40:
                break
            sub = rp[curve_ring]

            def _res(p):
                rd = math.radians(p[2])
                c_, s_ = math.cos(rd), math.sin(rd)
                dx_, dy_ = sub[:, 0] - p[0], sub[:, 1] - p[1]
                u_ = dx_ * c_ + dy_ * s_
                v_ = -dx_ * s_ + dy_ * c_
                r_ = np.hypot(u_, np.maximum(0.0, np.abs(v_) - p[3]))
                # Mild regularization keeping standard 400m straightaway near seed
                return np.concatenate([r_ - p[4], np.array([(p[3] - hL0) * 0.35])])

            sol = least_squares(_res, params, loss="soft_l1", f_scale=0.5, bounds=(lo_b, hi_b))
            params = sol.x
            err = np.abs(_res(params)[:-1])
            rail_p50 = float(np.median(err))
            fit_status = "FITTED_FROM_PERIMETER"
        cx, cy, yaw_d, hL, r_out = [float(x) for x in params]

    # Stage 3: If we found symmetric transverse small goals (4 or >=3 corners), refine exact center & yaw!
    frame_prelim = {"center_xy_m": [cx, cy], "yaw_deg": yaw_d}
    goal_slots: dict[str, dict] = {}
    for g in detected_goals:
        gu, gv = world_to_stadium(g["centroid"][:2].reshape(1, 2), frame_prelim)
        u_g, v_g = float(gu[0]), float(gv[0])
        if abs(u_g) <= 12.0 and 45.0 <= v_g <= 62.0:
            slot = "north_main"
        elif abs(u_g) <= 12.0 and -62.0 <= v_g <= -45.0:
            slot = "south_main"
        elif 26.0 <= u_g <= 42.0 and 18.0 <= v_g <= 38.0:
            slot = "east_north_small"
        elif -42.0 <= u_g <= -26.0 and 18.0 <= v_g <= 38.0:
            slot = "west_north_small"
        elif 26.0 <= u_g <= 42.0 and -38.0 <= v_g <= -18.0:
            slot = "east_south_small"
        elif -42.0 <= u_g <= -26.0 and -38.0 <= v_g <= -18.0:
            slot = "west_south_small"
        else:
            continue
        if slot not in goal_slots or g["voxel_count"] > goal_slots[slot]["voxel_count"]:
            goal_slots[slot] = g

    goal_symmetry_err_m = None
    if all(k in goal_slots for k in ("east_north_small", "west_north_small", "east_south_small")):
        en = goal_slots["east_north_small"]["centroid"][:2]
        wn = goal_slots["west_north_small"]["centroid"][:2]
        es = goal_slots["east_south_small"]["centroid"][:2]
        vec_u = en - wn
        yaw_u = math.degrees(math.atan2(vec_u[1], vec_u[0]))
        vec_v = en - es
        yaw_v = math.degrees(math.atan2(vec_v[1], vec_v[0])) - 90.0
        if "west_south_small" in goal_slots:
            ws = goal_slots["west_south_small"]["centroid"][:2]
            vec_u2 = es - ws
            vec_v2 = wn - ws
            yaw_cand = [
                yaw_u,
                math.degrees(math.atan2(vec_u2[1], vec_u2[0])),
                yaw_v,
                math.degrees(math.atan2(vec_v2[1], vec_v2[0])) - 90.0,
            ]
            # Normalize around yaw0
            yaw_norm = [yaw0 + ((y - yaw0 + 180.0) % 360.0 - 180.0) for y in yaw_cand]
            yaw_d = float(np.median(yaw_norm))
            center_xy = 0.25 * (en + wn + es + ws)
            cx, cy = float(center_xy[0]), float(center_xy[1])
            w1 = float(np.linalg.norm(vec_u))
            w2 = float(np.linalg.norm(vec_u2))
            goal_symmetry_err_m = round(abs(w1 - w2), 3)
            fit_status = "FITTED_FROM_GOALS_AND_PERIMETER"
        else:
            yaw_norm = [yaw0 + ((y - yaw0 + 180.0) % 360.0 - 180.0) for y in (yaw_u, yaw_v)]
            yaw_d = float(np.mean(yaw_norm))
            center_xy = 0.5 * (wn + es)
            cx, cy = float(center_xy[0]), float(center_xy[1])
            fit_status = "FITTED_FROM_3GOALS_AND_PERIMETER"

    # Measure east straightaway outer apron/fence u coordinate
    frame = {
        "status": fit_status,
        "center_xy_m": [round(cx, 3), round(cy, 3)],
        "yaw_deg": round(yaw_d, 3),
        "half_straight_m": round(hL, 3),
        "track_inner_radius_m": round(min(r_in0, r_out - 8.5), 3),
        "track_outer_radius_m": round(r_out, 3),
        "pitch_half_width_m": float(scfg["pitch_half_width_m"]),
        "pitch_half_length_m": float(scfg["pitch_half_length_m"]),
        "east_apron_u_max_m": float(scfg["seed_east_apron_u_max_m"]),
        "guardrail_fit_p50_m": round(rail_p50, 3) if rail_p50 is not None else None,
        "goal_symmetry_diff_m": goal_symmetry_err_m,
        "detected_goal_slots": sorted(goal_slots.keys()),
    }

    # Measure east apron u extent directly from guardrail points along |v| < 35 m
    if len(gp_rail) >= 100:
        eu, ev = world_to_stadium(gp_rail[:, :2], frame)
        east_straight = eu[(np.abs(ev) < 35.0) & (eu > r_out - 1.0) & (eu < 60.0)]
        if len(east_straight) >= 80:
            frame["east_apron_u_max_m"] = round(float(np.median(east_straight)), 3)

    return frame


def _heightfield_grid_to_mesh(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    cell_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert selected cells (Ny, Nx) of a regular (Ny+1, Nx+1) corner grid into triangles.

    Uses exact shared corner vertices so adjacent measured and completed layers
    join with C0 continuity (zero seams or cracks).
    """
    ny, nx = cell_mask.shape
    rows, cols = np.nonzero(cell_mask)
    if len(rows) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    stride = nx + 1
    c00 = rows * stride + cols
    c10 = rows * stride + (cols + 1)
    c11 = (rows + 1) * stride + (cols + 1)
    c01 = (rows + 1) * stride + cols

    used_corners, inv = np.unique(np.concatenate([c00, c10, c11, c01]), return_inverse=True)
    n_cells = len(rows)
    i00 = inv[0:n_cells]
    i10 = inv[n_cells:2 * n_cells]
    i11 = inv[2 * n_cells:3 * n_cells]
    i01 = inv[3 * n_cells:4 * n_cells]

    ur = used_corners // stride
    uc = used_corners % stride
    verts = np.column_stack([grid_x[ur, uc], grid_y[ur, uc], grid_z[ur, uc]]).astype(np.float32)
    tris = np.vstack([
        np.column_stack([i00, i10, i11]),
        np.column_stack([i00, i11, i01]),
    ]).astype(np.uint32)
    tris = remove_degenerate_triangles(verts, tris)
    return verts, tris


def _smooth_and_inpaint_heightfield(
    z_obs: np.ndarray,
    observed: np.ndarray,
    domain: np.ndarray,
    smooth_iters: int,
    laplace_iters: int,
) -> np.ndarray:
    """Smooth observed cells mildly and harmonically inpaint unobserved domain cells."""
    z = np.where(observed, z_obs, 0.0).astype(np.float64)
    # 1. Mild smoothing on observed cells only (reduces single-cell LiDAR noise)
    for _ in range(max(0, smooth_iters)):
        z_pad = np.pad(z, 1, mode="edge")
        m_pad = np.pad(observed.astype(np.float64), 1, mode="constant", constant_values=0.0)
        acc = np.zeros_like(z)
        wsum = np.zeros_like(z)
        for dr, dc, w in ((0, 0, 2.0), (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)):
            sl_r = slice(1 + dr, 1 + dr + z.shape[0])
            sl_c = slice(1 + dc, 1 + dc + z.shape[1])
            acc += w * z_pad[sl_r, sl_c] * m_pad[sl_r, sl_c]
            wsum += w * m_pad[sl_r, sl_c]
        upd = observed & (wsum > 0)
        z[upd] = acc[upd] / wsum[upd]

    # 2. Initialize unobserved domain cells from nearest observed cell (fast distance transform)
    unobs = domain & (~observed)
    if unobs.any() and observed.any():
        obs_rc = np.column_stack(np.nonzero(observed))
        unobs_rc = np.column_stack(np.nonzero(unobs))
        dists, nn = cKDTree(obs_rc).query(unobs_rc)
        obs_vals = z[obs_rc[:, 0], obs_rc[:, 1]]
        # Blend smoothly toward global z=0 plane far from observed boundary (>15 cells)
        decay = np.exp(-dists / 18.0)
        z[unobs_rc[:, 0], unobs_rc[:, 1]] = obs_vals[nn] * decay

        # 3. Harmonic (Laplace) relaxation on unobserved domain cells keeping observed boundary pinned!
        dom_f = domain.astype(np.float64)
        for _ in range(max(0, laplace_iters)):
            z_pad = np.pad(z, 1, mode="edge")
            d_pad = np.pad(dom_f, 1, mode="constant", constant_values=0.0)
            acc = (
                z_pad[:-2, 1:-1] * d_pad[:-2, 1:-1]
                + z_pad[2:, 1:-1] * d_pad[2:, 1:-1]
                + z_pad[1:-1, :-2] * d_pad[1:-1, :-2]
                + z_pad[1:-1, 2:] * d_pad[1:-1, 2:]
            )
            cnt = (
                d_pad[:-2, 1:-1] + d_pad[2:, 1:-1] + d_pad[1:-1, :-2] + d_pad[1:-1, 2:]
            )
            upd = unobs & (cnt > 0)
            z[upd] = acc[upd] / cnt[upd]
    return z


def build_ground_and_completion_meshes(
    points: np.ndarray,
    frame: dict,
    cfg: dict,
) -> tuple[list[MeshLayer], dict]:
    """Build measured ground meshes + explicit blind-zone fitted ground completion + markings."""
    pts = _as_finite_xyz(points, "points")
    gcfg = cfg["ground_mesh"]
    step = float(gcfg["stadium_grid_m"])
    hL = float(frame["half_straight_m"])
    r_in = float(frame["track_inner_radius_m"])
    r_out = float(frame["track_outer_radius_m"])
    east_max = max(r_out, float(frame["east_apron_u_max_m"]))

    # Stadium grid in local (u, v) covering full oval + east straightaway apron
    u_min = -math.ceil(r_out + 2.0)
    u_max = math.ceil(east_max + 2.0)
    v_lim = math.ceil(hL + r_out + 2.0)
    u_edges = np.arange(u_min, u_max + step * 0.5, step, dtype=np.float64)
    v_edges = np.arange(-v_lim, v_lim + step * 0.5, step, dtype=np.float64)
    nx = len(u_edges) - 1
    ny = len(v_edges) - 1

    u_centers = 0.5 * (u_edges[:-1] + u_edges[1:])
    v_centers = 0.5 * (v_edges[:-1] + v_edges[1:])
    uu_c, vv_c = np.meshgrid(u_centers, v_centers)  # (ny, nx)
    rr_c = capsule_radius(uu_c, vv_c, hL)

    infield_dom = rr_c <= r_in
    east_apron_dom = (np.abs(vv_c) <= hL + 6.0) & (uu_c > r_out) & (uu_c <= east_max)
    track_dom = ((rr_c > r_in) & (rr_c <= r_out)) | east_apron_dom
    stadium_dom = infield_dom | track_dom

    # Bin real ground points into stadium (u, v) cells
    z = pts[:, 2]
    gmask = (z >= float(gcfg["ground_z_min_m"])) & (z <= float(gcfg["ground_z_max_m"]))
    gpts = pts[gmask]
    gu, gv = world_to_stadium(gpts[:, :2], frame)
    ci = np.floor((gu - u_edges[0]) / step).astype(np.int64)
    ri = np.floor((gv - v_edges[0]) / step).astype(np.int64)
    in_b = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)

    cell_z = np.zeros((ny, nx), dtype=np.float64)
    cell_obs = np.zeros((ny, nx), dtype=bool)
    min_pts = int(gcfg["min_points_per_cell"])

    if in_b.any():
        ci_v = ci[in_b]
        ri_v = ri[in_b]
        gz_v = gpts[in_b, 2]
        flat = ri_v * nx + ci_v
        ord_idx = np.argsort(flat)
        fs = flat[ord_idx]
        zs = gz_v[ord_idx]
        splits = np.flatnonzero(np.diff(fs) != 0) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(fs)]
        counts = ends - starts
        valid = counts >= min_pts
        for st, en in zip(starts[valid], ends[valid]):
            fid = int(fs[st])
            cell_z[fid // nx, fid % nx] = float(np.median(zs[st:en]))
            cell_obs[fid // nx, fid % nx] = True

    # Smooth observed cells & harmonically inpaint blind zones inside stadium_dom
    z_filled = _smooth_and_inpaint_heightfield(
        cell_z,
        cell_obs & stadium_dom,
        stadium_dom,
        smooth_iters=int(gcfg["smooth_iterations"]),
        laplace_iters=int(gcfg["completion_laplace_iterations"]),
    )

    # Convert cell-center elevations (ny, nx) to shared corner elevations (ny+1, nx+1)
    # averaging active incident cells so measured & completed boundaries match identically!
    z_corner = np.zeros((ny + 1, nx + 1), dtype=np.float64)
    w_corner = np.zeros((ny + 1, nx + 1), dtype=np.float64)
    dom_f = stadium_dom.astype(np.float64)
    for dr in (0, 1):
        for dc in (0, 1):
            z_corner[dr:dr + ny, dc:dc + nx] += z_filled * dom_f
            w_corner[dr:dr + ny, dc:dc + nx] += dom_f
    valid_c = w_corner > 0
    z_corner[valid_c] /= w_corner[valid_c]

    uu_e, vv_e = np.meshgrid(u_edges, v_edges)
    xy_e = stadium_to_world(uu_e.ravel(), vv_e.ravel(), frame)
    gx_e = xy_e[:, 0].reshape(ny + 1, nx + 1)
    gy_e = xy_e[:, 1].reshape(ny + 1, nx + 1)

    meas_infield_mask = infield_dom & cell_obs
    comp_infield_mask = infield_dom & (~cell_obs)
    # East apron beyond r_out is only meshed where measured (do not hallucinate outer aprons)
    meas_track_mask = track_dom & cell_obs
    comp_track_mask = (rr_c > r_in) & (rr_c <= r_out) & (~cell_obs)

    layers: list[MeshLayer] = []
    for name, prov, mask in (
        ("measured_ground_infield", "MEASURED", meas_infield_mask),
        ("measured_ground_track", "MEASURED", meas_track_mask),
        ("completed_ground_infield", "FITTED_COMPLETION", comp_infield_mask),
        ("completed_ground_track", "FITTED_COMPLETION", comp_track_mask),
    ):
        v_arr, f_arr = _heightfield_grid_to_mesh(gx_e, gy_e, z_corner, mask)
        layers.append(MeshLayer(
            name=name,
            provenance=prov,
            vertices=v_arr,
            triangles=f_arr,
            metadata={"cells": int(mask.sum()), "area_m2": round(float(mask.sum()) * step * step, 2)},
        ))

    # Surrounding measured ground outside the stadium oval (purely MEASURED, zero completion)
    s_step = float(gcfg["surrounding_grid_m"])
    max_r = float(gcfg["surrounding_max_range_m"])
    smask = (
        (z >= float(gcfg["surrounding_z_min_m"]))
        & (z <= float(gcfg["surrounding_z_max_m"]))
        & (np.hypot(pts[:, 0], pts[:, 1]) <= max_r)
    )
    spts = pts[smask]
    if len(spts) >= 50:
        su, sv = world_to_stadium(spts[:, :2], frame)
        s_in_stadium = (capsule_radius(su, sv, hL) <= r_out + 0.5) | (
            (np.abs(sv) <= hL + 6.0) & (su > r_out) & (su <= east_max + 0.5)
        )
        spts_out = spts[~s_in_stadium]
    else:
        spts_out = np.zeros((0, 3), dtype=np.float64)

    surr_cells = 0
    if len(spts_out) >= 20:
        x0 = math.floor(float(spts_out[:, 0].min()) / s_step) * s_step
        x1 = math.ceil(float(spts_out[:, 0].max()) / s_step) * s_step
        y0 = math.floor(float(spts_out[:, 1].min()) / s_step) * s_step
        y1 = math.ceil(float(spts_out[:, 1].max()) / s_step) * s_step
        xe = np.arange(x0, x1 + s_step * 0.5, s_step)
        ye = np.arange(y0, y1 + s_step * 0.5, s_step)
        snx, sny = len(xe) - 1, len(ye) - 1
        sci = np.clip(np.floor((spts_out[:, 0] - x0) / s_step).astype(np.int64), 0, snx - 1)
        sri = np.clip(np.floor((spts_out[:, 1] - y0) / s_step).astype(np.int64), 0, sny - 1)
        sflat = sri * snx + sci
        sord = np.argsort(sflat)
        sfs = sflat[sord]
        szs = spts_out[sord, 2]
        ssp = np.flatnonzero(np.diff(sfs) != 0) + 1
        sst, sen = np.r_[0, ssp], np.r_[ssp, len(sfs)]
        scnt = sen - sst
        sz_grid = np.zeros((sny, snx), dtype=np.float64)
        sobs = np.zeros((sny, snx), dtype=bool)
        for st, en in zip(sst[scnt >= min_pts], sen[scnt >= min_pts]):
            fid = int(sfs[st])
            sz_grid[fid // snx, fid % snx] = float(np.median(szs[st:en]))
            sobs[fid // snx, fid % snx] = True
        surr_cells = int(sobs.sum())
        sz_c = np.zeros((sny + 1, snx + 1), dtype=np.float64)
        sw_c = np.zeros((sny + 1, snx + 1), dtype=np.float64)
        sf = sobs.astype(np.float64)
        for dr in (0, 1):
            for dc in (0, 1):
                sz_c[dr:dr + sny, dc:dc + snx] += sz_grid * sf
                sw_c[dr:dr + sny, dc:dc + snx] += sf
        sv_c = sw_c > 0
        sz_c[sv_c] /= sw_c[sv_c]
        sxx, syy = np.meshgrid(xe, ye)
        sv_arr, sf_arr = _heightfield_grid_to_mesh(sxx, syy, sz_c, sobs)
    else:
        sv_arr = np.zeros((0, 3), dtype=np.float32)
        sf_arr = np.zeros((0, 3), dtype=np.uint32)

    layers.append(MeshLayer(
        name="measured_ground_surrounding",
        provenance="MEASURED",
        vertices=sv_arr,
        triangles=sf_arr,
        metadata={"cells": surr_cells, "area_m2": round(surr_cells * s_step * s_step, 2)},
    ))

    # Fitted stadium lane & pitch markings overlay (explicitly FITTED_COMPLETION)
    def _sample_z(u_arr: np.ndarray, v_arr: np.ndarray) -> np.ndarray:
        ci_s = np.clip(np.floor((u_arr - u_edges[0]) / step).astype(np.int64), 0, nx - 1)
        ri_s = np.clip(np.floor((v_arr - v_edges[0]) / step).astype(np.int64), 0, ny - 1)
        return z_filled[ri_s, ci_s] + float(gcfg["markings_z_offset_m"])

    mark_layer = _build_pitch_and_track_markings(frame, gcfg, _sample_z)
    layers.append(mark_layer)

    oval_total = int(((rr_c <= r_out)).sum())
    oval_meas = int(((rr_c <= r_out) & cell_obs).sum())
    oval_comp = int(((rr_c <= r_out) & (~cell_obs)).sum())
    infield_total = int(infield_dom.sum())
    infield_meas = int(meas_infield_mask.sum())
    track_oval_total = int(((rr_c > r_in) & (rr_c <= r_out)).sum())
    track_oval_meas = int((((rr_c > r_in) & (rr_c <= r_out)) & cell_obs).sum())

    ground_info = {
        "stadium_oval_area_m2": round(oval_total * step * step, 2),
        "stadium_oval_measured_area_m2": round(oval_meas * step * step, 2),
        "stadium_oval_completed_area_m2": round(oval_comp * step * step, 2),
        "stadium_oval_measured_fraction": round(oval_meas / max(oval_total, 1), 4),
        "infield_measured_fraction": round(infield_meas / max(infield_total, 1), 4),
        "track_oval_measured_fraction": round(track_oval_meas / max(track_oval_total, 1), 4),
        "surrounding_measured_area_m2": round(surr_cells * s_step * s_step, 2),
        "z_sampler_grid": {
            "u0": float(u_edges[0]),
            "v0": float(v_edges[0]),
            "step": step,
            "z_filled": z_filled,
        },
    }
    return layers, ground_info


def _ribbon_polyline_mesh(
    uv_pts: np.ndarray,
    width_m: float,
    frame: dict,
    sample_z,
    closed: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a 2D stadium-frame polyline into a flat 3D ribbon following the terrain."""
    p = np.asarray(uv_pts, dtype=np.float64)
    if len(p) < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
    if closed:
        p = np.vstack([p, p[0:1]])
    # Subdivide long segments (~2 m) so ribbon hugs ground micro-relief smoothly
    sub = [p[0]]
    for i in range(len(p) - 1):
        seg = p[i + 1] - p[i]
        L = float(np.linalg.norm(seg))
        steps = max(1, int(math.ceil(L / 2.5)))
        for k in range(1, steps + 1):
            sub.append(p[i] + seg * (k / steps))
    pts = np.asarray(sub, dtype=np.float64)
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    if closed and len(pts) > 2:
        t0 = pts[1] - pts[-2]
        tang[0] = t0
        tang[-1] = t0
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    tang /= norms
    perp = np.column_stack([-tang[:, 1], tang[:, 0]]) * (0.5 * width_m)
    left_uv = pts + perp
    right_uv = pts - perp
    all_uv = np.vstack([left_uv, right_uv])
    xy = stadium_to_world(all_uv[:, 0], all_uv[:, 1], frame)
    zz = sample_z(all_uv[:, 0], all_uv[:, 1])
    verts = np.column_stack([xy, zz]).astype(np.float32)
    n = len(pts)
    idx = np.arange(n - 1, dtype=np.uint32)
    t1 = np.column_stack([idx, idx + n, idx + n + 1])
    t2 = np.column_stack([idx, idx + n + 1, idx + 1])
    return verts, np.vstack([t1, t2])


def _capsule_polyline(radius: float, half_straight: float, arc_steps: int = 36) -> np.ndarray:
    """Closed CCW polyline of a stadium capsule in (u, v) coordinates."""
    ang_n = np.linspace(0.0, math.pi, arc_steps, endpoint=True)
    north = np.column_stack([radius * np.cos(ang_n), half_straight + radius * np.sin(ang_n)])
    ang_s = np.linspace(math.pi, 2.0 * math.pi, arc_steps, endpoint=True)
    south = np.column_stack([radius * np.cos(ang_s), -half_straight + radius * np.sin(ang_s)])
    return np.vstack([north, south])


def _build_pitch_and_track_markings(frame: dict, gcfg: dict, sample_z) -> MeshLayer:
    """Build crisp 3D lane & football-pitch markings derived from the fitted stadium frame."""
    hL = float(frame["half_straight_m"])
    r_in = float(frame["track_inner_radius_m"])
    r_out = float(frame["track_outer_radius_m"])
    hw = float(frame["pitch_half_width_m"])
    hl = float(frame["pitch_half_length_m"])
    lw = float(gcfg["markings_line_width_m"])
    n_lanes = int(gcfg["track_lane_count"])
    lane_w = float(gcfg["track_lane_width_m"])

    parts: list[tuple[np.ndarray, np.ndarray]] = []
    # Running track lane boundaries (inner curb + lane dividers + outer curb)
    for k in range(n_lanes + 1):
        r = r_in + k * lane_w
        if r > r_out + 0.35:
            r = r_out
        parts.append(_ribbon_polyline_mesh(_capsule_polyline(r, hL, arc_steps=32), lw * (1.2 if k in (0, n_lanes) else 0.75), frame, sample_z, closed=True))
        if r >= r_out:
            break

    # Football pitch boundary, halfway line, center circle, penalty & goal boxes
    pitch_box = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]])
    parts.append(_ribbon_polyline_mesh(pitch_box, lw * 1.2, frame, sample_z, closed=True))
    parts.append(_ribbon_polyline_mesh(np.array([[-hw, 0.0], [hw, 0.0]]), lw, frame, sample_z, closed=False))
    ang_c = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    circle = np.column_stack([9.15 * np.cos(ang_c), 9.15 * np.sin(ang_c)])
    parts.append(_ribbon_polyline_mesh(circle, lw, frame, sample_z, closed=True))

    for sign in (1.0, -1.0):
        # Penalty area: 40.32 m wide x 16.5 m deep
        pbox = np.array([[-20.16, sign * hl], [-20.16, sign * (hl - 16.5)], [20.16, sign * (hl - 16.5)], [20.16, sign * hl]])
        parts.append(_ribbon_polyline_mesh(pbox, lw, frame, sample_z, closed=False))
        # Goal area: 18.32 m wide x 5.5 m deep
        gbox = np.array([[-9.16, sign * hl], [-9.16, sign * (hl - 5.5)], [9.16, sign * (hl - 5.5)], [9.16, sign * hl]])
        parts.append(_ribbon_polyline_mesh(gbox, lw, frame, sample_z, closed=False))

    verts, tris = merge_mesh_parts(parts)
    return MeshLayer(
        name="completed_pitch_markings",
        provenance="FITTED_COMPLETION",
        vertices=verts,
        triangles=tris,
        metadata={"track_lanes": n_lanes, "pitch_m": [2.0 * hw, 2.0 * hl]},
    )


def _parametric_goal_frame(
    u_center: float,
    v_center: float,
    z_base: float,
    width: float,
    height: float,
    depth: float,
    facing_axis: str,  # "+v", "-v", "+u", "-u"
    frame: dict,
    post_r: float,
    back_r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 3D tubular goal frame (posts, crossbar, back stanchions, bottom rails)."""
    # Local goal frame: s along goal mouth [-w/2, +w/2], d into net [0, +depth]
    hw = 0.5 * width
    if facing_axis == "-v":  # North goal facing south (-v), net extends to +v
        def to_uv(s, d): return u_center + s, v_center + d
    elif facing_axis == "+v":  # South goal facing north (+v), net extends to -v
        def to_uv(s, d): return u_center - s, v_center - d
    elif facing_axis == "-u":  # East small goal facing west (-u), net extends to +u
        def to_uv(s, d): return u_center + d, v_center + s
    else:  # West small goal facing east (+u), net extends to -u
        def to_uv(s, d): return u_center - d, v_center - s

    def pt3(s, d, z_off):
        u, v = to_uv(s, d)
        xy = stadium_to_world(np.array([u]), np.array([v]), frame)[0]
        return np.array([xy[0], xy[1], z_base + z_off], dtype=np.float64)

    fl_b, fl_t = pt3(-hw, 0.0, 0.0), pt3(-hw, 0.0, height)
    fr_b, fr_t = pt3(hw, 0.0, 0.0), pt3(hw, 0.0, height)
    bl_b, bl_t = pt3(-hw, depth, 0.0), pt3(-hw, depth * 0.72, height * 0.92)
    br_b, br_t = pt3(hw, depth, 0.0), pt3(hw, depth * 0.72, height * 0.92)

    parts = [
        _tube_segment_mesh(fl_b, fl_t, post_r, 8),
        _tube_segment_mesh(fr_b, fr_t, post_r, 8),
        _tube_segment_mesh(fl_t, fr_t, post_r, 8),
        _tube_segment_mesh(fl_t, bl_t, back_r, 6),
        _tube_segment_mesh(fr_t, br_t, back_r, 6),
        _tube_segment_mesh(bl_t, br_t, back_r, 6),
        _tube_segment_mesh(bl_t, bl_b, back_r, 6),
        _tube_segment_mesh(br_t, br_b, back_r, 6),
        _tube_segment_mesh(fl_b, bl_b, back_r, 6),
        _tube_segment_mesh(fr_b, br_b, back_r, 6),
        _tube_segment_mesh(bl_b, br_b, back_r, 6),
    ]
    return merge_mesh_parts(parts)


def build_goal_meshes(
    points: np.ndarray,
    frame: dict,
    ground_info: dict,
    cfg: dict,
) -> tuple[list[MeshLayer], list[dict]]:
    """Build measured goal voxel-skin meshes + anchored parametric completion goal frames."""
    pts = _as_finite_xyz(points, "points")
    gcfg = cfg["goals"]
    hw = float(frame["pitch_half_width_m"])
    hl = float(frame["pitch_half_length_m"])
    zgrid = ground_info["z_sampler_grid"]

    def _z_at(u_val: float, v_val: float) -> float:
        zf = zgrid["z_filled"]
        ci = int(np.clip(math.floor((u_val - zgrid["u0"]) / zgrid["step"]), 0, zf.shape[1] - 1))
        ri = int(np.clip(math.floor((v_val - zgrid["v0"]) / zgrid["step"]), 0, zf.shape[0] - 1))
        return float(zf[ri, ci])

    pu, pv = world_to_stadium(pts[:, :2], frame)
    z = pts[:, 2]

    # Expected 6 stadium goal slots (2 main 11-a-side + 4 transverse 7-a-side)
    specs = [
        ("north_main_goal", 0.0, hl + 0.5, float(gcfg["main_goal_width_m"]), float(gcfg["main_goal_height_m"]), float(gcfg["main_goal_depth_m"]), "-v", float(gcfg["search_radius_main_m"])),
        ("south_main_goal", 0.0, -(hl + 0.5), float(gcfg["main_goal_width_m"]), float(gcfg["main_goal_height_m"]), float(gcfg["main_goal_depth_m"]), "+v", float(gcfg["search_radius_main_m"])),
        ("east_north_small_goal", hw + 0.3, 28.0, float(gcfg["small_goal_width_m"]), float(gcfg["small_goal_height_m"]), float(gcfg["small_goal_depth_m"]), "-u", float(gcfg["search_radius_small_m"])),
        ("west_north_small_goal", -(hw + 0.3), 28.0, float(gcfg["small_goal_width_m"]), float(gcfg["small_goal_height_m"]), float(gcfg["small_goal_depth_m"]), "+u", float(gcfg["search_radius_small_m"])),
        ("east_south_small_goal", hw + 0.3, -28.0, float(gcfg["small_goal_width_m"]), float(gcfg["small_goal_height_m"]), float(gcfg["small_goal_depth_m"]), "-u", float(gcfg["search_radius_small_m"])),
        ("west_south_small_goal", -(hw + 0.3), -28.0, float(gcfg["small_goal_width_m"]), float(gcfg["small_goal_height_m"]), float(gcfg["small_goal_depth_m"]), "+u", float(gcfg["search_radius_small_m"])),
    ]

    measured_parts: list[tuple[np.ndarray, np.ndarray]] = []
    completed_parts: list[tuple[np.ndarray, np.ndarray]] = []
    records: list[dict] = []

    for name, u_exp, v_exp, width, height, depth, facing, srad in specs:
        mask = (
            (np.hypot(pu - u_exp, pv - v_exp) <= srad)
            & (z >= 0.25)
            & (z <= height + 0.45)
        )
        obs_pts = pts[mask]
        obs_count = int(len(obs_pts))
        u_fit, v_fit, h_fit = u_exp, v_exp, height
        obs_status = "UNOBSERVED_SYMMETRIC_PRIOR"

        if obs_count >= 120:
            ou = pu[mask]
            ov = pv[mask]
            u_span = float(np.percentile(ou, 98) - np.percentile(ou, 2))
            v_span = float(np.percentile(ov, 98) - np.percentile(ov, 2))
            z98 = float(np.percentile(obs_pts[:, 2], 98))
            h_fit = float(np.clip(z98, height * 0.85, height * 1.12))
            # Anchor front line to measured points; keep symmetric u=0 if partial occlusion cut one post
            if facing == "-v":
                v_fit = float(np.percentile(ov, 15))
                if u_span >= width * 0.65:
                    u_fit = float(0.5 * (np.percentile(ou, 5) + np.percentile(ou, 95)))
                    obs_status = "MEASURED_FULL"
                else:
                    obs_status = "MEASURED_PARTIAL_COMPLETED"
            elif facing == "+v":
                v_fit = float(np.percentile(ov, 85))
                if u_span >= width * 0.65:
                    u_fit = float(0.5 * (np.percentile(ou, 5) + np.percentile(ou, 95)))
                    obs_status = "MEASURED_FULL"
                else:
                    obs_status = "MEASURED_PARTIAL_COMPLETED"
            elif facing == "-u":
                u_fit = float(np.percentile(ou, 20))
                if v_span >= width * 0.65:
                    v_fit = float(0.5 * (np.percentile(ov, 5) + np.percentile(ov, 95)))
                    obs_status = "MEASURED_FULL"
                else:
                    obs_status = "MEASURED_PARTIAL_COMPLETED"
            else:
                u_fit = float(np.percentile(ou, 80))
                if v_span >= width * 0.65:
                    v_fit = float(0.5 * (np.percentile(ov, 5) + np.percentile(ov, 95)))
                    obs_status = "MEASURED_FULL"
                else:
                    obs_status = "MEASURED_PARTIAL_COMPLETED"

            measured_parts.append(_voxel_skin_mesh(obs_pts, float(gcfg["measured_voxel_m"]), min_count=2))

        z_base = _z_at(u_fit, v_fit)
        completed_parts.append(_parametric_goal_frame(
            u_fit, v_fit, z_base, width, h_fit, depth, facing, frame,
            float(gcfg["post_radius_m"]), float(gcfg["net_back_radius_m"]),
        ))
        xy_c = stadium_to_world(np.array([u_fit]), np.array([v_fit]), frame)[0]
        records.append({
            "name": name,
            "observation_status": obs_status,
            "measured_points": obs_count,
            "mouth_center_xy_m": [round(float(xy_c[0]), 2), round(float(xy_c[1]), 2)],
            "stadium_uv_m": [round(u_fit, 2), round(v_fit, 2)],
            "width_m": round(width, 2),
            "height_m": round(h_fit, 2),
            "depth_m": round(depth, 2),
        })

    mv, mf = merge_mesh_parts(measured_parts)
    cv, cf = merge_mesh_parts(completed_parts)
    layers = [
        MeshLayer(name="measured_goals", provenance="MEASURED", vertices=mv, triangles=mf,
                  metadata={"observed_goals": sum(1 for r in records if r["measured_points"] >= 120)}),
        MeshLayer(name="completed_goal_frames", provenance="FITTED_COMPLETION", vertices=cv, triangles=cf,
                  metadata={"total_frames": len(records)}),
    ]
    return layers, records


def build_perimeter_fence_meshes(
    points: np.ndarray,
    frame: dict,
    ground_info: dict,
    cfg: dict,
) -> tuple[list[MeshLayer], dict]:
    """Build measured perimeter guardrail ribbon + explicit completion of occluded fence gaps."""
    pts = _as_finite_xyz(points, "points")
    fcfg = cfg["fence"]
    hL = float(frame["half_straight_m"])
    r_out = float(frame["track_outer_radius_m"])
    east_max = float(frame["east_apron_u_max_m"])
    bin_deg = float(fcfg["angle_bin_deg"])
    n_bins = int(round(360.0 / bin_deg))
    zgrid = ground_info["z_sampler_grid"]

    pu, pv = world_to_stadium(pts[:, :2], frame)
    z = pts[:, 2]
    rc = capsule_radius(pu, pv, hL)
    fmask = (
        (z >= float(fcfg["z_min_m"]))
        & (z <= float(fcfg["z_max_m"]))
        & (rc >= float(fcfg["inner_radius_min_m"]))
        & (rc <= float(fcfg["outer_radius_max_m"]))
    )
    fu, fv, fz = pu[fmask], pv[fmask], z[fmask]

    # Parameterize perimeter smoothly by stadium polar angle phi around (u=0, v=0)
    # Wait: use exact capsule arc parameter: for each angle bin around center, store median (u, v) and z_p90
    ang = (np.degrees(np.arctan2(fv, fu)) + 360.0) % 360.0
    bidx = np.clip(np.floor(ang / bin_deg).astype(np.int64), 0, n_bins - 1)

    has_meas = np.zeros(n_bins, dtype=bool)
    bin_u = np.zeros(n_bins, dtype=np.float64)
    bin_v = np.zeros(n_bins, dtype=np.float64)
    bin_r = np.zeros(n_bins, dtype=np.float64)
    bin_h = np.full(n_bins, float(fcfg["default_completion_height_m"]), dtype=np.float64)
    min_pts = int(fcfg["min_points_per_bin"])
    inner_pct = float(fcfg.get("inner_face_percentile", 35.0))
    inner_band = float(fcfg.get("inner_face_band_m", 1.00))
    max_jump_r = float(fcfg.get("max_neighbor_radial_jump_m", 3.5))
    h_quant = float(fcfg.get("thin_slab_height_quantile", 90.0))

    # S1.2: Single-pass sorted bin grouping + thin-slab innermost guardrail face extraction
    rc_f = rc[fmask]
    if len(bidx) > 0:
        b_ord = np.argsort(bidx, kind="mergesort")
        sb = bidx[b_ord]
        cuts = np.flatnonzero(np.concatenate(([True], sb[1:] != sb[:-1], [True])))
        for ci_b in range(len(cuts) - 1):
            st_b, en_b = int(cuts[ci_b]), int(cuts[ci_b + 1])
            if (en_b - st_b) < min_pts:
                continue
            b = int(sb[st_b])
            idx_b = b_ord[st_b:en_b]
            r_bin = rc_f[idx_b]
            r_med = float(np.percentile(r_bin, inner_pct))
            near_loc = np.abs(r_bin - r_med) <= inner_band
            if int(np.count_nonzero(near_loc)) < max(4, min_pts // 2):
                continue
            near_idx = idx_b[near_loc]
            med_u = float(np.median(fu[near_idx]))
            med_v = float(np.median(fv[near_idx]))
            # Exclude deep west-grandstand interior walls far behind the west track edge
            if med_u < -(r_out + 3.0) and abs(med_v) <= hL + 6.0:
                continue
            has_meas[b] = True
            bin_u[b] = med_u
            bin_v[b] = med_v
            bin_r[b] = float(np.median(r_bin[near_loc]))
            bin_h[b] = float(np.clip(np.percentile(fz[near_idx], h_quant), 1.0, 2.3))

    # Reject isolated single-bin spikes & foliage outliers jumping > max_neighbor_radial_jump_m
    orig_meas = has_meas.copy()
    for b in range(n_bins):
        if not orig_meas[b]:
            continue
        bp = (b - 1) % n_bins
        bn = (b + 1) % n_bins
        if not orig_meas[bp] and not orig_meas[bn]:
            has_meas[b] = False
        elif orig_meas[bp] and orig_meas[bn]:
            r_ref = 0.5 * (bin_r[bp] + bin_r[bn])
            if abs(bin_r[b] - r_ref) > max_jump_r:
                has_meas[b] = False

    # For unobserved bins, compute ideal stadium perimeter point at that angle phi
    phi_mid = np.radians((np.arange(n_bins) + 0.5) * bin_deg)
    ideal_u = np.zeros(n_bins, dtype=np.float64)
    ideal_v = np.zeros(n_bins, dtype=np.float64)
    for b, phi in enumerate(phi_mid):
        du_dir, dv_dir = math.cos(phi), math.sin(phi)
        # Ray-capsule intersection for radius r_out + 0.5 (and east_max along east straightaway)
        # Solve binary search t > 0 where capsule_radius(t*du, t*dv, hL) == r_target
        t_lo, t_hi = 10.0, 140.0
        for _ in range(28):
            tm = 0.5 * (t_lo + t_hi)
            ut, vt = tm * du_dir, tm * dv_dir
            r_t = float(capsule_radius(np.array([ut]), np.array([vt]), hL)[0])
            r_lim = east_max if (ut > 0 and abs(vt) <= hL) else (r_out + 0.6)
            if r_t < r_lim:
                t_lo = tm
            else:
                t_hi = tm
        ideal_u[b] = 0.5 * (t_lo + t_hi) * du_dir
        ideal_v[b] = 0.5 * (t_lo + t_hi) * dv_dir

    # Smooth measured fence positions slightly along consecutive measured neighbors
    u_final = np.where(has_meas, bin_u, ideal_u)
    v_final = np.where(has_meas, bin_v, ideal_v)
    h_med = float(np.median(bin_h[has_meas])) if has_meas.any() else float(fcfg["default_completion_height_m"])
    h_final = np.where(has_meas, bin_h, h_med)

    def _emit_wall_segment(b0: int, b1: int) -> tuple[np.ndarray, np.ndarray]:
        xy0 = stadium_to_world(np.array([u_final[b0]]), np.array([v_final[b0]]), frame)[0]
        xy1 = stadium_to_world(np.array([u_final[b1]]), np.array([v_final[b1]]), frame)[0]
        seg = xy1 - xy0
        length = float(np.linalg.norm(seg))
        if length < 0.2 or length > 18.0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
        h_seg = 0.5 * (h_final[b0] + h_final[b1])
        zf = zgrid["z_filled"]
        um, vm = 0.5 * (u_final[b0] + u_final[b1]), 0.5 * (v_final[b0] + v_final[b1])
        ci = int(np.clip(math.floor((um - zgrid["u0"]) / zgrid["step"]), 0, zf.shape[1] - 1))
        ri = int(np.clip(math.floor((vm - zgrid["v0"]) / zgrid["step"]), 0, zf.shape[0] - 1))
        zb = float(zf[ri, ci])
        yaw_s = math.atan2(seg[1], seg[0])
        mid = np.array([0.5 * (xy0[0] + xy1[0]), 0.5 * (xy0[1] + xy1[1]), zb + 0.5 * h_seg])
        return _box_mesh(mid, np.array([length + 0.08, float(fcfg["wall_thickness_m"]), h_seg]), yaw_s)

    meas_parts, comp_parts = [], []
    meas_len = 0.0
    comp_len = 0.0
    for b in range(n_bins):
        bn = (b + 1) % n_bins
        xy0 = stadium_to_world(np.array([u_final[b]]), np.array([v_final[b]]), frame)[0]
        xy1 = stadium_to_world(np.array([u_final[bn]]), np.array([v_final[bn]]), frame)[0]
        seg_l = float(np.linalg.norm(xy1 - xy0))
        if has_meas[b] and has_meas[bn]:
            meas_parts.append(_emit_wall_segment(b, bn))
            meas_len += seg_l
        else:
            comp_parts.append(_emit_wall_segment(b, bn))
            comp_len += seg_l

    mv, mf = merge_mesh_parts(meas_parts)
    cv, cf = merge_mesh_parts(comp_parts)
    layers = [
        MeshLayer(name="measured_perimeter_fence", provenance="MEASURED", vertices=mv, triangles=mf,
                  metadata={"measured_bins": int(has_meas.sum()), "total_bins": n_bins, "length_m": round(meas_len, 1)}),
        MeshLayer(name="completed_perimeter_fence", provenance="FITTED_COMPLETION", vertices=cv, triangles=cf,
                  metadata={"completed_bins": int((~has_meas).sum()), "length_m": round(comp_len, 1)}),
    ]
    info = {
        "measured_bins": int(has_meas.sum()),
        "total_bins": n_bins,
        "measured_fraction": round(float(has_meas.mean()), 4),
        "measured_length_m": round(meas_len, 1),
        "completed_length_m": round(comp_len, 1),
        "median_fence_height_m": round(h_med, 2),
    }
    return layers, info


def build_stands_and_foliage_meshes(
    points: np.ndarray,
    frame: dict,
    cfg: dict,
) -> tuple[list[MeshLayer], dict]:
    """Build measured west canopy slab, measured perimeter stands/foliage, and west grandstand completion."""
    pts = _as_finite_xyz(points, "points")
    scfg = cfg["stands_and_foliage"]
    pu, pv = world_to_stadium(pts[:, :2], frame)
    z = pts[:, 2]
    hL = float(frame["half_straight_m"])
    rc = capsule_radius(pu, pv, hL)

    # 1. Measured West Canopy / Grandstand observed structure (near station u in [-72, -44])
    wc_mask = (
        (pu >= float(scfg["west_canopy_u_min_m"]))
        & (pu <= float(scfg["west_canopy_u_max_m"]))
        & (np.abs(pv) <= float(scfg["west_canopy_v_abs_max_m"]))
        & (z >= float(scfg["west_canopy_z_min_m"]))
        & (z <= float(scfg["west_canopy_z_max_m"]))
    )
    wc_pts = pts[wc_mask]
    wc_v, wc_f = _voxel_skin_mesh(wc_pts, float(scfg["west_canopy_grid_m"]), min_count=3)

    # 2. Measured Perimeter Stands / Bleachers / Tree Canopy around the stadium outer ring
    pf_mask = (
        (~wc_mask)
        & (rc >= float(scfg["perimeter_outer_r_min_m"]))
        & (rc <= float(scfg["perimeter_outer_r_max_m"]))
        & (z >= float(scfg["perimeter_z_min_m"]))
        & (z <= float(scfg["perimeter_z_max_m"]))
    )
    pf_pts = pts[pf_mask]
    pf_v, pf_f = _voxel_skin_mesh(
        pf_pts,
        float(scfg["perimeter_voxel_m"]),
        min_count=int(scfg["perimeter_min_points_per_voxel"]),
    )

    layers = [
        MeshLayer(name="measured_west_canopy", provenance="MEASURED", vertices=wc_v, triangles=wc_f,
                  metadata={"source_points": int(len(wc_pts))}),
        MeshLayer(name="measured_perimeter_foliage_stands", provenance="MEASURED", vertices=pf_v, triangles=pf_f,
                  metadata={"source_points": int(len(pf_pts))}),
    ]

    # 3. Conservative West Grandstand Blind-Zone Envelope (explicitly FITTED_COMPLETION)
    wg = scfg["west_grandstand_completion"]
    wg_parts: list[tuple[np.ndarray, np.ndarray]] = []
    if wg.get("enabled", True):
        u_f = float(wg["u_front_m"])
        u_b = float(wg["u_back_m"])
        vh = float(wg["v_half_length_m"])
        n_steps = int(wg["step_count"])
        top_z = float(wg["step_top_z_m"])
        can_z = float(wg["canopy_z_m"])
        # Anchor canopy height to real observed west canopy roof if present
        if len(wc_pts) >= 200:
            high_wc = wc_pts[wc_pts[:, 2] >= 6.0, 2]
            if len(high_wc) >= 100:
                can_z = float(np.median(high_wc))

        yaw_rad = math.radians(float(frame["yaw_deg"]))
        du_step = (u_f - u_b) / n_steps
        dz_step = top_z / n_steps
        for k in range(n_steps):
            uk = u_f - (k + 0.5) * du_step
            hk = (k + 1) * dz_step
            xy_c = stadium_to_world(np.array([uk]), np.array([0.0]), frame)[0]
            wg_parts.append(_box_mesh(
                np.array([xy_c[0], xy_c[1], 0.5 * hk]),
                np.array([du_step + 0.05, 2.0 * vh, hk]),
                yaw_rad,
            ))
        # Cantilevered canopy roof slab & back wall
        u_can = 0.5 * (u_f + u_b)
        xy_can = stadium_to_world(np.array([u_can]), np.array([0.0]), frame)[0]
        wg_parts.append(_box_mesh(
            np.array([xy_can[0], xy_can[1], can_z]),
            np.array([abs(u_f - u_b) + 1.0, 2.0 * vh, float(wg["canopy_thickness_m"])]),
            yaw_rad,
        ))
        xy_back = stadium_to_world(np.array([u_b - 0.3]), np.array([0.0]), frame)[0]
        wg_parts.append(_box_mesh(
            np.array([xy_back[0], xy_back[1], 0.5 * can_z]),
            np.array([0.6, 2.0 * vh, can_z]),
            yaw_rad,
        ))
    wg_v, wg_f = merge_mesh_parts(wg_parts)
    layers.append(MeshLayer(
        name="completed_west_grandstand",
        provenance="FITTED_COMPLETION",
        vertices=wg_v,
        triangles=wg_f,
        metadata={"note": "CONSERVATIVE_ENVELOPE_BEHIND_STATION_UNOBSERVED"},
    ))
    return layers, {
        "west_canopy_measured_points": int(len(wc_pts)),
        "perimeter_foliage_measured_points": int(len(pf_pts)),
    }


def _ransac_vertical_plane(
    points: np.ndarray,
    threshold_m: float,
    iterations: int,
    seed: int,
) -> dict | None:
    """Deterministic 2D XY line RANSAC fitting a strictly vertical building facade (n_z = 0)."""
    n_pts = len(points)
    if n_pts < 20:
        return None
    xy = points[:, :2]
    rng = np.random.default_rng(seed)
    i0 = rng.integers(0, n_pts, size=iterations)
    i1 = rng.integers(0, n_pts, size=iterations)
    valid = i0 != i1
    i0, i1 = i0[valid], i1[valid]
    if len(i0) == 0:
        return None
    diff = xy[i1] - xy[i0]
    lens = np.linalg.norm(diff, axis=1)
    good = lens > 1.0
    i0, diff, lens = i0[good], diff[good], lens[good]
    if len(i0) == 0:
        return None
    normals2 = np.column_stack([-diff[:, 1] / lens, diff[:, 0] / lens])  # (K, 2)
    offsets = np.einsum("ij,ij->i", normals2, xy[i0])  # (K,)

    best_cnt = -1
    best_k = -1
    # Vectorized chunked float32 scoring for vertical-plane RANSAC
    xy32 = xy.astype(np.float32, copy=False)
    n32 = normals2.astype(np.float32, copy=False)
    off32 = offsets.astype(np.float32, copy=False)
    thr32 = np.float32(threshold_m)
    for st in range(0, len(n32), 64):
        en = min(len(n32), st + 64)
        dist_blk = np.abs(n32[st:en] @ xy32.T - off32[st:en, None])
        cnts = np.count_nonzero(dist_blk <= thr32, axis=1)
        loc_i = int(np.argmax(cnts))
        loc_c = int(cnts[loc_i])
        if loc_c > best_cnt:
            best_cnt = loc_c
            best_k = st + loc_i
    best_mask = (np.abs(xy @ normals2[best_k] - offsets[best_k]) <= threshold_m) if best_k >= 0 else None
    if best_mask is None or int(best_mask.sum()) < 20:
        return None

    # SVD refine inlier XY line
    inl_xy = xy[best_mask]
    mu = inl_xy.mean(axis=0)
    _, _, vt = np.linalg.svd(inl_xy - mu, full_matrices=False)
    n2 = vt[-1]
    n2 /= np.linalg.norm(n2)
    # Orient normal toward station origin (0, 0)
    if float(n2 @ mu) > 0:
        n2 = -n2
    dist_ref = np.abs((xy - mu) @ n2)
    mask_ref = dist_ref <= threshold_m
    if int(mask_ref.sum()) < 20:
        return None
    inl_pts = points[mask_ref]
    tangent = np.array([-n2[1], n2[0], 0.0], dtype=np.float64)
    normal3 = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
    return {
        "centroid": inl_pts.mean(axis=0),
        "normal": normal3,
        "tangent": tangent,
        "mask": mask_ref,
        "residual_p50_m": float(np.median(dist_ref[mask_ref])),
        "residual_p95_m": float(np.percentile(dist_ref[mask_ref], 95)),
    }


def _raster_plane_patch_mesh(
    inliers: np.ndarray,
    centroid: np.ndarray,
    normal: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    cell_m: float,
    thickness_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Mesh ONLY the cells of a plane patch supported by real inlier points (retaining gaps/windows)."""
    rel = inliers - centroid
    u = rel @ u_axis
    v = rel @ v_axis
    cu = np.floor(u / cell_m).astype(np.int64)
    cv = np.floor(v / cell_m).astype(np.int64)
    cells = np.unique(np.column_stack([cu, cv]), axis=0)
    if len(cells) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), 0

    offsets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.int64)
    uv_grid, inv = np.unique((cells[:, None, :] + offsets[None, :, :]).reshape(-1, 2), axis=0, return_inverse=True)
    uv_m = uv_grid.astype(np.float64) * cell_m
    front = centroid[None, :] + uv_m[:, 0:1] * u_axis[None, :] + uv_m[:, 1:2] * v_axis[None, :]
    q = inv.reshape(-1, 4).astype(np.uint32)
    f_tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])

    if thickness_m > 0:
        back = front - thickness_m * normal[None, :]
        n_v = len(front)
        b_tris = np.vstack([q[:, [0, 2, 1]], q[:, [0, 3, 2]]]) + np.uint32(n_v)
        verts = np.vstack([front, back]).astype(np.float32)
        tris = np.vstack([f_tris, b_tris]).astype(np.uint32)
    else:
        verts = front.astype(np.float32)
        tris = f_tris
    return verts, tris, int(len(cells))


def build_facade_meshes(points: np.ndarray, cfg: dict, frame: dict | None = None) -> tuple[MeshLayer, list[dict]]:
    """Extract multi-plane measured exterior building facades and horizontal roof patches."""
    pts = _as_finite_xyz(points, "points")
    fcfg = cfg["facades"]
    r_h = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    bmask = (
        (r_h >= float(fcfg["min_range_m"]))
        & (r_h <= float(fcfg["max_range_m"]))
        & (z >= float(fcfg["z_min_m"]))
        & (z <= float(fcfg["z_max_m"]))
    )
    excl_r = float(fcfg.get("exclude_stadium_radius_m", 0.0))
    if frame is not None and excl_r > 0:
        pu, pv = world_to_stadium(pts[:, :2], frame)
        rc = capsule_radius(pu, pv, float(frame["half_straight_m"]))
        bmask &= rc > excl_r
    bpts = pts[bmask]
    if len(bpts) < int(fcfg["min_cluster_voxels"]):
        return MeshLayer(name="measured_building_facades", provenance="MEASURED",
                         vertices=np.zeros((0, 3), dtype=np.float32), triangles=np.zeros((0, 3), dtype=np.uint32)), []

    sel, _, _ = voxel_downsample(bpts, float(fcfg["cluster_voxel_m"]))
    bp = bpts[sel]
    pairs = cKDTree(bp).query_pairs(float(fcfg["cluster_radius_m"]), output_type="ndarray")
    if len(pairs) == 0:
        return MeshLayer(name="measured_building_facades", provenance="MEASURED",
                         vertices=np.zeros((0, 3), dtype=np.float32), triangles=np.zeros((0, 3), dtype=np.uint32)), []
    adj = csr_matrix(
        (np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
        shape=(len(bp), len(bp)),
    )
    _, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels)
    order = np.argsort(-counts)

    parts: list[tuple[np.ndarray, np.ndarray]] = []
    patches_meta: list[dict] = []
    cell_m = float(fcfg["raster_cell_m"])
    min_cells = int(fcfg["min_supported_cells"])
    min_inl = int(fcfg["min_plane_inliers"])
    thresh = float(fcfg["ransac_threshold_m"])
    iters = int(fcfg["ransac_iterations"])
    thick = float(fcfg["slab_thickness_m"])
    seed_base = int(fcfg["seed"])

    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    checked = 0
    for cid in order:
        if counts[cid] < int(fcfg["min_cluster_voxels"]) or checked >= int(fcfg["max_clusters"]):
            break
        checked += 1
        rem = bp[labels == cid]

        # 1. Extract vertical facades via strict 2D vertical-plane RANSAC
        for pidx in range(int(fcfg["max_planes_per_cluster"])):
            if len(rem) < min_inl:
                break
            fit = _ransac_vertical_plane(rem, thresh, iters, seed_base + int(cid) * 17 + pidx)
            if fit is None or int(fit["mask"].sum()) < min_inl:
                break
            inl = rem[fit["mask"]]
            v_p, f_p, n_cells = _raster_plane_patch_mesh(
                inl, fit["centroid"], fit["normal"], fit["tangent"], z_axis, cell_m, thick,
            )
            if n_cells >= min_cells:
                parts.append((v_p, f_p))
                patches_meta.append({
                    "patch_id": f"facade_{len(patches_meta) + 1:02d}",
                    "kind": "VERTICAL_FACADE",
                    "supported_cells": n_cells,
                    "area_m2": round(n_cells * cell_m * cell_m, 1),
                    "inlier_voxels": int(len(inl)),
                    "residual_p50_m": round(fit["residual_p50_m"], 3),
                    "residual_p95_m": round(fit["residual_p95_m"], 3),
                    "range_median_m": round(float(np.median(np.hypot(inl[:, 0], inl[:, 1]))), 1),
                    "z_range_m": [round(float(inl[:, 2].min()), 1), round(float(inl[:, 2].max()), 1)],
                    "centroid_m": [round(float(x), 1) for x in fit["centroid"]],
                })
            rem = rem[~fit["mask"]]

        # 2. Check if remaining points in cluster form a clean observed roof slab
        if len(rem) >= min_inl:
            try:
                rfit = ransac_plane(rem, threshold_m=thresh, iterations=iters, seed=seed_base + int(cid) * 31)
            except ValueError:
                rfit = None
            if rfit is not None and int(rfit["mask"].sum()) >= min_inl:
                n3 = np.asarray(rfit["normal"], dtype=np.float64)
                if abs(n3[2]) >= float(fcfg["min_roof_nz"]):
                    if n3[2] < 0:
                        n3 = -n3
                    inl = rem[rfit["mask"]]
                    u_ax = np.array([1.0, 0.0, 0.0]) - n3[0] * n3
                    u_ax /= np.linalg.norm(u_ax)
                    v_ax = np.cross(n3, u_ax)
                    v_p, f_p, n_cells = _raster_plane_patch_mesh(
                        inl, np.asarray(rfit["centroid"], dtype=np.float64), n3, u_ax, v_ax, cell_m, thick,
                    )
                    if n_cells >= min_cells:
                        parts.append((v_p, f_p))
                        dist_r = np.abs((inl - np.asarray(rfit["centroid"])) @ n3)
                        patches_meta.append({
                            "patch_id": f"roof_{len(patches_meta) + 1:02d}",
                            "kind": "HORIZONTAL_ROOF",
                            "supported_cells": n_cells,
                            "area_m2": round(n_cells * cell_m * cell_m, 1),
                            "inlier_voxels": int(len(inl)),
                            "residual_p50_m": round(float(np.median(dist_r)), 3),
                            "residual_p95_m": round(float(np.percentile(dist_r, 95)), 3),
                            "range_median_m": round(float(np.median(np.hypot(inl[:, 0], inl[:, 1]))), 1),
                            "z_range_m": [round(float(inl[:, 2].min()), 1), round(float(inl[:, 2].max()), 1)],
                            "centroid_m": [round(float(x), 1) for x in rfit["centroid"]],
                        })

    verts, tris = merge_mesh_parts(parts)
    layer = MeshLayer(
        name="measured_building_facades",
        provenance="MEASURED",
        vertices=verts,
        triangles=tris,
        metadata={
            "patch_count": len(patches_meta),
            "total_area_m2": round(sum(p["area_m2"] for p in patches_meta), 1),
        },
    )
    return layer, patches_meta


def evaluate_mesh_against_cloud(
    points: np.ndarray,
    layers: list[MeshLayer],
    frame: dict,
    cfg: dict,
) -> dict:
    """Audit internal geometric fit of measured mesh layers against source point cloud."""
    pts = _as_finite_xyz(points, "points")
    ecfg = cfg["evaluation"]
    max_s = int(ecfg["max_sample_points_per_group"])
    layer_map = {ly.name: ly for ly in layers}

    def _dist_stats(sample_pts: np.ndarray, mesh_layers: list[MeshLayer], gate_m: float) -> dict:
        if len(sample_pts) == 0:
            return {"status": "NO_POINTS", "sample_points": 0}
        v_list = []
        for ly in mesh_layers:
            if len(ly.triangles) > 0:
                v = ly.vertices.astype(np.float64)
                f = ly.triangles
                # Sample both vertices and triangle centroids for accurate surface proxy
                v_list.append(v)
                v_list.append((v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0)
        if not v_list:
            return {"status": "EMPTY_MESH", "sample_points": int(len(sample_pts))}
        surf = np.vstack(v_list)
        if len(sample_pts) > max_s:
            idx = np.linspace(0, len(sample_pts) - 1, max_s, dtype=np.int64)
            sample_pts = sample_pts[idx]
        d, _ = cKDTree(surf).query(sample_pts)
        return {
            "status": "EVALUATED",
            "sample_points": int(len(sample_pts)),
            "p50_m": round(float(np.median(d)), 4),
            "p95_m": round(float(np.percentile(d, 95)), 4),
            "within_gate_fraction": round(float((d <= gate_m).mean()), 4),
            "gate_m": gate_m,
        }

    pu, pv = world_to_stadium(pts[:, :2], frame)
    rc = capsule_radius(pu, pv, float(frame["half_straight_m"]))
    z = pts[:, 2]

    # Ground points inside stadium oval
    g_mask = (rc <= float(frame["track_outer_radius_m"])) & (z >= -0.35) & (z <= 0.35)
    ground_res = _dist_stats(
        pts[g_mask],
        [layer_map["measured_ground_infield"], layer_map["measured_ground_track"]],
        float(ecfg["ground_residual_gate_m"]),
    )

    # Measured ground Z-only residual (more exact vertical check than nearest vertex)
    z_only_ground = {"status": "NO_POINTS"}
    if g_mask.any():
        gp = pts[g_mask]
        if len(gp) > max_s:
            gp = gp[np.linspace(0, len(gp) - 1, max_s, dtype=np.int64)]
        gv = np.vstack([
            layer_map["measured_ground_infield"].vertices,
            layer_map["measured_ground_track"].vertices,
        ]).astype(np.float64)
        if len(gv):
            _, nn = cKDTree(gv[:, :2]).query(gp[:, :2])
            dz = np.abs(gp[:, 2] - gv[nn, 2])
            z_only_ground = {
                "status": "EVALUATED",
                "sample_points": int(len(gp)),
                "p50_m": round(float(np.median(dz)), 4),
                "p95_m": round(float(np.percentile(dz, 95)), 4),
                "within_0_15m": round(float((dz <= 0.15).mean()), 4),
            }

    # Fence residual check on perimeter points matched within 1.5 m of the measured fence ribbon
    fence_ly = layer_map["measured_perimeter_fence"]
    fence_mask = (
        (z >= 0.50) & (z <= 2.10)
        & (rc >= float(frame["track_outer_radius_m"]) - 1.5)
        & (rc <= float(frame["east_apron_u_max_m"]) + 1.5)
    )
    fence_pts = pts[fence_mask]
    fence_res = {"status": "EMPTY_MESH"}
    if len(fence_ly.triangles) > 0 and len(fence_pts) > 0:
        fv = fence_ly.vertices.astype(np.float64)
        ff = fence_ly.triangles
        fsurf = np.vstack([fv, (fv[ff[:, 0]] + fv[ff[:, 1]] + fv[ff[:, 2]]) / 3.0])
        fsub = fence_pts[np.linspace(0, len(fence_pts) - 1, min(len(fence_pts), max_s), dtype=np.int64)]
        fd_all, _ = cKDTree(fsurf).query(fsub)
        fnear = fd_all[fd_all <= 1.5]
        if len(fnear) > 0:
            fence_res = {
                "status": "EVALUATED",
                "sample_points": int(len(fnear)),
                "matched_fraction_of_ring": round(float(len(fnear) / len(fsub)), 4),
                "p50_m": round(float(np.median(fnear)), 4),
                "p95_m": round(float(np.percentile(fnear, 95)), 4),
                "within_gate_fraction": round(float((fnear <= float(ecfg["fence_residual_gate_m"])).mean()), 4),
                "gate_m": float(ecfg["fence_residual_gate_m"]),
            }

    # Facade residual check on points within 1.0 m of extracted facade surfaces
    facade_ly = layer_map["measured_building_facades"]
    r_h = np.hypot(pts[:, 0], pts[:, 1])
    bldg_pts = pts[(r_h >= float(cfg["facades"]["min_range_m"])) & (z >= float(cfg["facades"]["z_min_m"]))]
    facade_res = {"status": "EMPTY_MESH"}
    if len(facade_ly.triangles) > 0 and len(bldg_pts) > 0:
        fv = facade_ly.vertices.astype(np.float64)
        ff = facade_ly.triangles
        surf = np.vstack([fv, (fv[ff[:, 0]] + fv[ff[:, 1]] + fv[ff[:, 2]]) / 3.0])
        sub = bldg_pts[np.linspace(0, len(bldg_pts) - 1, min(len(bldg_pts), max_s), dtype=np.int64)]
        d_all, _ = cKDTree(surf).query(sub)
        near = d_all[d_all <= 1.2]
        if len(near) > 0:
            facade_res = {
                "status": "EVALUATED",
                "matched_points_within_1_2m": int(len(near)),
                "matched_fraction_of_far_tall": round(float(len(near) / len(sub)), 4),
                "p50_m": round(float(np.median(near)), 4),
                "p95_m": round(float(np.percentile(near, 95)), 4),
                "within_gate_fraction": round(float((near <= float(ecfg["facade_residual_gate_m"])).mean()), 4),
                "gate_m": float(ecfg["facade_residual_gate_m"]),
            }

    return {
        "kind": "INTERNAL_CLOUD_TO_MESH_CONSISTENCY",
        "absolute_accuracy": "NOT_EVALUATED",
        "stadium_ground_vertical_residual": z_only_ground,
        "stadium_ground_3d_proxy": ground_res,
        "perimeter_fence_proxy": fence_res,
        "building_facades_matched_proxy": facade_res,
    }


def build_playground_model(
    points: np.ndarray,
    cfg: dict | None = None,
) -> tuple[list[MeshLayer], dict]:
    """End-to-end Scheme A playground 3D mesh reconstruction (MEASURED + FITTED_COMPLETION)."""
    pts = _as_finite_xyz(points, "points")
    if cfg is None:
        cfg, cfg_hash = load_config()
    else:
        cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

    frame = fit_stadium_frame(pts, cfg)
    ground_layers, ground_info = build_ground_and_completion_meshes(pts, frame, cfg)
    goal_layers, goal_records = build_goal_meshes(pts, frame, ground_info, cfg)
    fence_layers, fence_info = build_perimeter_fence_meshes(pts, frame, ground_info, cfg)
    stand_layers, stand_info = build_stands_and_foliage_meshes(pts, frame, cfg)
    facade_layer, facade_patches = build_facade_meshes(pts, cfg, frame=frame)

    all_layers = ground_layers + goal_layers + fence_layers + stand_layers + [facade_layer]
    # Preserve clean semantic order: all MEASURED first, then FITTED_COMPLETION
    measured_layers = [ly for ly in all_layers if ly.provenance == "MEASURED"]
    completed_layers = [ly for ly in all_layers if ly.provenance == "FITTED_COMPLETION"]
    ordered_layers = measured_layers + completed_layers

    eval_summary = evaluate_mesh_against_cloud(pts, ordered_layers, frame, cfg)

    layer_stats = []
    for ly in ordered_layers:
        mat = cfg["materials"].get(ly.name, {})
        layer_stats.append({
            "name": ly.name,
            "label": mat.get("label", ly.name),
            "provenance": ly.provenance,
            "vertices": int(len(ly.vertices)),
            "triangles": int(len(ly.triangles)),
            "metadata": ly.metadata,
        })

    # Strip numpy grid from serializable ground summary
    ground_public = {k: v for k, v in ground_info.items() if k != "z_sampler_grid"}
    summary = {
        "schema": cfg.get("schema", "na70-playground-mesh-model-v1"),
        "status": cfg.get("status", "REAL_PCAP_MESH_WITH_EXPLICIT_COMPLETION"),
        "config_version": cfg["config_version"],
        "config_sha256": cfg_hash,
        "source_points": int(len(pts)),
        "stadium_frame": frame,
        "ground_coverage": ground_public,
        "goals": goal_records,
        "perimeter_fence": fence_info,
        "stands_and_foliage": stand_info,
        "building_facades": {
            "patch_count": len(facade_patches),
            "total_area_m2": round(sum(p["area_m2"] for p in facade_patches), 1),
            "patches": facade_patches,
        },
        "layers": layer_stats,
        "totals": {
            "measured_vertices": int(sum(len(ly.vertices) for ly in measured_layers)),
            "measured_triangles": int(sum(len(ly.triangles) for ly in measured_layers)),
            "completed_vertices": int(sum(len(ly.vertices) for ly in completed_layers)),
            "completed_triangles": int(sum(len(ly.triangles) for ly in completed_layers)),
            "total_vertices": int(sum(len(ly.vertices) for ly in ordered_layers)),
            "total_triangles": int(sum(len(ly.triangles) for ly in ordered_layers)),
        },
        "evaluation": eval_summary,
        "claims": {
            "absolute_accuracy": "NOT_EVALUATED",
            "hardware_time_sync": "NOT_EVALUATED",
            "frozen_calibration": "NOT_EVALUATED",
            "completion_separated_from_measured": True,
            "synthetic_data": False,
        },
        "limitations": list(LIMITATIONS),
    }
    return ordered_layers, summary


def write_obj_with_mtl(
    obj_path: Path,
    layers: list[MeshLayer],
    materials: dict,
    *,
    comment: str = "NA70 playground 3D mesh (Z-up meters; MEASURED and FITTED_COMPLETION strictly separated)",
) -> dict:
    """Export Wavefront OBJ + companion MTL with named groups per provenance layer."""
    obj_path = Path(obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")

    mtl_lines = [f"# {comment}"]
    for ly in layers:
        if len(ly.triangles) == 0:
            continue
        mat = materials.get(ly.name, {"rgba": [0.7, 0.7, 0.7, 1.0]})
        r, g, b = mat["rgba"][:3]
        a = mat["rgba"][3] if len(mat["rgba"]) > 3 else 1.0
        mtl_lines.extend([
            f"newmtl {ly.name}",
            f"Ka {r * 0.25:.4f} {g * 0.25:.4f} {b * 0.25:.4f}",
            f"Kd {r:.4f} {g:.4f} {b:.4f}",
            "Ks 0.0800 0.0800 0.0800",
            "Ns 24.0000",
            f"d {a:.4f}",
            "illum 2",
            "",
        ])
    mtl_path.write_text("\n".join(mtl_lines), encoding="ascii")

    v_offset = 1
    total_v = 0
    total_f = 0
    with obj_path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write(f"# {comment}\n")
        fh.write(f"mtllib {mtl_path.name}\n")
        for ly in layers:
            if len(ly.triangles) == 0:
                continue
            fh.write(f"\n# provenance={ly.provenance}\n")
            fh.write(f"o {ly.name}\n")
            fh.write(f"g {ly.name}\n")
            fh.write(f"usemtl {ly.name}\n")
            v = ly.vertices
            n = ly.normals
            f = ly.triangles + np.uint32(v_offset)
            # Vectorized chunked formatting for speed
            fh.writelines(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in v)
            fh.writelines(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n" for nx, ny, nz in n)
            fh.writelines(f"f {a}//{a} {b}//{b} {c}//{c}\n" for a, b, c in f)
            v_offset += len(v)
            total_v += len(v)
            total_f += len(f)

    return {
        "obj_path": str(obj_path),
        "mtl_path": str(mtl_path),
        "vertices": total_v,
        "triangles": total_f,
        "obj_bytes": obj_path.stat().st_size,
    }


def write_glb(
    glb_path: Path,
    layers: list[MeshLayer],
    materials: dict,
    *,
    y_up_gltf: bool = True,
    extras: dict | None = None,
) -> dict:
    """Write a spec-compliant glTF 2.0 binary (.glb) with named nodes & PBR materials.

    When ``y_up_gltf=True`` (glTF 2.0 standard), converts right-handed Z-up LiDAR
    coordinates ``(x, y, z)`` into glTF right-handed Y-up ``(x, z, -y)`` so the
    model opens upright in Blender, Unity, Three.js, and Windows 3D Viewer.
    """
    glb_path = Path(glb_path)
    glb_path.parent.mkdir(parents=True, exist_ok=True)

    active = [ly for ly in layers if len(ly.triangles) > 0]
    bin_chunks: list[bytes] = []
    byte_offset = 0
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    gltf_materials: list[dict] = []
    gltf_meshes: list[dict] = []
    gltf_nodes: list[dict] = []

    def _append_bin(raw: bytes, target: int) -> int:
        nonlocal byte_offset
        # 4-byte align per glTF 2.0 spec
        pad = (-len(raw)) % 4
        if pad:
            raw = raw + b"\x00" * pad
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw) - pad,
            "target": target,
        })
        bin_chunks.append(raw)
        byte_offset += len(raw)
        return bv_idx

    total_v = 0
    total_f = 0
    for idx, ly in enumerate(active):
        v = ly.vertices.astype(np.float32, copy=True)
        n = ly.normals.astype(np.float32, copy=True)
        if y_up_gltf:
            v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]]).astype("<f4", copy=False)
            n = np.column_stack([n[:, 0], n[:, 2], -n[:, 1]]).astype("<f4", copy=False)
        else:
            v = np.ascontiguousarray(v, dtype="<f4")
            n = np.ascontiguousarray(n, dtype="<f4")
        f = np.ascontiguousarray(ly.triangles.reshape(-1), dtype="<u4")

        bv_pos = _append_bin(v.tobytes(), 34962)  # ARRAY_BUFFER
        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,  # FLOAT
            "count": int(len(v)),
            "type": "VEC3",
            "min": [float(x) for x in v.min(axis=0)],
            "max": [float(x) for x in v.max(axis=0)],
        })

        bv_nrm = _append_bin(n.tobytes(), 34962)
        acc_nrm = len(accessors)
        accessors.append({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": int(len(n)),
            "type": "VEC3",
        })

        bv_idx = _append_bin(f.tobytes(), 34963)  # ELEMENT_ARRAY_BUFFER
        acc_idx = len(accessors)
        accessors.append({
            "bufferView": bv_idx,
            "componentType": 5125,  # UNSIGNED_INT
            "count": int(len(f)),
            "type": "SCALAR",
            "min": [int(f.min())],
            "max": [int(f.max())],
        })

        mat_cfg = materials.get(ly.name, {"rgba": [0.7, 0.7, 0.7, 1.0], "roughness": 0.8, "metallic": 0.0})
        rgba = [float(c) for c in mat_cfg.get("rgba", [0.7, 0.7, 0.7, 1.0])]
        if len(rgba) == 3:
            rgba.append(1.0)
        gltf_materials.append({
            "name": ly.name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": rgba,
                "metallicFactor": float(mat_cfg.get("metallic", 0.0)),
                "roughnessFactor": float(mat_cfg.get("roughness", 0.85)),
            },
            "extras": {"provenance": ly.provenance, "label": mat_cfg.get("label", ly.name)},
        })

        gltf_meshes.append({
            "name": ly.name,
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm},
                "indices": acc_idx,
                "material": idx,
                "mode": 4,  # TRIANGLES
            }],
            "extras": {"provenance": ly.provenance, **ly.metadata},
        })
        gltf_nodes.append({
            "name": ly.name,
            "mesh": idx,
            "extras": {"provenance": ly.provenance},
        })
        total_v += len(v)
        total_f += len(ly.triangles)

    bin_blob = b"".join(bin_chunks)
    gltf_doc = {
        "asset": {
            "version": "2.0",
            "generator": "na70_core.playground_mesh (na70-playground-mesh-v1)",
            "extras": {
                "coordinate_transform": "glTF_Y_up=(lidar_X, lidar_Z, -lidar_Y)" if y_up_gltf else "native_Z_up",
                "absolute_accuracy": "NOT_EVALUATED",
                **(extras or {}),
            },
        },
        "scene": 0,
        "scenes": [{"name": "NA70_Playground", "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}] if bin_blob else [],
    }
    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    bin_pad = (-len(bin_blob)) % 4
    if bin_pad:
        bin_blob += b"\x00" * bin_pad

    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_blob) if bin_blob else 0)
    with glb_path.open("wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total_len))
        fh.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        fh.write(json_bytes)
        if bin_blob:
            fh.write(struct.pack("<I4s", len(bin_blob), b"BIN\x00"))
            fh.write(bin_blob)

    return {
        "glb_path": str(glb_path),
        "nodes": len(gltf_nodes),
        "vertices": total_v,
        "triangles": total_f,
        "glb_bytes": glb_path.stat().st_size,
        "y_up_gltf": y_up_gltf,
    }


def read_glb_summary(glb_path: Path) -> dict:
    """Parse a GLB header + JSON chunk to verify structural integrity and node/triangle counts."""
    raw = Path(glb_path).read_bytes()
    if len(raw) < 20:
        raise ValueError("GLB file too short")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total_len != len(raw):
        raise ValueError(f"invalid GLB header: magic={magic!r}, version={version}, len={total_len}/{len(raw)}")
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    if jtype != b"JSON":
        raise ValueError("first GLB chunk is not JSON")
    doc = json.loads(raw[20:20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    bin_len = 0
    if bin_off + 8 <= len(raw):
        blen, btype = struct.unpack_from("<I4s", raw, bin_off)
        if btype != b"BIN\x00":
            raise ValueError("second GLB chunk is not BIN")
        bin_len = blen
        if bin_off + 8 + blen != len(raw):
            raise ValueError("GLB BIN chunk length mismatch")
    total_tris = 0
    total_verts = 0
    node_names = []
    for m in doc.get("meshes", []):
        node_names.append(m["name"])
        for prim in m["primitives"]:
            total_verts += int(doc["accessors"][prim["attributes"]["POSITION"]]["count"])
            total_tris += int(doc["accessors"][prim["indices"]]["count"]) // 3
    return {
        "version": version,
        "bytes": len(raw),
        "bin_bytes": bin_len,
        "nodes": node_names,
        "vertices": total_verts,
        "triangles": total_tris,
    }
