"""Fixed-origin step-scan experiment; no odometry or calibrated SLAM claim.

Uses the sole PCAP decoder and the existing turntable residual refinement.
Source references survive voxel selection. Ground leveling, fixed origin and
IMU yaw sign remain explicit hypotheses in this exploratory reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT / "packages/na70_core")]
from backend import decoder
from backend.turntable import constrained_refinement
from na70_core.scene import voxel_downsample


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def dwells(t, q, cfg):
    """Coarse quaternion speed rejects turns; margins reject settling edges."""
    t, q = np.asarray(t), np.asarray(q)
    if t.ndim != 1 or q.shape != (len(t), 4) or len(t) < 2:
        raise ValueError("expected time vector and wxyz quaternion array")
    if not np.isfinite(t).all() or not np.isfinite(q).all() or np.any(np.diff(t) < 0):
        raise ValueError("invalid or backwards IMU timeline")
    if np.any(np.linalg.norm(q, axis=1) == 0):
        raise ValueError("zero quaternion")
    bins = np.floor((t-t[0])/cfg["bin_s"]).astype(int)
    unique = np.unique(bins)
    means = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    poses = Rotation.concatenate([means[bins == b].mean() for b in unique])
    centers = np.array([np.median(t[bins == b]) for b in unique])
    speed = (poses[:-1].inv()*poses[1:]).magnitude()*180/np.pi/np.diff(centers)
    moving = np.zeros(len(unique), dtype=bool)
    moving[:-1] |= speed > cfg["motion_deg_s"]
    moving[1:] |= speed > cfg["motion_deg_s"]
    moving[1:] |= np.diff(unique) != 1
    moving[:-1] |= np.diff(unique) != 1
    edges = np.diff(np.r_[False, ~moving, False].astype(int))
    result = []
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        lo = max(t[0], t[0]+unique[start]*cfg["bin_s"]) + cfg["settle_margin_s"]
        hi = min(t[-1], t[0]+(unique[end-1]+1)*cfg["bin_s"]) - cfg["settle_margin_s"]
        if hi-lo < cfg["min_dwell_s"]:
            continue
        mask = (t >= lo) & (t <= hi)
        mean = means[mask].mean()
        yaw = mean.as_euler("ZYX", degrees=True)[0]
        spread = (mean.inv()*means[mask]).magnitude()*180/np.pi
        result.append(dict(start_unix=float(lo), end_unix=float(hi),
                           start_s=float(lo-t[0]), end_s=float(hi-t[0]),
                           yaw_deg=float(yaw), quaternion_wxyz=mean.as_quat()[[3, 0, 1, 2]].tolist(),
                           attitude_spread_p95_deg=float(np.quantile(spread, .95))))
    return result


def prepare(root, output, cfg):
    import open3d as o3d
    output.mkdir(parents=True, exist_ok=False)
    sessions, submaps = [], []
    for session_index, directory in enumerate(sorted(root.iterdir())):
        if not (directory / "imu_frames.jsonl").is_file():
            continue
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        checks = {item["path"]: digest(directory/item["path"]) == item["sha256"]
                  for item in manifest["files"]}
        if not all(checks.values()):
            raise ValueError(f"source hash mismatch: {directory}")
        rows = [json.loads(line) for line in (directory / "imu_frames.jsonl").read_text().splitlines()]
        if len(set(row["segment"] for row in rows)) != 1:
            raise ValueError("IMU reconnect segments need separate treatment")
        times = np.array([r["t_unix"] for r in rows])
        quats = np.array([r["quaternion"] for r in rows])
        segments = dwells(times, quats, cfg)
        pcap = directory / "raw/lidar.pcap"
        scan = decoder.scan_pcap(pcap)
        session = dict(session=directory.name, directory=str(directory.resolve()),
                       pcap_sha256=digest(pcap), imu_sha256=digest(directory/"imu_frames.jsonl"),
                       manifest_hashes_verified=checks, frames=len(scan.frames),
                       valid_packets=scan.valid_packets, invalid_packets=scan.invalid_packets,
                       duration_s=scan.duration, imu_frames=len(rows),
                       yaw_first_deg=rows[0]["euler"][2], yaw_last_deg=rows[-1]["euler"][2],
                       segments=segments)
        sessions.append(session)
        with pcap.open("rb") as f:
            for segment in segments:
                chunks, refs, frame_times, raw_count = [], [], [], 0
                for frame in scan.frames:
                    if frame["capture_time"] < segment["start_unix"] or frame["end_time"] > segment["end_unix"]:
                        continue
                    points = decoder.decode_frame(pcap, frame, source=f)
                    ranges = np.linalg.norm(points[:, :3], axis=1)
                    valid = np.flatnonzero(np.isfinite(points).all(axis=1) & (ranges >= cfg["min_range_m"]) & (ranges <= cfg["max_range_m"]))
                    raw_count += len(valid)
                    select, _, _ = voxel_downsample(points[valid, :3], cfg["voxel_m"])
                    valid = valid[select]
                    chunks.append(points[valid])
                    refs.append(np.column_stack((np.full(len(valid), session_index), np.full(len(valid), frame["index"]), valid)))
                    frame_times.append(np.full(len(valid), frame["capture_time"]))
                if not chunks:
                    continue
                points = np.concatenate(chunks)
                refs = np.concatenate(refs).astype(np.int32)
                frame_times = np.concatenate(frame_times)
                select, _, _ = voxel_downsample(points[:, :3], cfg["voxel_m"])
                points, refs, frame_times = points[select], refs[select], frame_times[select]
                identifier = f"s{len(submaps):02d}"
                np.savez_compressed(output/f"{identifier}.npz", points=points, refs=refs, times=frame_times)
                plane_select, _, _ = voxel_downsample(points[:, :3], cfg["plane_voxel_m"])
                cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[plane_select, :3]))
                o3d.utility.random.seed(cfg["seed"])
                plane, inliers = cloud.segment_plane(cfg["plane_distance_m"], 3, cfg["plane_iterations"])
                plane = np.asarray(plane)
                if plane[2] < 0:
                    plane = -plane
                item = dict(id=identifier, session=directory.name, session_index=session_index,
                            **segment, points=len(points), raw_valid_points=raw_count,
                            dominant_plane=plane.tolist(), plane_inlier_fraction=len(inliers)/len(plane_select))
                submaps.append(item)
                print(json.dumps(item), flush=True)
    save_json(output/"inputs.json", sessions)
    save_json(output/"submaps.json", submaps)
    save_json(output/"config.yaml.json", cfg)
    return sessions, submaps


def leveling(normal):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    axis = np.cross(normal, [0, 0, 1])
    length = np.linalg.norm(axis)
    if length < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(axis/length*np.arctan2(length, normal[2])).as_matrix()


def write_ply(path, points, refs, groups):
    records = np.empty(len(points), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),
        ('intensity','u1'),('session','<i4'),('frame','<i4'),('point','<i4'),('dwell','<i4')])
    for j, name in enumerate(('x','y','z','intensity')):
        records[name] = points[:, j]
    for j, name in enumerate(('session','frame','point')):
        records[name] = refs[:, j]
    records['dwell'] = groups
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\n'+f'element vertex {len(points)}\n'+
            'property float x\nproperty float y\nproperty float z\nproperty uchar intensity\n'+
            'property int session\nproperty int frame\nproperty int point\nproperty int dwell\nend_header\n').encode())
        f.write(records.tobytes())


def previews(output, variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')
    for name, points in variants.items():
        xyz = points[:, :3]
        select = np.linspace(0, len(xyz)-1, min(len(xyz), 500000), dtype=int)
        xyz = xyz[select]
        lo, hi = np.quantile(xyz[:, :2], [.005, .995], axis=0)
        fig, ax = plt.subplots(figsize=(14, 12), facecolor='#06121c')
        ax.set_facecolor('#06121c')
        im = ax.scatter(xyz[:, 0], xyz[:, 1], c=xyz[:, 2], vmin=-2.5, vmax=45,
                        cmap='turbo', s=.18, linewidths=0, rasterized=True)
        ax.set(xlim=(lo[0]-5, hi[0]+5), ylim=(lo[1]-5, hi[1]+5), xlabel='X (m)', ylabel='Y (m)',
               title=f'{name} | fixed-origin reconstruction | {len(points):,} measured points')
        ax.set_aspect('equal'); ax.grid(alpha=.15)
        fig.colorbar(im, ax=ax, label='Z relative to LiDAR origin (m)', shrink=.75)
        fig.savefig(output/f'{name}_top.png', dpi=150, bbox_inches='tight'); plt.close(fig)
        # Orthographic projection leaves depth sorting explicit and avoids
        # mplot3d sorting overhead at the same point count.
        a = np.deg2rad(90); elev = np.deg2rad(55)
        u = xyz[:, 0]*np.cos(a)-xyz[:, 1]*np.sin(a)
        v = (xyz[:, 0]*np.sin(a)+xyz[:, 1]*np.cos(a))*np.sin(elev)+xyz[:, 2]*np.cos(elev)
        depth = -(xyz[:, 0]*np.sin(a)+xyz[:, 1]*np.cos(a))*np.cos(elev)+xyz[:, 2]*np.sin(elev)
        order = np.argsort(depth)
        fig, ax = plt.subplots(figsize=(15, 10), facecolor='#06121c')
        ax.set_facecolor('#06121c')
        ax.scatter(u[order], v[order], c=xyz[order, 2], vmin=-2.5, vmax=45, cmap='turbo', s=.16, linewidths=0)
        ax.set_aspect('equal'); ax.grid(alpha=.12)
        ax.set_title(f'{name} | height colour | exploratory, accuracy not evaluated')
        ax.set_xlabel('Projected distance (m)'); ax.set_ylabel('Projected distance (m)')
        fig.savefig(output/f'{name}_oblique.png', dpi=150, bbox_inches='tight'); plt.close(fig)


def assemble(root, output, cfg):
    sessions = json.loads((output/'inputs.json').read_text())
    submaps = json.loads((output/'submaps.json').read_text())
    reference_yaw = submaps[0]['yaw_deg']
    leveled, refs, groups, times, poses = [], [], [], [], []
    for i, item in enumerate(submaps):
        data = np.load(output/f"{item['id']}.npz")
        p = data['points'].copy()
        level = leveling(item['dominant_plane'][:3])
        p[:, :3] = p[:, :3] @ level.T
        yaw = item['yaw_deg']-reference_yaw
        pose = np.eye(4); pose[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        leveled.append(p); refs.append(data['refs']); times.append(data['times'])
        groups.append(np.full(len(p), i)); poses.append(pose)
    # Two yaw signs provide an explicit coordinate-convention diagnostic.
    from backend.turntable import alignment_metrics
    diagnostics = {}
    for sign in (-1, 1):
        a = leveled[0][:, :3]
        b = leveled[1][:, :3] @ Rotation.from_euler('z', sign*(submaps[1]['yaw_deg']-reference_yaw), degrees=True).as_matrix().T
        a = a[(a[:, 2] > .5) & (a[:, 2] < 25)]
        b = b[(b[:, 2] > .5) & (b[:, 2] < 25)]
        diagnostics[str(sign)] = alignment_metrics(a, b)
    save_json(output/'yaw_sign_diagnostic.json', diagnostics)
    corrections = []
    reference = None
    final_poses = []
    for item, p, pose in zip(submaps, leveled, poses):
        if reference is None:
            result = dict(accepted=False, reason='reference', final_pose=pose.tolist())
        else:
            result = constrained_refinement(p[:, :3], reference, pose,
                cfg['refinement_max_yaw_deg'], cfg['refinement_max_translation_m'],
                cfg['refinement_min_improvement_m'])
        final = np.asarray(result.get('final_pose', pose))
        final_poses.append(final)
        moved = p[:, :3] @ final[:3, :3].T+final[:3, 3]
        select, _, _ = voxel_downsample(moved, .5)
        reference = moved[select] if reference is None else np.concatenate((reference, moved[select]))
        corrections.append(dict(id=item['id'], **result))
        print(item['id'], result, flush=True)
    save_json(output/'refinements.json', corrections)
    direct, fixed, refined = [], [], []
    for i, (item, p, pose, final) in enumerate(zip(submaps, leveled, poses, final_poses)):
        fixed_p = p.copy(); fixed_p[:, :3] = p[:, :3] @ pose[:3, :3].T
        refined_p = p.copy(); refined_p[:, :3] = p[:, :3] @ final[:3, :3].T+final[:3, 3]
        rows = [json.loads(l) for l in (root/item['session']/'imu_frames.jsonl').read_text().splitlines()]
        t = np.array([r['t_unix'] for r in rows])
        y = np.rad2deg(np.unwrap(np.deg2rad([r['euler'][2] for r in rows])))
        angles = np.deg2rad(np.interp(times[i], t, y)-reference_yaw)
        direct_p = p.copy()
        direct_p[:, 0] = np.cos(angles)*p[:, 0]-np.sin(angles)*p[:, 1]
        direct_p[:, 1] = np.sin(angles)*p[:, 0]+np.cos(angles)*p[:, 1]
        direct.append(direct_p); fixed.append(fixed_p); refined.append(refined_p)
    refs, groups = np.concatenate(refs), np.concatenate(groups)
    variants = {}
    for name, chunks in [('A_imu_yaw', direct), ('B_dwell_yaw', fixed), ('C_refined', refined)]:
        points = np.concatenate(chunks)
        select, _, _ = voxel_downsample(points[:, :3], cfg['voxel_m'])
        points = points[select]
        write_ply(output/f'{name}.ply', points, refs[select], groups[select])
        np.savez_compressed(output/f'{name}.npz', points=points, refs=refs[select], dwell=groups[select])
        variants[name] = points
    save_json(output/'transforms.json', [dict(id=s['id'], ground_level_rotation=leveling(s['dominant_plane'][:3]).tolist(),
        initial_yaw_transform=p.tolist(), final_yaw_transform=f.tolist()) for s,p,f in zip(submaps, poses, final_poses)])
    previews(output, variants)
    save_json(output/'assembly.json', dict(points={k:len(v) for k,v in variants.items()},
        assumptions=['USER_CONFIRMED_FIXED_LOCATION_AND_RIGID_MOUNT_NO_REBOOT',
        'DOMINANT_PLANE_ASSUMED_GROUND_PER_DWELL', 'YAW_ONLY_IMU_PRIOR',
        'ZERO_ORIGIN_TRANSLATION_ASSUMPTION_NOT_MEASURED_EXTRINSICS'],
        claims=dict(complete_slam=False, map_accuracy_validated=False, calibrated_extrinsics=False)))


def export_views(output, cfg):
    """Export the short repeated sweep separately from the multi-session merge."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    items = json.loads((output/'submaps.json').read_text())
    last_session = items[-1]['session_index']
    chunks, references, groups = [], [], []
    for i, item in enumerate(items):
        if item['session_index'] != last_session:
            continue
        data = np.load(output/f"{item['id']}.npz")
        p = data['points'].copy()
        rotation = Rotation.from_euler('z', item['yaw_deg']-items[0]['yaw_deg'], degrees=True).as_matrix() @ leveling(item['dominant_plane'][:3])
        p[:, :3] = p[:, :3] @ rotation.T
        chunks.append(p); references.append(data['refs']); groups.append(np.full(len(p), i))
    points, refs, group = np.concatenate(chunks), np.concatenate(references), np.concatenate(groups)
    select, _, _ = voxel_downsample(points[:, :3], cfg['voxel_m'])
    points, refs, group = points[select], refs[select], group[select]
    write_ply(output/'D_last_sweep.ply', points, refs, group)
    np.savez_compressed(output/'D_last_sweep.npz', points=points, refs=refs, dwell=group)
    all_data = np.load(output/'B_dwell_yaw.npz')
    views = [('All four sessions', all_data['points'], all_data['refs'][:, 0]),
             ('Last repeated sweep only', points, group)]
    fig = go.Figure()
    plt.style.use('dark_background')
    stats = []
    for j, (label, p, source) in enumerate(views):
        # Representative measured points; no surface completion or geometry editing.
        idx, _, _ = voxel_downsample(p[:, :3], .4)
        if len(idx) > 220000:
            idx = idx[np.linspace(0, len(idx)-1, 220000, dtype=int)]
        v = p[idx, :3]
        for mode in ('height', 'source'):
            color = v[:, 2] if mode == 'height' else source[idx]
            fig.add_trace(go.Scatter3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], mode='markers',
                name=f'{label} / {mode}', visible=j == 1 and mode == 'height',
                marker=dict(size=.9, opacity=1, color=color, colorscale='Jet' if mode == 'height' else 'Turbo',
                            cmin=-2.5 if mode == 'height' else min(color), cmax=45 if mode == 'height' else max(color),
                            colorbar=dict(title='Z (m)' if mode == 'height' else 'Source ID')),
                hoverinfo='skip'))
        for cropped in (False, True):
            v = p[:, :3]
            if cropped:
                v = v[(v[:, 0] < 210) & (v[:, 1] > -155) & (v[:, 1] < 115) & (v[:, 2] > -8)]
            if len(v) > 900000:
                v = v[np.linspace(0, len(v)-1, 900000, dtype=int)]
            elev = np.deg2rad(52)
            u = -v[:, 1]
            w = v[:, 0]*np.sin(elev)+v[:, 2]*np.cos(elev)
            dep = -v[:, 0]*np.cos(elev)+v[:, 2]*np.sin(elev)
            order = np.argsort(dep)
            f, ax = plt.subplots(figsize=(15, 10), facecolor='#06121c')
            ax.set_facecolor('#06121c')
            ax.scatter(u[order], w[order], c=v[order, 2], cmap='jet', vmin=-4, vmax=42,
                       s=.26, linewidths=0)
            ax.set_aspect('equal'); ax.grid(alpha=.14)
            ax.set(xlabel='Projected horizontal distance (m)', ylabel='Projected distance (m)',
                   title=f'{label} | {len(p):,} points | fixed-origin, ground-leveled, dwell yaw')
            name = ('four_sessions' if j == 0 else 'last_sweep')+('_stadium' if cropped else '_overview')
            f.savefig(output/f'{name}.png', dpi=150, bbox_inches='tight'); plt.close(f)
        stats.append(dict(label=label, points=len(p), preview_points=len(idx)))
    buttons = [dict(label=t.name, method='update', args=[{'visible':[k == i for k in range(4)]}])
               for i,t in enumerate(fig.data)]
    fig.update_layout(template='plotly_dark', paper_bgcolor='#06121c', plot_bgcolor='#06121c',
        title='NA70 fixed-origin reconstruction / 2026-11-11 / exploratory',
        margin=dict(l=0,r=0,t=80,b=0), showlegend=False,
        updatemenus=[dict(buttons=buttons, active=2, x=0, y=1.03)],
        scene=dict(aspectmode='data', xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)',
                   camera=dict(up=dict(x=0,y=0,z=1),eye=dict(x=-1.3,y=.05,z=1.5))))
    fig.write_html(output/'viewer.html', include_plotlyjs=True, full_html=True)
    save_json(output/'view_exports.json', dict(views=stats, full_maps_not_cropped=True,
        note='PNG stadium closeups are explicitly cropped; viewer contains subsamples, PLY contains all exported measured points.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sessions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT/"tools/lio/step_scan.yaml")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    start = time.perf_counter()
    if not args.assemble_only and not args.export_only:
        prepare(args.sessions, args.output, cfg)
    if not args.export_only:
        assemble(args.sessions, args.output, cfg)
    export_views(args.output, cfg)
    save_json(args.output/("export_run.json" if args.export_only else "run.json"), dict(command=sys.argv, python=sys.version,
              numpy=np.__version__, platform=platform.platform(),
              script_sha256=digest(__file__), config_sha256=digest(args.config),
              elapsed_s=time.perf_counter()-start, claims=dict(complete_slam=False,
              calibrated_extrinsics=False, map_accuracy_validated=False)))


if __name__ == "__main__":
    main()
