"""IMU quaternion driven fixed-origin reconstruction, including turns.

No point-cloud registration. The mounting rotation is an explicit exploratory
hypothesis, estimated from one initial ground plane and an assumed yaw mounting.
Host-receive packet time is only a timing approximation, not hardware deskew.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from reconstruct_na70_step_scan import ROOT, digest, leveling, save_json, write_ply
from backend import decoder
from na70_core.scene import Trajectory, transform_points, voxel_downsample


def imu_trajectory(rows, reference_yaw_deg):
    t = np.array([r['t_unix'] for r in rows], dtype=float)
    q = np.array([r['quaternion'] for r in rows], dtype=float)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('invalid/backwards IMU timeline')
    if len(set(r['segment'] for r in rows)) != 1:
        raise ValueError('IMU reconnect requires a new trajectory')
    unique, first, counts = np.unique(t, return_index=True, return_counts=True)
    rotations = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    # Multiple samples received in one host batch do not have known individual
    # acquisition times. Average their attitudes instead of inventing timestamps.
    means = Rotation.concatenate([rotations[start:start+n].mean() for start,n in zip(first, counts)])
    map_world = Rotation.from_euler('z', -reference_yaw_deg, degrees=True)
    qm = (map_world*means).as_quat()[:, [3, 0, 1, 2]]
    return Trajectory(unique, np.zeros((len(unique), 3)), qm, frame='imu')


def assumed_mount(reference):
    r = Rotation.from_quat(np.asarray(reference['quaternion_wxyz'])[[1, 2, 3, 0]]).as_matrix()
    yaw = Rotation.from_euler('z', reference['yaw_deg'], degrees=True).as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = r.T @ yaw @ leveling(reference['dominant_plane'][:3])
    return matrix


def build(session, prior, output, cfg):
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    items = json.loads((prior/'submaps.json').read_text())
    selected = [s for s in items if s['session'] == session.name]
    if not selected:
        raise ValueError('no initial stationary reference for this session')
    reference = selected[0]
    rows = [json.loads(l) for l in (session/'imu_frames.jsonl').read_text().splitlines()]
    trajectory = imu_trajectory(rows, items[0]['yaw_deg'])
    mount = assumed_mount(reference)
    save_json(output/'mount_hypothesis.json', dict(status='ASSUMED_NOT_CALIBRATED',
        T_imu_lidar=mount.tolist(), reference=reference,
        assumptions=['Initial dominant plane is ground',
        'IMU and levelled LiDAR yaw axes assumed aligned at initialization',
        'Fixed observation origin; lever arm ignored, translation set to zero as hypothesis'],
        usable_as_frozen_calibration=False))
    pcap = session/'raw/lidar.pcap'
    scan = decoder.scan_pcap(pcap)
    chunks, source_refs, timestamps, frame_reports = [], [], [], []
    with pcap.open('rb') as source:
        for frame in scan.frames:
            points = decoder.decode_frame(pcap, frame, source=source)
            distance = np.linalg.norm(points[:, :3], axis=1)
            indices = np.flatnonzero(np.isfinite(points).all(axis=1) &
                (distance >= cfg['min_range_m']) & (distance <= cfg['max_range_m']))
            query = np.repeat(frame['packet_capture_times'], 200)[indices]
            xyz, intensity, valid, reasons = transform_points(points[indices], query, trajectory,
                T_imu_lidar=mount, max_gap_s=cfg['imu_max_gap_s'])
            adopted = np.flatnonzero(valid)
            voxel, _, _ = voxel_downsample(xyz[valid], cfg['voxel_m'])
            adopted = adopted[voxel]
            chunks.append(np.column_stack((xyz[adopted], intensity[adopted])).astype(np.float32))
            source_refs.append(np.column_stack((np.full(len(adopted), reference['session_index']),
                np.full(len(adopted), frame['index']), indices[adopted])).astype(np.int32))
            timestamps.append(query[adopted])
            frame_reports.append(dict(frame=frame['index'], input_returns=len(indices),
                transformed=int(valid.sum()), retained=len(adopted), drops=reasons))
    points, refs, times = np.concatenate(chunks), np.concatenate(source_refs), np.concatenate(timestamps)
    select, _, _ = voxel_downsample(points[:, :3], cfg['voxel_m'])
    points, refs, times = points[select], refs[select], times[select]
    group = np.full(len(points), -1, dtype=np.int32)
    for i,item in enumerate(selected):
        group[(times >= item['start_unix']) & (times <= item['end_unix'])] = i
    write_ply(output/'imu_quaternion_map.ply', points, refs, group)
    np.savez_compressed(output/'imu_quaternion_map.npz', points=points, refs=refs, times=times, dwell=group)
    (output/'frame_quality.jsonl').write_text('\n'.join(json.dumps(r) for r in frame_reports)+'\n')
    save_json(output/'trajectory.json', dict(t_unix=trajectory.times.tolist(),
        quaternion_wxyz=trajectory.quaternions.tolist(), position='FIXED_ZERO_BY_USER_SCENE_ASSUMPTION',
        repeated_host_times='BATCH_ATTITUDE_MEAN', samples=len(trajectory.times)))
    report = dict(status='IMU_ROTATION_FIXED_ORIGIN_DIAGNOSTIC', session=session.name,
        pcap_sha256=digest(pcap), imu_sha256=digest(session/'imu_frames.jsonl'),
        points=len(points), points_from_turns_or_margins=int((group < 0).sum()),
        raw_valid_returns=sum(r['input_returns'] for r in frame_reports),
        dropped_time_points=sum(r['input_returns']-r['transformed'] for r in frame_reports),
        config=cfg, frames=len(frame_reports), trajectory_samples=len(trajectory.times),
        script_sha256=digest(__file__), command=sys.argv, python=sys.version, platform=platform.platform(),
        elapsed_s=time.perf_counter()-start,
        claims=dict(pointcloud_registration_used=False, imu_full_quaternion_used=True,
            translation_integrated=False, mounting_calibrated=False, device_sync_verified=False,
            map_accuracy_validated=False, complete_slam=False))
    save_json(output/'report.json', report)
    preview(output, points, group)
    print(json.dumps(report))


def preview(output, points, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    idx, _, _ = voxel_downsample(points[:, :3], .4)
    idx = idx[np.linspace(0, len(idx)-1, min(len(idx),220000), dtype=int)]
    v = points[idx, :3]
    fig = go.Figure(go.Scatter3d(x=v[:,0], y=v[:,1], z=v[:,2], mode='markers',
        marker=dict(size=.9,color=v[:,2],colorscale='Jet',cmin=-2.5,cmax=45),hoverinfo='skip'))
    fig.update_layout(template='plotly_dark',title='IMU full quaternion / fixed origin / mounting assumed',
        paper_bgcolor='#06121c',margin=dict(l=0,r=0,b=0,t=50),
        scene=dict(aspectmode='data',camera=dict(up=dict(x=0,y=0,z=1),eye=dict(x=-1.3,y=.05,z=1.5))))
    fig.write_html(output/'viewer.html',include_plotlyjs=True)
    v = points[:, :3]
    keep = (v[:,0]<210)&(v[:,1]>-155)&(v[:,1]<115)&(v[:,2]>-8)
    v = v[keep]
    if len(v)>900000: v=v[np.linspace(0,len(v)-1,900000,dtype=int)]
    elev=np.deg2rad(52); u=-v[:,1]; w=v[:,0]*np.sin(elev)+v[:,2]*np.cos(elev)
    order=np.argsort(-v[:,0]*np.cos(elev)+v[:,2]*np.sin(elev))
    plt.style.use('dark_background')
    f,ax=plt.subplots(figsize=(15,10),facecolor='#06121c'); ax.set_facecolor('#06121c')
    ax.scatter(u[order],w[order],c=v[order,2],cmap='jet',vmin=-4,vmax=42,s=.25,linewidths=0)
    ax.set_aspect('equal');ax.grid(alpha=.14)
    ax.set(title=f'IMU full quaternion | {len(points):,} points | no point-cloud registration',
        xlabel='Projected horizontal distance (m)',ylabel='Projected distance (m)')
    f.savefig(output/'imu_quaternion_stadium.png',dpi=150,bbox_inches='tight');plt.close(f)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'tools/lio/step_scan.yaml')
    a=p.parse_args();cfg=json.loads(a.config.read_text());build(a.session,a.prior,a.output,cfg)


if __name__=='__main__': main()
