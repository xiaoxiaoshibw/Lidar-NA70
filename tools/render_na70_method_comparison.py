"""Render actual algorithm trajectories using the same decoded NA70 returns.

One initial rigid coordinate alignment is declared per method. No scan matching,
shape edits, per-segment ground flattening or trajectory correction is applied.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from build_na70_imu_rotation_map import imu_trajectory
from reconstruct_na70_step_scan import decoder,save_json,write_ply,digest
from na70_core.scene import Trajectory,transform_points,voxel_downsample


def read_trajectory(path,frame):
    if path.suffix=='.csv':
        with path.open() as f:
            rows=list(csv.reader(f))[1:]
        data=np.array([[float(x) for x in row] for row in rows])
    else:
        data=np.loadtxt(path,comments='#',ndmin=2)
    if data.shape[1]!=8 or not np.isfinite(data).all():raise ValueError(f'invalid trajectory {path}')
    if np.any(np.diff(data[:,0])<0):raise ValueError(f'time rewind {path}')
    _,idx=np.unique(data[:,0],return_index=True);data=data[idx]
    return Trajectory(data[:,0],data[:,1:4],data[:,[7,4,5,6]],frame=frame)


def build(root):
    source=ROOT/'radar_capture_data/step_scan_20261111_extracted/20261111-162652-675200'
    prior=ROOT/'Plan/evidence/slam/20261115-step-scan-reconstruction'
    mount=np.array(json.loads((ROOT/'Plan/evidence/slam/20261115-imu-quaternion-reconstruction/mount_hypothesis.json').read_text())['T_imu_lidar'])
    reference=json.loads((prior/'submaps.json').read_text())[0]
    rows=[json.loads(l) for l in (source/'imu_frames.jsonl').read_text().splitlines()]
    imu=imu_trajectory(rows,reference['yaw_deg'])
    methods=[dict(name='IMU quaternion baseline',key='imu_only',trajectory=imu,frame='imu',mount=mount,kind='BASELINE')]
    definitions=[('FAST-LIO2 (0.35 m frontend)','fast_lio2',root/'fast_lio2_035/trajectory.csv','imu'),
        ('GLIM CPU + pose graph','glim_cpu',root/'glim_cpu_attempt2/dump/traj_lidar.txt','lidar'),
        ('Point-LIO ROS2 port (0.35 m)','point_lio',root/'point_lio_035/trajectory.csv','imu'),
        ('Voxel-SLAM ROS2 port / odometry','voxel_slam',root/'voxel_slam_attempt2/trajectory.csv','imu')]
    unavailable=[]
    for name,key,path,frame in definitions:
        if path.is_file() and path.stat().st_size>100:
            try:
                tr=read_trajectory(path,frame)
                if tr.times[-1]<imu.times[0] or tr.times[0]>imu.times[-1]:
                    unavailable.append(dict(name=name,key=key,status='NO_COMPARABLE_MAP',
                        reason='Published pose times do not overlap the source recording clock',
                        pose_samples=len(tr.times),pose_time_range=[float(tr.times[0]),float(tr.times[-1])]))
                    continue
                methods.append(dict(name=name,key=key,trajectory=tr,frame=frame,
                    mount=mount if frame=='imu' else None,path=path,kind='ACTUAL_ALGORITHM_TRAJECTORY'))
            except (ValueError,IndexError) as e:
                unavailable.append(dict(name=name,key=key,status='NO_COMPARABLE_MAP',reason=str(e)))
        else:unavailable.append(dict(name=name,key=key,status='NO_COMPARABLE_MAP',reason='No usable trajectory was produced'))
    if len(methods)<2:raise ValueError('no algorithm trajectory available')
    begin=max(m['trajectory'].times[0] for m in methods);end=min(m['trajectory'].times[-1] for m in methods)
    if end<=begin:raise ValueError('no shared time span')
    alignments={}
    for m in methods:
        tr=m['trajectory']; t=tr.times[0]
        if m['key']=='imu_only':align=np.eye(4)
        else:
            _,r,valid,_=imu.interpolate([t],max_gap_s=.1)
            if not valid[0]:raise ValueError('cannot initialize alignment outside IMU span')
            target=r[0]@mount[:3,:3]
            alg=Rotation.from_quat(tr.quaternions[0,[1,2,3,0]]).as_matrix()
            alg_lidar=alg@(mount[:3,:3] if m['frame']=='imu' else np.eye(3))
            align=np.eye(4);align[:3,:3]=target@alg_lidar.T
            align[:3,3]=-align[:3,:3]@tr.positions[0]
        m['align']=align;alignments[m['key']]=dict(matrix=align.tolist(),
            policy='ONE_INITIAL_IMU_REFERENCED_RIGID_COORDINATE_ALIGNMENT_NO_REGISTRATION')
        m['chunks']=[];m['refs']=[];m['dropped']=0;m['input']=0
    pcap=source/'raw/lidar.pcap';scan=decoder.scan_pcap(pcap)
    with pcap.open('rb') as handle:
        for f in scan.frames:
            if f['end_time']<begin or f['capture_time']>end:continue
            p=decoder.decode_frame(pcap,f,source=handle);r=np.linalg.norm(p[:,:3],axis=1)
            times=np.repeat(f['packet_capture_times'],200)
            idx=np.flatnonzero(np.isfinite(p).all(axis=1)&(r>=7.4)&(r<=350)&(times>=begin)&(times<=end))
            for m in methods:
                xyz,intensity,valid,_=transform_points(p[idx],times[idx],m['trajectory'],T_imu_lidar=m['mount'],max_gap_s=.3)
                m['input']+=len(idx);m['dropped']+=int((~valid).sum())
                select,_,_=voxel_downsample(xyz[valid],.12)
                local=np.flatnonzero(valid)[select]
                xyz=xyz[local]@m['align'][:3,:3].T+m['align'][:3,3]
                m['chunks'].append(np.column_stack((xyz,intensity[local])).astype(np.float32))
                m['refs'].append(np.column_stack((np.full(len(local),3),np.full(len(local),f['index']),idx[local])).astype(np.int32))
    rendered=root/'rendered';rendered.mkdir(exist_ok=True)
    results=[];maps={}
    for m in methods:
        points=np.concatenate(m['chunks']);refs=np.concatenate(m['refs'])
        sel,_,_=voxel_downsample(points[:,:3],.12);points=points[sel];refs=refs[sel]
        np.savez_compressed(rendered/f"{m['key']}.npz",points=points,refs=refs)
        write_ply(rendered/f"{m['key']}.ply",points,refs,np.full(len(points),-1))
        tr=m['trajectory']; displacement=np.linalg.norm(tr.positions-tr.positions[0],axis=1)
        results.append(dict(key=m['key'],name=m['name'],kind=m['kind'],map_points=len(points),
            pose_samples=len(tr.times),time_start=float(tr.times[0]),time_end=float(tr.times[-1]),
            estimated_position_path_m=float(np.linalg.norm(np.diff(tr.positions,axis=0),axis=1).sum()),
            max_estimated_displacement_m=float(displacement.max()),last_estimated_displacement_m=float(displacement[-1]),
            dropped_pose_gap_points=m['dropped'],input_returns=m['input'],accuracy_validated=False))
        maps[m['key']]=points
        print(m['key'],results[-1],flush=True)
    save_json(rendered/'alignment.json',alignments)
    save_json(rendered/'comparison.json',dict(methods=results,unavailable=unavailable,common_time=[float(begin),float(end)],
        input_sha256=digest(pcap),renderer_sha256=digest(__file__),
        point_policy='SAME_RAW_RETURNS_RECONSTRUCTED_USING_ACTUAL_METHOD_POSES',voxel_m=.12,
        limitations=['Host receive timing; assumed mounting; diagnostic only',
        'One initial coordinate alignment only; no post-registration',
        'Trajectory and initialization behavior may exclude points; counts reported']))
    render(rendered,maps,results,unavailable)


def render(output,maps,results,unavailable):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    plt.style.use('dark_background');fig,axes=plt.subplots(2,3,figsize=(21,14),facecolor='#06121c')
    interactive=go.Figure();names=[]
    for j,item in enumerate(results):
        p=maps[item['key']];xyz=p[:,:3]
        if len(xyz)>600000:xyz=xyz[np.linspace(0,len(xyz)-1,600000,dtype=int)]
        u=-xyz[:,1];v=xyz[:,0]*np.sin(np.deg2rad(52))+xyz[:,2]*np.cos(np.deg2rad(52))
        visible=(u>=-120)&(u<=160)&(v>=-10)&(v<=200)
        item['stadium_view_fraction']=float(visible.mean())
        ax=axes.flat[j];ax.set_facecolor('#06121c')
        def draw(axis):
            axis.scatter(u,v,c=xyz[:,2],cmap='jet',vmin=-4,vmax=42,s=.15,linewidths=0)
            axis.set(xlim=(-120,160),ylim=(-10,200),xlabel='Projected X (m)',ylabel='Projected distance (m)',
                     title=f"{item['name']}\n{len(p):,} pts | diagnostic")
            axis.set_aspect('equal');axis.grid(alpha=.13)
        draw(ax)
        f,a=plt.subplots(figsize=(14,10),facecolor='#06121c');a.set_facecolor('#06121c');draw(a)
        f.savefig(output/f"{item['key']}.png",dpi=150,bbox_inches='tight');plt.close(f)
        select,_,_=voxel_downsample(p[:,:3],.5)
        if len(select)>180000:select=select[np.linspace(0,len(select)-1,180000,dtype=int)]
        q=p[select,:3]
        interactive.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='markers',visible=j==(3 if len(results)>=4 else 0),
            name=item['name'],marker=dict(size=.9,color=q[:,2],colorscale='Jet',cmin=-4,cmax=42),hoverinfo='skip'))
        names.append(item['name'])
    for k,item in enumerate(unavailable):
        if len(results)+k>=6:break
        ax=axes.flat[len(results)+k];ax.axis('off')
        ax.text(.5,.65,item['name'],ha='center',transform=ax.transAxes,fontsize=15)
        ax.text(.5,.48,'NO COMPARABLE MAP',ha='center',transform=ax.transAxes,color='#ffb36b',fontsize=17)
        import textwrap
        message='\n'.join(textwrap.wrap(item['reason'],46))
        ax.text(.5,.3,message,ha='center',transform=ax.transAxes,fontsize=12)
    for j in range(len(results)+len(unavailable),6):axes.flat[j].axis('off')
    fig.suptitle('Same NA70 rotating capture | same view / colour / reconstructed raw input | NOT accuracy acceptance',fontsize=15)
    fig.savefig(output/'methods_comparison.png',dpi=150,bbox_inches='tight');plt.close(fig)
    interactive.update_layout(template='plotly_dark',paper_bgcolor='#06121c',margin=dict(l=0,r=0,b=0,t=70),
        title='Actual method outputs — diagnostic comparison',
        updatemenus=[dict(active=3 if len(results)>=4 else 0,buttons=[dict(label=n,method='update',args=[{'visible':[i==j for i in range(len(names))]}]) for j,n in enumerate(names)])],
        uirevision='same-na70-comparison-camera',
        scene=dict(aspectmode='data',xaxis=dict(range=[-40,370],autorange=False),
            yaxis=dict(range=[-300,200],autorange=False),zaxis=dict(range=[-80,180],autorange=False),
            camera=dict(up=dict(x=0,y=0,z=1),eye=dict(x=-1.3,y=.05,z=1.5))))
    interactive.write_html(output/'viewer.html',include_plotlyjs=True)
    save_json(output/'render_metrics.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();build(args.root)
