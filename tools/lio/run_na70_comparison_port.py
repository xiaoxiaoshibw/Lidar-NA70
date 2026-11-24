"""Replay the common diagnostic input into an explicitly identified ROS2 port."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import yaml

from run_na70_comparison_frontends import stop,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--method',choices=['point_lio','voxel_slam'],required=True)
    p.add_argument('--mount',type=Path,required=True)
    p.add_argument('--point-imu-output-mode',action='store_true')
    p.add_argument('--front-voxel',type=float,default=.15);a=p.parse_args()
    ws=Path('/home/radar/na70_comparison_ws')
    name=a.method if not (a.root/a.method).exists() else a.method+('_attempt3' if a.point_imu_output_mode else '_attempt2')
    if a.front_voxel!=.15:name=a.method+'_035'
    out=a.root/name;out.mkdir(exist_ok=False)
    mount=np.array(json.loads(a.mount.read_text())['T_imu_lidar'])
    if a.method=='point_lio':
        cfg=yaml.safe_load((ws/'src/point_lio/config/avia.yaml').read_text());v=cfg['/**']['ros__parameters']
        v.update(use_imu_as_input=not a.point_imu_output_mode,check_satu=False,point_filter_num=1,filter_size_surf=a.front_voxel,filter_size_map=a.front_voxel)
        v['common'].update(lid_topic='/na70/points',imu_topic='/na70/imu',con_frame=False,cut_frame=False)
        v['preprocess'].update(lidar_type=5,scan_line=1,timestamp_unit=0,blind=7.4)
        v['mapping'].update(acc_norm=9.81,extrinsic_T=mount[:3,3].tolist(),extrinsic_R=mount[:3,:3].reshape(-1).tolist())
        v['pcd_save']['pcd_save_en']=False
        executable=['ros2','run','point_lio','pointlio_mapping'];remap=['-r','aft_mapped_to_init:=/Odometry']
        domain='146' if a.front_voxel!=.15 else '143'
    else:
        cfg=yaml.safe_load((ws/'src/voxel_slam/VoxelSLAM/config/velodyne.yaml').read_text());v=cfg['/**']['ros__parameters']
        (out/'native_map').mkdir()
        v['General'].update(lid_topic='/na70/points',imu_topic='/na70/imu',lidar_type=6,blind=7.4,
            point_filter_num=1,extrinsic_tran=mount[:3,3].tolist(),extrinsic_rota=mount[:3,:3].reshape(-1).tolist(),
            save_path=str(out/'native_map')+'/',bagname='na70',previous_map='',is_save_map=1,
            odom_topic='/Odometry',static_init=True,pub_trav_keyframes=False)
        v['Odometry'].update(down_size=.15,enable_lo_fallback=False)
        v['LocalBA']['thread_num']=2
        executable=['ros2','run','voxel_slam','voxelslam'];remap=[];domain='144'
    (out/'na70.yaml').write_text(yaml.safe_dump(cfg))
    env=os.environ.copy();env['ROS_DOMAIN_ID']=domain;env['OMP_NUM_THREADS']='2'
    commands=[];begin=time.monotonic();play_exit=None;finish_status='NOT_REQUESTED'
    with (out/'frontend.log').open('w') as log,(out/'recorder.log').open('w') as rlog,(out/'replay.log').open('w') as blog:
        command=executable+['--ros-args','--params-file',str(out/'na70.yaml')]+remap
        commands.append(command);front=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        recorder=None
        try:
            time.sleep(5)
            if front.poll() is not None:raise RuntimeError('frontend exited at startup')
            command=['python3',str(Path(__file__).parent/'record_na70_fastlio_output.py'),
                '--odom',str(out/'trajectory.csv'),'--cloud',str(out/'latest_cloud.ply'),'--duration','145']
            commands.append(command);recorder=subprocess.Popen(command,stdout=rlog,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            time.sleep(3)
            command=['ros2','bag','play',str(a.root/'shared_bag'),'--rate','0.5','--read-ahead-queue-size','10000']
            commands.append(command);result=subprocess.run(command,stdout=blog,stderr=subprocess.STDOUT,env=env,timeout=160);play_exit=result.returncode
            if a.method=='voxel_slam':
                for node in ('/voxelslam','/voxel_slam'):
                    try:
                        result=subprocess.run(['ros2','param','set',node,'finish','true'],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=10)
                        finish_status='REQUEST_ACCEPTED' if result.returncode==0 else 'REQUEST_FAILED'
                        if result.returncode==0:break
                    except subprocess.TimeoutExpired:
                        finish_status='REQUEST_TIMEOUT'
                        log.write('\nGlobal finish parameter request timed out; preserving odometry output.\n');log.flush()
            recorder.wait(timeout=35)
        finally:
            if recorder:stop(recorder)
            stop(front)
    report=dict(method=a.method,implementation='COMMUNITY_ROS2_PORT_WITH_NA70_POINTCLOUD_INPUT_ADAPTER',
        source_commit=subprocess.check_output(['git','-C',str(ws/'src'/a.method),'rev-parse','HEAD'],text=True).strip(),
        commands=commands,replay_exit=play_exit,frontend_exit=front.returncode,elapsed_s=time.monotonic()-begin,
        point_time='PACKET_APPROXIMATION',mounting='ASSUMED_NOT_CALIBRATED',accuracy_validated=False,finish_status=finish_status,
        note='Point-LIO IMU saturation check disabled because physical ranges are unverified; Voxel fallback disabled.')
    write_json(out/'run.json',report);print(json.dumps(report))


if __name__=='__main__':main()
