"""Run installed FAST-LIO2 and GLIM on the same diagnostic bag in WSL/Humble.

Creates isolated configs and ROS domains; never resets installed source trees.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml


def read_config(path):
    text=re.sub(r'/\*.*?\*/','',Path(path).read_text(),flags=re.S)
    return json.loads(re.sub(r'//[^\n]*','',text))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2))


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGINT)
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=10)


def fast(root,ws,mount,output_name='fast_lio2',voxel=.15):
    out=root/output_name;out.mkdir(exist_ok=False)
    cfg=yaml.safe_load((Path(__file__).parent/'na70_fast_lio.yaml').read_text())
    values=cfg['/**']['ros__parameters']
    values['mapping']['extrinsic_R']=mount[:3,:3].reshape(-1).tolist()
    values['mapping']['extrinsic_T']=mount[:3,3].tolist()
    values['mapping']['det_range']=350.
    values['filter_size_surf']=voxel;values['filter_size_map']=voxel
    values['runtime_pos_log_enable']=False
    values['pcd_save']['pcd_save_en']=False
    (out/'na70.yaml').write_text(yaml.safe_dump(cfg))
    env=os.environ.copy();env['ROS_DOMAIN_ID']='145' if output_name!='fast_lio2' else '141';env['OMP_NUM_THREADS']='2'
    commands=[];beg=time.monotonic()
    with (out/'frontend.log').open('w') as log,(out/'recorder.log').open('w') as recordlog,(out/'replay.log').open('w') as replaylog:
        command=['ros2','run','fast_lio','fastlio_mapping','--ros-args','--params-file',str(out/'na70.yaml')]
        commands.append(command);proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        recorder=None
        try:
            time.sleep(5)
            command=['python3',str(Path(__file__).parent/'record_na70_fastlio_output.py'),
                '--odom',str(out/'trajectory.csv'),'--cloud',str(out/'latest_cloud.ply'),'--duration','135']
            commands.append(command);recorder=subprocess.Popen(command,stdout=recordlog,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            time.sleep(3)
            command=['ros2','bag','play',str(root/'shared_bag'),'--rate','0.5','--read-ahead-queue-size','10000']
            commands.append(command)
            result=subprocess.run(command,stdout=replaylog,stderr=subprocess.STDOUT,env=env,timeout=160)
            if recorder:recorder.wait(timeout=25)
            replay_exit=result.returncode
        finally:
            if recorder:stop(recorder)
            stop(proc)
    report=dict(method='FAST-LIO2',commands=commands,replay_exit=replay_exit,frontend_exit=proc.returncode,
        elapsed_s=time.monotonic()-beg,environment='WSL2_HUMBLE_X86_64',
        source_commit=subprocess.check_output(['git','-C',str(ws/'src/fast_lio'),'rev-parse','HEAD'],text=True).strip(),
        mounting='ASSUMED_NOT_CALIBRATED',time='HOST_BATCH_PACKET_APPROXIMATION',accuracy_validated=False)
    write_json(out/'run.json',report);return report


def glim(root,ws,mount,output_name='glim_cpu'):
    out=root/output_name;out.mkdir(exist_ok=False);cfg=out/'config';cfg.mkdir()
    for path in (ws/'src/glim/config').glob('*.json'):
        write_json(cfg/path.name,read_config(path))
    value=read_config(cfg/'config.json')
    for key,replacement in [('config_odometry','config_odometry_cpu.json'),('config_sub_mapping','config_sub_mapping_passthrough.json'),('config_global_mapping','config_global_mapping_pose_graph.json')]:
        value['global'][key]=replacement
    write_json(cfg/'config.json',value)
    sensors=read_config(cfg/'config_sensors.json');s=sensors['sensors']
    from scipy.spatial.transform import Rotation
    inverse=np.linalg.inv(mount)
    s['T_lidar_imu']=inverse[:3,3].tolist()+Rotation.from_matrix(inverse[:3,:3]).as_quat().tolist()
    s.update(global_shutter_lidar=False,autoconf_perpoint_times=False,
        autoconf_prefer_frame_time=True,perpoint_relative_time=True,perpoint_time_scale=1.)
    write_json(cfg/'config_sensors.json',sensors)
    ros=read_config(cfg/'config_ros.json');ros['glim_ros'].update(extension_modules=[],imu_topic='/na70/imu',points_topic='/na70/points',acc_scale=1.,ang_scale=1.,playback_speed=1.)
    write_json(cfg/'config_ros.json',ros)
    pre=read_config(cfg/'config_preprocess.json');pre['preprocess'].update(distance_near_thresh=7.4,distance_far_thresh=350.,downsample_resolution=.15,random_downsample_target=10000,num_threads=2)
    write_json(cfg/'config_preprocess.json',pre)
    env=os.environ.copy();env['ROS_DOMAIN_ID']='142';env['OMP_NUM_THREADS']='2'
    command=['ros2','run','glim_ros','glim_rosbag',str(root/'shared_bag'),'--ros-args','-p',f'config_path:={cfg}',
        '-p','auto_quit:=true','-p',f'dump_path:={out/"dump"}']
    beg=time.monotonic()
    with (out/'frontend.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=300)
    report=dict(method='GLIM_CPU_GICP_POSE_GRAPH',command=command,exit_code=result.returncode,
        elapsed_s=time.monotonic()-beg,environment='WSL2_HUMBLE_X86_64',
        source_commit=subprocess.check_output(['git','-C',str(ws/'src/glim'),'rev-parse','HEAD'],text=True).strip(),
        mounting='ASSUMED_NOT_CALIBRATED',time='HOST_BATCH_PACKET_APPROXIMATION',accuracy_validated=False)
    write_json(out/'run.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--workspace',type=Path,default=Path('/home/radar/na70_lio_ws'))
    p.add_argument('--mount',type=Path,required=True);a=p.parse_args()
    mount=np.array(json.loads(a.mount.read_text())['T_imu_lidar'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={name:pool.submit(fn,a.root,a.workspace,mount) for name,fn in [('fast_lio2',fast),('glim_cpu',glim)]}
        results={}
        for name,future in futures.items():
            try:results[name]=future.result()
            except Exception as e:results[name]=dict(status='FAILED',error=repr(e))
            print(name,json.dumps(results[name]),flush=True)
    write_json(a.root/'frontend_runs.json',results)


if __name__=='__main__':main()
