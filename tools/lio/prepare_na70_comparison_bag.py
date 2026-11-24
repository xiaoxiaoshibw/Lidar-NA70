"""WSL/Humble: one diagnostic ROS2 bag shared by comparison frontends.

Retains packet-time approximation. Repeated IMU host times are batch-averaged;
no device times are fabricated. Requires an explicitly unvalidated package.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from replay_na70_package import _load, _pointcloud2, _stamp


def main():
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Imu
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    scans,imu,manifest=_load(a.package)
    t,first,count=np.unique(imu['t_host_unix'],return_index=True,return_counts=True)
    gyro=np.stack([np.mean(imu['gyro_deg_s'][i:i+n],axis=0) for i,n in zip(first,count)])*np.pi/180
    accel=np.stack([np.mean(imu['accel_m_s2'][i:i+n],axis=0) for i,n in zip(first,count)])
    assert np.all(np.diff(t)>0)
    origin=float(scans['origin_unix_s'])
    offsets=scans['frame_offsets'];starts=scans['frame_start_s'];ends=scans['frame_end_s']
    selected=[i for i in range(len(starts)) if origin+starts[i]>=t[0] and origin+ends[i]<=t[-1]]
    if not selected:raise ValueError('no IMU-bracketed scans')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    writer=rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(a.output),storage_id='sqlite3'),rosbag2_py.ConverterOptions('',''))
    for name,typ in [('/na70/imu','sensor_msgs/msg/Imu'),('/na70/points','sensor_msgs/msg/PointCloud2')]:
        writer.create_topic(rosbag2_py.TopicMetadata(name=name,type=typ,serialization_format='cdr'))
    events=sorted([(float(x),0,i) for i,x in enumerate(t)]+
                  [(origin+float(ends[i]),1,i) for i in selected])
    valid_returns=0
    for timestamp,kind,i in events:
        if kind==0:
            msg=Imu();msg.header.stamp=_stamp(timestamp);msg.header.frame_id='imu_link'
            msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z=map(float,gyro[i])
            msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z=map(float,accel[i])
            msg.orientation.w=1.;msg.orientation_covariance[0]=-1.
            topic='/na70/imu'
        else:
            lo,hi=int(offsets[i]),int(offsets[i+1]);points=scans['points'][lo:hi]
            ranges=np.linalg.norm(points[:,:3],axis=1)
            valid=np.isfinite(points).all(axis=1)&(ranges>=7.4)&(ranges<=350.)
            relative=scans['point_time_s'][lo:hi]-starts[i]
            msg=_pointcloud2(points[valid],relative[valid].astype(np.float32),'na70_lidar',_stamp(origin+float(starts[i])))
            valid_returns+=int(valid.sum());topic='/na70/points'
        writer.write(topic,serialize_message(msg),round(timestamp*1e9))
    del writer
    report=dict(schema='na70-shared-comparison-input-v1',package=str(a.package),bag=str(a.output),
        selected_frames=selected,imu_raw_samples=len(imu['t_host_unix']),imu_host_batches=len(t),
        valid_returns=valid_returns,source_manifest=manifest,
        imu_policy='MEAN_RAW_GYRO_ACCEL_WITHIN_EQUAL_HOST_TIMESTAMP',gyro_unit='INFERRED_DEG_S_CONVERTED_TO_RAD_S',
        point_time='PACKET_APPROXIMATION',range_m=[7.4,350.],
        claims=dict(hardware_sync=False,calibration_validated=False,accuracy_validated=False))
    (a.output.parent/'shared_input.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_manifest','selected_frames')}))


if __name__=='__main__':main()
