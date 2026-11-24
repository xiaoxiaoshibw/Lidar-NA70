"""Add the same explicit packet-time PointCloud2 adapter to isolated ROS2 ports."""
import argparse
from pathlib import Path
import shutil
import subprocess


def replace(path,before,after):
    text=path.read_text()
    if text.count(before)!=1:raise ValueError(f'upstream layout mismatch: {path}')
    path.write_text(text.replace(before,after))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);a=p.parse_args()
    point=a.workspace/'src/point_lio/src';voxel=a.workspace/'src/voxel_slam/VoxelSLAM/src'
    header=Path(__file__).with_name('na70_pointcloud_reader.hpp')
    for target in (point,voxel):shutil.copyfile(header,target/header.name)
    replace(point/'preprocess.h','HESAIxt32 };','HESAIxt32, NA70 };')
    replace(point/'preprocess.h','  void velodyne_handler(', '  void na70_handler(const sensor_msgs::msg::PointCloud2::SharedPtr &msg);\n  void velodyne_handler(')
    replace(point/'preprocess.cpp','#include "preprocess.h"','#include "preprocess.h"\n#include "na70_pointcloud_reader.hpp"')
    replace(point/'preprocess.cpp','    case OUST64:\n      oust64_handler(msg);','    case NA70:\n      na70_handler(msg);\n      break;\n    case OUST64:\n      oust64_handler(msg);')
    with (point/'preprocess.cpp').open('a') as f:f.write('''
void Preprocess::na70_handler(const sensor_msgs::msg::PointCloud2::SharedPtr & msg) {
  pl_surf.clear(); pl_corn.clear(); pl_full.clear();
  const auto input=read_na70_points(*msg);
  for (size_t i=0;i<input.size();++i) {
    if (i % point_filter_num != 0) continue;
    const auto & p=input[i];
    const double d=p.x*p.x+p.y*p.y+p.z*p.z;
    if (d < blind*blind || d > det_range*det_range) continue;
    PointType out; out.x=p.x;out.y=p.y;out.z=p.z;out.intensity=p.intensity;
    out.normal_x=out.normal_y=out.normal_z=0;
    out.curvature=p.seconds*1000.0f;
    pl_surf.push_back(out);
  }
}
''')
    feature=voxel/'feature_point.hpp'
    replace(feature,'enum LID_TYPE{LIVOX, VELODYNE, OUSTER, HESAI, ROBOSENSE, TARTANAIR};',
        '#include "na70_pointcloud_reader.hpp"\nenum LID_TYPE{LIVOX, VELODYNE, OUSTER, HESAI, ROBOSENSE, TARTANAIR, NA70};')
    replace(feature,'    case VELODYNE:\n      velodyne_handler(msg, pl_full);','''    case NA70: {
      const auto input=read_na70_points(*msg);
      for (size_t i=0;i<input.size();++i) {
        if (i % point_filter_num != 0) continue;
        const auto & p=input[i];
        if (p.x*p.x+p.y*p.y+p.z*p.z < blind*blind) continue;
        PointType out;out.x=p.x;out.y=p.y;out.z=p.z;out.intensity=p.intensity;
        out.curvature=p.seconds;
        pl_full.push_back(out);
      }
      break;
    }
    case VELODYNE:
      velodyne_handler(msg, pl_full);''')
    a.evidence.mkdir(parents=True,exist_ok=True)
    for name in ('point_lio','voxel_slam'):
        patch=subprocess.check_output(['git','-C',str(a.workspace/'src'/name),'diff'],text=True)
        (a.evidence/f'{name}_na70_adapter.patch').write_text(patch)
    shutil.copyfile(header,a.evidence/header.name)


if __name__=='__main__':main()
