// SYNTHETIC input contract check; does not establish field SLAM performance.
#include "na70_pointcloud_reader.hpp"
#include <cassert>
#include <cstring>
int main() {
  sensor_msgs::msg::PointCloud2 msg;
  msg.width=2;msg.height=1;msg.point_step=20;msg.row_step=40;
  const char * names[]={"x","y","z","intensity","time"};
  for (int i=0;i<5;++i) {
    sensor_msgs::msg::PointField field;
    field.name=names[i];field.offset=i*4;field.count=1;field.datatype=field.FLOAT32;
    msg.fields.push_back(field);
  }
  float data[]={10,2,3,15,0.001f,20,3,4,20,0.099f};
  msg.data.resize(sizeof(data));std::memcpy(msg.data.data(),data,sizeof(data));
  const auto points=read_na70_points(msg);
  assert(points.size()==2 && points[0].x==10 && points[1].x==20);
  assert(std::abs(points[0].seconds-0.001f)<1e-7);
  assert(std::abs(points[1].seconds-0.099f)<1e-7);
  msg.fields.back().name="not_time";
  bool rejected=false;
  try {read_na70_points(msg);} catch(const std::runtime_error &) {rejected=true;}
  assert(rejected);
}
