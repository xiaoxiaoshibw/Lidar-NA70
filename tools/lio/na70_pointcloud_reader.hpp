#pragma once
// Input adapter only: consumes the shared bag's decoded XYZ and packet times.
// No wire protocol decoding or synthetic scan-ring/time reconstruction.
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

struct NA70TimedPoint { float x, y, z, intensity, seconds; };

inline std::vector<NA70TimedPoint> read_na70_points(const sensor_msgs::msg::PointCloud2 & msg) {
  for (const char * name : {"x", "y", "z", "intensity", "time"}) {
    bool found = false;
    for (const auto & field : msg.fields)
      if (field.name == name && field.datatype == sensor_msgs::msg::PointField::FLOAT32 && field.count == 1)
        found = true;
    if (!found) throw std::runtime_error("NA70 shared input requires float32 XYZI/time");
  }
  std::vector<NA70TimedPoint> result;
  sensor_msgs::PointCloud2ConstIterator<float> x(msg,"x"), y(msg,"y"), z(msg,"z"), intensity(msg,"intensity"), t(msg,"time");
  for (; x != x.end(); ++x,++y,++z,++intensity,++t) {
    if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z) || !std::isfinite(*t) || *t < 0)
      throw std::runtime_error("invalid NA70 shared point or packet-relative time");
    result.push_back({*x,*y,*z,*intensity,*t});
  }
  return result;
}
