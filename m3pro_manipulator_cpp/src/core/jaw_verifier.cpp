#include "m3pro/core/perception_3d.hpp"

#include <cmath>

namespace m3pro::core {

bool DepthPoseEstimator3D::map_color_to_depth_pixel(
    const double u_c,
    const double v_c,
    const CameraIntrinsics& color_intr,
    const CameraIntrinsics& depth_intr,
    const int depth_w,
    const int depth_h,
    int& u_d_out,
    int& v_d_out) noexcept {
  if (!color_intr.valid() || depth_w <= 0 || depth_h <= 0) {
    return false;
  }
  int ud = 0;
  int vd = 0;
  // Reproject color pixels onto unaligned depth map using normalized optical rays (x/z, y/z).
  if (depth_w == color_intr.width && depth_h == color_intr.height) {
    ud = static_cast<int>(std::lround(u_c));
    vd = static_cast<int>(std::lround(v_c));
  } else if (depth_intr.valid()) {
    const double x_n = (u_c - color_intr.cx) / color_intr.fx;
    const double y_n = (v_c - color_intr.cy) / color_intr.fy;
    ud = static_cast<int>(std::lround(depth_intr.fx * x_n + depth_intr.cx));
    vd = static_cast<int>(std::lround(depth_intr.fy * y_n + depth_intr.cy));
  } else {
    ud = static_cast<int>(
        std::lround(u_c * static_cast<double>(depth_w) / static_cast<double>(color_intr.width)));
    vd = static_cast<int>(
        std::lround(v_c * static_cast<double>(depth_h) / static_cast<double>(color_intr.height)));
  }
  if (ud < 0 || ud >= depth_w || vd < 0 || vd >= depth_h) {
    return false;
  }
  u_d_out = ud;
  v_d_out = vd;
  return true;
}

float DepthPoseEstimator3D::read_depth_meters(
    const DepthImageView& depth, const int u, const int v) noexcept {
  constexpr float kFloatMmToM = static_cast<float>(kMmToM);
  // Heuristic threshold: 32FC1 frames above 20.0 are millimeters rather than meters.
  constexpr float kFloatMmHeuristicM = 20.0f;
  if (!depth.valid() || u < 0 || u >= depth.width || v < 0 || v >= depth.height) {
    return 0.0f;
  }
  const auto* const row =
      static_cast<const uint8_t*>(depth.data) + static_cast<std::size_t>(v) * depth.step_bytes;
  if (depth.encoding == DepthEncoding::k16UC1) {
    return static_cast<float>(reinterpret_cast<const uint16_t*>(row)[u]) * kFloatMmToM;
  }
  const float raw = reinterpret_cast<const float*>(row)[u];
  if (!std::isfinite(raw) || raw <= 0.0f) {
    return 0.0f;
  }
  return (raw > kFloatMmHeuristicM) ? (raw * kFloatMmToM) : raw;
}

bool DepthPoseEstimator3D::verify_object_in_jaws(
    const DepthImageView& depth,
    const CameraIntrinsics& color_intr,
    const CameraIntrinsics& depth_intr,
    const ArmConfigurationSnapshot& arm_snapshot,
    double& valid_ratio_out) const noexcept {
  constexpr double kMinCamForwardZ = 0.03;
  constexpr int kHalfPatch = 12;
  constexpr int kSampleStridePx = 2;

  valid_ratio_out = 0.0;
  if (kin_ == nullptr || !kin_->initialized() || !depth.valid() || !color_intr.valid()) {
    return false;
  }
  const CalibrationConfig& calib = kin_->calibration();
  // Remove calibrated base-frame hand-eye bias so TCP projects cleanly into optical frame.
  const Eigen::Vector3d p_tcp_raw = arm_snapshot.ee_pose_base.pos - calib.cartesian_offset_base;
  const Eigen::Vector3d p_cam =
      arm_snapshot.cam_optical_pose_base.inverse().transform_point(p_tcp_raw);
  if (p_cam.z() <= kMinCamForwardZ) {
    return false;
  }

  // Check projected wrist TCP pixel neighborhood in raw depth for close-range jaw occupancy.
  const double u_c = color_intr.fx * (p_cam.x() / p_cam.z()) + color_intr.cx;
  const double v_c = color_intr.fy * (p_cam.y() / p_cam.z()) + color_intr.cy;
  int u_d = 0;
  int v_d = 0;
  if (!map_color_to_depth_pixel(
          u_c, v_c, color_intr, depth_intr, depth.width, depth.height, u_d, v_d)) {
    return false;
  }

  int total = 0;
  int occupied = 0;
  for (int dy = -kHalfPatch; dy <= kHalfPatch; dy += kSampleStridePx) {
    for (int dx = -kHalfPatch; dx <= kHalfPatch; dx += kSampleStridePx) {
      const int x = u_d + dx;
      const int y = v_d + dy;
      if (x < 0 || x >= depth.width || y < 0 || y >= depth.height) {
        continue;
      }
      ++total;
      const float d = read_depth_meters(depth, x, y);
      if (d >= static_cast<float>(calib.gripper.verify_min_depth_m) &&
          d <= static_cast<float>(calib.gripper.verify_max_depth_m)) {
        ++occupied;
      }
    }
  }
  if (total == 0) {
    return false;
  }
  valid_ratio_out = static_cast<double>(occupied) / static_cast<double>(total);
  return valid_ratio_out >= calib.gripper.verify_min_valid_ratio;
}

bool DepthPoseEstimator3D::verify_object_in_jaws_pointcloud(
    const PointCloud2View& cloud,
    const ArmConfigurationSnapshot& arm_snapshot,
    uint32_t& occupied_points_out) const noexcept {
  // At lift_kin_deg, TCP sits at p_cam.z() ~ 0.10 m near DaBai DCW2 near-limit/bottom FOV edge
  // (v_c ~ 473 px); keep verify_enabled=false until live lift density is measured (ASSUMPTION / TO VERIFY).
  constexpr double kMinCamForwardZ = 0.03;
  occupied_points_out = 0;
  if (kin_ == nullptr || !kin_->initialized() || !cloud.valid()) {
    return false;
  }
  const CalibrationConfig& calib = kin_->calibration();
  const Eigen::Vector3d p_tcp_raw = arm_snapshot.ee_pose_base.pos - calib.cartesian_offset_base;
  const Eigen::Vector3d p_cam =
      arm_snapshot.cam_optical_pose_base.inverse().transform_point(p_tcp_raw);
  if (p_cam.z() <= kMinCamForwardZ) {
    return false;
  }
  const double r_sq = calib.gripper.verify_jaw_radius_m * calib.gripper.verify_jaw_radius_m;
  const double min_z_base = calib.floor_z_m + calib.pointcloud.min_object_height_m;
  for (uint32_t r = 0; r < cloud.height; ++r) {
    const uint8_t* const row = cloud.data + static_cast<std::size_t>(r) * cloud.row_step;
    for (uint32_t c = 0; c < cloud.width; ++c) {
      const uint8_t* const pt = row + static_cast<std::size_t>(c) * cloud.point_step;
      const double x = static_cast<double>(cloud.read_coord(pt, cloud.x_offset));
      const double y = static_cast<double>(cloud.read_coord(pt, cloud.y_offset));
      const double z = static_cast<double>(cloud.read_coord(pt, cloud.z_offset));
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
          z < calib.gripper.verify_min_depth_m || z > calib.gripper.verify_max_depth_m) {
        continue;
      }
      const double dx = x - p_cam.x();
      const double dy = y - p_cam.y();
      if ((dx * dx + dy * dy) > r_sq) {
        continue;
      }
      const Eigen::Vector3d p_base =
          kin_->camera_optical_to_base(Eigen::Vector3d(x, y, z), arm_snapshot.cam_optical_pose_base);
      if (p_base.z() > min_z_base) {
        ++occupied_points_out;
      }
    }
  }
  return occupied_points_out >= calib.gripper.verify_min_points;
}

}  // namespace m3pro::core
