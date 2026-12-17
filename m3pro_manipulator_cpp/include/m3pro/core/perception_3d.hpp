#ifndef M3PRO_CORE_PERCEPTION_3D_HPP_
#define M3PRO_CORE_PERCEPTION_3D_HPP_

#include <cstdint>
#include <limits>
#include <memory>
#include <span>

#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_interfaces.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

class DepthPoseEstimator3D final : public IDepthPoseEstimator3D {
 public:
  DepthPoseEstimator3D() = default;

  std::string_view backend_name() const noexcept override { return "pca_depth"; }

  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr) noexcept;

  static bool summarize_cluster_3d(
      const M3ProKinematics& kin,
      std::span<const Eigen::Vector3d> pts_base,
      FixedVec<double, 2048>& z_scratch,
      BlockMeasurement3D& out,
      double z_floor_m = std::numeric_limits<double>::quiet_NaN()) noexcept;

  static bool map_color_to_depth_pixel(
      const double u_c,
      const double v_c,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const int depth_w,
      const int depth_h,
      int& u_d_out,
      int& v_d_out) noexcept;

  static float read_depth_meters(
      const DepthImageView& depth, const int u, const int v) noexcept;

  bool estimate_block_pose(
      const Detection2D& det,
      const std::span<const uint16_t> component_labels,
      const int label_width,
      const int label_height,
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      const uint64_t stamp_ns,
      const uint64_t trace_id,
      BlockMeasurement3D& out) noexcept override;

  bool verify_object_in_jaws(
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      double& valid_ratio_out) const noexcept override;

  bool verify_object_in_jaws_pointcloud(
      const PointCloud2View& cloud,
      const ArmConfigurationSnapshot& arm_snapshot,
      uint32_t& occupied_points_out) const noexcept override;

 private:
  struct PixelDepthSample {
    double u_c{0.0};
    double v_c{0.0};
    float depth_m{0.0f};
  };

  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};

  FixedVec<float, 4096> depth_scratch_{};
  FixedVec<PixelDepthSample, 2048> pixel_samples_{};
  FixedVec<Eigen::Vector3d, 2048> pts_base_{};
  FixedVec<Eigen::Vector3d, 2048> fg_pts_base_{};
  FixedVec<double, 2048> z_scratch_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_3D_HPP_
