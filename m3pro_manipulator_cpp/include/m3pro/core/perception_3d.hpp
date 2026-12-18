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

/**
 *  Zero-allocation 2.5D depth pose estimator using unaligned color-to-depth projection,
 *  MAD depth filtering, floor plane subtraction, and 2D covariance PCA yaw/dimensions.
 */
class DepthPoseEstimator3D final : public IDepthPoseEstimator3D {
 public:
  /** Construct an uninitialized depth pose estimator until init() is called. */
  DepthPoseEstimator3D() = default;

  /** Return "pca_depth" backend identifier string. */
  std::string_view backend_name() const noexcept override { return "pca_depth"; }

  /**
   *  Bind kinematics calibration and optional observability sinks for pose estimation.
   *  @param  kinematics  Initialized M3ProKinematics supplying hand-eye & workspace bounds.
   *  @param  tracer      Optional trace ring buffer.
   *  @param  metrics     Optional pipeline counter block.
   */
  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr) noexcept;

  /**
   *  Compute oriented 3D bounding box (centroid, height, PCA length/width, yaw) in base_link.
   *  Handles close-range top-cap-heavy viewpoints by anchoring base Z at z_floor_m.
   *  @param  kin        Initialized M3ProKinematics supplying calibration bounds.
   *  @param  pts_base   Span of 3D cluster points in base_link frame (m).
   *  @param  z_scratch  Caller-provided pre-allocated scratch vector for Z quantile computation.
   *  @param  out        Populated BlockMeasurement3D geometry fields.
   *  @param  z_floor_m  Optional local tilted floor height (m); NaN falls back to calib.floor_z_m.
   *  @return True if valid non-degenerate cluster dimensions were extracted.
   */
  static bool summarize_cluster_3d(
      const M3ProKinematics& kin,
      std::span<const Eigen::Vector3d> pts_base,
      FixedVec<double, 2048>& z_scratch,
      BlockMeasurement3D& out,
      double z_floor_m = std::numeric_limits<double>::quiet_NaN()) noexcept;

  /**
   *  Project a color pixel (u_c, v_c) into raw unaligned depth pixel coordinates.
   *  @param  u_c         Color pixel X coordinate (px).
   *  @param  v_c         Color pixel Y coordinate (px).
   *  @param  color_intr  Color camera pinhole intrinsics.
   *  @param  depth_intr  Depth camera pinhole intrinsics.
   *  @param  depth_w     Depth frame width (px).
   *  @param  depth_h     Depth frame height (px).
   *  @param  u_d_out     Mapped integer depth column index (px).
   *  @param  v_d_out     Mapped integer depth row index (px).
   *  @return True if projected pixel falls inside [0..depth_w) x [0..depth_h).
   */
  static bool map_color_to_depth_pixel(
      const double u_c,
      const double v_c,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const int depth_w,
      const int depth_h,
      int& u_d_out,
      int& v_d_out) noexcept;

  /**
   *  Read depth at pixel (u, v) and normalize 16UC1 (mm) or 32FC1 (m) into meters.
   *  @param  depth  Depth image view.
   *  @param  u      Pixel column index.
   *  @param  v      Pixel row index.
   *  @return Depth in meters (0.0f if invalid or out of bounds).
   */
  static float read_depth_meters(
      const DepthImageView& depth, const int u, const int v) noexcept;

  /** Estimate 3D pose from a single 2D detection + raw depth frame. */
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

  /** Verify object presence between closed jaws using close-range depth pixels. */
  bool verify_object_in_jaws(
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      double& valid_ratio_out) const noexcept override;

  /** Verify object presence between closed jaws using 3D PointCloud2 points. */
  bool verify_object_in_jaws_pointcloud(
      const PointCloud2View& cloud,
      const ArmConfigurationSnapshot& arm_snapshot,
      uint32_t& occupied_points_out) const noexcept override;

 private:
  /** Pre-allocated pair storing color pixel coordinate and mapped metric depth. */
  struct PixelDepthSample {
    double u_c{0.0};
    double v_c{0.0};
    float depth_m{0.0f};
  };

  // Shared kinematic model, trace sink, and counters.
  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};

  // Fixed-capacity stack buffers preventing hot-path heap allocations during deprojection/PCA.
  FixedVec<float, 4096> depth_scratch_{};
  FixedVec<PixelDepthSample, 2048> pixel_samples_{};
  FixedVec<Eigen::Vector3d, 2048> pts_base_{};
  FixedVec<Eigen::Vector3d, 2048> fg_pts_base_{};
  FixedVec<double, 2048> z_scratch_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_3D_HPP_
