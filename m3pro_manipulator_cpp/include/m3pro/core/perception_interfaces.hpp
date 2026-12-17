#ifndef M3PRO_CORE_PERCEPTION_INTERFACES_HPP_
#define M3PRO_CORE_PERCEPTION_INTERFACES_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/status.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

inline constexpr std::size_t kMaxClusters3D = 16U;

// Zero-copy view over a ROS PointCloud2 binary buffer so m3pro_core stays ROS-agnostic.
struct PointCloud2View {
  const uint8_t* data{nullptr};
  uint32_t width{0};
  uint32_t height{0};
  uint32_t point_step{0};
  uint32_t row_step{0};
  int32_t x_offset{-1};
  int32_t y_offset{-1};
  int32_t z_offset{-1};
  int32_t rgb_offset{-1};
  bool has_rgb{false};
  bool is_bigendian{false};

  constexpr bool valid() const noexcept {
    constexpr uint32_t kMinXyzBytes = 12U;
    return data != nullptr && width > 0 && height > 0 && point_step >= kMinXyzBytes &&
           row_step >= width * point_step && x_offset >= 0 && y_offset >= 0 && z_offset >= 0;
  }

  float read_coord(const uint8_t* const pt, const int32_t offset) const noexcept {
    uint32_t raw = 0;
    std::memcpy(&raw, pt + offset, sizeof(raw));
    if (is_bigendian) {
      raw = __builtin_bswap32(raw);
    }
    float out = 0.0f;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
  }
};

// Abstract 2D camera object detector port (swappable: HSV, ONNX/TensorRT RT-DETR, YOLO, mocks).
class IBlockDetector2D {
 public:
  virtual ~IBlockDetector2D() = default;
  virtual std::string_view backend_name() const noexcept = 0;
  virtual Status configure_frame(
      const int width, const int height, const DetectorParams& params) noexcept {
    (void)width;
    (void)height;
    (void)params;
    return Status::success();
  }
  virtual std::span<const uint16_t> last_component_labels() const noexcept { return {}; }
  virtual bool detect(
      std::span<const uint8_t> image_bytes,
      int width,
      int height,
      int step_bytes,
      ColorId query_color,
      FixedVec<Detection2D, 16>& out,
      bool is_rgb = false) noexcept = 0;
};

// Abstract 3D pointcloud cluster/object detector port (swappable: grid_euclidean, euclidean_3d).
class IPointCloudDetector3D {
 public:
  virtual ~IPointCloudDetector3D() = default;
  virtual std::string_view backend_name() const noexcept = 0;
  virtual Status validate_config(const CalibrationConfig& calib) const noexcept = 0;
  virtual bool detect_clusters(
      const PointCloud2View& cloud,
      const CameraIntrinsics& color_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      ColorId query_color,
      const Detection2D* roi_bbox,
      uint64_t stamp_ns,
      uint64_t trace_id,
      FixedVec<BlockMeasurement3D, kMaxClusters3D>& out_clusters) noexcept = 0;
};

// Abstract 2.5D depth-image pose estimator & jaw verifier port.
class IDepthPoseEstimator3D {
 public:
  virtual ~IDepthPoseEstimator3D() = default;
  virtual std::string_view backend_name() const noexcept = 0;
  virtual bool estimate_block_pose(
      const Detection2D& det,
      std::span<const uint16_t> component_labels,
      int label_width,
      int label_height,
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      uint64_t stamp_ns,
      uint64_t trace_id,
      BlockMeasurement3D& out) noexcept = 0;
  virtual bool verify_object_in_jaws(
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      double& valid_ratio_out) const noexcept = 0;
  virtual bool verify_object_in_jaws_pointcloud(
      const PointCloud2View& cloud,
      const ArmConfigurationSnapshot& arm_snapshot,
      uint32_t& occupied_points_out) const noexcept {
    (void)cloud;
    (void)arm_snapshot;
    occupied_points_out = 0;
    return false;
  }
};

// Factory instantiating validated 2D/3D perception backends from YAML/ROS backend names.
class PerceptionFactory {
 public:
  static Result<std::unique_ptr<IBlockDetector2D>> create_detector_2d(std::string_view backend);
  static Result<std::unique_ptr<IPointCloudDetector3D>> create_pointcloud_detector_3d(
      std::string_view backend,
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr);
  static Result<std::unique_ptr<IDepthPoseEstimator3D>> create_depth_estimator_3d(
      std::string_view backend,
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr);
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_INTERFACES_HPP_
