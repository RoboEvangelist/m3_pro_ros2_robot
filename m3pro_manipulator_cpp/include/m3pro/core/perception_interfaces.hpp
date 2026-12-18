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

// Maximum distinct 3D clusters emitted per PointCloud2 frame into fixed storage.
inline constexpr std::size_t kMaxClusters3D = 16U;

/**
 *  Zero-copy view over a ROS PointCloud2 byte payload keeping m3pro_core ROS-independent.
 */
struct PointCloud2View {
  // Pointer to raw packed PointCloud2 binary data buffer.
  const uint8_t* data{nullptr};
  // Organized width and height (1 for unorganized clouds) in points.
  uint32_t width{0};
  uint32_t height{0};
  // Byte stride between consecutive points and between image rows.
  uint32_t point_step{0};
  uint32_t row_step{0};
  // Byte field offsets for float32 XYZ and optional packed RGB/RGBA (-1 if absent).
  int32_t x_offset{-1};
  int32_t y_offset{-1};
  int32_t z_offset{-1};
  int32_t rgb_offset{-1};
  // Flags indicating packed color presence and big-endian wire encoding.
  bool has_rgb{false};
  bool is_bigendian{false};

  /**
   *  Verify binary buffer layout constraints and required float32 XYZ field offsets.
   *  @return True if data pointer, dimensions, row_step, and XYZ offsets are valid.
   */
  constexpr bool valid() const noexcept {
    constexpr uint32_t kMinXyzBytes = 12U;
    return data != nullptr && width > 0 && height > 0 && point_step >= kMinXyzBytes &&
           row_step >= width * point_step && x_offset >= 0 && y_offset >= 0 && z_offset >= 0;
  }

  /**
   *  Safely extract an unaligned float32 field value at byte offset inside point pt.
   *  @param  pt      Pointer to base byte of one PointCloud2 record.
   *  @param  offset  Field byte offset from pt (e.g., x_offset, y_offset, z_offset).
   *  @return Decoded IEEE-754 float value in meters.
   */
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

/**
 *  Abstract 2D camera object detector port (swappable across HSV, YOLO, RT-DETR, or mocks).
 */
class IBlockDetector2D {
 public:
  /** Virtual destructor for 2D detector implementations. */
  virtual ~IBlockDetector2D() = default;

  /** Return identifier string for the active 2D detection backend. */
  virtual std::string_view backend_name() const noexcept = 0;

  /**
   *  Pre-size scratch buffers for the incoming image geometry and detector thresholds.
   *  @param  width   Image width in pixels.
   *  @param  height  Image height in pixels.
   *  @param  params  Detector thresholds and HSV bands from calibration YAML.
   *  @return Status::success() when ready for zero-alloc detect() calls.
   */
  virtual Status configure_frame(
      const int width, const int height, const DetectorParams& params) noexcept {
    (void)width;
    (void)height;
    (void)params;
    return Status::success();
  }

  /**
   *  Return optional per-pixel component label map from the last detect() call.
   *  @return Read-only span of uint16_t component IDs (empty if backend emits boxes only).
   */
  virtual std::span<const uint16_t> last_component_labels() const noexcept { return {}; }

  /**
   *  Detect 2D candidate objects in a raw RGB8 or BGR8 image frame.
   *  @param  image_bytes  Contiguous image pixel buffer view.
   *  @param  width        Image width in pixels.
   *  @param  height       Image height in pixels.
   *  @param  step_bytes   Row byte stride.
   *  @param  query_color  Color filter query (kAny accepts all configured colors).
   *  @param  out          Fixed-capacity output vector populated with detected boxes.
   *  @param  is_rgb       True when encoding is rgb8; false for bgr8.
   *  @return True if at least one valid detection was appended to out.
   */
  virtual bool detect(
      std::span<const uint8_t> image_bytes,
      int width,
      int height,
      int step_bytes,
      ColorId query_color,
      FixedVec<Detection2D, 16>& out,
      bool is_rgb = false) noexcept = 0;
};

/**
 *  Abstract 3D pointcloud segmentation and PCA cluster localization port.
 */
class IPointCloudDetector3D {
 public:
  /** Virtual destructor for 3D pointcloud detector implementations. */
  virtual ~IPointCloudDetector3D() = default;

  /** Return identifier string for the active 3D pointcloud clustering backend. */
  virtual std::string_view backend_name() const noexcept = 0;

  /** Validate backend-specific pointcloud configuration parameters. */
  virtual Status validate_config(const CalibrationConfig& calib) const noexcept = 0;

  /**
   *  Fit floor plane, segment above-floor clusters, and output base_link 3D measurements.
   *  @param  cloud         Zero-copy view into incoming camera PointCloud2 buffer.
   *  @param  color_intr    Pinhole intrinsics for optional 2D ROI frustum projection.
   *  @param  arm_snapshot  Robot FK snapshot providing camera pose in base_link.
   *  @param  query_color   Optional RGB color filter inside clusters (or kAny).
   *  @param  roi_bbox      Optional 2D ROI frustum constraint (or nullptr for full workspace).
   *  @param  stamp_ns      Capture timestamp in nanoseconds.
   *  @param  trace_id      Mission trace ID for observability records.
   *  @param  out_clusters  Fixed-capacity output array of localized 3D clusters.
   *  @return True when at least one valid graspable/trackable cluster is output.
   */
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

/**
 *  Abstract 2.5D depth-image block pose estimator and post-lift jaw occupancy verifier.
 */
class IDepthPoseEstimator3D {
 public:
  /** Virtual destructor for depth pose estimator implementations. */
  virtual ~IDepthPoseEstimator3D() = default;

  /** Return identifier string for the active depth pose backend. */
  virtual std::string_view backend_name() const noexcept = 0;

  /**
   *  Deproject depth samples inside a 2D detection into base_link and estimate 3D PCA pose.
   *  @param  det               2D candidate bounding box and optional component ID.
   *  @param  component_labels  Optional per-pixel mask matching det.component_id.
   *  @param  label_width       Label map width (px).
   *  @param  label_height      Label map height (px).
   *  @param  depth             Zero-copy view over aligned or unaligned depth image.
   *  @param  color_intr        Color camera intrinsics.
   *  @param  depth_intr        Depth camera intrinsics (defaults to color_intr when invalid).
   *  @param  arm_snapshot      Current arm FK snapshot containing cam_optical_pose_base.
   *  @param  stamp_ns          Capture timestamp (ns).
   *  @param  trace_id          Active supervisor trace ID.
   *  @param  out               Populated BlockMeasurement3D on success.
   *  @return True if valid 3D pose was reconstructed within depth and size bounds.
   */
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

  /**
   *  Verify object presence between closed jaws using close-range depth pixels.
   *  @param  depth            Raw depth image view.
   *  @param  color_intr       Color intrinsics.
   *  @param  depth_intr       Depth intrinsics.
   *  @param  arm_snapshot     Current arm snapshot supplying jaw center/axis.
   *  @param  valid_ratio_out  Output fraction of sampled jaw-ROI pixels matching range gate.
   *  @return True if valid ratio exceeds configured verification threshold.
   */
  virtual bool verify_object_in_jaws(
      const DepthImageView& depth,
      const CameraIntrinsics& color_intr,
      const CameraIntrinsics& depth_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      double& valid_ratio_out) const noexcept = 0;

  /**
   *  Optional 3D pointcloud-based post-lift jaw occupancy verification fallback.
   *  @param  cloud                Current optical PointCloud2 view.
   *  @param  arm_snapshot         Current arm FK snapshot.
   *  @param  occupied_points_out  Number of 3D points falling inside verify_jaw_radius_m.
   *  @return True if occupied_points_out meets minimum threshold.
   */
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

/**
 *  Factory constructing validated 2D detector, 3D pointcloud, and depth estimator backends.
 */
class PerceptionFactory {
 public:
  /** Instantiate a 2D detector backend ("hsv"). */
  static Result<std::unique_ptr<IBlockDetector2D>> create_detector_2d(std::string_view backend);

  /** Instantiate a 3D pointcloud detector backend ("grid_euclidean" or "euclidean_3d"). */
  static Result<std::unique_ptr<IPointCloudDetector3D>> create_pointcloud_detector_3d(
      std::string_view backend,
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr);

  /** Instantiate a 2.5D depth pose estimator backend ("pca_depth"). */
  static Result<std::unique_ptr<IDepthPoseEstimator3D>> create_depth_estimator_3d(
      std::string_view backend,
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr);
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_INTERFACES_HPP_
