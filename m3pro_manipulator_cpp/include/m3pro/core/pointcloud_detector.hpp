#ifndef M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_
#define M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_

#include <array>
#include <cstdint>
#include <memory>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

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
};

// Fixed-capacity, zero-allocation 3D floor removal + Euclidean cluster/cylinder detector.
class PointCloudClusterDetector3D {
 public:
  static constexpr std::size_t kGridCellsPerAxis = 64U;
  static constexpr std::size_t kGridCellCount = kGridCellsPerAxis * kGridCellsPerAxis;
  static constexpr std::size_t kMaxPoints = 2048U;
  static constexpr std::size_t kMaxClusters = 16U;

  PointCloudClusterDetector3D() = default;

  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr) noexcept;

  bool detect_clusters(
      const PointCloud2View& cloud,
      const CameraIntrinsics& color_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      ColorId query_color,
      const Detection2D* roi_bbox,
      uint64_t stamp_ns,
      uint64_t trace_id,
      FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept;

 private:
  struct CloudSample {
    Eigen::Vector3d p_base{Eigen::Vector3d::Zero()};
    Eigen::Vector3d p_cam{Eigen::Vector3d::Zero()};
    uint8_t color_mask{0};
  };

  void reset_grid(std::size_t n_touched) noexcept;
  uint16_t cluster_foreground_grid(std::size_t n_touched, uint32_t min_cluster_points) noexcept;
  void summarize_clusters(
      const CameraIntrinsics& color_intr,
      const PointCloud2View& cloud,
      ColorId query_color,
      const Detection2D* roi_bbox,
      double z_floor,
      uint16_t n_clusters,
      uint64_t stamp_ns,
      uint64_t trace_id,
      FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept;

  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};

  FixedVec<CloudSample, kMaxPoints> samples_{};
  FixedVec<double, kMaxPoints> floor_z_samples_{};
  FixedVec<uint16_t, kMaxPoints> fg_sample_indices_{};
  FixedVec<uint16_t, kMaxPoints> fg_cell_indices_{};
  FixedVec<Eigen::Vector3d, kMaxPoints> cluster_pts_{};
  FixedVec<double, kMaxPoints> z_scratch_{};
  std::array<uint16_t, kGridCellCount> cell_pts_{};
  std::array<uint16_t, kGridCellCount> cell_cluster_{};
  std::array<uint16_t, kGridCellCount> touched_cells_{};
  std::array<uint16_t, kGridCellCount> bfs_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_
