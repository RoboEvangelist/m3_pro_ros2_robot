#ifndef M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_
#define M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_

#include <array>
#include <cstdint>
#include <memory>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_interfaces.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

// Fixed-capacity, zero-allocation 3D floor removal + BEV grid Euclidean cluster detector.
class PointCloudClusterDetector3D : public IPointCloudDetector3D {
 public:
  static constexpr std::size_t kGridCellsPerAxis = 64U;
  static constexpr std::size_t kGridCellCount = kGridCellsPerAxis * kGridCellsPerAxis;
  static constexpr std::size_t kMaxPoints = 2048U;
  static constexpr std::size_t kMaxClusters = kMaxClusters3D;

  PointCloudClusterDetector3D() = default;

  std::string_view backend_name() const noexcept override { return "grid_euclidean"; }
  Status validate_config(const CalibrationConfig& calib) const noexcept override;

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
      FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept override;

 protected:
  struct CloudSample {
    Eigen::Vector3d p_base{Eigen::Vector3d::Zero()};
    Eigen::Vector3d p_cam{Eigen::Vector3d::Zero()};
    uint8_t color_mask{0};
  };

  void collect_workspace_samples(
      const PointCloud2View& cloud,
      const ArmConfigurationSnapshot& arm_snapshot,
      double floor_band_m) noexcept;
  void fit_floor_plane(double median_z, double max_band_m) noexcept;
  double eval_floor_z(double x, double y) const noexcept {
    return floor_intercept_z_ + floor_slope_x_ * x + floor_slope_y_ * y;
  }
  bool prepare_foreground(
      const PointCloud2View& cloud,
      const CameraIntrinsics& color_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      const Detection2D* roi_bbox,
      bool fill_grid,
      double& z_floor_out,
      std::size_t& n_touched_out) noexcept;
  void reset_grid(std::size_t n_touched) noexcept;
  uint16_t cluster_foreground_grid(std::size_t n_touched, uint32_t min_cluster_points) noexcept;
  void summarize_labeled_clusters(
      const CameraIntrinsics& color_intr,
      const PointCloud2View& cloud,
      ColorId query_color,
      const Detection2D* roi_bbox,
      double z_floor,
      std::span<const uint16_t> fg_labels,
      uint16_t n_clusters,
      uint64_t stamp_ns,
      uint64_t trace_id,
      FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept;

  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};
  double floor_intercept_z_{0.0};
  double floor_slope_x_{0.0};
  double floor_slope_y_{0.0};

  FixedVec<CloudSample, kMaxPoints> samples_{};
  FixedVec<double, kMaxPoints> floor_z_samples_{};
  FixedVec<uint16_t, kMaxPoints> fg_sample_indices_{};
  FixedVec<uint16_t, kMaxPoints> fg_cell_indices_{};
  FixedVec<uint16_t, kMaxPoints> fg_labels_{};
  FixedVec<Eigen::Vector3d, kMaxPoints> cluster_pts_{};
  FixedVec<double, kMaxPoints> z_scratch_{};
  std::array<uint16_t, kGridCellCount> cell_pts_{};
  std::array<uint16_t, kGridCellCount> cell_cluster_{};
  std::array<uint16_t, kGridCellCount> touched_cells_{};
  std::array<uint16_t, kGridCellCount> bfs_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_POINTCLOUD_DETECTOR_HPP_
