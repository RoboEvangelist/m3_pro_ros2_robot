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

/**
 *  Fixed-capacity, zero-allocation 3D pointcloud cluster detector combining asymmetric IRLS
 *  tilted floor removal with 2D spatial-grid BFS clustering and 3D PCA summarization.
 */
class PointCloudClusterDetector3D : public IPointCloudDetector3D {
 public:
  // BEV workspace occupancy grid dimension per axis (64 x 64 = 4096 cells).
  static constexpr std::size_t kGridCellsPerAxis = 64U;
  // Total flat BEV grid cell count.
  static constexpr std::size_t kGridCellCount = kGridCellsPerAxis * kGridCellsPerAxis;
  // Maximum downsampled 3D workspace points buffered per scan.
  static constexpr std::size_t kMaxPoints = 2048U;
  // Maximum number of 3D clusters output per scan.
  static constexpr std::size_t kMaxClusters = kMaxClusters3D;

  /** Construct an uninitialized 3D pointcloud cluster detector. */
  PointCloudClusterDetector3D() = default;

  /** Return "grid_euclidean" backend identifier string. */
  std::string_view backend_name() const noexcept override { return "grid_euclidean"; }

  /** Validate pointcloud stride, cell resolution, height, and extent bounds in calib. */
  Status validate_config(const CalibrationConfig& calib) const noexcept override;

  /**
   *  Bind initialized kinematics calibration and optional observability sinks.
   *  @param  kinematics  Shared M3ProKinematics instance.
   *  @param  tracer      Optional trace ring buffer.
   *  @param  metrics     Optional pipeline counter block.
   */
  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<ITracer> tracer = nullptr,
      std::shared_ptr<PipelineMetrics> metrics = nullptr) noexcept;

  /** Segment above-floor clusters from raw optical PointCloud2 points into base_link boxes. */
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
  /** Pre-allocated sample pairing base_link coords, camera coords, and RGB HSV bitmask. */
  struct CloudSample {
    Eigen::Vector3d p_base{Eigen::Vector3d::Zero()};
    Eigen::Vector3d p_cam{Eigen::Vector3d::Zero()};
    uint8_t color_mask{0};
  };

  /** Filter incoming cloud points into workspace crop bounds and classify HSV bitmasks. */
  void collect_workspace_samples(
      const PointCloud2View& cloud,
      const ArmConfigurationSnapshot& arm_snapshot,
      double floor_band_m) noexcept;

  /** Fit z = c0 + cx*x + cy*y tilted floor plane using 3-pass asymmetric IRLS regression. */
  void fit_floor_plane(double median_z, double max_band_m) noexcept;

  /** Evaluate fitted floor Z height (m) at base_link planar coordinates (x, y). */
  double eval_floor_z(double x, double y) const noexcept {
    return floor_intercept_z_ + floor_slope_x_ * x + floor_slope_y_ * y;
  }

  /** Build foreground point mask (above tilted floor and optional 2D ROI frustum). */
  bool prepare_foreground(
      const PointCloud2View& cloud,
      const CameraIntrinsics& color_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      const Detection2D* roi_bbox,
      bool fill_grid,
      double& z_floor_out,
      std::size_t& n_touched_out) noexcept;

  /** Clear only touched BEV cells in O(n_touched) between frames. */
  void reset_grid(std::size_t n_touched) noexcept;

  /** Label connected components in occupied BEV cells via 8-neighbor BFS. */
  uint16_t cluster_foreground_grid(std::size_t n_touched, uint32_t min_cluster_points) noexcept;

  /** Summarize labeled clusters via 3D PCA, check skin/border vetoes, and populate outputs. */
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

  // Dependencies and fitted floor plane coefficients z = intercept + slope_x*x + slope_y*y (m).
  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<ITracer> tracer_{};
  std::shared_ptr<PipelineMetrics> metrics_{};
  double floor_intercept_z_{0.0};
  double floor_slope_x_{0.0};
  double floor_slope_y_{0.0};

  // Pre-allocated workspace/grid scratch buffers preserving zero dynamic allocations.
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
