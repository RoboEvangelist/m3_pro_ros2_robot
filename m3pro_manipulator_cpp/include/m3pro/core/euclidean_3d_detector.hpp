#ifndef M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_
#define M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "m3pro/core/pointcloud_detector.hpp"

namespace m3pro::core {

/**
 *  Zero-allocation true metric 3D radius-graph Euclidean cluster detector implementing
 *  IPointCloudDetector3D using fixed stack arrays without heap growth.
 */
class Euclidean3DClusterDetector final : public PointCloudClusterDetector3D {
 public:
  // Maximum foreground 3D points connected via O(N^2) metric radius graph per frame.
  static constexpr std::size_t kMaxGraphPoints = 512U;

  /** Construct an uninitialized metric 3D Euclidean cluster detector. */
  Euclidean3DClusterDetector() = default;

  /** Return "euclidean_3d" backend identifier string. */
  std::string_view backend_name() const noexcept override { return "euclidean_3d"; }

  /**
   *  Validate 3D clustering radius, point counts, and bounding limits in calib.
   *  @param  calib  Loaded CalibrationConfig instance.
   *  @return Status::success() when bounds satisfy Euclidean graph constraints.
   */
  Status validate_config(const CalibrationConfig& calib) const noexcept override;

  /**
   *  Segment above-floor foreground points via true 3D Euclidean distance BFS and PCA.
   *  @param  cloud         Zero-copy view into incoming PointCloud2 payload.
   *  @param  color_intr    Color pinhole intrinsics for optional ROI frustum projection.
   *  @param  arm_snapshot  Robot FK snapshot supplying camera pose in base_link.
   *  @param  query_color   Semantic ColorId filter (kAny accepts all clusters).
   *  @param  roi_bbox      Optional 2D ROI frustum box or nullptr.
   *  @param  stamp_ns      Capture timestamp in nanoseconds.
   *  @param  trace_id      Mission trace ID for observability records.
   *  @param  out_clusters  Fixed-capacity array receiving detected 3D object clusters.
   *  @return True if at least one valid cluster was output.
   */
  bool detect_clusters(
      const PointCloud2View& cloud,
      const CameraIntrinsics& color_intr,
      const ArmConfigurationSnapshot& arm_snapshot,
      ColorId query_color,
      const Detection2D* roi_bbox,
      uint64_t stamp_ns,
      uint64_t trace_id,
      FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept override;

 private:
  // Fixed-capacity foreground point index, BFS cluster label, and BFS queue storage.
  std::array<uint16_t, kMaxGraphPoints> graph_fg_idx_{};
  std::array<uint16_t, kMaxGraphPoints> graph_label_{};
  std::array<uint16_t, kMaxGraphPoints> graph_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_
