#ifndef M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_
#define M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "m3pro/core/pointcloud_detector.hpp"

namespace m3pro::core {

// Zero-allocation true 3D metric radius-graph Euclidean cluster detector implementing IPointCloudDetector3D.
class Euclidean3DClusterDetector final : public PointCloudClusterDetector3D {
 public:
  static constexpr std::size_t kMaxGraphPoints = 512U;

  Euclidean3DClusterDetector() = default;

  std::string_view backend_name() const noexcept override { return "euclidean_3d"; }
  Status validate_config(const CalibrationConfig& calib) const noexcept override;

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
  std::array<uint16_t, kMaxGraphPoints> graph_fg_idx_{};
  std::array<uint16_t, kMaxGraphPoints> graph_label_{};
  std::array<uint16_t, kMaxGraphPoints> graph_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_EUCLIDEAN_3D_DETECTOR_HPP_
