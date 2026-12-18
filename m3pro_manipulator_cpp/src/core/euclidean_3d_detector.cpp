#include "m3pro/core/euclidean_3d_detector.hpp"

#include <algorithm>

namespace m3pro::core {

Status Euclidean3DClusterDetector::validate_config(const CalibrationConfig& calib) const noexcept {
  const PointCloudParams& pc = calib.pointcloud;
  if (pc.sample_stride == 0 || pc.min_cluster_points < 3 ||
      pc.cluster_radius_m < 0.005 || pc.cluster_radius_m > 0.25 ||
      pc.min_x_base_m >= pc.max_x_base_m || pc.max_abs_y_base_m <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid euclidean_3d pointcloud config");
  }
  return Status::success();
}

bool Euclidean3DClusterDetector::detect_clusters(
    const PointCloud2View& cloud,
    const CameraIntrinsics& color_intr,
    const ArmConfigurationSnapshot& arm_snapshot,
    const ColorId query_color,
    const Detection2D* const roi_bbox,
    const uint64_t stamp_ns,
    const uint64_t trace_id,
    FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept {
  out_clusters.clear();
  double z_floor = 0.0;
  std::size_t n_touched = 0;
  if (!prepare_foreground(cloud, color_intr, arm_snapshot, roi_bbox, false, z_floor, n_touched)) {
    return false;
  }

  // Uniformly stride above-floor voxels into kMaxGraphPoints for fixed-time O(N^2) radius BFS.
  const PointCloudParams& pc = kin_->calibration().pointcloud;
  const std::size_t n_fg = fg_sample_indices_.size();
  const std::size_t stride = std::max<std::size_t>(1U, (n_fg + kMaxGraphPoints - 1U) / kMaxGraphPoints);
  std::size_t n_graph = 0;
  for (std::size_t fi = 0; fi < n_fg && n_graph < kMaxGraphPoints; fi += stride) {
    graph_fg_idx_[n_graph] = static_cast<uint16_t>(fi);
    graph_label_[n_graph] = 0U;
    ++n_graph;
  }

  // Label connected components whose 3D Euclidean pair distance <= cluster_radius_m.
  const double r2 = pc.cluster_radius_m * pc.cluster_radius_m;
  const std::size_t min_pts = std::max<std::size_t>(3U, (pc.min_cluster_points + stride - 1U) / stride);
  uint16_t n_clusters = 0;
  uint16_t temp_label = kMaxClusters + 1U;
  for (std::size_t i = 0; i < n_graph; ++i) {
    if (graph_label_[i] != 0U) {
      continue;
    }
    std::size_t qh = 0, qt = 0;
    graph_label_[i] = temp_label;
    graph_queue_[qt++] = static_cast<uint16_t>(i);
    while (qh < qt) {
      const uint16_t cur = graph_queue_[qh++];
      const Eigen::Vector3d& p_cur = samples_[fg_sample_indices_[graph_fg_idx_[cur]]].p_base;
      for (std::size_t j = 0; j < n_graph; ++j) {
        if (graph_label_[j] != 0U) {
          continue;
        }
        const Eigen::Vector3d& p_nb = samples_[fg_sample_indices_[graph_fg_idx_[j]]].p_base;
        if ((p_cur - p_nb).squaredNorm() <= r2) {
          graph_label_[j] = temp_label;
          graph_queue_[qt++] = static_cast<uint16_t>(j);
        }
      }
    }
    if (qt >= min_pts && n_clusters < kMaxClusters) {
      const uint16_t cid = ++n_clusters;
      for (std::size_t qi = 0; qi < qt; ++qi) {
        graph_label_[graph_queue_[qi]] = cid;
      }
    }
    ++temp_label;
  }

  fg_labels_.resize(n_fg);
  std::fill(fg_labels_.begin(), fg_labels_.end(), static_cast<uint16_t>(0U));
  for (std::size_t gi = 0; gi < n_graph; ++gi) {
    const uint16_t lbl = graph_label_[gi];
    if (lbl >= 1U && lbl <= n_clusters) {
      fg_labels_[graph_fg_idx_[gi]] = lbl;
    }
  }
  summarize_labeled_clusters(
      color_intr, cloud, query_color, roi_bbox, z_floor, fg_labels_.span(), n_clusters, stamp_ns,
      trace_id, out_clusters);
  return !out_clusters.empty();
}

}  // namespace m3pro::core
