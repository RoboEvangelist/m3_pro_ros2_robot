#include "m3pro/core/pointcloud_detector.hpp"

#include <algorithm>
#include <cmath>

#include "m3pro/core/perception_3d.hpp"

namespace m3pro::core {

uint16_t PointCloudClusterDetector3D::cluster_foreground_grid(
    const std::size_t n_touched, const uint32_t min_cluster_points) noexcept {
  constexpr int kGridMax = static_cast<int>(kGridCellsPerAxis) - 1;
  uint16_t n_clusters = 0;
  uint16_t temp_label = kMaxClusters + 1U;
  // Connected-components 8-neighbor BFS over non-empty BEV cells to group objects.
  for (std::size_t ti = 0; ti < n_touched; ++ti) {
    const uint16_t start = touched_cells_[ti];
    if (cell_cluster_[start] != 0U) {
      continue;
    }
    std::size_t qh = 0, qt = 0;
    uint32_t comp_pts = 0;
    cell_cluster_[start] = temp_label;
    bfs_queue_[qt++] = start;
    while (qh < qt) {
      const uint16_t cur = bfs_queue_[qh++];
      comp_pts += cell_pts_[cur];
      const int cy = static_cast<int>(cur / kGridCellsPerAxis);
      const int cx = static_cast<int>(cur % kGridCellsPerAxis);
      for (int dy = -1; dy <= 1; ++dy) {
        const int ny = cy + dy;
        if (ny < 0 || ny > kGridMax) {
          continue;
        }
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = cx + dx;
          if (nx < 0 || nx > kGridMax) {
            continue;
          }
          const uint16_t nb = static_cast<uint16_t>(ny * static_cast<int>(kGridCellsPerAxis) + nx);
          if (cell_pts_[nb] > 0U && cell_cluster_[nb] == 0U) {
            cell_cluster_[nb] = temp_label;
            bfs_queue_[qt++] = nb;
          }
        }
      }
    }
    if (comp_pts >= min_cluster_points && n_clusters < kMaxClusters) {
      const uint16_t cid = ++n_clusters;
      for (std::size_t qi = 0; qi < qt; ++qi) {
        cell_cluster_[bfs_queue_[qi]] = cid;
      }
    }
    ++temp_label;
  }
  return n_clusters;
}

void PointCloudClusterDetector3D::summarize_labeled_clusters(
    const CameraIntrinsics& color_intr,
    const PointCloud2View& cloud,
    const ColorId query_color,
    const Detection2D* const roi_bbox,
    const double z_floor,
    const std::span<const uint16_t> fg_labels,
    const uint16_t n_clusters,
    const uint64_t stamp_ns,
    const uint64_t trace_id,
    FixedVec<BlockMeasurement3D, kMaxClusters>& out_clusters) noexcept {
  constexpr uint32_t kColorHitDivisor = 4U;
  const CalibrationConfig& calib = kin_->calibration();
  const PointCloudParams& pc = calib.pointcloud;
  const uint8_t target_bit =
      (query_color != ColorId::kAny) ? static_cast<uint8_t>(1U << static_cast<uint8_t>(query_color)) : 0U;

  constexpr uint8_t kSkinMaskBit = 0x80U;
  for (uint16_t cid = 1U; cid <= n_clusters; ++cid) {
    cluster_pts_.clear();
    Eigen::Vector3d cam_sum = Eigen::Vector3d::Zero();
    uint32_t color_hits = 0, skin_hits = 0;
    double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9, max_abs_y = 0.0;
    for (std::size_t fi = 0; fi < fg_sample_indices_.size() && fi < fg_labels.size(); ++fi) {
      if (fg_labels[fi] != cid) {
        continue;
      }
      const CloudSample& s = samples_[fg_sample_indices_[fi]];
      cluster_pts_.try_push(s.p_base);
      cam_sum += s.p_cam;
      min_x = std::min(min_x, s.p_base.x()); max_x = std::max(max_x, s.p_base.x());
      min_y = std::min(min_y, s.p_base.y()); max_y = std::max(max_y, s.p_base.y());
      max_abs_y = std::max(max_abs_y, std::fabs(s.p_base.y()));
      if ((s.color_mask & kSkinMaskBit) != 0U) ++skin_hits;
      if (target_bit != 0U && (s.color_mask & target_bit) != 0U) {
        ++color_hits;
      }
    }
    if (cluster_pts_.size() < pc.min_cluster_points) {
      continue;
    }
    if (cloud.has_rgb && query_color != ColorId::kAny &&
        color_hits * kColorHitDivisor < static_cast<uint32_t>(cluster_pts_.size())) {
      continue;
    }
    // Compute 3D PCA box relative to the local tilted floor estimate under the cluster center.
    BlockMeasurement3D cand{};
    const double local_z_floor = eval_floor_z(0.5 * (min_x + max_x), 0.5 * (min_y + max_y));
    (void)z_floor;
    if (!DepthPoseEstimator3D::summarize_cluster_3d(
            *kin_, std::span<const Eigen::Vector3d>(cluster_pts_.data(), cluster_pts_.size()),
            z_scratch_, cand, local_z_floor)) {
      continue;
    }
    const double height_above_floor = cand.top_z_base_m - local_z_floor;
    cand.height_m = height_above_floor;
    if (height_above_floor < pc.min_object_height_m || height_above_floor > pc.max_object_height_m ||
        std::max(cand.length_m, cand.width_m) > pc.max_cluster_extent_m) {
      continue;
    }
    cand.centroid_cam = cam_sum / static_cast<double>(cluster_pts_.size());
    cand.euclidean_distance_m = cand.centroid_cam.norm();
    cand.color = query_color;
    if (color_intr.valid() && cand.centroid_cam.z() > 0.0) {
      cand.u_px = static_cast<int>(std::lround(
          color_intr.fx * (cand.centroid_cam.x() / cand.centroid_cam.z()) + color_intr.cx));
      cand.v_px = static_cast<int>(std::lround(
          color_intr.fy * (cand.centroid_cam.y() / cand.centroid_cam.z()) + color_intr.cy));
    }
    if (roi_bbox != nullptr && color_intr.valid() &&
        (cand.u_px < roi_bbox->x1 - static_cast<int>(pc.bbox_margin_px) ||
         cand.u_px > roi_bbox->x2 + static_cast<int>(pc.bbox_margin_px) ||
         cand.v_px < roi_bbox->y1 - static_cast<int>(pc.bbox_margin_px) ||
         cand.v_px > roi_bbox->y2 + static_cast<int>(pc.bbox_margin_px))) {
      continue;
    }
    cand.confidence = std::clamp(
        static_cast<double>(cluster_pts_.size()) / static_cast<double>(pc.min_cluster_points * 4U),
        0.5, 1.0);
    if (pc.human_guard_enabled) {
      const bool border_limb =
          (min_x <= pc.min_x_base_m + pc.workspace_border_margin_m) ||
          (max_x >= pc.max_x_base_m - pc.workspace_border_margin_m) ||
          (max_abs_y >= pc.max_abs_y_base_m - pc.workspace_border_margin_m) ||
          (height_above_floor >= pc.max_object_height_m - pc.workspace_border_margin_m);
      const bool skin_like = cloud.has_rgb &&
          (static_cast<double>(skin_hits) >= pc.skin_veto_ratio_max * static_cast<double>(cluster_pts_.size()));
      cand.human_part_suspected = border_limb || skin_like;
    }
    cand.stamp_ns = stamp_ns;
    out_clusters.try_push(cand);
    if (metrics_ != nullptr) {
      metrics_->detections_valid.fetch_add(1, std::memory_order_relaxed);
    }
    if (tracer_ != nullptr) {
      tracer_->record(TraceEvent{
          trace_id, 0, stamp_ns, StageId::kPcaPose, StatusCode::kOk,
          {cand.centroid_base.x(), cand.centroid_base.y(), cand.centroid_base.z(), cand.yaw_base_rad}});
    }
  }
}

}  // namespace m3pro::core
