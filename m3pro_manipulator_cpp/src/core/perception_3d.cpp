#include "m3pro/core/perception_3d.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace m3pro::core {

void DepthPoseEstimator3D::init(
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<ITracer> tracer,
    std::shared_ptr<PipelineMetrics> metrics) noexcept {
  kin_ = std::move(kinematics);
  tracer_ = std::move(tracer);
  metrics_ = std::move(metrics);
}

bool DepthPoseEstimator3D::estimate_block_pose(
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
    BlockMeasurement3D& out) noexcept {
  constexpr int kFallbackBboxMarginPct = 15;
  constexpr int kPercentDivisor = 100;
  constexpr int kMaxPixelSamplesTarget = 1600;
  constexpr std::size_t kMinValidDepthSamples = 5;
  constexpr float kMinMadDepthGateM = 0.035f;
  constexpr float kMadSigmaMult = 3.0f;
  constexpr std::size_t kTopZNum = 9;
  constexpr std::size_t kTopZDen = 10;
  constexpr double kInitProjBound = 1e9;

  out = BlockMeasurement3D{};
  if (kin_ == nullptr || !kin_->initialized() || !depth.valid() || !color_intr.valid()) {
    return false;
  }

  const CalibrationConfig& calib = kin_->calibration();
  const bool use_mask =
      (det.component_id > 0 && label_width == color_intr.width && label_height == color_intr.height &&
       component_labels.size() >=
           static_cast<std::size_t>(label_width) * static_cast<std::size_t>(label_height));

  int x_start = std::clamp(det.x1, 0, color_intr.width - 1);
  int x_end = std::clamp(det.x2, 0, color_intr.width - 1);
  int y_start = std::clamp(det.y1, 0, color_intr.height - 1);
  int y_end = std::clamp(det.y2, 0, color_intr.height - 1);
  if (!use_mask) {
    // Without per-pixel segmentation, shrink box inward to suppress background floor bleed.
    const int margin_x = (x_end - x_start) * kFallbackBboxMarginPct / kPercentDivisor;
    const int margin_y = (y_end - y_start) * kFallbackBboxMarginPct / kPercentDivisor;
    x_start = std::min(x_end, x_start + margin_x);
    x_end = std::max(x_start, x_end - margin_x);
    y_start = std::min(y_end, y_start + margin_y);
    y_end = std::max(y_start, y_end - margin_y);
  }

  // Subsample large blobs so samples stay inside fixed-capacity scratch buffers (zero heap alloc).
  const int total_box = (x_end - x_start + 1) * (y_end - y_start + 1);
  int stride = 1;
  while ((total_box / (stride * stride)) > kMaxPixelSamplesTarget) {
    ++stride;
  }

  depth_scratch_.clear();
  pixel_samples_.clear();
  for (int y = y_start; y <= y_end; y += stride) {
    const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(label_width);
    for (int x = x_start; x <= x_end; x += stride) {
      if (use_mask && component_labels[row_off + static_cast<std::size_t>(x)] != det.component_id) {
        continue;
      }
      int ud = 0, vd = 0;
      if (!map_color_to_depth_pixel(
              static_cast<double>(x), static_cast<double>(y), color_intr, depth_intr,
              depth.width, depth.height, ud, vd)) {
        continue;
      }
      const float d_m = read_depth_meters(depth, ud, vd);
      if (d_m < static_cast<float>(calib.min_depth_m) ||
          d_m > static_cast<float>(calib.max_depth_m)) {
        continue;
      }
      depth_scratch_.try_push(d_m);
      pixel_samples_.try_push(PixelDepthSample{static_cast<double>(x), static_cast<double>(y), d_m});
    }
  }

  if (pixel_samples_.size() < kMinValidDepthSamples) {
    if (tracer_ != nullptr) {
      tracer_->record(TraceEvent{
          trace_id, 0, stamp_ns, StageId::kDepthDeproject, StatusCode::kInvalidDepth,
          {static_cast<double>(pixel_samples_.size()), det.cx, det.cy, 0.0}});
    }
    return false;
  }

  // Filter outliers via median absolute deviation (MAD) around block median depth.
  const std::size_t mid = depth_scratch_.size() / 2;
  std::nth_element(depth_scratch_.begin(), depth_scratch_.begin() + mid, depth_scratch_.end());
  const float med_depth = depth_scratch_[mid];
  for (std::size_t i = 0; i < depth_scratch_.size(); ++i) {
    depth_scratch_[i] = std::fabs(depth_scratch_[i] - med_depth);
  }
  std::nth_element(depth_scratch_.begin(), depth_scratch_.begin() + mid, depth_scratch_.end());
  const float depth_gate = std::max(kMinMadDepthGateM, kMadSigmaMult * depth_scratch_[mid]);

  pts_base_.clear();
  Eigen::Vector3d cam_sum = Eigen::Vector3d::Zero();
  uint32_t cam_count = 0;
  for (std::size_t i = 0; i < pixel_samples_.size(); ++i) {
    const PixelDepthSample& ps = pixel_samples_[i];
    if (std::fabs(ps.depth_m - med_depth) > depth_gate) {
      continue;
    }
    const double z = static_cast<double>(ps.depth_m);
    const Eigen::Vector3d p_cam(
        (ps.u_c - color_intr.cx) * z / color_intr.fx,
        (ps.v_c - color_intr.cy) * z / color_intr.fy, z);
    pts_base_.try_push(kin_->camera_optical_to_base(p_cam, arm_snapshot.cam_optical_pose_base));
    cam_sum += p_cam;
    ++cam_count;
  }
  if (pts_base_.size() < kMinValidDepthSamples) {
    return false;
  }

  const double floor_cut = calib.floor_z_m + calib.floor_margin_m;
  fg_pts_base_.clear();
  for (std::size_t i = 0; i < pts_base_.size(); ++i) {
    if (pts_base_[i].z() > floor_cut) {
      fg_pts_base_.try_push(pts_base_[i]);
    }
  }
  const auto& active_pts = (fg_pts_base_.size() >= kMinValidDepthSamples) ? fg_pts_base_ : pts_base_;

  Eigen::Vector3d mean_base = Eigen::Vector3d::Zero();
  z_scratch_.clear();
  for (std::size_t i = 0; i < active_pts.size(); ++i) {
    mean_base += active_pts[i];
    z_scratch_.try_push(active_pts[i].z());
  }
  const double inv_n = 1.0 / static_cast<double>(active_pts.size());
  mean_base *= inv_n;
  // Use 90th-percentile Z for top surface estimate to resist stray depth spikes.
  const std::size_t p90 = (z_scratch_.size() * kTopZNum) / kTopZDen;
  std::nth_element(z_scratch_.begin(), z_scratch_.begin() + p90, z_scratch_.end());
  const double top_z = z_scratch_[p90];

  double cov_xx = 0.0, cov_xy = 0.0, cov_yy = 0.0;
  for (std::size_t i = 0; i < active_pts.size(); ++i) {
    const double dx = active_pts[i].x() - mean_base.x();
    const double dy = active_pts[i].y() - mean_base.y();
    cov_xx += dx * dx;
    cov_xy += dx * dy;
    cov_yy += dy * dy;
  }
  // Analytic 2x2 PCA principal orientation modulo 180-deg rectangle symmetry.
  const double yaw_rad =
      wrap_angle_half_pi(0.5 * std::atan2(2.0 * cov_xy * inv_n, (cov_xx - cov_yy) * inv_n));
  const double cu = std::cos(yaw_rad), su = std::sin(yaw_rad);

  double min_maj = kInitProjBound, max_maj = -kInitProjBound;
  double min_min = kInitProjBound, max_min = -kInitProjBound;
  for (std::size_t i = 0; i < active_pts.size(); ++i) {
    const double dx = active_pts[i].x() - mean_base.x();
    const double dy = active_pts[i].y() - mean_base.y();
    const double proj_maj = dx * cu + dy * su;
    const double proj_min = -dx * su + dy * cu;
    min_maj = std::min(min_maj, proj_maj);
    max_maj = std::max(max_maj, proj_maj);
    min_min = std::min(min_min, proj_min);
    max_min = std::max(max_min, proj_min);
  }

  out.valid = true;
  out.color = det.color;
  out.centroid_base = mean_base;
  out.centroid_cam = cam_sum / static_cast<double>(cam_count);
  out.euclidean_distance_m = out.centroid_cam.norm();
  out.horizontal_range_m = std::hypot(mean_base.x(), mean_base.y());
  out.yaw_base_rad = yaw_rad;
  out.length_m = std::max(0.0, max_maj - min_maj);
  out.width_m = std::max(0.0, max_min - min_min);
  out.top_z_base_m = top_z;
  out.confidence = det.confidence;
  out.u_px = static_cast<int>(std::lround(det.cx));
  out.v_px = static_cast<int>(std::lround(det.cy));
  out.valid_depth_points = static_cast<uint32_t>(active_pts.size());
  out.stamp_ns = stamp_ns;

  if (metrics_ != nullptr) {
    metrics_->detections_valid.fetch_add(1, std::memory_order_relaxed);
  }
  if (tracer_ != nullptr) {
    tracer_->record(TraceEvent{
        trace_id, 0, stamp_ns, StageId::kPcaPose, StatusCode::kOk,
        {out.centroid_base.x(), out.centroid_base.y(), out.centroid_base.z(), out.yaw_base_rad}});
  }
  return true;
}

}  // namespace m3pro::core
