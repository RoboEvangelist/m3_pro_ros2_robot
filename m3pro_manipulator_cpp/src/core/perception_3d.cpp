#include "m3pro/core/perception_3d.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace m3pro::core {

namespace {

double anchor_floor_grasp_z(
    const CalibrationConfig& calib, const double raw_mean_z, const double min_z,
    const double top_z, const double z_floor_m, const bool use_radial_left_right) noexcept {
  constexpr double kFloorAnchorMaxMinZFrac = 0.5;
  const double floor_ref = std::isfinite(z_floor_m) ? z_floor_m : calib.floor_z_m;
  const double height_above_floor = top_z - floor_ref;
  const double min_safe_grasp_z = std::max(
      calib.floor_z_m + calib.floor_margin_m,
      calib.workspace.min_grasp_z_m - std::min(0.0, calib.workspace.grasp_z_offset_m));
  if (min_z <= floor_ref + kFloorAnchorMaxMinZFrac * calib.pointcloud.max_object_height_m &&
      height_above_floor > calib.floor_margin_m &&
      height_above_floor <= calib.pointcloud.max_object_height_m &&
      (use_radial_left_right || floor_ref < calib.floor_z_m - calib.floor_margin_m ||
       raw_mean_z < min_safe_grasp_z)) {
    const double z_mid = calib.floor_z_m + 0.5 * height_above_floor;
    return std::clamp(
        z_mid, min_safe_grasp_z, std::max(min_safe_grasp_z, calib.floor_z_m + height_above_floor));
  }
  return raw_mean_z;
}

}  // namespace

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

  // Unproject inlier depth pixels via color intrinsics into base_link through calibrated hand-eye.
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
  if (!summarize_cluster_3d(
          *kin_, std::span<const Eigen::Vector3d>(active_pts.data(), active_pts.size()),
          z_scratch_, out, calib.floor_z_m)) {
    return false;
  }

  out.color = det.color;
  out.centroid_cam = cam_sum / static_cast<double>(cam_count);
  out.euclidean_distance_m = out.centroid_cam.norm();
  out.confidence = det.confidence;
  out.u_px = static_cast<int>(std::lround(det.cx));
  out.v_px = static_cast<int>(std::lround(det.cy));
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

bool DepthPoseEstimator3D::summarize_cluster_3d(
    const M3ProKinematics& kin,
    const std::span<const Eigen::Vector3d> pts_base,
    FixedVec<double, 2048>& z_scratch,
    BlockMeasurement3D& out,
    const double z_floor_m) noexcept {
  constexpr std::size_t kTopZNum = 9;
  constexpr std::size_t kTopZDen = 10;
  constexpr std::size_t kBoundTrimDen = 20U;
  constexpr double kInitProjBound = 1e9;
  constexpr double kMinExtentEpsM = 1e-4;
  if (pts_base.empty() || !kin.initialized()) {
    return false;
  }
  const CalibrationConfig& calib = kin.calibration();
  Eigen::Vector3d mean_base = Eigen::Vector3d::Zero();
  double min_z = kInitProjBound;
  z_scratch.clear();
  for (std::size_t i = 0; i < pts_base.size(); ++i) {
    mean_base += pts_base[i];
    min_z = std::min(min_z, pts_base[i].z());
    z_scratch.try_push(pts_base[i].z());
  }
  const double inv_n = 1.0 / static_cast<double>(pts_base.size());
  mean_base *= inv_n;
  // Use 90th-percentile Z for top surface estimate to resist stray depth spikes.
  const std::size_t p90 = (z_scratch.size() * kTopZNum) / kTopZDen;
  std::nth_element(z_scratch.begin(), z_scratch.begin() + p90, z_scratch.end());
  const double top_z = z_scratch[p90];

  double cov_xx = 0.0, cov_xy = 0.0, cov_yy = 0.0;
  for (std::size_t i = 0; i < pts_base.size(); ++i) {
    const double dx = pts_base[i].x() - mean_base.x();
    const double dy = pts_base[i].y() - mean_base.y();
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
  for (std::size_t i = 0; i < pts_base.size(); ++i) {
    const double dx = pts_base[i].x() - mean_base.x();
    const double dy = pts_base[i].y() - mean_base.y();
    const double proj_maj = dx * cu + dy * su;
    const double proj_min = -dx * su + dy * cu;
    min_maj = std::min(min_maj, proj_maj);
    max_maj = std::max(max_maj, proj_maj);
    min_min = std::min(min_min, proj_min);
    max_min = std::max(max_min, proj_min);
  }

  const double len_pca = std::max(0.0, max_maj - min_maj);
  const double wid_pca = std::max(0.0, max_min - min_min);
  const bool use_radial_left_right =
      (len_pca <= calib.detector.isotropic_aspect_ratio_max * std::max(kMinExtentEpsM, wid_pca)) ||
      (top_z > kMinExtentEpsM && len_pca <= calib.detector.upright_len_to_height_max * top_z);
  double final_yaw_rad = yaw_rad;
  double final_len_m = len_pca;
  double final_wid_m = wid_pca;
  if (use_radial_left_right) {
    // Align wrist radially from arm1 so parallel jaws close left-and-right around cylinders.
    const Eigen::Vector3d& arm1 = kin.arm1_origin_base();
    const double rx = mean_base.x() - arm1.x();
    const double ry = mean_base.y() - arm1.y();
    const double r_norm = std::hypot(rx, ry);
    const double cr = (r_norm > kMinExtentEpsM) ? (rx / r_norm) : 1.0;
    const double sr = (r_norm > kMinExtentEpsM) ? (ry / r_norm) : 0.0;
    // Reuse z_scratch with a 5% trim (n/20) to reject silhouette flying pixels without heap alloc.
    const auto trimmed_bounds = [&](const double ax, const double ay, double& lo_out,
                                    double& hi_out) noexcept {
      z_scratch.clear();
      for (std::size_t i = 0; i < pts_base.size(); ++i) {
        const double dx = pts_base[i].x() - mean_base.x();
        const double dy = pts_base[i].y() - mean_base.y();
        z_scratch.try_push(dx * ax + dy * ay);
      }
      const std::size_t n = z_scratch.size();
      const std::size_t idx_lo = n / kBoundTrimDen;
      const std::size_t idx_hi = n - 1U - idx_lo;
      std::nth_element(z_scratch.begin(), z_scratch.begin() + idx_lo, z_scratch.end());
      lo_out = z_scratch[idx_lo];
      std::nth_element(z_scratch.begin() + idx_lo, z_scratch.begin() + idx_hi, z_scratch.end());
      hi_out = z_scratch[idx_hi];
    };
    double r_lo = 0.0, r_hi = 0.0, l_lo = 0.0, l_hi = 0.0;
    trimmed_bounds(cr, sr, r_lo, r_hi);
    trimmed_bounds(-sr, cr, l_lo, l_hi);
    final_len_m = std::max(0.0, r_hi - r_lo);
    final_wid_m = std::max(0.0, l_hi - l_lo);

    // Reconstruct viewpoint-invariant cylinder axis (x, y) and floor-anchored mid-height z.
    const double radial_extent = std::max(final_len_m, final_wid_m);
    const double dr_center =
        std::clamp(r_lo + 0.5 * radial_extent, -0.5 * radial_extent, 0.5 * radial_extent);
    const double dl_center = 0.5 * (l_lo + l_hi);
    mean_base.x() += dr_center * cr - dl_center * sr;
    mean_base.y() += dr_center * sr + dl_center * cr;
    final_yaw_rad = wrap_angle_half_pi(
        std::atan2(mean_base.y() - arm1.y(), mean_base.x() - arm1.x()));
  }
  // Subtract known floor height so objects retain full centroid height despite camera pitch sag.
  mean_base.z() = anchor_floor_grasp_z(
      calib, mean_base.z(), min_z, top_z, z_floor_m, use_radial_left_right);
  out.valid = true;
  out.centroid_base = mean_base;
  out.horizontal_range_m = std::hypot(mean_base.x(), mean_base.y());
  out.yaw_base_rad = final_yaw_rad;
  out.length_m = final_len_m;
  out.width_m = final_wid_m;
  out.height_m = std::max(0.0, top_z - z_floor_m);
  out.top_z_base_m = top_z;
  out.valid_depth_points = static_cast<uint32_t>(pts_base.size());
  return true;
}

}  // namespace m3pro::core
