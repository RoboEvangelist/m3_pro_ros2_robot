#include "m3pro/core/pointcloud_detector.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "m3pro/core/hsv_detector.hpp"

namespace m3pro::core {

namespace {

uint8_t encode_color_mask(
    const uint8_t b, const uint8_t g, const uint8_t r, const ColorBandTable& bands) noexcept {
  uint8_t hv = 0, sv = 0, vv = 0;
  ZeroAllocHsvDetector::bgr_to_hsv_pixel(b, g, r, hv, sv, vv);
  uint8_t mask = 0;
  for (uint8_t cid = static_cast<uint8_t>(ColorId::kGreen);
       cid < static_cast<uint8_t>(ColorId::kCount); ++cid) {
    const auto& sub = bands.bands[cid];
    for (std::size_t bi = 0; bi < sub.size(); ++bi) {
      const HsvBand& bd = sub[bi];
      if (hv >= bd.h_lo && hv <= bd.h_hi && sv >= bd.s_lo && sv <= bd.s_hi &&
          vv >= bd.v_lo && vv <= bd.v_hi) {
        mask |= static_cast<uint8_t>(1U << cid);
        break;
      }
    }
  }
  constexpr uint8_t kSkinMaskBit = 0x80U;
  if (r >= 80 && g >= 40 && b >= 20 && r > g && g >= b && (r - b) >= 20 &&
      hv >= 3 && hv <= 23 && sv >= 30 && sv <= 170) {
    mask |= kSkinMaskBit;
  }
  return mask;
}

bool point_in_bbox(
    const Eigen::Vector3d& p_cam, const CameraIntrinsics& intr,
    const Detection2D& roi, const double margin_px) noexcept {
  if (!intr.valid() || p_cam.z() <= 0.0) {
    return false;
  }
  const double u = intr.fx * (p_cam.x() / p_cam.z()) + intr.cx;
  const double v = intr.fy * (p_cam.y() / p_cam.z()) + intr.cy;
  return u >= static_cast<double>(roi.x1) - margin_px &&
         u <= static_cast<double>(roi.x2) + margin_px &&
         v >= static_cast<double>(roi.y1) - margin_px &&
         v <= static_cast<double>(roi.y2) + margin_px;
}

}  // namespace

Status PointCloudClusterDetector3D::validate_config(
    const CalibrationConfig& calib) const noexcept {
  const PointCloudParams& pc = calib.pointcloud;
  if (pc.sample_stride == 0 || pc.min_cluster_points < 3 || pc.grid_cell_size_m <= 0.0 ||
      pc.min_x_base_m >= pc.max_x_base_m || pc.max_abs_y_base_m <= 0.0) {
    return Status::error(StatusCode::kValidationFailed, "Invalid grid_euclidean pointcloud config");
  }
  return Status::success();
}

void PointCloudClusterDetector3D::init(
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<ITracer> tracer,
    std::shared_ptr<PipelineMetrics> metrics) noexcept {
  kin_ = std::move(kinematics);
  tracer_ = std::move(tracer);
  metrics_ = std::move(metrics);
}

void PointCloudClusterDetector3D::reset_grid(const std::size_t n_touched) noexcept {
  for (std::size_t i = 0; i < n_touched; ++i) {
    const uint16_t c = touched_cells_[i];
    cell_pts_[c] = 0;
    cell_cluster_[c] = 0;
  }
}

void PointCloudClusterDetector3D::collect_workspace_samples(
    const PointCloud2View& cloud, const ArmConfigurationSnapshot& arm_snapshot,
    const double floor_band_m) noexcept {
  const CalibrationConfig& calib = kin_->calibration();
  const PointCloudParams& pc = calib.pointcloud;
  const uint32_t cfg_stride = std::max<uint32_t>(1U, pc.sample_stride);
  const uint64_t total_pts = static_cast<uint64_t>(cloud.width) * static_cast<uint64_t>(cloud.height);
  uint32_t row_stride = (cloud.height == 1U) ? 1U : cfg_stride;
  uint32_t col_stride = (cloud.height == 1U && total_pts <= kMaxPoints) ? 1U : cfg_stride;
  while ((total_pts / (static_cast<uint64_t>(row_stride) * col_stride)) > kMaxPoints) {
    col_stride += 1U;
    row_stride += (cloud.height == 1U) ? 0U : 1U;
  }
  // Transform camera optical XYZ into base_link and collect workspace + floor candidate points.
  for (uint32_t r = 0; r < cloud.height; r += row_stride) {
    const uint8_t* const row_ptr = cloud.data + static_cast<std::size_t>(r) * cloud.row_step;
    for (uint32_t c = 0; c < cloud.width; c += col_stride) {
      const uint8_t* const pt = row_ptr + static_cast<std::size_t>(c) * cloud.point_step;
      const double x = static_cast<double>(cloud.read_coord(pt, cloud.x_offset));
      const double y = static_cast<double>(cloud.read_coord(pt, cloud.y_offset));
      const double z = static_cast<double>(cloud.read_coord(pt, cloud.z_offset));
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z < calib.min_depth_m || z > calib.max_depth_m) { continue; }
      const Eigen::Vector3d p_cam(x, y, z);
      const Eigen::Vector3d p_base = kin_->camera_optical_to_base(p_cam, arm_snapshot.cam_optical_pose_base);
      if (p_base.x() < pc.min_x_base_m || p_base.x() > pc.max_x_base_m || std::fabs(p_base.y()) > pc.max_abs_y_base_m) { continue; }
      if (std::fabs(p_base.z() - calib.floor_z_m) <= floor_band_m) { floor_z_samples_.try_push(p_base.z()); }
      uint8_t cmask = 0;
      if (cloud.has_rgb && cloud.rgb_offset >= 0 && static_cast<uint32_t>(cloud.rgb_offset + 3) < cloud.point_step) {
        const uint8_t* const rp = pt + cloud.rgb_offset;
        const uint8_t b = cloud.is_bigendian ? rp[3] : rp[0], g = cloud.is_bigendian ? rp[2] : rp[1], rch = cloud.is_bigendian ? rp[1] : rp[2];
        cmask = encode_color_mask(b, g, rch, calib.detector.color_bands);
      }
      samples_.try_push(CloudSample{p_base, p_cam, cmask});
    }
  }
}

void PointCloudClusterDetector3D::fit_floor_plane(
    const double median_z, const double max_band_m) noexcept {
  constexpr std::size_t kMinPlaneSamples = 24U;
  constexpr int kNumPlanePasses = 3;
  constexpr double kPass0PosSoftM = 0.015;
  constexpr double kHighZDownweight = 0.05;
  constexpr double kFloorInlierNegM = 0.018;
  constexpr double kFloorInlierPosM = 0.010;
  constexpr double kMaxFloorSlope = 0.10;
  constexpr double kMaxInterceptShiftM = 0.12;
  constexpr double kMinDet = 1e-9;
  const double base_z = kin_->calibration().floor_z_m;
  floor_intercept_z_ = median_z; floor_slope_x_ = 0.0; floor_slope_y_ = 0.0;
  // 3-pass asymmetric IRLS regression fitting z = c0 + cx*x + cy*y while downweighting objects.
  for (int pass = 0; pass < kNumPlanePasses; ++pass) {
    Eigen::Matrix3d ata = Eigen::Matrix3d::Zero();
    Eigen::Vector3d atb = Eigen::Vector3d::Zero();
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < samples_.size(); ++i) {
      const Eigen::Vector3d& p = samples_[i].p_base;
      const double res = p.z() - ((pass == 0) ? median_z : eval_floor_z(p.x(), p.y()));
      const double tol_lo = (pass == 0) ? max_band_m : kFloorInlierNegM;
      const double tol_hi = (pass == 0) ? max_band_m : kFloorInlierPosM;
      if (res < -tol_lo || res > tol_hi) { continue; }
      const double w = (pass == 0 && res > kPass0PosSoftM) ? kHighZDownweight : 1.0;
      const Eigen::Vector3d row(p.x(), p.y(), 1.0);
      ata.noalias() += w * (row * row.transpose());
      atb.noalias() += w * row * p.z();
      ++cnt;
    }
    if (cnt < kMinPlaneSamples || std::fabs(ata.determinant()) <= kMinDet) { break; }
    const Eigen::Vector3d c = ata.ldlt().solve(atb);
    if (!c.allFinite()) { break; }
    floor_slope_x_ = std::clamp(c.x(), -kMaxFloorSlope, kMaxFloorSlope);
    floor_slope_y_ = std::clamp(c.y(), -kMaxFloorSlope, kMaxFloorSlope);
    floor_intercept_z_ = std::clamp(c.z(), base_z - kMaxInterceptShiftM, base_z + kMaxInterceptShiftM);
  }
}

bool PointCloudClusterDetector3D::prepare_foreground(
    const PointCloud2View& cloud,
    const CameraIntrinsics& color_intr,
    const ArmConfigurationSnapshot& arm_snapshot,
    const Detection2D* const roi_bbox,
    const bool fill_grid,
    double& z_floor_out,
    std::size_t& n_touched_out) noexcept {
  constexpr std::size_t kMinFloorSamples = 16U;
  constexpr double kMinFloorSearchHalfBandM = 0.055;
  n_touched_out = 0;
  if (kin_ == nullptr || !kin_->initialized() || !cloud.valid() || !kin_->calibration().pointcloud.enabled) { return false; }
  const CalibrationConfig& calib = kin_->calibration();
  const PointCloudParams& pc = calib.pointcloud;
  const double floor_band_m = std::max(pc.min_object_height_m, kMinFloorSearchHalfBandM);
  samples_.clear(); floor_z_samples_.clear(); fg_sample_indices_.clear(); fg_cell_indices_.clear();
  collect_workspace_samples(cloud, arm_snapshot, floor_band_m);
  double z_floor = calib.floor_z_m;
  if (floor_z_samples_.size() >= kMinFloorSamples) {
    const std::size_t mid = floor_z_samples_.size() / 2;
    std::nth_element(floor_z_samples_.begin(), floor_z_samples_.begin() + mid, floor_z_samples_.end());
    z_floor = std::clamp(floor_z_samples_[mid], calib.floor_z_m - floor_band_m, calib.floor_z_m + floor_band_m);
  }
  fit_floor_plane(z_floor, floor_band_m);
  const double cell_m = std::max(pc.grid_cell_size_m, std::max(pc.max_x_base_m - pc.min_x_base_m, 2.0 * pc.max_abs_y_base_m) / static_cast<double>(kGridCellsPerAxis));
  constexpr int kGridMax = static_cast<int>(kGridCellsPerAxis) - 1;
  std::size_t n_touched = 0;
  // Partition above-floor voxels into 2D BEV grid cells and filter optional 2D ROI frustum.
  for (std::size_t i = 0; i < samples_.size(); ++i) {
    const CloudSample& s = samples_[i];
    const double z_fl = eval_floor_z(s.p_base.x(), s.p_base.y());
    if (s.p_base.z() <= z_fl + calib.floor_margin_m || s.p_base.z() > z_fl + pc.max_object_height_m) { continue; }
    if (roi_bbox != nullptr && color_intr.valid() && !point_in_bbox(s.p_cam, color_intr, *roi_bbox, pc.bbox_margin_px)) { continue; }
    if (fill_grid) {
      const int gx = std::clamp(static_cast<int>((s.p_base.x() - pc.min_x_base_m) / cell_m), 0, kGridMax);
      const int gy = std::clamp(static_cast<int>((s.p_base.y() + pc.max_abs_y_base_m) / cell_m), 0, kGridMax);
      const uint16_t cell = static_cast<uint16_t>(gy * static_cast<int>(kGridCellsPerAxis) + gx);
      if (cell_pts_[cell] == 0U && n_touched < kGridCellCount) { touched_cells_[n_touched++] = cell; }
      ++cell_pts_[cell]; fg_cell_indices_.try_push(cell);
    }
    fg_sample_indices_.try_push(static_cast<uint16_t>(i));
  }
  z_floor_out = z_floor; n_touched_out = n_touched;
  return !fg_sample_indices_.empty();
}

bool PointCloudClusterDetector3D::detect_clusters(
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
  if (!prepare_foreground(cloud, color_intr, arm_snapshot, roi_bbox, true, z_floor, n_touched)) {
    reset_grid(n_touched);
    return false;
  }
  const uint16_t n_clusters =
      cluster_foreground_grid(n_touched, kin_->calibration().pointcloud.min_cluster_points);
  fg_labels_.clear();
  for (std::size_t fi = 0; fi < fg_cell_indices_.size(); ++fi) {
    fg_labels_.try_push(cell_cluster_[fg_cell_indices_[fi]]);
  }
  summarize_labeled_clusters(
      color_intr, cloud, query_color, roi_bbox, z_floor, fg_labels_.span(), n_clusters, stamp_ns,
      trace_id, out_clusters);
  reset_grid(n_touched);
  return !out_clusters.empty();
}

}  // namespace m3pro::core
