#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_3d.hpp"
#include "m3pro/core/perception_interfaces.hpp"
#include "m3pro/core/pointcloud_detector.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

void push_cloud_point(
    const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
    const Eigen::Vector3d& p_base, const std::array<uint8_t, 3>& bgr,
    std::vector<uint8_t>& buf) {
  const Eigen::Vector3d p_cam = snap.cam_optical_pose_base.rot.transpose() *
                                (p_base - kin.calibration().cartesian_offset_base -
                                 snap.cam_optical_pose_base.pos);
  const float x = static_cast<float>(p_cam.x());
  const float y = static_cast<float>(p_cam.y());
  const float z = static_cast<float>(p_cam.z());
  const uint32_t rgb_raw = (static_cast<uint32_t>(bgr[2]) << 16U) |
                           (static_cast<uint32_t>(bgr[1]) << 8U) |
                           static_cast<uint32_t>(bgr[0]);
  const std::size_t off = buf.size();
  buf.resize(off + 16U, 0U);
  std::memcpy(buf.data() + off + 0U, &x, sizeof(x));
  std::memcpy(buf.data() + off + 4U, &y, sizeof(y));
  std::memcpy(buf.data() + off + 8U, &z, sizeof(z));
  std::memcpy(buf.data() + off + 12U, &rgb_raw, sizeof(rgb_raw));
}

void add_floor_patch(
    const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
    std::vector<uint8_t>& buf) {
  for (int ix = 0; ix < 10; ++ix) {
    for (int iy = -5; iy < 5; ++iy) {
      push_cloud_point(
          kin, snap, Eigen::Vector3d(0.24 + 0.03 * ix, 0.03 * iy, 0.0),
          {70U, 70U, 70U}, buf);
    }
  }
}

void add_cylinder_cluster(
    const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
    const Eigen::Vector3d& center_xy_z0, const double half_w_m, const double height_m,
    const std::array<uint8_t, 3>& bgr, std::vector<uint8_t>& buf,
    const int n_xy = 5, const int n_z = 4) {
  for (int ix = 0; ix < n_xy; ++ix) {
    const double dx = -half_w_m + (2.0 * half_w_m * ix) / std::max(1, n_xy - 1);
    for (int iy = 0; iy < n_xy; ++iy) {
      const double dy = -half_w_m + (2.0 * half_w_m * iy) / std::max(1, n_xy - 1);
      for (int iz = 1; iz <= n_z; ++iz) {
        const double dz = height_m * static_cast<double>(iz) / static_cast<double>(n_z);
        push_cloud_point(kin, snap, Eigen::Vector3d(center_xy_z0.x() + dx, center_xy_z0.y() + dy, dz),
                         bgr, buf);
      }
    }
  }
}

PointCloud2View make_view(
    const std::vector<uint8_t>& buf, const uint32_t width, const uint32_t height) {
  return PointCloud2View{
      buf.data(), width, height, 16U, width * 16U, 0, 4, 8, 12, true, false};
}

}  // namespace

TEST(PointCloudDetectorTest, ValidatesCloudLayoutView) {
  const std::array<uint8_t, 32> dummy{};
  PointCloud2View v{dummy.data(), 2U, 1U, 16U, 32U, 0, 4, 8, 12, true, false};
  EXPECT_TRUE(v.valid());
  EXPECT_FALSE(PointCloud2View{}.valid());
  v.point_step = 8U;
  EXPECT_FALSE(v.valid());
  v.point_step = 16U;
  v.row_step = 16U;
  EXPECT_FALSE(v.valid());
  v.row_step = 32U;
  v.x_offset = -1;
  EXPECT_FALSE(v.valid());
}

TEST(PointCloudDetectorTest, UnorganizedColorFilterAndFloorRemoval) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);

  ArmStateEstimator est;
  est.init(kin, 1'000'000'000ULL);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));

  std::vector<uint8_t> buf;
  add_floor_patch(*kin, snap, buf);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.36, 0.03, 0.0), 0.020, 0.065, {20U, 25U, 235U}, buf);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.42, -0.10, 0.0), 0.020, 0.065, {235U, 25U, 20U}, buf);

  const uint32_t n_pts = static_cast<uint32_t>(buf.size() / 16U);
  const auto view = make_view(buf, n_pts, 1U);
  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};

  PointCloudClusterDetector3D det;
  det.init(kin, std::make_shared<NullTracer>(), std::make_shared<PipelineMetrics>());
  FixedVec<BlockMeasurement3D, PointCloudClusterDetector3D::kMaxClusters> out;

  ASSERT_TRUE(det.detect_clusters(view, intr, snap, ColorId::kRed, nullptr, 2'000'000'000ULL, 1U, out));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].centroid_base.x(), 0.36, 0.025);
  EXPECT_NEAR(out[0].centroid_base.y(), 0.03, 0.025);
  EXPECT_LE(out[0].width_m, cal.value.gripper.max_aperture_m);

  EXPECT_FALSE(
      det.detect_clusters(view, intr, snap, ColorId::kGreen, nullptr, 3'000'000'000ULL, 2U, out));
  EXPECT_TRUE(
      det.detect_clusters(view, intr, snap, ColorId::kAny, nullptr, 4'000'000'000ULL, 3U, out));
  EXPECT_EQ(out.size(), 2u);
}

TEST(PointCloudDetectorTest, OrganizedCloudRoiFrustumAndApertureReject) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  ArmStateEstimator est;
  est.init(kin, 1'000'000'000ULL);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));

  std::vector<uint8_t> buf;
  add_floor_patch(*kin, snap, buf);
  // Graspable green cylinder and oversized >max_aperture_m blue clutter.
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.36, -0.06, 0.0), 0.020, 0.065, {20U, 225U, 20U}, buf, 5, 4);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.45, 0.14, 0.0), 0.080, 0.065, {235U, 25U, 20U}, buf, 8, 4);
  while ((buf.size() / 16U) % 16U != 0U) {
    push_cloud_point(*kin, snap, Eigen::Vector3d(0.50, 0.0, 0.0), {70U, 70U, 70U}, buf);
  }
  const uint32_t width = 16U;
  const uint32_t height = static_cast<uint32_t>((buf.size() / 16U) / width);
  const auto view = make_view(buf, width, height);
  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};

  PointCloudClusterDetector3D det;
  det.init(kin);
  FixedVec<BlockMeasurement3D, PointCloudClusterDetector3D::kMaxClusters> out;
  ASSERT_TRUE(det.detect_clusters(view, intr, snap, ColorId::kAny, nullptr, 5'000'000'000ULL, 4U, out));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].centroid_base.y(), -0.06, 0.025);

  const Detection2D matching_roi{
      ColorId::kAny, out[0].u_px - 30, out[0].v_px - 30, out[0].u_px + 30, out[0].v_px + 30,
      static_cast<float>(out[0].u_px), static_cast<float>(out[0].v_px), 3600U, 0.9f, 0U};
  ASSERT_TRUE(
      det.detect_clusters(view, intr, snap, ColorId::kAny, &matching_roi, 6'000'000'000ULL, 5U, out));
  EXPECT_EQ(out.size(), 1u);

  const Detection2D miss_roi{ColorId::kAny, 0, 0, 20, 20, 10.0f, 10.0f, 400U, 0.9f, 0U};
  EXPECT_FALSE(
      det.detect_clusters(view, intr, snap, ColorId::kAny, &miss_roi, 7'000'000'000ULL, 6U, out));
}

TEST(PointCloudDetectorTest, PerceptionFactoryCreatesAndValidatesSwappableBackends) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);

  const auto d2d = PerceptionFactory::create_detector_2d("hsv");
  ASSERT_TRUE(d2d.ok);
  EXPECT_EQ(d2d.value->backend_name(), "hsv");
  EXPECT_FALSE(PerceptionFactory::create_detector_2d("unknown_2d").ok);

  const auto dep = PerceptionFactory::create_depth_estimator_3d("pca_depth", kin);
  ASSERT_TRUE(dep.ok);
  EXPECT_EQ(dep.value->backend_name(), "pca_depth");
  EXPECT_FALSE(PerceptionFactory::create_depth_estimator_3d("bad_depth", kin).ok);

  const auto grid_pc = PerceptionFactory::create_pointcloud_detector_3d("grid_euclidean", kin);
  ASSERT_TRUE(grid_pc.ok);
  EXPECT_EQ(grid_pc.value->backend_name(), "grid_euclidean");
  const auto euc_pc = PerceptionFactory::create_pointcloud_detector_3d("euclidean_3d", kin);
  ASSERT_TRUE(euc_pc.ok);
  EXPECT_EQ(euc_pc.value->backend_name(), "euclidean_3d");
  EXPECT_FALSE(PerceptionFactory::create_pointcloud_detector_3d("voxel_unknown", kin).ok);

  ArmStateEstimator est;
  est.init(kin, 1'000'000'000ULL);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));
  std::vector<uint8_t> buf;
  add_floor_patch(*kin, snap, buf);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.36, 0.03, 0.0), 0.020, 0.065, {20U, 25U, 235U}, buf);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.44, -0.11, 0.0), 0.020, 0.065, {235U, 25U, 20U}, buf);
  const uint32_t n_pts = static_cast<uint32_t>(buf.size() / 16U);
  const auto view = make_view(buf, n_pts, 1U);
  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  FixedVec<BlockMeasurement3D, kMaxClusters3D> out;

  ASSERT_TRUE(euc_pc.value->detect_clusters(
      view, intr, snap, ColorId::kRed, nullptr, 8'000'000'000ULL, 7U, out));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].centroid_base.x(), 0.36, 0.025);
  EXPECT_TRUE(euc_pc.value->detect_clusters(
      view, intr, snap, ColorId::kAny, nullptr, 9'000'000'000ULL, 8U, out));
  EXPECT_EQ(out.size(), 2u);
}

TEST(PointCloudDetectorTest, CompactCloudDisablesSecondaryStrideDecimation) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  ASSERT_GE(cal.value.pointcloud.sample_stride, 2u);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  ArmStateEstimator est;
  est.init(kin, 1'000'000'000ULL);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));

  std::vector<uint8_t> buf;
  add_floor_patch(*kin, snap, buf);
  add_cylinder_cluster(
      *kin, snap, Eigen::Vector3d(0.36, 0.02, 0.0), 0.005, 0.060, {20U, 25U, 235U}, buf, 2, 3);
  push_cloud_point(*kin, snap, Eigen::Vector3d(0.36, 0.02, 0.045), {20U, 25U, 235U}, buf);
  push_cloud_point(*kin, snap, Eigen::Vector3d(0.36, 0.02, 0.055), {20U, 25U, 235U}, buf);
  const uint32_t n_pts = static_cast<uint32_t>(buf.size() / 16U);
  ASSERT_LT(n_pts, PointCloudClusterDetector3D::kMaxPoints);

  PointCloudClusterDetector3D det;
  det.init(kin);
  FixedVec<BlockMeasurement3D, PointCloudClusterDetector3D::kMaxClusters> out;
  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  ASSERT_TRUE(det.detect_clusters(
      make_view(buf, n_pts, 1U), intr, snap, ColorId::kRed, nullptr, 1'500'000'000ULL, 10U, out));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].valid_depth_points, 14u);
}

TEST(PointCloudDetectorTest, TopCapHeavyCloseViewReconstructsCylinderEquatorAndAxis) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  ArmStateEstimator est;
  est.init(kin, 1'000'000'000ULL);
  est.on_hardware_readback(cal.value.arm.approach_observe_kin_deg, cal.value.gripper.open_deg,
                           1'000'000'000ULL);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));

  constexpr double kCx = 0.218, kCy = -0.008, kRad = 0.019, kH = 0.060;
  std::vector<uint8_t> buf;
  add_floor_patch(*kin, snap, buf);
  // 80% top-cap points (80 pts) simulating 60-deg downward close-range viewpoint.
  for (int ix = -4; ix <= 4; ++ix) {
    for (int iy = -4; iy <= 4; ++iy) {
      const double dx = (kRad * ix) / 4.0, dy = (kRad * iy) / 4.0;
      if (dx * dx + dy * dy <= kRad * kRad + 1e-6) {
        push_cloud_point(*kin, snap, {kCx + dx, kCy + dy, kH - 0.001 * ((ix + iy) & 1)},
                         {30U, 30U, 230U}, buf);
      }
    }
  }
  // 20% front-wall points (20 pts) + 2 adjacent flying-pixel silhouette outliers.
  for (int iz = 0; iz < 4; ++iz) {
    const double z = 0.014 + 0.014 * iz;
    for (int ia = -2; ia <= 2; ++ia) {
      const double ang = 0.45 * ia;
      push_cloud_point(*kin, snap, {kCx - kRad * std::cos(ang), kCy + kRad * std::sin(ang), z},
                       {30U, 30U, 230U}, buf);
    }
  }
  push_cloud_point(*kin, snap, {kCx + kRad + 0.014, kCy, kH}, {30U, 30U, 230U}, buf);
  push_cloud_point(*kin, snap, {kCx, kCy + kRad + 0.014, kH}, {30U, 30U, 230U}, buf);

  const uint32_t n_pts = static_cast<uint32_t>(buf.size() / 16U);
  PointCloudClusterDetector3D det;
  det.init(kin);
  FixedVec<BlockMeasurement3D, PointCloudClusterDetector3D::kMaxClusters> out;
  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  ASSERT_TRUE(det.detect_clusters(
      make_view(buf, n_pts, 1U), intr, snap, ColorId::kAny, nullptr, 2'000'000'000ULL, 11U, out));
  ASSERT_EQ(out.size(), 1u);
  EXPECT_NEAR(out[0].centroid_base.x(), kCx, 0.005);
  EXPECT_NEAR(out[0].centroid_base.y(), kCy, 0.005);
  EXPECT_GE(out[0].centroid_base.z(), 0.025);
  EXPECT_LE(out[0].centroid_base.z(), 0.035);

  GraspIkSolver ik;
  ik.init(kin, std::make_shared<CollisionGuard>());
  GraspIkSolution pre_s, gr_s;
  ASSERT_TRUE(ik.plan_safe_grasp(
      snap.kin_deg, out[0].centroid_base, out[0].yaw_base_rad, cal.value.gripper.open_deg,
      kin->width_to_gripper_close_deg(out[0].width_m), pre_s, gr_s));
  EXPECT_GE(gr_s.achieved_ee_pose.pos.z(), 0.018);
  EXPECT_LE(gr_s.achieved_ee_pose.pos.z(), 0.030);
  EXPECT_NEAR(gr_s.achieved_ee_pose.pos.y(), kCy, 0.006);

  // Camera pitch gravity sag shifts measured z_floor_m negative; nominal z_mid must remain invariant.
  std::vector<Eigen::Vector3d> sag_pts;
  for (int iz = 0; iz < 6; ++iz) {
    const double z = -0.020 + 0.058 * (static_cast<double>(iz) / 5.0);
    for (int ia = 0; ia < 5; ++ia) {
      const double a = 6.283185307179586 * (static_cast<double>(ia) / 5.0);
      sag_pts.emplace_back(0.224 + 0.016 * std::cos(a), -0.031 + 0.016 * std::sin(a), z);
    }
  }
  FixedVec<double, 2048> z_scratch;
  BlockMeasurement3D sag_meas;
  ASSERT_TRUE(DepthPoseEstimator3D::summarize_cluster_3d(*kin, sag_pts, z_scratch, sag_meas, -0.022));
  EXPECT_NEAR(sag_meas.centroid_base.z(), 0.030, 0.004);
}
