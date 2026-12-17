#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_3d.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

template <typename DepthScalar>
void render_synthetic_block(
    const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
    const Eigen::Vector3d& block_center_base, const double block_yaw_rad,
    const double block_len_m, const double block_wid_m, const double block_height_m,
    const ColorId color, const bool is_rgb, const CameraIntrinsics& color_intr,
    const CameraIntrinsics& depth_intr, const DepthEncoding enc,
    std::vector<uint8_t>& color_img, std::vector<DepthScalar>& depth_img) {
  color_img.assign(static_cast<std::size_t>(color_intr.width * color_intr.height) * 3, 25);
  depth_img.assign(static_cast<std::size_t>(depth_intr.width * depth_intr.height), DepthScalar{0});

  static constexpr std::array<std::array<uint8_t, 3>, 6> kBgr{
      {{20, 210, 20}, {20, 210, 20}, {20, 225, 235}, {20, 25, 230}, {230, 30, 20}, {20, 120, 240}}};
  const auto& bgr = kBgr[static_cast<std::size_t>(color)];

  const Eigen::Vector3d ray_orig =
      snap.cam_optical_pose_base.pos + kin.calibration().cartesian_offset_base;
  const Eigen::Matrix3d rot = snap.cam_optical_pose_base.rot;
  const double top_z = block_center_base.z() + 0.5 * block_height_m;
  const double cu = std::cos(block_yaw_rad), su = std::sin(block_yaw_rad);

  const auto ray_hit = [&](const CameraIntrinsics& intr, const int u, const int v,
                           const double margin, double& t_out) noexcept -> bool {
    const Eigen::Vector3d d_base =
        rot * Eigen::Vector3d((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0);
    if (std::fabs(d_base.z()) < 1e-6) return false;
    const double t = (top_z - ray_orig.z()) / d_base.z();
    if (t <= 0.05) return false;
    const double dx = ray_orig.x() + t * d_base.x() - block_center_base.x();
    const double dy = ray_orig.y() + t * d_base.y() - block_center_base.y();
    t_out = t;
    return std::fabs(dx * cu + dy * su) <= 0.5 * block_len_m + margin &&
           std::fabs(-dx * su + dy * cu) <= 0.5 * block_wid_m + margin;
  };
  for (int v = 0; v < color_intr.height; ++v) {
    for (int u = 0; u < color_intr.width; ++u) {
      double t = 0.0;
      if (ray_hit(color_intr, u, v, 0.0, t)) {
        const std::size_t idx = (static_cast<std::size_t>(v) * color_intr.width + u) * 3;
        color_img[idx + 0] = is_rgb ? bgr[2] : bgr[0];
        color_img[idx + 1] = bgr[1];
        color_img[idx + 2] = is_rgb ? bgr[0] : bgr[2];
      }
    }
  }
  for (int v = 0; v < depth_intr.height; ++v) {
    for (int u = 0; u < depth_intr.width; ++u) {
      double t = 0.0;
      if (ray_hit(depth_intr, u, v, 0.002, t)) {
        const std::size_t didx = static_cast<std::size_t>(v) * depth_intr.width + u;
        if constexpr (std::is_same_v<DepthScalar, uint16_t>)
          depth_img[didx] = static_cast<uint16_t>(std::lround(t * 1000.0));
        else
          depth_img[didx] = (enc == DepthEncoding::k32FC1) ? static_cast<float>(t) : 0.0f;
      }
    }
  }
  for (std::size_t i = 0; i < depth_img.size(); i += 27) {
    if (depth_img[i] != DepthScalar{0})
      depth_img[i] = (i % 54 == 0) ? DepthScalar{0}
                                   : static_cast<DepthScalar>(std::is_same_v<DepthScalar, uint16_t> ? 2450 : 2.45f);
  }
}

}  // namespace

TEST(Perception3DTest, UnalignedDepthRotatedBlockAndAllColors) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);

  ZeroAllocHsvDetector detector;
  EXPECT_FALSE(detector.configure(0, 480, cal.value.detector).ok);
  ASSERT_TRUE(detector.configure(640, 480, cal.value.detector).ok);

  const auto tracer = std::make_shared<RingBufferTracer<256>>();
  const auto metrics = std::make_shared<PipelineMetrics>();
  DepthPoseEstimator3D estimator;
  estimator.init(kin, tracer, metrics);

  const CameraIntrinsics color_intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  const CameraIntrinsics depth_intr{480.9, 400.75, 322.3, 200.6, 640, 400};
  struct Case { std::array<double, 5> arm; Eigen::Vector3d ctr; double yaw; ColorId col; bool rgb; };
  const std::array<Case, 4> cases{{
      {{90.0, 130.0, 0.0, 5.0, 90.0}, {0.28, 0.02, 0.02}, 32.0, ColorId::kGreen, false},
      {{115.0, 130.0, 0.0, 5.0, 45.0}, {0.32, 0.14, 0.02}, -45.0, ColorId::kYellow, true},
      {{90.0, 145.0, 10.0, 15.0, 90.0}, {0.75, -0.08, 0.02}, 20.0, ColorId::kRed, false},
      {{90.0, 150.0, 12.0, 20.0, 130.0}, {1.25, 0.05, 0.02}, -25.0, ColorId::kBlue, true},
  }};
  std::vector<uint8_t> img;
  std::vector<uint16_t> depth;
  FixedVec<Detection2D, 16> dets;
  for (const auto& tc : cases) {
    ArmStateEstimator arm_est;
    arm_est.init(kin, 0);
    arm_est.on_hardware_readback(tc.arm, 30.0, 100);
    ArmConfigurationSnapshot snap;
    ASSERT_TRUE(arm_est.snapshot(100, snap));

    const double len = (tc.ctr.x() > 1.0) ? 0.24 : ((tc.ctr.x() > 0.6) ? 0.16 : 0.09);
    const double wid = (tc.ctr.x() > 1.0) ? 0.12 : ((tc.ctr.x() > 0.6) ? 0.07 : 0.04);
    render_synthetic_block(
        *kin, snap, tc.ctr, tc.yaw * kDegToRad, len, wid, 0.03, tc.col, tc.rgb,
        color_intr, depth_intr, DepthEncoding::k16UC1, img, depth);
    ASSERT_TRUE(detector.detect(img, 640, 480, 640 * 3, ColorId::kAny, dets, tc.rgb));
    const DepthImageView dview{depth.data(), 640, 400, 640 * 2, DepthEncoding::k16UC1};
    BlockMeasurement3D meas;
    ASSERT_TRUE(estimator.estimate_block_pose(
        dets[0], detector.last_component_labels(), 640, 480, dview, color_intr, depth_intr, snap,
        100, 1, meas));
    const double pos_tol = (tc.ctr.x() > 0.5) ? 0.016 : 0.006;
    EXPECT_LT((meas.centroid_base - Eigen::Vector3d(tc.ctr.x(), tc.ctr.y(), tc.ctr.z() + 0.015)).norm(), pos_tol);
    EXPECT_LT(std::fabs(wrap_angle_half_pi(meas.yaw_base_rad - tc.yaw * kDegToRad) * kRadToDeg), 3.0);
  }
}

TEST(Perception3DTest, Float32DepthExternalBboxAndJawOccupancy) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);

  ZeroAllocHsvDetector detector;
  ASSERT_TRUE(detector.configure(640, 480, cal.value.detector).ok);
  DepthPoseEstimator3D estimator;
  estimator.init(kin);

  const CameraIntrinsics intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  ArmStateEstimator arm_est;
  arm_est.init(kin, 0);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(arm_est.snapshot(0, snap));

  std::vector<uint8_t> img;
  std::vector<float> fdepth;
  render_synthetic_block(
      *kin, snap, Eigen::Vector3d(0.45, 0.05, 0.02), 0.25, 0.09, 0.04, 0.03, ColorId::kOrange,
      false, intr, intr, DepthEncoding::k32FC1, img, fdepth);

  FixedVec<Detection2D, 16> dets;
  ASSERT_TRUE(detector.detect(img, 640, 480, 640 * 3, ColorId::kOrange, dets, false));
  Detection2D ext = dets[0];
  ext.component_id = 0;
  const DepthImageView fview{fdepth.data(), 640, 480, 640 * 4, DepthEncoding::k32FC1};
  BlockMeasurement3D meas;
  ASSERT_TRUE(estimator.estimate_block_pose(ext, {}, 640, 480, fview, intr, intr, snap, 200, 1, meas));
  EXPECT_NEAR(meas.euclidean_distance_m, meas.centroid_cam.norm(), 1e-6);

  arm_est.on_hardware_readback(cal.value.arm.lift_kin_deg, cal.value.gripper.close_deg, 100);
  ASSERT_TRUE(arm_est.snapshot(100, snap));
  std::vector<uint16_t> jaw_depth(640 * 480, 0);
  const DepthImageView jaw_view{jaw_depth.data(), 640, 480, 640 * 2, DepthEncoding::k16UC1};
  double ratio = 0.0;
  EXPECT_FALSE(estimator.verify_object_in_jaws(jaw_view, intr, intr, snap, ratio));

  const Eigen::Vector3d p_cam = snap.cam_optical_pose_base.inverse().transform_point(
      snap.ee_pose_base.pos - kin->calibration().cartesian_offset_base);
  const int uc = static_cast<int>(std::lround(intr.fx * (p_cam.x() / p_cam.z()) + intr.cx));
  const int vc = static_cast<int>(std::lround(intr.fy * (p_cam.y() / p_cam.z()) + intr.cy));
  for (int dy = -12; dy <= 12; ++dy)
    for (int dx = -12; dx <= 12; ++dx)
      if (vc + dy >= 0 && vc + dy < 480 && uc + dx >= 0 && uc + dx < 640)
        jaw_depth[static_cast<std::size_t>(vc + dy) * 640 + (uc + dx)] = 115;
  EXPECT_TRUE(estimator.verify_object_in_jaws(jaw_view, intr, intr, snap, ratio));
  EXPECT_GT(ratio, 0.9);

  std::vector<uint8_t> jaw_pc;
  const auto push_pc = [&](const Eigen::Vector3d& c) {
    const float xyz[3]{static_cast<float>(c.x()), static_cast<float>(c.y()), static_cast<float>(c.z())};
    const std::size_t off = jaw_pc.size();
    jaw_pc.resize(off + 16U, 0U);
    std::memcpy(jaw_pc.data() + off, xyz, 12U);
  };
  const Eigen::Vector3d floor_cam = snap.cam_optical_pose_base.inverse().transform_point(
      Eigen::Vector3d(0.30, 0.0, 0.0) - kin->calibration().cartesian_offset_base);
  for (int i = 0; i < 12; ++i) push_pc(floor_cam + Eigen::Vector3d(0.004 * (i - 6), 0.0, 0.0));
  uint32_t pc_pts = 99;
  const auto mk_view = [&](const std::vector<uint8_t>& b) {
    const uint32_t w = static_cast<uint32_t>(b.size() / 16U);
    return PointCloud2View{b.data(), w, 1U, 16U, w * 16U, 0, 4, 8, -1, false, false};
  };
  EXPECT_FALSE(estimator.verify_object_in_jaws_pointcloud(mk_view(jaw_pc), snap, pc_pts));
  EXPECT_EQ(pc_pts, 0u);
  jaw_pc.clear();
  for (int i = 0; i < 12; ++i)
    push_pc(Eigen::Vector3d(p_cam.x() + 0.004 * ((i % 4) - 1), p_cam.y() + 0.004 * ((i / 4) - 1), 0.115));
  EXPECT_TRUE(estimator.verify_object_in_jaws_pointcloud(mk_view(jaw_pc), snap, pc_pts));
  EXPECT_EQ(pc_pts, 12u);
}

TEST(Perception3DTest, ElongatedHorizontalToyAnchorsFloorSagAndRollsWristAcrossNarrowWaist) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  GraspIkSolver ik;
  ik.init(kin, guard);

  std::vector<Eigen::Vector3d> pts;
  for (int iy = -10; iy <= 10; ++iy) {
    for (int ix = -2; ix <= 2; ++ix) {
      pts.emplace_back(0.224 + 0.0085 * ix, 0.00775 * iy, -0.024 + 0.034 * ((ix + 2) / 4.0));
    }
  }
  FixedVec<double, 2048> z_scratch;
  BlockMeasurement3D meas{};
  ASSERT_TRUE(DepthPoseEstimator3D::summarize_cluster_3d(*kin, pts, z_scratch, meas, -0.024));
  EXPECT_GT(meas.length_m, 0.13);
  EXPECT_LT(meas.width_m, 0.045);
  EXPECT_GT(std::fabs(meas.yaw_base_rad), 1.3);
  EXPECT_GE(meas.centroid_base.z(), 0.016);

  GraspIkSolution pre{}, gr{};
  double w_eff = 0.0, close_deg = 0.0;
  std::size_t aidx = 99;
  StatusCode st = StatusCode::kOk;
  ASSERT_TRUE(ik.plan_safe_grasp_for_shape(
      cal.value.arm.init_kin_deg, meas.centroid_base, meas.yaw_base_rad, meas.length_m,
      meas.width_m, cal.value.gripper.open_deg, 0U, pre, gr, w_eff, close_deg, aidx, st));
  EXPECT_EQ(aidx, 0u);
  EXPECT_LE(w_eff, 0.045);
  EXPECT_TRUE(gr.kin_deg[4] <= 20.0 || gr.kin_deg[4] >= 160.0);
}
