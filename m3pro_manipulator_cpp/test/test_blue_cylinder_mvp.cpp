#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_3d.hpp"

namespace {
using namespace m3pro::core;

constexpr double kCylRadiusM = 0.0175;
constexpr double kCylHeightM = 0.065;
constexpr uint64_t kTickStepNs = 50'000'000ULL;

std::string cfg_path(const char* name) { return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name; }

CalibrationConfig load_real_cfg(std::shared_ptr<M3ProKinematics>& kin_out) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  EXPECT_TRUE(cal.ok) << cal.detail.c_str();
  kin_out = std::make_shared<M3ProKinematics>();
  EXPECT_TRUE(kin_out->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  return cal.value;
}

double raycast_cyl(
    const Eigen::Vector3d& o, const Eigen::Vector3d& d,
    const double cx, const double cy) noexcept {
  double best = 1e9;
  const double ox = o.x() - cx, oy = o.y() - cy, a = d.x() * d.x() + d.y() * d.y();
  if (a > 1e-12) {
    const double b = 2.0 * (ox * d.x() + oy * d.y()), c = ox * ox + oy * oy - kCylRadiusM * kCylRadiusM;
    const double disc = b * b - 4.0 * a * c;
    if (disc >= 0.0) {
      const double t = (-b - std::sqrt(disc)) / (2.0 * a);
      const double z = o.z() + t * d.z();
      if (t > 0.05 && z >= 0.0 && z <= kCylHeightM) best = std::min(best, t);
    }
  }
  if (std::fabs(d.z()) > 1e-9) {
    const double t = (kCylHeightM - o.z()) / d.z();
    const double px = o.x() + t * d.x() - cx, py = o.y() + t * d.y() - cy;
    if (t > 0.05 && px * px + py * py <= kCylRadiusM * kCylRadiusM) best = std::min(best, t);
  }
  return (best < 1e8) ? best : -1.0;
}

void render_blue_cylinder(
    const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
    const double cx, const double cy, const CameraIntrinsics& ci,
    const CameraIntrinsics& di, std::vector<uint8_t>& bgr, std::vector<uint16_t>& depth,
    double& mean_cam_dist_out) {
  bgr.assign(static_cast<std::size_t>(ci.width * ci.height) * 3, 25);
  depth.assign(static_cast<std::size_t>(di.width * di.height), 0);
  const Eigen::Vector3d orig = snap.cam_optical_pose_base.pos + kin.calibration().cartesian_offset_base;
  const Eigen::Matrix3d& rot = snap.cam_optical_pose_base.rot;
  double sum_dist = 0.0;
  int hit_cnt = 0;
  for (int v = 0; v < ci.height; ++v) {
    for (int u = 0; u < ci.width; ++u) {
      const Eigen::Vector3d d = rot * Eigen::Vector3d((u - ci.cx) / ci.fx, (v - ci.cy) / ci.fy, 1.0);
      if (raycast_cyl(orig, d, cx, cy) > 0.0) {
        const std::size_t k = (static_cast<std::size_t>(v) * ci.width + u) * 3;
        bgr[k + 0] = 230; bgr[k + 1] = 35; bgr[k + 2] = 20;
      }
      if (v < di.height && u < di.width) {
        const Eigen::Vector3d dir( (u - di.cx) / di.fx, (v - di.cy) / di.fy, 1.0);
        const Eigen::Vector3d dd = rot * dir;
        if (const double t = raycast_cyl(orig, dd, cx, cy); t > 0.0) {
          depth[static_cast<std::size_t>(v) * di.width + u] = static_cast<uint16_t>(std::lround(t * kMToMm));
          sum_dist += (dir * t).norm();
          ++hit_cnt;
        }
      }
    }
  }
  mean_cam_dist_out = (hit_cnt > 0) ? (sum_dist / static_cast<double>(hit_cnt)) : 0.0;
}

}  // namespace

TEST(BlueCylinderMvpTest, ForwardKinematicsAndDirectionSigns) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_real_cfg(kin);
  ArmFkResult fk, fk_l, fk_r, fk_u;
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad(cal.arm.init_kin_deg), fk));
  EXPECT_NEAR(fk.gripping_base.pos.x(), 0.160542, 1e-4);
  EXPECT_NEAR(fk.gripping_base.pos.y(), 0.000227, 2e-4);
  EXPECT_NEAR(fk.gripping_base.pos.z(), 0.215929, 1e-4);
  EXPECT_NEAR(fk.gripping_base.rpy().y(), 0.25 * kPi, 1e-3);
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad({120.0, 130.0, 0.0, 5.0, 90.0}), fk_l));
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad({60.0, 130.0, 0.0, 5.0, 90.0}), fk_r));
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad({90.0, 150.0, 0.0, 5.0, 90.0}), fk_u));
  EXPECT_GT(fk_l.gripping_base.pos.y(), 0.03);
  EXPECT_LT(fk_r.gripping_base.pos.y(), -0.03);
  EXPECT_GT(fk_u.gripping_base.pos.z(), fk.gripping_base.pos.z());
  EXPECT_LT(kin_to_wire({120.0, 130.0, 0.0, 5.0, 90.0}, 30.0, 1000).joints_deg[0], 90);
  EXPECT_GT(kin_to_wire({60.0, 130.0, 0.0, 5.0, 90.0}, 30.0, 1000).joints_deg[0], 90);
}

TEST(BlueCylinderMvpTest, CameraMeasuresStandingBlueCylinderAccurately) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_real_cfg(kin);
  ZeroAllocHsvDetector det;
  ASSERT_TRUE(det.configure(640, 480, cal.detector).ok);
  DepthPoseEstimator3D est3d;
  est3d.init(kin);
  const CameraIntrinsics ci{480.91, 480.79, 322.33, 240.82, 640, 480};
  const CameraIntrinsics di{480.91, 400.66, 322.33, 200.68, 640, 400};
  ArmStateEstimator arm_est;
  arm_est.init(kin, 0);
  arm_est.on_hardware_readback({90.0, 130.0, 0.0, 5.0, 90.0}, cal.gripper.open_deg, 100);
  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(arm_est.snapshot(100, snap));

  std::vector<uint8_t> bgr;
  std::vector<uint16_t> depth;
  FixedVec<Detection2D, 16> dets;
  for (const auto& [cx, cy] : std::array<std::pair<double, double>, 2>{{{0.20, -0.04}, {0.52, 0.06}}}) {
    double exp_d = 0.0;
    render_blue_cylinder(*kin, snap, cx, cy, ci, di, bgr, depth, exp_d);
    ASSERT_TRUE(det.detect(bgr, 640, 480, 640 * 3, ColorId::kBlue, dets, false));
    BlockMeasurement3D meas;
    ASSERT_TRUE(est3d.estimate_block_pose(
        dets[0], det.last_component_labels(), 640, 480,
        DepthImageView{depth.data(), 640, 400, 640 * 2, DepthEncoding::k16UC1},
        ci, di, snap, 100, 1, meas));
    EXPECT_NEAR(meas.euclidean_distance_m, exp_d, 0.015);
    EXPECT_TRUE(meas.centroid_base.x() >= cx - kCylRadiusM - 0.005 &&
                meas.centroid_base.x() <= cx + kCylRadiusM + 0.005);
    EXPECT_NEAR(meas.centroid_base.y(), cy, 0.006);
    EXPECT_TRUE(meas.centroid_base.z() >= 0.015 && meas.centroid_base.z() <= kCylHeightM + 0.005);
    const double close_deg = kin->width_to_gripper_close_deg(meas.width_m);
    EXPECT_TRUE(close_deg >= cal.gripper.min_close_deg && close_deg <= cal.gripper.max_close_deg);
  }
}
