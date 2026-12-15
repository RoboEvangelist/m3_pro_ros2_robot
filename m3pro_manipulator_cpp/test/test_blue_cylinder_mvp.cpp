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

struct MockArmSink final : IArmCommandSink {
  MockArmSink(std::shared_ptr<ArmStateEstimator> est, uint64_t* clk)
      : est_(std::move(est)), clk_(clk) {}
  void send_arm6_wire(const ServoWireCommand& cmd) noexcept override {
    cmds.push_back(cmd);
    if (est_ && clk_) est_->on_arm6_wire_command(cmd, *clk_);
  }
  std::vector<ServoWireCommand> cmds{};
  std::shared_ptr<ArmStateEstimator> est_{};
  uint64_t* clk_{nullptr};
};

struct MockBaseSink final : IBaseCommandSink {
  void send_cmd_vel(const Twist2D& twist) noexcept override { twists.push_back(twist); }
  std::vector<Twist2D> twists{};
};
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
    if (cx < 0.30) {
      GraspIkSolver ik_check;
      ik_check.init(kin, std::make_shared<CollisionGuard>());
      GraspIkSolution pre_s, gr_s;
      ASSERT_TRUE(ik_check.plan_safe_grasp(
          cal.arm.init_kin_deg, meas.centroid_base, meas.yaw_base_rad,
          cal.gripper.open_deg, close_deg, pre_s, gr_s));
      EXPECT_NEAR(gr_s.kin_deg[4], 90.0, 10.0);
      ArmFkResult fk_g;
      ASSERT_TRUE(kin->forward_kinematics(gr_s.urdf_rad, fk_g));
      EXPECT_LT(std::fabs(fk_g.jaw_axis_base.z()), 0.08);
    }
  }
}

TEST(BlueCylinderMvpTest, SupervisorMovesCorrectDirectionAndGraspsBlueCylinder) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_real_cfg(kin);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);
  const auto tracer = std::make_shared<RingBufferTracer<kDefaultTraceCapacity>>();
  const auto metrics = std::make_shared<PipelineMetrics>();
  uint64_t now_ns = kSecToNs;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto arm_sink = std::make_shared<MockArmSink>(est, &now_ns);
  const auto base_sink = std::make_shared<MockBaseSink>();
  GraspSupervisor sup;
  sup.init(kin, ik, guard, arm_sink, base_sink, tracer, metrics,
           GraspSupervisorConfig::from_supervisor_params(cal.supervisor, false));
  const auto make_cyl = [&kin](const double x, const double y, const uint64_t t) {
    const Eigen::Vector3d p(x, y, 0.03);
    const Eigen::Vector3d& arm1 = kin->arm1_origin_base();
    const double yaw = wrap_angle_half_pi(std::atan2(y - arm1.y(), x - arm1.x()));
    return BlockMeasurement3D{
        true, ColorId::kBlue, p, p, p.norm(), std::hypot(x, y), yaw,
        2.0 * kCylRadiusM, 2.0 * kCylRadiusM, 0.04, 0.95, 320, 240, 120, t};
  };
  for (const auto& [yc, w_sign] : std::array<std::pair<double, int>, 2>{{{+0.05, +1}, {-0.05, -1}}}) {
    arm_sink->cmds.clear();
    sup.start_grasp(ColorId::kBlue, now_ns);
    ArmConfigurationSnapshot snap;
    for (int i = 0; i < 300 && sup.state() != GraspSupervisorState::kSucceeded; ++i) {
      now_ns += kTickStepNs;
      ASSERT_TRUE(est->snapshot(now_ns, snap));
      const auto m = make_cyl(0.20, yc, now_ns);
      sup.tick(now_ns, snap, &m, true);
    }
    ASSERT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
    ASSERT_GE(arm_sink->cmds.size(), 4u);
    EXPECT_LT((arm_sink->cmds[0].joints_deg[0] - 90) * w_sign, 0);
    EXPECT_NEAR(arm_sink->cmds[1].joints_deg[4], 90, 10);
    ArmFkResult fp, fg, fl;
    ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad(wire_to_kin_deg(arm_sink->cmds[0])), fp));
    ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad(wire_to_kin_deg(arm_sink->cmds[1])), fg));
    ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad(wire_to_kin_deg(arm_sink->cmds.back())), fl));
    EXPECT_GT(fp.gripping_base.pos.z(), fg.gripping_base.pos.z());
    EXPECT_LT((fp.gripping_base.pos.head<2>() - fg.gripping_base.pos.head<2>()).norm(), 0.003);
    EXPECT_EQ(arm_sink->cmds[1].joints_deg[kGripperWireIndex], 30);
    EXPECT_GE(arm_sink->cmds[arm_sink->cmds.size() - 2].joints_deg[kGripperWireIndex],
              static_cast<int16_t>(sup.active_grip_hold_deg()));
    EXPECT_EQ(arm_sink->cmds.back().joints_deg[kGripperWireIndex],
              arm_sink->cmds[arm_sink->cmds.size() - 2].joints_deg[kGripperWireIndex]);
    EXPECT_GT(fl.gripping_base.pos.z(), fg.gripping_base.pos.z());
  }
  {
    arm_sink->cmds.clear();
    sup.start_grasp(ColorId::kBlue, now_ns);
    ArmConfigurationSnapshot snap_c;
    for (int i = 0; i < 300 && sup.state() != GraspSupervisorState::kSucceeded; ++i) {
      now_ns += kTickStepNs;
      ASSERT_TRUE(est->snapshot(now_ns, snap_c));
      if (sup.state() == GraspSupervisorState::kCloseGripper && snap_c.gripper.wire_deg >= 108.0) {
        sup.on_load_current_amps(0.26, now_ns);
      } else {
        sup.on_load_current_amps(0.01, now_ns);
      }
      const auto m = make_cyl(0.20, 0.0, now_ns);
      sup.tick(now_ns, snap_c, &m, true);
    }
    EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
    EXPECT_EQ(sup.grip_stop_reason(), GripCloseStopReason::kTargetEffort);
    EXPECT_LT(sup.active_grip_hold_deg(), 118.0);
    EXPECT_EQ(arm_sink->cmds.back().joints_deg[kGripperWireIndex],
              static_cast<int16_t>(std::lround(sup.active_grip_hold_deg())));
  }
  sup.start_grasp(ColorId::kBlue, now_ns);
  base_sink->twists.clear();
  double bx = 0.52, by = -0.08;
  ArmConfigurationSnapshot snap;
  for (int i = 0; i < 600 && sup.state() != GraspSupervisorState::kSucceeded; ++i) {
    now_ns += kTickStepNs;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto m = make_cyl(bx, by, now_ns);
    sup.tick(now_ns, snap, &m, true);
    if (sup.state() == GraspSupervisorState::kApproachBase) {
      const Twist2D tw = sup.last_cmd_vel();
      const double dth = tw.wz * 0.05, c = std::cos(-dth), s = std::sin(-dth);
      const double nx = bx - tw.vx * 0.05, ny = by - tw.vy * 0.05;
      bx = c * nx - s * ny; by = s * nx + c * ny;
    }
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  EXPECT_TRUE(base_sink->twists.front().vx > 0.0 && base_sink->twists.front().vy < 0.0 &&
              base_sink->twists.front().wz < 0.0);
  EXPECT_EQ(metrics->safety_rejections.load(), 0u);
  std::vector<TraceEvent> tbuf(kDefaultTraceCapacity);
  const std::size_t nev = tracer->copy_recent(tbuf);
  for (const StageId st : {StageId::kAcquireTarget, StageId::kBaseApproach, StageId::kSolveIk,
                           StageId::kPregrasp, StageId::kDescendGrasp, StageId::kCloseGripper,
                           StageId::kLift, StageId::kDone}) {
    EXPECT_TRUE(std::any_of(tbuf.begin(), tbuf.begin() + static_cast<std::ptrdiff_t>(nev),
                            [st](const TraceEvent& ev) { return ev.stage == st; }));
  }
}

TEST(BlueCylinderMvpTest, YamlParametersTuneGraspWithoutRecompilation) {
  std::shared_ptr<M3ProKinematics> kin_b;
  const CalibrationConfig cal_b = load_real_cfg(kin_b);
  GraspIkSolver ik_b;
  ik_b.init(kin_b, std::make_shared<CollisionGuard>());
  GraspIkSolution pb, gb, pt, gt;
  ASSERT_TRUE(ik_b.plan_safe_grasp(cal_b.arm.init_kin_deg, {0.20, 0.0, 0.03}, 0.0, 30.0, 142.0, pb, gb));
  const std::string tuned = "/tmp/m3pro_mvp_tune.yaml";
  std::ifstream src(cfg_path("manipulator_config.yaml"));
  std::ostringstream ss; ss << src.rdbuf();
  std::string y = ss.str();
  const auto replace_yaml_scalar = [](std::string& doc, const std::string& key, const std::string& val) {
    const std::string prefix = key + ":";
    const std::size_t pos = doc.find(prefix);
    ASSERT_NE(pos, std::string::npos);
    const std::size_t eol = doc.find('\n', pos);
    doc.replace(pos, ((eol == std::string::npos) ? doc.size() : eol) - pos, prefix + " " + val);
  };
  const double exp_x_off = cal_b.workspace.grasp_x_offset_m + 0.015;
  const double exp_sq = cal_b.gripper.squeeze_margin_m + 0.006;
  const auto fmt = [](const double v) { std::ostringstream o; o << v; return o.str(); };
  replace_yaml_scalar(y, "grasp_x_offset_m", fmt(exp_x_off));
  replace_yaml_scalar(y, "squeeze_margin_m", fmt(exp_sq));
  replace_yaml_scalar(y, "floor_gripper_tcp_min_z_m", "0.016");
  replace_yaml_scalar(y, "required_consistent_samples", "2");
  { std::ofstream dst(tuned); dst << y; }
  const auto cal = load_and_validate_calibration(cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), tuned);
  std::remove(tuned.c_str());
  ASSERT_TRUE(cal.ok) << cal.detail.c_str();
  EXPECT_NEAR(cal.value.workspace.grasp_x_offset_m, exp_x_off, 1e-9);
  EXPECT_NEAR(cal.value.gripper.squeeze_margin_m, exp_sq, 1e-9);
  EXPECT_DOUBLE_EQ(cal.value.safety.floor_gripper_tcp_min_z_m, 0.016);
  EXPECT_EQ(cal.value.supervisor.required_consistent_samples, 2u);
  const auto kin_t = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin_t->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  GraspIkSolver ik_t;
  ik_t.init(kin_t, std::make_shared<CollisionGuard>());
  ASSERT_TRUE(ik_t.plan_safe_grasp(cal.value.arm.init_kin_deg, {0.20, 0.0, 0.03}, 0.0, 30.0, 142.0, pt, gt));
  EXPECT_NEAR(gt.achieved_ee_pose.pos.x() - gb.achieved_ee_pose.pos.x(), 0.015, 0.003);
  EXPECT_GT(kin_t->width_to_gripper_close_deg(0.025), kin_b->width_to_gripper_close_deg(0.025));
}
