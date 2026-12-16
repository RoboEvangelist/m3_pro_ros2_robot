#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

}  // namespace

TEST(CalibrationTest, LoadsRealRobotFilesAndRejectsInvalidConfigs) {
  const auto res = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok) << res.detail.c_str();
  EXPECT_NEAR(res.value.cartesian_offset_base.x(), 0.0015198645076754946, 1e-12);
  EXPECT_NEAR(res.value.cartesian_offset_base.y(), 0.012559921068597654, 1e-12);
  EXPECT_NEAR(res.value.cartesian_offset_base.z(), -0.007798918843360335, 1e-12);
  EXPECT_DOUBLE_EQ(res.value.workspace.min_grasp_z_m, 0.012);
  EXPECT_DOUBLE_EQ(res.value.arm.lift_kin_deg[1], 135.0);
  EXPECT_DOUBLE_EQ(res.value.arm.approach_observe_kin_deg[1], 120.0);
  EXPECT_DOUBLE_EQ(res.value.arm.approach_observe_max_x_m, 0.34);
  EXPECT_TRUE(res.value.arm.use_approach_observe_posture);
  EXPECT_TRUE(res.value.pointcloud.enabled);
  EXPECT_EQ(res.value.pointcloud.sample_stride, 2u);
  EXPECT_NEAR(res.value.supervisor.place_target_base_m.x(), 0.210, 1e-9);

  EXPECT_EQ(
      load_and_validate_calibration("/no/urdf", cfg_path("offset_value.yaml"),
                                    cfg_path("manipulator_config.yaml")).code,
      StatusCode::kFileNotFound);

  const std::string bad_yaml = "/tmp/m3pro_bad_test.yaml";
  {
    std::ofstream ofs(bad_yaml);
    ofs << "bad_key: 1\n";
  }
  EXPECT_EQ(
      load_and_validate_calibration(
          cfg_path("M3Pro.urdf"), bad_yaml, cfg_path("manipulator_config.yaml")).code,
      StatusCode::kParseError);
  std::remove(bad_yaml.c_str());

  const auto expect_invalid = [](const auto& mutator) {
    CalibrationConfig bad = CalibrationConfig::defaults();
    mutator(bad);
    EXPECT_FALSE(bad.validate().ok);
  };
  expect_invalid([](CalibrationConfig& c) { c.cartesian_offset_base.x() = 0.99; });
  expect_invalid([](CalibrationConfig& c) { c.end_to_cam_optical.rot(0, 0) = 5.0; });
  expect_invalid([](CalibrationConfig& c) { c.min_depth_m = 5.0; });
  expect_invalid([](CalibrationConfig& c) { c.arm.kin_min_deg[0] = 200.0; });
  expect_invalid([](CalibrationConfig& c) { c.arm.max_slew_deg_per_sec = -1.0; });
  expect_invalid([](CalibrationConfig& c) { c.gripper.min_deg = 200.0; });
  expect_invalid([](CalibrationConfig& c) { c.gripper.min_graspable_width_m = 0.0; });
  expect_invalid([](CalibrationConfig& c) { c.workspace.min_reach_r_m = 0.5; });
  expect_invalid([](CalibrationConfig& c) { c.base_approach.max_vx_mps = 0.0; });
  expect_invalid([](CalibrationConfig& c) { c.detector.min_area_px = 0; });
  expect_invalid([](CalibrationConfig& c) { c.supervisor.required_consistent_samples = 0; });
  expect_invalid([](CalibrationConfig& c) { c.arm.approach_observe_kin_deg[1] = 190.0; });
  expect_invalid([](CalibrationConfig& c) { c.pointcloud.sample_stride = 0; });
  expect_invalid([](CalibrationConfig& c) { c.pointcloud.min_cluster_points = 1; });
  expect_invalid([](CalibrationConfig& c) { c.pointcloud.min_object_height_m = 0.25; });
  expect_invalid([](CalibrationConfig& c) { c.supervisor.place_target_base_m.z() = 0.001; });
}

TEST(KinematicsAndIkTest, ForwardKinematicsHandEyeJointsAndSafeArbitraryPoseIk) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);

  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  GraspIkSolver solver;
  solver.init(kin, guard);

  ArmFkResult fk;
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad({90.0, 130.0, 0.0, 5.0, 90.0}), fk));
  EXPECT_NEAR(fk.gripping_base.pos.x(), 0.16054, 0.001);
  EXPECT_NEAR(fk.gripping_base.pos.z(), 0.21593, 0.001);
  EXPECT_NEAR(fk.gripping_base.rpy().y(), 0.78540, 0.01);

  ArmFkResult fk_roll;
  ASSERT_TRUE(kin->forward_kinematics(kin_deg_to_urdf_rad({90.0, 130.0, 0.0, 5.0, 35.0}), fk_roll));
  EXPECT_LT((fk.cam_optical_base.pos - fk_roll.cam_optical_base.pos).norm(), 1e-12);

  std::array<double, kNumUrdfJoints> all_j{};
  M3ProKinematics::fill_all_urdf_joint_positions(
      kin_deg_to_urdf_rad({90.0, 130.0, 0.0, 5.0, 90.0}), -0.5, all_j);
  EXPECT_DOUBLE_EQ(all_j[5], -0.5);
  EXPECT_DOUBLE_EQ(all_j[8], 0.5);
  EXPECT_DOUBLE_EQ(all_j[15], 0.0);

  const std::array<double, 4> radii{0.190, 0.205, 0.220, 0.235};
  const std::array<double, 3> azimuths_deg{-18.0, 0.0, 45.0};
  const std::array<double, 3> heights{0.025, 0.06, 0.12};
  const std::array<double, 4> obj_yaws_deg{-60.0, -20.0, 25.0, 70.0};

  int idx = 0;
  const GraspIkOptions opts;
  for (const double r : radii) {
    for (const double az_deg : azimuths_deg) {
      for (const double z : heights) {
        const double az = az_deg * kDegToRad;
        const Eigen::Vector3d target(0.0336 + r * std::cos(az), r * std::sin(az), z);
        const double yaw = obj_yaws_deg[static_cast<std::size_t>(idx++) % obj_yaws_deg.size()] *
                           kDegToRad;
        GraspIkSolution sol;
        ASSERT_TRUE(solver.solve_grasp_ik(target, yaw, opts, sol))
            << "Failed IK r=" << r << " az=" << az_deg << " z=" << z;
        EXPECT_LT(sol.pos_error_m, opts.pos_tol_m);
        EXPECT_LT(sol.jaw_ortho_error_rad * kRadToDeg, 1.0);
        EXPECT_TRUE(guard->check_posture(*kin, sol.kin_deg, cal.value.gripper.open_deg).safe);
      }
    }
  }

  GraspIkSolution pre_sol, gr_sol;
  ASSERT_TRUE(solver.plan_safe_grasp(
      cal.value.arm.init_kin_deg, Eigen::Vector3d(0.20, 0.04, 0.03), 0.35,
      cal.value.gripper.open_deg, cal.value.gripper.close_deg, pre_sol, gr_sol));
  EXPECT_TRUE(pre_sol.valid && gr_sol.valid);

  EXPECT_FALSE(solver.plan_safe_grasp(
      cal.value.arm.init_kin_deg, Eigen::Vector3d(0.20, 0.0, 0.005), 0.0, 30.0, 142.0, pre_sol, gr_sol));
  EXPECT_FALSE(solver.plan_safe_grasp(
      cal.value.arm.init_kin_deg, Eigen::Vector3d(0.75, 0.0, 0.03), 0.0, 30.0, 142.0, pre_sol, gr_sol));
  EXPECT_FALSE(solver.solve_grasp_ik(Eigen::Vector3d(-0.20, 0.0, 0.03), 0.0, opts, gr_sol));
  EXPECT_FALSE(solver.solve_grasp_ik(Eigen::Vector3d(0.14, -0.11, 0.025), 0.0, opts, gr_sol));
}

TEST(CalibrationAndKinematicsTest, OversizedRejectionAndMultiAngleGraspFallback) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);

  GraspIkSolution pre, gr;
  double eff_w = 0.0, close_deg = 0.0;
  std::size_t ang_idx = 0;
  StatusCode st = StatusCode::kOk;
  EXPECT_FALSE(ik->plan_safe_grasp_for_shape(
      cal.value.arm.init_kin_deg, {0.21, 0.0, 0.03}, 0.0, 0.082, 0.075,
      cal.value.gripper.open_deg, 0U, pre, gr, eff_w, close_deg, ang_idx, st));
  EXPECT_EQ(st, StatusCode::kObjectTooWide);
  ASSERT_TRUE(ik->plan_safe_grasp_for_shape(
      cal.value.arm.init_kin_deg, {0.21, 0.0, 0.03}, 0.0, 0.036, 0.074,
      cal.value.gripper.open_deg, 0U, pre, gr, eff_w, close_deg, ang_idx, st));
  EXPECT_EQ(ang_idx, 1u);
  EXPECT_NEAR(eff_w, 0.036, 0.004);
  EXPECT_LE(eff_w, cal.value.gripper.max_graspable_width_m);

  uint64_t now_ns = 5'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  struct ArmRec final : IArmCommandSink, IBaseCommandSink {
    ArmRec(std::shared_ptr<ArmStateEstimator> e, uint64_t* t) : est(e), now(t) {}
    void send_arm6_wire(const ServoWireCommand& c) noexcept override { cmds.push_back(c); est->on_arm6_wire_command(c, *now); }
    void send_cmd_vel(const Twist2D& tw) noexcept override { nz_vel += (std::hypot(tw.vx, tw.vy) > 1e-6 || std::fabs(tw.wz) > 1e-6); }
    std::shared_ptr<ArmStateEstimator> est; uint64_t* now; std::vector<ServoWireCommand> cmds{}; int nz_vel{0};
  };
  const auto sink = std::make_shared<ArmRec>(est, &now_ns);
  const auto metrics = std::make_shared<PipelineMetrics>();
  GraspSupervisor sup;
  sup.init(kin, ik, guard, sink, sink, std::make_shared<NullTracer>(), metrics,
           GraspSupervisorConfig::from_supervisor_params(cal.value.supervisor, false));

  const auto run_sup = [&](double x, double len, double wid, int ticks, double* good_load,
                           int16_t* r1 = nullptr, int16_t* r2 = nullptr) -> bool {
    ArmConfigurationSnapshot snap;
    bool retract = false, rel = false;
    sup.start_grasp(ColorId::kRed, now_ns);
    for (int i = 0; i < ticks && sup.state() < GraspSupervisorState::kAbandoned; ++i) {
      now_ns += 50'000'000ULL;
      if (!est->snapshot(now_ns, snap)) return false;
      if (sup.state() == GraspSupervisorState::kDescendGrasp && r1 && r2)
        (rel ? *r2 : *r1) = static_cast<int16_t>(std::lround(sup.planned_grasp_ik().kin_deg[4]));
      if (good_load && sup.state() == GraspSupervisorState::kCloseGripper)
        sup.on_load_current_amps(rel ? *good_load : 0.45, now_ns);
      rel |= (sup.state() == GraspSupervisorState::kReleaseAbandon);
      retract |= (sup.state() == GraspSupervisorState::kReleaseRetract);
      const BlockMeasurement3D m{true, ColorId::kRed, {x, 0.0, 0.03}, {x, 0.0, 0.03}, x, x, 0.0,
                                 len, wid, 0.045, 0.95, 320, 240, 120, now_ns};
      sup.tick(now_ns, snap, &m, true);
    }
    return retract;
  };
  run_sup(0.45, 0.082, 0.075, 15, nullptr);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kAbandoned);
  EXPECT_EQ(sup.last_error(), StatusCode::kObjectTooWide);
  EXPECT_EQ(metrics->safety_rejections.load(), 1u);
  EXPECT_EQ(sink->nz_vel + static_cast<int>(sink->cmds.size()), 0);
  double good_load = 0.16; int16_t roll1 = -1, roll2 = -1;
  EXPECT_TRUE(run_sup(0.21, 0.046, 0.034, 500, &good_load, &roll1, &roll2));
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  EXPECT_NE(roll1, roll2);
}
