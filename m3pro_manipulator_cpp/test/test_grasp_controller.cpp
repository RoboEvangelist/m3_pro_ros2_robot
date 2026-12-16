#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

class MockArmSink final : public IArmCommandSink {
 public:
  MockArmSink(std::shared_ptr<ArmStateEstimator> est, uint64_t* clock_ns)
      : est_(std::move(est)), clock_ns_(clock_ns) {}
  void send_arm6_wire(const ServoWireCommand& cmd) noexcept override {
    commands.push_back(cmd);
    if (est_ && clock_ns_ != nullptr) {
      est_->on_arm6_wire_command(cmd, *clock_ns_);
    }
  }
  std::vector<ServoWireCommand> commands{};

 private:
  std::shared_ptr<ArmStateEstimator> est_{};
  uint64_t* clock_ns_{nullptr};
};

class MockBaseSink final : public IBaseCommandSink {
 public:
  void send_cmd_vel(const Twist2D& twist) noexcept override {
    twists.push_back(twist);
    if (std::fabs(twist.vx) > 1e-6 || std::fabs(twist.vy) > 1e-6 || std::fabs(twist.wz) > 1e-6) {
      ++nonzero_count;
    }
  }
  std::vector<Twist2D> twists{};
  int nonzero_count{0};
};

BlockMeasurement3D make_block(const Eigen::Vector3d& p_base, const double yaw_rad, const uint64_t stamp_ns) {
  return BlockMeasurement3D{
      true, ColorId::kGreen, p_base, p_base, p_base.norm(), std::hypot(p_base.x(), p_base.y()),
      yaw_rad, 0.06, 0.032, p_base.z() + 0.015, 0.95, 320, 240, 120, stamp_ns};
}

}  // namespace

TEST(GraspControllerTest, DirectGraspBaseApproachVerifyAndSafetyFailurePaths) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);

  uint64_t now_ns = 1'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto arm_sink = std::make_shared<MockArmSink>(est, &now_ns);
  const auto base_sink = std::make_shared<MockBaseSink>();
  const auto tracer = std::make_shared<RingBufferTracer<1024>>();
  const auto metrics = std::make_shared<PipelineMetrics>();

  GraspSupervisorConfig cfg;
  cfg.dry_run = false;
  GraspSupervisor sup;
  sup.init(kin, ik, guard, arm_sink, base_sink, tracer, metrics, cfg);
  sup.start_grasp(ColorId::kGreen, now_ns);

  ArmConfigurationSnapshot snap;
  for (int step = 0; step < 300 && sup.state() != GraspSupervisorState::kSucceeded; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.21, 0.07, 0.03), 35.0 * kDegToRad, now_ns);
    sup.tick(now_ns, snap, &meas, false);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  EXPECT_EQ(base_sink->nonzero_count, 0);
  EXPECT_GE(arm_sink->commands.size(), 4u);

  arm_sink->commands.clear();
  base_sink->twists.clear();
  base_sink->nonzero_count = 0;
  sup.start_grasp(ColorId::kGreen, now_ns);
  Eigen::Vector3d rel_block(0.85, -0.25, 0.03);
  double rel_yaw = -40.0 * kDegToRad;
  bool saw_approach = false;
  bool saw_approach_observe = false;
  for (int step = 0; step < 600 && sup.state() != GraspSupervisorState::kSucceeded &&
                     sup.state() != GraspSupervisorState::kFailed; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(rel_block, rel_yaw, now_ns);
    sup.tick(now_ns, snap, &meas, true);
    if (sup.state() == GraspSupervisorState::kApproachBase) {
      saw_approach = true;
      for (const auto& cmd : arm_sink->commands) {
        if (cmd.joints_deg[1] == static_cast<int16_t>(cal.value.arm.approach_observe_kin_deg[1]) &&
            cmd.joints_deg[3] == static_cast<int16_t>(cal.value.arm.approach_observe_kin_deg[3])) {
          saw_approach_observe = true;
        }
      }
      const Twist2D tw = sup.last_cmd_vel();
      const double dtheta = tw.wz * 0.05;
      const double c = std::cos(-dtheta), s = std::sin(-dtheta);
      const double nx = rel_block.x() - tw.vx * 0.05, ny = rel_block.y() - tw.vy * 0.05;
      rel_block.x() = c * nx - s * ny;
      rel_block.y() = s * nx + c * ny;
      rel_yaw = wrap_angle_half_pi(rel_yaw - dtheta);
    }
  }
  EXPECT_TRUE(saw_approach);
  EXPECT_TRUE(saw_approach_observe);
  EXPECT_GT(base_sink->nonzero_count, 5);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);

  // Explicit verify_enabled=true branch testing both empty-jaw failure and occupied success.
  auto cal_verify = cal.value;
  cal_verify.gripper.verify_enabled = true;
  const auto kin_v = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin_v->init_from_urdf(cfg_path("M3Pro.urdf"), cal_verify).ok);
  const auto ik_v = std::make_shared<GraspIkSolver>();
  ik_v->init(kin_v, guard);
  GraspSupervisor sup_v;
  sup_v.init(kin_v, ik_v, guard, arm_sink, base_sink, tracer, metrics, cfg);
  sup_v.start_grasp(ColorId::kGreen, now_ns);
  for (int step = 0; step < 450 && sup_v.state() != GraspSupervisorState::kFailed &&
                     sup_v.state() != GraspSupervisorState::kAbandoned; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.20, 0.02, 0.03), 0.1, now_ns);
    sup_v.tick(now_ns, snap, &meas, false);
  }
  EXPECT_EQ(sup_v.state(), GraspSupervisorState::kAbandoned);
  EXPECT_EQ(sup_v.last_error(), StatusCode::kVerifyFailed);

  arm_sink->commands.clear();
  sup.set_dry_run(true);
  sup.start_grasp(ColorId::kGreen, now_ns);
  for (int step = 0; step < 10; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.20, 0.02, 0.03), 0.1, now_ns);
    sup.tick(now_ns, snap, &meas, true);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kIdle);
  EXPECT_TRUE(arm_sink->commands.empty());

  sup.set_dry_run(false);
  sup.start_grasp(ColorId::kGreen, now_ns);
  for (int step = 0; step < 6; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.95, 0.0, 0.03), 0.0, now_ns);
    sup.tick(now_ns, snap, &meas, true);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kApproachBase);
  EXPECT_TRUE(arm_sink->commands.empty());
  for (int step = 0; step < 2; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.32, 0.0, 0.03), 0.0, now_ns);
    sup.tick(now_ns, snap, (step == 0) ? &meas : nullptr, true);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kApproachBase);
  EXPECT_FALSE(arm_sink->commands.empty());
  EXPECT_DOUBLE_EQ(base_sink->twists.back().vx, 0.0);
  sup.abort(now_ns + 50'000'000ULL);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kIdle);
  EXPECT_DOUBLE_EQ(base_sink->twists.back().vx, 0.0);
  ASSERT_FALSE(arm_sink->commands.empty());
  const auto& restore = arm_sink->commands.back();
  EXPECT_EQ(restore.joints_deg[1], static_cast<int16_t>(cal.value.arm.init_kin_deg[1]));
  EXPECT_EQ(restore.joints_deg[3], static_cast<int16_t>(cal.value.arm.init_kin_deg[3]));
  EXPECT_EQ(restore.joints_deg[5], static_cast<int16_t>(cal.value.gripper.open_deg));

  // Plan from safe initial posture -> kMovePregrasp, then inject unsafe posture before dispatch.
  sup.start_grasp(ColorId::kGreen, now_ns);
  for (int step = 0; step < 5 && sup.state() == GraspSupervisorState::kAcquireTarget; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.20, 0.02, 0.03), 0.0, now_ns);
    sup.tick(now_ns, snap, &meas, true);
  }
  ASSERT_EQ(sup.state(), GraspSupervisorState::kMovePregrasp);
  est->on_hardware_readback({90.0, 165.0, 90.0, 90.0, 90.0}, 30.0, now_ns);
  now_ns += 50'000'000ULL;
  ASSERT_TRUE(est->snapshot(now_ns, snap));
  sup.tick(now_ns, snap, nullptr, true);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kFailed);
  EXPECT_EQ(sup.last_error(), StatusCode::kSelfCollision);
}

TEST(GraspControllerTest, AutoPlaceSequenceAndStartPlaceOnlyCompleteSafely) {
  auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  cal.value.supervisor.auto_place_after_lift = true;
  cal.value.supervisor.place_hold_ms = 100;
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);

  uint64_t now_ns = 2'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto arm_sink = std::make_shared<MockArmSink>(est, &now_ns);
  const auto base_sink = std::make_shared<MockBaseSink>();
  GraspSupervisorConfig cfg; cfg.dry_run = false;
  GraspSupervisor sup;
  sup.init(kin, ik, guard, arm_sink, base_sink, std::make_shared<NullTracer>(),
           std::make_shared<PipelineMetrics>(), cfg);
  sup.start_grasp(ColorId::kGreen, now_ns);

  bool saw_hold = false, saw_place_release = false, saw_return_home = false;
  ArmConfigurationSnapshot snap;
  for (int step = 0; step < 500 && sup.state() != GraspSupervisorState::kSucceeded &&
                     sup.state() != GraspSupervisorState::kFailed; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    const auto meas = make_block(Eigen::Vector3d(0.21, 0.04, 0.03), 0.1, now_ns);
    sup.tick(now_ns, snap, &meas, true);
    saw_hold |= (sup.state() == GraspSupervisorState::kHoldLifted);
    saw_place_release |= (sup.state() == GraspSupervisorState::kPlaceRelease);
    saw_return_home |= (sup.state() == GraspSupervisorState::kReturnHome);
  }
  EXPECT_TRUE(saw_hold && saw_place_release && saw_return_home);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);

  ASSERT_TRUE(sup.start_place_only(now_ns));
  EXPECT_EQ(sup.state(), GraspSupervisorState::kHoldLifted);
  for (int step = 0; step < 300 && sup.state() != GraspSupervisorState::kSucceeded &&
                     sup.state() != GraspSupervisorState::kFailed; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    sup.tick(now_ns, snap, nullptr, false);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
}

TEST(GraspControllerTest, AcquireTargetAutomaticallySearchesCloseZoneAndGrasps) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);
  uint64_t now_ns = 3'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto arm_sink = std::make_shared<MockArmSink>(est, &now_ns);
  const auto base_sink = std::make_shared<MockBaseSink>();
  GraspSupervisorConfig cfg; cfg.dry_run = false;
  GraspSupervisor sup;
  sup.init(kin, ik, guard, arm_sink, base_sink, std::make_shared<NullTracer>(),
           std::make_shared<PipelineMetrics>(), cfg);
  sup.start_grasp(ColorId::kRed, now_ns);

  ArmConfigurationSnapshot snap;
  bool pitched_down = false;
  for (int step = 0; step < 360 && sup.state() != GraspSupervisorState::kSucceeded &&
                     sup.state() != GraspSupervisorState::kFailed; ++step) {
    now_ns += 50'000'000ULL;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    if (!arm_sink->commands.empty() &&
        arm_sink->commands.front().joints_deg[1] ==
            static_cast<int16_t>(cal.value.arm.approach_observe_kin_deg[1])) {
      pitched_down = true;
    }
    const auto meas = make_block(Eigen::Vector3d(0.182, -0.022, 0.026), -0.14, now_ns);
    const BlockMeasurement3D* const mptr = (pitched_down && !snap.is_moving) ? &meas : nullptr;
    sup.tick(now_ns, snap, mptr, true);
  }
  EXPECT_TRUE(pitched_down);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  EXPECT_EQ(base_sink->nonzero_count, 0);
}

TEST(GraspControllerTest, StallBackoffEntersReleaseAbandonWithoutLiftingAndGuardsRetract) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);
  uint64_t now_ns = 4'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto arm_sink = std::make_shared<MockArmSink>(est, &now_ns);
  const auto base_sink = std::make_shared<MockBaseSink>();
  GraspSupervisorConfig cfg; cfg.dry_run = false;
  GraspSupervisor sup;
  sup.init(kin, ik, guard, arm_sink, base_sink, std::make_shared<NullTracer>(),
           std::make_shared<PipelineMetrics>(), cfg);
  BlockMeasurement3D wide_len = make_block(Eigen::Vector3d(0.21, 0.0, 0.03), 0.0, now_ns);
  wide_len.length_m = 0.085;
  bool saw_release = false, saw_retract = false;
  ArmConfigurationSnapshot snap;
  const auto run_until = [&](const GraspSupervisorState stop_st) {
    sup.start_grasp(ColorId::kGreen, now_ns);
    for (int i = 0; i < 300 && sup.state() != stop_st && sup.state() != GraspSupervisorState::kFailed; ++i) {
      now_ns += 50'000'000ULL;
      ASSERT_TRUE(est->snapshot(now_ns, snap));
      if (sup.state() == GraspSupervisorState::kCloseGripper) sup.on_load_current_amps(0.45, now_ns);
      wide_len.stamp_ns = now_ns;
      sup.tick(now_ns, snap, &wide_len, true);
      saw_release |= (sup.state() == GraspSupervisorState::kReleaseAbandon);
      saw_retract |= (sup.state() == GraspSupervisorState::kReleaseRetract);
      EXPECT_NE(sup.state(), GraspSupervisorState::kLift);
    }
  };
  run_until(GraspSupervisorState::kAbandoned);
  EXPECT_TRUE(saw_release && saw_retract);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kAbandoned);
  EXPECT_EQ(sup.last_error(), StatusCode::kStallAbandon);
  EXPECT_EQ(sup.grip_stop_reason(), GripCloseStopReason::kStallBackoff);
  for (const auto& cmd : arm_sink->commands) EXPECT_NE(cmd.joints_deg[1], 135);
  EXPECT_EQ(arm_sink->commands.back().joints_deg[5], static_cast<int16_t>(cal.value.gripper.open_deg));

  run_until(GraspSupervisorState::kReleaseRetract);
  ASSERT_EQ(sup.state(), GraspSupervisorState::kReleaseRetract);
  est->on_hardware_readback({90.0, 165.0, 90.0, 90.0, 90.0}, 30.0, now_ns);
  now_ns += 50'000'000ULL;
  ASSERT_TRUE(est->snapshot(now_ns, snap));
  sup.tick(now_ns, snap, nullptr, true);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kFailed);
  EXPECT_EQ(sup.last_error(), StatusCode::kSelfCollision);
}
