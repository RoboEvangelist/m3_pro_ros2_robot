#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/compliant_gripper.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) { return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name; }

CalibrationConfig load_cfg(std::shared_ptr<M3ProKinematics>& kin) {
  const auto res = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  EXPECT_TRUE(res.ok);
  kin = std::make_shared<M3ProKinematics>();
  EXPECT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), res.value).ok);
  return res.value;
}

class GripSink final : public IArmCommandSink, public IBaseCommandSink {
 public:
  GripSink(std::shared_ptr<ArmStateEstimator> est, uint64_t* t) : est_(est), t_(t) {}
  void send_arm6_wire(const ServoWireCommand& cmd) noexcept override {
    cmds.push_back(cmd);
    if (est_ && t_ != nullptr) est_->on_arm6_wire_command(cmd, *t_);
  }
  void send_cmd_vel(const Twist2D&) noexcept override {}
  std::vector<ServoWireCommand> cmds{};
  std::shared_ptr<ArmStateEstimator> est_;
  uint64_t* t_;
};

}  // namespace

TEST(CompliantGripperTest, ContactAngleAndVirtualSpringCapScaleWithObjectWidth) {
  std::shared_ptr<M3ProKinematics> kin;
  load_cfg(kin);
  CompliantGripperController wide, med, thin;
  wide.begin(*kin, 0.050, 144.0, 1'000'000ULL);
  med.begin(*kin, 0.035, 144.0, 1'000'000ULL);
  thin.begin(*kin, 0.020, 144.0, 1'000'000ULL);
  EXPECT_LT(wide.contact_deg(), med.contact_deg());
  EXPECT_LT(med.contact_deg(), thin.contact_deg());
  EXPECT_LT(wide.max_target_deg(), med.max_target_deg());
  EXPECT_LT(med.max_target_deg(), thin.max_target_deg());
  EXPECT_NEAR(wide.max_target_deg(), 101.7, 0.5);
  EXPECT_NEAR(med.max_target_deg(), 134.8, 0.5);
  EXPECT_DOUBLE_EQ(thin.max_target_deg(), kin->calibration().gripper.max_close_deg);
}

TEST(CompliantGripperTest, StopsClosingImmediatelyWhenTargetGripCurrentReached) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  CompliantGripperController ctrl;
  uint64_t t_ns = 1'000'000'000ULL;
  ctrl.begin(*kin, 0.035, 144.0, t_ns);

  double cmd_deg = 0.0;
  int16_t cmd_ms = 0;
  double cur_deg = cal.gripper.open_deg;
  for (int i = 0; i < 60; ++i) {
    t_ns += 50 * kMsToNs;
    if (cur_deg >= 108.0) {
      ctrl.on_direct_load_amps(0.24, t_ns, cal.compliant_gripper);
    } else {
      ctrl.on_direct_load_amps(0.10, t_ns, cal.compliant_gripper);
    }
    const GripStepAction act = ctrl.step(t_ns, false, *kin, cmd_deg, cmd_ms);
    if (act == GripStepAction::kCommandGripper) {
      cur_deg = cmd_deg;
    } else if (act == GripStepAction::kFinished) {
      break;
    }
  }
  EXPECT_EQ(ctrl.stop_reason(), GripCloseStopReason::kTargetEffort);
  EXPECT_LT(ctrl.hold_deg(), 116.0);
  EXPECT_GT(ctrl.hold_deg(), ctrl.pre_close_deg());
}

TEST(CompliantGripperTest, HardStallOverCurrentTriggersImmediateBackoffRelief) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  CompliantGripperController ctrl;
  uint64_t t_ns = 1'000'000'000ULL;
  ctrl.begin(*kin, 0.035, 144.0, t_ns);

  double cmd_deg = 0.0;
  int16_t cmd_ms = 0;
  double peak_deg = 0.0;
  for (int i = 0; i < 60; ++i) {
    t_ns += 50 * kMsToNs;
    if (peak_deg >= 108.0) {
      ctrl.on_direct_load_amps(0.62, t_ns, cal.compliant_gripper);
    } else {
      ctrl.on_direct_load_amps(0.01, t_ns, cal.compliant_gripper);
    }
    const GripStepAction act = ctrl.step(t_ns, false, *kin, cmd_deg, cmd_ms);
    if (act == GripStepAction::kCommandGripper) {
      peak_deg = std::max(peak_deg, cmd_deg);
    } else if (act == GripStepAction::kFinished) {
      break;
    }
  }
  EXPECT_EQ(ctrl.stop_reason(), GripCloseStopReason::kStallBackoff);
  EXPECT_NEAR(peak_deg - ctrl.hold_deg(), cal.compliant_gripper.stall_backoff_deg, 1.0);
}

TEST(CompliantGripperTest, CompensatedRailVoltageSagIsolatesServoCurrentFromSocLoad) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);
  uint64_t now_ns = 1'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>();
  est->init(kin, now_ns);
  const auto sink = std::make_shared<GripSink>(est, &now_ns);
  const auto tracer = std::make_shared<RingBufferTracer<256>>();
  const auto metrics = std::make_shared<PipelineMetrics>();

  GraspSupervisor sup;
  sup.init(kin, ik, guard, sink, sink, tracer, metrics,
           GraspSupervisorConfig::from_supervisor_params(cal.supervisor, false));
  sup.start_grasp(ColorId::kBlue, now_ns);

  ArmConfigurationSnapshot snap;
  double servo_sag_v = 0.0;
  for (int i = 0; i < 300 && sup.state() != GraspSupervisorState::kSucceeded; ++i) {
    now_ns += 50 * kMsToNs;
    ASSERT_TRUE(est->snapshot(now_ns, snap));
    // Simulate Jetson CPU current jump (0.7 -> 1.4 A with 98 mV rail drop) that MUST cancel out.
    const double soc_a = (i % 4 < 2) ? 0.70 : 1.40;
    const double soc_drop = cal.compliant_gripper.rail_internal_resistance_ohm * soc_a;
    if (sup.state() == GraspSupervisorState::kCloseGripper && snap.gripper.wire_deg >= 108.0) {
      servo_sag_v = 0.035;  // 0.035 V / 0.14 Ohm = 0.25 A servo grip load!
    }
    sup.on_rail_power_sample(11.10 - soc_drop - servo_sag_v, soc_a, now_ns);
    const BlockMeasurement3D cyl{
        true, ColorId::kBlue, {0.21, 0.0, 0.03}, {0.21, 0.0, 0.03}, 0.212, 0.21, 0.0,
        0.035, 0.035, 0.04, 0.95, 320, 240, 120, now_ns};
    sup.tick(now_ns, snap, &cyl, true);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  EXPECT_EQ(sup.grip_stop_reason(), GripCloseStopReason::kTargetEffort);
  EXPECT_GT(metrics->compliant_load_stops.load(), 0u);
  EXPECT_LT(sup.active_grip_hold_deg(), 118.0);
  EXPECT_EQ(sink->cmds.back().joints_deg[kGripperWireIndex],
            static_cast<int16_t>(std::lround(sup.active_grip_hold_deg())));
}

TEST(CompliantGripperTest, StopReasonNamesAndEmptyAirRippleRejection) {
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kNone), "NONE");
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kDisabledFallback), "FALLBACK");
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kSpringCap), "SPRING_CAP");
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kTargetEffort), "TARGET_EFFORT");
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kStallBackoff), "STALL_BACKOFF");
  EXPECT_EQ(grip_stop_reason_name(GripCloseStopReason::kTelemetryStale), "TELEMETRY_STALE");
  EXPECT_EQ(grip_stop_reason_name(static_cast<GripCloseStopReason>(99)), "UNKNOWN");

  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  CompliantGripperController ctrl;
  uint64_t t_ns = 1'000'000'000ULL;
  ctrl.begin(*kin, 0.035, 144.0, t_ns);
  double cmd_deg = 0.0;
  int16_t cmd_ms = 0;
  for (int i = 0; i < 120; ++i) {
    t_ns += 50 * kMsToNs;
    // Simulate 0.086 A empty-air INA3221 noise ripple (must NOT trip 0.105 A target_grip_current_a).
    ctrl.on_direct_load_amps((i < 12) ? 0.0 : 0.086, t_ns, cal.compliant_gripper);
    if (ctrl.step(t_ns, false, *kin, cmd_deg, cmd_ms) == GripStepAction::kFinished) {
      break;
    }
  }
  EXPECT_EQ(ctrl.stop_reason(), GripCloseStopReason::kSpringCap);
}

TEST(CompliantGripperTest, StaleTelemetryMidCloseStopsAndBacksOff) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  CompliantGripperController ctrl;
  uint64_t t_ns = 2'000'000'000ULL;
  ctrl.begin(*kin, 0.035, 144.0, t_ns);
  double cmd_deg = 0.0;
  int16_t cmd_ms = 0;
  for (int i = 0; i < 40; ++i) {
    t_ns += 150 * kMsToNs;
    if (i < 3) ctrl.on_direct_load_amps(0.04, t_ns, cal.compliant_gripper);
    if (ctrl.step(t_ns, false, *kin, cmd_deg, cmd_ms) == GripStepAction::kFinished) break;
  }
  EXPECT_EQ(ctrl.stop_reason(), GripCloseStopReason::kTelemetryStale);
}

TEST(CompliantGripperTest, TelemetryStatusProvenanceFreshnessAndStaleAge) {
  EXPECT_EQ(grip_telemetry_source_name(GripTelemetrySource::kNone), "none");
  EXPECT_EQ(grip_telemetry_source_name(GripTelemetrySource::kDirectAmps), "direct_amps");
  EXPECT_EQ(grip_telemetry_source_name(GripTelemetrySource::kRailSag), "ina3221_sag");
  EXPECT_EQ(grip_telemetry_source_name(static_cast<GripTelemetrySource>(99)), "none");
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  CompliantGripperController ctrl;
  const uint64_t t0 = 10'000'000'000ULL;
  auto st = ctrl.telemetry_status(t0, cal.compliant_gripper);
  EXPECT_EQ(st.source, GripTelemetrySource::kNone); EXPECT_FALSE(st.fresh); EXPECT_EQ(st.age_ms, 0u);
  ctrl.on_rail_power(11.2, 0.5, t0, cal.compliant_gripper);
  st = ctrl.telemetry_status(t0 + 20 * kMsToNs, cal.compliant_gripper);
  EXPECT_EQ(st.source, GripTelemetrySource::kRailSag); EXPECT_TRUE(st.fresh); EXPECT_EQ(st.age_ms, 20u);
  ctrl.on_direct_load_amps(0.09, t0 + 30 * kMsToNs, cal.compliant_gripper);
  st = ctrl.telemetry_status(t0 + 40 * kMsToNs, cal.compliant_gripper);
  EXPECT_EQ(st.source, GripTelemetrySource::kDirectAmps); EXPECT_TRUE(st.fresh); EXPECT_EQ(st.age_ms, 10u);
  st = ctrl.telemetry_status(t0 + 900 * kMsToNs, cal.compliant_gripper);
  EXPECT_EQ(st.source, GripTelemetrySource::kDirectAmps); EXPECT_FALSE(st.fresh); EXPECT_EQ(st.age_ms, 870u);
  ctrl.on_rail_power(11.1, 0.4, t0 + 950 * kMsToNs, cal.compliant_gripper);
  st = ctrl.telemetry_status(t0 + 2000 * kMsToNs, cal.compliant_gripper);
  EXPECT_EQ(st.source, GripTelemetrySource::kRailSag); EXPECT_FALSE(st.fresh); EXPECT_EQ(st.age_ms, 1050u);
}

TEST(CompliantGripperTest, TightenedGripRetainsFullPreloadAndPreservesHoldAcrossPlaceAt) {
  std::shared_ptr<M3ProKinematics> kin;
  const CalibrationConfig cal = load_cfg(kin);
  EXPECT_DOUBLE_EQ(cal.compliant_gripper.hold_relief_deg, 0.0);
  CompliantGripperController ctrl;
  uint64_t t_ns = 1'000'000'000ULL;
  ctrl.begin(*kin, 0.035, cal.gripper.close_deg, t_ns);
  double cmd_deg = 0.0; int16_t cmd_ms = 0;
  for (int i = 0; i < 120; ++i) {
    t_ns += 50 * kMsToNs; ctrl.on_direct_load_amps(0.02, t_ns, cal.compliant_gripper);
    if (ctrl.step(t_ns, false, *kin, cmd_deg, cmd_ms) == GripStepAction::kFinished) break;
  }
  EXPECT_EQ(ctrl.stop_reason(), GripCloseStopReason::kSpringCap);
  EXPECT_NEAR(ctrl.hold_deg(), ctrl.max_target_deg(), 1e-6);

  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>(); ik->init(kin, guard);
  const auto est = std::make_shared<ArmStateEstimator>(); est->init(kin, t_ns);
  const auto sink = std::make_shared<GripSink>(est, &t_ns);
  GraspSupervisor sup;
  sup.init(kin, ik, guard, sink, sink, std::make_shared<NullTracer>(),
           std::make_shared<PipelineMetrics>(),
           GraspSupervisorConfig::from_supervisor_params(cal.supervisor, false));
  sup.start_grasp(ColorId::kAny, t_ns);
  ArmConfigurationSnapshot snap;
  for (int i = 0; i < 300 && sup.state() != GraspSupervisorState::kSucceeded; ++i) {
    t_ns += 50 * kMsToNs; ASSERT_TRUE(est->snapshot(t_ns, snap));
    const BlockMeasurement3D blk{true, ColorId::kAny, {0.21, 0.0, 0.03}, {0.21, 0.0, 0.03},
                               0.212, 0.21, 0.0, 0.035, 0.035, 0.04, 0.95, 320, 240, 120, t_ns};
    sup.tick(t_ns, snap, &blk, true);
  }
  ASSERT_EQ(sup.state(), GraspSupervisorState::kSucceeded);
  const double held_deg = sup.active_grip_hold_deg();
  EXPECT_GT(held_deg, 130.0);
  est->on_hardware_readback(cal.arm.lift_kin_deg, 98.0, t_ns);
  ASSERT_TRUE(sup.start_place_at(Eigen::Vector3d(0.145, 0.165, 0.032), t_ns));
  for (int i = 0; i < 2; ++i) {
    t_ns += 50 * kMsToNs; ASSERT_TRUE(est->snapshot(t_ns, snap)); sup.tick(t_ns, snap, nullptr, false);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kPlacePregrasp);
  EXPECT_DOUBLE_EQ(sup.active_grip_hold_deg(), held_deg);
  EXPECT_EQ(sink->cmds.back().joints_deg[kGripperWireIndex], static_cast<int16_t>(std::lround(held_deg)));
}
