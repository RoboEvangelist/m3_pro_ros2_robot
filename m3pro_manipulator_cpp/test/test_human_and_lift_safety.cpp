#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/compliant_gripper.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/pointcloud_detector.hpp"

namespace {
using namespace m3pro::core;

std::string cfg_path(const char* name) { return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name; }

void push_pt(const M3ProKinematics& kin, const ArmConfigurationSnapshot& snap,
             const Eigen::Vector3d& pb, const std::array<uint8_t, 3>& bgr, std::vector<uint8_t>& buf) {
  const Eigen::Vector3d pc = snap.cam_optical_pose_base.rot.transpose() *
      (pb - kin.calibration().cartesian_offset_base - snap.cam_optical_pose_base.pos);
  const float x = static_cast<float>(pc.x()), y = static_cast<float>(pc.y()), z = static_cast<float>(pc.z());
  const uint32_t rgb = (uint32_t{bgr[2]} << 16U) | (uint32_t{bgr[1]} << 8U) | uint32_t{bgr[0]};
  const std::size_t off = buf.size(); buf.resize(off + 16U, 0U);
  std::memcpy(buf.data() + off, &x, 4); std::memcpy(buf.data() + off + 4, &y, 4);
  std::memcpy(buf.data() + off + 8, &z, 4); std::memcpy(buf.data() + off + 12, &rgb, 4);
}
struct TestArmSink final : public m3pro::core::IArmCommandSink {
  std::shared_ptr<m3pro::core::ArmStateEstimator> est; uint64_t* t_ptr{}; std::vector<m3pro::core::ServoWireCommand> cmds{};
  void send_arm6_wire(const m3pro::core::ServoWireCommand& cmd) noexcept override {
    cmds.push_back(cmd); if (est && t_ptr) est->on_arm6_wire_command(cmd, *t_ptr);
  }
};
struct TestBaseSink final : public m3pro::core::IBaseCommandSink { void send_cmd_vel(const m3pro::core::Twist2D&) noexcept override {} };
}  // namespace

TEST(HumanAndLiftSafetyTest, HumanWordFilterYamlBoundsAndLiveLoad) {
  EXPECT_TRUE(is_human_part_text("grab finger"));
  EXPECT_TRUE(is_human_part_text("pick up my arm"));
  EXPECT_TRUE(is_human_part_text("avoid toes"));
  EXPECT_FALSE(is_human_part_text("warm orange cylinder"));
  EXPECT_FALSE(is_human_part_text("toy block"));
  EXPECT_EQ(status_code_name(StatusCode::kLiftOverload), "LIFT_OVERLOAD");
  EXPECT_EQ(status_code_name(StatusCode::kHumanPartVeto), "HUMAN_PART_VETO");

  const auto res = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok);
  CalibrationConfig bad = res.value;
  bad.compliant_gripper.max_lift_current_a = bad.compliant_gripper.target_grip_current_a;
  EXPECT_FALSE(bad.validate().ok);
  bad = res.value; bad.pointcloud.skin_veto_ratio_max = 1.5;
  EXPECT_FALSE(bad.validate().ok);

  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), res.value).ok);
  CompliantGripperController cg;
  cg.begin(*kin, 0.030, 140.0, 1'000'000'000ULL);
  cg.on_direct_load_amps(0.18, 2'000'000'000ULL, res.value.compliant_gripper);
  double raw = 0.0; uint64_t tok = 0; bool fresh = false;
  EXPECT_NEAR(cg.live_load_amps(2'100'000'000ULL, res.value.compliant_gripper, raw, tok, fresh), 0.18, 1e-6);
  EXPECT_TRUE(fresh);
}

TEST(HumanAndLiftSafetyTest, ThreeDimensionalSkinAndBorderClustersFlaggedAsHuman) {
  auto res = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok); res.value.pointcloud.human_guard_enabled = true;
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), res.value).ok);
  ArmStateEstimator est; est.init(kin, 1'000'000'000ULL);
  ArmConfigurationSnapshot snap; ASSERT_TRUE(est.snapshot(1'000'000'000ULL, snap));

  std::vector<uint8_t> buf;
  for (int ix = 0; ix < 8; ++ix)
    for (int iy = -4; iy < 4; ++iy) push_pt(*kin, snap, {0.25 + 0.04 * ix, 0.03 * iy, 0.0}, {70, 70, 70}, buf);
  // 20 mm skin-colored finger-like target at center + border-touching non-skin limb at max_abs_y edge.
  for (int i = 0; i < 16; ++i)
    push_pt(*kin, snap, {0.35 + 0.004 * (i % 4), -0.005 + 0.004 * (i / 4), 0.04}, {120, 155, 210}, buf);
  for (int i = 0; i < 16; ++i)
    push_pt(*kin, snap, {0.36 + 0.01 * (i % 4), 0.365 - 0.005 * (i / 4), 0.04}, {220, 30, 20}, buf);
  const uint32_t w = static_cast<uint32_t>(buf.size() / 16U);
  const PointCloud2View view{buf.data(), w, 1U, 16U, w * 16U, 0, 4, 8, 12, true, false};
  PointCloudClusterDetector3D det; det.init(kin);
  FixedVec<BlockMeasurement3D, kMaxClusters3D> out;
  ASSERT_TRUE(det.detect_clusters(view, {480.9, 480.9, 322.3, 240.8, 640, 480}, snap, ColorId::kAny, nullptr, 2'000'000'000ULL, 1U, out));
  ASSERT_EQ(out.size(), 2u);
  EXPECT_TRUE(out[0].human_part_suspected);
  EXPECT_TRUE(out[1].human_part_suspected);
}

TEST(HumanAndLiftSafetyTest, HeavyLiftOverloadAndJointLagStopLiftLowerAndOpenJaws) {
  auto res = load_and_validate_calibration(cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok);
  const auto kin = std::make_shared<M3ProKinematics>(); ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), res.value).ok);
  const auto guard = std::make_shared<CollisionGuard>(); const auto ik = std::make_shared<GraspIkSolver>(); ik->init(kin, guard);
  for (const bool test_lag : {false, true}) {
    uint64_t now_ns = 1'000'000'000ULL;
    const auto est = std::make_shared<ArmStateEstimator>(); est->init(kin, now_ns);
    const auto arm = std::make_shared<TestArmSink>(); arm->est = est; arm->t_ptr = &now_ns;
    GraspSupervisor sup; GraspSupervisorConfig scfg; scfg.dry_run = false;
    sup.init(kin, ik, guard, arm, std::make_shared<TestBaseSink>(), std::make_shared<NullTracer>(), std::make_shared<PipelineMetrics>(), scfg);
    sup.start_grasp(ColorId::kAny, now_ns);
    bool saw_lower = false, saw_open = false; ArmConfigurationSnapshot snap;
    for (int i = 0; i < 400 && sup.state() != GraspSupervisorState::kAbandoned; ++i) {
      now_ns += 50'000'000ULL; ASSERT_TRUE(est->snapshot(now_ns, snap));
      if (sup.state() == GraspSupervisorState::kLift && test_lag) {
        est->on_hardware_readback({90.0, 95.0, 0.0, 0.0, 90.0}, sup.active_grip_hold_deg(), now_ns); ASSERT_TRUE(est->snapshot(now_ns, snap));
      } else if (sup.state() == GraspSupervisorState::kLift) { sup.on_load_current_amps(0.42, now_ns); }
      BlockMeasurement3D m; m.valid = true; m.centroid_base = {0.20, 0.02, 0.03}; m.length_m = 0.035; m.width_m = 0.035; m.top_z_base_m = 0.06; m.confidence = 0.9; m.stamp_ns = now_ns;
      sup.tick(now_ns, snap, &m, true); saw_lower |= (sup.state() == GraspSupervisorState::kLowerAbandon); saw_open |= (sup.state() == GraspSupervisorState::kReleaseAbandon);
    }
    EXPECT_TRUE(saw_lower && saw_open); EXPECT_EQ(sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(sup.last_error(), StatusCode::kLiftOverload);
    EXPECT_TRUE(sup.is_target_in_cooldown({0.20, 0.02, 0.03}, now_ns + 1'000'000'000ULL)); EXPECT_EQ(arm->cmds.back().joints_deg[kGripperWireIndex], static_cast<int16_t>(res.value.gripper.open_deg));
  }
}

TEST(HumanAndLiftSafetyTest, HumanLockDriftAndHoldTugOpenGripperImmediatelyTo30Deg) {
  auto res = load_and_validate_calibration(cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok); res.value.pointcloud.human_guard_enabled = true;
  const auto kin = std::make_shared<M3ProKinematics>(); ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), res.value).ok);
  const auto guard = std::make_shared<CollisionGuard>(); const auto ik = std::make_shared<GraspIkSolver>(); ik->init(kin, guard);
  uint64_t now_ns = 1'000'000'000ULL;
  const auto est = std::make_shared<ArmStateEstimator>(); est->init(kin, now_ns);
  const auto arm = std::make_shared<TestArmSink>(); arm->est = est; arm->t_ptr = &now_ns;
  GraspSupervisor sup; GraspSupervisorConfig scfg; scfg.dry_run = false;
  sup.init(kin, ik, guard, arm, std::make_shared<TestBaseSink>(), std::make_shared<NullTracer>(), std::make_shared<PipelineMetrics>(), scfg);
  sup.start_grasp(ColorId::kAny, now_ns);
  ArmConfigurationSnapshot snap;
  for (int i = 0; i < 6; ++i) {
    now_ns += 50'000'000ULL; ASSERT_TRUE(est->snapshot(now_ns, snap));
    BlockMeasurement3D hm; hm.valid = true; hm.human_part_suspected = true; hm.centroid_base = {0.20, 0.0, 0.03}; hm.length_m = 0.02; hm.width_m = 0.02; hm.stamp_ns = now_ns;
    sup.tick(now_ns, snap, &hm, false);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(sup.last_error(), StatusCode::kHumanPartVeto); EXPECT_TRUE(arm->cmds.empty());
  sup.start_grasp(ColorId::kAny, now_ns + 20'000'000'000ULL); now_ns += 20'000'000'000ULL;
  for (int i = 0; i < 300 && sup.state() != GraspSupervisorState::kAbandoned; ++i) {
    now_ns += 50'000'000ULL; ASSERT_TRUE(est->snapshot(now_ns, snap));
    BlockMeasurement3D m; m.valid = true; m.length_m = 0.03; m.width_m = 0.03; m.confidence = 0.9; m.stamp_ns = now_ns;
    m.centroid_base = (sup.state() == GraspSupervisorState::kDescendGrasp) ? Eigen::Vector3d(0.24, 0.04, 0.03) : Eigen::Vector3d(0.20, 0.0, 0.03);
    sup.tick(now_ns, snap, &m, false); EXPECT_NE(sup.state(), GraspSupervisorState::kLift);
  }
  EXPECT_EQ(sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(sup.last_error(), StatusCode::kHumanPartVeto);
  ASSERT_TRUE(sup.start_place_only(now_ns));
  now_ns += 50'000'000ULL; ASSERT_TRUE(est->snapshot(now_ns, snap)); sup.on_load_current_amps(0.38, now_ns); sup.tick(now_ns, snap, nullptr, true);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kReleaseAbandon); EXPECT_EQ(sup.last_error(), StatusCode::kHumanPartVeto);
  now_ns += 50'000'000ULL; ASSERT_TRUE(est->snapshot(now_ns, snap)); sup.tick(now_ns, snap, nullptr, false);
  EXPECT_EQ(arm->cmds.back().joints_deg[kGripperWireIndex], static_cast<int16_t>(res.value.gripper.open_deg));
}
