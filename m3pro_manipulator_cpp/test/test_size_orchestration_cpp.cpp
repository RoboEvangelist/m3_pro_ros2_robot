#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/perception_3d.hpp"
#include "m3pro/ros/block_grasp_node.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

class FakeArmSink final : public IArmCommandSink {
 public:
  void send_arm6_wire(const ServoWireCommand&) noexcept override {}
};

class FakeBaseSink final : public IBaseCommandSink {
 public:
  void send_cmd_vel(const Twist2D&) noexcept override {}
};

TEST(SizeOrchestrationCppTest, ClusterHeightAndAllFourPlaceSlotsAreCollisionFree) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);

  // Verify height_m populated relative to floor z_floor = -0.020 m.
  std::vector<Eigen::Vector3d> pts;
  for (int ix = -1; ix <= 1; ++ix) {
    for (int iy = -1; iy <= 1; ++iy) {
      for (int iz = 0; iz <= 3; ++iz) {
        pts.emplace_back(0.24 + 0.01 * ix, 0.01 * iy, 0.005 + 0.025 * iz);
      }
    }
  }
  FixedVec<double, 2048> scratch;
  BlockMeasurement3D meas{};
  ASSERT_TRUE(DepthPoseEstimator3D::summarize_cluster_3d(*kin, pts, scratch, meas, -0.020));
  EXPECT_GT(meas.height_m, 0.08);
  EXPECT_NEAR(meas.height_m, meas.top_z_base_m - (-0.020), 1e-6);

  // All 4 multi-object flank/front placement slots must pass IK + swept CollisionGuard.
  const std::array<Eigen::Vector3d, 4> slots{{
      {0.145, 0.165, 0.032},
      {0.105, 0.190, 0.032},
      {0.180, 0.130, 0.032},
      {0.210, -0.075, 0.028},
  }};
  constexpr double kMinBearingM = 0.05;
  for (const auto& s : slots) {
    GraspIkSolution pre{}, gr{};
    const double yaw = std::atan2(s.y(), std::max(kMinBearingM, s.x()));
    EXPECT_TRUE(ik->plan_safe_grasp(
        cal.value.arm.lift_kin_deg, s, yaw, cal.value.gripper.close_deg,
        cal.value.gripper.close_deg, pre, gr))
        << "Failed slot: " << s.transpose();
  }

  GraspSupervisor sup;
  auto arm_s = std::make_shared<FakeArmSink>();
  auto base_s = std::make_shared<FakeBaseSink>();
  auto tracer = std::make_shared<RingBufferTracer<kDefaultTraceCapacity>>();
  auto metrics = std::make_shared<PipelineMetrics>();
  sup.init(kin, ik, guard, arm_s, base_s, tracer, metrics,
           GraspSupervisorConfig::from_supervisor_params(cal.value.supervisor, false));
  ArmConfigurationSnapshot snap;
  snap.kin_deg = cal.value.arm.lift_kin_deg;
  snap.gripper.wire_deg = cal.value.gripper.close_deg;
  ASSERT_TRUE(sup.start_place_at(slots[0], 1'000'000ULL));
  EXPECT_EQ(sup.state(), GraspSupervisorState::kHoldLifted);
  sup.tick(1'050'000ULL, snap, nullptr, false);
  EXPECT_EQ(sup.state(), GraspSupervisorState::kPlacePregrasp);
  EXPECT_NEAR(sup.planned_grasp_ik().achieved_ee_pose.pos.y(), slots[0].y(), 0.02);
}

}  // namespace
