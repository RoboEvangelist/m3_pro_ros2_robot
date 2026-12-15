#include <gtest/gtest.h>

#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/kinematics.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

}  // namespace

TEST(CollisionGuardTest, SafeOperationalPosturesAndAllHazardZones) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);

  M3ProKinematics kin;
  ASSERT_TRUE(kin.init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const CollisionGuard guard;

  const std::array<JointArray5, 6> safe_postures{{
      cal.value.arm.init_kin_deg,
      cal.value.arm.lift_kin_deg,
      JointArray5{90.0, 150.0, 12.0, 20.0, 90.0},
      JointArray5{90.0, 100.0, 0.0, 0.0, 90.0},
      JointArray5{155.0, 35.0, 70.0, 5.0, 60.0},
      JointArray5{90.0, 90.0, 90.0, 90.0, 90.0},
  }};
  for (const auto& q : safe_postures) {
    const auto rep = guard.check_posture(kin, q, cal.value.gripper.open_deg);
    EXPECT_TRUE(rep.safe) << "Unexpected rejection zone=" << collision_zone_name(rep.zone);
    EXPECT_GT(rep.min_clearance_m, 0.0);
  }

  EXPECT_EQ(guard.check_posture(kin, {90.0, 165.0, 90.0, 90.0, 90.0}, 30.0).zone,
            CollisionZone::kRearScreen);
  EXPECT_EQ(guard.check_posture(kin, {0.0, 0.0, 60.0, 0.0, 90.0}, 30.0).zone,
            CollisionZone::kChassisLowerWheels);
  EXPECT_EQ(guard.check_posture(kin, {0.0, 15.0, 20.0, 0.0, 90.0}, 30.0).zone,
            CollisionZone::kChassisMidCamera);
  EXPECT_EQ(guard.check_posture(kin, {0.0, 0.0, 0.0, 0.0, 90.0}, 30.0).zone,
            CollisionZone::kChassisUpperDeck);
  EXPECT_EQ(guard.check_posture(kin, {15.0, 15.0, 20.0, 0.0, 90.0}, 30.0).zone,
            CollisionZone::kFrontRightLidar);
  EXPECT_EQ(guard.check_posture(kin, {35.0, 150.0, 130.0, 120.0, 90.0}, 30.0).zone,
            CollisionZone::kRearLeftLidar);
  EXPECT_EQ(guard.check_posture(kin, {0.0, 0.0, 60.0, 40.0, 90.0}, 30.0).zone,
            CollisionZone::kFloor);
  EXPECT_EQ(guard.check_posture(kin, {-5.0, 90.0, 90.0, 90.0, 90.0}, 30.0).zone,
            CollisionZone::kJointLimit);
  EXPECT_EQ(guard.check_posture(kin, {90.0, 130.0, 0.0, 5.0, 90.0}, 190.0).zone,
            CollisionZone::kJointLimit);

  // Mid-trajectory rear-screen collision between two side-cleared safe endpoints.
  const JointArray5 safe_right{0.0, 165.0, 90.0, 90.0, 90.0};
  const JointArray5 safe_left{180.0, 165.0, 90.0, 90.0, 90.0};
  EXPECT_TRUE(guard.check_posture(kin, safe_right, 30.0).safe);
  EXPECT_TRUE(guard.check_posture(kin, safe_left, 30.0).safe);
  const auto mid_bad = guard.check_trajectory(kin, safe_right, 30.0, safe_left, 30.0);
  EXPECT_FALSE(mid_bad.safe);
  EXPECT_EQ(mid_bad.zone, CollisionZone::kRearScreen);
}
