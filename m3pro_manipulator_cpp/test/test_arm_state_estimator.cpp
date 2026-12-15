#include <gtest/gtest.h>

#include <memory>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/kinematics.hpp"

namespace {

using namespace m3pro::core;

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

}  // namespace

TEST(ArmStateEstimatorTest, InterpolationSingleServoAndHardwareReadback) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);

  ArmStateEstimator est;
  const uint64_t t0 = 1'000'000'000ULL;
  est.init(kin, t0);

  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(t0, snap));
  EXPECT_FALSE(snap.is_moving);
  EXPECT_NEAR(snap.kin_deg[0], 90.0, 1e-6);

  est.on_arm6_wire_command(kin_to_wire({150.0, 130.0, 0.0, 5.0, 90.0}, 150.0, 2000), t0);
  ASSERT_TRUE(est.snapshot(t0 + 1'000'000'000ULL, snap));
  EXPECT_TRUE(snap.is_moving);
  EXPECT_NEAR(snap.kin_deg[0], 120.0, 0.5);

  const uint64_t settled_ns =
      t0 + static_cast<uint64_t>(2000 + cal.value.arm.settle_margin_ms + 50) * kMsToNs;
  ASSERT_TRUE(est.snapshot(settled_ns, snap));
  EXPECT_FALSE(snap.is_moving);
  EXPECT_NEAR(snap.gripper.wire_deg, 150.0, 1e-6);

  est.on_single_servo_wire_command({6, 30, 1000}, t0 + 3'000'000'000ULL);
  est.on_single_servo_wire_command({1, 60, 1000}, t0 + 3'000'000'000ULL);
  est.on_single_servo_wire_command({99, 60, 1000}, t0 + 3'000'000'000ULL);
  ASSERT_TRUE(est.snapshot(t0 + 5'000'000'000ULL, snap));
  EXPECT_NEAR(snap.kin_deg[0], 120.0, 1e-6);
  EXPECT_NEAR(snap.gripper.wire_deg, 30.0, 1e-6);

  est.on_hardware_readback({105.0, 120.0, 15.0, 20.0, 75.0}, 140.0, t0 + 5'100'000'000ULL);
  ASSERT_TRUE(est.snapshot(t0 + 5'200'000'000ULL, snap));
  EXPECT_TRUE(snap.has_hardware_readback);
  EXPECT_TRUE(snap.is_moving);
  EXPECT_NEAR(snap.kin_deg[0], 105.0, 1e-6);
}
