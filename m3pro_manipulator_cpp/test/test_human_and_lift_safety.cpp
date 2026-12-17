#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/compliant_gripper.hpp"
#include "m3pro/core/config_loader.hpp"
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
  const auto res = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(res.ok);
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
