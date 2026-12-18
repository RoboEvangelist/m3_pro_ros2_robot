#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/int16_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/perception_3d.hpp"
#include "m3pro/core/pointcloud_detector.hpp"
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

TEST(SizeOrchestrationCppTest, PublishesSceneClustersAndPinsPickXyTarget) {
  setenv("ROS_DOMAIN_ID", "98", 1);
  if (!rclcpp::ok()) { int argc = 0; rclcpp::init(argc, nullptr); }
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf"))
      .append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"))
      .append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml"))
      .append_parameter_override("dry_run", false)
      .append_parameter_override("allow_corner_autostart", false)
      .arguments({"--ros-args", "-r", "__node:=orch_scene_grasp"});
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  const auto tester = std::make_shared<rclcpp::Node>("orch_scene_tester");
  std::string last_scene;
  const auto sub_sc = tester->create_subscription<std_msgs::msg::String>(
      "/m3pro/scene_clusters", 10, [&](const std_msgs::msg::String::SharedPtr m) { last_scene = m->data; });
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_pc = tester->create_publisher<sensor_msgs::msg::PointCloud2>("/camera/depth_registered/points", 10);
  const auto pub_pr = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_cx = tester->create_publisher<std_msgs::msg::Int16MultiArray>("/corner_xy", 10);
  rclcpp::executors::SingleThreadedExecutor exec; exec.add_node(grasp); exec.add_node(tester);

  sensor_msgs::msg::CameraInfo ci; ci.width = 640; ci.height = 480;
  ci.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0}; pub_ci->publish(ci);
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  ArmStateEstimator est; est.init(kin, 1ULL); ArmConfigurationSnapshot snap; ASSERT_TRUE(est.snapshot(1ULL, snap));

  sensor_msgs::msg::PointCloud2 pc; pc.height = 1U; pc.point_step = 16U;
  const char* nms[4] = {"x", "y", "z", "rgb"};
  for (uint32_t i = 0; i < 4U; ++i) {
    sensor_msgs::msg::PointField f; f.name = nms[i]; f.offset = i * 4U;
    f.datatype = sensor_msgs::msg::PointField::FLOAT32; f.count = 1U; pc.fields.push_back(f);
  }
  const auto add_pt = [&](double xb, double yb, double zb) {
    const Eigen::Vector3d c = snap.cam_optical_pose_base.rot.transpose() *
        (Eigen::Vector3d(xb, yb, zb) - cal.value.cartesian_offset_base - snap.cam_optical_pose_base.pos);
    const float v3[3] = {static_cast<float>(c.x()), static_cast<float>(c.y()), static_cast<float>(c.z())};
    const uint32_t rgb = 0x20B040U;
    const std::size_t off = pc.data.size(); pc.data.resize(off + 16U, 0U);
    std::memcpy(pc.data.data() + off, v3, 12U); std::memcpy(pc.data.data() + off + 12U, &rgb, 4U);
  };
  for (int i = 0; i < 100; ++i) add_pt(0.20 + 0.03 * (i / 10), 0.03 * ((i % 10) - 5), 0.0);
  for (int i = 0; i < 24; ++i) add_pt(0.22 + 0.006 * (i % 3), 0.006 * ((i / 3) % 3), 0.02 + 0.015 * (i / 9));
  for (int i = 0; i < 40; ++i) add_pt(0.42 + 0.01 * (i % 4), -0.10 + 0.01 * ((i / 4) % 4), 0.02 + 0.02 * (i / 16));
  pc.width = static_cast<uint32_t>(pc.data.size() / 16U); pc.row_step = pc.width * 16U;

  pub_cx->publish(std_msgs::msg::Int16MultiArray{}.set__data({290, 290, 350, 350}));
  for (int i = 0; i < 4; ++i) { pub_ci->publish(ci); pub_pc->publish(pc); exec.spin_some(); }
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kIdle);
  EXPECT_NE(last_scene.find("\"count\":2"), std::string::npos);

  pub_pr->publish(std_msgs::msg::String{}.set__data("pick_xy:0.42,-0.10")); exec.spin_some();
  for (int i = 0; i < 4; ++i) { pub_pc->publish(pc); exec.spin_some(); grasp->trigger_control_tick_now(); }
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kApproachBase);
  EXPECT_NEAR(grasp->latest_measurement().centroid_base.x(), 0.435, 0.04);
  EXPECT_NEAR(grasp->latest_measurement().centroid_base.y(), -0.085, 0.04);
  pub_pr->publish(std_msgs::msg::String{}.set__data("place_xy:0.145,0.165,0.032")); exec.spin_some();
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kHoldLifted);
  grasp->trigger_control_tick_now(); EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kPlacePregrasp);
  if (rclcpp::ok()) rclcpp::shutdown();
}

TEST(SizeOrchestrationCppTest, TiltedFloorDetectsLowProfileObjectAtFarRange) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  ArmStateEstimator est; est.init(kin, 1ULL); ArmConfigurationSnapshot snap; ASSERT_TRUE(est.snapshot(1ULL, snap));
  PointCloudClusterDetector3D det; det.init(kin);
  std::vector<float> buf;
  auto push_base = [&](double xb, double yb, double zb) {
    const Eigen::Vector3d c = snap.cam_optical_pose_base.rot.transpose() *
        (Eigen::Vector3d(xb, yb, zb) - cal.value.cartesian_offset_base - snap.cam_optical_pose_base.pos);
    buf.push_back(static_cast<float>(c.x())); buf.push_back(static_cast<float>(c.y())); buf.push_back(static_cast<float>(c.z()));
  };
  for (int ix = 0; ix < 12; ++ix) {
    for (int iy = 0; iy < 10; ++iy) {
      const double x = 0.20 + 0.036 * ix, y = -0.20 + 0.044 * iy;
      push_base(x, y, 0.004 - 0.06 * x);
    }
  }
  const double z_lid = (0.004 - 0.06 * 0.53) + 0.017;
  for (int i = 0; i < 16; ++i) {
    push_base(0.51 + 0.013 * (i % 4), -0.04 + 0.013 * (i / 4), z_lid);
  }
  PointCloud2View pc;
  pc.width = static_cast<uint32_t>(buf.size() / 3U); pc.height = 1U; pc.point_step = 12U;
  pc.row_step = pc.width * 12U; pc.x_offset = 0; pc.y_offset = 4; pc.z_offset = 8;
  pc.data = reinterpret_cast<const uint8_t*>(buf.data());
  FixedVec<BlockMeasurement3D, kMaxClusters3D> out;
  ASSERT_TRUE(det.detect_clusters(pc, CameraIntrinsics{}, snap, ColorId::kAny, nullptr, 10ULL, 1ULL, out));
  EXPECT_EQ(out.size(), 1U);
  EXPECT_NEAR(out[0].height_m, 0.017, 0.006);
}

}  // namespace
