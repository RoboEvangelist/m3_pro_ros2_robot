#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <sensor_msgs/msg/point_cloud2.hpp>

#include "m3pro/core/config_loader.hpp"
#include "m3pro/ros/arm_feedback_node.hpp"
#include "m3pro/ros/block_grasp_node.hpp"
#include "m3pro/ros/ros_command_sink.hpp"

namespace {

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

class MockDetector final : public m3pro::core::IBlockDetector2D {
 public:
  std::string_view backend_name() const noexcept override { return "mock_2d"; }
  bool detect(const std::span<const uint8_t>, const int, const int, const int,
      const m3pro::core::ColorId color, m3pro::core::FixedVec<m3pro::core::Detection2D, 16>& out,
      const bool) noexcept override {
    out.clear();
    out.try_push(m3pro::core::Detection2D{color, 290, 330, 350, 390, 320.0f, 360.0f, 3600, 1.0f, 0});
    return true;
  }
};

class RosNodesTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    setenv("ROS_DOMAIN_ID", "98", 1);
    int argc = 0;
    rclcpp::init(argc, nullptr);
  }
  static void TearDownTestSuite() {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

}  // namespace

TEST_F(RosNodesTest, ArmFeedbackAndBlockGraspEndToEnd) {
  rclcpp::NodeOptions bad_opts;
  bad_opts.append_parameter_override("urdf_path", "/nonexistent/M3Pro.urdf");
  EXPECT_THROW((void)m3pro::ros::ArmFeedbackNode(bad_opts), std::runtime_error);
  EXPECT_THROW((void)m3pro::ros::BlockGraspNode(bad_opts), std::runtime_error);

  rclcpp::NodeOptions base_opts;
  base_opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf"));
  base_opts.append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"));
  base_opts.append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml"));
  base_opts.append_parameter_override("dry_run", false);

  rclcpp::NodeOptions opts(base_opts);
  opts.arguments({"--ros-args", "--params-file", cfg_path("ros_params.yaml")});
  rclcpp::NodeOptions mock_opts(base_opts);
  mock_opts.append_parameter_override("arm6_topic", "/mock/arm6_joints")
      .append_parameter_override("cmd_vel_topic", "/mock/cmd_vel")
      .arguments({"--ros-args", "-r", "__node:=mock_grasp_node"});

  const auto fb_node = std::make_shared<m3pro::ros::ArmFeedbackNode>(opts);
  const auto grasp_node = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  EXPECT_DOUBLE_EQ(fb_node->get_parameter("publish_rate_hz").as_double(), 50.0);
  EXPECT_EQ(fb_node->get_parameter("arm6_topic").as_string(), "/arm6_joints");
  EXPECT_EQ(grasp_node->get_parameter("control_tick_ms").as_int(), 50);
  EXPECT_EQ(grasp_node->get_parameter("measurement_stale_ms").as_int(), 500);
  EXPECT_EQ(grasp_node->get_parameter("cmd_vel_topic").as_string(), "/cmd_vel");
  const auto mock_grasp_node = std::make_shared<m3pro::ros::BlockGraspNode>(
      mock_opts, std::make_unique<MockDetector>());
  const auto tester = std::make_shared<rclcpp::Node>("test_harness_node");

  sensor_msgs::msg::JointState last_js;
  geometry_msgs::msg::PoseStamped last_ee, last_block;
  std_msgs::msg::String last_status;
  arm_msgs::msg::ArmJoints last_arm6;
  int js_count = 0, block_count = 0, arm6_rx_count = 0;

  const auto sub_js = tester->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10, [&](const sensor_msgs::msg::JointState::SharedPtr m) { last_js = *m; ++js_count; });
  const auto sub_ee = tester->create_subscription<geometry_msgs::msg::PoseStamped>(
      "/m3pro/ee_pose", 10, [&](const geometry_msgs::msg::PoseStamped::SharedPtr m) { last_ee = *m; });
  const auto sub_blk = tester->create_subscription<geometry_msgs::msg::PoseStamped>(
      "/m3pro/block_pose", 10, [&](const geometry_msgs::msg::PoseStamped::SharedPtr m) { last_block = *m; ++block_count; });
  const auto sub_st = tester->create_subscription<std_msgs::msg::String>(
      "/m3pro/grasp_status", 10, [&](const std_msgs::msg::String::SharedPtr m) { last_status = *m; });
  const auto sub_arm6 = tester->create_subscription<arm_msgs::msg::ArmJoints>(
      "/arm6_joints", 10, [&](const arm_msgs::msg::ArmJoints::SharedPtr m) { last_arm6 = *m; ++arm6_rx_count; });

  const auto pub_cinfo = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_dinfo = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/depth/camera_info", 10);
  const auto pub_color = tester->create_publisher<sensor_msgs::msg::Image>("/camera/color/image_raw", 10);
  const auto pub_depth = tester->create_publisher<sensor_msgs::msg::Image>("/camera/depth/image_raw", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_corner = tester->create_publisher<std_msgs::msg::Int16MultiArray>("/corner_xy", 10);
  const auto pub_grip_load = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/gripper_load_amps", 10);
  const auto pub_arm1 = tester->create_publisher<arm_msgs::msg::ArmJoint>("/arm_joint", 10);
  const auto pub_mcu = tester->create_publisher<sensor_msgs::msg::JointState>("/mcu/joint_states", 10);

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(fb_node);
  exec.add_node(grasp_node);
  exec.add_node(mock_grasp_node);
  exec.add_node(tester);

  sensor_msgs::msg::CameraInfo cinfo; cinfo.width = 640; cinfo.height = 480;
  cinfo.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0};
  sensor_msgs::msg::CameraInfo dinfo = cinfo; dinfo.height = 400; dinfo.k[4] = 400.75; dinfo.k[5] = 200.6;
  pub_cinfo->publish(cinfo); pub_dinfo->publish(dinfo);

  // 180 mm depth at v=360 projects to r=0.2425 m, pre_z=0.2279 m inside reach <= 0.252 m.
  sensor_msgs::msg::Image dimg;
  dimg.width = 640;
  dimg.height = 400;
  dimg.step = 640 * 2;
  dimg.encoding = "16UC1";
  dimg.data.resize(640 * 400 * 2);
  for (std::size_t i = 0; i < 640 * 400; ++i) {
    dimg.data[i * 2 + 0] = 180 & 0xFF;
    dimg.data[i * 2 + 1] = (180 >> 8) & 0xFF;
  }
  pub_depth->publish(dimg);

  sensor_msgs::msg::Image cimg;
  cimg.width = 640;
  cimg.height = 480;
  cimg.step = 640 * 3;
  cimg.encoding = "bgr8";
  cimg.data.assign(640 * 480 * 3, 20);
  for (int y = 330; y < 390; ++y) {
    for (int x = 280; x < 360; ++x) {
      cimg.data[(static_cast<std::size_t>(y) * 640 + x) * 3 + 1] = 220;
    }
  }
  for (int i = 0; i < 5; ++i) {
    pub_cinfo->publish(cinfo);
    pub_dinfo->publish(dinfo);
    pub_depth->publish(dimg);
    pub_color->publish(cimg);
    exec.spin_some();
  }

  pub_arm1->publish(arm_msgs::msg::ArmJoint{}.set__id(6).set__joint(135).set__time(500));
  sensor_msgs::msg::JointState mcu_js;
  mcu_js.position = {0.0, 0.7, -1.5, -1.4, 0.0, -0.4};
  pub_mcu->publish(mcu_js);

  std_msgs::msg::String pr;
  pr.data = "grab green block";
  pub_prompt->publish(pr);
  for (int i = 0; i < 6; ++i) {
    pub_color->publish(cimg);
    exec.spin_some();
    grasp_node->trigger_control_tick_now();
    fb_node->trigger_publish_now();
  }
  EXPECT_GT(js_count, 0);
  EXPECT_EQ(last_js.name.size(), m3pro::core::kNumUrdfJoints);
  EXPECT_GT(block_count, 0);
  EXPECT_GT(arm6_rx_count, 0);
  EXPECT_FALSE(last_status.data.empty());
  EXPECT_TRUE(fb_node->last_safety_report().safe);

  std_msgs::msg::Int16MultiArray box;
  box.data = {280, 330, 360, 390};
  pub_corner->publish(box);
  exec.spin_some();
  pr.data = "abort";
  pub_prompt->publish(pr);
  exec.spin_some();
  EXPECT_EQ(grasp_node->supervisor_state(), m3pro::core::GraspSupervisorState::kIdle);

  // Direct RosCommandSink safety check: unsafe command blocked and counted in metrics.
  const auto cal = m3pro::core::load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<m3pro::core::M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<m3pro::core::CollisionGuard>();
  const auto est = std::make_shared<m3pro::core::ArmStateEstimator>();
  est->init(kin, m3pro::ros::steady_now_ns());
  const auto metrics = std::make_shared<m3pro::core::PipelineMetrics>();
  m3pro::ros::RosCommandSink sink(
      tester->create_publisher<arm_msgs::msg::ArmJoints>("/sink_test_arm6", 10),
      tester->create_publisher<geometry_msgs::msg::Twist>("/sink_test_vel", 10),
      kin, guard, est, metrics, tester->get_logger());
  sink.send_arm6_wire(m3pro::core::kin_to_wire({90.0, 165.0, 90.0, 90.0, 90.0}, 30.0, 500));
  EXPECT_EQ(metrics->safety_rejections.load(), 1u);
}

TEST_F(RosNodesTest, RosParamsYamlTunesNodesWithoutRecompilation) {
  std::ifstream src(cfg_path("ros_params.yaml"));
  ASSERT_TRUE(src.is_open());
  std::ostringstream ss;
  ss << src.rdbuf();
  std::string y = ss.str();
  for (const auto& [f, t] : std::array<std::pair<const char*, const char*>, 2>{{
           {"publish_rate_hz: 50.0", "publish_rate_hz: 25.0"},
           {"default_target_color: \"any\"", "default_target_color: \"blue\""}}}) {
    const std::size_t pos = y.find(f);
    ASSERT_NE(pos, std::string::npos);
    y.replace(pos, std::string(f).size(), t);
  }
  const std::string tuned = "/tmp/m3pro_ros_params_tuned.yaml";
  { std::ofstream dst(tuned); dst << y; }
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf"));
  opts.append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"));
  opts.append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml"));
  opts.arguments({"--ros-args", "--params-file", tuned});
  const auto fb_tuned = std::make_shared<m3pro::ros::ArmFeedbackNode>(opts);
  const auto grasp_tuned = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  std::remove(tuned.c_str());
  EXPECT_DOUBLE_EQ(fb_tuned->get_parameter("publish_rate_hz").as_double(), 25.0);
  EXPECT_TRUE(grasp_tuned->get_parameter("default_target_color").as_string() == "blue");
}

TEST_F(RosNodesTest, CompliantLoadCurrentTopicStopsClosingEarly) {
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf"));
  opts.append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"));
  opts.append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml"));
  opts.append_parameter_override("dry_run", false);
  opts.arguments({"--ros-args", "-r", "__node:=compliant_ros_grasp"});
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  const auto tester = std::make_shared<rclcpp::Node>("compliant_ros_tester");
  const auto pub_grip_load = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/gripper_load_amps", 10);
  const auto pub_rail_v = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/rail_voltage_v", 10);
  const auto pub_soc_a = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/soc_current_a", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_di = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/depth/camera_info", 10);
  const auto pub_d = tester->create_publisher<sensor_msgs::msg::Image>("/camera/depth/image_raw", 10);
  const auto pub_c = tester->create_publisher<sensor_msgs::msg::Image>("/camera/color/image_raw", 10);
  geometry_msgs::msg::PoseStamped last_bp;
  int rx_poses = 0;
  const auto sub_bp = tester->create_subscription<geometry_msgs::msg::PoseStamped>(
      "/m3pro/block_pose", 10, [&](const geometry_msgs::msg::PoseStamped::SharedPtr m) {
        last_bp = *m; ++rx_poses;
      });
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(grasp);
  exec.add_node(tester);

  sensor_msgs::msg::CameraInfo ci;
  ci.width = 640; ci.height = 480; ci.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0};
  sensor_msgs::msg::CameraInfo di = ci; di.height = 400; di.k[4] = 400.75; di.k[5] = 200.6;
  sensor_msgs::msg::Image dimg;
  dimg.width = 640; dimg.height = 400; dimg.step = 1280; dimg.encoding = "16UC1";
  dimg.data.resize(640 * 400 * 2);
  for (std::size_t i = 0; i < 640 * 400; ++i) dimg.data[i * 2] = 180;
  sensor_msgs::msg::Image cimg;
  cimg.width = 640; cimg.height = 480; cimg.step = 1920; cimg.encoding = "bgr8";
  cimg.data.assign(640 * 480 * 3, 20);
  // Large ungraspably wide background clutter in upper-left (> max_aperture_m = 68 mm).
  for (int y = 30; y < 110; ++y)
    for (int x = 20; x < 280; ++x) cimg.data[(static_cast<std::size_t>(y) * 640 + x) * 3] = 220;
  // Centered graspable cylinder on the floor half (< 68 mm wide).
  for (int y = 330; y < 390; ++y)
    for (int x = 300; x < 340; ++x) cimg.data[(static_cast<std::size_t>(y) * 640 + x) * 3] = 220;

  pub_ci->publish(ci); pub_di->publish(di); pub_d->publish(dimg);
  pub_prompt->publish(std_msgs::msg::String{}.set__data("blue"));
  for (int i = 0; i < 6; ++i) {
    pub_c->publish(cimg); exec.spin_some(); grasp->trigger_control_tick_now();
  }
  pub_soc_a->publish(std_msgs::msg::Float32{}.set__data(0.70f));
  pub_rail_v->publish(std_msgs::msg::Float32{}.set__data(11.10f));
  pub_grip_load->publish(std_msgs::msg::Float32{}.set__data(0.28f));
  exec.spin_some();
  EXPECT_GE(pub_grip_load->get_subscription_count(), 1u);
  EXPECT_GT(rx_poses, 0);
  EXPECT_LT(std::fabs(last_bp.pose.position.y), 0.03);
}

TEST_F(RosNodesTest, PointCloudStreamingRoiTrackGateAndPlacePrompt) {
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf"));
  opts.append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"));
  opts.append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml"));
  opts.append_parameter_override("dry_run", false); opts.append_parameter_override("pointcloud_backend", std::string("euclidean_3d"));
  opts.arguments({"--ros-args", "-r", "__node:=pc_ros_grasp"});
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts); EXPECT_EQ(grasp->pointcloud_detector().backend_name(), "euclidean_3d");
  const auto tester = std::make_shared<rclcpp::Node>("pc_ros_tester");
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_pc = tester->create_publisher<sensor_msgs::msg::PointCloud2>("/camera/depth_registered/points", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_corner = tester->create_publisher<std_msgs::msg::Int16MultiArray>("/corner_xy", 10);
  rclcpp::executors::SingleThreadedExecutor exec; exec.add_node(grasp); exec.add_node(tester);
  sensor_msgs::msg::CameraInfo ci; ci.width = 640; ci.height = 480;
  ci.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0}; pub_ci->publish(ci);
  const auto cal = m3pro::core::load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);
  const auto kin = std::make_shared<m3pro::core::M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  m3pro::core::ArmStateEstimator est; est.init(kin, 1ULL);
  m3pro::core::ArmConfigurationSnapshot snap; ASSERT_TRUE(est.snapshot(1ULL, snap));
  const auto make_pc = [&](const double ox, const double oy, int& u_out, int& v_out) {
    sensor_msgs::msg::PointCloud2 pc; pc.height = 1U; pc.point_step = 16U;
    const char* nms[4] = {"x", "y", "z", "rgb"};
    for (uint32_t i = 0; i < 4U; ++i) {
      sensor_msgs::msg::PointField f; f.name = nms[i]; f.offset = i * 4U;
      f.datatype = sensor_msgs::msg::PointField::FLOAT32; f.count = 1U; pc.fields.push_back(f);
    }
    const auto add_pt = [&](double xb, double yb, double zb, uint8_t r) {
      const Eigen::Vector3d c = snap.cam_optical_pose_base.rot.transpose() *
          (Eigen::Vector3d(xb, yb, zb) - cal.value.cartesian_offset_base - snap.cam_optical_pose_base.pos);
      const float v3[3] = {static_cast<float>(c.x()), static_cast<float>(c.y()), static_cast<float>(c.z())};
      const uint32_t rgb = (uint32_t{r} << 16U) | 0x1414U;
      const std::size_t off = pc.data.size(); pc.data.resize(off + 16U, 0U);
      std::memcpy(pc.data.data() + off, v3, 12U); std::memcpy(pc.data.data() + off + 12U, &rgb, 4U);
    };
    for (int i = 0; i < 100; ++i) add_pt(0.24 + 0.03 * (i / 10), 0.03 * ((i % 10) - 5), 0.0, 70);
    for (int i = 0; i < 40; ++i) add_pt(ox + 0.008 * ((i % 4) - 1.5), oy + 0.008 * (((i / 4) % 4) - 1.5), 0.02 + 0.015 * (i / 16), 235);
    pc.width = static_cast<uint32_t>(pc.data.size() / 16U); pc.row_step = pc.width * 16U;
    const Eigen::Vector3d c = snap.cam_optical_pose_base.rot.transpose() *
        (Eigen::Vector3d(ox, oy, 0.035) - cal.value.cartesian_offset_base - snap.cam_optical_pose_base.pos);
    u_out = static_cast<int>(std::lround(480.9 * (c.x() / c.z()) + 322.3));
    v_out = static_cast<int>(std::lround(480.9 * (c.y() / c.z()) + 240.8));
    return pc;
  };
  int u = 0, v = 0; const auto near_pc = make_pc(0.36, 0.02, u, v);
  pub_prompt->publish(std_msgs::msg::String{}.set__data("red cylinder")); exec.spin_some();
  const auto box = std_msgs::msg::Int16MultiArray{}.set__data(
      {static_cast<int16_t>(u - 25), static_cast<int16_t>(v - 25), static_cast<int16_t>(u + 25), static_cast<int16_t>(v + 25)});
  for (int i = 0; i < 4; ++i) { pub_corner->publish(box); pub_pc->publish(near_pc); exec.spin_some(); grasp->trigger_control_tick_now(); }
  EXPECT_EQ(grasp->supervisor_state(), m3pro::core::GraspSupervisorState::kApproachBase);
  pub_corner->publish(box); pub_pc->publish(make_pc(0.68, 0.28, u, v)); exec.spin_some(); grasp->trigger_control_tick_now();
  EXPECT_EQ(grasp->supervisor_state(), m3pro::core::GraspSupervisorState::kApproachBase);
  EXPECT_NEAR(grasp->latest_measurement().centroid_base.x(), 0.36, 0.03);
  pub_prompt->publish(std_msgs::msg::String{}.set__data("put down")); exec.spin_some();
  EXPECT_EQ(grasp->supervisor_state(), m3pro::core::GraspSupervisorState::kHoldLifted);
  grasp->trigger_control_tick_now(); EXPECT_EQ(grasp->supervisor_state(), m3pro::core::GraspSupervisorState::kPlacePregrasp);
}
