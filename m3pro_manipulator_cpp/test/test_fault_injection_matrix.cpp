#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/pointcloud_detector.hpp"
#include "m3pro/ros/block_grasp_node.hpp"

namespace {
using namespace m3pro::core;
std::string cfg_path(const char* n) { return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + n; }

struct FaultSink final : IArmCommandSink, IBaseCommandSink {
  FaultSink(std::shared_ptr<ArmStateEstimator> e, uint64_t* t) : est(std::move(e)), now(t) {}
  void send_arm6_wire(const ServoWireCommand& c) noexcept override { cmds.push_back(c); est->on_arm6_wire_command(c, *now); }
  void send_cmd_vel(const Twist2D& tw) noexcept override { twists.push_back(tw); }
  std::shared_ptr<ArmStateEstimator> est; uint64_t* now; std::vector<ServoWireCommand> cmds{}; std::vector<Twist2D> twists{};
};

struct SimRig {
  CalibrationConfig cal{};
  std::shared_ptr<M3ProKinematics> kin{std::make_shared<M3ProKinematics>()};
  std::shared_ptr<CollisionGuard> guard{std::make_shared<CollisionGuard>()};
  std::shared_ptr<GraspIkSolver> ik{std::make_shared<GraspIkSolver>()};
  std::shared_ptr<ArmStateEstimator> est{std::make_shared<ArmStateEstimator>()};
  std::shared_ptr<FaultSink> sink; GraspSupervisor sup{}; uint64_t now_ns{1'000'000'000ULL};
};

BlockMeasurement3D make_red(double x, uint64_t t) {
  return BlockMeasurement3D{true, ColorId::kRed, {x, 0.0, 0.03}, {x, 0.0, 0.03}, x, x, 0.0, 0.046, 0.034, 0.045, 0.95, 320, 240, 120, t};
}

bool init_rig(SimRig& r, bool verify_en = false, int64_t hold_ms = 15000) {
  auto res = load_and_validate_calibration(cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  if (!res.ok) return false;
  r.cal = res.value; r.cal.gripper.verify_enabled = verify_en; r.cal.supervisor.max_elevated_hold_ms = hold_ms;
  if (!r.kin->init_from_urdf(cfg_path("M3Pro.urdf"), r.cal).ok) return false;
  r.ik->init(r.kin, r.guard); r.est->init(r.kin, r.now_ns); r.sink = std::make_shared<FaultSink>(r.est, &r.now_ns);
  r.sup.init(r.kin, r.ik, r.guard, r.sink, r.sink, std::make_shared<NullTracer>(), std::make_shared<PipelineMetrics>(),
             GraspSupervisorConfig::from_supervisor_params(r.cal.supervisor, false));
  return true;
}

void build_optical_cloud(const CalibrationConfig& cal, const ArmConfigurationSnapshot& snap, double ox, double oy,
                         double span_m, bool nan_cloud, std::vector<uint8_t>& buf, uint32_t& width_out) {
  buf.clear();
  const auto push = [&](double xb, double yb, double zb, uint8_t r, uint8_t g, uint8_t b) {
    float v[3]{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    if (!nan_cloud) {
      const Eigen::Vector3d c = snap.cam_optical_pose_base.rot.transpose() *
          (Eigen::Vector3d(xb, yb, zb) - cal.cartesian_offset_base - snap.cam_optical_pose_base.pos);
      v[0] = static_cast<float>(c.x()); v[1] = static_cast<float>(c.y()); v[2] = static_cast<float>(c.z());
    }
    const uint32_t rgb = (uint32_t{r} << 16U) | (uint32_t{g} << 8U) | uint32_t{b};
    const std::size_t off = buf.size(); buf.resize(off + 16U, 0U);
    std::memcpy(buf.data() + off, v, 12U); std::memcpy(buf.data() + off + 12U, &rgb, 4U);
  };
  for (int i = 0; i < 144 && !nan_cloud; ++i) push(0.22 + 0.025 * (i / 12), 0.025 * ((i % 12) - 6), 0.0, 70, 70, 70);
  for (int i = 0; i < (nan_cloud ? 16 : 64); ++i)
    push(ox + ((i % 8) - 3.5) * (span_m / 7.0), oy + (((i / 8) % 8) - 3.5) * (span_m / 7.0), 0.02 + 0.015 * (i % 4), 235, 20, 20);
  width_out = static_cast<uint32_t>(buf.size() / 16U);
}

class FaultMatrixTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { setenv("ROS_DOMAIN_ID", "97", 1); int ac = 0; rclcpp::init(ac, nullptr); }
  static void TearDownTestSuite() { if (rclcpp::ok()) rclcpp::shutdown(); }
};
}  // namespace

TEST_F(FaultMatrixTest, TelemetryDropoutAndCloseTimeoutReleaseSafely) {
  SimRig r; ASSERT_TRUE(init_rig(r));
  const auto drive_close_fault = [&](bool inject_timeout) {
    r.sink->cmds.clear(); r.sup.start_grasp(ColorId::kRed, r.now_ns);
    ArmConfigurationSnapshot snap; int close_ticks = 0;
    for (int i = 0; i < 450 && r.sup.state() < GraspSupervisorState::kAbandoned; ++i) {
      r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
      if (r.sup.state() == GraspSupervisorState::kCloseGripper) {
        if (!inject_timeout && close_ticks++ < 2) r.sup.on_load_current_amps(0.04, r.now_ns);
        if (inject_timeout) r.est->on_hardware_readback(r.sup.planned_grasp_ik().kin_deg, r.cal.gripper.open_deg, r.now_ns);
      }
      const BlockMeasurement3D m = make_red(0.21, r.now_ns); r.sup.tick(r.now_ns, snap, &m, true);
    }
    for (const auto& c : r.sink->cmds) EXPECT_NE(c.joints_deg[1], 135);
    EXPECT_EQ(r.sink->cmds.back().joints_deg[5], static_cast<int16_t>(r.cal.gripper.open_deg));
  };
  drive_close_fault(false);
  EXPECT_EQ(r.sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(r.sup.last_error(), StatusCode::kTelemetryStale);
  EXPECT_EQ(r.sup.grip_stop_reason(), GripCloseStopReason::kTelemetryStale);
  drive_close_fault(true);
  EXPECT_EQ(r.sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(r.sup.last_error(), StatusCode::kTimeout);
}

TEST_F(FaultMatrixTest, LiftVerifyFailPerformsControlledLowerAndVetoesUnsafeLower) {
  SimRig r; ASSERT_TRUE(init_rig(r, true));
  r.sup.start_grasp(ColorId::kRed, r.now_ns);
  ArmConfigurationSnapshot snap; int16_t lower_grip = 0; bool saw_lower = false;
  for (int i = 0; i < 450 && r.sup.state() < GraspSupervisorState::kAbandoned; ++i) {
    r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
    const std::size_t nb = r.sink->cmds.size(); const BlockMeasurement3D m = make_red(0.21, r.now_ns);
    r.sup.tick(r.now_ns, snap, &m, false);
    saw_lower |= (r.sup.state() == GraspSupervisorState::kLowerAbandon);
    if (r.sup.state() == GraspSupervisorState::kLowerAbandon && r.sink->cmds.size() > nb) lower_grip = r.sink->cmds.back().joints_deg[5];
  }
  EXPECT_TRUE(saw_lower); EXPECT_GT(lower_grip, static_cast<int16_t>(r.cal.gripper.open_deg));
  EXPECT_EQ(r.sup.state(), GraspSupervisorState::kAbandoned); EXPECT_EQ(r.sup.last_error(), StatusCode::kVerifyFailed);
  r.sup.start_grasp(ColorId::kRed, r.now_ns);
  for (int i = 0; i < 300 && r.sup.state() != GraspSupervisorState::kLowerAbandon; ++i) {
    r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
    const BlockMeasurement3D m = make_red(0.21, r.now_ns); r.sup.tick(r.now_ns, snap, &m, false);
  }
  ASSERT_EQ(r.sup.state(), GraspSupervisorState::kLowerAbandon);
  r.est->on_hardware_readback({90.0, 165.0, 90.0, 90.0, 90.0}, r.sup.active_grip_hold_deg(), r.now_ns);
  r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
  r.sup.tick(r.now_ns, snap, nullptr, false);
  EXPECT_EQ(r.sup.state(), GraspSupervisorState::kFailed); EXPECT_EQ(r.sup.last_error(), StatusCode::kSelfCollision);
}

TEST_F(FaultMatrixTest, SensorDropoutsNanCloudWrongFrameAndStageLatencyQuantiles) {
  SimRig r; ASSERT_TRUE(init_rig(r));
  const auto tracer = std::make_shared<RingBufferTracer<64>>();
  PointCloudClusterDetector3D pc_det; pc_det.init(r.kin, tracer, std::make_shared<PipelineMetrics>());
  ArmConfigurationSnapshot snap; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
  const CameraIntrinsics ci{480.9, 480.9, 322.3, 240.8, 640, 480};
  std::vector<uint8_t> raw_pc; uint32_t w_pts = 0; FixedVec<BlockMeasurement3D, kMaxClusters3D> clusters;
  build_optical_cloud(r.cal, snap, 0.36, 0.02, 0.036, true, raw_pc, w_pts);
  EXPECT_FALSE(pc_det.detect_clusters(PointCloud2View{raw_pc.data(), w_pts, 1U, 16U, w_pts * 16U, 0, 4, 8, 12, true, false}, ci, snap, ColorId::kRed, nullptr, 10ULL, 1ULL, clusters));
  EXPECT_TRUE(clusters.empty());
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf")).append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"))
      .append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml")).append_parameter_override("dry_run", false);
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  const auto tester = std::make_shared<rclcpp::Node>("fault_matrix_tester");
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_pc = tester->create_publisher<sensor_msgs::msg::PointCloud2>("/camera/depth_registered/points", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  rclcpp::executors::SingleThreadedExecutor exec; exec.add_node(grasp); exec.add_node(tester);
  sensor_msgs::msg::CameraInfo cinfo; cinfo.width = 640; cinfo.height = 480; cinfo.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0};
  build_optical_cloud(r.cal, snap, 0.36, 0.02, 0.072, false, raw_pc, w_pts);
  sensor_msgs::msg::PointCloud2 pc_msg; pc_msg.height = 1U; pc_msg.width = w_pts; pc_msg.point_step = 16U; pc_msg.row_step = w_pts * 16U;
  const char* nms[4]{"x", "y", "z", "rgb"};
  for (uint32_t i = 0; i < 4U; ++i) { sensor_msgs::msg::PointField f; f.name = nms[i]; f.offset = i * 4U; f.datatype = 7U; f.count = 1U; pc_msg.fields.push_back(f); }
  pc_msg.data = raw_pc; pc_msg.header.frame_id = "base_link"; pub_prompt->publish(std_msgs::msg::String{}.set__data("red"));
  for (int i = 0; i < 3; ++i) { pub_ci->publish(cinfo); pub_pc->publish(pc_msg); exec.spin_some(); std::this_thread::sleep_for(std::chrono::milliseconds(5)); grasp->trigger_control_tick_now(); }
  EXPECT_FALSE(grasp->latest_measurement().valid); EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kAcquireTarget);
  pc_msg.header.frame_id = "camera_color_optical_frame";
  for (int i = 0; i < 20 && grasp->supervisor_state() != GraspSupervisorState::kAbandoned; ++i) { pub_ci->publish(cinfo); pub_pc->publish(pc_msg); exec.spin_some(); grasp->trigger_control_tick_now(); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kAbandoned);
  r.sup.start_grasp(ColorId::kRed, r.now_ns);
  for (int i = 0; i < 5; ++i) { r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap)); const BlockMeasurement3D fm = make_red(0.65, r.now_ns); r.sup.tick(r.now_ns, snap, &fm, true); }
  ASSERT_EQ(r.sup.state(), GraspSupervisorState::kApproachBase); EXPECT_GT(r.sup.last_cmd_vel().vx, 0.01);
  r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap)); r.sup.tick(r.now_ns, snap, nullptr, true);
  EXPECT_DOUBLE_EQ(r.sup.last_cmd_vel().vx, 0.0);
  build_optical_cloud(r.cal, snap, 0.36, 0.02, 0.035, false, raw_pc, w_pts);
  const PointCloud2View pc_view{raw_pc.data(), w_pts, 1U, 16U, w_pts * 16U, 0, 4, 8, 12, true, false};
  std::array<double, 200> lat_us{}; GraspIkSolution p_sol, g_sol; double ew = 0.0, cd = 0.0; std::size_t ai = 0; StatusCode st = StatusCode::kOk;
  for (std::size_t i = 0; i < lat_us.size(); ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    (void)pc_det.detect_clusters(pc_view, ci, snap, ColorId::kRed, nullptr, r.now_ns + i, 1ULL, clusters);
    (void)r.ik->plan_safe_grasp_for_shape(snap.kin_deg, {0.21, 0.0, 0.03}, 0.0, 0.046, 0.035, 30.0, 0U, p_sol, g_sol, ew, cd, ai, st);
    r.sup.tick(r.now_ns + 50'000'000ULL, snap, nullptr, false);
    lat_us[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(lat_us.begin(), lat_us.end());
  std::cout << "[BENCH] pc+ik+tick us: p50=" << lat_us[100] << " p95=" << lat_us[190] << " p99=" << lat_us[198] << std::endl;
#ifdef __OPTIMIZE__
  constexpr double kMaxP99Us = 5000.0;
#else
  constexpr double kMaxP99Us = 60000.0;
#endif
  EXPECT_LT(lat_us[198], kMaxP99Us);
  std::array<TraceEvent, 128> recent{}; EXPECT_EQ(tracer->copy_recent(recent), 64u);
}

TEST_F(FaultMatrixTest, AbandonedCooldownElevatedHoldAutoLowerAndPointCloudVerify) {
  SimRig r; ASSERT_TRUE(init_rig(r, false, 600)); r.sup.start_grasp(ColorId::kRed, r.now_ns);
  ArmConfigurationSnapshot snap;
  for (int i = 0; i < 300 && r.sup.state() != GraspSupervisorState::kSucceeded; ++i) {
    r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
    const BlockMeasurement3D m = make_red(0.21, r.now_ns); r.sup.tick(r.now_ns, snap, &m, false);
  }
  ASSERT_EQ(r.sup.state(), GraspSupervisorState::kSucceeded); EXPECT_TRUE(r.sup.holding_elevated());
  bool saw_pre = false, saw_rel = false, saw_home = false;
  for (int i = 0; i < 200 && !(saw_home && r.sup.state() == GraspSupervisorState::kSucceeded); ++i) {
    r.now_ns += 50'000'000ULL; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap)); r.sup.tick(r.now_ns, snap, nullptr, false);
    saw_pre |= (r.sup.state() == GraspSupervisorState::kPlacePregrasp); saw_rel |= (r.sup.state() == GraspSupervisorState::kPlaceRelease);
    saw_home |= (r.sup.state() == GraspSupervisorState::kReturnHome);
  }
  EXPECT_TRUE(saw_pre && saw_rel && saw_home); EXPECT_EQ(r.sup.state(), GraspSupervisorState::kSucceeded); EXPECT_FALSE(r.sup.holding_elevated());
  EXPECT_EQ(r.sink->cmds.back().joints_deg[5], static_cast<int16_t>(r.cal.gripper.open_deg));
  const std::size_t settled_cmds = r.sink->cmds.size();
  for (int i = 0; i < 20; ++i) { r.now_ns += 50'000'000ULL; (void)r.est->snapshot(r.now_ns, snap); r.sup.tick(r.now_ns, snap, nullptr, false); }
  EXPECT_EQ(r.sink->cmds.size(), settled_cmds);
  std::ifstream src(cfg_path("manipulator_config.yaml")); std::ostringstream ss; ss << src.rdbuf(); std::string y = ss.str();
  for (const auto& [f, t] : std::array<std::pair<const char*, const char*>, 9>{{{"verify_enabled: false", "verify_enabled: true"},
           {"move_time_ms: 1800", "move_time_ms: 40"}, {"gripper_time_ms: 1500", "gripper_time_ms: 40"}, {"settle_margin_ms: 400", "settle_margin_ms: 0"},
           {"pre_close_time_ms: 400", "pre_close_time_ms: 40"}, {"step_period_ms: 160", "step_period_ms: 40"}, {"step_settle_ms: 150", "step_settle_ms: 10"},
           {"min_arm_motion_observe_ms: 100", "min_arm_motion_observe_ms: 10"}, {"max_slew_deg_per_sec: 90.0", "max_slew_deg_per_sec: 2000.0"}}}) {
    const std::size_t pos = y.find(f); ASSERT_NE(pos, std::string::npos); y.replace(pos, std::string(f).size(), t);
  }
  const std::string tmp_cfg = "/tmp/m3pro_fault_matrix_cfg.yaml"; { std::ofstream dst(tmp_cfg); dst << y; }
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf")).append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"))
      .append_parameter_override("config_yaml_path", tmp_cfg).append_parameter_override("dry_run", false)
      .append_parameter_override("enable_image_subscription", false).arguments({"--ros-args", "-r", "__node:=fault_pc_verify_node"});
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  const auto tester = std::make_shared<rclcpp::Node>("fault_pc_verify_tester");
  std::vector<std::string> statuses;
  const auto sub_st = tester->create_subscription<std_msgs::msg::String>("/m3pro/grasp_status", 10, [&](const std_msgs::msg::String::SharedPtr m) { statuses.push_back(m->data); });
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_pc = tester->create_publisher<sensor_msgs::msg::PointCloud2>("/camera/depth_registered/points", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_corner = tester->create_publisher<std_msgs::msg::Int16MultiArray>("/corner_xy", 10);
  const auto pub_load = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/gripper_load_amps", 10);
  rclcpp::executors::SingleThreadedExecutor exec; exec.add_node(grasp); exec.add_node(tester);
  sensor_msgs::msg::CameraInfo ci; ci.width = 640; ci.height = 480; ci.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0};
  r.est->init(r.kin, 1ULL); ASSERT_TRUE(r.est->snapshot(1ULL, snap));
  std::vector<uint8_t> raw_wide, raw_two, raw_two_b, raw_lift(256U, 0U); uint32_t w_pts = 0, w2 = 0;
  build_optical_cloud(r.cal, snap, 0.22, 0.00, 0.072, false, raw_wide, w_pts);
  build_optical_cloud(r.cal, snap, 0.22, 0.00, 0.034, false, raw_two, w2);
  build_optical_cloud(r.cal, snap, 0.20, 0.09, 0.034, false, raw_two_b, w2);
  raw_two.insert(raw_two.end(), raw_two_b.begin(), raw_two_b.end()); w2 = static_cast<uint32_t>(raw_two.size() / 16U);
  r.est->on_hardware_readback(r.cal.arm.lift_kin_deg, 130.0, r.now_ns); ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
  const Eigen::Vector3d pcl = snap.cam_optical_pose_base.inverse().transform_point(snap.ee_pose_base.pos - r.cal.cartesian_offset_base);
  for (int i = 0; i < 16; ++i) { const float v[3]{static_cast<float>(pcl.x() + 0.003 * ((i % 4) - 1.5)), static_cast<float>(pcl.y() + 0.003 * ((i / 4) - 1.5)), static_cast<float>(pcl.z())}; std::memcpy(raw_lift.data() + static_cast<std::size_t>(i) * 16U, v, 12U); }
  const auto mk_pc = [](const std::vector<uint8_t>& d, uint32_t w) {
    sensor_msgs::msg::PointCloud2 m; m.header.frame_id = "camera_color_optical_frame"; m.height = 1U; m.width = w; m.point_step = 16U; m.row_step = w * 16U; m.data = d;
    const char* nms[4]{"x", "y", "z", "rgb"}; for (uint32_t i = 0; i < 4U; ++i) { sensor_msgs::msg::PointField f; f.name = nms[i]; f.offset = i * 4U; f.datatype = 7U; f.count = 1U; m.fields.push_back(f); } return m;
  };
  pub_prompt->publish(std_msgs::msg::String{}.set__data("red"));
  for (int i = 0; i < 20 && grasp->supervisor_state() != GraspSupervisorState::kAbandoned; ++i) { pub_ci->publish(ci); pub_pc->publish(mk_pc(raw_wide, w_pts)); exec.spin_some(); grasp->trigger_control_tick_now(); std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kAbandoned); pub_prompt->publish(std_msgs::msg::String{}.set__data("red")); exec.spin_some();
  for (int i = 0; i < 90 && grasp->supervisor_state() != GraspSupervisorState::kSucceeded && grasp->supervisor_state() != GraspSupervisorState::kFailed && grasp->supervisor_state() != GraspSupervisorState::kAbandoned; ++i) {
    const auto st = grasp->supervisor_state(); pub_ci->publish(ci);
    pub_pc->publish((st == GraspSupervisorState::kLift || st == GraspSupervisorState::kVerifyJaws) ? mk_pc(raw_lift, 16U) : mk_pc(raw_two, w2));
    if (st == GraspSupervisorState::kCloseGripper) pub_load->publish(std_msgs::msg::Float32{}.set__data(0.16f));
    exec.spin_some(); grasp->trigger_control_tick_now(); std::this_thread::sleep_for(std::chrono::milliseconds(12));
  }
  exec.spin_some(); std::remove(tmp_cfg.c_str()); EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kSucceeded); EXPECT_GT(grasp->latest_measurement().centroid_base.y(), 0.06);
  pub_prompt->publish(std_msgs::msg::String{}.set__data("abort")); std::this_thread::sleep_for(std::chrono::milliseconds(5)); exec.spin_some(); grasp->trigger_control_tick_now();
  std::this_thread::sleep_for(std::chrono::milliseconds(5)); exec.spin_some(); EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kIdle);
  pub_corner->publish(std_msgs::msg::Int16MultiArray{}.set__data({280, 200, 360, 300})); std::this_thread::sleep_for(std::chrono::milliseconds(5)); exec.spin_some(); grasp->trigger_control_tick_now();
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kIdle);
  std::string joined; for (const auto& x : statuses) joined += x;
  EXPECT_NE(joined.find("\"outcome\":\"SKIPPED\""), std::string::npos); EXPECT_NE(joined.find("\"outcome\":\"PICKED\""), std::string::npos);
  EXPECT_NE(joined.find("\"outcome\":\"ESTOP\""), std::string::npos); EXPECT_NE(joined.find("\"det_src\":\"pc3d\""), std::string::npos);
}

TEST_F(FaultMatrixTest, SimultaneousOwnersWatchdogEstopAndRingBufferDiagnostics) {
  SimRig r; ASSERT_TRUE(init_rig(r)); ArmConfigurationSnapshot snap; ASSERT_TRUE(r.est->snapshot(r.now_ns, snap));
  rclcpp::NodeOptions opts;
  opts.append_parameter_override("urdf_path", cfg_path("M3Pro.urdf")).append_parameter_override("offset_yaml_path", cfg_path("offset_value.yaml"))
      .append_parameter_override("config_yaml_path", cfg_path("manipulator_config.yaml")).append_parameter_override("dry_run", false)
      .arguments({"--ros-args", "-r", "__node:=fault_owner_wd_node"});
  const auto grasp = std::make_shared<m3pro::ros::BlockGraspNode>(opts);
  const auto tester = std::make_shared<rclcpp::Node>("fault_owner_wd_tester");
  std::vector<std::string> statuses; geometry_msgs::msg::Twist last_tw; diagnostic_msgs::msg::DiagnosticArray last_diag;
  const auto sub_st = tester->create_subscription<std_msgs::msg::String>("/m3pro/grasp_status", 10, [&](const std_msgs::msg::String::SharedPtr m) { statuses.push_back(m->data); });
  const auto sub_tw = tester->create_subscription<geometry_msgs::msg::Twist>("/cmd_vel", 10, [&](const geometry_msgs::msg::Twist::SharedPtr m) { last_tw = *m; });
  const auto sub_dg = tester->create_subscription<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10, [&](const diagnostic_msgs::msg::DiagnosticArray::SharedPtr m) { last_diag = *m; });
  const auto pub_ci = tester->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/color/camera_info", 10);
  const auto pub_pc = tester->create_publisher<sensor_msgs::msg::PointCloud2>("/camera/depth_registered/points", 10);
  const auto pub_prompt = tester->create_publisher<std_msgs::msg::String>("/grasp_prompt", 10);
  const auto pub_vel = tester->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
  const auto pub_arm6 = tester->create_publisher<arm_msgs::msg::ArmJoints>("/arm6_joints", 10);
  const auto pub_arm1 = tester->create_publisher<arm_msgs::msg::ArmJoint>("/arm_joint", 10);
  const auto pub_bat = tester->create_publisher<std_msgs::msg::Float32>("/battery", 10);
  const auto pub_rv = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/rail_voltage_v", 10);
  const auto pub_sc = tester->create_publisher<std_msgs::msg::Float32>("/m3pro/soc_current_a", 10);
  const auto find_kv = [&](const char* k) -> std::string { for (const auto& kv : last_diag.status[0].values) if (kv.key == k) return kv.value; return {}; };
  rclcpp::executors::SingleThreadedExecutor exec; exec.add_node(grasp); exec.add_node(tester);
  sensor_msgs::msg::CameraInfo ci; ci.width = 640; ci.height = 480; ci.k = {480.9, 0.0, 322.3, 0.0, 480.9, 240.8, 0.0, 0.0, 1.0};
  std::vector<uint8_t> raw_pc; uint32_t w_pts = 0; build_optical_cloud(r.cal, snap, 0.65, 0.0, 0.035, false, raw_pc, w_pts);
  sensor_msgs::msg::PointCloud2 pc; pc.header.frame_id = "camera_color_optical_frame"; pc.height = 1U; pc.width = w_pts; pc.point_step = 16U; pc.row_step = w_pts * 16U; pc.data = raw_pc;
  const char* nms[4]{"x", "y", "z", "rgb"}; for (uint32_t i = 0; i < 4U; ++i) { sensor_msgs::msg::PointField f; f.name = nms[i]; f.offset = i * 4U; f.datatype = 7U; f.count = 1U; pc.fields.push_back(f); }
  pub_bat->publish(std_msgs::msg::Float32{}.set__data(11.0f)); exec.spin_some(); grasp->trigger_control_tick_now(); exec.spin_some();
  ASSERT_FALSE(last_diag.status.empty()); EXPECT_EQ(find_kv("grip_telemetry_source"), "battery_fallback");
  pub_sc->publish(std_msgs::msg::Float32{}.set__data(0.5f)); pub_rv->publish(std_msgs::msg::Float32{}.set__data(11.2f));
  pub_prompt->publish(std_msgs::msg::String{}.set__data("red")); exec.spin_some();
  for (int i = 0; i < 12 && grasp->supervisor_state() != GraspSupervisorState::kApproachBase; ++i) {
    pub_ci->publish(ci); pub_pc->publish(pc); exec.spin_some(); grasp->trigger_control_tick_now(); std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_EQ(grasp->supervisor_state(), GraspSupervisorState::kApproachBase);
  geometry_msgs::msg::Twist ext_tw; ext_tw.linear.x = -0.09; pub_vel->publish(ext_tw);
  std::this_thread::sleep_for(std::chrono::milliseconds(5)); exec.spin_some(); grasp->trigger_control_tick_now(); exec.spin_some();
  EXPECT_GE(grasp->metrics().command_conflicts.load(), 1u); EXPECT_TRUE(grasp->command_sink().estop_latched());
  EXPECT_EQ(grasp->supervisor_state(), GraspSupervisorState::kIdle); EXPECT_DOUBLE_EQ(last_tw.linear.x, 0.0);
  const auto vetoes_before = grasp->metrics().safety_rejections.load();
  grasp->command_sink().send_cmd_vel({0.10, 0.0, 0.0}); grasp->command_sink().send_arm6_wire(kin_to_wire({90.0, 125.0, 0.0, 5.0, 90.0}, 30.0, 500));
  EXPECT_EQ(grasp->metrics().safety_rejections.load(), vetoes_before + 2u);
  pub_prompt->publish(std_msgs::msg::String{}.set__data("red")); exec.spin_some(); EXPECT_FALSE(grasp->command_sink().estop_latched());
  pub_arm6->publish(arm_msgs::msg::ArmJoints{}.set__joint1(95).set__joint2(130).set__joint3(0).set__joint4(5).set__joint5(90).set__joint6(30).set__time(500));
  exec.spin_some(); EXPECT_EQ(grasp->metrics().command_conflicts.load(), 2u); EXPECT_TRUE(grasp->command_sink().estop_latched());
  pub_prompt->publish(std_msgs::msg::String{}.set__data("red")); exec.spin_some();
  pub_arm1->publish(arm_msgs::msg::ArmJoint{}.set__id(6).set__joint(80).set__time(300));
  exec.spin_some(); EXPECT_EQ(grasp->metrics().command_conflicts.load(), 3u); EXPECT_TRUE(grasp->command_sink().estop_latched());
  pub_prompt->publish(std_msgs::msg::String{}.set__data("abort")); exec.spin_some(); grasp->command_sink().set_estop_latched(false);
  grasp->command_sink().send_cmd_vel({0.08, 0.0, 0.0}); exec.spin_some();
  EXPECT_TRUE(grasp->command_sink().step_watchdog(m3pro::ros::steady_now_ns() + 400'000'000ULL));
  EXPECT_GE(grasp->metrics().watchdog_stops.load(), 1u); exec.spin_some(); EXPECT_DOUBLE_EQ(last_tw.linear.x, 0.0);
  grasp->trigger_control_tick_now(); exec.spin_some();
  std::string joined; for (const auto& s : statuses) joined += s;
  EXPECT_NE(joined.find("\"error\":\"COMMAND_CONFLICT\""), std::string::npos); EXPECT_NE(joined.find("\"outcome\":\"ESTOP\""), std::string::npos);
  EXPECT_NE(joined.find("\"plan_us\":"), std::string::npos); EXPECT_NE(joined.find("\"spread_mm\":"), std::string::npos);
  EXPECT_NE(joined.find("\"place_only\":false"), std::string::npos);
  ASSERT_FALSE(last_diag.status.empty());
  EXPECT_FALSE(find_kv("recent_trace").empty()); EXPECT_EQ(find_kv("grip_telemetry_source"), "ina3221_sag");
  EXPECT_EQ(find_kv("command_conflicts"), "3"); EXPECT_EQ(find_kv("watchdog_stops"), "1");
  {
    m3pro::ros::RosCommandSink scoped_sink(pub_arm6, pub_vel, r.kin, r.guard, r.est, std::make_shared<PipelineMetrics>(), tester->get_logger());
    scoped_sink.send_cmd_vel({0.07, 0.0, 0.0});
    for (int i = 0; i < 10 && std::fabs(last_tw.linear.x - 0.07) > 1e-4; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); exec.spin_some(); }
    EXPECT_NEAR(last_tw.linear.x, 0.07, 1e-4);
  }
  for (int i = 0; i < 10 && std::fabs(last_tw.linear.x) > 1e-6; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); exec.spin_some(); }
  EXPECT_DOUBLE_EQ(last_tw.linear.x, 0.0);
}
