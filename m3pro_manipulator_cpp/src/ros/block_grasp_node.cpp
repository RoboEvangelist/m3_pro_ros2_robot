#include "m3pro/ros/block_grasp_node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "m3pro/core/config_loader.hpp"

namespace m3pro::ros {

BlockGraspNode::BlockGraspNode(
    const rclcpp::NodeOptions& options,
    std::unique_ptr<m3pro::core::IBlockDetector2D> detector,
    std::unique_ptr<m3pro::core::IPointCloudDetector3D> pc_detector,
    std::unique_ptr<m3pro::core::IDepthPoseEstimator3D> pose_estimator)
    : Node("m3pro_block_grasp_node", options),
      detector_(std::move(detector)),
      pose_estimator_(std::move(pose_estimator)),
      pc_detector_(std::move(pc_detector)) {
  const std::string pkg_share =
      ament_index_cpp::get_package_share_directory("m3pro_manipulator_cpp");
  const auto decl_str = [&](const char* name, const std::string& def) {
    return declare_parameter<std::string>(name, def);
  };
  const std::string urdf_path = decl_str("urdf_path", pkg_share + "/config/M3Pro.urdf");
  const std::string offset_path =
      decl_str("offset_yaml_path", pkg_share + "/config/offset_value.yaml");
  const std::string cfg_path =
      decl_str("config_yaml_path", pkg_share + "/config/manipulator_config.yaml");
  constexpr int64_t kDefaultControlTickMs = 50;
  constexpr int64_t kMinControlTickMs = 10;
  constexpr int64_t kDefaultDiagPeriodMs = 1000;
  constexpr int64_t kMinDiagPeriodMs = 100;
  constexpr int64_t kDefaultMeasStaleMs = 500;
  constexpr int64_t kMinMeasStaleMs = 50;
  constexpr int64_t kDefaultQosDepth = 10;
  constexpr int64_t kDefaultDiagQosDepth = 5;

  const bool dry_run = declare_parameter<bool>("dry_run", true);
  allow_corner_autostart_ = declare_parameter<bool>("allow_corner_autostart", true);
  const bool enable_image_sub = declare_parameter<bool>("enable_image_subscription", true);
  const std::string det_backend_ovr = decl_str("detector_2d_cpp_backend", "");
  const std::string pc_backend_ovr = decl_str("pointcloud_backend", "");
  const std::string def_color = decl_str("default_target_color", "any");
  const auto control_tick_ms = std::max<int64_t>(
      kMinControlTickMs, declare_parameter<int64_t>("control_tick_ms", kDefaultControlTickMs));
  constexpr int64_t kDefaultWatchdogMs = 250; constexpr int64_t kMinWatchdogMs = 50;
  const auto watchdog_ms = std::max<int64_t>(
      kMinWatchdogMs, declare_parameter<int64_t>("cmd_vel_watchdog_ms", kDefaultWatchdogMs));
  enforce_single_owner_ = declare_parameter<bool>("enforce_single_owner", true);
  const auto diag_period_ms = std::max<int64_t>(
      kMinDiagPeriodMs, declare_parameter<int64_t>("diagnostics_period_ms", kDefaultDiagPeriodMs));
  const auto meas_stale_ms = std::max<int64_t>(
      kMinMeasStaleMs, declare_parameter<int64_t>("measurement_stale_ms", kDefaultMeasStaleMs));
  measurement_stale_ns_ = static_cast<uint64_t>(meas_stale_ms) * m3pro::core::kMsToNs;
  const auto qos_depth = static_cast<std::size_t>(
      std::max<int64_t>(1, declare_parameter<int64_t>("qos_depth", kDefaultQosDepth)));
  const auto diag_qos_depth = static_cast<std::size_t>(
      std::max<int64_t>(1, declare_parameter<int64_t>("diag_qos_depth", kDefaultDiagQosDepth)));

  const auto cal_res =
      m3pro::core::load_and_validate_calibration(urdf_path, offset_path, cfg_path);
  if (!cal_res.ok) {
    throw std::runtime_error(
        std::string("Calibration load failed: ") + std::string(cal_res.detail.view()));
  }
  kin_ = std::make_shared<m3pro::core::M3ProKinematics>();
  const auto kin_st = kin_->init_from_urdf(urdf_path, cal_res.value);
  if (!kin_st.ok) {
    throw std::runtime_error(
        std::string("Kinematics init failed: ") + std::string(kin_st.detail.view()));
  }

  guard_ = std::make_shared<m3pro::core::CollisionGuard>();
  ik_solver_ = std::make_shared<m3pro::core::GraspIkSolver>();
  ik_solver_->init(kin_, guard_);
  estimator_ = std::make_shared<m3pro::core::ArmStateEstimator>();
  estimator_->init(kin_, steady_now_ns());
  tracer_ = std::make_shared<m3pro::core::RingBufferTracer<m3pro::core::kDefaultTraceCapacity>>();
  metrics_ = std::make_shared<m3pro::core::PipelineMetrics>();

  if (!detector_) {
    const std::string_view b2d =
        det_backend_ovr.empty() ? cal_res.value.detector.backend.view() : std::string_view(det_backend_ovr);
    auto r = m3pro::core::PerceptionFactory::create_detector_2d(b2d);
    if (!r.ok) {
      throw std::runtime_error(std::string("2D detector factory failed: ") + std::string(r.detail.view()));
    }
    detector_ = std::move(r.value);
  }
  if (!pose_estimator_) {
    auto r = m3pro::core::PerceptionFactory::create_depth_estimator_3d("pca_depth", kin_, tracer_, metrics_);
    if (!r.ok) {
      throw std::runtime_error(std::string("Depth estimator factory failed: ") + std::string(r.detail.view()));
    }
    pose_estimator_ = std::move(r.value);
  }
  if (!pc_detector_) {
    const std::string_view b3d =
        pc_backend_ovr.empty() ? cal_res.value.pointcloud.backend.view() : std::string_view(pc_backend_ovr);
    auto r = m3pro::core::PerceptionFactory::create_pointcloud_detector_3d(b3d, kin_, tracer_, metrics_);
    if (!r.ok) {
      throw std::runtime_error(std::string("3D pointcloud factory failed: ") + std::string(r.detail.view()));
    }
    pc_detector_ = std::move(r.value);
  }
  supervisor_ = std::make_unique<m3pro::core::GraspSupervisor>();

  block_pose_msg_.header.frame_id = "base_link";
  arm6_topic_ = decl_str("arm6_topic", "/arm6_joints");
  const std::string arm1_topic = decl_str("arm1_topic", "/arm_joint");
  cmd_vel_topic_ = decl_str("cmd_vel_topic", "/cmd_vel");
  arm6_pub_ = create_publisher<arm_msgs::msg::ArmJoints>(arm6_topic_, qos_depth);
  cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, qos_depth);
  block_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/m3pro/block_pose", qos_depth);
  block_dist_pub_ = create_publisher<std_msgs::msg::Float64>("/m3pro/block_distance_m", qos_depth);
  status_pub_ = create_publisher<std_msgs::msg::String>("/m3pro/grasp_status", qos_depth);
  scene_clusters_pub_ = create_publisher<std_msgs::msg::String>(
      decl_str("scene_clusters_topic", "/m3pro/scene_clusters"), qos_depth);
  diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", diag_qos_depth);

  const CommandSinkConfig sink_cfg{
      static_cast<uint64_t>(watchdog_ms) * m3pro::core::kMsToNs, enforce_single_owner_};
  cmd_sink_ = std::make_shared<RosCommandSink>(
      arm6_pub_, cmd_vel_pub_, kin_, guard_, estimator_, metrics_, get_logger(), sink_cfg);
  const auto sup_cfg =
      m3pro::core::GraspSupervisorConfig::from_supervisor_params(cal_res.value.supervisor, dry_run);
  supervisor_->init(kin_, ik_solver_, guard_, cmd_sink_, cmd_sink_, tracer_, metrics_, sup_cfg);
  active_color_ = m3pro::core::color_id_from_text(def_color);

  const auto sensor_qos = rclcpp::SensorDataQoS();
  color_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      decl_str("color_info_topic", "/camera/color/camera_info"), sensor_qos,
      [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) { on_color_info(*msg); });
  depth_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      decl_str("depth_info_topic", "/camera/depth/camera_info"), sensor_qos,
      [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) { on_depth_info(*msg); });
  if (enable_image_sub) {
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
        decl_str("depth_image_topic", "/camera/depth/image_raw"), sensor_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { latest_depth_msg_ = msg; });
    color_sub_ = create_subscription<sensor_msgs::msg::Image>(
        decl_str("color_image_topic", "/camera/color/image_raw"), sensor_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { on_color_image(*msg); });
  }
  pc_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      decl_str("pointcloud_topic", "/camera/depth_registered/points"), sensor_qos,
      [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) { on_pointcloud(msg, true); });
  const std::string fb_pc_topic = decl_str("fallback_pointcloud_topic", "/camera/depth/points");
  if (!fb_pc_topic.empty()) {
    pc_fallback_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        fb_pc_topic, sensor_qos,
        [this](const sensor_msgs::msg::PointCloud2::SharedPtr msg) { on_pointcloud(msg, false); });
  }
  arm6_sub_ = create_subscription<arm_msgs::msg::ArmJoints>(
      arm6_topic_, qos_depth, [this](const arm_msgs::msg::ArmJoints::SharedPtr msg) { on_arm6(*msg); });
  arm1_sub_ = create_subscription<arm_msgs::msg::ArmJoint>(
      arm1_topic, qos_depth, [this](const arm_msgs::msg::ArmJoint::SharedPtr msg) { on_arm1(*msg); });
  cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      cmd_vel_topic_, qos_depth, [this](const geometry_msgs::msg::Twist::SharedPtr msg) { on_cmd_vel(*msg); });
  prompt_sub_ = create_subscription<std_msgs::msg::String>(
      decl_str("prompt_topic", "/grasp_prompt"), qos_depth,
      [this](const std_msgs::msg::String::SharedPtr msg) { on_prompt(*msg); });
  corner_sub_ = create_subscription<std_msgs::msg::Int16MultiArray>(
      decl_str("corner_xy_topic", "/corner_xy"), qos_depth,
      [this](const std_msgs::msg::Int16MultiArray::SharedPtr msg) { on_corner_xy(*msg); });
  grip_load_sub_ = create_subscription<std_msgs::msg::Float32>(
      decl_str("gripper_load_topic", "/m3pro/gripper_load_amps"), qos_depth,
      [this](const std_msgs::msg::Float32::SharedPtr msg) {
        supervisor_->on_load_current_amps(msg->data, steady_now_ns());
      });
  soc_curr_sub_ = create_subscription<std_msgs::msg::Float32>(
      decl_str("soc_current_topic", "/m3pro/soc_current_a"), qos_depth,
      [this](const std_msgs::msg::Float32::SharedPtr msg) { latest_soc_a_ = msg->data; });
  rail_volt_sub_ = create_subscription<std_msgs::msg::Float32>(
      decl_str("rail_voltage_topic", "/m3pro/rail_voltage_v"), qos_depth,
      [this](const std_msgs::msg::Float32::SharedPtr msg) {
        has_fast_rail_ = true;
        used_battery_fallback_ = false;
        supervisor_->on_rail_power_sample(msg->data, latest_soc_a_, steady_now_ns());
      });
  battery_sub_ = create_subscription<std_msgs::msg::Float32>(
      decl_str("battery_topic", "/battery"), qos_depth,
      [this](const std_msgs::msg::Float32::SharedPtr msg) {
        if (!has_fast_rail_) {
          used_battery_fallback_ = true;
          supervisor_->on_rail_power_sample(msg->data, 0.0, steady_now_ns());
        }
      });

  control_timer_ = create_wall_timer(
      std::chrono::milliseconds(control_tick_ms), [this]() { on_control_tick(); });
  diag_timer_ = create_wall_timer(
      std::chrono::milliseconds(diag_period_ms), [this]() { publish_diagnostics(); });

  const auto cname = m3pro::core::color_id_name(active_color_);
  const auto b2d = detector_->backend_name();
  const auto b3d = pc_detector_->backend_name();
  RCLCPP_INFO(
      get_logger(), "m3pro_block_grasp_node ready (dry_run=%s, color=%.*s, det2d=%.*s, pc3d=%.*s)",
      sup_cfg.dry_run ? "true" : "false", static_cast<int>(cname.size()), cname.data(),
      static_cast<int>(b2d.size()), b2d.data(), static_cast<int>(b3d.size()), b3d.data());
}

// Row-major 3x3 CameraInfo intrinsic matrix K indices [fx, 0, cx, 0, fy, cy, 0, 0, 1].
constexpr std::size_t kCamInfoFxIdx = 0;
constexpr std::size_t kCamInfoCxIdx = 2;
constexpr std::size_t kCamInfoFyIdx = 4;
constexpr std::size_t kCamInfoCyIdx = 5;

void BlockGraspNode::on_color_info(const sensor_msgs::msg::CameraInfo& msg) {
  color_intr_ = {msg.k[kCamInfoFxIdx], msg.k[kCamInfoFyIdx], msg.k[kCamInfoCxIdx],
                 msg.k[kCamInfoCyIdx], static_cast<int>(msg.width), static_cast<int>(msg.height)};
}

void BlockGraspNode::on_depth_info(const sensor_msgs::msg::CameraInfo& msg) {
  depth_intr_ = {msg.k[kCamInfoFxIdx], msg.k[kCamInfoFyIdx], msg.k[kCamInfoCxIdx],
                 msg.k[kCamInfoCyIdx], static_cast<int>(msg.width), static_cast<int>(msg.height)};
}

void BlockGraspNode::handle_command_conflict(const uint64_t t_now) {
  metrics_->command_conflicts.fetch_add(1, std::memory_order_relaxed);
  supervisor_->abort(t_now, m3pro::core::StatusCode::kCommandConflict);
  cmd_sink_->set_estop_latched(true);
}

void BlockGraspNode::on_arm6(const arm_msgs::msg::ArmJoints& msg) {
  const m3pro::core::ServoWireCommand wire{
      {msg.joint1, msg.joint2, msg.joint3, msg.joint4, msg.joint5, msg.joint6}, msg.time};
  if (cmd_sink_->matches_last_sent_arm6(wire)) return;
  const uint64_t t_now = steady_now_ns();
  const bool conflict = enforce_single_owner_ && supervisor_->owns_actuation();
  estimator_->on_arm6_wire_command(wire, t_now);
  if (conflict) handle_command_conflict(t_now);
}

void BlockGraspNode::on_arm1(const arm_msgs::msg::ArmJoint& msg) {
  const m3pro::core::SingleServoWireCommand cmd{msg.id, msg.joint, msg.time};
  const uint64_t t_now = steady_now_ns();
  const bool conflict = enforce_single_owner_ && supervisor_->owns_actuation();
  estimator_->on_single_servo_wire_command(cmd, t_now);
  if (conflict) handle_command_conflict(t_now);
}

void BlockGraspNode::on_cmd_vel(const geometry_msgs::msg::Twist& msg) {
  constexpr double kVelEps = 1e-5;
  const m3pro::core::Twist2D tw{msg.linear.x, msg.linear.y, msg.angular.z};
  const bool nonzero = (std::fabs(tw.vx) > kVelEps || std::fabs(tw.vy) > kVelEps || std::fabs(tw.wz) > kVelEps);
  if (nonzero && !cmd_sink_->matches_last_sent_twist(tw) &&
      enforce_single_owner_ && supervisor_->owns_actuation()) {
    handle_command_conflict(steady_now_ns());
  }
}

void BlockGraspNode::on_prompt(const std_msgs::msg::String& msg) {
  const uint64_t t_now = steady_now_ns();
  has_external_bbox_ = false;
  last_tracked_meas_.valid = false;
  if (m3pro::core::contains_ascii_icase(msg.data, "abort") ||
      m3pro::core::contains_ascii_icase(msg.data, "stop") ||
      m3pro::core::contains_ascii_icase(msg.data, "cancel")) {
    has_target_xy_hint_ = false;
    supervisor_->abort(t_now);
    cmd_sink_->set_estop_latched(true);
    return;
  }
  if (handle_orchestration_prompt(msg.data, t_now)) {
    return;
  }
  has_target_xy_hint_ = false;
  cmd_sink_->set_estop_latched(false);
  if (m3pro::core::contains_ascii_icase(msg.data, "put down") ||
      m3pro::core::contains_ascii_icase(msg.data, "place")) {
    supervisor_->start_place_only(t_now);
    return;
  }
  active_color_ = m3pro::core::color_id_from_text(msg.data);
  supervisor_->start_grasp(active_color_, t_now);
}

void BlockGraspNode::on_corner_xy(const std_msgs::msg::Int16MultiArray& msg) {
  constexpr std::size_t kCornerArrayMinLen = 4;
  if (!allow_corner_autostart_ || orchestrated_mode_ || msg.data.size() < kCornerArrayMinLen) {
    return;
  }
  const uint64_t t_now = steady_now_ns();
  external_bbox_ = m3pro::core::Detection2D{};
  external_bbox_.x1 = std::min<int>(msg.data[0], msg.data[2]);
  external_bbox_.y1 = std::min<int>(msg.data[1], msg.data[3]);
  external_bbox_.x2 = std::max<int>(msg.data[0], msg.data[2]);
  external_bbox_.y2 = std::max<int>(msg.data[1], msg.data[3]);
  external_bbox_.cx = 0.5f * static_cast<float>(external_bbox_.x1 + external_bbox_.x2);
  external_bbox_.cy = 0.5f * static_cast<float>(external_bbox_.y1 + external_bbox_.y2);
  external_bbox_.area_px = static_cast<uint32_t>(
      std::max(1, external_bbox_.x2 - external_bbox_.x1) *
      std::max(1, external_bbox_.y2 - external_bbox_.y1));
  external_bbox_.confidence = 1.0f;
  external_bbox_stamp_ns_ = t_now;
  has_external_bbox_ = true;
  if (supervisor_->state() == m3pro::core::GraspSupervisorState::kIdle &&
      supervisor_->last_error() != m3pro::core::StatusCode::kAborted) {
    last_tracked_meas_.valid = false;
    supervisor_->start_grasp(m3pro::core::ColorId::kAny, t_now);
  }
}

}  // namespace m3pro::ros
