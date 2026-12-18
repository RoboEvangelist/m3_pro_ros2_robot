#include "m3pro/ros/arm_feedback_node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "m3pro/core/config_loader.hpp"
#include "m3pro/ros/ros_command_sink.hpp"

namespace m3pro::ros {

namespace {

void fill_tf(
    const m3pro::core::SE3Pose& pose, const rclcpp::Time& stamp,
    const char* parent, const char* child, geometry_msgs::msg::TransformStamped& out) {
  out.header.stamp = stamp;
  out.header.frame_id = parent;
  out.child_frame_id = child;
  out.transform.translation.x = pose.pos.x();
  out.transform.translation.y = pose.pos.y();
  out.transform.translation.z = pose.pos.z();
  const Eigen::Quaterniond q = pose.quaternion();
  out.transform.rotation.x = q.x();
  out.transform.rotation.y = q.y();
  out.transform.rotation.z = q.z();
  out.transform.rotation.w = q.w();
}

}  // namespace

ArmFeedbackNode::ArmFeedbackNode(const rclcpp::NodeOptions& options)
    : Node("m3pro_arm_feedback_node", options) {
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
  constexpr double kDefaultFeedbackHz = 50.0;
  constexpr double kMinFeedbackHz = 5.0;
  constexpr double kMaxFeedbackHz = 200.0;
  constexpr std::size_t kGripperStateFields = 6;
  constexpr int64_t kDefaultQosDepth = 10;
  constexpr int64_t kDefaultDiagQosDepth = 5;
  constexpr int64_t kDefaultDiagPeriodMs = 1000;
  constexpr int64_t kMinDiagPeriodMs = 100;

  const std::string arm6_topic = decl_str("arm6_topic", "/arm6_joints");
  const std::string arm1_topic = decl_str("arm1_topic", "/arm_joint");
  const std::string mcu_topic = decl_str("mcu_joint_states_topic", "/mcu/joint_states");
  const double hz = std::clamp(
      declare_parameter<double>("publish_rate_hz", kDefaultFeedbackHz),
      kMinFeedbackHz, kMaxFeedbackHz);
  const auto qos_depth = static_cast<std::size_t>(
      std::max<int64_t>(1, declare_parameter<int64_t>("qos_depth", kDefaultQosDepth)));
  const auto diag_qos_depth = static_cast<std::size_t>(
      std::max<int64_t>(1, declare_parameter<int64_t>("diag_qos_depth", kDefaultDiagQosDepth)));
  const auto diag_period_ms = std::max<int64_t>(
      kMinDiagPeriodMs, declare_parameter<int64_t>("diagnostics_period_ms", kDefaultDiagPeriodMs));

  const auto cal_res =
      m3pro::core::load_and_validate_calibration(urdf_path, offset_path, cfg_path);
  if (!cal_res.ok) {
    throw std::runtime_error(
        std::string("Calibration load failed: ") + std::string(cal_res.detail.view()));
  }
  kin_ = std::make_shared<m3pro::core::M3ProKinematics>();
  if (const auto st = kin_->init_from_urdf(urdf_path, cal_res.value); !st.ok) {
    throw std::runtime_error(
        std::string("Kinematics init failed: ") + std::string(st.detail.view()));
  }

  guard_ = std::make_unique<m3pro::core::CollisionGuard>();
  estimator_ = std::make_unique<m3pro::core::ArmStateEstimator>();
  estimator_->init(kin_, steady_now_ns());

  joint_state_msg_.name.reserve(m3pro::core::kNumUrdfJoints);
  for (const auto name : m3pro::core::M3ProKinematics::kUrdfNonFixedJointNames) {
    joint_state_msg_.name.emplace_back(name);
  }
  joint_state_msg_.position.assign(m3pro::core::kNumUrdfJoints, 0.0);
  joint_state_msg_.velocity.assign(m3pro::core::kNumUrdfJoints, 0.0);
  gripper_msg_.data.assign(kGripperStateFields, 0.0);
  ee_pose_msg_.header.frame_id = "base_link";
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
  geometry_msgs::msg::TransformStamped tf_footprint;
  fill_tf(m3pro::core::SE3Pose::identity(), now(), "base_footprint", "base_link", tf_footprint);
  static_tf_broadcaster_->sendTransform(tf_footprint);
  joint_states_pub_ = create_publisher<sensor_msgs::msg::JointState>("/joint_states", qos_depth);
  ee_pose_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/m3pro/ee_pose", qos_depth);
  gripper_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/m3pro/gripper_state", qos_depth);
  diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", diag_qos_depth);
  arm6_sub_ = create_subscription<arm_msgs::msg::ArmJoints>(
      arm6_topic, qos_depth, [this](const arm_msgs::msg::ArmJoints::SharedPtr m) { on_arm6(*m); });
  arm1_sub_ = create_subscription<arm_msgs::msg::ArmJoint>(
      arm1_topic, qos_depth, [this](const arm_msgs::msg::ArmJoint::SharedPtr m) { on_arm1(*m); });
  mcu_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      mcu_topic, qos_depth, [this](const sensor_msgs::msg::JointState::SharedPtr m) { on_mcu_joints(*m); });
  const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(1.0 / hz));
  timer_ = create_wall_timer(period, [this]() { on_timer(); });
  diag_timer_ = create_wall_timer(
      std::chrono::milliseconds(diag_period_ms), [this]() { publish_diagnostics(); });
  RCLCPP_INFO(get_logger(), "m3pro_arm_feedback_node ready (rate=%.1f Hz, joints=%zu)", hz, m3pro::core::kNumUrdfJoints);
}

void ArmFeedbackNode::on_arm6(const arm_msgs::msg::ArmJoints& msg) {
  const m3pro::core::ServoWireCommand wire{
      {msg.joint1, msg.joint2, msg.joint3, msg.joint4, msg.joint5, msg.joint6}, msg.time};
  estimator_->on_arm6_wire_command(wire, steady_now_ns());
  ++wire_msgs_seen_;
}

void ArmFeedbackNode::on_arm1(const arm_msgs::msg::ArmJoint& msg) {
  estimator_->on_single_servo_wire_command({msg.id, msg.joint, msg.time}, steady_now_ns());
  ++wire_msgs_seen_;
}

void ArmFeedbackNode::on_mcu_joints(const sensor_msgs::msg::JointState& msg) {
  if (msg.position.size() < m3pro::core::kNumWireServos) {
    return;
  }
  // Convert URDF radians (5 arm joints + rlink1 gripper at index 5) into servo kinematic deg.
  m3pro::core::JointArray5 kin_deg{};
  for (std::size_t i = 0; i < m3pro::core::kNumArmJoints; ++i) {
    kin_deg[i] = msg.position[i] * m3pro::core::kRadToDeg + m3pro::core::kUrdfZeroOffsetDeg;
  }
  const auto& g = kin_->calibration().gripper;
  const double span_rad = g.urdf_rlink1_close_rad - g.urdf_rlink1_open_rad;
  const double frac = std::clamp(
      (msg.position[m3pro::core::kGripperWireIndex] - g.urdf_rlink1_open_rad) / span_rad,
      0.0, 1.0);
  estimator_->on_hardware_readback(kin_deg, g.min_deg + frac * (g.max_deg - g.min_deg), steady_now_ns());
}

void ArmFeedbackNode::on_timer() {
  // Sample FK/collision state periodically and populate pre-allocated JointState, PoseStamped, & TF.
  estimator_->snapshot(steady_now_ns(), snap_);
  safety_report_ = guard_->check_posture(*kin_, snap_.kin_deg, snap_.gripper.wire_deg);
  const rclcpp::Time stamp = now();

  std::array<double, m3pro::core::kNumUrdfJoints> all_pos{};
  m3pro::core::M3ProKinematics::fill_all_urdf_joint_positions(
      snap_.urdf_rad, snap_.gripper.urdf_rad, all_pos);
  joint_state_msg_.header.stamp = stamp;
  for (std::size_t i = 0; i < m3pro::core::kNumUrdfJoints; ++i) {
    joint_state_msg_.position[i] = all_pos[i];
    joint_state_msg_.velocity[i] =
        (i < m3pro::core::kNumArmJoints) ? (snap_.vel_deg_s[i] * m3pro::core::kDegToRad) : 0.0;
  }
  joint_states_pub_->publish(joint_state_msg_);

  const Eigen::Quaterniond q = snap_.ee_pose_base.quaternion();
  ee_pose_msg_.header.stamp = stamp;
  ee_pose_msg_.pose.position.x = snap_.ee_pose_base.pos.x();
  ee_pose_msg_.pose.position.y = snap_.ee_pose_base.pos.y();
  ee_pose_msg_.pose.position.z = snap_.ee_pose_base.pos.z();
  ee_pose_msg_.pose.orientation.x = q.x();
  ee_pose_msg_.pose.orientation.y = q.y();
  ee_pose_msg_.pose.orientation.z = q.z();
  ee_pose_msg_.pose.orientation.w = q.w();
  ee_pose_pub_->publish(ee_pose_msg_);

  gripper_msg_.data = {
      snap_.gripper.wire_deg, snap_.gripper.urdf_rad, snap_.gripper.normalized_closure,
      snap_.gripper.aperture_m, snap_.gripper.is_moving ? 1.0 : 0.0,
      snap_.gripper.object_detected_in_jaws ? 1.0 : 0.0};
  gripper_pub_->publish(gripper_msg_);

  fill_tf(snap_.cam_optical_pose_base, stamp, "base_link", "camera_color_optical_frame", tf_cam_);
  fill_tf(snap_.ee_pose_base, stamp, "base_link", "Gripping_tcp", tf_ee_);
  tf_broadcaster_->sendTransform(tf_cam_);
  tf_broadcaster_->sendTransform(tf_ee_);
}

void ArmFeedbackNode::publish_diagnostics() {
  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = now();
  diagnostic_msgs::msg::DiagnosticStatus st;
  st.name = "m3pro_arm_feedback";
  st.level = safety_report_.safe ? diagnostic_msgs::msg::DiagnosticStatus::OK
                                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
  st.message = snap_.has_hardware_readback ? "hardware_readback_active" : "kinematic_observer";

  const auto add_kv = [&](const char* k, const std::string& v) {
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = k;
    kv.value = v;
    st.values.push_back(kv);
  };
  constexpr std::size_t kDiagFormatBufLen = 96;
  char buf[kDiagFormatBufLen];
  std::snprintf(buf, sizeof(buf), "[%.1f, %.1f, %.1f, %.1f, %.1f]", snap_.kin_deg[0],
                snap_.kin_deg[1], snap_.kin_deg[2], snap_.kin_deg[3], snap_.kin_deg[4]);
  add_kv("kin_joints_deg", buf);
  std::snprintf(buf, sizeof(buf), "%.1f deg (%.1f mm)", snap_.gripper.wire_deg,
                snap_.gripper.aperture_m * m3pro::core::kMToMm);
  add_kv("gripper", buf);
  std::snprintf(buf, sizeof(buf), "%.1f mm", safety_report_.min_clearance_m * m3pro::core::kMToMm);
  add_kv("min_clearance_mm", buf);
  add_kv("collision_zone", std::string(m3pro::core::collision_zone_name(safety_report_.zone)));
  add_kv("wire_commands_observed", std::to_string(wire_msgs_seen_));
  arr.status.push_back(st);
  diag_pub_->publish(arr);
}

}  // namespace m3pro::ros
