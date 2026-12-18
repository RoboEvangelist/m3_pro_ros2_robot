#ifndef M3PRO_ROS_BLOCK_GRASP_NODE_HPP_
#define M3PRO_ROS_BLOCK_GRASP_NODE_HPP_

#include <arm_msgs/msg/arm_joint.hpp>
#include <arm_msgs/msg/arm_joints.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/int16_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_interfaces.hpp"
#include "m3pro/ros/ros_command_sink.hpp"

namespace m3pro::ros {

/**
 *  ROS 2 node connecting RGB-D / PointCloud2 perception, swappable detector ports,
 *  collision-checked IK planning, compliant grasping, and diagnostic reporting.
 */
class BlockGraspNode final : public rclcpp::Node {
 public:
  /**
   *  Construct BlockGraspNode with optional dependency injection for 2D/3D perception ports.
   *  @param  options         ROS 2 node options and parameter overrides.
   *  @param  detector        Optional custom 2D detector (defaults to PerceptionFactory).
   *  @param  pc_detector     Optional custom 3D pointcloud detector (defaults to PerceptionFactory).
   *  @param  pose_estimator  Optional custom 2.5D depth pose estimator (defaults to PerceptionFactory).
   */
  explicit BlockGraspNode(
      const rclcpp::NodeOptions& options = rclcpp::NodeOptions(),
      std::unique_ptr<m3pro::core::IBlockDetector2D> detector = nullptr,
      std::unique_ptr<m3pro::core::IPointCloudDetector3D> pc_detector = nullptr,
      std::unique_ptr<m3pro::core::IDepthPoseEstimator3D> pose_estimator = nullptr);

  /// Return current finite state of the GraspSupervisor state machine.
  m3pro::core::GraspSupervisorState supervisor_state() const noexcept {
    return supervisor_->state();
  }
  /// Return atomic pipeline latency and safety counters.
  const m3pro::core::PipelineMetrics& metrics() const noexcept { return *metrics_; }
  /// Return the latest valid 3D target measurement selected in base_link frame.
  const m3pro::core::BlockMeasurement3D& latest_measurement() const noexcept {
    return latest_meas_;
  }
  /// Return active 2D block detector port implementation.
  const m3pro::core::IBlockDetector2D& detector() const noexcept { return *detector_; }
  /// Return active 3D pointcloud cluster detector port implementation.
  const m3pro::core::IPointCloudDetector3D& pointcloud_detector() const noexcept {
    return *pc_detector_;
  }
  /// Return authoritative command sink enforcing safety and single-owner rules.
  RosCommandSink& command_sink() noexcept { return *cmd_sink_; }
  /** Synchronously execute one control tick and emit diagnostics (primarily for unit tests). */
  void trigger_control_tick_now() {
    on_control_tick();
    publish_diagnostics();
  }

 private:
  /** Cache pinhole intrinsics from color CameraInfo messages. */
  void on_color_info(const sensor_msgs::msg::CameraInfo& msg);
  /** Cache pinhole intrinsics from unaligned depth CameraInfo messages. */
  void on_depth_info(const sensor_msgs::msg::CameraInfo& msg);
  /** Observe 6-servo wire commands and latch E-stop on external ownership conflict. */
  void on_arm6(const arm_msgs::msg::ArmJoints& msg);
  /** Observe single-servo wire commands and latch E-stop on external ownership conflict. */
  void on_arm1(const arm_msgs::msg::ArmJoint& msg);
  /** Monitor external /cmd_vel commands during autonomous actuation for conflict E-stop. */
  void on_cmd_vel(const geometry_msgs::msg::Twist& msg);
  /** Abort supervisor and latch E-stop on single-owner command conflict. */
  void handle_command_conflict(uint64_t now_ns);
  /** Dispatch natural-language or orchestrated pick/place/survey/abort prompts. */
  void on_prompt(const std_msgs::msg::String& msg);
  /** Cache external 2D ROI bounding boxes [x1, y1, x2, y2] and optionally auto-start grasp. */
  void on_corner_xy(const std_msgs::msg::Int16MultiArray& msg);
  /** Wrap latest cached ROS Depth Image into a zero-copy DepthImageView. */
  bool build_depth_view(m3pro::core::DepthImageView& view) const noexcept;
  /** Validate and wrap incoming PointCloud2 message into a zero-copy PointCloud2View. */
  bool build_pointcloud_view(
      const sensor_msgs::msg::PointCloud2& msg, m3pro::core::PointCloud2View& view) const noexcept;
  /** Select the optimal cluster matching spatial cooldown, width limit, and XY tracking gate. */
  bool select_best_cluster(
      const m3pro::core::FixedVec<m3pro::core::BlockMeasurement3D, m3pro::core::kMaxClusters3D>& cands,
      uint64_t now_ns,
      m3pro::core::BlockMeasurement3D& out) const noexcept;
  /** Score cluster proximity against external pick_xy hint or nominal sweet spot. */
  bool matches_target_hint(
      const m3pro::core::BlockMeasurement3D& c, bool track_active, double& score_out) const noexcept;
  /** Parse and dispatch orchestrator survey, pick_xy, or place_xy commands. */
  bool handle_orchestration_prompt(const std::string& data, uint64_t now_ns) noexcept;
  /** Publish fixed-buffer JSON summary of detected 3D clusters to /m3pro/scene_clusters. */
  void publish_scene_clusters(
      const m3pro::core::FixedVec<m3pro::core::BlockMeasurement3D, m3pro::core::kMaxClusters3D>& cands) noexcept;
  /** Process primary or fallback PointCloud2 scans through zero-alloc 3D clustering. */
  void on_pointcloud(const sensor_msgs::msg::PointCloud2::SharedPtr& msg, bool is_primary);
  /** Fallback 2D+Depth processing path when no fresh PointCloud2 scan is active. */
  void on_color_image(const sensor_msgs::msg::Image& msg);
  /** Publish PoseStamped and scalar Euclidean range for the tracked target. */
  void publish_block_measurement(const m3pro::core::BlockMeasurement3D& m);
  /** Periodic control loop driving state machine transitions and status publication. */
  void on_control_tick();
  /** Publish structured ROS DiagnosticArray with backend names, latencies, and ring trace. */
  void publish_diagnostics();

  // Core kinematic, safety, estimation, observability, and command sink subsystems.
  std::shared_ptr<m3pro::core::M3ProKinematics> kin_{};
  std::shared_ptr<const m3pro::core::CollisionGuard> guard_{};
  std::shared_ptr<m3pro::core::GraspIkSolver> ik_solver_{};
  std::shared_ptr<m3pro::core::ArmStateEstimator> estimator_{};
  std::shared_ptr<m3pro::core::RingBufferTracer<m3pro::core::kDefaultTraceCapacity>> tracer_{};
  std::shared_ptr<m3pro::core::PipelineMetrics> metrics_{};
  std::shared_ptr<RosCommandSink> cmd_sink_{};

  // Swappable perception ports and grasp state-machine supervisor.
  std::unique_ptr<m3pro::core::IBlockDetector2D> detector_{};
  std::unique_ptr<m3pro::core::IDepthPoseEstimator3D> pose_estimator_{};
  std::unique_ptr<m3pro::core::IPointCloudDetector3D> pc_detector_{};
  std::unique_ptr<m3pro::core::GraspSupervisor> supervisor_{};

  // Cached intrinsics, arm snapshot, detection buffers, and target tracking state.
  m3pro::core::CameraIntrinsics color_intr_{};
  m3pro::core::CameraIntrinsics depth_intr_{};
  m3pro::core::ArmConfigurationSnapshot arm_snap_{};
  m3pro::core::FixedVec<m3pro::core::Detection2D, 16> det_buf_{};
  m3pro::core::FixedVec<m3pro::core::BlockMeasurement3D, m3pro::core::kMaxClusters3D> pc_clusters_{};
  m3pro::core::BlockMeasurement3D latest_meas_{};
  m3pro::core::BlockMeasurement3D last_tracked_meas_{};
  m3pro::core::ColorId active_color_{m3pro::core::ColorId::kAny};
  m3pro::core::GraspSupervisorState last_pub_state_{m3pro::core::GraspSupervisorState::kIdle};
  m3pro::core::StatusCode last_pub_err_{m3pro::core::StatusCode::kOk};
  uint64_t last_pub_plan_seq_{0};
  bool enforce_single_owner_{true};
  bool has_external_bbox_{false};
  bool allow_corner_autostart_{true};
  bool orchestrated_mode_{false};
  bool has_target_xy_hint_{false};
  bool has_fast_rail_{false};
  bool used_battery_fallback_{false};
  bool last_det_from_pc_{false};
  Eigen::Vector2d target_xy_hint_{Eigen::Vector2d::Zero()};
  std::string arm6_topic_{};
  std::string cmd_vel_topic_{};
  double latest_soc_a_{0.0};
  uint64_t measurement_stale_ns_{0};
  uint64_t last_primary_pc_ns_{0};
  uint64_t last_pc_rx_ns_{0};
  uint64_t external_bbox_stamp_ns_{0};
  m3pro::core::Detection2D external_bbox_{};
  sensor_msgs::msg::Image::SharedPtr latest_depth_msg_{};
  sensor_msgs::msg::PointCloud2::SharedPtr latest_pc_msg_{};

  // Pre-allocated outbound ROS messages and communication handles.
  geometry_msgs::msg::PoseStamped block_pose_msg_{};
  std_msgs::msg::Float64 dist_msg_{};
  std_msgs::msg::String status_msg_{};
  std_msgs::msg::String scene_clusters_msg_{};

  rclcpp::Publisher<arm_msgs::msg::ArmJoints>::SharedPtr arm6_pub_{};
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_{};
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr block_pose_pub_{};
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr block_dist_pub_{};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_{};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr scene_clusters_pub_{};
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_{};

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr color_info_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr depth_info_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr pc_sub_{};
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr pc_fallback_sub_{};
  rclcpp::Subscription<arm_msgs::msg::ArmJoints>::SharedPtr arm6_sub_{};
  rclcpp::Subscription<arm_msgs::msg::ArmJoint>::SharedPtr arm1_sub_{};
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_sub_{};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr prompt_sub_{};
  rclcpp::Subscription<std_msgs::msg::Int16MultiArray>::SharedPtr corner_sub_{};
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr grip_load_sub_{};
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr rail_volt_sub_{};
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr soc_curr_sub_{};
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr battery_sub_{};

  rclcpp::TimerBase::SharedPtr control_timer_{};
  rclcpp::TimerBase::SharedPtr diag_timer_{};
};

}  // namespace m3pro::ros

#endif  // M3PRO_ROS_BLOCK_GRASP_NODE_HPP_
