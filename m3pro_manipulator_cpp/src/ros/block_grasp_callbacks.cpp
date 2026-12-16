#include "m3pro/ros/block_grasp_node.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace m3pro::ros {

bool BlockGraspNode::build_depth_view(m3pro::core::DepthImageView& view) const noexcept {
  if (!latest_depth_msg_) {
    return false;
  }
  view.data = latest_depth_msg_->data.data();
  view.width = static_cast<int>(latest_depth_msg_->width);
  view.height = static_cast<int>(latest_depth_msg_->height);
  view.step_bytes = static_cast<int>(latest_depth_msg_->step);
  if (latest_depth_msg_->encoding == "16UC1") {
    view.encoding = m3pro::core::DepthEncoding::k16UC1;
    return true;
  }
  if (latest_depth_msg_->encoding == "32FC1") {
    view.encoding = m3pro::core::DepthEncoding::k32FC1;
    return true;
  }
  return false;
}

void BlockGraspNode::on_color_image(const sensor_msgs::msg::Image& msg) {
  const uint64_t t_start = steady_now_ns();
  const bool is_rgb = (msg.encoding == "rgb8");
  if (!is_rgb && msg.encoding != "bgr8") {
    return;
  }
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (auto* const hsv = dynamic_cast<m3pro::core::ZeroAllocHsvDetector*>(detector_.get())) {
    if (!hsv->configured() || hsv->configured_width() != w || hsv->configured_height() != h) {
      if (!hsv->configure(w, h, kin_->calibration().detector).ok) {
        return;
      }
    }
  }
  m3pro::core::DepthImageView depth_view;
  if (!build_depth_view(depth_view) || !color_intr_.valid()) {
    return;
  }
  estimator_->snapshot(t_start, arm_snap_);

  latest_meas_.valid = false;
  std::span<const uint16_t> labels{};
  if (has_external_bbox_) {
    if (pose_estimator_->estimate_block_pose(
            external_bbox_, labels, w, h, depth_view, color_intr_, depth_intr_, arm_snap_,
            t_start, supervisor_->trace_id(), latest_meas_)) {
      publish_block_measurement(latest_meas_);
    }
  } else {
    const m3pro::core::ColorId query =
        (supervisor_->state() == m3pro::core::GraspSupervisorState::kIdle)
            ? active_color_
            : supervisor_->target_color();
    if (detector_->detect(
            std::span<const uint8_t>(msg.data.data(), msg.data.size()), w, h,
            static_cast<int>(msg.step), query, det_buf_, is_rgb)) {
      if (const auto* const hsv =
              dynamic_cast<const m3pro::core::ZeroAllocHsvDetector*>(detector_.get())) {
        labels = hsv->last_component_labels();
      }
      const auto& cal = kin_->calibration();
      double best_score_m = 1e9;
      m3pro::core::BlockMeasurement3D cand{};
      for (std::size_t i = 0; i < det_buf_.size(); ++i) {
        if (!pose_estimator_->estimate_block_pose(
                det_buf_[i], labels, w, h, depth_view, color_intr_, depth_intr_, arm_snap_,
                t_start, supervisor_->trace_id(), cand)) {
          continue;
        }
        if (cand.width_m > cal.gripper.max_aperture_m) {
          continue;
        }
        const double score_m = std::hypot(
            cand.centroid_base.x() - cal.workspace.sweet_spot_x_m, cand.centroid_base.y());
        if (score_m < best_score_m) {
          best_score_m = score_m;
          latest_meas_ = cand;
        }
      }
      if (latest_meas_.valid) {
        publish_block_measurement(latest_meas_);
      }
    }
  }
  metrics_->frames_processed.fetch_add(1, std::memory_order_relaxed);
  metrics_->record_frame_latency(steady_now_ns() - t_start);
}

void BlockGraspNode::publish_block_measurement(const m3pro::core::BlockMeasurement3D& m) {
  block_pose_msg_.header.stamp = now();
  block_pose_msg_.pose.position.x = m.centroid_base.x();
  block_pose_msg_.pose.position.y = m.centroid_base.y();
  block_pose_msg_.pose.position.z = m.centroid_base.z();
  const double half_yaw = 0.5 * m.yaw_base_rad;
  block_pose_msg_.pose.orientation.z = std::sin(half_yaw);
  block_pose_msg_.pose.orientation.w = std::cos(half_yaw);
  block_pose_pub_->publish(block_pose_msg_);
  dist_msg_.data = m.euclidean_distance_m;
  block_dist_pub_->publish(dist_msg_);
}

void BlockGraspNode::on_control_tick() {
  const uint64_t t_now = steady_now_ns();
  estimator_->snapshot(t_now, arm_snap_);
  bool jaws_occupied = false;
  if (supervisor_->state() == m3pro::core::GraspSupervisorState::kVerifyJaws) {
    m3pro::core::DepthImageView depth_view;
    double ratio = 0.0;
    if (build_depth_view(depth_view) && color_intr_.valid()) {
      jaws_occupied = pose_estimator_->verify_object_in_jaws(
          depth_view, color_intr_, depth_intr_, arm_snap_, ratio);
    }
    estimator_->set_object_detected_in_jaws(jaws_occupied);
  }
  constexpr std::size_t kStatusJsonBufLen = 256;
  const auto prev_state = supervisor_->state();
  const m3pro::core::BlockMeasurement3D* const meas_ptr =
      (latest_meas_.valid && (t_now - latest_meas_.stamp_ns) < measurement_stale_ns_)
          ? &latest_meas_
          : nullptr;
  supervisor_->tick(t_now, arm_snap_, meas_ptr, jaws_occupied);

  if (supervisor_->state() != prev_state) {
    const auto st_name = m3pro::core::grasp_state_name(supervisor_->state());
    const auto err_name = m3pro::core::status_code_name(supervisor_->last_error());
    char buf[kStatusJsonBufLen];
    std::snprintf(
        buf, sizeof(buf),
        "{\"trace_id\":%lu,\"state\":\"%.*s\",\"error\":\"%.*s\",\"dry_run\":%s,"
        "\"dist_m\":%.3f,\"target_xyz\":[%.3f,%.3f,%.3f],\"yaw_deg\":%.1f,"
        "\"grip_deg\":%.1f,\"load_a\":%.3f}",
        static_cast<unsigned long>(supervisor_->trace_id()), static_cast<int>(st_name.size()),
        st_name.data(), static_cast<int>(err_name.size()), err_name.data(),
        supervisor_->dry_run() ? "true" : "false", supervisor_->locked_target().euclidean_distance_m,
        supervisor_->locked_target().centroid_base.x(),
        supervisor_->locked_target().centroid_base.y(),
        supervisor_->locked_target().centroid_base.z(),
        supervisor_->locked_target().yaw_base_rad * m3pro::core::kRadToDeg,
        supervisor_->active_grip_hold_deg(), supervisor_->last_load_amps());
    status_msg_.data = buf;
    status_pub_->publish(status_msg_);
    if (supervisor_->state() == m3pro::core::GraspSupervisorState::kSucceeded ||
        supervisor_->state() == m3pro::core::GraspSupervisorState::kFailed ||
        supervisor_->state() == m3pro::core::GraspSupervisorState::kIdle) {
      has_external_bbox_ = false;
    }
  }
}

void BlockGraspNode::publish_diagnostics() {
  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = now();
  diagnostic_msgs::msg::DiagnosticStatus st;
  st.name = "m3pro_block_grasp";
  st.level = (supervisor_->state() == m3pro::core::GraspSupervisorState::kFailed)
                 ? diagnostic_msgs::msg::DiagnosticStatus::WARN
                 : diagnostic_msgs::msg::DiagnosticStatus::OK;
  st.message = std::string(m3pro::core::grasp_state_name(supervisor_->state()));
  const auto add_kv = [&](const char* k, const std::string& v) {
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = k;
    kv.value = v;
    st.values.push_back(kv);
  };
  add_kv("frames_processed", std::to_string(metrics_->frames_processed.load()));
  add_kv("detections_valid", std::to_string(metrics_->detections_valid.load()));
  add_kv("ik_queries", std::to_string(metrics_->ik_queries.load()));
  add_kv("ik_successes", std::to_string(metrics_->ik_successes.load()));
  add_kv("safety_rejections", std::to_string(metrics_->safety_rejections.load()));
  add_kv("compliant_load_stops", std::to_string(metrics_->compliant_load_stops.load()));
  add_kv("trace_events", std::to_string(tracer_->total_recorded()));
  arr.status.push_back(st);
  diag_pub_->publish(arr);
}

}  // namespace m3pro::ros
