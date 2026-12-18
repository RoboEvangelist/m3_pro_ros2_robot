#include "m3pro/ros/block_grasp_node.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace m3pro::ros {

/// Populate a zero-copy DepthImageView referencing the latest cached depth frame.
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

/// Validate optical/camera frame ID and XYZ/RGB offsets to build a zero-copy PointCloud2View.
bool BlockGraspNode::build_pointcloud_view(
    const sensor_msgs::msg::PointCloud2& msg, m3pro::core::PointCloud2View& view) const noexcept {
  view = m3pro::core::PointCloud2View{};
  if (!msg.header.frame_id.empty() &&
      !m3pro::core::contains_ascii_icase(msg.header.frame_id, "optical") &&
      !m3pro::core::contains_ascii_icase(msg.header.frame_id, "camera") &&
      !m3pro::core::contains_ascii_icase(msg.header.frame_id, "dcw2")) {
    return false;
  }
  const uint32_t row_step = (msg.row_step > 0U) ? msg.row_step : (msg.width * msg.point_step);
  if (msg.width == 0U || msg.height == 0U ||
      msg.data.size() < static_cast<std::size_t>(msg.height) * row_step) {
    return false;
  }
  view.data = msg.data.data();
  view.width = msg.width;
  view.height = msg.height;
  view.point_step = msg.point_step;
  view.row_step = row_step;
  view.is_bigendian = msg.is_bigendian;
  for (const auto& f : msg.fields) {
    const bool f32 = (f.datatype == sensor_msgs::msg::PointField::FLOAT32);
    if (f.name == "x" && f32) {
      view.x_offset = static_cast<int32_t>(f.offset);
    } else if (f.name == "y" && f32) {
      view.y_offset = static_cast<int32_t>(f.offset);
    } else if (f.name == "z" && f32) {
      view.z_offset = static_cast<int32_t>(f.offset);
    } else if ((f.name == "rgb" || f.name == "rgba") &&
               (f32 || f.datatype == sensor_msgs::msg::PointField::UINT32 ||
                f.datatype == sensor_msgs::msg::PointField::INT32)) {
      view.rgb_offset = static_cast<int32_t>(f.offset);
      view.has_rgb = true;
    }
  }
  return view.valid();
}

/// Select nearest cooldown-clear cluster matching XY track gate, hint, or wide safety fallback.
bool BlockGraspNode::select_best_cluster(
    const m3pro::core::FixedVec<m3pro::core::BlockMeasurement3D, m3pro::core::kMaxClusters3D>& cands,
    const uint64_t now_ns,
    m3pro::core::BlockMeasurement3D& out) const noexcept {
  const auto& cal = kin_->calibration();
  const bool track_fresh = last_tracked_meas_.valid && (now_ns >= last_tracked_meas_.stamp_ns) &&
                           ((now_ns - last_tracked_meas_.stamp_ns) < measurement_stale_ns_);
  const bool track_active =
      (supervisor_->state() != m3pro::core::GraspSupervisorState::kIdle) && track_fresh;
  double best_gated_score = 1e9;
  int best_gated_idx = -1;
  double best_free_score = 1e9;
  int best_free_idx = -1;
  double best_wide_score = 1e9;
  int best_wide_idx = -1;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    const auto& c = cands[i];
    if (!c.valid || (!track_active && supervisor_->is_target_in_cooldown(c.centroid_base, now_ns))) {
      continue;
    }
    const double min_dim = (c.length_m > 0.0) ? std::min(c.width_m, c.length_m) : c.width_m;
    double free_score = 0.0;
    if (!matches_target_hint(c, track_active, free_score)) { continue; }
    // Defer oversize clusters unless no graspable candidate matches, so safety guard reports skips.
    if (min_dim > cal.gripper.max_graspable_width_m) {
      const double jump_m = (c.centroid_base - last_tracked_meas_.centroid_base).norm();
      const double w_score = track_active ? jump_m : free_score;
      if ((!track_active || jump_m <= cal.pointcloud.track_jump_gate_m) && w_score < best_wide_score) {
        best_wide_score = w_score;
        best_wide_idx = static_cast<int>(i);
      }
      continue;
    }
    if (track_active) {
      const double jump_m = (c.centroid_base - last_tracked_meas_.centroid_base).norm();
      if (jump_m <= cal.pointcloud.track_jump_gate_m && jump_m < best_gated_score) {
        best_gated_score = jump_m;
        best_gated_idx = static_cast<int>(i);
      }
    }
    if (free_score < best_free_score) {
      best_free_score = free_score;
      best_free_idx = static_cast<int>(i);
    }
  }
  if (best_gated_idx >= 0) {
    out = cands[static_cast<std::size_t>(best_gated_idx)];
    return true;
  }
  if (!track_active && best_free_idx >= 0) {
    out = cands[static_cast<std::size_t>(best_free_idx)];
    return true;
  }
  if (best_wide_idx >= 0) {
    out = cands[static_cast<std::size_t>(best_wide_idx)];
    return true;
  }
  return false;
}

/// Process primary or fallback PointCloud2 clouds into 3D clusters and selected target pose.
void BlockGraspNode::on_pointcloud(
    const sensor_msgs::msg::PointCloud2::SharedPtr& msg, const bool is_primary) {
  const uint64_t t_start = steady_now_ns();
  if (!pc_detector_ || !msg) {
    return;
  }
  if (is_primary) {
    last_primary_pc_ns_ = t_start;
  } else if (last_primary_pc_ns_ != 0U && (t_start - last_primary_pc_ns_) < measurement_stale_ns_) {
    return;
  }
  last_pc_rx_ns_ = t_start;
  m3pro::core::PointCloud2View pc_view;
  if (!build_pointcloud_view(*msg, pc_view)) {
    return;
  }
  latest_pc_msg_ = msg;
  if (!m3pro::core::grasp_state_uses_target_search(supervisor_->state())) {
    metrics_->frames_processed.fetch_add(1, std::memory_order_relaxed);
    metrics_->record_frame_latency(steady_now_ns() - t_start); return;
  }
  estimator_->snapshot(t_start, arm_snap_);
  const bool bbox_fresh =
      has_external_bbox_ && ((t_start - external_bbox_stamp_ns_) <= measurement_stale_ns_);
  const m3pro::core::Detection2D* const roi_ptr = bbox_fresh ? &external_bbox_ : nullptr;
  const m3pro::core::ColorId query =
      (roi_ptr != nullptr)
          ? m3pro::core::ColorId::kAny
          : ((supervisor_->state() == m3pro::core::GraspSupervisorState::kIdle)
                 ? active_color_
                 : supervisor_->target_color());
  if (pc_detector_->detect_clusters(
          pc_view, color_intr_, arm_snap_, query, roi_ptr, t_start, supervisor_->trace_id(),
          pc_clusters_)) {
    m3pro::core::BlockMeasurement3D chosen{};
    if (select_best_cluster(pc_clusters_, t_start, chosen)) {
      latest_meas_ = chosen;
      last_tracked_meas_ = chosen;
      last_det_from_pc_ = true;
      if (has_target_xy_hint_ && supervisor_->state() != m3pro::core::GraspSupervisorState::kIdle) {
        target_xy_hint_ = chosen.centroid_base.head<2>();
      }
      publish_block_measurement(latest_meas_);
    }
  }
  publish_scene_clusters(pc_clusters_);
  metrics_->frames_processed.fetch_add(1, std::memory_order_relaxed);
  metrics_->record_frame_latency(steady_now_ns() - t_start);
}

/// Fallback 2D+Depth pipeline when PointCloud2 stream is absent or stale.
void BlockGraspNode::on_color_image(const sensor_msgs::msg::Image& msg) {
  const uint64_t t_start = steady_now_ns();
  if ((last_pc_rx_ns_ != 0U && (t_start - last_pc_rx_ns_) < measurement_stale_ns_) ||
      !m3pro::core::grasp_state_uses_target_search(supervisor_->state())) {
    return;
  }
  const bool is_rgb = (msg.encoding == "rgb8");
  if (!is_rgb && msg.encoding != "bgr8") {
    return;
  }
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (!detector_->configure_frame(w, h, kin_->calibration().detector).ok) {
    return;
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
      last_det_from_pc_ = false;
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
      labels = detector_->last_component_labels();
      const auto& cal = kin_->calibration();
      double best_score_m = 1e9;
      double wide_score_m = 1e9;
      m3pro::core::BlockMeasurement3D cand{};
      m3pro::core::BlockMeasurement3D cand_wide{};
      for (std::size_t i = 0; i < det_buf_.size(); ++i) {
        if (!pose_estimator_->estimate_block_pose(
                det_buf_[i], labels, w, h, depth_view, color_intr_, depth_intr_, arm_snap_,
                t_start, supervisor_->trace_id(), cand) ||
            supervisor_->is_target_in_cooldown(cand.centroid_base, t_start)) {
          continue;
        }
        const double min_dim =
            (cand.length_m > 0.0) ? std::min(cand.width_m, cand.length_m) : cand.width_m;
        const double score_m = std::hypot(
            cand.centroid_base.x() - cal.workspace.sweet_spot_x_m, cand.centroid_base.y());
        // Defer oversize clusters unless no graspable candidate matches, so safety guard reports skips.
    if (min_dim > cal.gripper.max_graspable_width_m) {
          if (score_m < wide_score_m) {
            wide_score_m = score_m;
            cand_wide = cand;
          }
          continue;
        }
        if (score_m < best_score_m) {
          best_score_m = score_m;
          latest_meas_ = cand;
        }
      }
      if (!latest_meas_.valid && cand_wide.valid) {
        latest_meas_ = cand_wide;
      }
      if (latest_meas_.valid) {
        last_det_from_pc_ = false;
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

/// Execute periodic supervisor tick, jaw verification, command watchdog, and status JSON publication.
void BlockGraspNode::on_control_tick() {
  const uint64_t t_now = steady_now_ns();
  estimator_->snapshot(t_now, arm_snap_);
  bool jaws_occupied = false;
  if (supervisor_->state() == m3pro::core::GraspSupervisorState::kVerifyJaws) {
    m3pro::core::DepthImageView depth_view; m3pro::core::PointCloud2View pc_view;
    double ratio = 0.0; uint32_t pc_pts = 0;
    if (build_depth_view(depth_view) && color_intr_.valid()) {
      jaws_occupied = pose_estimator_->verify_object_in_jaws(
          depth_view, color_intr_, depth_intr_, arm_snap_, ratio);
    } else if (latest_pc_msg_ && (t_now - last_pc_rx_ns_) < measurement_stale_ns_ &&
               build_pointcloud_view(*latest_pc_msg_, pc_view)) {
      jaws_occupied = pose_estimator_->verify_object_in_jaws_pointcloud(pc_view, arm_snap_, pc_pts);
    }
    estimator_->set_object_detected_in_jaws(jaws_occupied);
  }
  constexpr std::size_t kStatusJsonBufLen = 576;
  const m3pro::core::BlockMeasurement3D* const meas_ptr =
      (latest_meas_.valid && (t_now - latest_meas_.stamp_ns) < measurement_stale_ns_)
          ? &latest_meas_
          : nullptr;
  supervisor_->tick(t_now, arm_snap_, meas_ptr, jaws_occupied);
  (void)cmd_sink_->step_watchdog(t_now);

  if (supervisor_->state() != last_pub_state_ || supervisor_->last_error() != last_pub_err_ ||
      supervisor_->plan_seq() != last_pub_plan_seq_) {
    const auto st_name = m3pro::core::grasp_state_name(supervisor_->state());
    const auto err_name = m3pro::core::status_code_name(supervisor_->last_error());
    const auto grip_stop = m3pro::core::grip_stop_reason_name(supervisor_->grip_stop_reason());
    const auto outcome = m3pro::core::grasp_outcome_name(supervisor_->state(), supervisor_->last_error());
    const char* const det_src = has_external_bbox_ ? "roi2d" : (last_det_from_pc_ ? "pc3d" : "hsv2d");
    char buf[kStatusJsonBufLen];
    std::snprintf(
        buf, sizeof(buf),
        "{\"trace_id\":%lu,\"state\":\"%.*s\",\"error\":\"%.*s\",\"outcome\":\"%.*s\","
        "\"det_src\":\"%s\",\"conf\":%.2f,\"angle_idx\":%zu,\"dry_run\":%s,"
        "\"dist_m\":%.3f,\"target_xyz\":[%.3f,%.3f,%.3f],\"yaw_deg\":%.1f,"
        "\"grip_deg\":%.1f,\"jaw_obs_deg\":%.1f,\"load_a\":%.3f,\"grip_stop\":\"%.*s\","
        "\"vetoes\":%lu,\"plan_seq\":%lu,\"plan_us\":%.2f,\"spread_mm\":%.2f,"
        "\"angle_retries\":%d,\"approach_retries\":%d,\"place_only\":%s}",
        static_cast<unsigned long>(supervisor_->trace_id()), static_cast<int>(st_name.size()),
        st_name.data(), static_cast<int>(err_name.size()), err_name.data(),
        static_cast<int>(outcome.size()), outcome.data(), det_src,
        supervisor_->locked_target().confidence, supervisor_->active_angle_index(),
        supervisor_->dry_run() ? "true" : "false", supervisor_->locked_target().euclidean_distance_m,
        supervisor_->locked_target().centroid_base.x(), supervisor_->locked_target().centroid_base.y(),
        supervisor_->locked_target().centroid_base.z(), supervisor_->locked_target().yaw_base_rad * m3pro::core::kRadToDeg,
        supervisor_->active_grip_hold_deg(), arm_snap_.gripper.wire_deg, supervisor_->last_load_amps(),
        static_cast<int>(grip_stop.size()), grip_stop.data(),
        static_cast<unsigned long>(metrics_->safety_rejections.load()),
        static_cast<unsigned long>(supervisor_->plan_seq()), supervisor_->last_plan_us(),
        supervisor_->last_spread_mm(), supervisor_->angle_retries(),
        supervisor_->approach_retries(), supervisor_->is_place_only() ? "true" : "false");
    status_msg_.data = buf;
    status_pub_->publish(status_msg_);
    last_pub_state_ = supervisor_->state(); last_pub_err_ = supervisor_->last_error();
    last_pub_plan_seq_ = supervisor_->plan_seq();
    if (supervisor_->state() == m3pro::core::GraspSupervisorState::kSucceeded ||
        supervisor_->state() == m3pro::core::GraspSupervisorState::kFailed ||
        supervisor_->state() == m3pro::core::GraspSupervisorState::kAbandoned ||
        supervisor_->state() == m3pro::core::GraspSupervisorState::kIdle) {
      has_external_bbox_ = false;
      has_target_xy_hint_ = false;
      last_tracked_meas_.valid = false;
    }
  }
}

}  // namespace m3pro::ros
