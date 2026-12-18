#include "m3pro/ros/block_grasp_node.hpp"

#include <array>
#include <cstdio>
#include <string>

namespace m3pro::ros {

/// Aggregate and publish structured ROS DiagnosticArray (backends, counters, latencies, trace).
void BlockGraspNode::publish_diagnostics() {
  using DS = diagnostic_msgs::msg::DiagnosticStatus;
  const uint64_t t_now = steady_now_ns();
  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = now();
  DS st;
  st.name = "m3pro_block_grasp";
  const auto cur_st = supervisor_->state();
  st.level = cmd_sink_->estop_latched()
                 ? DS::ERROR
                 : ((cur_st == m3pro::core::GraspSupervisorState::kFailed ||
                     cur_st == m3pro::core::GraspSupervisorState::kAbandoned) ? DS::WARN : DS::OK);
  st.message = std::string(m3pro::core::grasp_state_name(cur_st));
  const auto add_kv = [&](const char* k, const std::string& v) {
    diagnostic_msgs::msg::KeyValue kv; kv.key = k; kv.value = v; st.values.push_back(kv);
  };
  add_kv("detector_2d_backend", std::string(detector_->backend_name()));
  add_kv("pointcloud_3d_backend", std::string(pc_detector_->backend_name()));
  add_kv("frames_processed", std::to_string(metrics_->frames_processed.load()));
  add_kv("detections_valid", std::to_string(metrics_->detections_valid.load()));
  add_kv("ik_queries", std::to_string(metrics_->ik_queries.load()));
  add_kv("ik_successes", std::to_string(metrics_->ik_successes.load()));
  add_kv("safety_rejections", std::to_string(metrics_->safety_rejections.load()));
  add_kv("compliant_load_stops", std::to_string(metrics_->compliant_load_stops.load()));
  add_kv("command_conflicts", std::to_string(metrics_->command_conflicts.load()));
  add_kv("watchdog_stops", std::to_string(metrics_->watchdog_stops.load()));
  add_kv("estop_latched", cmd_sink_->estop_latched() ? "true" : "false");
  add_kv("arm6_publishers", std::to_string(count_publishers(arm6_topic_)));
  add_kv("cmd_vel_publishers", std::to_string(count_publishers(cmd_vel_topic_)));
  add_kv("last_frame_latency_us", std::to_string(metrics_->last_frame_latency_ns.load() / 1000ULL));
  add_kv("max_frame_latency_us", std::to_string(metrics_->max_frame_latency_ns.load() / 1000ULL));
  const auto t_st = supervisor_->grip_telemetry_status(t_now);
  const std::string_view src_nm =
      (t_st.source == m3pro::core::GripTelemetrySource::kRailSag && used_battery_fallback_)
          ? std::string_view("battery_fallback") : m3pro::core::grip_telemetry_source_name(t_st.source);
  add_kv("grip_telemetry_source", std::string(src_nm));
  add_kv("grip_telemetry_age_ms", std::to_string(t_st.age_ms));
  add_kv("grip_telemetry_fresh", t_st.fresh ? "true" : "false");
  add_kv("trace_events", std::to_string(tracer_->total_recorded()));
  // Format recent ring-buffer TraceEvents into compact semicolon-delimited diagnostic string.
  std::array<m3pro::core::TraceEvent, 5> ev{}; const std::size_t n = tracer_->copy_recent(ev);
  std::string tr;
  for (std::size_t i = 0; i < n; ++i) {
    const auto sn = m3pro::core::stage_id_name(ev[i].stage), en = m3pro::core::status_code_name(ev[i].status);
    char b[96];
    std::snprintf(b, sizeof(b), "%s#%lu.%u:%.*s:%.*s", (i > 0U) ? ";" : "",
                  static_cast<unsigned long>(ev[i].trace_id), ev[i].seq,
                  static_cast<int>(sn.size()), sn.data(), static_cast<int>(en.size()), en.data());
    tr += b;
  }
  add_kv("recent_trace", tr); arr.status.push_back(st); diag_pub_->publish(arr);
}

}  // namespace m3pro::ros
