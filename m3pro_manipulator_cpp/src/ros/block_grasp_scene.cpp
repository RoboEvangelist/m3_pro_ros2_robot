#include "m3pro/ros/block_grasp_node.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace m3pro::ros {
namespace {
constexpr std::string_view kPlacePrefix = "place_xy:";
constexpr std::string_view kPickPrefix = "pick_xy:";
constexpr int kMinXYCount = 2;
constexpr int kMaxXYZCount = 3;
constexpr std::size_t kSceneJsonBufBytes = 2400U;
constexpr std::size_t kJsonTailReserve = 4U;

/// @brief Parse between min_vals and max_vals finite doubles from CSV text.
bool parse_csv_doubles(const char* ptr, double* out, const int min_vals, const int max_vals) noexcept {
  int count = 0;
  while (ptr != nullptr && out != nullptr && *ptr != '\0' && count < max_vals) {
    while (*ptr == ' ' || *ptr == '\t' || *ptr == ',') { ++ptr; }
    if (*ptr == '\0') { break; }
    char* end = nullptr;
    const double val = std::strtod(ptr, &end);
    if (end == ptr || !std::isfinite(val)) { break; }
    out[count++] = val;
    ptr = end;
  }
  return count >= min_vals;
}
}  // namespace

/// Parse and dispatch orchestrator survey/orchestrate, place_xy, or pick_xy runtime prompts.
bool BlockGraspNode::handle_orchestration_prompt(const std::string& data, const uint64_t now_ns) noexcept {
  const auto reset_track = [&]() noexcept {
    has_external_bbox_ = false;
    last_tracked_meas_.valid = false;
    cmd_sink_->set_estop_latched(false);
  };
  if (m3pro::core::contains_ascii_icase(data, "survey") || m3pro::core::contains_ascii_icase(data, "orchestrate")) {
    orchestrated_mode_ = true; has_target_xy_hint_ = false;
    active_color_ = m3pro::core::ColorId::kAny; reset_track();
    return true;
  }
  if (data.rfind(kPlacePrefix.data(), 0, kPlacePrefix.size()) == 0) {
    double xyz[kMaxXYZCount]{0.0, 0.0, kin_->calibration().supervisor.place_target_base_m.z()};
    if (parse_csv_doubles(data.c_str() + kPlacePrefix.size(), xyz, kMinXYCount, kMaxXYZCount)) {
      has_target_xy_hint_ = false; cmd_sink_->set_estop_latched(false);
      supervisor_->start_place_at(Eigen::Vector3d(xyz[0], xyz[1], xyz[2]), now_ns);
      return true;
    }
  }
  if (data.rfind(kPickPrefix.data(), 0, kPickPrefix.size()) == 0) {
    double xy[kMinXYCount]{0.0, 0.0};
    if (parse_csv_doubles(data.c_str() + kPickPrefix.size(), xy, kMinXYCount, kMinXYCount)) {
      orchestrated_mode_ = true; has_target_xy_hint_ = true;
      target_xy_hint_ = Eigen::Vector2d(xy[0], xy[1]);
      active_color_ = m3pro::core::color_id_from_text(data);
      reset_track(); supervisor_->start_grasp(active_color_, now_ns);
      return true;
    }
  }
  return false;
}

/// Score candidate cluster planar distance against explicit pick_xy hint or sweet spot (m).
bool BlockGraspNode::matches_target_hint(
    const m3pro::core::BlockMeasurement3D& c, const bool track_active, double& score_out) const noexcept {
  const auto& cal = kin_->calibration();
  const bool use_hint = (!track_active && has_target_xy_hint_);
  const double ref_x = use_hint ? target_xy_hint_.x() : cal.workspace.sweet_spot_x_m;
  const double ref_y = use_hint ? target_xy_hint_.y() : 0.0;
  score_out = std::hypot(c.centroid_base.x() - ref_x, c.centroid_base.y() - ref_y);
  return !use_hint || score_out <= cal.pointcloud.track_jump_gate_m;
}

/// Format detected 3D scene clusters into stack buffer and publish /m3pro/scene_clusters JSON.
void BlockGraspNode::publish_scene_clusters(
    const m3pro::core::FixedVec<m3pro::core::BlockMeasurement3D, m3pro::core::kMaxClusters3D>& cands) noexcept {
  if (!scene_clusters_pub_) { return; }
  char buf[kSceneJsonBufBytes];
  int pos = std::snprintf(buf, sizeof(buf), "{\"count\":%zu,\"clusters\":[", cands.size());
  for (std::size_t i = 0; i < cands.size() && pos > 0 && static_cast<std::size_t>(pos) < sizeof(buf); ++i) {
    const auto& m = cands[i];
    const int n = std::snprintf(
        buf + pos, sizeof(buf) - static_cast<std::size_t>(pos),
        "%s{\"x\":%.4f,\"y\":%.4f,\"z\":%.4f,\"len\":%.4f,\"wid\":%.4f,\"h\":%.4f,\"yaw\":%.4f,\"pts\":%u,\"conf\":%.2f,\"u\":%d,\"v\":%d}",
        (i > 0U) ? "," : "", m.centroid_base.x(), m.centroid_base.y(), m.centroid_base.z(),
        m.length_m, m.width_m, m.height_m, m.yaw_base_rad, m.valid_depth_points, m.confidence, m.u_px, m.v_px);
    if (n <= 0 || static_cast<std::size_t>(pos + n) >= sizeof(buf) - kJsonTailReserve) { break; }
    pos += n;
  }
  if (pos > 0 && static_cast<std::size_t>(pos) + kJsonTailReserve <= sizeof(buf)) {
    std::snprintf(buf + pos, sizeof(buf) - static_cast<std::size_t>(pos), "]}");
    scene_clusters_msg_.data = buf; scene_clusters_pub_->publish(scene_clusters_msg_);
  }
}
}  // namespace m3pro::ros
