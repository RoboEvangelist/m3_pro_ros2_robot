#include "m3pro/core/collision_guard.hpp"

#include <algorithm>
#include <cmath>

namespace m3pro::core {

namespace {

struct GuardSphere {
  Eigen::Vector3d center;
  double radius;
  double floor_min_z;
  bool exempt_upper_deck;
};

struct BoxEntry {
  CollisionZone zone;
  const Aabb3D* box;
};

CollisionReport record_clearance(const double clr, CollisionReport& cur) noexcept {
  if (clr < cur.min_clearance_m) {
    cur.min_clearance_m = clr;
  }
  return cur;
}

}  // namespace

CollisionReport CollisionGuard::check_posture(
    const M3ProKinematics& kin,
    const JointArray5& kin_deg,
    const double gripper_deg) const noexcept {
  constexpr double kJointLimitEpsDeg = 1e-4;
  constexpr std::size_t kNumGuardSpheres = 8;
  constexpr std::size_t kNumKeepoutBoxes = 6;
  constexpr double kGripperBodyBaseRadiusM = 0.024;
  constexpr double kGripperBodyApertureScale = 0.12;
  constexpr double kGripperTcpBaseRadiusM = 0.015;
  constexpr double kGripperTcpApertureScale = 0.10;
  CollisionReport report;
  if (!kin.initialized()) {
    return CollisionReport{false, CollisionZone::kJointLimit, 0.0};
  }
  const CalibrationConfig& cal = kin.calibration();
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    if (!std::isfinite(kin_deg[i]) || kin_deg[i] < cal.arm.kin_min_deg[i] - kJointLimitEpsDeg ||
        kin_deg[i] > cal.arm.kin_max_deg[i] + kJointLimitEpsDeg) {
      return CollisionReport{false, CollisionZone::kJointLimit, 0.0};
    }
  }
  if (!std::isfinite(gripper_deg) || gripper_deg < cal.gripper.min_deg - kJointLimitEpsDeg ||
      gripper_deg > cal.gripper.max_deg + kJointLimitEpsDeg) {
    return CollisionReport{false, CollisionZone::kJointLimit, 0.0};
  }

  ArmFkResult fk;
  const JointArray5 urdf_rad = kin_deg_to_urdf_rad(kin_deg);
  kin.forward_kinematics(urdf_rad, fk);

  const GripperFeedback gfb = kin.gripper_deg_to_feedback(gripper_deg, false, false);
  const double ap = gfb.aperture_m;
  const SafetyEnvelopeParams& s = cal.safety;

  // Approximate arm, camera, and jaw links with bounding spheres; open jaws widen radii.
  // Elbow link3 origin sits directly above the upper-deck mount plate, so it is exempt there.
  const std::array<GuardSphere, kNumGuardSpheres> spheres{{
      {fk.link_poses_base[2].pos, s.link_sphere_radius_m, s.floor_link_min_z_m, true},
      {0.5 * (fk.link_poses_base[2].pos + fk.link_poses_base[3].pos), s.link_sphere_radius_m,
       s.floor_link_min_z_m, false},
      {fk.link_poses_base[3].pos, s.wrist4_sphere_radius_m, s.floor_link_min_z_m, false},
      {0.5 * (fk.link_poses_base[3].pos + fk.link_poses_base[4].pos), s.wrist4_sphere_radius_m,
       s.floor_link_min_z_m, false},
      {fk.dcw2_link_base.pos, s.dcw2_sphere_radius_m, s.floor_dcw2_min_z_m, false},
      {fk.link_poses_base[4].pos, s.wrist5_sphere_radius_m, s.floor_wrist5_min_z_m, false},
      {0.5 * (fk.link_poses_base[4].pos + fk.gripping_base.pos),
       kGripperBodyBaseRadiusM + kGripperBodyApertureScale * ap,
       s.floor_gripper_body_min_z_m, false},
      {fk.gripping_base.pos, kGripperTcpBaseRadiusM + kGripperTcpApertureScale * ap,
       s.floor_gripper_tcp_min_z_m, false},
  }};

  const std::array<BoxEntry, kNumKeepoutBoxes> boxes{{
      {CollisionZone::kRearScreen, &s.rear_screen_guard},
      {CollisionZone::kChassisLowerWheels, &s.chassis_lower_wheels_guard},
      {CollisionZone::kChassisMidCamera, &s.chassis_mid_camera_guard},
      {CollisionZone::kChassisUpperDeck, &s.chassis_upper_deck_guard},
      {CollisionZone::kFrontRightLidar, &s.front_right_lidar_guard},
      {CollisionZone::kRearLeftLidar, &s.rear_left_lidar_guard},
  }};

  // Check all bounding spheres against minimum floor Z and six robot body keep-out AABBs.
  for (const auto& sp : spheres) {
    const double floor_clr = sp.center.z() - sp.floor_min_z;
    record_clearance(floor_clr, report);
    if (floor_clr < 0.0) {
      return CollisionReport{false, CollisionZone::kFloor, floor_clr};
    }
    for (const auto& bx : boxes) {
      if (sp.exempt_upper_deck && bx.zone == CollisionZone::kChassisUpperDeck) {
        continue;
      }
      const double sq_clr = sphere_aabb_clearance_sq_signed(
          sp.center.x(), sp.center.y(), sp.center.z(), sp.radius, *bx.box);
      const double dist_to_surf = std::sqrt(std::max(0.0, sq_clr + sp.radius * sp.radius)) -
                                  sp.radius;
      record_clearance(dist_to_surf, report);
      if (sq_clr < 0.0) {
        return CollisionReport{false, bx.zone, dist_to_surf};
      }
    }
  }
  return report;
}

CollisionReport CollisionGuard::check_trajectory(
    const M3ProKinematics& kin,
    const JointArray5& from_kin_deg,
    const double from_gripper_deg,
    const JointArray5& to_kin_deg,
    const double to_gripper_deg) const noexcept {
  if (!kin.initialized()) {
    return CollisionReport{false, CollisionZone::kJointLimit, 0.0};
  }
  constexpr double kInitialMaxClearanceM = 10.0;
  const int steps = std::max(1, kin.calibration().safety.trajectory_interp_steps);
  double min_clr = kInitialMaxClearanceM;
  // Uniformly sample joint-space straight line including endpoints to guard swept motion.
  for (int i = 0; i <= steps; ++i) {
    const double alpha = static_cast<double>(i) / static_cast<double>(steps);
    JointArray5 q_interp{};
    for (std::size_t j = 0; j < kNumArmJoints; ++j) {
      q_interp[j] = from_kin_deg[j] + alpha * (to_kin_deg[j] - from_kin_deg[j]);
    }
    const double g_interp = from_gripper_deg + alpha * (to_gripper_deg - from_gripper_deg);
    const CollisionReport r = check_posture(kin, q_interp, g_interp);
    if (!r.safe) {
      return r;
    }
    min_clr = std::min(min_clr, r.min_clearance_m);
  }
  return CollisionReport{true, CollisionZone::kNone, min_clr};
}

}  // namespace m3pro::core
