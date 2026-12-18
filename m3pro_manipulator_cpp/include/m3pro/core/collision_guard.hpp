#ifndef M3PRO_CORE_COLLISION_GUARD_HPP_
#define M3PRO_CORE_COLLISION_GUARD_HPP_

#include <array>
#include <cstdint>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

/**
 *  Identified keep-out zone or limit boundary violated during posture/trajectory checks.
 */
enum class CollisionZone : uint8_t {
  kNone = 0,
  kJointLimit,
  kFloor,
  kRearScreen,
  kChassisLowerWheels,
  kChassisMidCamera,
  kChassisUpperDeck,
  kFrontRightLidar,
  kRearLeftLidar,
};

/**
 *  Convert a CollisionZone enum value to its uppercase diagnostic zone string.
 *  @param  zone  Collision zone classification.
 *  @return Null-terminated string_view naming the violated boundary.
 */
constexpr std::string_view collision_zone_name(const CollisionZone zone) noexcept {
  switch (zone) {
    case CollisionZone::kNone:
      return "NONE";
    case CollisionZone::kJointLimit:
      return "JOINT_LIMIT";
    case CollisionZone::kFloor:
      return "FLOOR";
    case CollisionZone::kRearScreen:
      return "REAR_SCREEN";
    case CollisionZone::kChassisLowerWheels:
      return "CHASSIS_LOWER_WHEELS";
    case CollisionZone::kChassisMidCamera:
      return "CHASSIS_MID_CAMERA";
    case CollisionZone::kChassisUpperDeck:
      return "CHASSIS_UPPER_DECK";
    case CollisionZone::kFrontRightLidar:
      return "FRONT_RIGHT_LIDAR";
    case CollisionZone::kRearLeftLidar:
      return "REAR_LEFT_LIDAR";
  }
  return "UNKNOWN";
}

/**
 *  Collision check summary containing pass/fail verdict, worst zone, and signed clearance (m).
 */
struct CollisionReport {
  // True when all checked links and interpolated trajectory steps respect safety bounds.
  bool safe{true};
  // Most restrictive or violated keep-out zone encountered.
  CollisionZone zone{CollisionZone::kNone};
  // Minimum signed clearance margin across checked spheres and floor gates (m).
  double min_clearance_m{1.0};
};

/**
 *  Compute signed squared distance between a link bounding sphere and an axis-aligned box.
 *  Positive values indicate separation; negative values indicate penetration.
 *  @param  px      Sphere center X in base_link (m).
 *  @param  py      Sphere center Y in base_link (m).
 *  @param  pz      Sphere center Z in base_link (m).
 *  @param  radius  Link bounding sphere radius (m).
 *  @param  box     Keep-out axis-aligned bounding box in base_link (m).
 *  @return (dist_to_box^2 - radius^2) in m^2.
 */
constexpr double sphere_aabb_clearance_sq_signed(
    const double px,
    const double py,
    const double pz,
    const double radius,
    const Aabb3D& box) noexcept {
  const double cx = (px < box.min_pt[0]) ? box.min_pt[0]
                                        : ((px > box.max_pt[0]) ? box.max_pt[0] : px);
  const double cy = (py < box.min_pt[1]) ? box.min_pt[1]
                                        : ((py > box.max_pt[1]) ? box.max_pt[1] : py);
  const double cz = (pz < box.min_pt[2]) ? box.min_pt[2]
                                        : ((pz > box.max_pt[2]) ? box.max_pt[2] : pz);
  const double dx = px - cx;
  const double dy = py - cy;
  const double dz = pz - cz;
  return (dx * dx + dy * dy + dz * dz) - (radius * radius);
}

/**
 *  Zero-allocation self-collision and floor-clearance verifier across arm links,
 *  DaBai DCW2 camera, LiDAR sensors, chassis, and rear display screen.
 */
class CollisionGuard {
 public:
  /** Construct stateless CollisionGuard reading geometric keep-outs from M3ProKinematics. */
  CollisionGuard() = default;

  /**
   *  Verify single static arm + gripper posture against joint limits, floor Z, and body AABBs.
   *  @param  kin          Initialized M3ProKinematics model with safety envelope calibration.
   *  @param  kin_deg      Candidate arm joint angles [j1..j5] (deg).
   *  @param  gripper_deg  Candidate gripper wire angle (deg).
   *  @return CollisionReport indicating safety status and worst clearance (m).
   */
  CollisionReport check_posture(
      const M3ProKinematics& kin,
      const JointArray5& kin_deg,
      const double gripper_deg) const noexcept;

  /**
   *  Verify swept linear joint-space trajectory between two postures using configured sub-steps.
   *  @param  kin               Initialized M3ProKinematics model.
   *  @param  from_kin_deg      Starting arm joint angles [j1..j5] (deg).
   *  @param  from_gripper_deg  Starting gripper wire angle (deg).
   *  @param  to_kin_deg        Target arm joint angles [j1..j5] (deg).
   *  @param  to_gripper_deg    Target gripper wire angle (deg).
   *  @return Worst-case CollisionReport across all interpolated trajectory steps.
   */
  CollisionReport check_trajectory(
      const M3ProKinematics& kin,
      const JointArray5& from_kin_deg,
      const double from_gripper_deg,
      const JointArray5& to_kin_deg,
      const double to_gripper_deg) const noexcept;
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_COLLISION_GUARD_HPP_
