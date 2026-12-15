#ifndef M3PRO_CORE_COLLISION_GUARD_HPP_
#define M3PRO_CORE_COLLISION_GUARD_HPP_

#include <array>
#include <cstdint>
#include <string_view>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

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

struct CollisionReport {
  bool safe{true};
  CollisionZone zone{CollisionZone::kNone};
  double min_clearance_m{1.0};
};

// Signed surface clearance (>0 means separated, <0 means penetrating) in constexpr-pure math.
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

class CollisionGuard {
 public:
  CollisionGuard() = default;

  CollisionReport check_posture(
      const M3ProKinematics& kin,
      const JointArray5& kin_deg,
      const double gripper_deg) const noexcept;

  CollisionReport check_trajectory(
      const M3ProKinematics& kin,
      const JointArray5& from_kin_deg,
      const double from_gripper_deg,
      const JointArray5& to_kin_deg,
      const double to_gripper_deg) const noexcept;
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_COLLISION_GUARD_HPP_
