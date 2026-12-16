#ifndef M3PRO_CORE_IK_SOLVER_HPP_
#define M3PRO_CORE_IK_SOLVER_HPP_

#include <Eigen/Core>
#include <cstddef>
#include <memory>

#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

struct GraspIkOptions {
  bool use_fixed_pitch{false};
  double fixed_pitch_rad{1.3962634};
  double pos_tol_m{0.0015};
  double pitch_tol_rad{0.05};
  bool enforce_safety_guard{true};
};

struct GraspIkSolution {
  bool valid{false};
  JointArray5 urdf_rad{};
  JointArray5 kin_deg{};
  double solved_pitch_rad{0.0};
  double pos_error_m{0.0};
  double jaw_ortho_error_rad{0.0};
  SE3Pose achieved_ee_pose{};
};

class GraspIkSolver {
 public:
  GraspIkSolver() = default;

  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<const CollisionGuard> guard) noexcept;

  bool solve_grasp_ik(
      const Eigen::Vector3d& target_base,
      const double object_yaw_base_rad,
      const GraspIkOptions& opts,
      GraspIkSolution& out) const noexcept;

  bool plan_safe_grasp(
      const JointArray5& current_kin_deg,
      const Eigen::Vector3d& target_base,
      const double object_yaw_base_rad,
      const double open_gripper_deg,
      const double close_gripper_deg,
      GraspIkSolution& pregrasp_out,
      GraspIkSolution& grasp_out) const noexcept;

  bool plan_safe_grasp_for_shape(
      const JointArray5& current_kin_deg,
      const Eigen::Vector3d& target_base,
      double object_yaw_base_rad,
      double object_length_m,
      double object_width_m,
      double open_gripper_deg,
      std::size_t start_angle_index,
      GraspIkSolution& pregrasp_out,
      GraspIkSolution& grasp_out,
      double& effective_width_m_out,
      double& close_gripper_deg_out,
      std::size_t& chosen_angle_index_out,
      StatusCode& status_out) const noexcept;

 private:
  bool refine_ik_for_pitch(
      const Eigen::Vector3d& target_base,
      const double desired_pitch_rad,
      const GraspIkOptions& opts,
      const double fixed_q5,
      const bool lock_pitch,
      JointArray5& q_io,
      double& pos_err_out,
      double& pitch_err_out) const noexcept;

  void solve_wrist_roll(
      const double object_yaw_base_rad,
      JointArray5& q_io,
      double& jaw_ortho_err_out) const noexcept;

  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<const CollisionGuard> guard_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_IK_SOLVER_HPP_
