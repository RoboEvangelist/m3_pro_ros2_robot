#ifndef M3PRO_CORE_IK_SOLVER_HPP_
#define M3PRO_CORE_IK_SOLVER_HPP_

#include <Eigen/Core>
#include <cstddef>
#include <memory>

#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

/**
 *  Solver tolerances, optional fixed-pitch lock, and safety-guard toggle for grasp IK.
 */
struct GraspIkOptions {
  // Lock desired wrist pitch instead of sweeping pitch angles for best reach/clearance.
  bool use_fixed_pitch{false};
  // Desired TCP downward pitch relative to base_link horizontal plane when locked (rad).
  double fixed_pitch_rad{1.3962634};
  // Maximum acceptable Cartesian TCP position residual norm (m).
  double pos_tol_m{0.0015};
  // Maximum acceptable pitch residual when use_fixed_pitch is true (rad).
  double pitch_tol_rad{0.05};
  // Require resolved configuration to pass CollisionGuard posture checks.
  bool enforce_safety_guard{true};
};

/**
 *  Resolved 5-DOF arm joint angles, FK accuracy metrics, and achieved TCP pose.
 */
struct GraspIkSolution {
  // True when position/orientation residuals and collision constraints succeeded.
  bool valid{false};
  // Solved joint angles [q1..q5] in URDF radians.
  JointArray5 urdf_rad{};
  // Solved joint angles [j1..j5] in kinematic wire degrees.
  JointArray5 kin_deg{};
  // Resulting TCP downward pitch angle in radians.
  double solved_pitch_rad{0.0};
  // Residual Euclidean position error ||p_ee - target|| (m).
  double pos_error_m{0.0};
  // Angular alignment error between jaw closing axis and object minor axis (rad).
  double jaw_ortho_error_rad{0.0};
  // Verified Gripping_tcp SE3Pose at the solved configuration.
  SE3Pose achieved_ee_pose{};
};

/**
 *  3-stage zero-allocation inverse kinematics solver combining analytical planar seeding,
 *  4-DOF damped least-squares (Levenberg-Marquardt) refinement, and wrist-roll alignment.
 */
class GraspIkSolver {
 public:
  /** Construct an uninitialized IK solver until init() binds kinematics and guard. */
  GraspIkSolver() = default;

  /**
   *  Attach initialized kinematics model and collision safety checker.
   *  @param  kinematics  Shared M3ProKinematics instance.
   *  @param  guard       Optional CollisionGuard enforcing floor and body keep-outs.
   */
  void init(
      std::shared_ptr<const M3ProKinematics> kinematics,
      std::shared_ptr<const CollisionGuard> guard) noexcept;

  /**
   *  Solve 5-DOF collision-free grasp IK placing jaws orthogonal to object yaw in base_link.
   *  @param  target_base          Target grasp point [x, y, z] in base_link frame (m).
   *  @param  object_yaw_base_rad  Major-axis object orientation in base_link XY plane (rad).
   *  @param  opts                 Residual tolerances and pitch-lock options.
   *  @param  out                  Populated GraspIkSolution when return value is true.
   *  @return True if a convergent, collision-safe solution was found, false otherwise.
   */
  bool solve_grasp_ik(
      const Eigen::Vector3d& target_base,
      const double object_yaw_base_rad,
      const GraspIkOptions& opts,
      GraspIkSolution& out) const noexcept;

  /**
   *  Plan paired pre-grasp + grasp IK solutions and verify swept collision safety across
   *  approach, vertical descent, and post-grasp lift transitions.
   *  @param  current_kin_deg    Current arm joint configuration (deg).
   *  @param  target_base        Measured target centroid [x, y, z] in base_link (m).
   *  @param  object_yaw_base_rad Object major-axis yaw in base_link (rad).
   *  @param  open_gripper_deg   Open gripper wire angle (deg) used during descent.
   *  @param  close_gripper_deg  Target closed gripper wire angle (deg) used during lift check.
   *  @param  pregrasp_out       Solved elevated pre-grasp IK configuration.
   *  @param  grasp_out          Solved terminal grasp IK configuration.
   *  @return True if both configurations and all three swept trajectories are safe.
   */
  bool plan_safe_grasp(
      const JointArray5& current_kin_deg,
      const Eigen::Vector3d& target_base,
      const double object_yaw_base_rad,
      const double open_gripper_deg,
      const double close_gripper_deg,
      GraspIkSolution& pregrasp_out,
      GraspIkSolution& grasp_out) const noexcept;

  /**
   *  Reject shapes wider than max_graspable_width_m or select the best collision-safe wrist
   *  orientation among {0, +90, +45, -45} deg offsets matching the object's narrowest axis.
   *  @param  current_kin_deg          Current arm joint angles (deg).
   *  @param  target_base              Target centroid in base_link (m).
   *  @param  object_yaw_base_rad      PCA major-axis yaw in base_link (rad).
   *  @param  object_length_m          PCA major dimension (m).
   *  @param  object_width_m           PCA minor dimension (m).
   *  @param  open_gripper_deg         Open jaw wire angle (deg).
   *  @param  start_angle_index        Starting offset index (0 first attempt, >0 on stall retry).
   *  @param  pregrasp_out             Solved elevated pre-grasp IK configuration.
   *  @param  grasp_out                Solved grasp IK configuration.
   *  @param  effective_width_m_out    Projected object span across achieved jaw axis (m).
   *  @param  close_gripper_deg_out    Adaptive close wire angle matching effective width (deg).
   *  @param  chosen_angle_index_out   Selected candidate orientation offset index.
   *  @param  status_out               StatusCode::kOk, kObjectTooWide, kUnreachable, or kNotInitialized.
   *  @return True if a graspable width and safe trajectory pair was found, false otherwise.
   */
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
  /** Stage 2 damped least-squares (Levenberg-Marquardt) refinement over joints 1..4. */
  bool refine_ik_for_pitch(
      const Eigen::Vector3d& target_base,
      const double desired_pitch_rad,
      const GraspIkOptions& opts,
      const double fixed_q5,
      const bool lock_pitch,
      JointArray5& q_io,
      double& pos_err_out,
      double& pitch_err_out) const noexcept;

  /** Stage 3 finite-difference Newton optimization aligning jaw axis via wrist roll q5. */
  void solve_wrist_roll(
      const double object_yaw_base_rad,
      JointArray5& q_io,
      double& jaw_ortho_err_out) const noexcept;

  // Shared kinematic model and optional collision guard.
  std::shared_ptr<const M3ProKinematics> kin_{};
  std::shared_ptr<const CollisionGuard> guard_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_IK_SOLVER_HPP_
