#include "m3pro/core/ik_solver.hpp"

#include <algorithm>
#include <cmath>

namespace m3pro::core {

void GraspIkSolver::solve_wrist_roll(
    const double object_yaw_base_rad, JointArray5& q_io, double& jaw_ortho_err_out) const noexcept {
  ArmFkResult fk0;
  ArmFkResult fk_step;
  const auto& segs = kin_->arm_segments();
  q_io[4] = 0.0;
  kin_->forward_kinematics(q_io, fk0);

  const Eigen::Vector2d obj_long_xy(std::cos(object_yaw_base_rad), std::sin(object_yaw_base_rad));
  const double desired_jaw_angle = object_yaw_base_rad + 0.5 * kPi;
  const auto jaw_xy_angle = [](const ArmFkResult& fk) noexcept -> double {
    const Eigen::Vector2d v(fk.jaw_axis_base.x(), fk.jaw_axis_base.y());
    return (v.norm() < 1e-6) ? 0.0 : std::atan2(v.y(), v.x());
  };

  const double psi0 = jaw_xy_angle(fk0);
  JointArray5 q_pert = q_io;
  q_pert[4] = 0.02;
  kin_->forward_kinematics(q_pert, fk_step);
  const double dpsi_dq5 = wrap_angle_pi(jaw_xy_angle(fk_step) - psi0) / 0.02;
  const double sign = (std::fabs(dpsi_dq5) > 1e-3) ? ((dpsi_dq5 > 0.0) ? 1.0 : -1.0) : -1.0;

  double q5 = std::clamp(
      sign * wrap_angle_half_pi(desired_jaw_angle - psi0), segs[4].lower_rad, segs[4].upper_rad);
  for (int iter = 0; iter < 3; ++iter) {
    q_io[4] = q5;
    kin_->forward_kinematics(q_io, fk0);
    const double psi = jaw_xy_angle(fk0);
    const double err = wrap_angle_half_pi(desired_jaw_angle - psi);
    if (std::fabs(err) < 1e-4) {
      break;
    }
    q_pert = q_io;
    const double dq = (q5 + 0.01 <= segs[4].upper_rad) ? 0.01 : -0.01;
    q_pert[4] = q5 + dq;
    kin_->forward_kinematics(q_pert, fk_step);
    const double deriv = wrap_angle_pi(jaw_xy_angle(fk_step) - psi) / dq;
    if (std::fabs(deriv) < 0.05) {
      break;
    }
    q5 = std::clamp(q5 + err / deriv, segs[4].lower_rad, segs[4].upper_rad);
  }

  q_io[4] = q5;
  kin_->forward_kinematics(q_io, fk0);
  const Eigen::Vector2d jaw_xy(fk0.jaw_axis_base.x(), fk0.jaw_axis_base.y());
  const double jn = jaw_xy.norm();
  jaw_ortho_err_out =
      (jn > 1e-6) ? std::asin(std::clamp(std::fabs(jaw_xy.dot(obj_long_xy)) / jn, 0.0, 1.0)) : 0.0;
}

bool GraspIkSolver::plan_safe_grasp(
    const JointArray5& current_kin_deg,
    const Eigen::Vector3d& target_base,
    const double object_yaw_base_rad,
    const double open_gripper_deg,
    const double close_gripper_deg,
    GraspIkSolution& pregrasp_out,
    GraspIkSolution& grasp_out) const noexcept {
  pregrasp_out = GraspIkSolution{};
  grasp_out = GraspIkSolution{};
  if (kin_ == nullptr || !kin_->initialized()) {
    return false;
  }
  const WorkspaceParams& ws = kin_->calibration().workspace;
  const double r_xy = std::hypot(target_base.x(), target_base.y());
  if (r_xy < ws.min_reach_r_m || r_xy > ws.max_reach_r_m) {
    return false;
  }

  const GraspIkOptions opts;
  const Eigen::Vector3d grasp_pt(
      target_base.x(), target_base.y(), target_base.z() + ws.grasp_z_offset_m);
  if (!solve_grasp_ik(grasp_pt, object_yaw_base_rad, opts, grasp_out)) {
    return false;
  }

  const Eigen::Vector3d pregrasp_pt(
      target_base.x(), target_base.y(), target_base.z() + ws.pregrasp_z_offset_m);
  GraspIkOptions pre_opts = opts;
  pre_opts.use_fixed_pitch = true;
  pre_opts.fixed_pitch_rad = grasp_out.solved_pitch_rad;
  if (!solve_grasp_ik(pregrasp_pt, object_yaw_base_rad, pre_opts, pregrasp_out)) {
    pre_opts.use_fixed_pitch = false;
    if (!solve_grasp_ik(pregrasp_pt, object_yaw_base_rad, pre_opts, pregrasp_out)) {
      return false;
    }
  }

  if (guard_ != nullptr) {
    const ArmCalibrationParams& arm = kin_->calibration().arm;
    const bool traj_ok =
        guard_->check_trajectory(*kin_, current_kin_deg, open_gripper_deg, pregrasp_out.kin_deg,
                                 open_gripper_deg).safe &&
        guard_->check_trajectory(*kin_, pregrasp_out.kin_deg, open_gripper_deg,
                                 grasp_out.kin_deg, open_gripper_deg).safe &&
        guard_->check_trajectory(*kin_, grasp_out.kin_deg, close_gripper_deg, arm.lift_kin_deg,
                                 close_gripper_deg).safe;
    if (!traj_ok) {
      pregrasp_out = GraspIkSolution{};
      grasp_out = GraspIkSolution{};
      return false;
    }
  }
  return true;
}

}  // namespace m3pro::core
