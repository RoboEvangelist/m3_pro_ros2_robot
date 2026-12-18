#include "m3pro/core/ik_solver.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace m3pro::core {

void GraspIkSolver::init(
    std::shared_ptr<const M3ProKinematics> kinematics,
    std::shared_ptr<const CollisionGuard> guard) noexcept {
  kin_ = std::move(kinematics);
  guard_ = std::move(guard);
}

// Damped least-squares (Levenberg-Marquardt) 4-DOF IK refinement with fixed wrist roll q5.
bool GraspIkSolver::refine_ik_for_pitch(
    const Eigen::Vector3d& target_base,
    const double desired_pitch_rad,
    const GraspIkOptions& opts,
    const double fixed_q5,
    const bool lock_pitch,
    JointArray5& q_io,
    double& pos_err_out,
    double& pitch_err_out) const noexcept {
  constexpr int kMaxIter = 25;
  constexpr double kEpsJac = 1e-6;
  constexpr std::size_t kPositionDofCount = 4;
  constexpr std::size_t kWristRollJointIdx = 4;
  constexpr double kPitchResidualWeight = 0.12;
  constexpr double kInitialDamping = 1e-3;
  constexpr double kMinDamping = 1e-6;
  constexpr double kMaxDamping = 1e2;
  constexpr double kDampingDecay = 0.5;
  constexpr double kDampingGrowth = 4.0;
  constexpr double kInitialLargeErr = 1e9;
  constexpr double kEarlyPosTolM = 1e-4;
  constexpr double kEarlyPitchTolRad = 2e-3;
  constexpr double kMaxStepRad = 0.35;

  const double pitch_weight = lock_pitch ? kPitchResidualWeight : 0.0;
  double lambda = kInitialDamping;
  q_io[kWristRollJointIdx] = fixed_q5;

  ArmFkResult fk;
  ArmFkResult fk_pert;
  const auto& segs = kin_->arm_segments();

  const auto compute_residual = [&](const JointArray5& q, Eigen::Vector4d& res, double& p_err,
                                    double& ph_err) noexcept -> bool {
    if (!kin_->forward_kinematics(q, fk)) {
      return false;
    }
    const Eigen::Vector3d dp = target_base - fk.gripping_base.pos;
    const double cur_pitch = std::atan2(
        -fk.gripping_base.rot(2, 0),
        std::hypot(fk.gripping_base.rot(0, 0), fk.gripping_base.rot(1, 0)));
    const double d_pitch = desired_pitch_rad - cur_pitch;
    p_err = dp.norm();
    ph_err = std::fabs(d_pitch);
    res(0) = dp.x();
    res(1) = dp.y();
    res(2) = dp.z();
    res(3) = pitch_weight * d_pitch;
    return true;
  };

  Eigen::Vector4d res = Eigen::Vector4d::Zero();
  double cur_pos_err = kInitialLargeErr, cur_pitch_err = kInitialLargeErr;
  if (!compute_residual(q_io, res, cur_pos_err, cur_pitch_err)) {
    return false;
  }

  for (int iter = 0; iter < kMaxIter; ++iter) {
    if (cur_pos_err < kEarlyPosTolM && (!lock_pitch || cur_pitch_err < kEarlyPitchTolRad)) {
      break;
    }
    // Finite-difference 4x4 geometric Jacobian [dx, dy, dz, w_pitch * d_pitch] over joints 1..4.
    Eigen::Matrix4d jac = Eigen::Matrix4d::Zero();
    const double cur_pitch = std::atan2(
        -fk.gripping_base.rot(2, 0),
        std::hypot(fk.gripping_base.rot(0, 0), fk.gripping_base.rot(1, 0)));
    for (std::size_t j = 0; j < kPositionDofCount; ++j) {
      JointArray5 q_p = q_io;
      q_p[j] += kEpsJac;
      kin_->forward_kinematics(q_p, fk_pert);
      const Eigen::Vector3d dp_dq = (fk_pert.gripping_base.pos - fk.gripping_base.pos) / kEpsJac;
      const double pert_pitch = std::atan2(
          -fk_pert.gripping_base.rot(2, 0),
          std::hypot(fk_pert.gripping_base.rot(0, 0), fk_pert.gripping_base.rot(1, 0)));
      jac(0, static_cast<Eigen::Index>(j)) = dp_dq.x();
      jac(1, static_cast<Eigen::Index>(j)) = dp_dq.y();
      jac(2, static_cast<Eigen::Index>(j)) = dp_dq.z();
      jac(3, static_cast<Eigen::Index>(j)) = pitch_weight * (pert_pitch - cur_pitch) / kEpsJac;
    }
    // Solve damped normal equations (J^T J + lambda I) dq = J^T r via LDLT Cholesky.
    const Eigen::Matrix4d jtj = jac.transpose() * jac + lambda * Eigen::Matrix4d::Identity();
    const Eigen::Vector4d dq = jtj.ldlt().solve(jac.transpose() * res);

    JointArray5 q_next = q_io;
    for (std::size_t j = 0; j < kPositionDofCount; ++j) {
      const double step = std::clamp(dq(static_cast<Eigen::Index>(j)), -kMaxStepRad, kMaxStepRad);
      q_next[j] = std::clamp(q_io[j] + step, segs[j].lower_rad, segs[j].upper_rad);
    }
    Eigen::Vector4d next_res;
    double next_pos_err = kInitialLargeErr, next_pitch_err = kInitialLargeErr;
    compute_residual(q_next, next_res, next_pos_err, next_pitch_err);
    if (next_res.squaredNorm() < res.squaredNorm()) {
      q_io = q_next;
      res = next_res;
      cur_pos_err = next_pos_err;
      cur_pitch_err = next_pitch_err;
      lambda = std::max(kMinDamping, lambda * kDampingDecay);
    } else {
      lambda = std::min(kMaxDamping, lambda * kDampingGrowth);
    }
  }
  pos_err_out = cur_pos_err;
  pitch_err_out = cur_pitch_err;
  return cur_pos_err <= opts.pos_tol_m && cur_pitch_err <= opts.pitch_tol_rad;
}

bool GraspIkSolver::solve_grasp_ik(
    const Eigen::Vector3d& target_base,
    const double object_yaw_base_rad,
    const GraspIkOptions& opts,
    GraspIkSolution& out) const noexcept {
  constexpr double kMinPlanarReachM = 0.05;
  constexpr double kReachMarginM = 0.01;
  constexpr double kBaseYawMarginRad = 0.06;
  constexpr double kWristReachMarginM = 0.025;
  constexpr double kMinWristNormM = 1e-4;
  constexpr double kHalfPi = 0.5 * kPi;
  constexpr double kInitialLargeErr = 1e9;
  constexpr std::size_t kWristRollJointIdx = 4;
  constexpr std::size_t kPitchCandidateCount = 9;
  // Sweep top-down approach pitches first to minimize obstacle sweep while remaining flexible.
  static constexpr std::array<double, kPitchCandidateCount> kPitchSweepDeg{
      84.0, 76.0, 68.0, 60.0, 52.0, 44.0, 36.0, 26.0, 14.0};

  out = GraspIkSolution{};
  if (kin_ == nullptr || !kin_->initialized() || !target_base.allFinite() ||
      !std::isfinite(object_yaw_base_rad)) {
    return false;
  }
  const CalibrationConfig& cal = kin_->calibration();
  if (target_base.z() < cal.workspace.min_grasp_z_m ||
      target_base.z() > cal.workspace.max_grasp_z_m) {
    return false;
  }
  const Eigen::Vector3d& arm1_orig = kin_->arm1_origin_base();
  const double dx = target_base.x() - arm1_orig.x();
  const double dy = target_base.y() - arm1_orig.y();
  const double r_t = std::hypot(dx, dy);
  const double l2 = kin_->l2(), l3 = kin_->l3(), l4_tcp = kin_->l4_tcp();
  if (r_t < kMinPlanarReachM || r_t > (l2 + l3 + l4_tcp + kReachMarginM)) {
    return false;
  }
  const auto& segs = kin_->arm_segments();
  const double q1_raw = std::atan2(dy, dx);
  if (q1_raw < segs[0].lower_rad - kBaseYawMarginRad ||
      q1_raw > segs[0].upper_rad + kBaseYawMarginRad) {
    return false;
  }
  const double q1_seed = std::clamp(q1_raw, segs[0].lower_rad, segs[0].upper_rad);

  const std::size_t n_candidates = opts.use_fixed_pitch ? 1 : kPitchSweepDeg.size();

  // Three-stage solve: analytical 2-link planar seed -> 4-DOF DLS -> q5 wrist alignment + polish.
  for (std::size_t idx = 0; idx < n_candidates; ++idx) {
    const double phi =
        opts.use_fixed_pitch ? opts.fixed_pitch_rad : (kPitchSweepDeg[idx] * kDegToRad);
    // Closed-form law of cosines for planar 2-link wrist target (r_w, z_w) at approach pitch phi.
    const double r_w = (r_t - kin_->shoulder_r_offset()) - l4_tcp * std::cos(phi);
    const double z_w = (target_base.z() - kin_->shoulder_z()) + l4_tcp * std::sin(phi);
    const double d_w = std::hypot(r_w, z_w);
    if (d_w > (l2 + l3 + kWristReachMarginM) || d_w < kMinWristNormM) {
      continue;
    }
    const double beta =
        std::acos(std::clamp((d_w * d_w - l2 * l2 - l3 * l3) / (2.0 * l2 * l3), -1.0, 1.0));

    // Evaluate both elbow-up (+1) and elbow-down (-1) analytical branches.
    for (const int elbow_sign : {1, -1}) {
      const double b = static_cast<double>(elbow_sign) * beta;
      const double theta2 =
          std::atan2(r_w, z_w) - std::atan2(l3 * std::sin(b), l2 + l3 * std::cos(b));
      const double theta4 = (phi + kHalfPi) - theta2 - b;
      JointArray5 q_try{
          q1_seed,
          std::clamp(-theta2, segs[1].lower_rad, segs[1].upper_rad),
          std::clamp(-b, segs[2].lower_rad, segs[2].upper_rad),
          std::clamp(-theta4, segs[3].lower_rad, segs[3].upper_rad),
          0.0};

      double pos_err = kInitialLargeErr, pitch_err = kInitialLargeErr, jaw_err = 0.0;
      if (!refine_ik_for_pitch(target_base, phi, opts, 0.0, true, q_try, pos_err, pitch_err)) {
        continue;
      }
      solve_wrist_roll(object_yaw_base_rad, q_try, jaw_err);
      // Polish 4-DOF position after rotating wrist roll q5 to absorb 0.67 mm Gripping offset.
      if (!refine_ik_for_pitch(
              target_base, phi, opts, q_try[kWristRollJointIdx], true, q_try, pos_err, pitch_err)) {
        continue;
      }
      const JointArray5 kin_deg = urdf_rad_to_kin_deg(q_try);
      if (opts.enforce_safety_guard && guard_ != nullptr &&
          !guard_->check_posture(*kin_, kin_deg, cal.gripper.open_deg).safe) {
        continue;
      }
      ArmFkResult final_fk;
      kin_->forward_kinematics(q_try, final_fk);
      out = GraspIkSolution{true, q_try, kin_deg, phi,
                            (target_base - final_fk.gripping_base.pos).norm(),
                            jaw_err, final_fk.gripping_base};
      return true;
    }
  }
  return false;
}

}  // namespace m3pro::core
