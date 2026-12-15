#include "m3pro/core/kinematics.hpp"

#include <kdl/chain.hpp>
#include <kdl/tree.hpp>
#include <kdl_parser/kdl_parser.hpp>

namespace m3pro::core {

namespace {

SE3Pose kdl_to_se3(const KDL::Frame& f) noexcept {
  SE3Pose out;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.rot(r, c) = f.M(r, c);
    }
  }
  out.pos = Eigen::Vector3d(f.p.x(), f.p.y(), f.p.z());
  return out;
}

SegmentTransform kdl_seg_to_transform(const KDL::Segment& seg) noexcept {
  SegmentTransform st;
  const KDL::Joint& j = seg.getJoint();
  st.is_revolute = (j.getType() != KDL::Joint::None);
  const KDL::Vector o = j.JointOrigin();
  const KDL::Vector a = j.JointAxis();
  st.joint_origin = Eigen::Vector3d(o.x(), o.y(), o.z());
  st.joint_axis = Eigen::Vector3d(a.x(), a.y(), a.z());
  if (const double n = st.joint_axis.norm(); n > 1e-12) {
    st.joint_axis /= n;
  }
  st.frame_to_tip = kdl_to_se3(seg.getFrameToTip());
  return st;
}

}  // namespace

Status M3ProKinematics::init_from_urdf(const std::string& urdf_path, const CalibrationConfig& calib) {
  if (const Status cv = calib.validate(); !cv.ok) {
    return cv;
  }
  KDL::Tree tree;
  if (!kdl_parser::treeFromFile(urdf_path, tree)) {
    return Status::error(StatusCode::kParseError, "kdl_parser::treeFromFile failed for URDF");
  }
  KDL::Chain chain_tcp;
  if (!tree.getChain("base_link", "Gripping", chain_tcp) ||
      chain_tcp.getNrOfJoints() != kNumArmJoints) {
    return Status::error(
        StatusCode::kValidationFailed, "URDF missing 5-DOF chain base_link -> Gripping");
  }

  std::size_t rev_idx = 0;
  SE3Pose pending_fixed = SE3Pose::identity();
  bool has_post_arm5 = false;
  SE3Pose post_arm5 = SE3Pose::identity();
  for (unsigned int i = 0; i < chain_tcp.getNrOfSegments(); ++i) {
    const KDL::Segment& seg = chain_tcp.getSegment(i);
    if (seg.getJoint().getType() != KDL::Joint::None) {
      SegmentTransform st = kdl_seg_to_transform(seg);
      st.joint_origin = pending_fixed.transform_point(st.joint_origin);
      st.joint_axis = pending_fixed.rot * st.joint_axis;
      st.frame_to_tip = pending_fixed.compose(st.frame_to_tip);
      st.lower_rad = (calib.arm.kin_min_deg[rev_idx] - 90.0) * kDegToRad;
      st.upper_rad = (calib.arm.kin_max_deg[rev_idx] - 90.0) * kDegToRad;
      arm_segments_[rev_idx++] = st;
      pending_fixed = SE3Pose::identity();
    } else if (rev_idx == kNumArmJoints) {
      post_arm5 = post_arm5.compose(kdl_to_se3(seg.getFrameToTip()));
      has_post_arm5 = true;
    } else {
      pending_fixed = pending_fixed.compose(kdl_to_se3(seg.getFrameToTip()));
    }
  }
  if (rev_idx != kNumArmJoints || !has_post_arm5) {
    return Status::error(StatusCode::kValidationFailed, "Failed to extract Gripping tip from URDF");
  }
  t_arm5_gripping_ = post_arm5;

  KDL::Chain chain_dcw2;
  t_arm4_dcw2_ = SE3Pose::identity();
  if (tree.getChain("arm4", "DCW2", chain_dcw2) && chain_dcw2.getNrOfSegments() >= 1) {
    for (unsigned int i = 0; i < chain_dcw2.getNrOfSegments(); ++i) {
      t_arm4_dcw2_ = t_arm4_dcw2_.compose(kdl_to_se3(chain_dcw2.getSegment(i).getFrameToTip()));
    }
  }
  KDL::Chain chain_r, chain_l;
  if (tree.getChain("arm5", "rlink1", chain_r) && chain_r.getNrOfSegments() >= 1) {
    p_arm5_rlink1_ = kdl_to_se3(chain_r.getSegment(0).getFrameToTip()).pos;
  }
  if (tree.getChain("arm5", "llink1", chain_l) && chain_l.getNrOfSegments() >= 1) {
    p_arm5_llink1_ = kdl_to_se3(chain_l.getSegment(0).getFrameToTip()).pos;
  }

  calib_ = calib;
  t_arm4_cam_optical_ =
      eval_segment(arm_segments_[4], 0.0).compose(t_arm5_gripping_).compose(calib_.end_to_cam_optical);
  initialized_ = true;

  ArmFkResult zero_fk;
  forward_kinematics(JointArray5{0.0, 0.0, 0.0, 0.0, 0.0}, zero_fk);
  arm1_origin_base_ = zero_fk.link_poses_base[0].pos;
  shoulder_r_offset_ = zero_fk.link_poses_base[1].pos.x() - arm1_origin_base_.x();
  shoulder_z_ = zero_fk.link_poses_base[1].pos.z();
  l2_ = (zero_fk.link_poses_base[2].pos - zero_fk.link_poses_base[1].pos).norm();
  l3_ = (zero_fk.link_poses_base[3].pos - zero_fk.link_poses_base[2].pos).norm();
  l4_tcp_ = (zero_fk.gripping_base.pos - zero_fk.link_poses_base[3].pos).norm();
  return Status::success();
}

Eigen::Matrix3d M3ProKinematics::rodrigues(
    const Eigen::Vector3d& unit_axis, const double angle_rad) noexcept {
  return Eigen::AngleAxisd(angle_rad, unit_axis).toRotationMatrix();
}

SE3Pose M3ProKinematics::eval_segment(const SegmentTransform& seg, const double q_rad) noexcept {
  const Eigen::Matrix3d rq = rodrigues(seg.joint_axis, q_rad);
  return SE3Pose{rq * seg.frame_to_tip.rot,
                 seg.joint_origin + rq * (seg.frame_to_tip.pos - seg.joint_origin)};
}

GripperFeedback M3ProKinematics::gripper_deg_to_feedback(
    const double wire_deg, const bool is_moving, const bool object_in_jaws) const noexcept {
  const double clamped = std::clamp(wire_deg, calib_.gripper.min_deg, calib_.gripper.max_deg);
  const double span = std::max(1.0, calib_.gripper.max_deg - calib_.gripper.min_deg);
  const double frac = (clamped - calib_.gripper.min_deg) / span;
  const double urdf_rad =
      calib_.gripper.urdf_rlink1_open_rad +
      frac * (calib_.gripper.urdf_rlink1_close_rad - calib_.gripper.urdf_rlink1_open_rad);
  return GripperFeedback{
      clamped, urdf_rad, frac, calib_.gripper.max_aperture_m * (1.0 - frac),
      is_moving, object_in_jaws};
}

double M3ProKinematics::width_to_gripper_close_deg(const double width_m) const noexcept {
  if (!std::isfinite(width_m) || width_m <= 0.005 || width_m >= calib_.gripper.max_aperture_m) {
    return calib_.gripper.close_deg;
  }
  const double target_gap = std::max(0.0, width_m - 0.006);
  const double frac = 1.0 - std::clamp(target_gap / calib_.gripper.max_aperture_m, 0.0, 1.0);
  const double deg =
      calib_.gripper.min_deg + frac * (calib_.gripper.max_deg - calib_.gripper.min_deg);
  return std::clamp(deg, calib_.gripper.min_close_deg, calib_.gripper.max_close_deg);
}

void M3ProKinematics::fill_all_urdf_joint_positions(
    const JointArray5& urdf_rad, const double rlink1_rad,
    std::array<double, kNumUrdfJoints>& out) noexcept {
  std::copy(urdf_rad.begin(), urdf_rad.end(), out.begin());
  out[5] = rlink1_rad;
  for (std::size_t i = 0; i < 5; ++i) {
    out[6 + i] = rlink1_rad * kGripperMimicMult[i];
  }
  // Static-limit dummy joints in M3Pro.urdf (Camera + 4 wheels) fixed at 0.0 rad.
  std::fill(out.begin() + 11, out.end(), 0.0);
}

bool M3ProKinematics::forward_kinematics(
    const JointArray5& urdf_rad, ArmFkResult& out) const noexcept {
  if (!initialized_) {
    return false;
  }
  SE3Pose acc = SE3Pose::identity();
  for (std::size_t i = 0; i < kNumArmJoints; ++i) {
    if (!std::isfinite(urdf_rad[i])) {
      return false;
    }
    acc = acc.compose(eval_segment(arm_segments_[i], urdf_rad[i]));
    out.link_poses_base[i] = acc;
  }
  out.gripping_base = out.link_poses_base[4].compose(t_arm5_gripping_);
  out.dcw2_link_base = out.link_poses_base[3].compose(t_arm4_dcw2_);
  out.cam_optical_base = out.link_poses_base[3].compose(t_arm4_cam_optical_);
  out.rlink1_base = out.link_poses_base[4].transform_point(p_arm5_rlink1_);
  out.llink1_base = out.link_poses_base[4].transform_point(p_arm5_llink1_);
  out.jaw_center_base = 0.5 * (out.rlink1_base + out.llink1_base);
  const Eigen::Vector3d axis = out.llink1_base - out.rlink1_base;
  const double axis_n = axis.norm();
  out.jaw_axis_base =
      (axis_n > 1e-9) ? Eigen::Vector3d(axis / axis_n) : Eigen::Vector3d(Eigen::Vector3d::UnitY());
  return true;
}

Eigen::Vector3d M3ProKinematics::camera_optical_to_base(
    const Eigen::Vector3d& p_cam_optical, const SE3Pose& cam_optical_pose_base) const noexcept {
  return cam_optical_pose_base.transform_point(p_cam_optical) + calib_.cartesian_offset_base;
}

}  // namespace m3pro::core
