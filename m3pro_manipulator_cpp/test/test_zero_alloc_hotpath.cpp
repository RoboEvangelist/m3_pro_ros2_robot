#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_3d.hpp"
#include "m3pro/core/pointcloud_detector.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

}  // namespace

void* operator new(const std::size_t sz) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  void* const p = std::malloc(sz == 0 ? 1 : sz);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

namespace {

class AllocationGuard {
 public:
  AllocationGuard() noexcept {
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_seq_cst);
  }
  ~AllocationGuard() noexcept { g_track_allocs.store(false, std::memory_order_seq_cst); }
  std::size_t count() const noexcept { return g_alloc_count.load(std::memory_order_relaxed); }
};

class NoopArmSink final : public m3pro::core::IArmCommandSink {
 public:
  void send_arm6_wire(const m3pro::core::ServoWireCommand& /*cmd*/) noexcept override {}
};

class NoopBaseSink final : public m3pro::core::IBaseCommandSink {
 public:
  void send_cmd_vel(const m3pro::core::Twist2D& /*twist*/) noexcept override {}
};

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

}  // namespace

TEST(ZeroAllocHotpathTest, FullPipelineZeroHeapAllocations) {
  using namespace m3pro::core;

  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);

  const auto kin = std::make_shared<M3ProKinematics>();
  ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
  const auto guard = std::make_shared<CollisionGuard>();
  const auto ik = std::make_shared<GraspIkSolver>();
  ik->init(kin, guard);

  const auto tracer = std::make_shared<RingBufferTracer<1024>>();
  const auto metrics = std::make_shared<PipelineMetrics>();
  const auto arm_sink = std::make_shared<NoopArmSink>();
  const auto base_sink = std::make_shared<NoopBaseSink>();

  ZeroAllocHsvDetector detector;
  ASSERT_TRUE(detector.configure(640, 480, cal.value.detector).ok);

  DepthPoseEstimator3D estimator;
  estimator.init(kin, tracer, metrics);

  ArmStateEstimator arm_est;
  arm_est.init(kin, 1'000'000'000ULL);

  GraspSupervisorConfig sup_cfg;
  sup_cfg.dry_run = false;
  GraspSupervisor supervisor;
  supervisor.init(kin, ik, guard, arm_sink, base_sink, tracer, metrics, sup_cfg);
  supervisor.start_grasp(ColorId::kGreen, 1'000'000'000ULL);

  std::vector<uint8_t> color_bgr(640 * 480 * 3, 20);
  for (int y = 210; y < 270; ++y) {
    for (int x = 280; x < 360; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 640 + x) * 3;
      color_bgr[off + 0] = 20;
      color_bgr[off + 1] = 220;
      color_bgr[off + 2] = 20;
    }
  }
  const std::vector<uint16_t> depth_u16(640 * 400, 320);

  const CameraIntrinsics color_intr{480.9, 480.9, 322.3, 240.8, 640, 480};
  const CameraIntrinsics depth_intr{480.9, 400.75, 322.3, 200.6, 640, 400};
  const DepthImageView dview{depth_u16.data(), 640, 400, 640 * 2, DepthEncoding::k16UC1};

  FixedVec<Detection2D, 16> dets;
  ArmConfigurationSnapshot snap;
  BlockMeasurement3D meas;
  GraspIkSolution pre_sol;
  GraspIkSolution gr_sol;
  std::size_t hotpath_allocs = 999;

  PointCloudClusterDetector3D pc_det;
  pc_det.init(kin, tracer, metrics);
  auto euc_res = PerceptionFactory::create_pointcloud_detector_3d("euclidean_3d", kin, tracer, metrics);
  ASSERT_TRUE(euc_res.ok);
  FixedVec<BlockMeasurement3D, kMaxClusters3D> pc_clusters;
  std::vector<uint8_t> pc_buf;
  const auto push_pt = [&](const Eigen::Vector3d& pb, uint8_t b, uint8_t g, uint8_t r) {
    const Eigen::Vector3d pc = snap.cam_optical_pose_base.rot.transpose() *
                               (pb - cal.value.cartesian_offset_base - snap.cam_optical_pose_base.pos);
    const float fx = static_cast<float>(pc.x()), fy = static_cast<float>(pc.y()), fz = static_cast<float>(pc.z());
    const uint32_t rgb = (uint32_t{r} << 16U) | (uint32_t{g} << 8U) | uint32_t{b};
    const std::size_t off = pc_buf.size();
    pc_buf.resize(off + 16U, 0U);
    std::memcpy(pc_buf.data() + off, &fx, 4); std::memcpy(pc_buf.data() + off + 4, &fy, 4);
    std::memcpy(pc_buf.data() + off + 8, &fz, 4); std::memcpy(pc_buf.data() + off + 12, &rgb, 4);
  };
  (void)arm_est.snapshot(1'000'000'000ULL, snap);
  for (int ix = 0; ix < 6; ++ix)
    for (int iy = -3; iy < 3; ++iy)
      push_pt(Eigen::Vector3d(0.26 + 0.03 * ix, 0.03 * iy, 0.0), 70, 70, 70);
  for (int i = 0; i < 16; ++i)
    push_pt(Eigen::Vector3d(0.34 + 0.005 * (i % 4), 0.01 * (i / 4), 0.04), 20, 220, 20);
  const uint32_t pc_w = static_cast<uint32_t>(pc_buf.size() / 16U);
  const PointCloud2View pc_view{pc_buf.data(), pc_w, 1U, 16U, pc_w * 16U, 0, 4, 8, 12, true, false};

  {
    const AllocationGuard alloc_guard;
    for (int frame = 0; frame < 5; ++frame) {
      const uint64_t t_now = 1'100'000'000ULL + static_cast<uint64_t>(frame) * 50'000'000ULL;
      arm_est.on_arm6_wire_command(kin_to_wire({90.0, 130.0, 0.0, 5.0, 90.0}, 30.0, 1500), t_now);
      (void)arm_est.snapshot(t_now, snap);
      (void)guard->check_posture(*kin, snap.kin_deg, snap.gripper.wire_deg);
      (void)guard->check_trajectory(
          *kin, snap.kin_deg, 30.0, cal.value.arm.lift_kin_deg, 142.0);
      (void)pc_det.detect_clusters(
          pc_view, color_intr, snap, ColorId::kGreen, nullptr, t_now, supervisor.trace_id(), pc_clusters);
      (void)euc_res.value->detect_clusters(
          pc_view, color_intr, snap, ColorId::kGreen, nullptr, t_now, supervisor.trace_id(), pc_clusters);
      if (detector.detect(color_bgr, 640, 480, 640 * 3, ColorId::kGreen, dets, false)) {
        (void)estimator.estimate_block_pose(
            dets[0], detector.last_component_labels(), 640, 480, dview, color_intr, depth_intr,
            snap, t_now, supervisor.trace_id(), meas);
      }
      double ratio = 0.0;
      uint32_t jaw_pts = 0;
      (void)estimator.verify_object_in_jaws(dview, color_intr, depth_intr, snap, ratio);
      (void)estimator.verify_object_in_jaws_pointcloud(pc_view, snap, jaw_pts);
      (void)ik->plan_safe_grasp(
          snap.kin_deg, Eigen::Vector3d(0.20, 0.02, 0.03), 0.35, 30.0, 142.0, pre_sol, gr_sol);
      supervisor.on_rail_power_sample(11.15, 0.72, t_now);
      supervisor.on_load_current_amps(0.03, t_now);
      (void)supervisor.is_target_in_cooldown(Eigen::Vector3d(0.22, 0.0, 0.03), t_now);
      (void)supervisor.grip_telemetry_status(t_now);
      (void)supervisor.owns_actuation();
      (void)supervisor.plan_seq(); (void)supervisor.last_plan_us(); (void)supervisor.last_spread_mm();
      (void)supervisor.angle_retries(); (void)supervisor.approach_retries(); (void)supervisor.is_place_only();
      supervisor.tick(t_now, snap, &meas, true);
    }
    hotpath_allocs = alloc_guard.count();
  }

  EXPECT_EQ(hotpath_allocs, 0u) << "Hotpath performed unexpected heap allocations!";
  EXPECT_EQ(metrics->detections_valid.load(), 15u);
  EXPECT_GT(tracer->total_recorded(), 0u);
}
