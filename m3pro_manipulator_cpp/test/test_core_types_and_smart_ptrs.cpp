#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <memory>

#include "m3pro/core/arm_state_estimator.hpp"
#include "m3pro/core/calibration.hpp"
#include "m3pro/core/collision_guard.hpp"
#include "m3pro/core/config_loader.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/grasp_controller.hpp"
#include "m3pro/core/hsv_detector.hpp"
#include "m3pro/core/ik_solver.hpp"
#include "m3pro/core/kinematics.hpp"
#include "m3pro/core/observability.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace {

using namespace m3pro::core;

// Compile-time verification of all constexpr infrastructure.
constexpr FixedString<16> kTestStr("m3pro_test");
static_assert(!kTestStr.empty());
static_assert(kTestStr.size() == 10);
static_assert(kTestStr.view() == "m3pro_test");
static_assert(Status::success().ok);
static_assert(!Status::error(StatusCode::kSelfCollision, "hit").ok);
static_assert(status_code_name(StatusCode::kSelfCollision) == "SELF_COLLISION");
static_assert(Result<int>::success(42).value == 42);
static_assert(Result<int>::error(StatusCode::kTimeout, "late").code == StatusCode::kTimeout);
static_assert(color_id_from_text("Grab GREEN block") == ColorId::kGreen);
static_assert(color_id_from_text("pick yellow") == ColorId::kYellow);
static_assert(color_id_from_text("RED cube") == ColorId::kRed);
static_assert(color_id_from_text("blue block") == ColorId::kBlue);
static_assert(color_id_from_text("orange") == ColorId::kOrange);
static_assert(color_id_from_text("cube") == ColorId::kAny);
static_assert(color_id_name(ColorId::kBlue) == "blue");
static_assert(stage_id_name(StageId::kSafetyReject) == "SAFETY_REJECT");
static_assert(collision_zone_name(CollisionZone::kRearScreen) == "REAR_SCREEN");
static_assert(Aabb3D{{-1.0, -1.0, 0.0}, {1.0, 1.0, 1.0}}.valid());
static_assert(!Aabb3D{{1.0, -1.0, 0.0}, {-1.0, 1.0, 1.0}}.valid());
static_assert(sphere_aabb_clearance_sq_signed(2.0, 0.0, 0.5, 0.5, Aabb3D{{-1, -1, 0}, {1, 1, 1}}) > 0.0);
static_assert(sphere_aabb_clearance_sq_signed(0.5, 0.0, 0.5, 0.5, Aabb3D{{-1, -1, 0}, {1, 1, 1}}) < 0.0);
static_assert(kin_to_wire({120.0, 130.0, 0.0, 5.0, 90.0}, 142.0, 1500).joints_deg[0] == 60);
static_assert(wire_to_kin_deg(kin_to_wire({120.0, 130.0, 0.0, 5.0, 90.0}, 142.0, 1500))[0] == 120.0);
static_assert(wrap_angle_half_pi(3.0 * kPi / 4.0) < 0.0);

constexpr bool test_fixed_vec_constexpr() noexcept {
  FixedVec<int, 3> v;
  v.try_push(10);
  v.try_push(20);
  v.try_push(30);
  const bool full_reject = !v.try_push(40);
  v.resize(2);
  return full_reject && v.size() == 2 && v[1] == 20;
}
static_assert(test_fixed_vec_constexpr());

class CountingDetector final : public IBlockDetector2D {
 public:
  explicit CountingDetector(std::atomic<int>& dtor_count) : dtor_count_(dtor_count) {}
  ~CountingDetector() override { dtor_count_.fetch_add(1); }
  std::string_view backend_name() const noexcept override { return "counting"; }
  bool detect(
      const std::span<const uint8_t> /*bytes*/,
      const int /*w*/,
      const int /*h*/,
      const int /*step*/,
      const ColorId color,
      FixedVec<Detection2D, 16>& out,
      const bool /*is_rgb*/) noexcept override {
    out.clear();
    Detection2D d;
    d.color = color;
    d.confidence = 1.0f;
    out.try_push(d);
    return true;
  }

 private:
  std::atomic<int>& dtor_count_;
};

std::string cfg_path(const char* name) {
  return std::string(M3PRO_TEST_CONFIG_DIR) + "/" + name;
}

}  // namespace

TEST(CoreTypesTest, Se3PoseTracerAndMetricsCoverage) {
  const auto p_pos_gimbal = SE3Pose::from_rpy_xyz(0.1, kPi * 0.5, 0.0, Eigen::Vector3d(1, 2, 3));
  EXPECT_TRUE(p_pos_gimbal.is_valid());
  EXPECT_NEAR(p_pos_gimbal.rpy().y(), kPi * 0.5, 1e-6);

  const auto p_neg_gimbal = SE3Pose::from_rpy_xyz(0.1, -kPi * 0.5, 0.0, Eigen::Vector3d(0, 0, 1));
  EXPECT_NEAR(p_neg_gimbal.rpy().y(), -kPi * 0.5, 1e-6);

  SE3Pose bad;
  bad.rot = Eigen::Matrix3d::Zero();
  EXPECT_FALSE(bad.is_valid());

  NullTracer null_tr;
  null_tr.record(TraceEvent{1, 0, 10, StageId::kIdle, StatusCode::kOk, {}});

  RingBufferTracer<4> ring;
  for (uint32_t i = 0; i < 6; ++i) {
    ring.record(TraceEvent{9, i, i * 10ULL, StageId::kAcquireTarget, StatusCode::kOk, {}});
  }
  EXPECT_EQ(ring.total_recorded(), 6u);
  std::array<TraceEvent, 4> recent{};
  ASSERT_EQ(ring.copy_recent(recent), 4u);
  EXPECT_EQ(recent[0].seq, 2u);
  EXPECT_EQ(recent[3].seq, 5u);
  ring.clear();
  EXPECT_EQ(ring.total_recorded(), 0u);

  PipelineMetrics m;
  m.record_frame_latency(100);
  m.record_frame_latency(500);
  m.record_frame_latency(200);
  EXPECT_EQ(m.last_frame_latency_ns.load(), 200u);
  EXPECT_EQ(m.max_frame_latency_ns.load(), 500u);
  m.reset();
  EXPECT_EQ(m.max_frame_latency_ns.load(), 0u);
}

TEST(SmartPtrTest, SharedCollaboratorLifetimeAndUniquePtrPolymorphism) {
  const auto cal = load_and_validate_calibration(
      cfg_path("M3Pro.urdf"), cfg_path("offset_value.yaml"), cfg_path("manipulator_config.yaml"));
  ASSERT_TRUE(cal.ok);

  std::weak_ptr<M3ProKinematics> weak_kin;
  std::weak_ptr<CollisionGuard> weak_guard;
  std::weak_ptr<GraspIkSolver> weak_ik;

  ArmStateEstimator est;
  GraspSupervisor sup;

  {
    const auto kin = std::make_shared<M3ProKinematics>();
    ASSERT_TRUE(kin->init_from_urdf(cfg_path("M3Pro.urdf"), cal.value).ok);
    const auto guard = std::make_shared<CollisionGuard>();
    const auto ik = std::make_shared<GraspIkSolver>();
    ik->init(kin, guard);

    weak_kin = kin;
    weak_guard = guard;
    weak_ik = ik;

    est.init(kin, 100);
    sup.init(kin, ik, guard, nullptr, nullptr, nullptr, nullptr, GraspSupervisorConfig{});
    EXPECT_GE(kin.use_count(), 3);
    EXPECT_GE(guard.use_count(), 3);
    EXPECT_EQ(ik.use_count(), 2);
  }

  // Caller local shared_ptrs went out of scope, yet owners keep objects alive and valid.
  EXPECT_FALSE(weak_kin.expired());
  EXPECT_FALSE(weak_guard.expired());
  EXPECT_FALSE(weak_ik.expired());

  ArmConfigurationSnapshot snap;
  ASSERT_TRUE(est.snapshot(200, snap));
  EXPECT_NEAR(snap.kin_deg[1], 130.0, 1e-6);

  // Re-initializing releases ownership cleanly -> weak_ptrs expire with zero leaks.
  sup.init(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, GraspSupervisorConfig{});
  est.init(nullptr, 0);
  EXPECT_TRUE(weak_kin.expired());
  EXPECT_TRUE(weak_guard.expired());
  EXPECT_TRUE(weak_ik.expired());

  // Verify polymorphic std::unique_ptr ownership transfer and deterministic RAII cleanup.
  std::atomic<int> dtor_count{0};
  {
    std::unique_ptr<IBlockDetector2D> det = std::make_unique<CountingDetector>(dtor_count);
    FixedVec<Detection2D, 16> out;
    ASSERT_TRUE(det->detect({}, 0, 0, 0, ColorId::kOrange, out, false));
    EXPECT_EQ(out[0].color, ColorId::kOrange);
    std::unique_ptr<IBlockDetector2D> moved = std::move(det);
    EXPECT_EQ(det, nullptr);
    EXPECT_EQ(dtor_count.load(), 0);
  }
  EXPECT_EQ(dtor_count.load(), 1);
}
