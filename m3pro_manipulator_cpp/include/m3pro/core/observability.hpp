#ifndef M3PRO_CORE_OBSERVABILITY_HPP_
#define M3PRO_CORE_OBSERVABILITY_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "m3pro/core/types.hpp"

namespace m3pro::core {

enum class StageId : uint8_t {
  kIdle = 0,
  kAcquireTarget,
  kDepthDeproject,
  kPcaPose,
  kSolveIk,
  kBaseApproach,
  kSettleRemeasure,
  kPregrasp,
  kDescendGrasp,
  kCloseGripper,
  kCompliantGrip,
  kLift,
  kVerifyJaws,
  kHoldLifted,
  kPlacePregrasp,
  kPlaceDescend,
  kPlaceRelease,
  kReturnHome,
  kLowerAbandon,
  kReleaseAbandon,
  kSafetyReject,
  kDone,
  kAbort,
  kFailed,
};

constexpr std::string_view stage_id_name(const StageId stage) noexcept {
  switch (stage) {
    case StageId::kIdle:
      return "IDLE";
    case StageId::kAcquireTarget:
      return "ACQUIRE_TARGET";
    case StageId::kDepthDeproject:
      return "DEPTH_DEPROJECT";
    case StageId::kPcaPose:
      return "PCA_POSE";
    case StageId::kSolveIk:
      return "SOLVE_IK";
    case StageId::kBaseApproach:
      return "BASE_APPROACH";
    case StageId::kSettleRemeasure:
      return "SETTLE_REMEASURE";
    case StageId::kPregrasp:
      return "PREGRASP";
    case StageId::kDescendGrasp:
      return "DESCEND_GRASP";
    case StageId::kCloseGripper:
      return "CLOSE_GRIPPER";
    case StageId::kCompliantGrip:
      return "COMPLIANT_GRIP";
    case StageId::kLift:
      return "LIFT";
    case StageId::kVerifyJaws:
      return "VERIFY_JAWS";
    case StageId::kHoldLifted:
      return "HOLD_LIFTED";
    case StageId::kPlacePregrasp:
      return "PLACE_PREGRASP";
    case StageId::kPlaceDescend:
      return "PLACE_DESCEND";
    case StageId::kPlaceRelease:
      return "PLACE_RELEASE";
    case StageId::kReturnHome:
      return "RETURN_HOME";
    case StageId::kLowerAbandon:
      return "LOWER_ABANDON";
    case StageId::kReleaseAbandon:
      return "RELEASE_ABANDON";
    case StageId::kSafetyReject:
      return "SAFETY_REJECT";
    case StageId::kDone:
      return "DONE";
    case StageId::kAbort:
      return "ABORT";
    case StageId::kFailed:
      return "FAILED";
  }
  return "UNKNOWN";
}

inline constexpr std::size_t kTracePayloadSlots = 4;
inline constexpr std::size_t kDefaultTraceCapacity = 1024;

// Compact POD trace record so hotpath instrumentation avoids heap allocations.
struct TraceEvent {
  uint64_t trace_id{0};
  uint32_t seq{0};
  uint64_t t_ns{0};
  StageId stage{StageId::kIdle};
  StatusCode status{StatusCode::kOk};
  std::array<double, kTracePayloadSlots> values{};
};

class ITracer {
 public:
  virtual ~ITracer() = default;
  virtual void record(const TraceEvent& event) noexcept = 0;
};

class NullTracer final : public ITracer {
 public:
  void record(const TraceEvent& /*event*/) noexcept override {}
};

// Overwriting ring-buffer tracer; power-of-two capacity enables fast mask wrap-around.
template <std::size_t Capacity = kDefaultTraceCapacity>
class RingBufferTracer final : public ITracer {
  static_assert((Capacity & (Capacity - 1)) == 0 && Capacity > 0,
                "RingBufferTracer Capacity must be a non-zero power of two.");

 public:
  void record(const TraceEvent& event) noexcept override {
    const uint64_t idx = write_index_.fetch_add(1, std::memory_order_relaxed);
    slots_[idx & (Capacity - 1)] = event;
    published_count_.fetch_add(1, std::memory_order_release);
  }

  uint64_t total_recorded() const noexcept {
    return published_count_.load(std::memory_order_acquire);
  }

  std::size_t copy_recent(const std::span<TraceEvent> out) const noexcept {
    const uint64_t total = published_count_.load(std::memory_order_acquire);
    const std::size_t available = static_cast<std::size_t>(std::min<uint64_t>(total, Capacity));
    const std::size_t count = std::min(available, out.size());
    const uint64_t start = total - count;
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = slots_[(start + i) & (Capacity - 1)];
    }
    return count;
  }

  void clear() noexcept {
    write_index_.store(0, std::memory_order_relaxed);
    published_count_.store(0, std::memory_order_release);
  }

 private:
  std::array<TraceEvent, Capacity> slots_{};
  std::atomic<uint64_t> write_index_{0};
  std::atomic<uint64_t> published_count_{0};
};

struct PipelineMetrics {
  std::atomic<uint64_t> frames_processed{0};
  std::atomic<uint64_t> detections_valid{0};
  std::atomic<uint64_t> ik_queries{0};
  std::atomic<uint64_t> ik_successes{0};
  std::atomic<uint64_t> grasp_attempts{0};
  std::atomic<uint64_t> grasp_successes{0};
  std::atomic<uint64_t> grasp_failures{0};
  std::atomic<uint64_t> safety_rejections{0};
  std::atomic<uint64_t> compliant_load_stops{0};
  std::atomic<uint64_t> command_conflicts{0};
  std::atomic<uint64_t> watchdog_stops{0};
  std::atomic<uint64_t> last_frame_latency_ns{0};
  std::atomic<uint64_t> max_frame_latency_ns{0};

  void record_frame_latency(const uint64_t ns) noexcept {
    last_frame_latency_ns.store(ns, std::memory_order_relaxed);
    uint64_t prev = max_frame_latency_ns.load(std::memory_order_relaxed);
    while (ns > prev &&
           !max_frame_latency_ns.compare_exchange_weak(
               prev, ns, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
  }

  void reset() noexcept {
    frames_processed.store(0, std::memory_order_relaxed);
    detections_valid.store(0, std::memory_order_relaxed);
    ik_queries.store(0, std::memory_order_relaxed);
    ik_successes.store(0, std::memory_order_relaxed);
    grasp_attempts.store(0, std::memory_order_relaxed);
    grasp_successes.store(0, std::memory_order_relaxed);
    grasp_failures.store(0, std::memory_order_relaxed);
    safety_rejections.store(0, std::memory_order_relaxed);
    compliant_load_stops.store(0, std::memory_order_relaxed);
    command_conflicts.store(0, std::memory_order_relaxed);
    watchdog_stops.store(0, std::memory_order_relaxed);
    last_frame_latency_ns.store(0, std::memory_order_relaxed);
    max_frame_latency_ns.store(0, std::memory_order_relaxed);
  }
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_OBSERVABILITY_HPP_
