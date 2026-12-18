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

/**
 *  Granular pipeline stage identifiers stamped into zero-allocation trace events.
 */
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

/**
 *  Convert a StageId enum value to its uppercase trace label string.
 *  @param  stage  Pipeline stage identifier.
 *  @return Null-terminated string_view naming the stage.
 */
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

// Number of scalar numeric slots embedded per TraceEvent record.
inline constexpr std::size_t kTracePayloadSlots = 4;
// Default power-of-two capacity for RingBufferTracer event history.
inline constexpr std::size_t kDefaultTraceCapacity = 1024;

/**
 *  Fixed-size POD trace record enabling allocation-free telemetry on real-time paths.
 */
struct TraceEvent {
  // Mission trace sequence identifier separating pick attempts.
  uint64_t trace_id{0};
  // Monotonic per-trace sequence number.
  uint32_t seq{0};
  // Steady monotonic capture timestamp (ns).
  uint64_t t_ns{0};
  // Active pipeline stage when recorded.
  StageId stage{StageId::kIdle};
  // Outcome status associated with this stage event.
  StatusCode status{StatusCode::kOk};
  // Stage-specific numeric telemetry payload slots (poses, currents, errors).
  std::array<double, kTracePayloadSlots> values{};
};

/**
 *  Abstract real-time event tracing sink port (NullTracer in tests or RingBufferTracer live).
 */
class ITracer {
 public:
  /** Virtual destructor for trace sink implementations. */
  virtual ~ITracer() = default;

  /**
   *  Append a single TraceEvent record without dynamic allocation or blocking.
   *  @param  event  Compact POD trace event to store.
   */
  virtual void record(const TraceEvent& event) noexcept = 0;
};

/**
 *  No-op ITracer discarding events in O(1) when tracing overhead is disabled.
 */
class NullTracer final : public ITracer {
 public:
  /** Discard incoming trace event with zero side effects. */
  void record(const TraceEvent& /*event*/) noexcept override {}
};

/**
 *  Fixed-capacity overwriting ring-buffer tracer indexed modulo a power-of-two Capacity.
 */
template <std::size_t Capacity = kDefaultTraceCapacity>
class RingBufferTracer final : public ITracer {
  static_assert((Capacity & (Capacity - 1)) == 0 && Capacity > 0,
                "RingBufferTracer Capacity must be a non-zero power of two.");

 public:
  /**
   *  Write an event into the circular slot array via bitmask indexing.
   *  @param  event  POD trace event to record.
   */
  void record(const TraceEvent& event) noexcept override {
    const uint64_t idx = write_index_.fetch_add(1, std::memory_order_relaxed);
    slots_[idx & (Capacity - 1)] = event;
    published_count_.fetch_add(1, std::memory_order_release);
  }

  /**
   *  Return cumulative total count of events written since startup or clear().
   *  @return Total recorded event count.
   */
  uint64_t total_recorded() const noexcept {
    return published_count_.load(std::memory_order_acquire);
  }

  /**
   *  Copy the most recent recorded events in chronological order into an output span.
   *  @param  out  Pre-allocated destination buffer span.
   *  @return Number of TraceEvent entries copied into out.
   */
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

  /**
   *  Reset ring-buffer write cursor and published event counter to zero.
   */
  void clear() noexcept {
    write_index_.store(0, std::memory_order_relaxed);
    published_count_.store(0, std::memory_order_release);
  }

 private:
  // Pre-allocated circular array holding recent TraceEvent records.
  std::array<TraceEvent, Capacity> slots_{};
  // Monotonic slot reservation cursor.
  std::atomic<uint64_t> write_index_{0};
  // Monotonic published event count synchronized with acquire/release reads.
  std::atomic<uint64_t> published_count_{0};
};

/**
 *  Lock-free atomic runtime counters and latency gauges exposed on /diagnostics.
 */
struct PipelineMetrics {
  // Cumulative sensor callbacks processed, valid detections, IK queries/successes, and grasps.
  std::atomic<uint64_t> frames_processed{0};
  std::atomic<uint64_t> detections_valid{0};
  std::atomic<uint64_t> ik_queries{0};
  std::atomic<uint64_t> ik_successes{0};
  std::atomic<uint64_t> grasp_attempts{0};
  std::atomic<uint64_t> grasp_successes{0};
  std::atomic<uint64_t> grasp_failures{0};
  // Safety enforcement counters (collision/width/overload vetoes, compliant stops, conflicts).
  std::atomic<uint64_t> safety_rejections{0};
  std::atomic<uint64_t> compliant_load_stops{0};
  std::atomic<uint64_t> command_conflicts{0};
  std::atomic<uint64_t> watchdog_stops{0};
  // Frame processing latency gauges in nanoseconds.
  std::atomic<uint64_t> last_frame_latency_ns{0};
  std::atomic<uint64_t> max_frame_latency_ns{0};

  /**
   *  Update latest frame latency and lock-free CAS high-water max latency gauge (ns).
   *  @param  ns  Measured frame processing latency in nanoseconds.
   */
  void record_frame_latency(const uint64_t ns) noexcept {
    last_frame_latency_ns.store(ns, std::memory_order_relaxed);
    uint64_t prev = max_frame_latency_ns.load(std::memory_order_relaxed);
    while (ns > prev &&
           !max_frame_latency_ns.compare_exchange_weak(
               prev, ns, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
  }

  /**
   *  Zero all metric counters and latency gauges atomically.
   */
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
