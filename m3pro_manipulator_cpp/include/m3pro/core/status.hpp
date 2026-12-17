#ifndef M3PRO_CORE_STATUS_HPP_
#define M3PRO_CORE_STATUS_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

#include "m3pro/core/fixed_containers.hpp"

namespace m3pro::core {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kHalfTurnDeg = 180.0;
inline constexpr double kDegToRad = kPi / kHalfTurnDeg;
inline constexpr double kRadToDeg = kHalfTurnDeg / kPi;
// Hardware arm servos center at 90 deg for URDF zero angle (see M3Pro.urdf).
inline constexpr double kUrdfZeroOffsetDeg = 90.0;
inline constexpr std::size_t kNumArmJoints = 5;
inline constexpr std::size_t kNumWireServos = 6;
// M3Pro.urdf lists 16 revolute/mimic joints: 5 arm + 6 gripper/mimic + 5 camera/wheel zero-limit.
inline constexpr std::size_t kNumUrdfJoints = 16;
inline constexpr uint8_t kMinServoId = 1;
inline constexpr uint8_t kGripperServoId = 6;
inline constexpr std::size_t kGripperWireIndex = 5;
inline constexpr uint64_t kMsToNs = 1'000'000ULL;
inline constexpr uint64_t kSecToNs = 1'000'000'000ULL;
inline constexpr double kNsToSec = 1e-9;
inline constexpr double kSecToMs = 1000.0;
inline constexpr double kMmToM = 0.001;
inline constexpr double kMToMm = 1000.0;

enum class StatusCode : uint8_t {
  kOk = 0,
  kInvalidArgument,
  kFileNotFound,
  kParseError,
  kValidationFailed,
  kOutOfRange,
  kUnreachable,
  kNoDetection,
  kInvalidDepth,
  kNotInitialized,
  kTimeout,
  kAborted,
  kVerifyFailed,
  kSelfCollision,
  kStallAbandon,
  kObjectTooWide,
  kTelemetryStale,
  kCommandConflict,
  kLiftOverload,
  kHumanPartVeto,
};

constexpr std::string_view status_code_name(const StatusCode code) noexcept {
  switch (code) {
    case StatusCode::kOk:
      return "OK";
    case StatusCode::kInvalidArgument:
      return "INVALID_ARGUMENT";
    case StatusCode::kFileNotFound:
      return "FILE_NOT_FOUND";
    case StatusCode::kParseError:
      return "PARSE_ERROR";
    case StatusCode::kValidationFailed:
      return "VALIDATION_FAILED";
    case StatusCode::kOutOfRange:
      return "OUT_OF_RANGE";
    case StatusCode::kUnreachable:
      return "UNREACHABLE";
    case StatusCode::kNoDetection:
      return "NO_DETECTION";
    case StatusCode::kInvalidDepth:
      return "INVALID_DEPTH";
    case StatusCode::kNotInitialized:
      return "NOT_INITIALIZED";
    case StatusCode::kTimeout:
      return "TIMEOUT";
    case StatusCode::kAborted:
      return "ABORTED";
    case StatusCode::kVerifyFailed:
      return "VERIFY_FAILED";
    case StatusCode::kSelfCollision:
      return "SELF_COLLISION";
    case StatusCode::kStallAbandon:
      return "STALL_ABANDON";
    case StatusCode::kObjectTooWide:
      return "OBJECT_TOO_WIDE";
    case StatusCode::kTelemetryStale:
      return "TELEMETRY_STALE";
    case StatusCode::kCommandConflict:
      return "COMMAND_CONFLICT";
    case StatusCode::kLiftOverload:
      return "LIFT_OVERLOAD";
    case StatusCode::kHumanPartVeto:
      return "HUMAN_PART_VETO";
  }
  return "UNKNOWN";
}

template <typename T>
struct Result {
  bool ok{false};
  StatusCode code{StatusCode::kNotInitialized};
  FixedString<128> detail{};
  T value{};

  static constexpr Result<T> success(T val) noexcept {
    Result<T> r;
    r.ok = true;
    r.code = StatusCode::kOk;
    r.value = std::move(val);
    return r;
  }

  static constexpr Result<T> error(const StatusCode err_code, const std::string_view msg) noexcept {
    Result<T> r;
    r.ok = false;
    r.code = err_code;
    r.detail.set(msg);
    return r;
  }
};

struct Status {
  bool ok{false};
  StatusCode code{StatusCode::kNotInitialized};
  FixedString<128> detail{};

  static constexpr Status success() noexcept {
    Status s;
    s.ok = true;
    s.code = StatusCode::kOk;
    return s;
  }

  static constexpr Status error(const StatusCode err_code, const std::string_view msg) noexcept {
    Status s;
    s.ok = false;
    s.code = err_code;
    s.detail.set(msg);
    return s;
  }
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_STATUS_HPP_
