#ifndef M3PRO_CORE_STATUS_HPP_
#define M3PRO_CORE_STATUS_HPP_

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

#include "m3pro/core/fixed_containers.hpp"

namespace m3pro::core {

// Mathematical constant pi (rad).
inline constexpr double kPi = 3.14159265358979323846;
// Half-turn angle in degrees (deg).
inline constexpr double kHalfTurnDeg = 180.0;
// Conversion factor from degrees to radians (rad/deg).
inline constexpr double kDegToRad = kPi / kHalfTurnDeg;
// Conversion factor from radians to degrees (deg/rad).
inline constexpr double kRadToDeg = kHalfTurnDeg / kPi;
// Hardware arm servos center at 90 deg for URDF zero angle (see M3Pro.urdf).
inline constexpr double kUrdfZeroOffsetDeg = 90.0;
// Number of kinematic arm revolute DOFs (base yaw through wrist roll).
inline constexpr std::size_t kNumArmJoints = 5;
// Total number of bus servos in an ArmJoints wire packet (5 arm + 1 gripper).
inline constexpr std::size_t kNumWireServos = 6;
// Total revolute/mimic joints populated into /joint_states for M3Pro.urdf.
inline constexpr std::size_t kNumUrdfJoints = 16;
// Minimum valid hardware servo ID on the serial bus.
inline constexpr uint8_t kMinServoId = 1;
// Hardware servo ID assigned to the parallel-jaw gripper actuator.
inline constexpr uint8_t kGripperServoId = 6;
// Zero-based index of the gripper servo within a 6-element wire command array.
inline constexpr std::size_t kGripperWireIndex = 5;
// Nanoseconds per millisecond (ns/ms).
inline constexpr uint64_t kMsToNs = 1'000'000ULL;
// Nanoseconds per second (ns/s).
inline constexpr uint64_t kSecToNs = 1'000'000'000ULL;
// Conversion factor from nanoseconds to seconds (s/ns).
inline constexpr double kNsToSec = 1e-9;
// Conversion factor from seconds to milliseconds (ms/s).
inline constexpr double kSecToMs = 1000.0;
// Conversion factor from millimeters to meters (m/mm).
inline constexpr double kMmToM = 0.001;
// Conversion factor from meters to millimeters (mm/m).
inline constexpr double kMToMm = 1000.0;

/**
 *  Canonical status codes returned without dynamic allocation across m3pro_core subsystems.
 */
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

/**
 *  Convert a StatusCode enum value to its uppercase diagnostic string identifier.
 *  @param  code  Status code enum value.
 *  @return Null-terminated string_view naming the error/status condition.
 */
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

/**
 *  Stack-allocated result wrapper pairing a status code and fixed detail string with value T.
 */
template <typename T>
struct Result {
  // True when the operation succeeded and value holds a valid result.
  bool ok{false};
  // Machine-readable outcome code.
  StatusCode code{StatusCode::kNotInitialized};
  // Bounded fixed-capacity diagnostic message avoiding heap allocation.
  FixedString<128> detail{};
  // Returned payload when ok is true.
  T value{};

  /**
   *  Construct a successful Result containing the given value.
   *  @param  val  Value to move into the Result payload.
   *  @return Result marked ok with StatusCode::kOk.
   */
  static constexpr Result<T> success(T val) noexcept {
    Result<T> r;
    r.ok = true;
    r.code = StatusCode::kOk;
    r.value = std::move(val);
    return r;
  }

  /**
   *  Construct a failed Result carrying an error code and truncated diagnostic text.
   *  @param  err_code  Failure status code.
   *  @param  msg       Diagnostic detail string copied into FixedString.
   *  @return Result marked failed (!ok) with empty default value.
   */
  static constexpr Result<T> error(const StatusCode err_code, const std::string_view msg) noexcept {
    Result<T> r;
    r.ok = false;
    r.code = err_code;
    r.detail.set(msg);
    return r;
  }
};

/**
 *  Stack-allocated status return type (equivalent to Result<void>) with bounded detail text.
 */
struct Status {
  // True if the operation completed without error.
  bool ok{false};
  // Machine-readable outcome code.
  StatusCode code{StatusCode::kNotInitialized};
  // Bounded fixed-capacity error explanation string.
  FixedString<128> detail{};

  /**
   *  Construct an OK Status with StatusCode::kOk.
   *  @return Status with ok=true.
   */
  static constexpr Status success() noexcept {
    Status s;
    s.ok = true;
    s.code = StatusCode::kOk;
    return s;
  }

  /**
   *  Construct a failed Status carrying an error code and truncated diagnostic message.
   *  @param  err_code  Failure status code.
   *  @param  msg       Diagnostic detail message.
   *  @return Status with ok=false.
   */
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
