#ifndef M3PRO_CORE_PERCEPTION_TYPES_HPP_
#define M3PRO_CORE_PERCEPTION_TYPES_HPP_

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace m3pro::core {

// OpenCV encodes Hue in half-degrees [0, 179] so it fits into uint8_t.
inline constexpr uint8_t kOpenCvHueMax = 179;
// Maximum 8-bit intensity value for Saturation and Value channels.
inline constexpr uint8_t kUint8Max = 255;
// Minimum valid pinhole focal length (px) preventing degenerate deprojection.
inline constexpr double kMinValidFocalPx = 1.0;

/**
 *  Pinhole camera intrinsic parameters matching sensor_msgs/CameraInfo K matrix.
 */
struct CameraIntrinsics {
  // Horizontal focal length fx and vertical focal length fy (pixels).
  double fx{0.0};
  double fy{0.0};
  // Principal optical center coordinates (cx, cy) in image pixels.
  double cx{0.0};
  double cy{0.0};
  // Sensor image dimensions in pixels.
  int width{0};
  int height{0};

  /**
   *  Validate that image geometry and focal lengths represent a usable pinhole model.
   *  @return True if resolution > 0 and focal lengths are finite and exceed kMinValidFocalPx.
   */
  bool valid() const noexcept {
    return width > 0 && height > 0 && std::isfinite(fx) && std::isfinite(fy) &&
           std::isfinite(cx) && std::isfinite(cy) &&
           fx > kMinValidFocalPx && fy > kMinValidFocalPx;
  }
};

/**
 *  Semantic target color query categories supported by HSV and 3D pointcloud detectors.
 */
enum class ColorId : uint8_t {
  kAny = 0,
  kGreen = 1,
  kYellow = 2,
  kRed = 3,
  kBlue = 4,
  kOrange = 5,
  kCount = 6,
};

/**
 *  Convert a ColorId enum value to its lowercase name string.
 *  @param  id  Color filter identifier.
 *  @return Null-terminated string_view naming the color.
 */
constexpr std::string_view color_id_name(const ColorId id) noexcept {
  switch (id) {
    case ColorId::kAny:
      return "any";
    case ColorId::kGreen:
      return "green";
    case ColorId::kYellow:
      return "yellow";
    case ColorId::kRed:
      return "red";
    case ColorId::kBlue:
      return "blue";
    case ColorId::kOrange:
      return "orange";
    case ColorId::kCount:
      return "unknown";
  }
  return "unknown";
}

/** Convert a single ASCII character to lowercase without locale dependence. */
constexpr char ascii_to_lower(const char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

/**
 *  Perform allocation-free case-insensitive ASCII substring search.
 *  @param  haystack  Text buffer to search.
 *  @param  needle    Substring token to locate.
 *  @return True if needle occurs inside haystack ignoring ASCII case.
 */
constexpr bool contains_ascii_icase(
    const std::string_view haystack, const std::string_view needle) noexcept {
  if (needle.empty() || needle.size() > haystack.size()) {
    return false;
  }
  for (std::size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0; j < needle.size(); ++j) {
      if (ascii_to_lower(haystack[i + j]) != ascii_to_lower(needle[j])) {
        match = false;
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  return false;
}

/** Return true if ASCII character is alphabetic [a-zA-Z]. */
constexpr bool is_ascii_alpha(const char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/**
 *  Match a whole ASCII word bounded by non-alphabetic characters, ignoring case.
 *  @param  haystack  Input text string.
 *  @param  word      Whole word token to match.
 *  @return True when word appears with word boundaries on both sides.
 */
constexpr bool contains_word_icase(
    const std::string_view haystack, const std::string_view word) noexcept {
  if (word.empty() || word.size() > haystack.size()) return false;
  for (std::size_t i = 0; i + word.size() <= haystack.size(); ++i) {
    if (i > 0 && is_ascii_alpha(haystack[i - 1])) continue;
    const std::size_t end = i + word.size();
    if (end < haystack.size() && is_ascii_alpha(haystack[end])) continue;
    bool ok = true;
    for (std::size_t j = 0; j < word.size(); ++j) {
      if (ascii_to_lower(haystack[i + j]) != ascii_to_lower(word[j])) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

/**
 *  Detect whether a natural-language detector label names a human body part (safety veto).
 *  @param  text  Detector class label or prompt string.
 *  @return True if text matches human anatomy keywords (hand, finger, person, arm, etc.).
 */
constexpr bool is_human_part_text(const std::string_view text) noexcept {
  for (const std::string_view tok : {"person", "human", "hand", "hands", "finger", "fingers",
      "thumb", "thumbs", "wrist", "arm", "arms", "toe", "toes", "foot", "feet", "leg", "legs", "face"}) {
    if (contains_word_icase(text, tok)) return true;
  }
  return false;
}

/**
 *  Parse the first matching semantic ColorId keyword from a prompt string (kAny if none).
 *  @param  text  Natural-language prompt text.
 *  @return Parsed ColorId value.
 */
constexpr ColorId color_id_from_text(const std::string_view text) noexcept {
  if (contains_ascii_icase(text, "green") || contains_ascii_icase(text, "teal")) {
    return ColorId::kGreen;
  }
  if (contains_ascii_icase(text, "yellow")) {
    return ColorId::kYellow;
  }
  if (contains_ascii_icase(text, "red")) {
    return ColorId::kRed;
  }
  if (contains_ascii_icase(text, "blue")) {
    return ColorId::kBlue;
  }
  if (contains_ascii_icase(text, "orange")) {
    return ColorId::kOrange;
  }
  return ColorId::kAny;
}

/**
 *  Inclusive OpenCV HSV threshold interval [h_lo..h_hi, s_lo..s_hi, v_lo..v_hi].
 */
struct HsvBand {
  // Lower HSV threshold bounds (H in [0,179], S/V in [0,255]).
  uint8_t h_lo{0};
  uint8_t s_lo{0};
  uint8_t v_lo{0};
  // Upper HSV threshold bounds (H in [0,179], S/V in [0,255]).
  uint8_t h_hi{kOpenCvHueMax};
  uint8_t s_hi{kUint8Max};
  uint8_t v_hi{kUint8Max};

  /** Validate lower <= upper on all channels and hue <= kOpenCvHueMax. */
  constexpr bool valid() const noexcept {
    return h_lo <= h_hi && s_lo <= s_hi && v_lo <= v_hi && h_hi <= kOpenCvHueMax;
  }
};

/**
 *  2D image-space bounding box detection emitted by HSV or external open-vocab nodes.
 */
struct Detection2D {
  // Matched semantic color category.
  ColorId color{ColorId::kAny};
  // Pixel bounding box [x1, y1, x2, y2] in image coordinates.
  int x1{0};
  int y1{0};
  int x2{0};
  int y2{0};
  // Bounding box center pixel coordinates (px).
  float cx{0.0f};
  float cy{0.0f};
  // Connected-component foreground area or bbox pixel area (px^2).
  uint32_t area_px{0};
  // Normalized detection confidence in [0, 1].
  float confidence{0.0f};
  // Connected-component mask label ID for exact pixel filtering (0 for external ROIs).
  uint16_t component_id{0};
};

/**
 *  3D target localization and oriented bounding dimensions in base_link and camera frames.
 */
struct BlockMeasurement3D {
  // True when 3D cluster estimation succeeded with sufficient valid depth points.
  bool valid{false};
  // Semantic color ID associated with the cluster or query.
  ColorId color{ColorId::kAny};
  // Estimated graspable centroid [x, y, z] in base_link frame (m).
  Eigen::Vector3d centroid_base{Eigen::Vector3d::Zero()};
  // Estimated centroid [x, y, z] in camera_color_optical_frame (m).
  Eigen::Vector3d centroid_cam{Eigen::Vector3d::Zero()};
  // Euclidean straight-line distance from camera optical origin to centroid (m).
  double euclidean_distance_m{0.0};
  // Planar radial distance sqrt(x^2 + y^2) from base_link origin (m).
  double horizontal_range_m{0.0};
  // Principal major-axis yaw orientation in base_link XY plane (rad).
  double yaw_base_rad{0.0};
  // Principal major horizontal span length_m and orthogonal minor span width_m (m).
  double length_m{0.0};
  double width_m{0.0};
  // Maximum top-surface height coordinate in base_link Z (m).
  double top_z_base_m{0.0};
  // Normalized quality confidence in [0, 1].
  double confidence{0.0};
  // Projected pixel center [u_px, v_px] in color image frame.
  int u_px{0};
  int v_px{0};
  // Number of finite 3D points supporting this measurement.
  uint32_t valid_depth_points{0};
  // Capture monotonic timestamp (ns).
  uint64_t stamp_ns{0};
  // True when border/skin/label heuristics flag a potential human limb.
  bool human_part_suspected{false};
  // Estimated physical object height above detected floor plane (m).
  double height_m{0.0};
};

/**
 *  Planar holonomic mobile-base velocity command in base_link coordinates.
 */
struct Twist2D {
  // Forward longitudinal speed (m/s), lateral leftward speed (m/s), and yaw rate (rad/s).
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

/**
 *  Supported raw ROS depth image pixel encodings.
 */
enum class DepthEncoding : uint8_t {
  k16UC1 = 0,
  k32FC1 = 1,
};

/**
 *  Zero-copy view referencing a ROS depth image buffer without dynamic allocation.
 */
struct DepthImageView {
  // Pointer to start of raw depth buffer.
  const void* data{nullptr};
  // Image width and height (pixels) and row stride (bytes).
  int width{0};
  int height{0};
  int step_bytes{0};
  // Depth sample representation (millimeters uint16 vs. meters float32).
  DepthEncoding encoding{DepthEncoding::k16UC1};

  /** Validate non-null data pointer and positive dimensions/stride. */
  constexpr bool valid() const noexcept {
    return data != nullptr && width > 0 && height > 0 && step_bytes > 0;
  }
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_TYPES_HPP_
