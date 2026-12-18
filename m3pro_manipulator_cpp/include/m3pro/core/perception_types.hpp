#ifndef M3PRO_CORE_PERCEPTION_TYPES_HPP_
#define M3PRO_CORE_PERCEPTION_TYPES_HPP_

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace m3pro::core {

// OpenCV stores hue in half-degrees [0, 179] to fit in uint8_t.
inline constexpr uint8_t kOpenCvHueMax = 179;
inline constexpr uint8_t kUint8Max = 255;
inline constexpr double kMinValidFocalPx = 1.0;

struct CameraIntrinsics {
  double fx{0.0};
  double fy{0.0};
  double cx{0.0};
  double cy{0.0};
  int width{0};
  int height{0};

  bool valid() const noexcept {
    return width > 0 && height > 0 && std::isfinite(fx) && std::isfinite(fy) &&
           std::isfinite(cx) && std::isfinite(cy) &&
           fx > kMinValidFocalPx && fy > kMinValidFocalPx;
  }
};

enum class ColorId : uint8_t {
  kAny = 0,
  kGreen = 1,
  kYellow = 2,
  kRed = 3,
  kBlue = 4,
  kOrange = 5,
  kCount = 6,
};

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

constexpr char ascii_to_lower(const char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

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

constexpr bool is_ascii_alpha(const char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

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

constexpr bool is_human_part_text(const std::string_view text) noexcept {
  for (const std::string_view tok : {"person", "human", "hand", "hands", "finger", "fingers",
      "thumb", "thumbs", "wrist", "arm", "arms", "toe", "toes", "foot", "feet", "leg", "legs", "face"}) {
    if (contains_word_icase(text, tok)) return true;
  }
  return false;
}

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

struct HsvBand {
  uint8_t h_lo{0};
  uint8_t s_lo{0};
  uint8_t v_lo{0};
  uint8_t h_hi{kOpenCvHueMax};
  uint8_t s_hi{kUint8Max};
  uint8_t v_hi{kUint8Max};

  constexpr bool valid() const noexcept {
    return h_lo <= h_hi && s_lo <= s_hi && v_lo <= v_hi && h_hi <= kOpenCvHueMax;
  }
};

struct Detection2D {
  ColorId color{ColorId::kAny};
  int x1{0};
  int y1{0};
  int x2{0};
  int y2{0};
  float cx{0.0f};
  float cy{0.0f};
  uint32_t area_px{0};
  float confidence{0.0f};
  uint16_t component_id{0};
};

struct BlockMeasurement3D {
  bool valid{false};
  ColorId color{ColorId::kAny};
  Eigen::Vector3d centroid_base{Eigen::Vector3d::Zero()};
  Eigen::Vector3d centroid_cam{Eigen::Vector3d::Zero()};
  double euclidean_distance_m{0.0};
  double horizontal_range_m{0.0};
  double yaw_base_rad{0.0};
  double length_m{0.0};
  double width_m{0.0};
  double top_z_base_m{0.0};
  double confidence{0.0};
  int u_px{0};
  int v_px{0};
  uint32_t valid_depth_points{0};
  uint64_t stamp_ns{0};
  bool human_part_suspected{false};
  double height_m{0.0};
};

struct Twist2D {
  double vx{0.0};
  double vy{0.0};
  double wz{0.0};
};

enum class DepthEncoding : uint8_t {
  k16UC1 = 0,
  k32FC1 = 1,
};

struct DepthImageView {
  const void* data{nullptr};
  int width{0};
  int height{0};
  int step_bytes{0};
  DepthEncoding encoding{DepthEncoding::k16UC1};

  constexpr bool valid() const noexcept {
    return data != nullptr && width > 0 && height > 0 && step_bytes > 0;
  }
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_PERCEPTION_TYPES_HPP_
