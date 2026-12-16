#ifndef M3PRO_CORE_HSV_DETECTOR_HPP_
#define M3PRO_CORE_HSV_DETECTOR_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "m3pro/core/calibration.hpp"
#include "m3pro/core/fixed_containers.hpp"
#include "m3pro/core/perception_interfaces.hpp"
#include "m3pro/core/perception_types.hpp"
#include "m3pro/core/types.hpp"

namespace m3pro::core {

class ZeroAllocHsvDetector final : public IBlockDetector2D {
 public:
  ZeroAllocHsvDetector() = default;

  std::string_view backend_name() const noexcept override { return "hsv"; }
  Status configure(const int width, const int height, const DetectorParams& params);
  Status configure_frame(const int width, const int height, const DetectorParams& params) noexcept override;
  bool configured() const noexcept { return width_ > 0 && height_ > 0; }
  int configured_width() const noexcept { return width_; }
  int configured_height() const noexcept { return height_; }

  bool detect(
      const std::span<const uint8_t> image_bytes,
      const int width,
      const int height,
      const int step_bytes,
      const ColorId query_color,
      FixedVec<Detection2D, 16>& out,
      const bool is_rgb = false) noexcept override;

  std::span<const uint16_t> last_component_labels() const noexcept override {
    return std::span<const uint16_t>(label_buf_.data(), label_buf_.size());
  }

  static void bgr_to_hsv_pixel(
      const uint8_t b,
      const uint8_t g,
      const uint8_t r,
      uint8_t& h,
      uint8_t& s,
      uint8_t& v) noexcept;

 private:
  void detect_single_color(
      const std::span<const uint8_t> image_bytes,
      const int step_bytes,
      const ColorId cid,
      const bool is_rgb,
      uint16_t& next_label,
      FixedVec<Detection2D, 16>& out) noexcept;

  int width_{0};
  int height_{0};
  DetectorParams params_{};
  std::vector<uint8_t> mask_buf_{};
  std::vector<uint8_t> temp_buf_{};
  std::vector<uint16_t> label_buf_{};
  std::vector<int32_t> bfs_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_HSV_DETECTOR_HPP_
