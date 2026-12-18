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

/**
 *  Pre-allocated integer-arithmetic HSV color thresholder, 3x3 morphological cleaner,
 *  and 4-connected BFS component detector guaranteeing zero hot-path heap allocations.
 */
class ZeroAllocHsvDetector final : public IBlockDetector2D {
 public:
  /** Construct an unconfigured HSV detector requiring configure() before hot-path calls. */
  ZeroAllocHsvDetector() = default;

  /** Return "hsv" backend identifier string. */
  std::string_view backend_name() const noexcept override { return "hsv"; }

  /**
   *  Allocate scratch buffers once at startup or resolution change for zero-alloc detection.
   *  @param  width   Image frame width (px).
   *  @param  height  Image frame height (px).
   *  @param  params  Configured color HSV bands and minimum component pixel areas.
   *  @return Status::success() when dimensions > 0 and buffers are ready.
   */
  Status configure(const int width, const int height, const DetectorParams& params);

  /**
   *  Update detector thresholds in noexcept mode after configure() has allocated matching size.
   *  @param  width   Incoming frame width (px).
   *  @param  height  Incoming frame height (px).
   *  @param  params  Detector parameters.
   *  @return Status::success() if capacity is sufficient, or kInvalidArgument on dimension mismatch.
   */
  Status configure_frame(const int width, const int height, const DetectorParams& params) noexcept override;

  /// Accessors reporting allocation state and configured frame resolution (px).
  bool configured() const noexcept { return width_ > 0 && height_ > 0; }
  int configured_width() const noexcept { return width_; }
  int configured_height() const noexcept { return height_; }

  /**
   *  Threshold pixels matching query_color (or all colors if kAny) and extract BFS components.
   *  @param  image_bytes  Input RGB8 or BGR8 frame bytes.
   *  @param  width        Image width (px).
   *  @param  height       Image height (px).
   *  @param  step_bytes   Row byte stride.
   *  @param  query_color  Target ColorId filter.
   *  @param  out          Output vector receiving sorted/validated Detection2D components.
   *  @param  is_rgb       True for RGB byte order, false for BGR.
   *  @return True if at least one component exceeding min_area_px was found.
   */
  bool detect(
      const std::span<const uint8_t> image_bytes,
      const int width,
      const int height,
      const int step_bytes,
      const ColorId query_color,
      FixedVec<Detection2D, 16>& out,
      const bool is_rgb = false) noexcept override;

  /**
   *  Return the per-pixel uint16_t component label buffer matching Detection2D::component_id.
   *  @return Read-only span of size width * height.
   */
  std::span<const uint16_t> last_component_labels() const noexcept override {
    return std::span<const uint16_t>(label_buf_.data(), label_buf_.size());
  }

  /**
   *  Convert one 8-bit BGR pixel to OpenCV-scaled HSV [H in 0..179, S/V in 0..255] via integers.
   *  @param  b  Blue channel [0..255].
   *  @param  g  Green channel [0..255].
   *  @param  r  Red channel [0..255].
   *  @param  h  Output Hue [0..179].
   *  @param  s  Output Saturation [0..255].
   *  @param  v  Output Value [0..255].
   */
  static void bgr_to_hsv_pixel(
      const uint8_t b,
      const uint8_t g,
      const uint8_t r,
      uint8_t& h,
      uint8_t& s,
      uint8_t& v) noexcept;

 private:
  /** Run HSV mask, 3x3 erode/dilate, and 4-connected BFS for one specific semantic ColorId. */
  void detect_single_color(
      const std::span<const uint8_t> image_bytes,
      const int step_bytes,
      const ColorId cid,
      const bool is_rgb,
      uint16_t& next_label,
      FixedVec<Detection2D, 16>& out) noexcept;

  // Configured frame dimensions (px) and active HSV band parameters.
  int width_{0};
  int height_{0};
  DetectorParams params_{};
  // Pre-allocated image-sized buffers avoiding runtime allocations on image callbacks.
  std::vector<uint8_t> mask_buf_{};
  std::vector<uint8_t> temp_buf_{};
  std::vector<uint16_t> label_buf_{};
  std::vector<int32_t> bfs_queue_{};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_HSV_DETECTOR_HPP_
