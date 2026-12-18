#include "m3pro/core/hsv_detector.hpp"

#include <algorithm>

namespace m3pro::core {

namespace {

template <bool kDilate>
void morph_3x3(const int w, const int h, const uint8_t* src, uint8_t* dst) noexcept {
  std::fill_n(dst, static_cast<std::size_t>(w), static_cast<uint8_t>(0));
  if (h > 1) {
    std::fill_n(dst + static_cast<std::size_t>(h - 1) * static_cast<std::size_t>(w),
                static_cast<std::size_t>(w), static_cast<uint8_t>(0));
  }
  for (int y = 1; y < h - 1; ++y) {
    const int row = y * w;
    dst[row] = 0;
    dst[row + w - 1] = 0;
    for (int x = 1; x < w - 1; ++x) {
      uint8_t acc = kDilate ? 0 : 1;
      for (int dy = -1; dy <= 1; ++dy) {
        const int r = row + dy * w + x;
        if constexpr (kDilate) {
          acc |= src[r - 1] | src[r] | src[r + 1];
        } else {
          acc &= src[r - 1] & src[r] & src[r + 1];
        }
      }
      dst[row + x] = acc;
    }
  }
}

void push_sorted_top16(const Detection2D& det, FixedVec<Detection2D, 16>& out) noexcept {
  if (out.try_push(det)) {
    return;
  }
  std::size_t min_idx = 0;
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (out[i].area_px < out[min_idx].area_px) {
      min_idx = i;
    }
  }
  if (det.area_px > out[min_idx].area_px) {
    out[min_idx] = det;
  }
}

}  // namespace

Status ZeroAllocHsvDetector::configure(
    const int width, const int height, const DetectorParams& params) {
  constexpr int kMaxImageDimPx = 4096;
  if (width <= 0 || height <= 0 || width > kMaxImageDimPx || height > kMaxImageDimPx) {
    return Status::error(StatusCode::kInvalidArgument, "Invalid detector image dimensions");
  }
  if (params.min_area_px == 0 || params.conf_area_px < params.min_area_px) {
    return Status::error(StatusCode::kValidationFailed, "Invalid detector area thresholds");
  }
  const std::size_t n_pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  mask_buf_.assign(n_pixels, 0);
  temp_buf_.assign(n_pixels, 0);
  label_buf_.assign(n_pixels, 0);
  bfs_queue_.assign(n_pixels, 0);
  width_ = width;
  height_ = height;
  params_ = params;
  return Status::success();
}

Status ZeroAllocHsvDetector::configure_frame(
    const int width, const int height, const DetectorParams& params) noexcept {
  if (configured() && width_ == width && height_ == height) {
    return Status::success();
  }
  try {
    return configure(width, height, params);
  } catch (...) {
    return Status::error(StatusCode::kValidationFailed, "HSV detector buffer allocation failed");
  }
}

void ZeroAllocHsvDetector::bgr_to_hsv_pixel(
    const uint8_t b, const uint8_t g, const uint8_t r,
    uint8_t& h, uint8_t& s, uint8_t& v) noexcept {
  constexpr int kHueSectorDeg = 60;
  constexpr int kGreenHueOriginDeg = 120;
  constexpr int kBlueHueOriginDeg = 240;
  constexpr int kFullCircleDeg = 360;
  constexpr int kOpenCvHueScaleDiv = 2;

  // Integer exact RGB -> OpenCV HSV [0..179, 0..255, 0..255] avoiding floating-point division.
  const uint8_t vmax = std::max({r, g, b}), vmin = std::min({r, g, b});
  const uint8_t diff = static_cast<uint8_t>(vmax - vmin);
  v = vmax;
  if (vmax == 0 || diff == 0) {
    s = 0;
    h = 0;
    return;
  }
  s = static_cast<uint8_t>(
      (static_cast<int>(diff) * static_cast<int>(kUint8Max)) / static_cast<int>(vmax));
  int hue_deg = 0;
  if (vmax == r) {
    hue_deg = (kHueSectorDeg * (static_cast<int>(g) - static_cast<int>(b))) / static_cast<int>(diff);
    if (hue_deg < 0) hue_deg += kFullCircleDeg;
  } else if (vmax == g) {
    hue_deg = kGreenHueOriginDeg +
              (kHueSectorDeg * (static_cast<int>(b) - static_cast<int>(r))) / static_cast<int>(diff);
  } else {
    hue_deg = kBlueHueOriginDeg +
              (kHueSectorDeg * (static_cast<int>(r) - static_cast<int>(g))) / static_cast<int>(diff);
  }
  // OpenCV packs [0, 360) deg hue into uint8_t [0, 179] by dividing by 2.
  h = static_cast<uint8_t>(
      std::clamp(hue_deg / kOpenCvHueScaleDiv, 0, static_cast<int>(kOpenCvHueMax)));
}

void ZeroAllocHsvDetector::detect_single_color(
    const std::span<const uint8_t> image_bytes, const int step_bytes, const ColorId cid,
    const bool is_rgb, uint16_t& next_label, FixedVec<Detection2D, 16>& out) noexcept {
  constexpr int kRgbChannels = 3;
  // Cap uint16_t component IDs just below UINT16_MAX to guarantee overflow safety.
  constexpr uint16_t kMaxComponentLabel = 65500;
  const auto& bands = params_.color_bands.bands[static_cast<std::size_t>(cid)];
  if (bands.empty()) {
    return;
  }
  const int w = width_, h = height_;
  uint8_t* const mask = mask_buf_.data();
  uint8_t* const tmp = temp_buf_.data();
  for (int y = 0; y < h; ++y) {
    const uint8_t* const row_ptr = image_bytes.data() + static_cast<std::size_t>(y) * step_bytes;
    uint8_t* const mask_row = mask + static_cast<std::size_t>(y) * w;
    for (int x = 0; x < w; ++x) {
      uint8_t hv = 0, sv = 0, vv = 0, hit = 0;
      const int base = x * kRgbChannels;
      bgr_to_hsv_pixel(row_ptr[base + (is_rgb ? 2 : 0)], row_ptr[base + 1],
                       row_ptr[base + (is_rgb ? 0 : 2)], hv, sv, vv);
      for (std::size_t bi = 0; bi < bands.size() && hit == 0; ++bi) {
        const HsvBand& bd = bands[bi];
        if (hv >= bd.h_lo && hv <= bd.h_hi && sv >= bd.s_lo && sv <= bd.s_hi &&
            vv >= bd.v_lo && vv <= bd.v_hi) hit = 1;
      }
      mask_row[x] = hit;
    }
  }
  // Morphological open then close (erode->dilate->dilate->erode) denoises and fills holes.
  morph_3x3<false>(w, h, mask, tmp);
  morph_3x3<true>(w, h, tmp, mask);
  morph_3x3<true>(w, h, mask, tmp);
  morph_3x3<false>(w, h, tmp, mask);

  // Label 4-connected foreground regions via fixed bfs_queue_ without heap growth.
  uint16_t* const labels = label_buf_.data();
  int32_t* const queue = bfs_queue_.data();
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int idx = y * w + x;
      if (mask[idx] == 0 || labels[idx] != 0) {
        continue;
      }
      if (next_label >= kMaxComponentLabel) {
        return;
      }
      const uint16_t cur_label = next_label++;
      int q_head = 0, q_tail = 0, min_x = x, max_x = x, min_y = y, max_y = y;
      uint64_t sum_x = 0, sum_y = 0;
      uint32_t area = 0;
      labels[idx] = cur_label;
      queue[q_tail++] = idx;
      while (q_head < q_tail) {
        const int cur = queue[q_head++], cy = cur / w, cx = cur - cy * w;
        ++area;
        sum_x += static_cast<uint64_t>(cx);
        sum_y += static_cast<uint64_t>(cy);
        min_x = std::min(min_x, cx); max_x = std::max(max_x, cx);
        min_y = std::min(min_y, cy); max_y = std::max(max_y, cy);
        for (const int nb : {(cx > 0) ? cur - 1 : -1, (cx + 1 < w) ? cur + 1 : -1,
                             (cy > 0) ? cur - w : -1, (cy + 1 < h) ? cur + w : -1}) {
          if (nb >= 0 && mask[nb] != 0 && labels[nb] == 0) {
            labels[nb] = cur_label;
            queue[q_tail++] = nb;
          }
        }
      }
      if (area >= params_.min_area_px) {
        const float farea = static_cast<float>(area);
        const float conf = std::clamp(farea / static_cast<float>(params_.conf_area_px), 0.0f, 1.0f);
        push_sorted_top16(
            Detection2D{cid, min_x, min_y, max_x, max_y, static_cast<float>(sum_x) / farea,
                        static_cast<float>(sum_y) / farea, area, conf, cur_label},
            out);
      }
    }
  }
}

bool ZeroAllocHsvDetector::detect(
    const std::span<const uint8_t> image_bytes, const int width, const int height,
    const int step_bytes, const ColorId query_color, FixedVec<Detection2D, 16>& out,
    const bool is_rgb) noexcept {
  constexpr int kRgbChannels = 3;
  out.clear();
  if (!configured() || width != width_ || height != height_ ||
      step_bytes < width * kRgbChannels ||
      image_bytes.size() < static_cast<std::size_t>(height - 1) * step_bytes + width * kRgbChannels) {
    return false;
  }
  std::fill(label_buf_.begin(), label_buf_.end(), static_cast<uint16_t>(0));
  uint16_t next_label = 1;
  if (query_color == ColorId::kAny) {
    for (uint8_t c = static_cast<uint8_t>(ColorId::kGreen);
         c < static_cast<uint8_t>(ColorId::kCount); ++c) {
      detect_single_color(image_bytes, step_bytes, static_cast<ColorId>(c), is_rgb, next_label, out);
    }
  } else if (static_cast<uint8_t>(query_color) < static_cast<uint8_t>(ColorId::kCount)) {
    detect_single_color(image_bytes, step_bytes, query_color, is_rgb, next_label, out);
  }
  std::sort(out.begin(), out.end(), [](const Detection2D& a, const Detection2D& b) {
    return (a.confidence != b.confidence) ? (a.confidence > b.confidence) : (a.area_px > b.area_px);
  });
  return !out.empty();
}

}  // namespace m3pro::core
