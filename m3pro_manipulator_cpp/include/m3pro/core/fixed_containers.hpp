#ifndef M3PRO_CORE_FIXED_CONTAINERS_HPP_
#define M3PRO_CORE_FIXED_CONTAINERS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace m3pro::core {

// Fixed-capacity stack vector guaranteeing zero dynamic allocations on real-time paths.
template <typename T, std::size_t MaxN>
class FixedVec {
 public:
  using value_type = T;
  using iterator = T*;
  using const_iterator = const T*;

  constexpr FixedVec() noexcept = default;

  constexpr void clear() noexcept { size_ = 0; }
  constexpr bool empty() const noexcept { return size_ == 0; }
  constexpr bool full() const noexcept { return size_ >= MaxN; }
  constexpr std::size_t size() const noexcept { return size_; }
  static constexpr std::size_t capacity() noexcept { return MaxN; }

  constexpr bool try_push(const T& value) noexcept {
    if (size_ >= MaxN) {
      return false;
    }
    data_[size_++] = value;
    return true;
  }

  constexpr void resize(const std::size_t n) noexcept {
    size_ = (n <= MaxN) ? n : MaxN;
  }

  constexpr T& operator[](const std::size_t idx) noexcept { return data_[idx]; }
  constexpr const T& operator[](const std::size_t idx) const noexcept { return data_[idx]; }

  constexpr T* data() noexcept { return data_.data(); }
  constexpr const T* data() const noexcept { return data_.data(); }

  constexpr iterator begin() noexcept { return data_.data(); }
  constexpr iterator end() noexcept { return data_.data() + size_; }
  constexpr const_iterator begin() const noexcept { return data_.data(); }
  constexpr const_iterator end() const noexcept { return data_.data() + size_; }

  constexpr std::span<T> span() noexcept { return std::span<T>(data_.data(), size_); }
  constexpr std::span<const T> span() const noexcept {
    return std::span<const T>(data_.data(), size_);
  }

 private:
  std::array<T, MaxN> data_{};
  std::size_t size_{0};
};

// Fixed-capacity stack-allocated null-terminated string for hotpath diagnostics.
template <std::size_t MaxN>
class FixedString {
  static_assert(MaxN >= 2, "FixedString MaxN must allow null terminator.");

 public:
  constexpr FixedString() noexcept { buf_[0] = '\0'; }

  constexpr explicit FixedString(const std::string_view text) noexcept { set(text); }

  constexpr void set(const std::string_view text) noexcept {
    const std::size_t n = std::min(text.size(), MaxN - 1);
    for (std::size_t i = 0; i < n; ++i) {
      buf_[i] = text[i];
    }
    buf_[n] = '\0';
    len_ = n;
  }

  constexpr std::string_view view() const noexcept {
    return std::string_view(buf_.data(), len_);
  }
  constexpr const char* c_str() const noexcept { return buf_.data(); }
  constexpr bool empty() const noexcept { return len_ == 0; }
  constexpr std::size_t size() const noexcept { return len_; }

 private:
  std::array<char, MaxN> buf_{};
  std::size_t len_{0};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_FIXED_CONTAINERS_HPP_
