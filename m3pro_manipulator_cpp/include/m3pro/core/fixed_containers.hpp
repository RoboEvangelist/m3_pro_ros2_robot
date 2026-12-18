#ifndef M3PRO_CORE_FIXED_CONTAINERS_HPP_
#define M3PRO_CORE_FIXED_CONTAINERS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace m3pro::core {

/**
 *  Fixed-capacity stack-backed sequential container guaranteeing zero dynamic heap allocations
 *  on real-time control and perception hot paths.
 */
template <typename T, std::size_t MaxN>
class FixedVec {
 public:
  using value_type = T;
  using iterator = T*;
  using const_iterator = const T*;

  /** Construct an empty FixedVec with size zero. */
  constexpr FixedVec() noexcept = default;

  /** Discard all elements in O(1) by resetting the active length counter. */
  constexpr void clear() noexcept { size_ = 0; }
  /** Return true when zero elements are currently stored. */
  constexpr bool empty() const noexcept { return size_ == 0; }
  /** Return true when size reaches compile-time capacity MaxN. */
  constexpr bool full() const noexcept { return size_ >= MaxN; }
  /** Return active element count currently stored in data_. */
  constexpr std::size_t size() const noexcept { return size_; }
  /** Return compile-time maximum capacity MaxN. */
  static constexpr std::size_t capacity() noexcept { return MaxN; }

  /**
   *  Append a value without heap allocation if capacity remains.
   *  @param  value  Element to copy into the next available slot.
   *  @return True if appended, false if the container is already full.
   */
  constexpr bool try_push(const T& value) noexcept {
    if (size_ >= MaxN) {
      return false;
    }
    data_[size_++] = value;
    return true;
  }

  /**
   *  Set active element count clamped to compile-time capacity MaxN.
   *  @param  n  Requested logical length.
   */
  constexpr void resize(const std::size_t n) noexcept {
    size_ = (n <= MaxN) ? n : MaxN;
  }

  /// Element access, pointer access, iterator range, and non-owning std::span views.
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
  // Inline fixed storage buffer holding up to MaxN elements without heap allocation.
  std::array<T, MaxN> data_{};
  // Number of logically active elements in data_.
  std::size_t size_{0};
};

/**
 *  Fixed-capacity stack-allocated null-terminated string for real-time status diagnostics.
 */
template <std::size_t MaxN>
class FixedString {
  static_assert(MaxN >= 2, "FixedString MaxN must allow null terminator.");

 public:
  /** Construct an empty null-terminated FixedString. */
  constexpr FixedString() noexcept { buf_[0] = '\0'; }

  /**
   *  Construct a FixedString initialized with truncated text from a string_view.
   *  @param  text  Source text to copy up to MaxN - 1 bytes.
   */
  constexpr explicit FixedString(const std::string_view text) noexcept { set(text); }

  /**
   *  Copy and null-terminate source text up to MaxN - 1 characters without allocating.
   *  @param  text  Input string_view to store.
   */
  constexpr void set(const std::string_view text) noexcept {
    const std::size_t n = std::min(text.size(), MaxN - 1);
    for (std::size_t i = 0; i < n; ++i) {
      buf_[i] = text[i];
    }
    buf_[n] = '\0';
    len_ = n;
  }

  /// Non-owning view, C-string pointer, emptiness check, and byte length.
  constexpr std::string_view view() const noexcept {
    return std::string_view(buf_.data(), len_);
  }
  constexpr const char* c_str() const noexcept { return buf_.data(); }
  constexpr bool empty() const noexcept { return len_ == 0; }
  constexpr std::size_t size() const noexcept { return len_; }

 private:
  // Fixed character storage including trailing NUL terminator.
  std::array<char, MaxN> buf_{};
  // Active string length excluding trailing NUL terminator.
  std::size_t len_{0};
};

}  // namespace m3pro::core

#endif  // M3PRO_CORE_FIXED_CONTAINERS_HPP_
