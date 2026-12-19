#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::nemochonk {

using core::GgmlType;

inline constexpr int kGgmlTypeMxfp4 = 39;

[[nodiscard]] constexpr bool IsMxfp4Type(GgmlType type) {
  return static_cast<int>(type) == kGgmlTypeMxfp4;
}

[[nodiscard]] constexpr std::string_view TypeName(GgmlType type) {
  if (IsMxfp4Type(type)) {
    return "MXFP4";
  }
  return core::ToString(type);
}

[[nodiscard]] constexpr bool IsSupportedType(GgmlType type) {
  if (IsMxfp4Type(type)) {
    return true;
  }
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ5_0:
    case GgmlType::kIQ4_NL:
    case GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

/// A tensor inside the mapped GGUF (or widened F32 buffer). Valid while the
/// reader/weights object lives. `ne` is ggml order: `ne[0]` is contiguous.
struct TensorRef {
  const void* data{nullptr};
  std::size_t size_bytes{0};
  GgmlType type{GgmlType::kF32};
  std::array<std::uint64_t, 3> ne{1, 1, 1};
  std::uint32_t n_dims{0};

  explicit operator bool() const { return data != nullptr; }
  [[nodiscard]] std::uint64_t Elements() const { return ne[0] * ne[1] * ne[2]; }
  [[nodiscard]] const float* F32() const {
    return static_cast<const float*>(data);
  }
};

}  // namespace gufo::models::nemochonk
