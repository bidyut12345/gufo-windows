#ifndef GUFO_MODELS_MING_IMAGE_02_HIP_ATTENTION_HPP_
#define GUFO_MODELS_MING_IMAGE_02_HIP_ATTENTION_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::ming_image_02::hip {

constexpr int HeadBlock(int channels) {
  return (channels + 15) / 16 * 256;
}

constexpr std::size_t PaddedRows(int rows) {
  return (static_cast<std::size_t>(rows) + 15) / 16 * 16;
}

struct KeySpans {
  const std::uint16_t* data[3]{};
  int stride[3]{};
  int rows[3]{};
  int repeat{1};
};

/// 128-wide head flash attention on gfx1151 WMMA. Writes row-major
/// `[rows, heads * 128]` in BF16.
void Attention128(const std::uint16_t* queries, int query_stride,
                  const KeySpans& keys, std::uint16_t* output, int heads,
                  int rows, hipStream_t stream, const int* limits = nullptr);

}  // namespace gufo::models::ming_image_02::hip

#endif  // GUFO_MODELS_MING_IMAGE_02_HIP_ATTENTION_HPP_
