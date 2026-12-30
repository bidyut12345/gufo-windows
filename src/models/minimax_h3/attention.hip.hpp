#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/minimax_h3/dense.hip.hpp"

namespace gufo::minimax_h3::dit_ops {

struct SparseAttentionHints {
  std::uint32_t protected_prefix_rows{2048U};
  std::uint32_t audio_begin_row{0U};
  std::uint32_t audio_end_row{0U};
  std::uint32_t video_begin_row{0U};
  std::uint32_t video_frame_rows{0U};
  bool force_dense{false};
};

// Noncausal BF16 attention, head dimension 128, over the queries, keys and
// values of LaunchQkv. The output is packed for the attention output
// projection, heads * 128 columns over PaddedRows(rows).
// The 7-argument overload always runs exact dense attention; the hints
// overload enables coarse block-sparse tile screening for long sequences
// (>= 8192 rows) unless hints.force_dense is set.
void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream);

void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream,
                         const SparseAttentionHints& hints);

// The prompt encoder's causal attention for any number of rows: row-major
// [row][head][128] queries of 64 heads, over 8 heads of keys and values, to an
// output like the queries. `scratch` holds CausalAttentionScratch(rows) values.
constexpr std::size_t CausalAttentionScratch(std::uint32_t rows) {
  return std::size_t{PaddedRows(rows)} * 128 * (64 + 8 + 8 + 64);
}
void LaunchCausalWmmaAttention(const std::uint16_t* query,
                               const std::uint16_t* key,
                               const std::uint16_t* value,
                               std::uint16_t* output, std::uint16_t* scratch,
                               std::uint32_t rows, hipStream_t stream);

// The token refiner's attention over any number of rows: like the one above,
// but noncausal, and its 56 heads have keys and values of their own.
constexpr std::size_t RefinerAttentionScratch(std::uint32_t rows) {
  return std::size_t{PaddedRows(rows)} * 128 * 56 * 4;
}
void LaunchRefinerWmmaAttention(const std::uint16_t* query,
                                const std::uint16_t* key,
                                const std::uint16_t* value,
                                std::uint16_t* output, std::uint16_t* scratch,
                                std::uint32_t rows, hipStream_t stream);

// The vision tower's attention over row-major [row][Q, K, V][16][72], to an
// output of [row][16][72]. Its heads are padded to 128 channels. `scratch`
// holds VisionAttentionScratch(rows) values.
constexpr std::size_t VisionAttentionScratch(std::uint32_t rows) {
  return std::size_t{PaddedRows(rows)} * 128 * 16 * 4;
}
void LaunchVisionWmmaAttention(const std::uint16_t* qkv, std::uint16_t* output,
                               std::uint16_t* scratch, std::uint32_t rows,
                               hipStream_t stream);

}  // namespace gufo::minimax_h3::dit_ops
