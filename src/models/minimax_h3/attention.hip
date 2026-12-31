#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/wmma.hip.hpp"

namespace gufo::minimax_h3::dit_ops {
namespace {
using Half = __attribute__((ext_vector_type(4))) unsigned;

// Two weights rounded to BF16 (ties away from zero), the first in the low half.
__device__ __forceinline__ unsigned PackWeights(float low, float high) {
  return __builtin_amdgcn_perm(__float_as_uint(high) + 0x8000U,
                               __float_as_uint(low) + 0x8000U, 0x07060302U);
}

// Adds two packed weights to a sum.
__device__ __forceinline__ float AddWeights(float sum, unsigned weights) {
  using Pair = __attribute__((ext_vector_type(2))) __bf16;
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(Pair, weights),
                                         __builtin_bit_cast(Pair, 0x3f803f80U),
                                         sum, false);
}

// What a wave tells its partner: the weights of its queries, and how far their
// softmax base moved. Equal strides let the lanes address both alike.
struct Mailbox {
  uint4 weights[2][32];
  struct alignas(16) {
    float value;
  } change[32];
};

// A work group is four pairs of waves. Each wave scores sixteen queries, but a
// pair splits the channels of the values of its 32 queries, so that every
// fragment of the values takes part in two products. The waves stream the
// fragments of the keys, then those of the values, of one tile of kTile rows
// after another through a ring of registers, loading kAhead products ahead. The
// exchange of the weights keeps a group reading the same tile while it is
// cached.
//
// A key weighs 2^(score - base), rounded to BF16, and the output is the sum of
// the weighted values over the sum of the same rounded weights. The base stays
// until the weights would add up to 2^64: then it becomes the largest score of
// the tile, and what was summed so far is scaled down.
//
// Causal attention ends with the group's own queries, whose tiles it masks.
// Every kGroup heads of queries share one of keys and values. The keys of the
// DiT include kKeyScale; those of the Qwen towers, which are more sensitive to
// a second rounding, do not, and their kWidth channels a head set the scale of
// the exponent.
template<bool kCausal, int kGroup, int kWidth = 0>
__global__ __launch_bounds__(256) void Attention(const std::uint16_t* query,
                                                 const std::uint16_t* key,
                                                 const std::uint16_t* value,
                                                 std::uint16_t* output,
                                                 int rows) {
  constexpr int kTile = 32, kAhead = 8, kKeys = kTile / 16;
  constexpr int kChannels = 4;  // Fragments of a wave's half of the values.
  const auto power = [](float score) {
    static_assert(kWidth == 0 || kWidth == 72 || kWidth == 128);
    if constexpr (kWidth != 0)
      score *= kWidth == 128 ? kKeyScale : kKeyScale * 4.0F / 3.0F;
    return __builtin_amdgcn_exp2f(score);
  };
  constexpr int kScoreLoads = 2 * kChannels * kKeys;
  constexpr int kLoads = kScoreLoads + kChannels * kKeys;
  constexpr int kHalfBytes = kChannels * kFragmentBytes;
  // Registers of the matrix operands: every product takes its keys or values,
  // its queries or weights, and its sums from three different banks. The
  // weights take the place of the scores.
  constexpr int kRing = 0, kQueries = kRing + kAhead * 8 + 1;
  constexpr int kResults = kQueries + 2 * kChannels * 8 + 1;
  constexpr int kBase = kResults + 2 * kChannels * 8;
  constexpr int kScores = kBase + 8;
  constexpr int kTheirWeights = kScores + 3;
  constexpr int kOwnWeights = kTheirWeights + kKeys * 8;
  // Tiles take turns: a wave writes a mailbox again only after a barrier that
  // its partner reaches when it has read it.
  __shared__ Mailbox mailboxes[2][8];
  int lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int side = wave % 2;
  const int pair = blockIdx.x * 128 + wave / 2 * 32;
  if (pair >= rows)
    return;
  // The wave's own queries come first, those of its partner second.
  const int first[2] = {pair + side * 16, pair + (1 - side) * 16};
  const std::size_t head = blockIdx.y, padded = PaddedRows(rows);
  constexpr int kGroupTiles = 128 / kTile;
  int tiles = (rows + kTile - 1) / kTile;
  if constexpr (kCausal)
    tiles = min(tiles, static_cast<int>(blockIdx.x + 1) * kGroupTiles);
  Bytes queries = (Bytes)(query + (head * padded + first[0]) * 128);
  const std::size_t shared = head / kGroup;
  Bytes keys = (Bytes)(key + shared * padded * 128);
  Bytes values = (Bytes)(value + shared * padded * 128) + side * kHalfBytes;
  unsigned offset = slot * 16;
  // Rows 0, 8, 1, 9, ... of a fragment, so that the lanes of a product hold
  // eight contiguous keys or channels.
  unsigned swizzled = (((slot & 1) << 3) | (slot >> 1)) * 16;
  Accumulator result[2][kChannels]{};
  // The first tile always sets the base.
  float sum = NAN;
  // Eight copies, so that the scores start on top of them without a move.
  Accumulator minus_base{};
  OpaqueVector(minus_base);
  Fragment ring[kAhead], q[2 * kChannels];
  Bytes next = keys;
  int left = tiles;
  const auto load = [&](int i) {
    Barrier();
    i %= kLoads;
    if (i == 0) {
      next = keys;
      // The last tile reloads itself.
      if (--left > 0)
        keys += kTile * 256;
    }
    if (i == kScoreLoads) {
      next = values;
      values += kTile * 256;
    }
    if (i % kChannels == 0)
      OpaqueScalar(next);
    OpaqueVector(swizzled);
    ring[i % kAhead] =
        LoadFragment(next + i % kChannels * kFragmentBytes, swizzled);
    // Skip the partner's half of the values.
    if (i % kChannels == kChannels - 1)
      next += i < kScoreLoads ? kHalfBytes : 2 * kHalfBytes;
    Barrier();
  };
#pragma unroll
  for (int d = 0; d < 2 * kChannels; ++d) {
    Barrier();
    OpaqueVector(offset);
    q[d] = LoadFragment(queries + d * kFragmentBytes, offset);
    Barrier();
  }
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    load(i);
  for (int tile = 0; tile < tiles; ++tile) {
    // The scores accumulate on top of -base.
    Accumulator scores[kKeys];
    Repeat<kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / 8, d = i % 8, r = i % kAhead;
      if constexpr (d == 0)
        PinnedProduct<kRing + r * 8, kQueries, kBase, kScores + h * 8>(
            ring[r], q[0], minus_base, scores[h]);
      else
        PinnedProduct<kRing + r * 8, kQueries + d * 8, kScores + h * 8>(
            ring[r], q[d], scores[h]);
      load(i + kAhead);
    });
    SetPriority<3>();
    if (kCausal ? tile + kGroupTiles >= tiles : (tile + 1) * kTile > rows) {
      const int end = kCausal ? first[0] + slot + 1 : rows;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (tile * kTile + h * 16 + half * 8 + i >= end)
            scores[h][i] = -INFINITY;
    }
    // Every lane adds up the weights of its own keys.
    Fragment weights[2][kKeys];
    float next_sum, change = 0;
    const auto weigh = [&](auto weight) {
      next_sum = sum;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          weights[0][h][i] = PackWeights(weight(scores[h][2 * i]),
                                         weight(scores[h][2 * i + 1]));
          next_sum = AddWeights(next_sum, weights[0][h][i]);
        }
    };
    const auto too_large = [](float x) { return !(x < 0x1p64F); };
    // Only the first tile, which has nothing to scale, lowers the base.
    const auto correction = [&](float moved) {
      return power(fminf(moved, 0.0F));
    };
    const auto rescale = [&](Accumulator* sums, float moved) {
      if (__builtin_amdgcn_ballot_w32(moved != 0) == 0)
        return;
      const float scale = correction(moved);
#pragma unroll
      for (int d = 0; d < kChannels; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sums[d][i] *= scale;
        OpaqueVector(sums[d]);  // Scaled in place.
      }
    };
    weigh(power);
    // The other half of the wave holds the other keys of the same queries. All
    // lanes take part in Exchange, whatever their own sum.
    if (__builtin_amdgcn_ballot_w32(too_large(next_sum)) != 0) {
      const bool other = too_large(Exchange(next_sum));
      if (too_large(next_sum) || other) {
        float maximum = -INFINITY;
#pragma unroll
        for (int h = 0; h < kKeys; ++h)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            maximum = fmaxf(maximum, scores[h][i]);
        change = -fmaxf(maximum, Exchange(maximum));
        sum = fmaxf(sum * correction(change), 0.0F);
        minus_base += change;
        OpaqueVector(minus_base);
        weigh([&](float score) { return power(score + change); });
      }
    }
    sum = next_sum;
    Mailbox* const mine = &mailboxes[tile % 2][wave];
    const Mailbox* const theirs = &mailboxes[tile % 2][wave ^ 1];
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
      mine->weights[h][lane] = {weights[0][h][0], weights[0][h][1],
                                weights[0][h][2], weights[0][h][3]};
    mine->change[lane].value = change;
    SetPriority<0>();
    LaneBarrier();
    // The halves of the values are ordered like these: own weights first.
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 own = mine->weights[h][lane ^ 16];
      weights[0][h].s4567 = Half{own.x, own.y, own.z, own.w};
    }
    rescale(result[0], change);
    // The products that need nothing from the partner give it time to arrive.
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kOwnWeights + h * 8, kResults + d * 8>(
          ring[i], weights[0][h], result[0][d]);
    });
    SetPriority<3>();
    LocalBarrier();
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 low = theirs->weights[h][lane];
      const uint4 high = theirs->weights[h][lane ^ 16];
      weights[1][h] = {low.x,  low.y,  low.z,  low.w,
                       high.x, high.y, high.z, high.w};
    }
    rescale(result[1], theirs->change[lane].value);
    SetPriority<0>();
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kTheirWeights + h * 8,
                    kResults + (kChannels + d) * 8>(ring[i], weights[1][h],
                                                    result[1][d]);
      load(kScoreLoads + i + kAhead);
    });
  }
  // Hidden, so that nothing derived from it occupies registers in the loop.
  OpaqueVector(lane);
  float reciprocal[2] = {1.0F / (sum + Exchange(sum)), 0};
  LocalBarrier();
  mailboxes[0][wave].change[lane].value = reciprocal[0];
  LocalBarrier();
  reciprocal[1] = mailboxes[0][wave ^ 1].change[lane].value;
  // [head * 8 + channel / 16][row / 16] fragments of [row % 16][channel % 16].
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int d = 0; d < kChannels; ++d) {
      const auto packed = [&](int i) {
        return PackBf16(result[u][d][i] * reciprocal[u],
                        result[u][d][i + 1] * reciprocal[u]);
      };
      const uint4 run{packed(0), packed(2), packed(4), packed(6)};
      if (first[u] + lane % 16 < rows)
        *reinterpret_cast<uint4*>(
            output +
            ((head * 8 + side * kChannels + d) * padded + first[u]) * 16 +
            lane / 16 * 128 + lane % 16 * 8) = run;
    }
}

// Row-major queries or keys, `stride` values a row and kWidth a head, to the
// layout above. Narrow heads end in zeros.
template<int kWidth>
__global__ __launch_bounds__(256) void PackHeads(const std::uint16_t* input,
                                                 std::uint16_t* output,
                                                 int rows, int stride) {
  const int slot = threadIdx.x % 16, run = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + slot, head = blockIdx.y;
  if (row >= rows)
    return;
  uint4 x{};
  if (run * 8 < kWidth)
    x = *reinterpret_cast<const uint4*>(input + std::size_t(row) * stride +
                                        head * kWidth + run * 8);
  *reinterpret_cast<uint4*>(
      output + (std::size_t(head) * PaddedRows(rows) + blockIdx.x * 16) * 128 +
      run * 128 + slot * 8) = x;
}

// The same for values, whose fragments are transposed and have zero tails.
template<int kWidth>
__global__ __launch_bounds__(256) void PackValues(const std::uint16_t* input,
                                                  std::uint16_t* output,
                                                  int rows, int stride) {
  const int channel = threadIdx.x % 128, half = threadIdx.x / 128;
  const int row = blockIdx.x * 16 + half * 8, head = blockIdx.y;
  const auto value = [&](int i) -> unsigned {
    return row + i < rows && channel < kWidth
               ? input[std::size_t(row + i) * stride + head * kWidth + channel]
               : 0U;
  };
  const auto pair = [&](int i) { return value(i) | value(i + 1) << 16U; };
  *reinterpret_cast<uint4*>(
      output + (std::size_t(head) * PaddedRows(rows) + blockIdx.x * 16) * 128 +
      channel / 16 * 256 + (half ^ (channel % 16 / 8)) * 128 +
      channel % 16 * 8) = {pair(0), pair(2), pair(4), pair(6)};
}

// The attention's output to row-major [row][head][kWidth].
template<int kWidth>
__global__ __launch_bounds__(256) void UnpackHeads(const std::uint16_t* input,
                                                   std::uint16_t* output,
                                                   int rows, int heads) {
  const int slot = threadIdx.x % 16, run = threadIdx.x / 16;
  const int row = blockIdx.x * 16 + slot, head = blockIdx.y;
  if (row >= rows || run * 8 >= kWidth)
    return;
  *reinterpret_cast<uint4*>(
      output + (std::size_t(row) * heads + head) * kWidth + run * 8) =
      *reinterpret_cast<const uint4*>(
          input +
          ((head * 8 + run / 2) * std::size_t(PaddedRows(rows)) +
           blockIdx.x * 16) *
              16 +
          run % 2 * 128 + slot * 8);
}

// Every kGroup of the kHeads heads of queries share one of keys and values.
template<bool kCausal, std::uint32_t kHeads, std::uint32_t kGroup>
void LaunchRowMajorAttention(const std::uint16_t* query,
                             const std::uint16_t* key,
                             const std::uint16_t* value, std::uint16_t* output,
                             std::uint16_t* scratch, std::uint32_t rows,
                             hipStream_t stream) {
  constexpr std::uint32_t kShared = kHeads / kGroup;
  const std::size_t head = std::size_t{PaddedRows(rows)} * 128;
  std::uint16_t* const queries = scratch;
  std::uint16_t* const keys = queries + kHeads * head;
  std::uint16_t* const values = keys + kShared * head;
  std::uint16_t* const result = values + kShared * head;
  const std::uint32_t blocks = (PaddedRows(rows) + 15) / 16;
  PackHeads<128><<<dim3(blocks, kHeads), 256, 0, stream>>>(query, queries, rows,
                                                           kHeads * 128);
  PackHeads<128><<<dim3(blocks, kShared), 256, 0, stream>>>(key, keys, rows,
                                                            kShared * 128);
  PackValues<128><<<dim3(blocks, kShared), 256, 0, stream>>>(
      value, values, rows, kShared * 128);
  Attention<kCausal, kGroup, 128>
      <<<dim3((rows + 127) / 128, kHeads), 256, 0, stream>>>(
          queries, keys, values, result, rows);
  LaunchUnpackDense(result, output, rows, kHeads * 128, stream);
}
inline constexpr std::uint32_t kMaxSparseKBlocks = 4096U;
inline constexpr std::uint32_t kMinSparseRows = 8192U;

__device__ __forceinline__ float SparseBf16ToF32(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}

__device__ __forceinline__ std::uint16_t SparseF32ToBf16(float value) {
  const unsigned bits = __float_as_uint(value);
  const unsigned nan = 0U - unsigned((bits & 0x7fffffffU) > 0x7f800000U);
  const unsigned rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(
      ((rounded & ~nan) | ((bits | 0x00400000U) & nan)) >> 16U);
}

struct SparseAttentionScratch {
  std::mutex mu;
  std::uint16_t* q_pool{nullptr};
  std::size_t q_pool_bytes{0};
  std::uint16_t* k_pool{nullptr};
  std::size_t k_pool_bytes{0};
  std::uint16_t* active_tiles{nullptr};
  std::size_t active_tiles_bytes{0};
  std::uint32_t* active_counts{nullptr};
  std::size_t active_counts_bytes{0};

  ~SparseAttentionScratch() {
    if (q_pool != nullptr)
      (void)hipFree(q_pool);
    if (k_pool != nullptr)
      (void)hipFree(k_pool);
    if (active_tiles != nullptr)
      (void)hipFree(active_tiles);
    if (active_counts != nullptr)
      (void)hipFree(active_counts);
  }

  template<typename T>
  static bool Ensure(T** ptr, std::size_t* cap, std::size_t needed) {
    if (*cap >= needed && *ptr != nullptr)
      return true;
    if (*ptr != nullptr) {
      (void)hipFree(*ptr);
      *ptr = nullptr;
      *cap = 0;
    }
    void* mem = nullptr;
    if (hipMalloc(&mem, needed) != hipSuccess)
      return false;
    *ptr = static_cast<T*>(mem);
    *cap = needed;
    return true;
  }

  bool Prepare(std::uint32_t rows, std::uint32_t heads) {
    const std::size_t q_blocks = (rows + 127U) / 128U;
    const std::size_t k_blocks = (rows + 31U) / 32U;
    return Ensure(&q_pool, &q_pool_bytes,
                  heads * k_blocks * 128U * sizeof(std::uint16_t)) &&
           Ensure(&k_pool, &k_pool_bytes,
                  heads * k_blocks * 128U * sizeof(std::uint16_t)) &&
           Ensure(&active_tiles, &active_tiles_bytes,
                  heads * q_blocks * k_blocks * sizeof(std::uint16_t)) &&
           Ensure(&active_counts, &active_counts_bytes,
                  heads * q_blocks * sizeof(std::uint32_t));
  }
};

SparseAttentionScratch& GetSparseScratch() {
  static SparseAttentionScratch scratch;
  return scratch;
}

// Mean-pools 32-row blocks of packed [head][row/16][d/16][d%16/8][row%16][8]
// Q or K tensors into contiguous [head][k_blocks][128] BF16 summaries.
__global__ __launch_bounds__(128) void PoolPackedHeadRowsKernel(
    const std::uint16_t* input, std::uint16_t* pooled, std::uint32_t rows,
    std::uint32_t padded, std::uint32_t k_blocks) {
  const std::uint32_t blk = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (blk >= k_blocks)
    return;
  const std::uint32_t fb = d >> 4U;
  const std::uint32_t d_half = (d >> 3U) & 1U;
  const std::uint32_t d_lane = d & 7U;
  const std::uint32_t base_row = blk * 32U;
  float acc = 0.0F;
  std::uint32_t count = 0U;
  for (std::uint32_t sub = 0U; sub < 2U; ++sub) {
    const std::uint32_t rb_row = base_row + sub * 16U;
    if (rb_row >= rows)
      break;
    const std::uint32_t limit = (rb_row + 16U <= rows) ? 16U : (rows - rb_row);
    const std::uint16_t* ptr = input +
                               (std::size_t(head) * padded + rb_row) * 128U +
                               std::size_t(fb) * 256U +
                               std::size_t(d_half) * 128U + d_lane;
#pragma unroll 4
    for (std::uint32_t r = 0U; r < limit; ++r) {
      acc += SparseBf16ToF32(ptr[r * 8U]);
    }
    count += limit;
  }
  const float inv = count > 0U ? (1.0F / static_cast<float>(count)) : 0.0F;
  pooled[(static_cast<std::size_t>(head) * k_blocks + blk) * 128U + d] =
      SparseF32ToBf16(acc * inv);
}

// Screens 32-key tiles for each (head, 128-row query block). Keys from
// LaunchQkv are already pre-scaled by kKeyScale = log2(e) / sqrt(128), so the
// coarse dot products are directly in log2 units.
__global__ __launch_bounds__(128) void BuildSparseTileListKernel(
    const std::uint16_t* q_pool, const std::uint16_t* k_pool,
    std::uint16_t* active_tiles, std::uint32_t* active_counts,
    std::uint32_t q_blocks, std::uint32_t k_blocks,
    std::uint32_t protected_prefix_tiles, std::uint32_t audio_begin_tile,
    std::uint32_t audio_end_tile, std::uint32_t video_begin_row,
    std::uint32_t video_frame_rows, float log2_threshold) {
  const std::uint32_t qb = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  __shared__ float shared_q[4][128];
  __shared__ float tile_scores[kMaxSparseKBlocks];
  __shared__ float reduce_max[128];
  __shared__ std::uint8_t tile_keep[kMaxSparseKBlocks];
  __shared__ std::uint32_t thread_scan[128];

  const std::uint32_t sub_base = qb * 4U;
  const std::uint32_t sub_count =
      (sub_base + 4U <= k_blocks)
          ? 4U
          : (sub_base < k_blocks ? k_blocks - sub_base : 0U);
  for (std::uint32_t s = 0U; s < sub_count; ++s) {
    const std::uint16_t* q_ptr =
        q_pool +
        (static_cast<std::size_t>(head) * k_blocks + sub_base + s) * 128U;
    shared_q[s][tid] = SparseBf16ToF32(q_ptr[tid]);
  }
  __syncthreads();

  const std::uint16_t* k_head =
      k_pool + static_cast<std::size_t>(head) * k_blocks * 128U;
  float local_max = -INFINITY;
  for (std::uint32_t kb = tid; kb < k_blocks; kb += 128U) {
    const std::uint16_t* k_ptr = k_head + static_cast<std::size_t>(kb) * 128U;
    float best_dot = -INFINITY;
    for (std::uint32_t s = 0U; s < sub_count; ++s) {
      float dot = 0.0F;
#pragma unroll 8
      for (std::uint32_t d = 0U; d < 128U; ++d) {
        dot = fmaf(shared_q[s][d], SparseBf16ToF32(k_ptr[d]), dot);
      }
      best_dot = fmaxf(best_dot, dot);
    }
    if (kb < kMaxSparseKBlocks) {
      tile_scores[kb] = best_dot;
    }
    local_max = fmaxf(local_max, best_dot);
  }
  reduce_max[tid] = local_max;
  __syncthreads();
  for (std::uint32_t s = 64U; s > 0U; s >>= 1U) {
    if (tid < s) {
      reduce_max[tid] = fmaxf(reduce_max[tid], reduce_max[tid + s]);
    }
    __syncthreads();
  }
  const float peak = reduce_max[0];
  const float cutoff = peak - log2_threshold;
  const bool keep_all = !(peak > -INFINITY);
  const std::int32_t center_kb = static_cast<std::int32_t>(qb * 4U);
  for (std::uint32_t kb = tid; kb < k_blocks; kb += 128U) {
    // Keep protected text + reference-image prefix tiles, all audio target
    // tiles, last tile, +/-32 local tiles (+/-1024 tokens, covering +/-1 full
    // 768x1344 frame so temporal neighbors stay exact), and frame-0 /
    // every-16th-frame video anchors.
    const bool in_audio = audio_end_tile > audio_begin_tile &&
                          kb >= audio_begin_tile && kb < audio_end_tile;
    const bool in_local = static_cast<std::int32_t>(kb) >= center_kb - 32 &&
                          static_cast<std::int32_t>(kb) <= center_kb + 32;
    bool video_anchor = false;
    if (video_frame_rows > 0U) {
      const std::uint32_t tile_start = kb * 32U;
      const std::uint32_t tile_end = tile_start + 31U;
      if (tile_end >= video_begin_row) {
        const std::uint32_t rel_start =
            tile_start > video_begin_row ? tile_start - video_begin_row : 0U;
        const std::uint32_t rel_end = tile_end - video_begin_row;
        const std::uint32_t f_start = rel_start / video_frame_rows;
        const std::uint32_t f_end = rel_end / video_frame_rows;
        video_anchor = (f_start % 16U == 0U) || (f_end % 16U == 0U);
      }
    }
    const bool protected_tile = kb < protected_prefix_tiles || in_audio ||
                                kb + 1U >= k_blocks || in_local ||
                                video_anchor;
    const bool high_score =
        keep_all || kb >= kMaxSparseKBlocks || tile_scores[kb] >= cutoff;
    tile_keep[kb] = (protected_tile || high_score) ? 1U : 0U;
  }
  __syncthreads();

  const std::uint32_t per_thread = (k_blocks + 127U) / 128U;
  const std::uint32_t kb_begin = tid * per_thread;
  const std::uint32_t kb_end =
      kb_begin < k_blocks
          ? (kb_begin + per_thread < k_blocks ? kb_begin + per_thread
                                              : k_blocks)
          : kb_begin;
  std::uint32_t my_count = 0U;
  for (std::uint32_t kb = kb_begin; kb < kb_end; ++kb) {
    my_count += static_cast<std::uint32_t>(tile_keep[kb]);
  }
  thread_scan[tid] = my_count;
  __syncthreads();

  for (std::uint32_t offset = 1U; offset < 128U; offset <<= 1U) {
    const std::uint32_t add_val =
        (tid >= offset) ? thread_scan[tid - offset] : 0U;
    __syncthreads();
    if (tid >= offset) {
      thread_scan[tid] += add_val;
    }
    __syncthreads();
  }

  std::uint16_t* out_list =
      active_tiles +
      (static_cast<std::size_t>(head) * q_blocks + qb) * k_blocks;
  std::uint32_t write_pos = (tid == 0U) ? 0U : thread_scan[tid - 1U];
  for (std::uint32_t kb = kb_begin; kb < kb_end; ++kb) {
    if (tile_keep[kb] != 0U) {
      out_list[write_pos++] = static_cast<std::uint16_t>(kb);
    }
  }
  if (tid == 127U) {
    active_counts[static_cast<std::size_t>(head) * q_blocks + qb] =
        thread_scan[127];
  }
}

// Sparse variant of Attention: identical wave-paired, register-bank-pinned
// WMMA tile loop with cache-preserving LocalBarrier() mailbox exchange,
// streaming only the screened 32-row key/value tiles listed in active_tiles.
__global__ __launch_bounds__(256) void AttentionSparse(
    const std::uint16_t* query, const std::uint16_t* key,
    const std::uint16_t* value, std::uint16_t* output,
    const std::uint16_t* active_tiles, const std::uint32_t* active_counts,
    int rows, std::uint32_t q_blocks, std::uint32_t k_blocks) {
  constexpr int kTile = 32, kAhead = 8, kKeys = kTile / 16;
  constexpr int kChannels = 4;  // Fragments of a wave's half of the values.
  constexpr int kScoreLoads = 2 * kChannels * kKeys;
  constexpr int kLoads = kScoreLoads + kChannels * kKeys;
  constexpr int kHalfBytes = kChannels * kFragmentBytes;
  constexpr int kRing = 0, kQueries = kRing + kAhead * 8 + 1;
  constexpr int kResults = kQueries + 2 * kChannels * 8 + 1;
  constexpr int kBase = kResults + 2 * kChannels * 8;
  constexpr int kScores = kBase + 8;
  constexpr int kTheirWeights = kScores + 3;
  constexpr int kOwnWeights = kTheirWeights + kKeys * 8;
  __shared__ Mailbox mailboxes[2][8];
  int lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int side = wave % 2;
  const int pair = blockIdx.x * 128 + wave / 2 * 32;
  const std::size_t head = blockIdx.y, padded = PaddedRows(rows);
  const std::size_t qb_slot = head * q_blocks + blockIdx.x;
  const std::uint32_t tile_count =
      __builtin_amdgcn_readfirstlane(active_counts[qb_slot]);
  if (pair >= rows || tile_count == 0U)
    return;
  const int first[2] = {pair + side * 16, pair + (1 - side) * 16};
  const std::uint16_t* tile_list = active_tiles + qb_slot * k_blocks;
  Bytes queries = (Bytes)(query + (head * padded + first[0]) * 128);
  const Bytes keys_base = (Bytes)(key + head * padded * 128);
  const Bytes values_base =
      (Bytes)(value + head * padded * 128) + side * kHalfBytes;
  unsigned offset = slot * 16;
  unsigned swizzled = (((slot & 1) << 3) | (slot >> 1)) * 16;
  Accumulator result[2][kChannels]{};
  float sum = NAN;
  Accumulator minus_base{};
  OpaqueVector(minus_base);
  Fragment ring[kAhead], q[2 * kChannels];
  Bytes next = keys_base;
  std::uint32_t k_idx = 0U, v_idx = 0U;
  const auto load = [&](int i) {
    Barrier();
    i %= kLoads;
    if (i == 0) {
      const std::uint32_t tile_id = __builtin_amdgcn_readfirstlane(
          static_cast<std::uint32_t>(tile_list[k_idx]));
      next = keys_base + std::size_t(tile_id) * (kTile * 256);
      if (k_idx + 1U < tile_count)
        ++k_idx;
    }
    if (i == kScoreLoads) {
      const std::uint32_t tile_id = __builtin_amdgcn_readfirstlane(
          static_cast<std::uint32_t>(tile_list[v_idx]));
      next = values_base + std::size_t(tile_id) * (kTile * 256);
      if (v_idx + 1U < tile_count)
        ++v_idx;
    }
    if (i % kChannels == 0)
      OpaqueScalar(next);
    OpaqueVector(swizzled);
    ring[i % kAhead] =
        LoadFragment(next + i % kChannels * kFragmentBytes, swizzled);
    if (i % kChannels == kChannels - 1)
      next += i < kScoreLoads ? kHalfBytes : 2 * kHalfBytes;
    Barrier();
  };
#pragma unroll
  for (int d = 0; d < 2 * kChannels; ++d) {
    Barrier();
    OpaqueVector(offset);
    q[d] = LoadFragment(queries + d * kFragmentBytes, offset);
    Barrier();
  }
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    load(i);
  const auto power = [](float score) { return __builtin_amdgcn_exp2f(score); };
  for (std::uint32_t tile_pos = 0U; tile_pos < tile_count; ++tile_pos) {
    const int tile = __builtin_amdgcn_readfirstlane(
        static_cast<int>(tile_list[tile_pos]));
    Accumulator scores[kKeys];
    Repeat<kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / 8, d = i % 8, r = i % kAhead;
      if constexpr (d == 0)
        PinnedProduct<kRing + r * 8, kQueries, kBase, kScores + h * 8>(
            ring[r], q[0], minus_base, scores[h]);
      else
        PinnedProduct<kRing + r * 8, kQueries + d * 8, kScores + h * 8>(
            ring[r], q[d], scores[h]);
      load(i + kAhead);
    });
    SetPriority<3>();
    if ((tile + 1) * kTile > rows) {
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (tile * kTile + h * 16 + half * 8 + i >= rows)
            scores[h][i] = -INFINITY;
    }
    Fragment weights[2][kKeys];
    float next_sum, change = 0;
    const auto weigh = [&](auto weight) {
      next_sum = sum;
#pragma unroll
      for (int h = 0; h < kKeys; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          weights[0][h][i] = PackWeights(weight(scores[h][2 * i]),
                                         weight(scores[h][2 * i + 1]));
          next_sum = AddWeights(next_sum, weights[0][h][i]);
        }
    };
    const auto too_large = [](float x) { return !(x < 0x1p64F); };
    const auto correction = [&](float moved) {
      return power(fminf(moved, 0.0F));
    };
    const auto rescale = [&](Accumulator* sums, float moved) {
      if (__builtin_amdgcn_ballot_w32(moved != 0) == 0)
        return;
      const float scale = correction(moved);
#pragma unroll
      for (int d = 0; d < kChannels; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sums[d][i] *= scale;
        OpaqueVector(sums[d]);
      }
    };
    weigh(power);
    if (__builtin_amdgcn_ballot_w32(too_large(next_sum)) != 0) {
      const bool other = too_large(Exchange(next_sum));
      if (too_large(next_sum) || other) {
        float maximum = -INFINITY;
#pragma unroll
        for (int h = 0; h < kKeys; ++h)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            maximum = fmaxf(maximum, scores[h][i]);
        change = -fmaxf(maximum, Exchange(maximum));
        sum = fmaxf(sum * correction(change), 0.0F);
        minus_base += change;
        OpaqueVector(minus_base);
        weigh([&](float score) { return power(score + change); });
      }
    }
    sum = next_sum;
    Mailbox* const mine = &mailboxes[tile_pos % 2U][wave];
    const Mailbox* const theirs = &mailboxes[tile_pos % 2U][wave ^ 1];
#pragma unroll
    for (int h = 0; h < kKeys; ++h)
      mine->weights[h][lane] = {weights[0][h][0], weights[0][h][1],
                                weights[0][h][2], weights[0][h][3]};
    mine->change[lane].value = change;
    SetPriority<0>();
    LaneBarrier();
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 own = mine->weights[h][lane ^ 16];
      weights[0][h].s4567 = Half{own.x, own.y, own.z, own.w};
    }
    rescale(result[0], change);
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kOwnWeights + h * 8, kResults + d * 8>(
          ring[i], weights[0][h], result[0][d]);
    });
    SetPriority<3>();
    LocalBarrier();
#pragma unroll
    for (int h = 0; h < kKeys; ++h) {
      const uint4 low = theirs->weights[h][lane];
      const uint4 high = theirs->weights[h][lane ^ 16];
      weights[1][h] = {low.x,  low.y,  low.z,  low.w,
                       high.x, high.y, high.z, high.w};
    }
    rescale(result[1], theirs->change[lane].value);
    SetPriority<0>();
    Repeat<kLoads - kScoreLoads>([&](auto product) {
      constexpr int i = product, h = i / kChannels, d = i % kChannels;
      PinnedProduct<kRing + i * 8, kTheirWeights + h * 8,
                    kResults + (kChannels + d) * 8>(ring[i], weights[1][h],
                                                    result[1][d]);
      load(kScoreLoads + i + kAhead);
    });
  }
  OpaqueVector(lane);
  float reciprocal[2] = {1.0F / (sum + Exchange(sum)), 0};
  LocalBarrier();
  mailboxes[0][wave].change[lane].value = reciprocal[0];
  LocalBarrier();
  reciprocal[1] = mailboxes[0][wave ^ 1].change[lane].value;
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int d = 0; d < kChannels; ++d) {
      const auto packed = [&](int i) {
        return PackBf16(result[u][d][i] * reciprocal[u],
                        result[u][d][i + 1] * reciprocal[u]);
      };
      const uint4 run{packed(0), packed(2), packed(4), packed(6)};
      if (first[u] + lane % 16 < rows)
        *reinterpret_cast<uint4*>(
            output +
            ((head * 8 + side * kChannels + d) * padded + first[u]) * 16 +
            lane / 16 * 128 + lane % 16 * 8) = run;
    }
}
}  // namespace

void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream) {
  Attention<false, 1><<<dim3((rows + 127) / 128, heads), 256, 0, stream>>>(
      query, key, value, output, rows);
}

void LaunchWmmaAttention(const std::uint16_t* query, const std::uint16_t* key,
                         const std::uint16_t* value, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t heads,
                         hipStream_t stream,
                         const SparseAttentionHints& hints) {
  const std::uint32_t q_blocks = (rows + 127U) / 128U;
  const std::uint32_t k_blocks = (rows + 31U) / 32U;
  if (!hints.force_dense && rows >= kMinSparseRows &&
      k_blocks <= kMaxSparseKBlocks) {
    SparseAttentionScratch& s = GetSparseScratch();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.Prepare(rows, heads)) {
      const std::uint32_t padded = PaddedRows(rows);
      const std::uint32_t protected_prefix_tiles =
          (hints.protected_prefix_rows + 31U) / 32U;
      const std::uint32_t audio_begin_tile = hints.audio_begin_row / 32U;
      const std::uint32_t audio_end_tile =
          hints.audio_end_row > hints.audio_begin_row
              ? (hints.audio_end_row + 31U) / 32U
              : 0U;
      PoolPackedHeadRowsKernel<<<dim3(k_blocks, heads), 128, 0, stream>>>(
          query, s.q_pool, rows, padded, k_blocks);
      PoolPackedHeadRowsKernel<<<dim3(k_blocks, heads), 128, 0, stream>>>(
          key, s.k_pool, rows, padded, k_blocks);
      // Keep tiles within 4.5 pooled log2 units of peak 32-row coarse score
      // (mean-pooling attenuates raw dot products, so 4.5 pooled log2 units
      // captures the meaningful softmax mass), plus protected prefix, audio,
      // +/-1-frame local window, and temporal anchor frames.
      BuildSparseTileListKernel<<<dim3(q_blocks, heads), 128, 0, stream>>>(
          s.q_pool, s.k_pool, s.active_tiles, s.active_counts, q_blocks,
          k_blocks, protected_prefix_tiles, audio_begin_tile, audio_end_tile,
          hints.video_begin_row, hints.video_frame_rows, 4.5F);
      AttentionSparse<<<dim3(q_blocks, heads), 256, 0, stream>>>(
          query, key, value, output, s.active_tiles, s.active_counts,
          static_cast<int>(rows), q_blocks, k_blocks);
      return;
    }
  }
  Attention<false, 1><<<dim3(q_blocks, heads), 256, 0, stream>>>(
      query, key, value, output, rows);
}

void LaunchCausalWmmaAttention(const std::uint16_t* query,
                               const std::uint16_t* key,
                               const std::uint16_t* value,
                               std::uint16_t* output, std::uint16_t* scratch,
                               std::uint32_t rows, hipStream_t stream) {
  LaunchRowMajorAttention<true, 64, 8>(query, key, value, output, scratch, rows,
                                       stream);
}

void LaunchRefinerWmmaAttention(const std::uint16_t* query,
                                const std::uint16_t* key,
                                const std::uint16_t* value,
                                std::uint16_t* output, std::uint16_t* scratch,
                                std::uint32_t rows, hipStream_t stream) {
  LaunchRowMajorAttention<false, 56, 1>(query, key, value, output, scratch,
                                        rows, stream);
}

void LaunchVisionWmmaAttention(const std::uint16_t* qkv, std::uint16_t* output,
                               std::uint16_t* scratch, std::uint32_t rows,
                               hipStream_t stream) {
  constexpr std::uint32_t kHeads = 16, kWidth = 72;
  const std::size_t part = std::size_t{PaddedRows(rows)} * 128 * kHeads;
  std::uint16_t* const queries = scratch;
  std::uint16_t* const keys = queries + part;
  std::uint16_t* const values = keys + part;
  std::uint16_t* const result = values + part;
  const dim3 blocks((PaddedRows(rows) + 15) / 16, kHeads);
  constexpr int kStride = 3 * kHeads * kWidth;
  PackHeads<kWidth><<<blocks, 256, 0, stream>>>(qkv, queries, rows, kStride);
  PackHeads<kWidth>
      <<<blocks, 256, 0, stream>>>(qkv + kHeads * kWidth, keys, rows, kStride);
  PackValues<kWidth><<<blocks, 256, 0, stream>>>(qkv + 2 * kHeads * kWidth,
                                                 values, rows, kStride);
  Attention<false, 1, kWidth>
      <<<dim3((rows + 127) / 128, kHeads), 256, 0, stream>>>(
          queries, keys, values, result, rows);
  UnpackHeads<kWidth><<<blocks, 256, 0, stream>>>(result, output, rows, kHeads);
}

}  // namespace gufo::minimax_h3::dit_ops
