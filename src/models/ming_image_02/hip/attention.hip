#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/models/ming_image_02/hip/attention.hpp"
#include "src/models/ming_image_02/hip/bf16.hpp"
#include "src/models/ming_image_02/hip/wmma.hpp"

namespace gufo::models::ming_image_02::hip {
namespace {

__device__ __forceinline__ Accumulator Fp16Product(Fragment a, Fragment b,
                                                   Accumulator c) {
  using Matrix = __attribute__((ext_vector_type(16))) _Float16;
  OpaqueVector(a);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((Matrix)a, (Matrix)b, c);
}

__device__ __forceinline__ unsigned Pack(_Float16 low, _Float16 high) {
  union {
    _Float16 f[2];
    unsigned u;
  } value;
  value.f[0] = low;
  value.f[1] = high;
  return value.u;
}

__device__ __forceinline__ float Add(unsigned packed, float total) {
  using Pair = __attribute__((ext_vector_type(2))) _Float16;
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, packed), Pair{1, 1},
                                total, false);
}

constexpr float kTop = 8.0F;

template<bool Masked>
__global__ __launch_bounds__(256) void PackedAttention128(
    const std::uint16_t* queries, int query_stride, KeySpans keys,
    std::uint16_t* output, int heads, int rows, const int* limits) {
  constexpr int kChannels = 128;
  constexpr int kSteps = 8;
  constexpr int kAhead = 4;
  constexpr float kScoreScale = 0.08838834764831845F * 1.4426950408889634F;
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int slot = lane % 16, half = lane / 16;
  const int head = blockIdx.y;
  const int first = blockIdx.x * 128 + wave * 16;
  if (first >= rows)
    return;
  const int query = first + slot;
  unsigned offset = slot * 16;
  unsigned own_keys = offset + half * 256, other_keys = offset + !half * 256;
  Fragment q[kSteps];
  {
    auto source =
        (Bytes)(queries + (std::size_t(head) * query_stride + first / 16) *
                              HeadBlock(kChannels));
#pragma unroll
    for (int d = 0; d < kSteps; ++d, source += 512)
      q[d] = Load(source, offset);
  }
  int limit = 1, last = 0;
  if constexpr (Masked) {
    if (query < rows)
      limit = limits[query];
    last = __builtin_amdgcn_readfirstlane(limits[min(first + 15, rows - 1)]);
  }
  Accumulator value[kSteps]{};
  float bias = 0.0F, sum = INFINITY;
  int base = 0;
  for (int s = 0; s < 3; ++s) {
    int count = keys.rows[s];
    if constexpr (Masked)
      count = min(count, last - base);
    if (count <= 0)
      continue;
    auto next =
        (Bytes)(keys.data[s] + std::size_t(head / keys.repeat) *
                                   keys.stride[s] * 2 * HeadBlock(kChannels));
    Fragment ring[kAhead];
    const auto load = [&](int i) {
      Barrier();
      if (i % kSteps == 0)
        OpaqueScalar(next);
      if (i % (2 * kSteps) < kSteps) {
        OpaqueVector(offset);
        ring[i % kAhead] = Load(next, offset);
      } else {
        OpaqueVector(own_keys);
        OpaqueVector(other_keys);
        ring[i % kAhead] = Load(next, own_keys, next, other_keys);
      }
      next += 512;
      Barrier();
    };
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      load(i);
    for (int start = 0; start < count; start += 16) {
      Accumulator dot;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dot[i] = bias;
#pragma unroll
      for (int d = 0; d < kSteps; ++d) {
        dot = Bf16Product(ring[d % kAhead], q[d], dot);
        load(d + kAhead);
      }
      if constexpr (Masked) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (base + start + 2 * i + half >= min(limit, base + count))
            dot[i] = -INFINITY;
      } else if (start + 16 > count) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (start + 2 * i + half >= count)
            dot[i] = -INFINITY;
      }
      unsigned p[4];
      const auto probabilities = [&] {
        float total = sum;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          p[i] = Pack(static_cast<_Float16>(
                          __builtin_amdgcn_exp2f(dot[2 * i] * kScoreScale)),
                      static_cast<_Float16>(__builtin_amdgcn_exp2f(
                          dot[2 * i + 1] * kScoreScale)));
          total = Add(p[i], total);
        }
        return total;
      };
      float total = probabilities();
      const auto rebase = [&] {
        bool overflow = !isfinite(total);
        overflow |= Exchange(unsigned(overflow)) != 0;
        float top = dot[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
          top = fmaxf(top, dot[i]);
        top = fmaxf(top, Exchange(top));
        const bool empty = !isfinite(sum);
        const float shift = overflow ? kTop / kScoreScale - top : 0.0F;
        const float correction =
            empty ? 0.0F : __builtin_amdgcn_exp2f(shift * kScoreScale);
        sum = empty ? 0.0F : sum * correction;
#pragma unroll
        for (int c = 0; c < kSteps; ++c)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            value[c][i] *= correction;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          dot[i] += shift;
        bias += shift;
        total = probabilities();
      };
      if (__builtin_amdgcn_ballot_w32(!isfinite(total)))
        rebase();
      sum = total;
      Fragment row;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        row[i] = p[i];
        row[4 + i] = Exchange(p[i]);
      }
      const int visible = Masked ? min(limit, base + count) - base - start : 16;
      const bool ends = Masked && __builtin_amdgcn_ballot_w32(
                                      visible > 0 && visible < 16) != 0;
      const auto below = [&](int end) {
        Fragment mask;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int key = 4 * i + half;
          mask[i] =
              (key < end ? 0xffffU : 0U) | (key + 2 < end ? 0xffff0000U : 0U);
          mask[4 + i] = Exchange(mask[i]);
        }
        return mask;
      };
#pragma unroll
      for (int c = 0; c < kSteps; ++c) {
        const auto& values = ring[(c + kSteps) % kAhead];
        Accumulator sums = value[c];
        if (!ends)
          sums = Fp16Product(values, row, value[c]);
        else
#pragma nounroll
          for (int end = 1; end <= 16; ++end) {
            const bool own = min(visible, 16) == end;
            if (!__builtin_amdgcn_ballot_w32(own))
              continue;
            const auto product =
                Fp16Product(values & below(end), row, value[c]);
            if (own)
              sums = product;
          }
        value[c] = sums;
        load(c + kSteps + kAhead);
      }
    }
    base += count;
  }
  sum += Exchange(sum);
#pragma unroll
  for (int c = 0; c < kSteps; ++c) {
    unsigned own[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      own[i] = unsigned(Bf16(value[c][2 * i] / sum).data) |
               unsigned(Bf16(value[c][2 * i + 1] / sum).data) << 16;
    const uint4 run = HalfRow(own, half);
    const int channel = c * 16 + half * 8;
    if (query < rows) {
      auto* target =
          output + (std::size_t(query) * heads + head) * kChannels + channel;
      *reinterpret_cast<uint4*>(target) = run;
    }
  }
}

}  // namespace

void Attention128(const std::uint16_t* queries, int query_stride,
                  const KeySpans& keys, std::uint16_t* output, int heads,
                  int rows, hipStream_t stream, const int* limits) {
  const dim3 grid((rows + 127) / 128, heads);
  if (limits)
    PackedAttention128<true><<<grid, 256, 0, stream>>>(
        queries, query_stride, keys, output, heads, rows, limits);
  else
    PackedAttention128<false><<<grid, 256, 0, stream>>>(
        queries, query_stride, keys, output, heads, rows, nullptr);
}

}  // namespace gufo::models::ming_image_02::hip
