// FP16 matrix-core (v_wmma_f32_16x16x16_f16) batched kernels for NemoChonk (gfx1151).
// Adapted from Gufo deepseek41flash ds41_dense_f16.hip.cpp (MIT).
#include "src/models/nemochonk/hip/kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

namespace gufo::models::nemochonk::hip {
namespace {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

constexpr int kRows = 256;    // weight rows per workgroup, 16 per wave
constexpr int kTile = 128;    // tokens per workgroup
constexpr int kThreads = kRows * 2;
constexpr int kStageK = 64;   // activation values per LDS stage
constexpr int kPitch = kStageK + 8;  // halves; rows land on distinct banks
constexpr uint32_t kHalfMagic = 0x64646464u;

__device__ __forceinline__ float8 wmma_f16(u32x8 b, u32x8 a, float8 c) {
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(b), "v"(a));
  return c;
}

__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

__device__ __forceinline__ uint32_t scale_byte(const u32x4& head, int i) {
  const uint32_t word = i < 4 ? head.y : i < 8 ? head.z : head.w;
  return (word >> (8 * (i % 4))) & 0xffu;
}

__device__ __forceinline__ uint32_t k4_affine(const u32x4& head, int j) {
  uint32_t sc, mn;
  if (j < 4) {
    sc = scale_byte(head, j) & 63u;
    mn = scale_byte(head, j + 4) & 63u;
  } else {
    sc = (scale_byte(head, j + 4) & 0xfu) |
         ((scale_byte(head, j - 4) >> 6) << 4);
    mn = (scale_byte(head, j + 4) >> 4) | ((scale_byte(head, j) >> 6) << 4);
  }
  const float d = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x & 0xffffu)));
  const float dmin = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x >> 16)));
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(d * static_cast<float>(sc)),
                        static_cast<_Float16>(-dmin * static_cast<float>(mn))});
}

struct Q4KLane {
  u32x4 head;
  uint2 qs[4][2];
};

struct Q4K {
  static constexpr int kBlockBytes = 144;
  static constexpr bool kWide = false;
  static constexpr bool kHalfBlock = false;
  using Lane = Q4KLane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    Lane q;
    q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
    for (int part = 0; part < 2; ++part)
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        q.qs[pair][part] = *reinterpret_cast<const uint2*>(
            b + 16 + 32 * pair + 16 * part + 8 * h);
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return k4_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.qs[j / 2][part];
    const uint32_t b0 = (low.x >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const uint32_t b1 = (low.y >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
  }
};

struct Q5KLane {
  u32x4 head;
  uint2 qh[2];
  uint2 qs[4][2];
};

struct Q5K {
  static constexpr int kBlockBytes = 176;
  static constexpr bool kWide = false;
  static constexpr bool kHalfBlock = false;
  using Lane = Q5KLane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    Lane q;
    q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      q.qh[part] = *reinterpret_cast<const uint2*>(b + 16 + 16 * part + 8 * h);
#pragma unroll
      for (int pair = 0; pair < 4; ++pair)
        q.qs[pair][part] = *reinterpret_cast<const uint2*>(
            b + 48 + 32 * pair + 16 * part + 8 * h);
    }
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return k4_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.qs[j / 2][part];
    const uint2 high = q.qh[part];
    const uint32_t b0 = ((low.x >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                        (((high.x >> j) & 0x01010101u) << 4);
    const uint32_t b1 = ((low.y >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                        (((high.y >> j) & 0x01010101u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
  }
};

struct Q6Half {
  uint2 ql[2][2];
  uint2 qh[2];
  uint2 sc;
  uint32_t d;
};

struct Q6K {
  static constexpr int kBlockBytes = 210;
  static constexpr bool kWide = false;
  static constexpr bool kHalfBlock = true;
  using Lane = Q6Half;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h, int n) {
    Lane q;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int a = 0; a < 2; ++a)
        q.ql[a][part] = *reinterpret_cast<const uint2*>(b + 64 * n + 32 * a +
                                                        16 * part + 8 * h);
      q.qh[part] =
          *reinterpret_cast<const uint2*>(b + 128 + 32 * n + 16 * part + 8 * h);
    }
    q.sc = *reinterpret_cast<const uint2*>(b + 192 + 8 * n);
    q.d = *reinterpret_cast<const uint16_t*>(b + 208);
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int g) {
    const int i = 2 * g;
    const uint32_t word = (i < 4 ? q.sc.x : q.sc.y) >> (8 * (i & 3));
    const float d = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(q.d)));
    return __builtin_bit_cast(
        uint32_t,
        half2_t{
            static_cast<_Float16>(
                d * static_cast<float>(static_cast<int8_t>(word & 0xffu))),
            static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(
                                          (word >> 8) & 0xffu)))});
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int g, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.ql[g & 1][part];
    const uint2 high = q.qh[part];
    const int shift = 4 * (g >> 1);
    const uint32_t b0 = ((low.x >> shift) & 0x0f0f0f0fu) |
                        (((high.x >> (2 * g)) & 0x03030303u) << 4);
    const uint32_t b1 = ((low.y >> shift) & 0x0f0f0f0fu) |
                        (((high.y >> (2 * g)) & 0x03030303u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const _Float16 sc = part ? s.y : s.x;
    const half2_t scale = {sc, sc};
    const half2_t magic = {static_cast<_Float16>(-1056.0f),
                           static_cast<_Float16>(-1056.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

struct Q8Lane {
  uint2 qs[8][2];
  uint32_t d[4];
};

struct Q8 {
  static constexpr int kBlockBytes = 8 * 34;
  static constexpr bool kWide = true;
  static constexpr bool kHalfBlock = false;
  using Lane = Q8Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    Lane q;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const uint32_t d = (q.d[j / 2] >> (16 * (j % 2))) & 0xffffu;
    return d | d << 16;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint32_t b0 = q.qs[j][part].x ^ 0x80808080u,
                   b1 = q.qs[j][part].y ^ 0x80808080u;
    const half2_t scale = __builtin_bit_cast(half2_t, affine);
    const half2_t magic = {static_cast<_Float16>(-1152.0f),
                           static_cast<_Float16>(-1152.0f)};
    const uint32_t p[4] = {__builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u),
                           __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u)};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

struct F32Lane {
  const float* p;
  int h;
};

struct F32 {
  static constexpr int kBlockBytes = 256 * 4;
  static constexpr bool kWide = false;
  static constexpr bool kHalfBlock = false;
  using Lane = F32Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h,
                                              int = 0) {
    return {reinterpret_cast<const float*>(b), h};
  }
  static __device__ __forceinline__ uint32_t affine(const Lane&, int) {
    return 0u;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t, uint32_t* out) {
    const float* fp = q.p + j * 32 + part * 16 + q.h * 8;
    const float4 v0 = *reinterpret_cast<const float4*>(fp);
    const float4 v1 = *reinterpret_cast<const float4*>(fp + 4);
    out[0] = __builtin_bit_cast(
        uint32_t,
        half2_t{static_cast<_Float16>(v0.x), static_cast<_Float16>(v0.y)});
    out[1] = __builtin_bit_cast(
        uint32_t,
        half2_t{static_cast<_Float16>(v0.z), static_cast<_Float16>(v0.w)});
    out[2] = __builtin_bit_cast(
        uint32_t,
        half2_t{static_cast<_Float16>(v1.x), static_cast<_Float16>(v1.y)});
    out[3] = __builtin_bit_cast(
        uint32_t,
        half2_t{static_cast<_Float16>(v1.z), static_cast<_Float16>(v1.w)});
  }
};

template<typename F, bool kFull>
__global__ __launch_bounds__(kThreads) void wmma_dense_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, int ldx,
    float* __restrict__ out, int ldo, uint32_t t_count, uint32_t k,
    uint32_t tile0, uint32_t row_blocks, uint32_t tiles,
    uint32_t chunk_rows, uint32_t chunk_tiles) {
  __shared__ __attribute__((aligned(16))) _Float16 act[2][kTile * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;

  uint32_t index = blockIdx.x;
  const uint32_t tile_chunk = index / (row_blocks * chunk_tiles);
  index -= tile_chunk * row_blocks * chunk_tiles;
  const uint32_t tiles_here =
      min(chunk_tiles, tiles - tile_chunk * chunk_tiles);
  const uint32_t row_chunk = index / (chunk_rows * tiles_here);
  index -= row_chunk * chunk_rows * tiles_here;
  const uint32_t rows_here =
      min(chunk_rows, row_blocks - row_chunk * chunk_rows);
  const uint32_t tile = tile_chunk * chunk_tiles + index / rows_here;
  const uint32_t block = row_chunk * chunk_rows + index % rows_here;

  const uint32_t row = block * kRows + wave * 16 + lane % 16;
  const uint8_t* wr = w + (uint64_t)row * row_bytes;
  const uint32_t t0 = (tile0 + tile) * kTile;
  const uint32_t rows16 = (t_count - t0 + 15) / 16;
  const int live = (int)(rows16 < 8 ? rows16 : 8);

  constexpr int kPer = kStageK * kTile / kThreads;
  constexpr int kVec = kPer * 4 / 16;  // 16-byte loads per stage (FP32 input)
  constexpr int kAhead = F::kWide ? 1 : 2;
  const uint32_t st = tid % kTile, sh = tid / kTile;
  const float* xs =
      kFull || t0 + st < t_count
          ? x + (uint64_t)(t0 + st) * (uint32_t)ldx + kPer * sh
          : nullptr;
  _Float16* as0 = act[0] + st * kPitch + kPer * sh;
  _Float16* as1 = act[1] + st * kPitch + kPer * sh;
  u32x4 ring[kAhead][kVec];
  const auto fetch = [&](u32x4(&slot)[kVec], uint32_t k0) {
    if (kFull || xs) {
#pragma unroll
      for (int c = 0; c < kVec; ++c)
        slot[c] = reinterpret_cast<const u32x4*>(xs + k0)[c];
    }
  };
  int g = 0;
  const auto store = [&](const u32x4(&slot)[kVec]) {
    if (kFull || xs) {
      _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
      for (int c = 0; c < kPer / 8; ++c) {
        const float4 a = __builtin_bit_cast(float4, slot[2 * c]),
                     b = __builtin_bit_cast(float4, slot[2 * c + 1]);
        *reinterpret_cast<half8*>(as + 8 * c) =
            half8{(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                  (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
      }
    }
  };

  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    acc[t] = float8{};

  const uint32_t blocks = k / 256;
  typename F::Lane next = F::load(wr, h, 0);
#pragma unroll
  for (uint32_t a = 0; a < static_cast<uint32_t>(kAhead); ++a)
    if (a * static_cast<uint32_t>(kStageK) < k)
      fetch(ring[a], a * static_cast<uint32_t>(kStageK));
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename F::Lane q = next;
    if constexpr (!F::kHalfBlock) {
      if (sb + 1 < blocks)
        next = F::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h, 0);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (F::kHalfBlock) {
        if (stage == 0) {
          next = F::load(wr + (uint64_t)sb * F::kBlockBytes, h, 1);
        } else if (stage == 2) {
          q = next;
          if (sb + 1 < blocks)
            next = F::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h, 0);
        }
      }
      const uint32_t k0 = sb * 256 + stage * kStageK;
      store(ring[stage % kAhead]);
      lds_barrier();
      if (k0 + kAhead * kStageK < k)
        fetch(ring[stage % kAhead], k0 + kAhead * kStageK);
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = (F::kHalfBlock ? (stage & 1) : stage) * 2 + jj;
        const uint32_t affine = F::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          F::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            words[4 + i] = other_half(words[i]);
          const u32x8 b = {words[0], words[1], words[2], words[3],
                           words[4], words[5], words[6], words[7]};
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            const uint4 own = *reinterpret_cast<const uint4*>(
                act[g & 1] + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
            return u32x8{own.x,
                         own.y,
                         own.z,
                         own.w,
                         other_half(own.x),
                         other_half(own.y),
                         other_half(own.z),
                         other_half(own.w)};
          };
#pragma unroll
          for (int t = 0; t < 8; ++t)
            if (t < live)
              acc[t] = wmma_f16(b, frag(t), acc[t]);
        }
      }
      ++g;
    }
  }

  const uint32_t row0 = row - lane % 16;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live)
      continue;
    const uint32_t token = t0 + t * 16 + lane % 16;
    if (!kFull && token >= t_count)
      continue;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      out[(uint64_t)token * (uint32_t)ldo + row0 + 2 * e + h] =
          finite_or_zero(acc[t][e]);
  }
}

struct DenseChunks {
  uint32_t rows, tiles;
};

DenseChunks dense_chunks(uint64_t block_bytes, uint64_t tile_bytes,
                         uint32_t blocks, uint32_t tiles) {
  constexpr uint64_t kCache = 32ull << 20, kRowChunk = 5ull << 20,
                     kTileChunk = 12ull << 20;
  const uint64_t weights = block_bytes * blocks;
  const auto fit = [](uint64_t budget, uint64_t unit, uint32_t count) {
    return (uint32_t)std::min<uint64_t>(count,
                                        std::max<uint64_t>(1, budget / unit));
  };
  if (weights <= kCache)
    return {blocks, 1};
  if (tile_bytes * tiles <= kCache / 4 && block_bytes * 8 <= kRowChunk)
    return {fit(kRowChunk, block_bytes, blocks), tiles};
  if (weights >= 2 * kCache)
    return {fit(kRowChunk, block_bytes, blocks),
            fit(kTileChunk, tile_bytes, tiles)};
  return {blocks, 1};
}

template<typename F>
void dense_launch(hipStream_t s, const uint8_t* w, uint32_t n_rows, uint32_t k,
                  const float* x, int ldx, float* out, int ldo,
                  uint32_t t_count) {
  const uint32_t full = t_count / kTile, blocks = n_rows / kRows;
  if (full) {
    const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
    const DenseChunks c = dense_chunks(
        kRows * row_bytes, (uint64_t)kTile * k * sizeof(float), blocks, full);
    wmma_dense_kernel<F, true><<<dim3(blocks * full), kThreads, 0, s>>>(
        w, x, ldx, out, ldo, t_count, k, 0, blocks, full,
        std::min(c.rows, blocks), std::min(c.tiles, full));
  }
  if (t_count % kTile) {
    wmma_dense_kernel<F, false><<<dim3(blocks), kThreads, 0, s>>>(
        w, x, ldx, out, ldo, t_count, k, full, blocks, 1, blocks, 1);
  }
}

// Narrow FP16 WMMA GEMM for small-N Q8_0 matrices (e.g. n=24, 72, 128).
// Block tile: BM=16 rows x BN=64 tokens, 4 waves (16 tokens/wave).
// Zero quantization pass, zero unroll warnings, fills all 40 CUs.
__global__ __launch_bounds__(128) void wmma_q8_narrow_k(
    const uint8_t* __restrict__ w, const float* __restrict__ x, int ldx,
    float* __restrict__ out, int ldo, uint32_t t_count, uint32_t n_rows,
    uint32_t k) {
  constexpr int kTile = 64;
  constexpr int kStageK = 64;
  constexpr int kPitch = kStageK + 8;  // 72 halves
  __shared__ __align__(16) _Float16 act[kTile * kPitch];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane = tid % 32;
  const int h = lane / 16;
  const uint32_t row = blockIdx.y * 16 + (lane % 16);
  const uint32_t row_clamped = min(row, n_rows - 1);
  const uint32_t t0 = blockIdx.x * kTile;
  const uint64_t row_bytes = static_cast<uint64_t>(k / 256) * Q8::kBlockBytes;
  const uint8_t* wr = w + static_cast<uint64_t>(row_clamped) * row_bytes;

  // 128 threads cooperatively stage 64 tokens x 64 halves (2 threads/token).
  const uint32_t st = tid / 2;         // 0..63
  const uint32_t sh = (tid % 2) * 32;  // 0 or 32
  const uint32_t tok_s = t0 + st;
  const bool st_live = tok_s < t_count;
  const float* xs =
      st_live ? (x + static_cast<uint64_t>(tok_s) * ldx + sh) : nullptr;
  _Float16* as = act + st * kPitch + sh;

  float8 acc = float8{};
  const uint32_t blocks = k / 256;
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    const Q8::Lane q = Q8::load(wr + static_cast<uint64_t>(sb) * Q8::kBlockBytes, h, 0);
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      const uint32_t k0 = sb * 256 + stage * kStageK;
      if (st_live) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float4 a = *reinterpret_cast<const float4*>(xs + k0 + c * 8);
          const float4 b = *reinterpret_cast<const float4*>(xs + k0 + c * 8 + 4);
          *reinterpret_cast<half8*>(as + c * 8) =
              half8{(_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                    (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          *reinterpret_cast<u32x4*>(as + c * 8) = u32x4{0u, 0u, 0u, 0u};
        }
      }
      lds_barrier();
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = Q8::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          Q8::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            words[4 + i] = other_half(words[i]);
          const u32x8 b = {words[0], words[1], words[2], words[3],
                           words[4], words[5], words[6], words[7]};
          const int kk = jj * 32 + e * 16;
          const uint4 own = *reinterpret_cast<const uint4*>(
              act + (wave * 16 + lane % 16) * kPitch + kk + 8 * h);
          const u32x8 a = {own.x,
                           own.y,
                           own.z,
                           own.w,
                           other_half(own.x),
                           other_half(own.y),
                           other_half(own.z),
                           other_half(own.w)};
          acc = wmma_f16(b, a, acc);
        }
      }
      lds_barrier();
    }
  }

  const uint32_t tok_o = t0 + wave * 16 + (lane % 16);
  if (tok_o < t_count) {
    const uint32_t row0 = blockIdx.y * 16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t r = row0 + 2 * e + h;
      if (r < n_rows) {
        out[static_cast<uint64_t>(tok_o) * ldo + r] = finite_or_zero(acc[e]);
      }
    }
  }
}

}  // namespace

bool TryWmmaDenseGemm(hipStream_t s, int type, const void* w, int n, int k,
                      const float* x, int ldx, float* out, int ldo,
                      int t_count) {
  if (t_count < 16 || n <= 0 || k <= 0 || (k % 256) != 0 || (ldx % 4) != 0) {
    return false;
  }
  if (type == kTQ8_0 && n < kRows) {
    const dim3 grid(static_cast<unsigned>((t_count + 63) / 64),
                    static_cast<unsigned>((n + 15) / 16));
    wmma_q8_narrow_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t*>(w), x, ldx, out, ldo,
        static_cast<uint32_t>(t_count), static_cast<uint32_t>(n),
        static_cast<uint32_t>(k));
    return true;
  }
  if ((n % kRows) != 0) {
    return false;
  }
  if (type != kTQ8_0 && type != kTQ4_K && type != kTQ5_K && type != kTQ6_K &&
      type != kTF32) {
    return false;
  }
  const auto* wb = static_cast<const uint8_t*>(w);
  const uint32_t nu = static_cast<uint32_t>(n);
  const uint32_t ku = static_cast<uint32_t>(k);
  const uint32_t tu = static_cast<uint32_t>(t_count);
  switch (type) {
    case kTF32:
      dense_launch<F32>(s, wb, nu, ku, x, ldx, out, ldo, tu);
      return true;
    case kTQ8_0:
      dense_launch<Q8>(s, wb, nu, ku, x, ldx, out, ldo, tu);
      return true;
    case kTQ4_K:
      dense_launch<Q4K>(s, wb, nu, ku, x, ldx, out, ldo, tu);
      return true;
    case kTQ5_K:
      dense_launch<Q5K>(s, wb, nu, ku, x, ldx, out, ldo, tu);
      return true;
    case kTQ6_K:
      dense_launch<Q6K>(s, wb, nu, ku, x, ldx, out, ldo, tu);
      return true;
    default:
      return false;
  }
}

namespace {

// -----------------------------------------------------------------------------
// Routed MXFP4 MoE WMMA kernels (64-slot tiles, fused ClampedReluSqr + sorted
// FP16 intermediate), adapted from deepseek41flash ds41_routed_f16.hip.cpp.
constexpr int kMoeSlots = 64;
constexpr int kMoeActPitch = kStageK + 8;  // 72 halves per row

struct Mxfp4Raw {
  uint32_t w[34];  // 136 bytes = eight 17-byte MXFP4 blocks (256 weights)
};

__device__ __forceinline__ Mxfp4Raw load_mxfp4_256(const uint8_t* p) {
  const auto* a = reinterpret_cast<const uint32_t*>(p);
  Mxfp4Raw b;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const u32x4 v = reinterpret_cast<const u32x4*>(a)[i];
    b.w[4 * i] = v.x;
    b.w[4 * i + 1] = v.y;
    b.w[4 * i + 2] = v.z;
    b.w[4 * i + 3] = v.w;
  }
  b.w[32] = a[32];
  b.w[33] = a[33];
  return b;
}

struct Mxfp4Sub {
  uint32_t q0, q1, q2, q3, scale;
};

__device__ __forceinline__ uint32_t word_at(const Mxfp4Raw& b, int q) {
  return q % 4 == 0
             ? b.w[q / 4]
             : __builtin_amdgcn_alignbyte(b.w[q / 4 + 1], b.w[q / 4], q % 4);
}

__device__ __forceinline__ Mxfp4Sub mxfp4_sub(const Mxfp4Raw& b, int ib) {
  const int off = 17 * ib;
  const uint32_t e = (b.w[off / 4] >> (8 * (off % 4))) & 0xffu;
  const float scale =
      __builtin_bit_cast(float, e ? e << 23 : 0x00400000u);  // 2^(e - 127)
  const uint32_t sc =
      __builtin_bit_cast(uint32_t, half2_t{static_cast<_Float16>(scale), 0.0f});
  return {word_at(b, off + 1), word_at(b, off + 5), word_at(b, off + 9),
          word_at(b, off + 13), sc};
}

__device__ __forceinline__ uint32_t mxfp4_high_bytes(uint32_t nibbles) {
  return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u,
                               nibbles & 0x07070707u) |
         ((nibbles & 0x08080808u) << 4);
}

__device__ __forceinline__ void mxfp4_decode8(const Mxfp4Sub& s, int l,
                                              uint32_t* out) {
  const uint32_t odd = 0u - static_cast<uint32_t>(l & 1);
  const uint32_t a = (s.q2 & odd) | (s.q0 & ~odd);
  const uint32_t b = (s.q3 & odd) | (s.q1 & ~odd);
  const uint32_t shift = l >= 2 ? 4u : 0u;
  const uint2 bytes =
      make_uint2(mxfp4_high_bytes(a >> shift), mxfp4_high_bytes(b >> shift));
  const half2_t sc = __builtin_bit_cast(half2_t, s.scale);
  const half2_t scale = {sc.x, sc.x};
  const uint32_t p[4] = {__builtin_amdgcn_perm(bytes.x, 0u, 0x050c040cu),
                         __builtin_amdgcn_perm(bytes.x, 0u, 0x070c060cu),
                         __builtin_amdgcn_perm(bytes.y, 0u, 0x050c040cu),
                         __builtin_amdgcn_perm(bytes.y, 0u, 0x070c060cu)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] =
        __builtin_bit_cast(uint32_t, __builtin_bit_cast(half2_t, p[i]) * scale);
}

__device__ __forceinline__ void share_mxfp4_sub(const Mxfp4Sub& mine, int h,
                                                Mxfp4Sub (&sub)[2]) {
  struct Words {
    uint32_t w[5];
  };
  const Words mw = __builtin_bit_cast(Words, mine);
  Words w0, w1;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const uint32_t o = other_half(mw.w[i]);
    w0.w[i] = h ? o : mw.w[i];
    w1.w[i] = h ? mw.w[i] : o;
  }
  sub[0] = __builtin_bit_cast(Mxfp4Sub, w0);
  sub[1] = __builtin_bit_cast(Mxfp4Sub, w1);
}

__device__ __forceinline__ float fast_tanh_pos(float y) {
  if (y < 0.0625f) {
    const float y2 = y * y;
    return y * (1.0f - y2 * ((1.0f / 3.0f) - y2 * (2.0f / 15.0f)));
  }
  const float e = __builtin_amdgcn_exp2f(-0x1.715476p+1f * y);
  return (1.0f - e) / (1.0f + e);
}

template<bool kUpRelu>
__global__ __launch_bounds__(256) void wmma_mxfp4_routed_kernel(
    const uint8_t* __restrict__ w, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ tiles, float limit, void* __restrict__ y,
    uint32_t m, uint32_t k) {
  constexpr int kTiles = kMoeSlots / 16;   // 4
  constexpr int kParts = 256 / kMoeSlots;  // 4 threads staging one slot row
  constexpr int kVec = kStageK / kParts / 8;  // 2 u32x4 loads per thread
  __shared__ __attribute__((aligned(16))) _Float16 act[2][kMoeSlots * kMoeActPitch];
  __shared__ int32_t slot_of[kMoeSlots];

  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int t0 = (tile >> 16) * kMoeSlots;
  const int begin = offsets[expert] + t0;
  const int count =
      kMoeSlots < offsets[expert + 1] - begin ? kMoeSlots : offsets[expert + 1] - begin;
  const int live = (count + 15) / 16;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;

  if (tid < kMoeSlots)
    slot_of[tid] = tid < count ? sorted[begin + tid] : -1;

  constexpr int kWaveRows = 32;  // 2 halves of 16 rows per wave (p = 0, 1)
  const uint32_t r_wave = blockIdx.x * 8 * kWaveRows + wave * kWaveRows;
  const uint64_t row_bytes = (uint64_t)k / 256 * 136ull;
  const uint64_t exp_bytes = (uint64_t)m * row_bytes;
  const uint8_t* exp_base = w + (uint64_t)expert * exp_bytes;
  const uint32_t row0 = r_wave + lane % 16;
  const uint32_t row1 = row0 + 16;
  const uint8_t* own =
      exp_base + (uint64_t)((h ? row1 : row0) < m ? (h ? row1 : row0) : m - 1) *
                     row_bytes;

  float8 acc[2][kTiles];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
      acc[p][t] = float8{};

  const int st = tid % kMoeSlots, sq = tid / kMoeSlots;
  __syncthreads();
  const int32_t s_slot = slot_of[st];
  const uint64_t x_row =
      kUpRelu ? (uint64_t)(s_slot / (int)x_div) : (uint64_t)begin + (uint64_t)st;
  const _Float16* xs =
      s_slot >= 0 ? x + x_row * k + (uint32_t)(kStageK / kParts * sq) : nullptr;
  const int as = st * kMoeActPitch + kStageK / kParts * sq;
  u32x4 next[kVec];
  if (xs) {
#pragma unroll
    for (int c = 0; c < kVec; ++c)
      reinterpret_cast<u32x4*>(act[0] + as)[c] =
          reinterpret_cast<const u32x4*>(xs)[c];
  }
  __syncthreads();

  const uint32_t blocks = k / 256;
  Mxfp4Raw next_blk = load_mxfp4_256(own);
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    Mxfp4Raw mine = next_blk;
    if (sb + 1 < blocks)
      next_blk = load_mxfp4_256(own + (uint64_t)(sb + 1) * 136ull);
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      const uint32_t k_next = sb * 256 + (stage + 1) * kStageK;
      const bool more = xs && k_next < k;
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          next[c] = reinterpret_cast<const u32x4*>(xs + k_next)[c];
      }
      const _Float16* cur = act[stage % 2];
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int ib = stage * 2 + jj;
        Mxfp4Sub sub[2];
        share_mxfp4_sub(mxfp4_sub(mine, ib), h, sub);
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) {
          u32x8 b[2];
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            uint32_t words[4];
            mxfp4_decode8(sub[p], 2 * e2 + h, words);
            b[p] = u32x8{words[0],
                         words[1],
                         words[2],
                         words[3],
                         other_half(words[0]),
                         other_half(words[1]),
                         other_half(words[2]),
                         other_half(words[3])};
          }
          const int kk = jj * 32 + e2 * 16;
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            if (t < live) {
              const _Float16* ar = cur + (t * 16 + lane % 16) * kMoeActPitch + kk;
              const u32x4 a0 = *reinterpret_cast<const u32x4*>(ar + 8 * h);
              const u32x4 a1 = *reinterpret_cast<const u32x4*>(ar + 8 - 8 * h);
              const u32x8 a =
                  __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7);
#pragma unroll
              for (int p = 0; p < 2; ++p)
                acc[p][t] = wmma_f16(b[p], a, acc[p][t]);
            }
          }
        }
      }
      if (more) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          reinterpret_cast<u32x4*>(act[1 - stage % 2] + as)[c] = next[c];
      }
      lds_barrier();
    }
  }

#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live)
      continue;
    const int32_t slot = slot_of[t * 16 + lane % 16];
    const int32_t pos = begin + t * 16 + lane % 16;
    if (slot < 0)
      continue;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t r = r_wave + 2 * e + lane / 16;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t out_r = r + 16 * p;
        if (out_r >= m)
          continue;
        float val = finite_or_zero(acc[p][t][e]);
        if constexpr (kUpRelu) {
          if (val <= 0.0f) {
            val = 0.0f;
          } else {
            const float c =
                limit > 0.0f ? limit * fast_tanh_pos(val / limit) : val;
            val = c * c;
          }
          static_cast<_Float16*>(y)[(uint64_t)pos * m + out_r] =
              static_cast<_Float16>(val);
        } else {
          static_cast<float*>(y)[(uint64_t)slot * m + out_r] = val;
        }
      }
    }
  }
}

__global__ void float_to_f16_k(const float* __restrict__ src,
                               _Float16* __restrict__ dst, uint64_t n) {
  const uint64_t i = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 4 <= n) {
    const float4 v = *reinterpret_cast<const float4*>(src + i);
    typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
    *reinterpret_cast<half4_t*>(dst + i) =
        half4_t{(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
  } else {
    for (uint64_t j = i; j < n; ++j)
      dst[j] = (_Float16)src[j];
  }
}

__global__ void moe_tile_plan_k(const int* __restrict__ offsets, int n_expert,
                                int slot_tile, int* __restrict__ tiles,
                                int max_tiles) {
  __shared__ int tile_cnt[1024];
  __shared__ int tile_off[1024];
  const int tid = threadIdx.x;
  for (int i = tid; i < max_tiles; i += blockDim.x)
    tiles[i] = -1;
  for (int e = tid; e < n_expert; e += blockDim.x) {
    const int cnt = offsets[e + 1] - offsets[e];
    tile_cnt[e] = cnt > 0 ? (cnt + slot_tile - 1) / slot_tile : 0;
  }
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int e = 0; e < n_expert; ++e) {
      tile_off[e] = sum;
      sum += tile_cnt[e];
    }
  }
  __syncthreads();
  for (int e = tid; e < n_expert; e += blockDim.x) {
    const int base = tile_off[e];
    const int nt = tile_cnt[e];
    for (int k = 0; k < nt; ++k) {
      if (base + k < max_tiles)
        tiles[base + k] = e | (k << 16);
    }
  }
}

}  // namespace

void FloatToF16(hipStream_t s, const float* src, void* dst_f16, std::size_t n) {
  if (n == 0)
    return;
  float_to_f16_k<<<(unsigned)((n + 1023) / 1024), 256, 0, s>>>(
      src, static_cast<_Float16*>(dst_f16), static_cast<uint64_t>(n));
}

void MoeTilePlan(hipStream_t s, const int* offsets, int n_expert, int slot_tile,
                 int* tiles, int max_tiles) {
  if (max_tiles <= 0 || n_expert <= 0 || n_expert > 1024)
    return;
  moe_tile_plan_k<<<1, 512, 0, s>>>(offsets, n_expert, slot_tile, tiles,
                                    max_tiles);
}

void WmmaMoeUpReluSqrF16(hipStream_t s, const void* w, int m, int k,
                         const void* latent_f16, int n_used,
                         const int* sorted_pairs, const int* offsets,
                         const int* tiles, int max_tiles, float relu_clamp,
                         void* expert_h_f16) {
  if (max_tiles <= 0 || m <= 0 || k <= 0)
    return;
  const dim3 grid(static_cast<unsigned>((m + 255) / 256),
                  static_cast<unsigned>(max_tiles));
  wmma_mxfp4_routed_kernel<true><<<grid, 256, 0, s>>>(
      static_cast<const uint8_t*>(w), static_cast<const _Float16*>(latent_f16),
      static_cast<uint32_t>(n_used), sorted_pairs, offsets, tiles, relu_clamp,
      expert_h_f16, static_cast<uint32_t>(m), static_cast<uint32_t>(k));
}

void WmmaMoeDownF32(hipStream_t s, const void* w, int m, int k,
                    const void* expert_h_f16, const int* sorted_pairs,
                    const int* offsets, const int* tiles, int max_tiles,
                    float* expert_y) {
  if (max_tiles <= 0 || m <= 0 || k <= 0)
    return;
  const dim3 grid(static_cast<unsigned>((m + 255) / 256),
                  static_cast<unsigned>(max_tiles));
  wmma_mxfp4_routed_kernel<false><<<grid, 256, 0, s>>>(
      static_cast<const uint8_t*>(w),
      static_cast<const _Float16*>(expert_h_f16), 1u, sorted_pairs, offsets,
      tiles, 0.0f, expert_y, static_cast<uint32_t>(m), static_cast<uint32_t>(k));
}

}  // namespace gufo::models::nemochonk::hip

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
