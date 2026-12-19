// HIP kernels for Mistral NemoChonk Nano (gfx1151).
// Dequantization layouts follow llama.cpp ggml-quants.c / ggml-common.h (MIT).
#include "src/models/nemochonk/hip/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gufo::models::nemochonk::hip {
namespace {

constexpr int kWave = 32;
constexpr int kGemmWaves = 8;

__device__ __forceinline__ float f16_to_f32(uint16_t u) {
  __half_raw r;
  r.x = u;
  return __half2float(__half(r));
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,    13,   25,  38,  53,  69,  89,  113};
__constant__ int8_t kMxfp4[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                  0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
  const uint32_t bits =
      x < 2 ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q,
                                             uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

template<int T>
struct Q;

template<>
struct Q<kTF32> {
  static constexpr int IE = 4, IPB = 1, BB = 16;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    for (int i = 0; i < 4; ++i)
      w[i] = __uint_as_float(ld32(b + 4 * i));
  }
};
template<>
struct Q<kTF16> {
  static constexpr int IE = 8, IPB = 1, BB = 16;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    for (int i = 0; i < 8; ++i)
      w[i] = f16_to_f32(ld16(b + 2 * i));
  }
};
template<>
struct Q<kTBF16> {
  static constexpr int IE = 8, IPB = 1, BB = 16;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    for (int i = 0; i < 8; ++i)
      w[i] = bf16_to_f32(ld16(b + 2 * i));
  }
};
template<>
struct Q<kTQ8_0> {
  static constexpr int IE = 32, IPB = 1, BB = 34;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    const float d = f16_to_f32(ld16(b));
    for (int i = 0; i < 32; ++i)
      w[i] = d * static_cast<float>(static_cast<int8_t>(b[2 + i]));
  }
};
template<>
struct Q<kTQ5_0> {
  static constexpr int IE = 32, IPB = 1, BB = 22;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    const float d = f16_to_f32(ld16(b));
    const uint32_t qh = ld32(b + 2);
    const uint8_t* qs = b + 6;
    for (int j = 0; j < 16; ++j) {
      const int x0 = ((qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16;
      const int x1 = ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
      w[j] = static_cast<float>(x0) * d;
      w[j + 16] = static_cast<float>(x1) * d;
    }
  }
};
template<>
struct Q<kTIQ4_NL> {
  static constexpr int IE = 32, IPB = 1, BB = 18;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    const float d = f16_to_f32(ld16(b));
    const uint8_t* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
      w[j] = d * static_cast<float>(kIq4nl[qs[j] & 0xF]);
      w[j + 16] = d * static_cast<float>(kIq4nl[qs[j] >> 4]);
    }
  }
};
template<>
struct Q<kTMXFP4> {
  static constexpr int IE = 32, IPB = 1, BB = 17;
  __device__ static void deq(const uint8_t* b, int, float* w) {
    const float d = e8m0_to_fp32_half(b[0]);
    const uint8_t* qs = b + 1;
    for (int j = 0; j < 16; ++j) {
      w[j] = d * static_cast<float>(kMxfp4[qs[j] & 0xF]);
      w[j + 16] = d * static_cast<float>(kMxfp4[qs[j] >> 4]);
    }
  }
};
template<>
struct Q<kTIQ4_XS> {
  static constexpr int IE = 32, IPB = 8, BB = 136;
  __device__ static void deq(const uint8_t* b, int ib, float* w) {
    const float d = f16_to_f32(ld16(b));
    const uint32_t sh = ld16(b + 2);
    const uint8_t* sl = b + 4;
    const uint8_t* qs = b + 8 + 16 * ib;
    const int ls =
        ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    for (int j = 0; j < 16; ++j) {
      w[j] = dl * static_cast<float>(kIq4nl[qs[j] & 0xF]);
      w[j + 16] = dl * static_cast<float>(kIq4nl[qs[j] >> 4]);
    }
  }
};
template<>
struct Q<kTQ4_K> {
  static constexpr int IE = 32, IPB = 8, BB = 144;
  __device__ static void deq(const uint8_t* b, int s, float* w) {
    const float d = f16_to_f32(ld16(b));
    const float dmin = f16_to_f32(ld16(b + 2));
    uint8_t sc, m;
    scale_min_k4(s, b + 4, &sc, &m);
    const uint8_t* qs = b + 16 + 32 * (s / 2);
    const float d1 = d * sc, m1 = dmin * m;
    for (int l = 0; l < 32; ++l)
      w[l] =
          d1 * static_cast<float>((s & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
  }
};
template<>
struct Q<kTQ5_K> {
  static constexpr int IE = 32, IPB = 8, BB = 176;
  __device__ static void deq(const uint8_t* b, int s, float* w) {
    const float d = f16_to_f32(ld16(b));
    const float dmin = f16_to_f32(ld16(b + 2));
    uint8_t sc, m;
    scale_min_k4(s, b + 4, &sc, &m);
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48 + 32 * (s / 2);
    const float d1 = d * sc, m1 = dmin * m;
    for (int l = 0; l < 32; ++l) {
      const int lo = (s & 1) ? (ql[l] >> 4) : (ql[l] & 0xF);
      const int hi = (qh[l] >> s) & 1 ? 16 : 0;
      w[l] = d1 * static_cast<float>(lo + hi) - m1;
    }
  }
};
template<>
struct Q<kTQ6_K> {
  static constexpr int IE = 32, IPB = 8, BB = 210;
  __device__ static void deq(const uint8_t* b, int s, float* w) {
    const int half = s / 4, qd = s % 4;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + 128 + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half;
    const float d = f16_to_f32(ld16(b + 208));
    for (int l = 0; l < 32; ++l) {
      const int lo =
          qd < 2 ? (ql[(qd & 1) * 32 + l] & 0xF) : (ql[(qd & 1) * 32 + l] >> 4);
      const int hi = (qh[l] >> (2 * qd)) & 3;
      const int q = (lo | (hi << 4)) - 32;
      w[l] =
          d * static_cast<float>(sc[l / 16 + 2 * qd]) * static_cast<float>(q);
    }
  }
};

template<int T>
struct TypeTag {
  static constexpr int value = T;
};

template<class F>
void DispatchType(int type, F&& f) {
  switch (type) {
    case kTF32:
      f(TypeTag<kTF32>{});
      break;
    case kTF16:
      f(TypeTag<kTF16>{});
      break;
    case kTBF16:
      f(TypeTag<kTBF16>{});
      break;
    case kTQ8_0:
      f(TypeTag<kTQ8_0>{});
      break;
    case kTQ5_0:
      f(TypeTag<kTQ5_0>{});
      break;
    case kTIQ4_NL:
      f(TypeTag<kTIQ4_NL>{});
      break;
    case kTIQ4_XS:
      f(TypeTag<kTIQ4_XS>{});
      break;
    case kTQ4_K:
      f(TypeTag<kTQ4_K>{});
      break;
    case kTQ5_K:
      f(TypeTag<kTQ5_K>{});
      break;
    case kTQ6_K:
      f(TypeTag<kTQ6_K>{});
      break;
    case kTMXFP4:
      f(TypeTag<kTMXFP4>{});
      break;
    default:
      throw std::runtime_error("nemochonk: unsupported weight type " +
                               std::to_string(type));
  }
}

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("nemochonk HIP ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wave_sum(float v) {
  for (int o = kWave / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o, kWave);
  return v;
}

// -----------------------------------------------------------------------------
// Vectorized GEMV & MoE GEMV (gfx1151, adapted from deepseek41flash)
__device__ __forceinline__ float q8_half_bits(uint32_t bits) {
  return static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xffffu)));
}

__device__ __forceinline__ float accum32_f4(float acc, const float* w,
                                            const float* x) {
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    const float4 f = *reinterpret_cast<const float4*>(x + i);
    acc = __builtin_fmaf(w[i], f.x, acc);
    acc = __builtin_fmaf(w[i + 1], f.y, acc);
    acc = __builtin_fmaf(w[i + 2], f.z, acc);
    acc = __builtin_fmaf(w[i + 3], f.w, acc);
  }
  return acc;
}

struct RawQ8Block {
  uint32_t r[9];
};

__device__ __forceinline__ RawQ8Block load_q8_block(const uint8_t* block,
                                                    bool odd) {
  const auto* words =
      reinterpret_cast<const uint32_t*>(block - (odd ? 2 : 0));
  RawQ8Block raw;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    raw.r[i] = words[i];
  }
  return raw;
}

__device__ __forceinline__ void decode_q8_block(const RawQ8Block& raw, bool odd,
                                                float (&w)[32]) {
  const float d = q8_half_bits(odd ? (raw.r[0] >> 16) : raw.r[0]);
  uint32_t qs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qs[i] = odd ? raw.r[i + 1]
                : __builtin_amdgcn_alignbyte(raw.r[i + 1], raw.r[i], 2);
  }
  const auto* q = reinterpret_cast<const int8_t*>(qs);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    w[i] = d * static_cast<float>(q[i]);
  }
}

template<int S, int kCols>
__global__ __launch_bounds__(kWave* kGemmWaves) void gemv_q8_0_k(
    const uint8_t* __restrict__ w, uint32_t n_rows, uint32_t k,
    const float* __restrict__ x, uint64_t x_stride, float* __restrict__ y,
    uint32_t y_stride, uint32_t t_count) {
  constexpr int kTasks = 8;
  constexpr int kRowsPerWave = kWave / kTasks;  // 4
  constexpr int kGroups = kGemmWaves / S;
  __shared__ float partial[S > 1 ? kCols : 1][kGemmWaves][kWave];

  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / S;
  const int slice = wave % S;
  const int t = lane % kTasks;
  const bool odd = (t & 1) != 0;
  const uint32_t row =
      (blockIdx.x * kGroups + group) * kRowsPerWave + lane / kTasks;
  const uint32_t blocks_per_row = k / 256;

  float acc[kCols] = {};
  if (row < n_rows) {
    const uint8_t* base =
        w + static_cast<uint64_t>(row) * blocks_per_row * 272ull;
    if constexpr (kCols == 1) {
      constexpr int U = 4;
      uint32_t blk = slice;
      for (; blk + (U - 1) * S < blocks_per_row; blk += U * S) {
        RawQ8Block raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          raw[u] =
              load_q8_block(base + static_cast<uint64_t>(blk + u * S) * 272ull +
                                34 * t,
                            odd);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          float wv[32];
          decode_q8_block(raw[u], odd, wv);
          acc[0] = accum32_f4(acc[0], wv, x + (blk + u * S) * 256 + 32 * t);
        }
      }
      for (; blk < blocks_per_row; blk += S) {
        const RawQ8Block raw =
            load_q8_block(base + static_cast<uint64_t>(blk) * 272ull + 34 * t,
                          odd);
        float wv[32];
        decode_q8_block(raw, odd, wv);
        acc[0] = accum32_f4(acc[0], wv, x + blk * 256 + 32 * t);
      }
    } else {
      RawQ8Block next{};
      if (slice < static_cast<int>(blocks_per_row)) {
        next = load_q8_block(
            base + static_cast<uint64_t>(slice) * 272ull + 34 * t, odd);
      }
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        const RawQ8Block raw = next;
        if (blk + S < blocks_per_row) {
          next = load_q8_block(
              base + static_cast<uint64_t>(blk + S) * 272ull + 34 * t, odd);
        }
        float wv[32];
        decode_q8_block(raw, odd, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (c < static_cast<int>(t_count)) {
            acc[c] =
                accum32_f4(acc[c], wv, x + c * x_stride + blk * 256 + 32 * t);
          }
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int off = kTasks / 2; off > 0; off >>= 1) {
      acc[c] += __shfl_xor(acc[c], off, kWave);
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      partial[c][wave][lane] = acc[c];
    }
    __syncthreads();
    if (slice != 0)
      return;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
#pragma unroll
      for (int s = 1; s < S; ++s) {
        acc[c] += partial[c][wave + s][lane];
      }
    }
  }
  if (t == 0 && row < n_rows) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c < static_cast<int>(t_count)) {
        y[static_cast<uint64_t>(c) * y_stride + row] = acc[c];
      }
    }
  }
}

template<int S, int kCols>
__global__ __launch_bounds__(kWave* kGemmWaves) void gemv_f32_k(
    const float* __restrict__ w, uint32_t n_rows, uint32_t k,
    const float* __restrict__ x, uint64_t x_stride, float* __restrict__ y,
    uint32_t y_stride, uint32_t t_count) {
  constexpr int kGroups = kGemmWaves / S;
  __shared__ float partial[S > 1 ? kCols : 1][kGemmWaves];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / S;
  const int slice = wave % S;
  const uint32_t row = blockIdx.x * kGroups + group;
  const uint32_t k4 = k / 4;
  float acc[kCols] = {};
  if (row < n_rows) {
    const float4* wr =
        reinterpret_cast<const float4*>(w + static_cast<uint64_t>(row) * k);
    constexpr uint32_t U = 2;
    const uint32_t step = S * kWave;
    uint32_t i = static_cast<uint32_t>(slice) * kWave + lane;
    for (; i + (U - 1) * step < k4; i += U * step) {
      float4 wv[U];
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) {
        wv[u] = wr[i + u * step];
      }
#pragma unroll
      for (uint32_t u = 0; u < U; ++u) {
        const uint32_t idx = i + u * step;
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (c < static_cast<int>(t_count)) {
            const float4 xv =
                reinterpret_cast<const float4*>(x + c * x_stride)[idx];
            acc[c] = __builtin_fmaf(wv[u].x, xv.x, acc[c]);
            acc[c] = __builtin_fmaf(wv[u].y, xv.y, acc[c]);
            acc[c] = __builtin_fmaf(wv[u].z, xv.z, acc[c]);
            acc[c] = __builtin_fmaf(wv[u].w, xv.w, acc[c]);
          }
        }
      }
    }
    for (; i < k4; i += step) {
      const float4 wv = wr[i];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (c < static_cast<int>(t_count)) {
          const float4 xv =
              reinterpret_cast<const float4*>(x + c * x_stride)[i];
          acc[c] = __builtin_fmaf(wv.x, xv.x, acc[c]);
          acc[c] = __builtin_fmaf(wv.y, xv.y, acc[c]);
          acc[c] = __builtin_fmaf(wv.z, xv.z, acc[c]);
          acc[c] = __builtin_fmaf(wv.w, xv.w, acc[c]);
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    acc[c] = wave_sum(acc[c]);
  }
  if constexpr (S > 1) {
    if (lane == 0) {
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        partial[c][wave] = acc[c];
      }
    }
    __syncthreads();
    if (slice != 0 || lane != 0 || row >= n_rows)
      return;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c < static_cast<int>(t_count)) {
        float v = acc[c];
#pragma unroll
        for (int s = 1; s < S; ++s) {
          v += partial[c][wave + s];
        }
        y[static_cast<uint64_t>(c) * y_stride + row] = v;
      }
    }
  } else if (lane == 0 && row < n_rows) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (c < static_cast<int>(t_count)) {
        y[static_cast<uint64_t>(c) * y_stride + row] = acc[c];
      }
    }
  }
}

struct Mxfp4RawTask {
  uint32_t e;
  uint32_t q[4];
};

__device__ __forceinline__ Mxfp4RawTask load_mxfp4_task(const uint8_t* b,
                                                        int t) {
  const int off = 17 * t;
  const auto* a = static_cast<const uint32_t*>(
      __builtin_assume_aligned(b + (off & ~3), 4));
  uint32_t w[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    w[i] = a[i];
  }
  const uint32_t lead = static_cast<uint32_t>(off & 3);
  Mxfp4RawTask r;
  r.e = (w[0] >> (8 * lead)) & 0xFFu;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r.q[i] = (lead == 3) ? w[i + 1]
                         : __builtin_amdgcn_alignbyte(w[i + 1], w[i], lead + 1);
  }
  return r;
}

__device__ __forceinline__ float mxfp4_scale_half(uint32_t e) {
  return __uint_as_float(e > 1 ? ((e - 1) << 23) : (0x00200000u << e));
}

template<bool kHigh>
__device__ __forceinline__ void mxfp4_group_f16(uint32_t w0, uint32_t w1,
                                                float* out) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t word = h ? w1 : w0;
    const uint32_t codes = kHigh ? (word >> 4) : word;
    const uint32_t signs = kHigh ? word : (word << 4);
    const uint32_t high =
        __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) |
        (signs & 0x80808080u);
    const uint32_t p01 = __builtin_amdgcn_perm(high, 0u, 0x050C040Cu);
    const uint32_t p23 = __builtin_amdgcn_perm(high, 0u, 0x070C060Cu);
    float* o = out + 4 * h;
    o[0] = q8_half_bits(p01);
    o[1] = q8_half_bits(p01 >> 16);
    o[2] = q8_half_bits(p23);
    o[3] = q8_half_bits(p23 >> 16);
  }
}

__device__ __forceinline__ float mxfp4_dot32(float acc, const Mxfp4RawTask& a,
                                             const float* x) {
  float dot = 0.0f;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    float w[8];
    if (l == 0)
      mxfp4_group_f16<false>(a.q[0], a.q[1], w);
    else if (l == 1)
      mxfp4_group_f16<false>(a.q[2], a.q[3], w);
    else if (l == 2)
      mxfp4_group_f16<true>(a.q[0], a.q[1], w);
    else
      mxfp4_group_f16<true>(a.q[2], a.q[3], w);
    const float4 f0 = *reinterpret_cast<const float4*>(x + 8 * l);
    const float4 f1 = *reinterpret_cast<const float4*>(x + 8 * l + 4);
    dot = __builtin_fmaf(w[0], f0.x, dot);
    dot = __builtin_fmaf(w[1], f0.y, dot);
    dot = __builtin_fmaf(w[2], f0.z, dot);
    dot = __builtin_fmaf(w[3], f0.w, dot);
    dot = __builtin_fmaf(w[4], f1.x, dot);
    dot = __builtin_fmaf(w[5], f1.y, dot);
    dot = __builtin_fmaf(w[6], f1.z, dot);
    dot = __builtin_fmaf(w[7], f1.w, dot);
  }
  return __builtin_fmaf(mxfp4_scale_half(a.e), dot, acc);
}

__device__ __forceinline__ float apply_clamped_relu_sqr(float v, float limit) {
  if (v <= 0.0f)
    return 0.0f;
  const float c = limit > 0.0f ? limit * tanhf(v / limit) : v;
  return c * c;
}

template<bool kRelu>
__global__ __launch_bounds__(kWave* kGemmWaves) void moe_mxfp4_single_k(
    const uint8_t* __restrict__ w, size_t row_bytes, int n_rows, int k,
    const float* __restrict__ x, int ldx, bool shared_input,
    const int* __restrict__ ids, float* __restrict__ out, int ldo,
    float relu_clamp) {
  constexpr int kTasks = 8;
  constexpr int kRowsPerWave = kWave / kTasks;  // 4
  const int slot = blockIdx.y;
  const int e = ids[slot];
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int t = lane % kTasks;
  const int row = (blockIdx.x * kGemmWaves + wave) * kRowsPerWave + lane / kTasks;
  if (row >= n_rows)
    return;
  const uint8_t* wr =
      w + (static_cast<size_t>(e) * n_rows + row) * row_bytes;
  const float* xr = shared_input ? x : (x + static_cast<size_t>(slot) * ldx);
  const int blocks = k / 256;

  float acc = 0.0f;
  Mxfp4RawTask next = load_mxfp4_task(wr, t);
  for (int b = 0; b < blocks; ++b) {
    const Mxfp4RawTask raw = next;
    if (b + 1 < blocks) {
      next = load_mxfp4_task(wr + static_cast<size_t>(b + 1) * 136ull, t);
    }
    acc = mxfp4_dot32(acc, raw, xr + b * 256 + t * 32);
  }
#pragma unroll
  for (int off = kTasks / 2; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, kWave);
  }
  if (t == 0) {
    if constexpr (kRelu) {
      acc = apply_clamped_relu_sqr(acc, relu_clamp);
    }
    out[static_cast<size_t>(slot) * ldo + row] = acc;
  }
}

template<bool kRelu>
__global__ __launch_bounds__(kWave* kGemmWaves) void moe_mxfp4_compact_k(
    const uint8_t* __restrict__ w, size_t row_bytes, int n_rows, int k,
    const float* __restrict__ x, int ldx, int gdiv,
    const int* __restrict__ sorted, const int* __restrict__ off,
    const int* __restrict__ tiles, float* __restrict__ out, int ldo,
    float relu_clamp) {
  constexpr int kTasks = 8;
  constexpr int kRowsPerWave = kWave / kTasks;  // 4
  constexpr int kSlotTile = 8;
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int e = tile & 0xffff;
  const int t0 = (tile >> 16) * kSlotTile;
  const int begin = off[e] + t0;
  const int cnt = min(kSlotTile, off[e + 1] - begin);
  if (cnt <= 0)
    return;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int t = lane % kTasks;
  const int row = (blockIdx.x * kGemmWaves + wave) * kRowsPerWave + lane / kTasks;
  if (row >= n_rows)
    return;

  int pr[kSlotTile];
  const float* xr[kSlotTile];
  float acc[kSlotTile];
#pragma unroll
  for (int s = 0; s < kSlotTile; ++s) {
    acc[s] = 0.0f;
    pr[s] = (s < cnt) ? sorted[begin + s] : -1;
    xr[s] = (pr[s] >= 0)
                ? (x + static_cast<size_t>(gdiv ? (pr[s] / gdiv) : pr[s]) * ldx)
                : nullptr;
  }

  const uint8_t* wr =
      w + (static_cast<size_t>(e) * n_rows + row) * row_bytes;
  const int blocks = k / 256;
  Mxfp4RawTask next = load_mxfp4_task(wr, t);
  for (int b = 0; b < blocks; ++b) {
    const Mxfp4RawTask raw = next;
    if (b + 1 < blocks) {
      next = load_mxfp4_task(wr + static_cast<size_t>(b + 1) * 136ull, t);
    }
    const float scale = mxfp4_scale_half(raw.e);
    float w32[32];
    mxfp4_group_f16<false>(raw.q[0], raw.q[1], w32);
    mxfp4_group_f16<false>(raw.q[2], raw.q[3], w32 + 8);
    mxfp4_group_f16<true>(raw.q[0], raw.q[1], w32 + 16);
    mxfp4_group_f16<true>(raw.q[2], raw.q[3], w32 + 24);
    for (int s = 0; s < cnt; ++s) {
      acc[s] = __builtin_fmaf(
          scale, accum32_f4(0.0f, w32, xr[s] + b * 256 + t * 32), acc[s]);
    }
  }
#pragma unroll
  for (int s = 0; s < kSlotTile; ++s) {
    if (s >= cnt)
      break;
#pragma unroll
    for (int o = kTasks / 2; o > 0; o >>= 1) {
      acc[s] += __shfl_xor(acc[s], o, kWave);
    }
    if (t == 0) {
      float v = acc[s];
      if constexpr (kRelu) {
        v = apply_clamped_relu_sqr(v, relu_clamp);
      }
      out[static_cast<size_t>(pr[s]) * ldo + row] = v;
    }
  }
}

// -----------------------------------------------------------------------------
// GEMM & MoE GEMM
template<int T, int TT>
__global__ void gemm_k(const uint8_t* __restrict__ W, size_t row_bytes, int N,
                       int K, const float* __restrict__ x, int ldx,
                       float* __restrict__ out, int ldo, int t_count) {
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int row = blockIdx.x * kGemmWaves + wave;
  if (row >= N)
    return;
  const int t0 = blockIdx.y * TT;
  const uint8_t* wr = W + static_cast<size_t>(row) * row_bytes;
  constexpr int IE = Q<T>::IE, IPB = Q<T>::IPB, BB = Q<T>::BB;
  const int nitems = K / IE;
  float acc[TT];
  for (int t = 0; t < TT; ++t)
    acc[t] = 0.0f;
  for (int it = lane; it < nitems; it += kWave) {
    float w[IE];
    Q<T>::deq(wr + static_cast<size_t>(it / IPB) * BB, it % IPB, w);
    for (int t = 0; t < TT; ++t) {
      if (t0 + t >= t_count)
        break;
      const float* xp =
          x + static_cast<size_t>(t0 + t) * ldx + static_cast<size_t>(it) * IE;
      float s = 0.0f;
      for (int j = 0; j < IE; ++j)
        s = fmaf(w[j], xp[j], s);
      acc[t] += s;
    }
  }
  for (int t = 0; t < TT; ++t) {
    const float v = wave_sum(acc[t]);
    if (lane == 0 && t0 + t < t_count)
      out[static_cast<size_t>(t0 + t) * ldo + row] = v;
  }
}

__global__ void moe_route_k(const int* __restrict__ ids, int n_pairs,
                            int n_expert, int* __restrict__ offsets,
                            int* __restrict__ sorted_pairs) {
  constexpr int kMaxExp = 1024;
  __shared__ int counts[kMaxExp];
  __shared__ int base[kMaxExp];
  for (int e = threadIdx.x; e < n_expert; e += blockDim.x)
    counts[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x)
    atomicAdd(&counts[ids[p]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int e = 0; e < n_expert; ++e) {
      base[e] = sum;
      offsets[e] = sum;
      sum += counts[e];
      counts[e] = base[e];
    }
    offsets[n_expert] = sum;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
    const int pos = atomicAdd(&counts[ids[p]], 1);
    sorted_pairs[pos] = p;
  }
}

template<int T>
__global__ void moe_single_k(const uint8_t* __restrict__ W, size_t row_bytes,
                             int N, int K, const float* __restrict__ x, int ldx,
                             bool shared_input, const int* __restrict__ ids,
                             float* __restrict__ out, int ldo) {
  const int slot = blockIdx.y;
  const int e = ids[slot];
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int row = blockIdx.x * kGemmWaves + wave;
  if (row >= N)
    return;
  const uint8_t* wr =
      W + (static_cast<size_t>(e) * N + row) * row_bytes;
  const float* xr = shared_input ? x : x + static_cast<size_t>(slot) * ldx;
  constexpr int IE = Q<T>::IE, IPB = Q<T>::IPB, BB = Q<T>::BB;
  const int nitems = K / IE;
  float acc = 0.0f;
  for (int it = lane; it < nitems; it += kWave) {
    float w[IE];
    Q<T>::deq(wr + static_cast<size_t>(it / IPB) * BB, it % IPB, w);
    const float* xp = xr + static_cast<size_t>(it) * IE;
    float s = 0.0f;
    for (int j = 0; j < IE; ++j)
      s = fmaf(w[j], xp[j], s);
    acc += s;
  }
  const float v = wave_sum(acc);
  if (lane == 0)
    out[static_cast<size_t>(slot) * ldo + row] = v;
}

template<int T, int TT>
__global__ void moe_grouped_k(const uint8_t* __restrict__ W, size_t row_bytes,
                              int N, int K, const float* __restrict__ x,
                              int ldx, int gdiv,
                              const int* __restrict__ sorted,
                              const int* __restrict__ off,
                              float* __restrict__ out, int ldo) {
  const int e = blockIdx.y;
  const int begin = off[e];
  const int cnt = off[e + 1] - begin;
  if (cnt == 0)
    return;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int row = blockIdx.x * kGemmWaves + wave;
  if (row >= N)
    return;
  const uint8_t* wr =
      W + (static_cast<size_t>(e) * N + row) * row_bytes;
  constexpr int IE = Q<T>::IE, IPB = Q<T>::IPB, BB = Q<T>::BB;
  const int nitems = K / IE;
  for (int base = 0; base < cnt; base += TT) {
    float acc[TT];
    const float* xr[TT];
    int pr[TT];
    for (int t = 0; t < TT; ++t) {
      acc[t] = 0.0f;
      pr[t] = base + t < cnt ? sorted[begin + base + t] : -1;
      xr[t] = pr[t] >= 0
                  ? x + static_cast<size_t>(gdiv ? pr[t] / gdiv : pr[t]) * ldx
                  : nullptr;
    }
    for (int it = lane; it < nitems; it += kWave) {
      float w[IE];
      Q<T>::deq(wr + static_cast<size_t>(it / IPB) * BB, it % IPB, w);
      for (int t = 0; t < TT; ++t) {
        if (pr[t] < 0)
          break;
        const float* xp = xr[t] + static_cast<size_t>(it) * IE;
        float s = 0.0f;
        for (int j = 0; j < IE; ++j)
          s = fmaf(w[j], xp[j], s);
        acc[t] += s;
      }
    }
    for (int t = 0; t < TT; ++t) {
      const float v = wave_sum(acc[t]);
      if (lane == 0 && pr[t] >= 0)
        out[static_cast<size_t>(pr[t]) * ldo + row] = v;
    }
  }
}

template<int T>
__global__ void embed_k(const uint8_t* __restrict__ W, size_t row_bytes, int K,
                        const int* __restrict__ ids, float* __restrict__ out,
                        int ldo) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;
  constexpr int IE = Q<T>::IE, IPB = Q<T>::IPB, BB = Q<T>::BB;
  const uint8_t* wr = W + static_cast<size_t>(ids[t]) * row_bytes;
  for (int it = lane; it < K / IE; it += blockDim.x) {
    float w[IE];
    Q<T>::deq(wr + static_cast<size_t>(it / IPB) * BB, it % IPB, w);
    for (int j = 0; j < IE; ++j)
      out[static_cast<size_t>(t) * ldo + it * IE + j] = w[j];
  }
}

// -----------------------------------------------------------------------------
// Norms & Elementwise
__global__ void rmsnorm_k(const float* __restrict__ x, int ldx,
                          const float* __restrict__ w, float* __restrict__ out,
                          int ldo, int dim, float eps) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * ldx;
  __shared__ float red[32];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    ss = fmaf(xr[i], xr[i], ss);
  ss = wave_sum(ss);
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (lane == 0)
    red[wid] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int i = 0; i < blockDim.x / kWave; ++i)
    tot += red[i];
  const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
  float* orow = out + static_cast<size_t>(row) * ldo;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    orow[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void layernorm_k(const float* __restrict__ x, int ldx,
                            const float* __restrict__ w,
                            const float* __restrict__ b,
                            float* __restrict__ out, int ldo, int dim,
                            float eps) {
  const int row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * ldx;
  __shared__ float red[32];
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    sum += xr[i];
  sum = wave_sum(sum);
  if (lane == 0)
    red[wid] = sum;
  __syncthreads();
  float mean = 0.0f;
  for (int i = 0; i < blockDim.x / kWave; ++i)
    mean += red[i];
  mean /= static_cast<float>(dim);
  __syncthreads();

  float var = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    var = fmaf(d, d, var);
  }
  var = wave_sum(var);
  if (lane == 0)
    red[wid] = var;
  __syncthreads();
  float tot_var = 0.0f;
  for (int i = 0; i < blockDim.x / kWave; ++i)
    tot_var += red[i];
  const float inv = rsqrtf(tot_var / static_cast<float>(dim) + eps);
  float* orow = out + static_cast<size_t>(row) * ldo;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float norm = (xr[i] - mean) * inv;
    orow[i] = norm * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
  }
}

__global__ void clamped_relu_sqr_k(float* x, size_t count, float limit) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float v = x[i];
  if (v <= 0.0f) {
    x[i] = 0.0f;
  } else {
    const float c = limit > 0.0f ? limit * tanhf(v / limit) : v;
    x[i] = c * c;
  }
}

__global__ void add_k(const float* a, const float* b, float* o, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    o[i] = a[i] + b[i];
}

// -----------------------------------------------------------------------------
// Wide residual (3 planar streams, float4 vectorized + register-cached RMSNorm)
__global__ void wide_res_init_f4_k(const float4* __restrict__ x,
                                   float4* __restrict__ streams,
                                   size_t n_vec4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4)
    return;
  const float4 v = x[i];
  streams[i] = v;
  streams[n_vec4 + i] = v;
  streams[2 * n_vec4 + i] = v;
}

__global__ void wide_res_init_k(const float* __restrict__ x,
                                float* __restrict__ streams, size_t n_elems) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems)
    return;
  const float v = x[i];
  streams[i] = v;
  streams[n_elems + i] = v;
  streams[2 * n_elems + i] = v;
}

__global__ __launch_bounds__(256) void wide_res_read_rms_3072_k(
    const float4* __restrict__ streams, const float* __restrict__ read_w,
    const float4* __restrict__ norm_w, float4* __restrict__ out, int t_count,
    float eps) {
  constexpr int kVec4 = 3072 / 4;  // 768
  constexpr int kItems = 3;        // 768 / 256
  const int t = blockIdx.x;
  const size_t stride = static_cast<size_t>(t_count) * kVec4;
  const size_t off = static_cast<size_t>(t) * kVec4;
  const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
  __shared__ float red[8];
  float4 v[kItems];
  float ss = 0.0f;
#pragma unroll
  for (int e = 0; e < kItems; ++e) {
    const int i = threadIdx.x + e * 256;
    const float4 s0 = streams[off + i];
    const float4 s1 = streams[stride + off + i];
    const float4 s2 = streams[2 * stride + off + i];
    const float4 r = {
        w0 * s0.x + w1 * s1.x + w2 * s2.x,
        w0 * s0.y + w1 * s1.y + w2 * s2.y,
        w0 * s0.z + w1 * s1.z + w2 * s2.z,
        w0 * s0.w + w1 * s1.w + w2 * s2.w,
    };
    v[e] = r;
    ss = fmaf(r.x, r.x, ss);
    ss = fmaf(r.y, r.y, ss);
    ss = fmaf(r.z, r.z, ss);
    ss = fmaf(r.w, r.w, ss);
  }
  ss = wave_sum(ss);
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (lane == 0)
    red[wid] = ss;
  __syncthreads();
  const float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] +
                    red[6] + red[7];
  const float inv = rsqrtf(tot * (1.0f / 3072.0f) + eps);
  float4* orow = out + off;
#pragma unroll
  for (int e = 0; e < kItems; ++e) {
    const int i = threadIdx.x + e * 256;
    const float4 nw = norm_w[i];
    orow[i] = {v[e].x * inv * nw.x, v[e].y * inv * nw.y,
               v[e].z * inv * nw.z, v[e].w * inv * nw.w};
  }
}

__global__ __launch_bounds__(256) void wide_res_read_rms_dual_3072_k(
    const float4* __restrict__ streams, const float* __restrict__ read_w0,
    const float4* __restrict__ norm_w0, float4* __restrict__ out0,
    const float* __restrict__ read_w1, const float4* __restrict__ norm_w1,
    float4* __restrict__ out1, int t_count, float eps) {
  constexpr int kVec4 = 3072 / 4;
  constexpr int kItems = 3;
  const int t = blockIdx.x;
  const size_t stride = static_cast<size_t>(t_count) * kVec4;
  const size_t off = static_cast<size_t>(t) * kVec4;
  const float a0 = read_w0[0], a1 = read_w0[1], a2 = read_w0[2];
  const float b0 = read_w1[0], b1 = read_w1[1], b2 = read_w1[2];
  __shared__ float red0[8];
  __shared__ float red1[8];
  float4 v0[kItems], v1[kItems];
  float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
  for (int e = 0; e < kItems; ++e) {
    const int i = threadIdx.x + e * 256;
    const float4 s0 = streams[off + i];
    const float4 s1 = streams[stride + off + i];
    const float4 s2 = streams[2 * stride + off + i];
    const float4 r0 = {
        a0 * s0.x + a1 * s1.x + a2 * s2.x,
        a0 * s0.y + a1 * s1.y + a2 * s2.y,
        a0 * s0.z + a1 * s1.z + a2 * s2.z,
        a0 * s0.w + a1 * s1.w + a2 * s2.w,
    };
    const float4 r1 = {
        b0 * s0.x + b1 * s1.x + b2 * s2.x,
        b0 * s0.y + b1 * s1.y + b2 * s2.y,
        b0 * s0.z + b1 * s1.z + b2 * s2.z,
        b0 * s0.w + b1 * s1.w + b2 * s2.w,
    };
    v0[e] = r0;
    v1[e] = r1;
    ss0 = fmaf(r0.x, r0.x, ss0);
    ss0 = fmaf(r0.y, r0.y, ss0);
    ss0 = fmaf(r0.z, r0.z, ss0);
    ss0 = fmaf(r0.w, r0.w, ss0);
    ss1 = fmaf(r1.x, r1.x, ss1);
    ss1 = fmaf(r1.y, r1.y, ss1);
    ss1 = fmaf(r1.z, r1.z, ss1);
    ss1 = fmaf(r1.w, r1.w, ss1);
  }
  ss0 = wave_sum(ss0);
  ss1 = wave_sum(ss1);
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (lane == 0) {
    red0[wid] = ss0;
    red1[wid] = ss1;
  }
  __syncthreads();
  const float tot0 = red0[0] + red0[1] + red0[2] + red0[3] + red0[4] +
                     red0[5] + red0[6] + red0[7];
  const float tot1 = red1[0] + red1[1] + red1[2] + red1[3] + red1[4] +
                     red1[5] + red1[6] + red1[7];
  const float inv0 = rsqrtf(tot0 * (1.0f / 3072.0f) + eps);
  const float inv1 = rsqrtf(tot1 * (1.0f / 3072.0f) + eps);
  float4* o0 = out0 + off;
  float4* o1 = out1 + off;
#pragma unroll
  for (int e = 0; e < kItems; ++e) {
    const int i = threadIdx.x + e * 256;
    const float4 n0 = norm_w0[i];
    const float4 n1 = norm_w1[i];
    o0[i] = {v0[e].x * inv0 * n0.x, v0[e].y * inv0 * n0.y,
             v0[e].z * inv0 * n0.z, v0[e].w * inv0 * n0.w};
    o1[i] = {v1[e].x * inv1 * n1.x, v1[e].y * inv1 * n1.y,
             v1[e].z * inv1 * n1.z, v1[e].w * inv1 * n1.w};
  }
}

__global__ void wide_res_read_rms_k(const float* __restrict__ streams,
                                    const float* __restrict__ read_w,
                                    const float* __restrict__ norm_w,
                                    float* __restrict__ out, int t_count,
                                    int n_embd, float eps) {
  const int t = blockIdx.x;
  const size_t stride = static_cast<size_t>(t_count) * n_embd;
  const size_t off = static_cast<size_t>(t) * n_embd;
  const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
  extern __shared__ float smem[];
  float* red = smem;          // 32 floats
  float* tmp = smem + 32;     // n_embd floats
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
    const float v = w0 * streams[off + i] + w1 * streams[stride + off + i] +
                    w2 * streams[2 * stride + off + i];
    tmp[i] = v;
    ss = fmaf(v, v, ss);
  }
  ss = wave_sum(ss);
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (lane == 0)
    red[wid] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int i = 0; i < blockDim.x / kWave; ++i)
    tot += red[i];
  const float inv = rsqrtf(tot / static_cast<float>(n_embd) + eps);
  float* orow = out + off;
  for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
    orow[i] = tmp[i] * inv * norm_w[i];
}

__global__ void wide_res_write_f4_k(float4* __restrict__ streams,
                                    const float* __restrict__ mix_3x3,
                                    const float* __restrict__ write_w,
                                    const float4* __restrict__ update,
                                    size_t n_vec4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4)
    return;
  const float m00 = mix_3x3[0], m01 = mix_3x3[1], m02 = mix_3x3[2];
  const float m10 = mix_3x3[3], m11 = mix_3x3[4], m12 = mix_3x3[5];
  const float m20 = mix_3x3[6], m21 = mix_3x3[7], m22 = mix_3x3[8];
  const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
  const float4 s0 = streams[i];
  const float4 s1 = streams[n_vec4 + i];
  const float4 s2 = streams[2 * n_vec4 + i];
  const float4 u = update[i];
  streams[i] = {m00 * s0.x + m01 * s1.x + m02 * s2.x + w0 * u.x,
                m00 * s0.y + m01 * s1.y + m02 * s2.y + w0 * u.y,
                m00 * s0.z + m01 * s1.z + m02 * s2.z + w0 * u.z,
                m00 * s0.w + m01 * s1.w + m02 * s2.w + w0 * u.w};
  streams[n_vec4 + i] = {m10 * s0.x + m11 * s1.x + m12 * s2.x + w1 * u.x,
                         m10 * s0.y + m11 * s1.y + m12 * s2.y + w1 * u.y,
                         m10 * s0.z + m11 * s1.z + m12 * s2.z + w1 * u.z,
                         m10 * s0.w + m11 * s1.w + m12 * s2.w + w1 * u.w};
  streams[2 * n_vec4 + i] = {m20 * s0.x + m21 * s1.x + m22 * s2.x + w2 * u.x,
                             m20 * s0.y + m21 * s1.y + m22 * s2.y + w2 * u.y,
                             m20 * s0.z + m21 * s1.z + m22 * s2.z + w2 * u.z,
                             m20 * s0.w + m21 * s1.w + m22 * s2.w + w2 * u.w};
}

__global__ void wide_res_write_k(float* __restrict__ streams,
                                 const float* __restrict__ mix_3x3,
                                 const float* __restrict__ write_w,
                                 const float* __restrict__ update,
                                 size_t n_elems) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems)
    return;
  const float s0 = streams[i];
  const float s1 = streams[n_elems + i];
  const float s2 = streams[2 * n_elems + i];
  const float u = update[i];
  streams[i] = mix_3x3[0] * s0 + mix_3x3[1] * s1 + mix_3x3[2] * s2 +
               write_w[0] * u;
  streams[n_elems + i] = mix_3x3[3] * s0 + mix_3x3[4] * s1 + mix_3x3[5] * s2 +
                         write_w[1] * u;
  streams[2 * n_elems + i] = mix_3x3[6] * s0 + mix_3x3[7] * s1 +
                             mix_3x3[8] * s2 + write_w[2] * u;
}

// -----------------------------------------------------------------------------
// GDP kernels
__global__ void conv_silu_k(const float* __restrict__ qkv,
                            const float* __restrict__ conv_state,
                            const float* __restrict__ conv_w,
                            float* __restrict__ mixed, int t_count, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= C)
    return;
  float y = 0.0f;
  const float* cw = conv_w + static_cast<size_t>(c) * 4;
  const float* cs = conv_state + static_cast<size_t>(c) * 3;
  for (int j = 0; j < 4; ++j) {
    const int idx = t - 3 + j;
    const float xval =
        idx >= 0 ? qkv[static_cast<size_t>(idx) * C + c] : cs[idx + 3];
    y = fmaf(cw[j], xval, y);
  }
  mixed[static_cast<size_t>(t) * C + c] = y / (1.0f + expf(-y));
}

template<bool SaveSteps>
__global__ void conv_state_update_k(const float* __restrict__ qkv,
                                    float* __restrict__ state,
                                    float* __restrict__ step_states,
                                    size_t step_stride, int t_count, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C)
    return;
  float* cs = state + static_cast<size_t>(c) * 3;
  const float old[3] = {cs[0], cs[1], cs[2]};
  if constexpr (SaveSteps) {
    for (int step = 0; step + 1 < t_count; ++step) {
      float* dst = step_states + static_cast<size_t>(step) * step_stride +
                   static_cast<size_t>(c) * 3;
      for (int j = 0; j < 3; ++j) {
        const int idx = (step + 1) + j;
        dst[j] =
            idx < 3 ? old[idx] : qkv[static_cast<size_t>(idx - 3) * C + c];
      }
    }
  }
  for (int j = 0; j < 3; ++j) {
    const int idx = t_count + j;
    cs[j] = idx < 3 ? old[idx] : qkv[static_cast<size_t>(idx - 3) * C + c];
  }
}

__global__ void gdp_gates_k(const float* __restrict__ alpha_raw,
                            const float* __restrict__ dt_b,
                            const float* __restrict__ ssm_a,
                            const float* __restrict__ beta_raw,
                            float* __restrict__ g_out,
                            float* __restrict__ beta_out, int t_count, int h,
                            int r, float decay_min) {
  const int t = blockIdx.x;
  const int hi = threadIdx.x;
  if (t >= t_count || hi >= h)
    return;
  const float z = alpha_raw[static_cast<size_t>(t) * h + hi] + dt_b[hi];
  const float sp = z > 20.0f ? z : log1pf(expf(z));
  float g = sp * ssm_a[hi];
  if (decay_min < 0.0f) {
    g = fminf(fmaxf(g, decay_min), 0.0f);
  }
  g_out[static_cast<size_t>(t) * h + hi] = g;
  for (int u = 0; u < r; ++u) {
    const float b =
        beta_raw[(static_cast<size_t>(t) * r + u) * h + hi];
    beta_out[(static_cast<size_t>(t) * r + u) * h + hi] =
        1.0f / (1.0f + expf(-b));
  }
}

// Normalize Q and K[0..r-1] vectors (d = 128) in-place across mixed[t].
// Grid: (t_count, h), Block: (1 + r) * 32 (one wave of 32 lanes per vector).
__global__ void gdp_prep_qk_k(float* __restrict__ mixed, int t_count, int h,
                              int d, int v, int r) {
  const int t = blockIdx.x;
  const int hi = blockIdx.y;
  const int w = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (t >= t_count || hi >= h || w > r)
    return;
  const int channels = h * (d + r * (d + v));
  float* mt = mixed + static_cast<size_t>(t) * channels;
  float4* vp = reinterpret_cast<float4*>(
      mt + (w == 0 ? hi * d : h * d + ((w - 1) * h + hi) * d));
  const float4 x = vp[lane];
  const float ss =
      wave_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
  const float inv = 1.0f / fmaxf(sqrtf(ss), 1e-6f);
  vp[lane] = float4{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
}

// Register-resident, barrier-free GDP recurrence:
// State layout is [h][v=64][d=128]. Each wave of 32 threads handles 8 state
// rows (4 lanes/row, 32 contiguous elements per lane = 8 float4s in VGPRs).
constexpr int kGdpLanes = 4;
constexpr int kGdpRowsPerBlock = 8;
constexpr int kGdpSlice = 32;  // 128 / 4

template<bool SaveSteps>
__global__ void gdp_recurrence_k(const float* __restrict__ mixed,
                                 const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 float* __restrict__ state,
                                 float* __restrict__ step_states,
                                 size_t step_stride, float* __restrict__ out,
                                 int t_count, int h, int d, int v, int r) {
  const int hi = blockIdx.x;
  const int row_local = threadIdx.x / kGdpLanes;
  const int lane4 = threadIdx.x % kGdpLanes;
  const int j = blockIdx.y * kGdpRowsPerBlock + row_local;
  const int i0 = lane4 * kGdpSlice;
  const int channels = h * (d + r * (d + v));
  const float out_scale = 1.0f / sqrtf(static_cast<float>(d));

  float* state_row =
      state + (static_cast<size_t>(hi) * v + j) * d + i0;
  float row[kGdpSlice];
#pragma unroll
  for (int c = 0; c < kGdpSlice / 4; ++c) {
    const float4 s4 = reinterpret_cast<const float4*>(state_row)[c];
    row[4 * c] = s4.x;
    row[4 * c + 1] = s4.y;
    row[4 * c + 2] = s4.z;
    row[4 * c + 3] = s4.w;
  }

  for (int t = 0; t < t_count; ++t) {
    const float decay = expf(g[static_cast<size_t>(t) * h + hi]);
#pragma unroll
    for (int i = 0; i < kGdpSlice; ++i)
      row[i] *= decay;

    const float* mt = mixed + static_cast<size_t>(t) * channels;
    for (int u = 0; u < r; ++u) {
      const float4* kp = reinterpret_cast<const float4*>(
          mt + h * d + (u * h + hi) * d + i0);
      float4 k4[kGdpSlice / 4];
      float pred = 0.0f;
#pragma unroll
      for (int c = 0; c < kGdpSlice / 4; ++c) {
        const float4 kv = kp[c];
        k4[c] = kv;
        pred = fmaf(row[4 * c], kv.x, pred);
        pred = fmaf(row[4 * c + 1], kv.y, pred);
        pred = fmaf(row[4 * c + 2], kv.z, pred);
        pred = fmaf(row[4 * c + 3], kv.w, pred);
      }
      pred += __shfl_xor(pred, 2, kWave);
      pred += __shfl_xor(pred, 1, kWave);

      const float vval = mt[h * d * (1 + r) + (u * h + hi) * v + j];
      const float bval = beta[(static_cast<size_t>(t) * r + u) * h + hi];
      const float delta = (vval - pred) * bval;
#pragma unroll
      for (int c = 0; c < kGdpSlice / 4; ++c) {
        const float4 kv = k4[c];
        row[4 * c] = fmaf(delta, kv.x, row[4 * c]);
        row[4 * c + 1] = fmaf(delta, kv.y, row[4 * c + 1]);
        row[4 * c + 2] = fmaf(delta, kv.z, row[4 * c + 2]);
        row[4 * c + 3] = fmaf(delta, kv.w, row[4 * c + 3]);
      }
    }

    const float4* qp = reinterpret_cast<const float4*>(mt + hi * d + i0);
    float y = 0.0f;
#pragma unroll
    for (int c = 0; c < kGdpSlice / 4; ++c) {
      const float4 qv = qp[c];
      y = fmaf(row[4 * c], qv.x, y);
      y = fmaf(row[4 * c + 1], qv.y, y);
      y = fmaf(row[4 * c + 2], qv.z, y);
      y = fmaf(row[4 * c + 3], qv.w, y);
    }
    y += __shfl_xor(y, 2, kWave);
    y += __shfl_xor(y, 1, kWave);
    if (lane4 == 0)
      out[(static_cast<size_t>(t) * h + hi) * v + j] = y * out_scale;
    if constexpr (SaveSteps) {
      if (t + 1 < t_count) {
        float* snap_row = step_states + static_cast<size_t>(t) * step_stride +
                          (static_cast<size_t>(hi) * v + j) * d + i0;
#pragma unroll
        for (int c = 0; c < kGdpSlice / 4; ++c) {
          reinterpret_cast<float4*>(snap_row)[c] =
              float4{row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]};
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kGdpSlice / 4; ++c) {
    reinterpret_cast<float4*>(state_row)[c] =
        float4{row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]};
  }
}

// Pipelined fused GDP prefill recurrence (adapted from qwen38_flash_next
// GdnPrefillKernel, MIT): r=3, d=128, v=64, 2 blocks/head (48 blocks fill
// 40 CUs), double-buffered kW=4 LDS window, fused Q/K L2 norm, 1-cycle DPP
// row_xmask reductions, bank-conflict-free [i][segment] layout.
template<int kMask>
__device__ __forceinline__ float gdp_xor_dpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ float gdp_dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

__global__ __launch_bounds__(128) void gdp_prefill_fused_k(
    const float* __restrict__ mixed, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ state,
    float* __restrict__ out, int t_count, int h) {
  constexpr int kD = 128;
  constexpr int kV = 64;
  constexpr int kR = 3;
  constexpr int kW = 4;
  constexpr int kLanesPerRow = 8;
  constexpr int kVec = 4;  // 16 floats / 4 per lane
  constexpr float kOutScale = 0.08838834764831845f;  // 1 / sqrt(128)

  __shared__ float4 s_qk[2][1 + kR][kW][kVec * kLanesPerRow];
  __shared__ float s_v[2][kW][kR][kV];
  __shared__ float s_gb[2][kW][1 + kR];

  const int row_blk = blockIdx.x;  // 0..3 (16 state rows per block, 96 blocks total)
  const int hi = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int segment = lane & (kLanesPerRow - 1);
  const int row_group = lane >> 3;  // 0..3
  const int row_local = row_blk * 16 + wave * 4 + row_group;
  const int vec0 = segment * kVec;
  const int channels = h * (kD + kR * (kD + kV));
  const int last_t = t_count - 1;
  const int n_windows = (t_count + kW - 1) / kW;
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  float4* state_row = reinterpret_cast<float4*>(
      state + (static_cast<size_t>(hi) * kV + row_local) * kD);
  float4 s[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    s[i] = state_row[vec0 + i];
  }

  // Wave w stages token w inside each kW=4 window.
  struct RegWin {
    float4 q, k0, k1, k2;
    float4 v0, v1, v2;
    float gb;
  };
  const auto load_win = [&](int w, RegWin& rw) {
    const int t = min(w * kW + wave, last_t);
    const float* mt = mixed + static_cast<size_t>(t) * channels;
    rw.q = reinterpret_cast<const float4*>(mt + hi * kD)[lane];
    rw.k0 = reinterpret_cast<const float4*>(mt + h * kD + (0 * h + hi) * kD)[lane];
    rw.k1 = reinterpret_cast<const float4*>(mt + h * kD + (1 * h + hi) * kD)[lane];
    rw.k2 = reinterpret_cast<const float4*>(mt + h * kD + (2 * h + hi) * kD)[lane];
    if (lane < 16) {
      const float* vb = mt + h * kD * (1 + kR);
      rw.v0 = reinterpret_cast<const float4*>(vb + (0 * h + hi) * kV)[lane];
      rw.v1 = reinterpret_cast<const float4*>(vb + (1 * h + hi) * kV)[lane];
      rw.v2 = reinterpret_cast<const float4*>(vb + (2 * h + hi) * kV)[lane];
    }
    if (lane == 0) {
      rw.gb = g[static_cast<size_t>(t) * h + hi];
    } else if (lane <= kR) {
      rw.gb = beta[(static_cast<size_t>(t) * kR + (lane - 1)) * h + hi];
    }
  };
  const auto norm_store = [&](int slot, int type, float4 v) {
    const float ss = wave_sum(gdp_dot4(v, v));
    const float inv = 1.0f / fmaxf(sqrtf(ss), 1e-6f);
    s_qk[slot][type][wave][qk_slot] = {v.x * inv, v.y * inv, v.z * inv,
                                       v.w * inv};
  };
  const auto commit_win = [&](int slot, const RegWin& rw) {
    norm_store(slot, 0, rw.q);
    norm_store(slot, 1, rw.k0);
    norm_store(slot, 2, rw.k1);
    norm_store(slot, 3, rw.k2);
    if (lane < 16) {
      reinterpret_cast<float4*>(s_v[slot][wave][0])[lane] = rw.v0;
      reinterpret_cast<float4*>(s_v[slot][wave][1])[lane] = rw.v1;
      reinterpret_cast<float4*>(s_v[slot][wave][2])[lane] = rw.v2;
    }
    if (lane == 0) {
      s_gb[slot][wave][0] = expf(rw.gb);
    } else if (lane <= kR) {
      s_gb[slot][wave][lane] = rw.gb;
    }
  };

  RegWin cur, nxt;
  load_win(0, cur);
  commit_win(0, cur);
  __syncthreads();

  for (int w = 0; w < n_windows; ++w) {
    const int slot = w & 1;
    const bool has_next = (w + 1 < n_windows);
    if (has_next) {
      load_win(w + 1, nxt);
    }

    const int t0 = w * kW;
    const int w_len = min(kW, t_count - t0);
    for (int tw = 0; tw < w_len; ++tw) {
      const float decay = s_gb[slot][tw][0];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        s[i] = {s[i].x * decay, s[i].y * decay, s[i].z * decay,
                s[i].w * decay};
      }
#pragma unroll
      for (int u = 0; u < kR; ++u) {
        float4 kr[kVec];
        float pred = 0.0f;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float4 kv = s_qk[slot][1 + u][tw][i * kLanesPerRow + segment];
          kr[i] = kv;
          pred = fmaf(s[i].x, kv.x, pred);
          pred = fmaf(s[i].y, kv.y, pred);
          pred = fmaf(s[i].z, kv.z, pred);
          pred = fmaf(s[i].w, kv.w, pred);
        }
        pred = gdp_xor_dpp<1>(pred);
        pred = gdp_xor_dpp<2>(pred);
        pred = gdp_xor_dpp<4>(pred);
        const float vval = s_v[slot][tw][u][row_local];
        const float bval = s_gb[slot][tw][1 + u];
        const float delta = (vval - pred) * bval;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[i].x = fmaf(delta, kr[i].x, s[i].x);
          s[i].y = fmaf(delta, kr[i].y, s[i].y);
          s[i].z = fmaf(delta, kr[i].z, s[i].z);
          s[i].w = fmaf(delta, kr[i].w, s[i].w);
        }
      }
      float y = 0.0f;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = s_qk[slot][0][tw][i * kLanesPerRow + segment];
        y = fmaf(s[i].x, qv.x, y);
        y = fmaf(s[i].y, qv.y, y);
        y = fmaf(s[i].z, qv.z, y);
        y = fmaf(s[i].w, qv.w, y);
      }
      y = gdp_xor_dpp<1>(y);
      y = gdp_xor_dpp<2>(y);
      y = gdp_xor_dpp<4>(y);
      if (segment == 0) {
        out[(static_cast<size_t>(t0 + tw) * h + hi) * kV + row_local] =
            y * kOutScale;
      }
    }

    if (has_next) {
      commit_win(1 - slot, nxt);
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    state_row[vec0 + i] = s[i];
  }
}

__global__ void gdp_gate_norm_k(float* __restrict__ out,
                                const float* __restrict__ gate_raw,
                                const float* __restrict__ ssm_norm, int t_count,
                                int h, int v, float eps) {
  const int t = blockIdx.x;
  const int hi = blockIdx.y;
  const int j = threadIdx.x;
  if (j >= v)
    return;
  const size_t idx = (static_cast<size_t>(t) * h + hi) * v + j;
  const float g = gate_raw[idx];
  const float silu_g = g / (1.0f + expf(-g));
  const float val = out[idx] * silu_g;

  __shared__ float red[2];
  const int wid = j / kWave;
  const int lane = j % kWave;
  float ss = wave_sum(val * val);
  if (lane == 0)
    red[wid] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / static_cast<float>(v) + eps);
  out[idx] = val * inv * ssm_norm[static_cast<size_t>(hi) * v + j];
}

// -----------------------------------------------------------------------------
// MQA + DSA Lightning Indexer kernels (WMMA + Radix Top-K + Split-KV)
__global__ void store_f16_rows_k(const float* __restrict__ src,
                                 _Float16* __restrict__ dst, size_t pos0,
                                 int t_count, int dim) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= t_count || i >= dim)
    return;
  dst[(pos0 + t) * dim + i] =
      static_cast<_Float16>(src[static_cast<size_t>(t) * dim + i]);
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

union FragF16 {
  v16h f;
  uint4 u[2];
  uint32_t w[8];
};

__device__ __forceinline__ FragF16 load_f16x16(const _Float16* p) {
  FragF16 frag;
  frag.u[0] = *reinterpret_cast<const uint4*>(p);
  frag.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return frag;
}

__device__ __forceinline__ uint2 f4_to_f16x4(float4 v) {
  typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
  const uint32_t lo = __builtin_bit_cast(
      uint32_t, h2_t{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)});
  const uint32_t hi = __builtin_bit_cast(
      uint32_t, h2_t{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)});
  return make_uint2(lo, hi);
}

__device__ __forceinline__ v8f wmma_f16_w32(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// Fast decode/verify Lightning Indexer (n_sparse < 8): reads idx_k ONCE across
// all n_sparse query tokens using coalesced uint2 (4 x FP16) loads.
// Grid: (ceil_div(seq_max, 8), 1), Block: 256 (8 wave32s, 1 key pos / wave).
__global__ void lightning_indexer_small_k(const float* __restrict__ iq,
                                          const float* __restrict__ iw,
                                          const _Float16* __restrict__ idx_k,
                                          float* __restrict__ scores,
                                          size_t pos0, int first_t, int t_count,
                                          size_t seq_stride, int idx_heads,
                                          int idx_dim) {
  const int n_sparse = t_count - first_t;
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const size_t p = static_cast<size_t>(blockIdx.x) * kGemmWaves + wave;
  const size_t seq_max = pos0 + static_cast<size_t>(t_count);
  if (p >= seq_max)
    return;

  typedef _Float16 h4_t __attribute__((ext_vector_type(4)));
  const h4_t kh =
      reinterpret_cast<const h4_t*>(idx_k + p * idx_dim)[lane];
  const float k0 = static_cast<float>(kh[0]);
  const float k1 = static_cast<float>(kh[1]);
  const float k2 = static_cast<float>(kh[2]);
  const float k3 = static_cast<float>(kh[3]);
  const float wscale = 1.0f / sqrtf(static_cast<float>(idx_dim * idx_heads));

  for (int local_t = 0; local_t < n_sparse; ++local_t) {
    const int t = first_t + local_t;
    if (p >= pos0 + static_cast<size_t>(t) + 1)
      continue;
    const float* qp_base = iq + static_cast<size_t>(t) * idx_heads * idx_dim;
    const float* wp = iw + static_cast<size_t>(t) * idx_heads;
    float score = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
      const float4 qv =
          reinterpret_cast<const float4*>(qp_base + h * idx_dim)[lane];
      float qk = __builtin_fmaf(qv.x, k0, 0.0f);
      qk = __builtin_fmaf(qv.y, k1, qk);
      qk = __builtin_fmaf(qv.z, k2, qk);
      qk = __builtin_fmaf(qv.w, k3, qk);
      qk = wave_sum(qk);
      if (lane == 0) {
        score += fmaxf(qk, 0.0f) * (wp[h] * wscale);
      }
    }
    if (lane == 0) {
      scores[static_cast<size_t>(local_t) * seq_stride + p] = score;
    }
  }
}

// Tiled FP16 WMMA Lightning Indexer (adapted from deepseek41flash
// indexer_score_wmma_kernel, MIT). 16 wave32s cover 256 keys x 32 queries.
constexpr uint32_t kIdxWmmaWaves = 16;
constexpr uint32_t kIdxWmmaKeys = 16 * kIdxWmmaWaves;  // 256
constexpr uint32_t kIdxWmmaTokens = 32;

__global__ __launch_bounds__(32 * kIdxWmmaWaves) void indexer_score_wmma_k(
    const float* __restrict__ iq, const float* __restrict__ iw,
    const _Float16* __restrict__ idx_k, float* __restrict__ scores, size_t pos0,
    int first_t, int t_count, size_t seq_stride, int idx_heads) {
  constexpr uint32_t kDim = 128;
  constexpr uint32_t kSteps = kDim / 16;  // 8
  constexpr uint32_t kQPitch = kDim + 8;  // 136
  constexpr uint32_t kThreads = 32 * kIdxWmmaWaves;
  static_assert(16 * kDim / 4 == kThreads, "one float4 per thread per 16 tok");

  const uint32_t n_sparse = static_cast<uint32_t>(t_count - first_t);
  const uint32_t tile_c = blockIdx.x * kIdxWmmaKeys;
  const uint32_t tile_t = blockIdx.y * kIdxWmmaTokens;
  const uint32_t last = min(tile_t + kIdxWmmaTokens, n_sparse);
  const size_t visible_max = pos0 + static_cast<size_t>(first_t) + last;
  if (tile_c >= visible_max)
    return;

  __shared__ __align__(16) union {
    _Float16 q_sh[2][kIdxWmmaTokens * kQPitch];
    float out_sh[16][kIdxWmmaKeys + 1];
  } sh;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / kWave;
  const uint32_t lane = tid % kWave;
  const uint32_t l16 = lane % 16;
  const uint32_t q_row = tid / (kDim / 4);
  const uint32_t q_dim = (tid % (kDim / 4)) * 4;
  const float wscale =
      1.0f / sqrtf(static_cast<float>(kDim * static_cast<uint32_t>(idx_heads)));

  const auto load_q_row = [&](uint32_t row_off, int h) -> float4 {
    const uint32_t lt = tile_t + row_off;
    if (lt >= n_sparse)
      return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t t = static_cast<uint32_t>(first_t) + lt;
    return *reinterpret_cast<const float4*>(
        iq + (static_cast<size_t>(t) * idx_heads + h) * kDim + q_dim);
  };
  const auto store_q_row = [&](uint32_t row_off, float4 v4, _Float16* dst) {
    *reinterpret_cast<uint2*>(dst + row_off * kQPitch + q_dim) =
        f4_to_f16x4(v4);
  };

  store_q_row(q_row, load_q_row(q_row, 0), sh.q_sh[0]);
  store_q_row(q_row + 16, load_q_row(q_row + 16, 0), sh.q_sh[0]);

  FragF16 a[kSteps];
  const size_t key_row = static_cast<size_t>(tile_c) + warp * 16 + l16;
  if (key_row < visible_max) {
    const _Float16* kp = idx_k + key_row * kDim;
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s) {
      a[s] = load_f16x16(kp + s * 16);
    }
  } else {
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s) {
      a[s].u[0] = make_uint4(0u, 0u, 0u, 0u);
      a[s].u[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  float acc0[8] = {};
  float acc1[8] = {};
  for (int h = 0; h < idx_heads; ++h) {
    const uint32_t cur = static_cast<uint32_t>(h & 1);
    const float4 next0 = (h + 1 < idx_heads)
                             ? load_q_row(q_row, h + 1)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 next1 = (h + 1 < idx_heads)
                             ? load_q_row(q_row + 16, h + 1)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const _Float16* qb0 = sh.q_sh[cur] + l16 * kQPitch;
    const _Float16* qb1 = sh.q_sh[cur] + (16 + l16) * kQPitch;
    v8f c0 = {};
    v8f c1 = {};
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s) {
      c0 = wmma_f16_w32(a[s].f, load_f16x16(qb0 + s * 16).f, c0);
      c1 = wmma_f16_w32(a[s].f, load_f16x16(qb1 + s * 16).f, c1);
    }
    const uint32_t lt0 = tile_t + l16;
    const uint32_t lt1 = lt0 + 16;
    const float wh0 =
        (lt0 < n_sparse)
            ? iw[static_cast<size_t>(first_t + lt0) * idx_heads + h] * wscale
            : 0.0f;
    const float wh1 =
        (lt1 < n_sparse)
            ? iw[static_cast<size_t>(first_t + lt1) * idx_heads + h] * wscale
            : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc0[e] += fmaxf(c0[e], 0.0f) * wh0;
      acc1[e] += fmaxf(c1[e], 0.0f) * wh1;
    }
    if (h + 1 < idx_heads) {
      store_q_row(q_row, next0, sh.q_sh[cur ^ 1u]);
      store_q_row(q_row + 16, next1, sh.q_sh[cur ^ 1u]);
    }
    __syncthreads();
  }

  const uint32_t comp_base = warp * 16 + lane / 16;
#pragma unroll
  for (uint32_t tt = 0; tt < 2; ++tt) {
    if (tile_t + tt * 16 >= n_sparse)
      break;
    const float* acc = (tt == 0) ? acc0 : acc1;
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
      sh.out_sh[l16][comp_base + 2 * e] = acc[e];
    }
    __syncthreads();
    for (uint32_t r = warp; r < 16; r += kIdxWmmaWaves) {
      const uint32_t lt = tile_t + tt * 16 + r;
      if (lt >= n_sparse)
        break;
      const size_t visible = pos0 + static_cast<size_t>(first_t + lt) + 1;
      for (uint32_t j = lane; j < kIdxWmmaKeys && tile_c + j < visible;
           j += kWave) {
        scores[static_cast<size_t>(lt) * seq_stride + tile_c + j] =
            sh.out_sh[r][j];
      }
    }
    if (tt == 0 && tile_t + 16 < n_sparse)
      __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Fast 4096-bin radix Top-K selection (adapted from deepseek41flash
// topk_kernel, MIT). Deterministic smaller-index tie-breaking.
__device__ __forceinline__ uint32_t FloatToSortableUint(float v) {
  if (v == 0.0f)
    v = 0.0f;  // normalize -0.0f
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

template<bool kFiniteOnly>
__device__ __forceinline__ uint32_t ScoreToKey(float v) {
  if constexpr (kFiniteOnly) {
    if (!__builtin_isfinite(v))
      return 0u;
  }
  return FloatToSortableUint(v);
}

constexpr uint32_t kTopkThreads = 1024;
constexpr uint32_t kTopkWaves = kTopkThreads / 32;
constexpr uint32_t kTopkBins = 4096;
constexpr uint32_t kTopkCap = 2048;
constexpr uint32_t kTopkItems = 4;

__device__ __forceinline__ uint32_t topk_lane_prefix(uint32_t v) {
  uint32_t r = 0u;
#pragma unroll
  for (uint32_t b = 0; b < 3; ++b) {
    r += __builtin_amdgcn_mbcnt_lo(
             static_cast<uint32_t>(__ballot((v >> b) & 1u)), 0u)
         << b;
  }
  return r;
}

__device__ __forceinline__ void topk_block_offsets(
    uint32_t a, uint32_t c, uint32_t* tot, uint32_t* a_off, uint32_t* c_off,
    uint32_t* a_total, uint32_t* c_total) {
  const uint32_t lane = threadIdx.x % 32u;
  const uint32_t wave = threadIdx.x / 32u;
  const uint32_t pa = topk_lane_prefix(a);
  const uint32_t pc = topk_lane_prefix(c);
  if (lane == 31u) {
    tot[wave] = pa + a;
    tot[kTopkWaves + wave] = pc + c;
  }
  __syncthreads();
  const uint32_t wa = tot[lane];
  const uint32_t wc = tot[kTopkWaves + lane];
  uint32_t ia = wa, ic = wc;
#pragma unroll
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t ua = __shfl_up(ia, o, 32);
    const uint32_t uc = __shfl_up(ic, o, 32);
    if (lane >= o) {
      ia += ua;
      ic += uc;
    }
  }
  *a_off = __shfl(ia - wa, static_cast<int>(wave), 32) + pa;
  *c_off = __shfl(ic - wc, static_cast<int>(wave), 32) + pc;
  *a_total = __shfl(ia, 31, 32);
  *c_total = __shfl(ic, 31, 32);
}

__device__ __forceinline__ uint32_t topk_block_exclusive_scan(uint32_t v,
                                                              uint32_t* vals) {
  vals[threadIdx.x] = v;
  __syncthreads();
  for (uint32_t step = 1; step < kTopkThreads; step <<= 1) {
    const uint32_t add = (threadIdx.x >= step) ? vals[threadIdx.x - step] : 0u;
    __syncthreads();
    vals[threadIdx.x] += add;
    __syncthreads();
  }
  const uint32_t inclusive = vals[threadIdx.x];
  __syncthreads();
  return inclusive - v;
}

__device__ void topk_select_bin(const uint32_t* hist, uint32_t bins,
                                uint32_t* scan_vals, uint32_t* bin,
                                uint32_t* rank, uint32_t* count) {
  const uint32_t per = (bins + kTopkThreads - 1) / kTopkThreads;
  uint32_t c[kTopkBins / kTopkThreads];
  uint32_t sum = 0u;
#pragma unroll
  for (uint32_t j = 0; j < kTopkBins / kTopkThreads; ++j) {
    const uint32_t i = per * threadIdx.x + j;
    c[j] = (j < per && i < bins) ? hist[bins - 1u - i] : 0u;
    sum += c[j];
  }
  const uint32_t want = *rank;
  const uint32_t acc0 = topk_block_exclusive_scan(sum, scan_vals);
  if (acc0 < want && want <= acc0 + sum) {
    uint32_t acc = acc0;
#pragma unroll
    for (uint32_t j = 0; j < kTopkBins / kTopkThreads; ++j) {
      if (acc + c[j] >= want) {
        *bin = bins - 1u - (per * threadIdx.x + j);
        *rank = want - acc;
        *count = c[j];
        break;
      }
      acc += c[j];
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint32_t topk_lower_bound(const uint32_t* v,
                                                     uint32_t n, uint32_t x) {
  uint32_t lo = 0u;
  while (n) {
    const uint32_t half = n / 2u;
    if (v[lo + half] < x) {
      lo += half + 1u;
      n -= half + 1u;
    } else {
      n = half;
    }
  }
  return lo;
}

template<bool kFiniteOnly>
__global__ __launch_bounds__(kTopkThreads) void topk_radix_k(
    const float* __restrict__ scores, int* __restrict__ out_all, size_t pos0,
    int first_t, int t_count, size_t seq_stride, uint32_t top_k) {
  __shared__ uint32_t hist[kTopkBins];
  __shared__ uint32_t above[kTopkCap];
  __shared__ uint32_t cand_key[kTopkCap];
  __shared__ uint32_t cand_idx[kTopkCap];
  __shared__ uint32_t scan_vals[kTopkThreads];
  __shared__ uint32_t tot[2][2 * kTopkWaves];
  __shared__ uint32_t sel_bin, sel_rank, sel_count;

  const int local_t = static_cast<int>(blockIdx.x);
  const int t = first_t + local_t;
  if (t >= t_count)
    return;
  const uint32_t n = kFiniteOnly
                         ? static_cast<uint32_t>(seq_stride)
                         : static_cast<uint32_t>(pos0 + static_cast<size_t>(t) + 1);
  const uint32_t k = min(top_k, n);
  if (k == 0)
    return;
  const float* row = scores + static_cast<size_t>(local_t) * seq_stride;
  uint32_t* dst =
      reinterpret_cast<uint32_t*>(out_all + static_cast<size_t>(local_t) * top_k);
  const uint32_t tid = threadIdx.x;

  uint32_t prefix = 0u, mask = 0u, shift = 32u;
  if (tid == 0)
    sel_rank = k;
  for (;;) {
    const uint32_t width = shift > 8u ? 12u : 8u;
    const uint32_t bins = 1u << width;
    shift -= width;
    for (uint32_t i = tid; i < bins; i += kTopkThreads)
      hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n; i += kTopkThreads) {
      const uint32_t key = ScoreToKey<kFiniteOnly>(row[i]);
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & (bins - 1u)], 1u);
    }
    __syncthreads();
    topk_select_bin(hist, bins, scan_vals, &sel_bin, &sel_rank, &sel_count);
    prefix |= sel_bin << shift;
    mask |= (bins - 1u) << shift;
    if (sel_count <= kTopkCap || shift == 0u)
      break;
  }

  uint32_t a_count = 0u, c_count = 0u;
  for (uint32_t t0 = 0, it = 0; t0 < n; t0 += kTopkThreads * kTopkItems, ++it) {
    const uint32_t i0 = t0 + tid * kTopkItems;
    uint32_t keys[kTopkItems];
    uint32_t na = 0u, nc = 0u;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; ++e) {
      keys[e] = (i0 + e < n) ? ScoreToKey<kFiniteOnly>(row[i0 + e]) : 0u;
      const uint32_t m = keys[e] & mask;
      na += (i0 + e < n) && (m > prefix);
      nc += (i0 + e < n) && (m == prefix);
    }
    uint32_t a_at, c_at, a_total, c_total;
    topk_block_offsets(na, nc, tot[it & 1u], &a_at, &c_at, &a_total, &c_total);
    a_at += a_count;
    c_at += c_count;
#pragma unroll
    for (uint32_t e = 0; e < kTopkItems; ++e) {
      if (i0 + e >= n)
        break;
      const uint32_t m = keys[e] & mask;
      if (m > prefix) {
        above[a_at++] = i0 + e;
      } else if (m == prefix) {
        if (c_at < kTopkCap) {
          cand_key[c_at] = keys[e];
          cand_idx[c_at] = i0 + e;
        }
        ++c_at;
      }
    }
    a_count += a_total;
    c_count += c_total;
  }
  __syncthreads();

  const uint32_t cands = min(c_count, kTopkCap);
  while (shift) {
    const uint32_t width = min(shift, 8u);
    const uint32_t bins = 1u << width;
    shift -= width;
    for (uint32_t i = tid; i < bins; i += kTopkThreads)
      hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < cands; i += kTopkThreads) {
      const uint32_t key = cand_key[i];
      if ((key & mask) == prefix)
        atomicAdd(&hist[(key >> shift) & (bins - 1u)], 1u);
    }
    __syncthreads();
    topk_select_bin(hist, bins, scan_vals, &sel_bin, &sel_rank, &sel_count);
    prefix |= sel_bin << shift;
    mask |= (bins - 1u) << shift;
  }

  const uint32_t thresh = prefix;
  const uint32_t ties = sel_rank;
  const uint32_t n_above = k - ties;
  uint32_t* sel = hist;
  {
    const uint32_t j0 = tid * 2u;
    uint32_t ng = 0u, ne = 0u;
#pragma unroll
    for (uint32_t e = 0; e < 2u; ++e) {
      ng += (j0 + e < cands) && (cand_key[j0 + e] > thresh);
      ne += (j0 + e < cands) && (cand_key[j0 + e] == thresh);
    }
    uint32_t g_at, e_at, g_total, e_total;
    topk_block_offsets(ng, ne, tot[0], &g_at, &e_at, &g_total, &e_total);
#pragma unroll
    for (uint32_t e = 0; e < 2u; ++e) {
      if (j0 + e >= cands)
        break;
      const uint32_t key = cand_key[j0 + e];
      if (key > thresh) {
        sel[g_at++] = cand_idx[j0 + e];
      } else if (key == thresh) {
        if (e_at < ties)
          dst[n_above + e_at] = cand_idx[j0 + e];
        ++e_at;
      }
    }
  }
  __syncthreads();
  const uint32_t n_sel = n_above - a_count;
  for (uint32_t i = tid; i < a_count; i += kTopkThreads)
    dst[i + topk_lower_bound(sel, n_sel, above[i])] = above[i];
  for (uint32_t i = tid; i < n_sel; i += kTopkThreads)
    dst[i + topk_lower_bound(above, a_count, sel[i])] = sel[i];
}

__global__ void gather_f32_k(const float* __restrict__ src,
                             const int* __restrict__ ids,
                             float* __restrict__ out, int k) {
  const int i = threadIdx.x;
  if (i < k) {
    out[i] = src[ids[i]];
  }
}

// Fallback radix top-k for top_k > 2048.
__global__ void topk_indices_k(const float* __restrict__ scores,
                               int* __restrict__ out, size_t pos0, int first_t,
                               int t_count, size_t seq_stride, int top_k) {
  const int local_t = blockIdx.x;
  const int t = first_t + local_t;
  if (t >= t_count)
    return;
  const int n = static_cast<int>(pos0 + t + 1);
  const float* row = scores + static_cast<size_t>(local_t) * seq_stride;
  int* dst = out + static_cast<size_t>(local_t) * top_k;

  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem;
  __shared__ int s_gt;
  __shared__ int s_pos;

  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_rem = top_k;
  }
  __syncthreads();

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
    const uint32_t target = s_prefix;
    hist[threadIdx.x] = 0;
    __syncthreads();

    for (int p = threadIdx.x; p < n; p += blockDim.x) {
      const uint32_t key = FloatToSortableUint(row[p]);
      if ((key & mask) == target)
        atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int rem = s_rem;
      for (int b = 255; b >= 0; --b) {
        const int cnt = static_cast<int>(hist[b]);
        if (cnt >= rem) {
          s_prefix = target | (static_cast<uint32_t>(b) << shift);
          s_rem = rem;
          break;
        }
        rem -= cnt;
      }
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  if (threadIdx.x == 0) {
    s_gt = 0;
    s_pos = 0;
  }
  __syncthreads();

  for (int p = threadIdx.x; p < n; p += blockDim.x) {
    if (FloatToSortableUint(row[p]) > thresh) {
      const int idx = atomicAdd(&s_gt, 1);
      if (idx < top_k)
        dst[idx] = p;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0)
    s_pos = s_gt;
  __syncthreads();

  if (s_gt < top_k) {
    for (int base = 0; base < n; base += blockDim.x) {
      if (s_pos >= top_k)
        break;
      const int p = base + threadIdx.x;
      const bool eq = (p < n) && (FloatToSortableUint(row[p]) == thresh);
      __shared__ uint8_t flags[256];
      flags[threadIdx.x] = eq ? 1 : 0;
      __syncthreads();
      if (eq) {
        int rank = 0;
        for (int j = 0; j < threadIdx.x; ++j)
          rank += flags[j];
        const int out_idx = s_pos + rank;
        if (out_idx < top_k)
          dst[out_idx] = p;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int block_eq = 0;
        for (int j = 0; j < 256; ++j)
          block_eq += flags[j];
        s_pos += block_eq;
      }
      __syncthreads();
    }
  }
}

// MQA WMMA FlashAttention (n_head = 16, head_dim = 256):
// All 16 query heads share each loaded KV row ONCE (16x less K/V traffic and
// 32x fewer barriers than the scalar kernel). Supports FlashDecoding split-KV.
// Grid: (n_splits, t_count), Block: 128 (4 wave32s, 64 dims/wave).
template<bool kSplit>
__global__ __launch_bounds__(128) void mqa_attention_wmma_k(
    const float* __restrict__ q, const _Float16* __restrict__ k_cache,
    const _Float16* __restrict__ v_cache, const int* __restrict__ topk_indices,
    float* __restrict__ out, float* __restrict__ split_o,
    float* __restrict__ split_m, float* __restrict__ split_l, size_t pos0,
    int first_sparse_t, int top_k, int n_splits) {
  constexpr int kHeads = 16;
  constexpr int kDim = 256;
  constexpr int kWaves = 4;
  constexpr int kWaveDim = kDim / kWaves;  // 64
  constexpr int kSteps = kWaveDim / 16;    // 4
  constexpr int kTileK = 16;
  constexpr int kKPitch = kDim + 8;     // 264 halves
  constexpr int kVPitch = kTileK + 8;   // 24 halves
  constexpr float kLog2e = 1.44269504088896340736f;
  const float scale_log2 = (1.0f / sqrtf(static_cast<float>(kDim))) * kLog2e;

  const int split = kSplit ? static_cast<int>(blockIdx.x) : 0;
  const int t = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int row = lane % 16;   // query head 0..15 / key row 0..15
  const int half = lane / 16;  // 0 or 1

  const size_t seq_len = pos0 + static_cast<size_t>(t) + 1;
  const bool sparse =
      (t >= first_sparse_t) && (seq_len > static_cast<size_t>(top_k));
  const int n_attend = sparse ? top_k : static_cast<int>(seq_len);
  const int* idx_ptr =
      sparse ? (topk_indices + static_cast<size_t>(t - first_sparse_t) * top_k)
             : nullptr;

  int split_begin = 0;
  int split_end = n_attend;
  if constexpr (kSplit) {
    const int chunk = ((n_attend + n_splits - 1) / n_splits + 15) & ~15;
    split_begin = split * chunk;
    split_end = min(n_attend, split_begin + chunk);
    if (split_begin >= split_end) {
      if (wave == 0 && half == 0) {
        const size_t ml_off =
            (static_cast<size_t>(t) * n_splits + split) * kHeads + row;
        split_m[ml_off] = -INFINITY;
        split_l[ml_off] = 0.0f;
      }
      return;
    }
  }

  __shared__ __align__(16) _Float16 k_lds[kTileK][kKPitch];
  __shared__ __align__(16) _Float16 v_lds[kDim][kVPitch];
  __shared__ float partial[kWaves][kHeads][kTileK];

  FragF16 q_reg[kSteps];
  const float* qp = q + (static_cast<size_t>(t) * kHeads + row) * kDim +
                    wave * kWaveDim;
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const uint2 q0 =
        f4_to_f16x4(*reinterpret_cast<const float4*>(qp + s * 16 + 0));
    const uint2 q1 =
        f4_to_f16x4(*reinterpret_cast<const float4*>(qp + s * 16 + 4));
    const uint2 q2 =
        f4_to_f16x4(*reinterpret_cast<const float4*>(qp + s * 16 + 8));
    const uint2 q3 =
        f4_to_f16x4(*reinterpret_cast<const float4*>(qp + s * 16 + 12));
    q_reg[s].u[0] = make_uint4(q0.x, q0.y, q1.x, q1.y);
    q_reg[s].u[1] = make_uint4(q2.x, q2.y, q3.x, q3.y);
  }

  v8f acc[kSteps] = {};
  float m = -INFINITY;
  float l = 0.0f;

  // 128 threads cooperatively stage 16 rows x 256 halves (16 threads per row).
  const int lr = tid / 16;         // 0..7
  const int lc = (tid % 16) * 16;  // 0, 16, ..., 240

  for (int step0 = split_begin; step0 < split_end; step0 += kTileK) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int rr = lr + pass * 8;
      const int sidx = step0 + rr;
      if (sidx < split_end) {
        const int p = idx_ptr ? idx_ptr[sidx] : sidx;
        const _Float16* kp = k_cache + static_cast<size_t>(p) * kDim + lc;
        const _Float16* vp = v_cache + static_cast<size_t>(p) * kDim + lc;
        const uint4 k0 = *reinterpret_cast<const uint4*>(kp);
        const uint4 k1 = *reinterpret_cast<const uint4*>(kp + 8);
        *reinterpret_cast<uint4*>(&k_lds[rr][lc]) = k0;
        *reinterpret_cast<uint4*>(&k_lds[rr][lc + 8]) = k1;
        const FragF16 v_frag = load_f16x16(vp);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          v_lds[lc + j][rr] = v_frag.f[j];
        }
      } else {
        *reinterpret_cast<uint4*>(&k_lds[rr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&k_lds[rr][lc + 8]) =
            make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          v_lds[lc + j][rr] = static_cast<_Float16>(0.0f);
        }
      }
    }
    __syncthreads();

    v8f score = {};
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      score = wmma_f16_w32(load_f16x16(&k_lds[row][wave * kWaveDim + s * 16]).f,
                           q_reg[s].f, score);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      partial[wave][row][2 * i + half] = score[i];
    }
    __syncthreads();

    float s_vec[8];
    float tile_max = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ki = 2 * i + half;
      const float dot = partial[0][row][ki] + partial[1][row][ki] +
                        partial[2][row][ki] + partial[3][row][ki];
      const float val =
          (step0 + ki < split_end) ? (dot * scale_log2) : -INFINITY;
      s_vec[i] = val;
      tile_max = fmaxf(tile_max, val);
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32));
    const float next = fmaxf(m, tile_max);
    const float alpha = __builtin_isfinite(m) ? exp2f(m - next) : 0.0f;
    float sum = 0.0f;
    uint32_t mine[4];
    typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float p0 = exp2f(s_vec[2 * p] - next);
      const float p1 = exp2f(s_vec[2 * p + 1] - next);
      sum += p0;
      sum += p1;
      mine[p] = __builtin_bit_cast(
          uint32_t, h2_t{static_cast<_Float16>(p0), static_cast<_Float16>(p1)});
    }
    FragF16 probs;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t other = __builtin_amdgcn_permlanex16(
          mine[p], mine[p], 0x76543210u, 0xfedcba98u, false, false);
      const uint32_t even = (half == 0) ? mine[p] : other;
      const uint32_t odd = (half == 0) ? other : mine[p];
      probs.w[2 * p] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
      probs.w[2 * p + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
    }
#pragma unroll
    for (int c = 0; c < kSteps; ++c) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[c][i] *= alpha;
      }
      acc[c] = wmma_f16_w32(
          load_f16x16(&v_lds[wave * kWaveDim + c * 16 + row][0]).f, probs.f,
          acc[c]);
    }
    sum += __shfl_xor(sum, 16, 32);
    l = l * alpha + sum;
    m = next;
    __syncthreads();
  }

  if constexpr (kSplit) {
    float* op =
        split_o +
        ((static_cast<size_t>(t) * n_splits + split) * kHeads + row) * kDim +
        wave * kWaveDim;
#pragma unroll
    for (int c = 0; c < kSteps; ++c) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        op[c * 16 + 2 * i + half] = acc[c][i];
      }
    }
    if (wave == 0 && half == 0) {
      const size_t ml_off =
          (static_cast<size_t>(t) * n_splits + split) * kHeads + row;
      split_m[ml_off] = m;
      split_l[ml_off] = l;
    }
  } else {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(t) * kHeads + row) * kDim +
                wave * kWaveDim;
#pragma unroll
    for (int c = 0; c < kSteps; ++c) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        op[c * 16 + 2 * i + half] = acc[c][i] * inv_l;
      }
    }
  }
}

__global__ void mqa_split_reduce_k(const float* __restrict__ split_o,
                                   const float* __restrict__ split_m,
                                   const float* __restrict__ split_l,
                                   float* __restrict__ out, int n_splits,
                                   int n_head, int head_dim) {
  const int head = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  float m_max = -INFINITY;
  for (int s = 0; s < n_splits; ++s) {
    const float ms =
        split_m[(static_cast<size_t>(t) * n_splits + s) * n_head + head];
    m_max = fmaxf(m_max, ms);
  }
  float l_tot = 0.0f;
  float weights[8];
  for (int s = 0; s < n_splits; ++s) {
    const size_t ml_off =
        (static_cast<size_t>(t) * n_splits + s) * n_head + head;
    const float ms = split_m[ml_off];
    const float ls = split_l[ml_off];
    const float w = (__builtin_isfinite(ms) && ls > 0.0f) ? exp2f(ms - m_max) : 0.0f;
    weights[s] = w;
    l_tot += ls * w;
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  float* op = out + (static_cast<size_t>(t) * n_head + head) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
      if (weights[s] > 0.0f) {
        acc = __builtin_fmaf(
            weights[s],
            split_o[((static_cast<size_t>(t) * n_splits + s) * n_head + head) *
                        head_dim +
                    d],
            acc);
      }
    }
    op[d] = acc * inv_l;
  }
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

// Generic scalar MQA attention fallback (when n_head != 16).
__global__ void mqa_attention_k(const float* __restrict__ q,
                                const _Float16* __restrict__ k_cache,
                                const _Float16* __restrict__ v_cache,
                                const int* __restrict__ topk_indices,
                                float* __restrict__ out, size_t pos0,
                                int first_sparse_t, int t_count, int n_head,
                                int head_dim, int top_k) {
  const int head = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid / kWave;
  const int lane = tid % kWave;

  const size_t seq_len = pos0 + t + 1;
  const bool sparse = (t >= first_sparse_t) && (seq_len > static_cast<size_t>(top_k));
  const int n_attend = sparse ? top_k : static_cast<int>(seq_len);
  const int* idx_ptr =
      sparse ? (topk_indices + static_cast<size_t>(t - first_sparse_t) * top_k)
             : nullptr;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const float* qp =
      q + (static_cast<size_t>(t) * n_head + head) * head_dim;

  float qv[4];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < 4; ++c)
    qv[c] = qp[tid * 4 + c];

  float m = -INFINITY;
  float l = 0.0f;
  __shared__ float red[2];

  for (int step = 0; step < n_attend; ++step) {
    const int p = idx_ptr ? idx_ptr[step] : step;
    const _Float16* kp = k_cache + static_cast<size_t>(p) * head_dim;
    const _Float16* vp = v_cache + static_cast<size_t>(p) * head_dim;
    float dot = 0.0f;
    for (int c = 0; c < 4; ++c)
      dot = fmaf(qv[c], static_cast<float>(kp[tid * 4 + c]), dot);
    dot = wave_sum(dot);
    if (lane == 0)
      red[wid] = dot;
    __syncthreads();
    const float s = (red[0] + red[1]) * scale;
    const float m_new = fmaxf(m, s);
    const float exp_m = expf(m - m_new);
    const float exp_s = expf(s - m_new);
    l = l * exp_m + exp_s;
    m = m_new;
    for (int c = 0; c < 4; ++c) {
      acc[c] = fmaf(acc[c], exp_m,
                    exp_s * static_cast<float>(vp[tid * 4 + c]));
    }
    __syncthreads();
  }

  float* op = out + (static_cast<size_t>(t) * n_head + head) * head_dim;
  const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
  for (int c = 0; c < 4; ++c)
    op[tid * 4 + c] = acc[c] * inv_l;
}

// -----------------------------------------------------------------------------
// MoE Router & Combine
// 1 block per token, 256 threads (8 waves): parallel top-K over E <= 1024 experts.
__global__ void router_topk_k(const float* __restrict__ logits,
                              const float* __restrict__ bias,
                              int* __restrict__ ids, float* __restrict__ wts,
                              int t_count, int E, int K, float rscale,
                              bool norm_weights, bool bias_on_logits) {
  const int t = blockIdx.x;
  if (t >= t_count)
    return;
  const float* lr = logits + static_cast<size_t>(t) * E;
  const int tid = threadIdx.x;
  const int wid = tid / kWave;
  const int lane = tid % kWave;

  constexpr int kMaxExp = 1024;
  __shared__ float s_score[kMaxExp];
  __shared__ float s_prob[kMaxExp];
  __shared__ float w_val[8];
  __shared__ int w_idx[8];
  __shared__ int chosen_idx[16];
  __shared__ float chosen_prob[16];

  for (int e = tid; e < E; e += blockDim.x) {
    const float logit = lr[e];
    const float prob = 1.0f / (1.0f + expf(-logit));
    s_prob[e] = prob;
    s_score[e] = (bias_on_logits ? logit : prob) + bias[e];
  }
  __syncthreads();

  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = -1;
    for (int e = tid; e < E; e += blockDim.x) {
      const float v = s_score[e];
      if (v > bv || (v == bv && (bi < 0 || e < bi))) {
        bv = v;
        bi = e;
      }
    }
    for (int o = kWave / 2; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, kWave);
      const int oi = __shfl_xor(bi, o, kWave);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      w_val[wid] = bv;
      w_idx[wid] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float best_v = -INFINITY;
      int best_i = 0;
      for (int w = 0; w < 8; ++w) {
        const float v = w_val[w];
        const int idx = w_idx[w];
        if (idx >= 0 && (v > best_v || (v == best_v && idx < best_i))) {
          best_v = v;
          best_i = idx;
        }
      }
      chosen_idx[k] = best_i;
      chosen_prob[k] = s_prob[best_i];
      s_score[best_i] = -INFINITY;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
      sum += chosen_prob[k];
    const float denom = norm_weights ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
    for (int k = 0; k < K; ++k) {
      ids[static_cast<size_t>(t) * K + k] = chosen_idx[k];
      wts[static_cast<size_t>(t) * K + k] =
          (chosen_prob[k] / denom) * rscale;
    }
  }
}

__global__ void moe_combine_k(const float* __restrict__ y,
                              const float* __restrict__ wts,
                              float* __restrict__ out, int dim, int t_count,
                              int K) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(t_count) * dim)
    return;
  const int t = static_cast<int>(i / dim);
  const int c = static_cast<int>(i % dim);
  float a = 0.0f;
  for (int k = 0; k < K; ++k) {
    a = fmaf(wts[static_cast<size_t>(t) * K + k],
             y[(static_cast<size_t>(t) * K + k) * dim + c], a);
  }
  out[i] = a;
}

__device__ __forceinline__ void argmax_better(float v, int idx, float& bv,
                                              int& bi) {
  if (!isnan(v) && (bi < 0 || v > bv || (v == bv && idx < bi))) {
    bv = v;
    bi = idx;
  }
}

__global__ void argmax_stage1_k(const float* __restrict__ x, int n,
                                float* __restrict__ out_vals,
                                int* __restrict__ out_ids) {
  float bv = -INFINITY;
  int bi = -1;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    argmax_better(x[i], i, bv, bi);
  }
  for (int o = kWave / 2; o > 0; o >>= 1) {
    argmax_better(__shfl_xor(bv, o, kWave), __shfl_xor(bi, o, kWave), bv, bi);
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  const int wid = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (lane == 0) {
    sv[wid] = bv;
    si[wid] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = sv[0];
    int fi = si[0];
    const int n_waves = static_cast<int>(blockDim.x) / kWave;
    for (int w = 1; w < n_waves; ++w) {
      argmax_better(sv[w], si[w], fv, fi);
    }
    out_vals[blockIdx.x] = fv;
    out_ids[blockIdx.x] = fi;
  }
}

__global__ void argmax_stage2_k(const float* __restrict__ in_vals,
                                const int* __restrict__ in_ids, int n_blocks,
                                int* __restrict__ out_idx) {
  const int tid = threadIdx.x;
  float bv = tid < n_blocks ? in_vals[tid] : -INFINITY;
  int bi = tid < n_blocks ? in_ids[tid] : -1;
  for (int o = kWave / 2; o > 0; o >>= 1) {
    argmax_better(__shfl_xor(bv, o, kWave), __shfl_xor(bi, o, kWave), bv, bi);
  }
  __shared__ float sv[2];
  __shared__ int si[2];
  if (tid % kWave == 0) {
    sv[tid / kWave] = bv;
    si[tid / kWave] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0];
    int fi = si[0];
    argmax_better(sv[1], si[1], fv, fi);
    *out_idx = fi >= 0 ? fi : 0;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
std::size_t RowBytes(int type, std::size_t k) {
  switch (type) {
    case kTF32:
      return k % 4 ? 0 : k * 4;
    case kTF16:
    case kTBF16:
      return k % 8 ? 0 : k * 2;
    case kTQ8_0:
      return k % 32 ? 0 : (k / 32) * 34;
    case kTQ5_0:
      return k % 32 ? 0 : (k / 32) * 22;
    case kTIQ4_NL:
      return k % 32 ? 0 : (k / 32) * 18;
    case kTIQ4_XS:
      return k % 256 ? 0 : (k / 256) * 136;
    case kTQ4_K:
      return k % 256 ? 0 : (k / 256) * 144;
    case kTQ5_K:
      return k % 256 ? 0 : (k / 256) * 176;
    case kTQ6_K:
      return k % 256 ? 0 : (k / 256) * 210;
    case kTMXFP4:
      return k % 32 ? 0 : (k / 32) * 17;
    default:
      return 0;
  }
}

bool TypeSupported(int type) {
  return RowBytes(type, 256) != 0;
}

void Gemm(hipStream_t s, int type, const void* w, int n, int k, const float* x,
          int ldx, float* out, int ldo, int t_count) {
  if (t_count <= 0 || n <= 0)
    return;
  if (TryWmmaDenseGemm(s, type, w, n, k, x, ldx, out, ldo, t_count)) {
    Check(hipGetLastError(), "wmma_gemm");
    return;
  }
  if (type == kTQ8_0 && t_count <= 7 && (k % 256) == 0 && (ldx % 4) == 0) {
    const auto* wb = static_cast<const uint8_t*>(w);
    const dim3 block(kGemmWaves * kWave);
    const auto launch = [&](auto s_tag, auto c_tag) {
      constexpr int S = decltype(s_tag)::value;
      constexpr int C = decltype(c_tag)::value;
      constexpr int kRowsPerBlock = (kGemmWaves / S) * 4;
      const uint32_t gx = (static_cast<uint32_t>(n) + kRowsPerBlock - 1) /
                          kRowsPerBlock;
      gemv_q8_0_k<S, C><<<gx, block, 0, s>>>(
          wb, static_cast<uint32_t>(n), static_cast<uint32_t>(k), x,
          static_cast<uint64_t>(ldx), out, static_cast<uint32_t>(ldo),
          static_cast<uint32_t>(t_count));
    };
    const auto pick_s = [&](auto c_tag) {
      if (n >= 2048)
        launch(TypeTag<1>{}, c_tag);
      else if (n >= 256)
        launch(TypeTag<2>{}, c_tag);
      else
        launch(TypeTag<4>{}, c_tag);
    };
    if (t_count == 1)
      pick_s(TypeTag<1>{});
    else if (t_count <= 4)
      pick_s(TypeTag<4>{});
    else
      pick_s(TypeTag<7>{});
    Check(hipGetLastError(), "gemv_q8_0");
    return;
  }
  if (type == kTF32 && t_count <= 7 && (k % 4) == 0 && (ldx % 4) == 0) {
    const auto* wf = static_cast<const float*>(w);
    const dim3 block(kGemmWaves * kWave);
    const auto launch_f32 = [&](auto s_tag, auto c_tag) {
      constexpr int S = decltype(s_tag)::value;
      constexpr int C = decltype(c_tag)::value;
      constexpr int kRowsPerBlock = kGemmWaves / S;
      const uint32_t gx =
          (static_cast<uint32_t>(n) + kRowsPerBlock - 1) / kRowsPerBlock;
      gemv_f32_k<S, C><<<gx, block, 0, s>>>(
          wf, static_cast<uint32_t>(n), static_cast<uint32_t>(k), x,
          static_cast<uint64_t>(ldx), out, static_cast<uint32_t>(ldo),
          static_cast<uint32_t>(t_count));
    };
    const auto pick_s_f32 = [&](auto c_tag) {
      if (n <= 1024 && k >= 1024)
        launch_f32(TypeTag<4>{}, c_tag);
      else if (n <= 2048 && k >= 512)
        launch_f32(TypeTag<2>{}, c_tag);
      else
        launch_f32(TypeTag<1>{}, c_tag);
    };
    if (t_count == 1)
      pick_s_f32(TypeTag<1>{});
    else if (t_count <= 4)
      pick_s_f32(TypeTag<4>{});
    else
      pick_s_f32(TypeTag<7>{});
    Check(hipGetLastError(), "gemv_f32");
    return;
  }
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("nemochonk: bad gemm shape");
  DispatchType(type, [&](auto tag) {
    constexpr int T = decltype(tag)::value;
    const dim3 block(kGemmWaves * kWave);
    const int gx = (n + kGemmWaves - 1) / kGemmWaves;
    if (t_count == 1) {
      gemm_k<T, 1><<<dim3(gx, 1), block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, out, ldo, t_count);
    } else if (t_count <= 4) {
      gemm_k<T, 4><<<dim3(gx, 1), block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, out, ldo, t_count);
    } else if (t_count <= 64) {
      gemm_k<T, 8><<<dim3(gx, (t_count + 7) / 8), block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, out, ldo, t_count);
    } else {
      gemm_k<T, 16><<<dim3(gx, (t_count + 15) / 16), block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, out, ldo, t_count);
    }
  });
  Check(hipGetLastError(), "gemm");
}

void MoeRoute(hipStream_t s, const int* ids, int n_pairs, int n_expert,
              int* offsets, int* sorted_pairs) {
  if (n_expert > 1024)
    throw std::runtime_error("nemochonk: n_expert exceeds 1024");
  moe_route_k<<<1, 512, 0, s>>>(ids, n_pairs, n_expert, offsets, sorted_pairs);
  Check(hipGetLastError(), "moe_route");
}

void MoeGemmSingle(hipStream_t s, int type, const void* w, int n, int k,
                   const float* x, int ldx, bool shared_input, const int* ids,
                   float* out, int ldo, int n_used, float relu_clamp) {
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("nemochonk: bad moe_single shape");
  if (type == kTMXFP4 && (k % 256) == 0 && (ldx % 4) == 0) {
    constexpr int kRowsPerBlock = kGemmWaves * 4;  // 32
    const dim3 block(kGemmWaves * kWave);
    const dim3 grid((n + kRowsPerBlock - 1) / kRowsPerBlock, n_used);
    if (relu_clamp > 0.0F) {
      moe_mxfp4_single_k<true><<<grid, block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, shared_input, ids,
          out, ldo, relu_clamp);
    } else {
      moe_mxfp4_single_k<false><<<grid, block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, shared_input, ids,
          out, ldo, 0.0F);
    }
    Check(hipGetLastError(), "moe_mxfp4_single");
    return;
  }
  DispatchType(type, [&](auto tag) {
    constexpr int T = decltype(tag)::value;
    const dim3 block(kGemmWaves * kWave);
    const dim3 grid((n + kGemmWaves - 1) / kGemmWaves, n_used);
    moe_single_k<T><<<grid, block, 0, s>>>(
        static_cast<const uint8_t*>(w), rb, n, k, x, ldx, shared_input, ids,
        out, ldo);
  });
  Check(hipGetLastError(), "moe_single");
  if (relu_clamp > 0.0F) {
    ClampedReluSqr(s, out, static_cast<std::size_t>(n_used) * n, relu_clamp);
  }
}

void MoeGemmCompact(hipStream_t s, int type, const void* w, int n, int k,
                    const float* x, int ldx, int gather_div,
                    const int* sorted_pairs, const int* offsets,
                    const int* tiles, int max_tiles, float* out, int ldo,
                    float relu_clamp) {
  if (max_tiles <= 0 || n <= 0)
    return;
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("nemochonk: bad moe_compact shape");
  constexpr int kRowsPerBlock = kGemmWaves * 4;  // 32
  const dim3 block(kGemmWaves * kWave);
  const dim3 grid((n + kRowsPerBlock - 1) / kRowsPerBlock, max_tiles);
  if (type == kTMXFP4 && (k % 256) == 0 && (ldx % 4) == 0) {
    if (relu_clamp > 0.0F) {
      moe_mxfp4_compact_k<true><<<grid, block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, gather_div,
          sorted_pairs, offsets, tiles, out, ldo, relu_clamp);
    } else {
      moe_mxfp4_compact_k<false><<<grid, block, 0, s>>>(
          static_cast<const uint8_t*>(w), rb, n, k, x, ldx, gather_div,
          sorted_pairs, offsets, tiles, out, ldo, 0.0F);
    }
    Check(hipGetLastError(), "moe_mxfp4_compact");
    return;
  }
  throw std::runtime_error("nemochonk: MoeGemmCompact requires MXFP4");
}

void MoeGemmGrouped(hipStream_t s, int type, const void* w, int n, int k,
                    int n_expert, const float* x, int ldx, int gather_div,
                    const int* sorted_pairs, const int* offsets, float* out,
                    int ldo) {
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("nemochonk: bad moe_grouped shape");
  DispatchType(type, [&](auto tag) {
    constexpr int T = decltype(tag)::value;
    const dim3 block(kGemmWaves * kWave);
    const dim3 grid((n + kGemmWaves - 1) / kGemmWaves, n_expert);
    moe_grouped_k<T, 8><<<grid, block, 0, s>>>(
        static_cast<const uint8_t*>(w), rb, n, k, x, ldx, gather_div,
        sorted_pairs, offsets, out, ldo);
  });
  Check(hipGetLastError(), "moe_grouped");
}

void EmbedRows(hipStream_t s, int type, const void* w, int k, const int* ids,
               int t_count, float* out, int ldo) {
  if (t_count <= 0)
    return;
  const size_t rb = RowBytes(type, k);
  if (rb == 0)
    throw std::runtime_error("nemochonk: bad embedding shape");
  DispatchType(type, [&](auto tag) {
    constexpr int T = decltype(tag)::value;
    embed_k<T><<<t_count, 128, 0, s>>>(static_cast<const uint8_t*>(w), rb, k,
                                       ids, out, ldo);
  });
  Check(hipGetLastError(), "embed");
}

void RmsNorm(hipStream_t s, const float* x, int ldx, const float* w, float* out,
             int ldo, int dim, int rows, float eps) {
  if (rows <= 0)
    return;
  rmsnorm_k<<<rows, 256, 0, s>>>(x, ldx, w, out, ldo, dim, eps);
  Check(hipGetLastError(), "rmsnorm");
}

void LayerNorm(hipStream_t s, const float* x, int ldx, const float* w,
               const float* b, float* out, int ldo, int dim, int rows,
               float eps) {
  if (rows <= 0)
    return;
  const int threads = dim <= 128 ? 128 : 256;
  layernorm_k<<<rows, threads, 0, s>>>(x, ldx, w, b, out, ldo, dim, eps);
  Check(hipGetLastError(), "layernorm");
}

void ClampedReluSqr(hipStream_t s, float* x, std::size_t count, float limit) {
  if (count == 0)
    return;
  clamped_relu_sqr_k<<<(count + 255) / 256, 256, 0, s>>>(x, count, limit);
  Check(hipGetLastError(), "clamped_relu_sqr");
}

void Add(hipStream_t s, const float* a, const float* b, float* out,
         std::size_t n) {
  if (n == 0)
    return;
  add_k<<<(n + 255) / 256, 256, 0, s>>>(a, b, out, n);
  Check(hipGetLastError(), "add");
}

void Copy(hipStream_t s, const float* a, float* out, std::size_t n) {
  if (n == 0)
    return;
  Check(hipMemcpyAsync(out, a, n * sizeof(float), hipMemcpyDeviceToDevice, s),
        "copy");
}

void WideResInit(hipStream_t s, const float* x, float* streams,
                 std::size_t n_elems) {
  if (n_elems == 0)
    return;
  if ((n_elems % 4) == 0) {
    const size_t n4 = n_elems / 4;
    wide_res_init_f4_k<<<(n4 + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(streams),
        n4);
  } else {
    wide_res_init_k<<<(n_elems + 255) / 256, 256, 0, s>>>(x, streams, n_elems);
  }
  Check(hipGetLastError(), "wide_res_init");
}

void WideResReadRmsNorm(hipStream_t s, const float* streams, const float* read_w,
                        const float* norm_w, float* out, int t_count,
                        int n_embd, float eps) {
  if (t_count <= 0)
    return;
  if (n_embd == 3072) {
    wide_res_read_rms_3072_k<<<t_count, 256, 0, s>>>(
        reinterpret_cast<const float4*>(streams), read_w,
        reinterpret_cast<const float4*>(norm_w), reinterpret_cast<float4*>(out),
        t_count, eps);
  } else {
    const size_t smem = static_cast<size_t>(32 + n_embd) * sizeof(float);
    wide_res_read_rms_k<<<t_count, 256, smem, s>>>(
        streams, read_w, norm_w, out, t_count, n_embd, eps);
  }
  Check(hipGetLastError(), "wide_res_read_rms");
}

void WideResReadRmsNormDual(hipStream_t s, const float* streams,
                            const float* read_w0, const float* norm_w0,
                            float* out0, const float* read_w1,
                            const float* norm_w1, float* out1, int t_count,
                            int n_embd, float eps) {
  if (t_count <= 0)
    return;
  if (n_embd == 3072) {
    wide_res_read_rms_dual_3072_k<<<t_count, 256, 0, s>>>(
        reinterpret_cast<const float4*>(streams), read_w0,
        reinterpret_cast<const float4*>(norm_w0),
        reinterpret_cast<float4*>(out0), read_w1,
        reinterpret_cast<const float4*>(norm_w1),
        reinterpret_cast<float4*>(out1), t_count, eps);
  } else {
    WideResReadRmsNorm(s, streams, read_w0, norm_w0, out0, t_count, n_embd,
                       eps);
    WideResReadRmsNorm(s, streams, read_w1, norm_w1, out1, t_count, n_embd,
                       eps);
  }
  Check(hipGetLastError(), "wide_res_read_rms_dual");
}

void WideResWrite(hipStream_t s, float* streams, const float* mix_3x3,
                  const float* write_w, const float* update,
                  std::size_t n_elems) {
  if (n_elems == 0)
    return;
  if ((n_elems % 4) == 0) {
    const size_t n4 = n_elems / 4;
    wide_res_write_f4_k<<<(n4 + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<float4*>(streams), mix_3x3, write_w,
        reinterpret_cast<const float4*>(update), n4);
  } else {
    wide_res_write_k<<<(n_elems + 255) / 256, 256, 0, s>>>(
        streams, mix_3x3, write_w, update, n_elems);
  }
  Check(hipGetLastError(), "wide_res_write");
}

void CausalConv1dSilu(hipStream_t s, const float* qkv, const float* conv_state,
                      const float* conv_w, float* mixed, int t_count,
                      int channels) {
  if (t_count <= 0)
    return;
  const dim3 grid((channels + 127) / 128, t_count);
  conv_silu_k<<<grid, 128, 0, s>>>(qkv, conv_state, conv_w, mixed, t_count,
                                   channels);
  Check(hipGetLastError(), "conv_silu");
}

void ConvStateUpdate(hipStream_t s, const float* qkv, float* conv_state,
                     int t_count, int channels) {
  if (t_count <= 0)
    return;
  conv_state_update_k<false><<<(channels + 127) / 128, 128, 0, s>>>(
      qkv, conv_state, nullptr, 0, t_count, channels);
  Check(hipGetLastError(), "conv_state_update");
}

void ConvStateUpdateSnap(hipStream_t s, const float* qkv, float* conv_state,
                         float* step_states, std::size_t step_stride,
                         int t_count, int channels) {
  if (t_count <= 0)
    return;
  conv_state_update_k<true><<<(channels + 127) / 128, 128, 0, s>>>(
      qkv, conv_state, step_states, step_stride, t_count, channels);
  Check(hipGetLastError(), "conv_state_update_snap");
}

void GdpGates(hipStream_t s, const float* alpha_raw, const float* dt_b,
              const float* ssm_a, const float* beta_raw, float* g_out,
              float* beta_out, int t_count, int h, int r, float decay_min) {
  if (t_count <= 0)
    return;
  gdp_gates_k<<<t_count, h, 0, s>>>(alpha_raw, dt_b, ssm_a, beta_raw, g_out,
                                    beta_out, t_count, h, r, decay_min);
  Check(hipGetLastError(), "gdp_gates");
}

void GdpRecurrence(hipStream_t s, float* mixed, const float* g,
                   const float* beta, float* state, float* out, int t_count,
                   int h, int d, int v, int r) {
  if (t_count <= 0)
    return;
  if (d != 128 || v != 64 || r <= 0 || r > 7)
    throw std::runtime_error("nemochonk: unsupported GDP head dims");
  if (t_count >= 4 && r == 3) {
    gdp_prefill_fused_k<<<dim3(4, h), 128, 0, s>>>(mixed, g, beta, state, out,
                                                   t_count, h);
    Check(hipGetLastError(), "gdp_prefill_fused");
    return;
  }
  gdp_prep_qk_k<<<dim3(t_count, h), (r + 1) * kWave, 0, s>>>(
      mixed, t_count, h, d, v, r);
  gdp_recurrence_k<false><<<dim3(h, v / kGdpRowsPerBlock),
                            kGdpRowsPerBlock * kGdpLanes, 0, s>>>(
      mixed, g, beta, state, nullptr, 0, out, t_count, h, d, v, r);
  Check(hipGetLastError(), "gdp_recurrence");
}

void GdpRecurrenceSnap(hipStream_t s, float* mixed, const float* g,
                       const float* beta, float* state, float* step_states,
                       std::size_t step_stride, float* out, int t_count, int h,
                       int d, int v, int r) {
  if (t_count <= 0)
    return;
  if (d != 128 || v != 64 || r <= 0 || r > 7)
    throw std::runtime_error("nemochonk: unsupported GDP head dims");
  gdp_prep_qk_k<<<dim3(t_count, h), (r + 1) * kWave, 0, s>>>(
      mixed, t_count, h, d, v, r);
  gdp_recurrence_k<true><<<dim3(h, v / kGdpRowsPerBlock),
                           kGdpRowsPerBlock * kGdpLanes, 0, s>>>(
      mixed, g, beta, state, step_states, step_stride, out, t_count, h, d, v,
      r);
  Check(hipGetLastError(), "gdp_recurrence_snap");
}

void Argmax(hipStream_t s, const float* x, int n, float* tmp_vals, int* tmp_ids,
            int* out_idx) {
  if (n <= 0)
    return;
  constexpr int kBlocks = 64;
  argmax_stage1_k<<<kBlocks, 256, 0, s>>>(x, n, tmp_vals, tmp_ids);
  argmax_stage2_k<<<1, 64, 0, s>>>(tmp_vals, tmp_ids, kBlocks, out_idx);
  Check(hipGetLastError(), "argmax");
}

void TopKCandidates(hipStream_t s, const float* x, int n, int k, int* out_ids,
                    float* out_vals) {
  if (n <= 0 || k <= 0)
    return;
  if (k > 64)
    throw std::runtime_error("nemochonk: TopKCandidates k > 64");
  topk_radix_k<true><<<1, kTopkThreads, 0, s>>>(
      x, out_ids, 0, 0, 1, static_cast<size_t>(n), static_cast<uint32_t>(k));
  gather_f32_k<<<1, 64, 0, s>>>(x, out_ids, out_vals, k);
  Check(hipGetLastError(), "top_k_candidates");
}

void GdpOutputGateNorm(hipStream_t s, float* out, const float* gate_raw,
                       const float* ssm_norm, int t_count, int h, int v,
                       float eps) {
  if (t_count <= 0)
    return;
  gdp_gate_norm_k<<<dim3(t_count, h), v, 0, s>>>(out, gate_raw, ssm_norm,
                                                 t_count, h, v, eps);
  Check(hipGetLastError(), "gdp_gate_norm");
}

void StoreF16Rows(hipStream_t s, const float* src_f32, void* dst_f16,
                  std::size_t pos0, int t_count, int dim) {
  if (t_count <= 0)
    return;
  const dim3 grid((dim + 127) / 128, t_count);
  store_f16_rows_k<<<grid, 128, 0, s>>>(
      src_f32, static_cast<_Float16*>(dst_f16), pos0, t_count, dim);
  Check(hipGetLastError(), "store_f16_rows");
}

void LightningIndexerScore(hipStream_t s, const float* iq, const float* iw,
                           const void* idx_k_cache_f16, float* scores_out,
                           std::size_t pos0, int first_t, int t_count,
                           std::size_t seq_stride, int idx_heads, int idx_dim) {
  const int n_sparse = t_count - first_t;
  if (n_sparse <= 0)
    return;
  if (idx_dim != 128)
    throw std::runtime_error("nemochonk: unsupported indexer head dim");
  const size_t seq_max = pos0 + static_cast<size_t>(t_count);
  if (n_sparse >= 8) {
    const dim3 grid(
        static_cast<unsigned>((seq_max + kIdxWmmaKeys - 1) / kIdxWmmaKeys),
        static_cast<unsigned>((n_sparse + kIdxWmmaTokens - 1) /
                              kIdxWmmaTokens));
    indexer_score_wmma_k<<<grid, 32 * kIdxWmmaWaves, 0, s>>>(
        iq, iw, static_cast<const _Float16*>(idx_k_cache_f16), scores_out, pos0,
        first_t, t_count, seq_stride, idx_heads);
    Check(hipGetLastError(), "lightning_indexer_wmma");
    return;
  }
  const unsigned gx =
      static_cast<unsigned>((seq_max + kGemmWaves - 1) / kGemmWaves);
  lightning_indexer_small_k<<<gx, kGemmWaves * kWave, 0, s>>>(
      iq, iw, static_cast<const _Float16*>(idx_k_cache_f16), scores_out, pos0,
      first_t, t_count, seq_stride, idx_heads, idx_dim);
  Check(hipGetLastError(), "lightning_indexer_small");
}

void TopKIndices(hipStream_t s, const float* scores, int* indices_out,
                 std::size_t pos0, int first_t, int t_count,
                 std::size_t seq_stride, int top_k) {
  const int n_sparse = t_count - first_t;
  if (n_sparse <= 0)
    return;
  if (top_k <= static_cast<int>(kTopkCap)) {
    topk_radix_k<false><<<n_sparse, kTopkThreads, 0, s>>>(
        scores, indices_out, pos0, first_t, t_count, seq_stride,
        static_cast<uint32_t>(top_k));
    Check(hipGetLastError(), "topk_radix");
    return;
  }
  topk_indices_k<<<n_sparse, 256, 0, s>>>(scores, indices_out, pos0, first_t,
                                          t_count, seq_stride, top_k);
  Check(hipGetLastError(), "topk_indices");
}

void MqaAttention(hipStream_t s, const float* q, const void* k_cache_f16,
                  const void* v_cache_f16, const int* topk_indices, float* out,
                  std::size_t pos0, int first_sparse_t, int t_count, int n_head,
                  int head_dim, int top_k, float* split_o, float* split_m,
                  float* split_l, int max_splits) {
  if (t_count <= 0)
    return;
  if (head_dim != 256)
    throw std::runtime_error("nemochonk: unsupported MQA head dim");
  if (n_head == 16) {
    const size_t max_len = pos0 + static_cast<size_t>(t_count);
    int n_splits = 1;
    if (split_o != nullptr && split_m != nullptr && split_l != nullptr &&
        max_splits >= 2 && max_len >= 256) {
      if (t_count == 1)
        n_splits = std::min(max_splits, 8);
      else if (t_count <= 4)
        n_splits = std::min(max_splits, 4);
      else if (t_count <= 8)
        n_splits = std::min(max_splits, 2);
    }
    if (n_splits > 1) {
      mqa_attention_wmma_k<true><<<dim3(n_splits, t_count), 128, 0, s>>>(
          q, static_cast<const _Float16*>(k_cache_f16),
          static_cast<const _Float16*>(v_cache_f16), topk_indices, out, split_o,
          split_m, split_l, pos0, first_sparse_t, top_k, n_splits);
      mqa_split_reduce_k<<<dim3(n_head, t_count), 64, 0, s>>>(
          split_o, split_m, split_l, out, n_splits, n_head, head_dim);
      Check(hipGetLastError(), "mqa_attention_split_wmma");
      return;
    }
    mqa_attention_wmma_k<false><<<dim3(1, t_count), 128, 0, s>>>(
        q, static_cast<const _Float16*>(k_cache_f16),
        static_cast<const _Float16*>(v_cache_f16), topk_indices, out, nullptr,
        nullptr, nullptr, pos0, first_sparse_t, top_k, 1);
    Check(hipGetLastError(), "mqa_attention_wmma");
    return;
  }
  mqa_attention_k<<<dim3(n_head, t_count), 64, 0, s>>>(
      q, static_cast<const _Float16*>(k_cache_f16),
      static_cast<const _Float16*>(v_cache_f16), topk_indices, out, pos0,
      first_sparse_t, t_count, n_head, head_dim, top_k);
  Check(hipGetLastError(), "mqa_attention");
}

void RouterTopK(hipStream_t s, const float* logits, const float* bias, int* ids,
                float* wts, int t_count, int n_expert, int n_used,
                float route_scale, bool norm_weights, bool bias_on_logits) {
  if (t_count <= 0)
    return;
  if (n_used > 16 || n_expert > 1024)
    throw std::runtime_error("nemochonk: router dimensions out of range");
  router_topk_k<<<t_count, 256, 0, s>>>(logits, bias, ids, wts, t_count,
                                        n_expert, n_used, route_scale,
                                        norm_weights, bias_on_logits);
  Check(hipGetLastError(), "router_topk");
}

void MoeCombine(hipStream_t s, const float* y, const float* wts, float* out,
                int dim, int t_count, int n_used) {
  if (t_count <= 0)
    return;
  const size_t n = static_cast<size_t>(t_count) * dim;
  moe_combine_k<<<(n + 255) / 256, 256, 0, s>>>(y, wts, out, dim, t_count,
                                                n_used);
  Check(hipGetLastError(), "moe_combine");
}

}  // namespace gufo::models::nemochonk::hip
