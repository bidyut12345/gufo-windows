#include "src/models/nemochonk/hip/vision_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::nemochonk::hip {
namespace {

constexpr int kWave = 32;
constexpr int kThreads = 256;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    throw std::runtime_error(std::string("nemochonk vision HIP ") + what +
                             ": " + hipGetErrorString(e));
  }
}

unsigned Grid1D(std::size_t n, int block = kThreads) {
  return static_cast<unsigned>(
      (n + static_cast<std::size_t>(block) - 1) / static_cast<std::size_t>(block));
}

__device__ __forceinline__ float wave_sum(float v) {
  for (int o = kWave / 2; o > 0; o >>= 1) {
    v += __shfl_xor(v, o, kWave);
  }
  return v;
}

__global__ void extract_patches_k(const float* __restrict__ pixels_chw,
                                  float* __restrict__ out_patches,
                                  std::uint32_t width, std::uint32_t height,
                                  std::uint32_t nx, std::uint32_t patch_size,
                                  std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const std::size_t pp = std::size_t{patch_size} * patch_size;
  const std::size_t patch_dim = 3 * pp;
  const std::size_t p = idx / patch_dim;
  const std::size_t e = idx % patch_dim;
  const std::size_t c = e / pp;
  const std::size_t rem = e % pp;
  const std::uint32_t ky = static_cast<std::uint32_t>(rem / patch_size);
  const std::uint32_t kx = static_cast<std::uint32_t>(rem % patch_size);
  const std::uint32_t py = static_cast<std::uint32_t>(p / nx);
  const std::uint32_t px = static_cast<std::uint32_t>(p % nx);
  const std::size_t y = static_cast<std::size_t>(py) * patch_size + ky;
  const std::size_t x = static_cast<std::size_t>(px) * patch_size + kx;
  out_patches[idx] =
      pixels_chw[(c * height + y) * width + x];
}

__global__ void float_to_bf16_k(const float* __restrict__ src,
                                  std::uint16_t* __restrict__ dst,
                                  std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  std::uint32_t u = __float_as_uint(src[i]);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    u |= 0x00400000u;
  } else {
    u += 0x7FFFu + ((u >> 16) & 1u);
  }
  dst[i] = static_cast<std::uint16_t>(u >> 16);
}

__global__ void rope_2d_pixtral_k(float* __restrict__ x, std::uint32_t nx,
                                  std::uint32_t n_patches,
                                  std::uint32_t n_head,
                                  std::uint32_t head_dim, float rope_theta) {
  const std::uint32_t quarter = head_dim / 4;
  const std::uint32_t half = head_dim / 2;
  const std::uint32_t pairs_per_head = half;
  const std::size_t total_pairs =
      std::size_t{n_patches} * n_head * pairs_per_head;
  const std::size_t gid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= total_pairs)
    return;

  const std::uint32_t pair_in_head =
      static_cast<std::uint32_t>(gid % pairs_per_head);
  const std::size_t ph = gid / pairs_per_head;
  const std::uint32_t h = static_cast<std::uint32_t>(ph % n_head);
  const std::uint32_t p = static_cast<std::uint32_t>(ph / n_head);

  const std::uint32_t py = p / nx;
  const std::uint32_t px = p % nx;

  const bool is_width = pair_in_head >= quarter;
  const std::uint32_t i = is_width ? (pair_in_head - quarter) : pair_in_head;
  const float pos = static_cast<float>(is_width ? px : py);
  const float exp_num = is_width ? -(4.0F * i + 2.0F) : -(4.0F * i);
  const float angle = pos * powf(rope_theta, exp_num / head_dim);
  const float c = cosf(angle);
  const float s = sinf(angle);

  const std::size_t d0 =
      (std::size_t{p} * n_head + h) * head_dim +
      static_cast<std::size_t>(pair_in_head) * 2;
  const float x0 = x[d0];
  const float x1 = x[d0 + 1];
  x[d0] = x0 * c - x1 * s;
  x[d0 + 1] = x0 * s + x1 * c;
}

// Fast BF16 WMMA FlashAttention for head_dim == 128 (wave32, gfx1151).
// Adapted from deepseek41flash vision/encoder.hip (MIT), operating directly on
// [n_patches, n_head, 128] FP32 tensors.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

constexpr int kAttnHd = 128;
constexpr int kAttnWaves = 8;
constexpr int kAttnKeyTile = 32;

using Bf16x16 = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float x) {
  const std::uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
  }
  return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >>
                                    16);
}

__device__ __forceinline__ Bf16x16 load_bf16x16(const std::uint16_t* p) {
  union {
    Bf16x16 h;
    uint4 u[2];
  } val;
  val.u[0] = *reinterpret_cast<const uint4*>(p);
  val.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return val.h;
}

__device__ __forceinline__ Float8 wmma_bf16(Bf16x16 a, Bf16x16 b, Float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// Wave32 BF16 WMMA GEMM: Y[rows, out_dim] = X[rows, in_dim] * W[out_dim, in_dim]^T.
// Block tile: BM=128 (out_dim) x BN=128 (rows), BK=32 (in_dim), 8 waves (4x2).
__global__ __launch_bounds__(256) void gemm_bf16_wmma_k(
    const std::uint16_t* __restrict__ w, const std::uint16_t* __restrict__ x,
    float* __restrict__ out, int out_dim, int in_dim, int rows) {
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 32;
  constexpr int kPitch = kBK + 8;  // 40 uint16 = 80 bytes (avoids bank conflicts)
  constexpr int kWM = 4;
  constexpr int kWN = 2;
  constexpr int kWR = kBM / (kWM * 16);  // 2 row tiles per wave
  constexpr int kWC = kBN / (kWN * 16);  // 4 token tiles per wave

  constexpr int kOutStride = 32;
  __shared__ __align__(16) union {
    struct {
      std::uint16_t w[kBM][kPitch];
      std::uint16_t x[kBN][kPitch];
    } tiles;
    float scratch[8 * 16 * kOutStride];
  } lds;
  auto& s_w = lds.tiles.w;
  auto& s_x = lds.tiles.x;

  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int row_l = lane % 16;
  const int half = lane / 16;
  const int wave_m = wave / kWN;
  const int wave_n = wave % kWN;

  const int m0 = blockIdx.x * kBM;
  const int n0 = blockIdx.y * kBN;

  // 256 threads cooperatively load 128 rows x 32 bf16 (2 threads/row, 16 bf16 = 2 uint4).
  const int lr = tid / 2;        // 0..127
  const int lc = (tid % 2) * 16; // 0 or 16
  const int gm = m0 + lr;
  const int gn = n0 + lr;
  const bool w_live = gm < out_dim;
  const bool x_live = gn < rows;
  const std::uint16_t* wp =
      w + static_cast<std::size_t>(w_live ? gm : out_dim - 1) * in_dim + lc;
  const std::uint16_t* xp =
      x + static_cast<std::size_t>(x_live ? gn : rows - 1) * in_dim + lc;

  uint4 pref_w0, pref_w1, pref_x0, pref_x1;
  const auto fetch = [&](int k0) {
    if (w_live) {
      pref_w0 = *reinterpret_cast<const uint4*>(wp + k0);
      pref_w1 = *reinterpret_cast<const uint4*>(wp + k0 + 8);
    } else {
      pref_w0 = make_uint4(0u, 0u, 0u, 0u);
      pref_w1 = make_uint4(0u, 0u, 0u, 0u);
    }
    if (x_live) {
      pref_x0 = *reinterpret_cast<const uint4*>(xp + k0);
      pref_x1 = *reinterpret_cast<const uint4*>(xp + k0 + 8);
    } else {
      pref_x0 = make_uint4(0u, 0u, 0u, 0u);
      pref_x1 = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  Float8 acc[kWR][kWC];
#pragma unroll
  for (int i = 0; i < kWR; ++i) {
#pragma unroll
    for (int j = 0; j < kWC; ++j) {
      acc[i][j] = Float8{};
    }
  }

  fetch(0);
  for (int k0 = 0; k0 < in_dim; k0 += kBK) {
    *reinterpret_cast<uint4*>(&s_w[lr][lc]) = pref_w0;
    *reinterpret_cast<uint4*>(&s_w[lr][lc + 8]) = pref_w1;
    *reinterpret_cast<uint4*>(&s_x[lr][lc]) = pref_x0;
    *reinterpret_cast<uint4*>(&s_x[lr][lc + 8]) = pref_x1;
    __syncthreads();
    if (k0 + kBK < in_dim) {
      fetch(k0 + kBK);
    }

#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      Bf16x16 a_frag[kWR];
#pragma unroll
      for (int i = 0; i < kWR; ++i) {
        a_frag[i] = load_bf16x16(&s_w[(wave_m * kWR + i) * 16 + row_l][kk]);
      }
#pragma unroll
      for (int j = 0; j < kWC; ++j) {
        const Bf16x16 b_frag =
            load_bf16x16(&s_x[(wave_n * kWC + j) * 16 + row_l][kk]);
#pragma unroll
        for (int i = 0; i < kWR; ++i) {
          acc[i][j] = wmma_bf16(a_frag[i], b_frag, acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  // Transpose 16 tokens x 32 output rows per wave in LDS for coalesced float4 stores.
  float* tile_scratch = lds.scratch + wave * 16 * kOutStride;
#pragma unroll
  for (int j = 0; j < kWC; ++j) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      tile_scratch[row_l * kOutStride + 2 * e + half] = acc[0][j][e];
      tile_scratch[row_l * kOutStride + 16 + 2 * e + half] = acc[1][j][e];
    }
    __builtin_amdgcn_wave_barrier();
    const int r0 = m0 + wave_m * kWR * 16;
    const int t0 = n0 + (wave_n * kWC + j) * 16;
    const int tok_l = lane >> 1;
    const int row_off = (lane & 1) * 16;
    const int tok = t0 + tok_l;
    if (tok < rows) {
      const float4* src =
          reinterpret_cast<const float4*>(tile_scratch + tok_l * kOutStride + row_off);
      if (r0 + 32 <= out_dim) {
        float4* dst = reinterpret_cast<float4*>(
            out + static_cast<std::size_t>(tok) * out_dim + r0 + row_off);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          dst[q] = src[q];
        }
      } else {
        float* dst = out + static_cast<std::size_t>(tok) * out_dim + r0 + row_off;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          if (r0 + row_off + q < out_dim) {
            dst[q] = tile_scratch[tok_l * kOutStride + row_off + q];
          }
        }
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// Grid: (ceil_div(n_patches, 128), n_head), Block: 256 (8 wave32s, 16 Q/wave).
__global__ __launch_bounds__(32 * kAttnWaves) void bidirectional_mha_wmma_128_k(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out,
    std::uint32_t n_patches, std::uint32_t n_head, float scale_log2) {
  constexpr int kDimSteps = kAttnHd / 16;          // 8
  constexpr int kKeyBlocks = kAttnKeyTile / 16;    // 2
  constexpr int kPitchK = kAttnHd + 8;             // 136 bf16
  constexpr int kPitchV = kAttnKeyTile + 8;        // 40 bf16

  __shared__ __align__(16) std::uint16_t k_lds[kAttnKeyTile][kPitchK];
  __shared__ __align__(16) std::uint16_t v_lds[kAttnHd][kPitchV];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kWave;
  const std::uint32_t lane = tid % kWave;
  const std::uint32_t row = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t q0 = (blockIdx.x * kAttnWaves + wave) * 16;
  const std::size_t head_stride = std::size_t{n_head} * kAttnHd;

  Bf16x16 query[kDimSteps];
  const std::uint32_t q_tok = q0 + row;
  if (q_tok < n_patches) {
    const float* qp = q + std::size_t{q_tok} * head_stride + h * kAttnHd;
#pragma unroll
    for (int s = 0; s < kDimSteps; ++s) {
      union {
        Bf16x16 h;
        std::uint16_t u[16];
      } pack;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 fv =
            *reinterpret_cast<const float4*>(qp + s * 16 + e * 4);
        pack.u[e * 4 + 0] = f32_to_bf16_bits(fv.x);
        pack.u[e * 4 + 1] = f32_to_bf16_bits(fv.y);
        pack.u[e * 4 + 2] = f32_to_bf16_bits(fv.z);
        pack.u[e * 4 + 3] = f32_to_bf16_bits(fv.w);
      }
      query[s] = pack.h;
    }
  } else {
#pragma unroll
    for (int s = 0; s < kDimSteps; ++s) {
      query[s] = Bf16x16{};
    }
  }

  Float8 acc[kDimSteps] = {};
  float m = -INFINITY;
  float l = 0.0F;

  for (std::uint32_t key0 = 0; key0 < n_patches; key0 += kAttnKeyTile) {
    __syncthreads();
    for (std::uint32_t i = tid; i < kAttnKeyTile * (kAttnHd / 4);
         i += 32 * kAttnWaves) {
      const std::uint32_t r = i / (kAttnHd / 4);
      const std::uint32_t c = (i % (kAttnHd / 4)) * 4;
      const std::uint32_t ki = key0 + r;
      if (ki < n_patches) {
        const std::size_t off = std::size_t{ki} * head_stride + h * kAttnHd + c;
        const float4 kv = *reinterpret_cast<const float4*>(k + off);
        const float4 vv = *reinterpret_cast<const float4*>(v + off);
        const std::uint32_t k01 =
            static_cast<std::uint32_t>(f32_to_bf16_bits(kv.x)) |
            (static_cast<std::uint32_t>(f32_to_bf16_bits(kv.y)) << 16);
        const std::uint32_t k23 =
            static_cast<std::uint32_t>(f32_to_bf16_bits(kv.z)) |
            (static_cast<std::uint32_t>(f32_to_bf16_bits(kv.w)) << 16);
        *reinterpret_cast<uint2*>(&k_lds[r][c]) = make_uint2(k01, k23);
        v_lds[c + 0][r] = f32_to_bf16_bits(vv.x);
        v_lds[c + 1][r] = f32_to_bf16_bits(vv.y);
        v_lds[c + 2][r] = f32_to_bf16_bits(vv.z);
        v_lds[c + 3][r] = f32_to_bf16_bits(vv.w);
      } else {
        *reinterpret_cast<uint2*>(&k_lds[r][c]) = make_uint2(0u, 0u);
        v_lds[c + 0][r] = 0;
        v_lds[c + 1][r] = 0;
        v_lds[c + 2][r] = 0;
        v_lds[c + 3][r] = 0;
      }
    }
    __syncthreads();

    Float8 score[kKeyBlocks] = {};
#pragma unroll
    for (int b = 0; b < kKeyBlocks; ++b) {
#pragma unroll
      for (int s = 0; s < kDimSteps; ++s) {
        score[b] = wmma_bf16(load_bf16x16(&k_lds[b * 16 + row][s * 16]),
                             query[s], score[b]);
      }
    }

    float tile_max = -INFINITY;
#pragma unroll
    for (int b = 0; b < kKeyBlocks; ++b) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t ki = key0 + b * 16 + 2 * i + half;
        score[b][i] = (ki < n_patches) ? (score[b][i] * scale_log2) : -INFINITY;
        tile_max = fmaxf(tile_max, score[b][i]);
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32));
    const float next = fmaxf(m, tile_max);
    const float alpha = __builtin_isfinite(m) ? exp2f(m - next) : 0.0F;
    float sum = 0.0F;

#pragma unroll
    for (int b = 0; b < kKeyBlocks; ++b) {
      std::uint32_t mine[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float p0 = exp2f(score[b][2 * t] - next);
        const float p1 = exp2f(score[b][2 * t + 1] - next);
        sum += p0;
        sum += p1;
        mine[t] = static_cast<std::uint32_t>(f32_to_bf16_bits(p0)) |
                  (static_cast<std::uint32_t>(f32_to_bf16_bits(p1)) << 16);
      }
      union {
        Bf16x16 h;
        std::uint32_t u[8];
      } probs;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const std::uint32_t other = __builtin_amdgcn_permlanex16(
            mine[t], mine[t], 0x76543210u, 0xfedcba98u, false, false);
        const std::uint32_t even = (half == 0) ? mine[t] : other;
        const std::uint32_t odd = (half == 0) ? other : mine[t];
        probs.u[2 * t] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
        probs.u[2 * t + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
      }
#pragma unroll
      for (int c = 0; c < kDimSteps; ++c) {
        if (b == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[c][i] *= alpha;
          }
        }
        acc[c] = wmma_bf16(load_bf16x16(&v_lds[c * 16 + row][b * 16]), probs.h,
                           acc[c]);
      }
    }
    sum += __shfl_xor(sum, 16, 32);
    l = l * alpha + sum;
    m = next;
  }

  if (q_tok < n_patches) {
    const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
    float* op = out + std::size_t{q_tok} * head_stride + h * kAttnHd;
#pragma unroll
    for (int c = 0; c < kDimSteps; ++c) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        op[c * 16 + 2 * i + half] = acc[c][i] * inv_l;
      }
    }
  }
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

__global__ void bidirectional_mha_generic_k(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out,
    std::uint32_t n_patches, std::uint32_t n_head, std::uint32_t head_dim,
    float scale) {
  const std::uint32_t qr = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  if (qr >= n_patches)
    return;
  const std::size_t head_stride = std::size_t{n_head} * head_dim;
  const float* qp = q + std::size_t{qr} * head_stride + std::size_t{h} * head_dim;
  float* op = out + std::size_t{qr} * head_stride + std::size_t{h} * head_dim;

  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  __shared__ float red[32];

  float m_old = -INFINITY;
  float l_old = 0.0F;
  for (std::uint32_t d = tid; d < head_dim; d += blockDim.x) {
    op[d] = 0.0F;
  }

  for (std::uint32_t ki = 0; ki < n_patches; ++ki) {
    const float* kp =
        k + std::size_t{ki} * head_stride + std::size_t{h} * head_dim;
    const float* vp =
        v + std::size_t{ki} * head_stride + std::size_t{h} * head_dim;
    float s = 0.0F;
    for (std::uint32_t d = tid; d < head_dim; d += blockDim.x) {
      s = fmaf(qp[d], kp[d], s);
    }
    s = wave_sum(s);
    if (lane == 0)
      red[wave] = s;
    __syncthreads();
    float dot = 0.0F;
    const int n_waves = static_cast<int>(blockDim.x) / kWave;
    for (int w = 0; w < n_waves; ++w) {
      dot += red[w];
    }
    dot *= scale;
    const float m_new = fmaxf(m_old, dot);
    const float alpha = isfinite(m_old) ? expf(m_old - m_new) : 0.0F;
    const float wt = expf(dot - m_new);
    for (std::uint32_t d = tid; d < head_dim; d += blockDim.x) {
      op[d] = op[d] * alpha + wt * vp[d];
    }
    m_old = m_new;
    l_old = l_old * alpha + wt;
  }

  const float inv_l = 1.0F / l_old;
  for (std::uint32_t d = tid; d < head_dim; d += blockDim.x) {
    op[d] *= inv_l;
  }
}

__global__ void silu_mul_k(const float* __restrict__ gate,
                           const float* __restrict__ up, float* __restrict__ out,
                           std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float g = gate[i];
  const float sig = 1.0F / (1.0F + expf(-g));
  out[i] = (g * sig) * up[i];
}

__global__ void patch_merge_unfold_k(const float* __restrict__ in,
                                     float* __restrict__ out, std::uint32_t nx,
                                     std::uint32_t px, std::uint32_t py,
                                     std::uint32_t n_embd,
                                     std::uint32_t merge_size) {
  const std::size_t m2 = std::size_t{merge_size} * merge_size;
  const std::size_t row_dim = std::size_t{n_embd} * m2;
  const std::size_t total = std::size_t{py} * px * row_dim;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx / row_dim;
  const std::size_t rem = idx % row_dim;
  const std::uint32_t oy = static_cast<std::uint32_t>(p / px);
  const std::uint32_t ox = static_cast<std::uint32_t>(p % px);
  const std::uint32_t c = static_cast<std::uint32_t>(rem / m2);
  const std::uint32_t k_idx = static_cast<std::uint32_t>(rem % m2);
  const std::uint32_t kh = k_idx / merge_size;
  const std::uint32_t kw = k_idx % merge_size;

  const std::uint32_t iy = oy * merge_size + kh;
  const std::uint32_t ix = ox * merge_size + kw;
  out[idx] = in[(std::size_t{iy} * nx + ix) * n_embd + c];
}

__global__ void gelu_tanh_k(float* __restrict__ x, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  constexpr float kSqrt2OverPi = 0.7978845608028654F;
  constexpr float kCoeff = 0.044715F;
  const float v = x[i];
  x[i] = 0.5F * v * (1.0F + tanhf(kSqrt2OverPi * v * (1.0F + kCoeff * v * v)));
}

__global__ void insert_img_break_rows_k(const float* __restrict__ in,
                                        const float* __restrict__ img_break,
                                        float* __restrict__ out,
                                        std::uint32_t px, std::uint32_t py,
                                        std::uint32_t proj_dim) {
  const std::uint32_t out_tokens = px * py + (py > 0 ? py - 1 : 0);
  const std::size_t total = std::size_t{out_tokens} * proj_dim;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::uint32_t row = static_cast<std::uint32_t>(idx / proj_dim);
  const std::uint32_t col = static_cast<std::uint32_t>(idx % proj_dim);
  const std::uint32_t row_stride = px + 1;
  const std::uint32_t oy = row / row_stride;
  const std::uint32_t ox = row % row_stride;
  if (ox == px) {
    out[idx] = img_break[col];
  } else {
    out[idx] = in[(std::size_t{oy} * px + ox) * proj_dim + col];
  }
}

}  // namespace

void ExtractPatches(hipStream_t s, const float* pixels_chw, float* out_patches,
                    std::uint32_t width, std::uint32_t height,
                    std::uint32_t patch_size) {
  const std::uint32_t nx = width / patch_size;
  const std::uint32_t ny = height / patch_size;
  const std::size_t total =
      std::size_t{nx} * ny * 3 * patch_size * patch_size;
  if (total == 0)
    return;
  extract_patches_k<<<Grid1D(total), kThreads, 0, s>>>(
      pixels_chw, out_patches, width, height, nx, patch_size, total);
  Check(hipGetLastError(), "ExtractPatches");
}

void FloatToBf16(hipStream_t s, const float* src, std::uint16_t* dst,
                 std::size_t n) {
  if (n == 0)
    return;
  float_to_bf16_k<<<Grid1D(n), kThreads, 0, s>>>(src, dst, n);
  Check(hipGetLastError(), "FloatToBf16");
}

bool GemmBf16Wmma(hipStream_t s, const std::uint16_t* w_bf16,
                  const std::uint16_t* x_bf16, float* out_f32, int out_dim,
                  int in_dim, int rows) {
  if (out_dim <= 0 || in_dim <= 0 || rows <= 0 || (in_dim % 32) != 0 ||
      (out_dim % 16) != 0) {
    return false;
  }
  const dim3 grid((out_dim + 127) / 128, (rows + 127) / 128, 1);
  gemm_bf16_wmma_k<<<grid, 256, 0, s>>>(w_bf16, x_bf16, out_f32, out_dim,
                                        in_dim, rows);
  Check(hipGetLastError(), "GemmBf16Wmma");
  return true;
}

void Rope2dPixtral(hipStream_t s, float* x, std::uint32_t n_patches_x,
                   std::uint32_t n_patches_y, std::uint32_t n_head,
                   std::uint32_t head_dim, float rope_theta) {
  const std::uint32_t n_patches = n_patches_x * n_patches_y;
  const std::size_t total_pairs =
      std::size_t{n_patches} * n_head * (head_dim / 2);
  if (total_pairs == 0)
    return;
  rope_2d_pixtral_k<<<Grid1D(total_pairs), kThreads, 0, s>>>(
      x, n_patches_x, n_patches, n_head, head_dim, rope_theta);
  Check(hipGetLastError(), "Rope2dPixtral");
}

void BidirectionalMhaFlash(hipStream_t s, const float* q, const float* k,
                           const float* v, float* out, std::uint32_t n_patches,
                           std::uint32_t n_head, std::uint32_t head_dim) {
  if (n_patches == 0 || n_head == 0 || head_dim == 0)
    return;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  if (head_dim == kAttnHd) {
    constexpr float kLog2e = 1.44269504088896340736F;
    constexpr std::uint32_t kQPerBlock = kAttnWaves * 16;
    const dim3 grid((n_patches + kQPerBlock - 1) / kQPerBlock, n_head, 1);
    bidirectional_mha_wmma_128_k<<<grid, 32 * kAttnWaves, 0, s>>>(
        q, k, v, out, n_patches, n_head, scale * kLog2e);
  } else {
    const dim3 grid(n_patches, n_head, 1);
    bidirectional_mha_generic_k<<<grid, 128, 0, s>>>(q, k, v, out, n_patches,
                                                     n_head, head_dim, scale);
  }
  Check(hipGetLastError(), "BidirectionalMhaFlash");
}

void SiluMul(hipStream_t s, const float* gate, const float* up, float* out,
             std::size_t n) {
  if (n == 0)
    return;
  silu_mul_k<<<Grid1D(n), kThreads, 0, s>>>(gate, up, out, n);
  Check(hipGetLastError(), "SiluMul");
}

void PatchMergeUnfold(hipStream_t s, const float* in, float* out,
                      std::uint32_t n_patches_x, std::uint32_t n_patches_y,
                      std::uint32_t n_embd, std::uint32_t merge_size) {
  const std::uint32_t px = n_patches_x / merge_size;
  const std::uint32_t py = n_patches_y / merge_size;
  const std::size_t total =
      std::size_t{px} * py * n_embd * merge_size * merge_size;
  if (total == 0)
    return;
  patch_merge_unfold_k<<<Grid1D(total), kThreads, 0, s>>>(
      in, out, n_patches_x, px, py, n_embd, merge_size);
  Check(hipGetLastError(), "PatchMergeUnfold");
}

void GeluTanhInplace(hipStream_t s, float* x, std::size_t n) {
  if (n == 0)
    return;
  gelu_tanh_k<<<Grid1D(n), kThreads, 0, s>>>(x, n);
  Check(hipGetLastError(), "GeluTanhInplace");
}

void InsertImgBreakRows(hipStream_t s, const float* in, const float* img_break,
                        float* out, std::uint32_t p_x, std::uint32_t p_y,
                        std::uint32_t proj_dim) {
  const std::uint32_t out_tokens = p_x * p_y + (p_y > 0 ? p_y - 1 : 0);
  const std::size_t total = std::size_t{out_tokens} * proj_dim;
  if (total == 0)
    return;
  insert_img_break_rows_k<<<Grid1D(total), kThreads, 0, s>>>(in, img_break, out,
                                                             p_x, p_y, proj_dim);
  Check(hipGetLastError(), "InsertImgBreakRows");
}

}  // namespace gufo::models::nemochonk::hip
