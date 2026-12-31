#include <cmath>

#include "qwen35_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr int kBlockSize = 256;
constexpr int kAttnMaxSplits = 32;

__device__ __forceinline__ float BfToF32(std::uint16_t bits) {
  return __uint_as_float(static_cast<unsigned int>(bits) << 16U);
}

__device__ __forceinline__ std::uint16_t F32ToBf(float val) {
  unsigned int u = __float_as_uint(val);
  if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0) {
    return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
  }
  const unsigned int lsb = (u >> 16U) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16U);
}

__device__ __forceinline__ float SiluF(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float WarpReduceSum32(float v) {
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

__device__ __forceinline__ void UnpackUint4Bf16(const uint4 v, float out[8]) {
  out[0] = BfToF32(static_cast<std::uint16_t>(v.x & 0xFFFFU));
  out[1] = BfToF32(static_cast<std::uint16_t>(v.x >> 16U));
  out[2] = BfToF32(static_cast<std::uint16_t>(v.y & 0xFFFFU));
  out[3] = BfToF32(static_cast<std::uint16_t>(v.y >> 16U));
  out[4] = BfToF32(static_cast<std::uint16_t>(v.z & 0xFFFFU));
  out[5] = BfToF32(static_cast<std::uint16_t>(v.z >> 16U));
  out[6] = BfToF32(static_cast<std::uint16_t>(v.w & 0xFFFFU));
  out[7] = BfToF32(static_cast<std::uint16_t>(v.w >> 16U));
}

__device__ __forceinline__ uint4 PackUint4Bf16(const float in[8]) {
  uint4 out;
  out.x = static_cast<unsigned int>(F32ToBf(in[0])) |
          (static_cast<unsigned int>(F32ToBf(in[1])) << 16U);
  out.y = static_cast<unsigned int>(F32ToBf(in[2])) |
          (static_cast<unsigned int>(F32ToBf(in[3])) << 16U);
  out.z = static_cast<unsigned int>(F32ToBf(in[4])) |
          (static_cast<unsigned int>(F32ToBf(in[5])) << 16U);
  out.w = static_cast<unsigned int>(F32ToBf(in[6])) |
          (static_cast<unsigned int>(F32ToBf(in[7])) << 16U);
  return out;
}

template<bool kOutF32, int kWavesPerBlock>
__global__ void GemvBf16Kernel(const std::uint16_t* __restrict__ a,
                               const std::uint16_t* __restrict__ w,
                               void* __restrict__ c_out, int in_d, int out_d) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int row = blockIdx.x * kWavesPerBlock + wave;
  if (row >= out_d)
    return;

  const uint4* a4 = reinterpret_cast<const uint4*>(a);
  const uint4* w4 =
      reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(row) * in_d);
  const int vec_len = in_d >> 3;

  float acc = 0.0f;
  for (int i = lane; i < vec_len; i += 32) {
    const uint4 av = a4[i];
    const uint4 wv = w4[i];
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.x & 0xFFFFU)),
               BfToF32(static_cast<std::uint16_t>(wv.x & 0xFFFFU)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.x >> 16U)),
               BfToF32(static_cast<std::uint16_t>(wv.x >> 16U)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.y & 0xFFFFU)),
               BfToF32(static_cast<std::uint16_t>(wv.y & 0xFFFFU)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.y >> 16U)),
               BfToF32(static_cast<std::uint16_t>(wv.y >> 16U)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.z & 0xFFFFU)),
               BfToF32(static_cast<std::uint16_t>(wv.z & 0xFFFFU)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.z >> 16U)),
               BfToF32(static_cast<std::uint16_t>(wv.z >> 16U)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.w & 0xFFFFU)),
               BfToF32(static_cast<std::uint16_t>(wv.w & 0xFFFFU)), acc);
    acc = fmaf(BfToF32(static_cast<std::uint16_t>(av.w >> 16U)),
               BfToF32(static_cast<std::uint16_t>(wv.w >> 16U)), acc);
  }
  acc = WarpReduceSum32(acc);
  if (lane == 0) {
    if constexpr (kOutF32) {
      static_cast<float*>(c_out)[row] = acc;
    } else {
      static_cast<std::uint16_t*>(c_out)[row] = F32ToBf(acc);
    }
  }
}

int GridFor(std::size_t n) {
  return static_cast<int>((n + kBlockSize - 1) / kBlockSize);
}

__global__ void EmbedLookupBf16Kernel(const std::uint16_t* __restrict__ table,
                                      const std::int32_t* __restrict__ ids,
                                      std::uint16_t* __restrict__ out, int seq,
                                      int hidden) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(seq) * hidden;
  if (idx >= total)
    return;
  const int tok = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx - static_cast<std::size_t>(tok) * hidden);
  const std::int32_t id = ids[tok];
  out[idx] =
      table[static_cast<std::size_t>(id) * static_cast<std::size_t>(hidden) +
            c];
}

__global__ void EmbedLookupSingleBf16Kernel(
    const std::uint16_t* __restrict__ table, std::int32_t token_id,
    std::uint16_t* __restrict__ out, int hidden) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden)
    return;
  out[c] = table[static_cast<std::size_t>(token_id) *
                     static_cast<std::size_t>(hidden) +
                 c];
}

__global__ void RmsNormBf16Kernel(const std::uint16_t* __restrict__ x,
                                  const std::uint16_t* __restrict__ weight,
                                  std::uint16_t* __restrict__ out, int rows,
                                  int hidden, float eps) {
  __shared__ float sh_wave[8];
  const int r = blockIdx.x;
  if (r >= rows)
    return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const std::uint16_t* row_x = x + static_cast<std::size_t>(r) * hidden;
  std::uint16_t* row_o = out + static_cast<std::size_t>(r) * hidden;

  float sq = 0.0f;
  for (int c = tid; c < hidden; c += kBlockSize) {
    const float v = BfToF32(row_x[c]);
    sq = fmaf(v, v, sq);
  }
  sq = WarpReduceSum32(sq);
  if (lane == 0)
    sh_wave[wave] = sq;
  __syncthreads();
  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    total_sq += sh_wave[w];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
  for (int c = tid; c < hidden; c += kBlockSize) {
    const float v = BfToF32(row_x[c]) * inv_rms;
    const float w = 1.0f + BfToF32(weight[c]);
    row_o[c] = F32ToBf(v * w);
  }
}

__global__ void AddBf16Kernel(const std::uint16_t* __restrict__ a,
                              const std::uint16_t* __restrict__ b,
                              std::uint16_t* __restrict__ out, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = F32ToBf(BfToF32(a[idx]) + BfToF32(b[idx]));
}

__global__ void ReverseSeqBf16Kernel(const std::uint16_t* __restrict__ in,
                                     std::uint16_t* __restrict__ out, int seq,
                                     int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(seq) * dim;
  if (idx >= total)
    return;
  const int s = static_cast<int>(idx / dim);
  const int d = static_cast<int>(idx - static_cast<std::size_t>(s) * dim);
  out[idx] =
      in[static_cast<std::size_t>(seq - 1 - s) * static_cast<std::size_t>(dim) +
         d];
}

__global__ void SplitQGateNormRopeBf16Kernel(
    const std::uint16_t* __restrict__ q_proj,
    const std::uint16_t* __restrict__ qnorm_w,
    std::uint16_t* __restrict__ q_out, std::uint16_t* __restrict__ gate_out,
    int seq, int n_q_heads, int head_dim, int rotary_dim, float rope_theta,
    int pos_offset, float eps) {
  __shared__ float sh_vec[256];
  __shared__ float sh_wave[8];
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // head_dim <= 256
  if (tok >= seq || h >= n_q_heads || d >= head_dim)
    return;

  const std::size_t qproj_base =
      (static_cast<std::size_t>(tok) * n_q_heads + h) * (2 * head_dim);
  const float q_raw = BfToF32(q_proj[qproj_base + d]);
  gate_out[(static_cast<std::size_t>(tok) * n_q_heads + h) * head_dim + d] =
      q_proj[qproj_base + head_dim + d];

  const int n_waves = (head_dim + 31) >> 5;
  const float wsum = WarpReduceSum32(q_raw * q_raw);
  if ((d & 31) == 0)
    sh_wave[d >> 5] = wsum;
  __syncthreads();
  float total_sq = 0.0f;
  for (int w = 0; w < n_waves; ++w)
    total_sq += sh_wave[w];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
  sh_vec[d] = (q_raw * inv_rms) * (1.0f + BfToF32(qnorm_w[d]));
  __syncthreads();

  float val = sh_vec[d];
  if (d < rotary_dim) {
    const int half = rotary_dim / 2;
    const int pair_d = (d < half) ? (d + half) : (d - half);
    const int j = (d < half) ? d : (d - half);
    const float inv_freq =
        1.0f / powf(rope_theta, static_cast<float>(2 * j) / rotary_dim);
    const float theta = static_cast<float>(pos_offset + tok) * inv_freq;
    float s, c;
    __sincosf(theta, &s, &c);
    // Match Qwen3_5TextRotaryEmbedding rounding cos/sin to BF16.
    const float cosv = BfToF32(F32ToBf(c));
    const float sinv = BfToF32(F32ToBf(s));
    const float rot_other = (d < half) ? (-sh_vec[pair_d]) : sh_vec[pair_d];
    val = sh_vec[d] * cosv + rot_other * sinv;
  }
  q_out[(static_cast<std::size_t>(tok) * n_q_heads + h) * head_dim + d] =
      F32ToBf(val);
}

__global__ void KNormRopeBf16Kernel(const std::uint16_t* __restrict__ k_in,
                                    const std::uint16_t* __restrict__ knorm_w,
                                    std::uint16_t* __restrict__ k_out, int seq,
                                    int n_kv_heads, int head_dim,
                                    int rotary_dim, float rope_theta,
                                    int pos_offset, float eps) {
  __shared__ float sh_vec[256];
  __shared__ float sh_wave[8];
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (tok >= seq || h >= n_kv_heads || d >= head_dim)
    return;

  const std::size_t idx =
      (static_cast<std::size_t>(tok) * n_kv_heads + h) * head_dim + d;
  const float k_raw = BfToF32(k_in[idx]);
  const int n_waves = (head_dim + 31) >> 5;
  const float wsum = WarpReduceSum32(k_raw * k_raw);
  if ((d & 31) == 0)
    sh_wave[d >> 5] = wsum;
  __syncthreads();
  float total_sq = 0.0f;
  for (int w = 0; w < n_waves; ++w)
    total_sq += sh_wave[w];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
  sh_vec[d] = (k_raw * inv_rms) * (1.0f + BfToF32(knorm_w[d]));
  __syncthreads();

  float val = sh_vec[d];
  if (d < rotary_dim) {
    const int half = rotary_dim / 2;
    const int pair_d = (d < half) ? (d + half) : (d - half);
    const int j = (d < half) ? d : (d - half);
    const float inv_freq =
        1.0f / powf(rope_theta, static_cast<float>(2 * j) / rotary_dim);
    const float theta = static_cast<float>(pos_offset + tok) * inv_freq;
    float s, c;
    __sincosf(theta, &s, &c);
    const float cosv = BfToF32(F32ToBf(c));
    const float sinv = BfToF32(F32ToBf(s));
    const float rot_other = (d < half) ? (-sh_vec[pair_d]) : sh_vec[pair_d];
    val = sh_vec[d] * cosv + rot_other * sinv;
  }
  k_out[idx] = F32ToBf(val);
}

__global__ void CopyKvCacheBf16Kernel(const std::uint16_t* __restrict__ k,
                                      const std::uint16_t* __restrict__ v,
                                      std::uint16_t* __restrict__ k_cache,
                                      std::uint16_t* __restrict__ v_cache,
                                      int seq, int past_len, int kv_stride) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(seq) * kv_stride;
  if (idx >= total)
    return;
  const std::size_t dst_off =
      static_cast<std::size_t>(past_len) * kv_stride + idx;
  k_cache[dst_off] = k[idx];
  v_cache[dst_off] = v[idx];
}

// Zero-barrier wave32 attention for head_dim == 256 (each lane owns 8 dims via
// 128-bit uint4 loads). Used for DiT bidirectional attention, LM prefill, and
// short LM decode (limit <= 128).
__global__ void FullAttentionGatedWave32D256Kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const std::uint16_t* __restrict__ gate,
    std::uint16_t* __restrict__ out, int q_len, int kv_len, int q_offset,
    int n_q_heads, int n_kv_heads, bool is_causal) {
  const int qi = blockIdx.x;
  const int qh = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31
  if (qi >= q_len || qh >= n_q_heads)
    return;

  const int gqa = n_q_heads / n_kv_heads;
  const int kvh = qh / gqa;
  constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
  const std::size_t q_base =
      (static_cast<std::size_t>(qi) * n_q_heads + qh) * 256U;
  const uint4 qv = reinterpret_cast<const uint4*>(q + q_base)[lane];
  float q_reg[8];
  UnpackUint4Bf16(qv, q_reg);
#pragma unroll
  for (int m = 0; m < 8; ++m)
    q_reg[m] *= kScale;

  int limit = kv_len;
  if (is_causal) {
    const int causal_end = q_offset + qi + 1;
    if (causal_end < limit)
      limit = causal_end;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int ki = 0; ki < limit; ++ki) {
    const std::size_t kv_base =
        (static_cast<std::size_t>(ki) * n_kv_heads + kvh) * 256U;
    float k_reg[8];
    UnpackUint4Bf16(reinterpret_cast<const uint4*>(k + kv_base)[lane], k_reg);
    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m)
      dot = fmaf(q_reg[m], k_reg[m], dot);
    const float score = WarpReduceSum32(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = (ki == 0) ? 0.0f : __expf(m_max - m_new);
    const float beta = __expf(score - m_new);
    m_max = m_new;
    l_sum = fmaf(l_sum, alpha, beta);

    float v_reg[8];
    UnpackUint4Bf16(reinterpret_cast<const uint4*>(v + kv_base)[lane], v_reg);
#pragma unroll
    for (int m = 0; m < 8; ++m)
      acc[m] = fmaf(acc[m], alpha, beta * v_reg[m]);
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 1.0f;
  float g_reg[8];
  UnpackUint4Bf16(reinterpret_cast<const uint4*>(gate + q_base)[lane], g_reg);
  float res[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float g = 1.0f / (1.0f + __expf(-g_reg[m]));
    res[m] = (acc[m] * inv_l) * g;
  }
  reinterpret_cast<uint4*>(out + q_base)[lane] = PackUint4Bf16(res);
}

// Split-KV FlashDecoding phase 1 for q_len == 1, head_dim == 256.
// Layout of split_scratch per (qh, sp): [256 acc floats, m_max, l_sum].
__global__ void FullAttentionSplitKvD256Kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, float* __restrict__ split_scratch,
    int limit, int n_splits, int n_q_heads, int n_kv_heads) {
  const int sp = blockIdx.x;
  const int qh = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31
  if (sp >= n_splits || qh >= n_q_heads)
    return;

  const int chunk = (limit + n_splits - 1) / n_splits;
  const int k_beg = sp * chunk;
  const int k_end = (k_beg + chunk < limit) ? (k_beg + chunk) : limit;
  const std::size_t slot =
      static_cast<std::size_t>(qh * n_splits + sp) * 258U;
  if (k_beg >= k_end) {
    if (lane == 0) {
      split_scratch[slot + 256U] = -1e30f;
      split_scratch[slot + 257U] = 0.0f;
    }
    return;
  }

  const int gqa = n_q_heads / n_kv_heads;
  const int kvh = qh / gqa;
  constexpr float kScale = 0.0625f;
  const std::size_t q_base = static_cast<std::size_t>(qh) * 256U;
  float q_reg[8];
  UnpackUint4Bf16(reinterpret_cast<const uint4*>(q + q_base)[lane], q_reg);
#pragma unroll
  for (int m = 0; m < 8; ++m)
    q_reg[m] *= kScale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int ki = k_beg; ki < k_end; ++ki) {
    const std::size_t kv_base =
        (static_cast<std::size_t>(ki) * n_kv_heads + kvh) * 256U;
    float k_reg[8];
    UnpackUint4Bf16(reinterpret_cast<const uint4*>(k + kv_base)[lane], k_reg);
    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m)
      dot = fmaf(q_reg[m], k_reg[m], dot);
    const float score = WarpReduceSum32(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = (ki == k_beg) ? 0.0f : __expf(m_max - m_new);
    const float beta = __expf(score - m_new);
    m_max = m_new;
    l_sum = fmaf(l_sum, alpha, beta);

    float v_reg[8];
    UnpackUint4Bf16(reinterpret_cast<const uint4*>(v + kv_base)[lane], v_reg);
#pragma unroll
    for (int m = 0; m < 8; ++m)
      acc[m] = fmaf(acc[m], alpha, beta * v_reg[m]);
  }

  float4 a0{acc[0], acc[1], acc[2], acc[3]};
  float4 a1{acc[4], acc[5], acc[6], acc[7]};
  float4* dst4 = reinterpret_cast<float4*>(split_scratch + slot);
  dst4[lane * 2] = a0;
  dst4[lane * 2 + 1] = a1;
  if (lane == 0) {
    split_scratch[slot + 256U] = m_max;
    split_scratch[slot + 257U] = l_sum;
  }
}

__global__ void FullAttentionSplitReduceD256Kernel(
    const float* __restrict__ split_scratch,
    const std::uint16_t* __restrict__ gate, std::uint16_t* __restrict__ out,
    int n_splits, int n_q_heads) {
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31
  if (qh >= n_q_heads)
    return;

  float m_global = -1e30f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const std::size_t slot =
        static_cast<std::size_t>(qh * n_splits + sp) * 258U;
    if (split_scratch[slot + 257U] > 0.0f) {
      m_global = fmaxf(m_global, split_scratch[slot + 256U]);
    }
  }

  float total_l = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int sp = 0; sp < n_splits; ++sp) {
    const std::size_t slot =
        static_cast<std::size_t>(qh * n_splits + sp) * 258U;
    const float l_sp = split_scratch[slot + 257U];
    if (l_sp <= 0.0f)
      continue;
    const float w = __expf(split_scratch[slot + 256U] - m_global);
    total_l = fmaf(l_sp, w, total_l);
    const float4* src4 = reinterpret_cast<const float4*>(split_scratch + slot);
    const float4 a0 = src4[lane * 2];
    const float4 a1 = src4[lane * 2 + 1];
    acc[0] = fmaf(a0.x, w, acc[0]);
    acc[1] = fmaf(a0.y, w, acc[1]);
    acc[2] = fmaf(a0.z, w, acc[2]);
    acc[3] = fmaf(a0.w, w, acc[3]);
    acc[4] = fmaf(a1.x, w, acc[4]);
    acc[5] = fmaf(a1.y, w, acc[5]);
    acc[6] = fmaf(a1.z, w, acc[6]);
    acc[7] = fmaf(a1.w, w, acc[7]);
  }

  const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 1.0f;
  const std::size_t q_base = static_cast<std::size_t>(qh) * 256U;
  float g_reg[8];
  UnpackUint4Bf16(reinterpret_cast<const uint4*>(gate + q_base)[lane], g_reg);
  float res[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float g = 1.0f / (1.0f + __expf(-g_reg[m]));
    res[m] = (acc[m] * inv_l) * g;
  }
  reinterpret_cast<uint4*>(out + q_base)[lane] = PackUint4Bf16(res);
}

__global__ void FullAttentionGatedBf16Kernel(
    const std::uint16_t* __restrict__ q, const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v, const std::uint16_t* __restrict__ gate,
    std::uint16_t* __restrict__ out, int q_len, int kv_len, int q_offset,
    int n_q_heads, int n_kv_heads, int head_dim, bool is_causal) {
  __shared__ float sh_dot[256];
  __shared__ float sh_scalar[2];  // [alpha_prev_scale, beta_weight]
  const int qi = blockIdx.x;
  const int qh = blockIdx.y;
  const int d = threadIdx.x;
  if (qi >= q_len || qh >= n_q_heads || d >= head_dim)
    return;

  const int gqa = n_q_heads / n_kv_heads;
  const int kvh = qh / gqa;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_off =
      (static_cast<std::size_t>(qi) * n_q_heads + qh) * head_dim + d;
  const float q_reg = BfToF32(q[q_off]) * scale;

  int limit = kv_len;
  if (is_causal) {
    const int causal_end = q_offset + qi + 1;
    if (causal_end < limit)
      limit = causal_end;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc_d = 0.0f;

  for (int ki = 0; ki < limit; ++ki) {
    const std::size_t kv_off =
        (static_cast<std::size_t>(ki) * n_kv_heads + kvh) * head_dim + d;
    sh_dot[d] = q_reg * BfToF32(k[kv_off]);
    __syncthreads();
    for (int s = head_dim / 2; s > 0; s >>= 1) {
      if (d < s)
        sh_dot[d] += sh_dot[d + s];
      __syncthreads();
    }
    if (d == 0) {
      const float score = sh_dot[0];
      const float m_new = fmaxf(m_max, score);
      const float alpha = (ki == 0) ? 0.0f : __expf(m_max - m_new);
      const float beta = __expf(score - m_new);
      m_max = m_new;
      l_sum = l_sum * alpha + beta;
      sh_scalar[0] = alpha;
      sh_scalar[1] = beta;
    }
    __syncthreads();
    acc_d = acc_d * sh_scalar[0] + sh_scalar[1] * BfToF32(v[kv_off]);
  }
  // Ensure every wave reads the final iteration's sh_scalar[0] before d==0
  // writes final_l.
  __syncthreads();

  const float final_l = (d == 0) ? (l_sum > 0.0f ? l_sum : 1.0f) : 1.0f;
  if (d == 0)
    sh_scalar[0] = final_l;
  __syncthreads();
  const float res = acc_d / sh_scalar[0];
  const float g = 1.0f / (1.0f + __expf(-BfToF32(gate[q_off])));
  out[q_off] = F32ToBf(res * g);
}

__global__ void CausalConv1dSiluBf16Kernel(
    const std::uint16_t* __restrict__ qkv_in,
    const std::uint16_t* __restrict__ conv_w,
    std::uint16_t* __restrict__ qkv_out,
    const std::uint16_t* __restrict__ conv_state_prev, bool has_prev, int seq,
    int conv_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(seq) * conv_dim;
  if (idx >= total)
    return;
  const int t = static_cast<int>(idx / conv_dim);
  const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * conv_dim);

  const std::uint16_t* w = conv_w + static_cast<std::size_t>(c) * 4;
  float sum = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const int src_t = t - (3 - k);
    float x_val = 0.0f;
    if (src_t >= 0) {
      x_val = BfToF32(qkv_in[static_cast<std::size_t>(src_t) * conv_dim + c]);
    } else if (has_prev && conv_state_prev != nullptr) {
      const int st_idx = 3 + src_t;  // in {0, 1, 2}
      x_val = BfToF32(
          conv_state_prev[static_cast<std::size_t>(st_idx) * conv_dim + c]);
    }
    sum += x_val * BfToF32(w[k]);
  }
  qkv_out[idx] = F32ToBf(SiluF(sum));
}

__global__ void UpdateConvStateBf16Kernel(
    const std::uint16_t* __restrict__ qkv_in,
    std::uint16_t* __restrict__ conv_state, bool has_prev, int seq,
    int conv_dim) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim)
    return;
  std::uint16_t next[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) {
    const int src_t = seq - 3 + k;
    if (src_t >= 0) {
      next[k] = qkv_in[static_cast<std::size_t>(src_t) * conv_dim + c];
    } else if (has_prev) {
      next[k] = conv_state[static_cast<std::size_t>(3 + src_t) * conv_dim + c];
    }
  }
  conv_state[c] = next[0];
  conv_state[conv_dim + c] = next[1];
  conv_state[2 * conv_dim + c] = next[2];
}

__global__ void GatedDeltaNetRecurrenceKernel(
    const std::uint16_t* __restrict__ qkv_silu, const float* __restrict__ a_f32,
    const float* __restrict__ b_f32, const std::uint16_t* __restrict__ a_log,
    const std::uint16_t* __restrict__ dt_bias, float* __restrict__ state_global,
    bool has_prev, float* __restrict__ core_f32, int seq, int num_heads,
    int head_dim) {
  // Grid: (num_heads=16, head_dim/8=16), Block: 128 threads (= 4 wave32s).
  // Wave32 shuffle reductions cut barriers per timestep from 30 down to 6.
  __shared__ float sh_v[8];
  __shared__ float sh_wave_q[4];
  __shared__ float sh_wave_k[4];
  __shared__ float sh_mat[8][4];

  const int h = blockIdx.x;
  const int v_base = blockIdx.y * 8;
  const int k = threadIdx.x;
  if (h >= num_heads || v_base >= head_dim || k >= head_dim)
    return;

  const int lane = k & 31;
  const int wave = k >> 5;

  float s_row[8];
  const std::size_t state_base =
      (static_cast<std::size_t>(h) * head_dim + k) * head_dim + v_base;
  if (has_prev && state_global != nullptr) {
    const float4* sp4 = reinterpret_cast<const float4*>(state_global + state_base);
    const float4 s0 = sp4[0];
    const float4 s1 = sp4[1];
    s_row[0] = s0.x;
    s_row[1] = s0.y;
    s_row[2] = s0.z;
    s_row[3] = s0.w;
    s_row[4] = s1.x;
    s_row[5] = s1.y;
    s_row[6] = s1.z;
    s_row[7] = s1.w;
  } else {
#pragma unroll
    for (int vj = 0; vj < 8; ++vj)
      s_row[vj] = 0.0f;
  }

  const int conv_dim = num_heads * head_dim * 3;
  const float a_log_val = __expf(BfToF32(a_log[h]));
  const float dt_b = BfToF32(dt_bias[h]);
  const float q_scale = rsqrtf(static_cast<float>(head_dim));

  for (int t = 0; t < seq; ++t) {
    const std::size_t row_off = static_cast<std::size_t>(t) * conv_dim;
    const float qv = BfToF32(qkv_silu[row_off + h * head_dim + k]);
    const float kv =
        BfToF32(qkv_silu[row_off + num_heads * head_dim + h * head_dim + k]);

    const float q_wsq = WarpReduceSum32(qv * qv);
    const float k_wsq = WarpReduceSum32(kv * kv);
    if (lane == 0) {
      sh_wave_q[wave] = q_wsq;
      sh_wave_k[wave] = k_wsq;
    }
    if (k < 8) {
      sh_v[k] = BfToF32(qkv_silu[row_off + 2 * num_heads * head_dim +
                                 h * head_dim + v_base + k]);
    }
    __syncthreads();

    const float q_sq =
        sh_wave_q[0] + sh_wave_q[1] + sh_wave_q[2] + sh_wave_q[3];
    const float k_sq =
        sh_wave_k[0] + sh_wave_k[1] + sh_wave_k[2] + sh_wave_k[3];
    const float q_norm = qv * rsqrtf(q_sq + 1e-6f) * q_scale;
    const float k_norm = kv * rsqrtf(k_sq + 1e-6f);

    const float a_in = a_f32[t * num_heads + h] + dt_b;
    const float sp = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
    const float decay = __expf(-a_log_val * sp);
    const float beta = 1.0f / (1.0f + __expf(-b_f32[t * num_heads + h]));

#pragma unroll
    for (int vj = 0; vj < 8; ++vj) {
      s_row[vj] *= decay;
      const float wsum = WarpReduceSum32(s_row[vj] * k_norm);
      if (lane == 0)
        sh_mat[vj][wave] = wsum;
    }
    __syncthreads();

    float mat_sum[8];
#pragma unroll
    for (int vj = 0; vj < 8; ++vj) {
      mat_sum[vj] =
          sh_mat[vj][0] + sh_mat[vj][1] + sh_mat[vj][2] + sh_mat[vj][3];
    }
    __syncthreads();

#pragma unroll
    for (int vj = 0; vj < 8; ++vj) {
      const float delta = (sh_v[vj] - mat_sum[vj]) * beta;
      s_row[vj] = fmaf(k_norm, delta, s_row[vj]);
      const float wsum = WarpReduceSum32(s_row[vj] * q_norm);
      if (lane == 0)
        sh_mat[vj][wave] = wsum;
    }
    __syncthreads();

    if (k < 8) {
      core_f32[(static_cast<std::size_t>(t) * num_heads + h) * head_dim +
               v_base + k] =
          sh_mat[k][0] + sh_mat[k][1] + sh_mat[k][2] + sh_mat[k][3];
    }
    __syncthreads();
  }

  if (state_global != nullptr) {
    float4* dp4 = reinterpret_cast<float4*>(state_global + state_base);
    dp4[0] = float4{s_row[0], s_row[1], s_row[2], s_row[3]};
    dp4[1] = float4{s_row[4], s_row[5], s_row[6], s_row[7]};
  }
}

__global__ void RmsNormGatedSiLuBf16Kernel(const float* __restrict__ core_f32,
                                           const std::uint16_t* __restrict__ z,
                                           const std::uint16_t* __restrict__ w,
                                           std::uint16_t* __restrict__ out,
                                           int rows, int head_dim, float eps) {
  __shared__ float sh_wave[4];
  const int r = blockIdx.x;
  const int d = threadIdx.x;
  if (r >= rows || d >= head_dim)
    return;
  const std::size_t idx = static_cast<std::size_t>(r) * head_dim + d;
  const float x = core_f32[idx];
  const float wsum = WarpReduceSum32(x * x);
  if ((d & 31) == 0)
    sh_wave[d >> 5] = wsum;
  __syncthreads();
  const int n_waves = (head_dim + 31) >> 5;
  float total_sq = 0.0f;
  for (int wi = 0; wi < n_waves; ++wi)
    total_sq += sh_wave[wi];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
  // Qwen3_5RMSNormGated uses w * norm(x).to(bf16) * silu(gate) without +1.
  const float norm_x = BfToF32(F32ToBf(x * inv_rms)) * BfToF32(w[d]);
  const float g = SiluF(BfToF32(z[idx]));
  out[idx] = F32ToBf(norm_x * g);
}

__global__ void SwigluBf16Kernel(const std::uint16_t* __restrict__ gate,
                                 const std::uint16_t* __restrict__ up,
                                 std::uint16_t* __restrict__ out,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = F32ToBf(SiluF(BfToF32(gate[idx])) * BfToF32(up[idx]));
}

__global__ void RefinerCrossAttnAddBf16Kernel(
    const std::uint16_t* __restrict__ q_audio,
    const std::uint16_t* __restrict__ ref_key,
    const std::uint16_t* __restrict__ ref_value, float ref_scale,
    std::uint16_t* __restrict__ mixed_audio, int audio_len, int n_heads,
    int head_dim, int n_ref_tokens, int q_stride) {
  __shared__ float sh_dot[256];
  __shared__ float sh_w[64];
  const int ai = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (ai >= audio_len || h >= n_heads || d >= head_dim)
    return;

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_off =
      static_cast<std::size_t>(ai) * q_stride + h * head_dim + d;
  const float qv = BfToF32(q_audio[q_off]) * scale;
  const int hidden = n_heads * head_dim;

  for (int r = 0; r < n_ref_tokens; ++r) {
    sh_dot[d] =
        qv *
        BfToF32(
            ref_key[static_cast<std::size_t>(r) * hidden + h * head_dim + d]);
    __syncthreads();
    for (int s = head_dim / 2; s > 0; s >>= 1) {
      if (d < s)
        sh_dot[d] += sh_dot[d + s];
      __syncthreads();
    }
    if (d == 0)
      sh_w[r] = sh_dot[0];
    __syncthreads();
  }

  if (d == 0) {
    float mx = -1e30f;
    for (int r = 0; r < n_ref_tokens; ++r)
      mx = fmaxf(mx, sh_w[r]);
    float sm = 0.0f;
    for (int r = 0; r < n_ref_tokens; ++r) {
      sh_w[r] = __expf(sh_w[r] - mx);
      sm += sh_w[r];
    }
    const float inv_s = 1.0f / sm;
    for (int r = 0; r < n_ref_tokens; ++r)
      sh_w[r] *= inv_s;
  }
  __syncthreads();

  float upd = 0.0f;
  for (int r = 0; r < n_ref_tokens; ++r) {
    upd +=
        sh_w[r] *
        BfToF32(
            ref_value[static_cast<std::size_t>(r) * hidden + h * head_dim + d]);
  }
  const std::size_t mix_off =
      static_cast<std::size_t>(ai) * hidden + h * head_dim + d;
  const float cur = BfToF32(mixed_audio[mix_off]);
  const float delta = BfToF32(F32ToBf(ref_scale * upd));
  mixed_audio[mix_off] = F32ToBf(cur + delta);
}

__global__ void LoopOrthoInjectBf16Kernel(
    const std::uint16_t* __restrict__ state,
    const std::uint16_t* __restrict__ decay,
    const std::uint16_t* __restrict__ write_proj,
    const std::uint16_t* __restrict__ scale,
    std::uint16_t* __restrict__ write_out,
    std::uint16_t* __restrict__ hidden_out, int seq, int hidden,
    bool compute_write, float ortho_eps) {
  __shared__ float sh_dot[8];
  __shared__ float sh_norm[8];
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  if (tok >= seq)
    return;

  float partial_dot = 0.0f;
  float partial_sq = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * hidden;

  for (int c = tid; c < hidden; c += kBlockSize) {
    float w = BfToF32(write_proj[base + c]);
    if (compute_write) {
      w = BfToF32(F32ToBf(w * BfToF32(scale[c])));
      write_out[base + c] = F32ToBf(w);
    }
    const float ret =
        BfToF32(F32ToBf(BfToF32(state[base + c]) * BfToF32(decay[c])));
    partial_dot = fmaf(ret, w, partial_dot);
    partial_sq = fmaf(w, w, partial_sq);
  }
  partial_dot = WarpReduceSum32(partial_dot);
  partial_sq = WarpReduceSum32(partial_sq);
  if ((tid & 31) == 0) {
    sh_dot[tid >> 5] = partial_dot;
    sh_norm[tid >> 5] = partial_sq;
  }
  __syncthreads();
  float tot_dot = 0.0f;
  float tot_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    tot_dot += sh_dot[w];
    tot_sq += sh_norm[w];
  }
  const float coeff = tot_dot / (tot_sq + ortho_eps);

  for (int c = tid; c < hidden; c += kBlockSize) {
    const float w = compute_write ? BfToF32(write_out[base + c])
                                  : BfToF32(write_proj[base + c]);
    const float ret =
        BfToF32(F32ToBf(BfToF32(state[base + c]) * BfToF32(decay[c])));
    const float clean_ret = BfToF32(F32ToBf(ret - coeff * w));
    hidden_out[base + c] = F32ToBf(clean_ret + w);
  }
}

}  // namespace

void LaunchEmbedLookupBf16(const std::uint16_t* d_table,
                           const std::int32_t* d_ids, std::uint16_t* d_out,
                           int seq, int hidden, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(seq) * hidden;
  if (n == 0)
    return;
  hipLaunchKernelGGL(EmbedLookupBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_table, d_ids, d_out, seq, hidden);
}

void LaunchEmbedLookupSingleBf16(const std::uint16_t* d_table,
                                 std::int32_t token_id, std::uint16_t* d_out,
                                 int hidden, hipStream_t stream) {
  if (hidden <= 0)
    return;
  hipLaunchKernelGGL(EmbedLookupSingleBf16Kernel, dim3(GridFor(hidden)),
                     dim3(kBlockSize), 0, stream, d_table, token_id, d_out,
                     hidden);
}

void LaunchRmsNormBf16(const std::uint16_t* d_x, const std::uint16_t* d_weight,
                       std::uint16_t* d_out, int rows, int hidden, float eps,
                       hipStream_t stream) {
  if (rows <= 0)
    return;
  hipLaunchKernelGGL(RmsNormBf16Kernel, dim3(rows), dim3(kBlockSize), 0, stream,
                     d_x, d_weight, d_out, rows, hidden, eps);
}

void LaunchAddBf16(const std::uint16_t* d_a, const std::uint16_t* d_b,
                   std::uint16_t* d_out, std::size_t n, hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(AddBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_a, d_b, d_out, n);
}

void LaunchReverseSeqBf16(const std::uint16_t* d_in, std::uint16_t* d_out,
                          int seq, int dim, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(seq) * dim;
  if (n == 0)
    return;
  hipLaunchKernelGGL(ReverseSeqBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_in, d_out, seq, dim);
}

void LaunchSplitQGateNormRopeBf16(const std::uint16_t* d_q_proj,
                                  const std::uint16_t* d_qnorm_w,
                                  std::uint16_t* d_q_out,
                                  std::uint16_t* d_gate_out, int seq,
                                  int n_q_heads, int head_dim, int rotary_dim,
                                  float rope_theta, int pos_offset, float eps,
                                  hipStream_t stream) {
  if (seq <= 0)
    return;
  hipLaunchKernelGGL(SplitQGateNormRopeBf16Kernel, dim3(seq, n_q_heads),
                     dim3(head_dim), 0, stream, d_q_proj, d_qnorm_w, d_q_out,
                     d_gate_out, seq, n_q_heads, head_dim, rotary_dim,
                     rope_theta, pos_offset, eps);
}

void LaunchKNormRopeBf16(const std::uint16_t* d_k_in,
                         const std::uint16_t* d_knorm_w, std::uint16_t* d_k_out,
                         int seq, int n_kv_heads, int head_dim, int rotary_dim,
                         float rope_theta, int pos_offset, float eps,
                         hipStream_t stream) {
  if (seq <= 0)
    return;
  hipLaunchKernelGGL(KNormRopeBf16Kernel, dim3(seq, n_kv_heads), dim3(head_dim),
                     0, stream, d_k_in, d_knorm_w, d_k_out, seq, n_kv_heads,
                     head_dim, rotary_dim, rope_theta, pos_offset, eps);
}

void LaunchCopyKvCacheBf16(const std::uint16_t* d_k, const std::uint16_t* d_v,
                           std::uint16_t* d_k_cache, std::uint16_t* d_v_cache,
                           int seq, int past_len, int kv_stride,
                           hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(seq) * kv_stride;
  if (n == 0)
    return;
  hipLaunchKernelGGL(CopyKvCacheBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_k, d_v, d_k_cache, d_v_cache, seq, past_len,
                     kv_stride);
}

void LaunchGemvBf16(const std::uint16_t* d_a, const std::uint16_t* d_w,
                    std::uint16_t* d_c, int in_d, int out_d,
                    hipStream_t stream) {
  if (in_d <= 0 || out_d <= 0)
    return;
  if (out_d <= 64) {
    hipLaunchKernelGGL((GemvBf16Kernel<false, 1>), dim3(out_d), dim3(32), 0,
                       stream, d_a, d_w, d_c, in_d, out_d);
  } else {
    hipLaunchKernelGGL((GemvBf16Kernel<false, 4>), dim3((out_d + 3) / 4),
                       dim3(128), 0, stream, d_a, d_w, d_c, in_d, out_d);
  }
}

void LaunchGemvBf16ToF32(const std::uint16_t* d_a, const std::uint16_t* d_w,
                         float* d_c, int in_d, int out_d, hipStream_t stream) {
  if (in_d <= 0 || out_d <= 0)
    return;
  if (out_d <= 64) {
    hipLaunchKernelGGL((GemvBf16Kernel<true, 1>), dim3(out_d), dim3(32), 0,
                       stream, d_a, d_w, d_c, in_d, out_d);
  } else {
    hipLaunchKernelGGL((GemvBf16Kernel<true, 4>), dim3((out_d + 3) / 4),
                       dim3(128), 0, stream, d_a, d_w, d_c, in_d, out_d);
  }
}

void LaunchFullAttentionGatedBf16(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const std::uint16_t* d_gate, std::uint16_t* d_out,
    int q_len, int kv_len, int q_offset, int n_q_heads, int n_kv_heads,
    int head_dim, bool is_causal, hipStream_t stream, float* d_split_scratch) {
  if (q_len <= 0)
    return;
  if (head_dim == 256) {
    int limit = kv_len;
    if (is_causal && q_len == 1) {
      const int causal_end = q_offset + 1;
      if (causal_end < limit)
        limit = causal_end;
    }
    if (q_len == 1 && limit > 128 && d_split_scratch != nullptr) {
      int n_splits = (limit + 63) / 64;
      if (n_splits > kAttnMaxSplits)
        n_splits = kAttnMaxSplits;
      hipLaunchKernelGGL(FullAttentionSplitKvD256Kernel,
                         dim3(n_splits, n_q_heads), dim3(32), 0, stream, d_q,
                         d_k, d_v, d_split_scratch, limit, n_splits, n_q_heads,
                         n_kv_heads);
      hipLaunchKernelGGL(FullAttentionSplitReduceD256Kernel, dim3(n_q_heads),
                         dim3(32), 0, stream, d_split_scratch, d_gate, d_out,
                         n_splits, n_q_heads);
      return;
    }
    hipLaunchKernelGGL(FullAttentionGatedWave32D256Kernel,
                       dim3(q_len, n_q_heads), dim3(32), 0, stream, d_q, d_k,
                       d_v, d_gate, d_out, q_len, kv_len, q_offset, n_q_heads,
                       n_kv_heads, is_causal);
    return;
  }
  hipLaunchKernelGGL(FullAttentionGatedBf16Kernel, dim3(q_len, n_q_heads),
                     dim3(head_dim), 0, stream, d_q, d_k, d_v, d_gate, d_out,
                     q_len, kv_len, q_offset, n_q_heads, n_kv_heads, head_dim,
                     is_causal);
}

void LaunchCausalConv1dSiluBf16(const std::uint16_t* d_qkv_in,
                                const std::uint16_t* d_conv_w,
                                std::uint16_t* d_qkv_out,
                                std::uint16_t* d_conv_state,
                                bool has_prev_state, int seq, int conv_dim,
                                hipStream_t stream) {
  if (seq <= 0)
    return;
  const std::size_t total = static_cast<std::size_t>(seq) * conv_dim;
  hipLaunchKernelGGL(CausalConv1dSiluBf16Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_qkv_in, d_conv_w, d_qkv_out,
                     d_conv_state, has_prev_state, seq, conv_dim);
  if (d_conv_state != nullptr) {
    hipLaunchKernelGGL(UpdateConvStateBf16Kernel, dim3(GridFor(conv_dim)),
                       dim3(kBlockSize), 0, stream, d_qkv_in, d_conv_state,
                       has_prev_state, seq, conv_dim);
  }
}

void LaunchGatedDeltaNetRecurrenceBf16(
    const std::uint16_t* d_qkv_silu, const float* d_a_f32, const float* d_b_f32,
    const std::uint16_t* d_a_log, const std::uint16_t* d_dt_bias,
    float* d_state, bool has_prev_state, float* d_core_f32, int seq,
    int num_heads, int head_dim, hipStream_t stream) {
  if (seq <= 0)
    return;
  hipLaunchKernelGGL(GatedDeltaNetRecurrenceKernel,
                     dim3(num_heads, head_dim / 8), dim3(head_dim), 0, stream,
                     d_qkv_silu, d_a_f32, d_b_f32, d_a_log, d_dt_bias, d_state,
                     has_prev_state, d_core_f32, seq, num_heads, head_dim);
}

void LaunchRmsNormGatedSiLuBf16(const float* d_core_f32,
                                const std::uint16_t* d_z,
                                const std::uint16_t* d_norm_w,
                                std::uint16_t* d_out, int seq, int num_heads,
                                int head_dim, float eps, hipStream_t stream) {
  const int rows = seq * num_heads;
  if (rows <= 0)
    return;
  hipLaunchKernelGGL(RmsNormGatedSiLuBf16Kernel, dim3(rows), dim3(head_dim), 0,
                     stream, d_core_f32, d_z, d_norm_w, d_out, rows, head_dim,
                     eps);
}

void LaunchSwigluBf16(const std::uint16_t* d_gate, const std::uint16_t* d_up,
                      std::uint16_t* d_out, std::size_t n, hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(SwigluBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_gate, d_up, d_out, n);
}

void LaunchRefinerCrossAttnAddBf16(const std::uint16_t* d_q_audio,
                                   const std::uint16_t* d_ref_key,
                                   const std::uint16_t* d_ref_value,
                                   float ref_scale, std::uint16_t* d_mixed,
                                   int audio_len, int n_heads, int head_dim,
                                   int n_ref_tokens, int q_stride,
                                   hipStream_t stream) {
  if (audio_len <= 0)
    return;
  hipLaunchKernelGGL(RefinerCrossAttnAddBf16Kernel, dim3(audio_len, n_heads),
                     dim3(head_dim), 0, stream, d_q_audio, d_ref_key,
                     d_ref_value, ref_scale, d_mixed, audio_len, n_heads,
                     head_dim, n_ref_tokens, q_stride);
}

void LaunchLoopOrthoInjectBf16(
    const std::uint16_t* d_state, const std::uint16_t* d_decay,
    const std::uint16_t* d_write_proj, const std::uint16_t* d_scale,
    std::uint16_t* d_write_out, std::uint16_t* d_hidden_out, int seq,
    int hidden, bool compute_write, float ortho_eps, hipStream_t stream) {
  if (seq <= 0)
    return;
  hipLaunchKernelGGL(LoopOrthoInjectBf16Kernel, dim3(seq), dim3(kBlockSize), 0,
                     stream, d_state, d_decay, d_write_proj, d_scale,
                     d_write_out, d_hidden_out, seq, hidden, compute_write,
                     ortho_eps);
}

}  // namespace gufo::models::ace_music_v1_flash
