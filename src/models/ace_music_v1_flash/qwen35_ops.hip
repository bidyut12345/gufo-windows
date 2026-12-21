#include <cmath>

#include "qwen35_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr int kBlockSize = 256;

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

__global__ void RmsNormBf16Kernel(const std::uint16_t* __restrict__ x,
                                  const std::uint16_t* __restrict__ weight,
                                  std::uint16_t* __restrict__ out, int rows,
                                  int hidden, float eps) {
  __shared__ float sh_sum[kBlockSize];
  const int r = blockIdx.x;
  if (r >= rows)
    return;
  const int tid = threadIdx.x;
  const std::uint16_t* row_x = x + static_cast<std::size_t>(r) * hidden;
  std::uint16_t* row_o = out + static_cast<std::size_t>(r) * hidden;

  float sq = 0.0f;
  for (int c = tid; c < hidden; c += kBlockSize) {
    const float v = BfToF32(row_x[c]);
    sq += v * v;
  }
  sh_sum[tid] = sq;
  __syncthreads();
  for (int s = kBlockSize / 2; s > 0; s >>= 1) {
    if (tid < s)
      sh_sum[tid] += sh_sum[tid + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(sh_sum[0] / static_cast<float>(hidden) + eps);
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
  __shared__ float sh_sum[256];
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

  sh_sum[d] = q_raw * q_raw;
  __syncthreads();
  for (int s = head_dim / 2; s > 0; s >>= 1) {
    if (d < s)
      sh_sum[d] += sh_sum[d + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(sh_sum[0] / static_cast<float>(head_dim) + eps);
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
  __shared__ float sh_sum[256];
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (tok >= seq || h >= n_kv_heads || d >= head_dim)
    return;

  const std::size_t idx =
      (static_cast<std::size_t>(tok) * n_kv_heads + h) * head_dim + d;
  const float k_raw = BfToF32(k_in[idx]);
  sh_sum[d] = k_raw * k_raw;
  __syncthreads();
  for (int s = head_dim / 2; s > 0; s >>= 1) {
    if (d < s)
      sh_sum[d] += sh_sum[d + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(sh_sum[0] / static_cast<float>(head_dim) + eps);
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
  // Grid: (num_heads=16, head_dim/8=16), Block: 128 threads (= head_dim).
  __shared__ float sh_q[128];
  __shared__ float sh_k[128];
  __shared__ float sh_v[8];
  __shared__ float sh_red[128];
  __shared__ float sh_mat[8][128];

  const int h = blockIdx.x;
  const int v_base = blockIdx.y * 8;
  const int k = threadIdx.x;
  if (h >= num_heads || v_base >= head_dim || k >= head_dim)
    return;

  float s_row[8];
  const std::size_t state_base =
      (static_cast<std::size_t>(h) * head_dim + k) * head_dim + v_base;
  if (has_prev && state_global != nullptr) {
#pragma unroll
    for (int vj = 0; vj < 8; ++vj)
      s_row[vj] = state_global[state_base + vj];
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

    sh_red[k] = qv * qv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (k < s)
        sh_red[k] += sh_red[k + s];
      __syncthreads();
    }
    sh_q[k] = qv * rsqrtf(sh_red[0] + 1e-6f) * q_scale;
    // Wait until all waves read sh_red[0] before reusing sh_red for k_norm.
    __syncthreads();

    sh_red[k] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (k < s)
        sh_red[k] += sh_red[k + s];
      __syncthreads();
    }
    const float k_norm = kv * rsqrtf(sh_red[0] + 1e-6f);
    sh_k[k] = k_norm;

    if (k < 8) {
      sh_v[k] = BfToF32(qkv_silu[row_off + 2 * num_heads * head_dim +
                                 h * head_dim + v_base + k]);
    }

    const float a_in = a_f32[t * num_heads + h] + dt_b;
    const float sp = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
    const float decay = __expf(-a_log_val * sp);
    const float beta = 1.0f / (1.0f + __expf(-b_f32[t * num_heads + h]));
    __syncthreads();

    const float q_norm = sh_q[k];
#pragma unroll
    for (int vj = 0; vj < 8; ++vj) {
      s_row[vj] *= decay;
      sh_mat[vj][k] = s_row[vj] * k_norm;
    }
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (k < s) {
#pragma unroll
        for (int vj = 0; vj < 8; ++vj)
          sh_mat[vj][k] += sh_mat[vj][k + s];
      }
      __syncthreads();
    }

    float mat_sum[8];
#pragma unroll
    for (int vj = 0; vj < 8; ++vj)
      mat_sum[vj] = sh_mat[vj][0];
    // Barrier before thread 0 overwrites sh_mat[vj][0] in the update loop
    // below.
    __syncthreads();

#pragma unroll
    for (int vj = 0; vj < 8; ++vj) {
      const float delta = (sh_v[vj] - mat_sum[vj]) * beta;
      s_row[vj] += k_norm * delta;
      sh_mat[vj][k] = s_row[vj] * q_norm;
    }
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (k < s) {
#pragma unroll
        for (int vj = 0; vj < 8; ++vj)
          sh_mat[vj][k] += sh_mat[vj][k + s];
      }
      __syncthreads();
    }
    if (k < 8) {
      core_f32[(static_cast<std::size_t>(t) * num_heads + h) * head_dim +
               v_base + k] = sh_mat[k][0];
    }
    __syncthreads();
  }

  if (state_global != nullptr) {
#pragma unroll
    for (int vj = 0; vj < 8; ++vj)
      state_global[state_base + vj] = s_row[vj];
  }
}

__global__ void RmsNormGatedSiLuBf16Kernel(const float* __restrict__ core_f32,
                                           const std::uint16_t* __restrict__ z,
                                           const std::uint16_t* __restrict__ w,
                                           std::uint16_t* __restrict__ out,
                                           int rows, int head_dim, float eps) {
  __shared__ float sh_sum[128];
  const int r = blockIdx.x;
  const int d = threadIdx.x;
  if (r >= rows || d >= head_dim)
    return;
  const std::size_t idx = static_cast<std::size_t>(r) * head_dim + d;
  const float x = core_f32[idx];
  sh_sum[d] = x * x;
  __syncthreads();
  for (int s = head_dim / 2; s > 0; s >>= 1) {
    if (d < s)
      sh_sum[d] += sh_sum[d + s];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(sh_sum[0] / static_cast<float>(head_dim) + eps);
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
  __shared__ float sh_dot[256];
  __shared__ float sh_norm[256];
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
    partial_dot += ret * w;
    partial_sq += w * w;
  }
  sh_dot[tid] = partial_dot;
  sh_norm[tid] = partial_sq;
  __syncthreads();
  for (int s = kBlockSize / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sh_dot[tid] += sh_dot[tid + s];
      sh_norm[tid] += sh_norm[tid + s];
    }
    __syncthreads();
  }
  const float coeff = sh_dot[0] / (sh_norm[0] + ortho_eps);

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

void LaunchFullAttentionGatedBf16(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const std::uint16_t* d_gate, std::uint16_t* d_out,
    int q_len, int kv_len, int q_offset, int n_q_heads, int n_kv_heads,
    int head_dim, bool is_causal, hipStream_t stream) {
  if (q_len <= 0)
    return;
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
