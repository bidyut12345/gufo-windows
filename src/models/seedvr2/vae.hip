#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/seedvr2/vae_hip.hpp"

namespace gufo::seedvr2 {

struct GpuBuf {
  hip_bfloat16* ptr{nullptr};
  std::size_t elems{0};
  std::size_t cap{0};
  GpuBuf() = default;
  ~GpuBuf() { Reset(); }
  GpuBuf(const GpuBuf&) = delete;
  GpuBuf& operator=(const GpuBuf&) = delete;
  GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), elems(o.elems), cap(o.cap) {
    o.ptr = nullptr;
    o.elems = 0;
    o.cap = 0;
  }
  GpuBuf& operator=(GpuBuf&& o) noexcept {
    if (this != &o) {
      Reset();
      ptr = o.ptr;
      elems = o.elems;
      cap = o.cap;
      o.ptr = nullptr;
      o.elems = 0;
      o.cap = 0;
    }
    return *this;
  }
  void Reset() {
    if (ptr)
      (void)hipFree(ptr);
    ptr = nullptr;
    elems = 0;
    cap = 0;
  }
  bool Alloc(std::size_t n, std::string* error) {
    if (n <= cap && ptr != nullptr) {
      elems = n;
      return true;
    }
    Reset();
    if (n == 0)
      return true;
    const hipError_t err = hipMalloc(&ptr, n * sizeof(hip_bfloat16));
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMalloc: ") + hipGetErrorString(err);
      ptr = nullptr;
      return false;
    }
    elems = n;
    cap = n;
    return true;
  }
};

struct VaeWeightCache {
  std::unordered_map<std::string, GpuBuf> tensors;
  GpuBuf col_buf;
  GpuBuf res_h1;
  GpuBuf res_h2;
  GpuBuf res_h3;
  GpuBuf res_shortcut;
  float* gn_stats{nullptr};
  std::size_t gn_stats_cap{0};
  bool prof{std::getenv("GUFO_VAE_PROF") != nullptr};
  double im2col_ms{0.0};
  double gemm_ms{0.0};
  double gn_ms{0.0};
  ~VaeWeightCache() {
    if (gn_stats)
      (void)hipFree(gn_stats);
  }
  bool EnsureGnStats(std::size_t floats_needed, std::string* error) {
    if (gn_stats && gn_stats_cap >= floats_needed)
      return true;
    if (gn_stats) {
      (void)hipFree(gn_stats);
      gn_stats = nullptr;
      gn_stats_cap = 0;
    }
    const hipError_t err = hipMalloc(&gn_stats, floats_needed * sizeof(float));
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMalloc gn_stats: ") + hipGetErrorString(err);
      gn_stats = nullptr;
      return false;
    }
    gn_stats_cap = floats_needed;
    return true;
  }
};

VaeWeightCache* CreateVaeWeightCache() {
  return new VaeWeightCache();
}
void DestroyVaeWeightCache(VaeWeightCache* cache) {
  delete cache;
}

namespace {

constexpr float kVaeScale = 0.9152f;

const SafetensorEntry* FindVaeTensor(const ModelInventory& inv,
                                     const std::string& name,
                                     std::string* error) {
  const auto it = inv.vae_tensors().find(name);
  if (it == inv.vae_tensors().end()) {
    if (error)
      *error = "missing VAE tensor: " + name;
    return nullptr;
  }
  return &it->second;
}

__global__ void Fp16ToBf16Kernel(const __half* __restrict__ src,
                                 hip_bfloat16* __restrict__ dst,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] = hip_bfloat16(__half2float(src[idx]));
}

__global__ void Fp32ToBf16Kernel(const float* __restrict__ src,
                                 hip_bfloat16* __restrict__ dst,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] = hip_bfloat16(src[idx]);
}

bool UploadVaeTensor(const ModelInventory& inv, const std::string& name,
                     GpuBuf* out, std::string* error) {
  const auto* e = FindVaeTensor(inv, name, error);
  if (!e)
    return false;
  const std::uint8_t* src = inv.vae_data_base() + e->data_offset;
  if (e->dtype == "BF16") {
    const std::size_t count = e->data_bytes / sizeof(hip_bfloat16);
    if (!out->Alloc(count, error))
      return false;
    const hipError_t err =
        hipMemcpy(out->ptr, src, e->data_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMemcpy: ") + hipGetErrorString(err);
      return false;
    }
    return true;
  }
  if (e->dtype == "F16") {
    const std::size_t count = e->data_bytes / sizeof(__half);
    if (!out->Alloc(count, error))
      return false;
    __half* d_tmp = nullptr;
    if (hipMalloc(&d_tmp, e->data_bytes) != hipSuccess) {
      if (error)
        *error = "hipMalloc failed for VAE F16 staging";
      return false;
    }
    const hipError_t err =
        hipMemcpy(d_tmp, src, e->data_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      (void)hipFree(d_tmp);
      if (error)
        *error = std::string("hipMemcpy: ") + hipGetErrorString(err);
      return false;
    }
    hipLaunchKernelGGL(Fp16ToBf16Kernel,
                       dim3(static_cast<int>((count + 255) / 256)), dim3(256),
                       0, 0, d_tmp, out->ptr, count);
    (void)hipFree(d_tmp);
    return true;
  }
  if (e->dtype == "F32") {
    const std::size_t count = e->data_bytes / sizeof(float);
    if (!out->Alloc(count, error))
      return false;
    float* d_tmp = nullptr;
    if (hipMalloc(&d_tmp, e->data_bytes) != hipSuccess) {
      if (error)
        *error = "hipMalloc failed for VAE F32 staging";
      return false;
    }
    const hipError_t err =
        hipMemcpy(d_tmp, src, e->data_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      (void)hipFree(d_tmp);
      if (error)
        *error = std::string("hipMemcpy: ") + hipGetErrorString(err);
      return false;
    }
    hipLaunchKernelGGL(Fp32ToBf16Kernel,
                       dim3(static_cast<int>((count + 255) / 256)), dim3(256),
                       0, 0, d_tmp, out->ptr, count);
    (void)hipFree(d_tmp);
    return true;
  }
  if (error)
    *error = "unsupported VAE tensor dtype: " + e->dtype + " (" + name + ")";
  return false;
}

bool GetCachedVaeTensor(const ModelInventory& inv, VaeWeightCache* cache,
                        const std::string& name, const GpuBuf** out,
                        std::string* error) {
  auto it = cache->tensors.find(name);
  if (it != cache->tensors.end()) {
    *out = &it->second;
    return true;
  }
  GpuBuf buf;
  if (!UploadVaeTensor(inv, name, &buf, error))
    return false;
  auto [ins_it, _] = cache->tensors.emplace(name, std::move(buf));
  *out = &ins_it->second;
  return true;
}

__global__ void Rgb24ToVaeInputKernel(const std::uint8_t* __restrict__ rgb,
                                      hip_bfloat16* __restrict__ out, int t,
                                      int h, int w) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t hw = static_cast<std::size_t>(h) * w;
  const std::size_t total = static_cast<std::size_t>(t) * hw;
  if (idx >= total)
    return;
  const std::size_t f = idx / hw;
  const std::size_t pix = idx % hw;
  const std::size_t src_i = (f * hw + pix) * 3;
  out[0 * total + idx] =
      hip_bfloat16(static_cast<float>(rgb[src_i + 0]) / 127.5f - 1.0f);
  out[1 * total + idx] =
      hip_bfloat16(static_cast<float>(rgb[src_i + 1]) / 127.5f - 1.0f);
  out[2 * total + idx] =
      hip_bfloat16(static_cast<float>(rgb[src_i + 2]) / 127.5f - 1.0f);
}

__global__ void VaeOutputToRgb24Kernel(const hip_bfloat16* __restrict__ in,
                                       std::uint8_t* __restrict__ rgb, int in_t,
                                       int out_t, int h, int w) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t hw = static_cast<std::size_t>(h) * w;
  const std::size_t out_total = static_cast<std::size_t>(out_t) * hw;
  const std::size_t in_c_stride = static_cast<std::size_t>(in_t) * hw;
  if (idx >= out_total)
    return;
  const std::size_t dst_i = idx * 3;
  for (int c = 0; c < 3; ++c) {
    float v = (static_cast<float>(in[c * in_c_stride + idx]) + 1.0f) * 127.5f;
    v = fminf(255.0f, fmaxf(0.0f, v));
    rgb[dst_i + c] = static_cast<std::uint8_t>(v + 0.5f);
  }
}

__global__ void GroupNormStatsKernel(const hip_bfloat16* __restrict__ x,
                                     float* __restrict__ stats, int c, int t,
                                     std::size_t hw) {
  const int gt = static_cast<int>(blockIdx.x);
  const int g = gt % 32;
  const int ft = gt / 32;
  if (ft >= t)
    return;
  const int c_per_g = c / 32;
  const std::size_t base_c = static_cast<std::size_t>(g) * c_per_g;
  const std::size_t stride = static_cast<std::size_t>(gridDim.y) * blockDim.x;
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int lc = 0; lc < c_per_g; ++lc) {
    const hip_bfloat16* xc = x + ((base_c + lc) * t + ft) * hw;
    for (std::size_t pos = start; pos < hw; pos += stride) {
      const float v = static_cast<float>(xc[pos]);
      local_sum += v;
      local_sq += v * v;
    }
  }

  __shared__ float s_sum[256];
  __shared__ float s_sq[256];
  s_sum[threadIdx.x] = local_sum;
  s_sq[threadIdx.x] = local_sq;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
      s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(&stats[gt * 2 + 0], s_sum[0]);
    atomicAdd(&stats[gt * 2 + 1], s_sq[0]);
  }
}

__global__ void GroupNormApplyKernel(const hip_bfloat16* __restrict__ x,
                                     const float* __restrict__ stats,
                                     const hip_bfloat16* __restrict__ gamma,
                                     const hip_bfloat16* __restrict__ beta,
                                     hip_bfloat16* __restrict__ y, int c, int t,
                                     std::size_t hw, bool silu) {
  const int gt = static_cast<int>(blockIdx.x);
  const int g = gt % 32;
  const int ft = gt / 32;
  if (ft >= t)
    return;
  const int c_per_g = c / 32;
  const std::size_t base_c = static_cast<std::size_t>(g) * c_per_g;
  const float inv_n =
      1.0f / static_cast<float>(static_cast<std::size_t>(c_per_g) * hw);
  const float mean = stats[gt * 2 + 0] * inv_n;
  const float var = fmaxf(0.0f, stats[gt * 2 + 1] * inv_n - mean * mean);
  const float inv_std = rsqrtf(var + 1e-6f);

  const std::size_t stride = static_cast<std::size_t>(gridDim.y) * blockDim.x;
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;

  for (int lc = 0; lc < c_per_g; ++lc) {
    const std::size_t ch = base_c + lc;
    const float g_val = static_cast<float>(gamma[ch]);
    const float b_val = static_cast<float>(beta[ch]);
    const std::size_t ch_t_off = (ch * t + ft) * hw;
    const hip_bfloat16* xc = x + ch_t_off;
    hip_bfloat16* yc = y + ch_t_off;
    for (std::size_t pos = start; pos < hw; pos += stride) {
      float v = (static_cast<float>(xc[pos]) - mean) * inv_std;
      v = v * g_val + b_val;
      if (silu)
        v = v / (1.0f + expf(-v));
      yc[pos] = hip_bfloat16(v);
    }
  }
}

__global__ void CausalIm2Col3dKernel(const hip_bfloat16* __restrict__ in,
                                     hip_bfloat16* __restrict__ col, int c_in,
                                     int t_in, int h_in, int w_in, int kt,
                                     int kh, int kw, int st, int sh, int sw,
                                     int h_out, int w_out,
                                     std::size_t out_offset,
                                     std::size_t slice_n) {
  const std::size_t local_i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_i >= slice_n)
    return;
  const int ci = static_cast<int>(blockIdx.y);
  if (ci >= c_in)
    return;

  const std::size_t out_i = out_offset + local_i;
  const std::uint32_t hw_out = static_cast<std::uint32_t>(h_out) * w_out;
  const std::uint32_t ot = static_cast<std::uint32_t>(out_i / hw_out);
  const std::uint32_t rem_out = static_cast<std::uint32_t>(out_i - ot * hw_out);
  const int oh = static_cast<int>(rem_out / static_cast<std::uint32_t>(w_out));
  const int ow =
      static_cast<int>(rem_out - static_cast<std::uint32_t>(oh) * w_out);

  const int base_it = static_cast<int>(ot) * st - (kt - 1);
  // Spatial downsampling (sh == 2, sw == 2) uses F.pad((0, 1, 0, 1)) with
  // padding=0.
  const int base_ih = (sh == 2) ? (oh * sh) : (oh * sh - (kh / 2));
  const int base_iw = (sw == 2) ? (ow * sw) : (ow * sw - (kw / 2));
  const std::size_t ci_in_off =
      static_cast<std::size_t>(ci) * t_in * h_in * w_in;
  const std::size_t hw_in = static_cast<std::size_t>(h_in) * w_in;
  const int k_thw = kt * kh * kw;
  std::size_t col_off =
      static_cast<std::size_t>(ci) * k_thw * slice_n + local_i;

  for (int dt = 0; dt < kt; ++dt) {
    int it = base_it + dt;
    if (it < 0)
      it = 0;  // causal replicate pad on t=0
    const bool t_ok = (it < t_in);
    const std::size_t t_off = ci_in_off + static_cast<std::size_t>(it) * hw_in;
    for (int dh = 0; dh < kh; ++dh) {
      const int ih = base_ih + dh;
      const bool th_ok = t_ok && (ih >= 0 && ih < h_in);
      const std::size_t h_off = t_off + static_cast<std::size_t>(ih) * w_in;
      for (int dw = 0; dw < kw; ++dw) {
        const int iw = base_iw + dw;
        hip_bfloat16 val(0.0f);
        if (th_ok && iw >= 0 && iw < w_in) {
          val = in[h_off + iw];
        }
        col[col_off] = val;
        col_off += slice_n;
      }
    }
  }
}

__global__ void AddBiasKernel(hip_bfloat16* __restrict__ y,
                              const hip_bfloat16* __restrict__ bias, int c_out,
                              std::size_t n_out) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(c_out) * n_out)
    return;
  const int c = static_cast<int>(idx / n_out);
  y[idx] =
      hip_bfloat16(static_cast<float>(y[idx]) + static_cast<float>(bias[c]));
}

__global__ void AddBiasRowBf16Kernel(hip_bfloat16* __restrict__ y,
                                     const hip_bfloat16* __restrict__ bias,
                                     int n_tok, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * dim)
    return;
  y[idx] = hip_bfloat16(static_cast<float>(y[idx]) +
                        static_cast<float>(bias[idx % dim]));
}

__global__ void AddInPlaceKernel(hip_bfloat16* __restrict__ dst,
                                 const hip_bfloat16* __restrict__ src,
                                 std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] =
      hip_bfloat16(static_cast<float>(dst[idx]) + static_cast<float>(src[idx]));
}

__global__ void ScaleInPlaceKernel(hip_bfloat16* __restrict__ x, float s,
                                   std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  x[idx] = hip_bfloat16(static_cast<float>(x[idx]) * s);
}

__global__ void DepthToSpace3dKernel(const hip_bfloat16* __restrict__ in,
                                     hip_bfloat16* __restrict__ out, int c_out,
                                     int t_in, int h_in, int w_in, int st,
                                     int sh, int sw, int t_out) {
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  const std::size_t total =
      static_cast<std::size_t>(c_out) * t_out * h_out * w_out;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int ow = static_cast<int>(idx % w_out);
  const std::size_t r1 = idx / w_out;
  const int oh = static_cast<int>(r1 % h_out);
  const std::size_t r2 = r1 / h_out;
  const int ot = static_cast<int>(r2 % t_out);
  const int oc = static_cast<int>(r2 / t_out);

  const int t_full = (st > 1 && ot > 0) ? (ot + 1) : ot;
  const int it = t_full / st;
  const int dt = t_full % st;
  const int ih = oh / sh;
  const int dh = oh % sh;
  const int iw = ow / sw;
  const int dw = ow % sw;

  const int ic = (((dh * sw + dw) * st + dt) * c_out) + oc;
  const std::size_t in_idx =
      ((static_cast<std::size_t>(ic) * t_in + it) * h_in + ih) * w_in + iw;
  out[idx] = in[in_idx];
}

__global__ void ExtractFrameToTokenMajorKernel(
    const hip_bfloat16* __restrict__ in, hip_bfloat16* __restrict__ out, int c,
    int t, int ft, std::size_t hw) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(c) * hw)
    return;
  const std::size_t pos = idx / c;
  const int ch = static_cast<int>(idx % c);
  out[idx] = in[((static_cast<std::size_t>(ch) * t + ft) * hw) + pos];
}

__global__ void ScatterTokenMajorResidualKernel(
    const hip_bfloat16* __restrict__ res_in,
    const hip_bfloat16* __restrict__ delta, hip_bfloat16* __restrict__ out,
    int c, int t, int ft, std::size_t hw) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(c) * hw)
    return;
  const std::size_t pos = idx / c;
  const int ch = static_cast<int>(idx % c);
  const std::size_t dst_i =
      ((static_cast<std::size_t>(ch) * t + ft) * hw) + pos;
  out[dst_i] = hip_bfloat16(static_cast<float>(res_in[dst_i]) +
                            static_cast<float>(delta[idx]));
}

__global__ void OnlineSoftmaxTileKernel(const float* __restrict__ s_tile,
                                        hip_bfloat16* __restrict__ p_tile,
                                        float* __restrict__ m_buf,
                                        float* __restrict__ l_buf,
                                        float* __restrict__ corr_buf, int cur_q,
                                        int cur_k) {
  const int iq = blockIdx.x;
  if (iq >= cur_q)
    return;
  const int tid = threadIdx.x;
  const float* s_row = s_tile + static_cast<std::size_t>(iq) * cur_k;
  hip_bfloat16* p_row = p_tile + static_cast<std::size_t>(iq) * cur_k;

  __shared__ float s_red[256];
  float local_max = -1e30f;
  for (int ik = tid; ik < cur_k; ik += blockDim.x) {
    local_max = fmaxf(local_max, s_row[ik]);
  }
  s_red[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_red[tid] = fmaxf(s_red[tid], s_red[tid + stride]);
    __syncthreads();
  }
  const float tile_max = s_red[0];
  const float m_old = m_buf[iq];
  const float m_new = fmaxf(m_old, tile_max);
  const float alpha_corr = expf(m_old - m_new);

  float local_sum = 0.0f;
  for (int ik = tid; ik < cur_k; ik += blockDim.x) {
    const float e = expf(s_row[ik] - m_new);
    p_row[ik] = hip_bfloat16(e);
    local_sum += e;
  }
  s_red[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_red[tid] += s_red[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    m_buf[iq] = m_new;
    l_buf[iq] = l_buf[iq] * alpha_corr + s_red[0];
    corr_buf[iq] = alpha_corr;
  }
}

__global__ void AccumulateOnlineAttnKernel(
    float* __restrict__ o_acc, const hip_bfloat16* __restrict__ o_tile,
    const float* __restrict__ corr_buf, int cur_q, int c) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(cur_q) * c)
    return;
  const int iq = static_cast<int>(idx / c);
  o_acc[idx] = o_acc[idx] * corr_buf[iq] + static_cast<float>(o_tile[idx]);
}

__global__ void FinalizeOnlineAttnKernel(const float* __restrict__ o_acc,
                                         const float* __restrict__ l_buf,
                                         hip_bfloat16* __restrict__ out,
                                         int cur_q, int c) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(cur_q) * c)
    return;
  const int iq = static_cast<int>(idx / c);
  const float inv_l = 1.0f / fmaxf(l_buf[iq], 1e-6f);
  out[idx] = hip_bfloat16(o_acc[idx] * inv_l);
}

bool RunConv3d(const ModelInventory& inv, rocblas_handle blas,
               VaeWeightCache* cache, const std::string& prefix,
               const GpuBuf& in, int t_in, int h_in, int w_in, int st, int sh,
               int sw, GpuBuf* out, int* t_out, int* h_out, int* w_out,
               std::string* error) {
  const auto* w_ent = FindVaeTensor(inv, prefix + ".weight", error);
  if (!w_ent || w_ent->shape.size() != 5)
    return false;
  const int c_out = static_cast<int>(w_ent->shape[0]);
  const int c_in = static_cast<int>(w_ent->shape[1]);
  const int kt = static_cast<int>(w_ent->shape[2]);
  const int kh = static_cast<int>(w_ent->shape[3]);
  const int kw = static_cast<int>(w_ent->shape[4]);

  *t_out = (st == 1) ? t_in : ((t_in + st - 1) / st);
  *h_out = (sh == 1) ? h_in : (h_in / sh);
  *w_out = (sw == 1) ? w_in : (w_in / sw);

  const std::size_t n_out =
      static_cast<std::size_t>(*t_out) * (*h_out) * (*w_out);
  const std::size_t k_dim = static_cast<std::size_t>(c_in) * kt * kh * kw;

  const GpuBuf* w_buf = nullptr;
  const GpuBuf* b_buf = nullptr;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".weight", &w_buf, error))
    return false;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".bias", &b_buf, error))
    return false;
  if (!out->Alloc(static_cast<std::size_t>(c_out) * n_out, error))
    return false;

  const int threads = 256;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  if (kt == 1 && kh == 1 && kw == 1 && st == 1 && sh == 1 && sw == 1) {
    // 1x1x1 stride-1 fast path: input [c_in, n_out] is already col-major
    // [n_out, c_in].
    const rocblas_status st_gemm = rocblas_gemm_ex(
        blas, rocblas_operation_none, rocblas_operation_none,
        static_cast<rocblas_int>(n_out), static_cast<rocblas_int>(c_out),
        static_cast<rocblas_int>(c_in), &alpha, in.ptr, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(n_out), w_buf->ptr, rocblas_datatype_bf16_r,
        static_cast<rocblas_int>(c_in), &beta, out->ptr,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(n_out), out->ptr,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(n_out),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st_gemm != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_ex failed in VAE Conv3d 1x1: " + prefix;
      return false;
    }
  } else {
    // Cap im2col buffer at ~512 MB (256M BF16 elements) so high-res upscales
    // stay within VRAM while minimizing kernel/GEMM launch overhead.
    constexpr std::size_t kMaxColElems = 256ULL * 1024 * 1024;
    const std::size_t slice_cap = std::min(
        n_out, std::max<std::size_t>(
                   1024, kMaxColElems / std::max<std::size_t>(1, k_dim)));
    if (!cache->col_buf.Alloc(k_dim * slice_cap, error))
      return false;

    for (std::size_t off = 0; off < n_out; off += slice_cap) {
      const std::size_t cur_n = std::min(slice_cap, n_out - off);
      const int grid_n = static_cast<int>((cur_n + threads - 1) / threads);
      std::chrono::steady_clock::time_point t0, t1;
      if (cache->prof)
        t0 = std::chrono::steady_clock::now();
      hipLaunchKernelGGL(CausalIm2Col3dKernel, dim3(grid_n, c_in),
                         dim3(threads), 0, 0, in.ptr, cache->col_buf.ptr, c_in,
                         t_in, h_in, w_in, kt, kh, kw, st, sh, sw, *h_out,
                         *w_out, off, cur_n);
      if (cache->prof) {
        (void)hipDeviceSynchronize();
        t1 = std::chrono::steady_clock::now();
        cache->im2col_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
      }

      // Col-major: Out^T[cur_n, c_out] = Col^T[cur_n, k_dim] * W^T[k_dim,
      // c_out] with ldc = n_out so each slice lands in the full [c_out, n_out]
      // buffer.
      const rocblas_status st_gemm = rocblas_gemm_ex(
          blas, rocblas_operation_none, rocblas_operation_none,
          static_cast<rocblas_int>(cur_n), static_cast<rocblas_int>(c_out),
          static_cast<rocblas_int>(k_dim), &alpha, cache->col_buf.ptr,
          rocblas_datatype_bf16_r, static_cast<rocblas_int>(cur_n), w_buf->ptr,
          rocblas_datatype_bf16_r, static_cast<rocblas_int>(k_dim), &beta,
          out->ptr + off, rocblas_datatype_bf16_r,
          static_cast<rocblas_int>(n_out), out->ptr + off,
          rocblas_datatype_bf16_r, static_cast<rocblas_int>(n_out),
          rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
      if (cache->prof) {
        (void)hipDeviceSynchronize();
        const auto t2 = std::chrono::steady_clock::now();
        cache->gemm_ms +=
            std::chrono::duration<double, std::milli>(t2 - t1).count();
      }
      if (st_gemm != rocblas_status_success) {
        if (error)
          *error = "rocblas_gemm_ex failed in VAE Conv3d: " + prefix;
        return false;
      }
    }
  }

  const int grid_bias = static_cast<int>(
      (static_cast<std::size_t>(c_out) * n_out + threads - 1) / threads);
  hipLaunchKernelGGL(AddBiasKernel, dim3(grid_bias), dim3(threads), 0, 0,
                     out->ptr, b_buf->ptr, c_out, n_out);
  return true;
}

bool RunGroupNormSilu(const ModelInventory& inv, VaeWeightCache* cache,
                      const std::string& prefix, const GpuBuf& in, int c, int t,
                      int h, int w, bool silu, GpuBuf* out,
                      std::string* error) {
  const GpuBuf* gamma = nullptr;
  const GpuBuf* beta = nullptr;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".weight", &gamma, error))
    return false;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".bias", &beta, error))
    return false;
  const std::size_t stats_floats = static_cast<std::size_t>(32) * t * 2;
  if (!cache->EnsureGnStats(stats_floats, error))
    return false;
  const std::size_t hw = static_cast<std::size_t>(h) * w;
  const std::size_t thw = static_cast<std::size_t>(t) * hw;
  if (!out->Alloc(static_cast<std::size_t>(c) * thw, error))
    return false;
  (void)hipMemsetAsync(cache->gn_stats, 0, stats_floats * sizeof(float), 0);
  const int blocks_y = static_cast<int>(
      std::min<std::size_t>(64, std::max<std::size_t>(1, (hw + 255) / 256)));
  std::chrono::steady_clock::time_point tg0;
  if (cache->prof)
    tg0 = std::chrono::steady_clock::now();
  hipLaunchKernelGGL(GroupNormStatsKernel, dim3(32 * t, blocks_y), dim3(256), 0,
                     0, in.ptr, cache->gn_stats, c, t, hw);
  hipLaunchKernelGGL(GroupNormApplyKernel, dim3(32 * t, blocks_y), dim3(256), 0,
                     0, in.ptr, cache->gn_stats, gamma->ptr, beta->ptr,
                     out->ptr, c, t, hw, silu);
  if (cache->prof) {
    (void)hipDeviceSynchronize();
    cache->gn_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tg0)
                        .count();
  }
  return true;
}

bool RunResnet3d(const ModelInventory& inv, rocblas_handle blas,
                 VaeWeightCache* cache, const std::string& prefix,
                 const GpuBuf& in, int c_in, int t, int h, int w, GpuBuf* out,
                 int* c_out_ptr, std::string* error) {
  if (!RunGroupNormSilu(inv, cache, prefix + ".norm1", in, c_in, t, h, w, true,
                        &cache->res_h1, error))
    return false;
  int t1, h1d, w1d;
  if (!RunConv3d(inv, blas, cache, prefix + ".conv1", cache->res_h1, t, h, w, 1,
                 1, 1, &cache->res_h2, &t1, &h1d, &w1d, error))
    return false;
  const auto* conv1_w = FindVaeTensor(inv, prefix + ".conv1.weight", error);
  if (!conv1_w)
    return false;
  const int c_out = static_cast<int>(conv1_w->shape[0]);

  if (!RunGroupNormSilu(inv, cache, prefix + ".norm2", cache->res_h2, c_out, t,
                        h, w, true, &cache->res_h3, error))
    return false;
  if (!RunConv3d(inv, blas, cache, prefix + ".conv2", cache->res_h3, t, h, w, 1,
                 1, 1, out, &t1, &h1d, &w1d, error))
    return false;

  const GpuBuf* res_src = &in;
  if (c_in != c_out) {
    if (!RunConv3d(inv, blas, cache, prefix + ".conv_shortcut", in, t, h, w, 1,
                   1, 1, &cache->res_shortcut, &t1, &h1d, &w1d, error))
      return false;
    res_src = &cache->res_shortcut;
  }
  const std::size_t total = static_cast<std::size_t>(c_out) * t * h * w;
  const int grid = static_cast<int>((total + 255) / 256);
  hipLaunchKernelGGL(AddInPlaceKernel, dim3(grid), dim3(256), 0, 0, out->ptr,
                     res_src->ptr, total);
  *c_out_ptr = c_out;
  return true;
}

bool RunMidAttention3d(const ModelInventory& inv, rocblas_handle blas,
                       VaeWeightCache* cache, const std::string& prefix,
                       const GpuBuf& in, int c, int t, int h, int w,
                       GpuBuf* out, std::string* error) {
  const std::size_t total = static_cast<std::size_t>(c) * t * h * w;
  if (inv.vae_tensors().find(prefix + ".to_q.weight") ==
      inv.vae_tensors().end()) {
    if (!out->Alloc(total, error))
      return false;
    (void)hipMemcpy(out->ptr, in.ptr, total * sizeof(hip_bfloat16),
                    hipMemcpyDeviceToDevice);
    return true;
  }

  GpuBuf normed;
  if (!RunGroupNormSilu(inv, cache, prefix + ".group_norm", in, c, t, h, w,
                        false, &normed, error)) {
    return false;
  }

  const GpuBuf *wq = nullptr, *bq = nullptr;
  const GpuBuf *wk = nullptr, *bk = nullptr;
  const GpuBuf *wv = nullptr, *bv = nullptr;
  const GpuBuf *wo = nullptr, *bo = nullptr;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".to_q.weight", &wq, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_q.bias", &bq, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_k.weight", &wk, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_k.bias", &bk, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_v.weight", &wv, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_v.bias", &bv, error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_out.0.weight", &wo,
                          error) ||
      !GetCachedVaeTensor(inv, cache, prefix + ".to_out.0.bias", &bo, error)) {
    return false;
  }

  if (!out->Alloc(total, error))
    return false;

  const std::size_t hw = static_cast<std::size_t>(h) * w;
  const int n_tok = static_cast<int>(hw);
  const std::size_t nc = static_cast<std::size_t>(n_tok) * c;
  GpuBuf x_f, q_f, k_f, v_f, attn_f, proj_f;
  if (!x_f.Alloc(nc, error) || !q_f.Alloc(nc, error) || !k_f.Alloc(nc, error) ||
      !v_f.Alloc(nc, error) || !attn_f.Alloc(nc, error) ||
      !proj_f.Alloc(nc, error)) {
    return false;
  }

  constexpr int kBq = 256;
  constexpr int kBk = 512;
  GpuBuf p_tile, o_tile;
  if (!p_tile.Alloc(static_cast<std::size_t>(kBq) * kBk, error) ||
      !o_tile.Alloc(static_cast<std::size_t>(kBq) * c, error)) {
    return false;
  }
  float* d_s_tile = nullptr;
  float* d_o_acc = nullptr;
  float* d_m = nullptr;
  float* d_l = nullptr;
  float* d_corr = nullptr;
  auto free_scratch = [&]() {
    if (d_s_tile)
      (void)hipFree(d_s_tile);
    if (d_o_acc)
      (void)hipFree(d_o_acc);
    if (d_m)
      (void)hipFree(d_m);
    if (d_l)
      (void)hipFree(d_l);
    if (d_corr)
      (void)hipFree(d_corr);
  };
  if (hipMalloc(&d_s_tile, static_cast<std::size_t>(kBq) * kBk *
                               sizeof(float)) != hipSuccess ||
      hipMalloc(&d_o_acc, static_cast<std::size_t>(kBq) * c * sizeof(float)) !=
          hipSuccess ||
      hipMalloc(&d_m, kBq * sizeof(float)) != hipSuccess ||
      hipMalloc(&d_l, kBq * sizeof(float)) != hipSuccess ||
      hipMalloc(&d_corr, kBq * sizeof(float)) != hipSuccess) {
    free_scratch();
    if (error)
      *error = "hipMalloc failed for VAE mid_block attention scratch";
    return false;
  }

  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(c));
  const int grid_nc = static_cast<int>((nc + 255) / 256);

  auto linear_nc = [&](const GpuBuf& src, const GpuBuf* w_mat,
                       const GpuBuf* b_vec, GpuBuf* dst) -> bool {
    const rocblas_status st = rocblas_gemm_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none, c, n_tok, c,
        &alpha1, w_mat->ptr, rocblas_datatype_bf16_r, c, src.ptr,
        rocblas_datatype_bf16_r, c, &beta0, dst->ptr, rocblas_datatype_bf16_r,
        c, dst->ptr, rocblas_datatype_bf16_r, c, rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_ex failed in VAE mid_block attention";
      return false;
    }
    hipLaunchKernelGGL(AddBiasRowBf16Kernel, dim3(grid_nc), dim3(256), 0, 0,
                       dst->ptr, b_vec->ptr, n_tok, c);
    return true;
  };

  std::vector<float> init_m(kBq, -1e30f);

  for (int ft = 0; ft < t; ++ft) {
    hipLaunchKernelGGL(ExtractFrameToTokenMajorKernel, dim3(grid_nc), dim3(256),
                       0, 0, normed.ptr, x_f.ptr, c, t, ft, hw);
    if (!linear_nc(x_f, wq, bq, &q_f) || !linear_nc(x_f, wk, bk, &k_f) ||
        !linear_nc(x_f, wv, bv, &v_f)) {
      free_scratch();
      return false;
    }

    for (int q0 = 0; q0 < n_tok; q0 += kBq) {
      const int cur_q = std::min(kBq, n_tok - q0);
      (void)hipMemcpyAsync(d_m, init_m.data(), cur_q * sizeof(float),
                           hipMemcpyHostToDevice, 0);
      (void)hipMemsetAsync(d_l, 0, cur_q * sizeof(float), 0);
      (void)hipMemsetAsync(
          d_o_acc, 0, static_cast<std::size_t>(cur_q) * c * sizeof(float), 0);

      const hip_bfloat16* q_tile = q_f.ptr + static_cast<std::size_t>(q0) * c;
      for (int k0 = 0; k0 < n_tok; k0 += kBk) {
        const int cur_k = std::min(kBk, n_tok - k0);
        const hip_bfloat16* k_tile = k_f.ptr + static_cast<std::size_t>(k0) * c;
        const hip_bfloat16* v_tile = v_f.ptr + static_cast<std::size_t>(k0) * c;

        const rocblas_status st_qk = rocblas_gemm_ex(
            blas, rocblas_operation_transpose, rocblas_operation_none, cur_k,
            cur_q, c, &scale, k_tile, rocblas_datatype_bf16_r, c, q_tile,
            rocblas_datatype_bf16_r, c, &beta0, d_s_tile,
            rocblas_datatype_f32_r, cur_k, d_s_tile, rocblas_datatype_f32_r,
            cur_k, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st_qk != rocblas_status_success) {
          free_scratch();
          if (error)
            *error = "rocblas_gemm_ex QK failed in VAE mid_block attention";
          return false;
        }

        hipLaunchKernelGGL(OnlineSoftmaxTileKernel, dim3(cur_q), dim3(256), 0,
                           0, d_s_tile, p_tile.ptr, d_m, d_l, d_corr, cur_q,
                           cur_k);

        const rocblas_status st_pv = rocblas_gemm_ex(
            blas, rocblas_operation_none, rocblas_operation_none, c, cur_q,
            cur_k, &alpha1, v_tile, rocblas_datatype_bf16_r, c, p_tile.ptr,
            rocblas_datatype_bf16_r, cur_k, &beta0, o_tile.ptr,
            rocblas_datatype_bf16_r, c, o_tile.ptr, rocblas_datatype_bf16_r, c,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st_pv != rocblas_status_success) {
          free_scratch();
          if (error)
            *error = "rocblas_gemm_ex PV failed in VAE mid_block attention";
          return false;
        }

        const std::size_t cur_qc = static_cast<std::size_t>(cur_q) * c;
        hipLaunchKernelGGL(AccumulateOnlineAttnKernel,
                           dim3(static_cast<int>((cur_qc + 255) / 256)),
                           dim3(256), 0, 0, d_o_acc, o_tile.ptr, d_corr, cur_q,
                           c);
      }

      const std::size_t cur_qc = static_cast<std::size_t>(cur_q) * c;
      hipLaunchKernelGGL(FinalizeOnlineAttnKernel,
                         dim3(static_cast<int>((cur_qc + 255) / 256)),
                         dim3(256), 0, 0, d_o_acc, d_l,
                         attn_f.ptr + static_cast<std::size_t>(q0) * c, cur_q,
                         c);
    }

    if (!linear_nc(attn_f, wo, bo, &proj_f)) {
      free_scratch();
      return false;
    }
    hipLaunchKernelGGL(ScatterTokenMajorResidualKernel, dim3(grid_nc),
                       dim3(256), 0, 0, in.ptr, proj_f.ptr, out->ptr, c, t, ft,
                       hw);
  }

  free_scratch();
  return true;
}

}  // namespace

bool VaeEncodeVideoHip(const ModelInventory& inv, rocblas_handle blas,
                       const std::vector<std::uint8_t>& rgb24, int t, int h,
                       int w, hip_bfloat16** d_latent_out, int* t_lat_out,
                       int* h_lat_out, int* w_lat_out, std::string* error,
                       VaeWeightCache* cache) {
  VaeWeightCache local_cache;
  if (!cache)
    cache = &local_cache;
  const std::size_t pix_total = static_cast<std::size_t>(t) * h * w;
  std::uint8_t* d_rgb = nullptr;
  if (hipMalloc(&d_rgb, rgb24.size()) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for RGB24 input";
    return false;
  }
  (void)hipMemcpy(d_rgb, rgb24.data(), rgb24.size(), hipMemcpyHostToDevice);

  GpuBuf cur;
  if (!cur.Alloc(3 * pix_total, error)) {
    (void)hipFree(d_rgb);
    return false;
  }
  hipLaunchKernelGGL(Rgb24ToVaeInputKernel,
                     dim3(static_cast<int>((pix_total + 255) / 256)), dim3(256),
                     0, 0, d_rgb, cur.ptr, t, h, w);
  (void)hipFree(d_rgb);

  GpuBuf nxt;
  int ct = t, ch = h, cw = w, cc = 128;
  if (!RunConv3d(inv, blas, cache, "encoder.conv_in", cur, ct, ch, cw, 1, 1, 1,
                 &nxt, &ct, &ch, &cw, error))
    return false;
  cur = std::move(nxt);

  const int strides_t[4] = {1, 2, 2, 1};
  const bool has_ds[4] = {true, true, true, false};
  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 2; ++r) {
      const std::string pfx = "encoder.down_blocks." + std::to_string(b) +
                              ".resnets." + std::to_string(r);
      if (!RunResnet3d(inv, blas, cache, pfx, cur, cc, ct, ch, cw, &nxt, &cc,
                       error))
        return false;
      cur = std::move(nxt);
    }
    if (has_ds[b]) {
      const std::string pfx =
          "encoder.down_blocks." + std::to_string(b) + ".downsamplers.0.conv";
      if (!RunConv3d(inv, blas, cache, pfx, cur, ct, ch, cw, strides_t[b], 2, 2,
                     &nxt, &ct, &ch, &cw, error))
        return false;
      cur = std::move(nxt);
    }
  }

  if (!RunResnet3d(inv, blas, cache, "encoder.mid_block.resnets.0", cur, cc, ct,
                   ch, cw, &nxt, &cc, error))
    return false;
  cur = std::move(nxt);
  if (!RunMidAttention3d(inv, blas, cache, "encoder.mid_block.attentions.0",
                         cur, cc, ct, ch, cw, &nxt, error))
    return false;
  cur = std::move(nxt);
  if (!RunResnet3d(inv, blas, cache, "encoder.mid_block.resnets.1", cur, cc, ct,
                   ch, cw, &nxt, &cc, error))
    return false;
  cur = std::move(nxt);

  if (!RunGroupNormSilu(inv, cache, "encoder.conv_norm_out", cur, cc, ct, ch,
                        cw, true, &nxt, error))
    return false;
  cur = std::move(nxt);
  if (!RunConv3d(inv, blas, cache, "encoder.conv_out", cur, ct, ch, cw, 1, 1, 1,
                 &nxt, &ct, &ch, &cw, error))
    return false;

  const std::size_t lat_elems = static_cast<std::size_t>(16) * ct * ch * cw;
  if (hipMalloc(d_latent_out, lat_elems * sizeof(hip_bfloat16)) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for VAE latent";
    return false;
  }
  (void)hipMemcpy(*d_latent_out, nxt.ptr, lat_elems * sizeof(hip_bfloat16),
                  hipMemcpyDeviceToDevice);
  hipLaunchKernelGGL(ScaleInPlaceKernel,
                     dim3(static_cast<int>((lat_elems + 255) / 256)), dim3(256),
                     0, 0, *d_latent_out, kVaeScale, lat_elems);

  *t_lat_out = ct;
  *h_lat_out = ch;
  *w_lat_out = cw;
  return true;
}

bool VaeDecodeVideoHip(const ModelInventory& inv, rocblas_handle blas,
                       const hip_bfloat16* d_latent, int t_lat, int h_lat,
                       int w_lat, int target_t, int target_h, int target_w,
                       std::vector<std::uint8_t>* rgb24_out, std::string* error,
                       VaeWeightCache* cache) {
  VaeWeightCache local_cache;
  if (!cache)
    cache = &local_cache;
  const std::size_t lat_elems =
      static_cast<std::size_t>(16) * t_lat * h_lat * w_lat;
  GpuBuf z_buf, cur, nxt;
  if (!z_buf.Alloc(lat_elems, error))
    return false;
  (void)hipMemcpy(z_buf.ptr, d_latent, lat_elems * sizeof(hip_bfloat16),
                  hipMemcpyDeviceToDevice);
  hipLaunchKernelGGL(ScaleInPlaceKernel,
                     dim3(static_cast<int>((lat_elems + 255) / 256)), dim3(256),
                     0, 0, z_buf.ptr, 1.0f / kVaeScale, lat_elems);

  int ct = t_lat, ch = h_lat, cw = w_lat, cc = 512;
  if (!RunConv3d(inv, blas, cache, "decoder.conv_in", z_buf, ct, ch, cw, 1, 1,
                 1, &cur, &ct, &ch, &cw, error))
    return false;
  if (!RunResnet3d(inv, blas, cache, "decoder.mid_block.resnets.0", cur, cc, ct,
                   ch, cw, &nxt, &cc, error))
    return false;
  cur = std::move(nxt);
  if (!RunMidAttention3d(inv, blas, cache, "decoder.mid_block.attentions.0",
                         cur, cc, ct, ch, cw, &nxt, error))
    return false;
  cur = std::move(nxt);
  if (!RunResnet3d(inv, blas, cache, "decoder.mid_block.resnets.1", cur, cc, ct,
                   ch, cw, &nxt, &cc, error))
    return false;
  cur = std::move(nxt);

  const int up_st[4] = {2, 2, 1, 1};
  const bool has_up[4] = {true, true, true, false};
  for (int b = 0; b < 4; ++b) {
    for (int r = 0; r < 3; ++r) {
      const std::string pfx = "decoder.up_blocks." + std::to_string(b) +
                              ".resnets." + std::to_string(r);
      if (!RunResnet3d(inv, blas, cache, pfx, cur, cc, ct, ch, cw, &nxt, &cc,
                       error))
        return false;
      cur = std::move(nxt);
    }
    if (has_up[b]) {
      const std::string up_pfx =
          "decoder.up_blocks." + std::to_string(b) + ".upsamplers.0";
      int dummy_t, dummy_h, dummy_w;
      if (!RunConv3d(inv, blas, cache, up_pfx + ".upscale_conv", cur, ct, ch,
                     cw, 1, 1, 1, &nxt, &dummy_t, &dummy_h, &dummy_w, error))
        return false;
      const int st = up_st[b];
      const int next_t = (st == 1) ? ct : std::max(1, ct * st - 1);
      const int next_h = ch * 2;
      const int next_w = cw * 2;
      const std::size_t d2s_elems =
          static_cast<std::size_t>(cc) * next_t * next_h * next_w;
      if (!cur.Alloc(d2s_elems, error))
        return false;
      hipLaunchKernelGGL(
          DepthToSpace3dKernel, dim3(static_cast<int>((d2s_elems + 255) / 256)),
          dim3(256), 0, 0, nxt.ptr, cur.ptr, cc, ct, ch, cw, st, 2, 2, next_t);
      ct = next_t;
      ch = next_h;
      cw = next_w;
      if (!RunConv3d(inv, blas, cache, up_pfx + ".conv", cur, ct, ch, cw, 1, 1,
                     1, &nxt, &ct, &ch, &cw, error))
        return false;
      cur = std::move(nxt);
    }
  }

  if (!RunGroupNormSilu(inv, cache, "decoder.conv_norm_out", cur, cc, ct, ch,
                        cw, true, &nxt, error))
    return false;
  cur = std::move(nxt);
  if (!RunConv3d(inv, blas, cache, "decoder.conv_out", cur, ct, ch, cw, 1, 1, 1,
                 &nxt, &ct, &ch, &cw, error))
    return false;

  const int out_t = std::min(ct, target_t);
  const std::size_t out_pix =
      static_cast<std::size_t>(out_t) * target_h * target_w;
  std::uint8_t* d_rgb = nullptr;
  if (hipMalloc(&d_rgb, out_pix * 3) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for RGB24 output";
    return false;
  }
  hipLaunchKernelGGL(VaeOutputToRgb24Kernel,
                     dim3(static_cast<int>((out_pix + 255) / 256)), dim3(256),
                     0, 0, nxt.ptr, d_rgb, ct, out_t, target_h, target_w);
  rgb24_out->resize(out_pix * 3);
  (void)hipMemcpy(rgb24_out->data(), d_rgb, out_pix * 3, hipMemcpyDeviceToHost);
  (void)hipFree(d_rgb);
  if (std::getenv("GUFO_VAE_PROF")) {
    std::fprintf(stderr, "[vae_prof] im2col_ms=%.1f gemm_ms=%.1f gn_ms=%.1f\n",
                 cache->im2col_ms, cache->gemm_ms, cache->gn_ms);
  }
  return true;
}

}  // namespace gufo::seedvr2
