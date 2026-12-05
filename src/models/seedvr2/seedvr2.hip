#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/seedvr2/generation.hpp"
#include "src/models/seedvr2/media.hpp"
#include "src/models/seedvr2/vae_hip.hpp"
#include "src/models/seedvr2/weights.hpp"

namespace gufo::seedvr2 {
namespace {

struct HipBuf {
  hip_bfloat16* ptr{nullptr};
  std::size_t elems{0};
  std::size_t cap{0};
  HipBuf() = default;
  ~HipBuf() { Reset(); }
  HipBuf(const HipBuf&) = delete;
  HipBuf& operator=(const HipBuf&) = delete;
  HipBuf(HipBuf&& o) noexcept : ptr(o.ptr), elems(o.elems), cap(o.cap) {
    o.ptr = nullptr;
    o.elems = 0;
    o.cap = 0;
  }
  HipBuf& operator=(HipBuf&& o) noexcept {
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

struct HipRawBuf {
  std::uint8_t* ptr{nullptr};
  std::size_t cap{0};
  ~HipRawBuf() {
    if (ptr)
      (void)hipFree(ptr);
  }
  bool Ensure(std::size_t n, std::string* error) {
    if (n <= cap && ptr != nullptr)
      return true;
    if (ptr)
      (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (n == 0)
      return true;
    const hipError_t err = hipMalloc(&ptr, n);
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMalloc: ") + hipGetErrorString(err);
      ptr = nullptr;
      return false;
    }
    cap = n;
    return true;
  }
};

struct HipFloatBuf {
  float* ptr{nullptr};
  std::size_t elems{0};
  std::size_t cap{0};
  HipFloatBuf() = default;
  ~HipFloatBuf() { Reset(); }
  HipFloatBuf(const HipFloatBuf&) = delete;
  HipFloatBuf& operator=(const HipFloatBuf&) = delete;
  HipFloatBuf(HipFloatBuf&& o) noexcept
      : ptr(o.ptr), elems(o.elems), cap(o.cap) {
    o.ptr = nullptr;
    o.elems = 0;
    o.cap = 0;
  }
  HipFloatBuf& operator=(HipFloatBuf&& o) noexcept {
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
    const hipError_t err = hipMalloc(&ptr, n * sizeof(float));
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

struct SwinWindow {
  int offset{0};
  int len{0};
  int wt{0};
  int wh{0};
  int ww{0};
};

struct SwinPlan {
  std::vector<SwinWindow> windows;
  std::vector<int> host_win_to_global;
  int* d_win_to_global{nullptr};
  int max_win_len{0};

  SwinPlan() = default;
  ~SwinPlan() { Reset(); }
  SwinPlan(const SwinPlan&) = delete;
  SwinPlan& operator=(const SwinPlan&) = delete;
  SwinPlan(SwinPlan&& o) noexcept
      : windows(std::move(o.windows)),
        host_win_to_global(std::move(o.host_win_to_global)),
        d_win_to_global(o.d_win_to_global),
        max_win_len(o.max_win_len) {
    o.d_win_to_global = nullptr;
    o.max_win_len = 0;
  }
  SwinPlan& operator=(SwinPlan&& o) noexcept {
    if (this != &o) {
      Reset();
      windows = std::move(o.windows);
      host_win_to_global = std::move(o.host_win_to_global);
      d_win_to_global = o.d_win_to_global;
      max_win_len = o.max_win_len;
      o.d_win_to_global = nullptr;
      o.max_win_len = 0;
    }
    return *this;
  }
  void Reset() {
    if (d_win_to_global)
      (void)hipFree(d_win_to_global);
    d_win_to_global = nullptr;
    windows.clear();
    host_win_to_global.clear();
    max_win_len = 0;
  }
};

bool BuildSwinPlan(int t, int h, int w, bool shifted, SwinPlan* plan,
                   std::string* error) {
  plan->Reset();
  const double scale =
      std::sqrt((45.0 * 80.0) / static_cast<double>(std::max(1, h * w)));
  const int resized_h = std::max(1, static_cast<int>(std::lround(h * scale)));
  const int resized_w = std::max(1, static_cast<int>(std::lround(w * scale)));
  const int wh = std::max(1, static_cast<int>(std::ceil(resized_h / 3.0)));
  const int ww = std::max(1, static_cast<int>(std::ceil(resized_w / 3.0)));
  const int wt = std::min(
      t, std::max(4, static_cast<int>(std::ceil(std::min(t, 30) / 4.0))));

  double st = 0.0, sh = 0.0, sw = 0.0;
  int nt = 1, nh = 1, nw = 1;
  if (!shifted) {
    nt = (t + wt - 1) / wt;
    nh = (h + wh - 1) / wh;
    nw = (w + ww - 1) / ww;
  } else {
    st = (wt < t) ? 0.5 : 0.0;
    sh = (wh < h) ? 0.5 : 0.0;
    sw = (ww < w) ? 0.5 : 0.0;
    nt = (st > 0.0) ? (static_cast<int>(std::ceil((t - st) / wt)) + 1) : 1;
    nh = (sh > 0.0) ? (static_cast<int>(std::ceil((h - sh) / wh)) + 1) : 1;
    nw = (sw > 0.0) ? (static_cast<int>(std::ceil((w - sw) / ww)) + 1) : 1;
  }

  plan->host_win_to_global.reserve(static_cast<std::size_t>(t) * h * w);
  for (int iw = 0; iw < nw; ++iw) {
    const int w0 =
        shifted ? std::max(static_cast<int>((iw - sw) * ww), 0) : (iw * ww);
    const int w1 = shifted ? std::min(static_cast<int>((iw - sw + 1) * ww), w)
                           : std::min((iw + 1) * ww, w);
    if (w1 <= w0)
      continue;
    for (int ih = 0; ih < nh; ++ih) {
      const int h0 =
          shifted ? std::max(static_cast<int>((ih - sh) * wh), 0) : (ih * wh);
      const int h1 = shifted ? std::min(static_cast<int>((ih - sh + 1) * wh), h)
                             : std::min((ih + 1) * wh, h);
      if (h1 <= h0)
        continue;
      for (int it = 0; it < nt; ++it) {
        const int t0 =
            shifted ? std::max(static_cast<int>((it - st) * wt), 0) : (it * wt);
        const int t1 = shifted
                           ? std::min(static_cast<int>((it - st + 1) * wt), t)
                           : std::min((it + 1) * wt, t);
        if (t1 <= t0)
          continue;

        SwinWindow win;
        win.offset = static_cast<int>(plan->host_win_to_global.size());
        win.wt = t1 - t0;
        win.wh = h1 - h0;
        win.ww = w1 - w0;
        win.len = win.wt * win.wh * win.ww;
        for (int pt = t0; pt < t1; ++pt) {
          for (int ph = h0; ph < h1; ++ph) {
            for (int pw = w0; pw < w1; ++pw) {
              plan->host_win_to_global.push_back((pt * h + ph) * w + pw);
            }
          }
        }
        plan->max_win_len = std::max(plan->max_win_len, win.len);
        plan->windows.push_back(win);
      }
    }
  }

  const std::size_t idx_bytes = plan->host_win_to_global.size() * sizeof(int);
  if (idx_bytes > 0) {
    if (hipMalloc(&plan->d_win_to_global, idx_bytes) != hipSuccess) {
      if (error)
        *error = "hipMalloc failed for Swin window indices";
      plan->d_win_to_global = nullptr;
      return false;
    }
    if (hipMemcpy(plan->d_win_to_global, plan->host_win_to_global.data(),
                  idx_bytes, hipMemcpyHostToDevice) != hipSuccess) {
      if (error)
        *error = "hipMemcpy failed for Swin window indices";
      return false;
    }
  }
  return true;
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

__global__ void Patchify3dKernel(const hip_bfloat16* __restrict__ z_noise,
                                 const hip_bfloat16* __restrict__ z_cond,
                                 hip_bfloat16* __restrict__ tokens, int t_lat,
                                 int h_lat, int w_lat) {
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const int n_tok = t_lat * hp * wp;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * 132)
    return;

  const int tok = static_cast<int>(idx / 132);
  const int feat = static_cast<int>(idx % 132);

  const int pw = tok % wp;
  const int ph = (tok / wp) % hp;
  const int pt = tok / (hp * wp);

  const int sub = feat / 33;
  const int c = feat % 33;
  const int dy = sub / 2;
  const int dx = sub % 2;

  const std::size_t spatial =
      ((static_cast<std::size_t>(pt) * h_lat + (ph * 2 + dy)) * w_lat) +
      (pw * 2 + dx);
  const std::size_t thw = static_cast<std::size_t>(t_lat) * h_lat * w_lat;

  hip_bfloat16 val(1.0f);
  if (c < 16) {
    val = z_noise[static_cast<std::size_t>(c) * thw + spatial];
  } else if (c < 32) {
    val = z_cond[static_cast<std::size_t>(c - 16) * thw + spatial];
  }
  tokens[idx] = val;
}

__global__ void UnpatchifyAndEulerKernel(
    const hip_bfloat16* __restrict__ tokens,
    const hip_bfloat16* __restrict__ z_noise, hip_bfloat16* __restrict__ z_out,
    int t_lat, int h_lat, int w_lat) {
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const std::size_t thw = static_cast<std::size_t>(t_lat) * h_lat * w_lat;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(16) * thw)
    return;

  const int c = static_cast<int>(idx / thw);
  const std::size_t rem = idx % thw;
  const int x = static_cast<int>(rem % w_lat);
  const int y = static_cast<int>((rem / w_lat) % h_lat);
  const int t =
      static_cast<int>(rem / (static_cast<std::size_t>(h_lat) * w_lat));

  const int tok = (t * hp + (y / 2)) * wp + (x / 2);
  const int feat = ((y % 2) * 2 + (x % 2)) * 16 + c;
  const float v_pred =
      static_cast<float>(tokens[static_cast<std::size_t>(tok) * 64 + feat]);
  const float x_t = static_cast<float>(z_noise[idx]);
  z_out[idx] = hip_bfloat16(x_t - v_pred);
}

__global__ void AddBiasRowKernel(hip_bfloat16* __restrict__ y,
                                 const hip_bfloat16* __restrict__ bias,
                                 int n_tok, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * dim)
    return;
  y[idx] = hip_bfloat16(static_cast<float>(y[idx]) +
                        static_cast<float>(bias[idx % dim]));
}

__global__ void SiluInPlaceKernel(hip_bfloat16* __restrict__ x, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float v = static_cast<float>(x[idx]);
  x[idx] = hip_bfloat16(v / (1.0f + expf(-v)));
}

__global__ void AdaLayerNormKernel(const hip_bfloat16* __restrict__ x,
                                   const hip_bfloat16* __restrict__ norm_weight,
                                   const hip_bfloat16* __restrict__ shift,
                                   const hip_bfloat16* __restrict__ scale,
                                   const hip_bfloat16* __restrict__ emb,
                                   int layer_idx, hip_bfloat16* __restrict__ y,
                                   int n_tok, int dim) {
  const int tok = blockIdx.x;
  if (tok >= n_tok)
    return;
  const hip_bfloat16* xr = x + static_cast<std::size_t>(tok) * dim;
  hip_bfloat16* yr = y + static_cast<std::size_t>(tok) * dim;

  __shared__ float s_sq[256];
  float l_sq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = static_cast<float>(xr[i]);
    l_sq += v * v;
  }
  s_sq[threadIdx.x] = l_sq;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(s_sq[0] / static_cast<float>(dim) + 1e-5f);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float norm = static_cast<float>(xr[i]) * inv;
    if (norm_weight)
      norm *= static_cast<float>(norm_weight[i]);
    const float base_sh =
        emb ? static_cast<float>(emb[i * 6 + layer_idx * 3 + 0]) : 0.0f;
    const float base_sc =
        emb ? static_cast<float>(emb[i * 6 + layer_idx * 3 + 1]) : 0.0f;
    const float sc = static_cast<float>(scale[i]) + base_sc;
    const float sh = static_cast<float>(shift[i]) + base_sh;
    yr[i] = hip_bfloat16(norm * sc + sh);
  }
}

__global__ void RmsNormHeadsKernel(hip_bfloat16* __restrict__ qkv,
                                   const hip_bfloat16* __restrict__ w,
                                   int n_tok, int dim, int qkv_offset,
                                   int head_dim) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int num_heads = dim / head_dim;
  if (tok >= n_tok || head >= num_heads)
    return;
  hip_bfloat16* ptr = qkv + static_cast<std::size_t>(tok) * (3 * dim) +
                      qkv_offset + head * head_dim;

  __shared__ float s_sq[128];
  const int tid = threadIdx.x;
  float v = (tid < head_dim) ? static_cast<float>(ptr[tid]) : 0.0f;
  s_sq[tid] = v * v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s)
      s_sq[tid] += s_sq[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(s_sq[0] / static_cast<float>(head_dim) + 1e-5f);
  if (tid < head_dim) {
    ptr[tid] = hip_bfloat16(v * inv * static_cast<float>(w[tid]));
  }
}

__global__ void ApplyWindowRope3dHeadsKernel(
    hip_bfloat16* __restrict__ qkv, int w_len, int dim, int wt, int wh, int ww,
    int qkv_offset, int head_dim, const float* __restrict__ rope_freqs,
    int n_freqs, bool is_mm_rope, int txt_len) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int p = threadIdx.x;
  const int num_heads = dim / head_dim;
  if (tok >= w_len || head >= num_heads || p >= 3 * n_freqs ||
      (2 * p + 1) >= head_dim) {
    return;
  }
  const int pw = tok % ww;
  const int ph = (tok / ww) % wh;
  const int pt = tok / (wh * ww);
  const int axis = p / n_freqs;
  const int j = p % n_freqs;

  float pos = 0.0f;
  if (is_mm_rope) {
    pos = (axis == 0)   ? static_cast<float>(txt_len + pt)
          : (axis == 1) ? static_cast<float>(ph)
                        : static_cast<float>(pw);
  } else {
    const int axis_len = (axis == 0) ? wt : ((axis == 1) ? wh : ww);
    const int axis_idx = (axis == 0) ? pt : ((axis == 1) ? ph : pw);
    pos = (axis_len <= 1) ? -1.0f
                          : (-1.0f + 2.0f * static_cast<float>(axis_idx) /
                                         static_cast<float>(axis_len - 1));
  }
  const float angle = pos * rope_freqs[j];
  const float c = cosf(angle);
  const float s = sinf(angle);
  hip_bfloat16* ptr = qkv + static_cast<std::size_t>(tok) * (3 * dim) +
                      qkv_offset + head * head_dim;
  const float x0 = static_cast<float>(ptr[2 * p]);
  const float x1 = static_cast<float>(ptr[2 * p + 1]);
  ptr[2 * p] = hip_bfloat16(x0 * c - x1 * s);
  ptr[2 * p + 1] = hip_bfloat16(x0 * s + x1 * c);
}

__global__ void ApplyTxtRopeHeadsKernel(hip_bfloat16* __restrict__ qkv,
                                        int txt_len, int dim, int qkv_offset,
                                        int head_dim,
                                        const float* __restrict__ rope_freqs,
                                        int n_freqs) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int p = threadIdx.x;
  const int num_heads = dim / head_dim;
  if (tok >= txt_len || head >= num_heads || p >= 3 * n_freqs ||
      (2 * p + 1) >= head_dim) {
    return;
  }
  const int j = p % n_freqs;
  const float angle = static_cast<float>(tok) * rope_freqs[j];
  const float c = cosf(angle);
  const float s = sinf(angle);
  hip_bfloat16* ptr = qkv + static_cast<std::size_t>(tok) * (3 * dim) +
                      qkv_offset + head * head_dim;
  const float x0 = static_cast<float>(ptr[2 * p]);
  const float x1 = static_cast<float>(ptr[2 * p + 1]);
  ptr[2 * p] = hip_bfloat16(x0 * c - x1 * s);
  ptr[2 * p + 1] = hip_bfloat16(x0 * s + x1 * c);
}

__global__ void GatherRowsKernel(const hip_bfloat16* __restrict__ src,
                                 const int* __restrict__ row_indices,
                                 hip_bfloat16* __restrict__ dst, int n_rows,
                                 int row_elems) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n_rows) * row_elems;
  if (idx >= total)
    return;
  const int r = static_cast<int>(idx / row_elems);
  const int c = static_cast<int>(idx % row_elems);
  const int src_r = row_indices[r];
  dst[idx] = src[static_cast<std::size_t>(src_r) * row_elems + c];
}

__global__ void ScatterRowsKernel(const hip_bfloat16* __restrict__ src,
                                  const int* __restrict__ row_indices,
                                  hip_bfloat16* __restrict__ dst, int n_rows,
                                  int row_elems) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(n_rows) * row_elems;
  if (idx >= total)
    return;
  const int r = static_cast<int>(idx / row_elems);
  const int c = static_cast<int>(idx % row_elems);
  const int dst_r = row_indices[r];
  dst[static_cast<std::size_t>(dst_r) * row_elems + c] = src[idx];
}

__global__ void AccumulateBf16ToFloatKernel(
    const hip_bfloat16* __restrict__ src, float* __restrict__ dst,
    std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] += static_cast<float>(src[idx]);
}

__global__ void ScaleFloatToBf16Kernel(const float* __restrict__ src,
                                       hip_bfloat16* __restrict__ dst,
                                       float scale, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] = hip_bfloat16(src[idx] * scale);
}

__global__ void RowSoftmaxFp32ToBf16Kernel(const float* __restrict__ s,
                                           hip_bfloat16* __restrict__ p,
                                           int num_rows, int row_len) {
  const int row = blockIdx.x;
  if (row >= num_rows)
    return;
  const float* s_row = s + static_cast<std::size_t>(row) * row_len;
  hip_bfloat16* p_row = p + static_cast<std::size_t>(row) * row_len;

  __shared__ float s_buf[256];
  const int tid = threadIdx.x;
  float local_max = -1e30f;
  for (int i = tid; i < row_len; i += blockDim.x) {
    local_max = fmaxf(local_max, s_row[i]);
  }
  s_buf[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + stride]);
    __syncthreads();
  }
  const float max_v = s_buf[0];

  float local_sum = 0.0f;
  for (int i = tid; i < row_len; i += blockDim.x) {
    local_sum += expf(s_row[i] - max_v);
  }
  s_buf[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_buf[tid] += s_buf[tid + stride];
    __syncthreads();
  }
  const float inv_sum = 1.0f / fmaxf(s_buf[0], 1e-6f);
  for (int i = tid; i < row_len; i += blockDim.x) {
    p_row[i] = hip_bfloat16(expf(s_row[i] - max_v) * inv_sum);
  }
}

bool RunSwinAttention(rocblas_handle blas, const HipBuf& qkv,
                      const HipBuf& txt_qkv, int txt_len, const SwinPlan& plan,
                      HipBuf* attn_ctx, HipBuf* txt_attn_ctx,
                      HipFloatBuf* txt_attn_acc, HipBuf* win_qkv,
                      HipBuf* win_out, HipFloatBuf* s_f32, HipBuf* p_buf,
                      int dim, int num_heads, int head_dim,
                      const float* d_rope_freqs, int n_freqs, bool is_mm_rope,
                      std::string* error) {
  const int max_l = plan.max_win_len + txt_len;
  if (!win_qkv->Alloc(static_cast<std::size_t>(max_l) * 3 * dim, error) ||
      !win_out->Alloc(static_cast<std::size_t>(max_l) * dim, error) ||
      !s_f32->Alloc(static_cast<std::size_t>(num_heads) * max_l * max_l,
                    error) ||
      !p_buf->Alloc(static_cast<std::size_t>(num_heads) * max_l * max_l,
                    error) ||
      !txt_attn_acc->Alloc(static_cast<std::size_t>(txt_len) * dim, error) ||
      !txt_attn_ctx->Alloc(static_cast<std::size_t>(txt_len) * dim, error)) {
    return false;
  }
  (void)hipMemsetAsync(txt_attn_acc->ptr, 0,
                       static_cast<std::size_t>(txt_len) * dim * sizeof(float),
                       0);

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;

  for (const auto& win : plan.windows) {
    const std::size_t vid_qkv_elems =
        static_cast<std::size_t>(win.len) * 3 * dim;
    hipLaunchKernelGGL(
        GatherRowsKernel, dim3(static_cast<int>((vid_qkv_elems + 255) / 256)),
        dim3(256), 0, 0, qkv.ptr, plan.d_win_to_global + win.offset,
        win_qkv->ptr, win.len, 3 * dim);

    hipLaunchKernelGGL(ApplyWindowRope3dHeadsKernel, dim3(win.len, num_heads),
                       dim3(64), 0, 0, win_qkv->ptr, win.len, dim, win.wt,
                       win.wh, win.ww, 0, head_dim, d_rope_freqs, n_freqs,
                       is_mm_rope, txt_len);
    hipLaunchKernelGGL(ApplyWindowRope3dHeadsKernel, dim3(win.len, num_heads),
                       dim3(64), 0, 0, win_qkv->ptr, win.len, dim, win.wt,
                       win.wh, win.ww, dim, head_dim, d_rope_freqs, n_freqs,
                       is_mm_rope, txt_len);

    if (txt_len > 0) {
      (void)hipMemcpyAsync(
          win_qkv->ptr + vid_qkv_elems, txt_qkv.ptr,
          static_cast<std::size_t>(txt_len) * 3 * dim * sizeof(hip_bfloat16),
          hipMemcpyDeviceToDevice, 0);
    }

    const int l_tot = win.len + txt_len;
    const hip_bfloat16* q_ptr = win_qkv->ptr;
    const hip_bfloat16* k_ptr = q_ptr + dim;
    const hip_bfloat16* v_ptr = q_ptr + 2 * dim;

    const rocblas_status st1 = rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none, l_tot, l_tot,
        head_dim, &scale, k_ptr, rocblas_datatype_bf16_r, 3 * dim, head_dim,
        q_ptr, rocblas_datatype_bf16_r, 3 * dim, head_dim, &beta0, s_f32->ptr,
        rocblas_datatype_f32_r, l_tot,
        static_cast<rocblas_stride>(l_tot) * l_tot, s_f32->ptr,
        rocblas_datatype_f32_r, l_tot,
        static_cast<rocblas_stride>(l_tot) * l_tot, num_heads,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st1 != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_strided_batched_ex QK failed";
      return false;
    }

    hipLaunchKernelGGL(RowSoftmaxFp32ToBf16Kernel, dim3(num_heads * l_tot),
                       dim3(256), 0, 0, s_f32->ptr, p_buf->ptr,
                       num_heads * l_tot, l_tot);

    const rocblas_status st2 = rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_none, rocblas_operation_none, head_dim, l_tot,
        l_tot, &alpha1, v_ptr, rocblas_datatype_bf16_r, 3 * dim, head_dim,
        p_buf->ptr, rocblas_datatype_bf16_r, l_tot,
        static_cast<rocblas_stride>(l_tot) * l_tot, &beta0, win_out->ptr,
        rocblas_datatype_bf16_r, dim, head_dim, win_out->ptr,
        rocblas_datatype_bf16_r, dim, head_dim, num_heads,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st2 != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_strided_batched_ex SV failed";
      return false;
    }

    const std::size_t vid_out_elems = static_cast<std::size_t>(win.len) * dim;
    hipLaunchKernelGGL(
        ScatterRowsKernel, dim3(static_cast<int>((vid_out_elems + 255) / 256)),
        dim3(256), 0, 0, win_out->ptr, plan.d_win_to_global + win.offset,
        attn_ctx->ptr, win.len, dim);

    if (txt_len > 0) {
      const std::size_t txt_elems = static_cast<std::size_t>(txt_len) * dim;
      hipLaunchKernelGGL(AccumulateBf16ToFloatKernel,
                         dim3(static_cast<int>((txt_elems + 255) / 256)),
                         dim3(256), 0, 0, win_out->ptr + vid_out_elems,
                         txt_attn_acc->ptr, txt_elems);
    }
  }

  if (txt_len > 0) {
    const std::size_t txt_elems = static_cast<std::size_t>(txt_len) * dim;
    const float inv_win = 1.0f / static_cast<float>(std::max<std::size_t>(
                                     1, plan.windows.size()));
    hipLaunchKernelGGL(ScaleFloatToBf16Kernel,
                       dim3(static_cast<int>((txt_elems + 255) / 256)),
                       dim3(256), 0, 0, txt_attn_acc->ptr, txt_attn_ctx->ptr,
                       inv_win, txt_elems);
  }
  return true;
}

__global__ void SwiGluMulKernel(const hip_bfloat16* __restrict__ gate,
                                hip_bfloat16* __restrict__ up, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float g = static_cast<float>(gate[idx]);
  const float silu_g = g / (1.0f + expf(-g));
  up[idx] = hip_bfloat16(silu_g * static_cast<float>(up[idx]));
}

__global__ void GeluInPlaceKernel(hip_bfloat16* __restrict__ x, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const float v = static_cast<float>(x[idx]);
  const float cdf =
      0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
  x[idx] = hip_bfloat16(v * cdf);
}

__global__ void GatedResidualKernel(hip_bfloat16* __restrict__ x,
                                    const hip_bfloat16* __restrict__ delta,
                                    const hip_bfloat16* __restrict__ gate,
                                    const hip_bfloat16* __restrict__ emb,
                                    int layer_idx, int n_tok, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * dim)
    return;
  const int c = static_cast<int>(idx % dim);
  const float base_g =
      emb ? static_cast<float>(emb[c * 6 + layer_idx * 3 + 2]) : 0.0f;
  const float g = static_cast<float>(gate[c]) + base_g;
  x[idx] = hip_bfloat16(static_cast<float>(x[idx]) +
                        g * static_cast<float>(delta[idx]));
}

bool LoadDitBf16(const ModelInventory& inv, const std::string& name,
                 HipBuf* out, std::string* error,
                 HipRawBuf* scratch_buf = nullptr) {
  const auto* e = inv.FindDitTensor(name);
  if (!e) {
    if (error)
      *error = "missing SeedVR2 DiT tensor: " + name;
    return false;
  }
  if (!inv.dit_data_base()) {
    if (error)
      *error = "null SeedVR2 DiT tensor data: " + name;
    return false;
  }
  const std::uint8_t* src = inv.dit_data_base() + e->data_offset;
  if (e->dtype == "BF16") {
    const std::size_t n = e->data_bytes / sizeof(hip_bfloat16);
    if (!out->Alloc(n, error))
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
    const std::size_t n = e->data_bytes / sizeof(__half);
    HipRawBuf local_sc;
    HipRawBuf* scratch = scratch_buf ? scratch_buf : &local_sc;
    if (!scratch->Ensure(e->data_bytes, error))
      return false;
    const hipError_t err =
        hipMemcpy(scratch->ptr, src, e->data_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMemcpy: ") + hipGetErrorString(err);
      return false;
    }
    if (!out->Alloc(n, error))
      return false;
    hipLaunchKernelGGL(
        Fp16ToBf16Kernel, dim3(static_cast<int>((n + 255) / 256)), dim3(256), 0,
        0, reinterpret_cast<const __half*>(scratch->ptr), out->ptr, n);
    return true;
  }
  if (e->dtype == "F32") {
    const std::size_t n = e->data_bytes / sizeof(float);
    HipRawBuf local_sc;
    HipRawBuf* scratch = scratch_buf ? scratch_buf : &local_sc;
    if (!scratch->Ensure(e->data_bytes, error))
      return false;
    const hipError_t err =
        hipMemcpy(scratch->ptr, src, e->data_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      if (error)
        *error = std::string("hipMemcpy: ") + hipGetErrorString(err);
      return false;
    }
    if (!out->Alloc(n, error))
      return false;
    hipLaunchKernelGGL(
        Fp32ToBf16Kernel, dim3(static_cast<int>((n + 255) / 256)), dim3(256), 0,
        0, reinterpret_cast<const float*>(scratch->ptr), out->ptr, n);
    return true;
  }
  if (error) {
    *error = "unsupported SeedVR2 DiT tensor dtype: " + e->dtype + " (" + name +
             "); expected BF16, F16, or F32";
  }
  return false;
}

bool LoadDitFloatArray(const ModelInventory& inv, const std::string& name,
                       HipFloatBuf* out, int* count_out, std::string* error) {
  const auto* e = inv.FindDitTensor(name);
  if (!e || !inv.dit_data_base()) {
    if (error)
      *error = "missing SeedVR2 DiT tensor: " + name;
    return false;
  }
  const std::uint8_t* src = inv.dit_data_base() + e->data_offset;
  std::vector<float> host;
  if (e->dtype == "F32") {
    const std::size_t n = e->data_bytes / sizeof(float);
    host.resize(n);
    std::memcpy(host.data(), src, e->data_bytes);
  } else if (e->dtype == "F16") {
    const std::size_t n = e->data_bytes / sizeof(__half);
    host.resize(n);
    const __half* h_src = reinterpret_cast<const __half*>(src);
    for (std::size_t i = 0; i < n; ++i)
      host[i] = __half2float(h_src[i]);
  } else if (e->dtype == "BF16") {
    const std::size_t n = e->data_bytes / sizeof(hip_bfloat16);
    host.resize(n);
    const hip_bfloat16* bf_src = reinterpret_cast<const hip_bfloat16*>(src);
    for (std::size_t i = 0; i < n; ++i)
      host[i] = static_cast<float>(bf_src[i]);
  } else {
    if (error)
      *error = "unsupported SeedVR2 DiT float array dtype: " + e->dtype + " (" +
               name + ")";
    return false;
  }
  if (!out->Alloc(host.size(), error))
    return false;
  if (hipMemcpy(out->ptr, host.data(), host.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error)
      *error = "hipMemcpy failed for " + name;
    return false;
  }
  if (count_out)
    *count_out = static_cast<int>(host.size());
  return true;
}

// Computes Y[n_tok, out_dim] = X[n_tok, in_dim] * W[in_dim, out_dim] + bias
// Note: PyTorch/safetensors stores weights row-major [out_dim, in_dim] where
// in_dim is fastest-moving (col-major W[in_dim, out_dim] == row-major
// W^T[out_dim, in_dim]).
bool LinearDit(const ModelInventory& inv, rocblas_handle blas,
               const std::string& w_name, const std::string& b_name,
               const HipBuf& x, int n_tok, int in_dim, int out_dim, HipBuf* y,
               std::string* error) {
  HipBuf w;
  if (!LoadDitBf16(inv, w_name, &w, error))
    return false;
  if (!y->Alloc(static_cast<std::size_t>(n_tok) * out_dim, error))
    return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Col-major: Y^T[out_dim, n_tok] = W_cm^T[out_dim, in_dim] * X^T[in_dim,
  // n_tok]
  const rocblas_status st = rocblas_gemm_ex(
      blas, rocblas_operation_transpose, rocblas_operation_none, out_dim, n_tok,
      in_dim, &alpha, w.ptr, rocblas_datatype_bf16_r, in_dim, x.ptr,
      rocblas_datatype_bf16_r, in_dim, &beta, y->ptr, rocblas_datatype_bf16_r,
      out_dim, y->ptr, rocblas_datatype_bf16_r, out_dim, rocblas_datatype_f32_r,
      rocblas_gemm_algo_standard, 0, 0);
  if (st != rocblas_status_success) {
    if (error)
      *error = "rocblas_gemm_ex failed for " + w_name;
    return false;
  }
  if (!b_name.empty() && inv.HasDitTensor(b_name)) {
    HipBuf b;
    if (!LoadDitBf16(inv, b_name, &b, error))
      return false;
    const std::size_t total = static_cast<std::size_t>(n_tok) * out_dim;
    hipLaunchKernelGGL(AddBiasRowKernel,
                       dim3(static_cast<int>((total + 255) / 256)), dim3(256),
                       0, 0, y->ptr, b.ptr, n_tok, out_dim);
  }
  return true;
}

bool LoadPosEmbPtBf16(const std::filesystem::path& path,
                      std::vector<hip_bfloat16>* out, int* txt_len_out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs)
    return false;
  const std::streamsize sz = ifs.tellg();
  if (sz <= 30)
    return false;
  ifs.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz))
    return false;

  auto read_u16 = [&](std::size_t p) -> std::uint16_t {
    return static_cast<std::uint16_t>(bytes[p]) |
           (static_cast<std::uint16_t>(bytes[p + 1]) << 8);
  };
  auto read_u32 = [&](std::size_t p) -> std::uint32_t {
    return static_cast<std::uint32_t>(bytes[p]) |
           (static_cast<std::uint32_t>(bytes[p + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[p + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[p + 3]) << 24);
  };

  constexpr std::size_t kPosEmbStride = 5120 * sizeof(hip_bfloat16);
  if (bytes.size() < 22)
    return false;
  const std::size_t min_eocd =
      (bytes.size() > 65557) ? (bytes.size() - 65557) : 0;
  std::size_t eocd = bytes.size() - 22;
  bool found_eocd = false;
  while (true) {
    if (read_u32(eocd) == 0x06054b50U) {
      found_eocd = true;
      break;
    }
    if (eocd == min_eocd)
      break;
    --eocd;
  }
  if (!found_eocd)
    return false;

  const std::uint16_t cd_entries = read_u16(eocd + 10);
  const std::uint32_t cd_size = read_u32(eocd + 12);
  const std::uint32_t cd_off = read_u32(eocd + 16);
  if (cd_off > bytes.size() ||
      static_cast<std::size_t>(cd_size) > bytes.size() - cd_off) {
    return false;
  }

  std::size_t p = cd_off;
  for (std::uint16_t i = 0; i < cd_entries; ++i) {
    if (p + 46 > bytes.size() || read_u32(p) != 0x02014b50U)
      return false;
    const std::uint16_t comp_method = read_u16(p + 10);
    const std::uint32_t comp_size = read_u32(p + 20);
    const std::uint32_t uncomp_size = read_u32(p + 24);
    const std::uint16_t name_len = read_u16(p + 28);
    const std::uint16_t extra_len = read_u16(p + 30);
    const std::uint16_t comment_len = read_u16(p + 32);
    const std::uint32_t lfh_off = read_u32(p + 42);
    const std::size_t entry_end =
        p + 46 + static_cast<std::size_t>(name_len) + extra_len + comment_len;
    if (entry_end > bytes.size())
      return false;

    const std::string_view fname(
        reinterpret_cast<const char*>(bytes.data() + p + 46), name_len);
    const bool is_data0 =
        fname == "data/0" ||
        (fname.size() > 7 && fname.substr(fname.size() - 7) == "/data/0");
    if (is_data0) {
      if (comp_method != 0 || uncomp_size != comp_size || uncomp_size == 0 ||
          (uncomp_size % kPosEmbStride) != 0) {
        return false;
      }
      if (static_cast<std::size_t>(lfh_off) + 30 > bytes.size() ||
          read_u32(lfh_off) != 0x04034b50U) {
        return false;
      }
      const std::uint16_t lfh_name_len = read_u16(lfh_off + 26);
      const std::uint16_t lfh_extra_len = read_u16(lfh_off + 28);
      const std::size_t data_off =
          static_cast<std::size_t>(lfh_off) + 30 + lfh_name_len + lfh_extra_len;
      if (data_off > bytes.size() ||
          static_cast<std::size_t>(uncomp_size) > bytes.size() - data_off) {
        return false;
      }
      out->resize(uncomp_size / sizeof(hip_bfloat16));
      std::memcpy(out->data(), bytes.data() + data_off, uncomp_size);
      *txt_len_out = static_cast<int>(uncomp_size / kPosEmbStride);
      return true;
    }
    p = entry_end;
  }
  return false;
}

bool CheckHip(hipError_t err, const char* what, std::string* error) {
  if (err == hipSuccess)
    return true;
  if (error)
    *error = std::string(what) + ": " + hipGetErrorString(err);
  return false;
}

bool CheckRocblas(rocblas_status st, const char* what, std::string* error) {
  if (st == rocblas_status_success)
    return true;
  if (error) {
    *error = std::string(what) +
             " (rocblas_status=" + std::to_string(static_cast<int>(st)) + ")";
  }
  return false;
}

}  // namespace

bool UpscaleVideo(const GenerationRequest& request,
                  const CancellationToken* token, GenerationProgress progress,
                  void* progress_opaque, GenerationTelemetry* telemetry,
                  std::string* error) {
  const auto t_start = std::chrono::steady_clock::now();
  if (request.reference_videos.empty() ||
      !std::filesystem::is_regular_file(request.reference_videos[0])) {
    if (error) {
      *error = "SeedVR2 requires an input video in reference_videos[0]";
    }
    return false;
  }
  if (request.output_path.empty()) {
    if (error)
      *error = "SeedVR2 requires a destination output_path";
    return false;
  }

  if (progress)
    progress("inventory", 0, 100, progress_opaque);
  const auto t_inv0 = std::chrono::steady_clock::now();
  const auto contains_ci = [](std::string_view hay, std::string_view needle) {
    if (needle.size() > hay.size())
      return false;
    for (std::size_t i = 0; i + needle.size() <= hay.size(); ++i) {
      bool ok = true;
      for (std::size_t j = 0; j < needle.size(); ++j) {
        const unsigned char a = static_cast<unsigned char>(hay[i + j]);
        const unsigned char b = static_cast<unsigned char>(needle[j]);
        const unsigned char la = (a >= 'A' && a <= 'Z') ? (a + 32) : a;
        const unsigned char lb = (b >= 'A' && b <= 'Z') ? (b + 32) : b;
        if (la != lb) {
          ok = false;
          break;
        }
      }
      if (ok)
        return true;
    }
    return false;
  };
  const std::string variant_hint =
      (contains_ci(request.prompt, "7b") ||
       contains_ci(request.parameters.preset, "7b"))
          ? "7b"
          : "3b";
  auto inv =
      ModelInventory::Inspect(request.model_root.string(), variant_hint, error);
  if (!inv)
    return false;
  const auto t_inv1 = std::chrono::steady_clock::now();

  VideoMediaInfo media_info;
  if (!ProbeVideoFile(request.reference_videos[0], &media_info, error)) {
    return false;
  }
  int scale = 2;
  if (request.parameters.preset.find("3x") != std::string::npos)
    scale = 3;
  else if (request.parameters.preset.find("4x") != std::string::npos)
    scale = 4;

  int target_w = 0;
  int target_h = 0;
  if (request.parameters.output_width > 0 &&
      request.parameters.output_height > 0) {
    target_w = request.parameters.output_width;
    target_h = request.parameters.output_height;
  } else if (request.parameters.output_width > 0) {
    target_w = request.parameters.output_width;
    target_h =
        static_cast<int>(std::lround(static_cast<double>(media_info.height) *
                                     target_w / std::max(1, media_info.width)));
  } else if (request.parameters.output_height > 0) {
    target_h = request.parameters.output_height;
    target_w = static_cast<int>(
        std::lround(static_cast<double>(media_info.width) * target_h /
                    std::max(1, media_info.height)));
  } else {
    target_w = media_info.width * scale;
    target_h = media_info.height * scale;
  }
  target_w = std::max(16, (target_w + 15) & ~15);
  target_h = std::max(16, (target_h + 15) & ~15);

  constexpr std::size_t kMaxSingleFramePixels = 2050000000ULL / 256ULL;
  if (static_cast<std::size_t>(target_w) * target_h > kMaxSingleFramePixels) {
    if (error) {
      *error = "SeedVR2 target resolution " + std::to_string(target_w) + "x" +
               std::to_string(target_h) +
               " exceeds single-pass VAE limit (~8 MP)";
    }
    return false;
  }

  double media_ms = 0.0;
  double vae_ms = 0.0;
  double denoiser_ms = 0.0;

  if (progress)
    progress("media_decode", 10, 100, progress_opaque);
  const auto t_media_dec0 = std::chrono::steady_clock::now();
  std::vector<std::uint8_t> src_rgb;
  int total_frames = 0;
  double fps = 24.0;
  if (!DecodeAndResizeVideoRgb24(request.reference_videos[0], target_w,
                                 target_h, &src_rgb, &total_frames, &fps,
                                 error)) {
    return false;
  }
  media_ms += std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_media_dec0)
                  .count();

  if (!CheckHip(hipSetDevice(0), "hipSetDevice", error))
    return false;
  rocblas_handle blas = nullptr;
  if (!CheckRocblas(rocblas_create_handle(&blas), "rocblas_create_handle",
                    error)) {
    return false;
  }

  const auto& cfg = inv->config();
  const int dim = cfg.hidden_dim;
  const int num_heads = cfg.num_heads;
  const int head_dim = cfg.head_dim;
  int mlp_dim = (dim == 3072) ? 12288 : 6912;
  if (const auto* mlp_w = inv->FindDitTensor("blocks.0.mlp.vid.proj_in.weight");
      mlp_w != nullptr && !mlp_w->shape.empty()) {
    mlp_dim = static_cast<int>(mlp_w->shape[0]);
  } else if (const auto* mlp_all_w =
                 inv->FindDitTensor("blocks.0.mlp.all.proj_in.weight");
             mlp_all_w != nullptr && !mlp_all_w->shape.empty()) {
    mlp_dim = static_cast<int>(mlp_all_w->shape[0]);
  }

  HipFloatBuf d_rope_freqs;
  int n_freqs = 0;
  if (!LoadDitFloatArray(*inv, "blocks.0.attn.rope.rope.freqs", &d_rope_freqs,
                         &n_freqs, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  const bool is_mm_rope = (n_freqs >= 16);
  if (!is_mm_rope && n_freqs >= 2) {
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> exact_freqs(n_freqs);
    for (int j = 0; j < n_freqs; ++j) {
      const double f = 1.0 + 127.0 * static_cast<double>(j) /
                                 static_cast<double>(n_freqs - 1);
      exact_freqs[j] = static_cast<float>(f * kPi);
    }
    if (!CheckHip(hipMemcpy(d_rope_freqs.ptr, exact_freqs.data(),
                            exact_freqs.size() * sizeof(float),
                            hipMemcpyHostToDevice),
                  "hipMemcpy exact pixel rope freqs", error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
  }

  // Compute timestep embedding at t=1000.0 (flip_sin_to_cos=False) -> 6 * dim
  // AdaLN modulation.
  std::vector<hip_bfloat16> t_emb_bf(256);
  const float t_val = 1000.0f;
  for (int i = 0; i < 128; ++i) {
    const float freq =
        t_val * std::exp(-std::log(10000.0f) * static_cast<float>(i) / 128.0f);
    t_emb_bf[i] = hip_bfloat16(std::sin(freq));
    t_emb_bf[i + 128] = hip_bfloat16(std::cos(freq));
  }
  HipBuf d_temb, d_t1, d_t2, d_ada_base;
  if (!d_temb.Alloc(256, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  (void)hipMemcpy(d_temb.ptr, t_emb_bf.data(), 256 * sizeof(hip_bfloat16),
                  hipMemcpyHostToDevice);
  if (!LinearDit(*inv, blas, "emb_in.proj_in.weight", "emb_in.proj_in.bias",
                 d_temb, 1, 256, dim, &d_t1, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  hipLaunchKernelGGL(SiluInPlaceKernel, dim3((dim + 255) / 256), dim3(256), 0,
                     0, d_t1.ptr, dim);
  if (!LinearDit(*inv, blas, "emb_in.proj_hid.weight", "emb_in.proj_hid.bias",
                 d_t1, 1, dim, dim, &d_t2, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  hipLaunchKernelGGL(SiluInPlaceKernel, dim3((dim + 255) / 256), dim3(256), 0,
                     0, d_t2.ptr, dim);
  if (!LinearDit(*inv, blas, "emb_in.proj_out.weight", "emb_in.proj_out.bias",
                 d_t2, 1, dim, 6 * dim, &d_ada_base, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }

  // Text stream initialization: prefer official pos_emb.pt projected through
  // txt_in, falling back to a single null token (txt_in.bias).
  int txt_len = 1;
  HipBuf d_txt_init;
  {
    std::vector<std::filesystem::path> pos_candidates;
    const auto dit_dir_pos =
        inv->files().dit_safetensors.parent_path() / "pos_emb.pt";
    pos_candidates.push_back(dit_dir_pos);
    std::error_code ec;
    if (std::filesystem::is_directory(request.model_root, ec)) {
      const auto root_pos = request.model_root / "pos_emb.pt";
      if (root_pos != dit_dir_pos) {
        pos_candidates.push_back(root_pos);
      }
    }
    bool loaded_pos = false;
    if (inv->HasDitTensor("txt_in.weight")) {
      for (const auto& cand : pos_candidates) {
        if (!std::filesystem::is_regular_file(cand, ec))
          continue;
        std::vector<hip_bfloat16> h_pos_emb;
        int loaded_txt_len = 0;
        if (LoadPosEmbPtBf16(cand, &h_pos_emb, &loaded_txt_len)) {
          HipBuf d_pos_raw;
          if (!d_pos_raw.Alloc(h_pos_emb.size(), error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!CheckHip(hipMemcpy(d_pos_raw.ptr, h_pos_emb.data(),
                                  h_pos_emb.size() * sizeof(hip_bfloat16),
                                  hipMemcpyHostToDevice),
                        "hipMemcpy pos_emb", error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!LinearDit(*inv, blas, "txt_in.weight", "txt_in.bias", d_pos_raw,
                         loaded_txt_len, 5120, dim, &d_txt_init, error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          txt_len = loaded_txt_len;
          loaded_pos = true;
          break;
        }
      }
    }
    if (!loaded_pos) {
      if (inv->HasDitTensor("txt_in.bias")) {
        if (!LoadDitBf16(*inv, "txt_in.bias", &d_txt_init, error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
      } else {
        if (!d_txt_init.Alloc(dim, error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        (void)hipMemset(d_txt_init.ptr, 0, dim * sizeof(hip_bfloat16));
      }
    }
  }

  // Group overlapping video chunks into GPU super-batches so each NaDiT block
  // is loaded/converted ONCE per super-batch while bounding peak device VRAM.
  struct ChunkState {
    int start_f{0};
    int cur_t{0};
    int overlap_prev{0};
    int t_lat{0};
    int h_lat{0};
    int w_lat{0};
    int n_vid{0};
    HipBuf d_noise;
    HipBuf d_vid;
    HipBuf d_txt;
    SwinPlan swin_even;
    SwinPlan swin_odd;
  };
  const std::size_t out_pixels = static_cast<std::size_t>(target_w) * target_h;
  int chunk_frames = 1;
  int chunk_overlap = 0;
  if (total_frames > 1) {
    if (out_pixels <= 1000000ULL) {  // <= ~720p
      chunk_frames = 13;
      chunk_overlap = 4;
    } else if (out_pixels <= 5000000ULL) {  // <= ~1440p (covers 1080p 2x & 3x)
      chunk_frames = 9;
      chunk_overlap = 2;
    } else {
      chunk_frames = 5;
      chunk_overlap = 1;
    }
  }
  chunk_overlap = std::min(chunk_overlap, std::max(0, chunk_frames - 1));
  const int chunk_step = std::max(1, chunk_frames - chunk_overlap);
  constexpr std::size_t kMaxSuperBatchVidBytes = 2560ULL * 1024 * 1024;

  const std::size_t frame_bytes =
      static_cast<std::size_t>(target_w) * target_h * 3;
  std::vector<std::uint8_t> out_rgb;
  out_rgb.reserve(static_cast<std::size_t>(total_frames) * frame_bytes);

  const bool has_out_ada = inv->HasDitTensor("vid_out_ada.out_scale") &&
                           inv->HasDitTensor("vid_out_ada.out_shift");
  HipBuf out_scale, out_shift, out_norm_w;
  if (has_out_ada) {
    if (!LoadDitBf16(*inv, "vid_out_ada.out_scale", &out_scale, error) ||
        !LoadDitBf16(*inv, "vid_out_ada.out_shift", &out_shift, error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    if (inv->HasDitTensor("vid_out_norm.weight")) {
      if (!LoadDitBf16(*inv, "vid_out_norm.weight", &out_norm_w, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
    }
  }

  std::mt19937_64 rng(request.seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::unique_ptr<VaeWeightCache, decltype(&DestroyVaeWeightCache)> vae_cache(
      CreateVaeWeightCache(), DestroyVaeWeightCache);

  HipRawBuf fp_scratch;
  HipBuf ada_as, ada_asc, ada_ag, ada_ms, ada_msc, ada_mg;
  HipBuf w_qkv, norm_q, norm_k, w_out, b_out;
  HipBuf w_mgate, w_mup, b_mup, w_mout, b_mout;

  HipBuf t_ada_as, t_ada_asc, t_ada_ag, t_ada_ms, t_ada_msc, t_ada_mg;
  HipBuf t_w_qkv, t_norm_q, t_norm_k, t_w_out, t_b_out;
  HipBuf t_w_mgate, t_w_mup, t_b_mup, t_w_mout, t_b_mout;

  HipBuf x_norm, qkv, attn_ctx, attn_out, m_up, m_out, m_gate;
  HipBuf txt_norm, txt_qkv, txt_attn_ctx, txt_attn_out, txt_m_up, txt_m_out,
      txt_m_gate;
  HipBuf win_qkv, win_out, p_buf;
  HipFloatBuf s_f32, txt_attn_acc;

  int next_start_f = 0;
  bool encoded_all = false;
  while (!encoded_all) {
    std::vector<ChunkState> chunks;
    std::size_t batch_vid_bytes = 0;
    const int batch_start_f = next_start_f;

    while (!encoded_all) {
      if (token && token->IsCancelled()) {
        rocblas_destroy_handle(blas);
        if (error)
          *error = "cancelled";
        return false;
      }
      const int start_f = next_start_f;
      const int cur_t = std::min(chunk_frames, total_frames - start_f);
      const int overlap_prev = (start_f > 0) ? chunk_overlap : 0;
      if (progress) {
        const int pct = 12 + (8 * start_f) / std::max(1, total_frames);
        progress("vae_encode", pct, 100, progress_opaque);
      }

      std::vector<std::uint8_t> chunk_rgb(
          src_rgb.begin() + static_cast<std::size_t>(start_f) * frame_bytes,
          src_rgb.begin() +
              static_cast<std::size_t>(start_f + cur_t) * frame_bytes);
      const int padded_t = (cur_t <= 1) ? 1 : (1 + ((cur_t - 1 + 3) / 4) * 4);
      if (padded_t > cur_t) {
        chunk_rgb.reserve(static_cast<std::size_t>(padded_t) * frame_bytes);
        const std::size_t last_off =
            static_cast<std::size_t>(cur_t - 1) * frame_bytes;
        for (int p = cur_t; p < padded_t; ++p) {
          chunk_rgb.insert(chunk_rgb.end(), chunk_rgb.begin() + last_off,
                           chunk_rgb.begin() + last_off + frame_bytes);
        }
      }

      hip_bfloat16* d_cond_raw = nullptr;
      int t_lat = 0, h_lat = 0, w_lat = 0;
      const auto t_ve0 = std::chrono::steady_clock::now();
      if (!VaeEncodeVideoHip(*inv, blas, chunk_rgb, padded_t, target_h,
                             target_w, &d_cond_raw, &t_lat, &h_lat, &w_lat,
                             error, vae_cache.get())) {
        rocblas_destroy_handle(blas);
        return false;
      }
      (void)hipDeviceSynchronize();
      vae_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ve0)
                    .count();
      HipBuf d_cond;
      d_cond.ptr = d_cond_raw;
      d_cond.elems = static_cast<std::size_t>(16) * t_lat * h_lat * w_lat;

      ChunkState cs;
      cs.start_f = start_f;
      cs.cur_t = cur_t;
      cs.overlap_prev = overlap_prev;
      cs.t_lat = t_lat;
      cs.h_lat = h_lat;
      cs.w_lat = w_lat;
      cs.n_vid = t_lat * (h_lat / 2) * (w_lat / 2);

      std::vector<hip_bfloat16> h_noise(d_cond.elems);
      for (std::size_t i = 0; i < h_noise.size(); ++i) {
        h_noise[i] = hip_bfloat16(norm_dist(rng));
      }
      if (!cs.d_noise.Alloc(d_cond.elems, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      (void)hipMemcpy(cs.d_noise.ptr, h_noise.data(),
                      h_noise.size() * sizeof(hip_bfloat16),
                      hipMemcpyHostToDevice);

      HipBuf d_patch;
      if (!d_patch.Alloc(static_cast<std::size_t>(cs.n_vid) * 132, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(Patchify3dKernel,
                         dim3(static_cast<int>((d_patch.elems + 255) / 256)),
                         dim3(256), 0, 0, cs.d_noise.ptr, d_cond.ptr,
                         d_patch.ptr, t_lat, h_lat, w_lat);
      if (!LinearDit(*inv, blas, "vid_in.proj.weight", "vid_in.proj.bias",
                     d_patch, cs.n_vid, 132, dim, &cs.d_vid, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (!cs.d_txt.Alloc(static_cast<std::size_t>(txt_len) * dim, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      (void)hipMemcpy(
          cs.d_txt.ptr, d_txt_init.ptr,
          static_cast<std::size_t>(txt_len) * dim * sizeof(hip_bfloat16),
          hipMemcpyDeviceToDevice);
      if (!BuildSwinPlan(t_lat, h_lat / 2, w_lat / 2, false, &cs.swin_even,
                         error) ||
          !BuildSwinPlan(t_lat, h_lat / 2, w_lat / 2, true, &cs.swin_odd,
                         error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      batch_vid_bytes +=
          static_cast<std::size_t>(cs.n_vid) * dim * sizeof(hip_bfloat16);
      chunks.push_back(std::move(cs));

      if (start_f + cur_t >= total_frames) {
        encoded_all = true;
        break;
      }
      next_start_f = start_f + chunk_step;
      if (batch_vid_bytes >= kMaxSuperBatchVidBytes) {
        break;
      }
    }

    if (encoded_all) {
      src_rgb.clear();
      src_rgb.shrink_to_fit();
    }

    const int batch_end_f = chunks.empty()
                                ? total_frames
                                : (chunks.back().start_f + chunks.back().cur_t);
    const int batch_prog_base =
        20 + (60 * batch_start_f) / std::max(1, total_frames);
    const int batch_prog_span = std::max(
        1, (60 * (batch_end_f - batch_start_f)) / std::max(1, total_frames));

    const auto t_dit0 = std::chrono::steady_clock::now();
    for (int b = 0; b < cfg.num_layers; ++b) {
      if (token && token->IsCancelled()) {
        rocblas_destroy_handle(blas);
        if (error)
          *error = "cancelled";
        return false;
      }
      if (progress) {
        const int pct = batch_prog_base +
                        (batch_prog_span * b) / std::max(1, cfg.num_layers);
        progress("upscaling", pct, 100, progress_opaque);
      }

      const std::string pfx = "blocks." + std::to_string(b);
      const bool is_all = inv->HasDitTensor(pfx + ".attn.proj_qkv.all.weight");
      const std::string stream = is_all ? ".all" : ".vid";
      const std::string mlp_pfx = pfx + ".mlp" + stream;
      const bool has_gate = inv->HasDitTensor(mlp_pfx + ".proj_in_gate.weight");
      const bool run_txt_mlp = (b + 1 < cfg.num_layers);

      if (!LoadDitBf16(*inv, pfx + ".ada" + stream + ".attn_shift", &ada_as,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".ada" + stream + ".attn_scale", &ada_asc,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".ada" + stream + ".attn_gate", &ada_ag,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".ada" + stream + ".mlp_shift", &ada_ms,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".ada" + stream + ".mlp_scale", &ada_msc,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".ada" + stream + ".mlp_gate", &ada_mg,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".attn.proj_qkv" + stream + ".weight",
                       &w_qkv, error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".attn.norm_q" + stream + ".weight", &norm_q,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".attn.norm_k" + stream + ".weight", &norm_k,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".attn.proj_out" + stream + ".weight",
                       &w_out, error, &fp_scratch) ||
          !LoadDitBf16(*inv, pfx + ".attn.proj_out" + stream + ".bias", &b_out,
                       error, &fp_scratch) ||
          !LoadDitBf16(*inv, mlp_pfx + ".proj_in.weight", &w_mup, error,
                       &fp_scratch) ||
          !LoadDitBf16(*inv, mlp_pfx + ".proj_out.weight", &w_mout, error,
                       &fp_scratch)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (has_gate && !LoadDitBf16(*inv, mlp_pfx + ".proj_in_gate.weight",
                                   &w_mgate, error, &fp_scratch)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (!has_gate) {
        if (inv->HasDitTensor(mlp_pfx + ".proj_in.bias") &&
            !LoadDitBf16(*inv, mlp_pfx + ".proj_in.bias", &b_mup, error,
                         &fp_scratch)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        if (inv->HasDitTensor(mlp_pfx + ".proj_out.bias") &&
            !LoadDitBf16(*inv, mlp_pfx + ".proj_out.bias", &b_mout, error,
                         &fp_scratch)) {
          rocblas_destroy_handle(blas);
          return false;
        }
      }

      if (!is_all) {
        if (!LoadDitBf16(*inv, pfx + ".ada.txt.attn_shift", &t_ada_as, error,
                         &fp_scratch) ||
            !LoadDitBf16(*inv, pfx + ".ada.txt.attn_scale", &t_ada_asc, error,
                         &fp_scratch) ||
            !LoadDitBf16(*inv, pfx + ".attn.proj_qkv.txt.weight", &t_w_qkv,
                         error, &fp_scratch) ||
            !LoadDitBf16(*inv, pfx + ".attn.norm_q.txt.weight", &t_norm_q,
                         error, &fp_scratch) ||
            !LoadDitBf16(*inv, pfx + ".attn.norm_k.txt.weight", &t_norm_k,
                         error, &fp_scratch)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        if (run_txt_mlp) {
          const std::string t_mlp_pfx = pfx + ".mlp.txt";
          if (!LoadDitBf16(*inv, pfx + ".ada.txt.attn_gate", &t_ada_ag, error,
                           &fp_scratch) ||
              !LoadDitBf16(*inv, pfx + ".ada.txt.mlp_shift", &t_ada_ms, error,
                           &fp_scratch) ||
              !LoadDitBf16(*inv, pfx + ".ada.txt.mlp_scale", &t_ada_msc, error,
                           &fp_scratch) ||
              !LoadDitBf16(*inv, pfx + ".ada.txt.mlp_gate", &t_ada_mg, error,
                           &fp_scratch) ||
              !LoadDitBf16(*inv, pfx + ".attn.proj_out.txt.weight", &t_w_out,
                           error, &fp_scratch) ||
              !LoadDitBf16(*inv, pfx + ".attn.proj_out.txt.bias", &t_b_out,
                           error, &fp_scratch) ||
              !LoadDitBf16(*inv, t_mlp_pfx + ".proj_in.weight", &t_w_mup, error,
                           &fp_scratch) ||
              !LoadDitBf16(*inv, t_mlp_pfx + ".proj_out.weight", &t_w_mout,
                           error, &fp_scratch)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (has_gate && !LoadDitBf16(*inv, t_mlp_pfx + ".proj_in_gate.weight",
                                       &t_w_mgate, error, &fp_scratch)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!has_gate) {
            if (inv->HasDitTensor(t_mlp_pfx + ".proj_in.bias") &&
                !LoadDitBf16(*inv, t_mlp_pfx + ".proj_in.bias", &t_b_mup, error,
                             &fp_scratch)) {
              rocblas_destroy_handle(blas);
              return false;
            }
            if (inv->HasDitTensor(t_mlp_pfx + ".proj_out.bias") &&
                !LoadDitBf16(*inv, t_mlp_pfx + ".proj_out.bias", &t_b_mout,
                             error, &fp_scratch)) {
              rocblas_destroy_handle(blas);
              return false;
            }
          }
        }
      }

      const HipBuf& ref_t_ada_as = is_all ? ada_as : t_ada_as;
      const HipBuf& ref_t_ada_asc = is_all ? ada_asc : t_ada_asc;
      const HipBuf& ref_t_ada_ag = is_all ? ada_ag : t_ada_ag;
      const HipBuf& ref_t_ada_ms = is_all ? ada_ms : t_ada_ms;
      const HipBuf& ref_t_ada_msc = is_all ? ada_msc : t_ada_msc;
      const HipBuf& ref_t_ada_mg = is_all ? ada_mg : t_ada_mg;
      const HipBuf& ref_t_w_qkv = is_all ? w_qkv : t_w_qkv;
      const HipBuf& ref_t_norm_q = is_all ? norm_q : t_norm_q;
      const HipBuf& ref_t_norm_k = is_all ? norm_k : t_norm_k;
      const HipBuf& ref_t_w_out = is_all ? w_out : t_w_out;
      const HipBuf& ref_t_b_out = is_all ? b_out : t_b_out;
      const HipBuf& ref_t_w_mgate = is_all ? w_mgate : t_w_mgate;
      const HipBuf& ref_t_w_mup = is_all ? w_mup : t_w_mup;
      const HipBuf& ref_t_b_mup = is_all ? b_mup : t_b_mup;
      const HipBuf& ref_t_w_mout = is_all ? w_mout : t_w_mout;
      const HipBuf& ref_t_b_mout = is_all ? b_mout : t_b_mout;

      const float alpha1 = 1.0f;
      const float beta0 = 0.0f;
      for (auto& cs : chunks) {
        const int n_vid = cs.n_vid;
        if (!x_norm.Alloc(static_cast<std::size_t>(n_vid) * dim, error) ||
            !qkv.Alloc(static_cast<std::size_t>(n_vid) * 3 * dim, error) ||
            !attn_ctx.Alloc(static_cast<std::size_t>(n_vid) * dim, error) ||
            !attn_out.Alloc(static_cast<std::size_t>(n_vid) * dim, error) ||
            !txt_norm.Alloc(static_cast<std::size_t>(txt_len) * dim, error) ||
            !txt_qkv.Alloc(static_cast<std::size_t>(txt_len) * 3 * dim,
                           error)) {
          rocblas_destroy_handle(blas);
          return false;
        }

        // 1. Text attention prep (AdaLN -> QKV -> QK RMSNorm -> optional
        // mmRoPE)
        hipLaunchKernelGGL(AdaLayerNormKernel, dim3(txt_len), dim3(256), 0, 0,
                           cs.d_txt.ptr, nullptr, ref_t_ada_as.ptr,
                           ref_t_ada_asc.ptr, d_ada_base.ptr, 0, txt_norm.ptr,
                           txt_len, dim);
        if (!CheckRocblas(
                rocblas_gemm_ex(
                    blas, rocblas_operation_transpose, rocblas_operation_none,
                    3 * dim, txt_len, dim, &alpha1, ref_t_w_qkv.ptr,
                    rocblas_datatype_bf16_r, dim, txt_norm.ptr,
                    rocblas_datatype_bf16_r, dim, &beta0, txt_qkv.ptr,
                    rocblas_datatype_bf16_r, 3 * dim, txt_qkv.ptr,
                    rocblas_datatype_bf16_r, 3 * dim, rocblas_datatype_f32_r,
                    rocblas_gemm_algo_standard, 0, 0),
                "txt qkv gemm", error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(txt_len, num_heads),
                           dim3(128), 0, 0, txt_qkv.ptr, ref_t_norm_q.ptr,
                           txt_len, dim, 0, head_dim);
        hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(txt_len, num_heads),
                           dim3(128), 0, 0, txt_qkv.ptr, ref_t_norm_k.ptr,
                           txt_len, dim, dim, head_dim);
        if (is_mm_rope) {
          hipLaunchKernelGGL(ApplyTxtRopeHeadsKernel, dim3(txt_len, num_heads),
                             dim3(64), 0, 0, txt_qkv.ptr, txt_len, dim, 0,
                             head_dim, d_rope_freqs.ptr, n_freqs);
          hipLaunchKernelGGL(ApplyTxtRopeHeadsKernel, dim3(txt_len, num_heads),
                             dim3(64), 0, 0, txt_qkv.ptr, txt_len, dim, dim,
                             head_dim, d_rope_freqs.ptr, n_freqs);
        }

        // 2. Video attention prep (AdaLN -> QKV -> QK RMSNorm)
        hipLaunchKernelGGL(AdaLayerNormKernel, dim3(n_vid), dim3(256), 0, 0,
                           cs.d_vid.ptr, nullptr, ada_as.ptr, ada_asc.ptr,
                           d_ada_base.ptr, 0, x_norm.ptr, n_vid, dim);
        if (!CheckRocblas(
                rocblas_gemm_ex(blas, rocblas_operation_transpose,
                                rocblas_operation_none, 3 * dim, n_vid, dim,
                                &alpha1, w_qkv.ptr, rocblas_datatype_bf16_r,
                                dim, x_norm.ptr, rocblas_datatype_bf16_r, dim,
                                &beta0, qkv.ptr, rocblas_datatype_bf16_r,
                                3 * dim, qkv.ptr, rocblas_datatype_bf16_r,
                                3 * dim, rocblas_datatype_f32_r,
                                rocblas_gemm_algo_standard, 0, 0),
                "qkv gemm", error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(n_vid, num_heads),
                           dim3(128), 0, 0, qkv.ptr, norm_q.ptr, n_vid, dim, 0,
                           head_dim);
        hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(n_vid, num_heads),
                           dim3(128), 0, 0, qkv.ptr, norm_k.ptr, n_vid, dim,
                           dim, head_dim);

        // 3. Alternating 3D Swin window / shifted-window joint [vid, txt]
        // attention
        const SwinPlan& plan = (b % 2 == 0) ? cs.swin_even : cs.swin_odd;
        if (!RunSwinAttention(blas, qkv, txt_qkv, txt_len, plan, &attn_ctx,
                              &txt_attn_ctx, &txt_attn_acc, &win_qkv, &win_out,
                              &s_f32, &p_buf, dim, num_heads, head_dim,
                              d_rope_freqs.ptr, n_freqs, is_mm_rope, error)) {
          rocblas_destroy_handle(blas);
          return false;
        }

        // 4. Video proj_out + residual + MLP
        if (!CheckRocblas(
                rocblas_gemm_ex(blas, rocblas_operation_transpose,
                                rocblas_operation_none, dim, n_vid, dim,
                                &alpha1, w_out.ptr, rocblas_datatype_bf16_r,
                                dim, attn_ctx.ptr, rocblas_datatype_bf16_r, dim,
                                &beta0, attn_out.ptr, rocblas_datatype_bf16_r,
                                dim, attn_out.ptr, rocblas_datatype_bf16_r, dim,
                                rocblas_datatype_f32_r,
                                rocblas_gemm_algo_standard, 0, 0),
                "attn_out gemm", error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        hipLaunchKernelGGL(AddBiasRowKernel,
                           dim3(static_cast<int>((attn_out.elems + 255) / 256)),
                           dim3(256), 0, 0, attn_out.ptr, b_out.ptr, n_vid,
                           dim);
        hipLaunchKernelGGL(GatedResidualKernel,
                           dim3(static_cast<int>((cs.d_vid.elems + 255) / 256)),
                           dim3(256), 0, 0, cs.d_vid.ptr, attn_out.ptr,
                           ada_ag.ptr, d_ada_base.ptr, 0, n_vid, dim);

        hipLaunchKernelGGL(AdaLayerNormKernel, dim3(n_vid), dim3(256), 0, 0,
                           cs.d_vid.ptr, nullptr, ada_ms.ptr, ada_msc.ptr,
                           d_ada_base.ptr, 1, x_norm.ptr, n_vid, dim);
        if (!m_up.Alloc(static_cast<std::size_t>(n_vid) * mlp_dim, error) ||
            !m_out.Alloc(static_cast<std::size_t>(n_vid) * dim, error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        if (!CheckRocblas(
                rocblas_gemm_ex(blas, rocblas_operation_transpose,
                                rocblas_operation_none, mlp_dim, n_vid, dim,
                                &alpha1, w_mup.ptr, rocblas_datatype_bf16_r,
                                dim, x_norm.ptr, rocblas_datatype_bf16_r, dim,
                                &beta0, m_up.ptr, rocblas_datatype_bf16_r,
                                mlp_dim, m_up.ptr, rocblas_datatype_bf16_r,
                                mlp_dim, rocblas_datatype_f32_r,
                                rocblas_gemm_algo_standard, 0, 0),
                "mlp_up gemm", error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        if (has_gate) {
          if (!m_gate.Alloc(static_cast<std::size_t>(n_vid) * mlp_dim, error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!CheckRocblas(
                  rocblas_gemm_ex(blas, rocblas_operation_transpose,
                                  rocblas_operation_none, mlp_dim, n_vid, dim,
                                  &alpha1, w_mgate.ptr, rocblas_datatype_bf16_r,
                                  dim, x_norm.ptr, rocblas_datatype_bf16_r, dim,
                                  &beta0, m_gate.ptr, rocblas_datatype_bf16_r,
                                  mlp_dim, m_gate.ptr, rocblas_datatype_bf16_r,
                                  mlp_dim, rocblas_datatype_f32_r,
                                  rocblas_gemm_algo_standard, 0, 0),
                  "mlp_gate gemm", error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          hipLaunchKernelGGL(SwiGluMulKernel,
                             dim3(static_cast<int>((m_up.elems + 255) / 256)),
                             dim3(256), 0, 0, m_gate.ptr, m_up.ptr, m_up.elems);
        } else {
          if (b_mup.ptr) {
            hipLaunchKernelGGL(AddBiasRowKernel,
                               dim3(static_cast<int>((m_up.elems + 255) / 256)),
                               dim3(256), 0, 0, m_up.ptr, b_mup.ptr, n_vid,
                               mlp_dim);
          }
          hipLaunchKernelGGL(GeluInPlaceKernel,
                             dim3(static_cast<int>((m_up.elems + 255) / 256)),
                             dim3(256), 0, 0, m_up.ptr, m_up.elems);
        }
        if (!CheckRocblas(
                rocblas_gemm_ex(
                    blas, rocblas_operation_transpose, rocblas_operation_none,
                    dim, n_vid, mlp_dim, &alpha1, w_mout.ptr,
                    rocblas_datatype_bf16_r, mlp_dim, m_up.ptr,
                    rocblas_datatype_bf16_r, mlp_dim, &beta0, m_out.ptr,
                    rocblas_datatype_bf16_r, dim, m_out.ptr,
                    rocblas_datatype_bf16_r, dim, rocblas_datatype_f32_r,
                    rocblas_gemm_algo_standard, 0, 0),
                "mlp_out gemm", error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        if (!has_gate && b_mout.ptr) {
          hipLaunchKernelGGL(AddBiasRowKernel,
                             dim3(static_cast<int>((m_out.elems + 255) / 256)),
                             dim3(256), 0, 0, m_out.ptr, b_mout.ptr, n_vid,
                             dim);
        }
        hipLaunchKernelGGL(GatedResidualKernel,
                           dim3(static_cast<int>((cs.d_vid.elems + 255) / 256)),
                           dim3(256), 0, 0, cs.d_vid.ptr, m_out.ptr, ada_mg.ptr,
                           d_ada_base.ptr, 1, n_vid, dim);

        // 5. Text proj_out + residual + MLP (when next layer exists)
        if (run_txt_mlp) {
          if (!txt_attn_out.Alloc(static_cast<std::size_t>(txt_len) * dim,
                                  error) ||
              !txt_m_up.Alloc(static_cast<std::size_t>(txt_len) * mlp_dim,
                              error) ||
              !txt_m_out.Alloc(static_cast<std::size_t>(txt_len) * dim,
                               error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!CheckRocblas(
                  rocblas_gemm_ex(
                      blas, rocblas_operation_transpose, rocblas_operation_none,
                      dim, txt_len, dim, &alpha1, ref_t_w_out.ptr,
                      rocblas_datatype_bf16_r, dim, txt_attn_ctx.ptr,
                      rocblas_datatype_bf16_r, dim, &beta0, txt_attn_out.ptr,
                      rocblas_datatype_bf16_r, dim, txt_attn_out.ptr,
                      rocblas_datatype_bf16_r, dim, rocblas_datatype_f32_r,
                      rocblas_gemm_algo_standard, 0, 0),
                  "txt attn_out gemm", error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          hipLaunchKernelGGL(
              AddBiasRowKernel,
              dim3(static_cast<int>((txt_attn_out.elems + 255) / 256)),
              dim3(256), 0, 0, txt_attn_out.ptr, ref_t_b_out.ptr, txt_len, dim);
          hipLaunchKernelGGL(
              GatedResidualKernel,
              dim3(static_cast<int>((cs.d_txt.elems + 255) / 256)), dim3(256),
              0, 0, cs.d_txt.ptr, txt_attn_out.ptr, ref_t_ada_ag.ptr,
              d_ada_base.ptr, 0, txt_len, dim);

          hipLaunchKernelGGL(AdaLayerNormKernel, dim3(txt_len), dim3(256), 0, 0,
                             cs.d_txt.ptr, nullptr, ref_t_ada_ms.ptr,
                             ref_t_ada_msc.ptr, d_ada_base.ptr, 1, txt_norm.ptr,
                             txt_len, dim);
          if (!CheckRocblas(
                  rocblas_gemm_ex(
                      blas, rocblas_operation_transpose, rocblas_operation_none,
                      mlp_dim, txt_len, dim, &alpha1, ref_t_w_mup.ptr,
                      rocblas_datatype_bf16_r, dim, txt_norm.ptr,
                      rocblas_datatype_bf16_r, dim, &beta0, txt_m_up.ptr,
                      rocblas_datatype_bf16_r, mlp_dim, txt_m_up.ptr,
                      rocblas_datatype_bf16_r, mlp_dim, rocblas_datatype_f32_r,
                      rocblas_gemm_algo_standard, 0, 0),
                  "txt mlp_up gemm", error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (has_gate) {
            if (!txt_m_gate.Alloc(static_cast<std::size_t>(txt_len) * mlp_dim,
                                  error)) {
              rocblas_destroy_handle(blas);
              return false;
            }
            if (!CheckRocblas(
                    rocblas_gemm_ex(
                        blas, rocblas_operation_transpose,
                        rocblas_operation_none, mlp_dim, txt_len, dim, &alpha1,
                        ref_t_w_mgate.ptr, rocblas_datatype_bf16_r, dim,
                        txt_norm.ptr, rocblas_datatype_bf16_r, dim, &beta0,
                        txt_m_gate.ptr, rocblas_datatype_bf16_r, mlp_dim,
                        txt_m_gate.ptr, rocblas_datatype_bf16_r, mlp_dim,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0,
                        0),
                    "txt mlp_gate gemm", error)) {
              rocblas_destroy_handle(blas);
              return false;
            }
            hipLaunchKernelGGL(
                SwiGluMulKernel,
                dim3(static_cast<int>((txt_m_up.elems + 255) / 256)), dim3(256),
                0, 0, txt_m_gate.ptr, txt_m_up.ptr, txt_m_up.elems);
          } else {
            if (ref_t_b_mup.ptr) {
              hipLaunchKernelGGL(
                  AddBiasRowKernel,
                  dim3(static_cast<int>((txt_m_up.elems + 255) / 256)),
                  dim3(256), 0, 0, txt_m_up.ptr, ref_t_b_mup.ptr, txt_len,
                  mlp_dim);
            }
            hipLaunchKernelGGL(
                GeluInPlaceKernel,
                dim3(static_cast<int>((txt_m_up.elems + 255) / 256)), dim3(256),
                0, 0, txt_m_up.ptr, txt_m_up.elems);
          }
          if (!CheckRocblas(
                  rocblas_gemm_ex(
                      blas, rocblas_operation_transpose, rocblas_operation_none,
                      dim, txt_len, mlp_dim, &alpha1, ref_t_w_mout.ptr,
                      rocblas_datatype_bf16_r, mlp_dim, txt_m_up.ptr,
                      rocblas_datatype_bf16_r, mlp_dim, &beta0, txt_m_out.ptr,
                      rocblas_datatype_bf16_r, dim, txt_m_out.ptr,
                      rocblas_datatype_bf16_r, dim, rocblas_datatype_f32_r,
                      rocblas_gemm_algo_standard, 0, 0),
                  "txt mlp_out gemm", error)) {
            rocblas_destroy_handle(blas);
            return false;
          }
          if (!has_gate && ref_t_b_mout.ptr) {
            hipLaunchKernelGGL(
                AddBiasRowKernel,
                dim3(static_cast<int>((txt_m_out.elems + 255) / 256)),
                dim3(256), 0, 0, txt_m_out.ptr, ref_t_b_mout.ptr, txt_len, dim);
          }
          hipLaunchKernelGGL(
              GatedResidualKernel,
              dim3(static_cast<int>((cs.d_txt.elems + 255) / 256)), dim3(256),
              0, 0, cs.d_txt.ptr, txt_m_out.ptr, ref_t_ada_mg.ptr,
              d_ada_base.ptr, 1, txt_len, dim);
        }
      }
    }

    (void)hipDeviceSynchronize();
    denoiser_ms += std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_dit0)
                       .count();

    x_norm.Reset();
    qkv.Reset();
    attn_ctx.Reset();
    attn_out.Reset();
    m_up.Reset();
    m_out.Reset();
    m_gate.Reset();
    win_qkv.Reset();
    win_out.Reset();
    p_buf.Reset();
    s_f32.Reset();

    // Output projection + 1-step Euler + VAE decode + cosine temporal blend.
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      if (progress) {
        const int pct =
            80 + static_cast<int>((12 * ci) /
                                  std::max<std::size_t>(1, chunks.size()));
        progress("vae_decode", pct, 100, progress_opaque);
      }
      auto& cs = chunks[ci];
      HipBuf x_out_norm, v_tokens, z_denoised;
      const HipBuf* out_proj_in = &cs.d_vid;
      if (has_out_ada) {
        if (!x_out_norm.Alloc(static_cast<std::size_t>(cs.n_vid) * dim,
                              error)) {
          rocblas_destroy_handle(blas);
          return false;
        }
        hipLaunchKernelGGL(AdaLayerNormKernel, dim3(cs.n_vid), dim3(256), 0, 0,
                           cs.d_vid.ptr, out_norm_w.ptr, out_shift.ptr,
                           out_scale.ptr, d_ada_base.ptr, 0, x_out_norm.ptr,
                           cs.n_vid, dim);
        out_proj_in = &x_out_norm;
      }
      if (!LinearDit(*inv, blas, "vid_out.proj.weight", "vid_out.proj.bias",
                     *out_proj_in, cs.n_vid, dim, 64, &v_tokens, error) ||
          !z_denoised.Alloc(cs.d_noise.elems, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(UnpatchifyAndEulerKernel,
                         dim3(static_cast<int>((z_denoised.elems + 255) / 256)),
                         dim3(256), 0, 0, v_tokens.ptr, cs.d_noise.ptr,
                         z_denoised.ptr, cs.t_lat, cs.h_lat, cs.w_lat);

      std::vector<std::uint8_t> chunk_out_rgb;
      const auto t_vd0 = std::chrono::steady_clock::now();
      if (!VaeDecodeVideoHip(*inv, blas, z_denoised.ptr, cs.t_lat, cs.h_lat,
                             cs.w_lat, cs.cur_t, target_h, target_w,
                             &chunk_out_rgb, error, vae_cache.get())) {
        rocblas_destroy_handle(blas);
        return false;
      }
      (void)hipDeviceSynchronize();
      vae_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_vd0)
                    .count();

      constexpr float kPi = 3.14159265358979323846f;
      for (int k = 0; k < cs.overlap_prev; ++k) {
        const float w_new =
            0.5f - 0.5f * std::cos(kPi * static_cast<float>(k + 1) /
                                   static_cast<float>(cs.overlap_prev + 1));
        const float w_old = 1.0f - w_new;
        std::uint8_t* dst =
            out_rgb.data() +
            static_cast<std::size_t>(cs.start_f + k) * frame_bytes;
        const std::uint8_t* src =
            chunk_out_rgb.data() + static_cast<std::size_t>(k) * frame_bytes;
        for (std::size_t j = 0; j < frame_bytes; ++j) {
          const float v = w_old * static_cast<float>(dst[j]) +
                          w_new * static_cast<float>(src[j]);
          dst[j] = static_cast<std::uint8_t>(
              std::clamp(static_cast<int>(std::lround(v)), 0, 255));
        }
      }
      const std::size_t skip_bytes =
          static_cast<std::size_t>(cs.overlap_prev) * frame_bytes;
      if (skip_bytes < chunk_out_rgb.size()) {
        out_rgb.insert(out_rgb.end(), chunk_out_rgb.begin() + skip_bytes,
                       chunk_out_rgb.end());
      }
      cs.d_vid.Reset();
      cs.d_noise.Reset();
      cs.d_txt.Reset();
      cs.swin_even.Reset();
      cs.swin_odd.Reset();
    }
  }

  rocblas_destroy_handle(blas);

  if (progress)
    progress("media_encode", 92, 100, progress_opaque);
  const auto t_media_enc0 = std::chrono::steady_clock::now();
  if (IsImageOutputPath(request.output_path)) {
    if (!EncodeImageRgb24(request.output_path, target_w, target_h, out_rgb,
                          error)) {
      return false;
    }
  } else {
    if (!EncodeVideoRgb24WithAudio(request.reference_videos[0],
                                   request.output_path, target_w, target_h, fps,
                                   out_rgb, error)) {
      return false;
    }
  }
  media_ms += std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_media_enc0)
                  .count();

  if (telemetry) {
    telemetry->inventory_ms =
        std::chrono::duration<double, std::milli>(t_inv1 - t_inv0).count();
    telemetry->denoiser_ms = denoiser_ms;
    telemetry->video_vae_ms = vae_ms;
    telemetry->media_ms = media_ms;
    telemetry->total_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_start)
                              .count();
  }
  if (progress)
    progress("completed", 100, 100, progress_opaque);
  return true;
}

}  // namespace gufo::seedvr2
