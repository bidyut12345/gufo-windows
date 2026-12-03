#include "src/models/seedvr2/generation.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/models/seedvr2/media.hpp"
#include "src/models/seedvr2/vae_hip.hpp"
#include "src/models/seedvr2/weights.hpp"

namespace gufo::seedvr2 {
namespace {

constexpr int kQ8_0BlockSize = 32;
constexpr int kQ8_0BlockBytes = 34;

struct HipBuf {
  __half* ptr{nullptr};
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
    if (ptr) (void)hipFree(ptr);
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
    if (n == 0) return true;
    const hipError_t err = hipMalloc(&ptr, n * sizeof(__half));
    if (err != hipSuccess) {
      if (error) *error = std::string("hipMalloc: ") + hipGetErrorString(err);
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
    if (ptr) (void)hipFree(ptr);
  }
  bool Ensure(std::size_t n, std::string* error) {
    if (n <= cap && ptr != nullptr) return true;
    if (ptr) (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (n == 0) return true;
    const hipError_t err = hipMalloc(&ptr, n);
    if (err != hipSuccess) {
      if (error) *error = std::string("hipMalloc: ") + hipGetErrorString(err);
      ptr = nullptr;
      return false;
    }
    cap = n;
    return true;
  }
};

__global__ void DequantQ8_0Kernel(const std::uint8_t* __restrict__ src,
                                  __half* __restrict__ dst,
                                  std::size_t num_blocks) {
  const std::size_t blk =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= num_blocks) return;
  const std::uint8_t* p = src + blk * kQ8_0BlockBytes;
  __half scale_h;
  __builtin_memcpy(&scale_h, p, sizeof(__half));
  const float scale = __half2float(scale_h);
  const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 2);
  __half* out = dst + blk * kQ8_0BlockSize;
  for (int i = 0; i < kQ8_0BlockSize; ++i) {
    out[i] = __float2half(scale * static_cast<float>(q[i]));
  }
}

__global__ void Patchify3dKernel(const __half* __restrict__ z_noise,
                                 const __half* __restrict__ z_cond,
                                 __half* __restrict__ tokens, int t_lat,
                                 int h_lat, int w_lat) {
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const int n_tok = t_lat * hp * wp;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * 132) return;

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

  __half val = __float2half(1.0f);
  if (c < 16) {
    val = z_noise[static_cast<std::size_t>(c) * thw + spatial];
  } else if (c < 32) {
    val = z_cond[static_cast<std::size_t>(c - 16) * thw + spatial];
  }
  tokens[idx] = val;
}

__global__ void UnpatchifyAndEulerKernel(const __half* __restrict__ tokens,
                                         const __half* __restrict__ z_noise,
                                         __half* __restrict__ z_out, int t_lat,
                                         int h_lat, int w_lat) {
  const int hp = h_lat / 2;
  const int wp = w_lat / 2;
  const std::size_t thw = static_cast<std::size_t>(t_lat) * h_lat * w_lat;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(16) * thw) return;

  const int c = static_cast<int>(idx / thw);
  const std::size_t rem = idx % thw;
  const int x = static_cast<int>(rem % w_lat);
  const int y = static_cast<int>((rem / w_lat) % h_lat);
  const int t = static_cast<int>(rem / (static_cast<std::size_t>(h_lat) * w_lat));

  const int tok = (t * hp + (y / 2)) * wp + (x / 2);
  const int feat = ((y % 2) * 2 + (x % 2)) * 16 + c;
  const float v_pred =
      __half2float(tokens[static_cast<std::size_t>(tok) * 64 + feat]);
  const float x_t = __half2float(z_noise[idx]);
  z_out[idx] = __float2half(x_t - v_pred);
}

__global__ void AddBiasRowKernel(__half* __restrict__ y,
                                 const __half* __restrict__ bias, int n_tok,
                                 int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * dim) return;
  y[idx] = __float2half(__half2float(y[idx]) + __half2float(bias[idx % dim]));
}

__global__ void SiluInPlaceKernel(__half* __restrict__ x, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = __half2float(x[idx]);
  x[idx] = __float2half(v / (1.0f + expf(-v)));
}

__global__ void AdaLayerNormKernel(const __half* __restrict__ x,
                                   const __half* __restrict__ norm_weight,
                                   const __half* __restrict__ shift,
                                   const __half* __restrict__ scale,
                                   const __half* __restrict__ emb,
                                   int layer_idx, __half* __restrict__ y,
                                   int n_tok, int dim) {
  const int tok = blockIdx.x;
  if (tok >= n_tok) return;
  const __half* xr = x + static_cast<std::size_t>(tok) * dim;
  __half* yr = y + static_cast<std::size_t>(tok) * dim;

  __shared__ float s_sq[256];
  float l_sq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = __half2float(xr[i]);
    l_sq += v * v;
  }
  s_sq[threadIdx.x] = l_sq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      s_sq[threadIdx.x] += s_sq[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float inv = rsqrtf(s_sq[0] / static_cast<float>(dim) + 1e-5f);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float norm = __half2float(xr[i]) * inv;
    if (norm_weight) norm *= __half2float(norm_weight[i]);
    const float base_sh =
        emb ? __half2float(emb[i * 6 + layer_idx * 3 + 0]) : 0.0f;
    const float base_sc =
        emb ? __half2float(emb[i * 6 + layer_idx * 3 + 1]) : 0.0f;
    const float sc = __half2float(scale[i]) + base_sc;
    const float sh = __half2float(shift[i]) + base_sh;
    yr[i] = __float2half(norm * sc + sh);
  }
}

__global__ void RmsNormHeadsKernel(__half* __restrict__ qkv,
                                   const __half* __restrict__ w, int n_tok,
                                   int dim, int qkv_offset, int head_dim) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int num_heads = dim / head_dim;
  if (tok >= n_tok || head >= num_heads) return;
  __half* ptr = qkv + static_cast<std::size_t>(tok) * (3 * dim) + qkv_offset +
                head * head_dim;

  __shared__ float s_sq[128];
  const int tid = threadIdx.x;
  float v = (tid < head_dim) ? __half2float(ptr[tid]) : 0.0f;
  s_sq[tid] = v * v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) s_sq[tid] += s_sq[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(s_sq[0] / static_cast<float>(head_dim) + 1e-6f);
  if (tid < head_dim) {
    ptr[tid] = __float2half(v * inv * __half2float(w[tid]));
  }
}

__global__ void ApplyRope3dHeadsKernel(__half* __restrict__ qkv, int n_tok,
                                       int dim, int hp, int wp, int qkv_offset,
                                       int head_dim) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  const int p = threadIdx.x;
  const int num_heads = dim / head_dim;
  if (tok >= n_tok || head >= num_heads || p >= 63 || (2 * p + 1) >= head_dim) {
    return;
  }
  const int pw = tok % wp;
  const int ph = (tok / wp) % hp;
  const int pt = tok / (hp * wp);
  const int axis = p / 21;
  const int j = p % 21;
  const float pos = (axis == 0)   ? static_cast<float>(pt)
                    : (axis == 1) ? static_cast<float>(ph)
                                  : static_cast<float>(pw);
  const float angle =
      pos * powf(10000.0f, -2.0f * static_cast<float>(j) / 42.0f);
  const float c = cosf(angle);
  const float s = sinf(angle);
  __half* ptr = qkv + static_cast<std::size_t>(tok) * (3 * dim) + qkv_offset +
                head * head_dim;
  const float x0 = __half2float(ptr[2 * p]);
  const float x1 = __half2float(ptr[2 * p + 1]);
  ptr[2 * p] = __float2half(x0 * c - x1 * s);
  ptr[2 * p + 1] = __float2half(x0 * s + x1 * c);
}

__global__ void RowSoftmaxKernel(__half* __restrict__ s, int num_rows,
                                 int row_len) {
  const int row = blockIdx.x;
  if (row >= num_rows) return;
  __half* ptr = s + static_cast<std::size_t>(row) * row_len;

  __shared__ float s_buf[256];
  const int tid = threadIdx.x;
  float local_max = -1e30f;
  for (int i = tid; i < row_len; i += blockDim.x) {
    local_max = fmaxf(local_max, __half2float(ptr[i]));
  }
  s_buf[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + stride]);
    __syncthreads();
  }
  const float max_v = s_buf[0];

  float local_sum = 0.0f;
  for (int i = tid; i < row_len; i += blockDim.x) {
    const float e = expf(__half2float(ptr[i]) - max_v);
    ptr[i] = __float2half(e);
    local_sum += e;
  }
  s_buf[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_buf[tid] += s_buf[tid + stride];
    __syncthreads();
  }
  const float inv_sum = 1.0f / fmaxf(s_buf[0], 1e-6f);
  for (int i = tid; i < row_len; i += blockDim.x) {
    ptr[i] = __float2half(__half2float(ptr[i]) * inv_sum);
  }
}

bool RunWindowedAttention(rocblas_handle blas, const HipBuf& qkv,
                          HipBuf* attn_ctx, HipBuf* s_buf, int n_tok, int dim,
                          int num_heads, int head_dim, std::string* error) {
  constexpr int kWinTok = 512;
  if (!s_buf->Alloc(static_cast<std::size_t>(num_heads) * kWinTok * kWinTok,
                    error)) {
    return false;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;

  for (int w_start = 0; w_start < n_tok; w_start += kWinTok) {
    const int w_len = std::min(kWinTok, n_tok - w_start);
    const __half* q_ptr = qkv.ptr + static_cast<std::size_t>(w_start) * (3 * dim);
    const __half* k_ptr = q_ptr + dim;
    const __half* v_ptr = q_ptr + 2 * dim;
    __half* out_ptr = attn_ctx->ptr + static_cast<std::size_t>(w_start) * dim;

    const rocblas_status st1 = rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none, w_len, w_len,
        head_dim, &scale, k_ptr, rocblas_datatype_f16_r, 3 * dim, head_dim,
        q_ptr, rocblas_datatype_f16_r, 3 * dim, head_dim, &beta0, s_buf->ptr,
        rocblas_datatype_f16_r, w_len,
        static_cast<rocblas_stride>(w_len) * w_len, s_buf->ptr,
        rocblas_datatype_f16_r, w_len,
        static_cast<rocblas_stride>(w_len) * w_len, num_heads,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st1 != rocblas_status_success) {
      if (error) *error = "rocblas_gemm_strided_batched_ex QK failed";
      return false;
    }

    hipLaunchKernelGGL(RowSoftmaxKernel, dim3(num_heads * w_len), dim3(256), 0,
                       0, s_buf->ptr, num_heads * w_len, w_len);

    const rocblas_status st2 = rocblas_gemm_strided_batched_ex(
        blas, rocblas_operation_none, rocblas_operation_none, head_dim, w_len,
        w_len, &alpha1, v_ptr, rocblas_datatype_f16_r, 3 * dim, head_dim,
        s_buf->ptr, rocblas_datatype_f16_r, w_len,
        static_cast<rocblas_stride>(w_len) * w_len, &beta0, out_ptr,
        rocblas_datatype_f16_r, dim, head_dim, out_ptr, rocblas_datatype_f16_r,
        dim, head_dim, num_heads, rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    if (st2 != rocblas_status_success) {
      if (error) *error = "rocblas_gemm_strided_batched_ex SV failed";
      return false;
    }
  }
  return true;
}

__global__ void SwiGluMulKernel(const __half* __restrict__ gate,
                                __half* __restrict__ up, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float g = __half2float(gate[idx]);
  const float silu_g = g / (1.0f + expf(-g));
  up[idx] = __float2half(silu_g * __half2float(up[idx]));
}

__global__ void GeluInPlaceKernel(__half* __restrict__ x, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = __half2float(x[idx]);
  const float cdf =
      0.5f * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
  x[idx] = __float2half(v * cdf);
}

__global__ void GatedResidualKernel(__half* __restrict__ x,
                                    const __half* __restrict__ delta,
                                    const __half* __restrict__ gate,
                                    const __half* __restrict__ emb,
                                    int layer_idx, int n_tok, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tok) * dim) return;
  const int c = static_cast<int>(idx % dim);
  const float base_g =
      emb ? __half2float(emb[c * 6 + layer_idx * 3 + 2]) : 0.0f;
  const float g = __half2float(gate[c]) + base_g;
  x[idx] = __float2half(__half2float(x[idx]) + g * __half2float(delta[idx]));
}

bool LoadGgufFp16(const ModelInventory& inv, const std::string& name,
                  HipBuf* out, std::string* error,
                  HipRawBuf* q8_scratch = nullptr) {
  const auto* t = inv.gguf()->FindTensor(name);
  if (!t) {
    if (error) *error = "missing GGUF tensor: " + name;
    return false;
  }
  if (!t->data) {
    if (error) *error = "null GGUF tensor data: " + name;
    return false;
  }
  const std::uint8_t* src = static_cast<const std::uint8_t*>(t->data);
  if (t->type == core::GgmlType::kF16) {
    const std::size_t n = t->size_bytes / sizeof(__half);
    if (!out->Alloc(n, error)) return false;
    (void)hipMemcpy(out->ptr, src, t->size_bytes, hipMemcpyHostToDevice);
    return true;
  }
  if (t->type == core::GgmlType::kQ8_0) {
    const std::size_t blocks = t->size_bytes / kQ8_0BlockBytes;
    const std::size_t n = blocks * kQ8_0BlockSize;
    HipRawBuf local_q8;
    HipRawBuf* scratch = q8_scratch ? q8_scratch : &local_q8;
    if (!scratch->Ensure(t->size_bytes, error)) return false;
    (void)hipMemcpy(scratch->ptr, src, t->size_bytes, hipMemcpyHostToDevice);
    if (!out->Alloc(n, error)) return false;
    hipLaunchKernelGGL(DequantQ8_0Kernel,
                       dim3(static_cast<int>((blocks + 255) / 256)), dim3(256),
                       0, 0, scratch->ptr, out->ptr, blocks);
    return true;
  }
  if (error) *error = "unsupported GGUF dtype for " + name;
  return false;
}

// Computes Y[n_tok, out_dim] = X[n_tok, in_dim] * W[in_dim, out_dim] + bias
// Note: GGUF stores weights with shape (in_dim, out_dim) where in_dim is
// fastest-moving (col-major W[in_dim, out_dim] == row-major W^T[out_dim, in_dim]).
bool LinearGguf(const ModelInventory& inv, rocblas_handle blas,
                const std::string& w_name, const std::string& b_name,
                const HipBuf& x, int n_tok, int in_dim, int out_dim,
                HipBuf* y, std::string* error) {
  HipBuf w;
  if (!LoadGgufFp16(inv, w_name, &w, error)) return false;
  if (!y->Alloc(static_cast<std::size_t>(n_tok) * out_dim, error)) return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Col-major: Y^T[out_dim, n_tok] = W_cm^T[out_dim, in_dim] * X^T[in_dim, n_tok]
  const rocblas_status st = rocblas_gemm_ex(
      blas, rocblas_operation_transpose, rocblas_operation_none, out_dim, n_tok,
      in_dim, &alpha, w.ptr, rocblas_datatype_f16_r, in_dim, x.ptr,
      rocblas_datatype_f16_r, in_dim, &beta, y->ptr, rocblas_datatype_f16_r,
      out_dim, y->ptr, rocblas_datatype_f16_r, out_dim, rocblas_datatype_f32_r,
      rocblas_gemm_algo_standard, 0, 0);
  if (st != rocblas_status_success) {
    if (error) *error = "rocblas_gemm_ex failed for " + w_name;
    return false;
  }
  if (!b_name.empty() && inv.gguf()->HasTensor(b_name)) {
    HipBuf b;
    if (!LoadGgufFp16(inv, b_name, &b, error)) return false;
    const std::size_t total = static_cast<std::size_t>(n_tok) * out_dim;
    hipLaunchKernelGGL(AddBiasRowKernel,
                       dim3(static_cast<int>((total + 255) / 256)), dim3(256),
                       0, 0, y->ptr, b.ptr, n_tok, out_dim);
  }
  return true;
}

bool CheckHip(hipError_t err, const char* what, std::string* error) {
  if (err == hipSuccess) return true;
  if (error) *error = std::string(what) + ": " + hipGetErrorString(err);
  return false;
}

bool CheckRocblas(rocblas_status st, const char* what, std::string* error) {
  if (st == rocblas_status_success) return true;
  if (error) {
    *error = std::string(what) + " (rocblas_status=" +
             std::to_string(static_cast<int>(st)) + ")";
  }
  return false;
}

}  // namespace

bool UpscaleVideo(const GenerationRequest& request,
                  const CancellationToken* token,
                  GenerationProgress progress, void* progress_opaque,
                  GenerationTelemetry* telemetry, std::string* error) {
  const auto t_start = std::chrono::steady_clock::now();
  if (request.reference_videos.empty() ||
      !std::filesystem::is_regular_file(request.reference_videos[0])) {
    if (error) {
      *error = "SeedVR2 requires an input video in reference_videos[0]";
    }
    return false;
  }
  if (request.output_path.empty()) {
    if (error) *error = "SeedVR2 requires a destination output_path";
    return false;
  }

  if (progress) progress("inventory", 0, 100, progress_opaque);
  const auto t_inv0 = std::chrono::steady_clock::now();
  const std::string variant_hint =
      (request.prompt.find("7b") != std::string::npos ||
       request.parameters.preset.find("7b") != std::string::npos)
          ? "7b"
          : "3b";
  auto inv = ModelInventory::Inspect(request.model_root.string(), variant_hint,
                                     error);
  if (!inv) return false;
  const auto t_inv1 = std::chrono::steady_clock::now();

  VideoMediaInfo media_info;
  if (!ProbeVideoFile(request.reference_videos[0], &media_info, error)) {
    return false;
  }
  int scale = 2;
  if (request.parameters.preset.find("3x") != std::string::npos) scale = 3;
  else if (request.parameters.preset.find("4x") != std::string::npos) scale = 4;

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

  if (progress) progress("media_decode", 10, 100, progress_opaque);
  const auto t_media_dec0 = std::chrono::steady_clock::now();
  std::vector<std::uint8_t> src_rgb;
  int total_frames = 0;
  double fps = 24.0;
  if (!DecodeAndResizeVideoRgb24(request.reference_videos[0], target_w, target_h,
                                 &src_rgb, &total_frames, &fps, error)) {
    return false;
  }
  media_ms += std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_media_dec0)
                  .count();

  if (!CheckHip(hipSetDevice(0), "hipSetDevice", error)) return false;
  rocblas_handle blas = nullptr;
  if (!CheckRocblas(rocblas_create_handle(&blas), "rocblas_create_handle",
                    error)) {
    return false;
  }

  const auto& cfg = inv->config();
  const int dim = cfg.hidden_dim;
  const int num_heads = cfg.num_heads;
  const int head_dim = cfg.head_dim;
  const int mlp_dim = (dim == 3072) ? 12288 : 6912;

  // Compute timestep embedding at t=1000.0 (flip_sin_to_cos=False) -> 6 * dim AdaLN modulation.
  std::vector<__half> t_emb_h(256);
  const float t_val = 1000.0f;
  for (int i = 0; i < 128; ++i) {
    const float freq =
        t_val * std::exp(-std::log(10000.0f) * static_cast<float>(i) / 128.0f);
    t_emb_h[i] = __float2half(std::sin(freq));
    t_emb_h[i + 128] = __float2half(std::cos(freq));
  }
  HipBuf d_temb, d_t1, d_t2, d_ada_base;
  if (!d_temb.Alloc(256, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  (void)hipMemcpy(d_temb.ptr, t_emb_h.data(), 256 * sizeof(__half),
                  hipMemcpyHostToDevice);
  if (!LinearGguf(*inv, blas, "emb_in.proj_in.weight", "emb_in.proj_in.bias",
                  d_temb, 1, 256, dim, &d_t1, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  hipLaunchKernelGGL(SiluInPlaceKernel, dim3((dim + 255) / 256), dim3(256), 0,
                     0, d_t1.ptr, dim);
  if (!LinearGguf(*inv, blas, "emb_in.proj_hid.weight", "emb_in.proj_hid.bias",
                  d_t1, 1, dim, dim, &d_t2, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }
  hipLaunchKernelGGL(SiluInPlaceKernel, dim3((dim + 255) / 256), dim3(256), 0,
                     0, d_t2.ptr, dim);
  if (!LinearGguf(*inv, blas, "emb_in.proj_out.weight", "emb_in.proj_out.bias",
                  d_t2, 1, dim, 6 * dim, &d_ada_base, error)) {
    rocblas_destroy_handle(blas);
    return false;
  }

  // Pre-load and run VAE encode + patchify for all chunks first so each
  // NaDiT transformer block's Q8_0 weights are only uploaded & dequantized ONCE.
  struct ChunkState {
    int cur_t{0};
    int t_lat{0};
    int h_lat{0};
    int w_lat{0};
    int n_vid{0};
    HipBuf d_noise;
    HipBuf d_vid;
  };
  const std::size_t out_pixels = static_cast<std::size_t>(target_w) * target_h;
  // Cap chunk_frames so the largest VAE decoder tensor (256 * t * H * W)
  // stays below INT32_MAX (2.147B elements) for 32-bit rocBLAS indexing.
  constexpr std::size_t kMaxVaeElems = 2050000000ULL;
  const std::size_t max_t_raw =
      kMaxVaeElems / std::max<std::size_t>(1, 256ULL * out_pixels);
  int chunk_frames = 1;
  if (max_t_raw >= 17)      chunk_frames = 17;
  else if (max_t_raw >= 13) chunk_frames = 13;
  else if (max_t_raw >= 9)  chunk_frames = 9;
  else if (max_t_raw >= 5)  chunk_frames = 5;
  else                      chunk_frames = 1;
  const std::size_t frame_bytes = static_cast<std::size_t>(target_w) * target_h * 3;
  std::vector<ChunkState> chunks;

  std::mt19937_64 rng(request.seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::unique_ptr<VaeWeightCache, decltype(&DestroyVaeWeightCache)> vae_cache(
      CreateVaeWeightCache(), DestroyVaeWeightCache);

  for (int start_f = 0; start_f < total_frames; start_f += chunk_frames) {
    if (token && token->IsCancelled()) {
      rocblas_destroy_handle(blas);
      if (error) *error = "cancelled";
      return false;
    }
    const int cur_t = std::min(chunk_frames, total_frames - start_f);
    if (progress) {
      const int pct = 12 + (8 * start_f) / std::max(1, total_frames);
      progress("vae_encode", pct, 100, progress_opaque);
    }

    std::vector<std::uint8_t> chunk_rgb(
        src_rgb.begin() + static_cast<std::size_t>(start_f) * frame_bytes,
        src_rgb.begin() +
            static_cast<std::size_t>(start_f + cur_t) * frame_bytes);
    const int padded_t =
        (cur_t <= 1) ? 1 : (1 + ((cur_t - 1 + 3) / 4) * 4);
    if (padded_t > cur_t) {
      chunk_rgb.reserve(static_cast<std::size_t>(padded_t) * frame_bytes);
      const std::size_t last_off =
          static_cast<std::size_t>(cur_t - 1) * frame_bytes;
      for (int p = cur_t; p < padded_t; ++p) {
        chunk_rgb.insert(chunk_rgb.end(),
                         chunk_rgb.begin() + last_off,
                         chunk_rgb.begin() + last_off + frame_bytes);
      }
    }

    __half* d_cond_raw = nullptr;
    int t_lat = 0, h_lat = 0, w_lat = 0;
    const auto t_ve0 = std::chrono::steady_clock::now();
    if (!VaeEncodeVideoHip(*inv, blas, chunk_rgb, padded_t, target_h, target_w,
                           &d_cond_raw, &t_lat, &h_lat, &w_lat, error,
                           vae_cache.get())) {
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
    cs.cur_t = cur_t;
    cs.t_lat = t_lat;
    cs.h_lat = h_lat;
    cs.w_lat = w_lat;
    cs.n_vid = t_lat * (h_lat / 2) * (w_lat / 2);

    std::vector<__half> h_noise(d_cond.elems);
    for (std::size_t i = 0; i < h_noise.size(); ++i) {
      h_noise[i] = __float2half(norm_dist(rng));
    }
    if (!cs.d_noise.Alloc(d_cond.elems, error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    (void)hipMemcpy(cs.d_noise.ptr, h_noise.data(),
                    h_noise.size() * sizeof(__half), hipMemcpyHostToDevice);

    HipBuf d_patch;
    if (!d_patch.Alloc(static_cast<std::size_t>(cs.n_vid) * 132, error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    hipLaunchKernelGGL(Patchify3dKernel,
                       dim3(static_cast<int>((d_patch.elems + 255) / 256)),
                       dim3(256), 0, 0, cs.d_noise.ptr, d_cond.ptr, d_patch.ptr,
                       t_lat, h_lat, w_lat);
    if (!LinearGguf(*inv, blas, "vid_in.proj.weight", "vid_in.proj.bias",
                    d_patch, cs.n_vid, 132, dim, &cs.d_vid, error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    chunks.push_back(std::move(cs));
  }
  src_rgb.clear();
  src_rgb.shrink_to_fit();

  // Outer loop over NaDiT blocks: load/dequantize each block's weights ONCE
  // across all video chunks, reusing pre-allocated GPU buffers.
  const auto t_dit0 = std::chrono::steady_clock::now();
  HipRawBuf q8_scratch;
  HipBuf ada_as, ada_asc, ada_ag, ada_ms, ada_msc, ada_mg;
  HipBuf w_qkv, norm_q, norm_k, w_out, b_out;
  HipBuf w_mgate, w_mup, b_mup, w_mout, b_mout;
  HipBuf x_norm, qkv, attn_ctx, attn_out, m_up, m_out, m_gate, s_buf;

  for (int b = 0; b < cfg.num_layers; ++b) {
    if (token && token->IsCancelled()) {
      rocblas_destroy_handle(blas);
      if (error) *error = "cancelled";
      return false;
    }
    if (progress) {
      const int pct = 20 + (60 * b) / std::max(1, cfg.num_layers);
      progress("upscaling", pct, 100, progress_opaque);
    }

    const std::string pfx = "blocks." + std::to_string(b);
    const bool is_all =
        inv->gguf()->HasTensor(pfx + ".attn.proj_qkv.all.weight");
    const std::string stream = is_all ? ".all" : ".vid";
    const std::string mlp_pfx = pfx + ".mlp" + stream;
    const bool has_gate =
        inv->gguf()->HasTensor(mlp_pfx + ".proj_in_gate.weight");

    if (!LoadGgufFp16(*inv, pfx + ".ada" + stream + ".attn_shift", &ada_as, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".ada" + stream + ".attn_scale", &ada_asc, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".ada" + stream + ".attn_gate", &ada_ag, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".ada" + stream + ".mlp_shift", &ada_ms, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".ada" + stream + ".mlp_scale", &ada_msc, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".ada" + stream + ".mlp_gate", &ada_mg, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".attn.proj_qkv" + stream + ".weight", &w_qkv, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".attn.norm_q" + stream + ".weight", &norm_q, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".attn.norm_k" + stream + ".weight", &norm_k, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".attn.proj_out" + stream + ".weight", &w_out, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, pfx + ".attn.proj_out" + stream + ".bias", &b_out, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, mlp_pfx + ".proj_in.weight", &w_mup, error, &q8_scratch) ||
        !LoadGgufFp16(*inv, mlp_pfx + ".proj_out.weight", &w_mout, error, &q8_scratch)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    if (has_gate &&
        !LoadGgufFp16(*inv, mlp_pfx + ".proj_in_gate.weight", &w_mgate, error, &q8_scratch)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    if (!has_gate) {
      if (inv->gguf()->HasTensor(mlp_pfx + ".proj_in.bias") &&
          !LoadGgufFp16(*inv, mlp_pfx + ".proj_in.bias", &b_mup, error, &q8_scratch)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (inv->gguf()->HasTensor(mlp_pfx + ".proj_out.bias") &&
          !LoadGgufFp16(*inv, mlp_pfx + ".proj_out.bias", &b_mout, error, &q8_scratch)) {
        rocblas_destroy_handle(blas);
        return false;
      }
    }

    const float alpha1 = 1.0f;
    const float beta0 = 0.0f;
    for (auto& cs : chunks) {
      const int n_vid = cs.n_vid;
      if (!x_norm.Alloc(static_cast<std::size_t>(n_vid) * dim, error) ||
          !qkv.Alloc(static_cast<std::size_t>(n_vid) * 3 * dim, error) ||
          !attn_ctx.Alloc(static_cast<std::size_t>(n_vid) * dim, error) ||
          !attn_out.Alloc(static_cast<std::size_t>(n_vid) * dim, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(AdaLayerNormKernel, dim3(n_vid), dim3(256), 0, 0,
                         cs.d_vid.ptr, nullptr, ada_as.ptr, ada_asc.ptr,
                         d_ada_base.ptr, 0, x_norm.ptr, n_vid, dim);
      if (!CheckRocblas(
              rocblas_gemm_ex(blas, rocblas_operation_transpose,
                              rocblas_operation_none, 3 * dim, n_vid, dim,
                              &alpha1, w_qkv.ptr, rocblas_datatype_f16_r, dim,
                              x_norm.ptr, rocblas_datatype_f16_r, dim, &beta0,
                              qkv.ptr, rocblas_datatype_f16_r, 3 * dim, qkv.ptr,
                              rocblas_datatype_f16_r, 3 * dim,
                              rocblas_datatype_f32_r,
                              rocblas_gemm_algo_standard, 0, 0),
              "qkv gemm", error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(n_vid, num_heads), dim3(128),
                         0, 0, qkv.ptr, norm_q.ptr, n_vid, dim, 0, head_dim);
      hipLaunchKernelGGL(RmsNormHeadsKernel, dim3(n_vid, num_heads), dim3(128),
                         0, 0, qkv.ptr, norm_k.ptr, n_vid, dim, dim, head_dim);
      hipLaunchKernelGGL(ApplyRope3dHeadsKernel, dim3(n_vid, num_heads),
                         dim3(64), 0, 0, qkv.ptr, n_vid, dim, cs.h_lat / 2,
                         cs.w_lat / 2, 0, head_dim);
      hipLaunchKernelGGL(ApplyRope3dHeadsKernel, dim3(n_vid, num_heads),
                         dim3(64), 0, 0, qkv.ptr, n_vid, dim, cs.h_lat / 2,
                         cs.w_lat / 2, dim, head_dim);
      if (!RunWindowedAttention(blas, qkv, &attn_ctx, &s_buf, n_vid, dim,
                                num_heads, head_dim, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (!CheckRocblas(
              rocblas_gemm_ex(blas, rocblas_operation_transpose,
                              rocblas_operation_none, dim, n_vid, dim, &alpha1,
                              w_out.ptr, rocblas_datatype_f16_r, dim,
                              attn_ctx.ptr, rocblas_datatype_f16_r, dim, &beta0,
                              attn_out.ptr, rocblas_datatype_f16_r, dim,
                              attn_out.ptr, rocblas_datatype_f16_r, dim,
                              rocblas_datatype_f32_r,
                              rocblas_gemm_algo_standard, 0, 0),
              "attn_out gemm", error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(AddBiasRowKernel,
                         dim3(static_cast<int>((attn_out.elems + 255) / 256)),
                         dim3(256), 0, 0, attn_out.ptr, b_out.ptr, n_vid, dim);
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
                              &alpha1, w_mup.ptr, rocblas_datatype_f16_r, dim,
                              x_norm.ptr, rocblas_datatype_f16_r, dim, &beta0,
                              m_up.ptr, rocblas_datatype_f16_r, mlp_dim,
                              m_up.ptr, rocblas_datatype_f16_r, mlp_dim,
                              rocblas_datatype_f32_r,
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
                                &alpha1, w_mgate.ptr, rocblas_datatype_f16_r,
                                dim, x_norm.ptr, rocblas_datatype_f16_r, dim,
                                &beta0, m_gate.ptr, rocblas_datatype_f16_r,
                                mlp_dim, m_gate.ptr, rocblas_datatype_f16_r,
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
              rocblas_gemm_ex(blas, rocblas_operation_transpose,
                              rocblas_operation_none, dim, n_vid, mlp_dim,
                              &alpha1, w_mout.ptr, rocblas_datatype_f16_r,
                              mlp_dim, m_up.ptr, rocblas_datatype_f16_r,
                              mlp_dim, &beta0, m_out.ptr, rocblas_datatype_f16_r,
                              dim, m_out.ptr, rocblas_datatype_f16_r, dim,
                              rocblas_datatype_f32_r,
                              rocblas_gemm_algo_standard, 0, 0),
              "mlp_out gemm", error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      if (!has_gate && b_mout.ptr) {
        hipLaunchKernelGGL(AddBiasRowKernel,
                           dim3(static_cast<int>((m_out.elems + 255) / 256)),
                           dim3(256), 0, 0, m_out.ptr, b_mout.ptr, n_vid, dim);
      }
      hipLaunchKernelGGL(GatedResidualKernel,
                         dim3(static_cast<int>((cs.d_vid.elems + 255) / 256)),
                         dim3(256), 0, 0, cs.d_vid.ptr, m_out.ptr, ada_mg.ptr,
                         d_ada_base.ptr, 1, n_vid, dim);
    }
  }

  (void)hipDeviceSynchronize();
  denoiser_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t_dit0)
                     .count();

  // Output projection + 1-step Euler + VAE decode for each chunk.
  std::vector<std::uint8_t> out_rgb;
  out_rgb.reserve(static_cast<std::size_t>(total_frames) * frame_bytes);
  const bool has_out_ada =
      inv->gguf()->HasTensor("vid_out_ada.out_scale") &&
      inv->gguf()->HasTensor("vid_out_ada.out_shift");
  HipBuf out_scale, out_shift, out_norm_w;
  if (has_out_ada) {
    if (!LoadGgufFp16(*inv, "vid_out_ada.out_scale", &out_scale, error) ||
        !LoadGgufFp16(*inv, "vid_out_ada.out_shift", &out_shift, error)) {
      rocblas_destroy_handle(blas);
      return false;
    }
    if (inv->gguf()->HasTensor("vid_out_norm.weight")) {
      if (!LoadGgufFp16(*inv, "vid_out_norm.weight", &out_norm_w, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
    }
  }

  for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
    if (progress) {
      const int pct = 80 + static_cast<int>((12 * ci) / std::max<std::size_t>(1, chunks.size()));
      progress("vae_decode", pct, 100, progress_opaque);
    }
    auto& cs = chunks[ci];
    HipBuf x_out_norm, v_tokens, z_denoised;
    const HipBuf* out_proj_in = &cs.d_vid;
    if (has_out_ada) {
      if (!x_out_norm.Alloc(static_cast<std::size_t>(cs.n_vid) * dim, error)) {
        rocblas_destroy_handle(blas);
        return false;
      }
      hipLaunchKernelGGL(AdaLayerNormKernel, dim3(cs.n_vid), dim3(256), 0, 0,
                         cs.d_vid.ptr, out_norm_w.ptr, out_shift.ptr,
                         out_scale.ptr, d_ada_base.ptr, 0, x_out_norm.ptr,
                         cs.n_vid, dim);
      out_proj_in = &x_out_norm;
    }
    if (!LinearGguf(*inv, blas, "vid_out.proj.weight", "vid_out.proj.bias",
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
    out_rgb.insert(out_rgb.end(), chunk_out_rgb.begin(), chunk_out_rgb.end());
    cs.d_vid.Reset();
    cs.d_noise.Reset();
  }

  rocblas_destroy_handle(blas);

  if (progress) progress("media_encode", 92, 100, progress_opaque);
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
    telemetry->total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start)
            .count();
  }
  if (progress) progress("completed", 100, 100, progress_opaque);
  return true;
}

}  // namespace gufo::seedvr2
