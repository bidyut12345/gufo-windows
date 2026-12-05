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

constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

struct VaeWeightCache {
  std::unordered_map<std::string, GpuBuf> tensors;
  GpuBuf col_buf;
  GpuBuf res_h1;
  GpuBuf res_h2;
  GpuBuf res_h3;
  GpuBuf res_shortcut;
  GpuBuf attn_normed;
  GpuBuf attn_q;
  GpuBuf attn_k;
  GpuBuf attn_v;
  GpuBuf attn_v_t;
  GpuBuf attn_out_f;
  GpuBuf attn_proj_f;
  GpuBuf attn_p_tile;
  GpuBuf attn_o_tile;
  float* gn_stats{nullptr};
  std::size_t gn_stats_cap{0};
  float* attn_s_tile{nullptr};
  std::size_t attn_s_cap{0};
  float* attn_o_acc{nullptr};
  std::size_t attn_o_acc_cap{0};
  float* attn_m{nullptr};
  float* attn_l{nullptr};
  float* attn_corr{nullptr};
  std::size_t attn_q_cap{0};
  bool prof{std::getenv("GUFO_VAE_PROF") != nullptr};
  rocblas_int bf16_solution_{kGfx1151RocblasBf16Solution};
  double im2col_ms{0.0};
  double gemm_ms{0.0};
  double gn_ms{0.0};
  double attn_ms{0.0};
  ~VaeWeightCache() {
    if (gn_stats)
      (void)hipFree(gn_stats);
    if (attn_s_tile)
      (void)hipFree(attn_s_tile);
    if (attn_o_acc)
      (void)hipFree(attn_o_acc);
    if (attn_m)
      (void)hipFree(attn_m);
    if (attn_l)
      (void)hipFree(attn_l);
    if (attn_corr)
      (void)hipFree(attn_corr);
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
  bool EnsureMidAttnScratch(int kBq, int kBk, int c, std::string* error) {
    const std::size_t s_need = static_cast<std::size_t>(kBq) * kBk;
    if (!attn_s_tile || attn_s_cap < s_need) {
      if (attn_s_tile) {
        (void)hipFree(attn_s_tile);
        attn_s_tile = nullptr;
        attn_s_cap = 0;
      }
      if (hipMalloc(&attn_s_tile, s_need * sizeof(float)) != hipSuccess) {
        if (error)
          *error = "hipMalloc failed for VAE mid_block attn_s_tile";
        return false;
      }
      attn_s_cap = s_need;
    }
    const std::size_t o_need = static_cast<std::size_t>(kBq) * c;
    if (!attn_o_acc || attn_o_acc_cap < o_need) {
      if (attn_o_acc) {
        (void)hipFree(attn_o_acc);
        attn_o_acc = nullptr;
        attn_o_acc_cap = 0;
      }
      if (hipMalloc(&attn_o_acc, o_need * sizeof(float)) != hipSuccess) {
        if (error)
          *error = "hipMalloc failed for VAE mid_block attn_o_acc";
        return false;
      }
      attn_o_acc_cap = o_need;
    }
    const std::size_t q_need = static_cast<std::size_t>(kBq);
    if (!attn_m || attn_q_cap < q_need) {
      if (attn_m)
        (void)hipFree(attn_m);
      if (attn_l)
        (void)hipFree(attn_l);
      if (attn_corr)
        (void)hipFree(attn_corr);
      attn_m = nullptr;
      attn_l = nullptr;
      attn_corr = nullptr;
      attn_q_cap = 0;
      if (hipMalloc(&attn_m, q_need * sizeof(float)) != hipSuccess ||
          hipMalloc(&attn_l, q_need * sizeof(float)) != hipSuccess ||
          hipMalloc(&attn_corr, q_need * sizeof(float)) != hipSuccess) {
        if (attn_m)
          (void)hipFree(attn_m);
        if (attn_l)
          (void)hipFree(attn_l);
        if (attn_corr)
          (void)hipFree(attn_corr);
        attn_m = nullptr;
        attn_l = nullptr;
        attn_corr = nullptr;
        if (error)
          *error = "hipMalloc failed for VAE mid_block online softmax scratch";
        return false;
      }
      attn_q_cap = q_need;
    }
    return attn_p_tile.Alloc(s_need, error) && attn_o_tile.Alloc(o_need, error);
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

using WmmaFrag = __attribute__((ext_vector_type(16))) short;
using WmmaAcc = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ WmmaFrag LoadWmmaFrag(const std::uint16_t* x) {
  union {
    WmmaFrag b;
    uint4 u[2];
  } v;
  v.u[0] = *reinterpret_cast<const uint4*>(x);
  v.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return v.b;
}

__device__ __forceinline__ std::uint16_t FloatToBf16Rne(float x) {
  const std::uint32_t bits = __float_as_uint(x);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                    16);
}

rocblas_status RunBf16GemmTN(rocblas_handle blas, VaeWeightCache* cache,
                             rocblas_int m, rocblas_int n, rocblas_int k,
                             float alpha, const hip_bfloat16* a,
                             rocblas_int lda, const hip_bfloat16* b,
                             rocblas_int ldb, float beta, hip_bfloat16* c,
                             rocblas_int ldc) {
  const auto call = [&](rocblas_gemm_algo algo, rocblas_int solution) {
    return rocblas_gemm_ex(
        blas, rocblas_operation_transpose, rocblas_operation_none, m, n, k,
        &alpha, a, rocblas_datatype_bf16_r, lda, b, rocblas_datatype_bf16_r,
        ldb, &beta, c, rocblas_datatype_bf16_r, ldc, c, rocblas_datatype_bf16_r,
        ldc, rocblas_datatype_f32_r, algo, solution, 0);
  };
  if (cache && cache->bf16_solution_ != 0) {
    const rocblas_status st =
        call(rocblas_gemm_algo_solution_index, cache->bf16_solution_);
    if (st == rocblas_status_success)
      return st;
    cache->bf16_solution_ = 0;
  }
  return call(rocblas_gemm_algo_standard, 0);
}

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

// Converts Conv3d weight [c_out, c_in, kt, kh, kw] -> [c_out, kt, kh, kw, c_in]
// so k_dim = kt * kh * kw * c_in is contiguous for THWC im2col + TN GEMM.
__global__ void TransposeConv3dWeightToTHWCKernel(
    const hip_bfloat16* __restrict__ src, hip_bfloat16* __restrict__ dst,
    int c_out, int c_in, int kt, int kh, int kw) {
  const std::size_t total =
      static_cast<std::size_t>(c_out) * c_in * kt * kh * kw;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int dw = static_cast<int>(idx % kw);
  std::size_t r = idx / kw;
  const int dh = static_cast<int>(r % kh);
  r /= kh;
  const int dt = static_cast<int>(r % kt);
  r /= kt;
  const int ci = static_cast<int>(r % c_in);
  const int co = static_cast<int>(r / c_in);
  const std::size_t dst_idx =
      ((((static_cast<std::size_t>(co) * kt + dt) * kh + dh) * kw + dw) *
       c_in) +
      ci;
  dst[dst_idx] = src[idx];
}

// Sums [c_out, kt, kh, kw, c_in] across dt=0..kt-1 into [c_out, kh, kw, c_in]
// for exact equivalence when t_in == 1 (causal replicate pad clamps all dt to
// 0).
__global__ void FoldTemporalConv3dWeightKernel(
    const hip_bfloat16* __restrict__ src_thwc,
    hip_bfloat16* __restrict__ dst_t1, int c_out, int c_in, int kt, int kh,
    int kw) {
  const std::size_t total = static_cast<std::size_t>(c_out) * kh * kw * c_in;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int ci = static_cast<int>(idx % c_in);
  std::size_t r = idx / c_in;
  const int dw = static_cast<int>(r % kw);
  r /= kw;
  const int dh = static_cast<int>(r % kh);
  const int co = static_cast<int>(r / kh);
  float sum = 0.0f;
  for (int dt = 0; dt < kt; ++dt) {
    const std::size_t src_idx =
        ((((static_cast<std::size_t>(co) * kt + dt) * kh + dh) * kw + dw) *
         c_in) +
        ci;
    sum += static_cast<float>(src_thwc[src_idx]);
  }
  dst_t1[idx] = hip_bfloat16(sum);
}

bool GetCachedConvWeight(const ModelInventory& inv, VaeWeightCache* cache,
                         const std::string& name, bool fold_t1, int c_out,
                         int c_in, int kt, int kh, int kw, const GpuBuf** out,
                         std::string* error) {
  const std::string thwc_key = name + "#thwc";
  auto it = cache->tensors.find(thwc_key);
  if (it == cache->tensors.end()) {
    GpuBuf thwc_buf;
    if (kt == 1 && kh == 1 && kw == 1) {
      if (!UploadVaeTensor(inv, name, &thwc_buf, error))
        return false;
    } else {
      GpuBuf raw;
      if (!UploadVaeTensor(inv, name, &raw, error))
        return false;
      if (!thwc_buf.Alloc(raw.elems, error))
        return false;
      const int grid = static_cast<int>((raw.elems + 255) / 256);
      hipLaunchKernelGGL(TransposeConv3dWeightToTHWCKernel, dim3(grid),
                         dim3(256), 0, 0, raw.ptr, thwc_buf.ptr, c_out, c_in,
                         kt, kh, kw);
    }
    it = cache->tensors.emplace(thwc_key, std::move(thwc_buf)).first;
  }

  if (!fold_t1 || kt <= 1) {
    *out = &it->second;
    return true;
  }

  const std::string t1_key = name + "#t1";
  auto it_t1 = cache->tensors.find(t1_key);
  if (it_t1 != cache->tensors.end()) {
    *out = &it_t1->second;
    return true;
  }
  const std::size_t folded_elems =
      static_cast<std::size_t>(c_out) * kh * kw * c_in;
  GpuBuf t1_buf;
  if (!t1_buf.Alloc(folded_elems, error))
    return false;
  const int grid = static_cast<int>((folded_elems + 255) / 256);
  hipLaunchKernelGGL(FoldTemporalConv3dWeightKernel, dim3(grid), dim3(256), 0,
                     0, it->second.ptr, t1_buf.ptr, c_out, c_in, kt, kh, kw);
  it_t1 = cache->tensors.emplace(t1_key, std::move(t1_buf)).first;
  *out = &it_t1->second;
  return true;
}

// Packs [c_out, num_taps, c_in] -> [c_in/16, num_taps, c_out, 16] for
// DirectConv*Wmma kernels.
__global__ void PackConv3dForWmmaKernel(
    const hip_bfloat16* __restrict__ src_thwc,
    hip_bfloat16* __restrict__ dst_wmma, int c_out, int c_in, int num_taps) {
  const std::size_t total = static_cast<std::size_t>(c_out) * num_taps * c_in;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int ci = static_cast<int>(idx % c_in);
  std::size_t r = idx / c_in;
  const int tap = static_cast<int>(r % num_taps);
  const int co = static_cast<int>(r / num_taps);
  const int kc = ci >> 4;
  const int ci_in = ci & 15;
  const std::size_t dst_idx =
      (((static_cast<std::size_t>(kc) * num_taps + tap) * c_out + co) << 4) +
      ci_in;
  dst_wmma[dst_idx] = src_thwc[idx];
}

bool GetCachedConv3dWmmaWeight(const ModelInventory& inv, VaeWeightCache* cache,
                               const std::string& name, bool fold_t1, int c_out,
                               int c_in, int kt, const GpuBuf** out,
                               std::string* error) {
  const int eff_kt = fold_t1 ? 1 : kt;
  const int num_taps = eff_kt * 9;
  const std::string wmma_key =
      name + (fold_t1 ? "#t1_wmma" : ("#t" + std::to_string(kt) + "_wmma"));
  auto it = cache->tensors.find(wmma_key);
  if (it != cache->tensors.end()) {
    *out = &it->second;
    return true;
  }
  const GpuBuf* src_buf = nullptr;
  if (!GetCachedConvWeight(inv, cache, name, fold_t1 && kt > 1, c_out, c_in, kt,
                           3, 3, &src_buf, error))
    return false;
  GpuBuf packed;
  if (!packed.Alloc(src_buf->elems, error))
    return false;
  const int grid = static_cast<int>((src_buf->elems + 255) / 256);
  hipLaunchKernelGGL(PackConv3dForWmmaKernel, dim3(grid), dim3(256), 0, 0,
                     src_buf->ptr, packed.ptr, c_out, c_in, num_taps);
  auto [ins_it, _] = cache->tensors.emplace(wmma_key, std::move(packed));
  *out = &ins_it->second;
  return true;
}

// Direct implicit-GEMM 3x3 Conv2d (t_in==1, stride 1, pad 1) in THWC using
// gfx1151 Wave32 WMMA BF16 with fused bias add. Tile: 8x16 pixels x 128 ch.
__launch_bounds__(256) __global__
    void DirectConv3x3WmmaTHWCKernel(const std::uint16_t* __restrict__ in,
                                     const std::uint16_t* __restrict__ w_wmma,
                                     const hip_bfloat16* __restrict__ bias,
                                     std::uint16_t* __restrict__ out, int h,
                                     int w, int c_in, int c_out) {
  constexpr int BH = 8;
  constexpr int BW = 16;
  constexpr int BM = 128;
  constexpr int WM = 4;
  constexpr int WN = 2;
  constexpr int WRS = (BM / 16) / WM;         // 2
  constexpr int WTS = ((BH * BW) / 16) / WN;  // 4

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int wr = wave / WN;
  const int wt = wave % WN;

  const int tile_x = static_cast<int>(blockIdx.x) * BW;
  const int tile_y = static_cast<int>(blockIdx.y) * BH;
  const int rb = static_cast<int>(blockIdx.z) * BM;

  __shared__ __align__(16) std::uint16_t s_in[BH + 2][BW + 2][16];

  WmmaAcc acc[WRS][WTS]{};
  const int k_blocks = c_in >> 4;
  const uint4 zero_u4{0, 0, 0, 0};

  for (int kc = 0; kc < k_blocks; ++kc) {
    if (tid < (BH + 2) * (BW + 2)) {
      const int hy = tid / (BW + 2);
      const int hx = tid % (BW + 2);
      const int ih = tile_y + hy - 1;
      const int iw = tile_x + hx - 1;
      uint4* dst_px = reinterpret_cast<uint4*>(s_in[hy][hx]);
      if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
        const uint4* src_px = reinterpret_cast<const uint4*>(
            in + (static_cast<std::size_t>(ih) * w + iw) * c_in + (kc << 4));
        dst_px[0] = src_px[0];
        dst_px[1] = src_px[1];
      } else {
        dst_px[0] = zero_u4;
        dst_px[1] = zero_u4;
      }
    }
    __syncthreads();

#pragma unroll
    for (int dh = 0; dh < 3; ++dh) {
#pragma unroll
      for (int dw = 0; dw < 3; ++dw) {
        const int tap = dh * 3 + dw;
        const std::uint16_t* w_tap =
            w_wmma +
            ((static_cast<std::size_t>(kc) * 9 + tap) * c_out + rb) * 16;
        WmmaFrag a[WRS];
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          a[i] = LoadWmmaFrag(w_tap + ((wr * WRS + i) * 16 + sl) * 16);
        }
        WmmaFrag b[WTS];
#pragma unroll
        for (int j = 0; j < WTS; ++j) {
          const int p = (wt * WTS + j) * 16 + sl;
          const int py = p >> 4;
          const int px = p & 15;
          b[j] = LoadWmmaFrag(s_in[py + dh][px + dw]);
        }
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
#pragma unroll
          for (int j = 0; j < WTS; ++j) {
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j],
                                                                    acc[i][j]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < WRS; ++i) {
    const int co_base = rb + (wr * WRS + i) * 16;
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int p = (wt * WTS + j) * 16 + sl;
      const int oh = tile_y + (p >> 4);
      const int ow = tile_x + (p & 15);
      union {
        unsigned words[8];
        uint4 vectors[2];
      } store;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int ch = co_base + 2 * z + (lane >> 4);
        const float val = acc[i][j][z] + static_cast<float>(bias[ch]);
        const unsigned own = FloatToBf16Rne(val);
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210U, 0xfedcba98U, false, false);
        store.words[z] = own | (peer << 16);
      }
      if (lane < 16 && oh < h && ow < w) {
        uint4* dest = reinterpret_cast<uint4*>(
            out + (static_cast<std::size_t>(oh) * w + ow) * c_out + co_base);
        dest[0] = store.vectors[0];
        dest[1] = store.vectors[1];
      }
    }
  }
}

// Direct causal implicit-GEMM 3x3x3 Conv3d (t > 1, stride 1, spatial pad 1,
// causal temporal replicate pad) in THWC using gfx1151 Wave32 WMMA BF16 with
// fused bias add.
__launch_bounds__(256) __global__ void DirectConv3d3x3x3WmmaTHWCKernel(
    const std::uint16_t* __restrict__ in,
    const std::uint16_t* __restrict__ w_wmma,
    const hip_bfloat16* __restrict__ bias, std::uint16_t* __restrict__ out,
    int t, int h, int w, int c_in, int c_out) {
  (void)t;
  constexpr int BH = 8;
  constexpr int BW = 16;
  constexpr int BM = 128;
  constexpr int WM = 4;
  constexpr int WN = 2;
  constexpr int WRS = (BM / 16) / WM;         // 2
  constexpr int WTS = ((BH * BW) / 16) / WN;  // 4

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int wr = wave / WN;
  const int wt = wave % WN;

  const int num_cb = c_out >> 7;
  const int ot = static_cast<int>(blockIdx.z) / num_cb;
  const int cb = static_cast<int>(blockIdx.z) - ot * num_cb;
  const int tile_x = static_cast<int>(blockIdx.x) * BW;
  const int tile_y = static_cast<int>(blockIdx.y) * BH;
  const int rb = cb * BM;

  __shared__ __align__(16) std::uint16_t s_in[BH + 2][BW + 2][16];

  WmmaAcc acc[WRS][WTS]{};
  const int k_blocks = c_in >> 4;
  const std::size_t frame_stride = static_cast<std::size_t>(h) * w * c_in;
  const uint4 zero_u4{0, 0, 0, 0};

  for (int kc = 0; kc < k_blocks; ++kc) {
    int loaded_it = -1;
    for (int dt = 0; dt < 3; ++dt) {
      const int raw_it = ot - 2 + dt;
      const int it = (raw_it < 0) ? 0 : raw_it;
      if (it != loaded_it) {
        if (loaded_it >= 0)
          __syncthreads();
        loaded_it = it;
        const std::uint16_t* in_frame =
            in + static_cast<std::size_t>(it) * frame_stride;
        if (tid < (BH + 2) * (BW + 2)) {
          const int hy = tid / (BW + 2);
          const int hx = tid % (BW + 2);
          const int ih = tile_y + hy - 1;
          const int iw = tile_x + hx - 1;
          uint4* dst_px = reinterpret_cast<uint4*>(s_in[hy][hx]);
          if (ih >= 0 && ih < h && iw >= 0 && iw < w) {
            const uint4* src_px = reinterpret_cast<const uint4*>(
                in_frame + (static_cast<std::size_t>(ih) * w + iw) * c_in +
                (kc << 4));
            dst_px[0] = src_px[0];
            dst_px[1] = src_px[1];
          } else {
            dst_px[0] = zero_u4;
            dst_px[1] = zero_u4;
          }
        }
        __syncthreads();
      }

#pragma unroll
      for (int dh = 0; dh < 3; ++dh) {
#pragma unroll
        for (int dw = 0; dw < 3; ++dw) {
          const int tap = (dt * 3 + dh) * 3 + dw;
          const std::uint16_t* w_tap =
              w_wmma +
              ((static_cast<std::size_t>(kc) * 27 + tap) * c_out + rb) * 16;
          WmmaFrag a[WRS];
#pragma unroll
          for (int i = 0; i < WRS; ++i) {
            a[i] = LoadWmmaFrag(w_tap + ((wr * WRS + i) * 16 + sl) * 16);
          }
          WmmaFrag b[WTS];
#pragma unroll
          for (int j = 0; j < WTS; ++j) {
            const int p = (wt * WTS + j) * 16 + sl;
            const int py = p >> 4;
            const int px = p & 15;
            b[j] = LoadWmmaFrag(s_in[py + dh][px + dw]);
          }
#pragma unroll
          for (int i = 0; i < WRS; ++i) {
#pragma unroll
            for (int j = 0; j < WTS; ++j) {
              acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                  a[i], b[j], acc[i][j]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  const std::size_t out_frame = static_cast<std::size_t>(ot) * h * w;
#pragma unroll
  for (int i = 0; i < WRS; ++i) {
    const int co_base = rb + (wr * WRS + i) * 16;
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
      const int p = (wt * WTS + j) * 16 + sl;
      const int oh = tile_y + (p >> 4);
      const int ow = tile_x + (p & 15);
      union {
        unsigned words[8];
        uint4 vectors[2];
      } store;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int ch = co_base + 2 * z + (lane >> 4);
        const float val = acc[i][j][z] + static_cast<float>(bias[ch]);
        const unsigned own = FloatToBf16Rne(val);
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210U, 0xfedcba98U, false, false);
        store.words[z] = own | (peer << 16);
      }
      if (lane < 16 && oh < h && ow < w) {
        uint4* dest = reinterpret_cast<uint4*>(
            out +
            ((out_frame + static_cast<std::size_t>(oh) * w + ow) * c_out) +
            co_base);
        dest[0] = store.vectors[0];
        dest[1] = store.vectors[1];
      }
    }
  }
}

// Fused WMMA FlashAttention for single-head c == 512 (4 waves x 128 channels).
__launch_bounds__(128) __global__
    void MidAttentionWmmaC512Kernel(const std::uint16_t* __restrict__ q_ptr,
                                    const std::uint16_t* __restrict__ k_ptr,
                                    const std::uint16_t* __restrict__ v_ptr,
                                    std::uint16_t* __restrict__ out_ptr,
                                    int n_tok) {
  constexpr int kScaleC = 512;
  // log2(e) / sqrt(512)
  constexpr float kScaleLog2 = 0.063757671f;

  union KvLds {
    std::uint16_t k_tile[32][520];
    std::uint16_t v_tile[512][36];
  };
  __shared__ __align__(16) KvLds kv_lds;
  __shared__ float s_part[4][2][32][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int d_base = wave * 128;
  const int q_row = static_cast<int>(blockIdx.x) * 16 + sl;

  WmmaFrag q[8]{};
  if (q_row < n_tok) {
    const std::uint16_t* q_row_ptr =
        q_ptr + static_cast<std::size_t>(q_row) * kScaleC + d_base;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      q[d] = LoadWmmaFrag(q_row_ptr + d * 16);
    }
  }

  WmmaAcc result[8]{};
  float maximum = -INFINITY;
  float sum = 0.0f;
  const uint4 zero_u4{0, 0, 0, 0};

  for (int base = 0; base < n_tok; base += 32) {
#pragma unroll
    for (int step = 0; step < 16; ++step) {
      const int idx = tid + step * 128;
      const int row = idx >> 6;
      const int col = (idx & 63) << 3;
      const uint4 kv =
          (base + row < n_tok)
              ? *reinterpret_cast<const uint4*>(
                    k_ptr + static_cast<std::size_t>(base + row) * kScaleC +
                    col)
              : zero_u4;
      *reinterpret_cast<uint4*>(&kv_lds.k_tile[row][col]) = kv;
    }
    __syncthreads();

    WmmaAcc scores[2]{};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const WmmaFrag k_frag =
            LoadWmmaFrag(kv_lds.k_tile[half * 16 + sl] + d_base + d * 16);
        scores[half] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            k_frag, q[d], scores[half]);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        s_part[wave][half][lane][z] = scores[half][z];
      }
    }
    __syncthreads();

#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        scores[half][z] = s_part[0][half][lane][z] + s_part[1][half][lane][z] +
                          s_part[2][half][lane][z] + s_part[3][half][lane][z];
      }
    }

    if (base + 32 > n_tok) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          if (base + half * 16 + 2 * z + (lane >> 4) >= n_tok) {
            scores[half][z] = -INFINITY;
          }
        }
      }
    }

    float next = maximum;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        scores[half][z] *= kScaleLog2;
        next = fmaxf(next, scores[half][z]);
      }
    }
    next = fmaxf(next, __uint_as_float(__builtin_amdgcn_permlanex16(
                           __float_as_uint(next), __float_as_uint(next),
                           0x76543210U, 0xfedcba98U, false, false)));

    if (next > maximum) {
      const float corr = __builtin_amdgcn_exp2f(maximum - next);
      sum *= corr;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        result[d] *= corr;
      }
      maximum = next;
    }

    float subtotal = 0.0f;
    WmmaFrag prob[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const float p = __builtin_amdgcn_exp2f(scores[half][z] - maximum);
        subtotal += p;
        const unsigned own = FloatToBf16Rne(p);
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210U, 0xfedcba98U, false, false);
        prob[half][2 * z] = static_cast<short>(lane < 16 ? own : peer);
        prob[half][2 * z + 1] = static_cast<short>(lane < 16 ? peer : own);
      }
    }
    subtotal += __uint_as_float(__builtin_amdgcn_permlanex16(
        __float_as_uint(subtotal), __float_as_uint(subtotal), 0x76543210U,
        0xfedcba98U, false, false));
    sum += subtotal;
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 16; ++step) {
      const int idx = tid + step * 128;
      const int row = idx >> 6;
      const int col = (idx & 63) << 3;
      union {
        uint4 packed;
        std::uint16_t h[8];
      } v_vec;
      v_vec.packed =
          (base + row < n_tok)
              ? *reinterpret_cast<const uint4*>(
                    v_ptr + static_cast<std::size_t>(base + row) * kScaleC +
                    col)
              : zero_u4;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        kv_lds.v_tile[col + i][row] = v_vec.h[i];
      }
    }
    __syncthreads();

#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const WmmaFrag v_frag =
            LoadWmmaFrag(kv_lds.v_tile[d_base + d * 16 + sl] + half * 16);
        result[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            v_frag, prob[half], result[d]);
      }
    }
    __syncthreads();
  }

  if (q_row < n_tok) {
    const float inv_sum = __builtin_amdgcn_rcpf(sum);
    std::uint16_t* dst_row =
        out_ptr + static_cast<std::size_t>(q_row) * kScaleC + d_base;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        dst_row[d * 16 + 2 * z + (lane >> 4)] =
            FloatToBf16Rne(result[d][z] * inv_sum);
      }
    }
  }
}

__global__ void Rgb24ToVaeInputTHWCKernel(const std::uint8_t* __restrict__ rgb,
                                          hip_bfloat16* __restrict__ out,
                                          std::size_t total_scalars) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_scalars)
    return;
  out[idx] = hip_bfloat16(static_cast<float>(rgb[idx]) / 127.5f - 1.0f);
}

__global__ void VaeOutputTHWCToRgb24Kernel(const hip_bfloat16* __restrict__ in,
                                           std::uint8_t* __restrict__ rgb,
                                           std::size_t total_scalars) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_scalars)
    return;
  float v = (static_cast<float>(in[idx]) + 1.0f) * 127.5f;
  v = fminf(255.0f, fmaxf(0.0f, v));
  rgb[idx] = static_cast<std::uint8_t>(v + 0.5f);
}

__global__ void ExtractLatentMeanToPlanarAndScaleKernel(
    const hip_bfloat16* __restrict__ in_thwc,
    hip_bfloat16* __restrict__ out_planar, std::size_t thw, float scale) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(16) * thw;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx / thw);
  const std::size_t pos = idx - static_cast<std::size_t>(c) * thw;
  out_planar[idx] =
      hip_bfloat16(static_cast<float>(in_thwc[pos * 32 + c]) * scale);
}

__global__ void PlanarLatentToTHWCAndUnscaleKernel(
    const hip_bfloat16* __restrict__ in_planar,
    hip_bfloat16* __restrict__ out_thwc, std::size_t thw, float inv_scale) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(16) * thw;
  if (idx >= total)
    return;
  const std::size_t pos = idx / 16;
  const int c = static_cast<int>(idx - pos * 16);
  out_thwc[idx] = hip_bfloat16(
      static_cast<float>(in_planar[static_cast<std::size_t>(c) * thw + pos]) *
      inv_scale);
}

// Wave32-coalesced GroupNorm stats for THWC [t, hw, c], 32 groups (lane =
// group).
__global__ void GroupNormStatsTHWCKernel(const hip_bfloat16* __restrict__ x,
                                         float* __restrict__ stats, int c,
                                         int t, std::size_t hw) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ft = static_cast<int>(blockIdx.y);
  if (ft >= t)
    return;
  const int c_per_g = c >> 5;
  const std::size_t pos_stride = static_cast<std::size_t>(gridDim.x) * 8;
  const std::size_t pos_start = static_cast<std::size_t>(blockIdx.x) * 8 + warp;
  const hip_bfloat16* frame_x = x + static_cast<std::size_t>(ft) * hw * c;

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  if (c_per_g == 4) {
    const uint2* xv = reinterpret_cast<const uint2*>(frame_x) + lane;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 2);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const uint2 packed = xv[pos * vec_stride];
      const hip_bfloat16* vals = reinterpret_cast<const hip_bfloat16*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v = static_cast<float>(vals[i]);
        local_sum += v;
        local_sq += v * v;
      }
    }
  } else if (c_per_g == 8) {
    const uint4* xv = reinterpret_cast<const uint4*>(frame_x) + lane;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 3);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const uint4 packed = xv[pos * vec_stride];
      const hip_bfloat16* vals = reinterpret_cast<const hip_bfloat16*>(&packed);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = static_cast<float>(vals[i]);
        local_sum += v;
        local_sq += v * v;
      }
    }
  } else if (c_per_g == 16) {
    const uint4* xv = reinterpret_cast<const uint4*>(frame_x) + lane * 2;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 3);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const std::size_t base = pos * vec_stride;
      const uint4 p0 = xv[base + 0];
      const uint4 p1 = xv[base + 1];
      const hip_bfloat16* v0 = reinterpret_cast<const hip_bfloat16*>(&p0);
      const hip_bfloat16* v1 = reinterpret_cast<const hip_bfloat16*>(&p1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = static_cast<float>(v0[i]);
        const float b = static_cast<float>(v1[i]);
        local_sum += a + b;
        local_sq += a * a + b * b;
      }
    }
  } else {
    const int base_c = lane * c_per_g;
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const hip_bfloat16* px = frame_x + pos * c + base_c;
      for (int lc = 0; lc < c_per_g; ++lc) {
        const float v = static_cast<float>(px[lc]);
        local_sum += v;
        local_sq += v * v;
      }
    }
  }

  __shared__ float s_sum[8][32];
  __shared__ float s_sq[8][32];
  s_sum[warp][lane] = local_sum;
  s_sq[warp][lane] = local_sq;
  __syncthreads();

  if (warp == 0) {
    float sum = 0.0f;
    float sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum += s_sum[w][lane];
      sq += s_sq[w][lane];
    }
    const int gt = ft * 32 + lane;
    atomicAdd(&stats[gt * 2 + 0], sum);
    atomicAdd(&stats[gt * 2 + 1], sq);
  }
}

__global__ void GroupNormApplyTHWCKernel(const hip_bfloat16* __restrict__ x,
                                         const float* __restrict__ stats,
                                         const hip_bfloat16* __restrict__ gamma,
                                         const hip_bfloat16* __restrict__ beta,
                                         hip_bfloat16* __restrict__ y, int c,
                                         int t, std::size_t hw, bool silu) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int ft = static_cast<int>(blockIdx.y);
  if (ft >= t)
    return;
  const int c_per_g = c >> 5;
  const int gt = ft * 32 + lane;
  const float inv_n =
      1.0f / static_cast<float>(static_cast<std::size_t>(c_per_g) * hw);
  const float mean = stats[gt * 2 + 0] * inv_n;
  const float var = fmaxf(0.0f, stats[gt * 2 + 1] * inv_n - mean * mean);
  const float inv_std = rsqrtf(var + 1e-6f);

  const std::size_t pos_stride = static_cast<std::size_t>(gridDim.x) * 8;
  const std::size_t pos_start = static_cast<std::size_t>(blockIdx.x) * 8 + warp;
  const std::size_t frame_off = static_cast<std::size_t>(ft) * hw * c;
  const hip_bfloat16* frame_x = x + frame_off;
  hip_bfloat16* frame_y = y + frame_off;
  const int base_c = lane * c_per_g;

  if (c_per_g == 4) {
    float g_val[4], b_val[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      g_val[i] = static_cast<float>(gamma[base_c + i]);
      b_val[i] = static_cast<float>(beta[base_c + i]);
    }
    const uint2* xv = reinterpret_cast<const uint2*>(frame_x) + lane;
    uint2* yv = reinterpret_cast<uint2*>(frame_y) + lane;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 2);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const uint2 in_p = xv[pos * vec_stride];
      uint2 out_p;
      const hip_bfloat16* iv = reinterpret_cast<const hip_bfloat16*>(&in_p);
      hip_bfloat16* ov = reinterpret_cast<hip_bfloat16*>(&out_p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = (static_cast<float>(iv[i]) - mean) * inv_std;
        v = v * g_val[i] + b_val[i];
        if (silu)
          v = v / (1.0f + expf(-v));
        ov[i] = hip_bfloat16(v);
      }
      yv[pos * vec_stride] = out_p;
    }
  } else if (c_per_g == 8) {
    float g_val[8], b_val[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      g_val[i] = static_cast<float>(gamma[base_c + i]);
      b_val[i] = static_cast<float>(beta[base_c + i]);
    }
    const uint4* xv = reinterpret_cast<const uint4*>(frame_x) + lane;
    uint4* yv = reinterpret_cast<uint4*>(frame_y) + lane;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 3);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const uint4 in_p = xv[pos * vec_stride];
      uint4 out_p;
      const hip_bfloat16* iv = reinterpret_cast<const hip_bfloat16*>(&in_p);
      hip_bfloat16* ov = reinterpret_cast<hip_bfloat16*>(&out_p);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = (static_cast<float>(iv[i]) - mean) * inv_std;
        v = v * g_val[i] + b_val[i];
        if (silu)
          v = v / (1.0f + expf(-v));
        ov[i] = hip_bfloat16(v);
      }
      yv[pos * vec_stride] = out_p;
    }
  } else if (c_per_g == 16) {
    float g_val[16], b_val[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      g_val[i] = static_cast<float>(gamma[base_c + i]);
      b_val[i] = static_cast<float>(beta[base_c + i]);
    }
    const uint4* xv = reinterpret_cast<const uint4*>(frame_x) + lane * 2;
    uint4* yv = reinterpret_cast<uint4*>(frame_y) + lane * 2;
    const std::size_t vec_stride = static_cast<std::size_t>(c >> 3);
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const std::size_t base = pos * vec_stride;
      const uint4 in_p0 = xv[base + 0];
      const uint4 in_p1 = xv[base + 1];
      uint4 out_p0, out_p1;
      const hip_bfloat16* iv0 = reinterpret_cast<const hip_bfloat16*>(&in_p0);
      const hip_bfloat16* iv1 = reinterpret_cast<const hip_bfloat16*>(&in_p1);
      hip_bfloat16* ov0 = reinterpret_cast<hip_bfloat16*>(&out_p0);
      hip_bfloat16* ov1 = reinterpret_cast<hip_bfloat16*>(&out_p1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v0 = (static_cast<float>(iv0[i]) - mean) * inv_std;
        v0 = v0 * g_val[i] + b_val[i];
        if (silu)
          v0 = v0 / (1.0f + expf(-v0));
        ov0[i] = hip_bfloat16(v0);
        float v1 = (static_cast<float>(iv1[i]) - mean) * inv_std;
        v1 = v1 * g_val[8 + i] + b_val[8 + i];
        if (silu)
          v1 = v1 / (1.0f + expf(-v1));
        ov1[i] = hip_bfloat16(v1);
      }
      yv[base + 0] = out_p0;
      yv[base + 1] = out_p1;
    }
  } else {
    for (std::size_t pos = pos_start; pos < hw; pos += pos_stride) {
      const hip_bfloat16* px = frame_x + pos * c + base_c;
      hip_bfloat16* py = frame_y + pos * c + base_c;
      for (int lc = 0; lc < c_per_g; ++lc) {
        float v = (static_cast<float>(px[lc]) - mean) * inv_std;
        v = v * static_cast<float>(gamma[base_c + lc]) +
            static_cast<float>(beta[base_c + lc]);
        if (silu)
          v = v / (1.0f + expf(-v));
        py[lc] = hip_bfloat16(v);
      }
    }
  }
}

// THWC vectorized im2col: writes [cur_n, eff_kt * kh * kw, c_in] when c_in % 8
// == 0.
__global__ void CausalIm2Col3dTHWCVec8Kernel(
    const hip_bfloat16* __restrict__ in, hip_bfloat16* __restrict__ col,
    int vec_c, int t_in, int h_in, int w_in, int kt, int kh, int kw, int st,
    int sh, int sw, int h_out, int w_out, std::size_t out_offset,
    std::size_t slice_n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = slice_n * static_cast<std::size_t>(vec_c);
  if (idx >= total)
    return;
  const std::size_t local_i = idx / static_cast<std::size_t>(vec_c);
  const int vc = static_cast<int>(idx - local_i * vec_c);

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

  const uint4* in_v = reinterpret_cast<const uint4*>(in);
  uint4* col_v = reinterpret_cast<uint4*>(col);
  const uint4 zero_v = make_uint4(0, 0, 0, 0);
  const int k_thw = kt * kh * kw;
  std::size_t col_off = (local_i * k_thw) * vec_c + vc;

  for (int dt = 0; dt < kt; ++dt) {
    int it = base_it + dt;
    if (it < 0)
      it = 0;  // causal replicate pad on t=0
    const bool t_ok = (it < t_in);
    const std::size_t t_off = static_cast<std::size_t>(it) * h_in * w_in;
    for (int dh = 0; dh < kh; ++dh) {
      const int ih = base_ih + dh;
      const bool th_ok = t_ok && (ih >= 0 && ih < h_in);
      const std::size_t h_off = t_off + static_cast<std::size_t>(ih) * w_in;
      for (int dw = 0; dw < kw; ++dw) {
        const int iw = base_iw + dw;
        if (th_ok && iw >= 0 && iw < w_in) {
          col_v[col_off] =
              in_v[(h_off + iw) * static_cast<std::size_t>(vec_c) + vc];
        } else {
          col_v[col_off] = zero_v;
        }
        col_off += vec_c;
      }
    }
  }
}

__global__ void CausalIm2Col3dTHWCScalarKernel(
    const hip_bfloat16* __restrict__ in, hip_bfloat16* __restrict__ col,
    int c_in, int t_in, int h_in, int w_in, int kt, int kh, int kw, int st,
    int sh, int sw, int h_out, int w_out, std::size_t out_offset,
    std::size_t slice_n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = slice_n * static_cast<std::size_t>(c_in);
  if (idx >= total)
    return;
  const std::size_t local_i = idx / static_cast<std::size_t>(c_in);
  const int ci = static_cast<int>(idx - local_i * c_in);

  const std::size_t out_i = out_offset + local_i;
  const std::uint32_t hw_out = static_cast<std::uint32_t>(h_out) * w_out;
  const std::uint32_t ot = static_cast<std::uint32_t>(out_i / hw_out);
  const std::uint32_t rem_out = static_cast<std::uint32_t>(out_i - ot * hw_out);
  const int oh = static_cast<int>(rem_out / static_cast<std::uint32_t>(w_out));
  const int ow =
      static_cast<int>(rem_out - static_cast<std::uint32_t>(oh) * w_out);

  const int base_it = static_cast<int>(ot) * st - (kt - 1);
  const int base_ih = (sh == 2) ? (oh * sh) : (oh * sh - (kh / 2));
  const int base_iw = (sw == 2) ? (ow * sw) : (ow * sw - (kw / 2));

  const int k_thw = kt * kh * kw;
  std::size_t col_off = (local_i * k_thw) * c_in + ci;

  for (int dt = 0; dt < kt; ++dt) {
    int it = base_it + dt;
    if (it < 0)
      it = 0;
    const bool t_ok = (it < t_in);
    const std::size_t t_off = static_cast<std::size_t>(it) * h_in * w_in;
    for (int dh = 0; dh < kh; ++dh) {
      const int ih = base_ih + dh;
      const bool th_ok = t_ok && (ih >= 0 && ih < h_in);
      const std::size_t h_off = t_off + static_cast<std::size_t>(ih) * w_in;
      for (int dw = 0; dw < kw; ++dw) {
        const int iw = base_iw + dw;
        hip_bfloat16 val(0.0f);
        if (th_ok && iw >= 0 && iw < w_in) {
          val = in[(h_off + iw) * static_cast<std::size_t>(c_in) + ci];
        }
        col[col_off] = val;
        col_off += c_in;
      }
    }
  }
}

__global__ void AddBiasTHWCVec8Kernel(hip_bfloat16* __restrict__ y,
                                      const hip_bfloat16* __restrict__ bias,
                                      int vec_c, std::size_t n_out) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = n_out * static_cast<std::size_t>(vec_c);
  if (idx >= total)
    return;
  const int vc = static_cast<int>(idx % vec_c);
  uint4* yv = reinterpret_cast<uint4*>(y);
  const uint4* bv = reinterpret_cast<const uint4*>(bias);
  uint4 y_pack = yv[idx];
  const uint4 b_pack = bv[vc];
  hip_bfloat16* yp = reinterpret_cast<hip_bfloat16*>(&y_pack);
  const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&b_pack);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    yp[i] = hip_bfloat16(static_cast<float>(yp[i]) + static_cast<float>(bp[i]));
  }
  yv[idx] = y_pack;
}

__global__ void AddBiasTHWCScalarKernel(hip_bfloat16* __restrict__ y,
                                        const hip_bfloat16* __restrict__ bias,
                                        int c_out, std::size_t n_out) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_out * static_cast<std::size_t>(c_out))
    return;
  const int c = static_cast<int>(idx % c_out);
  y[idx] =
      hip_bfloat16(static_cast<float>(y[idx]) + static_cast<float>(bias[c]));
}

__global__ void AddInPlaceVec8Kernel(hip_bfloat16* __restrict__ dst,
                                     const hip_bfloat16* __restrict__ src,
                                     std::size_t n_vec) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec)
    return;
  uint4* dv = reinterpret_cast<uint4*>(dst);
  const uint4* sv = reinterpret_cast<const uint4*>(src);
  uint4 d_pack = dv[idx];
  const uint4 s_pack = sv[idx];
  hip_bfloat16* dp = reinterpret_cast<hip_bfloat16*>(&d_pack);
  const hip_bfloat16* sp = reinterpret_cast<const hip_bfloat16*>(&s_pack);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dp[i] = hip_bfloat16(static_cast<float>(dp[i]) + static_cast<float>(sp[i]));
  }
  dv[idx] = d_pack;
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

__global__ void AddResidualVec8Kernel(hip_bfloat16* __restrict__ dst,
                                      const hip_bfloat16* __restrict__ a,
                                      const hip_bfloat16* __restrict__ b,
                                      std::size_t n_vec) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec)
    return;
  uint4* dv = reinterpret_cast<uint4*>(dst);
  const uint4* av = reinterpret_cast<const uint4*>(a);
  const uint4* bv = reinterpret_cast<const uint4*>(b);
  const uint4 ap = av[idx];
  const uint4 bp = bv[idx];
  uint4 dp;
  const hip_bfloat16* a_bf = reinterpret_cast<const hip_bfloat16*>(&ap);
  const hip_bfloat16* b_bf = reinterpret_cast<const hip_bfloat16*>(&bp);
  hip_bfloat16* d_bf = reinterpret_cast<hip_bfloat16*>(&dp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    d_bf[i] =
        hip_bfloat16(static_cast<float>(a_bf[i]) + static_cast<float>(b_bf[i]));
  }
  dv[idx] = dp;
}

__global__ void AddResidualScalarKernel(hip_bfloat16* __restrict__ dst,
                                        const hip_bfloat16* __restrict__ a,
                                        const hip_bfloat16* __restrict__ b,
                                        std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  dst[idx] =
      hip_bfloat16(static_cast<float>(a[idx]) + static_cast<float>(b[idx]));
}

__global__ void DepthToSpace3dTHWCVec8Kernel(
    const hip_bfloat16* __restrict__ in, hip_bfloat16* __restrict__ out,
    int vec_c, int t_in, int h_in, int w_in, int st, int sh, int sw,
    int t_out) {
  (void)t_in;
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  const std::size_t out_pix_total =
      static_cast<std::size_t>(t_out) * h_out * w_out;
  const std::size_t total = out_pix_total * static_cast<std::size_t>(vec_c);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t out_pix = idx / static_cast<std::size_t>(vec_c);
  const int vc = static_cast<int>(idx - out_pix * vec_c);
  const int ow = static_cast<int>(out_pix % w_out);
  const std::size_t r1 = out_pix / w_out;
  const int oh = static_cast<int>(r1 % h_out);
  const int ot = static_cast<int>(r1 / h_out);

  const int t_full = (st > 1 && ot > 0) ? (ot + 1) : ot;
  const int it = t_full / st;
  const int dt = t_full % st;
  const int ih = oh / sh;
  const int dh = oh % sh;
  const int iw = ow / sw;
  const int dw = ow % sw;

  const int sub_idx = (dh * sw + dw) * st + dt;
  const std::size_t in_pix =
      (static_cast<std::size_t>(it) * h_in + ih) * w_in + iw;
  const int factor = sh * sw * st;
  // in is [t_in, h_in, w_in, factor * c_out]; in PyTorch rearrange
  // "(c dh dw dt) -> ... c", sub_idx is outer to c_out.
  const std::size_t in_vec_idx =
      (in_pix * factor + sub_idx) * static_cast<std::size_t>(vec_c) + vc;

  const uint4* in_v = reinterpret_cast<const uint4*>(in);
  uint4* out_v = reinterpret_cast<uint4*>(out);
  out_v[idx] = in_v[in_vec_idx];
}

__global__ void DepthToSpace3dTHWCScalarKernel(
    const hip_bfloat16* __restrict__ in, hip_bfloat16* __restrict__ out,
    int c_out, int t_in, int h_in, int w_in, int st, int sh, int sw,
    int t_out) {
  (void)t_in;
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  const std::size_t total =
      static_cast<std::size_t>(t_out) * h_out * w_out * c_out;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const int oc = static_cast<int>(idx % c_out);
  const std::size_t out_pix = idx / c_out;
  const int ow = static_cast<int>(out_pix % w_out);
  const std::size_t r1 = out_pix / w_out;
  const int oh = static_cast<int>(r1 % h_out);
  const int ot = static_cast<int>(r1 / h_out);

  const int t_full = (st > 1 && ot > 0) ? (ot + 1) : ot;
  const int it = t_full / st;
  const int dt = t_full % st;
  const int ih = oh / sh;
  const int dh = oh % sh;
  const int iw = ow / sw;
  const int dw = ow % sw;

  const int ic = ((dh * sw + dw) * st + dt) * c_out + oc;
  const std::size_t in_pix =
      (static_cast<std::size_t>(it) * h_in + ih) * w_in + iw;
  const int c_in = sh * sw * st * c_out;
  out[idx] = in[in_pix * c_in + ic];
}

__global__ void OnlineSoftmaxTileKernel(const float* __restrict__ s_tile,
                                        hip_bfloat16* __restrict__ p_tile,
                                        float* __restrict__ m_buf,
                                        float* __restrict__ l_buf,
                                        float* __restrict__ corr_buf, int cur_q,
                                        int cur_k, bool first_k) {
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
  const float m_old = first_k ? -1e30f : m_buf[iq];
  const float m_new = first_k ? tile_max : fmaxf(m_old, tile_max);
  const float alpha_corr = first_k ? 0.0f : expf(m_old - m_new);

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
    l_buf[iq] = first_k ? s_red[0] : (l_buf[iq] * alpha_corr + s_red[0]);
    corr_buf[iq] = alpha_corr;
  }
}

__global__ void AccumulateOnlineAttnKernel(
    float* __restrict__ o_acc, const hip_bfloat16* __restrict__ o_tile,
    const float* __restrict__ corr_buf, int cur_q, int c, bool first_k) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::size_t>(cur_q) * c)
    return;
  if (first_k) {
    o_acc[idx] = static_cast<float>(o_tile[idx]);
  } else {
    const int iq = static_cast<int>(idx / c);
    o_acc[idx] = o_acc[idx] * corr_buf[iq] + static_cast<float>(o_tile[idx]);
  }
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

__global__ void TransposeBf16Kernel(const hip_bfloat16* __restrict__ in,
                                    hip_bfloat16* __restrict__ out, int rows,
                                    int cols) {
  __shared__ hip_bfloat16 tile[32][33];
  const int x =
      static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  const int y =
      static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.y);
  for (int j = 0; j < 32; j += 8) {
    if (x < cols && (y + j) < rows) {
      tile[threadIdx.y + j][threadIdx.x] =
          in[static_cast<std::size_t>(y + j) * cols + x];
    }
  }
  __syncthreads();
  const int tx =
      static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
  const int ty =
      static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.y);
  for (int j = 0; j < 32; j += 8) {
    if (tx < rows && (ty + j) < cols) {
      out[static_cast<std::size_t>(ty + j) * rows + tx] =
          tile[threadIdx.x][threadIdx.y + j];
    }
  }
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
  const bool fold_t1 = (t_in == 1 && kt > 1);
  const int eff_kt = fold_t1 ? 1 : kt;
  const std::size_t k_dim = static_cast<std::size_t>(eff_kt) * kh * kw * c_in;

  const GpuBuf* b_buf = nullptr;
  if (!GetCachedVaeTensor(inv, cache, prefix + ".bias", &b_buf, error))
    return false;
  if (!out->Alloc(n_out * static_cast<std::size_t>(c_out), error))
    return false;

  const int threads = 256;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  // Direct implicit-GEMM 3x3 / 3x3x3 WMMA BF16 fast paths for stride-1 3x3
  // convs (eliminates im2col buffer traffic and fuses bias add).
  if (t_in == 1 && eff_kt == 1 && kh == 3 && kw == 3 && st == 1 && sh == 1 &&
      sw == 1 && (c_in % 16 == 0) && (c_out % 128 == 0)) {
    const GpuBuf* w_wmma = nullptr;
    if (!GetCachedConv3dWmmaWeight(inv, cache, prefix + ".weight", true, c_out,
                                   c_in, kt, &w_wmma, error))
      return false;
    std::chrono::steady_clock::time_point tg0;
    if (cache->prof)
      tg0 = std::chrono::steady_clock::now();
    const dim3 grid(static_cast<unsigned>((*w_out + 15) / 16),
                    static_cast<unsigned>((*h_out + 7) / 8),
                    static_cast<unsigned>(c_out / 128));
    hipLaunchKernelGGL(DirectConv3x3WmmaTHWCKernel, grid, dim3(256), 0, 0,
                       reinterpret_cast<const std::uint16_t*>(in.ptr),
                       reinterpret_cast<const std::uint16_t*>(w_wmma->ptr),
                       b_buf->ptr, reinterpret_cast<std::uint16_t*>(out->ptr),
                       *h_out, *w_out, c_in, c_out);
    if (cache->prof) {
      (void)hipDeviceSynchronize();
      cache->gemm_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tg0)
                            .count();
    }
    return true;
  }
  if (t_in > 1 && eff_kt == 3 && kh == 3 && kw == 3 && st == 1 && sh == 1 &&
      sw == 1 && (c_in % 16 == 0) && (c_out % 128 == 0)) {
    const GpuBuf* w_wmma = nullptr;
    if (!GetCachedConv3dWmmaWeight(inv, cache, prefix + ".weight", false, c_out,
                                   c_in, kt, &w_wmma, error))
      return false;
    std::chrono::steady_clock::time_point tg0;
    if (cache->prof)
      tg0 = std::chrono::steady_clock::now();
    const dim3 grid(static_cast<unsigned>((*w_out + 15) / 16),
                    static_cast<unsigned>((*h_out + 7) / 8),
                    static_cast<unsigned>((*t_out) * (c_out / 128)));
    hipLaunchKernelGGL(DirectConv3d3x3x3WmmaTHWCKernel, grid, dim3(256), 0, 0,
                       reinterpret_cast<const std::uint16_t*>(in.ptr),
                       reinterpret_cast<const std::uint16_t*>(w_wmma->ptr),
                       b_buf->ptr, reinterpret_cast<std::uint16_t*>(out->ptr),
                       *t_out, *h_out, *w_out, c_in, c_out);
    if (cache->prof) {
      (void)hipDeviceSynchronize();
      cache->gemm_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tg0)
                            .count();
    }
    return true;
  }

  const GpuBuf* w_buf = nullptr;
  if (!GetCachedConvWeight(inv, cache, prefix + ".weight", fold_t1, c_out, c_in,
                           kt, kh, kw, &w_buf, error))
    return false;

  if (eff_kt == 1 && kh == 1 && kw == 1 && st == 1 && sh == 1 && sw == 1) {
    // 1x1x1 stride-1 fast path in THWC:
    // W_cm[c_in, c_out]^T * In_cm[c_in, n_out] -> Out_cm[c_out, n_out].
    std::chrono::steady_clock::time_point tg0;
    if (cache->prof)
      tg0 = std::chrono::steady_clock::now();
    const rocblas_status st_gemm = RunBf16GemmTN(
        blas, cache, static_cast<rocblas_int>(c_out),
        static_cast<rocblas_int>(n_out), static_cast<rocblas_int>(c_in), alpha,
        w_buf->ptr, static_cast<rocblas_int>(c_in), in.ptr,
        static_cast<rocblas_int>(c_in), beta, out->ptr,
        static_cast<rocblas_int>(c_out));
    if (cache->prof) {
      (void)hipDeviceSynchronize();
      cache->gemm_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tg0)
                            .count();
    }
    if (st_gemm != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_ex failed in VAE Conv3d 1x1: " + prefix;
      return false;
    }
  } else {
    // Cap im2col buffer at 256 MB (128M BF16 elements) to fit unified memory.
    constexpr std::size_t kMaxColElems = 128ULL * 1024 * 1024;
    const std::size_t slice_cap = std::min(
        n_out, std::max<std::size_t>(
                   1024, kMaxColElems / std::max<std::size_t>(1, k_dim)));
    if (!cache->col_buf.Alloc(k_dim * slice_cap, error))
      return false;

    for (std::size_t off = 0; off < n_out; off += slice_cap) {
      const std::size_t cur_n = std::min(slice_cap, n_out - off);
      std::chrono::steady_clock::time_point t0, t1;
      if (cache->prof)
        t0 = std::chrono::steady_clock::now();
      if (c_in % 8 == 0) {
        const int vec_c = c_in / 8;
        const std::size_t work = cur_n * static_cast<std::size_t>(vec_c);
        const int grid = static_cast<int>((work + threads - 1) / threads);
        hipLaunchKernelGGL(CausalIm2Col3dTHWCVec8Kernel, dim3(grid),
                           dim3(threads), 0, 0, in.ptr, cache->col_buf.ptr,
                           vec_c, t_in, h_in, w_in, eff_kt, kh, kw, st, sh, sw,
                           *h_out, *w_out, off, cur_n);
      } else {
        const std::size_t work = cur_n * static_cast<std::size_t>(c_in);
        const int grid = static_cast<int>((work + threads - 1) / threads);
        hipLaunchKernelGGL(CausalIm2Col3dTHWCScalarKernel, dim3(grid),
                           dim3(threads), 0, 0, in.ptr, cache->col_buf.ptr,
                           c_in, t_in, h_in, w_in, eff_kt, kh, kw, st, sh, sw,
                           *h_out, *w_out, off, cur_n);
      }
      if (cache->prof) {
        (void)hipDeviceSynchronize();
        t1 = std::chrono::steady_clock::now();
        cache->im2col_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
      }

      // Col-major TN: Out_cm[c_out, cur_n] = W_cm^T[c_out, k_dim] *
      // Col_cm[k_dim, cur_n] with contiguous ldc = c_out.
      hip_bfloat16* out_slice =
          out->ptr + off * static_cast<std::size_t>(c_out);
      const rocblas_status st_gemm = RunBf16GemmTN(
          blas, cache, static_cast<rocblas_int>(c_out),
          static_cast<rocblas_int>(cur_n), static_cast<rocblas_int>(k_dim),
          alpha, w_buf->ptr, static_cast<rocblas_int>(k_dim),
          cache->col_buf.ptr, static_cast<rocblas_int>(k_dim), beta, out_slice,
          static_cast<rocblas_int>(c_out));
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

  if (c_out % 8 == 0) {
    const int vec_c = c_out / 8;
    const std::size_t work = n_out * static_cast<std::size_t>(vec_c);
    const int grid_bias = static_cast<int>((work + threads - 1) / threads);
    hipLaunchKernelGGL(AddBiasTHWCVec8Kernel, dim3(grid_bias), dim3(threads), 0,
                       0, out->ptr, b_buf->ptr, vec_c, n_out);
  } else {
    const int grid_bias = static_cast<int>(
        (n_out * static_cast<std::size_t>(c_out) + threads - 1) / threads);
    hipLaunchKernelGGL(AddBiasTHWCScalarKernel, dim3(grid_bias), dim3(threads),
                       0, 0, out->ptr, b_buf->ptr, c_out, n_out);
  }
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
  const int blocks_x = static_cast<int>(
      std::min<std::size_t>(256, std::max<std::size_t>(1, (hw + 7) / 8)));
  std::chrono::steady_clock::time_point tg0;
  if (cache->prof)
    tg0 = std::chrono::steady_clock::now();
  hipLaunchKernelGGL(GroupNormStatsTHWCKernel, dim3(blocks_x, t), dim3(256), 0,
                     0, in.ptr, cache->gn_stats, c, t, hw);
  hipLaunchKernelGGL(GroupNormApplyTHWCKernel, dim3(blocks_x, t), dim3(256), 0,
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
  if (total % 8 == 0) {
    const std::size_t n_vec = total / 8;
    const int grid = static_cast<int>((n_vec + 255) / 256);
    hipLaunchKernelGGL(AddInPlaceVec8Kernel, dim3(grid), dim3(256), 0, 0,
                       out->ptr, res_src->ptr, n_vec);
  } else {
    const int grid = static_cast<int>((total + 255) / 256);
    hipLaunchKernelGGL(AddInPlaceKernel, dim3(grid), dim3(256), 0, 0, out->ptr,
                       res_src->ptr, total);
  }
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

  if (!RunGroupNormSilu(inv, cache, prefix + ".group_norm", in, c, t, h, w,
                        false, &cache->attn_normed, error)) {
    return false;
  }

  std::chrono::steady_clock::time_point ta0;
  if (cache->prof)
    ta0 = std::chrono::steady_clock::now();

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
  if (!cache->attn_q.Alloc(nc, error) || !cache->attn_k.Alloc(nc, error) ||
      !cache->attn_v.Alloc(nc, error) || !cache->attn_out_f.Alloc(nc, error) ||
      !cache->attn_proj_f.Alloc(nc, error)) {
    return false;
  }

  constexpr int kBq = 2048;
  constexpr int kBk = 4096;
  const bool use_wmma_attn = (c == 512 && n_tok <= 4096);
  if (!use_wmma_attn) {
    if (!cache->EnsureMidAttnScratch(kBq, kBk, c, error) ||
        !cache->attn_v_t.Alloc(nc, error)) {
      return false;
    }
  }

  const float alpha1 = 1.0f;
  const float beta0 = 0.0f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(c));

  auto linear_nc = [&](const hip_bfloat16* src_ptr, const GpuBuf* w_mat,
                       const GpuBuf* b_vec, GpuBuf* dst) -> bool {
    const rocblas_status st =
        RunBf16GemmTN(blas, cache, c, n_tok, c, alpha1, w_mat->ptr, c, src_ptr,
                      c, beta0, dst->ptr, c);
    if (st != rocblas_status_success) {
      if (error)
        *error = "rocblas_gemm_ex failed in VAE mid_block attention";
      return false;
    }
    if (c % 8 == 0) {
      const int vec_c = c / 8;
      const std::size_t work = static_cast<std::size_t>(n_tok) * vec_c;
      hipLaunchKernelGGL(AddBiasTHWCVec8Kernel,
                         dim3(static_cast<int>((work + 255) / 256)), dim3(256),
                         0, 0, dst->ptr, b_vec->ptr, vec_c,
                         static_cast<std::size_t>(n_tok));
    } else {
      hipLaunchKernelGGL(AddBiasTHWCScalarKernel,
                         dim3(static_cast<int>((nc + 255) / 256)), dim3(256), 0,
                         0, dst->ptr, b_vec->ptr, c,
                         static_cast<std::size_t>(n_tok));
    }
    return true;
  };

  for (int ft = 0; ft < t; ++ft) {
    const hip_bfloat16* x_frame =
        cache->attn_normed.ptr + static_cast<std::size_t>(ft) * nc;
    if (!linear_nc(x_frame, wq, bq, &cache->attn_q) ||
        !linear_nc(x_frame, wk, bk, &cache->attn_k) ||
        !linear_nc(x_frame, wv, bv, &cache->attn_v)) {
      return false;
    }

    if (use_wmma_attn) {
      hipLaunchKernelGGL(
          MidAttentionWmmaC512Kernel, dim3((n_tok + 15) / 16), dim3(128), 0, 0,
          reinterpret_cast<const std::uint16_t*>(cache->attn_q.ptr),
          reinterpret_cast<const std::uint16_t*>(cache->attn_k.ptr),
          reinterpret_cast<const std::uint16_t*>(cache->attn_v.ptr),
          reinterpret_cast<std::uint16_t*>(cache->attn_out_f.ptr), n_tok);
    } else {
      hipLaunchKernelGGL(TransposeBf16Kernel,
                         dim3((c + 31) / 32, (n_tok + 31) / 32), dim3(32, 8), 0,
                         0, cache->attn_v.ptr, cache->attn_v_t.ptr, n_tok, c);
      for (int q0 = 0; q0 < n_tok; q0 += kBq) {
        const int cur_q = std::min(kBq, n_tok - q0);
        const hip_bfloat16* q_tile =
            cache->attn_q.ptr + static_cast<std::size_t>(q0) * c;
        for (int k0 = 0; k0 < n_tok; k0 += kBk) {
          const bool first_k = (k0 == 0);
          const int cur_k = std::min(kBk, n_tok - k0);
          const hip_bfloat16* k_tile =
              cache->attn_k.ptr + static_cast<std::size_t>(k0) * c;

          const rocblas_status st_qk = rocblas_gemm_ex(
              blas, rocblas_operation_transpose, rocblas_operation_none, cur_k,
              cur_q, c, &scale, k_tile, rocblas_datatype_bf16_r, c, q_tile,
              rocblas_datatype_bf16_r, c, &beta0, cache->attn_s_tile,
              rocblas_datatype_f32_r, cur_k, cache->attn_s_tile,
              rocblas_datatype_f32_r, cur_k, rocblas_datatype_f32_r,
              rocblas_gemm_algo_standard, 0, 0);
          if (st_qk != rocblas_status_success) {
            if (error)
              *error = "rocblas_gemm_ex QK failed in VAE mid_block attention";
            return false;
          }

          hipLaunchKernelGGL(OnlineSoftmaxTileKernel, dim3(cur_q), dim3(256), 0,
                             0, cache->attn_s_tile, cache->attn_p_tile.ptr,
                             cache->attn_m, cache->attn_l, cache->attn_corr,
                             cur_q, cur_k, first_k);

          const rocblas_status st_pv = RunBf16GemmTN(
              blas, cache, c, cur_q, cur_k, alpha1, cache->attn_v_t.ptr + k0,
              n_tok, cache->attn_p_tile.ptr, cur_k, beta0,
              cache->attn_o_tile.ptr, c);
          if (st_pv != rocblas_status_success) {
            if (error)
              *error = "rocblas_gemm_ex PV failed in VAE mid_block attention";
            return false;
          }

          const std::size_t cur_qc = static_cast<std::size_t>(cur_q) * c;
          hipLaunchKernelGGL(AccumulateOnlineAttnKernel,
                             dim3(static_cast<int>((cur_qc + 255) / 256)),
                             dim3(256), 0, 0, cache->attn_o_acc,
                             cache->attn_o_tile.ptr, cache->attn_corr, cur_q, c,
                             first_k);
        }

        const std::size_t cur_qc = static_cast<std::size_t>(cur_q) * c;
        hipLaunchKernelGGL(
            FinalizeOnlineAttnKernel,
            dim3(static_cast<int>((cur_qc + 255) / 256)), dim3(256), 0, 0,
            cache->attn_o_acc, cache->attn_l,
            cache->attn_out_f.ptr + static_cast<std::size_t>(q0) * c, cur_q, c);
      }
    }

    if (!linear_nc(cache->attn_out_f.ptr, wo, bo, &cache->attn_proj_f)) {
      return false;
    }

    const hip_bfloat16* res_in = in.ptr + static_cast<std::size_t>(ft) * nc;
    hip_bfloat16* out_frame = out->ptr + static_cast<std::size_t>(ft) * nc;
    if (nc % 8 == 0) {
      const std::size_t n_vec = nc / 8;
      hipLaunchKernelGGL(
          AddResidualVec8Kernel, dim3(static_cast<int>((n_vec + 255) / 256)),
          dim3(256), 0, 0, out_frame, res_in, cache->attn_proj_f.ptr, n_vec);
    } else {
      hipLaunchKernelGGL(AddResidualScalarKernel,
                         dim3(static_cast<int>((nc + 255) / 256)), dim3(256), 0,
                         0, out_frame, res_in, cache->attn_proj_f.ptr, nc);
    }
  }

  if (cache->prof) {
    (void)hipDeviceSynchronize();
    cache->attn_ms += std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - ta0)
                          .count();
  }
  return true;
}

bool VaeEncodeTileHip(const ModelInventory& inv, rocblas_handle blas,
                      VaeWeightCache* cache,
                      const std::vector<std::uint8_t>& rgb24, int t, int h,
                      int w, hip_bfloat16** d_latent_out, int* t_lat_out,
                      int* h_lat_out, int* w_lat_out, std::string* error) {
  const std::size_t pix_total = static_cast<std::size_t>(t) * h * w;
  const std::size_t rgb_scalars = pix_total * 3;
  std::uint8_t* d_rgb = nullptr;
  if (hipMalloc(&d_rgb, rgb24.size()) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for RGB24 input";
    return false;
  }
  (void)hipMemcpy(d_rgb, rgb24.data(), rgb24.size(), hipMemcpyHostToDevice);

  GpuBuf cur;
  if (!cur.Alloc(rgb_scalars, error)) {
    (void)hipFree(d_rgb);
    return false;
  }
  hipLaunchKernelGGL(Rgb24ToVaeInputTHWCKernel,
                     dim3(static_cast<int>((rgb_scalars + 255) / 256)),
                     dim3(256), 0, 0, d_rgb, cur.ptr, rgb_scalars);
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

  const std::size_t lat_thw = static_cast<std::size_t>(ct) * ch * cw;
  const std::size_t lat_elems = static_cast<std::size_t>(16) * lat_thw;
  if (hipMalloc(d_latent_out, lat_elems * sizeof(hip_bfloat16)) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for VAE latent";
    return false;
  }
  hipLaunchKernelGGL(ExtractLatentMeanToPlanarAndScaleKernel,
                     dim3(static_cast<int>((lat_elems + 255) / 256)), dim3(256),
                     0, 0, nxt.ptr, *d_latent_out, lat_thw, kVaeScale);

  *t_lat_out = ct;
  *h_lat_out = ch;
  *w_lat_out = cw;
  return true;
}

bool VaeDecodeTileHip(const ModelInventory& inv, rocblas_handle blas,
                      VaeWeightCache* cache, const hip_bfloat16* d_latent,
                      int t_lat, int h_lat, int w_lat, int target_t,
                      int target_h, int target_w,
                      std::vector<std::uint8_t>* rgb24_out,
                      std::string* error) {
  const std::size_t lat_thw = static_cast<std::size_t>(t_lat) * h_lat * w_lat;
  const std::size_t lat_elems = static_cast<std::size_t>(16) * lat_thw;
  GpuBuf z_buf, cur, nxt;
  if (!z_buf.Alloc(lat_elems, error))
    return false;
  hipLaunchKernelGGL(PlanarLatentToTHWCAndUnscaleKernel,
                     dim3(static_cast<int>((lat_elems + 255) / 256)), dim3(256),
                     0, 0, d_latent, z_buf.ptr, lat_thw, 1.0f / kVaeScale);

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
      if (cc % 8 == 0) {
        const int vec_c = cc / 8;
        const std::size_t work = static_cast<std::size_t>(next_t) * next_h *
                                 next_w * static_cast<std::size_t>(vec_c);
        hipLaunchKernelGGL(DepthToSpace3dTHWCVec8Kernel,
                           dim3(static_cast<int>((work + 255) / 256)),
                           dim3(256), 0, 0, nxt.ptr, cur.ptr, vec_c, ct, ch, cw,
                           st, 2, 2, next_t);
      } else {
        hipLaunchKernelGGL(DepthToSpace3dTHWCScalarKernel,
                           dim3(static_cast<int>((d2s_elems + 255) / 256)),
                           dim3(256), 0, 0, nxt.ptr, cur.ptr, cc, ct, ch, cw,
                           st, 2, 2, next_t);
      }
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
  const std::size_t out_scalars = out_pix * 3;
  std::uint8_t* d_rgb = nullptr;
  if (hipMalloc(&d_rgb, out_scalars) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for RGB24 output";
    return false;
  }
  hipLaunchKernelGGL(VaeOutputTHWCToRgb24Kernel,
                     dim3(static_cast<int>((out_scalars + 255) / 256)),
                     dim3(256), 0, 0, nxt.ptr, d_rgb, out_scalars);
  rgb24_out->resize(out_scalars);
  (void)hipMemcpy(rgb24_out->data(), d_rgb, out_scalars, hipMemcpyDeviceToHost);
  (void)hipFree(d_rgb);
  return true;
}

// Plans the fewest equal-length tiles (<= max_tile, multiple of align) that
// cover [0, total) with at least `overlap` shared cells between neighbours,
// spacing starts evenly to minimise redundant compute.
std::vector<int> BuildTileStarts(int total, int max_tile, int overlap,
                                 int align, int* tile_out) {
  std::vector<int> starts;
  if (total <= max_tile) {
    starts.push_back(0);
    *tile_out = total;
    return starts;
  }
  int n = 2;
  int tile = max_tile;
  for (;; ++n) {
    tile = (total + (n - 1) * overlap + n - 1) / n;
    tile = ((tile + align - 1) / align) * align;
    if (tile <= max_tile)
      break;
  }
  tile = std::min(tile, total);
  for (int i = 0; i < n; ++i) {
    const long long num = static_cast<long long>(i) * (total - tile);
    starts.push_back(static_cast<int>((num + (n - 1) / 2) / (n - 1)));
  }
  *tile_out = tile;
  return starts;
}

std::vector<float> FeatherWeight1D(int tile_idx, int num_tiles, int len,
                                   int overlap) {
  std::vector<float> w(static_cast<std::size_t>(len), 1.0f);
  const int left_ov = (tile_idx > 0) ? std::min(overlap, len / 2) : 0;
  const int right_ov =
      (tile_idx + 1 < num_tiles) ? std::min(overlap, len / 2) : 0;
  for (int k = 0; k < left_ov; ++k) {
    w[static_cast<std::size_t>(k)] =
        (static_cast<float>(k) + 0.5f) / static_cast<float>(left_ov);
  }
  for (int k = 0; k < right_ov; ++k) {
    const std::size_t idx = static_cast<std::size_t>(len - 1 - k);
    const float ramp =
        (static_cast<float>(k) + 0.5f) / static_cast<float>(right_ov);
    w[idx] = std::min(w[idx], ramp);
  }
  return w;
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
  constexpr std::size_t kTileThreshold = 2100000ULL;
  constexpr int kMaxTileLat = 96;
  constexpr int kOverlapLat = 8;
  const std::size_t pix_total = static_cast<std::size_t>(t) * h * w;
  const bool use_tiling =
      (h % 8 == 0 && w % 8 == 0) &&
      ((pix_total > kTileThreshold) || (h > 1088) || (w > 1920));
  if (!use_tiling) {
    return VaeEncodeTileHip(inv, blas, cache, rgb24, t, h, w, d_latent_out,
                            t_lat_out, h_lat_out, w_lat_out, error);
  }

  const int h_lat = h / 8;
  const int w_lat = w / 8;
  int tile_h_lat = 0, tile_w_lat = 0;
  const std::vector<int> y_starts =
      BuildTileStarts(h_lat, kMaxTileLat, kOverlapLat, 2, &tile_h_lat);
  const std::vector<int> x_starts =
      BuildTileStarts(w_lat, kMaxTileLat, kOverlapLat, 2, &tile_w_lat);
  const int ny = static_cast<int>(y_starts.size());
  const int nx = static_cast<int>(x_starts.size());

  int t_lat = 0;
  std::vector<float> lat_accum;
  std::vector<float> w_accum(static_cast<std::size_t>(h_lat) * w_lat, 0.0f);

  for (int ty = 0; ty < ny; ++ty) {
    const int ly = y_starts[static_cast<std::size_t>(ty)];
    const int lh = tile_h_lat;
    const int ry = ly * 8;
    const int th = lh * 8;
    const std::vector<float> wy = FeatherWeight1D(ty, ny, lh, kOverlapLat);

    for (int tx = 0; tx < nx; ++tx) {
      const int lx = x_starts[static_cast<std::size_t>(tx)];
      const int lw = tile_w_lat;
      const int rx = lx * 8;
      const int tw = lw * 8;
      const std::vector<float> wx = FeatherWeight1D(tx, nx, lw, kOverlapLat);

      std::vector<std::uint8_t> tile_rgb(static_cast<std::size_t>(t) * th * tw *
                                         3);
      const std::size_t src_row_stride = static_cast<std::size_t>(w) * 3;
      const std::size_t dst_row_stride = static_cast<std::size_t>(tw) * 3;
      for (int ft = 0; ft < t; ++ft) {
        const std::uint8_t* src_f =
            rgb24.data() + static_cast<std::size_t>(ft) * h * src_row_stride;
        std::uint8_t* dst_f = tile_rgb.data() + static_cast<std::size_t>(ft) *
                                                    th * dst_row_stride;
        for (int y = 0; y < th; ++y) {
          std::memcpy(dst_f + static_cast<std::size_t>(y) * dst_row_stride,
                      src_f + (static_cast<std::size_t>(ry + y) * w + rx) * 3,
                      dst_row_stride);
        }
      }

      hip_bfloat16* d_tile_lat = nullptr;
      int tile_t_lat = 0, tile_h_lat = 0, tile_w_lat = 0;
      if (!VaeEncodeTileHip(inv, blas, cache, tile_rgb, t, th, tw, &d_tile_lat,
                            &tile_t_lat, &tile_h_lat, &tile_w_lat, error)) {
        return false;
      }
      if (t_lat == 0) {
        t_lat = tile_t_lat;
        lat_accum.assign(static_cast<std::size_t>(16) * t_lat * h_lat * w_lat,
                         0.0f);
      }

      const std::size_t tile_lat_elems =
          static_cast<std::size_t>(16) * tile_t_lat * lh * lw;
      std::vector<hip_bfloat16> tile_lat_host(tile_lat_elems);
      (void)hipMemcpy(tile_lat_host.data(), d_tile_lat,
                      tile_lat_elems * sizeof(hip_bfloat16),
                      hipMemcpyDeviceToHost);
      (void)hipFree(d_tile_lat);

      for (int y = 0; y < lh; ++y) {
        const float w_row = wy[static_cast<std::size_t>(y)];
        const std::size_t dst_row =
            static_cast<std::size_t>(ly + y) * w_lat + lx;
        for (int x = 0; x < lw; ++x) {
          w_accum[dst_row + static_cast<std::size_t>(x)] +=
              w_row * wx[static_cast<std::size_t>(x)];
        }
      }

      for (int c = 0; c < 16; ++c) {
        for (int ft = 0; ft < t_lat; ++ft) {
          const std::size_t src_ft =
              (static_cast<std::size_t>(c) * t_lat + ft) * lh;
          const std::size_t dst_ft =
              (static_cast<std::size_t>(c) * t_lat + ft) * h_lat;
          for (int y = 0; y < lh; ++y) {
            const float w_row = wy[static_cast<std::size_t>(y)];
            const std::size_t src_off = (src_ft + y) * lw;
            const std::size_t dst_off = (dst_ft + ly + y) * w_lat + lx;
            for (int x = 0; x < lw; ++x) {
              lat_accum[dst_off + static_cast<std::size_t>(x)] +=
                  static_cast<float>(
                      tile_lat_host[src_off + static_cast<std::size_t>(x)]) *
                  (w_row * wx[static_cast<std::size_t>(x)]);
            }
          }
        }
      }
    }
  }

  const std::size_t lat_thw = static_cast<std::size_t>(t_lat) * h_lat * w_lat;
  const std::size_t lat_elems = static_cast<std::size_t>(16) * lat_thw;
  const std::size_t spatial = static_cast<std::size_t>(h_lat) * w_lat;
  std::vector<hip_bfloat16> out_host(lat_elems);
  for (int c = 0; c < 16; ++c) {
    for (int ft = 0; ft < t_lat; ++ft) {
      const std::size_t base =
          (static_cast<std::size_t>(c) * t_lat + ft) * spatial;
      for (std::size_t i = 0; i < spatial; ++i) {
        out_host[base + i] = hip_bfloat16(lat_accum[base + i] / w_accum[i]);
      }
    }
  }

  if (hipMalloc(d_latent_out, lat_elems * sizeof(hip_bfloat16)) != hipSuccess) {
    if (error)
      *error = "hipMalloc failed for tiled VAE latent";
    return false;
  }
  (void)hipMemcpy(*d_latent_out, out_host.data(),
                  lat_elems * sizeof(hip_bfloat16), hipMemcpyHostToDevice);
  *t_lat_out = t_lat;
  *h_lat_out = h_lat;
  *w_lat_out = w_lat;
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
  constexpr std::size_t kTileThreshold = 2100000ULL;
  constexpr int kMaxTileLat = 96;
  constexpr int kOverlapLat = 8;
  constexpr int kOverlapRgb = 64;
  const int est_t = (t_lat <= 1) ? 1 : (1 + (t_lat - 1) * 4);
  const int full_h = h_lat * 8;
  const int full_w = w_lat * 8;
  const bool use_tiling =
      (target_h <= full_h && target_w <= full_w) &&
      ((static_cast<std::size_t>(std::max(est_t, target_t)) * full_h * full_w >
        kTileThreshold) ||
       (full_h > 1088) || (full_w > 1920));

  if (!use_tiling) {
    if (!VaeDecodeTileHip(inv, blas, cache, d_latent, t_lat, h_lat, w_lat,
                          target_t, target_h, target_w, rgb24_out, error)) {
      return false;
    }
  } else {
    const std::size_t lat_elems =
        static_cast<std::size_t>(16) * t_lat * h_lat * w_lat;
    std::vector<hip_bfloat16> lat_host(lat_elems);
    (void)hipMemcpy(lat_host.data(), d_latent, lat_elems * sizeof(hip_bfloat16),
                    hipMemcpyDeviceToHost);

    int tile_h_lat = 0, tile_w_lat = 0;
    const std::vector<int> y_starts =
        BuildTileStarts(h_lat, kMaxTileLat, kOverlapLat, 2, &tile_h_lat);
    const std::vector<int> x_starts =
        BuildTileStarts(w_lat, kMaxTileLat, kOverlapLat, 2, &tile_w_lat);
    const int ny = static_cast<int>(y_starts.size());
    const int nx = static_cast<int>(x_starts.size());

    int out_t = 0;
    std::vector<float> rgb_accum;
    std::vector<float> w_accum(static_cast<std::size_t>(target_h) * target_w,
                               0.0f);

    for (int ty = 0; ty < ny; ++ty) {
      const int ly = y_starts[static_cast<std::size_t>(ty)];
      const int lh = tile_h_lat;
      const int ry = ly * 8;
      const int th = lh * 8;
      const std::vector<float> wy = FeatherWeight1D(ty, ny, th, kOverlapRgb);

      for (int tx = 0; tx < nx; ++tx) {
        const int lx = x_starts[static_cast<std::size_t>(tx)];
        const int lw = tile_w_lat;
        const int rx = lx * 8;
        const int tw = lw * 8;
        const std::vector<float> wx = FeatherWeight1D(tx, nx, tw, kOverlapRgb);

        const std::size_t tile_lat_elems =
            static_cast<std::size_t>(16) * t_lat * lh * lw;
        std::vector<hip_bfloat16> tile_lat_host(tile_lat_elems);
        for (int c = 0; c < 16; ++c) {
          for (int ft = 0; ft < t_lat; ++ft) {
            const std::size_t src_ft =
                (static_cast<std::size_t>(c) * t_lat + ft) * h_lat;
            const std::size_t dst_ft =
                (static_cast<std::size_t>(c) * t_lat + ft) * lh;
            for (int y = 0; y < lh; ++y) {
              std::memcpy(tile_lat_host.data() + (dst_ft + y) * lw,
                          lat_host.data() + (src_ft + ly + y) * w_lat + lx,
                          static_cast<std::size_t>(lw) * sizeof(hip_bfloat16));
            }
          }
        }

        hip_bfloat16* d_tile_lat = nullptr;
        if (hipMalloc(&d_tile_lat, tile_lat_elems * sizeof(hip_bfloat16)) !=
            hipSuccess) {
          if (error)
            *error = "hipMalloc failed for VAE decode tile";
          return false;
        }
        (void)hipMemcpy(d_tile_lat, tile_lat_host.data(),
                        tile_lat_elems * sizeof(hip_bfloat16),
                        hipMemcpyHostToDevice);

        std::vector<std::uint8_t> tile_rgb;
        const bool ok =
            VaeDecodeTileHip(inv, blas, cache, d_tile_lat, t_lat, lh, lw,
                             target_t, th, tw, &tile_rgb, error);
        (void)hipFree(d_tile_lat);
        if (!ok)
          return false;

        const std::size_t frame_pix = static_cast<std::size_t>(th) * tw;
        const int cur_out_t =
            static_cast<int>(tile_rgb.size() / (frame_pix * 3));
        if (out_t == 0) {
          out_t = cur_out_t;
          rgb_accum.assign(
              static_cast<std::size_t>(out_t) * target_h * target_w * 3, 0.0f);
        }

        const int valid_h = std::min(th, target_h - ry);
        const int valid_w = std::min(tw, target_w - rx);
        for (int y = 0; y < valid_h; ++y) {
          const float w_row = wy[static_cast<std::size_t>(y)];
          const std::size_t dst_row =
              static_cast<std::size_t>(ry + y) * target_w + rx;
          for (int x = 0; x < valid_w; ++x) {
            w_accum[dst_row + static_cast<std::size_t>(x)] +=
                w_row * wx[static_cast<std::size_t>(x)];
          }
        }

        for (int ft = 0; ft < out_t; ++ft) {
          const std::uint8_t* src_f =
              tile_rgb.data() + static_cast<std::size_t>(ft) * frame_pix * 3;
          float* dst_f = rgb_accum.data() +
                         static_cast<std::size_t>(ft) * target_h * target_w * 3;
          for (int y = 0; y < valid_h; ++y) {
            const float w_row = wy[static_cast<std::size_t>(y)];
            const std::uint8_t* src_r =
                src_f + static_cast<std::size_t>(y) * tw * 3;
            float* dst_r =
                dst_f + (static_cast<std::size_t>(ry + y) * target_w + rx) * 3;
            for (int x = 0; x < valid_w; ++x) {
              const float w_val = w_row * wx[static_cast<std::size_t>(x)];
              const std::uint8_t* sp = src_r + static_cast<std::size_t>(x) * 3;
              float* dp = dst_r + static_cast<std::size_t>(x) * 3;
              dp[0] += static_cast<float>(sp[0]) * w_val;
              dp[1] += static_cast<float>(sp[1]) * w_val;
              dp[2] += static_cast<float>(sp[2]) * w_val;
            }
          }
        }
      }
    }

    const std::size_t target_pix =
        static_cast<std::size_t>(target_h) * target_w;
    rgb24_out->resize(static_cast<std::size_t>(out_t) * target_pix * 3);
    for (int ft = 0; ft < out_t; ++ft) {
      const float* src_f =
          rgb_accum.data() + static_cast<std::size_t>(ft) * target_pix * 3;
      std::uint8_t* dst_f =
          rgb24_out->data() + static_cast<std::size_t>(ft) * target_pix * 3;
      for (std::size_t i = 0; i < target_pix; ++i) {
        const float inv_w = 1.0f / w_accum[i];
        const float* sp = src_f + i * 3;
        std::uint8_t* dp = dst_f + i * 3;
        for (int c = 0; c < 3; ++c) {
          const int v = static_cast<int>(std::lround(sp[c] * inv_w));
          dp[c] = static_cast<std::uint8_t>(std::clamp(v, 0, 255));
        }
      }
    }
  }

  if (std::getenv("GUFO_VAE_PROF")) {
    std::fprintf(
        stderr,
        "[vae_prof] im2col_ms=%.1f gemm_ms=%.1f gn_ms=%.1f attn_ms=%.1f\n",
        cache->im2col_ms, cache->gemm_ms, cache->gn_ms, cache->attn_ms);
  }
  return true;
}

}  // namespace gufo::seedvr2
