#include <cmath>

#include "dit_ops.hpp"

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

int GridFor(std::size_t n) {
  return static_cast<int>((n + kBlockSize - 1) / kBlockSize);
}

__global__ void AddBiasBf16Kernel(std::uint16_t* __restrict__ y,
                                  const std::uint16_t* __restrict__ bias,
                                  int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx % cols);
  y[idx] = F32ToBf(BfToF32(y[idx]) + BfToF32(bias[c]));
}

__global__ void AddBiasSiluBf16Kernel(std::uint16_t* __restrict__ y,
                                      const std::uint16_t* __restrict__ bias,
                                      int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx % cols);
  const float x = BfToF32(F32ToBf(BfToF32(y[idx]) + BfToF32(bias[c])));
  y[idx] = F32ToBf(x / (1.0f + __expf(-x)));
}

__global__ void AddBiasToF32Kernel(float* __restrict__ y,
                                   const std::uint16_t* __restrict__ bias,
                                   int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx >= total)
    return;
  const int c = static_cast<int>(idx % cols);
  y[idx] += BfToF32(bias[c]);
}

__global__ void F32ToBf16Kernel(const float* __restrict__ in,
                                std::uint16_t* __restrict__ out,
                                std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = F32ToBf(in[idx]);
}

__global__ void BuildDitWindowStaticBf16Kernel(
    const std::uint16_t* __restrict__ src_proj,
    const std::uint16_t* __restrict__ mask_table,
    const std::uint16_t* __restrict__ time_table,
    const std::uint16_t* __restrict__ music_table,
    const std::int32_t* __restrict__ codes, int valid_frames, int padded_frames,
    int hidden, int music_dim, int time_embed_rows,
    std::uint16_t* __restrict__ static_tail,
    std::uint16_t* __restrict__ music_emb_out) {
  const int f = blockIdx.x;
  if (f >= padded_frames)
    return;
  const int tid = threadIdx.x;

  const int mask_id = (f < valid_frames) ? 1 : 0;
  int mark_id = 0;
  if (f % 5 == 0) {
    mark_id = f / 5 + 1;
    if (mark_id >= time_embed_rows)
      mark_id = time_embed_rows - 1;
  }

  std::uint16_t* dst = static_tail + static_cast<std::size_t>(f) * (3 * hidden);
  const std::uint16_t* src_row =
      src_proj + static_cast<std::size_t>(f) * hidden;
  const std::uint16_t* mask_row =
      mask_table + static_cast<std::size_t>(mask_id) * hidden;
  const std::uint16_t* time_row =
      time_table + static_cast<std::size_t>(mark_id) * hidden;

  for (int c = tid; c < hidden; c += kBlockSize) {
    dst[c] = src_row[c];
    dst[hidden + c] = mask_row[c];
    dst[2 * hidden + c] = time_row[c];
  }

  const std::int32_t code = codes[f];
  const std::uint16_t* m_row =
      music_table + static_cast<std::size_t>(code) * music_dim;
  std::uint16_t* m_dst =
      music_emb_out + static_cast<std::size_t>(f) * music_dim;
  for (int c = tid; c < music_dim; c += kBlockSize) {
    m_dst[c] = m_row[c];
  }
}

__global__ void BuildOdeInputBf16Kernel(
    const float* __restrict__ x0, const float* __restrict__ eps,
    const float* __restrict__ ref, const float* __restrict__ noise,
    const float* __restrict__ source_f32, float t_val, int locked,
    int valid_frames, int padded_frames, int cols,
    std::uint16_t* __restrict__ out_bf16) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(padded_frames) * cols;
  if (idx >= total)
    return;
  const int f = static_cast<int>(idx / cols);
  float val = 0.0f;
  if (f < locked) {
    val = (1.0f - t_val) * ref[idx] + t_val * noise[idx];
  } else if (f < valid_frames) {
    val = (1.0f - t_val) * x0[idx] + t_val * eps[idx];
  } else {
    val = source_f32[idx];
  }
  out_bf16[idx] = F32ToBf(val);
}

__global__ void OdeMixStateF32Kernel(const float* __restrict__ x0,
                                     const float* __restrict__ eps, float t_val,
                                     float* __restrict__ state_out,
                                     std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    state_out[idx] = (1.0f - t_val) * x0[idx] + t_val * eps[idx];
}

__global__ void OdeStepUpdateF32Kernel(const float* __restrict__ state,
                                       const float* __restrict__ vel,
                                       float t_val, float* __restrict__ x0_out,
                                       float* __restrict__ eps_out,
                                       std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float st = state[idx];
    const float v = vel[idx];
    x0_out[idx] = st - t_val * v;
    eps_out[idx] = st + (1.0f - t_val) * v;
  }
}

__global__ void TimestepSinCosBf16Kernel(float t_val,
                                         std::uint16_t* __restrict__ out_256) {
  const int i = threadIdx.x;
  if (i >= 128)
    return;
  constexpr float kNegLogMaxPeriod = -9.210340371976184f;  // -log(10000.0f)
  const float freq =
      expf(kNegLogMaxPeriod * static_cast<float>(i) / 128.0f);
  const float arg = t_val * freq;
  float s = 0.0f;
  float c = 0.0f;
  __sincosf(arg, &s, &c);
  out_256[i] = F32ToBf(c);
  out_256[128 + i] = F32ToBf(s);
}

}  // namespace

void LaunchAddBiasBf16(std::uint16_t* d_y, const std::uint16_t* d_bias,
                       int rows, int cols, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  if (n == 0)
    return;
  hipLaunchKernelGGL(AddBiasBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_y, d_bias, rows, cols);
}

void LaunchAddBiasSiluBf16(std::uint16_t* d_y, const std::uint16_t* d_bias,
                           int rows, int cols, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  if (n == 0)
    return;
  hipLaunchKernelGGL(AddBiasSiluBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_y, d_bias, rows, cols);
}

void LaunchAddBiasToF32(float* d_y, const std::uint16_t* d_bias, int rows,
                        int cols, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(rows) * cols;
  if (n == 0)
    return;
  hipLaunchKernelGGL(AddBiasToF32Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_y, d_bias, rows, cols);
}

void LaunchF32ToBf16(const float* d_in, std::uint16_t* d_out, std::size_t n,
                     hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(F32ToBf16Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_in, d_out, n);
}

void LaunchBuildDitWindowStaticBf16(
    const std::uint16_t* d_src_proj, const std::uint16_t* d_mask_table,
    const std::uint16_t* d_time_table, const std::uint16_t* d_music_table,
    const std::int32_t* d_codes, int valid_frames, int padded_frames,
    int hidden, int music_dim, int time_embed_rows,
    std::uint16_t* d_static_tail, std::uint16_t* d_music_emb_out,
    hipStream_t stream) {
  if (padded_frames <= 0)
    return;
  hipLaunchKernelGGL(BuildDitWindowStaticBf16Kernel, dim3(padded_frames),
                     dim3(kBlockSize), 0, stream, d_src_proj, d_mask_table,
                     d_time_table, d_music_table, d_codes, valid_frames,
                     padded_frames, hidden, music_dim, time_embed_rows,
                     d_static_tail, d_music_emb_out);
}

void LaunchBuildOdeInputBf16(const float* d_x0, const float* d_eps,
                             const float* d_ref, const float* d_noise,
                             const float* d_source_f32, float t_val, int locked,
                             int valid_frames, int padded_frames, int cols,
                             std::uint16_t* d_out_bf16, hipStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(padded_frames) * cols;
  if (n == 0)
    return;
  hipLaunchKernelGGL(BuildOdeInputBf16Kernel, dim3(GridFor(n)),
                     dim3(kBlockSize), 0, stream, d_x0, d_eps, d_ref, d_noise,
                     d_source_f32, t_val, locked, valid_frames, padded_frames,
                     cols, d_out_bf16);
}

void LaunchOdeMixStateF32(const float* d_x0, const float* d_eps, float t_val,
                          float* d_state_out, std::size_t n,
                          hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(OdeMixStateF32Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_x0, d_eps, t_val, d_state_out, n);
}

void LaunchOdeStepUpdateF32(const float* d_state, const float* d_vel,
                            float t_val, float* d_x0_out, float* d_eps_out,
                            std::size_t n, hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(OdeStepUpdateF32Kernel, dim3(GridFor(n)), dim3(kBlockSize),
                     0, stream, d_state, d_vel, t_val, d_x0_out, d_eps_out, n);
}

void LaunchTimestepSinCosBf16(float t_val, std::uint16_t* d_out_256,
                              hipStream_t stream) {
  hipLaunchKernelGGL(TimestepSinCosBf16Kernel, dim3(1), dim3(128), 0, stream,
                     t_val, d_out_256);
}

}  // namespace gufo::models::ace_music_v1_flash
