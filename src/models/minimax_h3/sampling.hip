#if defined(ENGINE_ENABLE_HIP)

// Euler arithmetic adapted from antirez/h3.c h3_shaders.metal at
// 8974cc055ea9c02fcd14cc27dfda3e1027c05153 (MIT). This is an independent
// gfx1151 ROCm/HIP kernel that keeps the sampler state in device F32.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool ValidateTarget(std::string* error) {
  int device = 0;
  hipError_t status = hipGetDevice(&device);
  if (status != hipSuccess) {
    SetError(error, std::string("hipGetDevice: ") + hipGetErrorString(status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, device);
  if (status != hipSuccess) {
    SetError(error, std::string("hipGetDeviceProperties: ") +
                        hipGetErrorString(status));
    return false;
  }
  if (!std::string_view(properties.gcnArchName).starts_with("gfx1151") ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 Euler sampling supports only integrated gfx1151 "
             "Strix Halo; detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

__global__ void EulerUpdateKernel(float* sample, std::size_t sample_offset,
                                  const float* last, const float* previous,
                                  std::size_t elements,
                                  float sigma_from_timestep, float ratio,
                                  float extrapolation) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float last_value = last[index];
  const float velocity_delta = last_value - previous[index];
  const float extrapolated_delta = extrapolation * velocity_delta;
  const float velocity = last_value + extrapolated_delta;
  const std::size_t sample_index = sample_offset + index;
  const float sample_value = sample[sample_index];
  // Preserve the eager Diffusers float32 operation boundaries:
  // denoised = sample + sigma_from_timestep * velocity
  // next = ratio * sample + (1 - ratio) * denoised
  const float denoised_delta = sigma_from_timestep * velocity;
  const float denoised = sample_value + denoised_delta;
  const float sample_term = ratio * sample_value;
  const float denoised_weight = 1.0F - ratio;
  const float denoised_term = denoised_weight * denoised;
  sample[sample_index] = sample_term + denoised_term;
}

__global__ void CfgCombineKernel(float* cond, const float* uncond,
                                 std::size_t elements, float cfg_scale) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float u = uncond[index];
  const float c = cond[index];
  cond[index] = u + cfg_scale * (c - u);
}

__global__ void CfgNormAccumKernel(const float* cond, const float* uncond,
                                   std::size_t elements, float cfg_scale,
                                   float* sums) {
  __shared__ float s_cond[256];
  __shared__ float s_guided[256];
  const std::size_t tid = threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  float local_c = 0.0F;
  float local_g = 0.0F;
  for (std::size_t idx =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
       idx < elements; idx += stride) {
    const float c = cond[idx];
    const float u = uncond[idx];
    const float g = u + cfg_scale * (c - u);
    local_c += c * c;
    local_g += g * g;
  }
  s_cond[tid] = local_c;
  s_guided[tid] = local_g;
  __syncthreads();
  for (std::size_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) {
      s_cond[tid] += s_cond[tid + s];
      s_guided[tid] += s_guided[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0U) {
    atomicAdd(&sums[0], s_cond[0]);
    atomicAdd(&sums[1], s_guided[0]);
  }
}

__global__ void CfgCombineRescaledKernel(float* cond, const float* uncond,
                                         std::size_t elements, float cfg_scale,
                                         float rescale_phi, const float* sums) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const float sum_c = sums[0];
  const float sum_g = sums[1];
  float final_scale = 1.0F;
  if (sum_g > 1.0e-12F && sum_c > 1.0e-12F) {
    const float ratio = sqrtf(sum_c / sum_g);
    final_scale = rescale_phi * ratio + (1.0F - rescale_phi);
  }
  const float u = uncond[index];
  const float c = cond[index];
  cond[index] = (u + cfg_scale * (c - u)) * final_scale;
}

__global__ void BoostHighFreqVelocityKernel(const float* src, float* dst,
                                            int latent_frames, int patch_rows,
                                            int patch_cols, int patch_width,
                                            float boost) {
  const std::size_t total = static_cast<std::size_t>(latent_frames) *
                            patch_rows * patch_cols * patch_width;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % patch_width);
  const std::size_t patch_idx = idx / patch_width;
  const int pc = static_cast<int>(patch_idx % patch_cols);
  const std::size_t row_idx = patch_idx / patch_cols;
  const int pr = static_cast<int>(row_idx % patch_rows);
  const int f = static_cast<int>(row_idx / patch_rows);

  const std::size_t frame_stride =
      static_cast<std::size_t>(patch_rows) * patch_cols * patch_width;
  const std::size_t row_stride =
      static_cast<std::size_t>(patch_cols) * patch_width;
  const std::size_t frame_base = static_cast<std::size_t>(f) * frame_stride;

  const float center = src[idx];
  float low = 0.0F;
  constexpr float kWeights[3] = {1.0F, 2.0F, 1.0F};
  for (int dr = -1; dr <= 1; ++dr) {
    const int rr =
        pr + dr < 0 ? 0 : (pr + dr >= patch_rows ? patch_rows - 1 : pr + dr);
    const float wr = kWeights[dr + 1];
    for (int dc = -1; dc <= 1; ++dc) {
      const int cc =
          pc + dc < 0 ? 0 : (pc + dc >= patch_cols ? patch_cols - 1 : pc + dc);
      const float wc = kWeights[dc + 1];
      const std::size_t nidx = frame_base +
                               static_cast<std::size_t>(rr) * row_stride +
                               static_cast<std::size_t>(cc) * patch_width + c;
      low += (wr * wc) * src[nidx];
    }
  }
  low *= (1.0F / 16.0F);
  const float high = center - low;
  const float max_delta = 0.5F * fmaxf(1.0F, fabsf(low));
  const float clamped_high = fmaxf(-max_delta, fminf(max_delta, high));
  dst[idx] = center + boost * clamped_high;
}

__global__ void MixDrivenAudioKernel(float* audio_sample,
                                     const float* clean_rows,
                                     const float* noise_rows,
                                     int total_latent_frames,
                                     int clamp_latent_frames, int channels,
                                     float sigma) {
  const std::size_t total =
      static_cast<std::size_t>(2) * clamp_latent_frames * channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const std::size_t row = idx / channels;
  const int t = static_cast<int>(row % clamp_latent_frames);
  const int stream = static_cast<int>(row / clamp_latent_frames);
  const std::size_t dst_idx =
      (static_cast<std::size_t>(stream) * total_latent_frames + t) * channels +
      c;
  const float clean_val = clean_rows[idx];
  if (sigma <= 0.0F || noise_rows == nullptr) {
    audio_sample[dst_idx] = clean_val;
  } else {
    audio_sample[dst_idx] =
        (1.0F - sigma) * clean_val + sigma * noise_rows[idx];
  }
}

__global__ void MixDrivenVideoKernel(float* video_sample,
                                     const float* clean_rows,
                                     const float* noise_rows,
                                     std::size_t clamp_elements, float sigma) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= clamp_elements) {
    return;
  }
  const float clean_val = clean_rows[idx];
  if (sigma <= 0.0F || noise_rows == nullptr) {
    video_sample[idx] = clean_val;
  } else {
    video_sample[idx] = (1.0F - sigma) * clean_val + sigma * noise_rows[idx];
  }
}

}  // namespace

bool HipEulerUpdate(void* sample_f32, std::size_t sample_elements,
                    std::size_t sample_offset, const void* last_f32,
                    const void* previous_f32, std::size_t velocity_elements,
                    float sigma_from_timestep, float ratio, float extrapolation,
                    void* stream, std::string* error) {
  if (sample_f32 == nullptr || last_f32 == nullptr || previous_f32 == nullptr ||
      velocity_elements == 0 || sample_offset > sample_elements ||
      velocity_elements > sample_elements - sample_offset ||
      velocity_elements >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) *
              256ULL ||
      !std::isfinite(sigma_from_timestep) || sigma_from_timestep <= 0.0F ||
      !std::isfinite(ratio) || ratio < 0.0F || ratio >= 1.0F ||
      !std::isfinite(extrapolation) || extrapolation < -2.0F ||
      extrapolation > 2.0F) {
    SetError(error, "invalid MiniMax H3 HIP Euler update");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((velocity_elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(EulerUpdateKernel, dim3(blocks), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream),
                     static_cast<float*>(sample_f32), sample_offset,
                     static_cast<const float*>(last_f32),
                     static_cast<const float*>(previous_f32), velocity_elements,
                     sigma_from_timestep, ratio, extrapolation);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 Euler kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipCfgCombine(void* cond_f32, const void* uncond_f32, std::size_t elements,
                   float cfg_scale, void* stream, std::string* error) {
  if (cond_f32 == nullptr || uncond_f32 == nullptr || elements == 0 ||
      elements >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) *
              256ULL ||
      !std::isfinite(cfg_scale) || cfg_scale < 1.0F || cfg_scale > 20.0F) {
    SetError(error, "invalid MiniMax H3 HIP CFG combine");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(
      CfgCombineKernel, dim3(blocks), dim3(kThreads), 0,
      static_cast<hipStream_t>(stream), static_cast<float*>(cond_f32),
      static_cast<const float*>(uncond_f32), elements, cfg_scale);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 CFG kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipCfgCombineRescaled(void* cond_f32, const void* uncond_f32,
                           std::size_t elements, float cfg_scale,
                           float rescale_phi, void* scratch_f32, void* stream,
                           std::string* error) {
  if (cond_f32 == nullptr || uncond_f32 == nullptr || elements == 0 ||
      elements >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) *
              256ULL ||
      !std::isfinite(cfg_scale) || cfg_scale < 1.0F || cfg_scale > 20.0F ||
      !std::isfinite(rescale_phi) || rescale_phi < 0.0F || rescale_phi > 1.0F) {
    SetError(error, "invalid MiniMax H3 HIP rescaled CFG combine");
    return false;
  }
  if (scratch_f32 == nullptr || rescale_phi <= 0.0F) {
    return HipCfgCombine(cond_f32, uncond_f32, elements, cfg_scale, stream,
                         error);
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  const hipError_t zero_status =
      hipMemsetAsync(scratch_f32, 0, 2U * sizeof(float), hip_stream);
  if (zero_status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 rescaled CFG memset: ") +
                        hipGetErrorString(zero_status));
    return false;
  }
  constexpr unsigned int kThreads = 256;
  const unsigned int raw_blocks =
      static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
  const unsigned int norm_blocks = std::min(raw_blocks, 1024U);
  hipLaunchKernelGGL(CfgNormAccumKernel, dim3(norm_blocks), dim3(kThreads), 0,
                     hip_stream, static_cast<const float*>(cond_f32),
                     static_cast<const float*>(uncond_f32), elements, cfg_scale,
                     static_cast<float*>(scratch_f32));
  hipLaunchKernelGGL(CfgCombineRescaledKernel, dim3(raw_blocks), dim3(kThreads),
                     0, hip_stream, static_cast<float*>(cond_f32),
                     static_cast<const float*>(uncond_f32), elements, cfg_scale,
                     rescale_phi, static_cast<const float*>(scratch_f32));
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 rescaled CFG kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipBoostHighFreqVelocity(const void* src_f32, void* dst_f32,
                              int latent_frames, int patch_rows, int patch_cols,
                              int patch_width, float boost, void* stream,
                              std::string* error) {
  if (src_f32 == nullptr || dst_f32 == nullptr || src_f32 == dst_f32 ||
      latent_frames < 1 || patch_rows < 1 || patch_cols < 1 ||
      patch_width < 1 || !std::isfinite(boost) || boost < 0.0F ||
      boost > 2.0F) {
    SetError(error, "invalid MiniMax H3 HIP HF velocity boost");
    return false;
  }
  if (boost == 0.0F) {
    return true;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  const std::size_t elements = static_cast<std::size_t>(latent_frames) *
                               patch_rows * patch_cols * patch_width;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(BoostHighFreqVelocityKernel, dim3(blocks), dim3(kThreads),
                     0, static_cast<hipStream_t>(stream),
                     static_cast<const float*>(src_f32),
                     static_cast<float*>(dst_f32), latent_frames, patch_rows,
                     patch_cols, patch_width, boost);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 HF boost kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipMixDrivenAudio(void* audio_sample_f32, const void* clean_rows_f32,
                       const void* noise_rows_f32, int total_latent_frames,
                       int clamp_latent_frames, int channels, float sigma,
                       void* stream, std::string* error) {
  if (audio_sample_f32 == nullptr || clean_rows_f32 == nullptr ||
      total_latent_frames < 1 || clamp_latent_frames < 1 ||
      clamp_latent_frames > total_latent_frames || channels < 1 ||
      !std::isfinite(sigma) || sigma < 0.0F || sigma > 1.0F) {
    SetError(error, "invalid MiniMax H3 HIP driven audio mix arguments");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  const std::size_t total =
      static_cast<std::size_t>(2) * clamp_latent_frames * channels;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(MixDrivenAudioKernel, dim3(blocks), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream),
                     static_cast<float*>(audio_sample_f32),
                     static_cast<const float*>(clean_rows_f32),
                     static_cast<const float*>(noise_rows_f32),
                     total_latent_frames, clamp_latent_frames, channels, sigma);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 driven audio mix kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipMixDrivenVideo(void* video_sample_f32, const void* clean_rows_f32,
                       const void* noise_rows_f32, std::size_t clamp_elements,
                       float sigma, void* stream, std::string* error) {
  if (video_sample_f32 == nullptr || clean_rows_f32 == nullptr ||
      clamp_elements == 0 ||
      clamp_elements >
          static_cast<std::size_t>(std::numeric_limits<unsigned int>::max()) *
              256ULL ||
      !std::isfinite(sigma) || sigma < 0.0F || sigma > 1.0F) {
    SetError(error, "invalid MiniMax H3 HIP driven video mix arguments");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((clamp_elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(
      MixDrivenVideoKernel, dim3(blocks), dim3(kThreads), 0,
      static_cast<hipStream_t>(stream), static_cast<float*>(video_sample_f32),
      static_cast<const float*>(clean_rows_f32),
      static_cast<const float*>(noise_rows_f32), clamp_elements, sigma);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 driven video mix kernel launch: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
