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

__device__ __forceinline__ float PrefixFeatherWeight(int t, int prefix_frames,
                                                     int feather_frames) {
  if (feather_frames <= 0) {
    return 1.0F;
  }
  const int core = prefix_frames - feather_frames;
  if (t < core) {
    return 1.0F;
  }
  const float u = static_cast<float>(t - core + 1) /
                  static_cast<float>(feather_frames + 1);
  return 0.5F * (1.0F + cosf(3.14159265358979323846F * u));
}

__global__ void VideoPrefixInpaintKernel(float* sample,
                                           const float* clean_prefix,
                                           const float* init_noise_prefix,
                                           int prefix_frames,
                                           int feather_frames,
                                           std::size_t floats_per_frame,
                                           float sigma_next) {
  const std::size_t total =
      static_cast<std::size_t>(prefix_frames) * floats_per_frame;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int t = static_cast<int>(idx / floats_per_frame);
  const float weight = PrefixFeatherWeight(t, prefix_frames, feather_frames);
  const float known =
      (1.0F - sigma_next) * clean_prefix[idx] +
      sigma_next * init_noise_prefix[idx];
  sample[idx] = weight * known + (1.0F - weight) * sample[idx];
}

__global__ void AudioPrefixInpaintKernel(float* sample,
                                           const float* clean_prefix,
                                           const float* init_noise_prefix,
                                           int total_time_frames,
                                           int prefix_frames,
                                           int feather_frames, int channels,
                                           float sigma_next) {
  const std::size_t per_stream =
      static_cast<std::size_t>(prefix_frames) * channels;
  const std::size_t total = 2U * per_stream;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::size_t stream_idx = idx / per_stream;
  const std::size_t rem = idx % per_stream;
  const int t = static_cast<int>(rem / static_cast<std::size_t>(channels));
  const std::size_t c = rem % static_cast<std::size_t>(channels);
  const float weight = PrefixFeatherWeight(t, prefix_frames, feather_frames);
  const std::size_t dst_idx =
      (stream_idx * static_cast<std::size_t>(total_time_frames) +
       static_cast<std::size_t>(t)) *
          static_cast<std::size_t>(channels) +
      c;
  const float known =
      (1.0F - sigma_next) * clean_prefix[idx] +
      sigma_next * init_noise_prefix[idx];
  sample[dst_idx] = weight * known + (1.0F - weight) * sample[dst_idx];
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

bool HipApplyVideoPrefixInpaint(void* sample_f32, const void* clean_prefix_f32,
                                const void* init_noise_prefix_f32,
                                int prefix_frames, int feather_frames,
                                std::size_t floats_per_frame, float sigma_next,
                                void* stream, std::string* error) {
  if (prefix_frames <= 0) {
    return true;
  }
  if (sample_f32 == nullptr || clean_prefix_f32 == nullptr ||
      init_noise_prefix_f32 == nullptr || floats_per_frame == 0 ||
      feather_frames < 0 || feather_frames > prefix_frames ||
      !std::isfinite(sigma_next) || sigma_next < 0.0F || sigma_next > 1.0F) {
    SetError(error, "invalid MiniMax H3 HIP video prefix inpaint");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  const std::size_t elements =
      static_cast<std::size_t>(prefix_frames) * floats_per_frame;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(VideoPrefixInpaintKernel, dim3(blocks), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream),
                     static_cast<float*>(sample_f32),
                     static_cast<const float*>(clean_prefix_f32),
                     static_cast<const float*>(init_noise_prefix_f32),
                     prefix_frames, feather_frames, floats_per_frame,
                     sigma_next);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 video prefix inpaint kernel: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

bool HipApplyAudioPrefixInpaint(void* sample_f32, const void* clean_prefix_f32,
                                const void* init_noise_prefix_f32,
                                int total_time_frames, int prefix_frames,
                                int feather_frames, int channels,
                                float sigma_next, void* stream,
                                std::string* error) {
  if (prefix_frames <= 0) {
    return true;
  }
  if (sample_f32 == nullptr || clean_prefix_f32 == nullptr ||
      init_noise_prefix_f32 == nullptr || total_time_frames < prefix_frames ||
      channels < 1 || feather_frames < 0 || feather_frames > prefix_frames ||
      !std::isfinite(sigma_next) || sigma_next < 0.0F || sigma_next > 1.0F) {
    SetError(error, "invalid MiniMax H3 HIP audio prefix inpaint");
    return false;
  }
  if (!ValidateTarget(error)) {
    return false;
  }
  const std::size_t elements =
      2U * static_cast<std::size_t>(prefix_frames) * channels;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((elements + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(AudioPrefixInpaintKernel, dim3(blocks), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream),
                     static_cast<float*>(sample_f32),
                     static_cast<const float*>(clean_prefix_f32),
                     static_cast<const float*>(init_noise_prefix_f32),
                     total_time_frames, prefix_frames, feather_frames, channels,
                     sigma_next);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    SetError(error, std::string("MiniMax H3 audio prefix inpaint kernel: ") +
                        hipGetErrorString(status));
    return false;
  }
  return true;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
