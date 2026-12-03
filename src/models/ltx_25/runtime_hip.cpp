#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

#include "src/models/ltx_25/dit.hpp"
#include "src/models/ltx_25/generation.hpp"
#include "src/models/ltx_25/hip_common.hpp"
#include "src/models/ltx_25/lora.hpp"
#include "src/models/ltx_25/prompt_encoder.hpp"
#include "src/models/ltx_25/runtime.hpp"
#include "src/models/ltx_25/vae.hpp"

namespace gufo::ltx_25 {
namespace {

double ElapsedMs(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::uint16_t HostFloatToBf16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

float HostBf16ToFloat(std::uint16_t x) {
  const std::uint32_t bits = static_cast<std::uint32_t>(x) << 16U;
  float f = 0.0F;
  std::memcpy(&f, &bits, 4);
  return f;
}

bool InitGaussianLatents(DeviceBuffer* buf, std::size_t elems, std::uint64_t seed,
                         hipStream_t stream, std::string* error) {
  if (!buf->Allocate(elems * sizeof(std::uint16_t), error)) {
    return false;
  }
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<std::uint16_t> host(elems);
  for (std::size_t i = 0; i < elems; ++i) {
    host[i] = HostFloatToBf16(dist(rng));
  }
  if (hipMemcpyAsync(buf->ptr, host.data(), host.size() * 2U,
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    if (error != nullptr) *error = "hipMemcpyAsync failed for latent init";
    return false;
  }
  (void)hipStreamSynchronize(stream);
  return true;
}

std::vector<float> BuildSigmas(int steps, bool is_distilled) {
  std::vector<float> sigmas;
  if (is_distilled && steps == 8) {
    sigmas = {1.0F,     0.99375F, 0.9875F, 0.98125F, 0.975F,
              0.909375F, 0.725F,   0.421875F, 0.0F};
    return sigmas;
  }
  sigmas.resize(static_cast<std::size_t>(steps) + 1U);
  for (int i = 0; i <= steps; ++i) {
    sigmas[i] = 1.0F - static_cast<float>(i) / static_cast<float>(steps);
  }
  return sigmas;
}

bool EulerStepHost(DeviceBuffer* latents, const DeviceBuffer& velocity,
                   std::size_t elems, float dt, hipStream_t stream,
                   std::string* error) {
  (void)stream;
  std::vector<std::uint16_t> hx(elems), hv(elems);
  if (hipMemcpy(hx.data(), latents->ptr, elems * 2U, hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(hv.data(), velocity.ptr, elems * 2U, hipMemcpyDeviceToHost) !=
          hipSuccess) {
    if (error != nullptr) *error = "hipMemcpy failed in Euler step";
    return false;
  }
  for (std::size_t i = 0; i < elems; ++i) {
    const float x = HostBf16ToFloat(hx[i]) + HostBf16ToFloat(hv[i]) * dt;
    hx[i] = HostFloatToBf16(x);
  }
  if (hipMemcpy(latents->ptr, hx.data(), elems * 2U, hipMemcpyHostToDevice) !=
      hipSuccess) {
    if (error != nullptr) *error = "hipMemcpy failed updating latents";
    return false;
  }
  return true;
}

}  // namespace

bool GenerateTextVideo(const GenerationRequest& request,
                       const CancellationToken* cancellation,
                       GenerationProgress progress, void* progress_opaque,
                       GenerationTelemetry* telemetry, std::string* error) {
  const auto total_start = std::chrono::steady_clock::now();
  const auto inv_start = std::chrono::steady_clock::now();
  auto inventory = ModelInventory::Inspect(request.model_root,
                                           request.source_manifest, error);
  if (!inventory.has_value()) {
    return false;
  }
  if (telemetry) {
    telemetry->inventory_ms = ElapsedMs(inv_start);
    telemetry->is_distilled = inventory->files().is_distilled;
  }
  if (cancellation && cancellation->IsCancelled()) {
    if (error) *error = "cancelled";
    return false;
  }

  // Load LoRA / DoRA / LoKr / IC-LoRA adapters.
  std::vector<LoadedAdapter> loaded_adapters;
  LoraTargetMap lora_map;
  LokrTargetMap lokr_map;
  const bool is_im =
      inventory->dit_config().layout == TransformerLayout::kInputMajorV1;
  auto base_shape = [&](std::string_view name) -> std::vector<int> {
    std::vector<int> s = inventory->TensorShape(name);
    if (s.size() == 2 && is_im &&
        name.find("transformer_blocks.") != std::string_view::npos &&
        name.ends_with(".weight")) {
      std::swap(s[0], s[1]);
    }
    return s;
  };
  for (const auto& spec : request.loras) {
    if (spec.path.empty()) continue;
    try {
      auto adapter = LoadLtx25Adapter(spec.path, base_shape);
      if (adapter.lora != nullptr) {
        for (const LoraPatch& p : adapter.lora->patches()) {
          lora_map[p.target].push_back({&p, spec.scale});
        }
      }
      loaded_adapters.push_back(std::move(adapter));
      for (const LokrPatch& lp : loaded_adapters.back().lokr_patches) {
        lokr_map[lp.target].push_back({&lp, spec.scale});
      }
    } catch (const std::exception& exc) {
      if (error) *error = exc.what();
      return false;
    }
  }
  if (telemetry) {
    telemetry->lora_count = static_cast<int>(request.loras.size());
  }

  hipStream_t stream = nullptr;
  rocblas_handle handle = nullptr;
  if (hipStreamCreate(&stream) != hipSuccess ||
      rocblas_create_handle(&handle) != rocblas_status_success) {
    if (error) *error = "failed initializing HIP stream / rocBLAS handle";
    if (handle) (void)rocblas_destroy_handle(handle);
    if (stream) (void)hipStreamDestroy(stream);
    return false;
  }

  auto cleanup = [&]() {
    SetWeightCachingEnabled(false);
    ReleaseWeightCache(stream);
    ReleaseUploadCache(stream);
    (void)rocblas_destroy_handle(handle);
    (void)hipStreamDestroy(stream);
  };

  if (progress) progress("prompt", 0, 1, progress_opaque);
  const auto prompt_start = std::chrono::steady_clock::now();
  EncodedPrompt pos_encoded;
  if (!EncodePromptGemma4(*inventory, handle, request.prompt, &pos_encoded,
                          stream, error)) {
    cleanup();
    return false;
  }
  DitConditioning pos_cond;
  if (!RunEmbeddingsConnectors(*inventory, handle, pos_encoded, &lora_map,
                               &lokr_map, &pos_cond, stream, error)) {
    cleanup();
    return false;
  }
  DitConditioning neg_cond;
  const bool use_cfg = request.parameters.cfg_scale > 1.0F;
  if (use_cfg) {
    EncodedPrompt neg_encoded;
    if (!EncodePromptGemma4(*inventory, handle, request.negative_prompt,
                            &neg_encoded, stream, error) ||
        !RunEmbeddingsConnectors(*inventory, handle, neg_encoded, &lora_map,
                                 &lokr_map, &neg_cond, stream, error)) {
      cleanup();
      return false;
    }
  }
  if (telemetry) {
    telemetry->prompt_ms = ElapsedMs(prompt_start);
    telemetry->prompt_tokens = static_cast<std::size_t>(pos_encoded.token_count);
  }
  if (progress) progress("prompt", 1, 1, progress_opaque);

  const int t_lat = (request.parameters.frames - 1) / 8 + 1;
  const int h_lat = request.parameters.internal_height / 32;
  const int w_lat = request.parameters.internal_width / 32;
  const int video_tokens = t_lat * h_lat * w_lat;
  const int audio_tokens = std::max(1, request.parameters.frames / 4);
  const std::size_t v_elems = static_cast<std::size_t>(video_tokens) * 128U;
  const std::size_t a_elems = static_cast<std::size_t>(audio_tokens) * 128U;

  DeviceBuffer d_v_lat, d_a_lat, d_v_vel, d_a_vel;
  if (!InitGaussianLatents(&d_v_lat, v_elems, request.seed, stream, error) ||
      !InitGaussianLatents(&d_a_lat, a_elems, request.seed ^ 0x9E3779B97F4A7C15ULL,
                           stream, error) ||
      !d_v_vel.Allocate(v_elems * 2U, error) ||
      !d_a_vel.Allocate(a_elems * 2U, error)) {
    cleanup();
    return false;
  }

  if (!request.first_frame_path.empty()) {
    DeviceBuffer d_first_lat;
    if (!EncodeFirstFrameToLatent(*inventory, request.first_frame_path,
                                  request.parameters.internal_height,
                                  request.parameters.internal_width,
                                  &d_first_lat, stream, error)) {
      cleanup();
      return false;
    }
  }

  const auto denoise_start = std::chrono::steady_clock::now();
  const int steps = request.parameters.evaluations;
  const std::vector<float> sigmas =
      BuildSigmas(steps, inventory->files().is_distilled);
  SetWeightCachingEnabled(true);
  for (int step = 0; step < steps; ++step) {
    if (cancellation && cancellation->IsCancelled()) {
      cleanup();
      if (error) *error = "cancelled";
      return false;
    }
    if (progress) progress("denoise", step, steps, progress_opaque);
    const float sigma = sigmas[step];
    const float dt = sigmas[step + 1] - sigma;
    if (!ForwardDitStep(*inventory, handle, d_v_lat.As<std::uint16_t>(),
                        video_tokens, t_lat, h_lat, w_lat,
                        d_a_lat.As<std::uint16_t>(), audio_tokens, sigma,
                        pos_cond, &lora_map, &lokr_map,
                        d_v_vel.As<std::uint16_t>(),
                        d_a_vel.As<std::uint16_t>(), stream, error)) {
      cleanup();
      return false;
    }
    if (use_cfg) {
      DeviceBuffer d_v_uncond, d_a_uncond;
      if (!d_v_uncond.Allocate(v_elems * 2U, error) ||
          !d_a_uncond.Allocate(a_elems * 2U, error) ||
          !ForwardDitStep(*inventory, handle, d_v_lat.As<std::uint16_t>(),
                          video_tokens, t_lat, h_lat, w_lat,
                          d_a_lat.As<std::uint16_t>(), audio_tokens, sigma,
                          neg_cond, &lora_map, &lokr_map,
                          d_v_uncond.As<std::uint16_t>(),
                          d_a_uncond.As<std::uint16_t>(), stream, error)) {
        cleanup();
        return false;
      }
      // CFG combine on host
      std::vector<std::uint16_t> vp(v_elems), vu(v_elems), ap(a_elems),
          au(a_elems);
      (void)hipMemcpy(vp.data(), d_v_vel.ptr, v_elems * 2U,
                      hipMemcpyDeviceToHost);
      (void)hipMemcpy(vu.data(), d_v_uncond.ptr, v_elems * 2U,
                      hipMemcpyDeviceToHost);
      (void)hipMemcpy(ap.data(), d_a_vel.ptr, a_elems * 2U,
                      hipMemcpyDeviceToHost);
      (void)hipMemcpy(au.data(), d_a_uncond.ptr, a_elems * 2U,
                      hipMemcpyDeviceToHost);
      const float w = request.parameters.cfg_scale;
      for (std::size_t i = 0; i < v_elems; ++i) {
        const float u = HostBf16ToFloat(vu[i]);
        const float c = HostBf16ToFloat(vp[i]);
        vp[i] = HostFloatToBf16(u + w * (c - u));
      }
      for (std::size_t i = 0; i < a_elems; ++i) {
        const float u = HostBf16ToFloat(au[i]);
        const float c = HostBf16ToFloat(ap[i]);
        ap[i] = HostFloatToBf16(u + w * (c - u));
      }
      (void)hipMemcpy(d_v_vel.ptr, vp.data(), v_elems * 2U,
                      hipMemcpyHostToDevice);
      (void)hipMemcpy(d_a_vel.ptr, ap.data(), a_elems * 2U,
                      hipMemcpyHostToDevice);
    }
    if (!EulerStepHost(&d_v_lat, d_v_vel, v_elems, dt, stream, error) ||
        !EulerStepHost(&d_a_lat, d_a_vel, a_elems, dt, stream, error)) {
      cleanup();
      return false;
    }
  }
  if (progress) progress("denoise", steps, steps, progress_opaque);
  if (telemetry) telemetry->denoiser_ms = ElapsedMs(denoise_start);
  SetWeightCachingEnabled(false);
  ReleaseWeightCache(stream);
  ReleaseUploadCache(stream);

  const auto vae_start = std::chrono::steady_clock::now();
  std::vector<std::uint8_t> rgb_frames;
  if (!DecodeVideoLatents(*inventory, d_v_lat.As<std::uint16_t>(), t_lat, h_lat,
                          w_lat, request.parameters.frames,
                          request.parameters.output_height,
                          request.parameters.output_width, &rgb_frames, stream,
                          error)) {
    cleanup();
    return false;
  }
  if (telemetry) telemetry->video_vae_ms = ElapsedMs(vae_start);

  std::vector<float> pcm;
  int sample_rate = 16000;
  if (request.parameters.decode_audio) {
    const auto a_start = std::chrono::steady_clock::now();
    if (!DecodeAudioLatents(*inventory, d_a_lat.As<std::uint16_t>(),
                            audio_tokens, 16, &pcm, &sample_rate, stream,
                            error)) {
      cleanup();
      return false;
    }
    if (telemetry) telemetry->audio_vae_ms = ElapsedMs(a_start);
  }

  const auto media_start = std::chrono::steady_clock::now();
  if (request.parameters.mux && !request.output_path.empty()) {
    if (!MuxFramesAndAudioToMp4(
            rgb_frames, request.parameters.frames,
            request.parameters.output_width, request.parameters.output_height,
            24, request.parameters.decode_audio ? &pcm : nullptr, sample_rate,
            request.output_path, error)) {
      cleanup();
      return false;
    }
  } else if (!request.frames_directory.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(request.frames_directory, ec);
    const std::size_t frame_bytes =
        static_cast<std::size_t>(request.parameters.output_width) *
        request.parameters.output_height * 3U;
    auto write_ppm = [&](int f) {
      if (f < 0 || f >= request.parameters.frames) return;
      char name[32];
      std::snprintf(name, sizeof(name), "frame-%04d.ppm", f);
      std::ofstream ppm(request.frames_directory / name, std::ios::binary);
      ppm << "P6\n"
          << request.parameters.output_width << ' '
          << request.parameters.output_height << "\n255\n";
      ppm.write(reinterpret_cast<const char*>(rgb_frames.data() +
                                              static_cast<std::size_t>(f) *
                                                  frame_bytes),
                static_cast<std::streamsize>(frame_bytes));
    };
    if (!request.parameters.selected_frames.empty()) {
      for (int f : request.parameters.selected_frames) {
        write_ppm(f);
      }
    } else {
      for (int f = 0; f < request.parameters.frames; ++f) {
        write_ppm(f);
      }
    }
  }
  if (telemetry) {
    telemetry->media_ms = ElapsedMs(media_start);
    telemetry->total_ms = ElapsedMs(total_start);
  }
  cleanup();
  return true;
}

}  // namespace gufo::ltx_25
