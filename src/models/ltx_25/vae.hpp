#ifndef GUFO_MODELS_LTX_25_VAE_HPP_
#define GUFO_MODELS_LTX_25_VAE_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "src/models/ltx_25/hip_common.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

[[nodiscard]] bool DecodeVideoLatents(
    const ModelInventory& inventory, const std::uint16_t* latents_bf16,
    int t_lat, int h_lat, int w_lat, int out_frames, int out_height,
    int out_width, std::vector<std::uint8_t>* out_rgb_frames,
    hipStream_t stream, std::string* error);

[[nodiscard]] bool EncodeFirstFrameToLatent(
    const ModelInventory& inventory, const std::filesystem::path& image_path,
    int target_height, int target_width, DeviceBuffer* out_frame_latent_bf16,
    hipStream_t stream, std::string* error);

[[nodiscard]] bool DecodeAudioLatents(
    const ModelInventory& inventory, const std::uint16_t* audio_latents_bf16,
    int audio_t, int audio_bins, std::vector<float>* out_stereo_pcm,
    int* out_sample_rate, hipStream_t stream, std::string* error);

[[nodiscard]] bool MuxFramesAndAudioToMp4(
    const std::vector<std::uint8_t>& rgb_frames, int frames, int width,
    int height, int fps, const std::vector<float>* stereo_pcm, int sample_rate,
    const std::filesystem::path& output_path, std::string* error);

}  // namespace gufo::ltx_25

#endif
