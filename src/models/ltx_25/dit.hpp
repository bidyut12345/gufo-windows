#ifndef GUFO_MODELS_LTX_25_DIT_HPP_
#define GUFO_MODELS_LTX_25_DIT_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <string>

#include "src/models/ltx_25/hip_common.hpp"
#include "src/models/ltx_25/lora.hpp"
#include "src/models/ltx_25/prompt_encoder.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

struct DitConditioning {
  DeviceBuffer video_prompt;  // [ctx_v_len, 4096] BF16
  int video_ctx_len{0};
  DeviceBuffer audio_prompt;  // [ctx_a_len, 2048] BF16
  int audio_ctx_len{0};
};

[[nodiscard]] bool RunEmbeddingsConnectors(
    const ModelInventory& inventory, rocblas_handle handle,
    const EncodedPrompt& encoded, const LoraTargetMap* lora_map,
    const LokrTargetMap* lokr_map, DitConditioning* out, hipStream_t stream,
    std::string* error);

[[nodiscard]] bool ForwardDitStep(
    const ModelInventory& inventory, rocblas_handle handle,
    const std::uint16_t* video_latents_bf16, int video_tokens, int t_lat,
    int h_lat, int w_lat, const std::uint16_t* audio_latents_bf16,
    int audio_tokens, float timestep, const DitConditioning& cond,
    const LoraTargetMap* lora_map, const LokrTargetMap* lokr_map,
    std::uint16_t* out_video_vel_bf16, std::uint16_t* out_audio_vel_bf16,
    hipStream_t stream, std::string* error);

}  // namespace gufo::ltx_25

#endif
