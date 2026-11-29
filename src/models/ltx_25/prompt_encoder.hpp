#ifndef GUFO_MODELS_LTX_25_PROMPT_ENCODER_HPP_
#define GUFO_MODELS_LTX_25_PROMPT_ENCODER_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstdint>
#include <string>
#include <string_view>

#include "src/models/ltx_25/hip_common.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

struct EncodedPrompt {
  int token_count{0};
  DeviceBuffer video_context;  // [token_count, 4096] BF16
  DeviceBuffer audio_context;  // [token_count, 2048] BF16
};

[[nodiscard]] bool EncodePromptGemma4(const ModelInventory& inventory,
                                      rocblas_handle handle,
                                      std::string_view prompt,
                                      EncodedPrompt* out, hipStream_t stream,
                                      std::string* error);

}  // namespace gufo::ltx_25

#endif
