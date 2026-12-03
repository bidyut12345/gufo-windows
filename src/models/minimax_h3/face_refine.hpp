#ifndef GUFO_MODELS_MINIMAX_H3_FACE_REFINE_HPP_
#define GUFO_MODELS_MINIMAX_H3_FACE_REFINE_HPP_

#include <cstdint>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

struct FaceCropBox {
  int x{0};
  int y{0};
  int size{0};
};

struct FaceTrack {
  int ref_index{0};
  int start_frame{0};
  int end_frame{0};
  float score{0.0F};
  std::vector<FaceCropBox> boxes;
};

void ResizeRgb24CropLanczos3(const std::uint8_t* src_frame, int src_stride_w,
                             int x0, int y0, int src_size, int dst_size,
                             std::uint8_t* dst_patch);

[[nodiscard]] bool RefineRgb24VideoFaces(
    const GenerationRequest& request, const ModelInventory& inventory,
    std::span<const core::Image> ref_images,
    const std::shared_ptr<const DitLoras>& dit_loras,
    const GenerationParameters& parameters, int frame_count, int width,
    int height, std::vector<std::uint8_t>* rgb24,
    const CancellationToken* cancellation, GenerationProgress progress,
    void* progress_opaque, double* face_refine_ms,
    std::string* error = nullptr,
    const PromptEmbedding* reusable_single_ref_embedding = nullptr,
    FaceRefineTelemetry* detail_telemetry = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_FACE_REFINE_HPP_
