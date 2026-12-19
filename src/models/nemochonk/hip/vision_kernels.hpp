#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::hip {

/// Packs planar CHW normalized pixels into [n_patches, 3 * patch_size^2].
void ExtractPatches(hipStream_t s, const float* pixels_chw, float* out_patches,
                    std::uint32_t width, std::uint32_t height,
                    std::uint32_t patch_size);

/// Converts FP32 buffer to raw IEEE BF16 bits (round-to-nearest-even).
void FloatToBf16(hipStream_t s, const float* src, std::uint16_t* dst,
                 std::size_t n);

/// BF16 WMMA GEMM: Y[rows, out_dim] = X[rows, in_dim] * W[out_dim, in_dim]^T.
/// Returns false if shapes are not aligned (in_dim % 32 == 0, out_dim % 16 == 0).
bool GemmBf16Wmma(hipStream_t s, const std::uint16_t* w_bf16,
                  const std::uint16_t* x_bf16, float* out_f32, int out_dim,
                  int in_dim, int rows);

/// Applies Pixtral 2D RoPE in-place on [n_patches, n_head, head_dim] using
/// GGML normal interleaved adjacent pairs (2*i, 2*i+1) split by height/width.
void Rope2dPixtral(hipStream_t s, float* x, std::uint32_t n_patches_x,
                   std::uint32_t n_patches_y, std::uint32_t n_head,
                   std::uint32_t head_dim, float rope_theta);

/// Online-softmax bidirectional multi-head attention on [n_patches, n_head,
/// head_dim]. Uses O(n_patches) scratch memory.
void BidirectionalMhaFlash(hipStream_t s, const float* q, const float* k,
                           const float* v, float* out, std::uint32_t n_patches,
                           std::uint32_t n_head, std::uint32_t head_dim);

/// Computes out[i] = silu(gate[i]) * up[i].
void SiluMul(hipStream_t s, const float* gate, const float* up, float* out,
             std::size_t n);

/// Unfolds [ny, nx, n_embd] into [ny/m, nx/m, n_embd * m * m] matching ggml_im2col
/// channel-major order [c][kh][kw].
void PatchMergeUnfold(hipStream_t s, const float* in, float* out,
                      std::uint32_t n_patches_x, std::uint32_t n_patches_y,
                      std::uint32_t n_embd, std::uint32_t merge_size);

/// Applies tanh-approximated GELU in-place matching ggml_gelu.
void GeluTanhInplace(hipStream_t s, float* x, std::size_t n);

/// Inserts img_break embedding after each row (0 .. p_y - 2) of merged tokens.
void InsertImgBreakRows(hipStream_t s, const float* in, const float* img_break,
                        float* out, std::uint32_t p_x, std::uint32_t p_y,
                        std::uint32_t proj_dim);

}  // namespace gufo::models::nemochonk::hip
