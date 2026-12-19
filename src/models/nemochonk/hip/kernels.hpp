#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::hip {

enum GgmlTypeId : int {
  kTF32 = 0,
  kTF16 = 1,
  kTQ5_0 = 6,
  kTQ8_0 = 8,
  kTQ4_K = 12,
  kTQ5_K = 13,
  kTQ6_K = 14,
  kTIQ4_NL = 20,
  kTIQ4_XS = 23,
  kTBF16 = 30,
  kTMXFP4 = 39,
};

std::size_t RowBytes(int type, std::size_t k);
bool TypeSupported(int type);

/// out[t * ldo + r] = sum_k W[r][k] * x[t * ldx + k].
void Gemm(hipStream_t s, int type, const void* w, int n, int k, const float* x,
          int ldx, float* out, int ldo, int t_count);
bool TryWmmaDenseGemm(hipStream_t s, int type, const void* w, int n, int k,
                      const float* x, int ldx, float* out, int ldo,
                      int t_count);

/// Builds GPU expert bucket offsets and sorted (token*n_used + slot) pairs.
void MoeRoute(hipStream_t s, const int* ids, int n_pairs, int n_expert,
              int* offsets, int* sorted_pairs);

/// Single-token MXFP4 MoE GEMM with register decoding and optional fused
/// ClampedReluSqr epilogue.
void MoeGemmSingle(hipStream_t s, int type, const void* w, int n, int k,
                   const float* x, int ldx, bool shared_input, const int* ids,
                   float* out, int ldo, int n_used, float relu_clamp = 0.0F);

/// Compact multi-token (2..7) expert-grouped MoE GEMM reading only active
/// experts listed in `tiles` (built by MoeTilePlan with slot_tile = 8).
void MoeGemmCompact(hipStream_t s, int type, const void* w, int n, int k,
                    const float* x, int ldx, int gather_div,
                    const int* sorted_pairs, const int* offsets,
                    const int* tiles, int max_tiles, float* out, int ldo,
                    float relu_clamp = 0.0F);

/// Multi-token expert-grouped MoE GEMM.
void MoeGemmGrouped(hipStream_t s, int type, const void* w, int n, int k,
                    int n_expert, const float* x, int ldx, int gather_div,
                    const int* sorted_pairs, const int* offsets, float* out,
                    int ldo);

void FloatToF16(hipStream_t s, const float* src, void* dst_f16, std::size_t n);
void MoeTilePlan(hipStream_t s, const int* offsets, int n_expert, int slot_tile,
                 int* tiles, int max_tiles);
void WmmaMoeUpReluSqrF16(hipStream_t s, const void* w, int m, int k,
                         const void* latent_f16, int n_used,
                         const int* sorted_pairs, const int* offsets,
                         const int* tiles, int max_tiles, float relu_clamp,
                         void* expert_h_f16);
void WmmaMoeDownF32(hipStream_t s, const void* w, int m, int k,
                    const void* expert_h_f16, const int* sorted_pairs,
                    const int* offsets, const int* tiles, int max_tiles,
                    float* expert_y);

void EmbedRows(hipStream_t s, int type, const void* w, int k, const int* ids,
               int t_count, float* out, int ldo);

void RmsNorm(hipStream_t s, const float* x, int ldx, const float* w, float* out,
             int ldo, int dim, int rows, float eps);

void LayerNorm(hipStream_t s, const float* x, int ldx, const float* w,
               const float* b, float* out, int ldo, int dim, int rows,
               float eps);

/// x[i] = x[i] <= 0 ? 0 : (limit * tanh(x[i] / limit))^2.
void ClampedReluSqr(hipStream_t s, float* x, std::size_t count, float limit);

void Add(hipStream_t s, const float* a, const float* b, float* out,
         std::size_t n);
void Copy(hipStream_t s, const float* a, float* out, std::size_t n);

/// Wide residual (3 planar streams of length n_elems = t_count * n_embd).
void WideResInit(hipStream_t s, const float* x, float* streams,
                 std::size_t n_elems);
void WideResReadRmsNorm(hipStream_t s, const float* streams, const float* read_w,
                        const float* norm_w, float* out, int t_count,
                        int n_embd, float eps);
void WideResReadRmsNormDual(hipStream_t s, const float* streams,
                            const float* read_w0, const float* norm_w0,
                            float* out0, const float* read_w1,
                            const float* norm_w1, float* out1, int t_count,
                            int n_embd, float eps);
void WideResWrite(hipStream_t s, float* streams, const float* mix_3x3,
                  const float* write_w, const float* update,
                  std::size_t n_elems);

/// GDP (Gated DeltaProduct) kernels.
void CausalConv1dSilu(hipStream_t s, const float* qkv, const float* conv_state,
                      const float* conv_w, float* mixed, int t_count,
                      int channels);
void ConvStateUpdate(hipStream_t s, const float* qkv, float* conv_state,
                     int t_count, int channels);
void ConvStateUpdateSnap(hipStream_t s, const float* qkv, float* conv_state,
                         float* step_states, std::size_t step_stride,
                         int t_count, int channels);
void GdpGates(hipStream_t s, const float* alpha_raw, const float* dt_b,
              const float* ssm_a, const float* beta_raw, float* g_out,
              float* beta_out, int t_count, int h, int r, float decay_min);
void GdpRecurrence(hipStream_t s, float* mixed, const float* g,
                   const float* beta, float* state, float* out, int t_count,
                   int h, int d, int v, int r);
void GdpRecurrenceSnap(hipStream_t s, float* mixed, const float* g,
                       const float* beta, float* state, float* step_states,
                       std::size_t step_stride, float* out, int t_count, int h,
                       int d, int v, int r);
void Argmax(hipStream_t s, const float* x, int n, float* tmp_vals, int* tmp_ids,
            int* out_idx);
/// Extracts the top `k` (k <= 64) finite logits and token IDs on GPU.
void TopKCandidates(hipStream_t s, const float* x, int n, int k, int* out_ids,
                    float* out_vals);
void GdpOutputGateNorm(hipStream_t s, float* out, const float* gate_raw,
                       const float* ssm_norm, int t_count, int h, int v,
                       float eps);

/// MQA + DSA Lightning Indexer kernels.
void StoreF16Rows(hipStream_t s, const float* src_f32, void* dst_f16,
                  std::size_t pos0, int t_count, int dim);
void LightningIndexerScore(hipStream_t s, const float* iq, const float* iw,
                           const void* idx_k_cache_f16, float* scores_out,
                           std::size_t pos0, int first_t, int t_count,
                           std::size_t seq_stride, int idx_heads, int idx_dim);
void TopKIndices(hipStream_t s, const float* scores, int* indices_out,
                 std::size_t pos0, int first_t, int t_count,
                 std::size_t seq_stride, int top_k);
void MqaAttention(hipStream_t s, const float* q, const void* k_cache_f16,
                  const void* v_cache_f16, const int* topk_indices, float* out,
                  std::size_t pos0, int first_sparse_t, int t_count, int n_head,
                  int head_dim, int top_k, float* split_o = nullptr,
                  float* split_m = nullptr, float* split_l = nullptr,
                  int max_splits = 0);

/// MoE Router and Weighted Combine.
void RouterTopK(hipStream_t s, const float* logits, const float* bias, int* ids,
                float* wts, int t_count, int n_expert, int n_used,
                float route_scale, bool norm_weights, bool bias_on_logits);
void MoeCombine(hipStream_t s, const float* y, const float* wts, float* out,
                int dim, int t_count, int n_used);

}  // namespace gufo::models::nemochonk::hip
