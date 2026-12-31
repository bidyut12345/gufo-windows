#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::ace_music_v1_flash {

/// Embedding lookup: d_out[i, :] = d_table[d_ids[i], :] in BF16.
void LaunchEmbedLookupBf16(const std::uint16_t* d_table,
                           const std::int32_t* d_ids, std::uint16_t* d_out,
                           int seq, int hidden, hipStream_t stream);

void LaunchEmbedLookupSingleBf16(const std::uint16_t* d_table,
                                 std::int32_t token_id, std::uint16_t* d_out,
                                 int hidden, hipStream_t stream);

/// Qwen3_5RMSNorm: out = (x_f32 * rsqrt(mean(x^2) + eps)) * (1.0 + w_f32).
void LaunchRmsNormBf16(const std::uint16_t* d_x, const std::uint16_t* d_weight,
                       std::uint16_t* d_out, int rows, int hidden, float eps,
                       hipStream_t stream);

/// Computes a_bf16[i] + b_bf16[i] -> out_bf16[i].
void LaunchAddBf16(const std::uint16_t* d_a, const std::uint16_t* d_b,
                   std::uint16_t* d_out, std::size_t n, hipStream_t stream);

/// Reverses sequence rows out[s, :] = in[seq - 1 - s, :] in BF16.
void LaunchReverseSeqBf16(const std::uint16_t* d_in, std::uint16_t* d_out,
                          int seq, int dim, hipStream_t stream);

/// Splits q_proj [seq, n_q_heads * 2 * head_dim] into gate [seq, n_q_heads *
/// head_dim] and normalized + partially RoPE-rotated Q [seq, n_q_heads,
/// head_dim].
void LaunchSplitQGateNormRopeBf16(const std::uint16_t* d_q_proj,
                                  const std::uint16_t* d_qnorm_w,
                                  std::uint16_t* d_q_out,
                                  std::uint16_t* d_gate_out, int seq,
                                  int n_q_heads, int head_dim, int rotary_dim,
                                  float rope_theta, int pos_offset, float eps,
                                  hipStream_t stream);

/// Applies Qwen3_5RMSNorm + partial RoPE to K [seq, n_kv_heads, head_dim].
void LaunchKNormRopeBf16(const std::uint16_t* d_k_in,
                         const std::uint16_t* d_knorm_w, std::uint16_t* d_k_out,
                         int seq, int n_kv_heads, int head_dim, int rotary_dim,
                         float rope_theta, int pos_offset, float eps,
                         hipStream_t stream);

/// Copies K, V [seq, n_kv_heads * head_dim] into cache at [past_len .. past_len
/// + seq).
void LaunchCopyKvCacheBf16(const std::uint16_t* d_k, const std::uint16_t* d_v,
                           std::uint16_t* d_k_cache, std::uint16_t* d_v_cache,
                           int seq, int past_len, int kv_stride,
                           hipStream_t stream);

/// Native coalesced BF16 GEMV for seq == 1:
/// d_c[row] = dot(d_a[0..in_d), d_w[row, 0..in_d)) with FP32 accumulation.
/// Requires in_d % 8 == 0 and 16-byte aligned d_a/d_w.
void LaunchGemvBf16(const std::uint16_t* d_a, const std::uint16_t* d_w,
                    std::uint16_t* d_c, int in_d, int out_d,
                    hipStream_t stream);

/// Same as LaunchGemvBf16, outputting FP32 rows.
void LaunchGemvBf16ToF32(const std::uint16_t* d_a, const std::uint16_t* d_w,
                         float* d_c, int in_d, int out_d, hipStream_t stream);

/// GQA scaled dot-product attention with sigmoid(gate) modulation on output.
/// K and V have total length kv_len (starting at index 0); Q has q_len rows
/// at query positions q_offset + i (used for causal masking when is_causal).
/// Optional d_split_scratch (at least n_q_heads * 32 * (head_dim + 2) floats)
/// enables Split-KV FlashDecoding when q_len == 1 and kv_len > 128.
void LaunchFullAttentionGatedBf16(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const std::uint16_t* d_gate, std::uint16_t* d_out,
    int q_len, int kv_len, int q_offset, int n_q_heads, int n_kv_heads,
    int head_dim, bool is_causal, hipStream_t stream,
    float* d_split_scratch = nullptr);

/// Depthwise causal conv1d (kernel=4, no bias) + SiLU on [seq, conv_dim].
/// Optional conv_state [3, conv_dim] BF16 is read/updated when non-null.
void LaunchCausalConv1dSiluBf16(const std::uint16_t* d_qkv_in,
                                const std::uint16_t* d_conv_w,
                                std::uint16_t* d_qkv_out,
                                std::uint16_t* d_conv_state,
                                bool has_prev_state, int seq, int conv_dim,
                                hipStream_t stream);

/// GatedDeltaNet recurrent update in FP32, outputting d_core_f32 [seq,
/// num_heads * head_dim]. Optional d_state [num_heads, head_dim, head_dim] F32
/// is updated in place.
void LaunchGatedDeltaNetRecurrenceBf16(
    const std::uint16_t* d_qkv_silu, const float* d_a_f32, const float* d_b_f32,
    const std::uint16_t* d_a_log, const std::uint16_t* d_dt_bias,
    float* d_state, bool has_prev_state, float* d_core_f32, int seq,
    int num_heads, int head_dim, hipStream_t stream);

/// Qwen3_5RMSNormGated: out_bf16 = (w * norm(core_f32)) * silu(z_bf16).
void LaunchRmsNormGatedSiLuBf16(const float* d_core_f32,
                                const std::uint16_t* d_z,
                                const std::uint16_t* d_norm_w,
                                std::uint16_t* d_out, int seq, int num_heads,
                                int head_dim, float eps, hipStream_t stream);

/// SwiGLU elementwise: out[i] = silu(gate[i]) * up[i] in BF16.
void LaunchSwigluBf16(const std::uint16_t* d_gate, const std::uint16_t* d_up,
                      std::uint16_t* d_out, std::size_t n, hipStream_t stream);

/// Refiner cross-attention for DiT layers 18..23 on audio tokens
/// [audio_start..seq). Adds (refiner_scale * sdpa(q_audio, key, value))
/// directly onto mixed[audio_start:].
void LaunchRefinerCrossAttnAddBf16(const std::uint16_t* d_q_audio,
                                   const std::uint16_t* d_ref_key,
                                   const std::uint16_t* d_ref_value,
                                   float ref_scale, std::uint16_t* d_mixed,
                                   int audio_len, int n_heads, int head_dim,
                                   int n_ref_tokens, int q_stride,
                                   hipStream_t stream);

/// Looped LM orthogonal injection:
/// retained = state * decay; coeff = dot(retained, write) / (|write|^2 + eps)
/// out = (retained - coeff * write) + write.
void LaunchLoopOrthoInjectBf16(
    const std::uint16_t* d_state, const std::uint16_t* d_decay,
    const std::uint16_t* d_write_proj, const std::uint16_t* d_scale,
    std::uint16_t* d_write_out, std::uint16_t* d_hidden_out, int seq,
    int hidden, bool compute_write, float ortho_eps, hipStream_t stream);

}  // namespace gufo::models::ace_music_v1_flash
