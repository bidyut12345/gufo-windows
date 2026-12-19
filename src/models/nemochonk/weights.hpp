#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/tensor_ref.hpp"

namespace gufo::models::nemochonk {

struct LayerWeights {
  bool is_recr{false};
  bool has_ffn{false};
  bool has_moe{false};

  // Wide residual + attention norm.
  TensorRef attn_norm;
  TensorRef hc_attn_read;
  TensorRef hc_attn_write;
  TensorRef hc_attn_mix;

  // Shared attention projection tensors (shapes differ by GDP vs MQA).
  TensorRef attn_q;
  TensorRef attn_k;
  TensorRef attn_v;
  TensorRef attn_output;

  // GDP (recurrent) tensors.
  TensorRef attn_gate;
  TensorRef ssm_conv1d;
  TensorRef ssm_alpha;
  TensorRef ssm_beta;
  TensorRef ssm_a;
  TensorRef ssm_dt_b;
  TensorRef ssm_norm;

  // MQA + DSA Lightning Indexer tensors.
  TensorRef indexer_q_norm;
  TensorRef indexer_q_norm_b;
  TensorRef indexer_k_norm;
  TensorRef indexer_k_norm_b;
  TensorRef indexer_attn_q_b;
  TensorRef indexer_attn_k;
  TensorRef indexer_proj;

  // FFN wide residual + norm.
  TensorRef ffn_norm;
  TensorRef hc_ffn_read;
  TensorRef hc_ffn_write;
  TensorRef hc_ffn_mix;

  // Dense FFN.
  TensorRef ffn_up;
  TensorRef ffn_down;

  // MoE FFN.
  TensorRef hc_moe_read;
  TensorRef ffn_pre_exp_norm;
  TensorRef ffn_gate_inp;
  TensorRef exp_probs_b;
  TensorRef ffn_latent_down;
  TensorRef ffn_latent_up;
  TensorRef ffn_routed_norm;
  TensorRef ffn_up_exps;
  TensorRef ffn_down_exps;
  TensorRef ffn_up_shexp;
  TensorRef ffn_down_shexp;
};

struct NemoChonkWeights {
  NemoChonkConfig config;
  TensorRef token_embd;
  TensorRef output;
  TensorRef output_norm;
  TensorRef hc_head_read;
  std::vector<LayerWeights> layers;

  // F32 copies of small tensors stored in F16 / BF16 / Q8_0 (such as
  // hc_*_mix). TensorRef::data points into these buffers.
  std::vector<std::shared_ptr<const std::vector<float>>> widened;

  [[nodiscard]] static std::optional<NemoChonkWeights> Bind(
      const core::GgufReader& reader, std::string* why);
};

struct NemoChonkMtpWeights {
  NemoChonkMtpConfig config;
  TensorRef token_embd;  // optional; main model's embedding used when empty
  TensorRef output;      // optional; main model's lm_head used when empty

  // blk.<n_layer>.nextn.*
  TensorRef enorm;
  TensorRef hnorm;
  TensorRef eh_proj;
  TensorRef shared_head_norm;

  // blk.<n_layer> MQA + DSA Lightning Indexer (single-stream, no hc_*).
  TensorRef attn_norm;
  TensorRef attn_q;
  TensorRef attn_k;
  TensorRef attn_v;
  TensorRef attn_output;
  TensorRef indexer_q_norm;
  TensorRef indexer_q_norm_b;
  TensorRef indexer_k_norm;
  TensorRef indexer_k_norm_b;
  TensorRef indexer_attn_q_b;
  TensorRef indexer_attn_k;
  TensorRef indexer_proj;

  // blk.<n_layer> MoE FFN (ffn_pre_exp_norm optional).
  TensorRef ffn_norm;
  TensorRef ffn_pre_exp_norm;
  TensorRef ffn_gate_inp;
  TensorRef exp_probs_b;
  TensorRef ffn_latent_down;
  TensorRef ffn_latent_up;
  TensorRef ffn_routed_norm;
  TensorRef ffn_up_exps;
  TensorRef ffn_down_exps;
  TensorRef ffn_up_shexp;
  TensorRef ffn_down_shexp;

  std::vector<std::shared_ptr<const std::vector<float>>> widened;

  [[nodiscard]] static std::optional<NemoChonkMtpWeights> Bind(
      const core::GgufReader& reader, const NemoChonkConfig& main_cfg,
      std::string* why);
};

}  // namespace gufo::models::nemochonk
