#pragma once

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <vector>

namespace gufo::models::nemochonk {

struct NemoChonkConfig {
  std::uint32_t n_layer{0};
  std::uint32_t n_embd{0};
  std::uint32_t n_vocab{0};
  std::uint32_t n_ctx_train{0};

  std::uint32_t n_head{0};
  std::uint32_t head_dim_k{0};
  std::uint32_t head_dim_v{0};
  float rms_eps{1e-5F};
  float norm_eps{1e-6F};

  // DSA Lightning Indexer.
  std::uint32_t indexer_n_head{0};
  std::uint32_t indexer_head_size{0};
  std::uint32_t indexer_top_k{0};

  // GDP (Gated DeltaProduct) linear-attention recurrence.
  std::uint32_t ssm_d_conv{0};
  std::uint32_t ssm_n_group{0};
  std::uint32_t ssm_d_state{0};
  std::uint32_t ssm_dt_rank{0};
  std::uint32_t ssm_d_inner{0};
  std::uint32_t ssm_householder_count{3};
  float ssm_decay_min{0.0F};

  // Wide residual streams.
  std::uint32_t hc_mult{3};
  float relu_clamp{16.0F};

  // Mixture of Experts.
  std::uint32_t n_expert{0};
  std::uint32_t n_expert_shared{0};
  std::uint32_t moe_latent_size{0};
  float expert_weights_scale{1.0F};
  bool expert_weights_norm{false};
  std::uint32_t expert_gating_func{0};
  bool router_bias_on_logits{false};

  // Per-layer properties (length n_layer).
  std::vector<std::uint32_t> n_head_kv;
  std::vector<std::uint32_t> n_ff;
  std::vector<std::uint32_t> n_ff_exp;
  std::vector<std::uint32_t> n_expert_used;
  std::vector<bool> is_recr;
  std::vector<int> gdp_slot;  // 0..n_gdp_layers-1, or -1 for MQA
  std::vector<int> mqa_slot;  // 0..n_mqa_layers-1, or -1 for GDP
  std::uint32_t n_gdp_layers{0};
  std::uint32_t n_mqa_layers{0};
};

/// Reads and validates NemoChonk hyper-parameters from `reader`. Returns false
/// and sets `*why` (when non-null) on any mismatch or missing field.
[[nodiscard]] bool ParseConfig(const core::GgufReader& reader,
                               NemoChonkConfig* out, std::string* why);

struct NemoChonkMtpConfig {
  std::uint32_t layer_index{0};
  std::uint32_t n_ff_exp{0};
  std::uint32_t n_expert_used{0};
};

/// Reads and validates a NemoChonk MTP draft GGUF against `main_cfg`.
[[nodiscard]] bool ParseMtpConfig(const core::GgufReader& reader,
                                  const NemoChonkConfig& main_cfg,
                                  NemoChonkMtpConfig* out, std::string* why);

}  // namespace gufo::models::nemochonk
