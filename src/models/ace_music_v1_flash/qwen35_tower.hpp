#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"
#include "hip_gemm.hpp"
#include "safetensors.hpp"

namespace gufo::models::ace_music_v1_flash {

/// Optional LoopInjection boundary state used by the Looped LM (layers 8, 16).
struct LoopBoundaryState {
  DeviceBuffer<std::uint16_t> projection_w;    // [H, H] BF16
  DeviceBuffer<std::uint16_t> scale;           // [H] BF16
  DeviceBuffer<std::uint16_t> decay;           // [H] BF16
  DeviceBuffer<std::uint16_t> initial_state;   // [24576, H] BF16
  DeviceBuffer<std::uint16_t> write_buf;       // [seq, H] BF16 scratch
  DeviceBuffer<std::uint16_t> write_proj_tmp;  // [seq, H] BF16 scratch
  float ortho_eps = 1e-6f;
  int core_start = 8;
  int core_len = 8;
};

/// Persistent KV and GatedDeltaNet state across causal decode steps (per
/// logical layer).
struct Qwen35Cache {
  struct LayerState {
    bool is_full_attention = false;
    DeviceBuffer<std::uint16_t> k_cache;     // [max_ctx, n_kv * head_dim]
    DeviceBuffer<std::uint16_t> v_cache;     // [max_ctx, n_kv * head_dim]
    DeviceBuffer<std::uint16_t> conv_state;  // [3, conv_dim]
    DeviceBuffer<float> gdn_state;           // [num_heads, head_dim, head_dim]
    bool has_gdn_state = false;
  };

  int max_ctx = 0;
  int past_len = 0;
  std::vector<LayerState> layers;

  bool Init(const Qwen35TowerConfig& cfg, int num_logical_layers,
            int max_context, std::string* error = nullptr);
  void Reset();
};

/// Unified Qwen3.5 hybrid transformer supporting:
/// - LM (causal looped 24->32 layers, KV/GDN cache, LoopInjection, tied head)
/// - DiT prompt/lyrics causal text encoders (24 layers, H=1024)
/// - DiT bidirectional backbone (24 layers, H=2048, odd-GDN reverse, 18..23
/// refiner)
class Qwen35Tower {
public:
  struct LoadOptions {
    std::string prefix;          // e.g. "model.language_model.",
                                 // "prompt_encoder.transformer.", ...
    std::string final_norm_key;  // e.g. "model.language_model.norm.weight"
    std::string embed_key;       // optional embedding table key
    bool is_causal = true;
    bool bidirectional_gdn = false;
    std::vector<int> layer_layout;  // empty => [0 .. num_hidden_layers - 1]
  };

  bool Load(const SafetensorsFile& sf, const Qwen35TowerConfig& cfg,
            const LoadOptions& opts, std::string* error = nullptr);

  /// Runs embedding lookup for token IDs [seq] on GPU into d_hidden [seq, H].
  bool EmbedTokens(const std::int32_t* host_ids, int seq,
                   std::uint16_t* d_hidden_out, std::string* error = nullptr);

  /// Executes all logical layers + final_norm in-place/out on [seq, H] BF16.
  /// If audio_start >= 0, refiner layers (18..23) attend on [audio_start..seq).
  /// Note: when cache != nullptr, caller passes pos_offset = cache->past_len
  /// and this advances cache->past_len += seq on success.
  bool Forward(std::uint16_t* d_hidden_in_out, int seq, int pos_offset,
               int audio_start, Qwen35Cache* cache,
               const LoopBoundaryState* loop, std::string* error = nullptr);

  /// Computes tied LM logits [vocab_size] F32 from one BF16 normalized hidden
  /// row [H].
  bool ComputeLastLogits(const std::uint16_t* d_last_normed_hidden,
                         std::vector<float>* logits_out,
                         std::string* error = nullptr);

  /// Computes tied LM logits only for contiguous vocabulary slice
  /// [row_begin .. row_begin + row_count) plus optional extra row IDs (e.g.
  /// EOS/im_end), avoiding wasted bandwidth on masked-out tokens.
  bool ComputeLastLogitsSlice(const std::uint16_t* d_last_normed_hidden,
                              int row_begin, int row_count,
                              const std::vector<std::int32_t>& extra_rows,
                              std::vector<float>* slice_logits_out,
                              std::vector<float>* extra_logits_out,
                              std::string* error = nullptr);

  const Qwen35TowerConfig& config() const noexcept { return cfg_; }
  const std::vector<int>& layout() const noexcept { return layout_; }
  int HiddenSize() const noexcept { return cfg_.hidden_size; }
  bool IsLoaded() const noexcept { return loaded_; }

private:
  struct PhysicalLayer {
    bool is_full_attention = false;
    DeviceBuffer<std::uint16_t> input_norm_w;
    DeviceBuffer<std::uint16_t> post_attn_norm_w;

    // full_attention
    DeviceBuffer<std::uint16_t> q_proj_w;
    DeviceBuffer<std::uint16_t> k_proj_w;
    DeviceBuffer<std::uint16_t> v_proj_w;
    DeviceBuffer<std::uint16_t> o_proj_w;
    DeviceBuffer<std::uint16_t> q_norm_w;
    DeviceBuffer<std::uint16_t> k_norm_w;

    // linear_attention
    DeviceBuffer<std::uint16_t> in_proj_qkv_w;
    DeviceBuffer<std::uint16_t> in_proj_z_w;
    DeviceBuffer<std::uint16_t> in_proj_a_w;
    DeviceBuffer<std::uint16_t> in_proj_b_w;
    DeviceBuffer<std::uint16_t> conv1d_w;
    DeviceBuffer<std::uint16_t> a_log;
    DeviceBuffer<std::uint16_t> dt_bias;
    DeviceBuffer<std::uint16_t> norm_w;
    DeviceBuffer<std::uint16_t> out_proj_w;

    // MLP
    DeviceBuffer<std::uint16_t> gate_proj_w;
    DeviceBuffer<std::uint16_t> up_proj_w;
    DeviceBuffer<std::uint16_t> down_proj_w;

    // Optional DiT Refiner (layers 18..23)
    bool has_refiner = false;
    DeviceBuffer<std::uint16_t> refiner_key;
    DeviceBuffer<std::uint16_t> refiner_value;
    float refiner_scale = 0.0f;
  };

  bool UploadBf16(const SafetensorsFile& sf, const std::string& name,
                  DeviceBuffer<std::uint16_t>* dst, std::string* error);
  bool EnsureWorkspaces(int seq, std::string* error);

  Qwen35TowerConfig cfg_;
  LoadOptions opts_;
  std::vector<int> layout_;
  bool loaded_ = false;
  bool has_embed_ = false;

  DeviceBuffer<std::uint16_t> embed_tokens_;
  DeviceBuffer<std::uint16_t> final_norm_w_;
  std::vector<PhysicalLayer> phys_layers_;

  // Reusable GPU activation workspaces (resized lazily on max seq seen).
  DeviceBuffer<std::int32_t> ws_ids_;
  DeviceBuffer<std::uint16_t> ws_norm_;
  DeviceBuffer<std::uint16_t> ws_norm_rev_;
  DeviceBuffer<std::uint16_t> ws_mixed_;
  DeviceBuffer<std::uint16_t> ws_qproj_;
  DeviceBuffer<std::uint16_t> ws_q_;
  DeviceBuffer<std::uint16_t> ws_k_;
  DeviceBuffer<std::uint16_t> ws_v_;
  DeviceBuffer<std::uint16_t> ws_gate_;
  DeviceBuffer<std::uint16_t> ws_attn_out_;
  DeviceBuffer<std::uint16_t> ws_qkv_;
  DeviceBuffer<std::uint16_t> ws_qkv_silu_;
  DeviceBuffer<std::uint16_t> ws_z_;
  DeviceBuffer<float> ws_a_f32_;
  DeviceBuffer<float> ws_b_f32_;
  DeviceBuffer<float> ws_gdn_core_f32_;
  DeviceBuffer<std::uint16_t> ws_gdn_normed_;
  DeviceBuffer<std::uint16_t> ws_mixed_tmp_;
  DeviceBuffer<std::uint16_t> ws_ref_q_rev_;
  DeviceBuffer<std::uint16_t> ws_mlp_gate_;
  DeviceBuffer<std::uint16_t> ws_mlp_up_;
  DeviceBuffer<std::uint16_t> ws_mlp_act_;
  DeviceBuffer<std::uint16_t> ws_mlp_out_;
  DeviceBuffer<float> ws_logits_f32_;
  DeviceBuffer<float> ws_attn_split_;
  DeviceBuffer<std::uint16_t> ws_loop_proj_;
  DeviceBuffer<std::uint16_t> ws_loop_write_;
};

}  // namespace gufo::models::ace_music_v1_flash
