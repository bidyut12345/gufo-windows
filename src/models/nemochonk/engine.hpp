#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/hip/session_state.hpp"
#include "src/core/sampling.hpp"
#include "src/mem/state_declaration.hpp"
#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/text/tokenizer.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::nemochonk {

class Engine;
struct SessionStateAccess;

/// Optional host-side cache hooks installed by the component cache adapter.
struct SessionHooks {
  virtual ~SessionHooks() = default;
  virtual void BeforeWrite(bool draft, std::uint32_t first_row,
                           std::uint32_t end_row) = 0;
};

struct StateIds {
  mem::StateBufferId gdp_conv{0};
  mem::StateBufferId gdp_ssm{0};
  std::uint32_t mqa_base{0};
  bool has_mtp{false};
  mem::StateBufferId mtp_last_h{0};
  mem::StateBufferId mtp_key{0};
  mem::StateBufferId mtp_value{0};
  mem::StateBufferId mtp_idx_key{0};

  [[nodiscard]] mem::StateBufferId MqaKey(std::uint32_t mqa_slot) const noexcept {
    return mqa_base + std::size_t{mqa_slot} * 3;
  }
  [[nodiscard]] mem::StateBufferId MqaValue(std::uint32_t mqa_slot) const noexcept {
    return mqa_base + std::size_t{mqa_slot} * 3 + 1;
  }
  [[nodiscard]] mem::StateBufferId MqaIdxKey(std::uint32_t mqa_slot) const noexcept {
    return mqa_base + std::size_t{mqa_slot} * 3 + 2;
  }
};

[[nodiscard]] StateIds ComputeStateIds(const NemoChonkConfig& cfg,
                                       bool has_mtp = false) noexcept;
[[nodiscard]] mem::StateDeclaration DeclareState(const NemoChonkConfig& cfg,
                                                 std::uint32_t max_context,
                                                 bool has_mtp = false);

class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] std::size_t position() const noexcept { return pos_; }
  [[nodiscard]] std::size_t mtp_position() const noexcept { return mtp_pos_; }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  [[nodiscard]] std::span<const float> logits() const noexcept {
    return logits_;
  }
  [[nodiscard]] bool has_logits() const noexcept {
    return !logits_.empty() && !logits_stale_;
  }
  [[nodiscard]] bool IsValid() const noexcept { return valid_; }
  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return state_ ? state_->allocated_bytes() : 0;
  }

  void SetCancellationCheck(std::function<bool()> check) {
    cancel_check_ = std::move(check);
  }

private:
  friend class Engine;
  friend struct SessionStateAccess;

  Session(std::unique_ptr<mem::SessionState> state, StateIds ids,
          std::uint32_t n_mqa, std::uint32_t n_vocab,
          std::size_t gdp_conv_bytes, std::size_t gdp_ssm_bytes,
          bool has_mtp, std::size_t mtp_last_h_bytes);

  void PrepareWrite(std::size_t first_row, std::size_t end_row,
                    std::size_t kept_rows, std::string* error);
  void PrepareWriteMtp(std::size_t first_row, std::size_t end_row,
                       std::size_t kept_rows, std::string* error);
  void PrepareRestore(std::size_t rows, std::string* error);
  void PrepareRestore(std::size_t trunk_rows, std::size_t mtp_rows,
                      std::string* error);

  std::unique_ptr<mem::SessionState> state_;
  StateIds ids_;
  std::uint32_t n_mqa_{0};
  std::uint32_t n_vocab_{0};
  std::size_t gdp_conv_bytes_{0};
  std::size_t gdp_ssm_bytes_{0};
  bool has_mtp_{false};
  bool mtp_embd_aliased_{true};
  std::size_t mtp_last_h_bytes_{0};
  std::size_t pos_{0};
  std::size_t mtp_pos_{0};
  std::vector<float> logits_;
  std::vector<float> verify_logits_;
  std::vector<float> draft_logits_;
  bool logits_stale_{false};
  bool valid_{true};
  SessionHooks* hooks_{nullptr};
  std::function<bool()> cancel_check_;
};

struct SpeculativeResult {
  std::vector<std::int32_t> tokens;
  std::vector<sampling::TokenLogprobs> logprobs;
  std::optional<sampling::TokenLogprobs> terminal_logprobs;
  std::size_t draft_rounds{0};
  std::size_t draft_tokens{0};
  std::size_t draft_accepted_tokens{0};
  bool stop{false};
};

struct ImageEmbeddingSpan {
  std::size_t offset{0};
  std::size_t count{0};
  const float* device_embd{nullptr};
};

class Engine {
public:
  static constexpr std::uint32_t kMaxChunk = 4096;
  static constexpr std::uint32_t kMaxMtpDraftTokens = 7;

  [[nodiscard]] static std::shared_ptr<Engine> Create(
      const std::string& model_path,
      const std::shared_ptr<const core::GgufReader>& existing_reader,
      std::uint32_t max_context, std::string* error,
      const std::string& mtp_model_path = {},
      const std::shared_ptr<const core::GgufReader>& existing_mtp_reader =
          nullptr);

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] std::unique_ptr<Session> NewSession(std::string* error) const;
  bool Reset(Session& session, std::string* error);
  bool Forward(Session& session, std::span<const std::int32_t> tokens,
               bool need_logits, std::string* error,
               std::span<const ImageEmbeddingSpan> image_spans = {});
  bool Decode(Session& session, std::int32_t token, std::string* error);
  bool DecodeSpeculative(Session& session, std::size_t max_tokens,
                         std::uint32_t max_draft_tokens,
                         sampling::SamplerState& sampler, bool stop_at_eos,
                         SpeculativeResult* out, std::string* error);
  bool Synchronize(std::string* error);

  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  [[nodiscard]] const NemoChonkConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const text::Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const text::TokenizerData& tokenizer_data() const noexcept {
    return tok_data_;
  }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::size_t gdp_conv_bytes() const noexcept {
    return gdp_conv_bytes_;
  }
  [[nodiscard]] std::size_t gdp_ssm_bytes() const noexcept {
    return gdp_ssm_bytes_;
  }
  [[nodiscard]] std::size_t session_bytes() const noexcept {
    return session_bytes_;
  }
  [[nodiscard]] std::size_t demand_mapped_bytes() const noexcept {
    return demand_mapped_bytes_;
  }
  [[nodiscard]] std::size_t total_weight_bytes() const noexcept {
    return total_weight_bytes_;
  }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept {
    return scratch_bytes_;
  }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

private:
  struct DeviceTensor {
    const void* ptr{nullptr};
    int type{0};
  };
  struct DeviceLayer {
    bool is_recr{false};
    bool has_ffn{false};
    bool has_moe{false};
    std::uint32_t n_ff{0};
    std::uint32_t n_ff_exp{0};
    std::uint32_t n_expert_used{0};

    const float* attn_norm{nullptr};
    const float* hc_attn_read{nullptr};
    const float* hc_attn_write{nullptr};
    const float* hc_attn_mix{nullptr};

    DeviceTensor attn_q;
    DeviceTensor attn_k;
    DeviceTensor attn_v;
    DeviceTensor attn_output;

    DeviceTensor attn_gate;
    const float* ssm_conv1d{nullptr};
    DeviceTensor ssm_alpha;
    DeviceTensor ssm_beta;
    const float* ssm_a{nullptr};
    const float* ssm_dt_b{nullptr};
    const float* ssm_norm{nullptr};

    const float* indexer_q_norm{nullptr};
    const float* indexer_q_norm_b{nullptr};
    const float* indexer_k_norm{nullptr};
    const float* indexer_k_norm_b{nullptr};
    DeviceTensor indexer_attn_q_b;
    DeviceTensor indexer_attn_k;
    DeviceTensor indexer_proj;

    const float* ffn_norm{nullptr};
    const float* hc_ffn_read{nullptr};
    const float* hc_ffn_write{nullptr};
    const float* hc_ffn_mix{nullptr};

    DeviceTensor ffn_up;
    DeviceTensor ffn_down;

    const float* hc_moe_read{nullptr};
    const float* ffn_pre_exp_norm{nullptr};
    DeviceTensor ffn_gate_inp;
    const float* exp_probs_b{nullptr};
    DeviceTensor ffn_latent_down;
    DeviceTensor ffn_latent_up;
    const float* ffn_routed_norm{nullptr};
    DeviceTensor ffn_up_exps;
    DeviceTensor ffn_down_exps;
    DeviceTensor ffn_up_shexp;
    DeviceTensor ffn_down_shexp;
  };
  struct Scratch {
    int* ids_d{nullptr};
    float* embd{nullptr};
    float* streams{nullptr};
    float* cur{nullptr};
    float* shortcut{nullptr};
    float* attn_proj{nullptr};
    float* mqa_out{nullptr};

    // GDP scratch.
    float* qkv{nullptr};
    float* mixed{nullptr};
    float* alpha_raw{nullptr};
    float* beta_raw{nullptr};
    float* g_buf{nullptr};
    float* beta_buf{nullptr};
    float* gate_raw{nullptr};
    float* gdp_out{nullptr};

    // MQA / DSA scratch.
    float* q_buf{nullptr};
    float* k_buf{nullptr};
    float* v_buf{nullptr};
    float* idx_q_norm{nullptr};
    float* idx_k_norm{nullptr};
    float* idx_q{nullptr};
    float* idx_k{nullptr};
    float* idx_w{nullptr};
    float* scores_buf{nullptr};
    int* topk_buf{nullptr};
    float* mqa_split_o{nullptr};
    float* mqa_split_m{nullptr};
    float* mqa_split_l{nullptr};

    // FFN / MoE scratch.
    float* ffn_h{nullptr};
    float* router_logits{nullptr};
    int* moe_ids{nullptr};
    float* moe_wts{nullptr};
    int* moe_offsets{nullptr};
    int* moe_sorted{nullptr};
    int* moe_tiles{nullptr};
    float* latent{nullptr};
    std::uint16_t* latent_f16{nullptr};
    float* expert_h{nullptr};
    std::uint16_t* expert_h_f16{nullptr};
    float* expert_y{nullptr};
    float* shared_h{nullptr};
    float* shared_out{nullptr};
    float* ffn_out{nullptr};
    float* logits_d{nullptr};
  };

  struct MtpScratch {
    float* verify_conv_snap{nullptr};
    float* verify_ssm_snap{nullptr};
    float* verify_h{nullptr};
    float* verify_logits_d{nullptr};
    float* mtp_h_in{nullptr};
    float* mtp_h_out{nullptr};
    int* mtp_tok_d{nullptr};
    float* argmax_vals{nullptr};
    int* argmax_ids{nullptr};
    int* argmax_out{nullptr};
    int* top_ids_d{nullptr};
    float* top_vals_d{nullptr};
  };

  Engine() = default;
  bool ForwardChunk(Session& session, std::span<const std::int32_t> chunk,
                    bool need_logits, std::string* error,
                    std::span<const ImageEmbeddingSpan> image_spans = {},
                    bool verify_mode = false,
                    float* verify_logits_out = nullptr);
  bool ForwardMtpBlock(Session& session, const int* token_ids_d,
                       const float* h_in_d, std::size_t mtp_pos0, int t_count,
                       float* h_out_d, bool need_logits, float* logits_d_out,
                       std::string* error,
                       const float* embd_override_d = nullptr,
                       std::span<const ImageEmbeddingSpan> image_spans = {},
                       std::size_t splice_seq_start = 0);
  void RunMqaBlock(const DeviceLayer& l, void* k_cache, void* v_cache,
                   void* idx_k_cache, std::size_t pos0, int t_count);
  void RunMoeBlock(const DeviceLayer& l, int t_count);
  void FreeAll() noexcept;

  NemoChonkConfig cfg_;
  text::TokenizerData tok_data_;
  std::unique_ptr<text::Tokenizer> tokenizer_;
  std::uint32_t max_context_{0};
  bool has_mtp_{false};
  bool mtp_embd_aliased_{true};
  std::size_t gdp_channels_{0};
  std::size_t gdp_conv_layer_floats_{0};
  std::size_t gdp_ssm_layer_floats_{0};
  std::size_t gdp_conv_bytes_{0};
  std::size_t gdp_ssm_bytes_{0};
  std::size_t mtp_last_h_bytes_{0};
  std::size_t session_bytes_{0};
  std::size_t demand_mapped_bytes_{0};
  std::size_t total_weight_bytes_{0};
  std::size_t scratch_bytes_{0};

  hipStream_t stream_{nullptr};
  std::vector<void*> device_allocs_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  const float* output_norm_{nullptr};
  const float* hc_head_read_{nullptr};
  std::vector<DeviceLayer> layers_;

  DeviceTensor mtp_token_embd_;
  DeviceTensor mtp_output_;
  const float* mtp_enorm_{nullptr};
  const float* mtp_hnorm_{nullptr};
  DeviceTensor mtp_eh_proj_;
  const float* mtp_shared_head_norm_{nullptr};
  DeviceLayer mtp_layer_{};

  Scratch scratch_{};
  MtpScratch mtp_scratch_{};
};

}  // namespace gufo::models::nemochonk
