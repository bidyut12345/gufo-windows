#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "config.hpp"
#include "qwen35_tower.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

namespace gufo::models::ace_music_v1_flash {

struct StageSamplingConfig {
  float temperature = 1.0f;
  int top_k = 100;
  float top_p = 0.95f;
  float penalty = 1.2f;
  int window = 50;
};

struct LmPlanMetadata {
  std::string caption;
  int bpm = 120;
  bool has_bpm = false;
  std::string keyscale;
  std::string timesignature;
  float duration_seconds = 30.0f;
  std::string language;  // empty/unknown -> inferred by DiT condition helper
  std::string raw_plan;  // <think>...</think>
};

struct LmContinuationInput {
  std::string resolved_plan;
  LmPlanMetadata metadata;
  bool use_abc = true;
  std::string abc_score;
  std::vector<std::int32_t> prefix_music_tokens;  // raw 0..32767 tokens
  int min_new_tokens = 25;
};

struct LmRequest {
  std::string caption;
  std::string lyrics;
  std::optional<float> duration_seconds;
  std::optional<int> bpm;
  std::optional<std::string> keyscale;
  std::optional<std::string> timesignature;
  std::optional<std::string> language;
  bool use_abc = true;
  std::uint64_t seed = 42;
  std::optional<LmContinuationInput> continuation;
};

struct LmResult {
  LmPlanMetadata metadata;
  std::string resolved_plan;
  std::string abc_score;
  std::vector<std::int32_t> music_tokens;  // raw 0..32767 semantic codes
};

using LmProgressCallback = std::function<void(const char* stage, int done,
                                              int total, double tok_per_sec)>;

/// Looped Qwen3.5 LM (24 physical layers, depth-2 core loop, orthogonal
/// injection).
class Qwen35LoopLm {
public:
  bool Load(const std::string& lm_dir, const Qwen35TowerConfig& cfg,
            const LoopConfig& loop_cfg, std::string* error = nullptr);

  /// Resets KV/GDN cache and runs causal prefill for `ids`, outputting
  /// last-token logits.
  bool PrefillAndLogits(const std::vector<std::int32_t>& ids,
                        std::vector<float>* logits_out,
                        std::string* error = nullptr,
                        const std::function<bool()>& is_cancelled = {});

  /// Appends one token to cached sequence and outputs next-token logits.
  bool StepLogits(std::int32_t token_id, std::vector<float>* logits_out,
                  std::string* error = nullptr);

  /// Runs full 3-stage Flash LM generation (plan -> optional abc -> 25Hz music
  /// tokens).
  bool Generate(const LmRequest& req, LmResult* result,
                std::string* error = nullptr,
                const std::function<bool()>& is_cancelled = {},
                const LmProgressCallback& on_progress = {});

  bool IsLoaded() const noexcept { return loaded_; }
  const FlashTokenizer& tokenizer() const noexcept { return tokenizer_; }

private:
  enum class Stage : std::uint8_t { kPlan, kAbc, kMusic };

  struct StageLogitsSlice {
    int row_begin = 0;
    int row_count = 0;
    std::vector<std::int32_t> extra_ids;
    std::vector<float> slice_logits;
    std::vector<float> extra_logits;
  };

  StageLogitsSlice MakeStageSlice(Stage stage) const;

  bool PrefillAndStageLogits(const std::vector<std::int32_t>& ids, Stage stage,
                             StageLogitsSlice* out, std::string* error,
                             const std::function<bool()>& is_cancelled);

  bool StepStageLogits(std::int32_t token_id, Stage stage,
                       StageLogitsSlice* out, std::string* error);

  std::int32_t SampleTokenFromSlice(
      StageLogitsSlice& sl, Stage stage, const StageSamplingConfig& cfg,
      const std::vector<std::int32_t>& stage_history, int min_music_tokens,
      std::uint64_t* rng_state) const;

  bool RunStage(Stage stage, const std::vector<std::int32_t>& prefix_ids,
                std::vector<std::int32_t>* gen_ids, int limit,
                const StageSamplingConfig& sampling, std::uint64_t seed,
                int min_music_tokens, std::string* stop_reason,
                std::int32_t* stop_token,
                const std::function<bool()>& is_cancelled,
                const LmProgressCallback& on_progress, std::string* error);

  Qwen35TowerConfig cfg_;
  LoopConfig loop_cfg_;
  FlashTokenizer tokenizer_;
  Qwen35Tower tower_;
  LoopBoundaryState loop_;
  Qwen35Cache cache_;

  DeviceBuffer<std::uint16_t> d_hidden_;
  bool loaded_ = false;

  std::int32_t first_music_id_ = -1;
  std::int32_t last_music_id_ = -1;
  std::int32_t think_end_id_ = -1;
  std::int32_t text_limit_id_ = -1;
  std::int32_t eos_id_ = -1;
  std::int32_t im_end_id_ = -1;
};

/// Returns normalized prompt & lyrics string checking if lyrics are
/// instrumental.
bool IsInstrumentalLyric(const std::string& lyrics);

}  // namespace gufo::models::ace_music_v1_flash
