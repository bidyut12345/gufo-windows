#include "qwen35_loop_lm.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr int kLoopContext = 24576;
constexpr int kRuntimeMaxCacheCtx = 16384;
constexpr int kPrefillChunkTokens = 256;
constexpr std::size_t kMaxUserPromptBytes = 12288;
constexpr double kPi = 3.1415926535897932384626433832795;

// Matches torch.Generator("cpu").manual_seed(42) normal_fill_16 divided by
// sqrt(width). Sequential RNG draw + parallel Box-Muller trig/BF16 conversion
// stays bit-for-bit identical while cutting load time ~10x.
std::vector<std::uint16_t> BuildAtenSeed42InitialState(int rows, int width) {
  std::mt19937 gen(42U);
  const std::size_t total = static_cast<std::size_t>(rows) * width;
  const std::size_t num_blocks = (total + 15U) / 16U;
  std::vector<std::uint32_t> raw_u(num_blocks * 16U);
  for (std::size_t i = 0; i < raw_u.size(); ++i) {
    raw_u[i] = gen() & 0xFFFFFFU;
  }

  std::vector<std::uint16_t> out(total);
  const double scale = 1.0 / static_cast<double>(1ULL << 24U);
  const double inv_sqrt_w = 1.0 / std::sqrt(static_cast<double>(width));

  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t n_threads =
      std::clamp<std::size_t>(hw > 0 ? hw : 4, 1, 8);

  auto worker = [&](std::size_t b_beg, std::size_t b_end) {
    double blk[16];
    for (std::size_t b = b_beg; b < b_end; ++b) {
      const std::size_t base = b * 16U;
      const std::size_t rem = std::min<std::size_t>(16U, total - base);
      for (int k = 0; k < 8; ++k) {
        const double u0 = static_cast<double>(raw_u[base + k]) * scale;
        const double u1 = static_cast<double>(raw_u[base + k + 8]) * scale;
        const double one_minus = std::max(1e-30, 1.0 - u0);
        const double r = std::sqrt(-2.0 * std::log(one_minus)) * inv_sqrt_w;
        const double a = 2.0 * kPi * u1;
        blk[k] = r * std::cos(a);
        blk[k + 8] = r * std::sin(a);
      }
      for (std::size_t k = 0; k < rem; ++k) {
        out[base + k] = Float32ToBf16(static_cast<float>(blk[k]));
      }
    }
  };

  if (n_threads <= 1 || num_blocks < 1024) {
    worker(0, num_blocks);
  } else {
    std::vector<std::jthread> pool;
    pool.reserve(n_threads - 1);
    const std::size_t span = (num_blocks + n_threads - 1) / n_threads;
    for (std::size_t t = 1; t < n_threads; ++t) {
      const std::size_t beg = std::min(num_blocks, t * span);
      const std::size_t end = std::min(num_blocks, beg + span);
      if (beg < end)
        pool.emplace_back(worker, beg, end);
    }
    worker(0, std::min(num_blocks, span));
  }
  return out;
}

void TruncateUtf8Safe(std::string* s, std::size_t max_bytes) {
  if (s->size() <= max_bytes)
    return;
  std::size_t cut = max_bytes;
  // Walk back past any UTF-8 continuation bytes (10xxxxxx) and the lead byte
  // of an incomplete trailing multi-byte sequence.
  while (cut > 0 && (static_cast<unsigned char>((*s)[cut]) & 0xC0U) == 0x80U) {
    --cut;
  }
  s->resize(cut);
}

std::string TrimStr(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos)
    return "";
  const auto b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::string PrepareUserPrompt(const std::string& caption,
                              const std::string& lyrics) {
  std::string norm_cap = TrimStr(caption);
  if (norm_cap.empty())
    norm_cap = "melodic expressive music";

  std::string norm_lyr;
  norm_lyr.reserve(lyrics.size());
  for (std::size_t i = 0; i < lyrics.size(); ++i) {
    if (lyrics[i] == '\r') {
      if (i + 1 < lyrics.size() && lyrics[i + 1] == '\n')
        continue;
      norm_lyr.push_back('\n');
    } else {
      norm_lyr.push_back(lyrics[i]);
    }
  }

  std::string trimmed_lines;
  {
    std::istringstream iss(norm_lyr);
    std::string line;
    bool first = true;
    while (std::getline(iss, line)) {
      if (!first)
        trimmed_lines.push_back('\n');
      first = false;
      trimmed_lines += TrimStr(line);
    }
  }
  if (IsInstrumentalLyric(trimmed_lines)) {
    trimmed_lines = "[Instrumental]";
  }
  std::string prompt =
      "# Caption\n" + norm_cap + "\n\n# Lyric\n" + trimmed_lines + "\n";
  TruncateUtf8Safe(&prompt, kMaxUserPromptBytes);
  return prompt;
}

std::string BuildChatPrompt(const std::string& user_prompt, bool use_abc) {
  return "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens "
         "based on the given conditions:<|im_end|>\n<|im_start|>user\n" +
         user_prompt + "\n\n# Reference\nnone\nuse_abc: " +
         std::string(use_abc ? "true" : "false") +
         "<|im_end|>\n<|im_start|>assistant\n";
}

bool ParsePlanYaml(const std::string& raw, LmPlanMetadata* meta) {
  std::string body = raw;
  const auto p0 = body.find("<think>");
  if (p0 != std::string::npos)
    body.erase(p0, 7);
  const auto p1 = body.find("</think>");
  if (p1 != std::string::npos)
    body.erase(p1);

  std::istringstream iss(body);
  std::string line;
  std::string cur_key;
  while (std::getline(iss, line)) {
    const std::string trimmed = TrimStr(line);
    if (trimmed.empty())
      continue;
    const auto colon = line.find(':');
    if (colon != std::string::npos && !line.empty() &&
        !std::isspace(static_cast<unsigned char>(line[0]))) {
      const std::string k = TrimStr(line.substr(0, colon));
      std::string v = TrimStr(line.substr(colon + 1));
      cur_key = k;
      if (v == "|-" || v == "|")
        continue;
      if (!v.empty() && (v.front() == '"' || v.front() == '\'') &&
          v.size() >= 2 && v.back() == v.front()) {
        v = v.substr(1, v.size() - 2);
      }
      if (v == "N/A" || v == "null" || v == "None")
        continue;
      if (k == "bpm") {
        try {
          meta->bpm = std::stoi(v);
          meta->has_bpm = true;
        } catch (...) {
        }
      } else if (k == "caption") {
        meta->caption = v;
      } else if (k == "duration") {
        try {
          meta->duration_seconds = std::stof(v);
        } catch (...) {
        }
      } else if (k == "keyscale") {
        meta->keyscale = v;
      } else if (k == "language") {
        meta->language = v;
      } else if (k == "timesignature") {
        meta->timesignature = v;
      }
    } else if (cur_key == "caption" && !line.empty() &&
               std::isspace(static_cast<unsigned char>(line[0]))) {
      if (!meta->caption.empty())
        meta->caption.push_back(' ');
      meta->caption += trimmed;
    }
  }
  return true;
}

bool HasCompleteAbcBar(const std::string& abc, std::string* complete_prefix) {
  std::size_t k_pos = std::string::npos;
  if (abc.rfind("K:", 0) == 0) {
    k_pos = 0;
  } else {
    const auto p = abc.find("\nK:");
    if (p != std::string::npos)
      k_pos = p + 1;
  }
  if (k_pos == std::string::npos)
    return false;
  const auto nl = abc.find('\n', k_pos);
  if (nl == std::string::npos)
    return false;
  const std::size_t body_start = nl + 1;
  std::size_t last_bar = std::string::npos;
  bool has_note = false;
  for (std::size_t i = body_start; i < abc.size(); ++i) {
    const char c = abc[i];
    if ((c >= 'A' && c <= 'G') || (c >= 'a' && c <= 'g') || c == 'z' ||
        c == 'Z') {
      has_note = true;
    }
    if (c == '|') {
      last_bar = i + 1;
      if (i + 1 < abc.size() &&
          (abc[i + 1] == '|' || abc[i + 1] == ']' || abc[i + 1] == ':')) {
        last_bar = i + 2;
      }
    }
  }
  if (last_bar == std::string::npos || !has_note)
    return false;
  *complete_prefix = abc.substr(0, last_bar);
  return true;
}

std::string RewritePlanField(const std::string& plan, const std::string& key,
                             const std::string& value) {
  std::istringstream iss(plan);
  std::string line;
  std::ostringstream oss;
  const std::string prefix = key + ":";
  bool replaced = false;
  bool skipping_block = false;
  bool first = true;
  while (std::getline(iss, line)) {
    const bool is_indented =
        !line.empty() && std::isspace(static_cast<unsigned char>(line[0]));
    if (skipping_block && is_indented) {
      continue;
    }
    skipping_block = false;
    if (!first)
      oss << '\n';
    first = false;
    if (!replaced && !is_indented && line.rfind(prefix, 0) == 0) {
      oss << key << ": " << value;
      replaced = true;
      const std::string rest = TrimStr(line.substr(prefix.size()));
      if (rest == "|-" || rest == "|")
        skipping_block = true;
    } else {
      oss << line;
    }
  }
  return oss.str();
}

}  // namespace

bool IsInstrumentalLyric(const std::string& lyrics) {
  std::istringstream iss(lyrics);
  std::string line;
  while (std::getline(iss, line)) {
    const std::string s = TrimStr(line);
    if (s.empty())
      continue;
    // Check if entire non-empty line is bracketed section tags e.g. [Verse 1].
    std::size_t i = 0;
    bool all_tags = true;
    while (i < s.size()) {
      while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i])))
        ++i;
      if (i >= s.size())
        break;
      if (s[i] != '[') {
        all_tags = false;
        break;
      }
      const auto close = s.find(']', i + 1);
      if (close == std::string::npos) {
        all_tags = false;
        break;
      }
      i = close + 1;
    }
    if (!all_tags)
      return false;
  }
  return true;
}

bool Qwen35LoopLm::Load(const std::string& lm_dir, const Qwen35TowerConfig& cfg,
                        const LoopConfig& loop_cfg, std::string* error) {
  loaded_ = false;
  cfg_ = cfg;
  loop_cfg_ = loop_cfg;

  // Overlap 26 MB tokenizer JSON parsing and deterministic loop initial-state
  // generation with mmap prefaulting and GPU weight uploads.
  std::string tok_err;
  auto tok_future = std::async(std::launch::async, [&]() {
    return tokenizer_.Load(lm_dir + "/tokenizer.json",
                           {.letter_allows_marks = false}, &tok_err);
  });
  auto init_future = std::async(std::launch::async, [h = cfg_.hidden_size]() {
    return BuildAtenSeed42InitialState(kLoopContext, h);
  });

  std::vector<int> layout;
  const int p_len = loop_cfg.layout[0];
  const int c_len = loop_cfg.layout[1];
  const int s_len = loop_cfg.layout[2];
  for (int i = 0; i < p_len; ++i)
    layout.push_back(i);
  for (int d = 0; d < loop_cfg.depth; ++d) {
    for (int i = 0; i < c_len; ++i)
      layout.push_back(p_len + i);
  }
  for (int i = 0; i < s_len; ++i)
    layout.push_back(p_len + c_len + i);

  SafetensorsFile model_sf;
  if (!model_sf.Open(lm_dir + "/model.safetensors", error)) {
    (void)tok_future.get();
    (void)init_future.get();
    return false;
  }
  model_sf.Prefault();

  Qwen35Tower::LoadOptions topts;
  topts.prefix = "model.language_model.";
  topts.final_norm_key = "model.language_model.norm.weight";
  topts.embed_key = "model.language_model.embed_tokens.weight";
  topts.is_causal = true;
  topts.bidirectional_gdn = false;
  topts.layer_layout = layout;
  if (!tower_.Load(model_sf, cfg_, topts, error)) {
    (void)tok_future.get();
    (void)init_future.get();
    return false;
  }

  SafetensorsFile loop_sf;
  if (!loop_sf.Open(lm_dir + "/loop/weights.safetensors", error)) {
    (void)tok_future.get();
    (void)init_future.get();
    return false;
  }
  std::vector<std::uint16_t> proj_bf16;
  std::vector<float> log_a_f32;
  std::vector<float> dt_bias_f32;
  if (!loop_sf.ReadBf16("projection.weight", &proj_bf16, error) ||
      !loop_sf.ReadFloat32("log_a", &log_a_f32, error) ||
      !loop_sf.ReadFloat32("dt_bias", &dt_bias_f32, error)) {
    (void)tok_future.get();
    (void)init_future.get();
    return false;
  }
  const int h = cfg_.hidden_size;
  std::vector<std::uint16_t> scale_bf16(h);
  std::vector<std::uint16_t> decay_bf16(h);
  for (int i = 0; i < h; ++i) {
    const float x = dt_bias_f32[static_cast<std::size_t>(i)];
    const float step = (x > 20.0f) ? x : std::log1p(std::exp(x));
    const float dec =
        std::exp(-step * std::exp(log_a_f32[static_cast<std::size_t>(i)]));
    scale_bf16[static_cast<std::size_t>(i)] = Float32ToBf16(step);
    decay_bf16[static_cast<std::size_t>(i)] = Float32ToBf16(dec);
  }

  loop_.core_start = p_len;
  loop_.core_len = c_len;
  loop_.ortho_eps = (loop_cfg.injection == "orthoinj")
                        ? static_cast<float>(loop_cfg.ortho_eps)
                        : 0.0f;
  const auto init_bf16 = init_future.get();
  if (!loop_.projection_w.Upload(proj_bf16.data(), proj_bf16.size(), error) ||
      !loop_.scale.Upload(scale_bf16.data(), scale_bf16.size(), error) ||
      !loop_.decay.Upload(decay_bf16.data(), decay_bf16.size(), error) ||
      !loop_.initial_state.Upload(init_bf16.data(), init_bf16.size(), error)) {
    (void)tok_future.get();
    return false;
  }

  if (!cache_.Init(cfg_, static_cast<int>(layout.size()), kRuntimeMaxCacheCtx,
                   error)) {
    (void)tok_future.get();
    return false;
  }

  const hipError_t sync_err =
      hipStreamSynchronize(HipContext::Instance().stream());
  model_sf.ReleasePages();
  loop_sf.ReleasePages();
  if (!tok_future.get()) {
    if (error != nullptr)
      *error = tok_err;
    return false;
  }
  if (sync_err != hipSuccess) {
    if (error != nullptr)
      *error = std::string("LM load hipStreamSynchronize failed: ") +
               hipGetErrorString(sync_err);
    return false;
  }

  const auto f = tokenizer_.FindToken("<|00000|>");
  const auto l = tokenizer_.FindToken("<|32767|>");
  const auto tk = tokenizer_.FindToken("</think>");
  const auto tl = tokenizer_.FindToken("<|endoftext|>");
  const auto im = tokenizer_.FindToken("<|im_end|>");
  if (!f || !l || !tk || !tl || (*l - *f + 1 != 32768)) {
    if (error != nullptr)
      *error = "missing music/control tokens in LM tokenizer";
    return false;
  }
  first_music_id_ = *f;
  last_music_id_ = *l;
  think_end_id_ = *tk;
  text_limit_id_ = *tl;
  eos_id_ = cfg.eos_token_id;
  im_end_id_ = im.value_or(eos_id_);

  loaded_ = true;
  return true;
}

bool Qwen35LoopLm::PrefillAndLogits(const std::vector<std::int32_t>& ids,
                                    std::vector<float>* logits_out,
                                    std::string* error,
                                    const std::function<bool()>& is_cancelled) {
  if (!loaded_ || ids.empty()) {
    if (error != nullptr)
      *error = "PrefillAndLogits invalid state or empty input";
    return false;
  }
  cache_.Reset();
  const int seq = static_cast<int>(ids.size());
  const int max_chunk = std::min(seq, kPrefillChunkTokens);
  if (!d_hidden_.EnsureCapacity(
          static_cast<std::size_t>(max_chunk) * cfg_.hidden_size, error)) {
    return false;
  }
  int offset = 0;
  int last_chunk = 0;
  while (offset < seq) {
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }
    const int chunk = std::min(kPrefillChunkTokens, seq - offset);
    if (!tower_.EmbedTokens(ids.data() + offset, chunk, d_hidden_.data(),
                            error)) {
      return false;
    }
    if (!tower_.Forward(d_hidden_.data(), chunk, offset, -1, &cache_, &loop_,
                        error)) {
      return false;
    }
    offset += chunk;
    last_chunk = chunk;
  }
  const std::uint16_t* last_row =
      d_hidden_.data() +
      static_cast<std::size_t>(last_chunk - 1) * cfg_.hidden_size;
  return tower_.ComputeLastLogits(last_row, logits_out, error);
}

bool Qwen35LoopLm::StepLogits(std::int32_t token_id,
                              std::vector<float>* logits_out,
                              std::string* error) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "StepLogits not loaded";
    return false;
  }
  if (!d_hidden_.EnsureCapacity(static_cast<std::size_t>(cfg_.hidden_size),
                                error)) {
    return false;
  }
  const int pos = cache_.past_len;
  if (!tower_.EmbedTokens(&token_id, 1, d_hidden_.data(), error))
    return false;
  if (!tower_.Forward(d_hidden_.data(), 1, pos, -1, &cache_, &loop_, error))
    return false;
  return tower_.ComputeLastLogits(d_hidden_.data(), logits_out, error);
}

Qwen35LoopLm::StageLogitsSlice Qwen35LoopLm::MakeStageSlice(Stage stage) const {
  StageLogitsSlice sl;
  if (stage == Stage::kMusic) {
    sl.row_begin = first_music_id_;
    sl.row_count = last_music_id_ - first_music_id_ + 1;
    if (eos_id_ >= 0 && eos_id_ < cfg_.vocab_size &&
        (eos_id_ < first_music_id_ || eos_id_ > last_music_id_)) {
      sl.extra_ids.push_back(eos_id_);
    }
    if (im_end_id_ >= 0 && im_end_id_ < cfg_.vocab_size &&
        im_end_id_ != eos_id_ &&
        (im_end_id_ < first_music_id_ || im_end_id_ > last_music_id_)) {
      sl.extra_ids.push_back(im_end_id_);
    }
  } else if (stage == Stage::kAbc) {
    sl.row_begin = 0;
    sl.row_count = std::min(text_limit_id_, cfg_.vocab_size);
  } else {
    sl.row_begin = 0;
    if (last_music_id_ + 1 == cfg_.vocab_size && first_music_id_ > 0) {
      sl.row_count = first_music_id_;
    } else {
      sl.row_count = cfg_.vocab_size;
    }
  }
  return sl;
}

bool Qwen35LoopLm::PrefillAndStageLogits(
    const std::vector<std::int32_t>& ids, Stage stage, StageLogitsSlice* out,
    std::string* error, const std::function<bool()>& is_cancelled) {
  if (!loaded_ || ids.empty()) {
    if (error != nullptr)
      *error = "PrefillAndStageLogits invalid state or empty input";
    return false;
  }
  cache_.Reset();
  const int seq = static_cast<int>(ids.size());
  const int max_chunk = std::min(seq, kPrefillChunkTokens);
  if (!d_hidden_.EnsureCapacity(
          static_cast<std::size_t>(max_chunk) * cfg_.hidden_size, error)) {
    return false;
  }
  int offset = 0;
  int last_chunk = 0;
  while (offset < seq) {
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }
    const int chunk = std::min(kPrefillChunkTokens, seq - offset);
    if (!tower_.EmbedTokens(ids.data() + offset, chunk, d_hidden_.data(),
                            error)) {
      return false;
    }
    if (!tower_.Forward(d_hidden_.data(), chunk, offset, -1, &cache_, &loop_,
                        error)) {
      return false;
    }
    offset += chunk;
    last_chunk = chunk;
  }
  const std::uint16_t* last_row =
      d_hidden_.data() +
      static_cast<std::size_t>(last_chunk - 1) * cfg_.hidden_size;
  *out = MakeStageSlice(stage);
  return tower_.ComputeLastLogitsSlice(last_row, out->row_begin, out->row_count,
                                       out->extra_ids, &out->slice_logits,
                                       &out->extra_logits, error);
}

bool Qwen35LoopLm::StepStageLogits(std::int32_t token_id, Stage /*stage*/,
                                   StageLogitsSlice* out, std::string* error) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "StepStageLogits not loaded";
    return false;
  }
  if (!d_hidden_.EnsureCapacity(static_cast<std::size_t>(cfg_.hidden_size),
                                error)) {
    return false;
  }
  const int pos = cache_.past_len;
  if (!tower_.EmbedTokens(&token_id, 1, d_hidden_.data(), error))
    return false;
  if (!tower_.Forward(d_hidden_.data(), 1, pos, -1, &cache_, &loop_, error))
    return false;
  return tower_.ComputeLastLogitsSlice(d_hidden_.data(), out->row_begin,
                                       out->row_count, out->extra_ids,
                                       &out->slice_logits, &out->extra_logits,
                                       error);
}

std::int32_t Qwen35LoopLm::SampleTokenFromSlice(
    StageLogitsSlice& sl, Stage stage, const StageSamplingConfig& cfg,
    const std::vector<std::int32_t>& stage_history, int min_music_tokens,
    std::uint64_t* rng_state) const {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const bool allow_stop =
      (stage != Stage::kMusic) ||
      (static_cast<int>(stage_history.size()) >= min_music_tokens);

  if (stage == Stage::kPlan &&
      sl.row_begin + sl.row_count > first_music_id_) {
    const int lo = std::max(0, first_music_id_ - sl.row_begin);
    const int hi =
        std::min(sl.row_count - 1, last_music_id_ - sl.row_begin);
    for (int j = lo; j <= hi; ++j)
      sl.slice_logits[static_cast<std::size_t>(j)] = neg_inf;
  }

  // Window repetition penalty over current stage tokens only.
  if (cfg.window > 0 && cfg.penalty != 1.0f && !stage_history.empty()) {
    std::unordered_map<std::int32_t, int> counts;
    const std::size_t win = std::min<std::size_t>(
        static_cast<std::size_t>(cfg.window), stage_history.size());
    counts.reserve(win);
    for (std::size_t i = stage_history.size() - win; i < stage_history.size();
         ++i) {
      counts[stage_history[i]] += 1;
    }
    for (const auto& [tok, cnt] : counts) {
      float* val_ptr = nullptr;
      if (tok >= sl.row_begin && tok < sl.row_begin + sl.row_count) {
        val_ptr =
            &sl.slice_logits[static_cast<std::size_t>(tok - sl.row_begin)];
      } else {
        for (std::size_t k = 0; k < sl.extra_ids.size(); ++k) {
          if (sl.extra_ids[k] == tok) {
            val_ptr = &sl.extra_logits[k];
            break;
          }
        }
      }
      if (val_ptr == nullptr || !std::isfinite(*val_ptr))
        continue;
      const float factor = std::pow(cfg.penalty, static_cast<float>(cnt));
      *val_ptr = (*val_ptr < 0.0f) ? (*val_ptr * factor) : (*val_ptr / factor);
    }
  }

  auto visit_valid = [&](auto&& fn) {
    for (int j = 0; j < sl.row_count; ++j) {
      fn(sl.row_begin + j, sl.slice_logits[static_cast<std::size_t>(j)]);
    }
    if (allow_stop) {
      for (std::size_t k = 0; k < sl.extra_ids.size(); ++k) {
        fn(sl.extra_ids[k], sl.extra_logits[k]);
      }
    }
  };

  const float inv_temp = 1.0f / std::max(cfg.temperature, 1e-5f);
  float max_l = neg_inf;
  visit_valid([&](int, float v) {
    if (std::isfinite(v) && v > max_l)
      max_l = v;
  });
  if (!std::isfinite(max_l)) {
    return (stage == Stage::kMusic) ? eos_id_ : 0;
  }

  constexpr float kLogitCutoff = -35.0f;
  std::vector<std::pair<float, std::int32_t>> cand;
  cand.reserve(256);
  double sum_exp = 0.0;
  visit_valid([&](int i, float v) {
    if (!std::isfinite(v))
      return;
    const float scaled = (v - max_l) * inv_temp;
    if (scaled < kLogitCutoff)
      return;
    const float e = std::exp(scaled);
    if (e > 0.0f) {
      sum_exp += e;
      cand.emplace_back(e, i);
    }
  });
  if (cand.empty() || sum_exp <= 0.0) {
    return (stage == Stage::kMusic) ? eos_id_ : 0;
  }

  const auto cmp = [](const auto& a, const auto& b) {
    if (a.first != b.first)
      return a.first > b.first;
    return a.second < b.second;
  };
  const std::size_t limit =
      (cfg.top_k > 0) ? std::min<std::size_t>(
                            static_cast<std::size_t>(cfg.top_k), cand.size())
                      : cand.size();
  if (limit < cand.size()) {
    std::partial_sort(cand.begin(),
                      cand.begin() + static_cast<std::ptrdiff_t>(limit),
                      cand.end(), cmp);
  } else {
    std::sort(cand.begin(), cand.end(), cmp);
  }

  const double inv_sum = 1.0 / sum_exp;
  double cum_before = 0.0;
  std::vector<double> kept_w;
  kept_w.reserve(limit);
  double kept_sum = 0.0;
  for (std::size_t k = 0; k < limit; ++k) {
    const double p = static_cast<double>(cand[k].first) * inv_sum;
    if (cfg.top_p < 1.0f && k > 0 && cum_before >= cfg.top_p)
      break;
    cum_before += p;
    kept_w.push_back(p);
    kept_sum += p;
  }

  std::mt19937_64 gen(*rng_state);
  std::uniform_real_distribution<double> dist(0.0, kept_sum);
  const double draw = dist(gen);
  *rng_state = gen();
  double acc = 0.0;
  for (std::size_t k = 0; k < kept_w.size(); ++k) {
    acc += kept_w[k];
    if (draw <= acc || k + 1 == kept_w.size())
      return cand[k].second;
  }
  return cand.front().second;
}

bool Qwen35LoopLm::RunStage(Stage stage,
                            const std::vector<std::int32_t>& prefix_ids,
                            std::vector<std::int32_t>* gen_ids, int limit,
                            const StageSamplingConfig& sampling,
                            std::uint64_t seed, int min_music_tokens,
                            std::string* stop_reason, std::int32_t* stop_token,
                            const std::function<bool()>& is_cancelled,
                            const LmProgressCallback& on_progress,
                            std::string* error) {
  std::vector<std::int32_t> full_prefix = prefix_ids;
  full_prefix.insert(full_prefix.end(), gen_ids->begin(), gen_ids->end());
  const int remaining =
      std::min(limit - static_cast<int>(gen_ids->size()),
               kRuntimeMaxCacheCtx - static_cast<int>(full_prefix.size()));
  if (remaining <= 0) {
    *stop_reason = "length";
    *stop_token = -1;
    return true;
  }

  const char* stage_name = (stage == Stage::kPlan)
                               ? "plan"
                               : ((stage == Stage::kAbc) ? "abc" : "music");
  if (on_progress)
    on_progress(stage_name, static_cast<int>(gen_ids->size()), limit, 0.0);

  StageLogitsSlice logits_slice;
  const auto t_prefill0 = std::chrono::steady_clock::now();
  if (!PrefillAndStageLogits(full_prefix, stage, &logits_slice, error,
                             is_cancelled))
    return false;
  const auto t_prefill1 = std::chrono::steady_clock::now();
  {
    const auto prefill_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_prefill1 -
                                                              t_prefill0)
            .count();
    std::fprintf(stderr,
                 "[ace-music-v1-flash] lm stage=%s prefill=%zu (%lld ms) "
                 "budget=%d\n",
                 stage_name, full_prefix.size(), prefill_ms, limit);
    std::fflush(stderr);
  }

  std::uint64_t rng = seed;
  int same_run = 0;
  std::int32_t prev_tok = -1;
  std::string abc_tail;
  if (stage == Stage::kAbc && !gen_ids->empty()) {
    abc_tail = tokenizer_.Decode(*gen_ids);
    if (abc_tail.size() > 32)
      abc_tail.erase(0, abc_tail.size() - 32);
  }
  auto last_log = t_prefill1;
  auto last_cb = t_prefill1;
  std::vector<std::int32_t> single_tok(1);

  for (int step = 0; step < remaining; ++step) {
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    const std::int32_t tok = SampleTokenFromSlice(
        logits_slice, stage, sampling, *gen_ids, min_music_tokens, &rng);
    gen_ids->push_back(tok);

    const char* next_reason = nullptr;
    const char* stop_tag = "";
    if (stage == Stage::kMusic) {
      if (tok == prev_tok) {
        ++same_run;
      } else {
        prev_tok = tok;
        same_run = 1;
      }
      if (tok == eos_id_ || tok == im_end_id_) {
        next_reason = "stop";
        stop_tag = " [eos]";
      } else if (sampling.penalty > 1.0f && sampling.window > 0 &&
                 same_run >= 16) {
        // RepeatGuard (limit = 16 for penalized music stage).
        next_reason = "repeat_guard";
        stop_tag = " [repeat_guard]";
      }
    } else if (stage == Stage::kPlan) {
      if (tok == think_end_id_ || tok == eos_id_ || tok == im_end_id_) {
        next_reason = "stop";
        stop_tag = " [stop]";
      }
    } else {
      if (tok == eos_id_ || tok == im_end_id_) {
        next_reason = "stop";
        stop_tag = " [stop]";
      } else {
        single_tok[0] = tok;
        abc_tail.append(tokenizer_.Decode(single_tok));
        if (abc_tail.find("</abc>") != std::string::npos) {
          next_reason = "abc_tag";
          stop_tag = " [</abc>]";
        } else if (abc_tail.size() > 32) {
          abc_tail.erase(0, abc_tail.size() - 32);
        }
      }
    }

    const bool stopping = (next_reason != nullptr);
    const auto now = std::chrono::steady_clock::now();
    const double cb_gap = std::chrono::duration<double>(now - last_cb).count();
    const double log_gap =
        std::chrono::duration<double>(now - last_log).count();
    if (stopping || step + 1 == remaining || cb_gap >= 0.5 || log_gap >= 5.0) {
      const double elapsed_s = std::max(
          1e-3, std::chrono::duration<double>(now - t_prefill1).count());
      const double rate = static_cast<double>(step + 1) / elapsed_s;
      if (on_progress && (stopping || step + 1 == remaining || cb_gap >= 0.5)) {
        on_progress(stage_name, static_cast<int>(gen_ids->size()), limit, rate);
        last_cb = now;
      }
      if (stopping || step + 1 == remaining || log_gap >= 5.0) {
        const double pct =
            (limit > 0) ? (100.0 * static_cast<double>(gen_ids->size()) / limit)
                        : 100.0;
        const int rem_tok =
            std::max(0, limit - static_cast<int>(gen_ids->size()));
        const double eta = (!stopping && rate > 0.1) ? (rem_tok / rate) : 0.0;
        if (stage == Stage::kMusic) {
          std::fprintf(
              stderr,
              "[ace-music-v1-flash] lm stage=music %zu/%d (%.0f%% %.1fs/%.1fs) "
              "%.1f tok/s eta=%.0fs%s\n",
              gen_ids->size(), limit, pct,
              static_cast<double>(gen_ids->size()) / 25.0,
              static_cast<double>(limit) / 25.0, rate, eta, stop_tag);
        } else {
          std::fprintf(stderr,
                       "[ace-music-v1-flash] lm stage=%s %zu/%d (%.0f%%) "
                       "%.1f tok/s%s\n",
                       stage_name, gen_ids->size(), limit, pct, rate, stop_tag);
        }
        std::fflush(stderr);
        last_log = now;
      }
    }

    if (stopping) {
      *stop_reason = next_reason;
      *stop_token = tok;
      return true;
    }

    if (step + 1 < remaining) {
      if (!StepStageLogits(tok, stage, &logits_slice, error))
        return false;
    }
  }
  *stop_reason = "length";
  *stop_token = -1;
  return true;
}

bool Qwen35LoopLm::Generate(const LmRequest& req, LmResult* result,
                            std::string* error,
                            const std::function<bool()>& is_cancelled,
                            const LmProgressCallback& on_progress) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "Qwen35LoopLm not loaded";
    return false;
  }
  result->metadata = LmPlanMetadata{};
  result->resolved_plan.clear();
  result->abc_score.clear();
  result->music_tokens.clear();

  const std::string user_prompt = PrepareUserPrompt(req.caption, req.lyrics);
  const StageSamplingConfig plan_sampling{1.0f, 30, 0.9f, 1.0f, 0};
  const StageSamplingConfig abc_sampling{0.7f, 30, 0.9f, 1.005f, 100};
  const StageSamplingConfig music_sampling{1.0f, 100, 0.95f, 1.2f, 50};

  LmPlanMetadata meta;
  std::string resolved_plan;
  bool active_abc = req.use_abc;
  std::vector<std::int32_t> music_prefix;
  std::vector<std::int32_t> music_ids;
  int min_music_tokens = 0;

  if (req.continuation.has_value()) {
    const LmContinuationInput& cont = *req.continuation;
    meta = cont.metadata;
    const std::string req_cap = TrimStr(req.caption);
    if (!req_cap.empty())
      meta.caption = req_cap;
    if (req.bpm.has_value()) {
      meta.bpm = *req.bpm;
      meta.has_bpm = true;
    }
    if (req.keyscale.has_value() && !req.keyscale->empty())
      meta.keyscale = *req.keyscale;
    if (req.timesignature.has_value() && !req.timesignature->empty())
      meta.timesignature = *req.timesignature;
    if (req.language.has_value() && !req.language->empty())
      meta.language = *req.language;

    if (req.duration_seconds.has_value()) {
      meta.duration_seconds = std::clamp(*req.duration_seconds, 5.0f, 600.0f);
    } else {
      meta.duration_seconds = std::clamp(meta.duration_seconds, 30.0f, 600.0f);
    }

    resolved_plan = cont.resolved_plan;
    if (resolved_plan.empty()) {
      resolved_plan =
          "<think>\nbpm: " + std::to_string(meta.bpm) +
          "\ncaption: " + meta.caption + "\nduration: " +
          std::to_string(static_cast<int>(std::round(meta.duration_seconds))) +
          "\n</think>";
    } else {
      resolved_plan = RewritePlanField(
          resolved_plan, "duration",
          std::to_string(static_cast<int>(std::round(meta.duration_seconds))));
      if (!meta.caption.empty()) {
        resolved_plan =
            RewritePlanField(resolved_plan, "caption", meta.caption);
      }
    }
    meta.raw_plan = resolved_plan;
    result->metadata = meta;
    result->resolved_plan = resolved_plan;

    active_abc = cont.use_abc && !cont.abc_score.empty();
    if (active_abc) {
      result->abc_score = cont.abc_score;
      if (!tokenizer_.Encode(BuildChatPrompt(user_prompt, true) +
                                 resolved_plan + "\n<abc>\n" + cont.abc_score +
                                 "\n\n",
                             &music_prefix, error)) {
        return false;
      }
    } else {
      if (!tokenizer_.Encode(
              BuildChatPrompt(user_prompt, false) + resolved_plan + "\n\n",
              &music_prefix, error)) {
        return false;
      }
    }

    music_ids.reserve(cont.prefix_music_tokens.size() + 1024);
    for (std::int32_t tok : cont.prefix_music_tokens) {
      if (tok < 0 || first_music_id_ + tok > last_music_id_) {
        if (error != nullptr)
          *error = "invalid music token in continuation prefix";
        return false;
      }
      music_ids.push_back(first_music_id_ + tok);
    }
    min_music_tokens =
        static_cast<int>(music_ids.size()) + std::max(0, cont.min_new_tokens);
    std::fprintf(stderr,
                 "[ace-music-v1-flash] lm stage=plan skipped (continuation "
                 "bpm=%d key=\"%s\" dur=%.1fs)\n",
                 meta.bpm, meta.keyscale.c_str(), meta.duration_seconds);
    std::fflush(stderr);
  } else {
    std::vector<std::int32_t> plan_prefix;
    if (!tokenizer_.Encode(BuildChatPrompt(user_prompt, active_abc),
                           &plan_prefix, error)) {
      return false;
    }

    std::fprintf(stderr, "[ace-music-v1-flash] lm stage=plan start...\n");
    std::fflush(stderr);
    const auto t_plan0 = std::chrono::steady_clock::now();

    // Stage 1: Plan with retry support and forced given overrides.
    std::string plan_text;
    bool plan_ok = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
      std::vector<std::int32_t> plan_ids;
      if (req.bpm.has_value()) {
        const std::string seed_prefix =
            "<think>\nbpm: " + std::to_string(*req.bpm) + "\n";
        if (!tokenizer_.Encode(seed_prefix, &plan_ids, error))
          return false;
      }
      std::string reason;
      std::int32_t stop_tok = -1;
      const std::uint64_t retry_seed =
          req.seed + static_cast<std::uint64_t>(attempt) * 1000003ULL;
      if (!RunStage(Stage::kPlan, plan_prefix, &plan_ids, 1024, plan_sampling,
                    retry_seed, 0, &reason, &stop_tok, is_cancelled,
                    on_progress, error)) {
        return false;
      }
      if (stop_tok == think_end_id_ &&
          (plan_ids.empty() || plan_ids.back() != think_end_id_)) {
        plan_ids.push_back(think_end_id_);
      }
      const std::string raw = tokenizer_.Decode(plan_ids);
      const auto end_pos = raw.find("</think>");
      if (end_pos == std::string::npos)
        continue;
      plan_text = raw.substr(0, end_pos + 8);
      meta = LmPlanMetadata{};
      meta.raw_plan = plan_text;
      if (ParsePlanYaml(plan_text, &meta)) {
        plan_ok = true;
        break;
      }
    }
    if (!plan_ok) {
      // Fallback safe metadata if 5 planning attempts failed to close </think>.
      meta.caption = TrimStr(req.caption);
      meta.duration_seconds = req.duration_seconds.value_or(30.0f);
      plan_text = "<think>\nbpm: " + std::to_string(req.bpm.value_or(120)) +
                  "\ncaption: " + meta.caption + "\nduration: " +
                  std::to_string(static_cast<int>(meta.duration_seconds)) +
                  "\n</think>";
    }

    if (req.bpm.has_value()) {
      meta.bpm = *req.bpm;
      meta.has_bpm = true;
    }
    if (req.keyscale.has_value() && !req.keyscale->empty())
      meta.keyscale = *req.keyscale;
    if (req.timesignature.has_value() && !req.timesignature->empty())
      meta.timesignature = *req.timesignature;
    if (req.language.has_value() && !req.language->empty())
      meta.language = *req.language;
    if (meta.caption.empty())
      meta.caption = TrimStr(req.caption);

    if (req.duration_seconds.has_value()) {
      meta.duration_seconds = std::clamp(*req.duration_seconds, 5.0f, 600.0f);
    } else {
      meta.duration_seconds = std::clamp(meta.duration_seconds, 30.0f, 600.0f);
    }
    result->metadata = meta;

    // Rebuild canonical plan block cleanly with resolved metadata so ABC &
    // Music see exact duration/bpm.
    resolved_plan = RewritePlanField(
        plan_text, "duration",
        std::to_string(static_cast<int>(std::round(meta.duration_seconds))));
    result->resolved_plan = resolved_plan;

    const auto t_plan1 = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "[ace-music-v1-flash] lm stage=plan done (%lld ms) bpm=%d "
        "key=\"%s\" ts=\"%s\" lang=\"%s\" target_dur=%.1fs\n",
        std::chrono::duration_cast<std::chrono::milliseconds>(t_plan1 - t_plan0)
            .count(),
        meta.bpm, meta.keyscale.c_str(), meta.timesignature.c_str(),
        meta.language.c_str(), meta.duration_seconds);
    std::fflush(stderr);

    // Stage 2: Optional ABC score.
    if (active_abc) {
      std::fprintf(stderr, "[ace-music-v1-flash] lm stage=abc start...\n");
      std::fflush(stderr);
      const auto t_abc0 = std::chrono::steady_clock::now();
      std::vector<std::int32_t> abc_prefix;
      if (!tokenizer_.Encode(
              BuildChatPrompt(user_prompt, true) + resolved_plan + "\n<abc>\n",
              &abc_prefix, error)) {
        return false;
      }
      std::vector<std::int32_t> abc_ids;
      std::string reason;
      std::int32_t stop_tok = -1;
      if (!RunStage(Stage::kAbc, abc_prefix, &abc_ids, 2048, abc_sampling,
                    req.seed, 0, &reason, &stop_tok, is_cancelled, on_progress,
                    error)) {
        return false;
      }
      std::string abc_raw = tokenizer_.Decode(abc_ids);
      const auto close_tag = abc_raw.find("</abc>");
      if (close_tag != std::string::npos) {
        abc_raw = abc_raw.substr(0, close_tag + 6);
      } else {
        std::string complete_bar;
        if (HasCompleteAbcBar(abc_raw, &complete_bar)) {
          abc_raw = complete_bar + "\n</abc>";
        } else {
          active_abc = false;
        }
      }
      const auto t_abc1 = std::chrono::steady_clock::now();
      std::fprintf(
          stderr,
          "[ace-music-v1-flash] lm stage=abc done (%lld ms) tokens=%zu "
          "bars_ok=%s\n",
          std::chrono::duration_cast<std::chrono::milliseconds>(t_abc1 - t_abc0)
              .count(),
          abc_ids.size(), active_abc ? "true" : "false");
      std::fflush(stderr);
      if (active_abc) {
        result->abc_score = abc_raw;
        if (!tokenizer_.Encode(BuildChatPrompt(user_prompt, true) +
                                   resolved_plan + "\n<abc>\n" + abc_raw +
                                   "\n\n",
                               &music_prefix, error)) {
          return false;
        }
      }
    }
    if (!active_abc) {
      if (!tokenizer_.Encode(
              BuildChatPrompt(user_prompt, false) + resolved_plan + "\n\n",
              &music_prefix, error)) {
        return false;
      }
    }
  }

  // Stage 3: 25 Hz audio semantic tokens with RepeatGuard recoveries.
  const std::size_t prefix_floor = music_ids.size();
  const int music_budget = std::max<int>(
      static_cast<int>(prefix_floor) + 2,
      static_cast<int>(std::floor(meta.duration_seconds * 25.0f)));
  min_music_tokens = std::min(min_music_tokens, std::max(0, music_budget - 1));
  for (int rec = 0; rec <= 3; ++rec) {
    std::string reason;
    std::int32_t stop_tok = -1;
    if (!RunStage(Stage::kMusic, music_prefix, &music_ids, music_budget,
                  music_sampling,
                  req.seed + 1ULL + static_cast<std::uint64_t>(rec),
                  min_music_tokens, &reason, &stop_tok, is_cancelled,
                  on_progress, error)) {
      return false;
    }
    if (reason != "repeat_guard")
      break;
    // Rewind the trailing 16 repeated tokens before retrying without crossing
    // below the retained continuation prefix.
    const std::size_t rewind_to = (music_ids.size() >= prefix_floor + 16)
                                      ? (music_ids.size() - 16)
                                      : prefix_floor;
    std::fprintf(stderr,
                 "[ace-music-v1-flash] lm repeat_guard rewind %zu -> %zu "
                 "(attempt %d/3)\n",
                 music_ids.size(), rewind_to, rec + 1);
    std::fflush(stderr);
    music_ids.resize(rewind_to);
  }

  for (std::int32_t id : music_ids) {
    if (id >= first_music_id_ && id <= last_music_id_) {
      result->music_tokens.push_back(id - first_music_id_);
    }
  }
  if (result->music_tokens.empty()) {
    if (error != nullptr)
      *error = "LM emitted zero valid music semantic tokens";
    return false;
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
