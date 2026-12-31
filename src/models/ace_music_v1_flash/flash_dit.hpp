#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "config.hpp"
#include "hip_gemm.hpp"
#include "qwen35_tower.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

namespace gufo::models::ace_music_v1_flash {

struct DitCondition {
  std::string caption;
  std::string lyrics;
  float duration_seconds = 30.0f;
  int bpm = 0;  // <= 0 => "N/A"
  std::string keyscale;
  std::string timesignature;
  std::string vocal_language;
};

using DitProgressCallback =
    std::function<void(int win_done, int total_wins, int step_done,
                       int total_steps)>;

/// Flash DiT (dual causal Qwen3.5 1B text encoders + 24-layer bidirectional
/// flow tower + refiner).
class FlashDit {
public:
  bool Load(const std::string& dit_dir, const DitConfig& cfg,
            std::string* error = nullptr);

  /// Tokenizes raw formatted texts directly (for exact parity testing).
  bool EncodeConditionIds(const std::vector<std::int32_t>& prompt_ids,
                          const std::vector<std::int32_t>& lyric_ids,
                          DeviceBuffer<std::uint16_t>* prompt_h_out,
                          DeviceBuffer<std::uint16_t>* lyric_h_out,
                          std::string* error = nullptr);

  /// Formats Condition -> runs prompt & lyrics causal towers.
  bool EncodeCondition(const DitCondition& cond,
                       DeviceBuffer<std::uint16_t>* prompt_h_out,
                       int* prompt_len,
                       DeviceBuffer<std::uint16_t>* lyric_h_out, int* lyric_len,
                       std::string* error = nullptr);

  /// Evaluates single velocity step v(value[frames, 128], time) for parity &
  /// sampling.
  bool PredictVelocitySingleWindow(
      const float* value_f32, const float* noise_f32_or_null,
      const float* ref_f32_or_null, int locked, int valid_frames,
      int padded_frames, float time_val, const std::int32_t* codes,
      const DeviceBuffer<std::uint16_t>& prompt_h, int prompt_len,
      const DeviceBuffer<std::uint16_t>& lyric_h, int lyric_len,
      std::vector<float>* vel_f32_out, std::string* error = nullptr);

  /// Generates complete [total_frames, 128] latent in F32 using midpoint ODE
  /// sampler and sliding windows (WINDOW_FRAMES=768, CONTEXT=256, HOP=512,
  /// redo=16).
  bool GenerateLatents(const std::vector<std::int32_t>& music_tokens,
                       const DitCondition& cond, std::uint64_t seed, int steps,
                       std::vector<float>* latents_out,
                       std::string* error = nullptr,
                       const std::function<bool()>& is_cancelled = {},
                       const float* prefix_latents = nullptr,
                       int prefix_frames = 0, bool redo_boundary = false,
                       const DitProgressCallback& on_progress = {});

  bool IsLoaded() const noexcept { return loaded_; }

private:
  struct PreparedWindow {
    DeviceBuffer<std::uint16_t> prefix_h;  // [P + L + 1, H]
    DeviceBuffer<std::uint16_t>
        static_bias;  // [padded, H] (proj_in_static + bias + music_h)
    DeviceBuffer<float> source_f32;  // [padded, 128]
    int prefix_len = 0;
    int valid_frames = 0;
    int padded_frames = 0;
  };

  bool UploadBf16(const SafetensorsFile& sf, const std::string& name,
                  DeviceBuffer<std::uint16_t>* dst, std::string* error);

  bool PrepareWindow(const std::int32_t* codes, int valid_frames,
                     int padded_frames,
                     const DeviceBuffer<std::uint16_t>& prompt_h,
                     int prompt_len, const DeviceBuffer<std::uint16_t>& lyric_h,
                     int lyric_len, PreparedWindow* win, std::string* error);

  bool RunPreparedStep(const PreparedWindow& win, const float* d_value_f32,
                       const float* d_x0, const float* d_eps,
                       const float* d_ref, const float* d_noise, int locked,
                       float t_val, bool use_x0_eps_mix, float* d_vel_f32_out,
                       std::string* error);

  DitConfig cfg_;
  FlashTokenizer tokenizer_;
  Qwen35Tower prompt_enc_;
  Qwen35Tower lyrics_enc_;
  Qwen35Tower backbone_;
  bool loaded_ = false;

  std::vector<float> silence_host_f32_;  // [10000, 128]
  int silence_len_ = 0;
  int time_embed_rows_ = 4096;
  std::vector<float> t_freqs_;  // [128]

  DeviceBuffer<std::uint16_t> target_proj_w_, target_proj_b_;
  DeviceBuffer<std::uint16_t> src_proj_w_, src_proj_b_;
  DeviceBuffer<std::uint16_t> proj_in_target_w_, proj_in_static_w_, proj_in_b_;
  DeviceBuffer<std::uint16_t> proj_out_w_t_, proj_out_b_;
  DeviceBuffer<std::uint16_t> prompt_proj_w_, prompt_proj_b_;
  DeviceBuffer<std::uint16_t> lyric_proj_w_, lyric_proj_b_;
  DeviceBuffer<std::uint16_t> flow_head_w_, flow_head_b_;
  DeviceBuffer<std::uint16_t> t_mlp0_w_, t_mlp0_b_;
  DeviceBuffer<std::uint16_t> t_mlp2_w_, t_mlp2_b_;
  DeviceBuffer<std::uint16_t> mask_embed_table_;
  DeviceBuffer<std::uint16_t> time_embed_table_;
  DeviceBuffer<std::uint16_t> music_token_embed_table_;
  DeviceBuffer<std::uint16_t> music_token_proj_w_;
  DeviceBuffer<std::uint16_t> null_token_;

  // Reusable GPU workspaces
  DeviceBuffer<std::int32_t> ws_codes_;
  DeviceBuffer<std::uint16_t> ws_src_bf16_, ws_src_proj_, ws_static_tail_,
      ws_music_emb_, ws_music_h_;
  DeviceBuffer<std::uint16_t> ws_p_proj_, ws_l_proj_;
  DeviceBuffer<std::uint16_t> ws_val_bf16_, ws_target_h_, ws_packed_,
      ws_depatched_;
  DeviceBuffer<std::uint16_t> ws_t_freq_, ws_t_mid_, ws_t_out_;
  DeviceBuffer<float> ws_value_f32_, ws_x0_, ws_eps_, ws_ref_, ws_noise_,
      ws_state_, ws_v1_, ws_v2_;
};

/// Generates deterministic Threefry2x32-20 latent noise [frames, 128] matching
/// MLX/PyTorch.
std::vector<float> GenerateThreefryNoise(int frames, std::uint64_t seed);

}  // namespace gufo::models::ace_music_v1_flash
