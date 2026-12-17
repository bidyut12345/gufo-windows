#pragma once

#include <optional>
#include <string>
#include <vector>

namespace gufo::models::ace_music_v1_flash {

struct Qwen35TowerConfig {
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int num_hidden_layers = 24;
  int num_attention_heads = 8;
  int num_key_value_heads = 2;
  int head_dim = 256;
  int vocab_size = 280845;
  int max_position_embeddings = 32768;
  int linear_conv_kernel_dim = 4;
  int linear_num_key_heads = 16;
  int linear_num_value_heads = 16;
  int linear_key_head_dim = 128;
  int linear_value_head_dim = 128;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000000.0f;
  float partial_rotary_factor = 0.25f;
  bool attn_output_gate = true;
  bool tie_word_embeddings = true;
  int eos_token_id = 248044;
  std::vector<std::string> layer_types;
};

struct LoopConfig {
  std::vector<int> layout;  // Expected [8, 8, 8] -> prefix=8, core=8, suffix=8.
  int depth = 2;
  std::string injection = "orthoinj";
  double ortho_eps = 1e-6;
};

struct DitConfig {
  int patch_size = 1;
  Qwen35TowerConfig tower;
  Qwen35TowerConfig text_tower;
  int default_steps = 16;
  float cfg_scale = 1.0f;
  float shift = 1.0f;
  std::string sampler = "midpoint";
};

struct DecoderConfig {
  int width = 128;
  int latent_channels = 128;
  int fft_size = 4096;
  int hop_size = 480;
  int samples_per_latent = 1920;
  int sample_rate = 48000;
  int chunk_frames = 128;
  int chunk_overlap = 32;
};

struct ModelConfig {
  Qwen35TowerConfig lm;
  LoopConfig loop;
  DitConfig dit;
  DecoderConfig decoder;
  std::string lm_dir;
  std::string dit_dir;
  std::string decoder_dir;
};

/// Returns true when model_root matches ACE-Music V1 Flash directory layout.
bool LooksLikeAceMusicV1Flash(const std::string& model_root);

/// Parses lm/dit/decoder JSON configs under model_root.
std::optional<ModelConfig> LoadModelConfigFromPath(
    const std::string& model_root);

/// Validates dimensional and architectural constraints of a parsed ModelConfig.
bool IsSupportedModelConfig(const ModelConfig& config);

}  // namespace gufo::models::ace_music_v1_flash
