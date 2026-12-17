#include "../config.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "../tokenizer.hpp"

namespace {

namespace fs = std::filesystem;

void WriteTextFile(const fs::path& path, const std::string& content) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out << content;
}

}  // namespace

int main() {
  const fs::path tmp_root =
      fs::temp_directory_path() / "gufo_ace_music_v1_flash_config_test";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);

  WriteTextFile(tmp_root / "lm" / "config.json", R"({
    "text_config": {
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 24,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "vocab_size": 280845,
      "eos_token_id": 248044
    }
  })");
  WriteTextFile(tmp_root / "lm" / "loop" / "config.json", R"({
    "layout": [8, 8, 8],
    "depth": 2,
    "injection": "orthoinj",
    "ortho_eps": 1e-6
  })");
  WriteTextFile(tmp_root / "lm" / "loop" / "weights.safetensors", "{}");
  WriteTextFile(tmp_root / "dit" / "config.json", R"({
    "patch_size": 1,
    "tower": {
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 24,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 256
    },
    "text_tower": {
      "hidden_size": 1024,
      "intermediate_size": 3584,
      "num_hidden_layers": 24,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "vocab_size": 248320
    },
    "sampler": {
      "shift": 1.0,
      "cfg_scale": 1.0
    }
  })");
  WriteTextFile(tmp_root / "dit" / "weights.safetensors", "{}");
  WriteTextFile(tmp_root / "decoder" / "config.json", R"({
    "width": 128,
    "latent_channels": 128,
    "fft_size": 4096,
    "hop_size": 480,
    "samples_per_latent": 1920,
    "chunk_frames": 128,
    "chunk_overlap": 32
  })");
  WriteTextFile(tmp_root / "decoder" / "weights.safetensors", "{}");

  const bool looks = gufo::models::ace_music_v1_flash::LooksLikeAceMusicV1Flash(
      tmp_root.string());
  const auto cfg = gufo::models::ace_music_v1_flash::LoadModelConfigFromPath(
      tmp_root.string());
  fs::remove_all(tmp_root, ec);

  if (!looks || !cfg.has_value() ||
      !gufo::models::ace_music_v1_flash::IsSupportedModelConfig(*cfg)) {
    std::cerr << "Failed loading synthetic ACE-Music-V1-Flash fixture\n";
    return 1;
  }
  if (cfg->dit.tower.layer_types.size() != 24 ||
      cfg->dit.tower.layer_types[3] != "full_attention" ||
      cfg->dit.tower.layer_types[0] != "linear_attention" ||
      cfg->decoder.sample_rate != 48000 || cfg->loop.depth != 2) {
    std::cerr << "Unexpected parsed ACE-Music-V1-Flash fields\n";
    return 1;
  }
  std::cout << "ace_music_v1_flash_config_test PASS\n";
  return 0;
}
