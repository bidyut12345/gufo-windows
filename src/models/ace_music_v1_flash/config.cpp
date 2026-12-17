#include "config.hpp"

#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <string>

namespace gufo::models::ace_music_v1_flash {
namespace {

namespace fs = std::filesystem;
namespace json = gufo::json;

bool ReadJsonFile(const fs::path& path, json::Value* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::string content((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
  if (content.empty())
    return false;
  try {
    *out = json::parse(content);
    return out->is_object();
  } catch (...) {
    return false;
  }
}

void PopulateDefaultLayerTypes(Qwen35TowerConfig* cfg, int interval) {
  cfg->layer_types.clear();
  cfg->layer_types.reserve(cfg->num_hidden_layers);
  const int eff_interval = interval > 0 ? interval : 4;
  for (int i = 0; i < cfg->num_hidden_layers; ++i) {
    cfg->layer_types.push_back(
        (i + 1) % eff_interval == 0 ? "full_attention" : "linear_attention");
  }
}

void ParseQwen35TowerConfig(const json::Value& obj, Qwen35TowerConfig* cfg) {
  if (const auto* v = obj.find("hidden_size"))
    cfg->hidden_size = static_cast<int>(v->as_double(cfg->hidden_size));
  if (const auto* v = obj.find("intermediate_size"))
    cfg->intermediate_size =
        static_cast<int>(v->as_double(cfg->intermediate_size));
  if (const auto* v = obj.find("num_hidden_layers"))
    cfg->num_hidden_layers =
        static_cast<int>(v->as_double(cfg->num_hidden_layers));
  if (const auto* v = obj.find("num_attention_heads"))
    cfg->num_attention_heads =
        static_cast<int>(v->as_double(cfg->num_attention_heads));
  if (const auto* v = obj.find("num_key_value_heads"))
    cfg->num_key_value_heads =
        static_cast<int>(v->as_double(cfg->num_key_value_heads));
  if (const auto* v = obj.find("head_dim"))
    cfg->head_dim = static_cast<int>(v->as_double(cfg->head_dim));
  if (const auto* v = obj.find("vocab_size"))
    cfg->vocab_size = static_cast<int>(v->as_double(cfg->vocab_size));
  if (const auto* v = obj.find("max_position_embeddings"))
    cfg->max_position_embeddings =
        static_cast<int>(v->as_double(cfg->max_position_embeddings));
  if (const auto* v = obj.find("linear_conv_kernel_dim"))
    cfg->linear_conv_kernel_dim =
        static_cast<int>(v->as_double(cfg->linear_conv_kernel_dim));
  if (const auto* v = obj.find("linear_num_key_heads"))
    cfg->linear_num_key_heads =
        static_cast<int>(v->as_double(cfg->linear_num_key_heads));
  if (const auto* v = obj.find("linear_num_value_heads"))
    cfg->linear_num_value_heads =
        static_cast<int>(v->as_double(cfg->linear_num_value_heads));
  if (const auto* v = obj.find("linear_key_head_dim"))
    cfg->linear_key_head_dim =
        static_cast<int>(v->as_double(cfg->linear_key_head_dim));
  if (const auto* v = obj.find("linear_value_head_dim"))
    cfg->linear_value_head_dim =
        static_cast<int>(v->as_double(cfg->linear_value_head_dim));
  if (const auto* v = obj.find("rms_norm_eps"))
    cfg->rms_norm_eps = static_cast<float>(v->as_double(cfg->rms_norm_eps));
  if (const auto* v = obj.find("attn_output_gate"))
    cfg->attn_output_gate = v->as_bool(cfg->attn_output_gate);
  if (const auto* v = obj.find("tie_word_embeddings"))
    cfg->tie_word_embeddings = v->as_bool(cfg->tie_word_embeddings);
  if (const auto* v = obj.find("eos_token_id"))
    cfg->eos_token_id = static_cast<int>(v->as_double(cfg->eos_token_id));

  if (const auto* rp = obj.find("rope_parameters"); rp && rp->is_object()) {
    if (const auto* rt = rp->find("rope_theta"))
      cfg->rope_theta = static_cast<float>(rt->as_double(cfg->rope_theta));
    if (const auto* pr = rp->find("partial_rotary_factor"))
      cfg->partial_rotary_factor =
          static_cast<float>(pr->as_double(cfg->partial_rotary_factor));
  }

  int interval = 4;
  if (const auto* v = obj.find("full_attention_interval"))
    interval = static_cast<int>(v->as_double(4));

  cfg->layer_types.clear();
  if (const auto* lt = obj.find("layer_types"); lt && lt->is_array()) {
    for (const auto& item : lt->items()) {
      if (item.is_string())
        cfg->layer_types.push_back(item.str());
    }
  }
  if (static_cast<int>(cfg->layer_types.size()) != cfg->num_hidden_layers) {
    PopulateDefaultLayerTypes(cfg, interval);
  }
}

}  // namespace

bool LooksLikeAceMusicV1Flash(const std::string& model_root) {
  const fs::path root(model_root);
  if (!fs::is_directory(root))
    return false;
  return fs::is_regular_file(root / "lm" / "loop" / "config.json") &&
         fs::is_regular_file(root / "lm" / "loop" / "weights.safetensors") &&
         fs::is_regular_file(root / "lm" / "config.json") &&
         fs::is_regular_file(root / "dit" / "config.json") &&
         fs::is_regular_file(root / "dit" / "weights.safetensors") &&
         fs::is_regular_file(root / "decoder" / "config.json") &&
         fs::is_regular_file(root / "decoder" / "weights.safetensors");
}

std::optional<ModelConfig> LoadModelConfigFromPath(
    const std::string& model_root) {
  const fs::path root(model_root);
  if (!LooksLikeAceMusicV1Flash(model_root))
    return std::nullopt;

  json::Value lm_json;
  json::Value loop_json;
  json::Value dit_json;
  json::Value dec_json;
  if (!ReadJsonFile(root / "lm" / "config.json", &lm_json) ||
      !ReadJsonFile(root / "lm" / "loop" / "config.json", &loop_json) ||
      !ReadJsonFile(root / "dit" / "config.json", &dit_json) ||
      !ReadJsonFile(root / "decoder" / "config.json", &dec_json)) {
    return std::nullopt;
  }

  ModelConfig cfg;
  cfg.lm_dir = (root / "lm").string();
  cfg.dit_dir = (root / "dit").string();
  cfg.decoder_dir = (root / "decoder").string();

  const json::Value* lm_text = lm_json.find("text_config");
  if (lm_text && lm_text->is_object()) {
    ParseQwen35TowerConfig(*lm_text, &cfg.lm);
  } else {
    ParseQwen35TowerConfig(lm_json, &cfg.lm);
  }
  if (const auto* eos = lm_json.find("eos_token_id")) {
    cfg.lm.eos_token_id = static_cast<int>(eos->as_double(cfg.lm.eos_token_id));
  }

  if (const auto* lay = loop_json.find("layout"); lay && lay->is_array()) {
    for (const auto& item : lay->items()) {
      cfg.loop.layout.push_back(static_cast<int>(item.as_double(0)));
    }
  }
  if (const auto* dep = loop_json.find("depth")) {
    cfg.loop.depth = static_cast<int>(dep->as_double(2));
  }
  cfg.loop.injection = loop_json.member_str("injection", "orthoinj");
  cfg.loop.ortho_eps = loop_json.member_double("ortho_eps", 1e-6);

  if (const auto* ps = dit_json.find("patch_size")) {
    cfg.dit.patch_size = static_cast<int>(ps->as_double(1));
  }
  if (const auto* tw = dit_json.find("tower"); tw && tw->is_object()) {
    ParseQwen35TowerConfig(*tw, &cfg.dit.tower);
  }
  if (const auto* tt = dit_json.find("text_tower"); tt && tt->is_object()) {
    ParseQwen35TowerConfig(*tt, &cfg.dit.text_tower);
  }
  if (const auto* sp = dit_json.find("sampler"); sp && sp->is_object()) {
    cfg.dit.cfg_scale = static_cast<float>(sp->member_double("cfg_scale", 1.0));
    cfg.dit.shift = static_cast<float>(sp->member_double("shift", 1.0));
  }

  if (const auto* w = dec_json.find("width"))
    cfg.decoder.width = static_cast<int>(w->as_double(128));
  if (const auto* lc = dec_json.find("latent_channels"))
    cfg.decoder.latent_channels = static_cast<int>(lc->as_double(128));
  if (const auto* fs_val = dec_json.find("fft_size"))
    cfg.decoder.fft_size = static_cast<int>(fs_val->as_double(4096));
  if (const auto* hs = dec_json.find("hop_size"))
    cfg.decoder.hop_size = static_cast<int>(hs->as_double(480));
  if (const auto* spl = dec_json.find("samples_per_latent"))
    cfg.decoder.samples_per_latent = static_cast<int>(spl->as_double(1920));
  if (const auto* cf = dec_json.find("chunk_frames"))
    cfg.decoder.chunk_frames = static_cast<int>(cf->as_double(128));
  if (const auto* co = dec_json.find("chunk_overlap"))
    cfg.decoder.chunk_overlap = static_cast<int>(co->as_double(32));

  return cfg;
}

bool IsSupportedModelConfig(const ModelConfig& cfg) {
  if (cfg.dit.patch_size != 1)
    return false;
  if (cfg.lm.num_hidden_layers != 24 || cfg.lm.hidden_size != 2048)
    return false;
  if (cfg.loop.layout.size() != 3 || cfg.loop.layout[0] != 8 ||
      cfg.loop.layout[1] != 8 || cfg.loop.layout[2] != 8 ||
      cfg.loop.depth < 1 || cfg.loop.depth > 3) {
    return false;
  }
  if (cfg.dit.tower.num_hidden_layers != 24 ||
      cfg.dit.tower.hidden_size != 2048 ||
      cfg.dit.text_tower.num_hidden_layers != 24 ||
      cfg.dit.text_tower.hidden_size != 1024) {
    return false;
  }
  if (cfg.decoder.width != 128 || cfg.decoder.latent_channels != 128 ||
      cfg.decoder.fft_size != 4096 || cfg.decoder.hop_size != 480 ||
      cfg.decoder.samples_per_latent != 1920) {
    return false;
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
