#include "src/models/nemochonk/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

constexpr std::uint32_t kExpertGatingSigmoid = 2;

class ReaderHelper {
public:
  explicit ReaderHelper(const core::GgufReader& reader) : reader_(reader) {}

  [[nodiscard]] bool ok() const { return why_.empty(); }
  [[nodiscard]] const std::string& why() const { return why_; }

  void Fail(std::string msg) {
    if (why_.empty())
      why_ = std::move(msg);
  }

  std::optional<std::uint32_t> Uint32(std::string_view key) {
    const auto v = reader_.GetMetadataUint32(key);
    if (!v)
      Fail(std::string(key) + " is missing");
    return v;
  }

  std::optional<float> Float32(std::string_view key) {
    const auto v = reader_.GetMetadataFloat32(key);
    if (!v)
      Fail(std::string(key) + " is missing");
    return v;
  }

  std::optional<bool> Bool(std::string_view key) {
    const auto v = reader_.GetMetadataBool(key);
    if (!v)
      Fail(std::string(key) + " is missing");
    return v;
  }

  std::vector<std::uint32_t> Uint32OrArray(std::string_view key,
                                           std::uint32_t n) {
    std::vector<std::uint32_t> out;
    if (const auto scalar = reader_.GetMetadataUint32(key)) {
      out.assign(n, *scalar);
      return out;
    }
    const auto* meta = reader_.FindMetadata(key);
    if (meta == nullptr) {
      Fail(std::string(key) + " is missing");
      return out;
    }
    if (const auto* uarr =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      if (uarr->size() < n) {
        Fail(std::string(key) + " has too few elements");
        return out;
      }
      out.reserve(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        if ((*uarr)[i] > std::numeric_limits<std::uint32_t>::max()) {
          Fail(std::string(key) + " element overflows uint32");
          return {};
        }
        out.push_back(static_cast<std::uint32_t>((*uarr)[i]));
      }
      return out;
    }
    if (const auto* sarr =
            std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      if (sarr->size() < n) {
        Fail(std::string(key) + " has too few elements");
        return out;
      }
      out.reserve(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        if ((*sarr)[i] < 0 ||
            (*sarr)[i] > std::numeric_limits<std::uint32_t>::max()) {
          Fail(std::string(key) + " element out of range");
          return {};
        }
        out.push_back(static_cast<std::uint32_t>((*sarr)[i]));
      }
      return out;
    }
    Fail(std::string(key) + " is neither an integer nor an integer array");
    return out;
  }

private:
  const core::GgufReader& reader_;
  std::string why_;
};

}  // namespace

bool ParseConfig(const core::GgufReader& reader, NemoChonkConfig* out,
                 std::string* why) {
  const auto fail = [&](std::string msg) {
    if (why != nullptr)
      *why = std::move(msg);
    return false;
  };
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "nemochonk") {
    return fail("general.architecture is not 'nemochonk'");
  }
  const auto nextn =
      reader.GetMetadataUint32("nemochonk.nextn_predict_layers").value_or(0);
  if (nextn > 0) {
    return fail("NemoChonk MTP draft GGUFs are not supported as main models");
  }

  NemoChonkConfig cfg;
  ReaderHelper h(reader);

  cfg.n_layer = h.Uint32("nemochonk.block_count").value_or(0);
  cfg.n_embd = h.Uint32("nemochonk.embedding_length").value_or(0);
  cfg.n_ctx_train = h.Uint32("nemochonk.context_length").value_or(0);
  cfg.n_head = h.Uint32("nemochonk.attention.head_count").value_or(0);
  cfg.head_dim_k = h.Uint32("nemochonk.attention.key_length").value_or(0);
  cfg.head_dim_v = h.Uint32("nemochonk.attention.value_length").value_or(0);
  cfg.rms_eps =
      h.Float32("nemochonk.attention.layer_norm_rms_epsilon").value_or(1e-5F);
  cfg.norm_eps =
      h.Float32("nemochonk.attention.layer_norm_epsilon").value_or(1e-6F);

  cfg.indexer_n_head =
      h.Uint32("nemochonk.attention.indexer.head_count").value_or(0);
  cfg.indexer_head_size =
      h.Uint32("nemochonk.attention.indexer.key_length").value_or(0);
  cfg.indexer_top_k = h.Uint32("nemochonk.attention.indexer.top_k").value_or(0);

  cfg.ssm_d_conv = h.Uint32("nemochonk.ssm.conv_kernel").value_or(0);
  cfg.ssm_n_group = h.Uint32("nemochonk.ssm.group_count").value_or(0);
  cfg.ssm_d_state = h.Uint32("nemochonk.ssm.state_size").value_or(0);
  cfg.ssm_dt_rank = h.Uint32("nemochonk.ssm.time_step_rank").value_or(0);
  cfg.ssm_d_inner = h.Uint32("nemochonk.ssm.inner_size").value_or(0);
  cfg.ssm_decay_min =
      reader.GetMetadataFloat32("nemochonk.ssm.decay_min").value_or(0.0F);
  cfg.hc_mult = h.Uint32("nemochonk.hyper_connection.count").value_or(0);

  cfg.n_expert = h.Uint32("nemochonk.expert_count").value_or(0);
  cfg.n_expert_shared = h.Uint32("nemochonk.expert_shared_count").value_or(0);
  cfg.moe_latent_size = h.Uint32("nemochonk.moe_latent_size").value_or(0);
  cfg.expert_weights_scale =
      h.Float32("nemochonk.expert_weights_scale").value_or(1.0F);
  cfg.expert_weights_norm =
      h.Bool("nemochonk.expert_weights_norm").value_or(false);
  cfg.expert_gating_func = h.Uint32("nemochonk.expert_gating_func").value_or(0);

  const auto bias_space = reader.GetMetadataString("nemochonk.router_bias_space");
  if (!bias_space) {
    return fail("nemochonk.router_bias_space is missing");
  }
  if (*bias_space != "score" && *bias_space != "logit") {
    return fail("unsupported nemochonk.router_bias_space '" +
                std::string(*bias_space) + "'");
  }
  cfg.router_bias_on_logits = (*bias_space == "logit");

  if (!h.ok()) {
    return fail(h.why());
  }
  if (cfg.n_layer == 0 || cfg.n_layer > 256) {
    return fail("invalid nemochonk.block_count");
  }

  // Vocabulary size from tokenizer tokens (or token_embd tensor dimensions).
  const auto* tok_meta = reader.FindMetadata("tokenizer.ggml.tokens");
  if (tok_meta != nullptr) {
    if (const auto* tokens =
            std::get_if<std::vector<std::string_view>>(&tok_meta->value)) {
      cfg.n_vocab = static_cast<std::uint32_t>(tokens->size());
    }
  }
  if (cfg.n_vocab == 0) {
    if (const auto* embd = reader.FindTensor("token_embd.weight");
        embd != nullptr && embd->dimensions.size() >= 2) {
      cfg.n_vocab = static_cast<std::uint32_t>(embd->dimensions[1]);
    }
  }
  if (cfg.n_vocab == 0) {
    return fail("cannot determine vocabulary size");
  }

  cfg.n_head_kv =
      h.Uint32OrArray("nemochonk.attention.head_count_kv", cfg.n_layer);
  cfg.n_ff = h.Uint32OrArray("nemochonk.feed_forward_length", cfg.n_layer);
  cfg.n_ff_exp =
      h.Uint32OrArray("nemochonk.expert_feed_forward_length", cfg.n_layer);
  cfg.n_expert_used =
      h.Uint32OrArray("nemochonk.expert_used_count", cfg.n_layer);
  if (!h.ok()) {
    return fail(h.why());
  }

  if (cfg.n_embd == 0 || cfg.n_embd % 256 != 0) {
    return fail("invalid nemochonk.embedding_length");
  }
  if (cfg.ssm_d_state != 128 || cfg.ssm_dt_rank != cfg.ssm_n_group ||
      cfg.ssm_n_group == 0 || cfg.ssm_n_group > 256 ||
      cfg.ssm_d_inner != 64 * cfg.ssm_n_group || cfg.ssm_d_conv != 4 ||
      cfg.hc_mult != 3 || cfg.expert_gating_func != kExpertGatingSigmoid ||
      cfg.n_expert_shared != 1 || cfg.indexer_top_k == 0) {
    return fail("unsupported NemoChonk architecture configuration");
  }
  if (cfg.n_head == 0 || cfg.head_dim_k == 0 ||
      cfg.head_dim_k != cfg.head_dim_v || cfg.indexer_n_head == 0 ||
      cfg.indexer_head_size == 0) {
    return fail("invalid NemoChonk attention/indexer dimensions");
  }

  cfg.is_recr.resize(cfg.n_layer, false);
  cfg.gdp_slot.assign(cfg.n_layer, -1);
  cfg.mqa_slot.assign(cfg.n_layer, -1);
  for (std::uint32_t i = 0; i < cfg.n_layer; ++i) {
    cfg.is_recr[i] = (cfg.n_head_kv[i] == 0);
    if (cfg.is_recr[i]) {
      cfg.gdp_slot[i] = static_cast<int>(cfg.n_gdp_layers++);
    } else {
      if (cfg.n_head_kv[i] != 1) {
        return fail("NemoChonk non-recurrent layer must have head_count_kv == 1");
      }
      cfg.mqa_slot[i] = static_cast<int>(cfg.n_mqa_layers++);
    }
    if (cfg.n_ff[i] > 0 && cfg.n_ff_exp[i] > 0) {
      return fail("layer cannot have both dense and MoE FFN");
    }
    if (cfg.n_ff_exp[i] > 0) {
      if (cfg.n_expert == 0 || cfg.n_expert_used[i] == 0 ||
          cfg.n_expert_used[i] > cfg.n_expert || cfg.moe_latent_size == 0) {
        return fail("invalid NemoChonk MoE dimensions");
      }
    }
  }

  *out = std::move(cfg);
  return true;
}

bool ParseMtpConfig(const core::GgufReader& reader,
                    const NemoChonkConfig& main_cfg, NemoChonkMtpConfig* out,
                    std::string* why) {
  const auto fail = [&](std::string msg) {
    if (why != nullptr)
      *why = std::move(msg);
    return false;
  };
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "nemochonk") {
    return fail("MTP GGUF general.architecture is not 'nemochonk'");
  }
  const auto nextn =
      reader.GetMetadataUint32("nemochonk.nextn_predict_layers").value_or(0);
  if (nextn != 1) {
    return fail("NemoChonk MTP GGUF requires nemochonk.nextn_predict_layers == 1");
  }

  ReaderHelper h(reader);
  const auto block_count = h.Uint32("nemochonk.block_count").value_or(0);
  const auto n_embd = h.Uint32("nemochonk.embedding_length").value_or(0);
  const auto n_head = h.Uint32("nemochonk.attention.head_count").value_or(0);
  const auto head_dim_k = h.Uint32("nemochonk.attention.key_length").value_or(0);
  const auto head_dim_v =
      h.Uint32("nemochonk.attention.value_length").value_or(0);
  const auto rms_eps =
      h.Float32("nemochonk.attention.layer_norm_rms_epsilon").value_or(1e-5F);
  const auto norm_eps =
      h.Float32("nemochonk.attention.layer_norm_epsilon").value_or(1e-6F);
  const auto indexer_n_head =
      h.Uint32("nemochonk.attention.indexer.head_count").value_or(0);
  const auto indexer_head_size =
      h.Uint32("nemochonk.attention.indexer.key_length").value_or(0);
  const auto indexer_top_k =
      h.Uint32("nemochonk.attention.indexer.top_k").value_or(0);
  const auto n_expert = h.Uint32("nemochonk.expert_count").value_or(0);
  const auto n_expert_shared =
      h.Uint32("nemochonk.expert_shared_count").value_or(0);
  const auto moe_latent_size =
      h.Uint32("nemochonk.moe_latent_size").value_or(0);
  const auto expert_weights_scale =
      h.Float32("nemochonk.expert_weights_scale").value_or(1.0F);
  const auto expert_weights_norm =
      h.Bool("nemochonk.expert_weights_norm").value_or(false);
  const auto expert_gating_func =
      h.Uint32("nemochonk.expert_gating_func").value_or(0);

  const auto bias_space = reader.GetMetadataString("nemochonk.router_bias_space");
  if (!bias_space) {
    return fail("MTP GGUF nemochonk.router_bias_space is missing");
  }
  if (*bias_space != "score" && *bias_space != "logit") {
    return fail("unsupported MTP nemochonk.router_bias_space '" +
                std::string(*bias_space) + "'");
  }
  const bool router_bias_on_logits = (*bias_space == "logit");

  if (!h.ok()) {
    return fail(h.why());
  }
  if (block_count != main_cfg.n_layer + 1) {
    return fail("MTP GGUF block_count (" + std::to_string(block_count) +
                ") does not match main model n_layer + 1 (" +
                std::to_string(main_cfg.n_layer + 1) + ")");
  }
  if (n_embd != main_cfg.n_embd || n_head != main_cfg.n_head ||
      head_dim_k != main_cfg.head_dim_k || head_dim_v != main_cfg.head_dim_v ||
      indexer_n_head != main_cfg.indexer_n_head ||
      indexer_head_size != main_cfg.indexer_head_size ||
      indexer_top_k != main_cfg.indexer_top_k ||
      n_expert != main_cfg.n_expert ||
      n_expert_shared != main_cfg.n_expert_shared ||
      moe_latent_size != main_cfg.moe_latent_size ||
      expert_gating_func != main_cfg.expert_gating_func ||
      expert_weights_norm != main_cfg.expert_weights_norm ||
      std::fabs(expert_weights_scale - main_cfg.expert_weights_scale) > 1e-4F ||
      std::fabs(rms_eps - main_cfg.rms_eps) > 1e-7F ||
      std::fabs(norm_eps - main_cfg.norm_eps) > 1e-7F ||
      router_bias_on_logits != main_cfg.router_bias_on_logits) {
    return fail("MTP GGUF hyper-parameters do not match main NemoChonk model");
  }

  if (const auto mtp_vocab = reader.GetMetadataUint32("nemochonk.vocab_size");
      mtp_vocab && *mtp_vocab != main_cfg.n_vocab) {
    return fail("MTP GGUF vocab_size does not match main model");
  } else if (const auto* tok_meta =
                 reader.FindMetadata("tokenizer.ggml.tokens");
             tok_meta != nullptr) {
    if (const auto* tokens =
            std::get_if<std::vector<std::string_view>>(&tok_meta->value);
        tokens != nullptr &&
        static_cast<std::uint32_t>(tokens->size()) != main_cfg.n_vocab) {
      return fail("MTP GGUF tokenizer vocab does not match main model");
    }
  }

  const auto head_kv =
      h.Uint32OrArray("nemochonk.attention.head_count_kv", block_count);
  const auto n_ff =
      h.Uint32OrArray("nemochonk.feed_forward_length", block_count);
  const auto n_ff_exp =
      h.Uint32OrArray("nemochonk.expert_feed_forward_length", block_count);
  const auto n_expert_used =
      h.Uint32OrArray("nemochonk.expert_used_count", block_count);
  if (!h.ok()) {
    return fail(h.why());
  }

  const std::uint32_t il = main_cfg.n_layer;
  if (head_kv[il] != 1 || n_ff[il] != 0 || n_ff_exp[il] == 0 ||
      n_expert_used[il] == 0 || n_expert_used[il] > main_cfg.n_expert) {
    return fail("expected a NemoChonk MTP MQA + MoE layer at blk." +
                std::to_string(il));
  }

  out->layer_index = il;
  out->n_ff_exp = n_ff_exp[il];
  out->n_expert_used = n_expert_used[il];
  return true;
}

}  // namespace gufo::models::nemochonk
