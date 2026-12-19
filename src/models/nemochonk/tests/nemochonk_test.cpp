#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/nemochonk/config.hpp"
#include "src/models/nemochonk/mtp_sampling.hpp"
#include "src/models/nemochonk/probe.hpp"
#include "src/models/nemochonk/text/chat_template.hpp"
#include "src/models/nemochonk/text/pretokenizer.hpp"
#include "src/models/nemochonk/text/tokenizer.hpp"
#include "src/models/nemochonk/tool_calls.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"
#include "src/models/nemochonk/weights.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const std::string& what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

std::vector<std::string> SplitStrings(std::string_view text) {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> spans;
  gufo::models::nemochonk::text::SplitPieces(text, &spans);
  std::vector<std::string> out;
  out.reserve(spans.size());
  for (const auto& [b, e] : spans) {
    out.emplace_back(text.substr(b, e - b));
  }
  return out;
}

std::string EncodeUtf8(char32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return s;
}

std::string Gpt2ByteToken(int b) {
  int n = 0;
  for (int i = 0; i < b; ++i) {
    const bool direct = (i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) ||
                        (i >= 0xAE && i <= 0xFF);
    if (!direct) {
      ++n;
    }
  }
  const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                      (b >= 0xAE && b <= 0xFF);
  return EncodeUtf8(direct ? static_cast<char32_t>(b)
                           : static_cast<char32_t>(256 + n));
}

std::string Gpt2EncodePiece(std::string_view raw) {
  std::string out;
  for (unsigned char c : raw) {
    out += Gpt2ByteToken(c);
  }
  return out;
}

gufo::models::nemochonk::text::TokenizerData BuildTestTokenizerData() {
  using gufo::models::nemochonk::text::TokenizerData;
  TokenizerData d;
  d.model = "gpt2";
  d.pre = "tekken-num3";
  d.bos_id = 256;
  d.eos_id = 257;
  d.pad_id = 258;
  d.add_bos = true;

  // 0..255: byte tokens
  for (int b = 0; b < 256; ++b) {
    d.tokens.push_back(Gpt2ByteToken(b));
    d.token_types.push_back(1);
  }
  // Control tokens: 256..266
  const char* specials[] = {
      "<s>",           "</s>",       "<pad>",
      "[INST]",        "[/INST]",    "[SYSTEM_PROMPT]",
      "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
      "[THINK]",       "[/THINK]",   "[AVAILABLE_TOOLS]",
      "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]",
  };
  for (const char* sp : specials) {
    d.tokens.emplace_back(sp);
    d.token_types.push_back(3);
  }
  // Merged BPE tokens
  d.tokens.push_back(Gpt2EncodePiece("he"));    // merge "h" + "e"
  d.token_types.push_back(1);
  d.merges.push_back(Gpt2EncodePiece("h") + " " + Gpt2EncodePiece("e"));

  d.tokens.push_back(Gpt2EncodePiece("llo"));   // ignore_merges test token
  d.token_types.push_back(1);

  d.tokens.push_back(Gpt2EncodePiece(" 123"));  // right-aligned 3-digit token
  d.token_types.push_back(1);
  d.merges.push_back(Gpt2EncodePiece(" ") + " " + Gpt2EncodePiece("123"));
  return d;
}

void TestPretokenizer() {
  // Right-aligned 3-digit numbers
  Check(SplitStrings("12345") == std::vector<std::string>({"12", "345"}),
        "pretok 12345 -> 12, 345");
  Check(SplitStrings("1234567") ==
            std::vector<std::string>({"1", "234", "567"}),
        "pretok 1234567 -> 1, 234, 567");
  Check(SplitStrings("99") == std::vector<std::string>({"99"}),
        "pretok 99 -> 99");

  // Punctuation prefix attaches to following lowercase word, e.g. don't -> don, 't
  Check(SplitStrings("don't") == std::vector<std::string>({"don", "'t"}),
        "pretok don't -> don, 't");
  Check(SplitStrings("I'll be there.") ==
            std::vector<std::string>({"I", "'ll", " be", " there", "."}),
        "pretok English sentence");

  // Unicode & whitespace (\s*[\r\n]+ merges leading spaces with newlines)
  Check(SplitStrings("caf\xC3\xA9  \n\nfoo") ==
            std::vector<std::string>({"caf\xC3\xA9", "  \n\n", "foo"}),
        "pretok utf8 and newline whitespace");
}

void TestTokenizer() {
  const auto data = BuildTestTokenizerData();
  std::string err;
  auto tok = gufo::models::nemochonk::text::Tokenizer::Create(data, &err);
  Check(tok != nullptr, "tokenizer Create: " + err);
  if (!tok) {
    return;
  }

  Check(tok->bos_id() == 256, "bos_id");
  Check(tok->eos_id() == 257, "eos_id");
  Check(tok->IsStop(257), "IsStop(eos)");
  Check(tok->FindSpecial("[THINK]").has_value(), "FindSpecial [THINK]");

  // Roundtrip ASCII + UTF-8 + special tokens
  const std::string sample = "<s>[THINK]hello \xC3\xA9\xE2\x82\xAC[/THINK]</s>";
  const auto ids = tok->Encode(sample, /*parse_special=*/true);
  Check(!ids.empty() && ids.front() == 256 && ids.back() == 257,
        "tokenizer special boundary IDs");
  Check(tok->Decode(ids) == sample, "tokenizer roundtrip UTF-8 + specials");

  // ignore_merges: "llo" is in vocab without merge rules "l l" / "ll o",
  // so encoding "llo" must emit 1 token ("llo").
  const auto llo_ids = tok->Encode("llo", /*parse_special=*/false);
  Check(llo_ids.size() == 1,
        "ignore_merges emits single whole-piece token for 'llo'");
}

void TestChatTemplate() {
  using namespace gufo::ext;
  using namespace gufo::models::nemochonk::text;

  const auto data = BuildTestTokenizerData();
  std::string err;
  auto tok = Tokenizer::Create(data, &err);
  Check(tok != nullptr, "chat template tokenizer");
  if (!tok) {
    return;
  }

  ChatRequest req;
  req.reasoning.effort = gufo::ReasoningEffort::kMedium;
  req.messages.push_back(ChatMessage{ChatRole::kSystem, "Be brief."});
  req.messages.push_back(ChatMessage{ChatRole::kUser, "Hi"});
  ChatMessage assistant{ChatRole::kAssistant, "Hello"};
  assistant.thought = "step 1";
  req.messages.push_back(std::move(assistant));
  req.messages.push_back(ChatMessage{ChatRole::kUser, "Again"});

  Rendered rendered;
  Check(RenderChat(req, &rendered, &err), "RenderChat: " + err);
  const std::string text = rendered.Text();
  Check(text.find("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]") == 0,
        "system prompt prefix");
  Check(text.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") !=
            std::string::npos,
        "reasoning effort setting kMedium -> high");
  Check(ResolveEffort(req) == "high", "ResolveEffort kMedium");
  req.reasoning.effort = gufo::ReasoningEffort::kLow;
  Check(ResolveEffort(req) == "low", "ResolveEffort kLow");
  req.reasoning.effort = gufo::ReasoningEffort::kMax;
  Check(ResolveEffort(req) == "max", "ResolveEffort kMax");
  req.reasoning.enabled = false;
  Check(ResolveEffort(req) == "low", "ResolveEffort disabled -> low");
  Check(text.find("[THINK]step 1[/THINK]Hello</s>") != std::string::npos,
        "assistant thought + content + eos");
  Check(text.ends_with("[INST]Again[/INST]"), "final user turn [INST]..[/INST]");

  std::vector<TextRunnerToken> tok_ids;
  Check(RenderAndTokenize(*tok, req, &tok_ids, &err),
        "RenderAndTokenize: " + err);
  Check(!tok_ids.empty() && tok_ids.front() == tok->bos_id(),
        "RenderAndTokenize starts with BOS");
}

// Binary GGUF writer helpers for synthetic in-memory GgufReader::OpenMemory.
struct GgufBuilder {
  std::vector<std::uint8_t> buf;
  std::uint64_t kv_count{0};

  void U32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
      buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
  }
  void U64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    }
  }
  void F32(float f) {
    std::uint32_t v = 0;
    std::memcpy(&v, &f, 4);
    U32(v);
  }
  void Bool(bool b) { buf.push_back(b ? 1 : 0); }
  void Str(std::string_view s) {
    U64(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void KvStr(std::string_view k, std::string_view v) {
    ++kv_count;
    Str(k);
    U32(8);
    Str(v);
  }
  void KvU32(std::string_view k, std::uint32_t v) {
    ++kv_count;
    Str(k);
    U32(4);
    U32(v);
  }
  void KvF32(std::string_view k, float v) {
    ++kv_count;
    Str(k);
    U32(6);
    F32(v);
  }
  void KvBool(std::string_view k, bool v) {
    ++kv_count;
    Str(k);
    U32(7);
    Bool(v);
  }
  void KvU32Array(std::string_view k, const std::vector<std::uint32_t>& vals) {
    ++kv_count;
    Str(k);
    U32(9);
    U32(4);
    U64(vals.size());
    for (const auto v : vals) {
      U32(v);
    }
  }
  void KvF32Array(std::string_view k, const std::vector<float>& vals) {
    ++kv_count;
    Str(k);
    U32(9);
    U32(6);
    U64(vals.size());
    for (const auto v : vals) {
      F32(v);
    }
  }
  void KvStrArray(std::string_view k, const std::vector<std::string>& vals) {
    ++kv_count;
    Str(k);
    U32(9);
    U32(8);
    U64(vals.size());
    for (const auto& v : vals) {
      Str(v);
    }
  }
  void PatchKvCount() {
    for (int i = 0; i < 8; ++i) {
      buf[16 + i] = static_cast<std::uint8_t>((kv_count >> (8 * i)) & 0xFFu);
    }
  }
};

struct TensorSpec {
  std::string name;
  std::vector<std::uint64_t> ne;
  std::uint32_t type{0};  // 0 = F32, 1 = F16
  std::uint64_t elem_count() const {
    std::uint64_t n = 1;
    for (const auto d : ne) {
      n *= d;
    }
    return n;
  }
  std::uint64_t byte_size() const {
    return elem_count() * (type == 1 ? 2ULL : 4ULL);
  }
};

std::vector<std::uint8_t> BuildSyntheticGguf(bool with_nextn) {
  constexpr std::uint32_t E = 256;
  constexpr std::uint32_t V = 260;
  constexpr std::uint32_t H_ATTN = 2;
  constexpr std::uint32_t DK = 64;
  constexpr std::uint32_t IH = 2;
  constexpr std::uint32_t ID = 32;
  constexpr std::uint32_t SSM_H = 1;
  constexpr std::uint32_t SSM_D = 128;
  constexpr std::uint32_t SSM_V = 64;
  constexpr std::uint32_t R = 3;
  constexpr std::uint32_t K = 4;
  constexpr std::uint32_t EXP = 4;
  constexpr std::uint32_t LAT = 256;
  constexpr std::uint32_t FF = 512;

  std::vector<TensorSpec> specs;
  auto add = [&](std::string n, std::vector<std::uint64_t> ne,
                 std::uint32_t type = 0) {
    specs.push_back({std::move(n), std::move(ne), type});
  };

  add("token_embd.weight", {E, V});
  add("output.weight", {E, V});
  add("output_norm.weight", {E});
  add("hc_head_read.weight", {3});

  // Layer 0: GDP + Dense FFN
  add("blk.0.attn_norm.weight", {E});
  add("blk.0.hc_attn_read.weight", {3});
  add("blk.0.hc_attn_write.weight", {3});
  add("blk.0.hc_attn_mix.weight", {3, 3}, 1);  // F16 to exercise widening
  add("blk.0.attn_q.weight", {E, SSM_H * SSM_D});
  add("blk.0.attn_k.weight", {E, SSM_H * SSM_D * R});
  add("blk.0.attn_v.weight", {E, SSM_V * R});
  add("blk.0.attn_output.weight", {SSM_V, E});
  add("blk.0.attn_gate.weight", {E, SSM_V});
  add("blk.0.ssm_conv1d.weight",
      {K, SSM_H * (SSM_D + R * (SSM_D + SSM_V))});
  add("blk.0.ssm_alpha.weight", {E, SSM_H});
  add("blk.0.ssm_beta.weight", {E, SSM_H * R});
  add("blk.0.ssm_a.weight", {SSM_H});
  add("blk.0.ssm_dt.bias", {SSM_H});
  add("blk.0.ssm_norm.weight", {SSM_V});
  add("blk.0.ffn_norm.weight", {E});
  add("blk.0.hc_ffn_read.weight", {3});
  add("blk.0.hc_ffn_write.weight", {3});
  add("blk.0.hc_ffn_mix.weight", {3, 3});
  add("blk.0.ffn_up.weight", {E, FF});
  add("blk.0.ffn_down.weight", {FF, E});

  // Layer 1: MQA + MoE FFN
  add("blk.1.attn_norm.weight", {E});
  add("blk.1.hc_attn_read.weight", {3});
  add("blk.1.hc_attn_write.weight", {3});
  add("blk.1.hc_attn_mix.weight", {3, 3});
  add("blk.1.attn_q.weight", {E, H_ATTN * DK});
  add("blk.1.attn_k.weight", {E, DK});
  add("blk.1.attn_v.weight", {E, DK});
  add("blk.1.attn_output.weight", {H_ATTN * DK, E});
  add("blk.1.indexer.q_norm.weight", {E});
  add("blk.1.indexer.q_norm.bias", {E});
  add("blk.1.indexer.k_norm.weight", {ID});
  add("blk.1.indexer.k_norm.bias", {ID});
  add("blk.1.indexer.attn_q_b.weight", {E, ID * IH});
  add("blk.1.indexer.attn_k.weight", {E, ID});
  add("blk.1.indexer.proj.weight", {E, IH});
  add("blk.1.ffn_norm.weight", {E});
  add("blk.1.hc_ffn_read.weight", {3});
  add("blk.1.hc_ffn_write.weight", {3});
  add("blk.1.hc_ffn_mix.weight", {3, 3});
  add("blk.1.hc_moe_read.weight", {3});
  add("blk.1.ffn_pre_exp_norm.weight", {E});
  add("blk.1.ffn_gate_inp.weight", {E, EXP});
  add("blk.1.exp_probs_b.bias", {EXP});
  add("blk.1.ffn_latent_down.weight", {E, LAT});
  add("blk.1.ffn_latent_up.weight", {LAT, E});
  add("blk.1.ffn_routed_norm.weight", {LAT});
  add("blk.1.ffn_up_exps.weight", {LAT, FF, EXP});
  add("blk.1.ffn_down_exps.weight", {FF, LAT, EXP});
  add("blk.1.ffn_up_shexp.weight", {E, FF});
  add("blk.1.ffn_down_shexp.weight", {FF, E});

  std::vector<std::string> vocab;
  for (std::uint32_t i = 0; i < V; ++i) {
    vocab.push_back("t" + std::to_string(i));
  }

  GgufBuilder g;
  g.U32(0x46554747u);  // GGUF
  g.U32(3);
  g.U64(specs.size());
  g.U64(0);  // patched below

  g.KvStr("general.architecture", "nemochonk");
  g.KvU32("nemochonk.block_count", 2);
  g.KvU32("nemochonk.embedding_length", E);
  g.KvU32("nemochonk.context_length", 128);
  g.KvU32("nemochonk.attention.head_count", H_ATTN);
  g.KvU32("nemochonk.attention.key_length", DK);
  g.KvU32("nemochonk.attention.value_length", DK);
  g.KvF32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5F);
  g.KvF32("nemochonk.attention.layer_norm_epsilon", 1e-6F);
  g.KvU32("nemochonk.attention.indexer.head_count", IH);
  g.KvU32("nemochonk.attention.indexer.key_length", ID);
  g.KvU32("nemochonk.attention.indexer.top_k", 16);
  g.KvU32("nemochonk.ssm.conv_kernel", K);
  g.KvU32("nemochonk.ssm.group_count", SSM_H);
  g.KvU32("nemochonk.ssm.state_size", SSM_D);
  g.KvU32("nemochonk.ssm.time_step_rank", SSM_H);
  g.KvU32("nemochonk.ssm.inner_size", SSM_V);
  g.KvU32("nemochonk.hyper_connection.count", 3);
  g.KvU32("nemochonk.expert_count", EXP);
  g.KvU32("nemochonk.expert_shared_count", 1);
  g.KvU32("nemochonk.moe_latent_size", LAT);
  g.KvF32("nemochonk.expert_weights_scale", 2.0F);
  g.KvBool("nemochonk.expert_weights_norm", true);
  g.KvU32("nemochonk.expert_gating_func", 2);
  g.KvStr("nemochonk.router_bias_space", "score");
  g.KvU32Array("nemochonk.attention.head_count_kv", {0, 1});
  g.KvU32Array("nemochonk.feed_forward_length", {FF, 0});
  g.KvU32Array("nemochonk.expert_feed_forward_length", {0, FF});
  g.KvU32Array("nemochonk.expert_used_count", {0, 2});
  g.KvStrArray("tokenizer.ggml.tokens", vocab);
  if (with_nextn) {
    g.KvU32("nemochonk.nextn_predict_layers", 1);
  }
  g.PatchKvCount();

  std::uint64_t offset = 0;
  std::uint64_t f16_mix_offset = 0;
  for (const auto& s : specs) {
    g.Str(s.name);
    g.U32(static_cast<std::uint32_t>(s.ne.size()));
    for (const auto d : s.ne) {
      g.U64(d);
    }
    g.U32(s.type);
    g.U64(offset);
    if (s.name == "blk.0.hc_attn_mix.weight") {
      f16_mix_offset = offset;
    }
    const std::uint64_t padded = (s.byte_size() + 31ULL) & ~31ULL;
    offset += padded;
  }

  const std::size_t data_start = (g.buf.size() + 31) & ~31;
  g.buf.resize(data_start + static_cast<std::size_t>(offset), 0);

  // Set element 0 of F16 hc_attn_mix to 1.5 (0x3E00) to test F16->F32 widening.
  const std::uint16_t one_half = 0x3E00u;
  std::memcpy(g.buf.data() + data_start + f16_mix_offset, &one_half, 2);
  return g.buf;
}

void TestConfigAndWeights() {
  using namespace gufo::models::nemochonk;
  std::string err;

  const auto valid_buf = BuildSyntheticGguf(/*with_nextn=*/false);
  auto reader =
      gufo::core::GgufReader::OpenMemory(valid_buf.data(), valid_buf.size(), &err);
  Check(reader != nullptr, "GgufReader::OpenMemory valid: " + err);
  if (!reader) {
    return;
  }

  NemoChonkConfig cfg;
  Check(ParseConfig(*reader, &cfg, &err), "ParseConfig valid: " + err);
  Check(cfg.n_gdp_layers == 1 && cfg.n_mqa_layers == 1,
        "layer counts (1 GDP, 1 MQA)");
  Check(!cfg.router_bias_on_logits, "router_bias_space == score");

  auto weights = NemoChonkWeights::Bind(*reader, &err);
  Check(weights.has_value(), "NemoChonkWeights::Bind: " + err);
  if (weights) {
    Check(weights->layers[0].hc_attn_mix.type == GgmlType::kF32,
          "F16 hc_attn_mix widened to F32");
    Check(std::fabs(weights->layers[0].hc_attn_mix.F32()[0] - 1.5F) < 1e-4F,
          "widened F16 value 1.5 matches");
  }
  Check(ProbeNemoChonkGguf(*reader, &err), "ProbeNemoChonkGguf valid: " + err);

  const auto mtp_buf = BuildSyntheticGguf(/*with_nextn=*/true);
  auto mtp_reader =
      gufo::core::GgufReader::OpenMemory(mtp_buf.data(), mtp_buf.size(), &err);
  Check(mtp_reader != nullptr, "GgufReader::OpenMemory mtp: " + err);
  if (mtp_reader) {
    std::string why;
    Check(!ProbeNemoChonkGguf(*mtp_reader, &why),
          "ProbeNemoChonkGguf rejects MTP draft GGUF");
    Check(why.find("MTP") != std::string::npos,
          "MTP rejection error message mentions MTP: " + why);
  }
}

std::vector<std::uint8_t> BuildSyntheticMtpGguf(bool include_shared,
                                                bool include_pre_exp_norm,
                                                std::uint32_t block_count = 3,
                                                bool omit_eh_proj = false,
                                                bool add_extra = false) {
  constexpr std::uint32_t E = 256;
  constexpr std::uint32_t V = 260;
  constexpr std::uint32_t H_ATTN = 2;
  constexpr std::uint32_t DK = 64;
  constexpr std::uint32_t IH = 2;
  constexpr std::uint32_t ID = 32;
  constexpr std::uint32_t EXP = 4;
  constexpr std::uint32_t LAT = 256;
  constexpr std::uint32_t FF = 512;

  std::vector<TensorSpec> specs;
  auto add = [&](std::string n, std::vector<std::uint64_t> ne,
                 std::uint32_t type = 0) {
    specs.push_back({std::move(n), std::move(ne), type});
  };
  if (include_shared) {
    add("token_embd.weight", {E, V});
    add("output.weight", {E, V});
  }
  const std::string p = "blk.2.";
  add(p + "nextn.enorm.weight", {E});
  add(p + "nextn.hnorm.weight", {E});
  if (!omit_eh_proj) {
    add(p + "nextn.eh_proj.weight", {2 * E, E});
  }
  add(p + "nextn.shared_head_norm.weight", {E});
  add(p + "attn_norm.weight", {E});
  add(p + "attn_q.weight", {E, H_ATTN * DK});
  add(p + "attn_k.weight", {E, DK});
  add(p + "attn_v.weight", {E, DK});
  add(p + "attn_output.weight", {H_ATTN * DK, E});
  add(p + "indexer.q_norm.weight", {E});
  add(p + "indexer.q_norm.bias", {E});
  add(p + "indexer.k_norm.weight", {ID});
  add(p + "indexer.k_norm.bias", {ID});
  add(p + "indexer.attn_q_b.weight", {E, ID * IH});
  add(p + "indexer.attn_k.weight", {E, ID});
  add(p + "indexer.proj.weight", {E, IH});
  add(p + "ffn_norm.weight", {E});
  if (include_pre_exp_norm) {
    add(p + "ffn_pre_exp_norm.weight", {E});
  }
  add(p + "ffn_gate_inp.weight", {E, EXP});
  add(p + "exp_probs_b.bias", {EXP});
  add(p + "ffn_latent_down.weight", {E, LAT});
  add(p + "ffn_latent_up.weight", {LAT, E});
  add(p + "ffn_routed_norm.weight", {LAT});
  add(p + "ffn_up_exps.weight", {LAT, FF, EXP});
  add(p + "ffn_down_exps.weight", {FF, LAT, EXP});
  add(p + "ffn_up_shexp.weight", {E, FF});
  add(p + "ffn_down_shexp.weight", {FF, E});
  if (add_extra) {
    add(p + "hc_attn_read.weight", {3});
  }

  GgufBuilder g;
  g.U32(0x46554747u);
  g.U32(3);
  g.U64(specs.size());
  g.U64(0);
  g.KvStr("general.architecture", "nemochonk");
  g.KvU32("nemochonk.block_count", block_count);
  g.KvU32("nemochonk.nextn_predict_layers", 1);
  g.KvU32("nemochonk.vocab_size", V);
  g.KvU32("nemochonk.embedding_length", E);
  g.KvU32("nemochonk.attention.head_count", H_ATTN);
  g.KvU32("nemochonk.attention.key_length", DK);
  g.KvU32("nemochonk.attention.value_length", DK);
  g.KvF32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5F);
  g.KvF32("nemochonk.attention.layer_norm_epsilon", 1e-6F);
  g.KvU32("nemochonk.attention.indexer.head_count", IH);
  g.KvU32("nemochonk.attention.indexer.key_length", ID);
  g.KvU32("nemochonk.attention.indexer.top_k", 16);
  g.KvU32("nemochonk.expert_count", EXP);
  g.KvU32("nemochonk.expert_shared_count", 1);
  g.KvU32("nemochonk.moe_latent_size", LAT);
  g.KvF32("nemochonk.expert_weights_scale", 2.0F);
  g.KvBool("nemochonk.expert_weights_norm", true);
  g.KvU32("nemochonk.expert_gating_func", 2);
  g.KvStr("nemochonk.router_bias_space", "score");
  g.KvU32Array("nemochonk.attention.head_count_kv", {0, 1, 1});
  g.KvU32Array("nemochonk.feed_forward_length", {FF, 0, 0});
  g.KvU32Array("nemochonk.expert_feed_forward_length", {0, FF, FF});
  g.KvU32Array("nemochonk.expert_used_count", {0, 2, 2});
  g.PatchKvCount();

  std::uint64_t offset = 0;
  for (const auto& s : specs) {
    g.Str(s.name);
    g.U32(static_cast<std::uint32_t>(s.ne.size()));
    for (const auto d : s.ne) {
      g.U64(d);
    }
    g.U32(s.type);
    g.U64(offset);
    offset += (s.byte_size() + 31ULL) & ~31ULL;
  }
  const std::size_t data_start = (g.buf.size() + 31) & ~31;
  g.buf.resize(data_start + static_cast<std::size_t>(offset), 0);
  return g.buf;
}

void TestMtpWeightsAndSampling() {
  using namespace gufo::models::nemochonk;
  std::string err;

  const auto main_buf = BuildSyntheticGguf(/*with_nextn=*/false);
  auto main_reader =
      gufo::core::GgufReader::OpenMemory(main_buf.data(), main_buf.size(), &err);
  Check(main_reader != nullptr, "main reader for MTP test");
  if (!main_reader) {
    return;
  }
  NemoChonkConfig main_cfg;
  Check(ParseConfig(*main_reader, &main_cfg, &err), "ParseConfig for MTP test");

  const auto full_mtp = BuildSyntheticMtpGguf(/*include_shared=*/true,
                                              /*include_pre_exp_norm=*/true);
  auto full_reader =
      gufo::core::GgufReader::OpenMemory(full_mtp.data(), full_mtp.size(), &err);
  Check(full_reader != nullptr, "open full MTP synthetic GGUF: " + err);
  if (full_reader) {
    auto bound = NemoChonkMtpWeights::Bind(*full_reader, main_cfg, &err);
    Check(bound.has_value(), "NemoChonkMtpWeights::Bind full: " + err);
    if (bound) {
      Check(bound->config.layer_index == 2 && bound->config.n_ff_exp == 512 &&
                bound->config.n_expert_used == 2,
            "MTP layer config parsed");
      Check(static_cast<bool>(bound->token_embd) &&
                static_cast<bool>(bound->output) &&
                static_cast<bool>(bound->ffn_pre_exp_norm),
            "MTP optional tensors bound when present");
    }
    std::string why;
    Check(!ProbeNemoChonkGguf(*full_reader, &why),
          "ProbeNemoChonkGguf rejects standalone MTP GGUF");
  }

  const auto lean_mtp = BuildSyntheticMtpGguf(/*include_shared=*/false,
                                              /*include_pre_exp_norm=*/false);
  auto lean_reader =
      gufo::core::GgufReader::OpenMemory(lean_mtp.data(), lean_mtp.size(), &err);
  if (lean_reader) {
    auto bound = NemoChonkMtpWeights::Bind(*lean_reader, main_cfg, &err);
    Check(bound.has_value(), "NemoChonkMtpWeights::Bind lean: " + err);
    if (bound) {
      Check(!static_cast<bool>(bound->token_embd) &&
                !static_cast<bool>(bound->output) &&
                !static_cast<bool>(bound->ffn_pre_exp_norm),
            "MTP optional tensors omitted cleanly");
    }
  }

  const auto bad_blocks = BuildSyntheticMtpGguf(true, true, /*block_count=*/2);
  if (auto r = gufo::core::GgufReader::OpenMemory(bad_blocks.data(),
                                                  bad_blocks.size(), &err)) {
    std::string why;
    Check(!NemoChonkMtpWeights::Bind(*r, main_cfg, &why).has_value(),
          "MTP Bind rejects mismatched block_count");
  }
  const auto bad_missing =
      BuildSyntheticMtpGguf(true, true, 3, /*omit_eh_proj=*/true);
  if (auto r = gufo::core::GgufReader::OpenMemory(bad_missing.data(),
                                                  bad_missing.size(), &err)) {
    std::string why;
    Check(!NemoChonkMtpWeights::Bind(*r, main_cfg, &why).has_value(),
          "MTP Bind rejects missing eh_proj");
  }
  const auto bad_extra =
      BuildSyntheticMtpGguf(true, true, 3, false, /*add_extra=*/true);
  if (auto r = gufo::core::GgufReader::OpenMemory(bad_extra.data(),
                                                  bad_extra.size(), &err)) {
    std::string why;
    Check(!NemoChonkMtpWeights::Bind(*r, main_cfg, &why).has_value(),
          "MTP Bind rejects unexpected tensor");
  }

  // Test ExtractTopKCandidates, SampleMtpProposal, VerifyMtpProposal, VerifyDraft
  std::vector<float> logits(200, -10.0F);
  logits[17] = 5.0F;
  logits[42] = 4.0F;
  logits[99] = 3.0F;
  const auto cand = ExtractTopKCandidates(logits);
  Check(cand.size == kMtpCandidates && cand.ids[0] == 17 && cand.ids[1] == 42 &&
            cand.ids[2] == 99,
        "ExtractTopKCandidates orders top entries");

  gufo::sampling::SamplingConfig cfg;
  cfg.temperature = 0.8F;
  cfg.top_p = 0.95F;
  cfg.seed = 42;
  gufo::sampling::SamplerState sampler(cfg);
  std::uint64_t rng = 12345;
  const auto prop = SampleMtpProposal(cand, sampler, &rng);
  double prob_sum = 0.0;
  for (std::size_t i = 0; i < prop.size; ++i) {
    prob_sum += prop.probabilities[i];
  }
  Check(prob_sum == 1.0 && prop.probability > 0.0F,
        "SampleMtpProposal probabilities sum to exact 1.0");
  const auto identical = VerifyMtpProposal(logits, prop, sampler);
  Check(identical.accepted && identical.token == prop.token,
        "VerifyMtpProposal accepts when target == proposal");

  // Force rejection with completely different target distribution.
  std::vector<float> shifted(200, -20.0F);
  shifted[123] = 20.0F;
  const auto rej = VerifyMtpProposal(shifted, prop, sampler);
  Check(!rej.accepted && rej.token == 123,
        "VerifyMtpProposal residual sampling picks target peak on rejection");

  gufo::sampling::SamplingConfig greedy_cfg;
  greedy_cfg.temperature = 0.0F;
  gufo::sampling::SamplerState det(greedy_cfg);
  const auto is_stop = [](std::int32_t t) { return t == 2; };
  const auto rng_before = det.rng_state();
  Check(VerifyDraft(logits, 17, det, is_stop) == DraftDecision::kAccept,
        "VerifyDraft accept");
  Check(VerifyDraft(logits, 42, det, is_stop) == DraftDecision::kReject,
        "VerifyDraft reject");
  Check(det.rng_state() == rng_before,
        "VerifyDraft reject preserves RNG state");
  std::vector<float> eos_logits(200, -10.0F);
  eos_logits[2] = 10.0F;
  Check(VerifyDraft(eos_logits, 17, det, is_stop) == DraftDecision::kStop,
        "VerifyDraft stop on EOS");
}

std::vector<std::uint8_t> BuildSyntheticMmprojGguf(
    std::string_view projector_type) {
  GgufBuilder g;
  g.U32(0x46554747u);  // GGUF
  g.U32(3);
  g.U64(0);  // tensor_count
  g.U64(0);  // kv_count (patched below)
  g.KvStr("general.architecture", "clip");
  g.KvBool("clip.has_vision_encoder", true);
  g.KvStr("clip.projector_type", projector_type);
  g.KvBool("clip.use_silu", true);
  g.KvStr("clip.vision.image_resize_algo", "bicubic_opencv");
  g.KvU32("clip.vision.projection_dim", 3072);
  g.KvU32("clip.vision.preproc_image_size", 1540);
  g.KvU32("clip.vision.patch_size", 14);
  g.KvU32("clip.vision.spatial_merge_size", 2);
  g.KvU32("clip.vision.embedding_length", 2048);
  g.KvU32("clip.vision.feed_forward_length", 6144);
  g.KvU32("clip.vision.block_count", 30);
  g.KvU32("clip.vision.attention.head_count", 16);
  g.KvF32("clip.vision.attention.layer_norm_epsilon", 1e-5F);
  g.KvF32("clip.rope.freq_base", 10000.0F);
  g.KvF32Array("clip.vision.image_mean", {0.5F, 0.5F, 0.5F});
  g.KvF32Array("clip.vision.image_std", {0.25F, 0.25F, 0.25F});
  g.PatchKvCount();
  const std::size_t data_start = (g.buf.size() + 31) & ~31;
  g.buf.resize(data_start, 0);
  return g.buf;
}

void TestVisionPromptAndConfig() {
  using namespace gufo::models::nemochonk::text;
  using namespace gufo::models::nemochonk::vision;
  std::string err;

  // 1. ParsePixtralConfig valid vs invalid projector_type
  {
    const auto ok_buf = BuildSyntheticMmprojGguf("pixtral");
    auto reader =
        gufo::core::GgufReader::OpenMemory(ok_buf.data(), ok_buf.size(), &err);
    Check(reader != nullptr, "open synthetic mmproj: " + err);
    PixtralConfig cfg;
    Check(reader && ParsePixtralConfig(*reader, &cfg, &err),
          "ParsePixtralConfig valid: " + err);
    Check(cfg.projection_dim == 3072 && cfg.image_longest_edge == 1540 &&
              cfg.patch_size == 14 && cfg.spatial_merge_size == 2 &&
              cfg.n_embd == 2048 && cfg.n_ff == 6144 && cfg.n_layer == 30 &&
              cfg.n_head == 16 && cfg.head_dim == 128,
          "ParsePixtralConfig values");

    const auto bad_buf = BuildSyntheticMmprojGguf("qwen2vl");
    auto bad_r =
        gufo::core::GgufReader::OpenMemory(bad_buf.data(), bad_buf.size(), &err);
    std::string why;
    Check(bad_r && !ParsePixtralConfig(*bad_r, &cfg, &why),
          "ParsePixtralConfig rejects non-pixtral projector_type");
  }

  // 2. PlanPixtralGrid alignment, clamping, and token counts
  {
    PixtralConfig cfg;
    cfg.patch_size = 14;
    cfg.spatial_merge_size = 2;
    cfg.image_longest_edge = 1540;

    // Exact multiple of 28 below 1540
    const auto g1 = PlanPixtralGrid(448, 280, cfg, true);
    Check(g1.width == 448 && g1.height == 280 && g1.n_patches_x == 32 &&
              g1.n_patches_y == 20 && g1.merged_x == 16 && g1.merged_y == 10 &&
              g1.vision_tokens == 16 * 10 + 9,
          "PlanPixtralGrid 448x280");

    // Non-multiple of 28 rounds up to multiple of 28
    const auto g2 = PlanPixtralGrid(100, 50, cfg, true);
    Check(g2.width == 112 && g2.height == 56 && g2.merged_x == 4 &&
              g2.merged_y == 2 && g2.vision_tokens == 4 * 2 + 1,
          "PlanPixtralGrid 100x50");

    // Oversized image clamps longest edge to <= 1540
    const auto g3 = PlanPixtralGrid(3080, 1540, cfg, true);
    Check(g3.width == 1540 && g3.height == 784 && g3.merged_x == 55 &&
              g3.merged_y == 28,
          "PlanPixtralGrid 3080x1540 clamped");
  }

  // 3. PreprocessPixtralImage exact pass-through and bicubic downscale/upscale
  {
    PixtralConfig cfg;
    cfg.patch_size = 14;
    cfg.spatial_merge_size = 2;
    cfg.image_longest_edge = 1540;
    cfg.image_mean = {0.5F, 0.5F, 0.5F};
    cfg.image_std = {0.5F, 0.5F, 0.5F};

    const auto g = PlanPixtralGrid(28, 28, cfg, true);
    gufo::core::Image solid{.width = 28,
                            .height = 28,
                            .pixels = std::vector<std::uint8_t>(28 * 28 * 3, 255)};
    const auto chw_id = PreprocessPixtralImage(solid, g, cfg);
    Check(chw_id.size() == 3 * 28 * 28 &&
              std::fabs(chw_id[0] - 1.0F) < 1e-5F &&
              std::fabs(chw_id[28 * 28] - 1.0F) < 1e-5F,
          "PreprocessPixtralImage exact identity");

    gufo::core::Image small{.width = 14,
                            .height = 14,
                            .pixels = std::vector<std::uint8_t>(14 * 14 * 3, 0)};
    const auto chw_rs = PreprocessPixtralImage(small, g, cfg);
    Check(chw_rs.size() == 3 * 28 * 28 &&
              std::fabs(chw_rs[0] - (-1.0F)) < 1e-4F,
          "PreprocessPixtralImage bicubic solid black");
  }

  // 4. RenderChat image rules
  {
    auto img = std::make_shared<const std::vector<std::uint8_t>>(1, 0);

    // Rejects images when allow_images == false
    gufo::ext::ChatRequest req;
    gufo::ext::ChatMessage um;
    um.role = gufo::ext::ChatRole::kUser;
    um.content = "Describe:";
    um.images.push_back({um.content.size(), img});
    req.messages.push_back(um);
    Rendered r;
    std::string why;
    Check(!RenderChat(req, &r, &why, /*allow_images=*/false),
          "RenderChat rejects images without --mmproj");

    // Single trailing image moves directly after [INST] (img_first)
    Check(RenderChat(req, &r, &why, /*allow_images=*/true),
          "RenderChat allows trailing user image: " + why);
    Check(r.Text().find("[INST][IMG]Describe:[/INST]") != std::string::npos,
          "RenderChat img_first moves trailing image right after [INST]");

    // Leading image emits identically without \n\n
    req.messages[0].images[0].offset = 0;
    Check(RenderChat(req, &r, &why, /*allow_images=*/true) &&
              r.Text().find("[INST][IMG]Describe:[/INST]") != std::string::npos,
          "RenderChat leading user image");

    // Multiple images keep order
    req.messages[0].images.push_back({req.messages[0].content.size(), img});
    Check(RenderChat(req, &r, &why, /*allow_images=*/true) &&
              r.Text().find("[INST][IMG]Describe:[IMG][/INST]") !=
                  std::string::npos,
          "RenderChat multi-image order");

    // Rejects assistant images
    gufo::ext::ChatRequest bad_req;
    gufo::ext::ChatMessage am;
    am.role = gufo::ext::ChatRole::kAssistant;
    am.images.push_back({0, img});
    bad_req.messages.push_back(am);
    Check(!RenderChat(bad_req, &r, &why, /*allow_images=*/true),
          "RenderChat rejects assistant image");
  }
}

void TestToolCalls() {
  using namespace gufo::models::nemochonk;
  const auto markers = std::vector<std::string_view>{kStreamCallOpen};

  // 1. Single tool call with whitespace and mixed JSON types
  {
    const std::string text =
        "Let me check.\n"
        "<[TOOL_CALLS]>get_weather[ARGS]{ \"city\": \"Paris\", "
        "\"days\": 3, \"metric\": true, \"extra\": {\"a\": [1, 2]} }";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanToolCalls(text, markers, &calls, &spans, /*partial=*/false);
    Check(calls.size() == 1 && spans.size() == 1,
          "single call count and span count");
    if (calls.size() == 1 && spans.size() == 1) {
      const auto& c = calls[0];
      Check(c.valid && c.complete && c.name == "get_weather",
            "single call valid/complete/name");
      Check(c.arguments.size() == 4, "single call argument count");
      if (c.arguments.size() == 4) {
        Check(c.arguments[0].name == "city" &&
                  c.arguments[0].value == "Paris" && c.arguments[0].is_string,
              "city string decoded");
        Check(c.arguments[1].name == "days" && c.arguments[1].value == "3" &&
                  !c.arguments[1].is_string,
              "days raw number");
        Check(c.arguments[2].name == "metric" &&
                  c.arguments[2].value == "true" && !c.arguments[2].is_string,
              "metric bool");
        Check(c.arguments[3].name == "extra" &&
                  c.arguments[3].value == "{\"a\": [1, 2]}" &&
                  !c.arguments[3].is_string,
              "extra nested object");
      }
      Check(text.substr(0, spans[0].first) == "Let me check.\n" &&
                spans[0].second == text.size(),
            "single call exact span");
    }
  }

  // 2. Empty object arguments + parallel calls (adjacent and separated)
  {
    const std::string text =
        "<[TOOL_CALLS]>ping[ARGS]{}\n<[TOOL_CALLS]>pong[ARGS]{\"n\":1}";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanToolCalls(text, markers, &calls, &spans, /*partial=*/false);
    Check(calls.size() == 2 && spans.size() == 2,
          "parallel calls count and spans");
    if (calls.size() == 2) {
      Check(calls[0].name == "ping" && calls[0].arguments.empty() &&
                calls[0].complete && calls[0].valid,
            "first parallel empty call");
      Check(calls[1].name == "pong" && calls[1].arguments.size() == 1 &&
                calls[1].arguments[0].value == "1",
            "second parallel call");
    }
  }

  // 3. Partial / streaming behavior
  {
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;

    // Truncated inside name or incomplete [ARGS]
    ScanToolCalls("<[TOOL_CALLS]>get_wea", markers, &calls, &spans, true);
    Check(calls.empty() && spans.empty(), "truncated name emits nothing");
    ScanToolCalls("<[TOOL_CALLS]>get_weather[AR", markers, &calls, &spans,
                  true);
    Check(calls.empty(), "truncated [ARGS] delimiter emits nothing");
    ScanToolCalls("<[TOOL_CALLS]>[ARGS]", markers, &calls, &spans, true);
    Check(calls.empty(), "empty name with [ARGS] emits nothing");

    // Truncated right after [ARGS]
    calls.clear();
    ScanToolCalls("<[TOOL_CALLS]>get_weather[ARGS]", markers, &calls, &spans,
                  true);
    Check(calls.size() == 1 && !calls[0].complete && calls[0].valid &&
              calls[0].name == "get_weather" && calls[0].arguments.empty() &&
              spans.empty(),
          "partial after [ARGS] emits call name");

    // Truncated mid-string with escape sequences and unpaired surrogate
    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>write[ARGS]{"text":"hi\nworld\)", markers,
                  &calls, &spans, true);
    Check(calls.size() == 1 && !calls[0].complete && calls[0].unfinished &&
              calls[0].unfinished->name == "text" &&
              calls[0].unfinished->value == "hi\nworld",
          "partial string holds back trailing backslash");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>write[ARGS]{"text":"hi\u004)", markers,
                  &calls, &spans, true);
    Check(calls.size() == 1 && calls[0].unfinished &&
              calls[0].unfinished->value == "hi",
          "partial string holds back incomplete \\u escape");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>write[ARGS]{"text":"hi\u0041)", markers,
                  &calls, &spans, true);
    Check(calls.size() == 1 && calls[0].unfinished &&
              calls[0].unfinished->value == "hiA",
          "partial string decodes complete \\u0041 escape");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>write[ARGS]{"text":"x\uD83D)", markers,
                  &calls, &spans, true);
    Check(calls.size() == 1 && calls[0].unfinished &&
              calls[0].unfinished->value == "x",
          "partial string holds back unpaired high surrogate");

    // Truncated mid-number does not emit partial numeric argument prematurely
    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>calc[ARGS]{"a":1,"b":12)", markers, &calls,
                  &spans, true);
    Check(calls.size() == 1 && calls[0].arguments.size() == 1 &&
              calls[0].arguments[0].name == "a" && !calls[0].unfinished,
          "partial number keeps only completed prior args");
  }

  // 4. Malformed / duplicate key handling
  {
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanToolCalls(R"(<[TOOL_CALLS]>bad[ARGS]{"x":1)", markers, &calls, &spans,
                  false);
    Check(calls.empty() && spans.empty(),
          "non-partial truncated call rejected");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>bad[ARGS]{"x":1.2.3})", markers, &calls,
                  &spans, false);
    Check(calls.empty(), "invalid JSON number rejected");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>dup[ARGS]{"a":1,"a":2})", markers, &calls,
                  &spans, false);
    Check(calls.empty(), "conflicting duplicate key rejected");

    calls.clear();
    ScanToolCalls(R"(<[TOOL_CALLS]>dup[ARGS]{"a":1,"a":1})", markers, &calls,
                  &spans, false);
    Check(calls.size() == 1 && calls[0].arguments.size() == 1 &&
              calls[0].complete,
          "identical duplicate key accepted once");

    calls.clear();
    spans.clear();
    ScanToolCalls(
        "<[TOOL_CALLS]>bad\n<[TOOL_CALLS]>good[ARGS]{\"ok\":true}", markers,
        &calls, &spans, false);
    Check(calls.size() == 1 && calls[0].name == "good" && calls[0].complete &&
              spans.size() == 1,
          "recovery after malformed call finds subsequent valid call");
  }

  // 5. Registration + JsonConstraint grammar compatibility
  {
    gufo::ext::RegisterToolDialect(MakeToolDialect());
    const auto* dialect = gufo::ext::FindToolDialect("nemochonk");
    Check(dialect != nullptr, "FindToolDialect('nemochonk') registered");
    if (dialect != nullptr) {
      Check(dialect->markers.size() == 1 &&
                dialect->markers[0] == kStreamCallOpen &&
                dialect->reasoning_markers.size() == 1 &&
                dialect->reasoning_markers[0] == kStreamCallOpen &&
                dialect->closers.empty() && dialect->syntax.has_value(),
            "registered nemochonk dialect fields match");
      const auto schema = gufo::json::parse(
          R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
      const auto grammar = gufo::sampling::JsonConstraint::WithTools(
          nullptr,
          {{"get_weather", gufo::sampling::JsonConstraint::ToolParameters(
                               schema, true, *dialect->syntax)}},
          true, false, *dialect->syntax);
      auto state = grammar->Start();
      for (unsigned char ch :
           std::string_view(R"(<[TOOL_CALLS]>get_weather[ARGS]{"city":"Paris"})")) {
        state = grammar->Advance(state, ch);
      }
      Check(!state.empty() && grammar->Complete(state),
            "JsonConstraint accepts nemochonk dialect call");
    }
  }
}

}  // namespace

int main() {
  TestPretokenizer();
  TestTokenizer();
  TestChatTemplate();
  TestConfigAndWeights();
  TestMtpWeightsAndSampling();
  TestVisionPromptAndConfig();
  TestToolCalls();
  if (g_failures > 0) {
    std::fprintf(stderr, "nemochonk_test FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("nemochonk_test PASSED\n");
  return 0;
}
