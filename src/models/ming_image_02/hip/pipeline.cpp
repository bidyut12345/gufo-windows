#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/logging/logging.hpp"
#include "src/models/ming_image_02/hip/runtime.hpp"
#include "src/models/ming_image_02/lora.hpp"
#include "src/models/ming_image_02/model.hpp"
#include "src/models/ming_image_02/tokenizer.hpp"
#include "src/models/ming_image_02/weights.hpp"

namespace gufo::models::ming_image_02 {
namespace {

using Clock = std::chrono::steady_clock;
using hip::FloatBuffer;
using hip::Matrix;
using hip::RotaryKind;
using hip::Runtime;
using hip::Sampling;

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void Cancel(const CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

void LogProgress(const std::string& message) {
  server::Logger::Info("image", message);
}

// BailingMM2 special token IDs from inclusionAI/Ming-Image-0.2-Design config.
constexpr std::uint32_t kImagePatchToken = 157157;
constexpr std::uint32_t kImageStartToken = 157158;
constexpr std::uint32_t kImageEndToken = 157159;
constexpr int kNumQueryTokens = 256;

// Chat template matching processing_bailingmm2.py (nothink).
std::string FormatChatPrompt(std::string_view prompt) {
  std::string out =
      "<role>SYSTEM</role>\xE4\xBD\xA0\xE6\x98\xAF\xE4\xB8\x80\xE4\xB8\xAA\xE5"
      "\x8F\x8B\xE5\xA5\xBD\xE7\x9A\x84"
      "AI\xE5\x8A\xA9\xE6\x89\x8B\xE3\x80\x82\n\ndetailed thinking "
      "off<|role_end|><role>HUMAN</role>";
  out.append(prompt.empty() ? " " : prompt);
  out.append("<|role_end|><role>ASSISTANT</role>");
  return out;
}

// Reads a 1D float bias tensor (F32 or BF16) directly on host.
std::vector<float> ReadHostFloat1D(const Weights& weights,
                                   std::string_view name) {
  const auto& w = weights.Get(name);
  if (w.dtype == WeightDType::kF32) {
    const std::size_t n = w.bytes / 4U;
    std::vector<float> out(n);
    std::memcpy(out.data(), w.data, w.bytes);
    return out;
  }
  if (w.dtype == WeightDType::kBf16) {
    const std::size_t n = w.bytes / 2U;
    std::vector<float> out(n);
    const auto* src = static_cast<const std::uint16_t*>(w.data);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16U;
      std::memcpy(&out[i], &bits, 4);
    }
    return out;
  }
  throw std::runtime_error("unsupported host bias dtype for " +
                           std::string(name));
}

struct PromptCondition {
  Matrix cap_feats;    // [256, 2560] from query tokens -> connector -> proj_out
  Matrix cap_feats_2;  // [orig_len, 3840] from layers [5, 12, 20] -> proj_directvlm
  std::string prompt;
};

struct ExpertRoute {
  std::vector<int> token_ids;
  std::vector<float> weights;
};

// Group-limited top-k routing matching BailingMoeV2Gate in
// modeling_bailing_moe_v2.py (256 experts, 8 groups of 32, top-4 groups,
// top-8 experts, sigmoid + expert_bias, routed_scaling_factor = 2.5).
std::array<ExpertRoute, 256> RouteMoeLayer(
    const std::vector<float>& text_logits,
    const std::vector<float>& text_bias,
    const std::vector<float>& img_logits,
    const std::vector<float>& img_bias,
    int seq_len, int img_start, int img_end) {
  constexpr int kExperts = 256;
  constexpr int kGroups = 8;
  constexpr int kGroupSize = 32;
  constexpr int kTopGroups = 4;
  constexpr int kTopK = 8;
  constexpr float kScale = 2.5F;

  std::array<ExpertRoute, kExperts> routes;
  std::array<float, kExperts> scores{};
  std::array<float, kExperts> routing_scores{};
  std::array<std::pair<float, int>, kGroups> group_scores{};
  std::array<std::pair<float, int>, kTopGroups * kGroupSize> candidates{};

  for (int t = 0; t < seq_len; ++t) {
    const bool is_img = (t >= img_start && t < img_end);
    const float* logits =
        (is_img ? img_logits.data() : text_logits.data()) +
        static_cast<std::size_t>(t) * kExperts;
    const float* bias = is_img ? img_bias.data() : text_bias.data();
    for (int e = 0; e < kExperts; ++e) {
      const float s = 1.0F / (1.0F + std::exp(-logits[e]));
      scores[e] = s;
      routing_scores[e] = s + bias[e];
    }
    for (int g = 0; g < kGroups; ++g) {
      float top1 = -1e30F, top2 = -1e30F;
      const int base = g * kGroupSize;
      for (int j = 0; j < kGroupSize; ++j) {
        const float v = routing_scores[base + j];
        if (v > top1) {
          top2 = top1;
          top1 = v;
        } else if (v > top2) {
          top2 = v;
        }
      }
      group_scores[g] = {top1 + top2, g};
    }
    std::partial_sort(group_scores.begin(), group_scores.begin() + kTopGroups,
                      group_scores.end(),
                      [](const auto& a, const auto& b) {
                        return a.first > b.first;
                      });
    int cand_n = 0;
    for (int gi = 0; gi < kTopGroups; ++gi) {
      const int base = group_scores[gi].second * kGroupSize;
      for (int j = 0; j < kGroupSize; ++j)
        candidates[cand_n++] = {routing_scores[base + j], base + j};
    }
    std::partial_sort(candidates.begin(), candidates.begin() + kTopK,
                      candidates.end(),
                      [](const auto& a, const auto& b) {
                        return a.first > b.first;
                      });
    float sum = 0.0F;
    for (int k = 0; k < kTopK; ++k)
      sum += scores[candidates[k].second];
    const float inv = kScale / (sum + 1e-20F);
    for (int k = 0; k < kTopK; ++k) {
      const int e = candidates[k].second;
      routes[e].token_ids.push_back(t);
      routes[e].weights.push_back(scores[e] * inv);
    }
  }
  return routes;
}

PromptCondition EncodePrompt(Runtime& rt, const Tokenizer& tokenizer,
                             const std::string& prompt_text,
                             const CancellationCheck& cancelled) {
  const auto formatted = FormatChatPrompt(prompt_text);
  auto orig_ids = tokenizer.Encode(formatted);
  if (orig_ids.empty())
    throw std::invalid_argument("empty tokenized prompt");
  if (orig_ids.size() > 8192)
    throw std::invalid_argument("prompt exceeds 8192 encoder tokens");
  const int orig_len = static_cast<int>(orig_ids.size());

  // Append [<image>, <imagePatch> x 256, </image>]
  std::vector<std::uint32_t> ids;
  ids.reserve(static_cast<std::size_t>(orig_len) + kNumQueryTokens + 2);
  ids.insert(ids.end(), orig_ids.begin(), orig_ids.end());
  ids.push_back(kImageStartToken);
  for (int i = 0; i < kNumQueryTokens; ++i)
    ids.push_back(kImagePatchToken);
  ids.push_back(kImageEndToken);
  const int seq_len = static_cast<int>(ids.size());
  const int query_start = orig_len + 1;
  const int query_end = query_start + kNumQueryTokens;
  const auto encode_start = Clock::now();
  LogProgress("event=prompt_encode_started tokens=" +
              std::to_string(orig_len) + " seq_len=" + std::to_string(seq_len));

  // Build 3D video_rope frequencies (rotary_dim = 64, theta = 600000).
  // mrope_section = [8, 12, 12] -> video_rope [24, 8, 24, 8]:
  //   k in [0..23]: even -> h (axis 1), odd -> w (axis 2)
  //   k in [24..31]: t (axis 0)
  std::vector<std::array<int, 3>> pos(static_cast<std::size_t>(seq_len));
  for (int i = 0; i <= orig_len; ++i)
    pos[i] = {i, i, i};
  const int t_base = orig_len + 1;
  for (int i = 0; i < kNumQueryTokens; ++i)
    pos[query_start + i] = {t_base, t_base, t_base + i - 127};
  pos[query_end] = {t_base + 1, t_base + 1, t_base + 1};

  std::array<double, 32> inv_freq{};
  for (int k = 0; k < 32; ++k)
    inv_freq[k] = 1.0 / std::pow(600000.0, (2.0 * k) / 64.0);
  std::vector<float> mllm_rope_host(static_cast<std::size_t>(seq_len) * 128,
                                    0.0F);
  for (int row = 0; row < seq_len; ++row) {
    for (int k = 0; k < 32; ++k) {
      const int axis = (k < 24) ? ((k % 2 == 0) ? 1 : 2) : 0;
      const double angle = static_cast<double>(pos[row][axis]) * inv_freq[k];
      mllm_rope_host[static_cast<std::size_t>(row) * 128 + k * 2] =
          static_cast<float>(std::cos(angle));
      mllm_rope_host[static_cast<std::size_t>(row) * 128 + k * 2 + 1] =
          static_cast<float>(std::sin(angle));
    }
  }
  const auto mllm_rope = rt.UploadFloat(mllm_rope_host, seq_len, 128);

  std::vector<int> causal_host(static_cast<std::size_t>(seq_len));
  std::iota(causal_host.begin(), causal_host.end(), 1);
  const auto causal_limits = rt.UploadInt32(causal_host);

  auto x = rt.Embed("te.thinker.embed_tokens.weight", ids);
  x = rt.ReplaceSpan(x, rt.Weight("te.query_tokens"), query_start);

  Matrix h5, h12;
  const auto& w = rt.weights();
  for (int layer = 0; layer < 20; ++layer) {
    Cancel(cancelled);
    if (layer == 5)
      h5 = x.Slice(0, orig_len);
    else if (layer == 12)
      h12 = x.Slice(0, orig_len);

    const std::string p = "te.thinker.layers." + std::to_string(layer);
    const auto ln1 = rt.RmsNorm(x, p + ".input_layernorm.weight", 1e-6F);
    const auto qkv = rt.Linear(ln1, p + ".attention.query_key_value");
    const auto q = rt.SliceCols(qkv, 0, 2048);
    const auto k = rt.SliceCols(qkv, 2048, 512);
    const auto v = rt.SliceCols(qkv, 2560, 512);
    const auto attn = rt.Attend128(
        q, k, v, 16, 4, p + ".attention.q_norm.weight",
        p + ".attention.k_norm.weight", 1e-6F, &mllm_rope,
        RotaryKind::kSplitPartial64, &causal_limits);
    x = rt.Add(x, rt.Linear(attn, p + ".attention.dense"));

    const auto ln2 = rt.RmsNorm(x, p + ".post_attention_layernorm.weight", 1e-6F);
    if (layer == 0) {
      const auto g = rt.Linear(ln2, p + ".mlp.gate_proj");
      const auto u = rt.Linear(ln2, p + ".mlp.up_proj");
      x = rt.Add(x, rt.Linear(rt.SwiGlu(g, u), p + ".mlp.down_proj"));
    } else {
      const std::string gate_w =
          w.Contains(p + ".mlp.gate.proj.weight") ? (p + ".mlp.gate.proj.weight")
                                                  : (p + ".mlp.gate.weight");
      const std::string img_gate_w =
          w.Contains(p + ".mlp.image_gate.proj.weight")
              ? (p + ".mlp.image_gate.proj.weight")
              : (p + ".mlp.image_gate.weight");
      const auto text_logits = rt.DownloadFloat(rt.LinearFloat(ln2, gate_w));
      const auto img_logits = rt.DownloadFloat(rt.LinearFloat(ln2, img_gate_w));
      const auto text_bias = ReadHostFloat1D(w, p + ".mlp.gate.expert_bias");
      const auto img_bias =
          ReadHostFloat1D(w, p + ".mlp.image_gate.expert_bias");
      const auto routes = RouteMoeLayer(text_logits, text_bias, img_logits,
                                        img_bias, seq_len, query_start,
                                        query_end);

      auto moe_acc = rt.NewFloat(seq_len, 2048);
      rt.ZeroFloat(moe_acc);
      const std::string stacked_gu = p + ".mlp.experts.gate_up_proj.weight";
      const std::string stacked_dn = p + ".mlp.experts.down_proj.weight";
      const bool has_stacked = w.Contains(stacked_gu);

      // Pack all active expert routing indices and weights into one H2D upload
      // instead of syncing per expert.
      std::vector<int> all_indices;
      std::vector<float> all_weights;
      std::array<int, 256> expert_offsets{};
      const std::size_t total_routes = static_cast<std::size_t>(seq_len) * 8;
      all_indices.reserve(total_routes);
      all_weights.reserve(total_routes);
      for (int e = 0; e < 256; ++e) {
        expert_offsets[e] = static_cast<int>(all_indices.size());
        all_indices.insert(all_indices.end(), routes[e].token_ids.begin(),
                           routes[e].token_ids.end());
        all_weights.insert(all_weights.end(), routes[e].weights.begin(),
                           routes[e].weights.end());
      }
      const auto dev_indices = rt.UploadInt32(all_indices);
      const auto dev_weights =
          rt.UploadFloat(all_weights, 1, static_cast<int>(all_weights.size()));
      const int* idx_ptr = reinterpret_cast<const int*>(dev_indices.data);
      const float* wt_ptr = dev_weights.data;

      for (int e = 0; e < 256; ++e) {
        const int count = static_cast<int>(routes[e].token_ids.size());
        if (count == 0)
          continue;
        const int off = expert_offsets[e];
        const auto sub_x = rt.GatherRowsDev(ln2, idx_ptr + off, count);
        Matrix sub_out;
        if (has_stacked) {
          const auto w_gu = rt.LoadExpertSlice(stacked_gu, e, 1024, 2048);
          const auto w_dn = rt.LoadExpertSlice(stacked_dn, e, 2048, 512);
          sub_out =
              rt.LinearMat(rt.SwiGluChunked(rt.LinearMat(sub_x, w_gu)), w_dn);
        } else {
          const std::string ep = p + ".mlp.experts." + std::to_string(e);
          const auto g = rt.Linear(sub_x, ep + ".gate_proj");
          const auto u = rt.Linear(sub_x, ep + ".up_proj");
          sub_out = rt.Linear(rt.SwiGlu(g, u), ep + ".down_proj");
        }
        rt.ScatterAddWeightedBatched(moe_acc, sub_out, idx_ptr + off,
                                     wt_ptr + off, count);
      }
      rt.SyncStream();
      const auto sg = rt.Linear(ln2, p + ".mlp.shared_experts.gate_proj");
      const auto su = rt.Linear(ln2, p + ".mlp.shared_experts.up_proj");
      const auto shared_out =
          rt.Linear(rt.SwiGlu(sg, su), p + ".mlp.shared_experts.down_proj");
      x = rt.Add(x, rt.Add(rt.FloatToBf16(moe_acc), shared_out));
    }
    std::ostringstream msg;
    msg << "event=prompt_mllm layer=" << (layer + 1) << "/20 elapsed_ms="
        << std::fixed << std::setprecision(0) << Milliseconds(encode_start);
    LogProgress(msg.str());
  }

  x = rt.RmsNorm(x, "te.thinker.norm.weight", 1e-6F);
  const Matrix h20 = x.Slice(0, orig_len);

  // Path 1: DirectVLM condition from layers [5, 12, 20] -> [orig_len, 3840].
  const std::array<Matrix, 3> taps{h5, h12, h20};
  const auto concat_taps = rt.ConcatCols(taps);
  const auto cap_feats_2 = rt.Linear(
      rt.RmsNorm(concat_taps, "te.proj_directvlm.0.weight", 1e-5F),
      "te.proj_directvlm.1");

  // Path 2: 256 learnable query tokens -> proj_in -> 28L non-causal Qwen2-1.5B
  // connector -> proj_out -> [256, 2560].
  auto c = rt.Linear(x.Slice(query_start, kNumQueryTokens), "te.proj_in");
  std::array<double, 64> conn_inv_freq{};
  for (int k = 0; k < 64; ++k)
    conn_inv_freq[k] = 1.0 / std::pow(1000000.0, (2.0 * k) / 128.0);
  std::vector<float> conn_rope_host(
      static_cast<std::size_t>(kNumQueryTokens) * 128);
  for (int row = 0; row < kNumQueryTokens; ++row) {
    for (int k = 0; k < 64; ++k) {
      const double angle = static_cast<double>(row) * conn_inv_freq[k];
      conn_rope_host[static_cast<std::size_t>(row) * 128 + k * 2] =
          static_cast<float>(std::cos(angle));
      conn_rope_host[static_cast<std::size_t>(row) * 128 + k * 2 + 1] =
          static_cast<float>(std::sin(angle));
    }
  }
  const auto conn_rope = rt.UploadFloat(conn_rope_host, kNumQueryTokens, 128);
  const auto conn_start = Clock::now();
  LogProgress("event=prompt_connector_started layers=28");

  for (int layer = 0; layer < 28; ++layer) {
    Cancel(cancelled);
    const std::string p = "te.connector.layers." + std::to_string(layer);
    const auto ln1 = rt.RmsNorm(c, p + ".input_layernorm.weight", 1e-6F);
    const auto q = rt.Linear(ln1, p + ".self_attn.q_proj");
    const auto k = rt.Linear(ln1, p + ".self_attn.k_proj");
    const auto v = rt.Linear(ln1, p + ".self_attn.v_proj");
    const auto attn = rt.Attend128(q, k, v, 12, 2, "", "", 1e-6F, &conn_rope,
                                   RotaryKind::kSplitFull128, nullptr);
    c = rt.Add(c, rt.Linear(attn, p + ".self_attn.o_proj"));

    const auto ln2 = rt.RmsNorm(c, p + ".post_attention_layernorm.weight", 1e-6F);
    const auto g = rt.Linear(ln2, p + ".mlp.gate_proj");
    const auto u = rt.Linear(ln2, p + ".mlp.up_proj");
    c = rt.Add(c, rt.Linear(rt.SwiGlu(g, u), p + ".mlp.down_proj"));
  }
  c = rt.RmsNorm(c, "te.connector.norm.weight", 1e-6F);
  const auto cap_feats = rt.Linear(c, "te.proj_out");
  rt.SyncStream();
  {
    std::ostringstream msg;
    msg << "event=prompt_connector_done layers=28 connector_ms=" << std::fixed
        << std::setprecision(0) << Milliseconds(conn_start)
        << " total_prompt_ms=" << Milliseconds(encode_start);
    LogProgress(msg.str());
  }

  return {cap_feats, cap_feats_2, prompt_text};
}

// 3D RoPE table for S3-DiT (axes_dims = [32, 48, 48], theta = 256.0).
// Returns [positions.size(), 128] floats storing (cos, sin) for each of 64 pairs.
FloatBuffer BuildDitRope(Runtime& rt,
                         const std::vector<std::array<int, 3>>& positions) {
  constexpr std::array<int, 3> kAxesDims{32, 48, 48};
  std::array<double, 64> freqs{};
  int idx = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const int d = kAxesDims[axis];
    for (int k = 0; k < d; k += 2)
      freqs[idx++] = 1.0 / std::pow(256.0, static_cast<double>(k) / d);
  }
  std::vector<float> table(positions.size() * 128);
  for (std::size_t row = 0; row < positions.size(); ++row) {
    int p = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const int pairs = kAxesDims[axis] / 2;
      const double coord = static_cast<double>(positions[row][axis]);
      for (int j = 0; j < pairs; ++j, ++p) {
        const double angle = coord * freqs[p];
        table[row * 128 + p * 2] = static_cast<float>(std::cos(angle));
        table[row * 128 + p * 2 + 1] = static_cast<float>(std::sin(angle));
      }
    }
  }
  return rt.UploadFloat(table, static_cast<int>(positions.size()), 128);
}

Matrix RunDitBlock(Runtime& rt, const Matrix& x, const FloatBuffer& rope,
                   const Matrix* adaln, const std::string& prefix,
                   bool comfy_layout) {
  Matrix h;
  Matrix mod;
  if (adaln != nullptr) {
    mod = rt.Linear(*adaln, prefix + ".adaLN_modulation.0");
    h = rt.RmsNormModScale(x, prefix + ".attention_norm1.weight", mod, 0, 1e-5F);
  } else {
    h = rt.RmsNorm(x, prefix + ".attention_norm1.weight", 1e-5F);
  }

  Matrix q, k, v;
  std::string q_norm, k_norm, out_proj;
  if (comfy_layout) {
    const auto qkv = rt.Linear(h, prefix + ".attention.qkv");
    q = rt.SliceCols(qkv, 0, 3840);
    k = rt.SliceCols(qkv, 3840, 3840);
    v = rt.SliceCols(qkv, 7680, 3840);
    q_norm = prefix + ".attention.q_norm.weight";
    k_norm = prefix + ".attention.k_norm.weight";
    out_proj = prefix + ".attention.out";
  } else {
    q = rt.Linear(h, prefix + ".attention.to_q");
    k = rt.Linear(h, prefix + ".attention.to_k");
    v = rt.Linear(h, prefix + ".attention.to_v");
    q_norm = prefix + ".attention.norm_q.weight";
    k_norm = prefix + ".attention.norm_k.weight";
    out_proj = prefix + ".attention.to_out.0";
  }

  const auto attn = rt.Attend128(q, k, v, 30, 30, q_norm, k_norm, 1e-5F, &rope,
                                 RotaryKind::kAdjacentComplex128, nullptr);
  const auto attn_proj =
      rt.RmsNorm(rt.Linear(attn, out_proj), prefix + ".attention_norm2.weight",
                 1e-5F);
  const Matrix after_attn =
      adaln ? rt.AddTanhGated(x, mod, 3840, attn_proj) : rt.Add(x, attn_proj);

  const Matrix ffn_in =
      adaln ? rt.RmsNormModScale(after_attn, prefix + ".ffn_norm1.weight", mod,
                                 2 * 3840, 1e-5F)
            : rt.RmsNorm(after_attn, prefix + ".ffn_norm1.weight", 1e-5F);
  const auto w1 = rt.Linear(ffn_in, prefix + ".feed_forward.w1");
  const auto w3 = rt.Linear(ffn_in, prefix + ".feed_forward.w3");
  const auto ffn = rt.RmsNorm(
      rt.Linear(rt.SwiGlu(w1, w3), prefix + ".feed_forward.w2"),
      prefix + ".ffn_norm2.weight", 1e-5F);
  return adaln ? rt.AddTanhGated(after_attn, mod, 3 * 3840, ffn)
               : rt.Add(after_attn, ffn);
}

Matrix EmbedTimestep(Runtime& rt, float sigma) {
  // pipeline.py: timestep = (1000 - t) / 1000 = 1 - sigma; transformer scales
  // by t_scale = 1000.0 -> t_scaled = (1 - sigma) * 1000.0.
  const float t_scaled = (1.0F - sigma) * 1000.0F;
  constexpr int kHalf = 128;
  std::vector<float> freq_emb(256);
  const double neg_log = -std::log(10000.0);
  for (int k = 0; k < kHalf; ++k) {
    const double f = std::exp(neg_log * static_cast<double>(k) / kHalf);
    const double arg = static_cast<double>(t_scaled) * f;
    freq_emb[k] = static_cast<float>(std::cos(arg));
    freq_emb[k + kHalf] = static_cast<float>(std::sin(arg));
  }
  const auto t_in = rt.Upload(freq_emb, 1, 256);
  const auto h = rt.Silu(rt.Linear(t_in, "transformer.t_embedder.mlp.0"));
  return rt.Linear(h, "transformer.t_embedder.mlp.2");
}

struct PreparedContext {
  Matrix refined_cap;
  FloatBuffer x_rope;
  FloatBuffer unified_rope;
  int n_img{0};
  int cap_len{0};
};

PreparedContext PrepareDitContext(Runtime& rt, const PromptCondition& cond,
                                  int lat_h, int lat_w,
                                  const CancellationCheck& cancelled) {
  const bool comfy = rt.weights().IsComfyTransformer();
  const auto cap1 = rt.Linear(
      rt.RmsNorm(cond.cap_feats, "transformer.cap_embedder.0.weight", 1e-5F),
      "transformer.cap_embedder.1");
  const std::array<Matrix, 2> cap_parts{cap1, cond.cap_feats_2};
  Matrix cap = rt.ConcatRows(cap_parts);
  const int cap_ori_len = cap.rows;
  const int cap_pad_len = (32 - (cap_ori_len % 32)) % 32;

  std::vector<std::array<int, 3>> cap_pos(
      static_cast<std::size_t>(cap_ori_len));
  for (int i = 0; i < cap_ori_len; ++i)
    cap_pos[i] = {1 + i, 0, 0};
  const auto cap_rope = BuildDitRope(rt, cap_pos);

  for (int i = 0; i < 2; ++i) {
    Cancel(cancelled);
    cap = RunDitBlock(rt, cap, cap_rope, nullptr,
                      "transformer.context_refiner." + std::to_string(i), comfy);
  }

  const int h_tok = lat_h / 2;
  const int w_tok = lat_w / 2;
  const int n_img = h_tok * w_tok;
  const int img_t_start = cap_ori_len + cap_pad_len + 1;
  std::vector<std::array<int, 3>> img_pos;
  img_pos.reserve(static_cast<std::size_t>(n_img));
  for (int y = 0; y < h_tok; ++y)
    for (int x = 0; x < w_tok; ++x)
      img_pos.push_back({img_t_start, y, x});
  const auto x_rope = BuildDitRope(rt, img_pos);

  std::vector<std::array<int, 3>> unified_pos;
  unified_pos.reserve(img_pos.size() + cap_pos.size());
  unified_pos.insert(unified_pos.end(), img_pos.begin(), img_pos.end());
  unified_pos.insert(unified_pos.end(), cap_pos.begin(), cap_pos.end());
  const auto unified_rope = BuildDitRope(rt, unified_pos);

  return {cap, x_rope, unified_rope, n_img, cap_ori_len};
}

FloatBuffer RunDitStep(Runtime& rt, const FloatBuffer& latent,
                       const PreparedContext& ctx, float sigma, int lat_h,
                       int lat_w, const CancellationCheck& cancelled) {
  const bool comfy = rt.weights().IsComfyTransformer();
  const std::string x_embed_name =
      comfy ? "transformer.x_embedder" : "transformer.all_x_embedder.2-1";
  const std::string final_name =
      comfy ? "transformer.final_layer" : "transformer.all_final_layer.2-1";

  const auto adaln = EmbedTimestep(rt, sigma);
  auto x = rt.Linear(rt.Patchify2x2(latent, lat_h, lat_w), x_embed_name);
  for (int i = 0; i < 2; ++i) {
    Cancel(cancelled);
    x = RunDitBlock(rt, x, ctx.x_rope, &adaln,
                    "transformer.noise_refiner." + std::to_string(i), comfy);
  }
  const std::array<Matrix, 2> parts{x, ctx.refined_cap};
  Matrix u = rt.ConcatRows(parts);
  for (int layer = 0; layer < 30; ++layer) {
    Cancel(cancelled);
    u = RunDitBlock(rt, u, ctx.unified_rope, &adaln,
                    "transformer.layers." + std::to_string(layer), comfy);
  }
  const auto scale =
      rt.Linear(rt.Silu(adaln), final_name + ".adaLN_modulation.1");
  const auto final_in =
      rt.LayerNormNoAffineModScale(u.Slice(0, ctx.n_img), scale, 1e-6F);
  const auto pred_tokens = rt.Linear(final_in, final_name + ".linear");
  return rt.Unpatchify2x2(pred_tokens, lat_h, lat_w);
}

// AutoencoderKLQwenImage (4-channel RGBA) VAE helpers.
Matrix VaeResidual(Runtime& rt, const Matrix& x, int height, int width,
                   const std::string& name) {
  Matrix shortcut = x;
  if (rt.weights().Contains(name + ".conv_shortcut.weight"))
    shortcut = rt.Conv(x, height, width, name + ".conv_shortcut");
  const auto h =
      rt.Conv(x, height, width, name + ".conv1", {.norm = name + ".norm1"});
  return rt.Conv(h, height, width, name + ".conv2",
                 {.norm = name + ".norm2", .residual = shortcut});
}

Matrix VaeMid(Runtime& rt, const Matrix& x, int height, int width,
              const std::string& p) {
  auto h = VaeResidual(rt, x, height, width, p + ".resnets.0");
  const int c = h.cols;
  const auto normed = rt.VaeNorm(h, p + ".attentions.0.norm.gamma");
  const auto qkv = rt.Conv(normed, height, width, p + ".attentions.0.to_qkv");
  const auto attn = rt.SingleHeadAttention(rt.SliceCols(qkv, 0, c),
                                           rt.SliceCols(qkv, c, c),
                                           rt.SliceCols(qkv, c * 2, c));
  h = rt.Conv(attn, height, width, p + ".attentions.0.proj", {.residual = h});
  return VaeResidual(rt, h, height, width, p + ".resnets.1");
}

Image DecodeVae(Runtime& rt, const FloatBuffer& latent, int lat_h, int lat_w,
                const CancellationCheck& cancelled) {
  int h = lat_h, w = lat_w;
  auto x = rt.LatentToVaeInput(latent, rt.weights().VaeScalingFactor(),
                               rt.weights().VaeShiftFactor());
  x = rt.Conv(x, h, w, "vae.post_quant_conv");
  x = rt.Conv(x, h, w, "vae.decoder.conv_in");
  x = VaeMid(rt, x, h, w, "vae.decoder.mid_block");
  for (int block = 0; block < 4; ++block) {
    Cancel(cancelled);
    const std::string p = "vae.decoder.up_blocks." + std::to_string(block);
    for (int layer = 0; layer < 3; ++layer)
      x = VaeResidual(rt, x, h, w, p + ".resnets." + std::to_string(layer));
    if (block < 3) {
      x = rt.Conv(x, h, w, p + ".upsamplers.0.resample.1",
                  {.sampling = Sampling::kDouble});
      h *= 2;
      w *= 2;
    }
  }
  x = rt.Conv(x, h, w, "vae.decoder.conv_out", {.norm = "vae.decoder.norm_out"});
  return {w, h, rt.DownloadPixels(x)};
}

FloatBuffer EncodeVae(Runtime& rt, const Image& image,
                      const CancellationCheck& cancelled) {
  int h = image.height, w = image.width;
  auto x = rt.Conv(rt.UploadPixels(image.rgba), h, w, "vae.encoder.conv_in");
  // QwenImageEncoder3d flat down_blocks:
  //   0,1: res; 2: down; 3,4: res; 5: down; 6,7: res; 8: down; 9,10: res
  for (int idx = 0; idx < 11; ++idx) {
    Cancel(cancelled);
    const std::string p = "vae.encoder.down_blocks." + std::to_string(idx);
    if (idx == 2 || idx == 5 || idx == 8) {
      x = rt.Conv(x, h, w, p + ".resample.1", {.sampling = Sampling::kHalf});
      h /= 2;
      w /= 2;
    } else {
      x = VaeResidual(rt, x, h, w, p);
    }
  }
  x = VaeMid(rt, x, h, w, "vae.encoder.mid_block");
  x = rt.Conv(x, h, w, "vae.encoder.conv_out", {.norm = "vae.encoder.norm_out"});
  x = rt.Conv(x, h, w, "vae.quant_conv");
  return rt.VaeOutputToLatent(x, rt.weights().VaeScalingFactor(),
                              rt.weights().VaeShiftFactor());
}

void CompositeOpaqueWhite(Image& image) {
  for (std::size_t i = 0; i < image.rgba.size(); i += 4) {
    const int alpha = image.rgba[i + 3];
    for (int c = 0; c < 3; ++c) {
      const int v = image.rgba[i + c] * alpha + 255 * (255 - alpha) + 128;
      image.rgba[i + c] = static_cast<std::uint8_t>((v + (v >> 8)) >> 8);
    }
    image.rgba[i + 3] = 255;
  }
}

}  // namespace

struct Model::Impl {
  Weights weights;
  Tokenizer tokenizer;
  std::map<std::string, LoraAdapter, std::less<>> loras;
  Runtime runtime;
  std::mutex mutex;
  std::optional<std::vector<Lora>> installed{std::in_place};
  std::vector<Lora> active;
  mutable std::mutex active_mutex;
  std::atomic<bool> device_lost{false};
  std::optional<PromptCondition> cached_prompt;

  explicit Impl(const std::filesystem::path& root)
      : weights(root), tokenizer(root), runtime(weights) {}

  double SelectLoras(const std::vector<Lora>& requested,
                     const CancellationCheck& cancelled) {
    std::vector<Lora> selected;
    for (const auto& lora : requested) {
      if (!loras.contains(lora.name))
        throw std::invalid_argument("unknown LoRA adapter " + lora.name);
      if (lora.scale != 0.0F)
        selected.push_back(lora);
    }
    if (installed.has_value() && installed->size() == selected.size()) {
      bool same = true;
      for (std::size_t i = 0; i < selected.size(); ++i) {
        if ((*installed)[i].name != selected[i].name ||
            (*installed)[i].scale != selected[i].scale) {
          same = false;
          break;
        }
      }
      if (same)
        return 0.0;
    }
    const auto start = Clock::now();
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms;
    for (const auto& lora : selected) {
      const auto it = loras.find(lora.name);
      for (const auto& patch : it->second.patches())
        terms[patch.target].push_back({&patch, static_cast<float>(lora.scale)});
    }
    installed.reset();
    const auto changed = runtime.SetLoras(std::move(terms));
    if (!changed.empty()) {
      Cancel(cancelled);
      LogProgress("event=lora_merge_started targets=" +
                  std::to_string(changed.size()));
      runtime.ApplyLoraTargets(changed);
    }
    installed = selected;
    {
      std::lock_guard<std::mutex> lock(active_mutex);
      active = selected;
    }
    const double ms = Milliseconds(start);
    if (!changed.empty()) {
      std::ostringstream msg;
      msg << "event=lora_merge_done targets=" << changed.size()
          << " lora_ms=" << std::fixed << std::setprecision(1) << ms;
      LogProgress(msg.str());
    }
    return ms;
  }
};

Model::Model(const std::filesystem::path& root)
    : impl_(std::make_unique<Impl>(root)) {}

Model::~Model() = default;

LoraInfo Model::AddLora(const std::string& name,
                        const std::filesystem::path& path) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->loras.contains(name))
    throw std::invalid_argument("duplicate LoRA adapter " + name);
  const auto& weights = impl_->weights;
  LoraAdapter adapter(
      path,
      [&](std::string_view tensor) {
        return weights.Contains(tensor) ? weights.Get(tensor).shape
                                        : std::vector<int>{};
      },
      weights.IsComfyTransformer());
  std::set<std::string_view> targets;
  for (const auto& patch : adapter.patches())
    targets.insert(patch.target);
  LoraInfo info{adapter.format(), targets.size(), adapter.min_rank(),
                adapter.max_rank()};
  impl_->loras.emplace(name, std::move(adapter));
  return info;
}

std::vector<Lora> Model::ActiveLoras() const {
  std::lock_guard<std::mutex> lock(impl_->active_mutex);
  return impl_->active;
}

std::vector<std::uint32_t> Model::Tokenize(std::string_view text) const {
  return impl_->tokenizer.Encode(text);
}

const SamplingConfig& Model::sampling() const {
  return impl_->weights.Sampling();
}

bool Model::DeviceLost() const { return impl_->device_lost.load(); }

Result Model::Generate(const Request& request,
                       const CancellationCheck& cancelled) {
  ValidateRequest(request);
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto total_start = Clock::now();
  auto& rt = impl_->runtime;

  const int width = request.width;
  const int height = request.height;
  const int lat_h = height / 8;
  const int lat_w = width / 8;
  const int image_tokens = (lat_h / 2) * (lat_w / 2);
  const float cfg_scale = ResolveGuidance(request);
  const bool use_cfg = cfg_scale > 1.0F;
  const auto sigmas = impl_->weights.Sampling().DenoiseSigmas(
      request.steps, request.strength, image_tokens);
  const int steps = static_cast<int>(sigmas.size()) - 1;
  {
    std::ostringstream msg;
    msg << "event=started model=Ming-Image-0.2-Design size=" << width << "x"
        << height << " steps=" << steps << " guidance_scale=" << cfg_scale
        << " seed=" << request.seed;
    LogProgress(msg.str());
  }

  const double lora_ms = impl_->SelectLoras(request.loras, cancelled);

  // 1. Prompt encoding (cached if identical prompt).
  const auto prompt_start = Clock::now();
  PromptCondition pos_cond;
  if (impl_->cached_prompt && impl_->cached_prompt->prompt == request.prompt) {
    pos_cond = *impl_->cached_prompt;
    LogProgress("event=prompt_cache_hit");
  } else {
    pos_cond = EncodePrompt(rt, impl_->tokenizer, request.prompt, cancelled);
    impl_->cached_prompt = pos_cond;
  }
  std::optional<PromptCondition> neg_cond;
  if (use_cfg) {
    if (request.negative_prompt.empty()) {
      auto z1 = rt.NewFloat(pos_cond.cap_feats.rows, pos_cond.cap_feats.cols);
      rt.ZeroFloat(z1);
      auto z2 =
          rt.NewFloat(pos_cond.cap_feats_2.rows, pos_cond.cap_feats_2.cols);
      rt.ZeroFloat(z2);
      neg_cond = PromptCondition{rt.FloatToBf16(z1), rt.FloatToBf16(z2), ""};
    } else {
      LogProgress("event=negative_prompt_encode_started");
      neg_cond =
          EncodePrompt(rt, impl_->tokenizer, request.negative_prompt, cancelled);
    }
  }
  rt.Synchronize();
  const double prompt_ms = Milliseconds(prompt_start);
  {
    std::ostringstream msg;
    msg << "event=prompt_done prompt_ms=" << std::fixed << std::setprecision(1)
        << prompt_ms;
    LogProgress(msg.str());
  }

  // 2. Denoising
  const auto denoise_start = Clock::now();
  LogProgress("event=denoise_started size=" + std::to_string(width) + "x" +
              std::to_string(height) + " steps=" + std::to_string(steps) +
              " preparing_context=true");

  const auto pos_ctx =
      PrepareDitContext(rt, pos_cond, lat_h, lat_w, cancelled);
  std::optional<PreparedContext> neg_ctx;
  if (use_cfg)
    neg_ctx = PrepareDitContext(rt, *neg_cond, lat_h, lat_w, cancelled);

  // Deterministic Box-Muller Gaussian noise matching seed.
  const std::uint64_t noise_seed = InitialNoiseSeed(
      request.seed, request.images,
      request.init_image ? &*request.init_image : nullptr);
  std::mt19937_64 rng(noise_seed);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  const int lat_hw = lat_h * lat_w;
  std::vector<float> noise_host(static_cast<std::size_t>(16) * lat_hw);
  for (float& v : noise_host)
    v = dist(rng);
  auto latent = rt.UploadFloat(noise_host, 16, lat_hw);

  if (request.init_image && request.strength < 1.0) {
    LogProgress("event=init_image_encode_started");
    const Image resized = ResizeImage(*request.init_image, width, height);
    const auto clean = EncodeVae(rt, resized, cancelled);
    rt.MixNoise(latent, clean, sigmas.front());
  }

  for (int step = 0; step < steps; ++step) {
    Cancel(cancelled);
    const auto step_start = Clock::now();
    const float sigma = sigmas[static_cast<std::size_t>(step)];
    const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
    const float dt = sigma_next - sigma;
    auto pred =
        RunDitStep(rt, latent, pos_ctx, sigma, lat_h, lat_w, cancelled);
    if (use_cfg) {
      const auto neg_pred =
          RunDitStep(rt, latent, *neg_ctx, sigma, lat_h, lat_w, cancelled);
      pred = rt.CfgCombine(pred, neg_pred, cfg_scale);
    }
    rt.EulerStepNegated(latent, pred, dt);
    rt.Synchronize();
    const double step_ms = Milliseconds(step_start);
    const double elapsed_ms = Milliseconds(denoise_start);
    const double avg_ms = elapsed_ms / static_cast<double>(step + 1);
    const double eta_ms = avg_ms * static_cast<double>(steps - step - 1);
    std::ostringstream msg;
    msg << "event=denoise_step step=" << (step + 1) << "/" << steps
        << " sigma=" << std::fixed << std::setprecision(4) << sigma
        << " step_ms=" << std::setprecision(0) << step_ms
        << " elapsed_ms=" << elapsed_ms << " eta_ms=" << eta_ms;
    LogProgress(msg.str());
  }
  rt.Synchronize();
  const double denoise_ms = Milliseconds(denoise_start);

  // 3. RGBA VAE decode
  const auto vae_start = Clock::now();
  LogProgress("event=vae_decode_started");
  Image image = DecodeVae(rt, latent, lat_h, lat_w, cancelled);
  if (request.background == ext::ImageBackground::kOpaque)
    CompositeOpaqueWhite(image);
  rt.Synchronize();
  const double vae_ms = Milliseconds(vae_start);
  {
    std::ostringstream msg;
    msg << "event=vae_decode_done vae_ms=" << std::fixed << std::setprecision(1)
        << vae_ms;
    LogProgress(msg.str());
  }

  Metrics metrics{
      .prompt_ms = prompt_ms,
      .denoise_ms = denoise_ms,
      .vae_ms = vae_ms,
      .total_ms = Milliseconds(total_start),
      .resident_weight_bytes = rt.WeightBytes(),
      .steps = steps,
      .lora_ms = lora_ms,
      .guidance_scale = cfg_scale,
  };
  return {std::move(image), metrics};
}

}  // namespace gufo::models::ming_image_02
