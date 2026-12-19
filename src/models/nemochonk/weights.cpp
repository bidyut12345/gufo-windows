#include "src/models/nemochonk/weights.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

using Dims = std::vector<std::uint64_t>;

enum class Kind {
  kSmallF32,  // Widened to F32 if F16/BF16/Q8_0
  kMatrix,
};

std::string TypeLabel(GgmlType type) {
  const auto name = TypeName(type);
  return name == "UNKNOWN"
             ? "type " + std::to_string(static_cast<unsigned>(type))
             : std::string(name);
}

bool DimsMatch(std::span<const std::uint64_t> actual,
               std::span<const std::uint64_t> expected) {
  auto trim = [](std::span<const std::uint64_t> s) {
    while (s.size() > 1 && s.back() == 1) {
      s = s.subspan(0, s.size() - 1);
    }
    return s;
  };
  const auto a = trim(actual);
  const auto e = trim(expected);
  return std::equal(a.begin(), a.end(), e.begin(), e.end());
}

std::string ShapeText(std::span<const std::uint64_t> ne) {
  std::string text = "[";
  for (const auto d : ne) {
    text += (text.size() > 1 ? ", " : "") + std::to_string(d);
  }
  return text + "]";
}

float F16ToF32(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

class Binder {
public:
  explicit Binder(const core::GgufReader& reader) : reader_(reader) {}

  [[nodiscard]] const std::string& why() const { return why_; }
  [[nodiscard]] const std::unordered_set<std::string_view>& seen() const {
    return seen_;
  }
  [[nodiscard]] std::vector<std::shared_ptr<const std::vector<float>>>
  TakeWidened() {
    return std::move(widened_);
  }

  bool Take(TensorRef& out, const std::string& name, Kind kind,
            const Dims& ne) {
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr) {
      return Fail("missing tensor " + name);
    }
    return BindInfo(out, *info, name, kind, ne);
  }

  bool TakeOptional(TensorRef& out, const std::string& name, Kind kind,
                    const Dims& ne) {
    const auto* info = reader_.FindTensor(name);
    if (info == nullptr) {
      return true;
    }
    return BindInfo(out, *info, name, kind, ne);
  }

  bool BindInfo(TensorRef& out, const core::GgufTensorInfo& info_ref,
                const std::string& name, Kind kind, const Dims& ne) {
    const auto* info = &info_ref;
    const auto type = info->type;
    const bool allowed =
        kind == Kind::kSmallF32
            ? (type == GgmlType::kF32 || type == GgmlType::kF16 ||
               type == GgmlType::kBF16 || type == GgmlType::kQ8_0)
            : IsSupportedType(type);
    if (!allowed) {
      return Fail(name + " has unsupported type " + TypeLabel(type));
    }
    if (!DimsMatch(info->dimensions, ne)) {
      return Fail(name + " has shape " + ShapeText(info->dimensions) +
                  ", expected " + ShapeText(ne));
    }
    std::size_t size_bytes = info->size_bytes;
    if (!info->sized) {
      if (kind != Kind::kMatrix || !IsMxfp4Type(type)) {
        return Fail("unsized tensor " + name + " (" + TypeLabel(type) + ")");
      }
      const std::uint64_t elements = info->ElementCount();
      if (info->dimensions.front() % 32 != 0 || elements == 0 ||
          elements % 32 != 0) {
        return Fail("unsized MXFP4 tensor " + name + " has invalid alignment");
      }
      const std::uint64_t mxfp4_bytes = (elements / 32) * 17ULL;
      if (info->size_bytes < mxfp4_bytes) {
        return Fail("unsized MXFP4 tensor " + name + " is truncated");
      }
      size_bytes = static_cast<std::size_t>(mxfp4_bytes);
    }
    seen_.insert(info->name);
    out.type = type;
    out.data = info->data;
    out.size_bytes = size_bytes;
    out.n_dims = static_cast<std::uint32_t>(ne.size());
    out.ne = {1, 1, 1};
    for (std::size_t i = 0; i < ne.size() && i < 3; ++i) {
      out.ne[i] = ne[i];
    }

    if (kind == Kind::kSmallF32 && type != GgmlType::kF32) {
      const auto count = static_cast<std::size_t>(info->ElementCount());
      auto f = std::make_shared<std::vector<float>>(count);
      const auto* src = static_cast<const std::uint8_t*>(info->data);
      if (type == GgmlType::kF16) {
        if (info->size_bytes < count * 2)
          return Fail(name + " is truncated");
        for (std::size_t i = 0; i < count; ++i) {
          std::uint16_t h = 0;
          std::memcpy(&h, src + 2 * i, 2);
          (*f)[i] = F16ToF32(h);
        }
      } else if (type == GgmlType::kBF16) {
        if (info->size_bytes < count * 2)
          return Fail(name + " is truncated");
        for (std::size_t i = 0; i < count; ++i) {
          const std::uint32_t bits =
              static_cast<std::uint32_t>(src[2 * i]) << 16 |
              static_cast<std::uint32_t>(src[2 * i + 1]) << 24;
          std::memcpy(&(*f)[i], &bits, 4);
        }
      } else if (type == GgmlType::kQ8_0) {
        constexpr std::size_t kQ8Elems = 32;
        constexpr std::size_t kQ8Bytes = 34;
        if (count % kQ8Elems != 0 ||
            info->size_bytes < (count / kQ8Elems) * kQ8Bytes) {
          return Fail(name + " Q8_0 shape/size invalid");
        }
        for (std::size_t b = 0; b < count / kQ8Elems; ++b) {
          const auto* blk = src + b * kQ8Bytes;
          std::uint16_t h = 0;
          std::memcpy(&h, blk, 2);
          const float scale = F16ToF32(h);
          for (std::size_t j = 0; j < kQ8Elems; ++j) {
            (*f)[b * kQ8Elems + j] =
                scale * static_cast<float>(static_cast<std::int8_t>(blk[2 + j]));
          }
        }
      }
      out.type = GgmlType::kF32;
      out.data = f->data();
      out.size_bytes = count * sizeof(float);
      widened_.push_back(std::move(f));
    }
    return true;
  }

  bool Fail(std::string msg) {
    if (why_.empty())
      why_ = std::move(msg);
    return false;
  }

private:
  const core::GgufReader& reader_;
  std::string why_;
  std::unordered_set<std::string_view> seen_;
  std::vector<std::shared_ptr<const std::vector<float>>> widened_;
};

}  // namespace

std::optional<NemoChonkWeights> NemoChonkWeights::Bind(
    const core::GgufReader& reader, std::string* why) {
  NemoChonkWeights w;
  if (!ParseConfig(reader, &w.config, why)) {
    return std::nullopt;
  }
  const auto& c = w.config;
  Binder b(reader);
  const auto fail = [&]() -> std::optional<NemoChonkWeights> {
    if (why != nullptr)
      *why = b.why();
    return std::nullopt;
  };

  if (!b.Take(w.token_embd, "token_embd.weight", Kind::kMatrix,
              {c.n_embd, c.n_vocab}) ||
      !b.Take(w.output, "output.weight", Kind::kMatrix,
              {c.n_embd, c.n_vocab}) ||
      !b.Take(w.output_norm, "output_norm.weight", Kind::kSmallF32,
              {c.n_embd}) ||
      !b.Take(w.hc_head_read, "hc_head_read.weight", Kind::kSmallF32,
              {c.hc_mult})) {
    return fail();
  }

  w.layers.resize(c.n_layer);
  for (std::uint32_t i = 0; i < c.n_layer; ++i) {
    auto& l = w.layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    l.is_recr = c.is_recr[i];
    l.has_moe = (c.n_ff_exp[i] > 0);
    l.has_ffn = (c.n_ff[i] > 0 || l.has_moe);

    if (!b.Take(l.attn_norm, p + "attn_norm.weight", Kind::kSmallF32,
                {c.n_embd}) ||
        !b.Take(l.hc_attn_read, p + "hc_attn_read.weight", Kind::kSmallF32,
                {c.hc_mult}) ||
        !b.Take(l.hc_attn_write, p + "hc_attn_write.weight", Kind::kSmallF32,
                {c.hc_mult}) ||
        !b.Take(l.hc_attn_mix, p + "hc_attn_mix.weight", Kind::kSmallF32,
                {c.hc_mult, c.hc_mult})) {
      return fail();
    }

    if (l.is_recr) {
      const std::uint64_t h = c.ssm_n_group;
      const std::uint64_t d = c.ssm_d_state * h;
      const std::uint64_t v = c.ssm_d_inner;
      const std::uint64_t r = c.ssm_householder_count;
      const std::uint64_t k = c.ssm_d_conv;
      if (!b.Take(l.attn_q, p + "attn_q.weight", Kind::kMatrix,
                  {c.n_embd, d}) ||
          !b.Take(l.attn_k, p + "attn_k.weight", Kind::kMatrix,
                  {c.n_embd, d * r}) ||
          !b.Take(l.attn_v, p + "attn_v.weight", Kind::kMatrix,
                  {c.n_embd, v * r}) ||
          !b.Take(l.attn_output, p + "attn_output.weight", Kind::kMatrix,
                  {v, c.n_embd}) ||
          !b.Take(l.attn_gate, p + "attn_gate.weight", Kind::kMatrix,
                  {c.n_embd, v}) ||
          !b.Take(l.ssm_conv1d, p + "ssm_conv1d.weight", Kind::kSmallF32,
                  {k, d + r * (d + v)}) ||
          !b.Take(l.ssm_alpha, p + "ssm_alpha.weight", Kind::kMatrix,
                  {c.n_embd, h}) ||
          !b.Take(l.ssm_beta, p + "ssm_beta.weight", Kind::kMatrix,
                  {c.n_embd, h * r}) ||
          !b.Take(l.ssm_a, p + "ssm_a.weight", Kind::kSmallF32, {h}) ||
          !b.Take(l.ssm_dt_b, p + "ssm_dt.bias", Kind::kSmallF32, {h}) ||
          !b.Take(l.ssm_norm, p + "ssm_norm.weight", Kind::kSmallF32, {v})) {
        return fail();
      }
    } else {
      const std::uint64_t ih = c.indexer_n_head;
      const std::uint64_t id = c.indexer_head_size;
      const std::uint64_t qdim = std::uint64_t{c.n_head} * c.head_dim_k;
      const std::uint64_t kdim = c.head_dim_k;
      const std::uint64_t vdim = c.head_dim_v;
      if (!b.Take(l.attn_q, p + "attn_q.weight", Kind::kMatrix,
                  {c.n_embd, qdim}) ||
          !b.Take(l.attn_k, p + "attn_k.weight", Kind::kMatrix,
                  {c.n_embd, kdim}) ||
          !b.Take(l.attn_v, p + "attn_v.weight", Kind::kMatrix,
                  {c.n_embd, vdim}) ||
          !b.Take(l.attn_output, p + "attn_output.weight", Kind::kMatrix,
                  {std::uint64_t{c.n_head} * c.head_dim_v, c.n_embd}) ||
          !b.Take(l.indexer_q_norm, p + "indexer.q_norm.weight", Kind::kSmallF32,
                  {c.n_embd}) ||
          !b.Take(l.indexer_q_norm_b, p + "indexer.q_norm.bias", Kind::kSmallF32,
                  {c.n_embd}) ||
          !b.Take(l.indexer_k_norm, p + "indexer.k_norm.weight", Kind::kSmallF32,
                  {id}) ||
          !b.Take(l.indexer_k_norm_b, p + "indexer.k_norm.bias", Kind::kSmallF32,
                  {id}) ||
          !b.Take(l.indexer_attn_q_b, p + "indexer.attn_q_b.weight",
                  Kind::kMatrix, {c.n_embd, id * ih}) ||
          !b.Take(l.indexer_attn_k, p + "indexer.attn_k.weight", Kind::kMatrix,
                  {c.n_embd, id}) ||
          !b.Take(l.indexer_proj, p + "indexer.proj.weight", Kind::kMatrix,
                  {c.n_embd, ih})) {
        return fail();
      }
    }

    if (!l.has_ffn) {
      continue;
    }

    if (!b.Take(l.ffn_norm, p + "ffn_norm.weight", Kind::kSmallF32,
                {c.n_embd}) ||
        !b.Take(l.hc_ffn_read, p + "hc_ffn_read.weight", Kind::kSmallF32,
                {c.hc_mult}) ||
        !b.Take(l.hc_ffn_write, p + "hc_ffn_write.weight", Kind::kSmallF32,
                {c.hc_mult}) ||
        !b.Take(l.hc_ffn_mix, p + "hc_ffn_mix.weight", Kind::kSmallF32,
                {c.hc_mult, c.hc_mult})) {
      return fail();
    }

    if (!l.has_moe) {
      if (!b.Take(l.ffn_up, p + "ffn_up.weight", Kind::kMatrix,
                  {c.n_embd, c.n_ff[i]}) ||
          !b.Take(l.ffn_down, p + "ffn_down.weight", Kind::kMatrix,
                  {c.n_ff[i], c.n_embd})) {
        return fail();
      }
    } else {
      const std::uint64_t lat = c.moe_latent_size;
      const std::uint64_t f = c.n_ff_exp[i];
      if (!b.Take(l.hc_moe_read, p + "hc_moe_read.weight", Kind::kSmallF32,
                  {c.hc_mult}) ||
          !b.Take(l.ffn_pre_exp_norm, p + "ffn_pre_exp_norm.weight",
                  Kind::kSmallF32, {c.n_embd}) ||
          !b.Take(l.ffn_gate_inp, p + "ffn_gate_inp.weight", Kind::kMatrix,
                  {c.n_embd, c.n_expert}) ||
          !b.Take(l.exp_probs_b, p + "exp_probs_b.bias", Kind::kSmallF32,
                  {c.n_expert}) ||
          !b.Take(l.ffn_latent_down, p + "ffn_latent_down.weight", Kind::kMatrix,
                  {c.n_embd, lat}) ||
          !b.Take(l.ffn_latent_up, p + "ffn_latent_up.weight", Kind::kMatrix,
                  {lat, c.n_embd}) ||
          !b.Take(l.ffn_routed_norm, p + "ffn_routed_norm.weight",
                  Kind::kSmallF32, {lat}) ||
          !b.Take(l.ffn_up_exps, p + "ffn_up_exps.weight", Kind::kMatrix,
                  {lat, f, c.n_expert}) ||
          !b.Take(l.ffn_down_exps, p + "ffn_down_exps.weight", Kind::kMatrix,
                  {f, lat, c.n_expert}) ||
          !b.Take(l.ffn_up_shexp, p + "ffn_up_shexp.weight", Kind::kMatrix,
                  {c.n_embd, f}) ||
          !b.Take(l.ffn_down_shexp, p + "ffn_down_shexp.weight", Kind::kMatrix,
                  {f, c.n_embd})) {
        return fail();
      }
    }
  }

  for (const auto& t : reader.GetTensors()) {
    if (!b.seen().contains(t.name)) {
      b.Fail("unexpected tensor " + std::string(t.name));
      return fail();
    }
  }

  w.widened = b.TakeWidened();
  return w;
}

std::optional<NemoChonkMtpWeights> NemoChonkMtpWeights::Bind(
    const core::GgufReader& reader, const NemoChonkConfig& main_cfg,
    std::string* why) {
  NemoChonkMtpWeights w;
  if (!ParseMtpConfig(reader, main_cfg, &w.config, why)) {
    return std::nullopt;
  }
  const auto& c = main_cfg;
  const std::uint32_t il = w.config.layer_index;
  const std::string p = "blk." + std::to_string(il) + ".";

  Binder b(reader);
  const auto fail = [&]() -> std::optional<NemoChonkMtpWeights> {
    if (why != nullptr)
      *why = b.why();
    return std::nullopt;
  };

  if (!b.TakeOptional(w.token_embd, "token_embd.weight", Kind::kMatrix,
                      {c.n_embd, c.n_vocab}) ||
      !b.TakeOptional(w.output, "output.weight", Kind::kMatrix,
                      {c.n_embd, c.n_vocab}) ||
      !b.Take(w.enorm, p + "nextn.enorm.weight", Kind::kSmallF32, {c.n_embd}) ||
      !b.Take(w.hnorm, p + "nextn.hnorm.weight", Kind::kSmallF32, {c.n_embd}) ||
      !b.Take(w.eh_proj, p + "nextn.eh_proj.weight", Kind::kMatrix,
              {std::uint64_t{2} * c.n_embd, c.n_embd}) ||
      !b.Take(w.shared_head_norm, p + "nextn.shared_head_norm.weight",
              Kind::kSmallF32, {c.n_embd}) ||
      !b.Take(w.attn_norm, p + "attn_norm.weight", Kind::kSmallF32,
              {c.n_embd})) {
    return fail();
  }

  const std::uint64_t ih = c.indexer_n_head;
  const std::uint64_t id = c.indexer_head_size;
  const std::uint64_t qdim = std::uint64_t{c.n_head} * c.head_dim_k;
  const std::uint64_t kdim = c.head_dim_k;
  const std::uint64_t vdim = c.head_dim_v;
  if (!b.Take(w.attn_q, p + "attn_q.weight", Kind::kMatrix,
              {c.n_embd, qdim}) ||
      !b.Take(w.attn_k, p + "attn_k.weight", Kind::kMatrix,
              {c.n_embd, kdim}) ||
      !b.Take(w.attn_v, p + "attn_v.weight", Kind::kMatrix,
              {c.n_embd, vdim}) ||
      !b.Take(w.attn_output, p + "attn_output.weight", Kind::kMatrix,
              {std::uint64_t{c.n_head} * c.head_dim_v, c.n_embd}) ||
      !b.Take(w.indexer_q_norm, p + "indexer.q_norm.weight", Kind::kSmallF32,
              {c.n_embd}) ||
      !b.Take(w.indexer_q_norm_b, p + "indexer.q_norm.bias", Kind::kSmallF32,
              {c.n_embd}) ||
      !b.Take(w.indexer_k_norm, p + "indexer.k_norm.weight", Kind::kSmallF32,
              {id}) ||
      !b.Take(w.indexer_k_norm_b, p + "indexer.k_norm.bias", Kind::kSmallF32,
              {id}) ||
      !b.Take(w.indexer_attn_q_b, p + "indexer.attn_q_b.weight", Kind::kMatrix,
              {c.n_embd, id * ih}) ||
      !b.Take(w.indexer_attn_k, p + "indexer.attn_k.weight", Kind::kMatrix,
              {c.n_embd, id}) ||
      !b.Take(w.indexer_proj, p + "indexer.proj.weight", Kind::kMatrix,
              {c.n_embd, ih})) {
    return fail();
  }

  const std::uint64_t lat = c.moe_latent_size;
  const std::uint64_t f = w.config.n_ff_exp;
  if (!b.Take(w.ffn_norm, p + "ffn_norm.weight", Kind::kSmallF32,
              {c.n_embd}) ||
      !b.TakeOptional(w.ffn_pre_exp_norm, p + "ffn_pre_exp_norm.weight",
                      Kind::kSmallF32, {c.n_embd}) ||
      !b.Take(w.ffn_gate_inp, p + "ffn_gate_inp.weight", Kind::kMatrix,
              {c.n_embd, c.n_expert}) ||
      !b.Take(w.exp_probs_b, p + "exp_probs_b.bias", Kind::kSmallF32,
              {c.n_expert}) ||
      !b.Take(w.ffn_latent_down, p + "ffn_latent_down.weight", Kind::kMatrix,
              {c.n_embd, lat}) ||
      !b.Take(w.ffn_latent_up, p + "ffn_latent_up.weight", Kind::kMatrix,
              {lat, c.n_embd}) ||
      !b.Take(w.ffn_routed_norm, p + "ffn_routed_norm.weight", Kind::kSmallF32,
              {lat}) ||
      !b.Take(w.ffn_up_exps, p + "ffn_up_exps.weight", Kind::kMatrix,
              {lat, f, c.n_expert}) ||
      !b.Take(w.ffn_down_exps, p + "ffn_down_exps.weight", Kind::kMatrix,
              {f, lat, c.n_expert}) ||
      !b.Take(w.ffn_up_shexp, p + "ffn_up_shexp.weight", Kind::kMatrix,
              {c.n_embd, f}) ||
      !b.Take(w.ffn_down_shexp, p + "ffn_down_shexp.weight", Kind::kMatrix,
              {f, c.n_embd})) {
    return fail();
  }

  for (const auto& t : reader.GetTensors()) {
    if (!b.seen().contains(t.name)) {
      b.Fail("unexpected tensor in MTP GGUF: " + std::string(t.name));
      return fail();
    }
  }

  w.widened = b.TakeWidened();
  return w;
}

}  // namespace gufo::models::nemochonk
