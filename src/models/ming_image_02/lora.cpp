#include "src/models/ming_image_02/lora.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::models::ming_image_02 {
namespace {

enum Role {
  kDown,
  kUp,
  kLokrW1,
  kLokrW2,
  kAlpha,
  kScale,
  kDiff,
  kDiffB,
  kRoles,
};

struct Suffix {
  std::string_view text;
  Role role;
  std::string_view layout;
};

constexpr Suffix kSuffixes[] = {
    {".lora_A.default.weight", kDown, "peft-default"},
    {".lora_B.default.weight", kUp, "peft-default"},
    {".lora_A.weight", kDown, "peft"},
    {".lora_B.weight", kUp, "peft"},
    {".lora_down.weight", kDown, "down-up"},
    {".lora_up.weight", kUp, "down-up"},
    {".lora.down.weight", kDown, "diffusers-legacy"},
    {".lora.up.weight", kUp, "diffusers-legacy"},
    {".lora_A", kDown, "peft-bare"},
    {".lora_B", kUp, "peft-bare"},
    {".lora_down", kDown, "down-up-bare"},
    {".lora_up", kUp, "down-up-bare"},
    {".lokr_w1", kLokrW1, "lokr"},
    {".lokr_w2", kLokrW2, "lokr"},
    {".alpha", kAlpha, ""},
    {".scale", kScale, ""},
    {".diff_b", kDiffB, ""},
    {".diff", kDiff, ""},
};

constexpr std::string_view kPrefixes[] = {
    "diffusion_model.transformer.",
    "base_model.model.transformer.",
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
};

std::optional<std::size_t> Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    return std::nullopt;
  return static_cast<std::size_t>(number);
}

[[noreturn]] void Fail(const std::filesystem::path& path, std::string_view key,
                       std::string_view reason) {
  throw std::runtime_error(
      path.string() + ": " +
      (key.empty() ? std::string() : std::string(key) + ": ") +
      std::string(reason));
}

std::size_t Elements(const LoraTensor& tensor) {
  std::size_t count = 1;
  for (int dim : tensor.shape)
    count *= static_cast<std::size_t>(dim);
  return count;
}

float ScalarFloat(const LoraTensor& tensor) {
  return LoraFloats(tensor, 0, 1)[0];
}

struct ModuleEntry {
  std::array<std::string, kRoles> keys;
  std::array<LoraTensor, kRoles> tensors;
};

struct TargetSlice {
  std::string target;
  int first_row{0};
  int rows{0};
  int cols{1};
};

std::string CanonicalModuleName(std::string_view module,
                                bool comfy_transformer) {
  std::string m(module);
  if (comfy_transformer) {
    if (m == "all_x_embedder.2-1")
      return "x_embedder";
    if (m.starts_with("all_final_layer.2-1."))
      return "final_layer." + m.substr(20);
    if (m.ends_with(".attention.to_out.0"))
      return m.substr(0, m.size() - 19) + ".attention.out";
    if (m.ends_with(".attention.norm_q"))
      return m.substr(0, m.size() - 17) + ".attention.q_norm";
    if (m.ends_with(".attention.norm_k"))
      return m.substr(0, m.size() - 17) + ".attention.k_norm";
    return m;
  }
  if (m == "x_embedder")
    return "all_x_embedder.2-1";
  if (m.starts_with("final_layer."))
    return "all_final_layer.2-1." + m.substr(12);
  if (m.ends_with(".attention.out"))
    return m.substr(0, m.size() - 14) + ".attention.to_out.0";
  if (m.ends_with(".attention.q_norm"))
    return m.substr(0, m.size() - 17) + ".attention.norm_q";
  if (m.ends_with(".attention.k_norm"))
    return m.substr(0, m.size() - 17) + ".attention.norm_k";
  return m;
}

std::vector<TargetSlice> ResolveTargets(const std::string& module,
                                        bool is_bias,
                                        const LoraAdapter::BaseShape& base,
                                        bool comfy_transformer) {
  const std::string canon = CanonicalModuleName(module, comfy_transformer);
  const std::string ext = is_bias ? ".bias" : ".weight";

  // Split fused ComfyUI `.attention.qkv` onto Diffusers `to_q`/`to_k`/`to_v`.
  if (!comfy_transformer && !is_bias && canon.ends_with(".attention.qkv")) {
    const std::string attn = canon.substr(0, canon.size() - 4);
    const std::array<std::string, 3> names{
        "transformer." + attn + ".to_q.weight",
        "transformer." + attn + ".to_k.weight",
        "transformer." + attn + ".to_v.weight",
    };
    std::vector<TargetSlice> out;
    int offset = 0;
    for (const auto& name : names) {
      const auto sh = base(name);
      if (sh.size() != 2)
        return {};
      out.push_back({name, offset, sh[0], sh[1]});
      offset += sh[0];
    }
    return out;
  }

  const std::string target = "transformer." + canon + ext;
  const auto sh = base(target);
  if (sh.empty())
    return {};
  if (sh.size() == 1)
    return {{target, 0, sh[0], 1}};
  if (sh.size() == 2)
    return {{target, 0, sh[0], sh[1]}};
  return {};
}

}  // namespace

std::vector<float> LoraFloats(const LoraTensor& tensor, std::size_t first,
                              std::size_t count) {
  if (first > Elements(tensor) || count > Elements(tensor) - first)
    throw std::out_of_range("Ming-Image adapter tensor range out of bounds");
  std::vector<float> values(count);
  const auto* bytes = static_cast<const char*>(tensor.data);
  if (tensor.dtype == LoraDtype::kF32) {
    std::memcpy(values.data(), bytes + first * 4, count * 4);
    return values;
  }
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes + (first + i) * 2, 2);
    values[i] = tensor.dtype == LoraDtype::kBf16
                    ? std::bit_cast<float>(std::uint32_t(bits) << 16)
                    : gufo::quant::Fp16ToFloat(bits);
  }
  return values;
}

LoraAdapter::LoraAdapter(const std::filesystem::path& path,
                         const BaseShape& base, bool comfy_transformer) {
  std::string open_error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid())
    Fail(path, "",
         open_error.empty() ? "invalid safetensors file"
                            : "cannot open: " + open_error);
  const auto size = mapped->size();
  const void* data = mapped->data();
  mapping_ = mapped;
  if (size < 8)
    Fail(path, "", "invalid safetensors file");
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, data, 8);
  if (!header_size || header_size > (32U << 20U) || header_size > size - 8)
    Fail(path, "", "invalid safetensors header");
  json::Value header;
  try {
    header = json::parse(
        std::string_view(static_cast<const char*>(data) + 8, header_size));
  } catch (const std::exception&) {
    Fail(path, "", "invalid safetensors header");
  }
  if (!header.is_object())
    Fail(path, "", "invalid safetensors header");
  const auto payload_size = size - 8 - header_size;
  const char* payload = static_cast<const char*>(data) + 8 + header_size;

  std::map<std::string, ModuleEntry, std::less<>> modules;
  std::set<std::string_view> layouts;
  std::set<std::string, std::less<>> keys;
  std::vector<std::pair<std::size_t, std::size_t>> ranges;

  for (const auto& [key, entry] : header.members()) {
    if (key == "__metadata__")
      continue;
    if (!keys.insert(key).second)
      Fail(path, key, "duplicate tensor");
    for (auto text : {"lora_te", "text_encoder", "te1_", "te2_"})
      if (key.find(text) != std::string::npos)
        Fail(path, key, "text-encoder adapters are unsupported");
    for (auto text : {"hada_", "oft_", "boft", ".lokr_w1_a", ".lokr_w1_b",
                      ".lokr_w2_a", ".lokr_w2_b", ".lokr_t2"})
      if (key.find(text) != std::string::npos)
        Fail(path, key, "unsupported LyCORIS adapter factor");

    const auto dtype_str = entry.member_str("dtype");
    LoraTensor tensor;
    std::size_t elem_bytes = 2;
    if (dtype_str == "BF16") {
      tensor.dtype = LoraDtype::kBf16;
    } else if (dtype_str == "F16") {
      tensor.dtype = LoraDtype::kF16;
    } else if (dtype_str == "F32") {
      tensor.dtype = LoraDtype::kF32;
      elem_bytes = 4;
    } else {
      Fail(path, key, "unsupported adapter dtype " + dtype_str);
    }
    const auto* shape = entry.find("shape");
    const auto* offsets = entry.find("data_offsets");
    if (!shape || !shape->is_array() || shape->size() > 5 || !offsets ||
        !offsets->is_array() || offsets->size() != 2)
      Fail(path, key, "invalid tensor layout");
    std::size_t bytes = elem_bytes;
    for (const auto& dim : shape->items()) {
      const auto value = Integer(dim).value_or(0);
      if (!value || value > std::numeric_limits<int>::max() ||
          bytes > payload_size / value)
        Fail(path, key, "invalid tensor shape");
      tensor.shape.push_back(static_cast<int>(value));
      bytes *= value;
    }
    const auto begin = Integer(offsets->items()[0]);
    const auto end = Integer(offsets->items()[1]);
    if (!begin || !end || *begin > *end || *end > payload_size ||
        *end - *begin != bytes)
      Fail(path, key, "invalid tensor extent");
    tensor.data = payload + *begin;
    ranges.emplace_back(*begin, *end);

    const Suffix* suffix = nullptr;
    for (const auto& cand : kSuffixes) {
      if (key.ends_with(cand.text)) {
        suffix = &cand;
        break;
      }
    }
    if (!suffix)
      Fail(path, key, "unsupported adapter tensor suffix");

    std::string_view module(key);
    module.remove_suffix(suffix->text.size());
    for (auto prefix : kPrefixes) {
      if (module.starts_with(prefix)) {
        module.remove_prefix(prefix.size());
        break;
      }
    }
    if (!suffix->layout.empty())
      layouts.insert(suffix->layout);
    auto& slot = modules[std::string(module)];
    if (!slot.keys[suffix->role].empty())
      Fail(path, key, "duplicate adapter role for module");
    slot.keys[suffix->role] = key;
    slot.tensors[suffix->role] = std::move(tensor);
  }

  std::sort(ranges.begin(), ranges.end());
  std::size_t cursor = 0;
  for (auto [begin, end] : ranges) {
    if (begin != cursor)
      Fail(path, "", "noncontiguous safetensors payload");
    cursor = end;
  }
  if (cursor != payload_size)
    Fail(path, "", "unexpected safetensors data");

  bool has_alpha = false, has_scale = false, has_diff = false,
       has_diff_b = false, has_qkv = false;

  for (const auto& [module, entry] : modules) {
    const bool has_down = entry.tensors[kDown].data != nullptr;
    const bool has_up = entry.tensors[kUp].data != nullptr;
    const bool has_w1 = entry.tensors[kLokrW1].data != nullptr;
    const bool has_w2 = entry.tensors[kLokrW2].data != nullptr;
    const bool has_d = entry.tensors[kDiff].data != nullptr;
    const bool has_db = entry.tensors[kDiffB].data != nullptr;

    if (has_down != has_up)
      Fail(path, module, "incomplete LoRA pair (missing A/down or B/up)");
    if (has_w1 != has_w2)
      Fail(path, module, "incomplete LoKr pair (missing w1 or w2)");
    if (has_down && has_w1)
      Fail(path, module, "module has both LoRA and LoKr factors");

    if (has_down) {
      const auto& down = entry.tensors[kDown];
      const auto& up = entry.tensors[kUp];
      if (down.shape.size() != 2 || up.shape.size() != 2 ||
          up.shape[1] != down.shape[0])
        Fail(path, module, "invalid LoRA factor shapes");
      const int rank = down.shape[0];
      const int in_dim = down.shape[1];
      const int out_dim = up.shape[0];
      float scale = 1.0F;
      if (entry.tensors[kScale].data) {
        if (Elements(entry.tensors[kScale]) != 1)
          Fail(path, entry.keys[kScale], "scale must be scalar");
        scale = ScalarFloat(entry.tensors[kScale]);
        has_scale = true;
      } else if (entry.tensors[kAlpha].data) {
        if (Elements(entry.tensors[kAlpha]) != 1)
          Fail(path, entry.keys[kAlpha], "alpha must be scalar");
        const float a = ScalarFloat(entry.tensors[kAlpha]);
        if (!std::isfinite(a))
          Fail(path, entry.keys[kAlpha], "nonfinite alpha");
        scale = a / static_cast<float>(rank);
        has_alpha = true;
      }
      if (!std::isfinite(scale))
        Fail(path, module, "nonfinite LoRA scale");
      const auto slices = ResolveTargets(module, false, base, comfy_transformer);
      if (slices.empty())
        Fail(path, module, "unknown Ming-Image-0.2-Design DiT module");
      int total_rows = 0;
      for (const auto& s : slices) {
        if (s.cols != in_dim)
          Fail(path, module, "LoRA input dimension mismatch for " + s.target);
        total_rows += s.rows;
      }
      if (total_rows != out_dim)
        Fail(path, module, "LoRA output dimension mismatch");
      if (slices.size() > 1)
        has_qkv = true;
      for (const auto& s : slices) {
        patches_.push_back({
            .kind = LoraPatchKind::kLora,
            .target = s.target,
            .rows = s.rows,
            .cols = s.cols,
            .rank = rank,
            .first_row = s.first_row,
            .scale = scale,
            .down = down,
            .up = up,
        });
      }
    }

    if (has_w1) {
      const auto& w1 = entry.tensors[kLokrW1];
      const auto& w2 = entry.tensors[kLokrW2];
      if (w1.shape.size() != 2 || w2.shape.size() != 2)
        Fail(path, module, "LoKr factors must be 2D");
      // For full-rank LoKr (no w1_a/w1_b/w2_a/w2_b), LyCORIS/ComfyUI ignore
      // the .alpha sentinel (e.g. 1e10) and use scale = 1.0.
      const float scale = 1.0F;
      const int out_dim = w1.shape[0] * w2.shape[0];
      const int in_dim = w1.shape[1] * w2.shape[1];
      const auto slices = ResolveTargets(module, false, base, comfy_transformer);
      if (slices.empty())
        Fail(path, module, "unknown Ming-Image-0.2-Design DiT module");
      int total_rows = 0;
      for (const auto& s : slices) {
        if (s.cols != in_dim)
          Fail(path, module, "LoKr input dimension mismatch for " + s.target);
        total_rows += s.rows;
      }
      if (total_rows != out_dim)
        Fail(path, module, "LoKr output dimension mismatch");
      if (slices.size() > 1)
        has_qkv = true;
      for (const auto& s : slices) {
        patches_.push_back({
            .kind = LoraPatchKind::kLokr,
            .target = s.target,
            .rows = s.rows,
            .cols = s.cols,
            .rank = 0,
            .first_row = s.first_row,
            .scale = scale,
            .w1 = w1,
            .w2 = w2,
        });
      }
    }

    if (has_d) {
      const auto& diff = entry.tensors[kDiff];
      const auto slices = ResolveTargets(module, false, base, comfy_transformer);
      if (slices.empty())
        Fail(path, module, "unknown Ming-Image-0.2-Design DiT module");
      if (slices.size() == 1 && slices[0].cols == 1 && diff.shape.size() == 1) {
        if (diff.shape[0] != slices[0].rows)
          Fail(path, entry.keys[kDiff], "1D diff shape mismatch");
      } else {
        if (diff.shape.size() != 2)
          Fail(path, entry.keys[kDiff], "diff tensor shape mismatch");
        int total_rows = 0;
        for (const auto& s : slices) {
          if (s.cols != diff.shape[1])
            Fail(path, entry.keys[kDiff], "diff input dimension mismatch");
          total_rows += s.rows;
        }
        if (total_rows != diff.shape[0])
          Fail(path, entry.keys[kDiff], "diff output dimension mismatch");
      }
      has_diff = true;
      if (slices.size() > 1)
        has_qkv = true;
      for (const auto& s : slices) {
        patches_.push_back({
            .kind = LoraPatchKind::kDiff,
            .target = s.target,
            .rows = s.rows,
            .cols = s.cols,
            .rank = 0,
            .first_row = s.first_row,
            .scale = 1.0F,
            .diff = diff,
        });
      }
    }

    if (has_db) {
      const auto& diff_b = entry.tensors[kDiffB];
      const auto slices = ResolveTargets(module, true, base, comfy_transformer);
      if (slices.size() != 1 || diff_b.shape.size() != 1 ||
          diff_b.shape[0] != slices[0].rows)
        Fail(path, entry.keys[kDiffB], "bias diff shape mismatch");
      has_diff_b = true;
      patches_.push_back({
          .kind = LoraPatchKind::kDiff,
          .target = slices[0].target,
          .rows = slices[0].rows,
          .cols = 1,
          .rank = 0,
          .first_row = 0,
          .scale = 1.0F,
          .diff = diff_b,
      });
    }
  }

  if (patches_.empty())
    Fail(path, "", "adapter contains no matching DiT patches");

  for (auto l : layouts) {
    if (!format_.empty())
      format_ += "+";
    format_ += l;
  }
  if (format_.empty())
    format_ = "diff";
  if (has_alpha)
    format_ += "+alpha";
  if (has_scale)
    format_ += "+scale";
  if (has_diff)
    format_ += "+diff";
  if (has_diff_b)
    format_ += "+diff_b";
  if (has_qkv)
    format_ += "+qkv";
}

int LoraAdapter::min_rank() const {
  int mn = 0;
  for (const auto& p : patches_) {
    if (p.kind == LoraPatchKind::kLora && p.rank > 0)
      mn = mn == 0 ? p.rank : std::min(mn, p.rank);
  }
  return mn;
}

int LoraAdapter::max_rank() const {
  int mx = 0;
  for (const auto& p : patches_) {
    if (p.kind == LoraPatchKind::kLora && p.rank > 0)
      mx = std::max(mx, p.rank);
  }
  return mx;
}

}  // namespace gufo::models::ming_image_02
