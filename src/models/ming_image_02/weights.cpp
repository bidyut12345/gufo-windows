#include "src/models/ming_image_02/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <limits>
#include <set>
#include <stdexcept>

namespace gufo::models::ming_image_02 {
namespace {

std::size_t Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    throw std::runtime_error("invalid Ming-Image integer metadata");
  return static_cast<std::size_t>(number);
}

void Equal(const json::Value& object, std::string_view key, double expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_number() || value->as_double() != expected)
    throw std::runtime_error("unsupported Ming-Image configuration: " +
                             std::string(key));
}

std::filesystem::path FindSingleSafetensors(const std::filesystem::path& dir) {
  if (!std::filesystem::is_directory(dir))
    return {};
  std::vector<std::filesystem::path> found;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() &&
        entry.path().extension() == ".safetensors") {
      found.push_back(entry.path());
    }
  }
  std::sort(found.begin(), found.end());
  return found.empty() ? std::filesystem::path{} : found.front();
}

void LoadComponentShards(
    const std::filesystem::path& dir, const std::string& single_name,
    const std::function<void(const std::filesystem::path&)>& loader) {
  const auto single = dir / single_name;
  if (std::filesystem::exists(single)) {
    loader(single);
    return;
  }
  const auto index_path = dir / (single_name + ".index.json");
  if (std::filesystem::exists(index_path)) {
    const auto manifest = ReadJson(index_path);
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight_map in " +
                               index_path.string());
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      (void)name;
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      shards.insert(file.str());
    }
    for (const auto& shard : shards)
      loader(dir / shard);
    return;
  }
  const auto fallback = FindSingleSafetensors(dir);
  if (!fallback.empty()) {
    loader(fallback);
    return;
  }
  throw std::runtime_error("missing safetensors weights in " + dir.string());
}

}  // namespace

json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size <= 0 || size > (64 << 20))
    throw std::runtime_error("cannot read Ming-Image metadata: " +
                             path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), size))
    throw std::runtime_error("truncated Ming-Image metadata: " + path.string());
  return json::parse(data);
}

Weights::Weights(const std::filesystem::path& root) {
  const auto dit_cfg = ReadJson(root / "transformer/config.json");
  if (dit_cfg.member_str("_class_name") != "DiffusionTransformer")
    throw std::runtime_error("expected Ming-Image DiffusionTransformer");
  for (auto [key, value] : {std::pair{"dim", 3840.0},
                            {"in_channels", 16.0},
                            {"n_heads", 30.0},
                            {"n_kv_heads", 30.0},
                            {"n_layers", 30.0},
                            {"n_refiner_layers", 2.0},
                            {"cap_feat_dim", 2560.0},
                            {"rope_theta", 256.0},
                            {"t_scale", 1000.0}})
    Equal(dit_cfg, key, value);

  const auto vae_cfg = ReadJson(root / "vae/config.json");
  if (vae_cfg.member_str("_class_name") != "AutoencoderKLQwenImage")
    throw std::runtime_error("expected AutoencoderKLQwenImage VAE");
  Equal(vae_cfg, "base_dim", 96.0);
  Equal(vae_cfg, "z_dim", 16.0);
  Equal(vae_cfg, "input_channels", 4.0);
  if (const auto* sf = vae_cfg.find("scaling_factor"); sf && sf->is_number())
    vae_scaling_factor_ = static_cast<float>(sf->as_double());
  if (const auto* sh = vae_cfg.find("shift_factor"); sh && sh->is_number())
    vae_shift_factor_ = static_cast<float>(sh->as_double());

  // 1. Load Transformer (either official transformer/ or diffusion_models/)
  if (std::filesystem::is_directory(root / "transformer")) {
    LoadComponentShards(root / "transformer",
                        "diffusion_pytorch_model.safetensors",
                        [&](const auto& p) { Load(p, "transformer."); });
  } else if (std::filesystem::is_directory(root / "diffusion_models")) {
    LoadComponentShards(root / "diffusion_models",
                        "diffusion_pytorch_model.safetensors",
                        [&](const auto& p) { Load(p, "transformer."); });
  } else {
    throw std::runtime_error("missing transformer/ weights directory");
  }
  comfy_transformer_ = Contains("transformer.layers.0.attention.qkv.weight");

  // 2. Load Text Encoder (either unified text_encoders/*.safetensors or
  //    official split mllm/ + connector/ + mlp/)
  const auto unified_te = FindSingleSafetensors(root / "text_encoders");
  if (!unified_te.empty()) {
    unified_text_encoder_ = true;
    Load(unified_te, "te.");
  } else if (std::filesystem::is_directory(root / "mllm")) {
    unified_text_encoder_ = false;
    LoadComponentShards(root / "mllm", "model.safetensors",
                        [&](const auto& p) { Load(p, "mllm."); });
    LoadComponentShards(root / "connector", "model.safetensors",
                        [&](const auto& p) { Load(p, "connector."); });
    Load(root / "mlp/model.safetensors", "mlp.");
  } else {
    throw std::runtime_error(
        "missing Ming-Image text encoder weights (expected text_encoders/*.safetensors or mllm/)");
  }

  // 3. Load VAE
  const auto vae_single = root / "vae/diffusion_pytorch_model.safetensors";
  if (std::filesystem::exists(vae_single)) {
    Load(vae_single, "vae.");
  } else {
    const auto vae_any = FindSingleSafetensors(root / "vae");
    if (vae_any.empty())
      throw std::runtime_error("missing vae safetensors weights");
    Load(vae_any, "vae.");
  }
}

void Weights::Load(const std::filesystem::path& path, const std::string& prefix,
                   bool /*slice_causal_conv3d*/) {
  std::string open_error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid() || mapped->size() < 8) {
    throw std::runtime_error(open_error.empty()
                                 ? "invalid safetensors file " + path.string()
                                 : "cannot open " + path.string() + ": " +
                                       open_error);
  }
  const auto size = mapped->size();
  const void* data = mapped->data();
  const auto file = mapped->PlatformHandle();
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, data, 8);
  if (!header_size || header_size > (64U << 20U) || header_size > size - 8)
    throw std::runtime_error("invalid safetensors header in " + path.string());
  const auto header = json::parse(
      std::string_view(static_cast<const char*>(data) + 8, header_size));
  if (!header.is_object())
    throw std::runtime_error("invalid safetensors header in " + path.string());
  const auto payload_size = size - 8 - header_size;

  for (const auto& [name, entry] : header.members()) {
    if (name == "__metadata__")
      continue;
    const auto dtype = entry.member_str("dtype");
    Weight weight;
    std::size_t elem_bytes = 0;
    if (dtype == "BF16") {
      weight.dtype = WeightDType::kBf16;
      elem_bytes = 2;
    } else if (dtype == "F32") {
      weight.dtype = WeightDType::kF32;
      elem_bytes = 4;
    } else if (dtype == "I8") {
      weight.dtype = WeightDType::kI8;
      elem_bytes = 1;
    } else if (dtype == "F8_E4M3") {
      weight.dtype = WeightDType::kF8E4M3;
      elem_bytes = 1;
    } else if (dtype == "U8") {
      weight.dtype = WeightDType::kU8;
      elem_bytes = 1;
    } else {
      continue;  // Ignore auxiliary non-weight dtypes if any.
    }
    const auto* shape = entry.find("shape");
    const auto* offsets = entry.find("data_offsets");
    if (!shape || !shape->is_array() || shape->size() > 5 || !offsets ||
        !offsets->is_array() || offsets->size() != 2)
      throw std::runtime_error("invalid tensor layout " + name);
    std::size_t bytes = elem_bytes;
    for (const auto& dim : shape->items()) {
      const auto value = Integer(dim);
      if (!value || value > std::numeric_limits<int>::max() ||
          bytes > payload_size / value)
        throw std::runtime_error("invalid tensor shape " + name);
      weight.shape.push_back(static_cast<int>(value));
      bytes *= value;
    }
    const auto begin = Integer(offsets->items()[0]);
    const auto end = Integer(offsets->items()[1]);
    if (begin > end || end > payload_size || end - begin != bytes)
      throw std::runtime_error("invalid tensor extent " + name);
    weight.data = static_cast<const char*>(data) + 8 + header_size + begin;
    weight.bytes = bytes;
    weight.file = static_cast<std::uint32_t>(files_.size());
    weight.offset = 8 + header_size + begin;

    std::string key = prefix + name;
    // Normalize official split mllm/connector/mlp names into unified `te.*`
    // namespace where convenient.
    if (prefix == "mllm." && name.starts_with("model.model.")) {
      key = "te.thinker." + name.substr(12);
      if (key == "te.thinker.word_embeddings.weight")
        key = "te.thinker.embed_tokens.weight";
    } else if (prefix == "connector." && name.starts_with("model.")) {
      key = "te.connector." + name.substr(6);
    } else if (prefix == "mlp.") {
      if (name == "query_tokens_dict.16x16")
        key = "te.query_tokens";
      else
        key = "te." + name;
    }
    if (!weights_.emplace(std::move(key), std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }
  mappings_.push_back(std::move(mapped));
  regions_.emplace_back(static_cast<const std::byte*>(data), size);
  files_.push_back({.data = data,
                    .size = size,
                    .file_descriptor = file,
                    .source_path = path});
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto region : regions_) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data());
    std::size_t begin = region.size(), end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= region.size())
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      core::PrefaultMappedRange(region.data() + begin, end - begin);
  }
}

std::vector<std::pair<std::string_view, const Weight*>> Weights::Group(
    std::string_view prefix) const {
  std::vector<std::pair<std::string_view, const Weight*>> group;
  for (auto it = weights_.lower_bound(prefix);
       it != weights_.end() && it->first.starts_with(prefix); ++it)
    group.emplace_back(it->first, &it->second);
  return group;
}

const Weight* Weights::Find(std::string_view name) const {
  const auto it = weights_.find(name);
  return it == weights_.end() ? nullptr : &it->second;
}

const Weight& Weights::Get(std::string_view name) const {
  const auto* w = Find(name);
  if (!w)
    throw std::runtime_error("missing Ming-Image tensor " + std::string(name));
  return *w;
}

bool Weights::Contains(std::string_view name) const {
  return weights_.contains(name);
}

}  // namespace gufo::models::ming_image_02
