#include "src/models/ltx_25/runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <system_error>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::ltx_25 {
namespace {

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

std::optional<DType> ParseDType(std::string_view s) {
  if (s == "BF16") return DType::kBf16;
  if (s == "F16") return DType::kF16;
  if (s == "F32") return DType::kF32;
  if (s == "I8") return DType::kInt8;
  if (s == "U8") return DType::kUint8;
  if (s == "U32") return DType::kUint32;
  return std::nullopt;
}

std::optional<std::filesystem::path> FindFirstModelFile(
    const std::filesystem::path& dir, std::string_view preferred_substr,
    std::string_view fallback_substr) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return std::nullopt;
  }
  std::vector<std::filesystem::path> candidates;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const auto& p = entry.path();
    if (p.extension() == ".safetensors" || p.extension() == ".gguf") {
      candidates.push_back(p);
    }
  }
  std::sort(candidates.begin(), candidates.end());
  if (!preferred_substr.empty()) {
    for (const auto& p : candidates) {
      if (ToLowerAscii(p.filename().string()).find(preferred_substr) !=
          std::string::npos) {
        return p;
      }
    }
  }
  if (!fallback_substr.empty()) {
    for (const auto& p : candidates) {
      if (ToLowerAscii(p.filename().string()).find(fallback_substr) !=
          std::string::npos) {
        return p;
      }
    }
  }
  if (!candidates.empty() && preferred_substr.empty() &&
      fallback_substr.empty()) {
    return candidates.front();
  }
  return std::nullopt;
}

std::optional<DType> ParseGgmlType(std::uint32_t t) {
  switch (t) {
    case 0:
      return DType::kF32;
    case 1:
      return DType::kF16;
    case 24:
      return DType::kInt8;
    case 30:
      return DType::kBf16;
    case 100:
      return DType::kQ4_0_RocmFp4;
    case 103:
      return DType::kQ8_0_RocmFpx;
    default:
      return std::nullopt;
  }
}

std::uint64_t GgmlPayloadBytes(DType dt, std::uint64_t n_elems) {
  switch (dt) {
    case DType::kF32:
      return n_elems * 4ULL;
    case DType::kF16:
    case DType::kBf16:
      return n_elems * 2ULL;
    case DType::kInt8:
    case DType::kUint8:
      return n_elems;
    case DType::kUint32:
      return n_elems * 4ULL;
    case DType::kQ4_0_RocmFp4:
      return (n_elems / 32ULL) * 18ULL;
    case DType::kQ8_0_RocmFpx:
      return (n_elems / 32ULL) * 33ULL;
  }
  return 0;
}

bool ReadFileExact(platform::PlatformFile file, void* dst, std::size_t bytes,
                   std::uint64_t offset) {
  std::size_t done = 0;
  while (done < bytes) {
    const std::size_t r = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(dst) + done, bytes - done,
        offset + done);
    if (r == 0) return false;
    done += r;
  }
  return true;
}

bool SkipGgufValue(platform::PlatformFile file, std::uint64_t* pos,
                   std::uint32_t vtype, std::uint64_t* out_uint = nullptr) {
  auto read_u32 = [&](std::uint32_t* v) {
    if (!ReadFileExact(file, v, 4, *pos)) return false;
    *pos += 4;
    return true;
  };
  auto read_u64 = [&](std::uint64_t* v) {
    if (!ReadFileExact(file, v, 8, *pos)) return false;
    *pos += 8;
    return true;
  };
  switch (vtype) {
    case 0:
    case 1:
    case 7: {  // u8, i8, bool
      std::uint8_t v = 0;
      if (!ReadFileExact(file, &v, 1, *pos)) return false;
      *pos += 1;
      if (out_uint) *out_uint = v;
      return true;
    }
    case 2:
    case 3: {  // u16, i16
      std::uint16_t v = 0;
      if (!ReadFileExact(file, &v, 2, *pos)) return false;
      *pos += 2;
      if (out_uint) *out_uint = v;
      return true;
    }
    case 4:
    case 5:
    case 6: {  // u32, i32, f32
      std::uint32_t v = 0;
      if (!read_u32(&v)) return false;
      if (out_uint) *out_uint = v;
      return true;
    }
    case 8: {  // string
      std::uint64_t len = 0;
      if (!read_u64(&len)) return false;
      *pos += len;
      return true;
    }
    case 9: {  // array
      std::uint32_t elem_type = 0;
      std::uint64_t count = 0;
      if (!read_u32(&elem_type) || !read_u64(&count)) return false;
      for (std::uint64_t i = 0; i < count; ++i) {
        if (!SkipGgufValue(file, pos, elem_type)) return false;
      }
      return true;
    }
    case 10:
    case 11:
    case 12: {  // u64, i64, f64
      std::uint64_t v = 0;
      if (!read_u64(&v)) return false;
      if (out_uint) *out_uint = v;
      return true;
    }
    default:
      return false;
  }
}

bool ParseGgufFile(const std::filesystem::path& model_root,
                   const std::filesystem::path& abs_path,
                   ComponentKind component,
                   std::vector<TensorDescriptor>* out_descriptors,
                   std::string* error) {
  std::string open_err;
  platform::PlatformFile file = platform::OpenReadFile(abs_path, &open_err);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open GGUF file " + abs_path.string() + ": " + open_err;
    }
    return false;
  }
  std::uint64_t pos = 0;
  char magic[4]{};
  std::uint32_t version = 0;
  std::uint64_t tensor_count = 0;
  std::uint64_t kv_count = 0;
  if (!ReadFileExact(file, magic, 4, pos) || std::memcmp(magic, "GGUF", 4) != 0 ||
      !ReadFileExact(file, &version, 4, pos + 4) ||
      !ReadFileExact(file, &tensor_count, 8, pos + 8) ||
      !ReadFileExact(file, &kv_count, 8, pos + 16)) {
    platform::CloseFile(file);
    if (error != nullptr) {
      *error = "invalid GGUF header in " + abs_path.string();
    }
    return false;
  }
  pos = 24;
  std::uint64_t alignment = 32;
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::uint64_t klen = 0;
    if (!ReadFileExact(file, &klen, 8, pos) || klen > 65536ULL) {
      platform::CloseFile(file);
      if (error != nullptr) *error = "invalid GGUF KV key in " + abs_path.string();
      return false;
    }
    pos += 8;
    std::string key(static_cast<std::size_t>(klen), '\0');
    if (klen > 0 && !ReadFileExact(file, key.data(), klen, pos)) {
      platform::CloseFile(file);
      return false;
    }
    pos += klen;
    std::uint32_t vtype = 0;
    if (!ReadFileExact(file, &vtype, 4, pos)) {
      platform::CloseFile(file);
      return false;
    }
    pos += 4;
    std::uint64_t uval = 0;
    if (!SkipGgufValue(file, &pos, vtype,
                       key == "general.alignment" ? &uval : nullptr)) {
      platform::CloseFile(file);
      if (error != nullptr) *error = "invalid GGUF KV value for " + key;
      return false;
    }
    if (key == "general.alignment" && uval >= 4) {
      alignment = uval;
    }
  }

  struct RawInfo {
    std::string name;
    DType dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t rel_offset{0};
    std::uint64_t payload_bytes{0};
  };
  std::vector<RawInfo> infos;
  infos.reserve(static_cast<std::size_t>(tensor_count));

  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    std::uint64_t nlen = 0;
    if (!ReadFileExact(file, &nlen, 8, pos) || nlen > 65536ULL) {
      platform::CloseFile(file);
      return false;
    }
    pos += 8;
    std::string name(static_cast<std::size_t>(nlen), '\0');
    if (nlen > 0 && !ReadFileExact(file, name.data(), nlen, pos)) {
      platform::CloseFile(file);
      return false;
    }
    pos += nlen;
    std::uint32_t ndims = 0;
    if (!ReadFileExact(file, &ndims, 4, pos) || ndims > 8) {
      platform::CloseFile(file);
      return false;
    }
    pos += 4;
    std::vector<std::uint64_t> ne(ndims);
    std::uint64_t n_elems = 1;
    for (std::uint32_t d = 0; d < ndims; ++d) {
      if (!ReadFileExact(file, &ne[d], 8, pos)) {
        platform::CloseFile(file);
        return false;
      }
      pos += 8;
      n_elems *= ne[d];
    }
    std::uint32_t ggml_type = 0;
    std::uint64_t rel_off = 0;
    if (!ReadFileExact(file, &ggml_type, 4, pos) ||
        !ReadFileExact(file, &rel_off, 8, pos + 4)) {
      platform::CloseFile(file);
      return false;
    }
    pos += 12;
    const auto dt = ParseGgmlType(ggml_type);
    if (!dt.has_value()) continue;
    // Reverse GGUF ne[0..ndims-1] -> row-major [rows, cols]
    std::vector<std::uint64_t> shape(ne.rbegin(), ne.rend());
    infos.push_back({std::move(name), *dt, std::move(shape), rel_off,
                     GgmlPayloadBytes(*dt, n_elems)});
  }
  platform::CloseFile(file);

  const std::uint64_t data_base =
      ((pos + alignment - 1ULL) / alignment) * alignment;
  std::error_code rel_ec;
  const std::filesystem::path rel_shard =
      std::filesystem::relative(abs_path, model_root, rel_ec);
  const std::filesystem::path shard = rel_ec ? abs_path : rel_shard;

  for (auto& info : infos) {
    TensorDescriptor desc;
    desc.name = std::move(info.name);
    desc.shard = shard;
    desc.component = component;
    desc.dtype = info.dtype;
    desc.shape = std::move(info.shape);
    desc.file_offset = data_base + info.rel_offset;
    desc.payload_bytes = info.payload_bytes;
    out_descriptors->push_back(std::move(desc));
  }
  return true;
}

bool ParseSafetensorsFile(const std::filesystem::path& model_root,
                          const std::filesystem::path& abs_path,
                          ComponentKind component,
                          std::vector<TensorDescriptor>* out_descriptors,
                          json::Value* out_metadata, std::string* error) {
  std::string open_err;
  platform::PlatformFile file = platform::OpenReadFile(abs_path, &open_err);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open safetensors file " + abs_path.string() + ": " +
               open_err;
    }
    return false;
  }
  std::uint64_t header_bytes = 0;
  const std::size_t hdr_len_read = platform::ReadFileAt(
      file, reinterpret_cast<std::byte*>(&header_bytes), sizeof(header_bytes),
      0);
  if (hdr_len_read != sizeof(header_bytes) || header_bytes == 0 ||
      header_bytes > 64ULL * 1024ULL * 1024ULL) {
    platform::CloseFile(file);
    if (error != nullptr) {
      *error = "invalid safetensors header length in " + abs_path.string();
    }
    return false;
  }
  std::string header_raw(static_cast<std::size_t>(header_bytes), '\0');
  std::size_t read_total = 0;
  while (read_total < header_raw.size()) {
    const std::size_t chunk = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(header_raw.data()) + read_total,
        header_raw.size() - read_total, 8ULL + read_total);
    if (chunk == 0) break;
    read_total += chunk;
  }
  platform::CloseFile(file);
  if (read_total != header_raw.size()) {
    if (error != nullptr) {
      *error = "short read reading safetensors header in " + abs_path.string();
    }
    return false;
  }

  json::Value parsed;
  try {
    parsed = json::parse(header_raw);
  } catch (const std::exception&) {
    if (error != nullptr) {
      *error = "invalid safetensors JSON header in " + abs_path.string();
    }
    return false;
  }
  if (!parsed.is_object()) {
    if (error != nullptr) {
      *error = "invalid safetensors JSON header in " + abs_path.string();
    }
    return false;
  }
  const std::uint64_t data_base = 8ULL + header_bytes;
  std::error_code rel_ec;
  const std::filesystem::path rel_shard =
      std::filesystem::relative(abs_path, model_root, rel_ec);
  const std::filesystem::path shard = rel_ec ? abs_path : rel_shard;

  for (const auto& [key, val] : parsed.members()) {
    if (key == "__metadata__") {
      if (out_metadata != nullptr) {
        *out_metadata = val;
      }
      continue;
    }
    if (!val.is_object()) continue;
    const auto dtype_str = val.member_str("dtype");
    const auto dtype = ParseDType(dtype_str);
    if (!dtype.has_value()) continue;
    const json::Value* offsets = val.find("data_offsets");
    const json::Value* shape_val = val.find("shape");
    if (offsets == nullptr || !offsets->is_array() ||
        offsets->items().size() != 2 || shape_val == nullptr ||
        !shape_val->is_array()) {
      continue;
    }
    const auto begin_off = offsets->items()[0].as_size();
    const auto end_off = offsets->items()[1].as_size();
    if (end_off < begin_off) continue;

    TensorDescriptor desc;
    desc.name = key;
    desc.shard = shard;
    desc.component = component;
    desc.dtype = *dtype;
    desc.file_offset = data_base + begin_off;
    desc.payload_bytes = end_off - begin_off;
    for (const auto& dim : shape_val->items()) {
      desc.shape.push_back(dim.as_size());
    }
    out_descriptors->push_back(std::move(desc));
  }
  return true;
}

void ApplyDitMetadata(const json::Value& metadata, DitConfig* config) {
  if (!metadata.is_object()) return;
  if (metadata.member_str("h3ddle_ltx_transformer_layout") ==
      "input-major-v1") {
    config->layout = TransformerLayout::kInputMajorV1;
  }
  const std::string cfg_raw = metadata.member_str("config");
  if (cfg_raw.empty()) return;
  json::Value cfg;
  try {
    cfg = json::parse(cfg_raw);
  } catch (const std::exception&) {
    return;
  }
  if (!cfg.is_object()) return;
  const json::Value* tr = cfg.find("transformer");
  if (tr == nullptr || !tr->is_object()) return;
  if (const auto* v = tr->find("num_layers")) {
    config->num_layers = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("num_attention_heads")) {
    config->num_attention_heads = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("attention_head_dim")) {
    config->attention_head_dim = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("in_channels")) {
    config->in_channels = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("out_channels")) {
    config->out_channels = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("caption_channels")) {
    config->caption_channels = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("cross_attention_dim")) {
    config->cross_attention_dim = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("audio_num_attention_heads")) {
    config->audio_num_attention_heads = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("audio_attention_head_dim")) {
    config->audio_attention_head_dim = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("audio_out_channels")) {
    config->audio_out_channels = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("audio_cross_attention_dim")) {
    config->audio_cross_attention_dim = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("connector_num_layers")) {
    config->connector_num_layers = static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("connector_num_learnable_registers")) {
    config->connector_num_learnable_registers =
        static_cast<int>(v->as_double());
  }
  if (const auto* v = tr->find("norm_eps")) {
    config->norm_eps = static_cast<float>(v->as_double());
  }
  if (const auto* v = tr->find("positional_embedding_theta")) {
    config->positional_embedding_theta = v->as_double();
  }
  if (const auto* v = tr->find("apply_gated_attention"); v && v->is_bool()) {
    config->apply_gated_attention = v->as_bool();
  }
  if (const auto* v = tr->find("cross_attention_adaln"); v && v->is_bool()) {
    config->cross_attention_adaln = v->as_bool();
  }
  if (const auto* v = tr->find("av_cross_ada_norm"); v && v->is_bool()) {
    config->av_cross_ada_norm = v->as_bool();
  }
  if (const auto* v = tr->find("use_audio_video_cross_attention");
      v && v->is_bool()) {
    config->use_audio_video_cross_attention = v->as_bool();
  }
}

}  // namespace

bool DiscoverComponentFiles(const std::filesystem::path& model_root,
                            ComponentFiles* out, std::string* error) {
  std::error_code ec;
  if (!std::filesystem::is_directory(model_root, ec)) {
    if (error != nullptr) {
      *error = "LTX-2.5 model_root is not a directory: " + model_root.string();
    }
    return false;
  }

  auto dit = FindFirstModelFile(model_root / "diffusion_models",
                                "int8-convrot", "ltx-2.5");
  if (!dit) {
    dit = FindFirstModelFile(model_root / "transformer", "", "");
  }
  if (!dit) {
    dit = FindFirstModelFile(model_root, "ltx-2.5", "rocmfp4");
  }
  if (!dit) {
    if (error != nullptr) {
      *error = "missing LTX-2.5 transformer safetensors/gguf under " +
               model_root.string();
    }
    return false;
  }

  auto te = FindFirstModelFile(model_root / "text_encoders", "int8-convrot",
                               "gemma4");
  if (!te) {
    te = FindFirstModelFile(model_root / "text_encoder", "", "");
  }
  if (!te) {
    te = FindFirstModelFile(model_root, "gemma4", "rocmfpx");
  }
  if (!te) {
    if (error != nullptr) {
      *error = "missing LTX-2.5 Gemma 4 text encoder safetensors/gguf under " +
               model_root.string();
    }
    return false;
  }

  auto vae_dir = model_root / "vae";
  auto video_vae = FindFirstModelFile(vae_dir, "video-vae-conv", "video-vae");
  if (!video_vae) {
    video_vae = FindFirstModelFile(model_root, "video-vae-conv", "video-vae");
  }
  if (!video_vae) {
    video_vae = FindFirstModelFile(
        model_root.parent_path() / "gufo-ltx25-int8" / "vae",
        "video-vae-conv", "video-vae");
  }
  if (!video_vae) {
    if (error != nullptr) {
      *error = "missing LTX-2.5 video VAE safetensors under " + vae_dir.string();
    }
    return false;
  }
  auto audio_vae = FindFirstModelFile(vae_dir, "audio-vae", "audio");
  if (!audio_vae) {
    audio_vae = FindFirstModelFile(model_root, "audio-vae", "");
  }
  if (!audio_vae) {
    audio_vae = FindFirstModelFile(
        model_root.parent_path() / "gufo-ltx25-int8" / "vae", "audio-vae",
        "audio");
  }
  if (!audio_vae) {
    if (error != nullptr) {
      *error = "missing LTX-2.5 audio VAE safetensors under " + vae_dir.string();
    }
    return false;
  }

  out->transformer = *dit;
  out->text_encoder = *te;
  out->video_vae = *video_vae;
  out->audio_vae = *audio_vae;
  out->is_distilled =
      ToLowerAscii(dit->filename().string()).find("distilled") !=
      std::string::npos;

  const auto tok_path = model_root / "tokenizer" / "tokenizer.json";
  const auto sibling_tok_path = model_root.parent_path() / "gufo-ltx25-int8" /
                                "tokenizer" / "tokenizer.json";
  if (std::filesystem::is_regular_file(tok_path, ec)) {
    out->tokenizer_json = tok_path;
  } else if (std::filesystem::is_regular_file(sibling_tok_path, ec)) {
    out->tokenizer_json = sibling_tok_path;
  }
  return true;
}

std::optional<ModelInventory> ModelInventory::Inspect(
    const std::filesystem::path& model_root,
    const std::filesystem::path& source_manifest, std::string* error) {
  (void)source_manifest;
  ModelInventory inv;
  inv.model_root_ = model_root;
  if (!DiscoverComponentFiles(model_root, &inv.files_, error)) {
    return std::nullopt;
  }

  auto parse_component = [&](const std::filesystem::path& path,
                             ComponentKind kind, json::Value* meta) -> bool {
    if (path.extension() == ".gguf") {
      return ParseGgufFile(model_root, path, kind, &inv.descriptors_, error);
    }
    return ParseSafetensorsFile(model_root, path, kind, &inv.descriptors_, meta,
                                error);
  };

  json::Value dit_meta;
  if (!parse_component(inv.files_.transformer, ComponentKind::kTransformer,
                       &dit_meta)) {
    return std::nullopt;
  }
  ApplyDitMetadata(dit_meta, &inv.dit_config_);

  if (!parse_component(inv.files_.text_encoder, ComponentKind::kTextEncoder,
                       nullptr) ||
      !parse_component(inv.files_.video_vae, ComponentKind::kVideoVae,
                       nullptr) ||
      !parse_component(inv.files_.audio_vae, ComponentKind::kAudioVae,
                       nullptr)) {
    return std::nullopt;
  }

  for (std::size_t i = 0; i < inv.descriptors_.size(); ++i) {
    inv.by_name_.emplace(inv.descriptors_[i].name, i);
  }
  if (inv.FindTensor("ltx.transformer_input_major.version") != nullptr) {
    inv.dit_config_.layout = TransformerLayout::kInputMajorV1;
  }
  return inv;
}

const TensorDescriptor* ModelInventory::FindTensor(std::string_view name) const {
  const auto it = by_name_.find(std::string(name));
  if (it == by_name_.end()) {
    return nullptr;
  }
  return &descriptors_[it->second];
}

const TensorDescriptor* ModelInventory::FindComponentTensor(
    ComponentKind component, std::string_view name) const {
  const TensorDescriptor* desc = FindTensor(name);
  if (desc == nullptr || desc->component != component) {
    return nullptr;
  }
  return desc;
}

std::vector<int> ModelInventory::TensorShape(std::string_view name) const {
  const TensorDescriptor* desc = FindTensor(name);
  if (desc == nullptr) {
    return {};
  }
  std::vector<int> out;
  out.reserve(desc->shape.size());
  for (std::uint64_t dim : desc->shape) {
    out.push_back(static_cast<int>(dim));
  }
  return out;
}

}  // namespace gufo::ltx_25
