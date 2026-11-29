#include "src/models/seedvr2/weights.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

#include "src/core/json.hpp"

namespace gufo::seedvr2 {
namespace {

std::string ToLower(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool ParseSafetensorsHeader(const platform::ReadOnlyMappedFile& file,
                            std::unordered_map<std::string, SafetensorEntry>* out,
                            const std::uint8_t** data_base,
                            std::size_t* data_size,
                            std::string* error) {
  if (!file.valid() || file.size() < 8) {
    if (error) *error = "invalid safetensors file (too small)";
    return false;
  }
  std::uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, file.data(), sizeof(hdr_len));
  if (hdr_len == 0 || hdr_len > 64ULL * 1024 * 1024 ||
      8 + hdr_len > file.size()) {
    if (error) *error = "invalid safetensors header length";
    return false;
  }
  const std::string_view hdr_sv(
      reinterpret_cast<const char*>(file.data() + 8), hdr_len);
  const auto parsed = json::parse(hdr_sv);
  if (!parsed.is_object()) {
    if (error) *error = "failed to parse safetensors JSON header";
    return false;
  }
  const std::uint8_t* base = file.data() + 8 + hdr_len;
  const std::size_t payload_bytes = file.size() - (8 + hdr_len);
  for (const auto& [name, val] : parsed.members()) {
    if (name == "__metadata__") continue;
    if (!val.is_object()) continue;
    const auto* dtype = val.find("dtype");
    const auto* shape = val.find("shape");
    const auto* offsets = val.find("data_offsets");
    if (!dtype || !dtype->is_string() || !shape || !shape->is_array() ||
        !offsets || !offsets->is_array() || offsets->items().size() != 2) {
      continue;
    }
    const auto start = static_cast<std::uint64_t>(offsets->items()[0].as_size());
    const auto end = static_cast<std::uint64_t>(offsets->items()[1].as_size());
    if (end < start || end > payload_bytes) {
      if (error) *error = "safetensors tensor offset out of bounds: " + name;
      return false;
    }
    SafetensorEntry entry;
    entry.dtype = dtype->str();
    for (const auto& d : shape->items()) {
      entry.shape.push_back(static_cast<std::uint64_t>(d.as_size()));
    }
    entry.data_offset = start;
    entry.data_bytes = end - start;
    (*out)[name] = std::move(entry);
  }
  *data_base = base;
  *data_size = payload_bytes;
  return true;
}

}  // namespace

bool DiscoverComponentFiles(const std::filesystem::path& root,
                            ComponentFiles* out, std::string* error) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(root, ec)) {
    const std::string lower = ToLower(root.filename().string());
    if (lower.find("seedvr2") != std::string::npos && lower.ends_with(".gguf")) {
      out->dit_gguf = root;
      if (lower.find("7b") != std::string::npos) {
        out->dit_7b_gguf = root;
      } else {
        out->dit_3b_gguf = root;
      }
      const auto parent = root.parent_path();
      const auto vae_cand = parent / "ema_vae_fp16.safetensors";
      if (std::filesystem::is_regular_file(vae_cand, ec)) {
        out->vae_safetensors = vae_cand;
        return true;
      }
    }
    if (error) *error = "missing ema_vae_fp16.safetensors beside " + root.string();
    return false;
  }

  if (!std::filesystem::is_directory(root, ec)) {
    if (error) *error = "not a directory: " + root.string();
    return false;
  }

  for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    const std::string fn = entry.path().filename().string();
    const std::string lower = ToLower(fn);
    if (lower == "ema_vae_fp16.safetensors" ||
        (lower.find("vae") != std::string::npos && lower.ends_with(".safetensors"))) {
      out->vae_safetensors = entry.path();
    } else if (lower.find("seedvr2") != std::string::npos &&
               lower.ends_with(".gguf")) {
      if (lower.find("7b") != std::string::npos) {
        if (out->dit_7b_gguf.empty() || lower.find("q8_0") != std::string::npos) {
          out->dit_7b_gguf = entry.path();
        }
      } else if (lower.find("3b") != std::string::npos) {
        if (out->dit_3b_gguf.empty() || lower.find("q8_0") != std::string::npos) {
          out->dit_3b_gguf = entry.path();
        }
      } else if (out->dit_gguf.empty()) {
        out->dit_gguf = entry.path();
      }
    }
  }

  if (out->dit_gguf.empty()) {
    out->dit_gguf = !out->dit_3b_gguf.empty() ? out->dit_3b_gguf : out->dit_7b_gguf;
  }
  if (out->dit_gguf.empty() || out->vae_safetensors.empty()) {
    if (error) {
      *error = "SeedVR2 directory requires seedvr2_*.gguf and ema_vae_fp16.safetensors";
    }
    return false;
  }
  return true;
}

std::optional<ModelInventory> ModelInventory::Inspect(
    std::string_view model_root, std::string_view preferred_variant,
    std::string* error) {
  ModelInventory inv;
  if (!DiscoverComponentFiles(std::filesystem::path(model_root), &inv.files_,
                              error)) {
    return std::nullopt;
  }

  const std::string pref = ToLower(preferred_variant);
  std::filesystem::path chosen_gguf = inv.files_.dit_gguf;
  if (pref.find("7b") != std::string::npos && !inv.files_.dit_7b_gguf.empty()) {
    chosen_gguf = inv.files_.dit_7b_gguf;
  } else if (pref.find("3b") != std::string::npos &&
             !inv.files_.dit_3b_gguf.empty()) {
    chosen_gguf = inv.files_.dit_3b_gguf;
  }
  inv.files_.dit_gguf = chosen_gguf;

  auto reader = core::GgufReader::OpenFile(chosen_gguf, error);
  if (!reader) {
    return std::nullopt;
  }
  inv.gguf_ = std::shared_ptr<core::GgufReader>(std::move(reader));

  const std::string chosen_lower = ToLower(chosen_gguf.filename().string());
  if (chosen_lower.find("7b") != std::string::npos) {
    inv.config_.variant = Variant::k7B;
    inv.config_.hidden_dim = 3072;
    inv.config_.num_heads = 24;
    inv.config_.num_layers = 36;
  } else {
    inv.config_.variant = Variant::k3B;
    inv.config_.hidden_dim = 2560;
    inv.config_.num_heads = 20;
    inv.config_.num_layers = 32;
  }

  auto vae = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(inv.files_.vae_safetensors, error));
  if (!vae->valid()) {
    return std::nullopt;
  }
  if (!ParseSafetensorsHeader(*vae, &inv.vae_tensors_, &inv.vae_data_base_,
                              &inv.vae_data_size_, error)) {
    return std::nullopt;
  }
  inv.vae_file_ = std::move(vae);
  return inv;
}

}  // namespace gufo::seedvr2
