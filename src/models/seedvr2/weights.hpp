#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/platform/mapped_file.hpp"

namespace gufo::seedvr2 {

enum class Variant : std::uint8_t {
  k3B = 0,
  k7B = 1,
};

struct ComponentFiles {
  std::filesystem::path dit_safetensors;
  std::filesystem::path dit_3b_safetensors;
  std::filesystem::path dit_7b_safetensors;
  std::filesystem::path vae_safetensors;
};

struct SafetensorEntry {
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t data_offset{0};
  std::uint64_t data_bytes{0};
};

struct ModelConfig {
  Variant variant{Variant::k3B};
  int hidden_dim{2560};
  int num_heads{20};
  int head_dim{128};
  int num_layers{32};
  int in_channels{33};
  int out_channels{16};
  int patch_t{1};
  int patch_h{2};
  int patch_w{2};
  int vae_latent_channels{16};
};

class ModelInventory {
public:
  [[nodiscard]] static std::optional<ModelInventory> Inspect(
      std::string_view model_root, std::string_view preferred_variant = {},
      std::string* error = nullptr);

  [[nodiscard]] const ComponentFiles& files() const noexcept { return files_; }
  [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
  [[nodiscard]] const std::unordered_map<std::string, SafetensorEntry>&
  dit_tensors() const noexcept {
    return dit_tensors_;
  }
  [[nodiscard]] const std::uint8_t* dit_data_base() const noexcept {
    return dit_data_base_;
  }
  [[nodiscard]] std::size_t dit_data_size() const noexcept {
    return dit_data_size_;
  }
  [[nodiscard]] bool HasDitTensor(const std::string& name) const noexcept {
    return dit_tensors_.find(name) != dit_tensors_.end();
  }
  [[nodiscard]] const SafetensorEntry* FindDitTensor(
      const std::string& name) const noexcept {
    const auto it = dit_tensors_.find(name);
    return (it == dit_tensors_.end()) ? nullptr : &it->second;
  }
  [[nodiscard]] const std::unordered_map<std::string, SafetensorEntry>&
  vae_tensors() const noexcept {
    return vae_tensors_;
  }
  [[nodiscard]] const std::uint8_t* vae_data_base() const noexcept {
    return vae_data_base_;
  }
  [[nodiscard]] std::size_t vae_data_size() const noexcept {
    return vae_data_size_;
  }

private:
  ComponentFiles files_;
  ModelConfig config_;
  std::shared_ptr<platform::ReadOnlyMappedFile> dit_file_;
  std::unordered_map<std::string, SafetensorEntry> dit_tensors_;
  const std::uint8_t* dit_data_base_{nullptr};
  std::size_t dit_data_size_{0};
  std::shared_ptr<platform::ReadOnlyMappedFile> vae_file_;
  std::unordered_map<std::string, SafetensorEntry> vae_tensors_;
  const std::uint8_t* vae_data_base_{nullptr};
  std::size_t vae_data_size_{0};
};

[[nodiscard]] bool DiscoverComponentFiles(const std::filesystem::path& root,
                                          ComponentFiles* out,
                                          std::string* error = nullptr);

}  // namespace gufo::seedvr2
