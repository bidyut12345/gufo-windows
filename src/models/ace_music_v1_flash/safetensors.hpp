#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/platform/mapped_file.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace gufo::models::ace_music_v1_flash {

struct TensorInfo {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t data_offset = 0;
  std::uint64_t data_size = 0;

  std::size_t NumElements() const;
};

class SafetensorsFile {
public:
  bool Open(const std::string& path, std::string* error = nullptr);
  bool HasTensor(const std::string& name) const;
  const TensorInfo* GetInfo(const std::string& name) const;
  std::vector<std::string> Keys() const;

  /// Returns a direct read-only pointer into the memory-mapped tensor payload,
  /// or nullptr if the tensor is missing or out of bounds.
  const std::uint8_t* TensorData(const TensorInfo& info) const noexcept;

  /// Parallel-prefaults the tensor payload region into OS page cache.
  void Prefault() const noexcept;

  /// Releases resident working-set pages after GPU uploads are synchronized.
  void ReleasePages() const noexcept;

  std::size_t FileSize() const noexcept { return mapped_.size(); }

  bool ReadRaw(const std::string& name, std::vector<std::uint8_t>* out,
               std::string* error = nullptr) const;
  bool ReadBf16(const std::string& name, std::vector<std::uint16_t>* out,
                std::string* error = nullptr) const;
  bool ReadFloat32(const std::string& name, std::vector<float>* out,
                   std::string* error = nullptr) const;

private:
  std::string path_;
  gufo::platform::ReadOnlyMappedFile mapped_;
  std::uint64_t data_begin_ = 0;
  std::unordered_map<std::string, TensorInfo> tensors_;
};

float Bf16ToFloat32(std::uint16_t bits);
std::uint16_t Float32ToBf16(float value);

}  // namespace gufo::models::ace_music_v1_flash
