#pragma once

#include <cstdint>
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

  bool ReadRaw(const std::string& name, std::vector<std::uint8_t>* out,
               std::string* error = nullptr) const;
  bool ReadBf16(const std::string& name, std::vector<std::uint16_t>* out,
                std::string* error = nullptr) const;
  bool ReadFloat32(const std::string& name, std::vector<float>* out,
                   std::string* error = nullptr) const;

private:
  std::string path_;
  std::uint64_t data_begin_ = 0;
  std::unordered_map<std::string, TensorInfo> tensors_;
};

float Bf16ToFloat32(std::uint16_t bits);
std::uint16_t Float32ToBf16(float value);

}  // namespace gufo::models::ace_music_v1_flash
