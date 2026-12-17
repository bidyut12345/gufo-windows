#include "safetensors.hpp"

#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>

namespace gufo::models::ace_music_v1_flash {

namespace json = gufo::json;

static_assert(sizeof(std::streamoff) >= 8,
              "64-bit streamoff required for >4 GiB safetensors files");

std::size_t TensorInfo::NumElements() const {
  std::size_t n = 1;
  for (std::int64_t d : shape) {
    if (d < 0)
      return 0;
    n *= static_cast<std::size_t>(d);
  }
  return n;
}

float Bf16ToFloat32(std::uint16_t bits) {
  std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::uint16_t Float32ToBf16(float value) {
  std::uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0) {
    return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (u >> 16U) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16U);
}

bool SafetensorsFile::Open(const std::string& path, std::string* error) {
  path_ = path;
  tensors_.clear();
  data_begin_ = 0;

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr)
      *error = "cannot open safetensors file: " + path;
    return false;
  }

  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char*>(&header_len), 8);
  if (!in || header_len == 0 || header_len > (128ULL << 20U)) {
    if (error != nullptr)
      *error = "invalid safetensors header length in " + path;
    return false;
  }

  std::string header_str(header_len, '\0');
  in.read(header_str.data(), static_cast<std::streamsize>(header_len));
  if (!in) {
    if (error != nullptr)
      *error = "truncated safetensors header in " + path;
    return false;
  }

  json::Value hdr;
  try {
    hdr = json::parse(header_str);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error =
          "JSON parse error in safetensors header " + path + ": " + e.what();
    return false;
  }
  if (!hdr.is_object()) {
    if (error != nullptr)
      *error = "safetensors header is not an object: " + path;
    return false;
  }

  data_begin_ = 8ULL + header_len;
  for (const auto& [key, val] : hdr.members()) {
    if (key == "__metadata__" || !val.is_object())
      continue;
    TensorInfo info;
    info.dtype = val.member_str("dtype");
    if (const auto* sp = val.find("shape"); sp && sp->is_array()) {
      for (const auto& d : sp->items()) {
        info.shape.push_back(static_cast<std::int64_t>(d.as_double(0)));
      }
    }
    if (const auto* off = val.find("data_offsets");
        off && off->is_array() && off->items().size() == 2) {
      const auto begin =
          static_cast<std::uint64_t>(off->items()[0].as_double(0));
      const auto end = static_cast<std::uint64_t>(off->items()[1].as_double(0));
      info.data_offset = begin;
      info.data_size = end >= begin ? (end - begin) : 0;
    }
    tensors_.emplace(key, std::move(info));
  }
  return true;
}

bool SafetensorsFile::HasTensor(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const TensorInfo* SafetensorsFile::GetInfo(const std::string& name) const {
  const auto it = tensors_.find(name);
  return it != tensors_.end() ? &it->second : nullptr;
}

std::vector<std::string> SafetensorsFile::Keys() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto& [k, _] : tensors_)
    out.push_back(k);
  return out;
}

bool SafetensorsFile::ReadRaw(const std::string& name,
                              std::vector<std::uint8_t>* out,
                              std::string* error) const {
  const TensorInfo* info = GetInfo(name);
  if (info == nullptr) {
    if (error != nullptr)
      *error = "missing tensor '" + name + "' in " + path_;
    return false;
  }
  out->resize(info->data_size);
  if (info->data_size == 0)
    return true;
  std::ifstream in(path_, std::ios::binary);
  if (!in) {
    if (error != nullptr)
      *error = "cannot reopen safetensors file: " + path_;
    return false;
  }
  in.seekg(static_cast<std::streamoff>(data_begin_ + info->data_offset),
           std::ios::beg);
  in.read(reinterpret_cast<char*>(out->data()),
          static_cast<std::streamsize>(info->data_size));
  if (!in) {
    if (error != nullptr)
      *error = "failed reading tensor '" + name + "' from " + path_;
    return false;
  }
  return true;
}

bool SafetensorsFile::ReadBf16(const std::string& name,
                               std::vector<std::uint16_t>* out,
                               std::string* error) const {
  const TensorInfo* info = GetInfo(name);
  if (info == nullptr) {
    if (error != nullptr)
      *error = "missing tensor '" + name + "' in " + path_;
    return false;
  }
  const std::size_t n = info->NumElements();
  if (info->dtype == "BF16") {
    std::vector<std::uint8_t> raw;
    if (!ReadRaw(name, &raw, error))
      return false;
    if (raw.size() != n * sizeof(std::uint16_t)) {
      if (error != nullptr)
        *error = "size mismatch for BF16 tensor " + name;
      return false;
    }
    out->resize(n);
    if (n > 0)
      std::memcpy(out->data(), raw.data(), raw.size());
    return true;
  }
  if (info->dtype == "F32") {
    std::vector<float> f32;
    if (!ReadFloat32(name, &f32, error))
      return false;
    out->resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      (*out)[i] = Float32ToBf16(f32[i]);
    }
    return true;
  }
  if (error != nullptr)
    *error = "unsupported dtype '" + info->dtype + "' for BF16 read on " + name;
  return false;
}

bool SafetensorsFile::ReadFloat32(const std::string& name,
                                  std::vector<float>* out,
                                  std::string* error) const {
  const TensorInfo* info = GetInfo(name);
  if (info == nullptr) {
    if (error != nullptr)
      *error = "missing tensor '" + name + "' in " + path_;
    return false;
  }
  const std::size_t n = info->NumElements();
  std::vector<std::uint8_t> raw;
  if (!ReadRaw(name, &raw, error))
    return false;
  out->resize(n);
  if (info->dtype == "F32") {
    if (raw.size() != n * sizeof(float)) {
      if (error != nullptr)
        *error = "size mismatch for F32 tensor " + name;
      return false;
    }
    if (n > 0)
      std::memcpy(out->data(), raw.data(), raw.size());
    return true;
  }
  if (info->dtype == "BF16") {
    if (raw.size() != n * sizeof(std::uint16_t)) {
      if (error != nullptr)
        *error = "size mismatch for BF16->F32 tensor " + name;
      return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      (*out)[i] = Bf16ToFloat32(bits);
    }
    return true;
  }
  if (error != nullptr)
    *error = "unsupported dtype '" + info->dtype + "' for F32 read on " + name;
  return false;
}

}  // namespace gufo::models::ace_music_v1_flash
