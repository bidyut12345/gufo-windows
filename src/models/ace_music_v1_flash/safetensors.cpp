#include "safetensors.hpp"

#include <cstring>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <string_view>

namespace gufo::models::ace_music_v1_flash {

namespace json = gufo::json;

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
  mapped_.Close();

  std::string map_err;
  mapped_ = gufo::platform::ReadOnlyMappedFile::Open(path, &map_err);
  if (!mapped_.valid()) {
    if (error != nullptr)
      *error = "cannot open safetensors file: " + path +
               (map_err.empty() ? "" : " (" + map_err + ")");
    return false;
  }

  if (mapped_.size() < 8) {
    if (error != nullptr)
      *error = "truncated safetensors file: " + path;
    mapped_.Close();
    return false;
  }

  std::uint64_t header_len = 0;
  std::memcpy(&header_len, mapped_.data(), sizeof(header_len));
  if (header_len == 0 || header_len > (128ULL << 20U) ||
      8ULL + header_len > mapped_.size()) {
    if (error != nullptr)
      *error = "invalid safetensors header length in " + path;
    mapped_.Close();
    return false;
  }

  const std::string_view header_sv(
      reinterpret_cast<const char*>(mapped_.data() + 8),
      static_cast<std::size_t>(header_len));

  json::Value hdr;
  try {
    hdr = json::parse(header_sv);
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error =
          "JSON parse error in safetensors header " + path + ": " + e.what();
    mapped_.Close();
    return false;
  }
  if (!hdr.is_object()) {
    if (error != nullptr)
      *error = "safetensors header is not an object: " + path;
    mapped_.Close();
    return false;
  }

  data_begin_ = 8ULL + header_len;
  tensors_.reserve(hdr.members().size());
  for (const auto& [key, val] : hdr.members()) {
    if (key == "__metadata__" || !val.is_object())
      continue;
    TensorInfo info;
    info.dtype = val.member_str("dtype");
    if (const auto* sp = val.find("shape"); sp && sp->is_array()) {
      info.shape.reserve(sp->items().size());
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

const std::uint8_t* SafetensorsFile::TensorData(
    const TensorInfo& info) const noexcept {
  if (!mapped_.valid())
    return nullptr;
  const std::uint64_t start = data_begin_ + info.data_offset;
  if (start < data_begin_ || start > mapped_.size() ||
      info.data_size > mapped_.size() - start) {
    return nullptr;
  }
  return mapped_.data() + start;
}

void SafetensorsFile::Prefault() const noexcept {
  if (!mapped_.valid() || mapped_.size() <= data_begin_)
    return;
  try {
    gufo::platform::PrefaultMappedRange(
        mapped_.data() + data_begin_,
        mapped_.size() - static_cast<std::size_t>(data_begin_));
  } catch (...) {
    // Best-effort prefetch; any actual read error surfaces on tensor copy.
  }
}

void SafetensorsFile::ReleasePages() const noexcept {
  if (!mapped_.valid())
    return;
  gufo::platform::ReleaseMappedPages(mapped_.data(), mapped_.size());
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
  out->resize(static_cast<std::size_t>(info->data_size));
  if (info->data_size == 0)
    return true;
  const std::uint8_t* src = TensorData(*info);
  if (src == nullptr) {
    if (error != nullptr)
      *error = "tensor '" + name + "' out of bounds in " + path_;
    return false;
  }
  std::memcpy(out->data(), src, static_cast<std::size_t>(info->data_size));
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
  const std::uint8_t* src = TensorData(*info);
  if (src == nullptr) {
    if (error != nullptr)
      *error = "tensor '" + name + "' out of bounds in " + path_;
    return false;
  }
  if (info->dtype == "BF16") {
    if (info->data_size != n * sizeof(std::uint16_t)) {
      if (error != nullptr)
        *error = "size mismatch for BF16 tensor " + name;
      return false;
    }
    out->resize(n);
    if (n > 0)
      std::memcpy(out->data(), src, static_cast<std::size_t>(info->data_size));
    return true;
  }
  if (info->dtype == "F32") {
    if (info->data_size != n * sizeof(float)) {
      if (error != nullptr)
        *error = "size mismatch for F32->BF16 tensor " + name;
      return false;
    }
    out->resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      float v = 0.0f;
      std::memcpy(&v, src + i * sizeof(float), sizeof(float));
      (*out)[i] = Float32ToBf16(v);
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
  const std::uint8_t* src = TensorData(*info);
  if (src == nullptr) {
    if (error != nullptr)
      *error = "tensor '" + name + "' out of bounds in " + path_;
    return false;
  }
  out->resize(n);
  if (info->dtype == "F32") {
    if (info->data_size != n * sizeof(float)) {
      if (error != nullptr)
        *error = "size mismatch for F32 tensor " + name;
      return false;
    }
    if (n > 0)
      std::memcpy(out->data(), src, static_cast<std::size_t>(info->data_size));
    return true;
  }
  if (info->dtype == "BF16") {
    if (info->data_size != n * sizeof(std::uint16_t)) {
      if (error != nullptr)
        *error = "size mismatch for BF16->F32 tensor " + name;
      return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + i * sizeof(std::uint16_t),
                  sizeof(std::uint16_t));
      (*out)[i] = Bf16ToFloat32(bits);
    }
    return true;
  }
  if (error != nullptr)
    *error = "unsupported dtype '" + info->dtype + "' for F32 read on " + name;
  return false;
}

}  // namespace gufo::models::ace_music_v1_flash
