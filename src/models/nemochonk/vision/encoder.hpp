#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/models/nemochonk/vision/prompt.hpp"

namespace gufo::models::nemochonk::vision {

struct EncodedImage {
  float* device_ptr{nullptr};
  std::size_t tokens{0};
  std::size_t dim{0};

  EncodedImage() = default;
  ~EncodedImage();
  EncodedImage(const EncodedImage&) = delete;
  EncodedImage& operator=(const EncodedImage&) = delete;
};

class Encoder {
public:
  [[nodiscard]] static std::shared_ptr<Encoder> Create(
      const std::string& path, std::uint32_t expected_proj_dim,
      std::string* error);

  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  [[nodiscard]] const PixtralConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const std::string& identity() const noexcept {
    return identity_;
  }
  [[nodiscard]] bool has_img_break() const noexcept {
    return has_img_break_;
  }
  [[nodiscard]] std::size_t resident_bytes() const noexcept {
    return resident_bytes_;
  }

  [[nodiscard]] std::shared_ptr<const EncodedImage> Encode(
      const PreparedImage& image, std::string* error);

private:
  struct Impl;
  Encoder(PixtralConfig cfg, std::string identity, bool has_img_break,
          std::size_t resident_bytes, std::unique_ptr<Impl> impl);

  PixtralConfig cfg_;
  std::string identity_;
  bool has_img_break_{false};
  std::size_t resident_bytes_{0};
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk::vision
