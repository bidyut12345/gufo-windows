#include "src/models/minimax_h3/corrector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "src/core/platform/mapped_file.hpp"
#include "src/models/minimax_h3/json.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::uint64_t kMaxCorrectorHeaderBytes = 64U << 20U;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool ParseDTypeName(std::string_view name, DType* out) noexcept {
  if (name == "F32") {
    *out = DType::kFloat32;
    return true;
  }
  if (name == "BF16") {
    *out = DType::kBFloat16;
    return true;
  }
  if (name == "F16") {
    *out = DType::kFloat16;
    return true;
  }
  return false;
}

bool ReadExactAt(const platform::PlatformFile& file, void* dst,
                 std::size_t bytes, std::uint64_t offset) {
  std::size_t done = 0;
  while (done < bytes) {
    const std::size_t n = platform::ReadFileAt(
        file, static_cast<std::byte*>(dst) + done, bytes - done, offset + done);
    if (n == 0U) {
      return false;
    }
    done += n;
  }
  return true;
}

}  // namespace

bool ParseCorrectorMetadata(std::string_view metadata_json,
                            CorrectorConfig* out, std::string* error) {
  if (out == nullptr) {
    SetError(error, "invalid output pointer for H3 corrector metadata");
    return false;
  }
  try {
    const json::Value parsed = json::Parse(metadata_json);
    if (!parsed.IsObject()) {
      SetError(error, "H3 corrector metadata must be a JSON object");
      return false;
    }
    CorrectorConfig cfg;
    if (const json::Value* v = parsed.Find("video_channels")) {
      cfg.video_channels = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("text_dim")) {
      cfg.text_dim = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("width")) {
      cfg.width = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("depth")) {
      cfg.depth = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("heads")) {
      cfg.heads = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("head_dim")) {
      cfg.head_dim = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("mlp_ratio")) {
      cfg.mlp_ratio = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("time_embed_dim")) {
      cfg.time_embed_dim = static_cast<int>(v->AsInt64());
    }
    if (const json::Value* v = parsed.Find("norm_eps")) {
      cfg.norm_eps = static_cast<float>(v->AsDouble());
    }
    if (const json::Value* v = parsed.Find("patch")) {
      const auto& arr = v->AsArray();
      if (arr.size() != 3U) {
        SetError(error, "H3 corrector 'patch' must have 3 elements");
        return false;
      }
      cfg.patch = {static_cast<int>(arr[0].AsInt64()),
                   static_cast<int>(arr[1].AsInt64()),
                   static_cast<int>(arr[2].AsInt64())};
    }
    if (cfg.video_channels != static_cast<int>(kCorrectorVideoChannels) ||
        cfg.text_dim != static_cast<int>(kCorrectorTextDim) ||
        cfg.width != static_cast<int>(kCorrectorWidth) ||
        cfg.depth != static_cast<int>(kCorrectorDepth) ||
        cfg.heads != static_cast<int>(kCorrectorHeads) ||
        cfg.head_dim != static_cast<int>(kCorrectorHeadDim) ||
        cfg.mlp_ratio != static_cast<int>(kCorrectorMlpRatio) ||
        cfg.time_embed_dim != static_cast<int>(kCorrectorTimeEmbedDim) ||
        cfg.patch != std::array<int, 3>{1, 2, 2} ||
        !std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.0F) {
      SetError(error, "unsupported H3 corrector architecture in metadata");
      return false;
    }
    *out = cfg;
    return true;
  } catch (const std::exception& exc) {
    SetError(error, std::string("invalid H3 corrector metadata: ") + exc.what());
    return false;
  }
}

bool InspectCorrectorSafetensors(const std::filesystem::path& path,
                                 CorrectorSafetensorsInfo* out,
                                 std::string* error) {
  if (out == nullptr) {
    SetError(error, "invalid output pointer for H3 corrector safetensors");
    return false;
  }
  std::string open_err;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_err);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open H3 corrector " + path.string() + ": " +
                        open_err);
    return false;
  }
  const auto file_size = platform::FileSizeBytes(file);
  if (!file_size.has_value() || *file_size < 8U) {
    platform::CloseFile(file);
    SetError(error, "invalid H3 corrector safetensors file: " + path.string());
    return false;
  }
  std::uint64_t header_len = 0;
  std::array<std::byte, 8> len_buf{};
  if (!ReadExactAt(file, len_buf.data(), 8U, 0U)) {
    platform::CloseFile(file);
    SetError(error, "cannot read H3 corrector header length");
    return false;
  }
  std::memcpy(&header_len, len_buf.data(), 8U);
  if (header_len == 0U || header_len > kMaxCorrectorHeaderBytes ||
      header_len > *file_size - 8U) {
    platform::CloseFile(file);
    SetError(error, "invalid H3 corrector safetensors header length");
    return false;
  }
  std::string header_str(static_cast<std::size_t>(header_len), '\0');
  if (!ReadExactAt(file, header_str.data(), header_str.size(), 8U)) {
    platform::CloseFile(file);
    SetError(error, "cannot read H3 corrector safetensors header");
    return false;
  }
  platform::CloseFile(file);

  try {
    const json::Value root = json::Parse(header_str);
    if (!root.IsObject()) {
      SetError(error, "H3 corrector header must be a JSON object");
      return false;
    }
    const json::Value* meta = root.Find("__metadata__");
    if (meta == nullptr || !meta->IsObject()) {
      SetError(error, "H3 corrector safetensors lacks __metadata__");
      return false;
    }
    const json::Value* cfg_val = meta->Find("h3_corrector");
    if (cfg_val == nullptr || !cfg_val->IsString()) {
      SetError(error, "H3 corrector metadata lacks 'h3_corrector' key");
      return false;
    }
    CorrectorConfig cfg;
    if (!ParseCorrectorMetadata(cfg_val->AsString(), &cfg, error)) {
      return false;
    }
    const std::uint64_t payload_base = 8U + header_len;
    const std::uint64_t payload_limit = *file_size - payload_base;
    CorrectorSafetensorsInfo info;
    info.config = cfg;
    info.file_bytes = *file_size;
    for (const auto& [name, entry_val] : root.AsObject()) {
      if (name == "__metadata__") {
        continue;
      }
      if (!entry_val.IsObject()) {
        SetError(error, "invalid tensor entry in H3 corrector: " + name);
        return false;
      }
      const json::Value* dtype_val = entry_val.Find("dtype");
      const json::Value* shape_val = entry_val.Find("shape");
      const json::Value* offsets_val = entry_val.Find("data_offsets");
      if (dtype_val == nullptr || !dtype_val->IsString() ||
          shape_val == nullptr || !shape_val->IsArray() ||
          offsets_val == nullptr || !offsets_val->IsArray() ||
          offsets_val->AsArray().size() != 2U) {
        SetError(error, "malformed tensor metadata in H3 corrector: " + name);
        return false;
      }
      DType dtype = DType::kFloat32;
      if (!ParseDTypeName(dtype_val->AsString(), &dtype)) {
        SetError(error, "unsupported tensor dtype in H3 corrector: " + name);
        return false;
      }
      const auto& offs = offsets_val->AsArray();
      const std::uint64_t begin = offs[0].AsUint64();
      const std::uint64_t end = offs[1].AsUint64();
      if (end <= begin || end > payload_limit) {
        SetError(error, "invalid tensor offsets in H3 corrector: " + name);
        return false;
      }
      std::vector<std::uint64_t> shape;
      std::uint64_t elements = 1;
      for (const json::Value& d : shape_val->AsArray()) {
        const std::uint64_t dim = d.AsUint64();
        if (dim == 0U ||
            elements > std::numeric_limits<std::uint64_t>::max() / dim) {
          SetError(error, "invalid tensor shape in H3 corrector: " + name);
          return false;
        }
        elements *= dim;
        shape.push_back(dim);
      }
      const std::uint64_t expected_bytes = elements * DTypeSize(dtype);
      if (end - begin != expected_bytes) {
        SetError(error, "tensor byte size mismatch in H3 corrector: " + name);
        return false;
      }
      info.tensors.emplace(name, CorrectorTensorEntry{
                                     .dtype = dtype,
                                     .shape = std::move(shape),
                                     .file_offset = payload_base + begin,
                                     .payload_bytes = expected_bytes,
                                 });
    }
    *out = std::move(info);
    return true;
  } catch (const std::exception& exc) {
    SetError(error, std::string("failed parsing H3 corrector header: ") +
                        exc.what());
    return false;
  }
}

std::optional<std::filesystem::path> ResolveS3CorrectorPath(
    const std::filesystem::path& model_root, std::string_view variant_dir,
    const std::filesystem::path& source_manifest,
    const std::filesystem::path& explicit_path, std::string* error) {
  std::error_code ec;
  if (!explicit_path.empty()) {
    if (std::filesystem::is_regular_file(explicit_path, ec)) {
      return explicit_path;
    }
    SetError(error, "S3 corrector file not found at --s3-corrector path: " +
                        explicit_path.string());
    return std::nullopt;
  }

  std::vector<std::filesystem::path> candidates;
  if (!model_root.empty()) {
    candidates.push_back(model_root / "s3_corrector.safetensors");
    if (!variant_dir.empty()) {
      candidates.push_back(model_root / variant_dir /
                           "s3_corrector.safetensors");
      candidates.push_back(model_root / variant_dir / "transformer" /
                           "s3_corrector.safetensors");
    }
    candidates.push_back(model_root / "h3_correctors" /
                         "s3_corrector.safetensors");
    if (model_root.has_parent_path()) {
      const auto parent = model_root.parent_path();
      candidates.push_back(parent / "s3_corrector.safetensors");
      candidates.push_back(parent / "h3_correctors" /
                           "s3_corrector.safetensors");
      if (parent.has_parent_path()) {
        candidates.push_back(parent.parent_path() /
                             "s3_corrector.safetensors");
      }
    }
  }
  if (!source_manifest.empty() && source_manifest.has_parent_path()) {
    candidates.push_back(source_manifest.parent_path() /
                         "s3_corrector.safetensors");
  }

  for (const auto& cand : candidates) {
    ec.clear();
    if (std::filesystem::is_regular_file(cand, ec)) {
      return cand;
    }
  }

  SetError(
      error,
      "Sulphur-3 selected and S3 corrector is enabled, but "
      "s3_corrector.safetensors was not found near '" +
          model_root.string() +
          "'; place s3_corrector.safetensors in the model folder, pass "
          "--s3-corrector <path>, or disable with --no-s3-corrector");
  return std::nullopt;
}

void ComputeCorrectorTimeEmbedding(float sigma, float sigma_next,
                                   std::span<float> out_768) noexcept {
  if (out_768.size() < 3U * kCorrectorTimeEmbedDim) {
    return;
  }
  constexpr std::size_t half = kCorrectorTimeEmbedDim / 2U;
  const float values[3] = {sigma, sigma_next, sigma - sigma_next};
  const float log_max_period = std::log(10000.0F);
  for (std::size_t slot = 0; slot < 3U; ++slot) {
    float* dst = out_768.data() + slot * kCorrectorTimeEmbedDim;
    const float s = values[slot] * 1000.0F;
    for (std::size_t i = 0; i < half; ++i) {
      const float freq =
          std::exp(-log_max_period * static_cast<float>(i) /
                   static_cast<float>(half));
      const float angle = s * freq;
      dst[i] = std::cos(angle);
      dst[half + i] = std::sin(angle);
    }
  }
}

void BoundCorrectorResidualHost(std::span<const float> raw,
                                std::span<const float> velocity,
                                float budget_fraction, float velocity_floor,
                                std::span<float> applied,
                                float* ratio_out) noexcept {
  const std::size_t n = std::min({raw.size(), velocity.size(), applied.size()});
  if (n == 0U) {
    if (ratio_out != nullptr) {
      *ratio_out = 0.0F;
    }
    return;
  }
  double sum_v2 = 0.0;
  double sum_r2 = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(velocity[i]);
    const double r = static_cast<double>(raw[i]);
    sum_v2 += v * v;
    sum_r2 += r * r;
  }
  const double mean_v2 = sum_v2 / static_cast<double>(n);
  const double mean_r2 = sum_r2 / static_cast<double>(n);
  const double base_rms = std::sqrt(mean_v2);
  const double budget =
      static_cast<double>(budget_fraction) *
      std::max(base_rms, static_cast<double>(velocity_floor));
  const double budget2 = std::max(budget * budget, 1e-12);
  const double scale = 1.0 / std::sqrt(1.0 + mean_r2 / budget2);
  for (std::size_t i = 0; i < n; ++i) {
    applied[i] = static_cast<float>(static_cast<double>(raw[i]) * scale);
  }
  if (ratio_out != nullptr) {
    const double applied_rms = std::sqrt(mean_r2) * scale;
    *ratio_out = static_cast<float>(applied_rms / std::max(base_rms, 1e-12));
  }
}

#if !defined(ENGINE_ENABLE_HIP)

struct S3CorrectorSession::Impl {};

S3CorrectorSession::S3CorrectorSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
S3CorrectorSession::~S3CorrectorSession() = default;
S3CorrectorSession::S3CorrectorSession(S3CorrectorSession&&) noexcept = default;
S3CorrectorSession& S3CorrectorSession::operator=(
    S3CorrectorSession&&) noexcept = default;

std::unique_ptr<S3CorrectorSession> S3CorrectorSession::Create(
    const std::filesystem::path&, std::span<const std::uint16_t>, std::size_t,
    const GenerationGeometry&, const CancellationToken*, std::string* error) {
  SetError(error, "MiniMax H3 S3 corrector requires a HIP-enabled build");
  return nullptr;
}

bool S3CorrectorSession::ApplyStep(float*, float*, float, float, float, float,
                                   float, void*, std::string* error) {
  SetError(error, "MiniMax H3 S3 corrector requires a HIP-enabled build");
  return false;
}

#endif

}  // namespace gufo::minimax_h3
