#include "src/models/ltx_25/runtime.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/ltx_25/generation.hpp"
#include "src/models/ltx_25/probe.hpp"

namespace {

namespace fs = std::filesystem;

void WriteSafetensors(const fs::path& path, const std::string& header_json,
                      const std::vector<std::uint8_t>& payload) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  const std::uint64_t hdr_len = header_json.size();
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(header_json.data(), static_cast<std::streamsize>(hdr_len));
  if (!payload.empty()) {
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
  }
  assert(out.good());
}

void TestPresetsAndDuration() {
  std::string err;
  auto p = gufo::ltx_25::ResolveGenerationPreset("distilled-512", &err);
  assert(p.has_value());
  assert(p->internal_width == 512 && p->internal_height == 512);
  assert(p->evaluations == 8 && p->cfg_scale == 1.0F);
  assert(gufo::ltx_25::ValidateGenerationParameters(*p, &err));

  auto dev = gufo::ltx_25::ResolveGenerationPreset("dev-512", &err);
  assert(dev.has_value());
  assert(dev->evaluations == 30 && dev->cfg_scale == 3.0F);
  assert(gufo::ltx_25::ValidateGenerationParameters(*dev, &err));

  auto frames = gufo::ltx_25::ResolveDurationFrames("5", &err);
  assert(frames.has_value() && *frames == 121);
  auto bad_frames = gufo::ltx_25::ResolveDurationFrames("0", &err);
  assert(!bad_frames.has_value());

  auto bad_params = *p;
  bad_params.frames = 120;  // must satisfy (frames - 1) % 8 == 0
  assert(!gufo::ltx_25::ValidateGenerationParameters(bad_params, &err));
}

void TestInventoryAndProbe() {
  const fs::path root =
      fs::temp_directory_path() / "gufo_ltx25_runtime_test_fixture";
  std::error_code ec;
  fs::remove_all(root, ec);

  const std::vector<std::uint8_t> zeros(32, 0);
  WriteSafetensors(
      root / "diffusion_models" /
          "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
      R"({"__metadata__":{"h3ddle_ltx_transformer_layout":"input-major-v1"},"model.diffusion_model.transformer_blocks.0.attn1.to_q.weight":{"dtype":"I8","shape":[16,16],"data_offsets":[0,16]}})",
      zeros);
  WriteSafetensors(
      root / "text_encoders" /
          "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
      R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}})",
      zeros);
  WriteSafetensors(
      root / "vae" / "ltx-2.5-video-vae-conv-bf16.safetensors",
      R"({"decoder.conv_in.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}})",
      zeros);
  WriteSafetensors(
      root / "vae" / "ltx-2.5-audio-vae-bf16.safetensors",
      R"({"vocoder.conv_pre.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}})",
      zeros);

  assert(gufo::models::ltx_25::ProbeLtx25(root.string()));
  std::string err;
  assert(gufo::models::ltx_25::ResolveLtx25Artifacts(root.string(), "", &err));

  auto inv = gufo::ltx_25::ModelInventory::Inspect(root, {}, &err);
  assert(inv.has_value());
  assert(inv->files().is_distilled);
  assert(inv->dit_config().layout ==
         gufo::ltx_25::TransformerLayout::kInputMajorV1);
  assert(inv->TensorCount() == 4);
  const auto* q = inv->FindTensor(
      "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
  assert(q != nullptr && q->dtype == gufo::ltx_25::DType::kInt8);

  fs::remove_all(root, ec);
}

void WriteMinimalGguf(const fs::path& path, const std::string& tensor_name,
                      std::uint32_t ggml_type, std::uint64_t rows,
                      std::uint64_t cols, std::size_t payload_bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  auto write_u32 = [&](std::uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
  };
  auto write_u64 = [&](std::uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
  };
  out.write("GGUF", 4);
  write_u32(3);  // version
  write_u64(1);  // tensor_count
  write_u64(0);  // kv_count
  write_u64(tensor_name.size());
  out.write(tensor_name.data(), static_cast<std::streamsize>(tensor_name.size()));
  write_u32(2);  // ndims
  write_u64(cols);
  write_u64(rows);
  write_u32(ggml_type);
  write_u64(0);  // offset
  // Pad to 32-byte alignment
  const auto pos = static_cast<std::size_t>(out.tellp());
  const std::size_t aligned = ((pos + 31U) / 32U) * 32U;
  std::vector<char> pad(aligned - pos + payload_bytes, 0);
  out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
  assert(out.good());
}

void TestGgufRocmFpxInventory() {
  const fs::path root =
      fs::temp_directory_path() / "gufo_ltx25_gguf_rocmfpx_fixture";
  std::error_code ec;
  fs::remove_all(root, ec);

  WriteMinimalGguf(root / "LTX-2.5-22B-dev-Q4_0_ROCMFP4.gguf",
                   "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
                   100U, 32ULL, 32ULL, 32U * 18U);
  WriteMinimalGguf(root / "gemma4-12b-heretic-with-proj-ltx-2.5-Q8_0_ROCMFPX.gguf",
                   "model.layers.0.self_attn.q_proj.weight", 103U, 32ULL, 32ULL,
                   32U * 33U);

  const std::vector<std::uint8_t> zeros(32, 0);
  WriteSafetensors(
      root / "vae" / "ltx-2.5-video-vae-conv-bf16.safetensors",
      R"({"decoder.conv_in.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}})",
      zeros);
  WriteSafetensors(
      root / "vae" / "ltx-2.5-audio-vae-bf16.safetensors",
      R"({"vocoder.conv_pre.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}})",
      zeros);

  assert(gufo::models::ltx_25::ProbeLtx25(root.string()));
  std::string err;
  auto inv = gufo::ltx_25::ModelInventory::Inspect(root, {}, &err);
  assert(inv.has_value());
  assert(!inv->files().is_distilled);
  const auto* dit_q = inv->FindTensor(
      "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
  assert(dit_q != nullptr &&
         dit_q->dtype == gufo::ltx_25::DType::kQ4_0_RocmFp4);
  assert(dit_q->payload_bytes == 32ULL * 18ULL);

  const auto* te_q = inv->FindTensor("model.layers.0.self_attn.q_proj.weight");
  assert(te_q != nullptr && te_q->dtype == gufo::ltx_25::DType::kQ8_0_RocmFpx);
  assert(te_q->payload_bytes == 32ULL * 33ULL);

  fs::remove_all(root, ec);
}

}  // namespace

int main() {
  TestPresetsAndDuration();
  TestInventoryAndProbe();
  TestGgufRocmFpxInventory();
  std::cout << "ltx_25_runtime_test: ok\n";
  return 0;
}
