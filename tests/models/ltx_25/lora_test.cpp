#include "src/models/ltx_25/lora.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void WriteSafetensors(const fs::path& path, const std::string& header_json,
                      const std::vector<float>& payload) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  const std::uint64_t hdr_len = header_json.size();
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(header_json.data(), static_cast<std::streamsize>(hdr_len));
  if (!payload.empty()) {
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size() * sizeof(float)));
  }
  assert(out.good());
}

std::vector<int> MockBaseShape(std::string_view name) {
  if (name == "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight" ||
      name == "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight" ||
      name == "model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.weight" ||
      name == "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight") {
    return {8, 8};
  }
  if (name == "model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight") {
    return {16, 8};
  }
  return {};
}

void TestStandardLoraAndConnector() {
  const fs::path dir = fs::temp_directory_path() / "gufo_ltx25_lora_test";
  std::error_code ec;
  fs::remove_all(dir, ec);

  // 2x8 down, 8x2 up -> 16 + 16 = 32 floats; 1 alpha float = 33 floats;
  // plus connector 2x8 + 8x2 = 32 floats -> total 65 floats.
  std::vector<float> payload(65, 0.5F);
  payload[32] = 4.0F;  // alpha = 4.0, rank = 2 -> scale = 2.0

  const fs::path lora_path = dir / "test_lora.safetensors";
  WriteSafetensors(
      lora_path,
      R"({)"
      R"("transformer.transformer_blocks.0.attn1.to_q.lora_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]},)"
      R"("transformer.transformer_blocks.0.attn1.to_q.lora_up.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[64,128]},)"
      R"("transformer.transformer_blocks.0.attn1.to_q.alpha":{"dtype":"F32","shape":[],"data_offsets":[128,132]},)"
      R"("diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[132,196]},)"
      R"("diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_up.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[196,260]})"
      R"(})",
      payload);

  auto loaded = gufo::ltx_25::LoadLtx25Adapter(lora_path, MockBaseShape);
  assert(loaded.lora != nullptr);
  assert(loaded.lokr_patches.empty());
  assert(loaded.lora->patches().size() == 2);
  assert(loaded.lora->patches()[0].target ==
         "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight");
  assert(std::fabs(loaded.lora->patches()[0].scale - 2.0F) < 1e-5F);
  assert(loaded.lora->patches()[1].target ==
         "model.diffusion_model.video_embeddings_connector."
         "transformer_1d_blocks.0.attn1.to_q.weight");

  fs::remove_all(dir, ec);
}

void TestLokr() {
  const fs::path dir = fs::temp_directory_path() / "gufo_ltx25_lokr_test";
  std::error_code ec;
  fs::remove_all(dir, ec);

  std::vector<float> payload(2 * 2 + 4 * 4 + 1, 0.25F);
  payload.back() = 4.0F;  // alpha = 4, min(2,2)=2 -> scale = 2.0
  const fs::path lokr_path = dir / "test_lokr.safetensors";
  WriteSafetensors(
      lokr_path,
      R"({)"
      R"("model.diffusion_model.transformer_blocks.0.attn1.to_k.lokr_w1":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},)"
      R"("model.diffusion_model.transformer_blocks.0.attn1.to_k.lokr_w2":{"dtype":"F32","shape":[4,4],"data_offsets":[16,80]},)"
      R"("model.diffusion_model.transformer_blocks.0.attn1.to_k.alpha":{"dtype":"F32","shape":[],"data_offsets":[80,84]})"
      R"(})",
      payload);

  auto loaded = gufo::ltx_25::LoadLtx25Adapter(lokr_path, MockBaseShape);
  assert(loaded.lora == nullptr);
  assert(loaded.lokr_patches.size() == 1);
  assert(loaded.lokr_patches[0].target ==
         "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight");
  assert(loaded.lokr_patches[0].w1_rows == 2 &&
         loaded.lokr_patches[0].w2_rows == 4);
  assert(std::fabs(loaded.lokr_patches[0].scale - 2.0F) < 1e-5F);

  fs::remove_all(dir, ec);
}

void TestUnknownModuleThrows() {
  const fs::path dir = fs::temp_directory_path() / "gufo_ltx25_lora_bad_test";
  std::error_code ec;
  fs::remove_all(dir, ec);

  std::vector<float> payload(32, 0.5F);
  const fs::path bad_path = dir / "bad_lora.safetensors";
  WriteSafetensors(
      bad_path,
      R"({)"
      R"("transformer.nonexistent_module.lora_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]},)"
      R"("transformer.nonexistent_module.lora_up.weight":{"dtype":"F32","shape":[8,2],"data_offsets":[64,128]})"
      R"(})",
      payload);

  bool threw = false;
  try {
    (void)gufo::ltx_25::LoadLtx25Adapter(bad_path, MockBaseShape);
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
  fs::remove_all(dir, ec);
}

}  // namespace

int main() {
  TestStandardLoraAndConnector();
  TestLokr();
  TestUnknownModuleThrows();
  std::cout << "ltx_25_lora_test: ok\n";
  return 0;
}
