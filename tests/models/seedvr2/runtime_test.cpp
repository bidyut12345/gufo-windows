#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "src/models/seedvr2/vae_hip.hpp"
#endif

#include "src/models/seedvr2/generation.hpp"
#include "src/models/seedvr2/probe.hpp"
#include "src/models/seedvr2/weights.hpp"

namespace {

void WriteTinySafetensors(const std::filesystem::path& path,
                          const std::string& tensor_name,
                          const std::string& dtype,
                          const std::vector<std::uint64_t>& shape,
                          std::size_t elem_bytes) {
  std::uint64_t total_elems = 1;
  for (std::uint64_t d : shape) {
    total_elems *= d;
  }
  const std::uint64_t data_bytes = total_elems * elem_bytes;
  std::string shape_json = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0)
      shape_json += ",";
    shape_json += std::to_string(shape[i]);
  }
  shape_json += "]";
  const std::string hdr = "{\"" + tensor_name + "\":{\"dtype\":\"" + dtype +
                          "\",\"shape\":" + shape_json +
                          ",\"data_offsets\":[0," + std::to_string(data_bytes) +
                          "]}}";
  const std::uint64_t hdr_len = static_cast<std::uint64_t>(hdr.size());
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  std::vector<char> zeros(static_cast<std::size_t>(data_bytes), 0);
  if (!zeros.empty()) {
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  assert(out.good());
}

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(const std::string& name) {
    path = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

int main() {
  using namespace gufo::models::seedvr2;

  assert(!ProbeSeedVr2("nonexistent_seedvr2_dir"));

  auto p2 = ResolvePreset("2x");
  assert(p2.has_value());
  assert(p2->preset == "2x");
  assert(p2->evaluations == 1);

  auto p3 = ResolvePreset("3x");
  assert(p3.has_value());
  assert(p3->preset == "3x");

  auto dur = ResolveDuration("5");
  assert(dur.has_value());
  assert(*dur == 120);

  std::string err;
  assert(ValidateParameters(*p2, &err));

  const auto json = ParametersJson(*p3, 42, "abc");
  assert(json.find("\"3x\"") != std::string::npos);

  // 1. 3B FP16 safetensors discovery + inspection.
  {
    ScopedTempDir tmp("gufo_seedvr2_test_3b_fp16");
    WriteTinySafetensors(tmp.path / "seedvr2_ema_3b_fp16.safetensors",
                         "vid_in.proj.weight", "F16", {2560, 132}, 2);
    WriteTinySafetensors(tmp.path / "ema_vae_fp16.safetensors",
                         "decoder.conv_in.bias", "F16", {512}, 2);
    assert(ProbeSeedVr2(tmp.path.string()));
    std::string inv_err;
    auto inv = gufo::seedvr2::ModelInventory::Inspect(tmp.path.string(), "3b",
                                                      &inv_err);
    assert(inv.has_value());
    assert(inv->config().variant == gufo::seedvr2::Variant::k3B);
    assert(inv->config().hidden_dim == 2560);
    assert(inv->HasDitTensor("vid_in.proj.weight"));
    assert(!inv->vae_tensors().empty());
  }

  // 2. 7B BF16 safetensors discovery + inspection.
  {
    ScopedTempDir tmp("gufo_seedvr2_test_7b_bf16");
    WriteTinySafetensors(tmp.path / "seedvr2_ema_7b_bf16.safetensors",
                         "vid_in.proj.weight", "BF16", {3072, 132}, 2);
    WriteTinySafetensors(tmp.path / "ema_vae_fp16.safetensors",
                         "decoder.conv_in.bias", "F16", {512}, 2);
    assert(ProbeSeedVr2(tmp.path.string()));
    std::string inv_err;
    auto inv = gufo::seedvr2::ModelInventory::Inspect(tmp.path.string(), "7b",
                                                      &inv_err);
    assert(inv.has_value());
    assert(inv->config().variant == gufo::seedvr2::Variant::k7B);
    assert(inv->config().hidden_dim == 3072);
    assert(inv->HasDitTensor("vid_in.proj.weight"));
  }

  // 3. Preference ranking: bf16 > fp16 > fp8.
  {
    ScopedTempDir tmp("gufo_seedvr2_test_pref");
    WriteTinySafetensors(tmp.path / "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                         "vid_in.proj.weight", "F8_E4M3", {2560, 132}, 1);
    WriteTinySafetensors(tmp.path / "seedvr2_ema_3b_fp16.safetensors",
                         "vid_in.proj.weight", "F16", {2560, 132}, 2);
    WriteTinySafetensors(tmp.path / "seedvr2_ema_3b_bf16.safetensors",
                         "vid_in.proj.weight", "BF16", {2560, 132}, 2);
    WriteTinySafetensors(tmp.path / "ema_vae_fp16.safetensors",
                         "decoder.conv_in.bias", "F16", {512}, 2);
    auto inv = gufo::seedvr2::ModelInventory::Inspect(tmp.path.string(), "3b");
    assert(inv.has_value());
    assert(inv->files().dit_safetensors.filename() ==
           "seedvr2_ema_3b_bf16.safetensors");
  }

  // 4. Legacy GGUF-only directory is rejected.
  {
    ScopedTempDir tmp("gufo_seedvr2_test_gguf_reject");
    {
      std::ofstream g(tmp.path / "seedvr2_ema_3b-Q8_0.gguf", std::ios::binary);
      g << "GGUF";
    }
    WriteTinySafetensors(tmp.path / "ema_vae_fp16.safetensors",
                         "decoder.conv_in.bias", "F16", {512}, 2);
    assert(!ProbeSeedVr2(tmp.path.string()));
  }

  // 5. Live model directory check (when safetensors weights are present).
  const std::filesystem::path weights_dir("C:/AI/gufo-upscaler-seedvr");
  if (ProbeSeedVr2(weights_dir.string())) {
    std::string inv_err;
    auto inv3 = gufo::seedvr2::ModelInventory::Inspect(weights_dir.string(),
                                                       "3b", &inv_err);
    if (inv3.has_value()) {
      assert(inv3->config().variant == gufo::seedvr2::Variant::k3B);
      assert(inv3->config().hidden_dim == 2560);
      assert(inv3->config().num_layers == 32);
      assert(!inv3->dit_tensors().empty());
      assert(!inv3->vae_tensors().empty());
      std::cout << "Verified live SeedVR2 3B safetensors + VAE inventory\n";
      if (!inv3->files().dit_7b_safetensors.empty()) {
        std::string inv7_err;
        auto inv7 = gufo::seedvr2::ModelInventory::Inspect(weights_dir.string(),
                                                           "7b", &inv7_err);
        assert(inv7.has_value());
        assert(inv7->config().variant == gufo::seedvr2::Variant::k7B);
        assert(inv7->config().hidden_dim == 3072);
        assert(inv7->config().num_layers == 36);
        assert(!inv7->dit_tensors().empty());
        std::cout << "Verified live SeedVR2 7B safetensors + VAE inventory\n";
      }
    } else {
      std::cout << "SeedVR2 weights present but incomplete (" << inv_err
                << ")\n";
    }
  }

#if defined(ENGINE_ENABLE_HIP)
  // 6. HIP VAE roundtrip smoke check (t=1 and t=5) when local VAE weights
  // exist.
  const std::filesystem::path live_vae =
      weights_dir / "ema_vae_fp16.safetensors";
  std::error_code ec;
  if (std::filesystem::is_regular_file(live_vae, ec)) {
    ScopedTempDir tmp("gufo_seedvr2_test_hip_vae");
    WriteTinySafetensors(tmp.path / "seedvr2_ema_3b_fp16.safetensors",
                         "vid_in.proj.weight", "F16", {2560, 132}, 2);
    std::filesystem::create_hard_link(
        live_vae, tmp.path / "ema_vae_fp16.safetensors", ec);
    if (ec) {
      ec.clear();
      std::filesystem::copy_file(live_vae,
                                 tmp.path / "ema_vae_fp16.safetensors", ec);
    }
    if (!ec) {
      std::string inv_err;
      auto inv = gufo::seedvr2::ModelInventory::Inspect(tmp.path.string(), "3b",
                                                        &inv_err);
      assert(inv.has_value());
      if (hipSetDevice(0) == hipSuccess) {
        rocblas_handle blas = nullptr;
        assert(rocblas_create_handle(&blas) == rocblas_status_success);
        auto* vae_cache = gufo::seedvr2::CreateVaeWeightCache();
        for (int t : {1, 5}) {
          const int h = 64;
          const int w = 64;
          std::vector<std::uint8_t> rgb_in(
              static_cast<std::size_t>(t) * h * w * 3, 128);
          hip_bfloat16* d_lat = nullptr;
          int t_lat = 0, h_lat = 0, w_lat = 0;
          std::string vae_err;
          assert(gufo::seedvr2::VaeEncodeVideoHip(*inv, blas, rgb_in, t, h, w,
                                                  &d_lat, &t_lat, &h_lat,
                                                  &w_lat, &vae_err, vae_cache));
          assert(d_lat != nullptr);
          assert(h_lat == 8 && w_lat == 8);
          std::vector<std::uint8_t> rgb_out;
          assert(gufo::seedvr2::VaeDecodeVideoHip(
              *inv, blas, d_lat, t_lat, h_lat, w_lat, t, h, w, &rgb_out,
              &vae_err, vae_cache));
          assert(rgb_out.size() == rgb_in.size());
          (void)hipFree(d_lat);
        }
        {
          // Moving-bar t=9 VAE roundtrip check to catch temporal misindexing.
          const int t = 9, h = 128, w = 128;
          std::vector<std::uint8_t> rgb_in(
              static_cast<std::size_t>(t) * h * w * 3, 32);
          for (int ft = 0; ft < t; ++ft) {
            const int bx = 12 + ft * 10;
            for (int y = 24; y < 96; ++y) {
              for (int x = bx; x < bx + 20 && x < w; ++x) {
                const std::size_t off =
                    ((static_cast<std::size_t>(ft) * h + y) * w + x) * 3;
                rgb_in[off + 0] = 220;
                rgb_in[off + 1] = 80;
                rgb_in[off + 2] = 160;
              }
            }
          }
          hip_bfloat16* d_lat = nullptr;
          int t_lat = 0, h_lat = 0, w_lat = 0;
          std::string vae_err;
          assert(gufo::seedvr2::VaeEncodeVideoHip(*inv, blas, rgb_in, t, h, w,
                                                  &d_lat, &t_lat, &h_lat,
                                                  &w_lat, &vae_err, vae_cache));
          assert(t_lat == 3 && h_lat == 16 && w_lat == 16);
          std::vector<std::uint8_t> rgb_out;
          assert(gufo::seedvr2::VaeDecodeVideoHip(
              *inv, blas, d_lat, t_lat, h_lat, w_lat, t, h, w, &rgb_out,
              &vae_err, vae_cache));
          assert(rgb_out.size() == rgb_in.size());
          (void)hipFree(d_lat);
          const std::size_t f_bytes = static_cast<std::size_t>(h) * w * 3;
          double min_psnr = 99.0;
          for (int ft = 0; ft < t; ++ft) {
            double mse = 0.0;
            for (std::size_t i = 0; i < f_bytes; ++i) {
              const double diff =
                  static_cast<double>(rgb_out[ft * f_bytes + i]) -
                  static_cast<double>(rgb_in[ft * f_bytes + i]);
              mse += diff * diff;
            }
            mse /= static_cast<double>(f_bytes);
            const double psnr =
                (mse == 0.0) ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
            min_psnr = std::min(min_psnr, psnr);
            if (std::getenv("GUFO_VAE_PROF")) {
              std::cout << "  VAE moving t=9 f" << ft << " PSNR=" << psnr
                        << " dB (best_in:";
              int best_fi = 0;
              double best_p = -1.0;
              for (int fi = 0; fi < t; ++fi) {
                double m2 = 0.0;
                for (std::size_t i = 0; i < f_bytes; ++i) {
                  const double d =
                      static_cast<double>(rgb_out[ft * f_bytes + i]) -
                      static_cast<double>(rgb_in[fi * f_bytes + i]);
                  m2 += d * d;
                }
                const double p2 =
                    (m2 == 0.0)
                        ? 99.0
                        : 10.0 * std::log10((255.0 * 255.0) / (m2 / f_bytes));
                if (p2 > best_p) {
                  best_p = p2;
                  best_fi = fi;
                }
              }
              std::cout << "f" << best_fi << "=" << best_p << "dB)\n";
            }
          }
          assert(min_psnr > 24.0);
        }
        gufo::seedvr2::DestroyVaeWeightCache(vae_cache);
        rocblas_destroy_handle(blas);
        std::cout << "Verified SeedVR2 HIP VAE t=1 and t=5 roundtrip\n";
      }
    }
  }
#endif

  std::cout << "seedvr2_runtime_test passed\n";
  return 0;
}
