
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/platform/os_info.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/face_refine.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/lora.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL minimax_h3_generation_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

void TestGateRankedBlocks() {
  constexpr std::size_t kRows = 1;
  constexpr std::size_t kModalities = 3;
  constexpr std::size_t kSlots = 6;
  constexpr std::size_t kWidth = 5376;
  std::vector<std::uint16_t> modulation(kRows * kModalities * kSlots * kWidth,
                                        ToBf16(64.0F));
  for (std::size_t modality = 0; modality < kModalities; ++modality) {
    for (const std::size_t slot : {std::size_t{2}, std::size_t{5}}) {
      const std::size_t base = (modality * kSlots + slot) * kWidth;
      for (std::size_t column = 0; column < kWidth; ++column) {
        modulation[base + column] = ToBf16((column & 1U) == 0U ? 2.0F : -2.0F);
      }
    }
  }
  std::string error;
  const auto score = h3::DenoiserGateScore(modulation, kRows, &error);
  Check(score.has_value() && *score == 2.0,
        "gate score averages only AdaLN slots 2 and 5");
  Check(!h3::DenoiserGateScore(std::span<const std::uint16_t>(modulation)
                                   .first(modulation.size() - 1),
                               kRows, &error)
             .has_value(),
        "gate score rejects malformed modulation");

  std::array<double, 50> scores{};
  for (std::size_t block = 0; block < scores.size(); ++block) {
    scores[block] = static_cast<double>(block);
  }
  const auto fast = h3::SelectGateRankedDenoiserBlocks(scores, 45, &error);
  Check(fast.has_value() && fast->size() == 45,
        "fast gate-ranked selection has 45 blocks");
  if (fast.has_value()) {
    Check(std::ranges::find(*fast, 0) != fast->end() &&
              std::ranges::find(*fast, 1) != fast->end() &&
              std::ranges::find(*fast, 49) != fast->end(),
          "gate ranking protects blocks 0, 1, and 49");
    for (std::size_t skipped = 2; skipped <= 6; ++skipped) {
      Check(std::ranges::find(*fast, skipped) == fast->end(),
            "fast gate ranking skips the five lowest candidate scores");
    }
  }

  scores.fill(1.0);
  scores[48] = 0.0;
  const auto tied = h3::SelectGateRankedDenoiserBlocks(scores, 48, &error);
  Check(tied.has_value() && std::ranges::find(*tied, 48) == tied->end() &&
            std::ranges::find(*tied, 3) == tied->end() &&
            std::ranges::find(*tied, 2) != tied->end(),
        "gate ranking reproduces h3.c selection-sort tie behavior");
  Check(!h3::SelectGateRankedDenoiserBlocks(scores, 2, &error).has_value(),
        "gate ranking rejects a count smaller than protected blocks");
}

void TestDurations() {
  // Expected frame counts from the pinned Diffusers align_num_frames rule.
  for (const auto& [seconds, frames] :
       std::vector<std::pair<std::string_view, int>>{{"1", 22},
                                                     {"5", 124},
                                                     {"6", 158},
                                                     {"7", 175},
                                                     {"8", 192},
                                                     {"9", 226},
                                                     {"10", 243},
                                                     {"11", 277},
                                                     {"12", 294},
                                                     {"13", 328},
                                                     {"14", 345},
                                                     {"14.375", 345}}) {
    Check(h3::ResolveDurationFrames(seconds) == frames,
          "duration uses the official 24-fps VAE grid");
    auto parameters = h3::ResolveGenerationPreset("exact-1344x768");
    parameters->frames = frames;
    std::string error;
    Check(h3::ValidateGenerationParameters(*parameters, &error), error);
  }
  for (const auto seconds :
       {"", "0", "2", "4.99", "14.376", "15", "30", "nan", "inf", "5x"}) {
    Check(!h3::ResolveDurationFrames(seconds),
          "invalid or over-limit aligned duration is rejected");
  }
  {
    auto over_limit = h3::ResolveGenerationPreset("exact-1344x768");
    over_limit->frames = 362;
    std::string error;
    Check(!h3::ValidateGenerationParameters(*over_limit, &error),
          "ValidateGenerationParameters rejects frames > 345");
  }
}

bool HasPartial(const std::filesystem::path& target) {
  const std::filesystem::path parent = target.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : target.parent_path();
  const std::string prefix = target.filename().string() + ".gufo-partial-";
  for (const auto& entry : std::filesystem::directory_iterator(parent)) {
    if (entry.path().filename().string().starts_with(prefix)) {
      return true;
    }
  }
  return false;
}

h3::VideoFrames SyntheticFrames() {
  h3::VideoFrames frames;
  frames.width = 2;
  frames.height = 2;
  frames.frame_indices = {0, 11, 21};
  frames.rgb.resize(3U * 2U * 2U * 3U);
  for (std::size_t index = 0; index < frames.rgb.size(); ++index) {
    frames.rgb[index] =
        static_cast<float>(index % 13U) / static_cast<float>(12U);
  }
  frames.rgb[0] = 0.5F / 255.0F;
  frames.rgb[1] = 1.5F / 255.0F;
  frames.rgb[2] = 2.5F / 255.0F;
  return frames;
}

void TestPresetsAndReports() {
  std::string error;
  const auto exact = h3::ResolveGenerationPreset("exact", &error);
  const auto fullres = h3::ResolveGenerationPreset("exact-1344x768", &error);
  const auto fast = h3::ResolveGenerationPreset("fast", &error);
  const auto aggressive = h3::ResolveGenerationPreset("aggressive", &error);
  const auto dev = h3::ResolveGenerationPreset("dev", &error);
  Check(exact && fullres && fast && aggressive && dev,
        "all frozen presets resolve");
  Check(exact->evaluations == 49 && exact->active_blocks == 50 &&
            exact->reuse_interval == 1,
        "exact preset contract");
  Check(fullres->internal_width == 1344 && fullres->internal_height == 768 &&
            fullres->frames == 124 && fullres->evaluations == 49 &&
            fullres->active_blocks == 50 && fullres->reuse_interval == 1,
        "released full-resolution exact preset contract");
  Check(fast->internal_width == 384 && fast->evaluations == 19 &&
            fast->active_blocks == 45 && fast->reuse_interval == 2,
        "fast preset contract");
  Check(aggressive->internal_width == 320 && aggressive->evaluations == 19 &&
            aggressive->active_blocks == 40 && aggressive->reuse_interval == 3,
        "aggressive preset contract");
  Check(!dev->mux && !dev->decode_audio &&
            dev->selected_frames == std::vector<int>({0, 11, 21}),
        "development preset contract");
  Check(h3::ValidateGenerationParameters(*dev, &error),
        "development preset is end-to-end decodable");
  auto too_short = *dev;
  too_short.frames = 5;
  too_short.selected_frames = {4};
  Check(!h3::ValidateGenerationParameters(too_short, &error) &&
            error.find("at least 22 aligned frames") != std::string::npos,
        "generation rejects geometry that the released VisualVAE cannot "
        "decode");
  const std::string report = h3::GenerationParametersJson(
      *fast, 42,
      "df0ff96bcdb3a350f115cc39daaf0d7523814258890aa90c06fa784e3ad06169");
  Check(report.find("gufo.minimax-h3-text-generation.v1") != std::string::npos,
        "parameter schema is versioned");
  Check(report.find("\"token_reduction\": false") != std::string::npos,
        "token reduction is frozen off");
  Check(report.find("\"attention_kernel\": \"row_parallel\"") !=
            std::string::npos,
        "parameter report declares the attention kernel");
  Check(report.find("42ed227ee7df40d41602854ae760620d6eb651fe") !=
            std::string::npos,
        "parameter report pins model revision");
  Check(report.find("8974cc055ea9c02fcd14cc27dfda3e1027c05153") !=
            std::string::npos,
        "parameter report pins implementation reference");
  Check(report.find("/var/") == std::string::npos,
        "parameter report contains no private model path");
  Check(h3::json::Parse(report).IsObject(), "parameter report is valid JSON");

  h3::GenerationTelemetry telemetry;
  telemetry.prompt_tokens = 6;
  telemetry.inventory.json_bytes_read = 10;
  telemetry.inventory.safetensors_header_bytes_read = 20;
  telemetry.prompt_encoder.layers.push_back({.layer = 0,
                                             .weight_bytes = 30,
                                             .load_ms = 1.0,
                                             .prefetch_wait_ms = 2.0,
                                             .submit_ms = 3.0,
                                             .gpu_ms = 4.0,
                                             .dispatches = 17});
  telemetry.denoiser.adaln_precompute_ms = 5.0;
  telemetry.denoiser.core_gemm_plan_validations = 4;
  telemetry.denoiser.setup_ms = 1234.5;
  telemetry.video_vae.tile_ms = {6.0};
  telemetry.audio_vae.stage_ms = {7.0};
  telemetry.first_preview_ms = 8.0;
  telemetry.denoiser.forward_ms = {12.5, 13.25};
  telemetry.denoiser.dispatches = 123;
  const std::string telemetry_json = h3::GenerationTelemetryJson(telemetry);
  Check(h3::json::Parse(telemetry_json).IsObject(),
        "telemetry report is valid JSON");
  Check(telemetry_json.find("\"denoiser_evaluations\": 2") != std::string::npos,
        "telemetry records fresh denoiser evaluations");
  Check(telemetry_json.find("\"prompt_weight_bytes\": 30") != std::string::npos,
        "telemetry records prompt weight traffic");
  Check(telemetry_json.find("\"prompt_layers\": [{\"layer\": 0") !=
            std::string::npos,
        "telemetry records per-layer prompt timings");
  Check(telemetry_json.find("\"denoiser_adaln_precompute_ms\": 5.000") !=
            std::string::npos,
        "telemetry records AdaLN precompute");
  Check(telemetry_json.find("\"denoiser_core_gemm_plan_validations\": 4") !=
            std::string::npos,
        "telemetry records unique core GEMM plan validations");
  Check(telemetry_json.find("\"denoiser_setup_ms\": 1234.500") !=
            std::string::npos,
        "telemetry records the overlapped denoiser setup wall time");
  Check(
      telemetry_json.find("\"denoiser_attention_kernel\": \"row_parallel\"") !=
          std::string::npos,
      "telemetry identifies the active attention kernel");
  Check(telemetry_json.find("\"first_preview_ms\": 8.000") != std::string::npos,
        "telemetry records preview latency");
}

void TestKeyframeCanvas() {
  // A 1664x928 keyframe (aspect 1.79) takes its own aspect at each preset's
  // budget; the full-resolution preset matches the released rule (1376x768).
  struct Case {
    const char* preset;
    int internal_width;
    int internal_height;
    int output_width;
    int output_height;
  };
  constexpr Case kCases[] = {
      {"exact", 672, 384, 672, 384}, {"exact-1344x768", 1376, 768, 1376, 768},
      {"fast", 512, 288, 682, 384},  {"aggressive", 416, 224, 666, 358},
      {"dev", 352, 192, 352, 192},
  };
  for (const Case& test : kCases) {
    std::string error;
    const auto preset = h3::ResolveGenerationPreset(test.preset, &error);
    Check(preset.has_value(), "preset resolves for keyframe canvas");
    if (!preset.has_value()) {
      continue;
    }
    const auto resolved =
        h3::ResolveKeyframeParameters(*preset, 1664, 928, &error);
    Check(resolved.has_value(), "keyframe canvas resolves");
    if (!resolved.has_value()) {
      continue;
    }
    Check(resolved->internal_width == test.internal_width &&
              resolved->internal_height == test.internal_height,
          std::string("keyframe aspect sets the internal canvas for ") +
              test.preset);
    Check(resolved->output_width == test.output_width &&
              resolved->output_height == test.output_height,
          std::string("keyframe canvas keeps the output scale for ") +
              test.preset);
    Check(resolved->preset == preset->preset &&
              resolved->frames == preset->frames &&
              resolved->evaluations == preset->evaluations &&
              resolved->active_blocks == preset->active_blocks &&
              resolved->reuse_interval == preset->reuse_interval &&
              resolved->mux == preset->mux &&
              resolved->selected_frames == preset->selected_frames,
          "keyframe canvas changes only the geometry");
    Check(h3::ValidateGenerationParameters(*resolved, &error),
          std::string("resolved keyframe canvas is a legal generation for ") +
              test.preset);
  }

  std::string error;
  const auto exact = h3::ResolveGenerationPreset("exact", &error);
  const auto square = h3::ResolveKeyframeParameters(*exact, 900, 900, &error);
  Check(square.has_value() && square->internal_width == 512 &&
            square->internal_height == 512 && square->output_width == 512 &&
            square->output_height == 512,
        "a square keyframe keeps the square preset canvas");
  const auto portrait =
      h3::ResolveKeyframeParameters(*exact, 928, 1664, &error);
  Check(portrait.has_value() && portrait->internal_width == 384 &&
            portrait->internal_height == 672,
        "a portrait keyframe resolves a portrait canvas");
  Check(!h3::ResolveKeyframeParameters(*exact, 5000, 1000, &error).has_value(),
        "keyframes beyond the released 4:1 aspect range are rejected");
  // dev's 256x256 budget resolves a 3.7:1 keyframe to 480x128, which the
  // released processor would upscale before the vision tower.
  const auto dev = h3::ResolveGenerationPreset("dev", &error);
  Check(!h3::ResolveKeyframeParameters(*dev, 1850, 500, &error).has_value(),
        "keyframe canvases below the vision minimum are rejected");
}

void TestAtomicFrames() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("gufo-h3-generation-test-" +
       std::to_string(gufo::platform::ProcessId()));
  const std::filesystem::path target = root / "frames";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  const h3::VideoFrames frames = SyntheticFrames();
  std::string error;

  h3::CancellationToken cancelled;
  cancelled.Cancel();
  Check(!h3::WriteDiagnosticFrames(target, frames, &cancelled, &error),
        "pre-cancelled frame publication fails");
  Check(!std::filesystem::exists(target) && !HasPartial(target),
        "cancelled frame publication leaves no output");

  Check(h3::WriteDiagnosticFrames(target, frames, nullptr, &error),
        "frame directory publishes");
  Check(std::filesystem::is_directory(target) && !HasPartial(target),
        "frame directory is complete and has no staging residue");
  for (const int frame : frames.frame_indices) {
    std::ostringstream name;
    name << "frame-" << std::setw(4) << std::setfill('0') << frame << ".ppm";
    std::ifstream input(target / name.str(), std::ios::binary);
    const std::string prefix(2, '\0');
    std::string magic = prefix;
    input.read(magic.data(), 2);
    Check(input.good() && magic == "P6", "PPM frame header");
    if (frame == 0) {
      input.seekg(0);
      const std::string ppm{std::istreambuf_iterator<char>(input),
                            std::istreambuf_iterator<char>()};
      const std::size_t payload = ppm.find("\n255\n");
      Check(payload != std::string::npos && ppm.size() >= payload + 8,
            "PPM frame payload");
      if (payload != std::string::npos && ppm.size() >= payload + 8) {
        const auto* pixels =
            reinterpret_cast<const unsigned char*>(ppm.data() + payload + 5);
        Check(pixels[0] == 0 && pixels[1] == 2 && pixels[2] == 2,
              "RGB halfway values use ties-to-even quantization");
      }
    }
  }

  Check(!h3::WriteDiagnosticFrames(target, frames, nullptr, &error),
        "existing frame directory is not replaced");
  Check(std::filesystem::is_directory(target) && !HasPartial(target),
        "existing complete output is preserved");
  std::filesystem::remove_all(root, ignored);
}

void TestAtomicLatents() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("gufo-h3-latent-test-" + std::to_string(gufo::platform::ProcessId()));
  const std::filesystem::path target = root / "latents";
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  std::string error;
  const auto geometry = h3::ResolveGenerationGeometry(32, 32, 22, &error);
  Check(geometry.has_value(), "latent test geometry resolves");
  if (!geometry.has_value()) {
    return;
  }
  std::vector<float> video(
      h3::kH3VideoLatentChannels *
          static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
          static_cast<std::size_t>(geometry->latent_height) *
          static_cast<std::size_t>(geometry->latent_width),
      0.25F);
  std::vector<float> audio(
      h3::kH3AudioLatentChannels * h3::kH3AudioTracks *
          static_cast<std::size_t>(geometry->temporal.audio_latent_frames),
      -0.5F);
  h3::CancellationToken cancelled;
  cancelled.Cancel();
  Check(!h3::WriteDiagnosticLatents(target, *geometry, video, audio, &cancelled,
                                    &error),
        "pre-cancelled latent publication fails");
  Check(!std::filesystem::exists(target) && !HasPartial(target),
        "cancelled latent publication leaves no output");
  Check(h3::WriteDiagnosticLatents(target, *geometry, video, audio, nullptr,
                                   &error),
        "latent directory publishes");
  Check(std::filesystem::file_size(target / "video_final.f32") ==
            video.size() * sizeof(float),
        "video latent byte count");
  Check(std::filesystem::file_size(target / "audio_final.f32") ==
            audio.size() * sizeof(float),
        "audio latent byte count");
  std::ifstream manifest_stream(target / "manifest.json");
  const std::string manifest((std::istreambuf_iterator<char>(manifest_stream)),
                             std::istreambuf_iterator<char>());
  Check(h3::json::Parse(manifest).IsObject(), "latent manifest is valid JSON");
  Check(manifest.find("gufo.minimax-h3-final-latents.v1") != std::string::npos,
        "latent manifest is versioned");
  Check(!h3::WriteDiagnosticLatents(target, *geometry, video, audio, nullptr,
                                    &error),
        "existing latent directory is not replaced");
  std::filesystem::remove_all(root, ignored);
}

void TestCfgParameters() {
  std::string error;
  auto params = h3::ResolveGenerationPreset("exact", &error);
  Check(params.has_value(), "exact preset resolves for CFG test");
  if (!params.has_value()) {
    return;
  }
  Check(params->cfg_scale == 1.0F, "default cfg_scale is 1.0");
  params->cfg_scale = 3.5F;
  Check(h3::ValidateGenerationParameters(*params, &error),
        "valid cfg_scale passes validation");
  const std::string json = h3::GenerationParametersJson(*params, 42, "abc123");
  Check(json.find("\"cfg_scale\": 3.5") != std::string::npos,
        "parameters JSON records cfg_scale");
  params->cfg_scale = 0.5F;
  Check(!h3::ValidateGenerationParameters(*params, &error),
        "cfg_scale below 1.0 is rejected");
  params->cfg_scale = 25.0F;
  Check(!h3::ValidateGenerationParameters(*params, &error),
        "cfg_scale above 20.0 is rejected");
}

void WriteTinySafetensors(
    const std::filesystem::path& path,
    const std::vector<std::tuple<std::string, std::string, std::vector<int>,
                                 std::vector<float>>>& tensors) {
  std::string body;
  std::ostringstream header;
  header << '{';
  std::size_t offset = 0;
  for (std::size_t idx = 0; idx < tensors.size(); ++idx) {
    const auto& [name, dtype, shape, vals] = tensors[idx];
    const std::size_t nbytes = vals.size() * sizeof(float);
    if (idx != 0)
      header << ',';
    header << '"' << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (std::size_t s = 0; s < shape.size(); ++s) {
      if (s != 0)
        header << ',';
      header << shape[s];
    }
    header << "],\"data_offsets\":[" << offset << ',' << (offset + nbytes)
           << "]}";
    body.append(reinterpret_cast<const char*>(vals.data()), nbytes);
    offset += nbytes;
  }
  header << '}';
  const std::string hdr = header.str();
  const std::uint64_t hdr_len = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  out.write(body.data(), static_cast<std::streamsize>(body.size()));
  Check(out.good(), "write test safetensors");
}

void TestLoraAdalnLinearSchema() {
  const std::filesystem::path root =
      std::filesystem::temp_directory_path() /
      ("gufo-h3-lora-test-" + std::to_string(gufo::platform::ProcessId()));
  std::error_code ignored;
  std::filesystem::remove_all(root, ignored);
  std::filesystem::create_directories(root);
  const std::filesystem::path lora_path = root / "adaln_test.safetensors";

  // Exercise both explicit .adaln_proj.linear and .adaln_proj alias keys.
  const std::vector<float> a_vals(4 * 8, 0.1F);
  const std::vector<float> b_vals(16 * 4, 0.2F);
  WriteTinySafetensors(
      lora_path,
      {
          {"diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight",
           "F32",
           {4, 8},
           a_vals},
          {"diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight",
           "F32",
           {16, 4},
           b_vals},
          {"diffusion_model.final_layer.adaln_proj.lora_A.weight",
           "F32",
           {4, 8},
           a_vals},
          {"diffusion_model.final_layer.adaln_proj.lora_B.weight",
           "F32",
           {16, 4},
           b_vals},
      });

  const auto base_shape = [](std::string_view name) -> std::vector<int> {
    if (name == "blocks.0.attn.qkv_proj.weight")
      return {16, 8};
    if (name == "blocks.0.adaln_proj.linear.weight" ||
        name == "final_layer.adaln_proj.linear.weight") {
      return {16, 8};
    }
    return {};
  };
  const h3::LoadedAdapter loaded =
      h3::LoadMinimaxAdapter(lora_path, base_shape);
  Check(loaded.lora != nullptr, "loaded tiny AdaLN LoRA");
  Check(loaded.lora->patches().size() == 2U,
        "loaded both block0 and final_layer AdaLN patches");
  bool saw_block0 = false;
  bool saw_final = false;
  for (const auto& patch : loaded.lora->patches()) {
    if (patch.target == "blocks.0.adaln_proj.linear.weight")
      saw_block0 = true;
    if (patch.target == "final_layer.adaln_proj.linear.weight") {
      saw_final = true;
    }
  }
  Check(saw_block0 && saw_final,
        "AdaLN LoRA keys resolve to .adaln_proj.linear.weight targets");
  std::filesystem::remove_all(root, ignored);
}

void TestRef2vaParametersAndSizes() {
  std::string error;
  auto params = h3::ResolveGenerationPreset("exact", &error);
  Check(params.has_value(), "exact preset resolves for Ref2VA tests");
  if (!params.has_value()) {
    return;
  }
  params->vae_fp32 = true;
  params->ref_token_upscale = true;
  params->ref_min_long_edge = 768;
  params->ref_max_vision_tokens = 4096;
  params->hf_detail_boost = 0.35F;
  params->hf_detail_start_ratio = 0.60F;
  params->face_refine = true;
  params->face_refine_denoise = 0.35F;
  params->face_refine_steps = 8;
  params->face_refine_size = 512;
  Check(h3::ValidateGenerationParameters(*params, &error),
        "valid Ref2VA and face-refine parameters pass validation");

  auto bad = *params;
  bad.hf_detail_boost = 3.0F;
  Check(!h3::ValidateGenerationParameters(bad, &error),
        "out-of-range hf_detail_boost rejected");
  bad = *params;
  bad.face_refine_denoise = 0.01F;
  Check(!h3::ValidateGenerationParameters(bad, &error),
        "out-of-range face_refine_denoise rejected");
  bad = *params;
  bad.face_refine_size = 500;
  Check(!h3::ValidateGenerationParameters(bad, &error),
        "unaligned face_refine_size rejected");

  std::vector<gufo::core::Image> refs(2);
  refs[0].width = 480;
  refs[0].height = 640;  // 3:4 portrait
  refs[1].width = 1024;
  refs[1].height = 512;  // 2:1 sheet
  const auto upscaled =
      h3::ComputeReferenceTargetSizes(refs, true, 768, 4096, 1024, 576);
  Check(upscaled.size() == 2U, "computed two reference target sizes");
  Check(upscaled[0].width >= 256 && upscaled[0].height >= 768 &&
            upscaled[0].height > upscaled[0].width,
        "portrait ref keeps portrait aspect and upscales long edge >= 768");
  Check(upscaled[1].width >= 768 && upscaled[1].width > upscaled[1].height,
        "landscape sheet keeps landscape aspect and >= 768 long edge");
  const auto clipped =
      h3::ComputeReferenceTargetSizes(refs, true, 1024, 512, 1024, 576);
  const int tok0 = (clipped[0].width / 32) * (clipped[0].height / 32);
  const int tok1 = (clipped[1].width / 32) * (clipped[1].height / 32);
  Check(tok0 + tok1 <= 2048,
        "vision token budget caps oversized multi-reference grids");
}

void TestFaceRefineTruncatedScheduleAndResize() {
  const h3::GenerationParameters defaults;
  Check(!defaults.face_refine, "default face_refine is false");
  Check(defaults.face_refine_steps == 6, "default face_refine_steps is 6");
  Check(std::abs(defaults.face_refine_denoise - 0.45F) < 1e-6F,
        "default face_refine_denoise is 0.45");
  Check(std::abs(defaults.hf_detail_boost - 0.18F) < 1e-6F,
        "default hf_detail_boost is 0.18");
  Check(std::abs(defaults.hf_detail_start_ratio - 0.70F) < 1e-6F,
        "default hf_detail_start_ratio is 0.70");
  Check(defaults.face_refine_size == 384, "default face_refine_size is 384");

  std::string error;
  const auto geom = h3::ResolveGenerationGeometry(384, 384, 22, &error);
  Check(geom.has_value(), "384x384x22 geometry resolves");
  if (!geom.has_value()) {
    return;
  }

  for (const int steps : {2, 4}) {
    const auto sched =
        h3::BuildTruncatedServingSchedule(steps, 0.35F, *geom, &error);
    Check(sched.has_value(), "truncated schedule builds cleanly");
    if (!sched.has_value()) {
      return;
    }
    Check(sched->evaluations() == steps,
          "truncated schedule has requested step count");
    Check(std::abs(sched->video.front() - 0.35F) < 1e-6F,
          "truncated schedule starts at requested sigma");
    Check(sched->video.back() == 0.0F && sched->audio.back() == 0.0F,
          "truncated schedule terminates at zero");
    for (int s = 0; s < steps; ++s) {
      const std::size_t i = static_cast<std::size_t>(s);
      Check(sched->video[i] > sched->video[i + 1U],
            "truncated video sigma strictly decreases");
      Check(sched->audio[i] > sched->audio[i + 1U],
            "truncated audio sigma strictly decreases");
    }
    const auto rows = h3::BuildConditionedTimeRowSchedule(*sched, &error);
    Check(rows.has_value(),
          "truncated schedule builds conditioned time-row map");
    const auto plan = h3::BuildEulerPlan(*sched, 1, &error);
    Check(plan.has_value() && plan->size() == static_cast<std::size_t>(steps),
          "truncated schedule builds Euler plan");
    if (steps == 4) {
      Check(std::abs(sched->video[2] - 0.5F * 0.35F) < 1e-5F,
            "truncated schedule uses linear spacing without shift skew");
    }
  }

  Check(!h3::BuildTruncatedServingSchedule(1, 0.35F, *geom, &error).has_value(),
        "truncated schedule rejects < 2 steps");
  Check(!h3::BuildTruncatedServingSchedule(2, 0.0F, *geom, &error).has_value(),
        "truncated schedule rejects zero sigma");
  Check(!h3::BuildTruncatedServingSchedule(2, 1.2F, *geom, &error).has_value(),
        "truncated schedule rejects sigma > 1");

  // Constant color preservation: upscale 128 -> 384 and downscale 384 -> 128.
  std::vector<std::uint8_t> src_const(128U * 128U * 3U);
  for (std::size_t i = 0; i < 128U * 128U; ++i) {
    src_const[i * 3U + 0U] = 42;
    src_const[i * 3U + 1U] = 137;
    src_const[i * 3U + 2U] = 211;
  }
  std::vector<std::uint8_t> up(384U * 384U * 3U, 0);
  h3::ResizeRgb24CropLanczos3(src_const.data(), 128, 0, 0, 128, 384, up.data());
  for (std::size_t i = 0; i < 384U * 384U; ++i) {
    Check(up[i * 3U + 0U] == 42 && up[i * 3U + 1U] == 137 &&
              up[i * 3U + 2U] == 211,
          "Lanczos3 upscale preserves constant RGB");
  }
  std::vector<std::uint8_t> down(128U * 128U * 3U, 0);
  h3::ResizeRgb24CropLanczos3(up.data(), 384, 0, 0, 384, 128, down.data());
  for (std::size_t i = 0; i < 128U * 128U; ++i) {
    Check(down[i * 3U + 0U] == 42 && down[i * 3U + 1U] == 137 &&
              down[i * 3U + 2U] == 211,
          "Lanczos3 downscale preserves constant RGB");
  }

  // Same-size fast path copy from sub-crop.
  std::vector<std::uint8_t> big(96U * 96U * 3U, 0);
  for (int y = 0; y < 96; ++y) {
    for (int x = 0; x < 96; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 96U + x) * 3U;
      big[off + 0U] = static_cast<std::uint8_t>(x * 2);
      big[off + 1U] = static_cast<std::uint8_t>(y * 2);
      big[off + 2U] = 100;
    }
  }
  std::vector<std::uint8_t> sub(64U * 64U * 3U, 0);
  h3::ResizeRgb24CropLanczos3(big.data(), 96, 16, 20, 64, 64, sub.data());
  Check(sub[0] == 32 && sub[1] == 40 && sub[2] == 100,
        "Lanczos3 same-size sub-crop copies exact pixels");
}

}  // namespace

int main() {
  TestDurations();
  TestGateRankedBlocks();
  TestPresetsAndReports();
  TestKeyframeCanvas();
  TestAtomicFrames();
  TestAtomicLatents();
  TestCfgParameters();
  TestLoraAdalnLinearSchema();
  TestRef2vaParametersAndSizes();
  TestFaceRefineTruncatedScheduleAndResize();
#if !defined(ENGINE_ENABLE_HIP)
  h3::GenerationTelemetry telemetry;
  std::string error;
  Check(
      !h3::GenerateTextVideo({}, nullptr, nullptr, nullptr, &telemetry, &error),
      "host-only build rejects inference");
  Check(error.find("no CPU inference fallback") != std::string::npos,
        "host-only rejection names the no-CPU contract");
#endif
  std::cout << "MiniMax H3 generation host contracts passed.\n";
  return 0;
}
