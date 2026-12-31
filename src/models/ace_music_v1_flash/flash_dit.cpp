#include "flash_dit.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>

#include "dit_ops.hpp"
#include "qwen35_loop_lm.hpp"
#include "qwen35_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr int kContextFrames = 256;
constexpr int kHopFrames = 512;
constexpr int kWindowFrames = kContextFrames + kHopFrames;  // 768
constexpr int kRedoFrames = 16;
constexpr int kLatentDim = 128;
constexpr int kMusicDim = 512;
constexpr double kPi = 3.1415926535897932384626433832795;

// Scalar erfinvf via Winitzki initial approximation + two Newton refinement
// steps.
float ScalarErfInvF(float x) {
  if (x <= -1.0f)
    return -1e6f;
  if (x >= 1.0f)
    return 1e6f;
  const float ln1mx2 = std::log(1.0f - x * x);
  const float a = 0.147f;
  const float t1 = 2.0f / (static_cast<float>(kPi) * a) + 0.5f * ln1mx2;
  const float sgn = (x < 0.0f) ? -1.0f : 1.0f;
  float y = sgn * std::sqrt(std::sqrt(t1 * t1 - ln1mx2 / a) - t1);
  const float two_over_sqrt_pi = 1.12837916709551257f;
  for (int it = 0; it < 2; ++it) {
    const float err = std::erff(y) - x;
    const float deriv = two_over_sqrt_pi * std::exp(-y * y);
    y -= err / deriv;
  }
  return y;
}

std::uint32_t RotL32(std::uint32_t v, int shift) {
  return (v << shift) | (v >> (32 - shift));
}

std::string InferLanguageCode(const std::string& planned,
                              const std::string& lyrics) {
  if (IsInstrumentalLyric(lyrics))
    return "zxx";
  if (!planned.empty()) {
    auto comma = planned.find(',');
    std::string first =
        (comma == std::string::npos) ? planned : planned.substr(0, comma);
    auto a = first.find_first_not_of(" \t\r\n");
    if (a != std::string::npos) {
      auto b = first.find_last_not_of(" \t\r\n");
      first = first.substr(a, b - a + 1);
      if (first != "unknown" && first != "und" && first != "zxx" &&
          first != "None" && first != "none" && first != "null" &&
          first != "N/A") {
        return first;
      }
    }
  }
  // Heuristic script scan across UTF-8 codepoints.
  for (std::size_t i = 0; i < lyrics.size();) {
    const auto b0 = static_cast<unsigned char>(lyrics[i]);
    std::uint32_t cp = b0;
    std::size_t adv = 1;
    if ((b0 & 0xE0) == 0xC0 && i + 1 < lyrics.size()) {
      cp = ((b0 & 0x1FU) << 6U) |
           (static_cast<unsigned char>(lyrics[i + 1]) & 0x3FU);
      adv = 2;
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < lyrics.size()) {
      cp = ((b0 & 0x0FU) << 12U) |
           ((static_cast<unsigned char>(lyrics[i + 1]) & 0x3FU) << 6U) |
           (static_cast<unsigned char>(lyrics[i + 2]) & 0x3FU);
      adv = 3;
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < lyrics.size()) {
      adv = 4;
      i += adv;
      continue;
    }
    i += adv;
    if (cp >= 0x0980 && cp <= 0x09FF)
      return "bn";
    if (cp >= 0x0900 && cp <= 0x097F)
      return "hi";
    if (cp >= 0x0600 && cp <= 0x06FF)
      return "ar";
    if (cp >= 0x0400 && cp <= 0x04FF)
      return "ru";
    if ((cp >= 0x3040 && cp <= 0x30FF))
      return "ja";
    if (cp >= 0xAC00 && cp <= 0xD7AF)
      return "ko";
    if (cp >= 0x4E00 && cp <= 0x9FFF)
      return "zh";
  }
  return "en";
}

}  // namespace

std::vector<float> GenerateThreefryNoise(int frames, std::uint64_t seed) {
  const std::size_t total = static_cast<std::size_t>(frames) * kLatentDim;
  const std::size_t half = total / 2;
  const std::uint32_t key_hi =
      static_cast<std::uint32_t>((seed >> 32U) & 0xFFFFFFFFULL);
  const std::uint32_t key_lo = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
  const std::uint32_t keys[3] = {key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDAU};
  constexpr int kRots[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};

  std::vector<float> out(total);
  const float upper = std::nextafterf(1.0f, 0.0f);
  const float inv_2_32 = 1.0f / 4294967296.0f;
  const float sqrt2 = std::sqrt(2.0f);

  for (std::size_t i = 0; i < half; ++i) {
    std::uint32_t left = static_cast<std::uint32_t>(i) + key_hi;
    std::uint32_t right = static_cast<std::uint32_t>(i + half) + key_lo;
    for (int blk = 0; blk < 5; ++blk) {
      for (int r = 0; r < 4; ++r) {
        left += right;
        right = left ^ RotL32(right, kRots[blk % 2][r]);
      }
      left += keys[(blk + 1) % 3];
      right += keys[(blk + 2) % 3] + static_cast<std::uint32_t>(blk + 1);
    }
    const float u0 =
        std::min(static_cast<float>(left) * inv_2_32, upper) * 2.0f - upper;
    const float u1 =
        std::min(static_cast<float>(right) * inv_2_32, upper) * 2.0f - upper;
    out[i] = ScalarErfInvF(u0) * sqrt2;
    out[i + half] = ScalarErfInvF(u1) * sqrt2;
  }
  return out;
}

bool FlashDit::UploadBf16(const SafetensorsFile& sf, const std::string& name,
                          DeviceBuffer<std::uint16_t>* dst,
                          std::string* error) {
  const TensorInfo* info = sf.GetInfo(name);
  if (info == nullptr) {
    if (error != nullptr)
      *error = "missing tensor '" + name + "'";
    return false;
  }
  const std::size_t n = info->NumElements();
  if (info->dtype == "BF16") {
    const std::uint8_t* src = sf.TensorData(*info);
    if (src == nullptr || info->data_size != n * sizeof(std::uint16_t)) {
      if (error != nullptr)
        *error = "invalid BF16 tensor payload for " + name;
      return false;
    }
    return dst->UploadAsync(reinterpret_cast<const std::uint16_t*>(src), n,
                            HipContext::Instance().stream(), error);
  }
  std::vector<std::uint16_t> buf;
  if (!sf.ReadBf16(name, &buf, error))
    return false;
  return dst->Upload(buf.data(), buf.size(), error);
}

bool FlashDit::Load(const std::string& dit_dir, const DitConfig& cfg,
                    std::string* error) {
  loaded_ = false;
  cfg_ = cfg;

  // Overlap 12.8 MB DiT tokenizer JSON parsing with mmap prefaulting and GPU
  // weight uploads.
  std::string tok_err;
  auto tok_future = std::async(std::launch::async, [&]() {
    return tokenizer_.Load(dit_dir + "/tokenizer/tokenizer.json",
                           {.letter_allows_marks = false}, &tok_err);
  });

  SafetensorsFile sf;
  if (!sf.Open(dit_dir + "/weights.safetensors", error)) {
    (void)tok_future.get();
    return false;
  }
  sf.Prefault();

  Qwen35Tower::LoadOptions popts;
  popts.prefix = "prompt_encoder.transformer.";
  popts.final_norm_key = "prompt_encoder.norm.weight";
  popts.embed_key = "prompt_encoder.embed_tokens.weight";
  popts.is_causal = true;
  popts.bidirectional_gdn = false;
  if (!prompt_enc_.Load(sf, cfg_.text_tower, popts, error)) {
    (void)tok_future.get();
    return false;
  }

  Qwen35Tower::LoadOptions lopts;
  lopts.prefix = "lyrics_encoder.transformer.";
  lopts.final_norm_key = "lyrics_encoder.norm.weight";
  lopts.embed_key = "lyrics_encoder.embed_tokens.weight";
  lopts.is_causal = true;
  lopts.bidirectional_gdn = false;
  if (!lyrics_enc_.Load(sf, cfg_.text_tower, lopts, error)) {
    (void)tok_future.get();
    return false;
  }

  Qwen35Tower::LoadOptions bopts;
  bopts.prefix = "model.transformer.";
  bopts.final_norm_key = "model.final_norm.weight";
  bopts.embed_key = "";
  bopts.is_causal = false;
  bopts.bidirectional_gdn = true;
  if (!backbone_.Load(sf, cfg_.tower, bopts, error)) {
    (void)tok_future.get();
    return false;
  }

  if (!sf.ReadFloat32("silence_latents", &silence_host_f32_, error)) {
    (void)tok_future.get();
    return false;
  }
  silence_len_ = static_cast<int>(silence_host_f32_.size() / kLatentDim);
  if (silence_len_ <= 0) {
    (void)tok_future.get();
    if (error != nullptr)
      *error = "invalid silence_latents in dit/weights.safetensors";
    return false;
  }

  // Split model.proj_in.weight [2048, 8192, 1] into target [2048, 2048] +
  // static [2048, 6144] directly from mapped weights.
  const int h = cfg_.tower.hidden_size;
  {
    const TensorInfo* pin_info = sf.GetInfo("model.proj_in.weight");
    const std::uint16_t* pin_ptr = nullptr;
    std::vector<std::uint16_t> pin_fallback;
    if (pin_info != nullptr && pin_info->dtype == "BF16" &&
        sf.TensorData(*pin_info) != nullptr) {
      pin_ptr = reinterpret_cast<const std::uint16_t*>(sf.TensorData(*pin_info));
    } else {
      if (!sf.ReadBf16("model.proj_in.weight", &pin_fallback, error)) {
        (void)tok_future.get();
        return false;
      }
      pin_ptr = pin_fallback.data();
    }
    std::vector<std::uint16_t> pin_tgt(static_cast<std::size_t>(h) * h);
    std::vector<std::uint16_t> pin_stat(static_cast<std::size_t>(h) * (3 * h));
    for (int r = 0; r < h; ++r) {
      std::memcpy(pin_tgt.data() + static_cast<std::size_t>(r) * h,
                  pin_ptr + static_cast<std::size_t>(r) * (4 * h),
                  static_cast<std::size_t>(h) * sizeof(std::uint16_t));
      std::memcpy(pin_stat.data() + static_cast<std::size_t>(r) * (3 * h),
                  pin_ptr + static_cast<std::size_t>(r) * (4 * h) + h,
                  static_cast<std::size_t>(3 * h) * sizeof(std::uint16_t));
    }
    if (!proj_in_target_w_.Upload(pin_tgt.data(), pin_tgt.size(), error) ||
        !proj_in_static_w_.Upload(pin_stat.data(), pin_stat.size(), error)) {
      (void)tok_future.get();
      return false;
    }
  }

  // Transpose model.proj_out.weight [2048, 2048, 1] because FlowText2Music uses
  // weight[:,:,0].T.
  {
    const TensorInfo* pout_info = sf.GetInfo("model.proj_out.weight");
    const std::uint16_t* pout_ptr = nullptr;
    std::vector<std::uint16_t> pout_fallback;
    if (pout_info != nullptr && pout_info->dtype == "BF16" &&
        sf.TensorData(*pout_info) != nullptr) {
      pout_ptr =
          reinterpret_cast<const std::uint16_t*>(sf.TensorData(*pout_info));
    } else {
      if (!sf.ReadBf16("model.proj_out.weight", &pout_fallback, error)) {
        (void)tok_future.get();
        return false;
      }
      pout_ptr = pout_fallback.data();
    }
    std::vector<std::uint16_t> pout_t(static_cast<std::size_t>(h) * h);
    for (int r = 0; r < h; ++r) {
      for (int c = 0; c < h; ++c) {
        pout_t[static_cast<std::size_t>(c) * h + r] =
            pout_ptr[static_cast<std::size_t>(r) * h + c];
      }
    }
    if (!proj_out_w_t_.Upload(pout_t.data(), pout_t.size(), error)) {
      (void)tok_future.get();
      return false;
    }
  }

  if (!UploadBf16(sf, "model.proj_in.bias", &proj_in_b_, error) ||
      !UploadBf16(sf, "model.proj_out.bias", &proj_out_b_, error) ||
      !UploadBf16(sf, "model.target_proj.weight", &target_proj_w_, error) ||
      !UploadBf16(sf, "model.target_proj.bias", &target_proj_b_, error) ||
      !UploadBf16(sf, "model.src_proj.weight", &src_proj_w_, error) ||
      !UploadBf16(sf, "model.src_proj.bias", &src_proj_b_, error) ||
      !UploadBf16(sf, "model.prompt_proj.weight", &prompt_proj_w_, error) ||
      !UploadBf16(sf, "model.prompt_proj.bias", &prompt_proj_b_, error) ||
      !UploadBf16(sf, "model.lyric_proj.weight", &lyric_proj_w_, error) ||
      !UploadBf16(sf, "model.lyric_proj.bias", &lyric_proj_b_, error) ||
      !UploadBf16(sf, "model.flow_head.weight", &flow_head_w_, error) ||
      !UploadBf16(sf, "model.flow_head.bias", &flow_head_b_, error) ||
      !UploadBf16(sf, "model.t_embed.mlp.0.weight", &t_mlp0_w_, error) ||
      !UploadBf16(sf, "model.t_embed.mlp.0.bias", &t_mlp0_b_, error) ||
      !UploadBf16(sf, "model.t_embed.mlp.2.weight", &t_mlp2_w_, error) ||
      !UploadBf16(sf, "model.t_embed.mlp.2.bias", &t_mlp2_b_, error) ||
      !UploadBf16(sf, "model.embeddings.mask_embed.weight", &mask_embed_table_,
                  error) ||
      !UploadBf16(sf, "model.embeddings.time_embed.weight", &time_embed_table_,
                  error) ||
      !UploadBf16(sf, "model.embeddings.ace_music_token_embed.weight",
                  &music_token_embed_table_, error) ||
      !UploadBf16(sf, "model.embeddings.ace_music_token_proj.weight",
                  &music_token_proj_w_, error) ||
      !UploadBf16(sf, "model.vocal_ref_encoder.null_token", &null_token_,
                  error)) {
    (void)tok_future.get();
    return false;
  }

  if (const TensorInfo* ti = sf.GetInfo("model.embeddings.time_embed.weight")) {
    time_embed_rows_ = static_cast<int>(ti->shape[0]);
  }

  const hipError_t sync_err =
      hipStreamSynchronize(HipContext::Instance().stream());
  sf.ReleasePages();
  if (!tok_future.get()) {
    if (error != nullptr)
      *error = tok_err;
    return false;
  }
  if (sync_err != hipSuccess) {
    if (error != nullptr)
      *error = std::string("DiT load hipStreamSynchronize failed: ") +
               hipGetErrorString(sync_err);
    return false;
  }

  // Precompute timestep sinusoidal frequencies (dim=256, half=128,
  // max_period=10000).
  t_freqs_.resize(128);
  const float neg_log_mp = -std::log(10000.0f);
  for (int i = 0; i < 128; ++i) {
    t_freqs_[static_cast<std::size_t>(i)] =
        std::exp(neg_log_mp * static_cast<float>(i) / 128.0f);
  }

  loaded_ = true;
  return true;
}

bool FlashDit::EncodeConditionIds(const std::vector<std::int32_t>& prompt_ids,
                                  const std::vector<std::int32_t>& lyric_ids,
                                  DeviceBuffer<std::uint16_t>* prompt_h_out,
                                  DeviceBuffer<std::uint16_t>* lyric_h_out,
                                  std::string* error) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "FlashDit not loaded";
    return false;
  }
  const int np = static_cast<int>(prompt_ids.size());
  const int nl = static_cast<int>(lyric_ids.size());
  const int th = cfg_.text_tower.hidden_size;

  if (!prompt_h_out->EnsureCapacity(static_cast<std::size_t>(np) * th, error) ||
      !lyric_h_out->EnsureCapacity(static_cast<std::size_t>(nl) * th, error)) {
    return false;
  }
  if (!prompt_enc_.EmbedTokens(prompt_ids.data(), np, prompt_h_out->data(),
                               error) ||
      !prompt_enc_.Forward(prompt_h_out->data(), np, 0, -1, nullptr, nullptr,
                           error)) {
    return false;
  }
  if (!lyrics_enc_.EmbedTokens(lyric_ids.data(), nl, lyric_h_out->data(),
                               error) ||
      !lyrics_enc_.Forward(lyric_h_out->data(), nl, 0, -1, nullptr, nullptr,
                           error)) {
    return false;
  }
  return true;
}

bool FlashDit::EncodeCondition(const DitCondition& cond,
                               DeviceBuffer<std::uint16_t>* prompt_h_out,
                               int* prompt_len,
                               DeviceBuffer<std::uint16_t>* lyric_h_out,
                               int* lyric_len, std::string* error) {
  const std::string bpm_str = cond.bpm > 0 ? std::to_string(cond.bpm) : "N/A";
  std::string ts = cond.timesignature;
  if (ts.empty())
    ts = "N/A";
  else {
    const auto pos = ts.find("time signature");
    if (pos != std::string::npos)
      ts.erase(pos, 14);
    if (ts.empty())
      ts = "N/A";
  }
  const std::string ks = cond.keyscale.empty() ? "N/A" : cond.keyscale;
  const int dur_sec =
      std::max(1, static_cast<int>(std::ceil(cond.duration_seconds)));

  const std::string meta =
      "- bpm: " + bpm_str + "\n- timesignature: " + ts + "\n- keyscale: " + ks +
      "\n- duration: " + std::to_string(dur_sec) + " seconds\n";
  const std::string prompt_text =
      "# Instruction\nGenerate audio semantic tokens based on the given "
      "conditions:\n\n# Caption\n" +
      cond.caption + "\n\n# Metas\n" + meta + "<|endoftext|>\n";
  const std::string lang = InferLanguageCode(cond.vocal_language, cond.lyrics);
  const std::string lyric_text = "# Languages\n" + lang + "\n\n# Lyric\n" +
                                 cond.lyrics + "<|endoftext|>\n";

  std::vector<std::int32_t> p_ids;
  std::vector<std::int32_t> l_ids;
  if (!tokenizer_.Encode(prompt_text, &p_ids, error) ||
      !tokenizer_.Encode(lyric_text, &l_ids, error)) {
    return false;
  }
  if (p_ids.size() > 512)
    p_ids.resize(512);
  if (l_ids.size() > 2048)
    l_ids.resize(2048);

  *prompt_len = static_cast<int>(p_ids.size());
  *lyric_len = static_cast<int>(l_ids.size());
  const auto tc0 = std::chrono::steady_clock::now();
  const bool ok =
      EncodeConditionIds(p_ids, l_ids, prompt_h_out, lyric_h_out, error);
  if (ok) {
    const auto tc1 = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "[ace-music-v1-flash] dit condition encoded (%lld ms) "
        "prompt_tok=%d lyric_tok=%d\n",
        std::chrono::duration_cast<std::chrono::milliseconds>(tc1 - tc0)
            .count(),
        *prompt_len, *lyric_len);
    std::fflush(stderr);
  }
  return ok;
}

bool FlashDit::PrepareWindow(const std::int32_t* codes, int valid_frames,
                             int padded_frames,
                             const DeviceBuffer<std::uint16_t>& prompt_h,
                             int prompt_len,
                             const DeviceBuffer<std::uint16_t>& lyric_h,
                             int lyric_len, PreparedWindow* win,
                             std::string* error) {
  auto& hip = HipContext::Instance();
  const int h = cfg_.tower.hidden_size;
  const int th = cfg_.text_tower.hidden_size;

  win->valid_frames = valid_frames;
  win->padded_frames = padded_frames;
  win->prefix_len = prompt_len + lyric_len + 1;

  // Build repeating silence source slice on CPU (<= 10000 frames) and upload
  // F32 + BF16.
  std::vector<float> src_f32(static_cast<std::size_t>(padded_frames) *
                             kLatentDim);
  std::vector<std::uint16_t> src_bf16(static_cast<std::size_t>(padded_frames) *
                                      kLatentDim);
  for (int f = 0; f < padded_frames; ++f) {
    const int sf_row = f % silence_len_;
    const float* sptr = silence_host_f32_.data() +
                        static_cast<std::size_t>(sf_row) * kLatentDim;
    float* dptr = src_f32.data() + static_cast<std::size_t>(f) * kLatentDim;
    std::memcpy(dptr, sptr, kLatentDim * sizeof(float));
    for (int c = 0; c < kLatentDim; ++c) {
      src_bf16[static_cast<std::size_t>(f) * kLatentDim + c] =
          Float32ToBf16(dptr[c]);
    }
  }

  if (!win->source_f32.Upload(src_f32.data(), src_f32.size(), error) ||
      !ws_src_bf16_.Upload(src_bf16.data(), src_bf16.size(), error) ||
      !ws_codes_.Upload(codes, static_cast<std::size_t>(padded_frames),
                        error) ||
      !ws_src_proj_.EnsureCapacity(static_cast<std::size_t>(padded_frames) * h,
                                   error) ||
      !ws_static_tail_.EnsureCapacity(
          static_cast<std::size_t>(padded_frames) * (3 * h), error) ||
      !ws_music_emb_.EnsureCapacity(
          static_cast<std::size_t>(padded_frames) * kMusicDim, error) ||
      !ws_music_h_.EnsureCapacity(static_cast<std::size_t>(padded_frames) * h,
                                  error) ||
      !win->static_bias.EnsureCapacity(
          static_cast<std::size_t>(padded_frames) * h, error) ||
      !win->prefix_h.EnsureCapacity(
          static_cast<std::size_t>(win->prefix_len) * h, error)) {
    return false;
  }

  // 1. src_proj(source) + bias
  if (!hip.LinearBf16(ws_src_bf16_.data(), src_proj_w_.data(),
                      ws_src_proj_.data(), padded_frames, kLatentDim, h, 0.0f,
                      error)) {
    return false;
  }
  LaunchAddBiasBf16(ws_src_proj_.data(), src_proj_b_.data(), padded_frames, h,
                    hip.stream());

  // 2. static_tail + music_embed lookup
  LaunchBuildDitWindowStaticBf16(
      ws_src_proj_.data(), mask_embed_table_.data(), time_embed_table_.data(),
      music_token_embed_table_.data(), ws_codes_.data(), valid_frames,
      padded_frames, h, kMusicDim, time_embed_rows_, ws_static_tail_.data(),
      ws_music_emb_.data(), hip.stream());

  // 3. static_bias = static_tail * proj_in_static^T + proj_in_bias + music_emb
  // * music_proj^T
  if (!hip.LinearBf16(ws_static_tail_.data(), proj_in_static_w_.data(),
                      win->static_bias.data(), padded_frames, 3 * h, h, 0.0f,
                      error)) {
    return false;
  }
  LaunchAddBiasBf16(win->static_bias.data(), proj_in_b_.data(), padded_frames,
                    h, hip.stream());
  if (!hip.LinearBf16(ws_music_emb_.data(), music_token_proj_w_.data(),
                      ws_music_h_.data(), padded_frames, kMusicDim, h, 0.0f,
                      error)) {
    return false;
  }
  LaunchAddBf16(win->static_bias.data(), ws_music_h_.data(),
                win->static_bias.data(),
                static_cast<std::size_t>(padded_frames) * h, hip.stream());

  // 4. Pack [prompt_proj(prompt), lyric_proj(lyric), null_token]
  std::uint16_t* p_dst = win->prefix_h.data();
  std::uint16_t* l_dst = p_dst + static_cast<std::size_t>(prompt_len) * h;
  std::uint16_t* n_dst = l_dst + static_cast<std::size_t>(lyric_len) * h;

  if (!hip.LinearBf16(prompt_h.data(), prompt_proj_w_.data(), p_dst, prompt_len,
                      th, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBiasBf16(p_dst, prompt_proj_b_.data(), prompt_len, h, hip.stream());

  if (!hip.LinearBf16(lyric_h.data(), lyric_proj_w_.data(), l_dst, lyric_len,
                      th, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBiasBf16(l_dst, lyric_proj_b_.data(), lyric_len, h, hip.stream());

  if (hipMemcpyAsync(n_dst, null_token_.data(),
                     static_cast<std::size_t>(h) * sizeof(std::uint16_t),
                     hipMemcpyDeviceToDevice, hip.stream()) != hipSuccess) {
    if (error != nullptr)
      *error = "hipMemcpyAsync null_token failed";
    return false;
  }
  return true;
}

bool FlashDit::RunPreparedStep(const PreparedWindow& win,
                               const float* d_value_f32, const float* d_x0,
                               const float* d_eps, const float* d_ref,
                               const float* d_noise, int locked, float t_val,
                               bool use_x0_eps_mix, float* d_vel_f32_out,
                               std::string* error) {
  auto& hip = HipContext::Instance();
  const int h = cfg_.tower.hidden_size;
  const int total_len = win.prefix_len + 1 + win.padded_frames;
  const int audio_start = win.prefix_len + 1;

  if (!ws_val_bf16_.EnsureCapacity(
          static_cast<std::size_t>(win.padded_frames) * kLatentDim, error) ||
      !ws_target_h_.EnsureCapacity(
          static_cast<std::size_t>(win.padded_frames) * h, error) ||
      !ws_packed_.EnsureCapacity(static_cast<std::size_t>(total_len) * h,
                                 error) ||
      !ws_depatched_.EnsureCapacity(
          static_cast<std::size_t>(win.padded_frames) * h, error) ||
      !ws_t_freq_.EnsureCapacity(256, error) ||
      !ws_t_mid_.EnsureCapacity(static_cast<std::size_t>(h), error) ||
      !ws_t_out_.EnsureCapacity(static_cast<std::size_t>(h), error)) {
    return false;
  }

  // 1. Timestep embedding [1, 2048] computed directly on device to keep the
  // entire ODE window fully asynchronous without host-GPU sync stalls.
  LaunchTimestepSinCosBf16(t_val, ws_t_freq_.data(), hip.stream());
  if (!hip.LinearBf16(ws_t_freq_.data(), t_mlp0_w_.data(), ws_t_mid_.data(), 1,
                      256, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBiasSiluBf16(ws_t_mid_.data(), t_mlp0_b_.data(), 1, h, hip.stream());
  if (!hip.LinearBf16(ws_t_mid_.data(), t_mlp2_w_.data(), ws_t_out_.data(), 1,
                      h, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBiasBf16(ws_t_out_.data(), t_mlp2_b_.data(), 1, h, hip.stream());

  // 2. Build ODE input BF16 [padded, 128]
  if (use_x0_eps_mix) {
    LaunchBuildOdeInputBf16(d_x0, d_eps, d_ref, d_noise, win.source_f32.data(),
                            t_val, locked, win.valid_frames, win.padded_frames,
                            kLatentDim, ws_val_bf16_.data(), hip.stream());
  } else {
    LaunchF32ToBf16(d_value_f32, ws_val_bf16_.data(),
                    static_cast<std::size_t>(win.padded_frames) * kLatentDim,
                    hip.stream());
  }

  // 3. target_proj(val) + proj_in_target + static_bias
  if (!hip.LinearBf16(ws_val_bf16_.data(), target_proj_w_.data(),
                      ws_target_h_.data(), win.padded_frames, kLatentDim, h,
                      0.0f, error)) {
    return false;
  }
  LaunchAddBiasBf16(ws_target_h_.data(), target_proj_b_.data(),
                    win.padded_frames, h, hip.stream());

  std::uint16_t* audio_slot =
      ws_packed_.data() + static_cast<std::size_t>(audio_start) * h;
  if (!hip.LinearBf16(ws_target_h_.data(), proj_in_target_w_.data(), audio_slot,
                      win.padded_frames, h, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBf16(audio_slot, win.static_bias.data(), audio_slot,
                static_cast<std::size_t>(win.padded_frames) * h, hip.stream());

  // 4. Copy prefix_h + t_token into ws_packed_
  if (hipMemcpyAsync(
          ws_packed_.data(), win.prefix_h.data(),
          static_cast<std::size_t>(win.prefix_len) * h * sizeof(std::uint16_t),
          hipMemcpyDeviceToDevice, hip.stream()) != hipSuccess ||
      hipMemcpyAsync(
          ws_packed_.data() + static_cast<std::size_t>(win.prefix_len) * h,
          ws_t_out_.data(), static_cast<std::size_t>(h) * sizeof(std::uint16_t),
          hipMemcpyDeviceToDevice, hip.stream()) != hipSuccess) {
    if (error != nullptr)
      *error = "hipMemcpyAsync pack DiT failed";
    return false;
  }

  // 5. Bidirectional Tower + layers 18..23 Refiner
  if (!backbone_.Forward(ws_packed_.data(), total_len, 0, audio_start, nullptr,
                         nullptr, error)) {
    return false;
  }

  // 6. Depatch + flow_head -> F32 velocity [padded, 128]
  if (!hip.LinearBf16(audio_slot, proj_out_w_t_.data(), ws_depatched_.data(),
                      win.padded_frames, h, h, 0.0f, error)) {
    return false;
  }
  LaunchAddBiasBf16(ws_depatched_.data(), proj_out_b_.data(), win.padded_frames,
                    h, hip.stream());
  if (!hip.LinearBf16ToF32(ws_depatched_.data(), flow_head_w_.data(),
                           d_vel_f32_out, win.padded_frames, h, kLatentDim,
                           0.0f, error)) {
    return false;
  }
  LaunchAddBiasToF32(d_vel_f32_out, flow_head_b_.data(), win.padded_frames,
                     kLatentDim, hip.stream());
  return true;
}

bool FlashDit::PredictVelocitySingleWindow(
    const float* value_f32, const float* noise_f32_or_null,
    const float* ref_f32_or_null, int locked, int valid_frames,
    int padded_frames, float time_val, const std::int32_t* codes,
    const DeviceBuffer<std::uint16_t>& prompt_h, int prompt_len,
    const DeviceBuffer<std::uint16_t>& lyric_h, int lyric_len,
    std::vector<float>* vel_f32_out, std::string* error) {
  PreparedWindow win;
  if (!PrepareWindow(codes, valid_frames, padded_frames, prompt_h, prompt_len,
                     lyric_h, lyric_len, &win, error)) {
    return false;
  }
  (void)noise_f32_or_null;
  (void)ref_f32_or_null;
  (void)locked;
  const std::size_t n_lat =
      static_cast<std::size_t>(padded_frames) * kLatentDim;
  if (!ws_value_f32_.Upload(value_f32, n_lat, error) ||
      !ws_v1_.EnsureCapacity(n_lat, error)) {
    return false;
  }
  if (!RunPreparedStep(win, ws_value_f32_.data(), nullptr, nullptr, nullptr,
                       nullptr, 0, time_val, false, ws_v1_.data(), error)) {
    return false;
  }
  vel_f32_out->resize(static_cast<std::size_t>(valid_frames) * kLatentDim);
  if (hipStreamSynchronize(HipContext::Instance().stream()) != hipSuccess) {
    if (error != nullptr)
      *error = "PredictVelocity hipStreamSynchronize failed";
    return false;
  }
  return ws_v1_.Download(vel_f32_out->data(), vel_f32_out->size(), error);
}

bool FlashDit::GenerateLatents(const std::vector<std::int32_t>& music_tokens,
                               const DitCondition& cond, std::uint64_t seed,
                               int steps, std::vector<float>* latents_out,
                               std::string* error,
                               const std::function<bool()>& is_cancelled,
                               const float* prefix_latents, int prefix_frames,
                               bool redo_boundary,
                               const DitProgressCallback& on_progress) {
  if (!loaded_ || music_tokens.empty()) {
    if (error != nullptr)
      *error = "FlashDit invalid state or empty music_tokens";
    return false;
  }

  const int total_frames = static_cast<int>(music_tokens.size());
  if (prefix_frames < 0 || prefix_frames >= total_frames ||
      (prefix_frames > 0 && prefix_latents == nullptr)) {
    if (error != nullptr)
      *error = "FlashDit invalid continuation prefix frames";
    return false;
  }

  DeviceBuffer<std::uint16_t> prompt_h;
  DeviceBuffer<std::uint16_t> lyric_h;
  int prompt_len = 0;
  int lyric_len = 0;
  if (!EncodeCondition(cond, &prompt_h, &prompt_len, &lyric_h, &lyric_len,
                       error)) {
    return false;
  }

  latents_out->assign(static_cast<std::size_t>(total_frames) * kLatentDim,
                      0.0f);
  if (prefix_frames > 0) {
    std::memcpy(
        latents_out->data(), prefix_latents,
        static_cast<std::size_t>(prefix_frames) * kLatentDim * sizeof(float));
  }

  // Compute Euler node schedule over `steps` midpoint intervals from t=1 to
  // t=0.
  const int intervals = std::max(1, steps);
  const float shift = cfg_.shift;
  std::vector<float> grid(static_cast<std::size_t>(intervals + 1));
  for (int i = 0; i <= intervals; ++i) {
    const float u =
        1.0f - static_cast<float>(i) / static_cast<float>(intervals);
    grid[static_cast<std::size_t>(i)] = shift * u / (1.0f + (shift - 1.0f) * u);
  }

  auto& hip = HipContext::Instance();
  int start = 0;
  int first_overlap = 0;
  int first_redo = 0;
  if (prefix_frames > 0) {
    first_overlap = std::min(prefix_frames, kContextFrames);
    start = prefix_frames - first_overlap;
    first_redo = redo_boundary ? std::min(first_overlap, kRedoFrames) : 0;
  }
  const int rem_span = total_frames - start;
  const int total_wins =
      1 + (rem_span > kWindowFrames
               ? (rem_span - kWindowFrames + kHopFrames - 1) / kHopFrames
               : 0);
  const auto t_dit0 = std::chrono::steady_clock::now();
  if (on_progress)
    on_progress(0, total_wins, 0, intervals);
  std::fprintf(stderr,
               "[ace-music-v1-flash] dit start frames=%d windows=%d steps=%d\n",
               total_frames, total_wins, intervals);
  std::fflush(stderr);
  int win_idx = 0;
  while (start < total_frames) {
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    const int overlap = (win_idx == 0) ? first_overlap : kContextFrames;
    const int redo =
        (win_idx == 0) ? first_redo : std::min(overlap, kRedoFrames);
    const int locked = overlap - redo;
    const int end = std::min(total_frames, start + kWindowFrames);
    const int w_frames = end - start;
    const std::size_t n_lat = static_cast<std::size_t>(w_frames) * kLatentDim;

    const auto tw0 = std::chrono::steady_clock::now();

    PreparedWindow win;
    if (!PrepareWindow(music_tokens.data() + start, w_frames, w_frames,
                       prompt_h, prompt_len, lyric_h, lyric_len, &win, error)) {
      return false;
    }

    // Seed per-window Threefry noise (rows = WINDOW_FRAMES, sliced to
    // w_frames).
    const std::uint64_t win_seed = seed + static_cast<std::uint64_t>(win_idx);
    const auto noise_full = GenerateThreefryNoise(kWindowFrames, win_seed);

    if (!ws_x0_.EnsureCapacity(n_lat, error) ||
        !ws_x0_.ZeroAsync(hip.stream(), error) ||
        !ws_eps_.Upload(noise_full.data(), n_lat, error) ||
        !ws_noise_.Upload(noise_full.data(), n_lat, error) ||
        !ws_state_.EnsureCapacity(n_lat, error) ||
        !ws_v1_.EnsureCapacity(n_lat, error) ||
        !ws_v2_.EnsureCapacity(n_lat, error)) {
      return false;
    }
    if (overlap > 0) {
      if (!ws_ref_.Upload(latents_out->data() +
                              static_cast<std::size_t>(start) * kLatentDim,
                          static_cast<std::size_t>(overlap) * kLatentDim,
                          error)) {
        return false;
      }
    }

    // Midpoint integration over [grid[i], grid[i+1]].
    for (int step_i = 0; step_i < intervals; ++step_i) {
      if (is_cancelled && is_cancelled()) {
        if (error != nullptr)
          *error = "cancelled";
        return false;
      }
      const float t_start = grid[static_cast<std::size_t>(step_i)];
      const float t_end = grid[static_cast<std::size_t>(step_i + 1)];
      const float t_mid = 0.5f * (t_start + t_end);

      LaunchOdeMixStateF32(ws_x0_.data(), ws_eps_.data(), t_start,
                           ws_state_.data(), n_lat, hip.stream());
      if (!RunPreparedStep(win, nullptr, ws_x0_.data(), ws_eps_.data(),
                           locked > 0 ? ws_ref_.data() : nullptr,
                           ws_noise_.data(), locked, t_start, true,
                           ws_v1_.data(), error)) {
        return false;
      }

      // Half-step state pair = (state - t_start * v1, state + (1 - t_start) *
      // v1)
      LaunchOdeStepUpdateF32(ws_state_.data(), ws_v1_.data(), t_start,
                             ws_x0_.data(), ws_eps_.data(), n_lat,
                             hip.stream());
      if (!RunPreparedStep(win, nullptr, ws_x0_.data(), ws_eps_.data(),
                           locked > 0 ? ws_ref_.data() : nullptr,
                           ws_noise_.data(), locked, t_mid, true, ws_v2_.data(),
                           error)) {
        return false;
      }
      LaunchOdeStepUpdateF32(ws_state_.data(), ws_v2_.data(), t_start,
                             ws_x0_.data(), ws_eps_.data(), n_lat,
                             hip.stream());
      if (on_progress && ((step_i + 1) % 4 == 0 || step_i + 1 == intervals)) {
        on_progress(win_idx, total_wins, step_i + 1, intervals);
      }
    }

    if (hipStreamSynchronize(hip.stream()) != hipSuccess) {
      if (error != nullptr)
        *error = "GenerateLatents hipStreamSynchronize failed";
      return false;
    }
    const auto tw1 = std::chrono::steady_clock::now();
    const double win_ms =
        std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    const double elapsed =
        std::max(1e-3, std::chrono::duration<double>(tw1 - t_dit0).count());
    const int done_wins = win_idx + 1;
    const double pct = 100.0 * static_cast<double>(done_wins) / total_wins;
    const double eta =
        (done_wins < total_wins)
            ? elapsed * static_cast<double>(total_wins - done_wins) / done_wins
            : 0.0;
    std::fprintf(stderr,
                 "[ace-music-v1-flash] dit window %d/%d (%.0f%%) "
                 "frames=[%d..%d) %.0f ms eta=%.0fs\n",
                 done_wins, total_wins, pct, start, end, win_ms, eta);
    std::fflush(stderr);
    if (on_progress)
      on_progress(done_wins, total_wins, intervals, intervals);
    std::vector<float> win_result(n_lat);
    if (!ws_x0_.Download(win_result.data(), n_lat, error))
      return false;

    // Smooth raised-cosine cross-fade editable overlap [locked .. overlap) and
    // copy new frames [overlap .. w_frames).
    for (int f = locked; f < overlap; ++f) {
      const double u =
          (redo > 1)
              ? static_cast<double>(f - locked) / static_cast<double>(redo - 1)
              : 1.0;
      const float alpha = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
      const std::size_t g_off =
          static_cast<std::size_t>(start + f) * kLatentDim;
      const std::size_t l_off = static_cast<std::size_t>(f) * kLatentDim;
      for (int c = 0; c < kLatentDim; ++c) {
        const float old_v = (*latents_out)[g_off + c];
        (*latents_out)[g_off + c] =
            old_v + alpha * (win_result[l_off + c] - old_v);
      }
    }
    if (w_frames > overlap) {
      std::memcpy(
          latents_out->data() +
              static_cast<std::size_t>(start + overlap) * kLatentDim,
          win_result.data() + static_cast<std::size_t>(overlap) * kLatentDim,
          static_cast<std::size_t>(w_frames - overlap) * kLatentDim *
              sizeof(float));
    }

    if (end >= total_frames)
      break;
    start = end - kContextFrames;
    ++win_idx;
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
