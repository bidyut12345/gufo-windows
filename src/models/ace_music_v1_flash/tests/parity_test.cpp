#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../config.hpp"
#include "../ear_vae2_decoder.hpp"
#include "../flash_dit.hpp"
#include "../qwen35_loop_lm.hpp"
#include "../tokenizer.hpp"

namespace {

bool TestDecoderParity(const gufo::models::ace_music_v1_flash::ModelConfig& cfg,
                       const std::string& ref_path) {
  std::ifstream in(ref_path, std::ios::binary);
  if (!in) {
    std::cerr << "SKIP decoder parity (missing " << ref_path << ")\n";
    return true;
  }
  std::int32_t frames = 0;
  in.read(reinterpret_cast<char*>(&frames), sizeof(frames));
  if (!in || frames <= 0)
    return false;
  std::vector<float> latent(static_cast<std::size_t>(frames) * 128);
  std::vector<float> ref_pcm(static_cast<std::size_t>(frames) * 1920 * 2);
  in.read(reinterpret_cast<char*>(latent.data()),
          static_cast<std::streamsize>(latent.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(ref_pcm.data()),
          static_cast<std::streamsize>(ref_pcm.size() * sizeof(float)));
  if (!in)
    return false;

  gufo::models::ace_music_v1_flash::EarVae2Decoder dec;
  std::string err;
  if (!dec.Load(cfg.decoder_dir, cfg.decoder, &err)) {
    std::cerr << "EarVae2Decoder::Load failed: " << err << "\n";
    return false;
  }
  std::vector<float> got_pcm;
  if (!dec.DecodeChunk(latent.data(), frames, &got_pcm, &err)) {
    std::cerr << "EarVae2Decoder::DecodeChunk failed: " << err << "\n";
    return false;
  }
  double sum_sq = 0.0;
  float max_diff = 0.0f;
  for (std::size_t i = 0; i < ref_pcm.size(); ++i) {
    const float diff = std::abs(got_pcm[i] - ref_pcm[i]);
    if (!std::isfinite(got_pcm[i])) {
      std::cerr << "Non-finite PCM at " << i << "\n";
      return false;
    }
    max_diff = std::max(max_diff, diff);
    sum_sq += static_cast<double>(diff) * diff;
  }
  const double rmse = std::sqrt(sum_sq / static_cast<double>(ref_pcm.size()));
  std::cout << "Decoder parity (" << frames << " frames): max_diff=" << max_diff
            << " rmse=" << rmse << "\n";
  return max_diff <= 5e-4f && rmse <= 1e-4;
}

bool TestLmParity(const gufo::models::ace_music_v1_flash::ModelConfig& cfg,
                  const std::string& ref_path) {
  std::ifstream in(ref_path, std::ios::binary);
  if (!in) {
    std::cerr << "SKIP LM parity (missing " << ref_path << ")\n";
    return true;
  }
  std::int32_t seq_len = 0, next_id = 0;
  in.read(reinterpret_cast<char*>(&seq_len), sizeof(seq_len));
  in.read(reinterpret_cast<char*>(&next_id), sizeof(next_id));
  const int vocab = cfg.lm.vocab_size;
  std::vector<std::int32_t> ids(static_cast<std::size_t>(seq_len));
  std::vector<float> ref_logits0(static_cast<std::size_t>(vocab));
  std::vector<float> ref_logits1(static_cast<std::size_t>(vocab));
  in.read(reinterpret_cast<char*>(ids.data()),
          static_cast<std::streamsize>(ids.size() * sizeof(std::int32_t)));
  in.read(reinterpret_cast<char*>(ref_logits0.data()),
          static_cast<std::streamsize>(ref_logits0.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(ref_logits1.data()),
          static_cast<std::streamsize>(ref_logits1.size() * sizeof(float)));
  if (!in)
    return false;

  gufo::models::ace_music_v1_flash::Qwen35LoopLm lm;
  std::string err;
  if (!lm.Load(cfg.lm_dir, cfg.lm, cfg.loop, &err)) {
    std::cerr << "Qwen35LoopLm::Load failed: " << err << "\n";
    return false;
  }
  std::vector<float> got0, got1;
  if (!lm.PrefillAndLogits(ids, &got0, &err) ||
      !lm.StepLogits(next_id, &got1, &err)) {
    std::cerr << "LM forward failed: " << err << "\n";
    return false;
  }

  auto stats = [&](const char* label, const std::vector<float>& got,
                   const std::vector<float>& ref) {
    float max_d = 0.0f;
    double sum_sq = 0.0;
    int got_top = 0, ref_top = 0;
    for (int i = 0; i < vocab; ++i) {
      if (got[i] > got[got_top])
        got_top = i;
      if (ref[i] > ref[ref_top])
        ref_top = i;
      const float d = std::abs(got[i] - ref[i]);
      max_d = std::max(max_d, d);
      sum_sq += static_cast<double>(d) * d;
    }
    const double rmse = std::sqrt(sum_sq / vocab);
    std::cout << "LM " << label << ": got_top=" << got_top
              << " ref_top=" << ref_top << " max_diff=" << max_d
              << " rmse=" << rmse << "\n";
    return got_top == ref_top && rmse < 0.25;
  };
  return stats("prefill", got0, ref_logits0) &&
         stats("step1", got1, ref_logits1);
}

bool TestDitParity(const gufo::models::ace_music_v1_flash::ModelConfig& cfg,
                   const std::string& ref_path) {
  std::ifstream in(ref_path, std::ios::binary);
  if (!in) {
    std::cerr << "SKIP DiT parity (missing " << ref_path << ")\n";
    return true;
  }
  std::int32_t np = 0, nl = 0, frames = 0;
  float t_val = 0.0f;
  in.read(reinterpret_cast<char*>(&np), 4);
  in.read(reinterpret_cast<char*>(&nl), 4);
  in.read(reinterpret_cast<char*>(&frames), 4);
  in.read(reinterpret_cast<char*>(&t_val), 4);
  std::vector<std::int32_t> p_ids(np), l_ids(nl), codes(frames);
  std::vector<float> ref_ph(np * 1024), ref_lh(nl * 1024), value(frames * 128),
      ref_vel(frames * 128);
  in.read(reinterpret_cast<char*>(p_ids.data()), np * 4);
  in.read(reinterpret_cast<char*>(l_ids.data()), nl * 4);
  in.read(reinterpret_cast<char*>(codes.data()), frames * 4);
  in.read(reinterpret_cast<char*>(ref_ph.data()), ref_ph.size() * 4);
  in.read(reinterpret_cast<char*>(ref_lh.data()), ref_lh.size() * 4);
  in.read(reinterpret_cast<char*>(value.data()), value.size() * 4);
  in.read(reinterpret_cast<char*>(ref_vel.data()), ref_vel.size() * 4);
  if (!in)
    return false;

  gufo::models::ace_music_v1_flash::FlashDit dit;
  std::string err;
  if (!dit.Load(cfg.dit_dir, cfg.dit, &err)) {
    std::cerr << "FlashDit::Load failed: " << err << "\n";
    return false;
  }
  gufo::models::ace_music_v1_flash::DeviceBuffer<std::uint16_t> ph_dev, lh_dev;
  if (!dit.EncodeConditionIds(p_ids, l_ids, &ph_dev, &lh_dev, &err)) {
    std::cerr << "EncodeConditionIds failed: " << err << "\n";
    return false;
  }

  auto check_bf16 =
      [&](const char* name,
          const gufo::models::ace_music_v1_flash::DeviceBuffer<std::uint16_t>&
              dev,
          const std::vector<float>& ref) {
        std::vector<std::uint16_t> h(dev.size());
        if (!dev.Download(h.data(), h.size(), &err))
          return false;
        double sum_sq = 0.0, ref_sq = 0.0;
        float max_d = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
          const float g = gufo::models::ace_music_v1_flash::Bf16ToFloat32(h[i]);
          const float d = std::abs(g - ref[i]);
          max_d = std::max(max_d, d);
          sum_sq += static_cast<double>(d) * d;
          ref_sq += static_cast<double>(ref[i]) * ref[i];
        }
        const double rel_rmse = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
        std::cout << "DiT " << name << ": max_diff=" << max_d
                  << " rel_rmse=" << rel_rmse << "\n";
        return rel_rmse < 0.03;
      };
  if (!check_bf16("prompt_enc", ph_dev, ref_ph) ||
      !check_bf16("lyrics_enc", lh_dev, ref_lh)) {
    return false;
  }

  std::vector<float> got_vel;
  if (!dit.PredictVelocitySingleWindow(
          value.data(), nullptr, nullptr, 0, frames, frames, t_val,
          codes.data(), ph_dev, np, lh_dev, nl, &got_vel, &err)) {
    std::cerr << "PredictVelocitySingleWindow failed: " << err << "\n";
    return false;
  }
  double sum_sq = 0.0, ref_sq = 0.0;
  float max_d = 0.0f;
  for (std::size_t i = 0; i < ref_vel.size(); ++i) {
    const float d = std::abs(got_vel[i] - ref_vel[i]);
    max_d = std::max(max_d, d);
    sum_sq += static_cast<double>(d) * d;
    ref_sq += static_cast<double>(ref_vel[i]) * ref_vel[i];
  }
  const double rel_rmse = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
  std::cout << "DiT velocity (" << frames << " frames): max_diff=" << max_d
            << " rel_rmse=" << rel_rmse << "\n";
  if (rel_rmse >= 0.05)
    return false;

  // Verify DiT continuation locks prefix latents verbatim and extends cleanly.
  gufo::models::ace_music_v1_flash::DitCondition cont_cond;
  cont_cond.caption = "warm acoustic pop";
  cont_cond.lyrics = "[Instrumental]";
  cont_cond.duration_seconds = 1.0f;
  const std::vector<std::int32_t> tok8(8, 1234);
  const std::vector<std::int32_t> tok16(16, 1234);
  std::vector<float> pref8, cont16;
  if (!dit.GenerateLatents(tok8, cont_cond, 111ULL, 2, &pref8, &err) ||
      !dit.GenerateLatents(tok16, cont_cond, 222ULL, 2, &cont16, &err, {},
                           pref8.data(), 8, false)) {
    std::cerr << "DiT continuation prefix test failed: " << err << "\n";
    return false;
  }
  for (std::size_t i = 0; i < pref8.size(); ++i) {
    if (cont16[i] != pref8[i]) {
      std::cerr << "DiT continuation mutated locked prefix latent at " << i
                << "\n";
      return false;
    }
  }
  for (float v : cont16) {
    if (!std::isfinite(v)) {
      std::cerr << "DiT continuation produced non-finite latent\n";
      return false;
    }
  }
  // Verify extend redo_boundary blends only trailing redo region [locked..end).
  const std::vector<std::int32_t> tok20(20, 1234);
  const std::vector<std::int32_t> tok24(24, 1234);
  std::vector<float> pref20, ext24;
  if (!dit.GenerateLatents(tok20, cont_cond, 333ULL, 2, &pref20, &err) ||
      !dit.GenerateLatents(tok24, cont_cond, 444ULL, 2, &ext24, &err, {},
                           pref20.data(), 20, true)) {
    std::cerr << "DiT extend boundary test failed: " << err << "\n";
    return false;
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(4) * 128; ++i) {
    if (ext24[i] != pref20[i]) {
      std::cerr << "DiT extend mutated locked frame < 4 at " << i << "\n";
      return false;
    }
  }
  std::cout << "DiT continuation prefix+extend PASS\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string scratch =
      "C:\\Users\\dasbi\\.gemini\\antigravity\\brain\\"
      "5f75c763-a932-42e2-9d63-e384350f9e60\\scratch";
  std::string model_dir = "C:\\AI\\gufo-acemusic-v1-Models";
  if (argc >= 2 && argv[1] && argv[1][0] != '\0')
    model_dir = argv[1];

  const auto cfg =
      gufo::models::ace_music_v1_flash::LoadModelConfigFromPath(model_dir);
  if (!cfg.has_value() ||
      !gufo::models::ace_music_v1_flash::IsSupportedModelConfig(*cfg)) {
    std::cerr << "Config load failed for " << model_dir << "\n";
    return 1;
  }

  gufo::models::ace_music_v1_flash::FlashTokenizer lm_tok;
  gufo::models::ace_music_v1_flash::FlashTokenizer dit_tok;
  std::string err;
  if (!lm_tok.Load(cfg->lm_dir + "/tokenizer.json",
                   {.letter_allows_marks = false}, &err) ||
      !dit_tok.Load(cfg->dit_dir + "/tokenizer/tokenizer.json",
                    {.letter_allows_marks = false}, &err)) {
    std::cerr << "Tokenizer load failed: " << err << "\n";
    return 1;
  }

  const std::string sample_bn =
      "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based "
      "on the given conditions:<|im_end|>\n<|im_start|>user\n# Caption\nupbeat "
      "bengali folk\n\n# Lyric\n"
      "\xE0\xA6\x86\xE0\xA6\xAE\xE0\xA6\xBE\xE0\xA6\xB0 "
      "\xE0\xA6\xB8\xE0\xA7\x8B\xE0\xA6\xA8\xE0\xA6\xBE\xE0\xA6\xB0 "
      "\xE0\xA6\xAC\xE0\xA6\xBE\xE0\xA6\x82\xE0\xA6\xB2\xE0\xA6\xBE"
      "<|im_end|>\n<|im_start|>assistant\n";
  std::vector<std::int32_t> lm_ids, dit_ids;
  if (!lm_tok.Encode(sample_bn, &lm_ids, &err) ||
      !dit_tok.Encode(sample_bn, &dit_ids, &err)) {
    std::cerr << "Encode failed: " << err << "\n";
    return 1;
  }
  const std::vector<std::int32_t> expected = {
      248045, 8678,   198,    2,      28103,  198,   30097,  7455,   40355,
      10885,  3018,   383,    279,    2574,   4530,  25,     248046, 198,
      248045, 846,    198,    2,      36356,  198,   446,    21538,  230943,
      7705,   27030,  271,    2,      15482,  2147,  198,    168955, 148653,
      148672, 148864, 217657, 148672, 148865, 39947, 150521, 148506, 39947,
      248046, 198,    248045, 74455,  198};
  if (lm_ids != expected || dit_ids != expected) {
    std::cerr << "Tokenizer parity mismatch! lm.size=" << lm_ids.size()
              << " dit.size=" << dit_ids.size()
              << " exp.size=" << expected.size() << "\n";
    auto dump = [&](const char* name, const std::vector<std::int32_t>& got) {
      std::cerr << "  " << name << ":";
      for (std::int32_t x : got)
        std::cerr << " " << x;
      std::cerr << "\n";
    };
    dump("exp", expected);
    dump("lm ", lm_ids);
    dump("dit", dit_ids);
    return 1;
  }
  std::cout << "Tokenizer Bengali+Chat parity PASS (50 tokens exact)\n";

  if (!TestDecoderParity(*cfg, scratch + "\\decoder_ref.bin"))
    return 1;
  if (!TestLmParity(*cfg, scratch + "\\lm_ref.bin"))
    return 1;
  if (!TestDitParity(*cfg, scratch + "\\dit_ref.bin"))
    return 1;

  std::cout << "ALL STAGE PARITY CHECKS PASSED!\n";
  return 0;
}
