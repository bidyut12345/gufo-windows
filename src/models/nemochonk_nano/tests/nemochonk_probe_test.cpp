// Configuration and probe refusals on synthetic GGUF headers. No GPU, no model
// files.

#include "src/models/nemochonk_nano/nemochonk_probe.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora.hpp"
#include "src/models/nemochonk_nano/nemochonk_pass_plan.hpp"
#include "src/models/nemochonk_nano/nemochonk_weights.hpp"
#include "src/models/nemochonk_nano/tests/nemochonk_gguf_builder.hpp"

namespace {

using namespace gufo::models::nemochonk;
using namespace nemochonk_test;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

// The released pattern M-M-M*EMEMEM*EMEMEMEM*...*EMEM-M-.
constexpr char kPattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

std::vector<Kv> ValidMeta(std::uint32_t extra_blocks = 0) {
  const std::string p = "nemochonk";
  std::vector<std::uint32_t> kv, ff, ffe;
  for (const char* c = kPattern; *c != 0;) {
    const bool attn = *c == '*';
    ++c;
    std::uint32_t f = 0, fe = 0;
    if (*c == '-') {
      f = 12288;
      ++c;
    } else if (*c == 'E') {
      fe = 4096;
      ++c;
    }
    kv.push_back(attn ? 1 : 0);
    ff.push_back(f);
    ffe.push_back(fe);
  }
  for (std::uint32_t i = 0; i < extra_blocks; ++i) {
    kv.push_back(1);
    ff.push_back(0);
    ffe.push_back(4096);
  }
  const auto n = static_cast<std::uint32_t>(kv.size());
  std::vector<Kv> m = {
      {"general.architecture", p},
      {p + ".block_count", n},
      {p + ".context_length", 1048576U},
      {p + ".embedding_length", 3072U},
      {p + ".vocab_size", 262144U},
      {p + ".feed_forward_length", U32Array{ff}},
      {p + ".attention.head_count", 16U},
      {p + ".attention.head_count_kv", U32Array{kv}},
      {p + ".attention.layer_norm_rms_epsilon", 1e-5F},
      {p + ".attention.key_length", 256U},
      {p + ".attention.value_length", 256U},
      {p + ".expert_count", 512U},
      {p + ".expert_used_count", 10U},
      {p + ".expert_shared_count", 1U},
      {p + ".expert_feed_forward_length", U32Array{ffe}},
      {p + ".expert_weights_scale", 3.16F},
      {p + ".expert_weights_norm", true},
      {p + ".expert_gating_func", 2U},
      {p + ".moe_latent_size", 768U},
      {p + ".attention.indexer.head_count", 4U},
      {p + ".attention.indexer.key_length", 128U},
      {p + ".attention.indexer.top_k", 2048U},
      {p + ".attention.layer_norm_epsilon", 1e-6F},
      {p + ".ssm.conv_kernel", 4U},
      {p + ".ssm.group_count", 24U},
      {p + ".ssm.state_size", 128U},
      {p + ".ssm.time_step_rank", 24U},
      {p + ".ssm.inner_size", 1536U},
      {p + ".router_bias_space", std::string("score")},
      {p + ".hyper_connection.count", 3U},
  };
  if (extra_blocks != 0)
    m.push_back({p + ".nextn_predict_layers", extra_blocks});
  return m;
}

std::unique_ptr<gufo::core::GgufReader> Open(const std::vector<char>& image) {
  std::string err;
  auto r = gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &err);
  if (!r)
    std::fprintf(stderr, "open: %s\n", err.c_str());
  return r;
}

void Set(std::vector<Kv>* m, const std::string& key, Value v) {
  for (auto& kv : *m)
    if (kv.key == key) {
      kv.value = std::move(v);
      return;
    }
  m->push_back({key, std::move(v)});
}

void TestValidConfig() {
  const auto image = BuildGguf(ValidMeta(), {});
  const auto r = Open(image);
  CHECK(r != nullptr);
  Config c;
  std::string err;
  CHECK(ReadConfig(*r, &c, &err));
  CHECK(c.n_layers == 40);
  CHECK(c.CountMixer(Mixer::kGdp) == 32);
  CHECK(c.CountMixer(Mixer::kMqa) == 8);
  CHECK(c.blocks[0].ffn == Ffn::kDense);
  CHECK(c.blocks[2].ffn == Ffn::kNone);
  CHECK(c.blocks[3].mixer == Mixer::kMqa && c.blocks[3].ffn == Ffn::kMoe);
  CHECK(c.blocks[39].ffn == Ffn::kDense);
  // No tensors: the probe refuses with the first missing tensor.
  std::string why;
  CHECK(!ProbeNemoChonkGguf(*r, &why));
  CHECK(why.find("token_embd.weight") != std::string::npos);
}

void TestRefusals() {
  const auto refuses = [](std::vector<Kv> m, const char* needle) {
    const auto image = BuildGguf(m, {});
    const auto r = Open(image);
    Config c;
    std::string err;
    const bool ok = r && ReadConfig(*r, &c, &err);
    if (ok || err.find(needle) == std::string::npos) {
      std::fprintf(stderr, "expected refusal with '%s', got '%s'\n", needle,
                   err.c_str());
      ++g_failures;
    }
  };
  auto m = ValidMeta();
  Set(&m, "general.architecture", std::string("qwen4exp"));
  refuses(m, "not a nemochonk");
  m = ValidMeta();
  Set(&m, "nemochonk.ssm.state_size", 64U);
  refuses(m, "ssm.state_size");
  m = ValidMeta();
  Set(&m, "nemochonk.router_bias_space", std::string("logit"));
  refuses(m, "router_bias_space");
  m = ValidMeta();
  Set(&m, "nemochonk.hyper_connection.count", 4U);
  refuses(m, "hyper_connection");
  refuses(ValidMeta(1), "--mtp-model");
}

void TestMtpConfig() {
  const auto trunk_image = BuildGguf(ValidMeta(), {});
  const auto trunk = Open(trunk_image);
  Config c;
  std::string err;
  CHECK(ReadConfig(*trunk, &c, &err));
  const auto mtp_image = BuildGguf(ValidMeta(1), {});
  const auto mtp = Open(mtp_image);
  CHECK(CheckMtpConfig(*mtp, c, &err));
  std::string why;
  CHECK(!MtpWeights::Bind(*mtp, c, &why).has_value());
  CHECK(why.find("nextn.eh_proj") != std::string::npos);
  CHECK(!CheckMtpConfig(*trunk, c, &err));
}

}  // namespace

// Serving sizes a step in two calls: a capture is accepted when it lies inside
// the pass planned for the whole prompt, then the step may end at a later
// boundary. The pass of that shorter step must still contain the capture.
void TestPassPlan() {
  constexpr std::size_t kNoLimit = std::numeric_limits<std::size_t>::max();
  struct Scratch {
    std::size_t resident, widest;
  };
  std::size_t uncovered = 0;  // steps that need `cover`
  for (const Scratch s : {Scratch{kLastPassRows, 32768},
                          Scratch{kNarrowPassRows, kNarrowPassRows}})
    for (const std::size_t limit :
         {std::size_t{1}, std::size_t{512}, std::size_t{2048},
          std::size_t{kNarrowPassRows}, std::size_t{kLastPassRows}, kNoLimit})
      for (std::size_t prompt = 1; prompt < 40000; prompt += 397) {
        const std::size_t planned =
            PlanPassRows(prompt, limit, 0, s.resident, s.widest);
        CHECK(planned >= 1 && planned <= std::min({prompt, limit, s.widest}));
        for (std::size_t capture = 1; capture < planned; capture += 701)
          for (std::size_t end = capture + 1; end <= prompt; end += 911) {
            const std::size_t most = std::min(limit, end);
            const std::size_t rows =
                PlanPassRows(end, most, capture + 1, s.resident, s.widest);
            CHECK(rows > capture && rows <= std::min(most, s.widest));
            uncovered +=
                PlanPassRows(end, most, 0, s.resident, s.widest) <= capture;
          }
      }
  CHECK(uncovered > 0);
  // A shared pass stays narrow even when a few more rows would end its prompt:
  // an arrival waits for all of it. Alone, one pass ends that prompt.
  constexpr std::size_t kShared = kNarrowPassRows;
  constexpr std::size_t kLast = kLastPassRows;
  CHECK(PlanPassRows(4600, kShared, 0, kLast, 32768) == kShared);
  CHECK(PlanPassRows(kLast + 1, kShared, 0, kLast, 32768) == kShared);
  CHECK(PlanPassRows(4600, kNoLimit, 0, kLast, 32768) == 4600);
  CHECK(PlanPassRows(11000, kNoLimit, 0, kLast, 32768) == 5504);
  CHECK(PlanPassRows(30000, kNoLimit, 0, kLast, 32768) == 30000);
}

/// Streamed experts: a wide pass only where the reads it saves outweigh the
/// experts evicted for its rows, and always one that covers the captures.
void TestStreamedWidth() {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  constexpr std::uint64_t kTotal = 44 * kGiB;
  constexpr std::size_t kNoLimit = std::numeric_limits<std::size_t>::max();
  const auto plan = [&](std::size_t remaining, std::size_t limit,
                        std::size_t cover, std::uint64_t cached,
                        bool free_memory) {
    std::vector<StreamedWidth> widths;
    for (const int rows : kStreamedWideRows)
      widths.push_back({static_cast<std::size_t>(rows),
                        free_memory ? 0 : rows * (std::uint64_t{330} << 10)});
    return PlanStreamedWidth(remaining, limit, cover, kNarrowPassRows, widths,
                             cached, kTotal);
  };
  for (const bool free_memory : {false, true}) {
    // One narrow pass is enough.
    CHECK(plan(4096, kNoLimit, 0, 22 * kGiB, free_memory) == -1);
    // The narrowest scratch that holds the prompt, or the pass limit.
    CHECK(plan(4700, kNoLimit, 0, 22 * kGiB, free_memory) == 0);
    CHECK(plan(8400, kNoLimit, 0, 22 * kGiB, free_memory) == 2);
    CHECK(plan(30000, 8192, 0, 22 * kGiB, free_memory) == 1);
    // Every expert cached: nothing to save.
    CHECK(plan(30000, kNoLimit, 0, kTotal, free_memory) == -1);
    // Captures decide the least width.
    CHECK(plan(6000, kNoLimit, 5000, kTotal, free_memory) == 0);
    CHECK(plan(20000, kNoLimit, 17000, 22 * kGiB, free_memory) == 4);
  }
  // Rows that take more than the whole cache are left out.
  CHECK(plan(30000, kNoLimit, 0, kGiB, false) == -1);
}

void TestDirectionLoraSpec() {
  std::string err;
  auto p = ParseLoraSpec("adapter.gguf", &err);
  CHECK(p && p->path == "adapter.gguf" && p->scale == 1.0f &&
        p->stream_scale == 0.0f);
  p = ParseLoraSpec("C:\\models\\NemoChonk-OpenUncensored.gguf", &err);
  CHECK(p && p->path == "C:\\models\\NemoChonk-OpenUncensored.gguf" &&
        p->scale == 1.0f && p->stream_scale == 0.0f);
  p = ParseLoraSpec("C:\\models\\NemoChonk-OpenUncensored.gguf:1.25", &err);
  CHECK(p && p->path == "C:\\models\\NemoChonk-OpenUncensored.gguf" &&
        p->scale == 1.25f && p->stream_scale == 0.0f);
  p = ParseLoraSpec("C:\\models\\NemoChonk-OpenUncensored.gguf:1.25:0.35", &err);
  CHECK(p && p->path == "C:\\models\\NemoChonk-OpenUncensored.gguf" &&
        p->scale == 1.25f && p->stream_scale == 0.35f);
  p = ParseLoraSpec("/tmp/a.gguf:0", &err);
  CHECK(p && p->path == "/tmp/a.gguf" && p->scale == 0.0f &&
        p->stream_scale == 0.0f);
  CHECK(!ParseLoraSpec("", &err));
  CHECK(!ParseLoraSpec("a.gguf:", &err));
  CHECK(!ParseLoraSpec("a.gguf:abc", &err));
  CHECK(!ParseLoraSpec("a.gguf:11.0", &err));
  CHECK(!ParseLoraSpec("a.gguf:1.0:11.0", &err));
  CHECK(!ParseLoraSpec("a.gguf:nan", &err));
}

void TestDirectionLoraBind() {
  const auto trunk_image = BuildGguf(ValidMeta(), {});
  const auto trunk = Open(trunk_image);
  Config c;
  std::string err;
  CHECK(trunk && ReadConfig(*trunk, &c, &err));

  constexpr std::uint64_t kRank = 3;
  constexpr std::uint64_t kEmbd = Config::kEmbd;
  const std::vector<Kv> meta = {
      {"general.architecture", std::string("nemochonk_nano")},
      {"general.type", std::string("adapter")},
      {"adapter.type", std::string("ninfer.direction")},
  };
  const std::vector<TensorSpec> tensors = {
      {"blk.8.attn_output.basis", {kRank, kEmbd}, 0, kRank * kEmbd * 4},
      {"blk.8.attn_output.strength", {kRank}, 0, kRank * 4},
      {"blk.8.ffn_output.basis", {kRank, kEmbd}, 0, kRank * kEmbd * 4},
      {"blk.8.ffn_output.strength", {kRank}, 0, kRank * 4},
  };
  auto img = BuildGguf(meta, tensors);
  {
    auto r0 = Open(img);
    CHECK(r0 != nullptr);
    const char* base = img.data();
    const auto write_f32 = [&](std::string_view name,
                               const std::vector<float>& vals) {
      const gufo::core::GgufTensorInfo* info = nullptr;
      for (const auto& t : r0->GetTensors())
        if (t.name == name)
          info = &t;
      CHECK(info != nullptr && info->data != nullptr);
      const auto off = static_cast<std::size_t>(
          static_cast<const char*>(info->data) - base);
      std::memcpy(img.data() + off, vals.data(), vals.size() * sizeof(float));
    };
    std::vector<float> b(kRank * kEmbd);
    for (std::size_t d = 0; d < kEmbd; ++d)
      for (std::size_t r = 0; r < kRank; ++r)
        b[d * kRank + r] = static_cast<float>((r + 1) * 10000 + d) * 1e-5f;
    write_f32("blk.8.attn_output.basis", b);
    write_f32("blk.8.attn_output.strength", {1.15f, 1.25f, 0.75f});
    write_f32("blk.8.ffn_output.basis", b);
    write_f32("blk.8.ffn_output.strength", {1.15f, 1.15f, 1.15f});
  }
  std::shared_ptr<const gufo::core::GgufReader> reader(Open(img));
  auto a = DirectionAdapter::Bind(reader, 0.5f, c, &err, 0.25f);
  CHECK(a.has_value());
  if (a) {
    CHECK(a->active());
    CHECK(a->site_count == 2);
    const auto& site = a->blocks[8].attn_output;
    CHECK(site.strength[0] == 0.5f * 1.15f);
    CHECK(site.stream_strength[0] == 0.25f * 1.15f);
    CHECK(site.basis[0 * kEmbd + 17] == 10017.0f * 1e-5f);
    auto a_nostream = DirectionAdapter::Bind(reader, 0.5f, c, &err, 0.0f);
    CHECK(a_nostream && a_nostream->cache_identity != a->cache_identity);
    auto a_zero = DirectionAdapter::Bind(reader, 0.0f, c, &err, 0.0f);
    CHECK(a_zero && !a_zero->active() && a_zero->cache_identity.empty());
  }
}

int main() {
  TestPassPlan();
  TestStreamedWidth();
  TestValidConfig();
  TestRefusals();
  TestMtpConfig();
  TestDirectionLoraSpec();
  TestDirectionLoraBind();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("nemochonk_nano probe: ok\n");
  return 0;
}
