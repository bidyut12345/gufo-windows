#include "src/models/nemochonk/runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/experimental/admission_query.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/host_budget.hpp"
#include "gufo/ext/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/cache_adapter.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/nemochonk/state_layout.hpp"
#include "src/models/nemochonk/text/chat_template.hpp"
#include "src/models/nemochonk/tool_calls.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/prompt.hpp"

namespace gufo::models::nemochonk {
namespace {

using namespace gufo::ext;

constexpr std::size_t kPassTokens = 4096;

[[nodiscard]] inline hip::ComponentCacheHooks HipComponentCacheHooks() {
  return {
      [] { return ext::HostSnapshotCeilingBytes(); },
      [](std::string_view message) { server::Logger::Warn("cache", message); },
      [](std::string_view message) { server::Logger::Info("cache", message); },
  };
}

struct NemoChonkImageContext final : public TextPromptContext {
  std::shared_ptr<const vision::PreparedPrompt> prompt;
};

[[nodiscard]] bool HasImages(const ChatRequest& request) noexcept {
  return std::ranges::any_of(request.messages,
                             [](const auto& m) { return !m.images.empty(); });
}

class NemoChonkRunnerState final : public TextRunnerState {
public:
  NemoChonkRunnerState(Session& session, cache::Adapter& adapter,
                       cache::Slot& slot)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        position_(session.position()) {}

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    prompt_images_.reset();
    encoded_.clear();
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }

  void SetImages(std::shared_ptr<const vision::PreparedPrompt> prompt) {
    if (prompt_images_.get() == prompt.get()) {
      return;
    }
    prompt_images_ = std::move(prompt);
    encoded_.clear();
    if (prompt_images_) {
      encoded_.resize(prompt_images_->images.size());
    }
  }

  [[nodiscard]] const vision::PreparedPrompt* images() const noexcept {
    return prompt_images_.get();
  }

  [[nodiscard]] const float* Embedding(vision::Encoder& encoder,
                                       std::size_t index) {
    if (!prompt_images_ || index >= prompt_images_->images.size()) {
      throw std::logic_error("NemoChonk image index out of range");
    }
    auto& slot = encoded_[index];
    if (!slot) {
      using Clock = std::chrono::steady_clock;
      using Ms = std::chrono::duration<double, std::milli>;
      const auto t0 = Clock::now();
      std::string err;
      slot = encoder.Encode(prompt_images_->images[index], &err);
      if (!slot) {
        throw std::runtime_error("NemoChonk vision encode failed: " + err);
      }
      const auto& grid = prompt_images_->images[index].grid;
      server::Logger::Info(
          "vision", "event=image_encoded n_patches=" +
                        std::to_string(grid.num_patches()) +
                        " vision_tokens=" + std::to_string(grid.vision_tokens) +
                        " encode_ms=" +
                        std::to_string(Ms(Clock::now() - t0).count()));
    }
    return slot->device_ptr;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {
        .per_request_state_bytes = session_->allocated_bytes(),
        .temporary_scratch_bytes = 0,
    };
  }

  [[nodiscard]] Session& session() const noexcept { return *session_; }
  [[nodiscard]] cache::Slot& slot() const noexcept { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t pos) noexcept { position_ = pos; }

private:
  Session* session_{nullptr};
  cache::Adapter* adapter_{nullptr};
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
  std::shared_ptr<const vision::PreparedPrompt> prompt_images_;
  std::vector<std::shared_ptr<const vision::EncodedImage>> encoded_;
};

NemoChonkRunnerState& RequireState(TextRunnerState& state) {
  auto* st = dynamic_cast<NemoChonkRunnerState*>(&state);
  if (st == nullptr) {
    throw std::logic_error("text runner state is not NemoChonk");
  }
  return *st;
}

const NemoChonkRunnerState& RequireState(const TextRunnerState& state) {
  const auto* st = dynamic_cast<const NemoChonkRunnerState*>(&state);
  if (st == nullptr) {
    throw std::logic_error("text runner state is not NemoChonk");
  }
  return *st;
}

cache::Identity BuildCompatibilityIdentity(const TextRunnerOptions& options,
                                           const Engine& engine,
                                           const std::string& fingerprint,
                                           bool use_mtp,
                                           std::uint32_t max_draft_tokens,
                                           const std::string& mtp_fingerprint) {
  const auto& tok = engine.tokenizer_data();
  crypto::Sha256Hasher hasher;
  const auto feed = [&](std::string_view sv) {
    const std::uint64_t n = sv.size();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(&n), sizeof(n)});
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(sv.data()), sv.size()});
  };
  feed(tok.model);
  feed(tok.pre);
  for (const auto& t : tok.tokens) {
    feed(t);
  }
  for (const auto tt : tok.token_types) {
    feed(std::to_string(tt));
  }
  for (const auto& m : tok.merges) {
    feed(m);
  }
  feed(tok.chat_template);

  const auto& cfg = engine.config();
  std::ostringstream id;
  id << "schema=nemochonk-component-cache-v2\n";
  if (!fingerprint.empty()) {
    id << "artifact_id=" << core::kGgufIdentityScheme << ':' << fingerprint
       << '\n';
  } else {
    id << "artifact_id=process:" << options.model_path << ':'
       << static_cast<const void*>(&engine) << '\n';
  }
  id << "mtp=" << (use_mtp ? 1 : 0)
     << " max_draft=" << (use_mtp ? max_draft_tokens : 0) << '\n';
  if (use_mtp) {
    if (!mtp_fingerprint.empty()) {
      id << "mtp_artifact_id=" << core::kGgufIdentityScheme << ':'
         << mtp_fingerprint << '\n';
    } else {
      id << "mtp_path=" << options.speculative.draft_model_path << '\n';
    }
  }
  id << "tokenizer_template_sha256=" << hasher.FinishHex() << '\n'
     << "template_impl=nemochonk-cpp-renderer-v1\n"
     << "state_abi=" << kStateAbi << '\n'
     << "kv_dtype=f16\nidx_dtype=f16\nconv_dtype=f32\nssm_dtype=f32\n"
     << "logits_dtype=f32\nlogits_vocab=" << cfg.n_vocab << '\n'
     << "layers=" << cfg.n_layer << " gdp=" << cfg.n_gdp_layers
     << " mqa=" << cfg.n_mqa_layers << " dk=" << cfg.head_dim_k
     << " dv=" << cfg.head_dim_v << " idx_k=" << cfg.indexer_head_size
     << " top_k=" << cfg.indexer_top_k
     << " max_ctx=" << engine.max_context() << " chunk=" << kRowsPerChunk
     << '\n';
  const std::string text = id.str();
  const auto* ptr = reinterpret_cast<const std::uint8_t*>(text.data());
  return cache::Identity(ptr, ptr + text.size());
}

class NemoChonkRunner final : public HipTextModelRunner {
public:
  NemoChonkRunner(std::shared_ptr<Engine> engine,
                  std::shared_ptr<vision::Encoder> vision, std::string model_id,
                  cache::Identity identity, bool durable, bool use_mtp,
                  std::uint32_t max_draft_tokens)
      : engine_(std::move(engine)),
        vision_(std::move(vision)),
        model_id_(std::move(model_id)),
        identity_(std::move(identity)),
        durable_(durable),
        use_mtp_(use_mtp),
        max_draft_tokens_(max_draft_tokens),
        tok_tool_calls_(engine_->tokenizer().FindSpecial("[TOOL_CALLS]")) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_id_,
        .state_abi = std::string(kStateAbi),
        .max_context = engine_->max_context(),
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = (vision_ != nullptr),
                .incremental_prefill = true,
                .final_token_advance_required = !use_mtp_,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .partial_prefill_retention = true,
            },
        .sampling_defaults = sampling::TextSamplingDefaults{},
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens =
                    std::min<std::size_t>(engine_->max_context(), kPassTokens),
                .max_layer_groups = 1,
                .max_yield_decode_width = 1,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::optional<std::size_t> capacity;
    std::size_t snapshot_capacity = ext::HostSnapshotBudgetBytes();
    std::size_t snapshot_ceiling = ext::HostSnapshotCeilingBytes();
    if (const auto memory = gufo::hip::QueryAdmissionMemory()) {
      capacity = memory->free_bytes;
      snapshot_capacity =
          std::min<std::size_t>(snapshot_capacity, memory->hip_free_bytes);
      snapshot_ceiling =
          std::min<std::size_t>(snapshot_ceiling, memory->hip_free_bytes);
      gufo::hip::LogStateCapacity(*memory, *capacity, engine_->session_bytes(),
                                  engine_->demand_mapped_bytes());
    }
    const std::size_t vision_bytes =
        vision_ != nullptr ? vision_->resident_bytes() : 0;
    return {
        .resident_weights_bytes = engine_->total_weight_bytes() + vision_bytes,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = engine_->session_bytes(),
        .temporary_scratch_bytes = engine_->scratch_bytes(),
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
        .demand_mapped_state_bytes = engine_->demand_mapped_bytes(),
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{
        .kind = TextExecutionPlanKind::kSerial,
        .physical_width = 1,
    }};
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return engine_->config().n_vocab;
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        engine_->tokenizer().VocabSize(), [this](std::uint32_t id) {
          const auto tok = static_cast<text::TokenId>(id);
          return sampling::ConstraintVocabulary::Piece{
              StreamPiece(tok), engine_->tokenizer().IsStop(tok)};
        });
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"[THINK]", "[/THINK]", {"[/THINK]", "[TOOL_CALLS]"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto& tok = engine_->tokenizer();
    auto ids = tok.Encode(text, /*parse_special=*/true);
    if (tok.add_bos() && tok.bos_id() != text::kInvalidToken &&
        (ids.empty() || ids.front() != tok.bos_id())) {
      ids.insert(ids.begin(), tok.bos_id());
    }
    std::vector<TextRunnerToken> out;
    out.reserve(ids.size());
    for (const auto id : ids) {
      out.push_back(static_cast<TextRunnerToken>(id));
    }
    return out;
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    const auto id = engine_->tokenizer().FindSpecial(text);
    if (!id) {
      return {};
    }
    return {static_cast<TextRunnerToken>(*id)};
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<TextRunnerToken> out;
    std::string err;
    if (!text::RenderAndTokenize(engine_->tokenizer(), request, &out, &err)) {
      throw std::invalid_argument(err);
    }
    return out;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    text::Rendered rendered;
    std::string err;
    if (!text::RenderChat(request, &rendered, &err,
                          /*allow_images=*/vision_ != nullptr)) {
      throw std::invalid_argument(err);
    }
    return rendered.Text();
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (!HasImages(request)) {
      return TextModelRunner::PreparePrompt(request);
    }
    if (!vision_) {
      throw std::invalid_argument("NemoChonk vision input requires --mmproj");
    }
    vision::PreparedPrompt expanded;
    std::string err;
    if (!vision::ExpandImagePrompt(
            engine_->tokenizer(), vision_->config(), vision_->identity(),
            vision_->has_img_break(), request, /*decode_pixels=*/true,
            &expanded, &err)) {
      throw std::invalid_argument(err);
    }
    auto prompt =
        std::make_shared<vision::PreparedPrompt>(std::move(expanded));
    auto context = std::make_shared<NemoChonkImageContext>();
    context->cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto id = prompt->IdentityForPrefix(image.offset);
      context->cache_prefixes.push_back(
          {image.offset, {id.begin(), id.end()}});
    }
    context->prompt = prompt;
    return TextPreparedPrompt{prompt->tokens, std::move(context), 0};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (!HasImages(request)) {
      return TextModelRunner::CountPromptTokens(request);
    }
    if (!vision_) {
      throw std::invalid_argument("NemoChonk vision input requires --mmproj");
    }
    vision::PreparedPrompt expanded;
    std::string err;
    if (!vision::ExpandImagePrompt(
            engine_->tokenizer(), vision_->config(), vision_->identity(),
            vision_->has_img_break(), request, /*decode_pixels=*/false,
            &expanded, &err)) {
      throw std::invalid_argument(err);
    }
    return expanded.tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    std::shared_ptr<const vision::PreparedPrompt> prompt;
    if (context) {
      const auto* img_ctx =
          dynamic_cast<const NemoChonkImageContext*>(context.get());
      if (img_ctx == nullptr) {
        throw std::invalid_argument("invalid NemoChonk prompt context");
      }
      prompt = img_ctx->prompt;
    }
    RequireState(state).SetImages(std::move(prompt));
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    return ext::InitialOutputState::kAuto;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens) {
      out += StreamPiece(static_cast<text::TokenId>(t));
    }
    return out;
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto resources = hip::CreateHipComponentCacheResources(
        std::make_unique<NemoChonkCacheAdapter>(engine_, durable_, identity_),
        ledger, HipComponentCacheHooks());
    resources->reassignment_batch_size = 16;
    return resources;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& nc_adapter = dynamic_cast<NemoChonkCacheAdapter&>(adapter);
    return std::make_unique<NemoChonkRunnerState>(
        nc_adapter.GetSession(slot), adapter, slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireState(state).set_position(position);
  }

  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireState(state).session().has_logits();
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& st = RequireState(state);
    if (st.position() != prefix.size() || !st.session().has_logits()) {
      throw std::logic_error(
          "NemoChonk retained prefix does not match checkpoint");
    }
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = RequireState(state);
    if (offset != st.position()) {
      throw std::logic_error(
          "NemoChonk prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("NemoChonk prefill has no remaining input");
    }
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPassTokens});
    std::vector<std::int32_t> chunk;
    chunk.reserve(consumed);
    for (std::size_t i = 0; i < consumed; ++i) {
      const auto tok = prompt[offset + i];
      if (tok > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("NemoChonk token ID exceeds int32 range");
      }
      chunk.push_back(static_cast<std::int32_t>(tok));
    }
    const std::size_t next_pos = offset + consumed;
    std::vector<ImageEmbeddingSpan> spans;
    if (const auto* imgs = st.images()) {
      for (std::size_t i = 0; i < imgs->images.size(); ++i) {
        const auto& image = imgs->images[i];
        const std::size_t span_end = image.offset + image.grid.vision_tokens;
        if (span_end <= offset || image.offset >= next_pos) {
          continue;
        }
        if (!vision_) {
          throw std::invalid_argument(
              "NemoChonk image input has no vision encoder");
        }
        spans.push_back({
            .offset = image.offset,
            .count = image.grid.vision_tokens,
            .device_embd = st.Embedding(*vision_, i),
        });
      }
    }
    std::string err;
    if (!engine_->Forward(st.session(), chunk, /*need_logits=*/true, &err,
                          spans)) {
      st.set_position(0);
      throw std::runtime_error("NemoChonk prefill failed: " + err);
    }
    st.set_position(next_pos);
    return {
        .consumed_tokens = consumed,
        .decode_ready = (next_pos == prompt.size()),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = RequireState(state);
    if (st.position() >= engine_->max_context()) {
      return {.stop = true, .piece = {}, .logprobs = std::nullopt};
    }
    const auto logits = st.session().logits();
    if (logits.empty()) {
      throw std::runtime_error("NemoChonk token selection has no logits");
    }
    const auto tok = static_cast<text::TokenId>(sampler.Sample(logits));
    const bool stop =
        st.stop_at_eos() && engine_->tokenizer().IsStop(tok);
    const std::string piece = stop ? std::string{} : StreamPiece(tok);
    return {
        .stop = stop,
        .token = static_cast<TextRunnerToken>(tok),
        .piece = piece,
        .logprobs = sampling::CollectLogprobs(logits, tok,
                                              sampler.config().logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("NemoChonk token ID exceeds int32 range");
    }
    auto& st = RequireState(state);
    std::string err;
    if (!engine_->Decode(st.session(), static_cast<std::int32_t>(token),
                         &err)) {
      throw std::runtime_error("NemoChonk decode failed: " + err);
    }
    st.set_position(st.session().position());
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp_ || max_tokens == 1) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "NemoChonk MTP decode budget must be at least one token");
    }
    auto& st = RequireState(state);
    if (st.position() >= engine_->max_context()) {
      TextDecodeStep empty;
      empty.stop = true;
      return empty;
    }
    sampling::SamplerState working_sampler = sampler;
    SpeculativeResult decoded;
    std::string err;
    if (!engine_->DecodeSpeculative(st.session(), max_tokens,
                                    max_draft_tokens_, working_sampler,
                                    st.stop_at_eos(), &decoded, &err)) {
      throw std::runtime_error("NemoChonk MTP decode failed: " + err);
    }
    sampler.CopyDrawStateFrom(working_sampler);
    st.set_position(st.session().position());

    TextDecodeStep step;
    step.stop = decoded.stop;
    step.terminal_logprobs = std::move(decoded.terminal_logprobs);
    step.draft_rounds = decoded.draft_rounds;
    step.draft_tokens = decoded.draft_tokens;
    step.draft_accepted_tokens = decoded.draft_accepted_tokens;
    step.selections.reserve(decoded.tokens.size());
    for (std::size_t i = 0; i < decoded.tokens.size(); ++i) {
      const auto tok = static_cast<text::TokenId>(decoded.tokens[i]);
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(tok),
          .piece = StreamPiece(tok),
          .logprobs = decoded.logprobs.empty()
                          ? std::nullopt
                          : std::optional(decoded.logprobs.at(i)),
      });
    }
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

private:
  [[nodiscard]] std::string StreamPiece(text::TokenId tok) const {
    // Emit the native [TOOL_CALLS] special token as `<[TOOL_CALLS]>` so
    // ToolDialect satisfies host `<` marker invariants without colliding with
    // ordinary prose writing `[TOOL_CALLS]`.
    if (tok_tool_calls_ && tok == *tok_tool_calls_) {
      return std::string(kStreamCallOpen);
    }
    return std::string(engine_->tokenizer().TokenBytes(tok));
  }

  std::shared_ptr<Engine> engine_;
  std::shared_ptr<vision::Encoder> vision_;
  std::string model_id_;
  cache::Identity identity_;
  bool durable_{false};
  bool use_mtp_{false};
  std::uint32_t max_draft_tokens_{3};
  std::optional<text::TokenId> tok_tool_calls_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const bool use_mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      !use_mtp) {
    if (error != nullptr) {
      *error = "NemoChonk supports only MTP speculative decoding";
    }
    return nullptr;
  }
  if (use_mtp && options.speculative.draft_model_path.empty()) {
    if (error != nullptr) {
      *error = "NemoChonk MTP decoding requires --mtp-model";
    }
    return nullptr;
  }
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    auto opened = core::GgufReader::OpenFile(
        options.model_path, error, {.allow_unsized_tensors = true});
    if (!opened) {
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(opened));
  }

  std::shared_ptr<const core::GgufReader> mtp_reader;
  if (use_mtp) {
    auto opened = core::GgufReader::OpenFile(
        options.speculative.draft_model_path, error,
        {.allow_unsized_tensors = true});
    if (!opened) {
      return nullptr;
    }
    mtp_reader = std::shared_ptr<const core::GgufReader>(std::move(opened));
  }

  auto engine = Engine::Create(
      options.model_path, reader, options.max_context, error,
      use_mtp ? options.speculative.draft_model_path : std::string{},
      mtp_reader);
  if (!engine) {
    return nullptr;
  }

  std::shared_ptr<vision::Encoder> vision;
  if (!options.vision_model_path.empty()) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto started = Clock::now();
    vision = vision::Encoder::Create(options.vision_model_path,
                                     engine->config().n_embd, error);
    if (!vision) {
      return nullptr;
    }
    const auto elapsed = Ms(Clock::now() - started).count();
    server::Logger::Info(
        "loader", "event=vision_prepared resident_bytes=" +
                      std::to_string(vision->resident_bytes()) +
                      " load_ms=" + std::to_string(elapsed) + " " +
                      server::Logger::MemoryStatus());
  }

  std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && fingerprint.empty()) {
    try {
      fingerprint = core::GgufIdentityHex(*reader);
    } catch (const std::exception& e) {
      if (error != nullptr) {
        *error =
            std::string("NemoChonk disk cache fingerprinting failed: ") +
            e.what();
      }
      return nullptr;
    }
  }

  std::string mtp_fingerprint =
      options.disk_cache.draft_model_artifact_fingerprint;
  if (!options.disk_cache.directory.empty() && use_mtp &&
      mtp_fingerprint.empty()) {
    try {
      mtp_fingerprint = core::GgufIdentityHex(*mtp_reader);
    } catch (const std::exception& e) {
      if (error != nullptr) {
        *error =
            std::string("NemoChonk MTP disk cache fingerprinting failed: ") +
            e.what();
      }
      return nullptr;
    }
  }

  const std::string model_id(
      reader->GetMetadataString("general.name").value_or("nemochonk-nano-95b"));
  const bool durable = !fingerprint.empty();
  const std::uint32_t max_draft_tokens =
      options.speculative.max_draft_tokens > 0
          ? options.speculative.max_draft_tokens
          : 3u;
  auto identity = BuildCompatibilityIdentity(options, *engine, fingerprint,
                                             use_mtp, max_draft_tokens,
                                             mtp_fingerprint);

  return std::make_shared<NemoChonkRunner>(
      std::move(engine), std::move(vision), model_id, std::move(identity),
      durable, use_mtp, max_draft_tokens);
}

}  // namespace gufo::models::nemochonk

#endif  // ENGINE_ENABLE_HIP
