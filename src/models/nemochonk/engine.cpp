#include "src/models/nemochonk/engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/state_region.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/models/nemochonk/hip/kernels.hpp"
#include "src/models/nemochonk/mtp_sampling.hpp"
#include "src/models/nemochonk/weights.hpp"

namespace gufo::models::nemochonk {
namespace {

constexpr std::size_t kMaxScoreFloats = 32ULL * 1024ULL * 1024ULL;
constexpr int kMaxMqaSplits = 8;
constexpr int kMaxMqaSplitTokens = 8;

bool SetErr(std::string* error, std::string msg) {
  if (error != nullptr) {
    *error = std::move(msg);
  }
  return false;
}

template<typename T>
bool AllocScratch(T** dst, std::size_t count, std::vector<void*>& allocs,
                  std::size_t& total_bytes, std::string* error) {
  if (count == 0) {
    *dst = nullptr;
    return true;
  }
  const std::size_t bytes = count * sizeof(T);
  void* ptr = nullptr;
  const hipError_t st = gufo::hip::AllocateDevice(&ptr, bytes);
  if (st != hipSuccess || ptr == nullptr) {
    (void)hipGetLastError();
    return SetErr(error, "nemochonk: scratch allocation of " +
                             std::to_string(bytes) +
                             " bytes failed: " + hipGetErrorString(st));
  }
  *dst = static_cast<T*>(ptr);
  allocs.push_back(ptr);
  total_bytes += bytes;
  return true;
}

std::size_t GdpChannels(const NemoChonkConfig& cfg) noexcept {
  const std::size_t v_head = cfg.ssm_d_inner / cfg.ssm_n_group;
  return std::size_t{cfg.ssm_n_group} *
         (cfg.ssm_d_state +
          std::size_t{cfg.ssm_householder_count} * (cfg.ssm_d_state + v_head));
}

std::size_t GdpConvBytes(const NemoChonkConfig& cfg) noexcept {
  return std::size_t{cfg.n_gdp_layers} * GdpChannels(cfg) *
         (cfg.ssm_d_conv - 1) * sizeof(float);
}

std::size_t GdpSsmBytes(const NemoChonkConfig& cfg) noexcept {
  const std::size_t v_head = cfg.ssm_d_inner / cfg.ssm_n_group;
  return std::size_t{cfg.n_gdp_layers} * cfg.ssm_n_group * cfg.ssm_d_state *
         v_head * sizeof(float);
}

void CheckHip(hipError_t st, const char* what) {
  if (st != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk: ") + what + ": " +
                             hipGetErrorString(st));
  }
}

bool SameMappedTensor(const TensorRef& a, const TensorRef& b) noexcept {
  return a.data != nullptr && b.data != nullptr && a.type == b.type &&
         a.size_bytes == b.size_bytes &&
         std::memcmp(a.data, b.data, a.size_bytes) == 0;
}

}  // namespace

StateIds ComputeStateIds(const NemoChonkConfig& cfg, bool has_mtp) noexcept {
  StateIds ids;
  ids.gdp_conv = 0;
  ids.gdp_ssm = 1;
  ids.mqa_base = 2;
  ids.has_mtp = has_mtp;
  if (has_mtp) {
    const std::uint32_t base = 2 + cfg.n_mqa_layers * 3;
    ids.mtp_last_h = base;
    ids.mtp_key = base + 1;
    ids.mtp_value = base + 2;
    ids.mtp_idx_key = base + 3;
  }
  return ids;
}

mem::StateDeclaration DeclareState(const NemoChonkConfig& cfg,
                                   std::uint32_t max_context, bool has_mtp) {
  mem::StateDeclaration decl(0);
  const auto conv_id =
      decl.Fixed(std::max<std::size_t>(1, GdpConvBytes(cfg)));
  const auto ssm_id = decl.Fixed(std::max<std::size_t>(1, GdpSsmBytes(cfg)));
  (void)conv_id;
  (void)ssm_id;
  for (std::uint32_t m = 0; m < cfg.n_mqa_layers; ++m) {
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.head_dim_k} * 2,
         .rows = max_context,
         .segments = 1},
        1);
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.head_dim_v} * 2,
         .rows = max_context,
         .segments = 1},
        1);
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.indexer_head_size} * 2,
         .rows = max_context,
         .segments = 1},
        1);
  }
  if (has_mtp) {
    (void)decl.Fixed(std::size_t{cfg.n_embd} * sizeof(float));
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.head_dim_k} * 2,
         .rows = max_context,
         .segments = 1},
        1);
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.head_dim_v} * 2,
         .rows = max_context,
         .segments = 1},
        1);
    (void)decl.Context(
        {.row_bytes = std::size_t{cfg.indexer_head_size} * 2,
         .rows = max_context,
         .segments = 1},
        1);
  }
  return decl;
}

Session::Session(std::unique_ptr<mem::SessionState> state, StateIds ids,
                 std::uint32_t n_mqa, std::uint32_t n_vocab,
                 std::size_t gdp_conv_bytes, std::size_t gdp_ssm_bytes,
                 bool has_mtp, std::size_t mtp_last_h_bytes)
    : state_(std::move(state)),
      ids_(ids),
      n_mqa_(n_mqa),
      n_vocab_(n_vocab),
      gdp_conv_bytes_(gdp_conv_bytes),
      gdp_ssm_bytes_(gdp_ssm_bytes),
      has_mtp_(has_mtp),
      mtp_last_h_bytes_(mtp_last_h_bytes) {}

Session::~Session() = default;

namespace {

void PrepareRegions(mem::SessionState& state,
                    std::span<const mem::StateBufferId> ids,
                    std::size_t first_row, std::size_t end_row,
                    std::size_t kept_rows, std::string* error) {
  if (ids.empty()) {
    return;
  }
  std::shared_ptr<mem::Region> first_region;
  for (const auto id : ids) {
    const auto& r = state.region(id);
    if (!r) {
      continue;
    }
    if (!first_region) {
      first_region = r;
    }
    if (!r->PrepareWrite(first_row, end_row, kept_rows, error)) {
      throw std::runtime_error(error != nullptr && !error->empty()
                                   ? *error
                                   : "nemochonk: region PrepareWrite failed");
    }
  }
  if (first_region && !first_region->SettleRemaps(error)) {
    throw std::runtime_error(error != nullptr && !error->empty()
                                 ? *error
                                 : "nemochonk: region SettleRemaps failed");
  }
  for (const auto id : ids) {
    const auto& r = state.region(id);
    if (r && !r->Ensure(end_row, error)) {
      throw std::runtime_error(error != nullptr && !error->empty()
                                   ? *error
                                   : "nemochonk: region Ensure failed");
    }
  }
}

}  // namespace

void Session::PrepareWrite(std::size_t first_row, std::size_t end_row,
                           std::size_t kept_rows, std::string* error) {
  if (n_mqa_ == 0) {
    return;
  }
  std::vector<mem::StateBufferId> ids;
  ids.reserve(std::size_t{n_mqa_} * 3);
  for (std::uint32_t m = 0; m < n_mqa_; ++m) {
    ids.push_back(ids_.MqaKey(m));
    ids.push_back(ids_.MqaValue(m));
    ids.push_back(ids_.MqaIdxKey(m));
  }
  PrepareRegions(*state_, ids, first_row, end_row, kept_rows, error);
}

void Session::PrepareWriteMtp(std::size_t first_row, std::size_t end_row,
                              std::size_t kept_rows, std::string* error) {
  if (!has_mtp_) {
    return;
  }
  const std::array<mem::StateBufferId, 3> ids = {
      ids_.mtp_key, ids_.mtp_value, ids_.mtp_idx_key};
  PrepareRegions(*state_, ids, first_row, end_row, kept_rows, error);
}

void Session::PrepareRestore(std::size_t rows, std::string* error) {
  PrepareWrite(0, rows, 0, error);
}

void Session::PrepareRestore(std::size_t trunk_rows, std::size_t mtp_rows,
                             std::string* error) {
  PrepareWrite(0, trunk_rows, 0, error);
  if (has_mtp_) {
    PrepareWriteMtp(0, mtp_rows, 0, error);
  }
}

Engine::~Engine() { FreeAll(); }

void Engine::FreeAll() noexcept {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
  for (void* p : device_allocs_) {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  device_allocs_.clear();
}

std::shared_ptr<Engine> Engine::Create(
    const std::string& model_path,
    const std::shared_ptr<const core::GgufReader>& existing_reader,
    std::uint32_t max_context, std::string* error,
    const std::string& mtp_model_path,
    const std::shared_ptr<const core::GgufReader>& existing_mtp_reader) {
  std::shared_ptr<const core::GgufReader> reader = existing_reader;
  if (!reader) {
    auto opened = core::GgufReader::OpenFile(
        model_path, error, {.allow_unsized_tensors = true});
    if (!opened) {
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(opened));
  }

  auto weights_opt = NemoChonkWeights::Bind(*reader, error);
  if (!weights_opt) {
    return nullptr;
  }
  const NemoChonkWeights& w = *weights_opt;
  const NemoChonkConfig& cfg = w.config;

  std::shared_ptr<const core::GgufReader> mtp_reader = existing_mtp_reader;
  std::optional<NemoChonkMtpWeights> mtp_weights;
  if (mtp_reader || !mtp_model_path.empty()) {
    if (!mtp_reader) {
      auto opened = core::GgufReader::OpenFile(
          mtp_model_path, error, {.allow_unsized_tensors = true});
      if (!opened) {
        return nullptr;
      }
      mtp_reader = std::shared_ptr<const core::GgufReader>(std::move(opened));
    }
    mtp_weights = NemoChonkMtpWeights::Bind(*mtp_reader, cfg, error);
    if (!mtp_weights) {
      return nullptr;
    }
  }

  if (max_context == 0) {
    const std::uint32_t native = cfg.n_ctx_train > 0 ? cfg.n_ctx_train : 32768u;
    max_context = mem::DemandMapped()
                      ? native
                      : std::min<std::uint32_t>(native, 65536u);
  }
  if (cfg.n_ctx_train > 0 && max_context > cfg.n_ctx_train) {
    SetErr(error, "nemochonk: requested context (" +
                      std::to_string(max_context) +
                      ") exceeds native context length (" +
                      std::to_string(cfg.n_ctx_train) + ")");
    return nullptr;
  }

  std::shared_ptr<Engine> engine(new Engine());
  engine->cfg_ = cfg;
  engine->max_context_ = max_context;
  engine->has_mtp_ = mtp_weights.has_value();
  engine->gdp_channels_ = GdpChannels(cfg);
  const std::size_t v_head = cfg.ssm_d_inner / cfg.ssm_n_group;
  engine->gdp_conv_layer_floats_ =
      engine->gdp_channels_ * (cfg.ssm_d_conv - 1);
  engine->gdp_ssm_layer_floats_ =
      std::size_t{cfg.ssm_n_group} * cfg.ssm_d_state * v_head;
  engine->gdp_conv_bytes_ = GdpConvBytes(cfg);
  engine->gdp_ssm_bytes_ = GdpSsmBytes(cfg);
  engine->mtp_last_h_bytes_ =
      engine->has_mtp_ ? std::size_t{cfg.n_embd} * sizeof(float) : 0;

  if (!text::ReadTokenizerData(*reader, &engine->tok_data_, error)) {
    return nullptr;
  }
  engine->tokenizer_ = text::Tokenizer::Create(engine->tok_data_, error);
  if (!engine->tokenizer_) {
    return nullptr;
  }

  const hipError_t stream_st =
      hipStreamCreateWithFlags(&engine->stream_, hipStreamNonBlocking);
  if (stream_st != hipSuccess || engine->stream_ == nullptr) {
    (void)hipGetLastError();
    SetErr(error, std::string("nemochonk: hipStreamCreateWithFlags failed: ") +
                      hipGetErrorString(stream_st));
    return nullptr;
  }

  // Track widened host buffers so GGUF-mapped weights stream directly via
  // WeightUpload while small widened F32 tensors use hipMemcpyHostToDevice.
  std::unordered_set<const void*> widened_ptrs;
  for (const auto& buf : w.widened) {
    widened_ptrs.insert(buf->data());
  }
  if (mtp_weights) {
    for (const auto& buf : mtp_weights->widened) {
      widened_ptrs.insert(buf->data());
    }
  }

  // Collect unique tensors to upload without duplicating aliases.
  struct PendingUpload {
    const TensorRef* ref;
    void* device_ptr{nullptr};
  };
  std::unordered_map<const void*, void*> ptr_map;
  std::vector<PendingUpload> pending;
  std::uint64_t total_weights = 0;

  const auto collect = [&](const TensorRef& ref) -> bool {
    if (!ref.data || ref.size_bytes == 0) {
      return true;
    }
    if (!hip::TypeSupported(static_cast<int>(ref.type))) {
      return SetErr(error, "nemochonk: kernel does not support weight type " +
                               std::string(TypeName(ref.type)));
    }
    if (!ptr_map.contains(ref.data)) {
      ptr_map.emplace(ref.data, nullptr);
      pending.push_back({&ref, nullptr});
      total_weights += ref.size_bytes;
    }
    return true;
  };

  if (!collect(w.token_embd) || !collect(w.output) || !collect(w.output_norm) ||
      !collect(w.hc_head_read)) {
    return nullptr;
  }
  for (const auto& l : w.layers) {
    if (!collect(l.attn_norm) || !collect(l.hc_attn_read) ||
        !collect(l.hc_attn_write) || !collect(l.hc_attn_mix) ||
        !collect(l.attn_q) || !collect(l.attn_k) || !collect(l.attn_v) ||
        !collect(l.attn_output) || !collect(l.attn_gate) ||
        !collect(l.ssm_conv1d) || !collect(l.ssm_alpha) ||
        !collect(l.ssm_beta) || !collect(l.ssm_a) || !collect(l.ssm_dt_b) ||
        !collect(l.ssm_norm) || !collect(l.indexer_q_norm) ||
        !collect(l.indexer_q_norm_b) || !collect(l.indexer_k_norm) ||
        !collect(l.indexer_k_norm_b) || !collect(l.indexer_attn_q_b) ||
        !collect(l.indexer_attn_k) || !collect(l.indexer_proj) ||
        !collect(l.ffn_norm) || !collect(l.hc_ffn_read) ||
        !collect(l.hc_ffn_write) || !collect(l.hc_ffn_mix) ||
        !collect(l.ffn_up) || !collect(l.ffn_down) ||
        !collect(l.hc_moe_read) || !collect(l.ffn_pre_exp_norm) ||
        !collect(l.ffn_gate_inp) || !collect(l.exp_probs_b) ||
        !collect(l.ffn_latent_down) || !collect(l.ffn_latent_up) ||
        !collect(l.ffn_routed_norm) || !collect(l.ffn_up_exps) ||
        !collect(l.ffn_down_exps) || !collect(l.ffn_up_shexp) ||
        !collect(l.ffn_down_shexp)) {
      return nullptr;
    }
  }

  bool alias_mtp_embd = true;
  bool alias_mtp_output = true;
  if (mtp_weights) {
    const auto& mw = *mtp_weights;
    alias_mtp_embd = !mw.token_embd || SameMappedTensor(mw.token_embd, w.token_embd);
    alias_mtp_output = !mw.output || SameMappedTensor(mw.output, w.output);
    if ((!alias_mtp_embd && !collect(mw.token_embd)) ||
        (!alias_mtp_output && !collect(mw.output)) ||
        !collect(mw.enorm) || !collect(mw.hnorm) || !collect(mw.eh_proj) ||
        !collect(mw.shared_head_norm) || !collect(mw.attn_norm) ||
        !collect(mw.attn_q) || !collect(mw.attn_k) || !collect(mw.attn_v) ||
        !collect(mw.attn_output) || !collect(mw.indexer_q_norm) ||
        !collect(mw.indexer_q_norm_b) || !collect(mw.indexer_k_norm) ||
        !collect(mw.indexer_k_norm_b) || !collect(mw.indexer_attn_q_b) ||
        !collect(mw.indexer_attn_k) || !collect(mw.indexer_proj) ||
        !collect(mw.ffn_norm) || !collect(mw.ffn_pre_exp_norm) ||
        !collect(mw.ffn_gate_inp) || !collect(mw.exp_probs_b) ||
        !collect(mw.ffn_latent_down) || !collect(mw.ffn_latent_up) ||
        !collect(mw.ffn_routed_norm) || !collect(mw.ffn_up_exps) ||
        !collect(mw.ffn_down_exps) || !collect(mw.ffn_up_shexp) ||
        !collect(mw.ffn_down_shexp)) {
      return nullptr;
    }
  }

  engine->total_weight_bytes_ = static_cast<std::size_t>(total_weights);
  const gufo::hip::WeightAllocator allocator(total_weights);

  const auto main_regions = reader->GetMappedRegions();
  std::vector<core::GgufMappedRegion> mapped_regions(main_regions.begin(),
                                                     main_regions.end());
  if (mtp_reader) {
    const auto mtp_regions = mtp_reader->GetMappedRegions();
    mapped_regions.insert(mapped_regions.end(), mtp_regions.begin(),
                          mtp_regions.end());
  }
  std::unique_ptr<gufo::hip::WeightUpload> uploader;
  if (!mapped_regions.empty()) {
    uploader = gufo::hip::WeightUpload::Create(mapped_regions, error);
    if (!uploader) {
      return nullptr;
    }
  }

  for (auto& item : pending) {
    const hipError_t st =
        allocator.Allocate(&item.device_ptr, item.ref->size_bytes);
    if (st != hipSuccess || item.device_ptr == nullptr) {
      (void)hipGetLastError();
      SetErr(error, "nemochonk: weight allocation of " +
                        std::to_string(item.ref->size_bytes) +
                        " bytes failed: " + hipGetErrorString(st));
      return nullptr;
    }
    engine->device_allocs_.push_back(item.device_ptr);
    ptr_map[item.ref->data] = item.device_ptr;

    if (uploader && !widened_ptrs.contains(item.ref->data)) {
      if (!uploader->CopyMapped(item.ref->data, item.ref->size_bytes,
                                item.device_ptr, error)) {
        std::string ignore;
        (void)uploader->Finish(&ignore);
        return nullptr;
      }
    } else {
      const hipError_t cp =
          hipMemcpy(item.device_ptr, item.ref->data, item.ref->size_bytes,
                    hipMemcpyHostToDevice);
      if (cp != hipSuccess) {
        if (uploader) {
          std::string ignore;
          (void)uploader->Finish(&ignore);
        }
        (void)hipGetLastError();
        SetErr(error, std::string("nemochonk: widened tensor copy failed: ") +
                          hipGetErrorString(cp));
        return nullptr;
      }
    }
  }

  if (uploader && !uploader->Finish(error)) {
    return nullptr;
  }

  const auto dev_tensor = [&](const TensorRef& ref) -> DeviceTensor {
    return DeviceTensor{
        ref.data ? ptr_map.at(ref.data) : nullptr,
        static_cast<int>(ref.type),
    };
  };
  const auto dev_f32 = [&](const TensorRef& ref) -> const float* {
    return ref.data ? static_cast<const float*>(ptr_map.at(ref.data)) : nullptr;
  };

  engine->token_embd_ = dev_tensor(w.token_embd);
  engine->output_ = dev_tensor(w.output);
  engine->output_norm_ = dev_f32(w.output_norm);
  engine->hc_head_read_ = dev_f32(w.hc_head_read);

  std::uint32_t max_dense_ff = 0;
  std::uint32_t max_f_exp = 0;
  std::uint32_t max_used = 0;
  bool has_non_mxfp4_moe = false;
  engine->layers_.resize(cfg.n_layer);
  for (std::uint32_t i = 0; i < cfg.n_layer; ++i) {
    const auto& src = w.layers[i];
    auto& dst = engine->layers_[i];
    dst.is_recr = src.is_recr;
    dst.has_ffn = src.has_ffn;
    dst.has_moe = src.has_moe;
    dst.n_ff = cfg.n_ff[i];
    dst.n_ff_exp = cfg.n_ff_exp[i];
    dst.n_expert_used = cfg.n_expert_used[i];
    max_dense_ff = std::max(max_dense_ff, dst.n_ff);
    if (dst.has_moe) {
      max_f_exp = std::max(max_f_exp, dst.n_ff_exp);
      max_used = std::max(max_used, dst.n_expert_used);
      if (!IsMxfp4Type(src.ffn_up_exps.type) ||
          !IsMxfp4Type(src.ffn_down_exps.type) ||
          (dst.n_ff_exp % 256) != 0 || (cfg.moe_latent_size % 256) != 0 ||
          cfg.relu_clamp <= 0.0F || cfg.relu_clamp > 250.0F) {
        has_non_mxfp4_moe = true;
      }
    }

    dst.attn_norm = dev_f32(src.attn_norm);
    dst.hc_attn_read = dev_f32(src.hc_attn_read);
    dst.hc_attn_write = dev_f32(src.hc_attn_write);
    dst.hc_attn_mix = dev_f32(src.hc_attn_mix);
    dst.attn_q = dev_tensor(src.attn_q);
    dst.attn_k = dev_tensor(src.attn_k);
    dst.attn_v = dev_tensor(src.attn_v);
    dst.attn_output = dev_tensor(src.attn_output);

    if (dst.is_recr) {
      dst.attn_gate = dev_tensor(src.attn_gate);
      dst.ssm_conv1d = dev_f32(src.ssm_conv1d);
      dst.ssm_alpha = dev_tensor(src.ssm_alpha);
      dst.ssm_beta = dev_tensor(src.ssm_beta);
      dst.ssm_a = dev_f32(src.ssm_a);
      dst.ssm_dt_b = dev_f32(src.ssm_dt_b);
      dst.ssm_norm = dev_f32(src.ssm_norm);
    } else {
      dst.indexer_q_norm = dev_f32(src.indexer_q_norm);
      dst.indexer_q_norm_b = dev_f32(src.indexer_q_norm_b);
      dst.indexer_k_norm = dev_f32(src.indexer_k_norm);
      dst.indexer_k_norm_b = dev_f32(src.indexer_k_norm_b);
      dst.indexer_attn_q_b = dev_tensor(src.indexer_attn_q_b);
      dst.indexer_attn_k = dev_tensor(src.indexer_attn_k);
      dst.indexer_proj = dev_tensor(src.indexer_proj);
    }

    if (dst.has_ffn) {
      dst.ffn_norm = dev_f32(src.ffn_norm);
      dst.hc_ffn_read = dev_f32(src.hc_ffn_read);
      dst.hc_ffn_write = dev_f32(src.hc_ffn_write);
      dst.hc_ffn_mix = dev_f32(src.hc_ffn_mix);
      if (!dst.has_moe) {
        dst.ffn_up = dev_tensor(src.ffn_up);
        dst.ffn_down = dev_tensor(src.ffn_down);
      } else {
        dst.hc_moe_read = dev_f32(src.hc_moe_read);
        dst.ffn_pre_exp_norm = dev_f32(src.ffn_pre_exp_norm);
        dst.ffn_gate_inp = dev_tensor(src.ffn_gate_inp);
        dst.exp_probs_b = dev_f32(src.exp_probs_b);
        dst.ffn_latent_down = dev_tensor(src.ffn_latent_down);
        dst.ffn_latent_up = dev_tensor(src.ffn_latent_up);
        dst.ffn_routed_norm = dev_f32(src.ffn_routed_norm);
        dst.ffn_up_exps = dev_tensor(src.ffn_up_exps);
        dst.ffn_down_exps = dev_tensor(src.ffn_down_exps);
        dst.ffn_up_shexp = dev_tensor(src.ffn_up_shexp);
        dst.ffn_down_shexp = dev_tensor(src.ffn_down_shexp);
      }
    }
  }

  if (mtp_weights) {
    const auto& mw = *mtp_weights;
    engine->mtp_embd_aliased_ = alias_mtp_embd;
    engine->mtp_token_embd_ =
        alias_mtp_embd ? engine->token_embd_ : dev_tensor(mw.token_embd);
    engine->mtp_output_ =
        alias_mtp_output ? engine->output_ : dev_tensor(mw.output);
    engine->mtp_enorm_ = dev_f32(mw.enorm);
    engine->mtp_hnorm_ = dev_f32(mw.hnorm);
    engine->mtp_eh_proj_ = dev_tensor(mw.eh_proj);
    engine->mtp_shared_head_norm_ = dev_f32(mw.shared_head_norm);

    auto& ml = engine->mtp_layer_;
    ml.is_recr = false;
    ml.has_ffn = true;
    ml.has_moe = true;
    ml.n_ff = 0;
    ml.n_ff_exp = mw.config.n_ff_exp;
    ml.n_expert_used = mw.config.n_expert_used;
    max_f_exp = std::max(max_f_exp, ml.n_ff_exp);
    max_used = std::max(max_used, ml.n_expert_used);
    if (!IsMxfp4Type(mw.ffn_up_exps.type) ||
        !IsMxfp4Type(mw.ffn_down_exps.type) || (ml.n_ff_exp % 256) != 0 ||
        (cfg.moe_latent_size % 256) != 0 || cfg.relu_clamp <= 0.0F ||
        cfg.relu_clamp > 250.0F) {
      has_non_mxfp4_moe = true;
    }

    ml.attn_norm = dev_f32(mw.attn_norm);
    ml.attn_q = dev_tensor(mw.attn_q);
    ml.attn_k = dev_tensor(mw.attn_k);
    ml.attn_v = dev_tensor(mw.attn_v);
    ml.attn_output = dev_tensor(mw.attn_output);
    ml.indexer_q_norm = dev_f32(mw.indexer_q_norm);
    ml.indexer_q_norm_b = dev_f32(mw.indexer_q_norm_b);
    ml.indexer_k_norm = dev_f32(mw.indexer_k_norm);
    ml.indexer_k_norm_b = dev_f32(mw.indexer_k_norm_b);
    ml.indexer_attn_q_b = dev_tensor(mw.indexer_attn_q_b);
    ml.indexer_attn_k = dev_tensor(mw.indexer_attn_k);
    ml.indexer_proj = dev_tensor(mw.indexer_proj);
    ml.ffn_norm = dev_f32(mw.ffn_norm);
    ml.ffn_pre_exp_norm = dev_f32(mw.ffn_pre_exp_norm);
    ml.ffn_gate_inp = dev_tensor(mw.ffn_gate_inp);
    ml.exp_probs_b = dev_f32(mw.exp_probs_b);
    ml.ffn_latent_down = dev_tensor(mw.ffn_latent_down);
    ml.ffn_latent_up = dev_tensor(mw.ffn_latent_up);
    ml.ffn_routed_norm = dev_f32(mw.ffn_routed_norm);
    ml.ffn_up_exps = dev_tensor(mw.ffn_up_exps);
    ml.ffn_down_exps = dev_tensor(mw.ffn_down_exps);
    ml.ffn_up_shexp = dev_tensor(mw.ffn_up_shexp);
    ml.ffn_down_shexp = dev_tensor(mw.ffn_down_shexp);
  }

  // Allocate bounded scratch buffers for chunk size kMaxChunk.
  constexpr std::size_t C = kMaxChunk;
  const std::size_t embd_dim = cfg.n_embd;
  const std::size_t q_dim = std::size_t{cfg.n_head} * cfg.head_dim_k;
  const std::size_t ih = cfg.indexer_n_head;
  const std::size_t id = cfg.indexer_head_size;
  const std::size_t r = cfg.ssm_householder_count;
  const std::size_t h = cfg.ssm_n_group;
  const std::size_t v_inner = cfg.ssm_d_inner;
  const std::size_t lat = cfg.moe_latent_size;

  auto& sc = engine->scratch_;
  auto& allocs = engine->device_allocs_;
  auto& sb = engine->scratch_bytes_;
  if (!AllocScratch(&sc.ids_d, C, allocs, sb, error) ||
      !AllocScratch(&sc.embd, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.streams, C * cfg.hc_mult * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.cur, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.shortcut, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.attn_proj, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.mqa_out, C * q_dim, allocs, sb, error) ||
      // GDP
      !AllocScratch(&sc.qkv, C * engine->gdp_channels_, allocs, sb, error) ||
      !AllocScratch(&sc.mixed, C * engine->gdp_channels_, allocs, sb, error) ||
      !AllocScratch(&sc.alpha_raw, C * h, allocs, sb, error) ||
      !AllocScratch(&sc.beta_raw, C * h * r, allocs, sb, error) ||
      !AllocScratch(&sc.g_buf, C * h, allocs, sb, error) ||
      !AllocScratch(&sc.beta_buf, C * h * r, allocs, sb, error) ||
      !AllocScratch(&sc.gate_raw, C * v_inner, allocs, sb, error) ||
      !AllocScratch(&sc.gdp_out, C * v_inner, allocs, sb, error) ||
      // MQA + DSA
      !AllocScratch(&sc.q_buf, C * q_dim, allocs, sb, error) ||
      !AllocScratch(&sc.k_buf, C * cfg.head_dim_k, allocs, sb, error) ||
      !AllocScratch(&sc.v_buf, C * cfg.head_dim_v, allocs, sb, error) ||
      !AllocScratch(&sc.idx_q_norm, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.idx_k_norm, C * id, allocs, sb, error) ||
      !AllocScratch(&sc.idx_q, C * ih * id, allocs, sb, error) ||
      !AllocScratch(&sc.idx_k, C * id, allocs, sb, error) ||
      !AllocScratch(&sc.idx_w, C * ih, allocs, sb, error) ||
      !AllocScratch(&sc.scores_buf,
                    (cfg.n_mqa_layers > 0 || engine->has_mtp_)
                        ? kMaxScoreFloats
                        : 0,
                    allocs, sb, error) ||
      !AllocScratch(&sc.topk_buf,
                    (cfg.n_mqa_layers > 0 || engine->has_mtp_)
                        ? C * cfg.indexer_top_k
                        : 0,
                    allocs, sb, error) ||
      !AllocScratch(&sc.mqa_split_o,
                    (cfg.n_mqa_layers > 0 || engine->has_mtp_)
                        ? std::size_t{kMaxMqaSplitTokens} * kMaxMqaSplits *
                              cfg.n_head * cfg.head_dim_k
                        : 0,
                    allocs, sb, error) ||
      !AllocScratch(&sc.mqa_split_m,
                    (cfg.n_mqa_layers > 0 || engine->has_mtp_)
                        ? std::size_t{kMaxMqaSplitTokens} * kMaxMqaSplits *
                              cfg.n_head
                        : 0,
                    allocs, sb, error) ||
      !AllocScratch(&sc.mqa_split_l,
                    (cfg.n_mqa_layers > 0 || engine->has_mtp_)
                        ? std::size_t{kMaxMqaSplitTokens} * kMaxMqaSplits *
                              cfg.n_head
                        : 0,
                    allocs, sb, error) ||
      // FFN / MoE
      !AllocScratch(&sc.ffn_h, C * max_dense_ff, allocs, sb, error) ||
      !AllocScratch(&sc.router_logits,
                    max_used > 0 ? C * cfg.n_expert : 0, allocs, sb, error) ||
      !AllocScratch(&sc.moe_ids, max_used > 0 ? C * max_used : 0, allocs, sb,
                    error) ||
      !AllocScratch(&sc.moe_wts, max_used > 0 ? C * max_used : 0, allocs, sb,
                    error) ||
      !AllocScratch(&sc.moe_offsets,
                    max_used > 0 ? std::size_t{cfg.n_expert} + 1 : 0, allocs,
                    sb, error) ||
      !AllocScratch(&sc.moe_sorted, max_used > 0 ? C * max_used : 0, allocs,
                    sb, error) ||
      !AllocScratch(
          &sc.moe_tiles,
          max_used > 0 ? std::min<std::size_t>(
                             C * max_used, std::size_t{cfg.n_expert} +
                                               (C * max_used) / 64)
                       : 0,
          allocs, sb, error) ||
      !AllocScratch(&sc.latent, max_used > 0 ? C * lat : 0, allocs, sb, error) ||
      !AllocScratch(&sc.latent_f16, max_used > 0 ? C * lat : 0, allocs, sb,
                    error) ||
      !AllocScratch(&sc.expert_h,
                    (has_non_mxfp4_moe ? C : std::min<std::size_t>(C, 7)) *
                        max_used * max_f_exp,
                    allocs, sb, error) ||
      !AllocScratch(&sc.expert_h_f16, C * max_used * max_f_exp, allocs, sb,
                    error) ||
      !AllocScratch(&sc.expert_y, C * max_used * lat, allocs, sb, error) ||
      !AllocScratch(&sc.shared_h, C * max_f_exp, allocs, sb, error) ||
      !AllocScratch(&sc.shared_out, max_used > 0 ? C * embd_dim : 0, allocs,
                    sb, error) ||
      !AllocScratch(&sc.ffn_out, C * embd_dim, allocs, sb, error) ||
      !AllocScratch(&sc.logits_d, cfg.n_vocab, allocs, sb, error)) {
    return nullptr;
  }

  if (engine->has_mtp_) {
    auto& ms = engine->mtp_scratch_;
    const std::size_t conv_floats = engine->gdp_conv_bytes_ / sizeof(float);
    const std::size_t ssm_floats = engine->gdp_ssm_bytes_ / sizeof(float);
    constexpr std::size_t kMaxVerify = kMaxMtpDraftTokens + 1;
    if (!AllocScratch(&ms.verify_conv_snap, kMaxMtpDraftTokens * conv_floats,
                      allocs, sb, error) ||
        !AllocScratch(&ms.verify_ssm_snap, kMaxMtpDraftTokens * ssm_floats,
                      allocs, sb, error) ||
        !AllocScratch(&ms.verify_h, kMaxVerify * embd_dim, allocs, sb, error) ||
        !AllocScratch(&ms.verify_logits_d, kMaxVerify * cfg.n_vocab, allocs,
                      sb, error) ||
        !AllocScratch(&ms.mtp_h_in, C * embd_dim, allocs, sb, error) ||
        !AllocScratch(&ms.mtp_h_out, embd_dim, allocs, sb, error) ||
        !AllocScratch(&ms.mtp_tok_d, 1, allocs, sb, error) ||
        !AllocScratch(&ms.argmax_vals, 64, allocs, sb, error) ||
        !AllocScratch(&ms.argmax_ids, 64, allocs, sb, error) ||
        !AllocScratch(&ms.argmax_out, 1, allocs, sb, error) ||
        !AllocScratch(&ms.top_ids_d, kMtpCandidates, allocs, sb, error) ||
        !AllocScratch(&ms.top_vals_d, kMtpCandidates, allocs, sb, error)) {
      return nullptr;
    }
  }

  const auto decl = DeclareState(cfg, max_context, engine->has_mtp_);
  const auto mode = mem::DemandMapped() ? mem::StateBytes::kPages
                                        : mem::StateBytes::kSize;
  engine->session_bytes_ = decl.Bytes(mode);
  engine->demand_mapped_bytes_ =
      mem::DemandMapped() ? decl.ContextBytes(mem::StateBytes::kPages) : 0;

  return engine;
}

std::unique_ptr<Session> Engine::NewSession(std::string* error) const {
  const auto decl = DeclareState(cfg_, max_context_, has_mtp_);
  auto state = mem::SessionState::Create(decl, error, /*charged=*/true);
  if (!state) {
    return nullptr;
  }
  const auto ids = ComputeStateIds(cfg_, has_mtp_);
  return std::unique_ptr<Session>(
      new Session(std::move(state), ids, cfg_.n_mqa_layers, cfg_.n_vocab,
                  gdp_conv_bytes_, gdp_ssm_bytes_, has_mtp_,
                  mtp_last_h_bytes_));
}

bool Engine::Reset(Session& session, std::string* error) {
  try {
    session.pos_ = 0;
    session.mtp_pos_ = 0;
    session.logits_.clear();
    session.logits_stale_ = false;
    session.valid_ = true;
    void* conv = session.state_->data(session.ids_.gdp_conv);
    void* ssm = session.state_->data(session.ids_.gdp_ssm);
    if (gdp_conv_bytes_ > 0) {
      const hipError_t st = hipMemsetAsync(conv, 0, gdp_conv_bytes_, stream_);
      if (st != hipSuccess) {
        (void)hipGetLastError();
        return SetErr(error, std::string("nemochonk: Reset conv memset: ") +
                                 hipGetErrorString(st));
      }
    }
    if (gdp_ssm_bytes_ > 0) {
      const hipError_t st = hipMemsetAsync(ssm, 0, gdp_ssm_bytes_, stream_);
      if (st != hipSuccess) {
        (void)hipGetLastError();
        return SetErr(error, std::string("nemochonk: Reset ssm memset: ") +
                                 hipGetErrorString(st));
      }
    }
    if (has_mtp_ && mtp_last_h_bytes_ > 0) {
      void* last_h = session.state_->data(session.ids_.mtp_last_h);
      const hipError_t st =
          hipMemsetAsync(last_h, 0, mtp_last_h_bytes_, stream_);
      if (st != hipSuccess) {
        (void)hipGetLastError();
        return SetErr(error, std::string("nemochonk: Reset last_h memset: ") +
                                 hipGetErrorString(st));
      }
    }
    return Synchronize(error);
  } catch (const std::exception& e) {
    session.valid_ = false;
    return SetErr(error, e.what());
  }
}

bool Engine::Synchronize(std::string* error) {
  const hipError_t st = hipStreamSynchronize(stream_);
  if (st != hipSuccess) {
    (void)hipGetLastError();
    return SetErr(error, std::string("nemochonk: hipStreamSynchronize failed: ") +
                             hipGetErrorString(st));
  }
  return true;
}

bool Engine::Forward(Session& session, std::span<const std::int32_t> tokens,
                     bool need_logits, std::string* error,
                     std::span<const ImageEmbeddingSpan> image_spans) {
  if (!session.valid_) {
    return SetErr(error, "nemochonk: session state is invalid");
  }
  if (tokens.empty()) {
    return true;
  }
  if (session.pos_ + tokens.size() > max_context_) {
    return SetErr(error, "nemochonk: prompt exceeds configured context (" +
                             std::to_string(session.pos_ + tokens.size()) +
                             " > " + std::to_string(max_context_) + ")");
  }
  for (std::size_t off = 0; off < tokens.size(); off += kMaxChunk) {
    if (session.cancel_check_ && session.cancel_check_()) {
      return SetErr(error, "nemochonk: execution cancelled");
    }
    const std::size_t n = std::min<std::size_t>(kMaxChunk, tokens.size() - off);
    const bool last_chunk = (off + n == tokens.size());
    if (!ForwardChunk(session, tokens.subspan(off, n),
                      need_logits && last_chunk, error, image_spans)) {
      session.valid_ = false;
      session.logits_.clear();
      return false;
    }
  }
  return Synchronize(error);
}

bool Engine::Decode(Session& session, std::int32_t token, std::string* error) {
  const std::int32_t one[1] = {token};
  return Forward(session, one, /*need_logits=*/true, error);
}

void Engine::RunMqaBlock(const DeviceLayer& l, void* k_cache, void* v_cache,
                         void* idx_k_cache, std::size_t pos0, int t_count) {
  const int n_embd = static_cast<int>(cfg_.n_embd);
  const int n_head = static_cast<int>(cfg_.n_head);
  const int dk = static_cast<int>(cfg_.head_dim_k);
  const int dv = static_cast<int>(cfg_.head_dim_v);
  const int q_dim = n_head * dk;
  const int ih = static_cast<int>(cfg_.indexer_n_head);
  const int id = static_cast<int>(cfg_.indexer_head_size);
  const int top_k = static_cast<int>(cfg_.indexer_top_k);
  const std::size_t pos_end = pos0 + static_cast<std::size_t>(t_count);

  hip::Gemm(stream_, l.attn_q.type, l.attn_q.ptr, q_dim, n_embd, scratch_.cur,
            n_embd, scratch_.q_buf, q_dim, t_count);
  hip::Gemm(stream_, l.attn_k.type, l.attn_k.ptr, dk, n_embd, scratch_.cur,
            n_embd, scratch_.k_buf, dk, t_count);
  hip::Gemm(stream_, l.attn_v.type, l.attn_v.ptr, dv, n_embd, scratch_.cur,
            n_embd, scratch_.v_buf, dv, t_count);

  hip::StoreF16Rows(stream_, scratch_.k_buf, k_cache, pos0, t_count, dk);
  hip::StoreF16Rows(stream_, scratch_.v_buf, v_cache, pos0, t_count, dv);

  hip::Gemm(stream_, l.indexer_attn_k.type, l.indexer_attn_k.ptr, id, n_embd,
            scratch_.cur, n_embd, scratch_.idx_k, id, t_count);
  hip::LayerNorm(stream_, scratch_.idx_k, id, l.indexer_k_norm,
                 l.indexer_k_norm_b, scratch_.idx_k_norm, id, id, t_count,
                 cfg_.norm_eps);
  hip::StoreF16Rows(stream_, scratch_.idx_k_norm, idx_k_cache, pos0, t_count,
                    id);

  int first_sparse_t = t_count;
  if (pos_end > static_cast<std::size_t>(top_k)) {
    first_sparse_t =
        pos0 >= static_cast<std::size_t>(top_k) ? 0
                                               : static_cast<int>(top_k - pos0);
  }
  if (first_sparse_t < t_count) {
    const int n_sparse = t_count - first_sparse_t;
    hip::LayerNorm(
        stream_,
        scratch_.cur + static_cast<std::size_t>(first_sparse_t) * n_embd,
        n_embd, l.indexer_q_norm, l.indexer_q_norm_b, scratch_.idx_q_norm,
        n_embd, n_embd, n_sparse, cfg_.norm_eps);
    hip::Gemm(stream_, l.indexer_attn_q_b.type, l.indexer_attn_q_b.ptr, ih * id,
              n_embd, scratch_.idx_q_norm, n_embd,
              scratch_.idx_q +
                  static_cast<std::size_t>(first_sparse_t) * ih * id,
              ih * id, n_sparse);
    hip::Gemm(stream_, l.indexer_proj.type, l.indexer_proj.ptr, ih, n_embd,
              scratch_.cur + static_cast<std::size_t>(first_sparse_t) * n_embd,
              n_embd,
              scratch_.idx_w + static_cast<std::size_t>(first_sparse_t) * ih,
              ih, n_sparse);

    const std::size_t seq_stride = pos_end;
    int max_sub =
        std::max<int>(1, static_cast<int>(kMaxScoreFloats / seq_stride));
    if (max_sub >= 32) {
      max_sub &= ~31;
    }
    for (int sub = first_sparse_t; sub < t_count; sub += max_sub) {
      const int sub_end = std::min(t_count, sub + max_sub);
      hip::LightningIndexerScore(stream_, scratch_.idx_q, scratch_.idx_w,
                                 idx_k_cache, scratch_.scores_buf, pos0, sub,
                                 sub_end, seq_stride, ih, id);
      hip::TopKIndices(stream_, scratch_.scores_buf,
                       scratch_.topk_buf +
                           static_cast<std::size_t>(sub - first_sparse_t) *
                               top_k,
                       pos0, sub, sub_end, seq_stride, top_k);
    }
  }

  hip::MqaAttention(stream_, scratch_.q_buf, k_cache, v_cache,
                    scratch_.topk_buf, scratch_.mqa_out, pos0, first_sparse_t,
                    t_count, n_head, dk, top_k, scratch_.mqa_split_o,
                    scratch_.mqa_split_m, scratch_.mqa_split_l,
                    t_count <= kMaxMqaSplitTokens ? kMaxMqaSplits : 0);
  hip::Gemm(stream_, l.attn_output.type, l.attn_output.ptr, n_embd, q_dim,
            scratch_.mqa_out, q_dim, scratch_.attn_proj, n_embd, t_count);
}

void Engine::RunMoeBlock(const DeviceLayer& l, int t_count) {
  const int n_embd = static_cast<int>(cfg_.n_embd);
  const std::size_t n_elems = static_cast<std::size_t>(t_count) * cfg_.n_embd;
  const int n_exp = static_cast<int>(cfg_.n_expert);
  const int n_used = static_cast<int>(l.n_expert_used);
  const int lat = static_cast<int>(cfg_.moe_latent_size);
  const int f_exp = static_cast<int>(l.n_ff_exp);

  hip::Gemm(stream_, l.ffn_gate_inp.type, l.ffn_gate_inp.ptr, n_exp, n_embd,
            scratch_.shortcut, n_embd, scratch_.router_logits, n_exp, t_count);
  hip::RouterTopK(stream_, scratch_.router_logits, l.exp_probs_b,
                  scratch_.moe_ids, scratch_.moe_wts, t_count, n_exp, n_used,
                  cfg_.expert_weights_scale, cfg_.expert_weights_norm,
                  cfg_.router_bias_on_logits);
  hip::Gemm(stream_, l.ffn_latent_down.type, l.ffn_latent_down.ptr, lat, n_embd,
            scratch_.shortcut, n_embd, scratch_.latent, lat, t_count);

  if (t_count == 1) {
    hip::MoeGemmSingle(stream_, l.ffn_up_exps.type, l.ffn_up_exps.ptr, f_exp,
                       lat, scratch_.latent, lat, true, scratch_.moe_ids,
                       scratch_.expert_h, f_exp, n_used, cfg_.relu_clamp);
    hip::MoeGemmSingle(stream_, l.ffn_down_exps.type, l.ffn_down_exps.ptr, lat,
                       f_exp, scratch_.expert_h, f_exp, false, scratch_.moe_ids,
                       scratch_.expert_y, lat, n_used);
  } else if (t_count < 8 && l.ffn_up_exps.type == hip::kTMXFP4 &&
             l.ffn_down_exps.type == hip::kTMXFP4 && (f_exp % 256 == 0) &&
             (lat % 256 == 0)) {
    hip::MoeRoute(stream_, scratch_.moe_ids, t_count * n_used, n_exp,
                  scratch_.moe_offsets, scratch_.moe_sorted);
    const int max_tiles = std::min(t_count * n_used, n_exp);
    hip::MoeTilePlan(stream_, scratch_.moe_offsets, n_exp, 8,
                     scratch_.moe_tiles, max_tiles);
    hip::MoeGemmCompact(stream_, l.ffn_up_exps.type, l.ffn_up_exps.ptr, f_exp,
                        lat, scratch_.latent, lat, n_used, scratch_.moe_sorted,
                        scratch_.moe_offsets, scratch_.moe_tiles, max_tiles,
                        scratch_.expert_h, f_exp, cfg_.relu_clamp);
    hip::MoeGemmCompact(stream_, l.ffn_down_exps.type, l.ffn_down_exps.ptr, lat,
                        f_exp, scratch_.expert_h, f_exp, 0, scratch_.moe_sorted,
                        scratch_.moe_offsets, scratch_.moe_tiles, max_tiles,
                        scratch_.expert_y, lat);
  } else if (t_count >= 8 && l.ffn_up_exps.type == hip::kTMXFP4 &&
             l.ffn_down_exps.type == hip::kTMXFP4 && (f_exp % 256 == 0) &&
             (lat % 256 == 0) && cfg_.relu_clamp > 0.0F &&
             cfg_.relu_clamp <= 250.0F) {
    hip::MoeRoute(stream_, scratch_.moe_ids, t_count * n_used, n_exp,
                  scratch_.moe_offsets, scratch_.moe_sorted);
    const int max_tiles =
        std::min(t_count * n_used, n_exp + (t_count * n_used) / 64);
    hip::MoeTilePlan(stream_, scratch_.moe_offsets, n_exp, 64,
                     scratch_.moe_tiles, max_tiles);
    hip::FloatToF16(stream_, scratch_.latent, scratch_.latent_f16,
                    static_cast<std::size_t>(t_count) * lat);
    hip::WmmaMoeUpReluSqrF16(stream_, l.ffn_up_exps.ptr, f_exp, lat,
                             scratch_.latent_f16, n_used, scratch_.moe_sorted,
                             scratch_.moe_offsets, scratch_.moe_tiles,
                             max_tiles, cfg_.relu_clamp, scratch_.expert_h_f16);
    hip::WmmaMoeDownF32(stream_, l.ffn_down_exps.ptr, lat, f_exp,
                        scratch_.expert_h_f16, scratch_.moe_sorted,
                        scratch_.moe_offsets, scratch_.moe_tiles, max_tiles,
                        scratch_.expert_y);
  } else {
    hip::MoeRoute(stream_, scratch_.moe_ids, t_count * n_used, n_exp,
                  scratch_.moe_offsets, scratch_.moe_sorted);
    hip::MoeGemmGrouped(stream_, l.ffn_up_exps.type, l.ffn_up_exps.ptr, f_exp,
                        lat, n_exp, scratch_.latent, lat, n_used,
                        scratch_.moe_sorted, scratch_.moe_offsets,
                        scratch_.expert_h, f_exp);
    hip::ClampedReluSqr(stream_, scratch_.expert_h,
                        static_cast<std::size_t>(t_count) * n_used * f_exp,
                        cfg_.relu_clamp);
    hip::MoeGemmGrouped(stream_, l.ffn_down_exps.type, l.ffn_down_exps.ptr, lat,
                        f_exp, n_exp, scratch_.expert_h, f_exp, 0,
                        scratch_.moe_sorted, scratch_.moe_offsets,
                        scratch_.expert_y, lat);
  }

  hip::MoeCombine(stream_, scratch_.expert_y, scratch_.moe_wts, scratch_.latent,
                  lat, t_count, n_used);
  hip::RmsNorm(stream_, scratch_.latent, lat, l.ffn_routed_norm,
               scratch_.latent, lat, lat, t_count, cfg_.rms_eps);
  hip::Gemm(stream_, l.ffn_latent_up.type, l.ffn_latent_up.ptr, n_embd, lat,
            scratch_.latent, lat, scratch_.ffn_out, n_embd, t_count);

  hip::Gemm(stream_, l.ffn_up_shexp.type, l.ffn_up_shexp.ptr, f_exp, n_embd,
            scratch_.cur, n_embd, scratch_.shared_h, f_exp, t_count);
  hip::ClampedReluSqr(stream_, scratch_.shared_h,
                      static_cast<std::size_t>(t_count) * f_exp,
                      cfg_.relu_clamp);
  hip::Gemm(stream_, l.ffn_down_shexp.type, l.ffn_down_shexp.ptr, n_embd, f_exp,
            scratch_.shared_h, f_exp, scratch_.shared_out, n_embd, t_count);
  hip::Add(stream_, scratch_.shared_out, scratch_.ffn_out, scratch_.ffn_out,
           n_elems);
}

static void SpliceImageSpans(hipStream_t stream, float* embd_dst,
                             std::size_t seq_start, int count, int n_embd,
                             std::span<const ImageEmbeddingSpan> image_spans) {
  if (image_spans.empty() || count <= 0) {
    return;
  }
  const std::size_t seq_end = seq_start + static_cast<std::size_t>(count);
  for (const auto& span : image_spans) {
    const std::size_t span_end = span.offset + span.count;
    const std::size_t ov_start = std::max(seq_start, span.offset);
    const std::size_t ov_end = std::min(seq_end, span_end);
    if (ov_start >= ov_end || span.device_embd == nullptr) {
      continue;
    }
    const std::size_t dst_row = ov_start - seq_start;
    const std::size_t src_row = ov_start - span.offset;
    const std::size_t rows = ov_end - ov_start;
    CheckHip(hipMemcpyAsync(embd_dst + dst_row * n_embd,
                            span.device_embd + src_row * n_embd,
                            rows * n_embd * sizeof(float),
                            hipMemcpyDeviceToDevice, stream),
             "image embd D2D");
  }
}

bool Engine::ForwardMtpBlock(Session& session, const int* token_ids_d,
                             const float* h_in_d, std::size_t mtp_pos0,
                             int t_count, float* h_out_d, bool need_logits,
                             float* logits_d_out, std::string* error,
                             const float* embd_override_d,
                             std::span<const ImageEmbeddingSpan> image_spans,
                             std::size_t splice_seq_start) {
  try {
    if (t_count <= 0) {
      return true;
    }
    const int n_embd = static_cast<int>(cfg_.n_embd);
    const std::size_t n_elems =
        static_cast<std::size_t>(t_count) * cfg_.n_embd;

    float* eh_buf = scratch_.streams;
    float* mtp_x = scratch_.streams + std::size_t{2} * kMaxChunk * cfg_.n_embd;

    const float* embd_ptr = embd_override_d;
    if (embd_ptr == nullptr) {
      hip::EmbedRows(stream_, mtp_token_embd_.type, mtp_token_embd_.ptr, n_embd,
                     token_ids_d, t_count, scratch_.embd, n_embd);
      SpliceImageSpans(stream_, scratch_.embd, splice_seq_start, t_count,
                       n_embd, image_spans);
      embd_ptr = scratch_.embd;
    }
    hip::RmsNorm(stream_, embd_ptr, n_embd, mtp_enorm_, eh_buf, 2 * n_embd,
                 n_embd, t_count, cfg_.rms_eps);
    hip::RmsNorm(stream_, h_in_d, n_embd, mtp_hnorm_, eh_buf + n_embd,
                 2 * n_embd, n_embd, t_count, cfg_.rms_eps);
    hip::Gemm(stream_, mtp_eh_proj_.type, mtp_eh_proj_.ptr, n_embd, 2 * n_embd,
              eh_buf, 2 * n_embd, mtp_x, n_embd, t_count);

    hip::RmsNorm(stream_, mtp_x, n_embd, mtp_layer_.attn_norm, scratch_.cur,
                 n_embd, n_embd, t_count, cfg_.rms_eps);
    if (mtp_layer_.ffn_pre_exp_norm != nullptr) {
      hip::RmsNorm(stream_, mtp_x, n_embd, mtp_layer_.ffn_pre_exp_norm,
                   scratch_.shortcut, n_embd, n_embd, t_count, cfg_.rms_eps);
    }

    void* k_cache = session.state_->data(session.ids_.mtp_key);
    void* v_cache = session.state_->data(session.ids_.mtp_value);
    void* idx_k_cache = session.state_->data(session.ids_.mtp_idx_key);
    RunMqaBlock(mtp_layer_, k_cache, v_cache, idx_k_cache, mtp_pos0, t_count);

    float* mtp_res = scratch_.streams;
    hip::Add(stream_, mtp_x, scratch_.attn_proj, mtp_res, n_elems);

    hip::RmsNorm(stream_, mtp_res, n_embd, mtp_layer_.ffn_norm, scratch_.cur,
                 n_embd, n_embd, t_count, cfg_.rms_eps);
    if (mtp_layer_.ffn_pre_exp_norm == nullptr) {
      hip::Copy(stream_, scratch_.cur, scratch_.shortcut, n_elems);
    }
    RunMoeBlock(mtp_layer_, t_count);
    hip::Add(stream_, mtp_res, scratch_.ffn_out, mtp_res, n_elems);

    if (h_out_d != nullptr || need_logits) {
      float* h_dst = h_out_d != nullptr ? h_out_d : scratch_.cur;
      hip::RmsNorm(stream_, mtp_res, n_embd, mtp_shared_head_norm_, h_dst,
                   n_embd, n_embd, t_count, cfg_.rms_eps);
      if (need_logits) {
        hip::Gemm(stream_, mtp_output_.type, mtp_output_.ptr,
                  static_cast<int>(cfg_.n_vocab), n_embd,
                  h_dst + static_cast<std::size_t>(t_count - 1) * n_embd,
                  n_embd, logits_d_out, static_cast<int>(cfg_.n_vocab), 1);
      }
    }
    return true;
  } catch (const std::exception& e) {
    return SetErr(error, e.what());
  }
}

bool Engine::ForwardChunk(Session& session,
                          std::span<const std::int32_t> chunk, bool need_logits,
                          std::string* error,
                          std::span<const ImageEmbeddingSpan> image_spans,
                          bool verify_mode, float* verify_logits_out) {
  try {
    const int t_count = static_cast<int>(chunk.size());
    const std::size_t pos0 = session.pos_;
    const std::size_t pos_end = pos0 + static_cast<std::size_t>(t_count);

    for (const auto tok : chunk) {
      if (tok < 0 || static_cast<std::uint32_t>(tok) >= cfg_.n_vocab) {
        return SetErr(error, "nemochonk: token id out of vocabulary range: " +
                                 std::to_string(tok));
      }
    }

    if (session.hooks_ != nullptr && cfg_.n_mqa_layers > 0) {
      session.hooks_->BeforeWrite(/*draft=*/false,
                                  static_cast<std::uint32_t>(pos0),
                                  static_cast<std::uint32_t>(pos_end));
    }
    session.PrepareWrite(pos0, pos_end, pos0, error);

    CheckHip(hipMemcpyAsync(scratch_.ids_d, chunk.data(),
                            chunk.size() * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "ids memcpy");

    const int n_embd = static_cast<int>(cfg_.n_embd);
    const std::size_t n_elems = static_cast<std::size_t>(t_count) * cfg_.n_embd;

    hip::EmbedRows(stream_, token_embd_.type, token_embd_.ptr, n_embd,
                   scratch_.ids_d, t_count, scratch_.embd, n_embd);
    SpliceImageSpans(stream_, scratch_.embd, pos0, t_count, n_embd,
                     image_spans);
    hip::WideResInit(stream_, scratch_.embd, scratch_.streams, n_elems);

    for (std::uint32_t il = 0; il < cfg_.n_layer; ++il) {
      const auto& l = layers_[il];

      if (l.has_moe) {
        // MoE shortcut MUST read streams before attention's WideResWrite.
        hip::WideResReadRmsNormDual(stream_, scratch_.streams, l.hc_attn_read,
                                    l.attn_norm, scratch_.cur, l.hc_moe_read,
                                    l.ffn_pre_exp_norm, scratch_.shortcut,
                                    t_count, n_embd, cfg_.rms_eps);
      } else {
        hip::WideResReadRmsNorm(stream_, scratch_.streams, l.hc_attn_read,
                                l.attn_norm, scratch_.cur, t_count, n_embd,
                                cfg_.rms_eps);
      }

      if (l.is_recr) {
        const int gdp_idx = cfg_.gdp_slot[il];
        const int h = static_cast<int>(cfg_.ssm_n_group);
        const int d = static_cast<int>(cfg_.ssm_d_state);
        const int v_inner = static_cast<int>(cfg_.ssm_d_inner);
        const int v_head = v_inner / h;
        const int r = static_cast<int>(cfg_.ssm_householder_count);
        const int ch = static_cast<int>(gdp_channels_);

        float* conv_state =
            session.state_->data<float>(session.ids_.gdp_conv) +
            static_cast<std::size_t>(gdp_idx) * gdp_conv_layer_floats_;
        float* ssm_state =
            session.state_->data<float>(session.ids_.gdp_ssm) +
            static_cast<std::size_t>(gdp_idx) * gdp_ssm_layer_floats_;

        hip::Gemm(stream_, l.attn_q.type, l.attn_q.ptr, h * d, n_embd,
                  scratch_.cur, n_embd, scratch_.qkv, ch, t_count);
        hip::Gemm(stream_, l.attn_k.type, l.attn_k.ptr, h * d * r, n_embd,
                  scratch_.cur, n_embd, scratch_.qkv + h * d, ch, t_count);
        hip::Gemm(stream_, l.attn_v.type, l.attn_v.ptr, v_inner * r, n_embd,
                  scratch_.cur, n_embd, scratch_.qkv + h * d * (1 + r), ch,
                  t_count);

        hip::CausalConv1dSilu(stream_, scratch_.qkv, conv_state, l.ssm_conv1d,
                              scratch_.mixed, t_count, ch);
        if (verify_mode) {
          hip::ConvStateUpdateSnap(
              stream_, scratch_.qkv, conv_state,
              mtp_scratch_.verify_conv_snap +
                  static_cast<std::size_t>(gdp_idx) * gdp_conv_layer_floats_,
              gdp_conv_bytes_ / sizeof(float), t_count, ch);
        } else {
          hip::ConvStateUpdate(stream_, scratch_.qkv, conv_state, t_count, ch);
        }

        hip::Gemm(stream_, l.ssm_alpha.type, l.ssm_alpha.ptr, h, n_embd,
                  scratch_.cur, n_embd, scratch_.alpha_raw, h, t_count);
        hip::Gemm(stream_, l.ssm_beta.type, l.ssm_beta.ptr, h * r, n_embd,
                  scratch_.cur, n_embd, scratch_.beta_raw, h * r, t_count);
        hip::Gemm(stream_, l.attn_gate.type, l.attn_gate.ptr, v_inner, n_embd,
                  scratch_.cur, n_embd, scratch_.gate_raw, v_inner, t_count);

        hip::GdpGates(stream_, scratch_.alpha_raw, l.ssm_dt_b, l.ssm_a,
                      scratch_.beta_raw, scratch_.g_buf, scratch_.beta_buf,
                      t_count, h, r, cfg_.ssm_decay_min);
        if (verify_mode) {
          hip::GdpRecurrenceSnap(
              stream_, scratch_.mixed, scratch_.g_buf, scratch_.beta_buf,
              ssm_state,
              mtp_scratch_.verify_ssm_snap +
                  static_cast<std::size_t>(gdp_idx) * gdp_ssm_layer_floats_,
              gdp_ssm_bytes_ / sizeof(float), scratch_.gdp_out, t_count, h, d,
              v_head, r);
        } else {
          hip::GdpRecurrence(stream_, scratch_.mixed, scratch_.g_buf,
                             scratch_.beta_buf, ssm_state, scratch_.gdp_out,
                             t_count, h, d, v_head, r);
        }
        hip::GdpOutputGateNorm(stream_, scratch_.gdp_out, scratch_.gate_raw,
                               l.ssm_norm, t_count, h, v_head, cfg_.rms_eps);
        hip::Gemm(stream_, l.attn_output.type, l.attn_output.ptr, n_embd,
                  v_inner, scratch_.gdp_out, v_inner, scratch_.attn_proj,
                  n_embd, t_count);
      } else {
        const int mqa_idx = cfg_.mqa_slot[il];
        void* k_cache = session.state_->data(session.ids_.MqaKey(mqa_idx));
        void* v_cache = session.state_->data(session.ids_.MqaValue(mqa_idx));
        void* idx_k_cache =
            session.state_->data(session.ids_.MqaIdxKey(mqa_idx));
        RunMqaBlock(l, k_cache, v_cache, idx_k_cache, pos0, t_count);
      }

      hip::WideResWrite(stream_, scratch_.streams, l.hc_attn_mix,
                        l.hc_attn_write, scratch_.attn_proj, n_elems);

      if (!l.has_ffn) {
        continue;
      }

      hip::WideResReadRmsNorm(stream_, scratch_.streams, l.hc_ffn_read,
                              l.ffn_norm, scratch_.cur, t_count, n_embd,
                              cfg_.rms_eps);
      if (!l.has_moe) {
        const int nf = static_cast<int>(l.n_ff);
        hip::Gemm(stream_, l.ffn_up.type, l.ffn_up.ptr, nf, n_embd,
                  scratch_.cur, n_embd, scratch_.ffn_h, nf, t_count);
        hip::ClampedReluSqr(stream_, scratch_.ffn_h,
                            static_cast<std::size_t>(t_count) * nf,
                            cfg_.relu_clamp);
        hip::Gemm(stream_, l.ffn_down.type, l.ffn_down.ptr, n_embd, nf,
                  scratch_.ffn_h, nf, scratch_.ffn_out, n_embd, t_count);
      } else {
        RunMoeBlock(l, t_count);
      }

      hip::WideResWrite(stream_, scratch_.streams, l.hc_ffn_mix,
                        l.hc_ffn_write, scratch_.ffn_out, n_elems);
    }

    session.pos_ = pos_end;
    if (verify_mode) {
      hip::WideResReadRmsNorm(stream_, scratch_.streams, hc_head_read_,
                              output_norm_, scratch_.cur, t_count, n_embd,
                              cfg_.rms_eps);
      CheckHip(hipMemcpyAsync(mtp_scratch_.verify_h, scratch_.cur,
                              n_elems * sizeof(float), hipMemcpyDeviceToDevice,
                              stream_),
               "verify_h D2D");
      hip::Gemm(stream_, output_.type, output_.ptr,
                static_cast<int>(cfg_.n_vocab), n_embd, scratch_.cur, n_embd,
                mtp_scratch_.verify_logits_d, static_cast<int>(cfg_.n_vocab),
                t_count);
      CheckHip(hipMemcpyAsync(
                   verify_logits_out, mtp_scratch_.verify_logits_d,
                   static_cast<std::size_t>(t_count) * cfg_.n_vocab *
                       sizeof(float),
                   hipMemcpyDeviceToHost, stream_),
               "verify logits D2H");
      return true;
    }

    const bool need_h = need_logits || has_mtp_;
    if (need_h) {
      hip::WideResReadRmsNorm(stream_, scratch_.streams, hc_head_read_,
                              output_norm_, scratch_.cur, t_count, n_embd,
                              cfg_.rms_eps);
    }

    if (need_logits) {
      hip::Gemm(stream_, output_.type, output_.ptr,
                static_cast<int>(cfg_.n_vocab), n_embd,
                scratch_.cur + static_cast<std::size_t>(t_count - 1) * n_embd,
                n_embd, scratch_.logits_d, static_cast<int>(cfg_.n_vocab), 1);
      session.logits_.resize(cfg_.n_vocab);
      CheckHip(hipMemcpyAsync(
                   session.logits_.data(), scratch_.logits_d,
                   static_cast<std::size_t>(cfg_.n_vocab) * sizeof(float),
                   hipMemcpyDeviceToHost, stream_),
               "logits D2H");
      session.logits_stale_ = false;
    } else {
      session.logits_.clear();
      session.logits_stale_ = true;
    }

    if (has_mtp_) {
      float* last_h_ptr = session.state_->data<float>(session.ids_.mtp_last_h);
      if (pos0 == 0) {
        CheckHip(hipMemcpyAsync(
                     last_h_ptr,
                     scratch_.cur +
                         static_cast<std::size_t>(t_count - 1) * n_embd,
                     mtp_last_h_bytes_, hipMemcpyDeviceToDevice, stream_),
                 "mtp last_h D2D");
        if (t_count >= 2) {
          if (session.hooks_ != nullptr) {
            session.hooks_->BeforeWrite(
                /*draft=*/true, 0, static_cast<std::uint32_t>(t_count - 1));
          }
          session.PrepareWriteMtp(0, static_cast<std::size_t>(t_count - 1), 0,
                                  error);
          if (!ForwardMtpBlock(
                  session, scratch_.ids_d + 1, scratch_.cur, 0, t_count - 1,
                  nullptr, false, nullptr, error,
                  mtp_embd_aliased_ ? (scratch_.embd + n_embd) : nullptr,
                  image_spans, 1)) {
            return false;
          }
        }
      } else {
        const std::size_t prev_mtp_pos = pos0 - 1;
        CheckHip(hipMemcpyAsync(mtp_scratch_.mtp_h_in, last_h_ptr,
                                mtp_last_h_bytes_, hipMemcpyDeviceToDevice,
                                stream_),
                 "mtp prev_h D2D");
        if (t_count > 1) {
          CheckHip(hipMemcpyAsync(
                       mtp_scratch_.mtp_h_in + n_embd, scratch_.cur,
                       static_cast<std::size_t>(t_count - 1) * n_embd *
                           sizeof(float),
                       hipMemcpyDeviceToDevice, stream_),
                   "mtp mid_h D2D");
        }
        CheckHip(hipMemcpyAsync(
                     last_h_ptr,
                     scratch_.cur +
                         static_cast<std::size_t>(t_count - 1) * n_embd,
                     mtp_last_h_bytes_, hipMemcpyDeviceToDevice, stream_),
                 "mtp last_h D2D");
        if (session.hooks_ != nullptr) {
          session.hooks_->BeforeWrite(
              /*draft=*/true, static_cast<std::uint32_t>(prev_mtp_pos),
              static_cast<std::uint32_t>(prev_mtp_pos + t_count));
        }
        session.PrepareWriteMtp(prev_mtp_pos, prev_mtp_pos + t_count,
                                prev_mtp_pos, error);
        if (!ForwardMtpBlock(session, scratch_.ids_d, mtp_scratch_.mtp_h_in,
                             prev_mtp_pos, t_count, nullptr, false, nullptr,
                             error, mtp_embd_aliased_ ? scratch_.embd : nullptr,
                             image_spans, pos0)) {
          return false;
        }
      }
      session.mtp_pos_ = pos_end - 1;
    }

    return true;
  } catch (const std::exception& e) {
    return SetErr(error, e.what());
  }
}

bool Engine::DecodeSpeculative(Session& session, std::size_t max_tokens,
                               std::uint32_t max_draft_tokens,
                               sampling::SamplerState& sampler,
                               bool stop_at_eos, SpeculativeResult* out,
                               std::string* error) {
  try {
    *out = {};
    if (!session.valid_) {
      return SetErr(error, "nemochonk: session state is invalid");
    }
    if (max_tokens == 0) {
      return SetErr(error,
                    "nemochonk: DecodeSpeculative max_tokens must be > 0");
    }
    if (!session.has_logits()) {
      return SetErr(error, "nemochonk: session has no valid logits");
    }
    const std::size_t pos0 = session.pos_;
    if (pos0 >= max_context_) {
      out->stop = true;
      return true;
    }

    const auto anchor = static_cast<std::int32_t>(sampler.Sample(session.logits_));
    auto anchor_logprobs = sampling::CollectLogprobs(
        session.logits_, anchor, sampler.config().logprobs);
    if (stop_at_eos && tokenizer_->IsStop(anchor)) {
      out->terminal_logprobs = std::move(anchor_logprobs);
      out->stop = true;
      return true;
    }
    if (anchor_logprobs) {
      out->logprobs.push_back(std::move(*anchor_logprobs));
    }
    sampler.Accept(static_cast<sampling::TokenId>(anchor));

    const std::size_t room = max_context_ - pos0;
    const std::size_t budget = std::min(max_tokens, room);
    if (!has_mtp_ || pos0 == 0 || budget <= 1 || max_draft_tokens == 0) {
      if (!Decode(session, anchor, error)) {
        return false;
      }
      out->tokens.push_back(anchor);
      return true;
    }

    const std::size_t max_drafts = std::min<std::size_t>(
        {max_draft_tokens, kMaxMtpDraftTokens, budget - 1});

    const bool sampled = sampler.config().uses_random_sampling();
    const bool gpu_argmax =
        !sampled && !sampler.config().penalties_enabled() &&
        !sampler.HasConstraint() && !sampler.ForcedToken().has_value() &&
        sampler.config().reasoning_budget == nullptr;
    std::uint64_t draft_rng =
        sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
    auto draft_sampler = sampler.WithoutConstraint();

    std::vector<std::int32_t> chain{anchor};
    chain.reserve(1 + max_drafts);
    std::vector<MtpProposal> proposals;
    proposals.reserve(max_drafts);

    const std::size_t mtp_base = session.mtp_pos_;
    if (session.hooks_ != nullptr) {
      session.hooks_->BeforeWrite(
          /*draft=*/true, static_cast<std::uint32_t>(mtp_base),
          static_cast<std::uint32_t>(mtp_base + max_drafts));
    }
    session.PrepareWriteMtp(mtp_base, mtp_base + max_drafts, mtp_base, error);
    float* last_h_ptr = session.state_->data<float>(session.ids_.mtp_last_h);

    for (std::size_t d = 0; d < max_drafts; ++d) {
      if (session.cancel_check_ && session.cancel_check_()) {
        session.valid_ = false;
        return SetErr(error, "nemochonk: execution cancelled");
      }
      const std::int32_t last_tok = chain.back();
      CheckHip(hipMemcpyAsync(mtp_scratch_.mtp_tok_d, &last_tok, sizeof(int),
                              hipMemcpyHostToDevice, stream_),
               "mtp token H2D");
      const float* h_in = (d == 0) ? last_h_ptr : mtp_scratch_.mtp_h_in;
      const bool need_more_h = (d + 1 < max_drafts);
      if (!ForwardMtpBlock(
              session, mtp_scratch_.mtp_tok_d, h_in, mtp_base + d, 1,
              need_more_h ? mtp_scratch_.mtp_h_out : nullptr,
              /*need_logits=*/true, mtp_scratch_.verify_logits_d, error)) {
        session.valid_ = false;
        return false;
      }
      if (need_more_h) {
        CheckHip(hipMemcpyAsync(mtp_scratch_.mtp_h_in, mtp_scratch_.mtp_h_out,
                                mtp_last_h_bytes_, hipMemcpyDeviceToDevice,
                                stream_),
                 "mtp chain h D2D");
      }

      std::int32_t draft_tok = 0;
      if (gpu_argmax) {
        hip::Argmax(stream_, mtp_scratch_.verify_logits_d,
                    static_cast<int>(cfg_.n_vocab), mtp_scratch_.argmax_vals,
                    mtp_scratch_.argmax_ids, mtp_scratch_.argmax_out);
        CheckHip(hipMemcpyAsync(&draft_tok, mtp_scratch_.argmax_out,
                                sizeof(int), hipMemcpyDeviceToHost, stream_),
                 "mtp argmax D2H");
        if (!Synchronize(error)) {
          session.valid_ = false;
          return false;
        }
      } else if (sampled && cfg_.n_vocab >= kMtpCandidates) {
        hip::TopKCandidates(stream_, mtp_scratch_.verify_logits_d,
                            static_cast<int>(cfg_.n_vocab),
                            static_cast<int>(kMtpCandidates),
                            mtp_scratch_.top_ids_d, mtp_scratch_.top_vals_d);
        std::array<int, kMtpCandidates> h_ids{};
        std::array<float, kMtpCandidates> h_vals{};
        CheckHip(hipMemcpyAsync(h_ids.data(), mtp_scratch_.top_ids_d,
                                kMtpCandidates * sizeof(int),
                                hipMemcpyDeviceToHost, stream_),
                 "mtp topk ids D2H");
        CheckHip(hipMemcpyAsync(h_vals.data(), mtp_scratch_.top_vals_d,
                                kMtpCandidates * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 "mtp topk vals D2H");
        if (!Synchronize(error)) {
          session.valid_ = false;
          return false;
        }
        std::array<std::pair<float, sampling::TokenId>, kMtpCandidates> pairs{};
        std::size_t filled = 0;
        for (std::size_t ci = 0; ci < kMtpCandidates; ++ci) {
          if (std::isfinite(h_vals[ci])) {
            pairs[filled++] = {h_vals[ci],
                               static_cast<sampling::TokenId>(h_ids[ci])};
          }
        }
        std::sort(pairs.begin(),
                  pairs.begin() + static_cast<std::ptrdiff_t>(filled),
                  [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first
                                              : a.second < b.second;
                  });
        MtpCandidateLogits candidates;
        candidates.size = filled;
        for (std::size_t ci = 0; ci < filled; ++ci) {
          candidates.logits[ci] = pairs[ci].first;
          candidates.ids[ci] = pairs[ci].second;
        }
        const auto prop =
            SampleMtpProposal(candidates, draft_sampler, &draft_rng);
        draft_tok = static_cast<std::int32_t>(prop.token);
        proposals.push_back(prop);
        draft_sampler.Accept(prop.token);
      } else {
        session.draft_logits_.resize(cfg_.n_vocab);
        CheckHip(hipMemcpyAsync(
                     session.draft_logits_.data(), mtp_scratch_.verify_logits_d,
                     static_cast<std::size_t>(cfg_.n_vocab) * sizeof(float),
                     hipMemcpyDeviceToHost, stream_),
                 "mtp draft logits D2H");
        if (!Synchronize(error)) {
          session.valid_ = false;
          return false;
        }
        if (sampled) {
          const auto candidates = ExtractTopKCandidates(session.draft_logits_);
          const auto prop =
              SampleMtpProposal(candidates, draft_sampler, &draft_rng);
          draft_tok = static_cast<std::int32_t>(prop.token);
          proposals.push_back(prop);
          draft_sampler.Accept(prop.token);
        } else {
          draft_tok = static_cast<std::int32_t>(
              draft_sampler.Sample(session.draft_logits_));
          draft_sampler.Accept(static_cast<sampling::TokenId>(draft_tok));
        }
      }

      chain.push_back(draft_tok);
      if (stop_at_eos && tokenizer_->IsStop(draft_tok)) {
        break;
      }
    }

    const std::size_t k = chain.size();
    session.verify_logits_.resize(k * cfg_.n_vocab);
    if (!ForwardChunk(session, chain, /*need_logits=*/true, error, {},
                      /*verify_mode=*/true, session.verify_logits_.data()) ||
        !Synchronize(error)) {
      session.valid_ = false;
      session.logits_.clear();
      return false;
    }

    std::size_t keep = 1;
    std::optional<std::int32_t> correction;
    std::optional<std::int32_t> stop_token;
    const auto is_stop = [&](std::int32_t tok) {
      return stop_at_eos && tokenizer_->IsStop(tok);
    };

    while (keep < k) {
      const std::span<const float> row(
          session.verify_logits_.data() + (keep - 1) * cfg_.n_vocab,
          cfg_.n_vocab);
      if (sampled) {
        const auto verified =
            VerifyMtpProposal(row, proposals[keep - 1], sampler);
        const auto tok = static_cast<std::int32_t>(verified.token);
        if (is_stop(tok)) {
          stop_token = tok;
          out->stop = true;
          break;
        }
        if (!verified.accepted) {
          correction = tok;
          break;
        }
        sampler.Accept(verified.token);
        if (sampler.config().logprobs) {
          out->logprobs.push_back(*sampling::CollectLogprobs(
              row, tok, sampler.config().logprobs));
        }
        ++keep;
      } else {
        const auto dec = VerifyDraft(row, chain[keep], sampler, is_stop);
        if (dec == DraftDecision::kStop) {
          out->stop = true;
          if (sampler.config().logprobs) {
            auto copy = sampler;
            stop_token = static_cast<std::int32_t>(copy.Sample(row));
          }
          break;
        }
        if (dec == DraftDecision::kReject) {
          break;
        }
        if (sampler.config().logprobs) {
          out->logprobs.push_back(*sampling::CollectLogprobs(
              row, chain[keep], sampler.config().logprobs));
        }
        ++keep;
      }
    }

    if (stop_token && sampler.config().logprobs) {
      const std::span<const float> row(
          session.verify_logits_.data() + (keep - 1) * cfg_.n_vocab,
          cfg_.n_vocab);
      out->terminal_logprobs = sampling::CollectLogprobs(
          row, *stop_token, sampler.config().logprobs);
    }

    if (keep < k) {
      const std::size_t snap_slot = keep - 1;
      if (gdp_conv_bytes_ > 0) {
        CheckHip(hipMemcpyAsync(
                     session.state_->data(session.ids_.gdp_conv),
                     mtp_scratch_.verify_conv_snap +
                         snap_slot * (gdp_conv_bytes_ / sizeof(float)),
                     gdp_conv_bytes_, hipMemcpyDeviceToDevice, stream_),
                 "verify conv rollback");
      }
      if (gdp_ssm_bytes_ > 0) {
        CheckHip(hipMemcpyAsync(
                     session.state_->data(session.ids_.gdp_ssm),
                     mtp_scratch_.verify_ssm_snap +
                         snap_slot * (gdp_ssm_bytes_ / sizeof(float)),
                     gdp_ssm_bytes_, hipMemcpyDeviceToDevice, stream_),
                 "verify ssm rollback");
      }
    }

    session.pos_ = pos0 + keep;
    session.logits_.resize(cfg_.n_vocab);
    std::copy_n(session.verify_logits_.data() + (keep - 1) * cfg_.n_vocab,
                cfg_.n_vocab, session.logits_.begin());
    session.logits_stale_ = false;

    CheckHip(hipMemcpyAsync(
                 last_h_ptr,
                 mtp_scratch_.verify_h + (keep - 1) * cfg_.n_embd,
                 mtp_last_h_bytes_, hipMemcpyDeviceToDevice, stream_),
             "verify last_h D2D");

    if (keep >= 2) {
      CheckHip(hipMemcpyAsync(scratch_.ids_d, chain.data() + 1,
                              (keep - 1) * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "mtp catchup ids H2D");
      if (session.hooks_ != nullptr) {
        session.hooks_->BeforeWrite(
            /*draft=*/true, static_cast<std::uint32_t>(pos0),
            static_cast<std::uint32_t>(pos0 + keep - 1));
      }
      session.PrepareWriteMtp(pos0, pos0 + keep - 1, pos0, error);
      if (!ForwardMtpBlock(session, scratch_.ids_d, mtp_scratch_.verify_h, pos0,
                           static_cast<int>(keep - 1), nullptr, false, nullptr,
                           error)) {
        session.valid_ = false;
        return false;
      }
    }
    session.mtp_pos_ = pos0 + keep - 1;

    if (!Synchronize(error)) {
      session.valid_ = false;
      return false;
    }

    if (correction) {
      sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
    }

    out->tokens.assign(chain.begin(),
                       chain.begin() + static_cast<std::ptrdiff_t>(keep));
    out->draft_rounds = 1;
    out->draft_tokens = k - 1;
    out->draft_accepted_tokens = keep - 1;
    return true;
  } catch (const std::exception& e) {
    session.valid_ = false;
    session.logits_.clear();
    return SetErr(error, e.what());
  }
}

}  // namespace gufo::models::nemochonk
