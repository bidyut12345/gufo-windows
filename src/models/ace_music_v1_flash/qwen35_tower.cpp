#include "qwen35_tower.hpp"

#include <hip/hip_runtime.h>

#include "qwen35_ops.hpp"

namespace gufo::models::ace_music_v1_flash {

bool Qwen35Cache::Init(const Qwen35TowerConfig& cfg, int num_logical_layers,
                       int max_context, std::string* error) {
  max_ctx = max_context;
  past_len = 0;
  layers.clear();
  layers.resize(static_cast<std::size_t>(num_logical_layers));

  const int kv_stride = cfg.num_key_value_heads * cfg.head_dim;
  const int conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                       cfg.linear_num_value_heads * cfg.linear_value_head_dim;

  for (int l = 0; l < num_logical_layers; ++l) {
    auto& st = layers[static_cast<std::size_t>(l)];
    // Default mapping for standard 24 or [8,8,8] depth=2.
    int phys = l;
    if (num_logical_layers > cfg.num_hidden_layers) {
      if (l < 8)
        phys = l;
      else if (l < num_logical_layers - 8)
        phys = 8 + ((l - 8) % 8);
      else
        phys = 16 + (l - (num_logical_layers - 8));
    }
    st.is_full_attention =
        cfg.layer_types[static_cast<std::size_t>(phys)] == "full_attention";
    if (st.is_full_attention) {
      if (!st.k_cache.Allocate(static_cast<std::size_t>(max_ctx) * kv_stride,
                               error) ||
          !st.v_cache.Allocate(static_cast<std::size_t>(max_ctx) * kv_stride,
                               error)) {
        return false;
      }
    } else {
      if (!st.conv_state.Allocate(static_cast<std::size_t>(3) * conv_dim,
                                  error) ||
          !st.gdn_state.Allocate(
              static_cast<std::size_t>(cfg.linear_num_value_heads) *
                  cfg.linear_key_head_dim * cfg.linear_value_head_dim,
              error)) {
        return false;
      }
    }
  }
  Reset();
  return true;
}

void Qwen35Cache::Reset() {
  past_len = 0;
  for (auto& st : layers) {
    st.has_gdn_state = false;
    if (!st.conv_state.empty())
      (void)st.conv_state.Zero();
    if (!st.gdn_state.empty())
      (void)st.gdn_state.Zero();
  }
}

bool Qwen35Tower::UploadBf16(const SafetensorsFile& sf, const std::string& name,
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

bool Qwen35Tower::Load(const SafetensorsFile& sf, const Qwen35TowerConfig& cfg,
                       const LoadOptions& opts, std::string* error) {
  loaded_ = false;
  cfg_ = cfg;
  opts_ = opts;
  if (!HipContext::Instance().EnsureReady(error))
    return false;

  layout_ = opts.layer_layout;
  if (layout_.empty()) {
    layout_.reserve(static_cast<std::size_t>(cfg.num_hidden_layers));
    for (int i = 0; i < cfg.num_hidden_layers; ++i)
      layout_.push_back(i);
  }

  has_embed_ = !opts.embed_key.empty();
  if (has_embed_) {
    if (!UploadBf16(sf, opts.embed_key, &embed_tokens_, error))
      return false;
  }
  if (!UploadBf16(sf, opts.final_norm_key, &final_norm_w_, error))
    return false;

  phys_layers_.clear();
  phys_layers_.resize(static_cast<std::size_t>(cfg.num_hidden_layers));

  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    auto& layer = phys_layers_[static_cast<std::size_t>(i)];
    const std::string lp = opts.prefix + "layers." + std::to_string(i) + ".";
    layer.is_full_attention =
        cfg.layer_types[static_cast<std::size_t>(i)] == "full_attention";

    if (!UploadBf16(sf, lp + "input_layernorm.weight", &layer.input_norm_w,
                    error) ||
        !UploadBf16(sf, lp + "post_attention_layernorm.weight",
                    &layer.post_attn_norm_w, error) ||
        !UploadBf16(sf, lp + "mlp.gate_proj.weight", &layer.gate_proj_w,
                    error) ||
        !UploadBf16(sf, lp + "mlp.up_proj.weight", &layer.up_proj_w, error) ||
        !UploadBf16(sf, lp + "mlp.down_proj.weight", &layer.down_proj_w,
                    error)) {
      return false;
    }

    if (layer.is_full_attention) {
      if (!UploadBf16(sf, lp + "self_attn.q_proj.weight", &layer.q_proj_w,
                      error) ||
          !UploadBf16(sf, lp + "self_attn.k_proj.weight", &layer.k_proj_w,
                      error) ||
          !UploadBf16(sf, lp + "self_attn.v_proj.weight", &layer.v_proj_w,
                      error) ||
          !UploadBf16(sf, lp + "self_attn.o_proj.weight", &layer.o_proj_w,
                      error) ||
          !UploadBf16(sf, lp + "self_attn.q_norm.weight", &layer.q_norm_w,
                      error) ||
          !UploadBf16(sf, lp + "self_attn.k_norm.weight", &layer.k_norm_w,
                      error)) {
        return false;
      }
    } else {
      if (!UploadBf16(sf, lp + "linear_attn.in_proj_qkv.weight",
                      &layer.in_proj_qkv_w, error) ||
          !UploadBf16(sf, lp + "linear_attn.in_proj_z.weight",
                      &layer.in_proj_z_w, error) ||
          !UploadBf16(sf, lp + "linear_attn.in_proj_a.weight",
                      &layer.in_proj_a_w, error) ||
          !UploadBf16(sf, lp + "linear_attn.in_proj_b.weight",
                      &layer.in_proj_b_w, error) ||
          !UploadBf16(sf, lp + "linear_attn.conv1d.weight", &layer.conv1d_w,
                      error) ||
          !UploadBf16(sf, lp + "linear_attn.A_log", &layer.a_log, error) ||
          !UploadBf16(sf, lp + "linear_attn.dt_bias", &layer.dt_bias, error) ||
          !UploadBf16(sf, lp + "linear_attn.norm.weight", &layer.norm_w,
                      error) ||
          !UploadBf16(sf, lp + "linear_attn.out_proj.weight", &layer.out_proj_w,
                      error)) {
        return false;
      }
    }

    if (sf.HasTensor(lp + "refiner_key")) {
      layer.has_refiner = true;
      std::vector<float> scale_vec;
      if (!UploadBf16(sf, lp + "refiner_key", &layer.refiner_key, error) ||
          !UploadBf16(sf, lp + "refiner_value", &layer.refiner_value, error) ||
          !sf.ReadFloat32(lp + "refiner_scale", &scale_vec, error) ||
          scale_vec.size() != 1) {
        if (error != nullptr && error->empty())
          *error = "invalid refiner buffers at layer " + std::to_string(i);
        return false;
      }
      layer.refiner_scale = scale_vec[0];
    }
  }

  loaded_ = true;
  return true;
}

bool Qwen35Tower::EnsureWorkspaces(int seq, std::string* error) {
  const int h = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
  const int key_dim = cfg_.linear_num_key_heads * cfg_.linear_key_head_dim;
  const int val_dim = cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
  const int conv_dim = key_dim * 2 + val_dim;
  const int gdn_heads = cfg_.linear_num_value_heads;

  return ws_norm_.EnsureCapacity(static_cast<std::size_t>(seq) * h, error) &&
         ws_norm_rev_.EnsureCapacity(static_cast<std::size_t>(seq) * h,
                                     error) &&
         ws_mixed_.EnsureCapacity(static_cast<std::size_t>(seq) * h, error) &&
         ws_qproj_.EnsureCapacity(static_cast<std::size_t>(seq) * q_dim * 2,
                                  error) &&
         ws_q_.EnsureCapacity(static_cast<std::size_t>(seq) * q_dim, error) &&
         ws_k_.EnsureCapacity(static_cast<std::size_t>(seq) * kv_dim, error) &&
         ws_v_.EnsureCapacity(static_cast<std::size_t>(seq) * kv_dim, error) &&
         ws_gate_.EnsureCapacity(static_cast<std::size_t>(seq) * q_dim,
                                 error) &&
         ws_attn_out_.EnsureCapacity(static_cast<std::size_t>(seq) * q_dim,
                                     error) &&
         ws_qkv_.EnsureCapacity(static_cast<std::size_t>(seq) * conv_dim,
                                error) &&
         ws_qkv_silu_.EnsureCapacity(static_cast<std::size_t>(seq) * conv_dim,
                                     error) &&
         ws_z_.EnsureCapacity(static_cast<std::size_t>(seq) * val_dim, error) &&
         ws_a_f32_.EnsureCapacity(static_cast<std::size_t>(seq) * gdn_heads,
                                  error) &&
         ws_b_f32_.EnsureCapacity(static_cast<std::size_t>(seq) * gdn_heads,
                                  error) &&
         ws_gdn_core_f32_.EnsureCapacity(
             static_cast<std::size_t>(seq) * val_dim, error) &&
         ws_gdn_normed_.EnsureCapacity(static_cast<std::size_t>(seq) * val_dim,
                                       error) &&
         ws_mixed_tmp_.EnsureCapacity(static_cast<std::size_t>(seq) * h,
                                      error) &&
         ws_ref_q_rev_.EnsureCapacity(static_cast<std::size_t>(seq) * key_dim,
                                      error) &&
         ws_mlp_gate_.EnsureCapacity(static_cast<std::size_t>(seq) * inter,
                                     error) &&
         ws_mlp_up_.EnsureCapacity(static_cast<std::size_t>(seq) * inter,
                                   error) &&
         ws_mlp_act_.EnsureCapacity(static_cast<std::size_t>(seq) * inter,
                                    error) &&
         ws_mlp_out_.EnsureCapacity(static_cast<std::size_t>(seq) * h, error) &&
         ws_attn_split_.EnsureCapacity(
             static_cast<std::size_t>(cfg_.num_attention_heads) * 32U *
                 static_cast<std::size_t>(cfg_.head_dim + 2),
             error);
}

bool Qwen35Tower::EmbedTokens(const std::int32_t* host_ids, int seq,
                              std::uint16_t* d_hidden_out, std::string* error) {
  if (!has_embed_) {
    if (error != nullptr)
      *error = "EmbedTokens called on tower without embeddings";
    return false;
  }
  if (seq == 1) {
    LaunchEmbedLookupSingleBf16(embed_tokens_.data(), host_ids[0], d_hidden_out,
                                cfg_.hidden_size,
                                HipContext::Instance().stream());
    return true;
  }
  if (!ws_ids_.Upload(host_ids, static_cast<std::size_t>(seq), error))
    return false;
  LaunchEmbedLookupBf16(embed_tokens_.data(), ws_ids_.data(), d_hidden_out, seq,
                        cfg_.hidden_size, HipContext::Instance().stream());
  return true;
}

bool Qwen35Tower::Forward(std::uint16_t* d_hidden, int seq, int pos_offset,
                          int audio_start, Qwen35Cache* cache,
                          const LoopBoundaryState* loop, std::string* error) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "Qwen35Tower not loaded";
    return false;
  }
  if (seq <= 0)
    return true;
  if (!EnsureWorkspaces(seq, error))
    return false;

  auto& hip = HipContext::Instance();
  const int h = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int rotary_dim =
      static_cast<int>(cfg_.head_dim * cfg_.partial_rotary_factor);
  const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
  const int key_dim = cfg_.linear_num_key_heads * cfg_.linear_key_head_dim;
  const int val_dim = cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
  const int conv_dim = key_dim * 2 + val_dim;

  if (loop != nullptr) {
    if (!ws_loop_proj_.EnsureCapacity(static_cast<std::size_t>(seq) * h,
                                      error) ||
        !ws_loop_write_.EnsureCapacity(static_cast<std::size_t>(seq) * h,
                                       error)) {
      return false;
    }
  }

  for (std::size_t logical = 0; logical < layout_.size(); ++logical) {
    if (loop != nullptr && static_cast<int>(logical) >= loop->core_start &&
        static_cast<int>(logical) <
            static_cast<int>(layout_.size()) - loop->core_len) {
      const int offset_in_core = static_cast<int>(logical) - loop->core_start;
      if (offset_in_core % loop->core_len == 0) {
        if (offset_in_core == 0) {
          if (!hip.LinearBf16(d_hidden, loop->projection_w.data(),
                              ws_loop_proj_.data(), seq, h, h, 0.0f, error)) {
            return false;
          }
          const std::uint16_t* init_ptr =
              loop->initial_state.data() +
              static_cast<std::size_t>(pos_offset) * h;
          LaunchLoopOrthoInjectBf16(init_ptr, loop->decay.data(),
                                    ws_loop_proj_.data(), loop->scale.data(),
                                    ws_loop_write_.data(), d_hidden, seq, h,
                                    true, loop->ortho_eps, hip.stream());
        } else {
          LaunchLoopOrthoInjectBf16(
              d_hidden, loop->decay.data(), ws_loop_write_.data(), nullptr,
              nullptr, d_hidden, seq, h, false, loop->ortho_eps, hip.stream());
        }
      }
    }

    const int phys_idx = layout_[logical];
    const auto& layer = phys_layers_[static_cast<std::size_t>(phys_idx)];
    LaunchRmsNormBf16(d_hidden, layer.input_norm_w.data(), ws_norm_.data(), seq,
                      h, cfg_.rms_norm_eps, hip.stream());

    if (layer.is_full_attention) {
      if (!hip.LinearBf16(ws_norm_.data(), layer.q_proj_w.data(),
                          ws_qproj_.data(), seq, h, q_dim * 2, 0.0f, error) ||
          !hip.LinearBf16(ws_norm_.data(), layer.k_proj_w.data(), ws_k_.data(),
                          seq, h, kv_dim, 0.0f, error) ||
          !hip.LinearBf16(ws_norm_.data(), layer.v_proj_w.data(), ws_v_.data(),
                          seq, h, kv_dim, 0.0f, error)) {
        return false;
      }
      LaunchSplitQGateNormRopeBf16(ws_qproj_.data(), layer.q_norm_w.data(),
                                   ws_q_.data(), ws_gate_.data(), seq,
                                   cfg_.num_attention_heads, cfg_.head_dim,
                                   rotary_dim, cfg_.rope_theta, pos_offset,
                                   cfg_.rms_norm_eps, hip.stream());
      LaunchKNormRopeBf16(ws_k_.data(), layer.k_norm_w.data(), ws_k_.data(),
                          seq, cfg_.num_key_value_heads, cfg_.head_dim,
                          rotary_dim, cfg_.rope_theta, pos_offset,
                          cfg_.rms_norm_eps, hip.stream());

      const std::uint16_t* k_src = ws_k_.data();
      const std::uint16_t* v_src = ws_v_.data();
      int total_kv = seq;
      int q_offset = 0;
      if (cache != nullptr) {
        auto& cs = cache->layers[logical];
        LaunchCopyKvCacheBf16(ws_k_.data(), ws_v_.data(), cs.k_cache.data(),
                              cs.v_cache.data(), seq, cache->past_len, kv_dim,
                              hip.stream());
        k_src = cs.k_cache.data();
        v_src = cs.v_cache.data();
        total_kv = cache->past_len + seq;
        q_offset = cache->past_len;
      }
      LaunchFullAttentionGatedBf16(
          ws_q_.data(), k_src, v_src, ws_gate_.data(), ws_attn_out_.data(), seq,
          total_kv, q_offset, cfg_.num_attention_heads,
          cfg_.num_key_value_heads, cfg_.head_dim, opts_.is_causal,
          hip.stream(), ws_attn_split_.data());
      if (!hip.LinearBf16(ws_attn_out_.data(), layer.o_proj_w.data(),
                          ws_mixed_.data(), seq, q_dim, h, 0.0f, error)) {
        return false;
      }

      if (layer.has_refiner && audio_start >= 0 && audio_start < seq) {
        const std::uint16_t* q_audio =
            ws_q_.data() + static_cast<std::size_t>(audio_start) * q_dim;
        std::uint16_t* mix_audio =
            ws_mixed_.data() + static_cast<std::size_t>(audio_start) * h;
        LaunchRefinerCrossAttnAddBf16(
            q_audio, layer.refiner_key.data(), layer.refiner_value.data(),
            layer.refiner_scale, mix_audio, seq - audio_start,
            cfg_.num_attention_heads, cfg_.head_dim, 16, q_dim, hip.stream());
      }
    } else {
      const bool rev = opts_.bidirectional_gdn && (logical % 2 == 1);
      std::uint16_t* gdn_in = ws_norm_.data();
      if (rev) {
        LaunchReverseSeqBf16(ws_norm_.data(), ws_norm_rev_.data(), seq, h,
                             hip.stream());
        gdn_in = ws_norm_rev_.data();
      }
      if (!hip.LinearBf16(gdn_in, layer.in_proj_qkv_w.data(), ws_qkv_.data(),
                          seq, h, conv_dim, 0.0f, error) ||
          !hip.LinearBf16(gdn_in, layer.in_proj_z_w.data(), ws_z_.data(), seq,
                          h, val_dim, 0.0f, error) ||
          !hip.LinearBf16ToF32(gdn_in, layer.in_proj_a_w.data(),
                               ws_a_f32_.data(), seq, h,
                               cfg_.linear_num_value_heads, 0.0f, error) ||
          !hip.LinearBf16ToF32(gdn_in, layer.in_proj_b_w.data(),
                               ws_b_f32_.data(), seq, h,
                               cfg_.linear_num_value_heads, 0.0f, error)) {
        return false;
      }
      std::uint16_t* conv_st = nullptr;
      float* gdn_st = nullptr;
      bool has_prev = false;
      if (cache != nullptr) {
        auto& cs = cache->layers[logical];
        conv_st = cs.conv_state.data();
        gdn_st = cs.gdn_state.data();
        has_prev = cs.has_gdn_state;
        cs.has_gdn_state = true;
      }
      LaunchCausalConv1dSiluBf16(ws_qkv_.data(), layer.conv1d_w.data(),
                                 ws_qkv_silu_.data(), conv_st, has_prev, seq,
                                 conv_dim, hip.stream());
      LaunchGatedDeltaNetRecurrenceBf16(
          ws_qkv_silu_.data(), ws_a_f32_.data(), ws_b_f32_.data(),
          layer.a_log.data(), layer.dt_bias.data(), gdn_st, has_prev,
          ws_gdn_core_f32_.data(), seq, cfg_.linear_num_value_heads,
          cfg_.linear_value_head_dim, hip.stream());
      LaunchRmsNormGatedSiLuBf16(
          ws_gdn_core_f32_.data(), ws_z_.data(), layer.norm_w.data(),
          ws_gdn_normed_.data(), seq, cfg_.linear_num_value_heads,
          cfg_.linear_value_head_dim, cfg_.rms_norm_eps, hip.stream());
      std::uint16_t* mix_out_dst =
          rev ? ws_mixed_tmp_.data() : ws_mixed_.data();
      if (!hip.LinearBf16(ws_gdn_normed_.data(), layer.out_proj_w.data(),
                          mix_out_dst, seq, val_dim, h, 0.0f, error)) {
        return false;
      }
      if (rev) {
        LaunchReverseSeqBf16(ws_mixed_tmp_.data(), ws_mixed_.data(), seq, h,
                             hip.stream());
      }

      if (layer.has_refiner && audio_start >= 0 && audio_start < seq) {
        const std::uint16_t* q_audio = nullptr;
        if (rev) {
          // Reverse ws_qkv_silu_ into ws_qkv_ (both seq * conv_dim) to restore
          // sequence order.
          LaunchReverseSeqBf16(ws_qkv_silu_.data(), ws_qkv_.data(), seq,
                               conv_dim, hip.stream());
          q_audio =
              ws_qkv_.data() + static_cast<std::size_t>(audio_start) * conv_dim;
        } else {
          q_audio = ws_qkv_silu_.data() +
                    static_cast<std::size_t>(audio_start) * conv_dim;
        }
        std::uint16_t* mix_audio =
            ws_mixed_.data() + static_cast<std::size_t>(audio_start) * h;
        LaunchRefinerCrossAttnAddBf16(
            q_audio, layer.refiner_key.data(), layer.refiner_value.data(),
            layer.refiner_scale, mix_audio, seq - audio_start,
            cfg_.linear_num_key_heads, cfg_.linear_key_head_dim, 16, conv_dim,
            hip.stream());
      }
    }

    LaunchAddBf16(d_hidden, ws_mixed_.data(), d_hidden,
                  static_cast<std::size_t>(seq) * h, hip.stream());

    LaunchRmsNormBf16(d_hidden, layer.post_attn_norm_w.data(), ws_norm_.data(),
                      seq, h, cfg_.rms_norm_eps, hip.stream());
    if (!hip.LinearBf16(ws_norm_.data(), layer.gate_proj_w.data(),
                        ws_mlp_gate_.data(), seq, h, inter, 0.0f, error) ||
        !hip.LinearBf16(ws_norm_.data(), layer.up_proj_w.data(),
                        ws_mlp_up_.data(), seq, h, inter, 0.0f, error)) {
      return false;
    }
    LaunchSwigluBf16(ws_mlp_gate_.data(), ws_mlp_up_.data(), ws_mlp_act_.data(),
                     static_cast<std::size_t>(seq) * inter, hip.stream());
    if (!hip.LinearBf16(ws_mlp_act_.data(), layer.down_proj_w.data(),
                        ws_mlp_out_.data(), seq, inter, h, 0.0f, error)) {
      return false;
    }
    LaunchAddBf16(d_hidden, ws_mlp_out_.data(), d_hidden,
                  static_cast<std::size_t>(seq) * h, hip.stream());
  }

  LaunchRmsNormBf16(d_hidden, final_norm_w_.data(), d_hidden, seq, h,
                    cfg_.rms_norm_eps, hip.stream());
  if (cache != nullptr) {
    cache->past_len += seq;
  }
  return true;
}

bool Qwen35Tower::ComputeLastLogits(const std::uint16_t* d_last_normed_hidden,
                                    std::vector<float>* logits_out,
                                    std::string* error) {
  std::vector<float> unused_extra;
  return ComputeLastLogitsSlice(d_last_normed_hidden, 0, cfg_.vocab_size, {},
                                logits_out, &unused_extra, error);
}

bool Qwen35Tower::ComputeLastLogitsSlice(
    const std::uint16_t* d_last_normed_hidden, int row_begin, int row_count,
    const std::vector<std::int32_t>& extra_rows,
    std::vector<float>* slice_logits_out, std::vector<float>* extra_logits_out,
    std::string* error) {
  if (!has_embed_) {
    if (error != nullptr)
      *error = "no tied embedding table for ComputeLastLogits";
    return false;
  }
  if (row_begin < 0 || row_count < 0 || row_begin + row_count > cfg_.vocab_size) {
    if (error != nullptr)
      *error = "invalid vocabulary slice for ComputeLastLogitsSlice";
    return false;
  }
  const std::size_t n_extra = extra_rows.size();
  const std::size_t total = static_cast<std::size_t>(row_count) + n_extra;
  if (!ws_logits_f32_.EnsureCapacity(total, error)) {
    return false;
  }
  auto& hip = HipContext::Instance();
  const int h = cfg_.hidden_size;
  if (row_count > 0) {
    const std::uint16_t* slice_w =
        embed_tokens_.data() + static_cast<std::size_t>(row_begin) * h;
    if (!hip.LinearBf16ToF32(d_last_normed_hidden, slice_w,
                             ws_logits_f32_.data(), 1, h, row_count, 0.0f,
                             error)) {
      return false;
    }
  }
  for (std::size_t k = 0; k < n_extra; ++k) {
    const std::int32_t rid = extra_rows[k];
    if (rid < 0 || rid >= cfg_.vocab_size) {
      if (error != nullptr)
        *error = "extra row ID out of vocab range";
      return false;
    }
    const std::uint16_t* row_w =
        embed_tokens_.data() + static_cast<std::size_t>(rid) * h;
    if (!hip.LinearBf16ToF32(
            d_last_normed_hidden, row_w,
            ws_logits_f32_.data() + static_cast<std::size_t>(row_count) + k, 1,
            h, 1, 0.0f, error)) {
      return false;
    }
  }
  const hipError_t sync_err = hipStreamSynchronize(hip.stream());
  if (sync_err != hipSuccess) {
    if (error != nullptr)
      *error = "ComputeLastLogits hipStreamSynchronize failed";
    return false;
  }
  std::vector<float> tmp(total);
  if (!ws_logits_f32_.Download(tmp.data(), total, error))
    return false;
  slice_logits_out->assign(tmp.begin(),
                           tmp.begin() + static_cast<std::ptrdiff_t>(row_count));
  extra_logits_out->assign(tmp.begin() + static_cast<std::ptrdiff_t>(row_count),
                           tmp.end());
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
