#include "src/models/ltx_25/prompt_encoder.hpp"

#include <cmath>
#include <cstring>
#include <vector>

#include "src/core/platform/mapped_file.hpp"
#include "src/models/ltx_25/comfy_quant.hip.hpp"
#include "src/models/ltx_25/tokenizer.hpp"

namespace gufo::ltx_25 {
namespace {

constexpr int kHiddenSize = 3840;
constexpr int kIntermediateSize = 15360;
constexpr int kNumLayers = 48;
constexpr int kNumHeads = 16;
constexpr int kSlidingHeadDim = 256;
constexpr int kSlidingKvHeads = 8;
constexpr int kFullHeadDim = 512;
constexpr int kFullKvHeads = 1;
constexpr int kSlidingWindow = 1024;
constexpr float kRmsEps = 1.0e-6F;

__global__ void RmsNormBf16Kernel(const std::uint16_t* x,
                                  const std::uint16_t* weight,
                                  std::uint16_t* y, int rows, int dim,
                                  float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= rows) return;
  __shared__ float s_sum[256];
  float local_sum = 0.0F;
  const std::size_t base = static_cast<std::size_t>(row) * dim;
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = Bf16ToFloat(x[base + i]);
    local_sum += v * v;
  }
  s_sum[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(dim) + eps);
  for (int i = tid; i < dim; i += blockDim.x) {
    const float v = Bf16ToFloat(x[base + i]) * inv_rms;
    const float w = weight != nullptr ? Bf16ToFloat(weight[i]) : 1.0F;
    y[base + i] = FloatToBf16(v * w);
  }
}

__global__ void ApplyRopeHeadsKernel(std::uint16_t* x, int seq_len,
                                     int num_heads, int head_dim,
                                     int rotary_dim, float theta,
                                     bool proportional) {
  const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int h = static_cast<int>(blockIdx.y);
  const int pos = static_cast<int>(blockIdx.z);
  const int rot_pairs = rotary_dim / 2;
  if (pos >= seq_len || h >= num_heads || pair >= rot_pairs) return;

  const int freq_denom = proportional ? head_dim : rotary_dim;
  const int half_stride = proportional ? (head_dim / 2) : rot_pairs;
  const float freq =
      powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(freq_denom));
  const float angle = static_cast<float>(pos) * freq;
  const float c = cosf(angle);
  const float s = sinf(angle);
  const std::size_t base =
      (static_cast<std::size_t>(pos) * num_heads + h) * head_dim;
  const float x0 = Bf16ToFloat(x[base + pair]);
  const float x1 = Bf16ToFloat(x[base + pair + half_stride]);
  x[base + pair] = FloatToBf16(x0 * c - x1 * s);
  x[base + pair + half_stride] = FloatToBf16(x0 * s + x1 * c);
}

__global__ void CausalAttentionKernel(const std::uint16_t* q,
                                      const std::uint16_t* k,
                                      const std::uint16_t* v,
                                      std::uint16_t* out, int seq_len,
                                      int num_heads, int num_kv_heads,
                                      int head_dim, int window_size) {
  const int q_pos = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (q_pos >= seq_len || h >= num_heads) return;

  const int kv_h = h / (num_heads / num_kv_heads);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_base =
      (static_cast<std::size_t>(q_pos) * num_heads + h) * head_dim;

  const int k_start =
      window_size > 0 ? max(0, q_pos - window_size + 1) : 0;

  constexpr int kTile = 64;
  constexpr int kMaxHeadDim = 512;
  __shared__ float s_scores[kTile];
  __shared__ float s_q[kMaxHeadDim];
  __shared__ float s_acc[kMaxHeadDim];
  __shared__ float s_state[3];  // m_prev, l_prev, alpha

  for (int d = tid; d < head_dim; d += blockDim.x) {
    s_q[d] = Bf16ToFloat(q[q_base + d]);
    s_acc[d] = 0.0F;
  }
  if (tid == 0) {
    s_state[0] = -1.0e30F;
    s_state[1] = 0.0F;
    s_state[2] = 0.0F;
  }
  __syncthreads();

  for (int tile_start = k_start; tile_start <= q_pos; tile_start += kTile) {
    const int tile_end = min(q_pos + 1, tile_start + kTile);
    const int tile_len = tile_end - tile_start;

    for (int t = tid; t < tile_len; t += blockDim.x) {
      const int k_pos = tile_start + t;
      const std::size_t k_base =
          (static_cast<std::size_t>(k_pos) * num_kv_heads + kv_h) * head_dim;
      float dot = 0.0F;
      for (int d = 0; d < head_dim; ++d) {
        dot += s_q[d] * Bf16ToFloat(k[k_base + d]);
      }
      s_scores[t] = dot * scale;
    }
    __syncthreads();

    if (tid == 0) {
      float m_tile = -1.0e30F;
      for (int t = 0; t < tile_len; ++t) {
        if (s_scores[t] > m_tile) m_tile = s_scores[t];
      }
      const float m_prev = s_state[0];
      const float m_new = fmaxf(m_prev, m_tile);
      const float alpha = m_prev > -1.0e20F ? expf(m_prev - m_new) : 0.0F;
      float l_tile = 0.0F;
      for (int t = 0; t < tile_len; ++t) {
        const float p = expf(s_scores[t] - m_new);
        s_scores[t] = p;
        l_tile += p;
      }
      s_state[0] = m_new;
      s_state[1] = s_state[1] * alpha + l_tile;
      s_state[2] = alpha;
    }
    __syncthreads();

    const float alpha = s_state[2];
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float acc = s_acc[d] * alpha;
      for (int t = 0; t < tile_len; ++t) {
        const int k_pos = tile_start + t;
        const std::size_t v_base =
            (static_cast<std::size_t>(k_pos) * num_kv_heads + kv_h) * head_dim;
        acc += s_scores[t] * Bf16ToFloat(v[v_base + d]);
      }
      s_acc[d] = acc;
    }
    __syncthreads();
  }

  const float inv_l = s_state[1] > 0.0F ? 1.0F / s_state[1] : 0.0F;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    out[q_base + d] = FloatToBf16(s_acc[d] * inv_l);
  }
}

__global__ void GegluBf16Kernel(const std::uint16_t* gate,
                                const std::uint16_t* up, std::uint16_t* dst,
                                std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = Bf16ToFloat(gate[i]);
  // gelu_pytorch_tanh
  const float inner = 0.7978845608F * (g + 0.044715F * g * g * g);
  const float gelu = 0.5F * g * (1.0F + tanhf(inner));
  dst[i] = FloatToBf16(gelu * Bf16ToFloat(up[i]));
}

__global__ void ResidualAddScaledKernel(std::uint16_t* dst,
                                        const std::uint16_t* a,
                                        const std::uint16_t* b, std::size_t n,
                                        float scalar) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = FloatToBf16((Bf16ToFloat(a[i]) + Bf16ToFloat(b[i])) * scalar);
}

__global__ void ResidualAddKernel(std::uint16_t* dst, const std::uint16_t* a,
                                  const std::uint16_t* b, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = FloatToBf16(Bf16ToFloat(a[i]) + Bf16ToFloat(b[i]));
}

__global__ void PackLayerHiddenPerTokenRmsKernel(const std::uint16_t* hidden,
                                                 std::uint16_t* packed,
                                                 int seq_len, int layer_idx,
                                                 int total_layers,
                                                 int hidden_size, float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= seq_len) return;
  __shared__ float s_sum[256];
  float local_sum = 0.0F;
  const std::size_t src_base = static_cast<std::size_t>(tok) * hidden_size;
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    const float v = Bf16ToFloat(hidden[src_base + i]);
    local_sum += v * v;
  }
  s_sum[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(hidden_size) + eps);
  const std::size_t dst_base =
      (static_cast<std::size_t>(tok) * total_layers + layer_idx) * hidden_size;
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    packed[dst_base + i] =
        FloatToBf16(Bf16ToFloat(hidden[src_base + i]) * inv_rms);
  }
}

}  // namespace

bool EncodePromptGemma4(const ModelInventory& inventory, rocblas_handle handle,
                        std::string_view prompt, EncodedPrompt* out,
                        hipStream_t stream, std::string* error) {
  auto tokenizer = Gemma4Tokenizer::Load(inventory, error);
  if (!tokenizer.has_value()) {
    return false;
  }
  std::vector<std::uint32_t> token_ids = tokenizer->Encode(prompt, true);
  if (token_ids.empty()) {
    token_ids.push_back(tokenizer->bos_token_id());
  }
  const int seq_len = static_cast<int>(token_ids.size());
  out->token_count = seq_len;

  const TensorDescriptor* embed_desc =
      inventory.FindTensor("model.embed_tokens.weight");
  if (embed_desc == nullptr) {
    if (error != nullptr) *error = "missing model.embed_tokens.weight";
    return false;
  }

  DeviceBuffer d_hidden;
  DeviceBuffer d_normed;
  DeviceBuffer d_packed_hidden;
  const std::size_t hidden_bytes =
      static_cast<std::size_t>(seq_len) * kHiddenSize * sizeof(std::uint16_t);
  const std::size_t packed_bytes = static_cast<std::size_t>(seq_len) *
                                   (kNumLayers + 1) * kHiddenSize *
                                   sizeof(std::uint16_t);
  if (!d_hidden.Allocate(hidden_bytes, error) ||
      !d_normed.Allocate(hidden_bytes, error) ||
      !d_packed_hidden.Allocate(packed_bytes, error)) {
    return false;
  }

  const float embed_scale = std::sqrt(static_cast<float>(kHiddenSize));
  {
    const auto shard_path = inventory.model_root() / embed_desc->shard;
    std::string open_err;
    platform::PlatformFile file = platform::OpenReadFile(shard_path, &open_err);
    if (!platform::FileValid(file)) {
      if (error != nullptr) {
        *error = "cannot open shard " + shard_path.string() + ": " + open_err;
      }
      return false;
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(kHiddenSize) * sizeof(std::uint16_t);
    std::vector<std::uint16_t> host_embed(
        static_cast<std::size_t>(seq_len) * kHiddenSize);
    const std::uint64_t vocab_rows =
        embed_desc->shape.empty() ? 0ULL : embed_desc->shape[0];
    for (int row = 0; row < seq_len; ++row) {
      const std::uint64_t tid = token_ids[row];
      if (tid >= vocab_rows) {
        platform::CloseFile(file);
        if (error != nullptr) {
          *error = "token id out of range for model.embed_tokens.weight";
        }
        return false;
      }
      std::uint16_t* dst_row =
          host_embed.data() + static_cast<std::size_t>(row) * kHiddenSize;
      const std::uint64_t off =
          embed_desc->file_offset + tid * static_cast<std::uint64_t>(row_bytes);
      std::size_t done = 0;
      while (done < row_bytes) {
        const std::size_t r = platform::ReadFileAt(
            file, reinterpret_cast<std::byte*>(dst_row) + done,
            row_bytes - done, off + done);
        if (r == 0) break;
        done += r;
      }
      if (done != row_bytes) {
        platform::CloseFile(file);
        if (error != nullptr) {
          *error = "short read gathering model.embed_tokens.weight row";
        }
        return false;
      }
      for (int c = 0; c < kHiddenSize; ++c) {
        const std::uint32_t bits = static_cast<std::uint32_t>(dst_row[c]) << 16U;
        float val = 0.0F;
        std::memcpy(&val, &bits, 4);
        val *= embed_scale;
        std::uint32_t obits = 0;
        std::memcpy(&obits, &val, 4);
        obits += 0x7FFFU + ((obits >> 16U) & 1U);
        dst_row[c] = static_cast<std::uint16_t>(obits >> 16U);
      }
    }
    platform::CloseFile(file);
    if (hipMemcpyAsync(d_hidden.ptr, host_embed.data(), hidden_bytes,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      if (error != nullptr) *error = "hipMemcpyAsync failed for token embeds";
      return false;
    }
    (void)hipStreamSynchronize(stream);
  }

  hipLaunchKernelGGL(
      PackLayerHiddenPerTokenRmsKernel, dim3(seq_len), dim3(256), 0, stream,
      d_hidden.As<std::uint16_t>(), d_packed_hidden.As<std::uint16_t>(),
      seq_len, 0, kNumLayers + 1, kHiddenSize, kRmsEps);

  DeviceBuffer d_q;
  DeviceBuffer d_k;
  DeviceBuffer d_v;
  DeviceBuffer d_attn_out;
  DeviceBuffer d_proj_out;
  DeviceBuffer d_gate;
  DeviceBuffer d_up;
  DeviceBuffer d_mlp_out;
  const std::size_t max_q_bytes = static_cast<std::size_t>(seq_len) *
                                  kNumHeads * kFullHeadDim *
                                  sizeof(std::uint16_t);
  const std::size_t max_kv_bytes = static_cast<std::size_t>(seq_len) *
                                   kSlidingKvHeads * kSlidingHeadDim *
                                   sizeof(std::uint16_t);
  const std::size_t mlp_bytes = static_cast<std::size_t>(seq_len) *
                                kIntermediateSize * sizeof(std::uint16_t);
  if (!d_q.Allocate(max_q_bytes, error) ||
      !d_k.Allocate(max_kv_bytes, error) ||
      !d_v.Allocate(max_kv_bytes, error) ||
      !d_attn_out.Allocate(max_q_bytes, error) ||
      !d_proj_out.Allocate(hidden_bytes, error) ||
      !d_gate.Allocate(mlp_bytes, error) || !d_up.Allocate(mlp_bytes, error) ||
      !d_mlp_out.Allocate(hidden_bytes, error)) {
    return false;
  }

  DeviceBuffer w_in_norm, w_post_attn_norm, w_pre_ff_norm, w_post_ff_norm;
  DeviceBuffer w_q_norm, w_k_norm;
  DeviceBuffer w_q, w_k, w_v, w_o, w_gate, w_up, w_down;

  for (int layer = 0; layer < kNumLayers; ++layer) {
    const std::string pfx = "model.layers." + std::to_string(layer) + ".";
    const bool is_full = (layer % 6) == 5;
    const int head_dim = is_full ? kFullHeadDim : kSlidingHeadDim;
    const int kv_heads = is_full ? kFullKvHeads : kSlidingKvHeads;
    const int rotary_dim = is_full ? (head_dim / 4) : head_dim;
    const float rope_theta = is_full ? 1000000.0F : 10000.0F;
    const int window = is_full ? 0 : kSlidingWindow;

    if (!UploadTensorBf16(inventory, pfx + "input_layernorm.weight", &w_in_norm,
                          stream, error) ||
        !UploadTensorBf16(inventory, pfx + "post_attention_layernorm.weight",
                          &w_post_attn_norm, stream, error) ||
        !UploadTensorBf16(inventory, pfx + "pre_feedforward_layernorm.weight",
                          &w_pre_ff_norm, stream, error) ||
        !UploadTensorBf16(inventory, pfx + "post_feedforward_layernorm.weight",
                          &w_post_ff_norm, stream, error) ||
        !UploadTensorBf16(inventory, pfx + "self_attn.q_norm.weight", &w_q_norm,
                          stream, error) ||
        !UploadTensorBf16(inventory, pfx + "self_attn.k_norm.weight", &w_k_norm,
                          stream, error)) {
      return false;
    }

    hipLaunchKernelGGL(
        RmsNormBf16Kernel, dim3(seq_len), dim3(256), 0, stream,
        d_hidden.As<std::uint16_t>(), w_in_norm.As<std::uint16_t>(),
        d_normed.As<std::uint16_t>(), seq_len, kHiddenSize, kRmsEps);

    int q_rows = 0, q_cols = 0, k_rows = 0, k_cols = 0, o_rows = 0, o_cols = 0;
    const auto* q_desc = inventory.FindTensor(pfx + "self_attn.q_proj.weight");
    const auto* k_desc = inventory.FindTensor(pfx + "self_attn.k_proj.weight");
    const auto* o_desc = inventory.FindTensor(pfx + "self_attn.o_proj.weight");
    if (!q_desc || !k_desc || !o_desc) {
      if (error != nullptr) *error = "missing attention weight in " + pfx;
      return false;
    }
    if (!UploadAndDequantLinearWeight(inventory, *q_desc, false, nullptr,
                                      nullptr, &w_q, &q_rows, &q_cols, stream,
                                      error) ||
        !UploadAndDequantLinearWeight(inventory, *k_desc, false, nullptr,
                                      nullptr, &w_k, &k_rows, &k_cols, stream,
                                      error) ||
        !UploadAndDequantLinearWeight(inventory, *o_desc, false, nullptr,
                                      nullptr, &w_o, &o_rows, &o_cols, stream,
                                      error)) {
      return false;
    }
    if (!LinearBf16(handle, d_normed.As<std::uint16_t>(),
                    w_q.As<std::uint16_t>(), nullptr, d_q.As<std::uint16_t>(),
                    seq_len, q_rows, q_cols, stream, error) ||
        !LinearBf16(handle, d_normed.As<std::uint16_t>(),
                    w_k.As<std::uint16_t>(), nullptr, d_k.As<std::uint16_t>(),
                    seq_len, k_rows, k_cols, stream, error)) {
      return false;
    }
    if (is_full) {
      // attention_k_eq_v: V = k_proj(x) before k_norm & RoPE
      if (hipMemcpyAsync(d_v.ptr, d_k.ptr,
                         static_cast<std::size_t>(seq_len) * k_rows *
                             sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
      }
    } else {
      const auto* v_desc =
          inventory.FindTensor(pfx + "self_attn.v_proj.weight");
      if (!v_desc) {
        if (error != nullptr) *error = "missing v_proj in " + pfx;
        return false;
      }
      int v_rows = 0, v_cols = 0;
      if (!UploadAndDequantLinearWeight(inventory, *v_desc, false, nullptr,
                                        nullptr, &w_v, &v_rows, &v_cols, stream,
                                        error) ||
          !LinearBf16(handle, d_normed.As<std::uint16_t>(),
                      w_v.As<std::uint16_t>(), nullptr, d_v.As<std::uint16_t>(),
                      seq_len, v_rows, v_cols, stream, error)) {
        return false;
      }
    }

    hipLaunchKernelGGL(RmsNormBf16Kernel, dim3(seq_len * kNumHeads), dim3(256),
                       0, stream, d_q.As<std::uint16_t>(),
                       w_q_norm.As<std::uint16_t>(), d_q.As<std::uint16_t>(),
                       seq_len * kNumHeads, head_dim, kRmsEps);
    hipLaunchKernelGGL(RmsNormBf16Kernel, dim3(seq_len * kv_heads), dim3(256),
                       0, stream, d_k.As<std::uint16_t>(),
                       w_k_norm.As<std::uint16_t>(), d_k.As<std::uint16_t>(),
                       seq_len * kv_heads, head_dim, kRmsEps);
    if (is_full) {
      hipLaunchKernelGGL(RmsNormBf16Kernel, dim3(seq_len * kv_heads), dim3(256),
                         0, stream, d_v.As<std::uint16_t>(), nullptr,
                         d_v.As<std::uint16_t>(), seq_len * kv_heads, head_dim,
                         kRmsEps);
    }

    const int half_rot = rotary_dim / 2;
    hipLaunchKernelGGL(ApplyRopeHeadsKernel,
                       dim3((half_rot + 63) / 64, kNumHeads, seq_len), dim3(64),
                       0, stream, d_q.As<std::uint16_t>(), seq_len, kNumHeads,
                       head_dim, rotary_dim, rope_theta, is_full);
    hipLaunchKernelGGL(ApplyRopeHeadsKernel,
                       dim3((half_rot + 63) / 64, kv_heads, seq_len), dim3(64),
                       0, stream, d_k.As<std::uint16_t>(), seq_len, kv_heads,
                       head_dim, rotary_dim, rope_theta, is_full);

    hipLaunchKernelGGL(CausalAttentionKernel, dim3(seq_len, kNumHeads),
                       dim3(128), 0, stream, d_q.As<std::uint16_t>(),
                       d_k.As<std::uint16_t>(), d_v.As<std::uint16_t>(),
                       d_attn_out.As<std::uint16_t>(), seq_len, kNumHeads,
                       kv_heads, head_dim, window);

    if (!LinearBf16(handle, d_attn_out.As<std::uint16_t>(),
                    w_o.As<std::uint16_t>(), nullptr,
                    d_proj_out.As<std::uint16_t>(), seq_len, o_rows, o_cols,
                    stream, error)) {
      return false;
    }

    hipLaunchKernelGGL(
        RmsNormBf16Kernel, dim3(seq_len), dim3(256), 0, stream,
        d_proj_out.As<std::uint16_t>(), w_post_attn_norm.As<std::uint16_t>(),
        d_proj_out.As<std::uint16_t>(), seq_len, kHiddenSize, kRmsEps);
    const std::size_t hidden_elems =
        static_cast<std::size_t>(seq_len) * kHiddenSize;
    hipLaunchKernelGGL(
        ResidualAddKernel,
        dim3(static_cast<unsigned>((hidden_elems + 255U) / 256U)), dim3(256),
        0, stream, d_hidden.As<std::uint16_t>(), d_hidden.As<std::uint16_t>(),
        d_proj_out.As<std::uint16_t>(), hidden_elems);

    // Feed-forward (GeGLU)
    hipLaunchKernelGGL(
        RmsNormBf16Kernel, dim3(seq_len), dim3(256), 0, stream,
        d_hidden.As<std::uint16_t>(), w_pre_ff_norm.As<std::uint16_t>(),
        d_normed.As<std::uint16_t>(), seq_len, kHiddenSize, kRmsEps);

    int g_r = 0, g_c = 0, u_r = 0, u_c = 0, d_r = 0, d_c = 0;
    const auto* g_desc = inventory.FindTensor(pfx + "mlp.gate_proj.weight");
    const auto* u_desc = inventory.FindTensor(pfx + "mlp.up_proj.weight");
    const auto* d_desc = inventory.FindTensor(pfx + "mlp.down_proj.weight");
    if (!g_desc || !u_desc || !d_desc) {
      if (error != nullptr) *error = "missing MLP weight in " + pfx;
      return false;
    }
    if (!UploadAndDequantLinearWeight(inventory, *g_desc, false, nullptr,
                                      nullptr, &w_gate, &g_r, &g_c, stream,
                                      error) ||
        !UploadAndDequantLinearWeight(inventory, *u_desc, false, nullptr,
                                      nullptr, &w_up, &u_r, &u_c, stream,
                                      error) ||
        !UploadAndDequantLinearWeight(inventory, *d_desc, false, nullptr,
                                      nullptr, &w_down, &d_r, &d_c, stream,
                                      error)) {
      return false;
    }
    if (!LinearBf16(handle, d_normed.As<std::uint16_t>(),
                    w_gate.As<std::uint16_t>(), nullptr,
                    d_gate.As<std::uint16_t>(), seq_len, g_r, g_c, stream,
                    error) ||
        !LinearBf16(handle, d_normed.As<std::uint16_t>(),
                    w_up.As<std::uint16_t>(), nullptr, d_up.As<std::uint16_t>(),
                    seq_len, u_r, u_c, stream, error)) {
      return false;
    }
    const std::size_t mlp_elems =
        static_cast<std::size_t>(seq_len) * kIntermediateSize;
    hipLaunchKernelGGL(GegluBf16Kernel,
                       dim3(static_cast<unsigned>((mlp_elems + 255U) / 256U)),
                       dim3(256), 0, stream, d_gate.As<std::uint16_t>(),
                       d_up.As<std::uint16_t>(), d_gate.As<std::uint16_t>(),
                       mlp_elems);
    if (!LinearBf16(handle, d_gate.As<std::uint16_t>(),
                    w_down.As<std::uint16_t>(), nullptr,
                    d_mlp_out.As<std::uint16_t>(), seq_len, d_r, d_c, stream,
                    error)) {
      return false;
    }
    hipLaunchKernelGGL(
        RmsNormBf16Kernel, dim3(seq_len), dim3(256), 0, stream,
        d_mlp_out.As<std::uint16_t>(), w_post_ff_norm.As<std::uint16_t>(),
        d_mlp_out.As<std::uint16_t>(), seq_len, kHiddenSize, kRmsEps);

    float layer_scalar = 1.0F;
    if (const auto* sc_desc = inventory.FindTensor(pfx + "layer_scalar")) {
      std::vector<std::byte> sc_host;
      if (ReadTensorHost(inventory, *sc_desc, &sc_host, error) &&
          sc_host.size() >= 2) {
        std::uint16_t bf16 = 0;
        std::memcpy(&bf16, sc_host.data(), 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(bf16) << 16U;
        std::memcpy(&layer_scalar, &bits, 4);
      }
    }
    hipLaunchKernelGGL(
        ResidualAddScaledKernel,
        dim3(static_cast<unsigned>((hidden_elems + 255U) / 256U)), dim3(256),
        0, stream, d_hidden.As<std::uint16_t>(), d_hidden.As<std::uint16_t>(),
        d_mlp_out.As<std::uint16_t>(), hidden_elems, layer_scalar);

    if (layer == kNumLayers - 1 && inventory.FindTensor("model.norm.weight")) {
      DeviceBuffer w_final_norm;
      if (!UploadTensorBf16(inventory, "model.norm.weight", &w_final_norm,
                            stream, error)) {
        return false;
      }
      hipLaunchKernelGGL(RmsNormBf16Kernel, dim3(seq_len), dim3(256), 0, stream,
                         d_hidden.As<std::uint16_t>(),
                         w_final_norm.As<std::uint16_t>(),
                         d_hidden.As<std::uint16_t>(), seq_len, kHiddenSize,
                         kRmsEps);
      (void)hipStreamSynchronize(stream);
    }

    hipLaunchKernelGGL(
        PackLayerHiddenPerTokenRmsKernel, dim3(seq_len), dim3(256), 0, stream,
        d_hidden.As<std::uint16_t>(), d_packed_hidden.As<std::uint16_t>(),
        seq_len, layer + 1, kNumLayers + 1, kHiddenSize, kRmsEps);
    if ((layer & 3) == 3) {
      (void)hipStreamSynchronize(stream);
    }
  }
  (void)hipStreamSynchronize(stream);

  // Free layer scratch buffers before allocating final projection buffers.
  w_in_norm.Reset();
  w_post_attn_norm.Reset();
  w_pre_ff_norm.Reset();
  w_post_ff_norm.Reset();
  w_q_norm.Reset();
  w_k_norm.Reset();
  w_q.Reset();
  w_k.Reset();
  w_v.Reset();
  w_o.Reset();
  w_gate.Reset();
  w_up.Reset();
  w_down.Reset();
  d_q.Reset();
  d_k.Reset();
  d_v.Reset();
  d_attn_out.Reset();
  d_proj_out.Reset();
  d_gate.Reset();
  d_up.Reset();
  d_mlp_out.Reset();
  d_hidden.Reset();
  d_normed.Reset();

  // Project packed [seq_len, 49 * 3840] -> video [seq_len, 4096] & audio [seq_len, 2048]
  const auto* v_proj_desc = inventory.FindTensor(
      "text_embedding_projection.video_aggregate_embed.weight");
  const auto* a_proj_desc = inventory.FindTensor(
      "text_embedding_projection.audio_aggregate_embed.weight");
  if (!v_proj_desc || !a_proj_desc) {
    if (error != nullptr) {
      *error = "missing text_embedding_projection aggregate_embed weights";
    }
    return false;
  }
  {
    DeviceBuffer w_v_proj, b_v_proj;
    int vp_r = 0, vp_c = 0;
    if (!UploadAndDequantLinearWeight(inventory, *v_proj_desc, false, nullptr,
                                      nullptr, &w_v_proj, &vp_r, &vp_c, stream,
                                      error) ||
        !UploadTensorBf16(
            inventory, "text_embedding_projection.video_aggregate_embed.bias",
            &b_v_proj, stream, error) ||
        !out->video_context.Allocate(
            static_cast<std::size_t>(seq_len) * vp_r * sizeof(std::uint16_t),
            error) ||
        !LinearBf16(handle, d_packed_hidden.As<std::uint16_t>(),
                    w_v_proj.As<std::uint16_t>(), b_v_proj.As<std::uint16_t>(),
                    out->video_context.As<std::uint16_t>(), seq_len, vp_r,
                    vp_c, stream, error)) {
      return false;
    }
    (void)hipStreamSynchronize(stream);
  }
  {
    DeviceBuffer w_a_proj, b_a_proj;
    int ap_r = 0, ap_c = 0;
    if (!UploadAndDequantLinearWeight(inventory, *a_proj_desc, false, nullptr,
                                      nullptr, &w_a_proj, &ap_r, &ap_c, stream,
                                      error) ||
        !UploadTensorBf16(
            inventory, "text_embedding_projection.audio_aggregate_embed.bias",
            &b_a_proj, stream, error) ||
        !out->audio_context.Allocate(
            static_cast<std::size_t>(seq_len) * ap_r * sizeof(std::uint16_t),
            error) ||
        !LinearBf16(handle, d_packed_hidden.As<std::uint16_t>(),
                    w_a_proj.As<std::uint16_t>(), b_a_proj.As<std::uint16_t>(),
                    out->audio_context.As<std::uint16_t>(), seq_len, ap_r,
                    ap_c, stream, error)) {
      return false;
    }
    ReleaseUploadCache(stream);
  }
  return true;
}

}  // namespace gufo::ltx_25
