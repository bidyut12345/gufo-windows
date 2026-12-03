#include "src/models/ltx_25/dit.hpp"

#include <cmath>
#include <vector>

#include "src/models/ltx_25/comfy_quant.hip.hpp"

namespace gufo::ltx_25 {
namespace {

constexpr int kVideoDim = 4096;
constexpr int kAudioDim = 2048;
constexpr int kNumHeads = 32;
constexpr int kVideoHeadDim = 128;
constexpr int kAudioHeadDim = 64;
constexpr float kNormEps = 1.0e-6F;

enum class RopeMode { kNone, k1D, k3DSplit };

__global__ void RmsNormPlainBf16Kernel(const std::uint16_t* x,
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

__global__ void ModulateNormKernel(const std::uint16_t* x,
                                   const std::uint16_t* shift,
                                   const std::uint16_t* scale,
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
    const float sc = 1.0F + Bf16ToFloat(scale[i]);
    const float sh = Bf16ToFloat(shift[i]);
    y[base + i] = FloatToBf16(v * sc + sh);
  }
}

__global__ void GatedResidualAddKernel(std::uint16_t* x,
                                       const std::uint16_t* delta,
                                       const std::uint16_t* gate, int rows,
                                       int dim) {
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= rows || col >= dim) return;
  const std::size_t idx = static_cast<std::size_t>(row) * dim + col;
  const float g = gate != nullptr ? Bf16ToFloat(gate[col]) : 1.0F;
  x[idx] = FloatToBf16(Bf16ToFloat(x[idx]) + Bf16ToFloat(delta[idx]) * g);
}

__global__ void SiluBf16Kernel(std::uint16_t* x, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = Bf16ToFloat(x[i]);
  x[i] = FloatToBf16(v / (1.0F + expf(-v)));
}

__global__ void GeluApproxKernel(std::uint16_t* x, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = Bf16ToFloat(x[i]);
  const float inner = 0.7978845608F * (v + 0.044715F * v * v * v);
  x[i] = FloatToBf16(0.5F * v * (1.0F + tanhf(inner)));
}

__global__ void ApplyHeadGateKernel(std::uint16_t* attn_out,
                                    const std::uint16_t* gate_logits, int rows,
                                    int num_heads, int head_dim) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int h = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  if (row >= rows || h >= num_heads || d >= head_dim) return;
  const float logit =
      Bf16ToFloat(gate_logits[static_cast<std::size_t>(row) * num_heads + h]);
  const float g = 2.0F / (1.0F + expf(-logit));
  const std::size_t idx =
      (static_cast<std::size_t>(row) * num_heads + h) * head_dim + d;
  attn_out[idx] = FloatToBf16(Bf16ToFloat(attn_out[idx]) * g);
}

__global__ void ApplyRope1DKernel(std::uint16_t* x, int seq_len, int num_heads,
                                  int head_dim, float theta) {
  const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int h = static_cast<int>(blockIdx.y);
  const int pos = static_cast<int>(blockIdx.z);
  const int half = head_dim / 2;
  if (pos >= seq_len || h >= num_heads || pair >= half) return;
  const float freq =
      powf(theta, -static_cast<float>(2 * pair) / static_cast<float>(head_dim));
  const float angle = static_cast<float>(pos) * freq;
  const float c = cosf(angle);
  const float s = sinf(angle);
  const std::size_t base =
      (static_cast<std::size_t>(pos) * num_heads + h) * head_dim;
  const float x0 = Bf16ToFloat(x[base + pair]);
  const float x1 = Bf16ToFloat(x[base + pair + half]);
  x[base + pair] = FloatToBf16(x0 * c - x1 * s);
  x[base + pair + half] = FloatToBf16(x0 * s + x1 * c);
}

__global__ void ApplyRope3DSplitKernel(std::uint16_t* x, int t_lat, int h_lat,
                                       int w_lat, int num_heads, int head_dim,
                                       float theta) {
  const int tok = static_cast<int>(blockIdx.z);
  const int h = static_cast<int>(blockIdx.y);
  const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total_tokens = t_lat * h_lat * w_lat;
  const int half = head_dim / 2;
  if (tok >= total_tokens || h >= num_heads || pair >= half) return;

  const int t = tok / (h_lat * w_lat);
  const int rem = tok % (h_lat * w_lat);
  const int y = rem / w_lat;
  const int x_pos = rem % w_lat;

  const int pairs_per_axis = half / 3;
  int axis_idx = pair / pairs_per_axis;
  int local_pair = pair % pairs_per_axis;
  float pos = static_cast<float>(t);
  if (axis_idx == 1) {
    pos = static_cast<float>(y);
  } else if (axis_idx >= 2) {
    pos = static_cast<float>(x_pos);
    local_pair = pair - 2 * pairs_per_axis;
  }
  const int axis_pairs = axis_idx >= 2 ? (half - 2 * pairs_per_axis) : pairs_per_axis;
  const float freq =
      powf(theta, -static_cast<float>(local_pair) / static_cast<float>(axis_pairs));
  const float angle = pos * freq;
  const float c = cosf(angle);
  const float s = sinf(angle);
  const std::size_t base =
      (static_cast<std::size_t>(tok) * num_heads + h) * head_dim;
  const float v0 = Bf16ToFloat(x[base + pair]);
  const float v1 = Bf16ToFloat(x[base + pair + half]);
  x[base + pair] = FloatToBf16(v0 * c - v1 * s);
  x[base + pair + half] = FloatToBf16(v0 * s + v1 * c);
}

__global__ void FullAttentionKernel(const std::uint16_t* q,
                                    const std::uint16_t* k,
                                    const std::uint16_t* v, std::uint16_t* out,
                                    int q_len, int kv_len, int num_heads,
                                    int head_dim) {
  const int q_pos = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (q_pos >= q_len || h >= num_heads) return;

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t q_base =
      (static_cast<std::size_t>(q_pos) * num_heads + h) * head_dim;

  constexpr int kTile = 64;
  constexpr int kMaxHeadDim = 256;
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

  for (int tile_start = 0; tile_start < kv_len; tile_start += kTile) {
    const int tile_end = min(kv_len, tile_start + kTile);
    const int tile_len = tile_end - tile_start;

    for (int t = tid; t < tile_len; t += blockDim.x) {
      const int k_pos = tile_start + t;
      const std::size_t k_base =
          (static_cast<std::size_t>(k_pos) * num_heads + h) * head_dim;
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
            (static_cast<std::size_t>(k_pos) * num_heads + h) * head_dim;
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

__global__ void SinCosTimestepEmbedKernel(float t, std::uint16_t* dst,
                                          int dim) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int half = dim / 2;
  if (i >= half) return;
  const float freq = expf(-logf(10000.0F) * static_cast<float>(i) /
                          static_cast<float>(half));
  const float angle = t * freq;
  dst[i] = FloatToBf16(cosf(angle));
  dst[i + half] = FloatToBf16(sinf(angle));
}

__global__ void ModulateNoNormKernel(const std::uint16_t* x,
                                     const std::uint16_t* shift,
                                     const std::uint16_t* scale,
                                     std::uint16_t* y, int rows, int dim) {
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= rows || col >= dim) return;
  const std::size_t idx = static_cast<std::size_t>(row) * dim + col;
  const float v = Bf16ToFloat(x[idx]);
  const float sc = 1.0F + Bf16ToFloat(scale[col]);
  const float sh = Bf16ToFloat(shift[col]);
  y[idx] = FloatToBf16(v * sc + sh);
}

__global__ void AddAdaLnTableKernel(const std::uint16_t* mod_proj,
                                    const std::uint16_t* table,
                                    std::uint16_t* out, int slots, int dim) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int s = static_cast<int>(blockIdx.y);
  if (s >= slots || d >= dim) return;
  const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
  out[idx] = FloatToBf16(Bf16ToFloat(mod_proj[idx]) + Bf16ToFloat(table[idx]));
}

struct DitScratch {
  DeviceBuffer w_q, w_k, w_v, w_o, b_q, b_k, b_v, b_o;
  DeviceBuffer norm_q, norm_k, w_gate, b_gate;
  DeviceBuffer d_q, d_k, d_v, d_attn, d_gate;
  DeviceBuffer w_ff0, w_ff2, b_ff0, b_ff2;
  DeviceBuffer v_tbl, a_tbl, vp_tbl, ap_tbl, av_v_tbl, av_a_tbl;
  DeviceBuffer d_av_vn2, d_av_an2;
};

bool RunAttnBlock(const ModelInventory& inv, rocblas_handle handle,
                  const std::string& pfx, bool is_input_major,
                  const LoraTargetMap* lora_map, const LokrTargetMap* lokr_map,
                  const std::uint16_t* q_in, int q_len, int q_dim,
                  const std::uint16_t* kv_in, int kv_len, int kv_dim,
                  int head_dim, RopeMode rope_mode, int t_lat, int h_lat,
                  int w_lat, std::uint16_t* out, DitScratch* sc,
                  hipStream_t stream, std::string* error) {
  const auto* q_desc = inv.FindTensor(pfx + "to_q.weight");
  const auto* k_desc = inv.FindTensor(pfx + "to_k.weight");
  const auto* v_desc = inv.FindTensor(pfx + "to_v.weight");
  const auto* o_desc = inv.FindTensor(pfx + "to_out.0.weight");
  if (!q_desc || !k_desc || !v_desc || !o_desc) {
    if (error != nullptr) *error = "missing attention weights under " + pfx;
    return false;
  }
  int qr = 0, qc = 0, kr = 0, kc = 0, vr = 0, vc = 0, orow = 0, ocol = 0;
  if (!UploadAndDequantLinearWeight(inv, *q_desc, is_input_major, lora_map,
                                    lokr_map, &sc->w_q, &qr, &qc, stream,
                                    error) ||
      !UploadAndDequantLinearWeight(inv, *k_desc, is_input_major, lora_map,
                                    lokr_map, &sc->w_k, &kr, &kc, stream,
                                    error) ||
      !UploadAndDequantLinearWeight(inv, *v_desc, is_input_major, lora_map,
                                    lokr_map, &sc->w_v, &vr, &vc, stream,
                                    error) ||
      !UploadAndDequantLinearWeight(inv, *o_desc, is_input_major, lora_map,
                                    lokr_map, &sc->w_o, &orow, &ocol, stream,
                                    error)) {
    return false;
  }
  const bool has_bias = inv.FindTensor(pfx + "to_q.bias") != nullptr;
  if (has_bias) {
    (void)UploadTensorBf16(inv, pfx + "to_q.bias", &sc->b_q, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_k.bias", &sc->b_k, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_v.bias", &sc->b_v, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_out.0.bias", &sc->b_o, stream, error);
  }
  const bool has_qn = inv.FindTensor(pfx + "q_norm.weight") != nullptr;
  const bool has_kn = inv.FindTensor(pfx + "k_norm.weight") != nullptr;
  if (has_qn) {
    (void)UploadTensorBf16(inv, pfx + "q_norm.weight", &sc->norm_q, stream,
                           error);
  }
  if (has_kn) {
    (void)UploadTensorBf16(inv, pfx + "k_norm.weight", &sc->norm_k, stream,
                           error);
  }

  if (!sc->d_q.Allocate(static_cast<std::size_t>(q_len) * qr * 2U, error) ||
      !sc->d_k.Allocate(static_cast<std::size_t>(kv_len) * kr * 2U, error) ||
      !sc->d_v.Allocate(static_cast<std::size_t>(kv_len) * vr * 2U, error) ||
      !sc->d_attn.Allocate(static_cast<std::size_t>(q_len) * qr * 2U, error)) {
    return false;
  }
  if (!LinearBf16(handle, q_in, sc->w_q.As<std::uint16_t>(),
                  has_bias ? sc->b_q.As<std::uint16_t>() : nullptr,
                  sc->d_q.As<std::uint16_t>(), q_len, qr, qc, stream, error) ||
      !LinearBf16(handle, kv_in, sc->w_k.As<std::uint16_t>(),
                  has_bias ? sc->b_k.As<std::uint16_t>() : nullptr,
                  sc->d_k.As<std::uint16_t>(), kv_len, kr, kc, stream, error) ||
      !LinearBf16(handle, kv_in, sc->w_v.As<std::uint16_t>(),
                  has_bias ? sc->b_v.As<std::uint16_t>() : nullptr,
                  sc->d_v.As<std::uint16_t>(), kv_len, vr, vc, stream, error)) {
    return false;
  }
  if (has_qn) {
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(q_len), dim3(256), 0,
                       stream, sc->d_q.As<std::uint16_t>(),
                       sc->norm_q.As<std::uint16_t>(),
                       sc->d_q.As<std::uint16_t>(), q_len, qr, kNormEps);
  }
  if (has_kn) {
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(kv_len), dim3(256), 0,
                       stream, sc->d_k.As<std::uint16_t>(),
                       sc->norm_k.As<std::uint16_t>(),
                       sc->d_k.As<std::uint16_t>(), kv_len, kr, kNormEps);
  }
  const int inner_hd = qr / kNumHeads;
  const int half_hd = inner_hd / 2;
  if (rope_mode == RopeMode::k3DSplit) {
    hipLaunchKernelGGL(ApplyRope3DSplitKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, q_len), dim3(32), 0,
                       stream, sc->d_q.As<std::uint16_t>(), t_lat, h_lat,
                       w_lat, kNumHeads, inner_hd, 10000.0F);
    hipLaunchKernelGGL(ApplyRope3DSplitKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, kv_len), dim3(32),
                       0, stream, sc->d_k.As<std::uint16_t>(), t_lat, h_lat,
                       w_lat, kNumHeads, inner_hd, 10000.0F);
  } else if (rope_mode == RopeMode::k1D) {
    hipLaunchKernelGGL(ApplyRope1DKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, q_len), dim3(32), 0,
                       stream, sc->d_q.As<std::uint16_t>(), q_len, kNumHeads,
                       inner_hd, 10000.0F);
    hipLaunchKernelGGL(ApplyRope1DKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, kv_len), dim3(32),
                       0, stream, sc->d_k.As<std::uint16_t>(), kv_len, kNumHeads,
                       inner_hd, 10000.0F);
  }

  hipLaunchKernelGGL(FullAttentionKernel, dim3(q_len, kNumHeads), dim3(64),
                     0, stream, sc->d_q.As<std::uint16_t>(),
                     sc->d_k.As<std::uint16_t>(), sc->d_v.As<std::uint16_t>(),
                     sc->d_attn.As<std::uint16_t>(), q_len, kv_len, kNumHeads,
                     inner_hd);

  if (const auto* gate_desc = inv.FindTensor(pfx + "to_gate_logits.weight")) {
    int gr = 0, gc = 0;
    if (!UploadAndDequantLinearWeight(inv, *gate_desc, false, lora_map,
                                      lokr_map, &sc->w_gate, &gr, &gc, stream,
                                      error)) {
      return false;
    }
    const bool has_gb = inv.FindTensor(pfx + "to_gate_logits.bias") != nullptr;
    if (has_gb) {
      (void)UploadTensorBf16(inv, pfx + "to_gate_logits.bias", &sc->b_gate,
                             stream, error);
    }
    if (!sc->d_gate.Allocate(static_cast<std::size_t>(q_len) * gr * 2U,
                             error)) {
      return false;
    }
    if (!LinearBf16(handle, q_in, sc->w_gate.As<std::uint16_t>(),
                    has_gb ? sc->b_gate.As<std::uint16_t>() : nullptr,
                    sc->d_gate.As<std::uint16_t>(), q_len, gr, gc, stream,
                    error)) {
      return false;
    }
    hipLaunchKernelGGL(ApplyHeadGateKernel,
                       dim3((inner_hd + 31) / 32, kNumHeads, q_len), dim3(32),
                       0, stream, sc->d_attn.As<std::uint16_t>(),
                       sc->d_gate.As<std::uint16_t>(), q_len, kNumHeads,
                       inner_hd);
  }

  (void)q_dim;
  (void)kv_dim;
  (void)head_dim;
  return LinearBf16(handle, sc->d_attn.As<std::uint16_t>(),
                    sc->w_o.As<std::uint16_t>(),
                    has_bias ? sc->b_o.As<std::uint16_t>() : nullptr, out,
                    q_len, orow, ocol, stream, error);
}

bool RunConnector(const ModelInventory& inv, rocblas_handle handle,
                  const std::string& pfx, const std::uint16_t* in_ctx,
                  int tok_len, int dim, const LoraTargetMap* lora_map,
                  const LokrTargetMap* lokr_map, DeviceBuffer* out_ctx,
                  int* out_len, hipStream_t stream, std::string* error) {
  const auto* reg_desc = inv.FindTensor(pfx + "learnable_registers");
  int num_regs = 0;
  if (reg_desc != nullptr && reg_desc->shape.size() == 2) {
    num_regs = static_cast<int>(reg_desc->shape[0]);
  }
  const int total_len = tok_len + num_regs;
  *out_len = total_len;
  if (!out_ctx->Allocate(static_cast<std::size_t>(total_len) * dim * 2U,
                         error)) {
    return false;
  }
  if (hipMemcpyAsync(out_ctx->ptr, in_ctx,
                     static_cast<std::size_t>(tok_len) * dim * 2U,
                     hipMemcpyDeviceToDevice, stream) != hipSuccess) {
    return false;
  }
  if (num_regs > 0) {
    DeviceBuffer d_regs;
    if (!UploadTensorBf16(inv, reg_desc->name, &d_regs, stream, error)) {
      return false;
    }
    if (hipMemcpyAsync(out_ctx->As<std::uint16_t>() +
                           static_cast<std::size_t>(tok_len) * dim,
                       d_regs.ptr, static_cast<std::size_t>(num_regs) * dim * 2U,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess) {
      return false;
    }
  }

  DeviceBuffer d_norm, d_delta, d_ff;
  if (!d_norm.Allocate(static_cast<std::size_t>(total_len) * dim * 2U, error) ||
      !d_delta.Allocate(static_cast<std::size_t>(total_len) * dim * 2U,
                        error) ||
      !d_ff.Allocate(static_cast<std::size_t>(total_len) * dim * 4U * 2U,
                     error)) {
    return false;
  }
  DitScratch sc;
  for (int b = 0; b < inv.dit_config().connector_num_layers; ++b) {
    const std::string bp =
        pfx + "transformer_1d_blocks." + std::to_string(b) + ".";
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(total_len), dim3(256), 0,
                       stream, out_ctx->As<std::uint16_t>(), nullptr,
                       d_norm.As<std::uint16_t>(), total_len, dim, kNormEps);
    if (!RunAttnBlock(inv, handle, bp + "attn1.", false, lora_map, lokr_map,
                      d_norm.As<std::uint16_t>(), total_len, dim,
                      d_norm.As<std::uint16_t>(), total_len, dim,
                      dim / kNumHeads, RopeMode::k1D, 0, 0, 0,
                      d_delta.As<std::uint16_t>(), &sc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((dim + 31) / 32, (total_len + 7) / 8), dim3(32, 8),
                       0, stream, out_ctx->As<std::uint16_t>(),
                       d_delta.As<std::uint16_t>(), nullptr, total_len, dim);

    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(total_len), dim3(256), 0,
                       stream, out_ctx->As<std::uint16_t>(), nullptr,
                       d_norm.As<std::uint16_t>(), total_len, dim, kNormEps);
    const auto* f0 = inv.FindTensor(bp + "ff.net.0.proj.weight");
    const auto* f2 = inv.FindTensor(bp + "ff.net.2.weight");
    if (!f0 || !f2) {
      if (error != nullptr) *error = "missing connector FFN weights in " + bp;
      return false;
    }
    DeviceBuffer w0, w2, b0, b2;
    int r0 = 0, c0 = 0, r2 = 0, c2 = 0;
    if (!UploadAndDequantLinearWeight(inv, *f0, false, lora_map, lokr_map, &w0,
                                      &r0, &c0, stream, error) ||
        !UploadAndDequantLinearWeight(inv, *f2, false, lora_map, lokr_map, &w2,
                                      &r2, &c2, stream, error)) {
      return false;
    }
    if (inv.FindTensor(bp + "ff.net.0.proj.bias")) {
      (void)UploadTensorBf16(inv, bp + "ff.net.0.proj.bias", &b0, stream,
                             error);
      (void)UploadTensorBf16(inv, bp + "ff.net.2.bias", &b2, stream, error);
    }
    if (!LinearBf16(handle, d_norm.As<std::uint16_t>(), w0.As<std::uint16_t>(),
                    b0.As<std::uint16_t>(), d_ff.As<std::uint16_t>(), total_len,
                    r0, c0, stream, error)) {
      return false;
    }
    const std::size_t ff_elems = static_cast<std::size_t>(total_len) * r0;
    hipLaunchKernelGGL(GeluApproxKernel,
                       dim3(static_cast<unsigned>((ff_elems + 255U) / 256U)),
                       dim3(256), 0, stream, d_ff.As<std::uint16_t>(),
                       ff_elems);
    if (!LinearBf16(handle, d_ff.As<std::uint16_t>(), w2.As<std::uint16_t>(),
                    b2.As<std::uint16_t>(), d_delta.As<std::uint16_t>(),
                    total_len, r2, c2, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((dim + 31) / 32, (total_len + 7) / 8), dim3(32, 8),
                       0, stream, out_ctx->As<std::uint16_t>(),
                       d_delta.As<std::uint16_t>(), nullptr, total_len, dim);
  }
  hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(total_len), dim3(256), 0,
                     stream, out_ctx->As<std::uint16_t>(), nullptr,
                     out_ctx->As<std::uint16_t>(), total_len, dim, kNormEps);
  return true;
}

}  // namespace

bool RunEmbeddingsConnectors(const ModelInventory& inventory,
                             rocblas_handle handle,
                             const EncodedPrompt& encoded,
                             const LoraTargetMap* lora_map,
                             const LokrTargetMap* lokr_map,
                             DitConditioning* out, hipStream_t stream,
                             std::string* error) {
  if (!RunConnector(inventory, handle,
                    "model.diffusion_model.video_embeddings_connector.",
                    encoded.video_context.As<std::uint16_t>(),
                    encoded.token_count, kVideoDim, lora_map, lokr_map,
                    &out->video_prompt, &out->video_ctx_len, stream, error)) {
    return false;
  }
  if (!RunConnector(inventory, handle,
                    "model.diffusion_model.audio_embeddings_connector.",
                    encoded.audio_context.As<std::uint16_t>(),
                    encoded.token_count, kAudioDim, lora_map, lokr_map,
                    &out->audio_prompt, &out->audio_ctx_len, stream, error)) {
    return false;
  }
  ReleaseUploadCache(stream);
  return true;
}

bool ForwardDitStep(
    const ModelInventory& inventory, rocblas_handle handle,
    const std::uint16_t* video_latents_bf16, int video_tokens, int t_lat,
    int h_lat, int w_lat, const std::uint16_t* audio_latents_bf16,
    int audio_tokens, float timestep, const DitConditioning& cond,
    const LoraTargetMap* lora_map, const LokrTargetMap* lokr_map,
    std::uint16_t* out_video_vel_bf16, std::uint16_t* out_audio_vel_bf16,
    hipStream_t stream, std::string* error) {
  const bool is_im =
      inventory.dit_config().layout == TransformerLayout::kInputMajorV1;
  const std::string p = "model.diffusion_model.";

  // Patchify projections
  DeviceBuffer d_vx, d_ax;
  if (!d_vx.Allocate(static_cast<std::size_t>(video_tokens) * kVideoDim * 2U,
                     error) ||
      !d_ax.Allocate(static_cast<std::size_t>(audio_tokens) * kAudioDim * 2U,
                     error)) {
    return false;
  }
  {
    const auto* vp = inventory.FindTensor(p + "patchify_proj.weight");
    const auto* ap = inventory.FindTensor(p + "audio_patchify_proj.weight");
    if (!vp || !ap) {
      if (error != nullptr) *error = "missing patchify_proj weights";
      return false;
    }
    DeviceBuffer w_vp, b_vp, w_ap, b_ap;
    int vr = 0, vc = 0, ar = 0, ac = 0;
    if (!UploadAndDequantLinearWeight(inventory, *vp, false, lora_map, lokr_map,
                                      &w_vp, &vr, &vc, stream, error) ||
        !UploadTensorBf16(inventory, p + "patchify_proj.bias", &b_vp, stream,
                          error) ||
        !UploadAndDequantLinearWeight(inventory, *ap, false, lora_map, lokr_map,
                                      &w_ap, &ar, &ac, stream, error) ||
        !UploadTensorBf16(inventory, p + "audio_patchify_proj.bias", &b_ap,
                          stream, error)) {
      return false;
    }
    if (!LinearBf16(handle, video_latents_bf16, w_vp.As<std::uint16_t>(),
                    b_vp.As<std::uint16_t>(), d_vx.As<std::uint16_t>(),
                    video_tokens, vr, vc, stream, error) ||
        !LinearBf16(handle, audio_latents_bf16, w_ap.As<std::uint16_t>(),
                    b_ap.As<std::uint16_t>(), d_ax.As<std::uint16_t>(),
                    audio_tokens, ar, ac, stream, error)) {
      return false;
    }
  }

  // Timestep embeddings for video (4096) & audio (2048)
  auto compute_adaln = [&](const std::string& prefix, int dim, int slots,
                           DeviceBuffer* out_mod,
                           DeviceBuffer* out_emb = nullptr) -> bool {
    DeviceBuffer d_sin, d_t1, d_t2, w1, b1, w2, b2, wl, bl;
    if (!d_sin.Allocate(256 * 2U, error) ||
        !d_t1.Allocate(static_cast<std::size_t>(dim) * 2U, error) ||
        !d_t2.Allocate(static_cast<std::size_t>(dim) * 2U, error) ||
        !out_mod->Allocate(static_cast<std::size_t>(slots) * dim * 2U, error)) {
      return false;
    }
    hipLaunchKernelGGL(SinCosTimestepEmbedKernel, dim3(2), dim3(64), 0, stream,
                       timestep * 1000.0F, d_sin.As<std::uint16_t>(), 256);
    const auto* d1 =
        inventory.FindTensor(prefix + "emb.timestep_embedder.linear_1.weight");
    const auto* d2 =
        inventory.FindTensor(prefix + "emb.timestep_embedder.linear_2.weight");
    const auto* dl = inventory.FindTensor(prefix + "linear.weight");
    if (!d1 || !d2 || !dl) return false;
    int r1 = 0, c1 = 0, r2 = 0, c2 = 0, rl = 0, cl = 0;
    if (!UploadAndDequantLinearWeight(inventory, *d1, false, lora_map, lokr_map,
                                      &w1, &r1, &c1, stream, error) ||
        !UploadTensorBf16(inventory,
                          prefix + "emb.timestep_embedder.linear_1.bias", &b1,
                          stream, error) ||
        !UploadAndDequantLinearWeight(inventory, *d2, false, lora_map, lokr_map,
                                      &w2, &r2, &c2, stream, error) ||
        !UploadTensorBf16(inventory,
                          prefix + "emb.timestep_embedder.linear_2.bias", &b2,
                          stream, error) ||
        !UploadAndDequantLinearWeight(inventory, *dl, false, lora_map, lokr_map,
                                      &wl, &rl, &cl, stream, error) ||
        !UploadTensorBf16(inventory, prefix + "linear.bias", &bl, stream,
                          error)) {
      return false;
    }
    if (!LinearBf16(handle, d_sin.As<std::uint16_t>(), w1.As<std::uint16_t>(),
                    b1.As<std::uint16_t>(), d_t1.As<std::uint16_t>(), 1, r1, c1,
                    stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(SiluBf16Kernel, dim3((dim + 255) / 256), dim3(256), 0,
                       stream, d_t1.As<std::uint16_t>(), dim);
    if (!LinearBf16(handle, d_t1.As<std::uint16_t>(), w2.As<std::uint16_t>(),
                    b2.As<std::uint16_t>(), d_t2.As<std::uint16_t>(), 1, r2, c2,
                    stream, error)) {
      return false;
    }
    if (out_emb != nullptr) {
      if (!out_emb->Allocate(static_cast<std::size_t>(dim) * 2U, error) ||
          hipMemcpyAsync(out_emb->ptr, d_t2.ptr,
                         static_cast<std::size_t>(dim) * 2U,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        return false;
      }
    }
    hipLaunchKernelGGL(SiluBf16Kernel, dim3((dim + 255) / 256), dim3(256), 0,
                       stream, d_t2.As<std::uint16_t>(), dim);
    if (!LinearBf16(handle, d_t2.As<std::uint16_t>(), wl.As<std::uint16_t>(),
                    bl.As<std::uint16_t>(), out_mod->As<std::uint16_t>(), 1, rl,
                    cl, stream, error)) {
      return false;
    }
    (void)hipStreamSynchronize(stream);
    return true;
  };

  DeviceBuffer v_adaln, a_adaln, v_emb, a_emb;
  if (!compute_adaln(p + "adaln_single.", kVideoDim, 9, &v_adaln, &v_emb) ||
      !compute_adaln(p + "audio_adaln_single.", kAudioDim, 9, &a_adaln,
                     &a_emb)) {
    return false;
  }
  const bool has_prompt_adaln =
      inventory.FindTensor(p + "prompt_adaln_single.linear.weight") != nullptr;
  DeviceBuffer v_prompt_adaln, a_prompt_adaln;
  if (has_prompt_adaln) {
    if (!compute_adaln(p + "prompt_adaln_single.", kVideoDim, 2,
                       &v_prompt_adaln) ||
        !compute_adaln(p + "audio_prompt_adaln_single.", kAudioDim, 2,
                       &a_prompt_adaln)) {
      return false;
    }
  }
  const bool has_av_ca_adaln =
      inventory.dit_config().use_audio_video_cross_attention &&
      inventory.FindTensor(
          p + "av_ca_video_scale_shift_adaln_single.linear.weight") != nullptr;
  DeviceBuffer av_v_ss_adaln, av_a2v_gate_adaln, av_a_ss_adaln,
      av_v2a_gate_adaln;
  if (has_av_ca_adaln) {
    if (!compute_adaln(p + "av_ca_video_scale_shift_adaln_single.", kVideoDim,
                       4, &av_v_ss_adaln) ||
        !compute_adaln(p + "av_ca_a2v_gate_adaln_single.", kVideoDim, 1,
                       &av_a2v_gate_adaln) ||
        !compute_adaln(p + "av_ca_audio_scale_shift_adaln_single.", kAudioDim,
                       4, &av_a_ss_adaln) ||
        !compute_adaln(p + "av_ca_v2a_gate_adaln_single.", kAudioDim, 1,
                       &av_v2a_gate_adaln)) {
      return false;
    }
  }

  DeviceBuffer d_vnorm, d_anorm, d_vdelta, d_adelta, d_vmod, d_amod, d_ff;
  DeviceBuffer d_vpmod, d_apmod, d_vctx_mod, d_actx_mod, d_av_vmod, d_av_amod;
  if (!d_vnorm.Allocate(static_cast<std::size_t>(video_tokens) * kVideoDim * 2U,
                        error) ||
      !d_anorm.Allocate(static_cast<std::size_t>(audio_tokens) * kAudioDim * 2U,
                        error) ||
      !d_vdelta.Allocate(
          static_cast<std::size_t>(video_tokens) * kVideoDim * 2U, error) ||
      !d_adelta.Allocate(
          static_cast<std::size_t>(audio_tokens) * kAudioDim * 2U, error) ||
      !d_vmod.Allocate(9ULL * kVideoDim * 2U, error) ||
      !d_amod.Allocate(9ULL * kAudioDim * 2U, error) ||
      !d_vpmod.Allocate(2ULL * kVideoDim * 2U, error) ||
      !d_apmod.Allocate(2ULL * kAudioDim * 2U, error) ||
      !d_vctx_mod.Allocate(
          static_cast<std::size_t>(cond.video_ctx_len) * kVideoDim * 2U,
          error) ||
      !d_actx_mod.Allocate(
          static_cast<std::size_t>(cond.audio_ctx_len) * kAudioDim * 2U,
          error) ||
      !d_av_vmod.Allocate(5ULL * kVideoDim * 2U, error) ||
      !d_av_amod.Allocate(5ULL * kAudioDim * 2U, error) ||
      !d_ff.Allocate(
          static_cast<std::size_t>(std::max(video_tokens, audio_tokens)) *
              16384ULL * 2U,
          error)) {
    return false;
  }

  DitScratch sc;
  for (int b = 0; b < inventory.dit_config().num_layers; ++b) {
    const std::string bp = p + "transformer_blocks." + std::to_string(b) + ".";
    if (!UploadTensorBf16(inventory, bp + "scale_shift_table", &sc.v_tbl,
                          stream, error) ||
        !UploadTensorBf16(inventory, bp + "audio_scale_shift_table", &sc.a_tbl,
                          stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 9),
                       dim3(256), 0, stream, v_adaln.As<std::uint16_t>(),
                       sc.v_tbl.As<std::uint16_t>(),
                       d_vmod.As<std::uint16_t>(), 9, kVideoDim);
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 9),
                       dim3(256), 0, stream, a_adaln.As<std::uint16_t>(),
                       sc.a_tbl.As<std::uint16_t>(),
                       d_amod.As<std::uint16_t>(), 9, kAudioDim);

    const std::uint16_t* vm = d_vmod.As<std::uint16_t>();
    const std::uint16_t* am = d_amod.As<std::uint16_t>();

    // Video & Audio self-attention
    hipLaunchKernelGGL(ModulateNormKernel, dim3(video_tokens), dim3(256), 0,
                       stream, d_vx.As<std::uint16_t>(), vm, vm + kVideoDim,
                       d_vnorm.As<std::uint16_t>(), video_tokens, kVideoDim,
                       kNormEps);
    if (!RunAttnBlock(inventory, handle, bp + "attn1.", is_im,
                      lora_map, lokr_map, d_vnorm.As<std::uint16_t>(),
                      video_tokens, kVideoDim, d_vnorm.As<std::uint16_t>(),
                      video_tokens, kVideoDim, kVideoHeadDim,
                      RopeMode::k3DSplit, t_lat, h_lat, w_lat,
                      d_vdelta.As<std::uint16_t>(), &sc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kVideoDim + 31) / 32, (video_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_vx.As<std::uint16_t>(),
                       d_vdelta.As<std::uint16_t>(), vm + 2 * kVideoDim,
                       video_tokens, kVideoDim);

    hipLaunchKernelGGL(ModulateNormKernel, dim3(audio_tokens), dim3(256), 0,
                       stream, d_ax.As<std::uint16_t>(), am, am + kAudioDim,
                       d_anorm.As<std::uint16_t>(), audio_tokens, kAudioDim,
                       kNormEps);
    if (!RunAttnBlock(inventory, handle, bp + "audio_attn1.", is_im, lora_map,
                      lokr_map, d_anorm.As<std::uint16_t>(), audio_tokens,
                      kAudioDim, d_anorm.As<std::uint16_t>(), audio_tokens,
                      kAudioDim, kAudioHeadDim, RopeMode::k1D, 0, 0, 0,
                      d_adelta.As<std::uint16_t>(), &sc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                       d_adelta.As<std::uint16_t>(), am + 2 * kAudioDim,
                       audio_tokens, kAudioDim);

    // Text cross-attention (attn2 & audio_attn2)
    const std::uint16_t* v_kv = cond.video_prompt.As<std::uint16_t>();
    const std::uint16_t* a_kv = cond.audio_prompt.As<std::uint16_t>();
    if (has_prompt_adaln &&
        inventory.FindTensor(bp + "prompt_scale_shift_table") &&
        inventory.FindTensor(bp + "audio_prompt_scale_shift_table")) {
      if (!UploadTensorBf16(inventory, bp + "prompt_scale_shift_table",
                            &sc.vp_tbl, stream, error) ||
          !UploadTensorBf16(inventory, bp + "audio_prompt_scale_shift_table",
                            &sc.ap_tbl, stream, error)) {
        return false;
      }
      hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 2),
                         dim3(256), 0, stream,
                         v_prompt_adaln.As<std::uint16_t>(),
                         sc.vp_tbl.As<std::uint16_t>(),
                         d_vpmod.As<std::uint16_t>(), 2, kVideoDim);
      hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 2),
                         dim3(256), 0, stream,
                         a_prompt_adaln.As<std::uint16_t>(),
                         sc.ap_tbl.As<std::uint16_t>(),
                         d_apmod.As<std::uint16_t>(), 2, kAudioDim);
      const std::uint16_t* vpm = d_vpmod.As<std::uint16_t>();
      const std::uint16_t* apm = d_apmod.As<std::uint16_t>();
      hipLaunchKernelGGL(
          ModulateNoNormKernel,
          dim3((kVideoDim + 31) / 32, (cond.video_ctx_len + 7) / 8),
          dim3(32, 8), 0, stream, v_kv, vpm, vpm + kVideoDim,
          d_vctx_mod.As<std::uint16_t>(), cond.video_ctx_len, kVideoDim);
      hipLaunchKernelGGL(
          ModulateNoNormKernel,
          dim3((kAudioDim + 31) / 32, (cond.audio_ctx_len + 7) / 8),
          dim3(32, 8), 0, stream, a_kv, apm, apm + kAudioDim,
          d_actx_mod.As<std::uint16_t>(), cond.audio_ctx_len, kAudioDim);
      v_kv = d_vctx_mod.As<std::uint16_t>();
      a_kv = d_actx_mod.As<std::uint16_t>();
    }

    const std::uint16_t* v_attn2_q = d_vx.As<std::uint16_t>();
    const std::uint16_t* v_attn2_gate = nullptr;
    if (inventory.dit_config().cross_attention_adaln) {
      hipLaunchKernelGGL(ModulateNormKernel, dim3(video_tokens), dim3(256), 0,
                         stream, d_vx.As<std::uint16_t>(), vm + 6 * kVideoDim,
                         vm + 7 * kVideoDim, d_vnorm.As<std::uint16_t>(),
                         video_tokens, kVideoDim, kNormEps);
      v_attn2_q = d_vnorm.As<std::uint16_t>();
      v_attn2_gate = vm + 8 * kVideoDim;
    }
    if (!RunAttnBlock(inventory, handle, bp + "attn2.", is_im, lora_map,
                      lokr_map, v_attn2_q, video_tokens, kVideoDim, v_kv,
                      cond.video_ctx_len, kVideoDim, kVideoHeadDim,
                      RopeMode::kNone, 0, 0, 0, d_vdelta.As<std::uint16_t>(),
                      &sc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kVideoDim + 31) / 32, (video_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_vx.As<std::uint16_t>(),
                       d_vdelta.As<std::uint16_t>(), v_attn2_gate, video_tokens,
                       kVideoDim);

    const std::uint16_t* a_attn2_q = d_ax.As<std::uint16_t>();
    const std::uint16_t* a_attn2_gate = nullptr;
    if (inventory.dit_config().cross_attention_adaln) {
      hipLaunchKernelGGL(ModulateNormKernel, dim3(audio_tokens), dim3(256), 0,
                         stream, d_ax.As<std::uint16_t>(), am + 6 * kAudioDim,
                         am + 7 * kAudioDim, d_anorm.As<std::uint16_t>(),
                         audio_tokens, kAudioDim, kNormEps);
      a_attn2_q = d_anorm.As<std::uint16_t>();
      a_attn2_gate = am + 8 * kAudioDim;
    }
    if (!RunAttnBlock(inventory, handle, bp + "audio_attn2.", is_im, lora_map,
                      lokr_map, a_attn2_q, audio_tokens, kAudioDim, a_kv,
                      cond.audio_ctx_len, kAudioDim, kAudioHeadDim,
                      RopeMode::kNone, 0, 0, 0, d_adelta.As<std::uint16_t>(),
                      &sc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                       d_adelta.As<std::uint16_t>(), a_attn2_gate, audio_tokens,
                       kAudioDim);

    // Bidirectional Audio-Video Cross-Attention
    if (inventory.dit_config().use_audio_video_cross_attention) {
      const std::uint16_t* a2v_vq = d_vx.As<std::uint16_t>();
      const std::uint16_t* a2v_ak = d_ax.As<std::uint16_t>();
      const std::uint16_t* a2v_gate = nullptr;
      const std::uint16_t* v2a_aq = d_ax.As<std::uint16_t>();
      const std::uint16_t* v2a_vk = d_vx.As<std::uint16_t>();
      const std::uint16_t* v2a_gate = nullptr;
      if (has_av_ca_adaln &&
          inventory.FindTensor(bp + "scale_shift_table_a2v_ca_video") &&
          inventory.FindTensor(bp + "scale_shift_table_a2v_ca_audio")) {
        if (!UploadTensorBf16(inventory, bp + "scale_shift_table_a2v_ca_video",
                              &sc.av_v_tbl, stream, error) ||
            !UploadTensorBf16(inventory, bp + "scale_shift_table_a2v_ca_audio",
                              &sc.av_a_tbl, stream, error) ||
            !sc.d_av_vn2.Allocate(
                static_cast<std::size_t>(video_tokens) * kVideoDim * 2U,
                error) ||
            !sc.d_av_an2.Allocate(
                static_cast<std::size_t>(audio_tokens) * kAudioDim * 2U,
                error)) {
          return false;
        }
        hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 4),
                           dim3(256), 0, stream,
                           av_v_ss_adaln.As<std::uint16_t>(),
                           sc.av_v_tbl.As<std::uint16_t>(),
                           d_av_vmod.As<std::uint16_t>(), 4, kVideoDim);
        hipLaunchKernelGGL(
            AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 1), dim3(256), 0,
            stream, av_a2v_gate_adaln.As<std::uint16_t>(),
            sc.av_v_tbl.As<std::uint16_t>() + 4 * kVideoDim,
            d_av_vmod.As<std::uint16_t>() + 4 * kVideoDim, 1, kVideoDim);
        hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 4),
                           dim3(256), 0, stream,
                           av_a_ss_adaln.As<std::uint16_t>(),
                           sc.av_a_tbl.As<std::uint16_t>(),
                           d_av_amod.As<std::uint16_t>(), 4, kAudioDim);
        hipLaunchKernelGGL(
            AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 1), dim3(256), 0,
            stream, av_v2a_gate_adaln.As<std::uint16_t>(),
            sc.av_a_tbl.As<std::uint16_t>() + 4 * kAudioDim,
            d_av_amod.As<std::uint16_t>() + 4 * kAudioDim, 1, kAudioDim);
        const std::uint16_t* avm = d_av_vmod.As<std::uint16_t>();
        const std::uint16_t* aam = d_av_amod.As<std::uint16_t>();
        // slots 0,1 = shift,scale for CA (a2v Q / v2a Q); slots 2,3 = shift,scale for other modality K/V; slot 4 = gate
        hipLaunchKernelGGL(ModulateNormKernel, dim3(video_tokens), dim3(256), 0,
                           stream, d_vx.As<std::uint16_t>(), avm,
                           avm + kVideoDim, d_vnorm.As<std::uint16_t>(),
                           video_tokens, kVideoDim, kNormEps);
        hipLaunchKernelGGL(ModulateNormKernel, dim3(audio_tokens), dim3(256), 0,
                           stream, d_ax.As<std::uint16_t>(), aam + 2 * kAudioDim,
                           aam + 3 * kAudioDim, d_anorm.As<std::uint16_t>(),
                           audio_tokens, kAudioDim, kNormEps);
        hipLaunchKernelGGL(ModulateNormKernel, dim3(audio_tokens), dim3(256), 0,
                           stream, d_ax.As<std::uint16_t>(), aam,
                           aam + kAudioDim, sc.d_av_an2.As<std::uint16_t>(),
                           audio_tokens, kAudioDim, kNormEps);
        hipLaunchKernelGGL(ModulateNormKernel, dim3(video_tokens), dim3(256), 0,
                           stream, d_vx.As<std::uint16_t>(), avm + 2 * kVideoDim,
                           avm + 3 * kVideoDim, sc.d_av_vn2.As<std::uint16_t>(),
                           video_tokens, kVideoDim, kNormEps);
        a2v_vq = d_vnorm.As<std::uint16_t>();
        a2v_ak = d_anorm.As<std::uint16_t>();
        a2v_gate = avm + 4 * kVideoDim;
        v2a_aq = sc.d_av_an2.As<std::uint16_t>();
        v2a_vk = sc.d_av_vn2.As<std::uint16_t>();
        v2a_gate = aam + 4 * kAudioDim;
      }
      if (!RunAttnBlock(inventory, handle, bp + "audio_to_video_attn.", is_im,
                        lora_map, lokr_map, a2v_vq, video_tokens, kVideoDim,
                        a2v_ak, audio_tokens, kAudioDim, kAudioHeadDim,
                        RopeMode::kNone, 0, 0, 0,
                        d_vdelta.As<std::uint16_t>(), &sc, stream, error) ||
          !RunAttnBlock(inventory, handle, bp + "video_to_audio_attn.", is_im,
                        lora_map, lokr_map, v2a_aq, audio_tokens, kAudioDim,
                        v2a_vk, video_tokens, kVideoDim, kAudioHeadDim,
                        RopeMode::kNone, 0, 0, 0,
                        d_adelta.As<std::uint16_t>(), &sc, stream, error)) {
        return false;
      }
      hipLaunchKernelGGL(GatedResidualAddKernel,
                         dim3((kVideoDim + 31) / 32, (video_tokens + 7) / 8),
                         dim3(32, 8), 0, stream, d_vx.As<std::uint16_t>(),
                         d_vdelta.As<std::uint16_t>(), a2v_gate, video_tokens,
                         kVideoDim);
      hipLaunchKernelGGL(GatedResidualAddKernel,
                         dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                         dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                         d_adelta.As<std::uint16_t>(), v2a_gate, audio_tokens,
                         kAudioDim);
    }

    // Video & Audio Feed-Forward
    auto run_ff = [&](const std::string& fp, std::uint16_t* x_buf,
                      std::uint16_t* norm_buf, std::uint16_t* delta_buf,
                      const std::uint16_t* mod_base, int toks, int dim) {
      hipLaunchKernelGGL(ModulateNormKernel, dim3(toks), dim3(256), 0, stream,
                         x_buf, mod_base + 3 * dim, mod_base + 4 * dim,
                         norm_buf, toks, dim, kNormEps);
      const auto* f0 = inventory.FindTensor(fp + "net.0.proj.weight");
      const auto* f2 = inventory.FindTensor(fp + "net.2.weight");
      if (!f0 || !f2) return false;
      int r0 = 0, c0 = 0, r2 = 0, c2 = 0;
      if (!UploadAndDequantLinearWeight(inventory, *f0, is_im, lora_map,
                                        lokr_map, &sc.w_ff0, &r0, &c0, stream,
                                        error) ||
          !UploadAndDequantLinearWeight(inventory, *f2, is_im, lora_map,
                                        lokr_map, &sc.w_ff2, &r2, &c2, stream,
                                        error)) {
        return false;
      }
      const bool has_b0 = inventory.FindTensor(fp + "net.0.proj.bias") != nullptr;
      const bool has_b2 = inventory.FindTensor(fp + "net.2.bias") != nullptr;
      if (has_b0) {
        (void)UploadTensorBf16(inventory, fp + "net.0.proj.bias", &sc.b_ff0,
                               stream, error);
      }
      if (has_b2) {
        (void)UploadTensorBf16(inventory, fp + "net.2.bias", &sc.b_ff2, stream,
                               error);
      }
      if (!LinearBf16(handle, norm_buf, sc.w_ff0.As<std::uint16_t>(),
                      has_b0 ? sc.b_ff0.As<std::uint16_t>() : nullptr,
                      d_ff.As<std::uint16_t>(), toks, r0, c0, stream, error)) {
        return false;
      }
      const std::size_t elems = static_cast<std::size_t>(toks) * r0;
      hipLaunchKernelGGL(GeluApproxKernel,
                         dim3(static_cast<unsigned>((elems + 255U) / 256U)),
                         dim3(256), 0, stream, d_ff.As<std::uint16_t>(), elems);
      if (!LinearBf16(handle, d_ff.As<std::uint16_t>(),
                      sc.w_ff2.As<std::uint16_t>(),
                      has_b2 ? sc.b_ff2.As<std::uint16_t>() : nullptr,
                      delta_buf, toks, r2, c2, stream, error)) {
        return false;
      }
      hipLaunchKernelGGL(GatedResidualAddKernel,
                         dim3((dim + 31) / 32, (toks + 7) / 8), dim3(32, 8), 0,
                         stream, x_buf, delta_buf, mod_base + 5 * dim, toks,
                         dim);
      return true;
    };

    if (!run_ff(bp + "ff.", d_vx.As<std::uint16_t>(),
                d_vnorm.As<std::uint16_t>(), d_vdelta.As<std::uint16_t>(), vm,
                video_tokens, kVideoDim) ||
        !run_ff(bp + "audio_ff.", d_ax.As<std::uint16_t>(),
                d_anorm.As<std::uint16_t>(), d_adelta.As<std::uint16_t>(), am,
                audio_tokens, kAudioDim)) {
      return false;
    }
    if ((b & 3) == 3) {
      (void)hipStreamSynchronize(stream);
    }
  }

  // Final proj_out & audio_proj_out
  const auto* vout_desc = inventory.FindTensor(p + "proj_out.weight");
  const auto* aout_desc = inventory.FindTensor(p + "audio_proj_out.weight");
  if (!vout_desc || !aout_desc) {
    if (error != nullptr) *error = "missing proj_out weights";
    return false;
  }
  DeviceBuffer w_vo, b_vo, w_ao, b_ao;
  int vor = 0, voc = 0, aor = 0, aoc = 0;
  if (!UploadAndDequantLinearWeight(inventory, *vout_desc, false, lora_map,
                                    lokr_map, &w_vo, &vor, &voc, stream,
                                    error) ||
      !UploadTensorBf16(inventory, p + "proj_out.bias", &b_vo, stream, error) ||
      !UploadAndDequantLinearWeight(inventory, *aout_desc, false, lora_map,
                                    lokr_map, &w_ao, &aor, &aoc, stream,
                                    error) ||
      !UploadTensorBf16(inventory, p + "audio_proj_out.bias", &b_ao, stream,
                        error)) {
    return false;
  }
  if (inventory.FindTensor(p + "scale_shift_table") &&
      inventory.FindTensor(p + "audio_scale_shift_table")) {
    DeviceBuffer v_out_tbl, a_out_tbl, v_out_mod, a_out_mod;
    if (!UploadTensorBf16(inventory, p + "scale_shift_table", &v_out_tbl,
                          stream, error) ||
        !UploadTensorBf16(inventory, p + "audio_scale_shift_table", &a_out_tbl,
                          stream, error) ||
        !v_out_mod.Allocate(2ULL * kVideoDim * 2U, error) ||
        !a_out_mod.Allocate(2ULL * kAudioDim * 2U, error)) {
      return false;
    }
    // Replicate embedded_timestep [dim] into both shift and scale slots + table
    DeviceBuffer v_emb2, a_emb2;
    if (!v_emb2.Allocate(2ULL * kVideoDim * 2U, error) ||
        !a_emb2.Allocate(2ULL * kAudioDim * 2U, error) ||
        hipMemcpyAsync(v_emb2.ptr, v_emb.ptr, kVideoDim * 2U,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(v_emb2.As<std::uint16_t>() + kVideoDim, v_emb.ptr,
                       kVideoDim * 2U, hipMemcpyDeviceToDevice, stream) !=
            hipSuccess ||
        hipMemcpyAsync(a_emb2.ptr, a_emb.ptr, kAudioDim * 2U,
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(a_emb2.As<std::uint16_t>() + kAudioDim, a_emb.ptr,
                       kAudioDim * 2U, hipMemcpyDeviceToDevice, stream) !=
            hipSuccess) {
      return false;
    }
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 2),
                       dim3(256), 0, stream, v_emb2.As<std::uint16_t>(),
                       v_out_tbl.As<std::uint16_t>(),
                       v_out_mod.As<std::uint16_t>(), 2, kVideoDim);
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 2),
                       dim3(256), 0, stream, a_emb2.As<std::uint16_t>(),
                       a_out_tbl.As<std::uint16_t>(),
                       a_out_mod.As<std::uint16_t>(), 2, kAudioDim);
    hipLaunchKernelGGL(ModulateNormKernel, dim3(video_tokens), dim3(256), 0,
                       stream, d_vx.As<std::uint16_t>(),
                       v_out_mod.As<std::uint16_t>(),
                       v_out_mod.As<std::uint16_t>() + kVideoDim,
                       d_vnorm.As<std::uint16_t>(), video_tokens, kVideoDim,
                       kNormEps);
    hipLaunchKernelGGL(ModulateNormKernel, dim3(audio_tokens), dim3(256), 0,
                       stream, d_ax.As<std::uint16_t>(),
                       a_out_mod.As<std::uint16_t>(),
                       a_out_mod.As<std::uint16_t>() + kAudioDim,
                       d_anorm.As<std::uint16_t>(), audio_tokens, kAudioDim,
                       kNormEps);
    (void)hipStreamSynchronize(stream);
  } else {
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(video_tokens), dim3(256), 0,
                       stream, d_vx.As<std::uint16_t>(), nullptr,
                       d_vnorm.As<std::uint16_t>(), video_tokens, kVideoDim,
                       kNormEps);
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(audio_tokens), dim3(256), 0,
                       stream, d_ax.As<std::uint16_t>(), nullptr,
                       d_anorm.As<std::uint16_t>(), audio_tokens, kAudioDim,
                       kNormEps);
  }
  if (!LinearBf16(handle, d_vnorm.As<std::uint16_t>(), w_vo.As<std::uint16_t>(),
                  b_vo.As<std::uint16_t>(), out_video_vel_bf16, video_tokens,
                  vor, voc, stream, error) ||
      !LinearBf16(handle, d_anorm.As<std::uint16_t>(), w_ao.As<std::uint16_t>(),
                  b_ao.As<std::uint16_t>(), out_audio_vel_bf16, audio_tokens,
                  aor, aoc, stream, error)) {
    return false;
  }
  (void)hipStreamSynchronize(stream);
  return true;
}

}  // namespace gufo::ltx_25
