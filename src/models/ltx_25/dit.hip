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
  const float x0 = Bf16ToFloat(x[base + 2 * pair]);
  const float x1 = Bf16ToFloat(x[base + 2 * pair + 1]);
  x[base + 2 * pair] = FloatToBf16(x0 * c - x1 * s);
  x[base + 2 * pair + 1] = FloatToBf16(x0 * s + x1 * c);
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
  const float v0 = Bf16ToFloat(x[base + 2 * pair]);
  const float v1 = Bf16ToFloat(x[base + 2 * pair + 1]);
  x[base + 2 * pair] = FloatToBf16(v0 * c - v1 * s);
  x[base + 2 * pair + 1] = FloatToBf16(v0 * s + v1 * c);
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

  extern __shared__ float smem[];
  if (tid == 0) {
    float max_sc = -1.0e30F;
    for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
      const std::size_t k_base =
          (static_cast<std::size_t>(k_pos) * num_heads + h) * head_dim;
      float dot = 0.0F;
      for (int d = 0; d < head_dim; ++d) {
        dot += Bf16ToFloat(q[q_base + d]) * Bf16ToFloat(k[k_base + d]);
      }
      const float sc = dot * scale;
      smem[k_pos] = sc;
      if (sc > max_sc) max_sc = sc;
    }
    float sum = 0.0F;
    for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
      const float p = expf(smem[k_pos] - max_sc);
      smem[k_pos] = p;
      sum += p;
    }
    const float inv = sum > 0.0F ? 1.0F / sum : 0.0F;
    for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
      smem[k_pos] *= inv;
    }
  }
  __syncthreads();

  for (int d = tid; d < head_dim; d += blockDim.x) {
    float acc = 0.0F;
    for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
      const std::size_t v_base =
          (static_cast<std::size_t>(k_pos) * num_heads + h) * head_dim;
      acc += smem[k_pos] * Bf16ToFloat(v[v_base + d]);
    }
    out[q_base + d] = FloatToBf16(acc);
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

__global__ void AddAdaLnTableKernel(const std::uint16_t* mod_proj,
                                    const std::uint16_t* table,
                                    std::uint16_t* out, int slots, int dim) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int s = static_cast<int>(blockIdx.y);
  if (s >= slots || d >= dim) return;
  const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
  out[idx] = FloatToBf16(Bf16ToFloat(mod_proj[idx]) + Bf16ToFloat(table[idx]));
}

bool RunAttnBlock(const ModelInventory& inv, rocblas_handle handle,
                  const std::string& pfx, bool is_input_major,
                  const LoraTargetMap* lora_map, const LokrTargetMap* lokr_map,
                  const std::uint16_t* q_in, int q_len, int q_dim,
                  const std::uint16_t* kv_in, int kv_len, int kv_dim,
                  int head_dim, bool rope_3d, int t_lat, int h_lat, int w_lat,
                  std::uint16_t* out, hipStream_t stream, std::string* error) {
  const auto* q_desc = inv.FindTensor(pfx + "to_q.weight");
  const auto* k_desc = inv.FindTensor(pfx + "to_k.weight");
  const auto* v_desc = inv.FindTensor(pfx + "to_v.weight");
  const auto* o_desc = inv.FindTensor(pfx + "to_out.0.weight");
  if (!q_desc || !k_desc || !v_desc || !o_desc) {
    if (error != nullptr) *error = "missing attention weights under " + pfx;
    return false;
  }
  DeviceBuffer w_q, w_k, w_v, w_o, b_q, b_k, b_v, b_o;
  DeviceBuffer norm_q, norm_k, w_gate, b_gate;
  int qr = 0, qc = 0, kr = 0, kc = 0, vr = 0, vc = 0, orow = 0, ocol = 0;
  if (!UploadAndDequantLinearWeight(inv, *q_desc, is_input_major, lora_map,
                                    lokr_map, &w_q, &qr, &qc, stream, error) ||
      !UploadAndDequantLinearWeight(inv, *k_desc, is_input_major, lora_map,
                                    lokr_map, &w_k, &kr, &kc, stream, error) ||
      !UploadAndDequantLinearWeight(inv, *v_desc, is_input_major, lora_map,
                                    lokr_map, &w_v, &vr, &vc, stream, error) ||
      !UploadAndDequantLinearWeight(inv, *o_desc, is_input_major, lora_map,
                                    lokr_map, &w_o, &orow, &ocol, stream,
                                    error)) {
    return false;
  }
  if (inv.FindTensor(pfx + "to_q.bias")) {
    (void)UploadTensorBf16(inv, pfx + "to_q.bias", &b_q, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_k.bias", &b_k, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_v.bias", &b_v, stream, error);
    (void)UploadTensorBf16(inv, pfx + "to_out.0.bias", &b_o, stream, error);
  }
  (void)UploadTensorBf16(inv, pfx + "q_norm.weight", &norm_q, stream, error);
  (void)UploadTensorBf16(inv, pfx + "k_norm.weight", &norm_k, stream, error);

  DeviceBuffer d_q, d_k, d_v, d_attn;
  if (!d_q.Allocate(static_cast<std::size_t>(q_len) * qr * 2U, error) ||
      !d_k.Allocate(static_cast<std::size_t>(kv_len) * kr * 2U, error) ||
      !d_v.Allocate(static_cast<std::size_t>(kv_len) * vr * 2U, error) ||
      !d_attn.Allocate(static_cast<std::size_t>(q_len) * qr * 2U, error)) {
    return false;
  }
  if (!LinearBf16(handle, q_in, w_q.As<std::uint16_t>(),
                  b_q.As<std::uint16_t>(), d_q.As<std::uint16_t>(), q_len, qr,
                  qc, stream, error) ||
      !LinearBf16(handle, kv_in, w_k.As<std::uint16_t>(),
                  b_k.As<std::uint16_t>(), d_k.As<std::uint16_t>(), kv_len, kr,
                  kc, stream, error) ||
      !LinearBf16(handle, kv_in, w_v.As<std::uint16_t>(),
                  b_v.As<std::uint16_t>(), d_v.As<std::uint16_t>(), kv_len, vr,
                  vc, stream, error)) {
    return false;
  }
  if (norm_q.ptr != nullptr) {
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(q_len), dim3(256), 0,
                       stream, d_q.As<std::uint16_t>(),
                       norm_q.As<std::uint16_t>(), d_q.As<std::uint16_t>(),
                       q_len, qr, kNormEps);
  }
  if (norm_k.ptr != nullptr) {
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(kv_len), dim3(256), 0,
                       stream, d_k.As<std::uint16_t>(),
                       norm_k.As<std::uint16_t>(), d_k.As<std::uint16_t>(),
                       kv_len, kr, kNormEps);
  }
  const int inner_hd = qr / kNumHeads;
  const int half_hd = inner_hd / 2;
  if (rope_3d) {
    hipLaunchKernelGGL(ApplyRope3DSplitKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, q_len), dim3(32), 0,
                       stream, d_q.As<std::uint16_t>(), t_lat, h_lat, w_lat,
                       kNumHeads, inner_hd, 10000.0F);
    hipLaunchKernelGGL(ApplyRope3DSplitKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, kv_len), dim3(32),
                       0, stream, d_k.As<std::uint16_t>(), t_lat, h_lat, w_lat,
                       kNumHeads, inner_hd, 10000.0F);
  } else {
    hipLaunchKernelGGL(ApplyRope1DKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, q_len), dim3(32), 0,
                       stream, d_q.As<std::uint16_t>(), q_len, kNumHeads,
                       inner_hd, 10000.0F);
    hipLaunchKernelGGL(ApplyRope1DKernel,
                       dim3((half_hd + 31) / 32, kNumHeads, kv_len), dim3(32),
                       0, stream, d_k.As<std::uint16_t>(), kv_len, kNumHeads,
                       inner_hd, 10000.0F);
  }

  hipLaunchKernelGGL(FullAttentionKernel, dim3(q_len, kNumHeads), dim3(256),
                     static_cast<std::size_t>(kv_len) * sizeof(float), stream,
                     d_q.As<std::uint16_t>(), d_k.As<std::uint16_t>(),
                     d_v.As<std::uint16_t>(), d_attn.As<std::uint16_t>(), q_len,
                     kv_len, kNumHeads, inner_hd);

  if (const auto* gate_desc = inv.FindTensor(pfx + "to_gate_logits.weight")) {
    int gr = 0, gc = 0;
    if (!UploadAndDequantLinearWeight(inv, *gate_desc, is_input_major, lora_map,
                                      lokr_map, &w_gate, &gr, &gc, stream,
                                      error)) {
      return false;
    }
    (void)UploadTensorBf16(inv, pfx + "to_gate_logits.bias", &b_gate, stream,
                           error);
    DeviceBuffer d_gate;
    if (!d_gate.Allocate(static_cast<std::size_t>(q_len) * gr * 2U, error)) {
      return false;
    }
    if (!LinearBf16(handle, q_in, w_gate.As<std::uint16_t>(),
                    b_gate.As<std::uint16_t>(), d_gate.As<std::uint16_t>(),
                    q_len, gr, gc, stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(ApplyHeadGateKernel,
                       dim3((inner_hd + 31) / 32, kNumHeads, q_len), dim3(32),
                       0, stream, d_attn.As<std::uint16_t>(),
                       d_gate.As<std::uint16_t>(), q_len, kNumHeads, inner_hd);
  }

  (void)q_dim;
  (void)kv_dim;
  (void)head_dim;
  return LinearBf16(handle, d_attn.As<std::uint16_t>(),
                    w_o.As<std::uint16_t>(), b_o.As<std::uint16_t>(), out, q_len,
                    orow, ocol, stream, error);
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
  for (int b = 0; b < inv.dit_config().connector_num_layers; ++b) {
    const std::string bp =
        pfx + "transformer_1d_blocks." + std::to_string(b) + ".";
    hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(total_len), dim3(256), 0,
                       stream, out_ctx->As<std::uint16_t>(), nullptr,
                       d_norm.As<std::uint16_t>(), total_len, dim, kNormEps);
    if (!RunAttnBlock(inv, handle, bp + "attn1.", false, lora_map, lokr_map,
                      d_norm.As<std::uint16_t>(), total_len, dim,
                      d_norm.As<std::uint16_t>(), total_len, dim,
                      dim / kNumHeads, false, 0, 0, 0,
                      d_delta.As<std::uint16_t>(), stream, error)) {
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
  (void)hipStreamSynchronize(stream);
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
                           DeviceBuffer* out_mod) -> bool {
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
    hipLaunchKernelGGL(GeluApproxKernel, dim3((dim + 255) / 256), dim3(256), 0,
                       stream, d_t1.As<std::uint16_t>(), dim);
    if (!LinearBf16(handle, d_t1.As<std::uint16_t>(), w2.As<std::uint16_t>(),
                    b2.As<std::uint16_t>(), d_t2.As<std::uint16_t>(), 1, r2, c2,
                    stream, error) ||
        !LinearBf16(handle, d_t2.As<std::uint16_t>(), wl.As<std::uint16_t>(),
                    bl.As<std::uint16_t>(), out_mod->As<std::uint16_t>(), 1, rl,
                    cl, stream, error)) {
      return false;
    }
    return true;
  };

  DeviceBuffer v_adaln, a_adaln;
  if (!compute_adaln(p + "adaln_single.", kVideoDim, 9, &v_adaln) ||
      !compute_adaln(p + "audio_adaln_single.", kAudioDim, 9, &a_adaln)) {
    return false;
  }

  DeviceBuffer d_vnorm, d_anorm, d_vdelta, d_adelta, d_vmod, d_amod, d_ff;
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
      !d_ff.Allocate(
          static_cast<std::size_t>(std::max(video_tokens, audio_tokens)) *
              16384ULL * 2U,
          error)) {
    return false;
  }

  for (int b = 0; b < inventory.dit_config().num_layers; ++b) {
    const std::string bp = p + "transformer_blocks." + std::to_string(b) + ".";
    DeviceBuffer v_tbl, a_tbl;
    if (!UploadTensorBf16(inventory, bp + "scale_shift_table", &v_tbl, stream,
                          error) ||
        !UploadTensorBf16(inventory, bp + "audio_scale_shift_table", &a_tbl,
                          stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kVideoDim + 255) / 256, 9),
                       dim3(256), 0, stream, v_adaln.As<std::uint16_t>(),
                       v_tbl.As<std::uint16_t>(), d_vmod.As<std::uint16_t>(), 9,
                       kVideoDim);
    hipLaunchKernelGGL(AddAdaLnTableKernel, dim3((kAudioDim + 255) / 256, 9),
                       dim3(256), 0, stream, a_adaln.As<std::uint16_t>(),
                       a_tbl.As<std::uint16_t>(), d_amod.As<std::uint16_t>(), 9,
                       kAudioDim);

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
                      video_tokens, kVideoDim, kVideoHeadDim, true, t_lat,
                      h_lat, w_lat, d_vdelta.As<std::uint16_t>(), stream,
                      error)) {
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
                      kAudioDim, kAudioHeadDim, false, 0, 0, 0,
                      d_adelta.As<std::uint16_t>(), stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                       d_adelta.As<std::uint16_t>(), am + 2 * kAudioDim,
                       audio_tokens, kAudioDim);

    // Text cross-attention (attn2 & audio_attn2)
    if (!RunAttnBlock(inventory, handle, bp + "attn2.", is_im, lora_map,
                      lokr_map, d_vx.As<std::uint16_t>(), video_tokens,
                      kVideoDim, cond.video_prompt.As<std::uint16_t>(),
                      cond.video_ctx_len, kVideoDim, kVideoHeadDim, false, 0, 0,
                      0, d_vdelta.As<std::uint16_t>(), stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kVideoDim + 31) / 32, (video_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_vx.As<std::uint16_t>(),
                       d_vdelta.As<std::uint16_t>(), nullptr, video_tokens,
                       kVideoDim);

    if (!RunAttnBlock(inventory, handle, bp + "audio_attn2.", is_im, lora_map,
                      lokr_map, d_ax.As<std::uint16_t>(), audio_tokens,
                      kAudioDim, cond.audio_prompt.As<std::uint16_t>(),
                      cond.audio_ctx_len, kAudioDim, kAudioHeadDim, false, 0, 0,
                      0, d_adelta.As<std::uint16_t>(), stream, error)) {
      return false;
    }
    hipLaunchKernelGGL(GatedResidualAddKernel,
                       dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                       dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                       d_adelta.As<std::uint16_t>(), nullptr, audio_tokens,
                       kAudioDim);

    // Bidirectional Audio-Video Cross-Attention
    if (inventory.dit_config().use_audio_video_cross_attention) {
      if (!RunAttnBlock(inventory, handle, bp + "audio_to_video_attn.", is_im,
                        lora_map, lokr_map, d_vx.As<std::uint16_t>(),
                        video_tokens, kVideoDim, d_ax.As<std::uint16_t>(),
                        audio_tokens, kAudioDim, kAudioHeadDim, false, 0, 0, 0,
                        d_vdelta.As<std::uint16_t>(), stream, error) ||
          !RunAttnBlock(inventory, handle, bp + "video_to_audio_attn.", is_im,
                        lora_map, lokr_map, d_ax.As<std::uint16_t>(),
                        audio_tokens, kAudioDim, d_vx.As<std::uint16_t>(),
                        video_tokens, kVideoDim, kAudioHeadDim, false, 0, 0, 0,
                        d_adelta.As<std::uint16_t>(), stream, error)) {
        return false;
      }
      hipLaunchKernelGGL(GatedResidualAddKernel,
                         dim3((kVideoDim + 31) / 32, (video_tokens + 7) / 8),
                         dim3(32, 8), 0, stream, d_vx.As<std::uint16_t>(),
                         d_vdelta.As<std::uint16_t>(), nullptr, video_tokens,
                         kVideoDim);
      hipLaunchKernelGGL(GatedResidualAddKernel,
                         dim3((kAudioDim + 31) / 32, (audio_tokens + 7) / 8),
                         dim3(32, 8), 0, stream, d_ax.As<std::uint16_t>(),
                         d_adelta.As<std::uint16_t>(), nullptr, audio_tokens,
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
      DeviceBuffer w0, w2;
      int r0 = 0, c0 = 0, r2 = 0, c2 = 0;
      if (!UploadAndDequantLinearWeight(inventory, *f0, is_im, lora_map,
                                        lokr_map, &w0, &r0, &c0, stream,
                                        error) ||
          !UploadAndDequantLinearWeight(inventory, *f2, is_im, lora_map,
                                        lokr_map, &w2, &r2, &c2, stream,
                                        error)) {
        return false;
      }
      if (!LinearBf16(handle, norm_buf, w0.As<std::uint16_t>(), nullptr,
                      d_ff.As<std::uint16_t>(), toks, r0, c0, stream, error)) {
        return false;
      }
      const std::size_t elems = static_cast<std::size_t>(toks) * r0;
      hipLaunchKernelGGL(GeluApproxKernel,
                         dim3(static_cast<unsigned>((elems + 255U) / 256U)),
                         dim3(256), 0, stream, d_ff.As<std::uint16_t>(), elems);
      if (!LinearBf16(handle, d_ff.As<std::uint16_t>(), w2.As<std::uint16_t>(),
                      nullptr, delta_buf, toks, r2, c2, stream, error)) {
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
  hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(video_tokens), dim3(256), 0,
                     stream, d_vx.As<std::uint16_t>(), nullptr,
                     d_vnorm.As<std::uint16_t>(), video_tokens, kVideoDim,
                     kNormEps);
  hipLaunchKernelGGL(RmsNormPlainBf16Kernel, dim3(audio_tokens), dim3(256), 0,
                     stream, d_ax.As<std::uint16_t>(), nullptr,
                     d_anorm.As<std::uint16_t>(), audio_tokens, kAudioDim,
                     kNormEps);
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
