#include "ear_vae2_decoder.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "decoder_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
// Keep temporary im2col/coset gather buffer <= 256 MiB (64M floats).
constexpr std::size_t kMaxColFloats = 64ULL << 20U;

void TConvKernelAndPad(int stride, int* k, int* pad) {
  *k = std::max(3, 2 * stride);
  *pad = (*k - stride) / 2;
}

bool UploadF32FromSafetensors(const SafetensorsFile& sf,
                              const std::string& name,
                              DeviceBuffer<float>* dst, hipStream_t stream,
                              std::string* error) {
  const TensorInfo* info = sf.GetInfo(name);
  if (info == nullptr) {
    if (error != nullptr)
      *error = "missing tensor '" + name + "'";
    return false;
  }
  const std::size_t n = info->NumElements();
  if (info->dtype == "F32") {
    const std::uint8_t* src = sf.TensorData(*info);
    if (src == nullptr || info->data_size != n * sizeof(float)) {
      if (error != nullptr)
        *error = "invalid F32 tensor payload for " + name;
      return false;
    }
    return dst->UploadAsync(reinterpret_cast<const float*>(src), n, stream,
                            error);
  }
  std::vector<float> tmp;
  if (!sf.ReadFloat32(name, &tmp, error))
    return false;
  return dst->Upload(tmp.data(), tmp.size(), error);
}

}  // namespace

bool EarVae2Decoder::LoadSnake(const SafetensorsFile& sf,
                               const std::string& prefix, SnakeParams* out,
                               std::string* error) {
  const TensorInfo* a_info = sf.GetInfo(prefix + ".alpha");
  const TensorInfo* ib_info = sf.GetInfo(prefix + ".inverse_beta");
  if (a_info == nullptr || ib_info == nullptr ||
      a_info->NumElements() != ib_info->NumElements() ||
      a_info->NumElements() == 0) {
    if (error != nullptr)
      *error = "invalid SnakeBeta shape at " + prefix;
    return false;
  }
  out->size = static_cast<int>(a_info->NumElements());
  const hipStream_t stream = HipContext::Instance().stream();
  return UploadF32FromSafetensors(sf, prefix + ".alpha", &out->alpha, stream,
                                  error) &&
         UploadF32FromSafetensors(sf, prefix + ".inverse_beta", &out->inv_beta,
                                  stream, error);
}

bool EarVae2Decoder::LoadConv(const SafetensorsFile& sf,
                              const std::string& prefix, int pad_h, int pad_w,
                              Conv2dWeights* out, std::string* error) {
  const TensorInfo* w_info = sf.GetInfo(prefix + ".weight");
  const TensorInfo* b_info = sf.GetInfo(prefix + ".bias");
  if (w_info == nullptr || b_info == nullptr) {
    if (error != nullptr)
      *error = "missing weight/bias tensor at " + prefix;
    return false;
  }
  if (w_info->shape.size() == 2) {
    out->c_out = static_cast<int>(w_info->shape[0]);
    out->c_in = static_cast<int>(w_info->shape[1]);
    out->k_h = 1;
    out->k_w = 1;
  } else if (w_info->shape.size() == 4) {
    // Stored as [c_out, k_h, k_w, c_in] in decoder/weights.safetensors.
    out->c_out = static_cast<int>(w_info->shape[0]);
    out->k_h = static_cast<int>(w_info->shape[1]);
    out->k_w = static_cast<int>(w_info->shape[2]);
    out->c_in = static_cast<int>(w_info->shape[3]);
  } else {
    if (error != nullptr)
      *error = "unsupported conv rank for " + prefix + ".weight";
    return false;
  }
  out->pad_h = pad_h;
  out->pad_w = pad_w;

  if (static_cast<int>(b_info->NumElements()) != out->c_out) {
    if (error != nullptr)
      *error = "bias size mismatch at " + prefix + ".bias";
    return false;
  }
  const hipStream_t stream = HipContext::Instance().stream();
  return UploadF32FromSafetensors(sf, prefix + ".weight", &out->weight, stream,
                                  error) &&
         UploadF32FromSafetensors(sf, prefix + ".bias", &out->bias, stream,
                                  error);
}

bool EarVae2Decoder::LoadTConv(const SafetensorsFile& sf,
                               const std::string& prefix, int s_h, int s_w,
                               int pad_h, int pad_w, TConvWeights* out,
                               std::string* error) {
  const TensorInfo* w_info = sf.GetInfo(prefix + ".weight");
  if (w_info == nullptr || w_info->shape.size() != 4) {
    if (error != nullptr)
      *error = "invalid transposed conv weight tensor " + prefix + ".weight";
    return false;
  }
  // Stored as [c_out, k_h, k_w, c_in].
  out->c_out = static_cast<int>(w_info->shape[0]);
  out->k_h = static_cast<int>(w_info->shape[1]);
  out->k_w = static_cast<int>(w_info->shape[2]);
  out->c_in = static_cast<int>(w_info->shape[3]);
  out->s_h = s_h;
  out->s_w = s_w;
  out->pad_h = pad_h;
  out->pad_w = pad_w;

  const hipStream_t stream = HipContext::Instance().stream();
  if (!UploadF32FromSafetensors(sf, prefix + ".bias", &out->bias, stream,
                                error)) {
    return false;
  }

  const float* w_ptr = nullptr;
  std::vector<float> w_fallback;
  if (w_info->dtype == "F32") {
    const std::uint8_t* raw = sf.TensorData(*w_info);
    if (raw == nullptr ||
        w_info->data_size != w_info->NumElements() * sizeof(float)) {
      if (error != nullptr)
        *error = "invalid F32 payload for " + prefix + ".weight";
      return false;
    }
    w_ptr = reinterpret_cast<const float*>(raw);
  } else {
    if (!sf.ReadFloat32(prefix + ".weight", &w_fallback, error))
      return false;
    w_ptr = w_fallback.data();
  }

  out->cosets.clear();
  out->cosets.reserve(static_cast<std::size_t>(s_h) * s_w);
  for (int rh = 0; rh < s_h; ++rh) {
    const int kh0 = (rh + pad_h) % s_h;
    const int n_th = kh0 < out->k_h ? ((out->k_h - 1 - kh0) / s_h + 1) : 0;
    const int c_h = (rh + pad_h - kh0) / s_h;
    for (int rw = 0; rw < s_w; ++rw) {
      const int kw0 = (rw + pad_w) % s_w;
      const int n_tw = kw0 < out->k_w ? ((out->k_w - 1 - kw0) / s_w + 1) : 0;
      const int c_w = (rw + pad_w - kw0) / s_w;

      TConvCoset coset;
      coset.rh = rh;
      coset.rw = rw;
      coset.c_h = c_h;
      coset.c_w = c_w;
      coset.n_th = n_th;
      coset.n_tw = n_tw;

      const int k_rows = n_th * n_tw * out->c_in;
      std::vector<float> packed(static_cast<std::size_t>(out->c_out) * k_rows,
                                0.0f);
      for (int co = 0; co < out->c_out; ++co) {
        for (int th = 0; th < n_th; ++th) {
          const int kh = kh0 + th * s_h;
          for (int tw = 0; tw < n_tw; ++tw) {
            const int kw = kw0 + tw * s_w;
            const std::size_t src_off =
                ((static_cast<std::size_t>(co) * out->k_h + kh) * out->k_w +
                 kw) *
                out->c_in;
            const std::size_t dst_off =
                (static_cast<std::size_t>(co) * n_th * n_tw + th * n_tw + tw) *
                out->c_in;
            std::memcpy(packed.data() + dst_off, w_ptr + src_off,
                        static_cast<std::size_t>(out->c_in) * sizeof(float));
          }
        }
      }
      if (!coset.weight.Upload(packed.data(), packed.size(), error))
        return false;
      out->cosets.push_back(std::move(coset));
    }
  }
  return true;
}

bool EarVae2Decoder::LoadBlock(const SafetensorsFile& sf,
                               const std::string& prefix, int s_h, int s_w,
                               DecoderBlockWeights* out, std::string* error) {
  int kt = 0, pt = 0, kf = 0, pf = 0;
  TConvKernelAndPad(s_h, &kt, &pt);
  TConvKernelAndPad(s_w, &kf, &pf);

  if (!LoadSnake(sf, prefix + ".act", &out->act, error) ||
      !LoadConv(sf, prefix + ".conv1", 1, 1, &out->conv1, error) ||
      !LoadTConv(sf, prefix + ".transposed_conv", s_h, s_w, pt, pf, &out->tconv,
                 error)) {
    return false;
  }
  out->in_channels = out->conv1.c_in;
  out->out_channels = out->conv1.c_out;
  out->stride_t = s_h;
  out->stride_f = s_w;
  out->freq_bins = out->act.size;
  out->has_projection = sf.HasTensor(prefix + ".projection.weight");
  if (out->has_projection) {
    if (!LoadConv(sf, prefix + ".projection", 0, 0, &out->projection, error))
      return false;
  }
  return true;
}

bool EarVae2Decoder::Load(const std::string& decoder_dir,
                          const DecoderConfig& cfg, std::string* error) {
  loaded_ = false;
  cfg_ = cfg;

  if (!HipContext::Instance().EnsureReady(error))
    return false;

  SafetensorsFile sf;
  if (!sf.Open(decoder_dir + "/weights.safetensors", error))
    return false;
  sf.Prefault();

  if (!LoadSnake(sf, "bottleneck_block.act", &bn_act1_, error) ||
      !LoadConv(sf, "bottleneck_block.conv1", 0, 0, &bn_conv1_, error) ||
      !LoadSnake(sf, "bottleneck_block.act2", &bn_act2_, error) ||
      !LoadConv(sf, "bottleneck_block.conv2", 0, 0, &bn_conv2_, error) ||
      !LoadConv(sf, "bottleneck_block.shortcut", 0, 0, &bn_shortcut_, error)) {
    return false;
  }

  if (!LoadBlock(sf, "pre_split_block", 1, 1, &pre_split_, error))
    return false;

  struct StageSpec {
    int st;
    int sf;
  };
  const std::vector<StageSpec> specs = {
      {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2},
  };
  stream_.clear();
  stream_.resize(specs.size());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (!LoadBlock(sf, "decoder_stream." + std::to_string(i), specs[i].st,
                   specs[i].sf, &stream_[i], error)) {
      return false;
    }
  }

  if (!LoadConv(sf, "output_conv", 3, 3, &output_conv_, error))
    return false;

  // Periodic Hann window matching torch.hann_window(4096).
  std::vector<float> win(static_cast<std::size_t>(cfg_.fft_size), 0.0f);
  for (int n = 0; n < cfg_.fft_size; ++n) {
    win[static_cast<std::size_t>(n)] = static_cast<float>(
        0.5 * (1.0 - std::cos(2.0 * kPi * n / cfg_.fft_size)));
  }
  if (!hann_window_.Upload(win.data(), win.size(), error))
    return false;

  const hipError_t sync_err =
      hipStreamSynchronize(HipContext::Instance().stream());
  sf.ReleasePages();
  if (sync_err != hipSuccess) {
    if (error != nullptr)
      *error = std::string("decoder load hipStreamSynchronize failed: ") +
               hipGetErrorString(sync_err);
    return false;
  }

  loaded_ = true;
  return true;
}

bool EarVae2Decoder::RunConvTiled(const float* d_in, int in_h, int in_w,
                                  const Conv2dWeights& conv, float* d_out,
                                  std::string* error) {
  auto& hip = HipContext::Instance();
  const int plane_out = in_h * in_w;
  if (conv.k_h == 1 && conv.k_w == 1 && conv.pad_h == 0 && conv.pad_w == 0) {
    if (!hip.SpatialGemmF32(conv.weight.data(), d_in, d_out, conv.c_out,
                            conv.c_in, plane_out, plane_out, error)) {
      return false;
    }
    LaunchAddChannelBiasF32(d_out, conv.bias.data(), conv.c_out, plane_out,
                            hip.stream());
    return true;
  }

  const int k_rows = conv.k_h * conv.k_w * conv.c_in;
  const std::size_t row_floats =
      static_cast<std::size_t>(k_rows) * static_cast<std::size_t>(in_w);
  int tile_h =
      static_cast<int>(kMaxColFloats / std::max<std::size_t>(1, row_floats));
  tile_h = std::clamp(tile_h, 1, in_h);

  if (!ws_col_.EnsureCapacity(static_cast<std::size_t>(tile_h) * row_floats,
                              error)) {
    return false;
  }

  for (int h0 = 0; h0 < in_h; h0 += tile_h) {
    const int h1 = std::min(in_h, h0 + tile_h);
    const int m_pix = (h1 - h0) * in_w;
    LaunchIm2ColConv2dTileF32(d_in, ws_col_.data(), conv.c_in, in_h, in_w,
                              conv.k_h, conv.k_w, conv.pad_h, conv.pad_w, h0,
                              h1, hip.stream());
    float* d_out_tile = d_out + static_cast<std::size_t>(h0) * in_w;
    if (!hip.SpatialGemmF32(conv.weight.data(), ws_col_.data(), d_out_tile,
                            conv.c_out, k_rows, m_pix, plane_out, error)) {
      return false;
    }
  }
  LaunchAddChannelBiasF32(d_out, conv.bias.data(), conv.c_out, plane_out,
                          hip.stream());
  return true;
}

bool EarVae2Decoder::RunTConvCosets(const float* d_in, int in_h, int in_w,
                                    const TConvWeights& tconv, float* d_out,
                                    int out_h, int out_w, std::string* error) {
  auto& hip = HipContext::Instance();
  int max_k_rows = 1;
  for (const auto& cs : tconv.cosets) {
    max_k_rows = std::max(max_k_rows, cs.n_th * cs.n_tw * tconv.c_in);
  }
  const std::size_t row_col =
      static_cast<std::size_t>(max_k_rows) * static_cast<std::size_t>(in_w);
  const std::size_t row_y =
      static_cast<std::size_t>(tconv.c_out) * static_cast<std::size_t>(in_w);
  int tile_qh = static_cast<int>(kMaxColFloats /
                                 std::max<std::size_t>(1, row_col + row_y));
  tile_qh = std::clamp(tile_qh, 1, in_h);

  if (!ws_col_.EnsureCapacity(static_cast<std::size_t>(tile_qh) * row_col,
                              error) ||
      !ws_coset_y_.EnsureCapacity(static_cast<std::size_t>(tile_qh) * row_y,
                                  error)) {
    return false;
  }

  for (const auto& cs : tconv.cosets) {
    const int k_rows = cs.n_th * cs.n_tw * tconv.c_in;
    for (int qh0 = 0; qh0 < in_h; qh0 += tile_qh) {
      const int qh1 = std::min(in_h, qh0 + tile_qh);
      const int m_pix = (qh1 - qh0) * in_w;
      LaunchGatherTConvCosetTileF32(d_in, ws_col_.data(), tconv.c_in, in_h,
                                    in_w, cs.c_h, cs.c_w, cs.n_th, cs.n_tw, qh0,
                                    qh1, hip.stream());
      if (!hip.SpatialGemmF32(cs.weight.data(), ws_col_.data(),
                              ws_coset_y_.data(), tconv.c_out, k_rows, m_pix,
                              m_pix, error)) {
        return false;
      }
      LaunchScatterTConvCosetTileF32(ws_coset_y_.data(), tconv.bias.data(),
                                     d_out, tconv.c_out, in_w, out_h, out_w,
                                     tconv.s_h, tconv.s_w, cs.rh, cs.rw, qh0,
                                     qh1, hip.stream());
    }
  }
  return true;
}

bool EarVae2Decoder::RunBlock(const DecoderBlockWeights& blk, const float* d_in,
                              int in_t, int in_f, DeviceBuffer<float>* out_buf,
                              int* out_t, int* out_f, std::string* error) {
  auto& hip = HipContext::Instance();
  const int nt = in_t * blk.stride_t;
  const int nf = in_f * blk.stride_f;
  *out_t = nt;
  *out_f = nf;

  const std::size_t in_elems =
      static_cast<std::size_t>(blk.in_channels) * in_t * in_f;
  const std::size_t mid_elems =
      static_cast<std::size_t>(blk.out_channels) * in_t * in_f;
  const std::size_t out_elems =
      static_cast<std::size_t>(blk.out_channels) * nt * nf;

  if (!ws_shortcut_.EnsureCapacity(out_elems, error) ||
      !ws_act_.EnsureCapacity(std::max(in_elems, mid_elems), error) ||
      !ws_c_.EnsureCapacity(mid_elems, error) ||
      !out_buf->EnsureCapacity(out_elems, error)) {
    return false;
  }

  // Residual shortcut path: project to out_channels at low res, then nearest
  // upsample.
  if (blk.has_projection) {
    if (blk.stride_t == 1 && blk.stride_f == 1) {
      if (!RunConvTiled(d_in, in_t, in_f, blk.projection, ws_shortcut_.data(),
                        error)) {
        return false;
      }
    } else {
      if (!RunConvTiled(d_in, in_t, in_f, blk.projection, ws_c_.data(), error))
        return false;
      LaunchNearestUpsample2dF32(ws_c_.data(), ws_shortcut_.data(),
                                 blk.out_channels, in_t, in_f, blk.stride_t,
                                 blk.stride_f, hip.stream());
    }
  } else if (blk.stride_t == 1 && blk.stride_f == 1) {
    const hipError_t herr =
        hipMemcpyAsync(ws_shortcut_.data(), d_in, in_elems * sizeof(float),
                       hipMemcpyDeviceToDevice, hip.stream());
    if (herr != hipSuccess) {
      if (error != nullptr)
        *error = "hipMemcpyAsync shortcut failed";
      return false;
    }
  } else {
    LaunchNearestUpsample2dF32(d_in, ws_shortcut_.data(), blk.in_channels, in_t,
                               in_f, blk.stride_t, blk.stride_f, hip.stream());
  }

  // Main path: act(x) -> conv1 -> act(h1) -> transposed_conv -> + shortcut.
  LaunchSnakeBeta2dFreqF32(d_in, blk.act.alpha.data(), blk.act.inv_beta.data(),
                           ws_act_.data(), blk.in_channels, in_t, in_f,
                           hip.stream());
  if (!RunConvTiled(ws_act_.data(), in_t, in_f, blk.conv1, ws_c_.data(), error))
    return false;
  LaunchSnakeBeta2dFreqF32(ws_c_.data(), blk.act.alpha.data(),
                           blk.act.inv_beta.data(), ws_act_.data(),
                           blk.out_channels, in_t, in_f, hip.stream());
  if (!RunTConvCosets(ws_act_.data(), in_t, in_f, blk.tconv, out_buf->data(),
                      nt, nf, error)) {
    return false;
  }
  LaunchAddF32(out_buf->data(), ws_shortcut_.data(), out_buf->data(), out_elems,
               hip.stream());
  return true;
}

bool EarVae2Decoder::RunBranch(const float* d_branch_in, int t0, int f0,
                               DeviceBuffer<float>* spec_out,
                               std::string* error) {
  int cur_t = t0;
  int cur_f = f0;
  const std::size_t branch_in_elems =
      static_cast<std::size_t>(pre_split_.out_channels / 2) * t0 * f0;
  if (!ws_a_.EnsureCapacity(branch_in_elems, error))
    return false;
  if (hipMemcpyAsync(ws_a_.data(), d_branch_in, branch_in_elems * sizeof(float),
                     hipMemcpyDeviceToDevice,
                     HipContext::Instance().stream()) != hipSuccess) {
    if (error != nullptr)
      *error = "hipMemcpyAsync branch init failed";
    return false;
  }

  DeviceBuffer<float>* src = &ws_a_;
  DeviceBuffer<float>* dst = &ws_b_;
  for (std::size_t i = 0; i < stream_.size(); ++i) {
    int nt = 0, nf = 0;
    if (!RunBlock(stream_[i], src->data(), cur_t, cur_f, dst, &nt, &nf, error))
      return false;
    cur_t = nt;
    cur_f = nf;
    std::swap(src, dst);
  }

  const std::size_t out_elems =
      static_cast<std::size_t>(output_conv_.c_out) * cur_t * cur_f;
  if (!spec_out->EnsureCapacity(out_elems, error))
    return false;
  return RunConvTiled(src->data(), cur_t, cur_f, output_conv_, spec_out->data(),
                      error);
}

bool EarVae2Decoder::DecodeChunk(const float* latent_frames_by_128, int frames,
                                 std::vector<float>* stereo_interleaved_out,
                                 std::string* error) {
  if (!loaded_) {
    if (error != nullptr)
      *error = "EarVae2Decoder not loaded";
    return false;
  }
  if (frames <= 0) {
    stereo_interleaved_out->clear();
    return true;
  }

  auto& hip = HipContext::Instance();
  const int c_lat = cfg_.latent_channels;  // 128
  const int bn_c = 64 * cfg_.width;        // 8192

  // 1. Upload [frames, 128] and transpose to [128, frames].
  if (!ws_latent_.Upload(latent_frames_by_128,
                         static_cast<std::size_t>(frames) * c_lat, error) ||
      !ws_a_.EnsureCapacity(static_cast<std::size_t>(bn_c) * frames, error) ||
      !ws_b_.EnsureCapacity(static_cast<std::size_t>(bn_c) * frames, error) ||
      !ws_shortcut_.EnsureCapacity(static_cast<std::size_t>(bn_c) * frames,
                                   error) ||
      !ws_act_.EnsureCapacity(static_cast<std::size_t>(bn_c) * frames, error)) {
    return false;
  }
  LaunchTranspose2dF32(ws_latent_.data(), ws_b_.data(), frames, c_lat,
                       hip.stream());

  // 2. Bottleneck1D.
  if (!RunConvTiled(ws_b_.data(), 1, frames, bn_shortcut_, ws_shortcut_.data(),
                    error)) {
    return false;
  }
  LaunchSnakeBeta1dF32(ws_b_.data(), bn_act1_.alpha.data(),
                       bn_act1_.inv_beta.data(), ws_act_.data(), c_lat, frames,
                       hip.stream());
  if (!RunConvTiled(ws_act_.data(), 1, frames, bn_conv1_, ws_a_.data(), error))
    return false;
  LaunchSnakeBeta1dF32(ws_a_.data(), bn_act2_.alpha.data(),
                       bn_act2_.inv_beta.data(), ws_act_.data(), bn_c, frames,
                       hip.stream());
  if (!RunConvTiled(ws_act_.data(), 1, frames, bn_conv2_, ws_b_.data(), error))
    return false;
  LaunchAddF32(ws_b_.data(), ws_shortcut_.data(), ws_a_.data(),
               static_cast<std::size_t>(bn_c) * frames, hip.stream());

  // 3. Reshape [8192, T] -> [1024, T, 8] + pre_split_block -> ws_z_split_
  // [2048, T, 8].
  LaunchReshapeBottleneckTo2dF32(ws_a_.data(), ws_b_.data(), 8 * cfg_.width,
                                 frames, 8, hip.stream());
  int pre_t = 0, pre_f = 0;
  if (!RunBlock(pre_split_, ws_b_.data(), frames, 8, &ws_z_split_, &pre_t,
                &pre_f, error)) {
    return false;
  }

  // 4. Split [2048, T, 8] into Left and Right branches [1024, T, 8]
  // sequentially.
  const std::size_t half_elems =
      static_cast<std::size_t>(pre_split_.out_channels / 2) * pre_t * pre_f;
  const int n_spec_frames = frames * 4;
  const int out_samples = frames * cfg_.samples_per_latent;
  if (!ws_frames_td_.EnsureCapacity(
          static_cast<std::size_t>(n_spec_frames) * cfg_.fft_size, error) ||
      !ws_wav_lr_.EnsureCapacity(static_cast<std::size_t>(2) * out_samples,
                                 error)) {
    return false;
  }

  for (int ch = 0; ch < 2; ++ch) {
    const float* branch_ptr = ws_z_split_.data() + ch * half_elems;
    if (!RunBranch(branch_ptr, pre_t, pre_f, &ws_spec_, error))
      return false;
    LaunchIfft4096FramesF32(ws_spec_.data(), hann_window_.data(),
                            ws_frames_td_.data(), n_spec_frames, hip.stream());
    LaunchOverlapAddIstftF32(
        ws_frames_td_.data(), hann_window_.data(),
        ws_wav_lr_.data() + static_cast<std::size_t>(ch) * out_samples,
        n_spec_frames, cfg_.hop_size, out_samples, hip.stream());
  }

  // 5. Transpose [2, out_samples] -> interleaved [out_samples, 2] on GPU & D2H.
  if (!ws_a_.EnsureCapacity(static_cast<std::size_t>(2) * out_samples, error))
    return false;
  LaunchTranspose2dF32(ws_wav_lr_.data(), ws_a_.data(), 2, out_samples,
                       hip.stream());
  stereo_interleaved_out->resize(static_cast<std::size_t>(2) * out_samples);
  const hipError_t sync_err = hipStreamSynchronize(hip.stream());
  if (sync_err != hipSuccess) {
    if (error != nullptr)
      *error = std::string("decoder hipStreamSynchronize failed: ") +
               hipGetErrorString(sync_err);
    return false;
  }
  return ws_a_.Download(stereo_interleaved_out->data(),
                        stereo_interleaved_out->size(), error);
}

bool EarVae2Decoder::Decode(
    const float* latent_frames_by_128, int total_frames,
    std::vector<float>* stereo_interleaved_out, std::string* error,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int done, int total)>& on_progress) {
  stereo_interleaved_out->clear();
  if (total_frames <= 0)
    return true;
  const int spl = cfg_.samples_per_latent;
  const int chunk = cfg_.chunk_frames;
  const int overlap = cfg_.chunk_overlap;
  const int step = std::max(1, chunk - overlap);
  const int last = std::max(0, total_frames - chunk);

  std::vector<int> starts;
  for (int s = 0; s < last; s += step)
    starts.push_back(s);
  starts.push_back(last);

  stereo_interleaved_out->reserve(static_cast<std::size_t>(total_frames) * spl *
                                  2);
  const int total_chunks = static_cast<int>(starts.size());
  const auto t_start = std::chrono::steady_clock::now();
  auto last_log = t_start;
  auto last_cb = t_start;
  if (on_progress)
    on_progress(0, total_chunks);
  std::fprintf(stderr,
               "[ace-music-v1-flash] decoder start frames=%d (%.1fs) "
               "chunks=%d\n",
               total_frames, static_cast<double>(total_frames) / 25.0,
               total_chunks);
  std::fflush(stderr);
  int position = 0;
  std::vector<float> chunk_pcm;
  for (std::size_t ci = 0; ci < starts.size(); ++ci) {
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }
    const int start = starts[ci];
    const int end = std::min(total_frames, start + chunk);
    const int stable_end = (start == last) ? end : (end - overlap / 2);
    if (stable_end * spl <= position)
      continue;
    if (!DecodeChunk(latent_frames_by_128 +
                         static_cast<std::size_t>(start) * cfg_.latent_channels,
                     end - start, &chunk_pcm, error)) {
      return false;
    }
    const int done = static_cast<int>(ci) + 1;
    const auto now = std::chrono::steady_clock::now();
    if (on_progress &&
        (done == total_chunks ||
         std::chrono::duration<double>(now - last_cb).count() >= 0.4)) {
      on_progress(done, total_chunks);
      last_cb = now;
    }
    if (done == total_chunks ||
        std::chrono::duration<double>(now - last_log).count() >= 4.0) {
      const double elapsed =
          std::max(1e-3, std::chrono::duration<double>(now - t_start).count());
      const double pct = 100.0 * static_cast<double>(done) / total_chunks;
      const double eta =
          (done < total_chunks)
              ? elapsed * static_cast<double>(total_chunks - done) / done
              : 0.0;
      std::fprintf(stderr,
                   "[ace-music-v1-flash] decoder %d/%d (%.0f%%) elapsed=%.1fs"
                   " eta=%.1fs\n",
                   done, total_chunks, pct, elapsed, eta);
      std::fflush(stderr);
      last_log = now;
    }
    const int local_beg = position - start * spl;
    const int local_end = (stable_end - start) * spl;
    // Smooth raised-cosine crossfade across the chunk boundary inside the
    // overlap margin to eliminate phase/amplitude micro-clicks every ~3.8s.
    const int xfade = std::min({4 * spl, local_beg, position});
    if (xfade > 0 && static_cast<std::size_t>(position) * 2 <=
                         stereo_interleaved_out->size()) {
      const std::size_t out_base = static_cast<std::size_t>(position - xfade) * 2;
      const std::size_t src_base =
          static_cast<std::size_t>(local_beg - xfade) * 2;
      const double denom = static_cast<double>(xfade + 1);
      for (int k = 0; k < xfade; ++k) {
        const float alpha = static_cast<float>(
            0.5 * (1.0 - std::cos(kPi * static_cast<double>(k + 1) / denom)));
        const std::size_t o = out_base + static_cast<std::size_t>(k) * 2;
        const std::size_t s = src_base + static_cast<std::size_t>(k) * 2;
        (*stereo_interleaved_out)[o] +=
            alpha * (chunk_pcm[s] - (*stereo_interleaved_out)[o]);
        (*stereo_interleaved_out)[o + 1] +=
            alpha * (chunk_pcm[s + 1] - (*stereo_interleaved_out)[o + 1]);
      }
    }
    if (local_end > local_beg) {
      stereo_interleaved_out->insert(
          stereo_interleaved_out->end(),
          chunk_pcm.begin() + static_cast<std::size_t>(local_beg) * 2,
          chunk_pcm.begin() + static_cast<std::size_t>(local_end) * 2);
      position = stable_end * spl;
    }
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
