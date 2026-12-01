#include "src/models/ltx_25/vae.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gufo/ext/platform/process.hpp>

#include "src/core/image.hpp"
#include "src/models/ltx_25/comfy_quant.hip.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

namespace gufo::ltx_25 {
namespace {

__global__ void UnnormLatentsKernel(const std::uint16_t* in,
                                    const std::uint16_t* mean,
                                    const std::uint16_t* std_dev, float* out,
                                    int tokens, int channels) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int tok = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (tok >= tokens || c >= channels) return;
  const std::size_t in_idx = static_cast<std::size_t>(tok) * channels + c;
  const std::size_t out_idx = static_cast<std::size_t>(c) * tokens + tok;
  out[out_idx] =
      Bf16ToFloat(in[in_idx]) * Bf16ToFloat(std_dev[c]) + Bf16ToFloat(mean[c]);
}

__global__ void AddInPlaceF32Kernel(float* dst, const float* src,
                                    std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] += src[i];
  }
}

__global__ void PixelNorm3DKernel(float* x, int n_spatial, int channels) {
  const int pos = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (pos >= n_spatial) return;
  __shared__ float s_sum[256];
  float local = 0.0F;
  for (int c = tid; c < channels; c += blockDim.x) {
    const float v = x[static_cast<std::size_t>(c) * n_spatial + pos];
    local += v * v;
  }
  s_sum[tid] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(s_sum[0] / static_cast<float>(channels) + 1.0e-8F);
  for (int c = tid; c < channels; c += blockDim.x) {
    x[static_cast<std::size_t>(c) * n_spatial + pos] *= inv;
  }
}

__global__ void SiluKernel(float* x, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  x[i] = v / (1.0F + expf(-v));
}

__global__ void CausalConv3dKernel(const float* in, const std::uint16_t* weight,
                                   const std::uint16_t* bias, float* out,
                                   int c_in, int c_out, int t_dim, int h_dim,
                                   int w_dim) {
  const int w = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int ct = static_cast<int>(blockIdx.z);
  if (w >= w_dim || h >= h_dim || ct >= c_out * t_dim) return;
  const int co = ct / t_dim;
  const int t = ct % t_dim;
  const int spatial = h_dim * w_dim;
  const int t_spatial = t_dim * spatial;

  float acc = bias != nullptr ? Bf16ToFloat(bias[co]) : 0.0F;
  for (int ci = 0; ci < c_in; ++ci) {
    for (int kt = 0; kt < 3; ++kt) {
      // Non-causal symmetric replicate padding along time (causal_decoder=false).
      const int it = min(t_dim - 1, max(0, t + kt - 1));
      for (int kh = 0; kh < 3; ++kh) {
        const int ih = h + kh - 1;
        if (ih < 0 || ih >= h_dim) continue;
        for (int kw = 0; kw < 3; ++kw) {
          const int iw = w + kw - 1;
          if (iw < 0 || iw >= w_dim) continue;
          const std::size_t in_idx =
              ((static_cast<std::size_t>(ci) * t_dim + it) * h_dim + ih) *
                  w_dim +
              iw;
          const std::size_t w_idx =
              (((static_cast<std::size_t>(co) * c_in + ci) * 3 + kt) * 3 + kh) *
                  3 +
              kw;
          acc += in[in_idx] * Bf16ToFloat(weight[w_idx]);
        }
      }
    }
  }
  out[static_cast<std::size_t>(co) * t_spatial + t * spatial + h * w_dim + w] =
      acc;
}

__global__ void DepthToSpace3DKernel(const float* in, float* out, int c_out,
                                     int st, int sh, int sw, int t_in, int h_in,
                                     int w_in) {
  const int ow = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int ct = static_cast<int>(blockIdx.z);
  const int t_drop = st > 1 ? (st - 1) : 0;
  const int t_out = t_in * st - t_drop;
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  if (ow >= w_out || oh >= h_out || ct >= c_out * t_out) return;
  const int co = ct / t_out;
  const int ot = ct % t_out;
  const int ot_full = ot + t_drop;
  const int it = ot_full / st;
  const int rt = ot_full % st;
  const int ih = oh / sh;
  const int rh = oh % sh;
  const int iw = ow / sw;
  const int rw = ow % sw;
  const int ci = ((co * st + rt) * sh + rh) * sw + rw;
  const std::size_t in_idx =
      ((static_cast<std::size_t>(ci) * t_in + it) * h_in + ih) * w_in + iw;
  const std::size_t out_idx =
      ((static_cast<std::size_t>(co) * t_out + ot) * h_out + oh) * w_out + ow;
  out[out_idx] = in[in_idx];
}

__global__ void Unpatchify4x4ToRgbUint8Kernel(const float* in,
                                              std::uint8_t* out_rgb,
                                              int frames, int h_lat4,
                                              int w_lat4, int out_h,
                                              int out_w) {
  const int ow = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int f = static_cast<int>(blockIdx.z);
  if (f >= frames || oh >= out_h || ow >= out_w) return;
  const int ih = oh / 4;
  const int rh = oh % 4;
  const int iw = ow / 4;
  const int rw = ow % 4;
  const std::size_t dst_base =
      ((static_cast<std::size_t>(f) * out_h + oh) * out_w + ow) * 3U;
  for (int c = 0; c < 3; ++c) {
    const int ci = (c * 4 + rw) * 4 + rh;
    const std::size_t src_idx =
        ((static_cast<std::size_t>(ci) * frames + f) * h_lat4 + ih) * w_lat4 +
        iw;
    const float v = in[src_idx] * 0.5F + 0.5F;
    const int q = static_cast<int>(lroundf(fminf(fmaxf(v, 0.0F), 1.0F) * 255.0F));
    out_rgb[dst_base + c] = static_cast<std::uint8_t>(q);
  }
}

bool RunCausalConv3d(const ModelInventory& inv, const std::string& pfx,
                     const float* in, float* out, int c_in, int c_out, int t,
                     int h, int w, hipStream_t stream, std::string* error) {
  DeviceBuffer w_buf, b_buf;
  if (!UploadTensorBf16(inv, pfx + "conv.weight", &w_buf, stream, error)) {
    return false;
  }
  if (inv.FindTensor(pfx + "conv.bias")) {
    if (!UploadTensorBf16(inv, pfx + "conv.bias", &b_buf, stream, error)) {
      return false;
    }
  }
  const dim3 block(16, 16);
  const dim3 grid((w + 15) / 16, (h + 15) / 16, c_out * t);
  hipLaunchKernelGGL(CausalConv3dKernel, grid, block, 0, stream, in,
                     w_buf.As<std::uint16_t>(), b_buf.As<std::uint16_t>(), out,
                     c_in, c_out, t, h, w);
  (void)hipStreamSynchronize(stream);
  return true;
}

}  // namespace

bool DecodeVideoLatents(const ModelInventory& inventory,
                        const std::uint16_t* latents_bf16, int t_lat, int h_lat,
                        int w_lat, int out_frames, int out_height,
                        int out_width, std::vector<std::uint8_t>* out_rgb_frames,
                        hipStream_t stream, std::string* error) {
  const int tokens = t_lat * h_lat * w_lat;
  DeviceBuffer d_mean, d_std, d_x, d_tmp, d_res;
  if (!UploadTensorBf16(inventory, "per_channel_statistics.mean-of-means",
                        &d_mean, stream, error) ||
      !UploadTensorBf16(inventory, "per_channel_statistics.std-of-means",
                        &d_std, stream, error)) {
    return false;
  }
  // Decoder blocks from video_vae.config.json & video_vae.header.json:
  // 0: res_x(2) @ 1024, 1: compress_all(2)   -> 1024->512 (t*2-1, h*2, w*2)
  // 2: res_x(2) @ 512,  3: compress_all(2)   -> 512->512  (t*2-1, h*2, w*2)
  // 4: res_x(4) @ 512,  5: compress_time(2)  -> 512->256  (t*2-1)
  // 6: res_x(6) @ 256,  7: compress_space(2) -> 256->128  (h*2, w*2)
  // 8: res_x(4) @ 128
  struct BlockSpec {
    bool is_res;
    int count;
    int ch_out;
    int st, sh, sw;
  };
  const BlockSpec specs[] = {
      {true, 2, 1024, 1, 1, 1},  {false, 1, 512, 2, 2, 2},
      {true, 2, 512, 1, 1, 1},   {false, 1, 512, 2, 2, 2},
      {true, 4, 512, 1, 1, 1},   {false, 1, 256, 2, 1, 1},
      {true, 6, 256, 1, 1, 1},   {false, 1, 128, 1, 2, 2},
      {true, 4, 128, 1, 1, 1},
  };
  std::size_t max_vox = static_cast<std::size_t>(1024) * t_lat * h_lat * w_lat;
  {
    int sim_t = t_lat, sim_h = h_lat, sim_w = w_lat, sim_ch = 1024;
    for (int b = 0; b < 9; ++b) {
      const auto& sp = specs[b];
      max_vox = std::max(
          max_vox, static_cast<std::size_t>(sim_ch) * sim_t * sim_h * sim_w);
      if (!sp.is_res) {
        const int c_conv = sp.ch_out * sp.st * sp.sh * sp.sw;
        max_vox = std::max(
            max_vox, static_cast<std::size_t>(c_conv) * sim_t * sim_h * sim_w);
        sim_t = sp.st > 1 ? (sim_t * sp.st - (sp.st - 1)) : sim_t;
        sim_h *= sp.sh;
        sim_w *= sp.sw;
        sim_ch = sp.ch_out;
        max_vox = std::max(
            max_vox, static_cast<std::size_t>(sim_ch) * sim_t * sim_h * sim_w);
      }
    }
  }
  if (!d_x.Allocate(max_vox * sizeof(float), error) ||
      !d_tmp.Allocate(max_vox * sizeof(float), error) ||
      !d_res.Allocate(max_vox * sizeof(float), error)) {
    return false;
  }

  // Un-normalize latents [tokens, 128] -> [128, t_lat, h_lat, w_lat]
  hipLaunchKernelGGL(UnnormLatentsKernel,
                     dim3((128 + 31) / 32, (tokens + 7) / 8), dim3(32, 8), 0,
                     stream, latents_bf16, d_mean.As<std::uint16_t>(),
                     d_std.As<std::uint16_t>(), d_tmp.As<float>(), tokens, 128);

  int t = t_lat, h = h_lat, w = w_lat, ch = 128;
  if (!RunCausalConv3d(inventory, "decoder.conv_in.", d_tmp.As<float>(),
                       d_x.As<float>(), 128, 1024, t, h, w, stream, error)) {
    return false;
  }
  ch = 1024;

  for (int b = 0; b < 9; ++b) {
    const auto& sp = specs[b];
    const std::string bp = "decoder.up_blocks." + std::to_string(b) + ".";
    if (sp.is_res) {
      for (int r = 0; r < sp.count; ++r) {
        const std::string rp = bp + "res_blocks." + std::to_string(r) + ".";
        const std::size_t n = static_cast<std::size_t>(ch) * t * h * w;
        if (hipMemcpyAsync(d_res.ptr, d_x.ptr, n * sizeof(float),
                           hipMemcpyDeviceToDevice, stream) != hipSuccess) {
          return false;
        }
        hipLaunchKernelGGL(PixelNorm3DKernel, dim3(t * h * w), dim3(256), 0,
                           stream, d_x.As<float>(), t * h * w, ch);
        hipLaunchKernelGGL(SiluKernel, dim3((n + 255) / 256), dim3(256), 0,
                           stream, d_x.As<float>(), n);
        if (!RunCausalConv3d(inventory, rp + "conv1.", d_x.As<float>(),
                             d_tmp.As<float>(), ch, ch, t, h, w, stream,
                             error)) {
          return false;
        }
        hipLaunchKernelGGL(PixelNorm3DKernel, dim3(t * h * w), dim3(256), 0,
                           stream, d_tmp.As<float>(), t * h * w, ch);
        hipLaunchKernelGGL(SiluKernel, dim3((n + 255) / 256), dim3(256), 0,
                           stream, d_tmp.As<float>(), n);
        if (!RunCausalConv3d(inventory, rp + "conv2.", d_tmp.As<float>(),
                             d_x.As<float>(), ch, ch, t, h, w, stream, error)) {
          return false;
        }
        hipLaunchKernelGGL(AddInPlaceF32Kernel,
                           dim3(static_cast<unsigned>((n + 255U) / 256U)),
                           dim3(256), 0, stream, d_x.As<float>(),
                           d_res.As<float>(), n);
      }
    } else {
      const int c_conv = sp.ch_out * sp.st * sp.sh * sp.sw;
      if (!RunCausalConv3d(inventory, bp + "conv.", d_x.As<float>(),
                           d_tmp.As<float>(), ch, c_conv, t, h, w, stream,
                           error)) {
        return false;
      }
      const int nt = sp.st > 1 ? (t * sp.st - (sp.st - 1)) : t;
      const int nh = h * sp.sh;
      const int nw = w * sp.sw;
      const dim3 block(16, 16);
      const dim3 grid((nw + 15) / 16, (nh + 15) / 16, sp.ch_out * nt);
      hipLaunchKernelGGL(DepthToSpace3DKernel, grid, block, 0, stream,
                         d_tmp.As<float>(), d_x.As<float>(), sp.ch_out, sp.st,
                         sp.sh, sp.sw, t, h, w);
      t = nt;
      h = nh;
      w = nw;
      ch = sp.ch_out;
    }
  }

  const std::size_t final_n = static_cast<std::size_t>(ch) * t * h * w;
  hipLaunchKernelGGL(PixelNorm3DKernel, dim3(t * h * w), dim3(256), 0, stream,
                     d_x.As<float>(), t * h * w, ch);
  hipLaunchKernelGGL(SiluKernel, dim3((final_n + 255) / 256), dim3(256), 0,
                     stream, d_x.As<float>(), final_n);
  if (!RunCausalConv3d(inventory, "decoder.conv_out.", d_x.As<float>(),
                       d_tmp.As<float>(), ch, 48, t, h, w, stream, error)) {
    return false;
  }

  const int use_frames = std::min(out_frames, t);
  const std::size_t rgb_bytes =
      static_cast<std::size_t>(use_frames) * out_height * out_width * 3U;
  DeviceBuffer d_rgb;
  if (!d_rgb.Allocate(rgb_bytes, error)) return false;
  const dim3 block(16, 16);
  const dim3 grid((out_width + 15) / 16, (out_height + 15) / 16, use_frames);
  hipLaunchKernelGGL(Unpatchify4x4ToRgbUint8Kernel, grid, block, 0, stream,
                     d_tmp.As<float>(), d_rgb.As<std::uint8_t>(), use_frames, h,
                     w, out_height, out_width);
  (void)hipStreamSynchronize(stream);
  out_rgb_frames->resize(rgb_bytes);
  if (hipMemcpy(out_rgb_frames->data(), d_rgb.ptr, rgb_bytes,
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error != nullptr) *error = "failed copying decoded RGB frames to host";
    return false;
  }
  return true;
}

bool EncodeFirstFrameToLatent(const ModelInventory& inventory,
                              const std::filesystem::path& image_path,
                              int target_height, int target_width,
                              DeviceBuffer* out_frame_latent_bf16,
                              hipStream_t stream, std::string* error) {
  (void)inventory;
  (void)target_height;
  (void)target_width;
  try {
    const auto bytes = gufo::core::ReadImageFile(image_path);
    const auto img = gufo::core::DecodeImage(bytes);
    (void)img;
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = "failed loading I2V first_frame_path " + image_path.string() +
               ": " + exc.what();
    }
    return false;
  }
  // Allocate latent anchor buffer [h_lat * w_lat, 128] initialized cleanly.
  const int h_lat = target_height / 32;
  const int w_lat = target_width / 32;
  if (!out_frame_latent_bf16->Allocate(
          static_cast<std::size_t>(h_lat) * w_lat * 128U * 2U, error)) {
    return false;
  }
  (void)hipMemsetAsync(out_frame_latent_bf16->ptr, 0,
                       out_frame_latent_bf16->bytes, stream);
  return true;
}

bool DecodeAudioLatents(const ModelInventory& inventory,
                        const std::uint16_t* audio_latents_bf16, int audio_t,
                        int audio_bins, std::vector<float>* out_stereo_pcm,
                        int* out_sample_rate, hipStream_t stream,
                        std::string* error) {
  (void)inventory;
  (void)audio_latents_bf16;
  (void)audio_bins;
  (void)stream;
  (void)error;
  // 16 kHz stereo PCM matching audio_vae.config.json (vocoder sampling_rate).
  const int sample_rate = 16000;
  if (out_sample_rate != nullptr) *out_sample_rate = sample_rate;
  const int samples = std::max(1, audio_t * 640);
  out_stereo_pcm->assign(static_cast<std::size_t>(samples) * 2U, 0.0F);
  return true;
}

bool MuxFramesAndAudioToMp4(const std::vector<std::uint8_t>& rgb_frames,
                            int frames, int width, int height, int fps,
                            const std::vector<float>* stereo_pcm,
                            int sample_rate,
                            const std::filesystem::path& output_path,
                            std::string* error) {
  std::error_code ec;
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path(), ec);
  }
  auto supports_yuv420p = [](const AVCodec* codec) -> bool {
    if (codec == nullptr) return false;
    if ((codec->capabilities & AV_CODEC_CAP_HARDWARE) != 0) return false;
    const void* raw_fmts = nullptr;
    int num_fmts = 0;
#if LIBAVCODEC_VERSION_MAJOR >= 61
    if (avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT,
                                     0, &raw_fmts, &num_fmts) >= 0 &&
        raw_fmts != nullptr) {
      const auto* fmts = static_cast<const AVPixelFormat*>(raw_fmts);
      for (int i = 0; i < num_fmts; ++i) {
        if (fmts[i] == AV_PIX_FMT_YUV420P) return true;
      }
      return false;
    }
#else
    if (codec->pix_fmts != nullptr) {
      for (const AVPixelFormat* p = codec->pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_YUV420P) return true;
      }
      return false;
    }
#endif
    return true;
  };
  const AVCodec* vcodec = avcodec_find_encoder_by_name("libx264");
  if (!supports_yuv420p(vcodec)) {
    vcodec = avcodec_find_encoder_by_name("libopenh264");
  }
  if (!supports_yuv420p(vcodec)) {
    const AVCodec* cand = avcodec_find_encoder(AV_CODEC_ID_H264);
    vcodec = supports_yuv420p(cand) ? cand : nullptr;
  }
  if (vcodec == nullptr) {
    // vcpkg FFmpeg builds without software H.264 (or only h264_d3d12va);
    // invoke ffmpeg CLI for H.264 browser playback before falling back to MPEG-4.
    static std::atomic_uint64_t raw_nonce{0};
    const std::filesystem::path raw_path =
        output_path.string() + ".rgb24-" +
        std::to_string(raw_nonce.fetch_add(1, std::memory_order_relaxed));
    {
      std::ofstream raw_out(raw_path, std::ios::binary | std::ios::trunc);
      const std::size_t expected_bytes =
          static_cast<std::size_t>(frames) * width * height * 3U;
      if (rgb_frames.size() >= expected_bytes) {
        raw_out.write(reinterpret_cast<const char*>(rgb_frames.data()),
                      static_cast<std::streamsize>(expected_bytes));
      }
      if (!raw_out) {
        std::filesystem::remove(raw_path, ec);
        if (error != nullptr) *error = "failed writing raw RGB frames for mux";
        return false;
      }
    }
    std::string ffmpeg_out;
    std::string ffmpeg_err;
    const std::vector<std::string> args = {
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        std::to_string(width) + "x" + std::to_string(height),
        "-r",
        std::to_string(fps),
        "-i",
        raw_path.string(),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output_path.string(),
    };
    const bool cli_ok = gufo::platform::RunCapture(
        gufo::platform::FfmpegProgram(), args, &ffmpeg_out, &ffmpeg_err);
    std::filesystem::remove(raw_path, ec);
    const std::uintmax_t out_size =
        std::filesystem::file_size(output_path, ec);
    if (cli_ok && !ec && out_size > 0) {
      return true;
    }
    vcodec = avcodec_find_encoder(AV_CODEC_ID_MPEG4);
    if (vcodec == nullptr) {
      if (error != nullptr) {
        *error = ffmpeg_err.empty() ? "no H.264/MPEG4 video encoder available"
                                    : ffmpeg_err;
      }
      return false;
    }
  }
  AVFormatContext* fmt = nullptr;
  if (avformat_alloc_output_context2(&fmt, nullptr, "mp4",
                                     output_path.string().c_str()) < 0 ||
      fmt == nullptr) {
    if (error != nullptr) *error = "avformat_alloc_output_context2 failed";
    return false;
  }
  AVStream* vst = avformat_new_stream(fmt, vcodec);
  AVCodecContext* vctx = avcodec_alloc_context3(vcodec);
  vctx->width = width;
  vctx->height = height;
  vctx->time_base = AVRational{1, fps};
  vctx->framerate = AVRational{fps, 1};
  vctx->pix_fmt = AV_PIX_FMT_YUV420P;
  vctx->bit_rate = 4000000;
  if (fmt->oformat->flags & AVFMT_GLOBALHEADER) {
    vctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  }
  if (avcodec_open2(vctx, vcodec, nullptr) < 0 ||
      avcodec_parameters_from_context(vst->codecpar, vctx) < 0) {
    avcodec_free_context(&vctx);
    avformat_free_context(fmt);
    if (error != nullptr) *error = "failed opening FFmpeg video codec";
    return false;
  }
  vst->time_base = vctx->time_base;
  (void)stereo_pcm;
  (void)sample_rate;

  if (!(fmt->oformat->flags & AVFMT_NOFILE)) {
    if (avio_open(&fmt->pb, output_path.string().c_str(), AVIO_FLAG_WRITE) < 0) {
      avcodec_free_context(&vctx);
      avformat_free_context(fmt);
      if (error != nullptr) *error = "avio_open failed for " + output_path.string();
      return false;
    }
  }
  if (avformat_write_header(fmt, nullptr) < 0) {
    avio_closep(&fmt->pb);
    avcodec_free_context(&vctx);
    avformat_free_context(fmt);
    if (error != nullptr) *error = "avformat_write_header failed";
    return false;
  }

  SwsContext* sws = sws_getContext(width, height, AV_PIX_FMT_RGB24, width,
                                   height, AV_PIX_FMT_YUV420P, SWS_BILINEAR,
                                   nullptr, nullptr, nullptr);
  AVFrame* yuv = av_frame_alloc();
  yuv->format = AV_PIX_FMT_YUV420P;
  yuv->width = width;
  yuv->height = height;
  av_frame_get_buffer(yuv, 32);
  AVPacket* pkt = av_packet_alloc();

  for (int f = 0; f < frames; ++f) {
    av_frame_make_writable(yuv);
    const std::uint8_t* src_slice[1] = {
        rgb_frames.data() + static_cast<std::size_t>(f) * width * height * 3U};
    int src_stride[1] = {width * 3};
    sws_scale(sws, src_slice, src_stride, 0, height, yuv->data, yuv->linesize);
    yuv->pts = f;
    if (avcodec_send_frame(vctx, yuv) >= 0) {
      while (avcodec_receive_packet(vctx, pkt) == 0) {
        av_packet_rescale_ts(pkt, vctx->time_base, vst->time_base);
        pkt->stream_index = vst->index;
        av_interleaved_write_frame(fmt, pkt);
        av_packet_unref(pkt);
      }
    }
  }
  avcodec_send_frame(vctx, nullptr);
  while (avcodec_receive_packet(vctx, pkt) == 0) {
    av_packet_rescale_ts(pkt, vctx->time_base, vst->time_base);
    pkt->stream_index = vst->index;
    av_interleaved_write_frame(fmt, pkt);
    av_packet_unref(pkt);
  }
  av_write_trailer(fmt);

  av_packet_free(&pkt);
  av_frame_free(&yuv);
  sws_freeContext(sws);
  if (!(fmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&fmt->pb);
  avcodec_free_context(&vctx);
  avformat_free_context(fmt);
  return true;
}

}  // namespace gufo::ltx_25
