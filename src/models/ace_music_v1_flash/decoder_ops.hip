#include <cmath>

#include "decoder_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

constexpr int kBlockSize = 256;
constexpr int kFftSize = 4096;
constexpr int kFftBins = 2048;
constexpr float kTwoPi = 6.283185307179586476925286766559f;

__global__ void Transpose2dF32Kernel(const float* __restrict__ in,
                                     float* __restrict__ out, int rows,
                                     int cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx >= total)
    return;
  const int r = idx / cols;
  const int c = idx - r * cols;
  out[c * rows + r] = in[idx];
}

__global__ void SnakeBeta1dF32Kernel(const float* __restrict__ x,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ inv_beta,
                                     float* __restrict__ out, int channels,
                                     int length) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = channels * length;
  if (idx >= total)
    return;
  const int c = idx / length;
  const float xv = x[idx];
  const float s = __sinf(xv * alpha[c]);
  out[idx] = xv + s * s * inv_beta[c];
}

__global__ void SnakeBeta2dFreqF32Kernel(const float* __restrict__ x,
                                         const float* __restrict__ alpha,
                                         const float* __restrict__ inv_beta,
                                         float* __restrict__ out, int channels,
                                         int height, int freq_bins) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = channels * height * freq_bins;
  if (idx >= total)
    return;
  const int f = idx % freq_bins;
  const float xv = x[idx];
  const float s = __sinf(xv * alpha[f]);
  out[idx] = xv + s * s * inv_beta[f];
}

__global__ void AddChannelBiasF32Kernel(float* __restrict__ y,
                                        const float* __restrict__ bias,
                                        int channels, int plane_size) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = channels * plane_size;
  if (idx >= total)
    return;
  const int c = idx / plane_size;
  y[idx] += bias[c];
}

__global__ void AddF32Kernel(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = a[idx] + b[idx];
}

__global__ void ReshapeBottleneckTo2dF32Kernel(const float* __restrict__ in,
                                               float* __restrict__ out,
                                               int channels, int t_frames,
                                               int freq_bins) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = channels * t_frames * freq_bins;
  if (idx >= total)
    return;
  const int f = idx % freq_bins;
  const int rem = idx / freq_bins;
  const int t = rem % t_frames;
  const int c = rem / t_frames;
  // in is [c * freq_bins + f, t]
  out[idx] = in[(c * freq_bins + f) * t_frames + t];
}

__global__ void NearestUpsample2dF32Kernel(const float* __restrict__ in,
                                           float* __restrict__ out,
                                           int channels, int in_h, int in_w,
                                           int sh, int sw) {
  const int out_h = in_h * sh;
  const int out_w = in_w * sw;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = channels * out_h * out_w;
  if (idx >= total)
    return;
  const int ow = idx % out_w;
  const int rem = idx / out_w;
  const int oh = rem % out_h;
  const int c = rem / out_h;
  const int ih = oh / sh;
  const int iw = ow / sw;
  out[idx] = in[(c * in_h + ih) * in_w + iw];
}

__global__ void Im2ColConv2dTileF32Kernel(const float* __restrict__ in,
                                          float* __restrict__ col, int c_in,
                                          int in_h, int in_w, int k_h, int k_w,
                                          int pad_h, int pad_w, int h0,
                                          int h1) {
  const int n_t = h1 - h0;
  const int m_pix = n_t * in_w;
  const int k_rows = k_h * k_w * c_in;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = k_rows * m_pix;
  if (idx >= total)
    return;

  const int pix = idx % m_pix;
  const int k_idx = idx / m_pix;
  const int dh = pix / in_w;
  const int ow = pix - dh * in_w;
  const int oh = h0 + dh;

  const int ci = k_idx % c_in;
  const int rem = k_idx / c_in;
  const int kw = rem % k_w;
  const int kh = rem / k_w;

  const int ih = oh - pad_h + kh;
  const int iw = ow - pad_w + kw;
  col[idx] = (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w)
                 ? in[(ci * in_h + ih) * in_w + iw]
                 : 0.0f;
}

__global__ void GatherTConvCosetTileF32Kernel(const float* __restrict__ in,
                                              float* __restrict__ col, int c_in,
                                              int in_h, int in_w, int c_h,
                                              int c_w, int n_th, int n_tw,
                                              int qh0, int qh1) {
  const int m_pix = (qh1 - qh0) * in_w;
  const int k_rows = n_th * n_tw * c_in;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = k_rows * m_pix;
  if (idx >= total)
    return;

  const int pix = idx % m_pix;
  const int k_idx = idx / m_pix;
  const int dqh = pix / in_w;
  const int qw = pix - dqh * in_w;
  const int qh = qh0 + dqh;

  const int ci = k_idx % c_in;
  const int rem = k_idx / c_in;
  const int tw = rem % n_tw;
  const int th = rem / n_tw;

  const int ih = qh + c_h - th;
  const int iw = qw + c_w - tw;
  col[idx] = (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w)
                 ? in[(ci * in_h + ih) * in_w + iw]
                 : 0.0f;
}

__global__ void ScatterTConvCosetTileF32Kernel(
    const float* __restrict__ y_coset, const float* __restrict__ bias,
    float* __restrict__ out, int c_out, int in_w, int out_h, int out_w, int s_h,
    int s_w, int rh, int rw, int qh0, int qh1) {
  const int m_pix = (qh1 - qh0) * in_w;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = c_out * m_pix;
  if (idx >= total)
    return;

  const int pix = idx % m_pix;
  const int co = idx / m_pix;
  const int dqh = pix / in_w;
  const int qw = pix - dqh * in_w;
  const int oh = (qh0 + dqh) * s_h + rh;
  const int ow = qw * s_w + rw;
  if (oh < out_h && ow < out_w) {
    out[(co * out_h + oh) * out_w + ow] = y_coset[idx] + bias[co];
  }
}

__device__ __forceinline__ int BitRev12(int x) {
  return static_cast<int>(__brev(static_cast<unsigned int>(x)) >> 20U);
}

__global__ void Ifft4096FramesF32Kernel(const float* __restrict__ spec_re_im,
                                        const float* __restrict__ hann_win,
                                        float* __restrict__ frames_td,
                                        int n_frames) {
  __shared__ float sr[kFftSize];
  __shared__ float si[kFftSize];

  const int f = blockIdx.x;
  if (f >= n_frames)
    return;
  const int tid = threadIdx.x;  // 512 threads

  const float* re_row = spec_re_im + static_cast<std::size_t>(f) * kFftBins;
  const float* im_row =
      spec_re_im + static_cast<std::size_t>(n_frames + f) * kFftBins;

  // Load bit-reversed Hermitian spectrum directly into 4096-point buffer.
  for (int m = 0; m < 8; ++m) {
    const int k = tid + m * 512;
    float vr = 0.0f;
    float vi = 0.0f;
    if (k == 0) {
      vr = re_row[0];
      vi = 0.0f;
    } else if (k < kFftBins) {
      vr = re_row[k];
      vi = im_row[k];
    } else if (k == kFftBins) {
      vr = 0.0f;  // Nyquist bin padded with zero
      vi = 0.0f;
    } else {
      const int kk = kFftSize - k;
      vr = re_row[kk];
      vi = -im_row[kk];
    }
    const int br = BitRev12(k);
    sr[br] = vr;
    si[br] = vi;
  }
  __syncthreads();

  // 12 radix-2 DIT stages for inverse DFT (positive angle +2*pi*j/block_sz).
  for (int stage = 0; stage < 12; ++stage) {
    const int half = 1 << stage;
    const int bsz = half << 1;
    const int mask = half - 1;
    for (int b = 0; b < 4; ++b) {
      const int pair = tid + b * 512;
      const int grp = pair >> stage;
      const int j = pair & mask;
      const int i0 = grp * bsz + j;
      const int i1 = i0 + half;
      const float ang =
          kTwoPi * static_cast<float>(j) / static_cast<float>(bsz);
      float s, c;
      __sincosf(ang, &s, &c);
      const float tr = sr[i1] * c - si[i1] * s;
      const float ti = sr[i1] * s + si[i1] * c;
      const float ur = sr[i0];
      const float ui = si[i0];
      sr[i0] = ur + tr;
      si[i0] = ui + ti;
      sr[i1] = ur - tr;
      si[i1] = ui - ti;
    }
    __syncthreads();
  }

  constexpr float kInvN = 1.0f / static_cast<float>(kFftSize);
  float* out_row = frames_td + static_cast<std::size_t>(f) * kFftSize;
  for (int m = 0; m < 8; ++m) {
    const int n = tid + m * 512;
    out_row[n] = (sr[n] * kInvN) * hann_win[n];
  }
}

__global__ void OverlapAddIstftF32Kernel(const float* __restrict__ frames_td,
                                         const float* __restrict__ hann_win,
                                         float* __restrict__ wav_out,
                                         int n_frames, int hop_size,
                                         int out_samples) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= out_samples)
    return;
  const int abs_s = (kFftSize / 2) + s;  // center=True front trim
  int t_min = (abs_s - (kFftSize - 1) + hop_size - 1) / hop_size;
  if (t_min < 0)
    t_min = 0;
  int t_max = abs_s / hop_size;
  if (t_max >= n_frames)
    t_max = n_frames - 1;

  float num = 0.0f;
  float den = 0.0f;
  for (int t = t_min; t <= t_max; ++t) {
    const int n = abs_s - t * hop_size;
    num += frames_td[static_cast<std::size_t>(t) * kFftSize + n];
    const float w = hann_win[n];
    den += w * w;
  }
  wav_out[s] = den > 1e-11f ? (num / den) : 0.0f;
}

int GridFor(std::size_t n) {
  return static_cast<int>((n + kBlockSize - 1) / kBlockSize);
}

}  // namespace

void LaunchTranspose2dF32(const float* d_in, float* d_out, int rows, int cols,
                          hipStream_t stream) {
  const int total = rows * cols;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(Transpose2dF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_in, d_out, rows, cols);
}

void LaunchSnakeBeta1dF32(const float* d_x, const float* d_alpha,
                          const float* d_inv_beta, float* d_out, int channels,
                          int length, hipStream_t stream) {
  const int total = channels * length;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(SnakeBeta1dF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_x, d_alpha, d_inv_beta,
                     d_out, channels, length);
}

void LaunchSnakeBeta2dFreqF32(const float* d_x, const float* d_alpha,
                              const float* d_inv_beta, float* d_out,
                              int channels, int height, int freq_bins,
                              hipStream_t stream) {
  const int total = channels * height * freq_bins;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(SnakeBeta2dFreqF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_x, d_alpha, d_inv_beta,
                     d_out, channels, height, freq_bins);
}

void LaunchAddChannelBiasF32(float* d_y, const float* d_bias, int channels,
                             int plane_size, hipStream_t stream) {
  const int total = channels * plane_size;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(AddChannelBiasF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_y, d_bias, channels,
                     plane_size);
}

void LaunchAddF32(const float* d_a, const float* d_b, float* d_out,
                  std::size_t n, hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(AddF32Kernel, dim3(GridFor(n)), dim3(kBlockSize), 0,
                     stream, d_a, d_b, d_out, n);
}

void LaunchReshapeBottleneckTo2dF32(const float* d_in, float* d_out,
                                    int channels, int t_frames, int freq_bins,
                                    hipStream_t stream) {
  const int total = channels * t_frames * freq_bins;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(ReshapeBottleneckTo2dF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_in, d_out, channels,
                     t_frames, freq_bins);
}

void LaunchNearestUpsample2dF32(const float* d_in, float* d_out, int channels,
                                int in_h, int in_w, int sh, int sw,
                                hipStream_t stream) {
  const int total = channels * in_h * sh * in_w * sw;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(NearestUpsample2dF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_in, d_out, channels, in_h,
                     in_w, sh, sw);
}

void LaunchIm2ColConv2dTileF32(const float* d_in, float* d_col, int c_in,
                               int in_h, int in_w, int k_h, int k_w, int pad_h,
                               int pad_w, int h0, int h1, hipStream_t stream) {
  const int total = k_h * k_w * c_in * (h1 - h0) * in_w;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(Im2ColConv2dTileF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_in, d_col, c_in, in_h, in_w,
                     k_h, k_w, pad_h, pad_w, h0, h1);
}

void LaunchGatherTConvCosetTileF32(const float* d_in, float* d_col, int c_in,
                                   int in_h, int in_w, int c_h, int c_w,
                                   int n_th, int n_tw, int qh0, int qh1,
                                   hipStream_t stream) {
  const int total = n_th * n_tw * c_in * (qh1 - qh0) * in_w;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(GatherTConvCosetTileF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_in, d_col, c_in, in_h, in_w,
                     c_h, c_w, n_th, n_tw, qh0, qh1);
}

void LaunchScatterTConvCosetTileF32(const float* d_y_coset, const float* d_bias,
                                    float* d_out, int c_out, int in_w,
                                    int out_h, int out_w, int s_h, int s_w,
                                    int rh, int rw, int qh0, int qh1,
                                    hipStream_t stream) {
  const int total = c_out * (qh1 - qh0) * in_w;
  if (total <= 0)
    return;
  hipLaunchKernelGGL(ScatterTConvCosetTileF32Kernel, dim3(GridFor(total)),
                     dim3(kBlockSize), 0, stream, d_y_coset, d_bias, d_out,
                     c_out, in_w, out_h, out_w, s_h, s_w, rh, rw, qh0, qh1);
}

void LaunchIfft4096FramesF32(const float* d_spec_re_im, const float* d_hann_win,
                             float* d_frames_td, int n_frames,
                             hipStream_t stream) {
  if (n_frames <= 0)
    return;
  hipLaunchKernelGGL(Ifft4096FramesF32Kernel, dim3(n_frames), dim3(512), 0,
                     stream, d_spec_re_im, d_hann_win, d_frames_td, n_frames);
}

void LaunchOverlapAddIstftF32(const float* d_frames_td, const float* d_hann_win,
                              float* d_wav_out, int n_frames, int hop_size,
                              int out_samples, hipStream_t stream) {
  if (out_samples <= 0)
    return;
  hipLaunchKernelGGL(OverlapAddIstftF32Kernel, dim3(GridFor(out_samples)),
                     dim3(kBlockSize), 0, stream, d_frames_td, d_hann_win,
                     d_wav_out, n_frames, hop_size, out_samples);
}

}  // namespace gufo::models::ace_music_v1_flash
