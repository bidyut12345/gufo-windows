#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::ace_music_v1_flash {

/// Transposes [rows, cols] -> [cols, rows] in F32.
void LaunchTranspose2dF32(const float* d_in, float* d_out, int rows, int cols,
                          hipStream_t stream);

/// Computes out[c, t] = x[c, t] + inv_beta[c] * sin^2(x[c, t] * alpha[c]).
void LaunchSnakeBeta1dF32(const float* d_x, const float* d_alpha,
                          const float* d_inv_beta, float* d_out, int channels,
                          int length, hipStream_t stream);

/// Computes out[c, h, w] = x[c, h, w] + inv_beta[w] * sin^2(x[c, h, w] *
/// alpha[w]).
void LaunchSnakeBeta2dFreqF32(const float* d_x, const float* d_alpha,
                              const float* d_inv_beta, float* d_out,
                              int channels, int height, int freq_bins,
                              hipStream_t stream);

/// Adds per-channel bias[c] to planar [c, plane_size].
void LaunchAddChannelBiasF32(float* d_y, const float* d_bias, int channels,
                             int plane_size, hipStream_t stream);

/// Adds two F32 tensors out[i] = a[i] + b[i].
void LaunchAddF32(const float* d_a, const float* d_b, float* d_out,
                  std::size_t n, hipStream_t stream);

/// Permutes bottleneck output [c_out_blocks=1024, f=8, t] -> [1024, t, 8].
void LaunchReshapeBottleneckTo2dF32(const float* d_in, float* d_out,
                                    int channels, int t_frames, int freq_bins,
                                    hipStream_t stream);

/// Nearest-neighbor 2D upsample [C, H, W] -> [C, H*sH, W*sW].
void LaunchNearestUpsample2dF32(const float* d_in, float* d_out, int channels,
                                int in_h, int in_w, int sh, int sw,
                                hipStream_t stream);

/// Gathers im2col patch columns for a tile of output rows [h0, h1) of Conv2d
/// with stride=1, padding=(pad_h, pad_w), kernel=(kh, kw).
/// Output col shape: [(kh*kw*C_in), (h1-h0)*W_out].
void LaunchIm2ColConv2dTileF32(const float* d_in, float* d_col, int c_in,
                               int in_h, int in_w, int k_h, int k_w, int pad_h,
                               int pad_w, int h0, int h1, hipStream_t stream);

/// Gathers input columns for one ConvTranspose2d coset (rh, rw) over tile
/// qh in [qh0, qh1) where ih = qh + c_h - th, iw = qw + c_w - tw.
void LaunchGatherTConvCosetTileF32(const float* d_in, float* d_col, int c_in,
                                   int in_h, int in_w, int c_h, int c_w,
                                   int n_th, int n_tw, int qh0, int qh1,
                                   hipStream_t stream);

/// Scatters tile output y_coset[C_out, (qh1-qh0)*W_in] + bias[C_out]
/// directly into out[C_out, out_h, out_w] at oh = qh*s_h + rh, ow = qw*s_w +
/// rw.
void LaunchScatterTConvCosetTileF32(const float* d_y_coset, const float* d_bias,
                                    float* d_out, int c_out, int in_w,
                                    int out_h, int out_w, int s_h, int s_w,
                                    int rh, int rw, int qh0, int qh1,
                                    hipStream_t stream);

/// Computes 4096-point Hermitian iFFT and Hann-window multiplication on one
/// stereo channel: d_spec[2, n_frames, 2048] -> d_frames_td[n_frames, 4096].
void LaunchIfft4096FramesF32(const float* d_spec_re_im, const float* d_hann_win,
                             float* d_frames_td, int n_frames,
                             hipStream_t stream);

/// Overlap-adds windowed frames at center=True (trim=2048 front) and writes
/// d_wav_out[out_samples] normalized by overlap-added squared Hann window.
void LaunchOverlapAddIstftF32(const float* d_frames_td, const float* d_hann_win,
                              float* d_wav_out, int n_frames, int hop_size,
                              int out_samples, hipStream_t stream);

}  // namespace gufo::models::ace_music_v1_flash
