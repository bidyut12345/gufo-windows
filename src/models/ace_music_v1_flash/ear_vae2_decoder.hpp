#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "config.hpp"
#include "hip_gemm.hpp"
#include "safetensors.hpp"

namespace gufo::models::ace_music_v1_flash {

/// GPU EAR_VAE2 spectral audio decoder producing 48 kHz interleaved stereo PCM.
class EarVae2Decoder {
public:
  bool Load(const std::string& decoder_dir, const DecoderConfig& cfg,
            std::string* error = nullptr);

  /// Decodes a single latent chunk [frames, 128] into interleaved [frames*1920,
  /// 2] F32.
  bool DecodeChunk(const float* latent_frames_by_128, int frames,
                   std::vector<float>* stereo_interleaved_out,
                   std::string* error = nullptr);

  /// Decodes full latent [total_frames, 128] with chunking matching Python
  /// reference.
  bool Decode(const float* latent_frames_by_128, int total_frames,
              std::vector<float>* stereo_interleaved_out,
              std::string* error = nullptr,
              const std::function<bool()>& is_cancelled = {},
              const std::function<void(int done, int total)>& on_progress = {});

  bool IsLoaded() const noexcept { return loaded_; }

private:
  struct SnakeParams {
    DeviceBuffer<float> alpha;
    DeviceBuffer<float> inv_beta;
    int size = 0;
  };

  struct Conv2dWeights {
    DeviceBuffer<float> weight;  // [c_out, k_h * k_w * c_in]
    DeviceBuffer<float> bias;    // [c_out]
    int c_in = 0;
    int c_out = 0;
    int k_h = 0;
    int k_w = 0;
    int pad_h = 0;
    int pad_w = 0;
  };

  struct TConvCoset {
    int rh = 0;
    int rw = 0;
    int c_h = 0;
    int c_w = 0;
    int n_th = 0;
    int n_tw = 0;
    DeviceBuffer<float> weight;  // [c_out, n_th * n_tw * c_in]
  };

  struct TConvWeights {
    int c_in = 0;
    int c_out = 0;
    int k_h = 0;
    int k_w = 0;
    int s_h = 1;
    int s_w = 1;
    int pad_h = 1;
    int pad_w = 1;
    DeviceBuffer<float> bias;
    std::vector<TConvCoset> cosets;
  };

  struct DecoderBlockWeights {
    SnakeParams act;
    Conv2dWeights conv1;
    TConvWeights tconv;
    bool has_projection = false;
    Conv2dWeights projection;  // 1x1 conv
    int in_channels = 0;
    int out_channels = 0;
    int stride_t = 1;
    int stride_f = 1;
    int freq_bins = 0;
  };

  bool LoadSnake(const SafetensorsFile& sf, const std::string& prefix,
                 SnakeParams* out, std::string* error);
  bool LoadConv(const SafetensorsFile& sf, const std::string& prefix, int pad_h,
                int pad_w, Conv2dWeights* out, std::string* error);
  bool LoadTConv(const SafetensorsFile& sf, const std::string& prefix, int s_h,
                 int s_w, int pad_h, int pad_w, TConvWeights* out,
                 std::string* error);
  bool LoadBlock(const SafetensorsFile& sf, const std::string& prefix, int s_h,
                 int s_w, DecoderBlockWeights* out, std::string* error);

  bool RunConvTiled(const float* d_in, int in_h, int in_w,
                    const Conv2dWeights& conv, float* d_out,
                    std::string* error);
  bool RunTConvCosets(const float* d_in, int in_h, int in_w,
                      const TConvWeights& tconv, float* d_out, int out_h,
                      int out_w, std::string* error);
  bool RunBlock(const DecoderBlockWeights& blk, const float* d_in, int in_t,
                int in_f, DeviceBuffer<float>* out_buf, int* out_t, int* out_f,
                std::string* error);
  bool RunBranch(const float* d_branch_in, int t0, int f0,
                 DeviceBuffer<float>* spec_out, std::string* error);

  DecoderConfig cfg_;
  bool loaded_ = false;

  // Bottleneck1D weights
  SnakeParams bn_act1_;
  Conv2dWeights bn_conv1_;
  SnakeParams bn_act2_;
  Conv2dWeights bn_conv2_;
  Conv2dWeights bn_shortcut_;

  DecoderBlockWeights pre_split_;
  std::vector<DecoderBlockWeights> stream_;
  Conv2dWeights output_conv_;
  DeviceBuffer<float> hann_window_;

  // Reusable GPU workspaces
  DeviceBuffer<float> ws_latent_;
  DeviceBuffer<float> ws_a_;
  DeviceBuffer<float> ws_b_;
  DeviceBuffer<float> ws_c_;
  DeviceBuffer<float> ws_act_;
  DeviceBuffer<float> ws_shortcut_;
  DeviceBuffer<float> ws_col_;
  DeviceBuffer<float> ws_coset_y_;
  DeviceBuffer<float> ws_z_split_;
  DeviceBuffer<float> ws_spec_;
  DeviceBuffer<float> ws_frames_td_;
  DeviceBuffer<float> ws_wav_lr_;
};

}  // namespace gufo::models::ace_music_v1_flash
