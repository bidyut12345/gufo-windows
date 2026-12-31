#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::ace_music_v1_flash {

/// Adds BF16 bias[cols] in place onto d_y[rows, cols] BF16.
void LaunchAddBiasBf16(std::uint16_t* d_y, const std::uint16_t* d_bias,
                       int rows, int cols, hipStream_t stream);

/// Applies SiLU(d_y[rows, cols] + d_bias[cols]) in place on BF16.
void LaunchAddBiasSiluBf16(std::uint16_t* d_y, const std::uint16_t* d_bias,
                           int rows, int cols, hipStream_t stream);

/// Adds BF16 bias[cols] onto F32 output d_y[rows, cols].
void LaunchAddBiasToF32(float* d_y, const std::uint16_t* d_bias, int rows,
                        int cols, hipStream_t stream);

/// Converts F32 array to BF16 array.
void LaunchF32ToBf16(const float* d_in, std::uint16_t* d_out, std::size_t n,
                     hipStream_t stream);

/// Builds static_tail [frames, 3 * hidden] = [src_proj | mask_emb | time_emb]
/// and gathers ace_music_token_embed [frames, 512].
void LaunchBuildDitWindowStaticBf16(
    const std::uint16_t* d_src_proj, const std::uint16_t* d_mask_table,
    const std::uint16_t* d_time_table, const std::uint16_t* d_music_table,
    const std::int32_t* d_codes, int valid_frames, int padded_frames,
    int hidden, int music_dim, int time_embed_rows,
    std::uint16_t* d_static_tail, std::uint16_t* d_music_emb_out,
    hipStream_t stream);

/// Computes flow ODE state input in BF16 directly from F32 state pair:
/// For f < locked: val = (1 - t) * ref[f] + t * noise[f]
/// For locked <= f < valid_frames: val = (1 - t) * x0[f] + t * eps[f]
/// For valid_frames <= f < padded: val = source_f32[f].
void LaunchBuildOdeInputBf16(const float* d_x0, const float* d_eps,
                             const float* d_ref, const float* d_noise,
                             const float* d_source_f32, float t_val, int locked,
                             int valid_frames, int padded_frames, int cols,
                             std::uint16_t* d_out_bf16, hipStream_t stream);

/// Midpoint ODE update helpers on F32 [frames, cols]:
/// If is_midpoint_eval == true: writes out_state = state - t * vel, eps_out =
/// state + (1 - t) * vel. If is_midpoint_eval == false: computes state = (1 -
/// t)*x0 + t*eps into out_state.
void LaunchOdeMixStateF32(const float* d_x0, const float* d_eps, float t_val,
                          float* d_state_out, std::size_t n,
                          hipStream_t stream);

void LaunchOdeStepUpdateF32(const float* d_state, const float* d_vel,
                            float t_val, float* d_x0_out, float* d_eps_out,
                            std::size_t n, hipStream_t stream);

/// Computes 256-element sinusoidal timestep embedding [cos(128), sin(128)]
/// directly on device in BF16 (max_period=10000), avoiding host sync stalls.
void LaunchTimestepSinCosBf16(float t_val, std::uint16_t* d_out_256,
                              hipStream_t stream);

}  // namespace gufo::models::ace_music_v1_flash
