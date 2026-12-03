#pragma once

#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>

#include <string>
#include <vector>

#include "src/models/seedvr2/weights.hpp"

namespace gufo::seedvr2 {

struct VaeWeightCache;

VaeWeightCache* CreateVaeWeightCache();
void DestroyVaeWeightCache(VaeWeightCache* cache);

// Encodes RGB24 [T, H, W, 3] -> latent [16, T_lat, H/8, W/8] (BF16 on GPU,
// scaled by 0.9152). Caller owns *d_latent_out (allocated with hipMalloc).
[[nodiscard]] bool VaeEncodeVideoHip(
    const ModelInventory& inv, rocblas_handle blas,
    const std::vector<std::uint8_t>& rgb24, int t, int h, int w,
    hip_bfloat16** d_latent_out, int* t_lat_out, int* h_lat_out, int* w_lat_out,
    std::string* error, VaeWeightCache* cache = nullptr);

// Decodes latent [16, T_lat, H/8, W/8] (BF16 on GPU, scaled by 0.9152) ->
// RGB24 [T, H, W, 3] on host.
[[nodiscard]] bool VaeDecodeVideoHip(
    const ModelInventory& inv, rocblas_handle blas,
    const hip_bfloat16* d_latent, int t_lat, int h_lat, int w_lat, int target_t,
    int target_h, int target_w, std::vector<std::uint8_t>* rgb24_out,
    std::string* error, VaeWeightCache* cache = nullptr);

}  // namespace gufo::seedvr2
