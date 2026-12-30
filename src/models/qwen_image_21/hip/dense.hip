#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"
#include "src/models/qwen_image_21/hip/wmma.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {
// Exact byte permutation of [row][K] into the fragments of wmma.hpp:
// [K/16][row/16][K%16/8][row%16][8]. Adjacent blocks traverse columns first so
// source pages remain resident while packing a 64-row strip. A padded LDS tile
// coalesces both sides of the permutation. Padding rows are zero.
__global__ void PackDense(const std::uint16_t* input, std::uint16_t* output,
                          int rows, int cols) {
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64;
  const int row = tid / 4, col = (tid % 4) * 16;
  uint4 a{}, b{};
  if (first_row + row < rows && first_col + col < cols) {
    const auto source =
        input + std::size_t(first_row + row) * cols + first_col + col;
    a = *reinterpret_cast<const uint4*>(source);
    b = *reinterpret_cast<const uint4*>(source + 8);
  }
  *reinterpret_cast<uint4*>(&tile[row][col]) = a;
  *reinterpret_cast<uint4*>(&tile[row][col + 8]) = b;
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  const int padded = PaddedRows(rows);
  if (first_row + dest_row < padded && first_col + part * 16 < cols) {
    auto dest = output + std::size_t(first_col / 16 + part) * padded * 16 +
                (first_row + dest_row / 16 * 16) * 16 + dest_row % 16 * 8;
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 128) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

__global__ void PackDenseFromFloat(const float* input, std::uint16_t* output,
                                   int rows, int cols) {
  __shared__ __align__(16) std::uint16_t tile[64][72];
  const int tid = threadIdx.x, first_row = blockIdx.y * 64;
  const int first_col = blockIdx.x * 64;
  const int row = tid / 4, col = (tid % 4) * 16;
  if (first_row + row < rows && first_col + col < cols) {
    const float* src =
        input + std::size_t(first_row + row) * cols + first_col + col;
    if (first_col + col + 16 <= cols) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float4 v = *reinterpret_cast<const float4*>(src + g * 4);
        tile[row][col + g * 4 + 0] = Bf16(v.x).data;
        tile[row][col + g * 4 + 1] = Bf16(v.y).data;
        tile[row][col + g * 4 + 2] = Bf16(v.z).data;
        tile[row][col + g * 4 + 3] = Bf16(v.w).data;
      }
    } else {
      for (int k = 0; k < 16; ++k) {
        tile[row][col + k] =
            first_col + col + k < cols ? Bf16(src[k]).data : 0;
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k)
      tile[row][col + k] = 0;
  }
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  const int padded = PaddedRows(rows);
  if (first_row + dest_row < padded && first_col + part * 16 < cols) {
    auto dest = output + std::size_t(first_col / 16 + part) * padded * 16 +
                (first_row + dest_row / 16 * 16) * 16 + dest_row % 16 * 8;
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 128) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

struct LoraFactorList {
  LoraFactor items[16];
  int count{0};
};

__global__ void FusedLoraPackDense(const std::uint16_t* w_bf16,
                                   std::uint16_t* out_packed, int rows,
                                   int cols, LoraFactorList factors) {
  union Shared {
    struct {
      float u[64][16];
      float d[16][64];
    } mat;
    __align__(16) std::uint16_t tile[64][72];
  };
  __shared__ Shared shared;
  const int tid = threadIdx.x;
  const int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
  const int ty = tid / 16, tx = tid % 16;
  float acc[4][4];
#pragma unroll
  for (int ir = 0; ir < 4; ++ir) {
    const uint2 packed = *reinterpret_cast<const uint2*>(
        w_bf16 + std::size_t(r0 + ty + ir * 16) * cols + c0 + tx * 4);
    const std::uint16_t raw[4] = {
        static_cast<std::uint16_t>(packed.x),
        static_cast<std::uint16_t>(packed.x >> 16),
        static_cast<std::uint16_t>(packed.y),
        static_cast<std::uint16_t>(packed.y >> 16)};
#pragma unroll
    for (int ic = 0; ic < 4; ++ic) {
      acc[ir][ic] = __uint_as_float(static_cast<std::uint32_t>(raw[ic]) << 16);
    }
  }
  const int ur = tid / 4, uc = (tid % 4) * 4;
  const int dr = tid / 16, dc = (tid % 16) * 4;
  for (int f = 0; f < factors.count; ++f) {
    const LoraFactor factor = factors.items[f];
    float delta[4][4]{};
    for (int k0 = 0; k0 < factor.rank; k0 += 16) {
      if ((factor.rank & 3) == 0 && k0 + uc + 4 <= factor.rank) {
        *reinterpret_cast<float4*>(&shared.mat.u[ur][uc]) =
            *reinterpret_cast<const float4*>(
                factor.up + std::size_t(r0 + ur) * factor.rank + k0 + uc);
      } else {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          shared.mat.u[ur][uc + kk] =
              k0 + uc + kk < factor.rank
                  ? factor.up[std::size_t(r0 + ur) * factor.rank + k0 + uc + kk]
                  : 0.0F;
        }
      }
      if (k0 + dr < factor.rank) {
        *reinterpret_cast<float4*>(&shared.mat.d[dr][dc]) =
            *reinterpret_cast<const float4*>(
                factor.down + std::size_t(k0 + dr) * cols + c0 + dc);
      } else {
        *reinterpret_cast<float4*>(&shared.mat.d[dr][dc]) =
            make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float u_val[4];
#pragma unroll
        for (int ir = 0; ir < 4; ++ir)
          u_val[ir] = shared.mat.u[ty + ir * 16][kk];
        const float4 d_val =
            *reinterpret_cast<const float4*>(&shared.mat.d[kk][tx * 4]);
#pragma unroll
        for (int ir = 0; ir < 4; ++ir) {
          delta[ir][0] += u_val[ir] * d_val.x;
          delta[ir][1] += u_val[ir] * d_val.y;
          delta[ir][2] += u_val[ir] * d_val.z;
          delta[ir][3] += u_val[ir] * d_val.w;
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int ir = 0; ir < 4; ++ir)
#pragma unroll
      for (int ic = 0; ic < 4; ++ic)
        acc[ir][ic] += factor.scale * delta[ir][ic];
  }
#pragma unroll
  for (int ir = 0; ir < 4; ++ir) {
    const std::uint16_t b0 = Bf16(acc[ir][0]).data;
    const std::uint16_t b1 = Bf16(acc[ir][1]).data;
    const std::uint16_t b2 = Bf16(acc[ir][2]).data;
    const std::uint16_t b3 = Bf16(acc[ir][3]).data;
    *reinterpret_cast<uint2*>(&shared.tile[ty + ir * 16][tx * 4]) = make_uint2(
        static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16),
        static_cast<std::uint32_t>(b2) |
            (static_cast<std::uint32_t>(b3) << 16));
  }
  __syncthreads();
  const int part = tid / 64, dest_row = tid % 64;
  auto dest = out_packed + std::size_t(c0 / 16 + part) * rows * 16 +
              (r0 + dest_row / 16 * 16) * 16 + dest_row % 16 * 8;
  *reinterpret_cast<uint4*>(dest) =
      *reinterpret_cast<const uint4*>(&shared.tile[dest_row][part * 16]);
  *reinterpret_cast<uint4*>(dest + 128) =
      *reinterpret_cast<const uint4*>(&shared.tile[dest_row][part * 16 + 8]);
}

enum class Output {
  kRows,    // [row][channel]
  kSwiGlu,  // SiLU(gate) * up in PackDense layout
  kValues,  // value blocks of Attention128
};

// Packed operands feed WMMA directly. FP32 accumulation follows increasing K;
// no LDS staging, extra weight copy, probability narrowing or tensor
// conversion. SwiGLU fuses both trained projections and preserves each BF16
// boundary. A wave keeps its operands in registers and refills each one right
// after its last use, so that loads run ahead of the products.
template<int M, int N, int WM, int WN, Output Kind = Output::kRows>
__launch_bounds__(WM * WN * 32) __global__
    void DenseProjection(const std::uint16_t* w, const std::uint16_t* up,
                         const std::uint16_t* x, std::uint16_t* y, int n, int m,
                         int k, int stride) {
  constexpr int G = Kind == Output::kSwiGlu ? 2 : 1;
  constexpr int WR = M / (WM * 16), WT = N / (WN * 16), R = WR * G;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16;
  const int r0 = blockIdx.y * M + wave / WN * WR * 16;
  const int t0 =
      (blockIdx.z * gridDim.x + blockIdx.x) * N + wave % WN * WT * 16;
  if (t0 >= n)
    return;
  const std::size_t padded = PaddedRows(n);
  unsigned w_offset = r0 * 32 + slot * 16, x_offset = t0 * 32 + slot * 16;
  Bytes pw[2] = {(Bytes)w, (Bytes)up}, px = (Bytes)x;
  Fragment a[R], b[WT];
  Accumulator acc[R][WT]{};
  const auto load_a = [&](int i) {
    Barrier();
    OpaqueVector(w_offset);
    a[i] = Load(pw[i % G] + i / G * 512, w_offset);
    Barrier();
  };
  const auto load_b = [&](int j) {
    Barrier();
    OpaqueVector(x_offset);
    b[j] = Load(px + j * 512, x_offset);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < R; ++i)
    load_a(i);
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_b(j);
  for (int left = k / 16 - 1; left >= 0; --left) {
    // The last block reloads itself.
    if (left)
#pragma unroll
      for (int g = 0; g < G; ++g)
        pw[g] += m * 32;
#pragma unroll
    for (int g = 0; g < G; ++g)
      OpaqueScalar(pw[g]);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < R; ++i) {
        // Swapped operands transpose the product.
        if constexpr (Kind == Output::kValues)
          acc[i][j] = Bf16Product(b[j], a[i], acc[i][j]);
        else
          acc[i][j] = Bf16Product(a[i], b[j], acc[i][j]);
        if (j == WT - 1)
          load_a(i);
      }
      if (j == 0) {
        if (left)
          px += padded * 32;
        OpaqueScalar(px);
      }
      load_b(j);
    }
  }
#pragma unroll
  for (int i = 0; i < WR; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int r = r0 + i * 16, t = t0 + j * 16;
      if constexpr (Kind == Output::kValues) {
        // Every lane holds one channel of the even or the odd rows.
        union {
          _Float16 h[8];
          uint4 v;
        } value;
#pragma unroll
        for (int z = 0; z < 8; ++z)
          value.h[z] = t + 2 * z + half < n
                           ? static_cast<_Float16>(float(Bf16(acc[i][j][z])))
                           : _Float16(0);
        if (t < n)
          *reinterpret_cast<uint4*>(
              y +
              (std::size_t(r / 128) * stride + t / 16) * 2 * HeadBlock(128) +
              HeadBlock(128) + r % 128 * 16 + half * 128 + slot * 8) = value.v;
      } else {
        const auto channel = [&](int z) -> unsigned {
          if constexpr (Kind == Output::kSwiGlu) {
            const auto gate = Bf16(acc[2 * i][j][z]);
            const auto value = Bf16(acc[2 * i + 1][j][z]);
            return Bf16(float(SiluBf16(gate)) * float(value)).data;
          } else {
            return Bf16(acc[i][j][z]).data;
          }
        };
        unsigned own[4];
#pragma unroll
        for (int z = 0; z < 4; ++z)
          own[z] = channel(2 * z) | channel(2 * z + 1) << 16;
        const uint4 run = HalfRow(own, half);
        auto* target =
            Kind == Output::kSwiGlu
                ? y + (r / 16 * padded + t) * 16 + half * 128 + slot * 8
                : y + std::size_t(t + slot) * m + r + half * 8;
        if (t + slot < n)
          *reinterpret_cast<uint4*>(target) = run;
      }
    }
}

// Work groups run in x, y, z order. Passes over about 2048 rows leave their
// input in the 32 MiB system-level cache for the next channels, and keep the
// lines of longer outputs from evicting each other. A few more rows cost less
// than another pass over the weights.
dim3 Tiles(int rows, int channels) {
  const unsigned tiles = (rows + 127) / 128;
  const unsigned passes = (tiles + 12) / 16 + (tiles < 4);
  return {(tiles + passes - 1) / passes, static_cast<unsigned>(channels),
          passes};
}

}  // namespace

bool DenseShape(int channels, int inner) {
  return (channels == 4096 && (inner == 4096 || inner == 12288)) ||
         ((channels == 64 || channels == 1024 || channels == 12288) &&
          inner == 4096);
}

void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream) {
  PackDense<<<dim3((cols + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
      input, output, rows, cols);
}

void PackDense16FromFloat(const float* input, std::uint16_t* output, int rows,
                          int cols, hipStream_t stream) {
  PackDenseFromFloat<<<dim3((cols + 63) / 64, (rows + 63) / 64), 256, 0,
                       stream>>>(input, output, rows, cols);
}

bool MergeLoraPackDense16(const std::uint16_t* w_bf16,
                          std::uint16_t* out_packed, int rows, int cols,
                          const LoraFactor* factors, int factor_count,
                          hipStream_t stream) {
  if (rows <= 0 || cols <= 0 || (rows % 64) != 0 || (cols % 64) != 0 ||
      factor_count < 1 || factor_count > 16 || factors == nullptr)
    return false;
  LoraFactorList list{};
  list.count = factor_count;
  for (int i = 0; i < factor_count; ++i)
    list.items[i] = factors[i];
  FusedLoraPackDense<<<dim3(cols / 64, rows / 64), 256, 0, stream>>>(
      w_bf16, out_packed, rows, cols, list);
  return true;
}

bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream) {
  if (rows < 1 || !DenseShape(channels, inner))
    return false;
  if (channels == 64)
    // The final image projection needs the same accumulation order across
    // BLAS database updates. Small channel tiles also expose enough parallel
    // work at low image resolutions.
    DenseProjection<16, 32, 1, 2>
        <<<dim3((rows + 31) / 32, channels / 16), 64, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  else if (rows <= 64 || (rows <= 256 && channels == 4096))
    DenseProjection<128, 32, 2, 2>
        <<<dim3((rows + 31) / 32, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  else
    DenseProjection<256, 128, 4, 2>
        <<<Tiles(rows, channels / 256), 256, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, inner, 0);
  return true;
}

void DenseValues(const std::uint16_t* weights, const std::uint16_t* input,
                 std::uint16_t* output, int stride, int rows, int channels,
                 hipStream_t stream) {
  if (rows <= 256)
    DenseProjection<128, 32, 2, 2, Output::kValues>
        <<<dim3((rows + 31) / 32, channels / 128), 128, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, 4096, stride);
  else
    DenseProjection<256, 128, 4, 2, Output::kValues>
        <<<Tiles(rows, channels / 256), 256, 0, stream>>>(
            weights, nullptr, input, output, rows, channels, 4096, stride);
}

bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream) {
  if (rows < 1 || channels != 12288 || inner != 4096)
    return false;
  if (rows <= 64)
    DenseProjection<128, 32, 4, 2, Output::kSwiGlu>
        <<<dim3((rows + 31) / 32, channels / 128), 256, 0, stream>>>(
            gate, up, input, output, rows, channels, inner, 0);
  else
    DenseProjection<128, 128, 4, 2, Output::kSwiGlu>
        <<<Tiles(rows, channels / 128), 256, 0, stream>>>(
            gate, up, input, output, rows, channels, inner, 0);
  return true;
}
}  // namespace gufo::models::qwen_image_21::hip
