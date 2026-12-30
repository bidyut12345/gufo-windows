#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/models/ming_image_02/hip/bf16.hpp"
#include "src/models/ming_image_02/hip/runtime.hpp"
#include "src/models/ming_image_02/hip/wmma.hpp"

namespace gufo::models::ming_image_02::hip {
namespace {

constexpr int PaddedChannels(int channels) {
  return (channels + 15) / 16 * 16;
}

union Chunk {
  uint4 v;
  uint2 low;
  std::uint16_t h[8];
};

__device__ __forceinline__ float Value(std::uint16_t x) {
  return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ float Round(float x) {
  return Value(Bf16(x).data);
}

__global__ void PackDenseKernel(const std::uint16_t* input,
                                std::uint16_t* output, int rows, int cols) {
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
  const int padded = static_cast<int>(PaddedRows(rows));
  if (first_row + dest_row < padded && first_col + part * 16 < cols) {
    auto dest = output + std::size_t(first_col / 16 + part) * padded * 16 +
                (first_row + dest_row / 16 * 16) * 16 + dest_row % 16 * 8;
    *reinterpret_cast<uint4*>(dest) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16]);
    *reinterpret_cast<uint4*>(dest + 128) =
        *reinterpret_cast<const uint4*>(&tile[dest_row][part * 16 + 8]);
  }
}

__global__ void OrderTaps(const std::uint16_t* w, std::uint16_t* y,
                          int channels, int taps) {
  const int columns = PaddedChannels(channels) * taps;
  for (int k = threadIdx.x; k < columns; k += blockDim.x) {
    const int c = k / (16 * taps) * 16 + k % 16, tap = k / 16 % taps;
    y[std::size_t(blockIdx.x) * columns + k] =
        c < channels ? w[(std::size_t(blockIdx.x) * channels + c) * taps + tap]
                     : 0;
  }
}

template<bool Normalize>
__global__ void ImageBlocks(const std::uint16_t* x, const std::uint16_t* gamma,
                            std::uint16_t* y, int height, int width,
                            int channels) {
  const int row = blockIdx.y;
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (column >= width + 2)
    return;
  const bool inside =
      row >= 1 && row <= height && column >= 1 && column <= width;
  const auto* source =
      x + (std::size_t(row - 1) * width + column - 1) * channels;
  const auto load = [&](int c) {
    Chunk chunk{};
    if (inside && c < channels) {
      if (channels >= 8)
        chunk.v = *reinterpret_cast<const uint4*>(source + c);
      else
        chunk.low = *reinterpret_cast<const uint2*>(source);
    }
    return chunk;
  };
  float inverse = 0, scale = 0;
  if constexpr (Normalize) {
    float sums[8]{};
    for (int c = 0; c < channels; c += 8) {
      const Chunk chunk = load(c);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = Value(chunk.h[i]);
        sums[i] += v * v;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      sums[i] += sums[i + 4];
    inverse =
        1.0F / fmaxf(sqrtf(sums[0] + sums[2] + (sums[1] + sums[3])), 1e-12F);
    scale = sqrtf(static_cast<float>(channels));
  }
  const int padded = PaddedChannels(channels);
  auto* target = y + std::size_t(row) * padded * (width + 2) + column * 8;
  for (int c = 0; c < padded; c += 8) {
    Chunk chunk = load(c);
    if constexpr (Normalize) {
      const Chunk weight{.v = *reinterpret_cast<const uint4*>(gamma + c)};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = Round(Round(Value(chunk.h[i]) * inverse) * scale);
        chunk.h[i] = SiluBf16(Bf16(v * Value(weight.h[i]))).data;
      }
    }
    *reinterpret_cast<uint4*>(target) = chunk.v;
    target += (width + 2) * 8;
  }
}

template<int WR, int WM, int WN, int Kernel, Sampling Mode>
__launch_bounds__(WM * WN * 32) __global__
    void Convolution(const std::uint16_t* x, const std::uint16_t* w,
                     const std::uint16_t* bias, const std::uint16_t* residual,
                     std::uint16_t* y, int width, int channels, int outputs) {
  constexpr int WT = 4;
  constexpr bool kHalf = Mode == Sampling::kHalf;
  constexpr bool kDouble = Mode == Sampling::kDouble;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int slot = lane % 16, half = lane / 16, row = blockIdx.z;
  const int r0 = (blockIdx.x * WM + wave / WN) * WR * 16;
  int t0 = (blockIdx.y * WN + wave % WN) * WT * 16;
  if (t0 >= width)
    return;
  if constexpr (Kernel == 1)
    t0 = max(0, min(t0, width - WT * 16));
  std::size_t chunk = 16, step = channels * 32;
  std::size_t lines[Kernel]{};
  unsigned offset = unsigned(t0 + slot) * channels * 2, middle = 0;
  if constexpr (Kernel == 3) {
    chunk = ((kHalf ? width * 2 : kDouble ? width / 2 : width) + 2) * 16;
    step = kHalf ? 512 : kDouble ? 128 : 256;
#pragma unroll
    for (int i = 0; i < 3; ++i)
      lines[i] = chunk * (channels / 8) *
                 (kHalf     ? row * 2 + i + 1
                  : kDouble ? (row + i + 1) / 2
                            : row + i);
    offset = (kHalf     ? (t0 + slot) * 2 + 1
              : kDouble ? (t0 + slot + 1) / 2
                        : t0 + slot) *
             16;
    middle = (t0 + slot + 2) / 2 * 16;
  }
  const auto weight_step = PaddedChannels(outputs) * 32;
  Bytes pw = (Bytes)w, image = (Bytes)x, low = image + lines[0],
        high = low + chunk;
  Fragment a[WR], b[WT];
  Accumulator acc[WR][WT]{};
  unsigned w_offset = r0 * 32 + slot * 16, x_offset = offset;
  const auto load_a = [&](int i) {
    Barrier();
    OpaqueVector(w_offset);
    a[i] = Load(pw + i * 512, w_offset);
    Barrier();
  };
  const auto load_b = [&](int j) {
    Barrier();
    OpaqueVector(x_offset);
    b[j] = Load(low + j * step, x_offset, high + j * step, x_offset);
    Barrier();
  };
#pragma unroll
  for (int i = 0; i < WR; ++i)
    load_a(i);
#pragma unroll
  for (int j = 0; j < WT; ++j)
    load_b(j);
  int line = 0, column = 0;
#pragma clang loop unroll(disable)
  for (int left = channels / 16 * Kernel * Kernel; left; --left) {
    if (left > 1) {
      pw += weight_step;
      if (++column == Kernel) {
        column = 0;
        if (++line == Kernel) {
          line = 0;
          image += 2 * chunk;
        }
      }
      low = image + lines[line] + (kDouble ? column / 2 : column) * 16;
      high = low + chunk;
      if constexpr (kDouble)
        x_offset = column == 1 ? middle : offset;
    }
    OpaqueScalar(pw);
    OpaqueScalar(low);
    OpaqueScalar(high);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < WR; ++i) {
        acc[i][j] = Bf16Product(a[i], b[j], acc[i][j]);
        if (j == WT - 1)
          load_a(i);
      }
      load_b(j);
    }
  }
  const auto read = [&](const std::uint16_t* source) {
    Chunk value{};
    if (outputs >= 16)
      value.v = *reinterpret_cast<const uint4*>(source);
    else if (half == 0)
      value.low = *reinterpret_cast<const uint2*>(source);
    return value;
  };
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    const int r = r0 + i * 16 + half * 8;
    Chunk add{};
    if (bias)
      add = read(bias + r);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
      const int t = t0 + j * 16 + slot;
      const std::size_t at = (std::size_t(row) * width + t) * outputs + r;
      unsigned own[4];
#pragma unroll
      for (int z = 0; z < 4; ++z)
        own[z] = Bf16(acc[i][j][2 * z]).data |
                 unsigned(Bf16(acc[i][j][2 * z + 1]).data) << 16;
      Chunk value{.v = HalfRow(own, half)};
      if (t < width) {
#pragma unroll
        for (int z = 0; z < 8; ++z)
          value.h[z] = Bf16(Value(value.h[z]) + Value(add.h[z])).data;
        if (residual) {
          const Chunk other = read(residual + at);
#pragma unroll
          for (int z = 0; z < 8; ++z)
            value.h[z] = Bf16(Value(value.h[z]) + Value(other.h[z])).data;
        }
        if (outputs >= 16)
          *reinterpret_cast<uint4*>(y + at) = value.v;
        else if (half == 0)
          *reinterpret_cast<uint2*>(y + at) = value.low;
      }
    }
  }
}

}  // namespace

void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream) {
  PackDenseKernel<<<dim3((cols + 63) / 64, (rows + 63) / 64), 256, 0, stream>>>(
      input, output, rows, cols);
}

bool ConvolutionShape(int channels, int outputs, int kernel) {
  return ((kernel == 3 && channels == 4) ||
          ((kernel == 1 || kernel == 3) && channels >= 16 &&
           channels % 16 == 0)) &&
         (outputs == 4 || (outputs >= 16 && outputs % 16 == 0));
}

int ConvolutionColumns(int channels, int kernel) {
  return PaddedChannels(channels) * kernel * kernel;
}

void OrderConvolution(const std::uint16_t* weights, std::uint16_t* output,
                      int outputs, int channels, int kernel,
                      hipStream_t stream) {
  OrderTaps<<<outputs, 256, 0, stream>>>(weights, output, channels,
                                         kernel * kernel);
}

void PackImage(const std::uint16_t* input, const std::uint16_t* gamma,
               std::uint16_t* output, int height, int width, int channels,
               hipStream_t stream) {
  const dim3 grid((width + 2 + 255) / 256, height + 2);
  if (gamma)
    ImageBlocks<true><<<grid, 256, 0, stream>>>(input, gamma, output, height,
                                                width, channels);
  else
    ImageBlocks<false><<<grid, 256, 0, stream>>>(input, gamma, output, height,
                                                 width, channels);
}

bool Convolve(const std::uint16_t* input, const std::uint16_t* weights,
              const std::uint16_t* bias, const std::uint16_t* residual,
              std::uint16_t* output, int height, int width, int channels,
              int outputs, int kernel, Sampling sampling, hipStream_t stream) {
  if (!ConvolutionShape(channels, outputs, kernel) || height < 1 || width < 1 ||
      (sampling != Sampling::kSame && (kernel != 3 || outputs % 96)) ||
      (sampling == Sampling::kHalf && (height % 2 || width % 2)))
    return false;
  const auto launch = [&]<int WR, int WM, int WN, int Kernel, Sampling Mode>() {
    Convolution<WR, WM, WN, Kernel, Mode>
        <<<dim3(PaddedChannels(outputs) / (WR * WM * 16),
                (width + WN * 64 - 1) / (WN * 64), height),
           WM * WN * 32, 0, stream>>>(input, weights, bias, residual, output,
                                      width, PaddedChannels(channels), outputs);
  };
  const auto same = [&]<int Kernel>() {
    if (outputs % 96 == 0)
      launch.template operator()<3, 2, 2, Kernel, Sampling::kSame>();
    else if (outputs % 144 == 0)
      launch.template operator()<3, 3, 2, Kernel, Sampling::kSame>();
    else
      launch.template operator()<1, 1, 2, Kernel, Sampling::kSame>();
  };
  if (sampling == Sampling::kHalf) {
    height /= 2;
    width /= 2;
    launch.template operator()<3, 2, 2, 3, Sampling::kHalf>();
  } else if (sampling == Sampling::kDouble) {
    height *= 2;
    width *= 2;
    launch.template operator()<3, 2, 2, 3, Sampling::kDouble>();
  } else if (kernel == 3) {
    same.template operator()<3>();
  } else {
    width *= height;
    height = 1;
    same.template operator()<1>();
  }
  return true;
}

}  // namespace gufo::models::ming_image_02::hip
