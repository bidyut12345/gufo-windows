#include "src/models/ltx_25/hip_common.hpp"

#include <cmath>
#include <cstring>

#include "src/core/platform/mapped_file.hpp"
#include "src/models/ltx_25/comfy_quant.hip.hpp"

namespace gufo::ltx_25 {
namespace {

__global__ void F32ToBf16Kernel(const float* src, std::uint16_t* dst,
                                std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = FloatToBf16(src[i]);
  }
}

__global__ void AddBiasBf16Kernel(std::uint16_t* y, const std::uint16_t* bias,
                                  int m, int n) {
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row < m && col < n) {
    const std::size_t idx = static_cast<std::size_t>(row) * n + col;
    y[idx] = FloatToBf16(Bf16ToFloat(y[idx]) + Bf16ToFloat(bias[col]));
  }
}

__global__ void TransposeBf16Kernel(const std::uint16_t* src,
                                    std::uint16_t* dst, int src_rows,
                                    int src_cols) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int r = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (r < src_rows && c < src_cols) {
    dst[static_cast<std::size_t>(c) * src_rows + r] =
        src[static_cast<std::size_t>(r) * src_cols + c];
  }
}

}  // namespace

bool DeviceBuffer::Allocate(std::size_t new_bytes, std::string* error) {
  if (new_bytes == 0) {
    Reset();
    return true;
  }
  if (ptr != nullptr && bytes >= new_bytes) {
    return true;
  }
  Reset();
  const hipError_t st = hipMalloc(&ptr, new_bytes);
  if (st != hipSuccess) {
    ptr = nullptr;
    bytes = 0;
    if (error != nullptr) {
      *error = std::string("hipMalloc failed: ") + hipGetErrorString(st);
    }
    return false;
  }
  bytes = new_bytes;
  return true;
}

void DeviceBuffer::Reset() noexcept {
  if (ptr != nullptr) {
    (void)hipFree(ptr);
    ptr = nullptr;
    bytes = 0;
  }
}

bool ReadTensorHost(const ModelInventory& inventory,
                    const TensorDescriptor& desc, std::vector<std::byte>* out,
                    std::string* error) {
  out->resize(static_cast<std::size_t>(desc.payload_bytes));
  if (desc.payload_bytes == 0) return true;
  const auto path = inventory.model_root() / desc.shard;
  std::string open_err;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_err);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open shard " + path.string() + ": " + open_err;
    }
    return false;
  }
  std::size_t read_total = 0;
  while (read_total < out->size()) {
    const std::size_t chunk = platform::ReadFileAt(
        file, out->data() + read_total, out->size() - read_total,
        desc.file_offset + read_total);
    if (chunk == 0) break;
    read_total += chunk;
  }
  platform::CloseFile(file);
  if (read_total != out->size()) {
    if (error != nullptr) {
      *error = "short read for tensor " + desc.name;
    }
    return false;
  }
  return true;
}

bool UploadTensorBf16(const ModelInventory& inventory, std::string_view name,
                      DeviceBuffer* out, hipStream_t stream,
                      std::string* error) {
  const TensorDescriptor* desc = inventory.FindTensor(name);
  if (desc == nullptr) {
    if (error != nullptr) {
      *error = "missing tensor: " + std::string(name);
    }
    return false;
  }
  std::vector<std::byte> host;
  if (!ReadTensorHost(inventory, *desc, &host, error)) {
    return false;
  }
  if (desc->dtype == DType::kBf16) {
    if (!out->Allocate(host.size(), error)) return false;
    const hipError_t st = hipMemcpyAsync(out->ptr, host.data(), host.size(),
                                         hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
      if (error != nullptr) {
        *error = std::string("hipMemcpyAsync failed: ") + hipGetErrorString(st);
      }
      return false;
    }
    (void)hipStreamSynchronize(stream);
    return true;
  }
  if (desc->dtype == DType::kF32) {
    const std::size_t n = host.size() / sizeof(float);
    DeviceBuffer tmp_f32;
    if (!tmp_f32.Allocate(host.size(), error) ||
        !out->Allocate(n * sizeof(std::uint16_t), error)) {
      return false;
    }
    if (hipMemcpyAsync(tmp_f32.ptr, host.data(), host.size(),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      return false;
    }
    hipLaunchKernelGGL(F32ToBf16Kernel,
                       dim3(static_cast<unsigned>((n + 255U) / 256U)),
                       dim3(256), 0, stream, tmp_f32.As<float>(),
                       out->As<std::uint16_t>(), n);
    (void)hipStreamSynchronize(stream);
    return true;
  }
  if (error != nullptr) {
    *error = "unsupported dtype for BF16 upload: " + desc->name;
  }
  return false;
}

bool UploadAndDequantLinearWeight(
    const ModelInventory& inventory, const TensorDescriptor& desc,
    bool is_input_major, const LoraTargetMap* lora_map,
    const LokrTargetMap* lokr_map, DeviceBuffer* out_bf16, int* out_rows,
    int* out_cols, hipStream_t stream, std::string* error) {
  if (desc.shape.size() != 2) {
    if (error != nullptr) {
      *error = "expected 2D linear weight for " + desc.name;
    }
    return false;
  }
  const bool effective_im = is_input_major && desc.dtype == DType::kInt8;
  const int raw_rows = static_cast<int>(desc.shape[0]);
  const int raw_cols = static_cast<int>(desc.shape[1]);
  const int rows = effective_im ? raw_cols : raw_rows;
  const int cols = effective_im ? raw_rows : raw_cols;
  if (out_rows) *out_rows = rows;
  if (out_cols) *out_cols = cols;

  if (desc.dtype == DType::kBf16) {
    if (!effective_im) {
      if (!UploadTensorBf16(inventory, desc.name, out_bf16, stream, error)) {
        return false;
      }
    } else {
      DeviceBuffer tmp;
      if (!UploadTensorBf16(inventory, desc.name, &tmp, stream, error) ||
          !out_bf16->Allocate(static_cast<std::size_t>(rows) * cols * 2U,
                              error)) {
        return false;
      }
      const dim3 block(32, 8);
      const dim3 grid((raw_cols + 31) / 32, (raw_rows + 7) / 8);
      hipLaunchKernelGGL(TransposeBf16Kernel, grid, block, 0, stream,
                         tmp.As<std::uint16_t>(),
                         out_bf16->As<std::uint16_t>(), raw_rows, raw_cols);
      (void)hipStreamSynchronize(stream);
    }
  } else if (desc.dtype == DType::kInt8) {
    const std::string base =
        desc.name.substr(0, desc.name.size() - 7U);  // strip ".weight"
    const TensorDescriptor* scale_desc =
        inventory.FindTensor(base + ".weight_scale");
    if (scale_desc == nullptr) {
      if (error != nullptr) {
        *error = "missing weight_scale for INT8 weight " + desc.name;
      }
      return false;
    }
    const auto groupsize =
        ReadComfyConvrotGroupSize(inventory, desc, cols, error);
    if (!groupsize.has_value()) {
      return false;
    }
    std::vector<std::byte> w_host;
    std::vector<std::byte> s_host;
    if (!ReadTensorHost(inventory, desc, &w_host, error) ||
        !ReadTensorHost(inventory, *scale_desc, &s_host, error)) {
      return false;
    }
    DeviceBuffer d_raw_i8;
    DeviceBuffer d_i8;
    DeviceBuffer d_scale;
    if (!d_raw_i8.Allocate(w_host.size(), error) ||
        !d_scale.Allocate(s_host.size(), error) ||
        !out_bf16->Allocate(static_cast<std::size_t>(rows) * cols * 2U,
                            error)) {
      return false;
    }
    if (hipMemcpyAsync(d_raw_i8.ptr, w_host.data(), w_host.size(),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_scale.ptr, s_host.data(), s_host.size(),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      if (error != nullptr) *error = "hipMemcpyAsync failed for INT8 weight";
      return false;
    }
    const std::int8_t* i8_src = d_raw_i8.As<std::int8_t>();
    if (effective_im) {
      if (!d_i8.Allocate(w_host.size(), error)) return false;
      const dim3 block(32, 8);
      const dim3 grid((raw_cols + 31) / 32, (raw_rows + 7) / 8);
      hipLaunchKernelGGL(TransposeInt8Kernel, grid, block, 0, stream,
                         d_raw_i8.As<std::int8_t>(), d_i8.As<std::int8_t>(),
                         raw_rows, raw_cols);
      i8_src = d_i8.As<std::int8_t>();
    }
    const std::size_t scale_count = s_host.size() / sizeof(float);
    LaunchDequantInt8ToBf16(i8_src, d_scale.As<float>(),
                            out_bf16->As<std::uint16_t>(), rows, cols,
                            scale_count, *groupsize, stream);
    (void)hipStreamSynchronize(stream);
  } else if (desc.dtype == DType::kQ4_0_RocmFp4 ||
             desc.dtype == DType::kQ8_0_RocmFpx) {
    std::vector<std::byte> q_host;
    if (!ReadTensorHost(inventory, desc, &q_host, error)) {
      return false;
    }
    DeviceBuffer d_q;
    const std::size_t elem_count = static_cast<std::size_t>(rows) * cols;
    if (!d_q.Allocate(q_host.size(), error) ||
        !out_bf16->Allocate(elem_count * 2U, error)) {
      return false;
    }
    if (hipMemcpyAsync(d_q.ptr, q_host.data(), q_host.size(),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      if (error != nullptr) *error = "hipMemcpyAsync failed for ROCmFPX weight";
      return false;
    }
    if (desc.dtype == DType::kQ4_0_RocmFp4) {
      LaunchDequantRocmFp4ToBf16(d_q.As<std::uint8_t>(),
                                 out_bf16->As<std::uint16_t>(), elem_count,
                                 stream);
    } else {
      LaunchDequantRocmFp8ToBf16(d_q.As<std::uint8_t>(),
                                 out_bf16->As<std::uint16_t>(), elem_count,
                                 stream);
    }
    (void)hipStreamSynchronize(stream);
  } else {
    if (error != nullptr) {
      *error = "unsupported linear weight dtype for " + desc.name;
    }
    return false;
  }

  // Apply matching LoRA / DoRA / diff terms if present.
  const bool has_lora = lora_map != nullptr && lora_map->contains(desc.name);
  const bool has_lokr = lokr_map != nullptr && lokr_map->contains(desc.name);
  if (has_lora || has_lokr) {
    const std::size_t elem_count = static_cast<std::size_t>(rows) * cols;
    std::vector<float> delta(elem_count, 0.0F);
    if (has_lora) {
      for (const LoraTerm& term : lora_map->at(desc.name)) {
        const LoraPatch* p = term.patch;
        if (p == nullptr) continue;
        const float eff = p->scale * term.strength;
        if (p->diff.data != nullptr) {
          auto d = LoraFloats(
              p->diff, static_cast<std::size_t>(p->first_row) * p->cols,
              static_cast<std::size_t>(p->rows) * p->cols);
          for (int r = 0; r < p->rows && (p->base_row + r) < rows; ++r) {
            for (int c = 0; c < p->cols && c < cols; ++c) {
              delta[static_cast<std::size_t>(p->base_row + r) * cols + c] +=
                  eff * d[static_cast<std::size_t>(r) * p->cols + c];
            }
          }
        } else if (p->down.data != nullptr && p->up.data != nullptr &&
                   p->rank > 0) {
          auto down = LoraFloats(
              p->down, 0, static_cast<std::size_t>(p->rank) * p->cols);
          auto up = LoraFloats(
              p->up, static_cast<std::size_t>(p->first_row) * p->rank,
              static_cast<std::size_t>(p->rows) * p->rank);
          for (int r = 0; r < p->rows && (p->base_row + r) < rows; ++r) {
            for (int c = 0; c < p->cols && c < cols; ++c) {
              double acc = 0.0;
              for (int k = 0; k < p->rank; ++k) {
                acc += static_cast<double>(
                           up[static_cast<std::size_t>(r) * p->rank + k]) *
                       static_cast<double>(
                           down[static_cast<std::size_t>(k) * p->cols + c]);
              }
              delta[static_cast<std::size_t>(p->base_row + r) * cols + c] +=
                  eff * static_cast<float>(acc);
            }
          }
        }
      }
    }
    if (has_lokr) {
      for (const LokrTerm& term : lokr_map->at(desc.name)) {
        const LokrPatch* p = term.patch;
        if (p == nullptr) continue;
        const float eff = p->scale * term.strength;
        if (p->w1_rows * p->w2_rows != rows || p->w1_cols * p->w2_cols != cols) {
          continue;
        }
        for (int r1 = 0; r1 < p->w1_rows; ++r1) {
          for (int r2 = 0; r2 < p->w2_rows; ++r2) {
            const int r = r1 * p->w2_rows + r2;
            for (int c1 = 0; c1 < p->w1_cols; ++c1) {
              const float v1 =
                  p->w1[static_cast<std::size_t>(r1) * p->w1_cols + c1];
              for (int c2 = 0; c2 < p->w2_cols; ++c2) {
                const float v2 =
                    p->w2[static_cast<std::size_t>(r2) * p->w2_cols + c2];
                delta[static_cast<std::size_t>(r) * cols + c1 * p->w2_cols +
                      c2] += eff * v1 * v2;
              }
            }
          }
        }
      }
    }
    DeviceBuffer d_delta;
    if (!d_delta.Allocate(elem_count * sizeof(float), error)) return false;
    if (hipMemcpyAsync(d_delta.ptr, delta.data(), elem_count * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      return false;
    }
    hipLaunchKernelGGL(
        AddScaledFloatToBf16Kernel,
        dim3(static_cast<unsigned>((elem_count + 255U) / 256U)), dim3(256), 0,
        stream, out_bf16->As<std::uint16_t>(), d_delta.As<float>(), elem_count,
        1.0F);
    (void)hipStreamSynchronize(stream);
  }
  return true;
}

bool GemmBf16(rocblas_handle handle, const std::uint16_t* a_mk,
              const std::uint16_t* b_nk, std::uint16_t* c_mn, int m, int n,
              int k, hipStream_t stream, std::string* error) {
  (void)rocblas_set_stream(handle, stream);
  const float alpha = 1.0F;
  const float beta = 0.0F;
  // Row-major C[m,n] = A[m,k] * B[n,k]^T  <=>  Col-major C^T[n,m] = B[k,n]^T * A[k,m]
  const rocblas_status st = rocblas_gemm_ex(
      handle, rocblas_operation_transpose, rocblas_operation_none, n, m, k,
      &alpha, b_nk, rocblas_datatype_bf16_r, k, a_mk, rocblas_datatype_bf16_r,
      k, &beta, c_mn, rocblas_datatype_bf16_r, n, c_mn, rocblas_datatype_bf16_r,
      n, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  if (st != rocblas_status_success) {
    if (error != nullptr) {
      *error = "rocblas_gemm_ex failed with status " + std::to_string(st);
    }
    return false;
  }
  return true;
}

bool LinearBf16(rocblas_handle handle, const std::uint16_t* x_mk,
                const std::uint16_t* w_nk, const std::uint16_t* bias_n,
                std::uint16_t* y_mn, int m, int n, int k, hipStream_t stream,
                std::string* error) {
  if (!GemmBf16(handle, x_mk, w_nk, y_mn, m, n, k, stream, error)) {
    return false;
  }
  if (bias_n != nullptr) {
    const dim3 block(32, 8);
    const dim3 grid((n + 31) / 32, (m + 7) / 8);
    hipLaunchKernelGGL(AddBiasBf16Kernel, grid, block, 0, stream, y_mn, bias_n,
                       m, n);
  }
  return true;
}

}  // namespace gufo::ltx_25
