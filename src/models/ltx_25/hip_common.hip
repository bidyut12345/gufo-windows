#include "src/models/ltx_25/hip_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "src/core/platform/mapped_file.hpp"
#include "src/models/ltx_25/comfy_quant.hip.hpp"

namespace gufo::ltx_25 {
namespace {

struct PinnedHostBuffer {
  void* ptr{nullptr};
  std::size_t bytes{0};
  bool is_pinned{false};

  ~PinnedHostBuffer() { Reset(); }

  bool Ensure(std::size_t need) {
    if (need == 0) return true;
    if (ptr != nullptr && bytes >= need) return true;
    Reset();
    if (hipHostMalloc(&ptr, need, hipHostMallocDefault) == hipSuccess) {
      bytes = need;
      is_pinned = true;
      return true;
    }
    ptr = std::malloc(need);
    if (ptr == nullptr) return false;
    bytes = need;
    is_pinned = false;
    return true;
  }

  void Reset() noexcept {
    if (ptr != nullptr) {
      if (is_pinned) {
        (void)hipHostFree(ptr);
      } else {
        std::free(ptr);
      }
      ptr = nullptr;
      bytes = 0;
      is_pinned = false;
    }
  }
};

struct UploadCache {
  std::unordered_map<std::string, platform::PlatformFile> open_files;
  PinnedHostBuffer host_w[2];
  PinnedHostBuffer host_s[2];
  DeviceBuffer d_raw[2];
  DeviceBuffer d_i8[2];
  DeviceBuffer d_scale[2];
  DeviceBuffer d_f32[2];
  hipEvent_t copy_done[2]{nullptr, nullptr};
  bool event_pending[2]{false, false};
  int slot{0};

  ~UploadCache() { Release(nullptr); }

  platform::PlatformFile GetFile(const std::filesystem::path& path,
                                 std::string* error) {
    const std::string key = path.string();
    auto it = open_files.find(key);
    if (it != open_files.end()) {
      return it->second;
    }
    std::string open_err;
    platform::PlatformFile f = platform::OpenReadFile(path, &open_err);
    if (!platform::FileValid(f)) {
      if (error != nullptr) {
        *error = "cannot open shard " + key + ": " + open_err;
      }
      return platform::kInvalidFile;
    }
    if (open_files.size() >= 16) {
      for (auto& [k, handle] : open_files) {
        platform::CloseFile(handle);
      }
      open_files.clear();
    }
    open_files.emplace(key, f);
    return f;
  }

  int AcquireSlot() {
    slot = 1 - slot;
    if (event_pending[slot] && copy_done[slot] != nullptr) {
      (void)hipEventSynchronize(copy_done[slot]);
      event_pending[slot] = false;
    }
    return slot;
  }

  void MarkSlotPending(int s, hipStream_t stream) {
    if (copy_done[s] == nullptr) {
      if (hipEventCreateWithFlags(&copy_done[s],
                                  hipEventDisableTiming |
                                      hipEventBlockingSync) != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        return;
      }
    }
    if (hipEventRecord(copy_done[s], stream) == hipSuccess) {
      event_pending[s] = true;
    } else {
      (void)hipStreamSynchronize(stream);
    }
  }

  void Release(hipStream_t stream) noexcept {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    for (int i = 0; i < 2; ++i) {
      if (event_pending[i] && copy_done[i] != nullptr) {
        (void)hipEventSynchronize(copy_done[i]);
        event_pending[i] = false;
      }
      if (copy_done[i] != nullptr) {
        (void)hipEventDestroy(copy_done[i]);
        copy_done[i] = nullptr;
      }
      host_w[i].Reset();
      host_s[i].Reset();
      d_raw[i].Reset();
      d_i8[i].Reset();
      d_scale[i].Reset();
      d_f32[i].Reset();
    }
    for (auto& [k, handle] : open_files) {
      platform::CloseFile(handle);
    }
    open_files.clear();
  }
};

UploadCache& GetUploadCache() {
  static thread_local UploadCache cache;
  return cache;
}

struct WeightCache {
  struct CachedWeight {
    DeviceBuffer d_raw;
    DeviceBuffer d_scale;
  };

  bool enabled{false};
  std::unordered_map<std::string, CachedWeight> entries;

  ~WeightCache() { Release(nullptr); }

  bool HasHeadroom(std::size_t need) const noexcept {
    std::size_t free_mem = 0;
    std::size_t total_mem = 0;
    if (hipMemGetInfo(&free_mem, &total_mem) != hipSuccess) {
      return false;
    }
    constexpr std::size_t kReserveBytes = 5ULL << 30;
    return free_mem > need + kReserveBytes;
  }

  void Release(hipStream_t stream) noexcept {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
    }
    entries.clear();
  }
};

WeightCache& GetWeightCache() {
  static thread_local WeightCache cache;
  return cache;
}

bool ReadTensorFromFile(platform::PlatformFile file,
                        const TensorDescriptor& desc, void* dst,
                        std::string* error) {
  const std::size_t total = static_cast<std::size_t>(desc.payload_bytes);
  std::size_t read_total = 0;
  while (read_total < total) {
    const std::size_t chunk = platform::ReadFileAt(
        file, static_cast<std::byte*>(dst) + read_total, total - read_total,
        desc.file_offset + read_total);
    if (chunk == 0) break;
    read_total += chunk;
  }
  if (read_total != total) {
    if (error != nullptr) {
      *error = "short read for tensor " + desc.name;
    }
    return false;
  }
  return true;
}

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
  auto& cache = GetUploadCache();
  const platform::PlatformFile file =
      cache.GetFile(inventory.model_root() / desc.shard, error);
  if (!platform::FileValid(file)) {
    return false;
  }
  return ReadTensorFromFile(file, desc, out->data(), error);
}

bool UploadTensorBf16(const ModelInventory& inventory, std::string_view name,
                      DeviceBuffer* out, hipStream_t stream,
                      std::string* error) {
  auto& wcache = GetWeightCache();
  if (wcache.enabled) {
    if (const auto it = wcache.entries.find(std::string(name));
        it != wcache.entries.end()) {
      const std::size_t cached_bytes = it->second.d_raw.bytes;
      if (!out->Allocate(cached_bytes, error)) return false;
      if (cached_bytes > 0 &&
          hipMemcpyAsync(out->ptr, it->second.d_raw.ptr, cached_bytes,
                         hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        if (error != nullptr) {
          *error = "hipMemcpyAsync D2D failed for cached tensor: " +
                   std::string(name);
        }
        return false;
      }
      return true;
    }
  }
  const TensorDescriptor* desc = inventory.FindTensor(name);
  if (desc == nullptr) {
    if (error != nullptr) {
      *error = "missing tensor: " + std::string(name);
    }
    return false;
  }
  const std::size_t payload = static_cast<std::size_t>(desc->payload_bytes);
  auto& cache = GetUploadCache();
  const platform::PlatformFile file =
      cache.GetFile(inventory.model_root() / desc->shard, error);
  if (!platform::FileValid(file)) {
    return false;
  }
  const int s = cache.AcquireSlot();
  if (!cache.host_w[s].Ensure(payload)) {
    if (error != nullptr) *error = "host staging allocation failed";
    return false;
  }
  if (payload > 0 &&
      !ReadTensorFromFile(file, *desc, cache.host_w[s].ptr, error)) {
    return false;
  }
  if (desc->dtype == DType::kBf16) {
    if (!out->Allocate(payload, error)) return false;
    const hipError_t st = hipMemcpyAsync(out->ptr, cache.host_w[s].ptr, payload,
                                         hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
      if (error != nullptr) {
        *error = std::string("hipMemcpyAsync failed: ") + hipGetErrorString(st);
      }
      return false;
    }
    cache.MarkSlotPending(s, stream);
    if (wcache.enabled && out->bytes > 0 && wcache.HasHeadroom(out->bytes)) {
      WeightCache::CachedWeight cw;
      if (cw.d_raw.Allocate(out->bytes, nullptr) &&
          hipMemcpyAsync(cw.d_raw.ptr, out->ptr, out->bytes,
                         hipMemcpyDeviceToDevice, stream) == hipSuccess) {
        wcache.entries.emplace(std::string(name), std::move(cw));
      }
    }
    return true;
  }
  if (desc->dtype == DType::kF32) {
    const std::size_t n = payload / sizeof(float);
    if (!cache.d_f32[s].Allocate(payload, error) ||
        !out->Allocate(n * sizeof(std::uint16_t), error)) {
      return false;
    }
    if (hipMemcpyAsync(cache.d_f32[s].ptr, cache.host_w[s].ptr, payload,
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      return false;
    }
    hipLaunchKernelGGL(F32ToBf16Kernel,
                       dim3(static_cast<unsigned>((n + 255U) / 256U)),
                       dim3(256), 0, stream, cache.d_f32[s].As<float>(),
                       out->As<std::uint16_t>(), n);
    cache.MarkSlotPending(s, stream);
    if (wcache.enabled && out->bytes > 0 && wcache.HasHeadroom(out->bytes)) {
      WeightCache::CachedWeight cw;
      if (cw.d_raw.Allocate(out->bytes, nullptr) &&
          hipMemcpyAsync(cw.d_raw.ptr, out->ptr, out->bytes,
                         hipMemcpyDeviceToDevice, stream) == hipSuccess) {
        wcache.entries.emplace(std::string(name), std::move(cw));
      }
    }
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
    if (!UploadTensorBf16(inventory, desc.name, out_bf16, stream, error)) {
      return false;
    }
  } else if (desc.dtype == DType::kInt8) {
    const auto groupsize =
        ReadComfyConvrotGroupSize(inventory, desc, cols, error);
    if (!groupsize.has_value()) {
      return false;
    }
    auto& wcache = GetWeightCache();
    if (wcache.enabled) {
      if (const auto it = wcache.entries.find(desc.name);
          it != wcache.entries.end()) {
        if (!out_bf16->Allocate(static_cast<std::size_t>(rows) * cols * 2U,
                                error)) {
          return false;
        }
        const std::size_t scale_count =
            it->second.d_scale.bytes / sizeof(float);
        LaunchDequantInt8ToBf16(
            it->second.d_raw.As<std::int8_t>(),
            it->second.d_scale.As<float>(), out_bf16->As<std::uint16_t>(), rows,
            cols, scale_count, *groupsize, stream);
        goto after_dequant;
      }
    }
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
    auto& cache = GetUploadCache();
    const platform::PlatformFile w_file =
        cache.GetFile(inventory.model_root() / desc.shard, error);
    const platform::PlatformFile s_file =
        cache.GetFile(inventory.model_root() / scale_desc->shard, error);
    if (!platform::FileValid(w_file) || !platform::FileValid(s_file)) {
      return false;
    }
    const std::size_t w_bytes = static_cast<std::size_t>(desc.payload_bytes);
    const std::size_t s_bytes =
        static_cast<std::size_t>(scale_desc->payload_bytes);
    const int s = cache.AcquireSlot();
    if (!cache.host_w[s].Ensure(w_bytes) || !cache.host_s[s].Ensure(s_bytes)) {
      if (error != nullptr) *error = "host staging allocation failed";
      return false;
    }
    if (!ReadTensorFromFile(w_file, desc, cache.host_w[s].ptr, error) ||
        !ReadTensorFromFile(s_file, *scale_desc, cache.host_s[s].ptr, error)) {
      return false;
    }
    if (!out_bf16->Allocate(static_cast<std::size_t>(rows) * cols * 2U,
                            error)) {
      return false;
    }
    const std::size_t scale_count = s_bytes / sizeof(float);
    WeightCache::CachedWeight cw;
    const bool do_cache =
        wcache.enabled && wcache.HasHeadroom(w_bytes + s_bytes) &&
        cw.d_raw.Allocate(w_bytes, nullptr) &&
        cw.d_scale.Allocate(s_bytes, nullptr);
    if (do_cache) {
      if (effective_im) {
        if (!cache.d_raw[s].Allocate(w_bytes, error)) return false;
        if (hipMemcpyAsync(cache.d_raw[s].ptr, cache.host_w[s].ptr, w_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(cw.d_scale.ptr, cache.host_s[s].ptr, s_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
          if (error != nullptr) *error = "hipMemcpyAsync failed for INT8 weight";
          return false;
        }
        const dim3 block(32, 8);
        const dim3 grid((raw_cols + 31) / 32, (raw_rows + 7) / 8);
        hipLaunchKernelGGL(TransposeInt8Kernel, grid, block, 0, stream,
                           cache.d_raw[s].As<std::int8_t>(),
                           cw.d_raw.As<std::int8_t>(), raw_rows, raw_cols);
      } else {
        if (hipMemcpyAsync(cw.d_raw.ptr, cache.host_w[s].ptr, w_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(cw.d_scale.ptr, cache.host_s[s].ptr, s_bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
          if (error != nullptr) *error = "hipMemcpyAsync failed for INT8 weight";
          return false;
        }
      }
      LaunchDequantInt8ToBf16(cw.d_raw.As<std::int8_t>(),
                              cw.d_scale.As<float>(),
                              out_bf16->As<std::uint16_t>(), rows, cols,
                              scale_count, *groupsize, stream);
      cache.MarkSlotPending(s, stream);
      wcache.entries.emplace(desc.name, std::move(cw));
    } else {
      cw.d_raw.Reset();
      cw.d_scale.Reset();
      if (!cache.d_raw[s].Allocate(w_bytes, error) ||
          !cache.d_scale[s].Allocate(s_bytes, error)) {
        return false;
      }
      if (hipMemcpyAsync(cache.d_raw[s].ptr, cache.host_w[s].ptr, w_bytes,
                         hipMemcpyHostToDevice, stream) != hipSuccess ||
          hipMemcpyAsync(cache.d_scale[s].ptr, cache.host_s[s].ptr, s_bytes,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (error != nullptr) *error = "hipMemcpyAsync failed for INT8 weight";
        return false;
      }
      const std::int8_t* i8_src = cache.d_raw[s].As<std::int8_t>();
      if (effective_im) {
        if (!cache.d_i8[s].Allocate(w_bytes, error)) return false;
        const dim3 block(32, 8);
        const dim3 grid((raw_cols + 31) / 32, (raw_rows + 7) / 8);
        hipLaunchKernelGGL(TransposeInt8Kernel, grid, block, 0, stream,
                           cache.d_raw[s].As<std::int8_t>(),
                           cache.d_i8[s].As<std::int8_t>(), raw_rows, raw_cols);
        i8_src = cache.d_i8[s].As<std::int8_t>();
      }
      LaunchDequantInt8ToBf16(i8_src, cache.d_scale[s].As<float>(),
                              out_bf16->As<std::uint16_t>(), rows, cols,
                              scale_count, *groupsize, stream);
      cache.MarkSlotPending(s, stream);
    }
  } else if (desc.dtype == DType::kQ4_0_RocmFp4 ||
             desc.dtype == DType::kQ8_0_RocmFpx) {
    const std::size_t elem_count = static_cast<std::size_t>(rows) * cols;
    auto& wcache = GetWeightCache();
    if (wcache.enabled) {
      if (const auto it = wcache.entries.find(desc.name);
          it != wcache.entries.end()) {
        if (!out_bf16->Allocate(elem_count * 2U, error)) {
          return false;
        }
        if (desc.dtype == DType::kQ4_0_RocmFp4) {
          LaunchDequantRocmFp4ToBf16(it->second.d_raw.As<std::uint8_t>(),
                                     out_bf16->As<std::uint16_t>(), elem_count,
                                     stream);
        } else {
          LaunchDequantRocmFp8ToBf16(it->second.d_raw.As<std::uint8_t>(),
                                     out_bf16->As<std::uint16_t>(), elem_count,
                                     stream);
        }
        goto after_dequant;
      }
    }
    auto& cache = GetUploadCache();
    const platform::PlatformFile file =
        cache.GetFile(inventory.model_root() / desc.shard, error);
    if (!platform::FileValid(file)) {
      return false;
    }
    const std::size_t q_bytes = static_cast<std::size_t>(desc.payload_bytes);
    const int s = cache.AcquireSlot();
    if (!cache.host_w[s].Ensure(q_bytes)) {
      if (error != nullptr) *error = "host staging allocation failed";
      return false;
    }
    if (!ReadTensorFromFile(file, desc, cache.host_w[s].ptr, error)) {
      return false;
    }
    if (!out_bf16->Allocate(elem_count * 2U, error)) {
      return false;
    }
    WeightCache::CachedWeight cw;
    const bool do_cache = wcache.enabled && wcache.HasHeadroom(q_bytes) &&
                          cw.d_raw.Allocate(q_bytes, nullptr);
    std::uint8_t* raw_ptr = nullptr;
    if (do_cache) {
      if (hipMemcpyAsync(cw.d_raw.ptr, cache.host_w[s].ptr, q_bytes,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (error != nullptr) {
          *error = "hipMemcpyAsync failed for ROCmFPX weight";
        }
        return false;
      }
      raw_ptr = cw.d_raw.As<std::uint8_t>();
    } else {
      cw.d_raw.Reset();
      if (!cache.d_raw[s].Allocate(q_bytes, error)) {
        return false;
      }
      if (hipMemcpyAsync(cache.d_raw[s].ptr, cache.host_w[s].ptr, q_bytes,
                         hipMemcpyHostToDevice, stream) != hipSuccess) {
        if (error != nullptr) {
          *error = "hipMemcpyAsync failed for ROCmFPX weight";
        }
        return false;
      }
      raw_ptr = cache.d_raw[s].As<std::uint8_t>();
    }
    if (desc.dtype == DType::kQ4_0_RocmFp4) {
      LaunchDequantRocmFp4ToBf16(raw_ptr, out_bf16->As<std::uint16_t>(),
                                 elem_count, stream);
    } else {
      LaunchDequantRocmFp8ToBf16(raw_ptr, out_bf16->As<std::uint16_t>(),
                                 elem_count, stream);
    }
    cache.MarkSlotPending(s, stream);
    if (do_cache) {
      wcache.entries.emplace(desc.name, std::move(cw));
    }
  } else {
    if (error != nullptr) {
      *error = "unsupported linear weight dtype for " + desc.name;
    }
    return false;
  }

after_dequant:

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

void ReleaseUploadCache(hipStream_t stream) noexcept {
  GetUploadCache().Release(stream);
}

void SetWeightCachingEnabled(bool enabled) noexcept {
  GetWeightCache().enabled = enabled;
}

void ReleaseWeightCache(hipStream_t stream) noexcept {
  GetWeightCache().Release(stream);
}

}  // namespace gufo::ltx_25
