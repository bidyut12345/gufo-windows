#include "src/models/nemochonk/vision/encoder.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/gguf_reader.hpp"
#include "src/models/nemochonk/hip/kernels.hpp"
#include "src/models/nemochonk/hip/vision_kernels.hpp"

namespace gufo::models::nemochonk::vision {
namespace {

bool SetErr(std::string* error, std::string msg) {
  if (error != nullptr)
    *error = std::move(msg);
  return false;
}

void CheckHip(hipError_t st, const char* what) {
  if (st != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk vision HIP ") + what +
                             ": " + hipGetErrorString(st));
  }
}

void CheckBlas(hipblasStatus_t st, const char* what) {
  if (st != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("nemochonk vision hipBLAS ") + what +
                             ": " + std::to_string(st));
  }
}

struct DevTensor {
  void* ptr{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
};

struct LayerWeights {
  const float* ln1{nullptr};
  DevTensor attn_q;
  DevTensor attn_k;
  DevTensor attn_v;
  DevTensor attn_out;
  const float* ln2{nullptr};
  DevTensor ffn_gate;
  DevTensor ffn_up;
  DevTensor ffn_down;
};

struct HostTensor {
  const core::GgufTensorInfo* info{nullptr};
  std::vector<float> widened_f32;
  const void* src_ptr() const noexcept {
    return widened_f32.empty() ? info->data : widened_f32.data();
  }
  std::size_t src_bytes() const noexcept {
    return widened_f32.empty() ? info->size_bytes
                               : widened_f32.size() * sizeof(float);
  }
  core::GgmlType dst_type() const noexcept {
    return widened_f32.empty() ? info->type : core::GgmlType::kF32;
  }
};

bool BindTensor(const core::GgufReader& reader, std::string_view name,
                bool required, std::vector<std::uint64_t> expected_dims,
                bool widen_norm_to_f32, std::vector<HostTensor>* out_list,
                std::size_t* out_idx, std::string* error) {
  const auto* info = reader.FindTensor(name);
  if (info == nullptr) {
    if (!required) {
      *out_idx = static_cast<std::size_t>(-1);
      return true;
    }
    return SetErr(error, "mmproj missing required tensor: " + std::string(name));
  }
  if (info->data == nullptr || info->size_bytes == 0) {
    return SetErr(error, "mmproj empty tensor: " + std::string(name));
  }
  if (info->dimensions.size() != expected_dims.size()) {
    return SetErr(error, "mmproj unexpected rank for tensor: " +
                             std::string(name));
  }
  for (std::size_t i = 0; i < expected_dims.size(); ++i) {
    if (info->dimensions[i] != expected_dims[i]) {
      return SetErr(error, "mmproj unexpected shape for tensor: " +
                               std::string(name));
    }
  }

  HostTensor ht;
  ht.info = info;
  if (widen_norm_to_f32) {
    if (info->type == core::GgmlType::kF16) {
      std::size_t count = 1;
      for (const auto d : info->dimensions)
        count *= static_cast<std::size_t>(d);
      ht.widened_f32.resize(count);
      const auto* src = static_cast<const std::uint16_t*>(info->data);
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t h = src[i];
        const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u)
                                   << 16;
        const std::uint32_t exp = (h >> 10) & 0x1Fu;
        const std::uint32_t mant = h & 0x03FFu;
        std::uint32_t bits = 0;
        if (exp == 0) {
          if (mant != 0) {
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) {
              m <<= 1;
              --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
          } else {
            bits = sign;
          }
        } else if (exp == 0x1Fu) {
          bits = sign | 0x7F800000u | (mant << 13);
        } else {
          bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
        std::memcpy(&ht.widened_f32[i], &bits, sizeof(float));
      }
    } else if (info->type == core::GgmlType::kBF16) {
      std::size_t count = 1;
      for (const auto d : info->dimensions)
        count *= static_cast<std::size_t>(d);
      ht.widened_f32.resize(count);
      const auto* src = static_cast<const std::uint16_t*>(info->data);
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(&ht.widened_f32[i], &bits, sizeof(float));
      }
    } else if (info->type != core::GgmlType::kF32) {
      return SetErr(error, "mmproj unsupported float tensor type for: " +
                               std::string(name));
    }
  } else if (info->type != core::GgmlType::kF32 &&
             info->type != core::GgmlType::kF16 &&
             info->type != core::GgmlType::kBF16) {
    return SetErr(error, "mmproj unsupported projection type for: " +
                             std::string(name));
  }

  *out_idx = out_list->size();
  out_list->push_back(std::move(ht));
  return true;
}

}  // namespace

struct Encoder::Impl {
  std::mutex mu;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::vector<void*> device_allocs;

  DevTensor patch_embd;
  const float* pre_ln{nullptr};
  std::vector<LayerWeights> layers;
  const float* mm_input_norm{nullptr};
  DevTensor mm_patch_merger;
  DevTensor mm_1;
  DevTensor mm_2;
  const float* img_break{nullptr};

  // Scratch (grows to fit largest image encoded so far).
  std::size_t scratch_pixels_cap{0};
  std::size_t scratch_patches_cap{0};
  float* d_pixels{nullptr};
  float* d_patches{nullptr};
  float* d_x{nullptr};
  float* d_norm{nullptr};
  std::uint16_t* d_bf16{nullptr};
  float* d_q{nullptr};
  float* d_k{nullptr};
  float* d_v{nullptr};
  float* d_attn{nullptr};
  float* d_gate{nullptr};
  float* d_up{nullptr};
  float* d_ffn_act{nullptr};
  std::uint16_t* d_ffn_bf16{nullptr};
  float* d_tmp{nullptr};
  float* d_unfold{nullptr};

  ~Impl() {
    if (blas != nullptr) {
      (void)hipblasDestroy(blas);
      blas = nullptr;
    }
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
      stream = nullptr;
    }
    FreeScratch();
    for (void* p : device_allocs) {
      if (p != nullptr)
        (void)hipFree(p);
    }
  }

  void FreeScratch() noexcept {
    auto free_ptr = [](auto*& p) {
      if (p != nullptr) {
        (void)hipFree(p);
        p = nullptr;
      }
    };
    free_ptr(d_pixels);
    free_ptr(d_patches);
    free_ptr(d_x);
    free_ptr(d_norm);
    free_ptr(d_bf16);
    free_ptr(d_q);
    free_ptr(d_k);
    free_ptr(d_v);
    free_ptr(d_attn);
    free_ptr(d_gate);
    free_ptr(d_up);
    free_ptr(d_ffn_act);
    free_ptr(d_ffn_bf16);
    free_ptr(d_tmp);
    free_ptr(d_unfold);
    scratch_pixels_cap = 0;
    scratch_patches_cap = 0;
  }

  void EnsureScratch(std::size_t n_pixel_floats, std::size_t n_patches,
                     const PixtralConfig& cfg) {
    if (n_pixel_floats > scratch_pixels_cap) {
      if (d_pixels != nullptr) {
        (void)hipFree(d_pixels);
        d_pixels = nullptr;
      }
      CheckHip(hipMalloc(&d_pixels, n_pixel_floats * sizeof(float)),
               "malloc d_pixels");
      scratch_pixels_cap = n_pixel_floats;
    }
    if (n_patches > scratch_patches_cap) {
      auto free_ptr = [](auto*& p) {
        if (p != nullptr) {
          (void)hipFree(p);
          p = nullptr;
        }
      };
      free_ptr(d_patches);
      free_ptr(d_x);
      free_ptr(d_norm);
      free_ptr(d_bf16);
      free_ptr(d_q);
      free_ptr(d_k);
      free_ptr(d_v);
      free_ptr(d_attn);
      free_ptr(d_gate);
      free_ptr(d_up);
      free_ptr(d_ffn_act);
      free_ptr(d_ffn_bf16);
      free_ptr(d_tmp);
      free_ptr(d_unfold);

      const std::size_t patch_dim = 3 * cfg.patch_size * cfg.patch_size;
      const std::size_t merge2 = cfg.spatial_merge_size * cfg.spatial_merge_size;
      const std::size_t max_w = std::max(cfg.n_embd, cfg.projection_dim);
      const std::size_t n_merged_max =
          (n_patches + merge2 - 1) / merge2 + 1;
      const std::size_t bf16_elems = std::max(
          n_patches * max_w, n_merged_max * cfg.n_embd * merge2);

      CheckHip(hipMalloc(&d_patches, n_patches * patch_dim * sizeof(float)),
               "malloc d_patches");
      CheckHip(hipMalloc(&d_x, n_patches * max_w * sizeof(float)), "malloc d_x");
      CheckHip(hipMalloc(&d_norm, n_patches * cfg.n_embd * sizeof(float)),
               "malloc d_norm");
      CheckHip(
          hipMalloc(&d_bf16, bf16_elems * sizeof(std::uint16_t)),
          "malloc d_bf16");
      CheckHip(hipMalloc(&d_q, n_patches * cfg.n_embd * sizeof(float)),
               "malloc d_q");
      CheckHip(hipMalloc(&d_k, n_patches * cfg.n_embd * sizeof(float)),
               "malloc d_k");
      CheckHip(hipMalloc(&d_v, n_patches * cfg.n_embd * sizeof(float)),
               "malloc d_v");
      CheckHip(hipMalloc(&d_attn, n_patches * cfg.n_embd * sizeof(float)),
               "malloc d_attn");
      CheckHip(hipMalloc(&d_gate, n_patches * cfg.n_ff * sizeof(float)),
               "malloc d_gate");
      CheckHip(hipMalloc(&d_up, n_patches * cfg.n_ff * sizeof(float)),
               "malloc d_up");
      CheckHip(hipMalloc(&d_ffn_act, n_patches * cfg.n_ff * sizeof(float)),
               "malloc d_ffn_act");
      CheckHip(
          hipMalloc(&d_ffn_bf16, n_patches * cfg.n_ff * sizeof(std::uint16_t)),
          "malloc d_ffn_bf16");
      CheckHip(hipMalloc(&d_tmp, n_patches * max_w * sizeof(float)),
               "malloc d_tmp");
      if (mm_patch_merger.ptr != nullptr) {
        CheckHip(hipMalloc(&d_unfold, n_merged_max * cfg.n_embd * merge2 *
                                          sizeof(float)),
                 "malloc d_unfold");
      }
      scratch_patches_cap = n_patches;
    }
  }

  void RunGemm(const DevTensor& w, int out_dim, int in_dim, int rows,
               const float* x_f32, float* out_f32) {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    if (w.type == core::GgmlType::kF32) {
      CheckBlas(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, rows,
                             in_dim, &alpha,
                             static_cast<const float*>(w.ptr), in_dim, x_f32,
                             in_dim, &beta, out_f32, out_dim),
                "Sgemm");
      return;
    }
    if (w.type == core::GgmlType::kBF16) {
      hip::FloatToBf16(stream, x_f32, d_bf16,
                       static_cast<std::size_t>(rows) * in_dim);
      if (hip::GemmBf16Wmma(stream, static_cast<const std::uint16_t*>(w.ptr),
                             d_bf16, out_f32, out_dim, in_dim, rows)) {
        return;
      }
      CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, rows,
                              in_dim, &alpha, w.ptr, HIP_R_16BF, in_dim,
                              d_bf16, HIP_R_16BF, in_dim, &beta, out_f32,
                              HIP_R_32F, out_dim, HIPBLAS_COMPUTE_32F,
                              HIPBLAS_GEMM_DEFAULT),
                "GemmEx BF16");
      return;
    }
    if (w.type == core::GgmlType::kF16) {
      hip::FloatToF16(stream, x_f32, d_bf16,
                      static_cast<std::size_t>(rows) * in_dim);
      CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, rows,
                              in_dim, &alpha, w.ptr, HIP_R_16F, in_dim, d_bf16,
                              HIP_R_16F, in_dim, &beta, out_f32, HIP_R_32F,
                              out_dim, HIPBLAS_COMPUTE_32F,
                              HIPBLAS_GEMM_DEFAULT),
                "GemmEx F16");
      return;
    }
    throw std::runtime_error("nemochonk vision unsupported weight type");
  }

  void RunGemmPreparedBf16(const DevTensor& w, int out_dim, int in_dim, int rows,
                           const std::uint16_t* x_prepared, float* out_f32) {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    if (w.type == core::GgmlType::kBF16) {
      if (hip::GemmBf16Wmma(stream, static_cast<const std::uint16_t*>(w.ptr),
                             x_prepared, out_f32, out_dim, in_dim, rows)) {
        return;
      }
      CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, rows,
                              in_dim, &alpha, w.ptr, HIP_R_16BF, in_dim,
                              x_prepared, HIP_R_16BF, in_dim, &beta, out_f32,
                              HIP_R_32F, out_dim, HIPBLAS_COMPUTE_32F,
                              HIPBLAS_GEMM_DEFAULT),
                "GemmEx BF16 prepared");
      return;
    }
    throw std::logic_error("RunGemmPreparedBf16 called on non-BF16 weight");
  }
};

EncodedImage::~EncodedImage() {
  if (device_ptr != nullptr) {
    (void)hipFree(device_ptr);
    device_ptr = nullptr;
  }
}

Encoder::Encoder(PixtralConfig cfg, std::string identity, bool has_img_break,
                 std::size_t resident_bytes, std::unique_ptr<Impl> impl)
    : cfg_(cfg),
      identity_(std::move(identity)),
      has_img_break_(has_img_break),
      resident_bytes_(resident_bytes),
      impl_(std::move(impl)) {}

Encoder::~Encoder() = default;

std::shared_ptr<Encoder> Encoder::Create(const std::string& path,
                                         std::uint32_t expected_proj_dim,
                                         std::string* error) {
  try {
    auto opened = core::GgufReader::OpenFile(path, error,
                                             {.allow_unsized_tensors = true});
    if (!opened) {
      return nullptr;
    }
    PixtralConfig cfg;
    if (!ParsePixtralConfig(*opened, &cfg, error)) {
      return nullptr;
    }
    if (cfg.projection_dim != expected_proj_dim) {
      SetErr(error, "mmproj projection_dim (" +
                        std::to_string(cfg.projection_dim) +
                        ") does not match model embedding size (" +
                        std::to_string(expected_proj_dim) + ")");
      return nullptr;
    }

    const std::string id = core::GgufIdentityHex(*opened);
    std::vector<HostTensor> host_tensors;
    constexpr std::size_t kInvalid = static_cast<std::size_t>(-1);

    std::size_t idx_patch_embd = kInvalid;
    std::size_t idx_pre_ln = kInvalid;
    std::size_t idx_mm_input_norm = kInvalid;
    std::size_t idx_mm_patch_merger = kInvalid;
    std::size_t idx_mm_1 = kInvalid;
    std::size_t idx_mm_2 = kInvalid;
    std::size_t idx_img_break = kInvalid;

    if (!BindTensor(*opened, "v.patch_embd.weight", true,
                    {cfg.patch_size, cfg.patch_size, 3, cfg.n_embd}, false,
                    &host_tensors, &idx_patch_embd, error) ||
        !BindTensor(*opened, "v.pre_ln.weight", false, {cfg.n_embd}, true,
                    &host_tensors, &idx_pre_ln, error)) {
      return nullptr;
    }

    struct LayerIdx {
      std::size_t ln1{kInvalid};
      std::size_t q{kInvalid};
      std::size_t k{kInvalid};
      std::size_t v{kInvalid};
      std::size_t out{kInvalid};
      std::size_t ln2{kInvalid};
      std::size_t gate{kInvalid};
      std::size_t up{kInvalid};
      std::size_t down{kInvalid};
    };
    std::vector<LayerIdx> layer_idx(cfg.n_layer);
    for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
      const std::string pfx = "v.blk." + std::to_string(il) + ".";
      auto& li = layer_idx[il];
      if (!BindTensor(*opened, pfx + "ln1.weight", true, {cfg.n_embd}, true,
                      &host_tensors, &li.ln1, error) ||
          !BindTensor(*opened, pfx + "attn_q.weight", true,
                      {cfg.n_embd, cfg.n_embd}, false, &host_tensors, &li.q,
                      error) ||
          !BindTensor(*opened, pfx + "attn_k.weight", true,
                      {cfg.n_embd, cfg.n_embd}, false, &host_tensors, &li.k,
                      error) ||
          !BindTensor(*opened, pfx + "attn_v.weight", true,
                      {cfg.n_embd, cfg.n_embd}, false, &host_tensors, &li.v,
                      error) ||
          !BindTensor(*opened, pfx + "attn_out.weight", true,
                      {cfg.n_embd, cfg.n_embd}, false, &host_tensors, &li.out,
                      error) ||
          !BindTensor(*opened, pfx + "ln2.weight", true, {cfg.n_embd}, true,
                      &host_tensors, &li.ln2, error) ||
          !BindTensor(*opened, pfx + "ffn_gate.weight", true,
                      {cfg.n_embd, cfg.n_ff}, false, &host_tensors, &li.gate,
                      error) ||
          !BindTensor(*opened, pfx + "ffn_up.weight", true,
                      {cfg.n_embd, cfg.n_ff}, false, &host_tensors, &li.up,
                      error) ||
          !BindTensor(*opened, pfx + "ffn_down.weight", true,
                      {cfg.n_ff, cfg.n_embd}, false, &host_tensors, &li.down,
                      error)) {
        return nullptr;
      }
    }

    const std::uint64_t merge_dim =
        std::uint64_t{cfg.n_embd} * cfg.spatial_merge_size *
        cfg.spatial_merge_size;
    if (!BindTensor(*opened, "mm.patch_merger.weight", cfg.spatial_merge_size > 1,
                    {merge_dim, cfg.n_embd}, false, &host_tensors,
                    &idx_mm_patch_merger, error) ||
        !BindTensor(*opened, "mm.input_norm.weight",
                    idx_mm_patch_merger != kInvalid, {cfg.n_embd}, true,
                    &host_tensors, &idx_mm_input_norm, error) ||
        !BindTensor(*opened, "mm.1.weight", true,
                    {cfg.n_embd, cfg.projection_dim}, false, &host_tensors,
                    &idx_mm_1, error) ||
        !BindTensor(*opened, "mm.2.weight", true,
                    {cfg.projection_dim, cfg.projection_dim}, false,
                    &host_tensors, &idx_mm_2, error) ||
        !BindTensor(*opened, "v.token_embd.img_break", false,
                    {cfg.projection_dim}, true, &host_tensors, &idx_img_break,
                    error)) {
      return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    CheckHip(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking),
             "stream create");
    CheckBlas(hipblasCreate(&impl->blas), "hipblasCreate");
    CheckBlas(hipblasSetStream(impl->blas, impl->stream), "hipblasSetStream");

    std::size_t resident = 0;
    std::vector<DevTensor> dev_tensors(host_tensors.size());
    for (std::size_t i = 0; i < host_tensors.size(); ++i) {
      void* p = nullptr;
      const std::size_t bytes = host_tensors[i].src_bytes();
      CheckHip(hipMalloc(&p, bytes), "weight malloc");
      impl->device_allocs.push_back(p);
      CheckHip(hipMemcpyAsync(p, host_tensors[i].src_ptr(), bytes,
                              hipMemcpyHostToDevice, impl->stream),
               "weight H2D");
      dev_tensors[i] = {p, host_tensors[i].dst_type()};
      resident += bytes;
    }
    CheckHip(hipStreamSynchronize(impl->stream), "weight sync");

    const auto get_dev = [&](std::size_t idx) -> DevTensor {
      return idx == kInvalid ? DevTensor{} : dev_tensors[idx];
    };
    const auto get_f32 = [&](std::size_t idx) -> const float* {
      return idx == kInvalid ? nullptr
                             : static_cast<const float*>(dev_tensors[idx].ptr);
    };

    impl->patch_embd = get_dev(idx_patch_embd);
    impl->pre_ln = get_f32(idx_pre_ln);
    impl->mm_input_norm = get_f32(idx_mm_input_norm);
    impl->mm_patch_merger = get_dev(idx_mm_patch_merger);
    impl->mm_1 = get_dev(idx_mm_1);
    impl->mm_2 = get_dev(idx_mm_2);
    impl->img_break = get_f32(idx_img_break);
    impl->layers.resize(cfg.n_layer);
    for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
      const auto& li = layer_idx[il];
      auto& dl = impl->layers[il];
      dl.ln1 = get_f32(li.ln1);
      dl.attn_q = get_dev(li.q);
      dl.attn_k = get_dev(li.k);
      dl.attn_v = get_dev(li.v);
      dl.attn_out = get_dev(li.out);
      dl.ln2 = get_f32(li.ln2);
      dl.ffn_gate = get_dev(li.gate);
      dl.ffn_up = get_dev(li.up);
      dl.ffn_down = get_dev(li.down);
    }

    const bool has_img_break = (idx_img_break != kInvalid);
    return std::shared_ptr<Encoder>(
        new Encoder(cfg, id, has_img_break, resident, std::move(impl)));
  } catch (const std::exception& e) {
    SetErr(error, e.what());
    return nullptr;
  }
}

std::shared_ptr<const EncodedImage> Encoder::Encode(const PreparedImage& image,
                                                    std::string* error) {
  try {
    const auto& g = image.grid;
    const std::uint32_t n_patches = g.num_patches();
    const std::size_t expected_pixels =
        std::size_t{3} * g.width * g.height;
    if (image.pixels_chw.size() != expected_pixels || n_patches == 0) {
      SetErr(error, "nemochonk vision Encode invalid prepared image size");
      return nullptr;
    }

    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->EnsureScratch(expected_pixels, n_patches, cfg_);

    hipStream_t s = impl_->stream;
    CheckHip(hipMemcpyAsync(impl_->d_pixels, image.pixels_chw.data(),
                            expected_pixels * sizeof(float),
                            hipMemcpyHostToDevice, s),
             "pixels H2D");

    const int n_embd = static_cast<int>(cfg_.n_embd);
    const int n_ff = static_cast<int>(cfg_.n_ff);
    const int proj_dim = static_cast<int>(cfg_.projection_dim);
    const int patch_dim =
        static_cast<int>(3 * cfg_.patch_size * cfg_.patch_size);
    const int rows = static_cast<int>(n_patches);

    hip::ExtractPatches(s, impl_->d_pixels, impl_->d_patches, g.width,
                        g.height, cfg_.patch_size);
    impl_->RunGemm(impl_->patch_embd, n_embd, patch_dim, rows, impl_->d_patches,
                   impl_->d_x);
    if (impl_->pre_ln != nullptr) {
      hip::RmsNorm(s, impl_->d_x, n_embd, impl_->pre_ln, impl_->d_x, n_embd,
                   n_embd, rows, cfg_.norm_eps);
    }

    const std::size_t hidden_elems = std::size_t{n_patches} * cfg_.n_embd;
    const std::size_t ffn_elems = std::size_t{n_patches} * cfg_.n_ff;

    for (std::uint32_t il = 0; il < cfg_.n_layer; ++il) {
      const auto& l = impl_->layers[il];

      hip::RmsNorm(s, impl_->d_x, n_embd, l.ln1, impl_->d_norm, n_embd, n_embd,
                   rows, cfg_.norm_eps);
      if (l.attn_q.type == core::GgmlType::kBF16 &&
          l.attn_k.type == core::GgmlType::kBF16 &&
          l.attn_v.type == core::GgmlType::kBF16) {
        hip::FloatToBf16(s, impl_->d_norm, impl_->d_bf16, hidden_elems);
        impl_->RunGemmPreparedBf16(l.attn_q, n_embd, n_embd, rows,
                                   impl_->d_bf16, impl_->d_q);
        impl_->RunGemmPreparedBf16(l.attn_k, n_embd, n_embd, rows,
                                   impl_->d_bf16, impl_->d_k);
        impl_->RunGemmPreparedBf16(l.attn_v, n_embd, n_embd, rows,
                                   impl_->d_bf16, impl_->d_v);
      } else {
        impl_->RunGemm(l.attn_q, n_embd, n_embd, rows, impl_->d_norm,
                       impl_->d_q);
        impl_->RunGemm(l.attn_k, n_embd, n_embd, rows, impl_->d_norm,
                       impl_->d_k);
        impl_->RunGemm(l.attn_v, n_embd, n_embd, rows, impl_->d_norm,
                       impl_->d_v);
      }

      hip::Rope2dPixtral(s, impl_->d_q, g.n_patches_x, g.n_patches_y,
                         cfg_.n_head, cfg_.head_dim, cfg_.rope_theta);
      hip::Rope2dPixtral(s, impl_->d_k, g.n_patches_x, g.n_patches_y,
                         cfg_.n_head, cfg_.head_dim, cfg_.rope_theta);
      hip::BidirectionalMhaFlash(s, impl_->d_q, impl_->d_k, impl_->d_v,
                                 impl_->d_attn, n_patches, cfg_.n_head,
                                 cfg_.head_dim);
      impl_->RunGemm(l.attn_out, n_embd, n_embd, rows, impl_->d_attn,
                     impl_->d_tmp);
      hip::Add(s, impl_->d_x, impl_->d_tmp, impl_->d_x, hidden_elems);

      hip::RmsNorm(s, impl_->d_x, n_embd, l.ln2, impl_->d_norm, n_embd, n_embd,
                   rows, cfg_.norm_eps);
      if (l.ffn_gate.type == core::GgmlType::kBF16 &&
          l.ffn_up.type == core::GgmlType::kBF16) {
        hip::FloatToBf16(s, impl_->d_norm, impl_->d_bf16, hidden_elems);
        impl_->RunGemmPreparedBf16(l.ffn_gate, n_ff, n_embd, rows,
                                   impl_->d_bf16, impl_->d_gate);
        impl_->RunGemmPreparedBf16(l.ffn_up, n_ff, n_embd, rows,
                                   impl_->d_bf16, impl_->d_up);
      } else {
        impl_->RunGemm(l.ffn_gate, n_ff, n_embd, rows, impl_->d_norm,
                       impl_->d_gate);
        impl_->RunGemm(l.ffn_up, n_ff, n_embd, rows, impl_->d_norm,
                       impl_->d_up);
      }
      hip::SiluMul(s, impl_->d_gate, impl_->d_up, impl_->d_ffn_act, ffn_elems);
      if (l.ffn_down.type == core::GgmlType::kBF16) {
        hip::FloatToBf16(s, impl_->d_ffn_act, impl_->d_ffn_bf16, ffn_elems);
        impl_->RunGemmPreparedBf16(l.ffn_down, n_embd, n_ff, rows,
                                   impl_->d_ffn_bf16, impl_->d_tmp);
      } else {
        impl_->RunGemm(l.ffn_down, n_embd, n_ff, rows, impl_->d_ffn_act,
                       impl_->d_tmp);
      }
      hip::Add(s, impl_->d_x, impl_->d_tmp, impl_->d_x, hidden_elems);
    }

    int proj_rows = rows;
    if (impl_->mm_patch_merger.ptr != nullptr) {
      hip::RmsNorm(s, impl_->d_x, n_embd, impl_->mm_input_norm, impl_->d_norm,
                   n_embd, n_embd, rows, cfg_.norm_eps);
      hip::PatchMergeUnfold(s, impl_->d_norm, impl_->d_unfold, g.n_patches_x,
                            g.n_patches_y, cfg_.n_embd,
                            cfg_.spatial_merge_size);
      proj_rows = static_cast<int>(g.merged_x * g.merged_y);
      const int merge_in_dim =
          static_cast<int>(cfg_.n_embd * cfg_.spatial_merge_size *
                           cfg_.spatial_merge_size);
      impl_->RunGemm(impl_->mm_patch_merger, n_embd, merge_in_dim, proj_rows,
                     impl_->d_unfold, impl_->d_x);
    }

    impl_->RunGemm(impl_->mm_1, proj_dim, n_embd, proj_rows, impl_->d_x,
                   impl_->d_tmp);
    hip::GeluTanhInplace(
        s, impl_->d_tmp,
        static_cast<std::size_t>(proj_rows) * cfg_.projection_dim);
    impl_->RunGemm(impl_->mm_2, proj_dim, proj_dim, proj_rows, impl_->d_tmp,
                   impl_->d_x);

    auto out = std::make_shared<EncodedImage>();
    out->tokens = g.vision_tokens;
    out->dim = cfg_.projection_dim;
    const std::size_t out_bytes = out->tokens * out->dim * sizeof(float);
    CheckHip(hipMalloc(&out->device_ptr, out_bytes), "malloc EncodedImage");

    if (has_img_break_ && impl_->img_break != nullptr) {
      hip::InsertImgBreakRows(s, impl_->d_x, impl_->img_break, out->device_ptr,
                              g.merged_x, g.merged_y, cfg_.projection_dim);
    } else {
      CheckHip(hipMemcpyAsync(out->device_ptr, impl_->d_x, out_bytes,
                              hipMemcpyDeviceToDevice, s),
               "encoded D2D");
    }
    CheckHip(hipStreamSynchronize(s), "Encode sync");
    return out;
  } catch (const std::exception& e) {
    SetErr(error, e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::nemochonk::vision
