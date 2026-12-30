#include "src/models/ming_image_02/hip/blas.hpp"

#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace gufo::models::ming_image_02::hip {
namespace {

void Check(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Ming-Image hipBLASLt failed: " +
                             std::to_string(status));
}

struct Plan {
  hipblasLtMatmulDesc_t op{};
  hipblasLtMatrixLayout_t weight{}, input{}, output{};
  hipblasLtMatmulPreference_t preference{};
  hipblasLtMatmulHeuristicResult_t selected{};
  bool usable{false};
  ~Plan() {
    if (preference)
      (void)hipblasLtMatmulPreferenceDestroy(preference);
    if (output)
      (void)hipblasLtMatmulLayoutDestroySafe(output);
    if (input)
      (void)hipblasLtMatmulLayoutDestroySafe(input);
    if (weight)
      (void)hipblasLtMatmulLayoutDestroySafe(weight);
    if (op)
      (void)hipblasLtMatmulDescDestroy(op);
  }
  static hipblasStatus_t hipblasLtMatmulLayoutDestroySafe(
      hipblasLtMatrixLayout_t layout) {
    return hipblasLtMatrixLayoutDestroy(layout);
  }
};

}  // namespace

struct Gemm::Impl {
  hipblasLtHandle_t handle{};
  std::map<std::tuple<int, int, int, bool>, std::unique_ptr<Plan>> plans;
  Impl() { Check(hipblasLtCreate(&handle)); }
  ~Impl() {
    plans.clear();
    if (handle)
      (void)hipblasLtDestroy(handle);
  }
  Plan& Resolve(int rows, int channels, int inner, bool float_output) {
    const auto key = std::make_tuple(rows, channels, inner, float_output);
    if (const auto found = plans.find(key); found != plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    Check(hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    Check(hipblasLtMatmulDescSetAttribute(
        plan->op, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    Check(hipblasLtMatrixLayoutCreate(&plan->weight, HIP_R_16BF, inner,
                                      channels, inner));
    Check(hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF, inner, rows,
                                      inner));
    Check(hipblasLtMatrixLayoutCreate(&plan->output,
                                      float_output ? HIP_R_32F : HIP_R_16BF,
                                      channels, rows, channels));
    Check(hipblasLtMatmulPreferenceCreate(&plan->preference));
    const std::size_t workspace = 0;
    Check(hipblasLtMatmulPreferenceSetAttribute(
        plan->preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
        sizeof(workspace)));
    std::array<hipblasLtMatmulHeuristicResult_t, 16> candidates{};
    int count = 0;
    const auto status = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->op, plan->weight, plan->input, plan->output, plan->output,
        plan->preference, static_cast<int>(candidates.size()),
        candidates.data(), &count);
    if (status != HIPBLAS_STATUS_NOT_SUPPORTED)
      Check(status);
    const int rank = float_output   ? (channels < 256 ? 5 : 4)
                     : rows <= 512  ? 0
                     : rows >= 4096 ? 0
                                    : 1;
    if (status == HIPBLAS_STATUS_SUCCESS && count > 0) {
      plan->selected = candidates[std::min(rank, count - 1)];
      plan->usable = plan->selected.state == HIPBLAS_STATUS_SUCCESS &&
                     plan->selected.workspaceSize == 0;
      if (plan->usable)
        (void)hipblaslt_ext::getSolutionNameFromAlgo(handle,
                                                     plan->selected.algo);
    }
    auto& result = *plan;
    plans.emplace(key, std::move(plan));
    return result;
  }
};

Gemm::Gemm() : impl_(std::make_unique<Impl>()) {}
Gemm::~Gemm() = default;

bool Gemm::Run(const void* weight, const void* input, void* output, int rows,
               int channels, int inner, bool float_output, hipStream_t stream) {
  if (rows < 16)
    return false;
  auto& plan = impl_->Resolve(rows, channels, inner, float_output);
  if (!plan.usable)
    return false;
  const float alpha = 1.0F, beta = 0.0F;
  Check(hipblasLtMatmul(impl_->handle, plan.op, &alpha, weight, plan.weight,
                        input, plan.input, &beta, output, plan.output, output,
                        plan.output, &plan.selected.algo, nullptr, 0, stream));
  return true;
}

}  // namespace gufo::models::ming_image_02::hip
