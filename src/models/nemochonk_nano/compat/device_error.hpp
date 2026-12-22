#pragma once

#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace gufo::hip {

inline bool IsDeviceLoss(hipError_t error) {
  switch (error) {
    case hipErrorNoDevice:
    case hipErrorDeinitialized:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorAssert:
    case hipErrorContextIsDestroyed:
      return true;
    default:
      return false;
  }
}

struct DeviceError : std::runtime_error {
  DeviceError(const std::string& message, bool lost_device)
      : std::runtime_error(message), lost(lost_device) {}

  bool lost;
};

}  // namespace gufo::hip
