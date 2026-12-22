#pragma once

#include <stdexcept>

namespace gufo::sampling {

class NonfiniteLogits : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

}  // namespace gufo::sampling
