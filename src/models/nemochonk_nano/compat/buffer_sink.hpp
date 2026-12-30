#ifndef GUFO_NEMOCHONK_COMPAT_BUFFER_SINK_HPP_
#define GUFO_NEMOCHONK_COMPAT_BUFFER_SINK_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <gufo/ext/experimental/heap_placement.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <string>
#include <vector>

namespace gufo::hip {

inline constexpr std::size_t DeviceHeapBytes(std::size_t bytes) noexcept {
  constexpr std::size_t kGran = 4096;
  return bytes == 0 ? 0 : ((bytes + kGran - 1) & ~(kGran - 1));
}

class BufferSink {
public:
  BufferSink() = default;
  BufferSink(const BufferSink&) = delete;
  BufferSink& operator=(const BufferSink&) = delete;
  virtual ~BufferSink() = default;

  template<typename T>
  [[nodiscard]] T* Take(std::size_t count) {
    return static_cast<T*>(Device(std::max<std::size_t>(1, count) * sizeof(T)));
  }
  template<typename T>
  [[nodiscard]] bool Pinned(T** pointer, std::size_t bytes, const char* what,
                            unsigned flags = hipHostMallocDefault) {
    return PinnedBytes(reinterpret_cast<void**>(pointer), bytes, what, flags);
  }
  template<typename T>
  [[nodiscard]] bool Mapped(T** pointer, void* pinned, const char* what) {
    return MappedView(reinterpret_cast<void**>(pointer), pinned, what);
  }
  template<typename T>
  [[nodiscard]] bool Loose(T** pointer, std::size_t bytes, const char* what,
                           bool heap = false) {
    return LooseBytes(reinterpret_cast<void**>(pointer), bytes, what, heap);
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] bool lost() const noexcept { return lost_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }

protected:
  [[nodiscard]] virtual void* Device(std::size_t bytes) = 0;
  [[nodiscard]] virtual bool PinnedBytes(void** pointer, std::size_t bytes,
                                         const char* what, unsigned flags) = 0;
  [[nodiscard]] virtual bool MappedView(void** pointer, void* pinned,
                                        const char* what) = 0;
  [[nodiscard]] virtual bool LooseBytes(void** pointer, std::size_t bytes,
                                        const char* what, bool heap) = 0;
  bool ok_{true};
  bool lost_{false};
  std::size_t bytes_{0};
  std::size_t host_bytes_{0};
};

class AllocatingSink final : public BufferSink {
public:
  AllocatingSink(std::vector<void*>& device, HostAllocations& host,
                 std::string* error)
      : device_(device), host_(host), error_(error) {}

private:
  void* Device(std::size_t bytes) override;
  bool PinnedBytes(void** pointer, std::size_t bytes, const char* what,
                   unsigned flags) override;
  bool MappedView(void** pointer, void* pinned, const char* what) override;
  bool LooseBytes(void** pointer, std::size_t bytes, const char* what,
                  bool heap) override;
  bool Check(hipError_t status, const char* what);
  bool Count(bool done, std::size_t bytes) noexcept;

  std::vector<void*>& device_;
  HostAllocations& host_;
  std::string* error_;
};

class CountingSink final : public BufferSink {
private:
  void* Device(std::size_t bytes) override {
    bytes_ += DeviceHeapBytes(bytes);
    return &nothing_;
  }
  bool PinnedBytes(void**, std::size_t bytes, const char*, unsigned) override {
    host_bytes_ += bytes;
    return true;
  }
  bool MappedView(void**, void*, const char*) override { return true; }
  bool LooseBytes(void**, std::size_t bytes, const char*, bool) override {
    bytes_ += DeviceHeapBytes(bytes);
    return true;
  }

  std::byte nothing_{};
};

}  // namespace gufo::hip

#endif  // GUFO_NEMOCHONK_COMPAT_BUFFER_SINK_HPP_
