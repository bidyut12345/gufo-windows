#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gufo::seedvr2 {

struct VideoMediaInfo {
  int width{0};
  int height{0};
  double fps{24.0};
  int frame_count{0};
};

[[nodiscard]] bool ProbeVideoFile(const std::filesystem::path& path,
                                  VideoMediaInfo* info,
                                  std::string* error = nullptr);

[[nodiscard]] bool DecodeAndResizeVideoRgb24(
    const std::filesystem::path& path, int target_w, int target_h,
    std::vector<std::uint8_t>* rgb24_out, int* frame_count_out,
    double* fps_out, std::string* error = nullptr);

[[nodiscard]] bool EncodeVideoRgb24WithAudio(
    const std::filesystem::path& src_video,
    const std::filesystem::path& out_mp4, int width, int height, double fps,
    const std::vector<std::uint8_t>& rgb24, std::string* error = nullptr);

[[nodiscard]] bool IsImageOutputPath(const std::filesystem::path& path);

[[nodiscard]] bool EncodeImageRgb24(const std::filesystem::path& out_image,
                                    int width, int height,
                                    const std::vector<std::uint8_t>& rgb24,
                                    std::string* error = nullptr);

}  // namespace gufo::seedvr2
