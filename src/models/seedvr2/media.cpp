#include "src/models/seedvr2/media.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace gufo::seedvr2 {
namespace {

FILE* OpenPipeRead(const std::string& cmd) {
#if defined(_WIN32)
  return _popen(cmd.c_str(), "rb");
#else
  return popen(cmd.c_str(), "r");
#endif
}

FILE* OpenPipeWrite(const std::string& cmd) {
#if defined(_WIN32)
  return _popen(cmd.c_str(), "wb");
#else
  return popen(cmd.c_str(), "w");
#endif
}

int ClosePipe(FILE* fp) {
#if defined(_WIN32)
  return _pclose(fp);
#else
  return pclose(fp);
#endif
}

std::string QuoteArg(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else out += c;
  }
  out += "\"";
  return out;
}

}  // namespace

bool ProbeVideoFile(const std::filesystem::path& path, VideoMediaInfo* info,
                    std::string* error) {
  std::ostringstream cmd;
  cmd << "ffprobe -v error -select_streams v:0 "
      << "-show_entries stream=width,height,r_frame_rate,nb_frames "
      << "-of default=noprint_wrappers=1:nokey=0 "
      << QuoteArg(path.string());
  FILE* fp = OpenPipeRead(cmd.str());
  if (!fp) {
    if (error) *error = "failed to launch ffprobe";
    return false;
  }
  char buf[512];
  std::string out;
  while (std::fgets(buf, sizeof(buf), fp) != nullptr) {
    out += buf;
  }
  const int rc = ClosePipe(fp);
  if (rc != 0 || out.empty()) {
    if (error) *error = "ffprobe failed on " + path.string();
    return false;
  }

  VideoMediaInfo res;
  std::istringstream iss(out);
  std::string line;
  while (std::getline(iss, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
      line.pop_back();
    }
    const auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq);
    const std::string val = line.substr(eq + 1);
    if (key == "width") {
      res.width = std::atoi(val.c_str());
    } else if (key == "height") {
      res.height = std::atoi(val.c_str());
    } else if (key == "nb_frames" && val != "N/A") {
      res.frame_count = std::atoi(val.c_str());
    } else if (key == "r_frame_rate") {
      const auto slash = val.find('/');
      if (slash != std::string::npos) {
        const double num = std::atof(val.substr(0, slash).c_str());
        const double den = std::atof(val.substr(slash + 1).c_str());
        if (den > 0.0 && num > 0.0) res.fps = num / den;
      } else {
        const double f = std::atof(val.c_str());
        if (f > 0.0) res.fps = f;
      }
    }
  }
  if (res.width <= 0 || res.height <= 0) {
    if (error) *error = "invalid video dimensions from ffprobe";
    return false;
  }
  if (res.fps <= 0.0 || res.fps > 120.0) res.fps = 24.0;
  *info = res;
  return true;
}

bool DecodeAndResizeVideoRgb24(const std::filesystem::path& path, int target_w,
                                 int target_h,
                                 std::vector<std::uint8_t>* rgb24_out,
                                 int* frame_count_out, double* fps_out,
                                 std::string* error) {
  VideoMediaInfo info;
  if (!ProbeVideoFile(path, &info, error)) return false;

  std::ostringstream cmd;
  cmd << "ffmpeg -v error -i " << QuoteArg(path.string())
      << " -vf scale=" << target_w << ":" << target_h << ":flags=bicubic"
      << " -f rawvideo -pix_fmt rgb24 -";
  FILE* fp = OpenPipeRead(cmd.str());
  if (!fp) {
    if (error) *error = "failed to launch ffmpeg decoder";
    return false;
  }

  const std::size_t frame_bytes =
      static_cast<std::size_t>(target_w) * target_h * 3;
  rgb24_out->clear();
  std::vector<std::uint8_t> chunk(frame_bytes);
  int frames = 0;
  while (true) {
    std::size_t got = 0;
    while (got < frame_bytes) {
      const std::size_t n =
          std::fread(chunk.data() + got, 1, frame_bytes - got, fp);
      if (n == 0) break;
      got += n;
    }
    if (got < frame_bytes) break;
    rgb24_out->insert(rgb24_out->end(), chunk.begin(), chunk.end());
    ++frames;
  }
  const int rc = ClosePipe(fp);
  if (rc != 0 || frames <= 0) {
    if (error) *error = "ffmpeg decode produced no frames";
    return false;
  }
  if (frame_count_out) *frame_count_out = frames;
  if (fps_out) *fps_out = info.fps;
  return true;
}

bool EncodeVideoRgb24WithAudio(const std::filesystem::path& src_video,
                               const std::filesystem::path& out_mp4, int width,
                               int height, double fps,
                               const std::vector<std::uint8_t>& rgb24,
                               std::string* error) {
  std::error_code ec;
  if (!out_mp4.parent_path().empty()) {
    std::filesystem::create_directories(out_mp4.parent_path(), ec);
  }
  std::ostringstream cmd;
  cmd << "ffmpeg -y -v error -f rawvideo -vcodec rawvideo -pix_fmt rgb24"
      << " -s " << width << "x" << height
      << " -r " << fps
      << " -i - -i " << QuoteArg(src_video.string())
      << " -map 0:v:0 -map 1:a? -c:v libx264 -preset fast -crf 18"
      << " -pix_fmt yuv420p -c:a copy -movflags +faststart "
      << QuoteArg(out_mp4.string());
  FILE* fp = OpenPipeWrite(cmd.str());
  if (!fp) {
    if (error) *error = "failed to launch ffmpeg encoder";
    return false;
  }
  const std::size_t written = std::fwrite(rgb24.data(), 1, rgb24.size(), fp);
  const int rc = ClosePipe(fp);
  if (written != rgb24.size() || rc != 0) {
    if (error) *error = "ffmpeg encode failed";
    return false;
  }
  return true;
}

bool IsImageOutputPath(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" ||
         ext == ".bmp" || ext == ".tif" || ext == ".tiff";
}

bool EncodeImageRgb24(const std::filesystem::path& out_image, int width,
                      int height, const std::vector<std::uint8_t>& rgb24,
                      std::string* error) {
  if (width <= 0 || height <= 0) {
    if (error)
      *error = "invalid image output dimensions";
    return false;
  }
  const std::size_t frame_bytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
  if (rgb24.size() < frame_bytes) {
    if (error)
      *error = "insufficient RGB24 bytes for image output";
    return false;
  }
  std::error_code ec;
  if (!out_image.parent_path().empty()) {
    std::filesystem::create_directories(out_image.parent_path(), ec);
  }
  std::ostringstream cmd;
  cmd << "ffmpeg -y -v error -f rawvideo -vcodec rawvideo -pix_fmt rgb24"
      << " -s " << width << "x" << height << " -i - -frames:v 1 "
      << QuoteArg(out_image.string());
  FILE* fp = OpenPipeWrite(cmd.str());
  if (!fp) {
    if (error)
      *error = "failed to launch ffmpeg image encoder";
    return false;
  }
  const std::size_t written = std::fwrite(rgb24.data(), 1, frame_bytes, fp);
  const int rc = ClosePipe(fp);
  if (written != frame_bytes || rc != 0) {
    if (error)
      *error = "ffmpeg image encode failed";
    return false;
  }
  return true;
}

}  // namespace gufo::seedvr2
