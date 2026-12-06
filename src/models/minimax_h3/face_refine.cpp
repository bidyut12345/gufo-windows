#include "src/models/minimax_h3/face_refine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/platform/process.hpp>
#include <iostream>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sha256.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

double Lanczos3Weight(double x) noexcept {
  constexpr double kPi = 3.14159265358979323846;
  const double ax = std::abs(x);
  if (ax >= 3.0) {
    return 0.0;
  }
  if (ax < 1.0e-8) {
    return 1.0;
  }
  const double pix = kPi * ax;
  return (3.0 * std::sin(pix) * std::sin(pix / 3.0)) / (pix * pix);
}

struct Lanczos1DPlan {
  int dst_size{0};
  std::vector<int> lefts;
  std::vector<int> rights;
  std::vector<int> offsets;
  std::vector<float> weights;
};

Lanczos1DPlan BuildLanczos1DPlan(int src_size, int dst_size) {
  Lanczos1DPlan plan;
  plan.dst_size = dst_size;
  plan.lefts.resize(static_cast<std::size_t>(dst_size));
  plan.rights.resize(static_cast<std::size_t>(dst_size));
  plan.offsets.resize(static_cast<std::size_t>(dst_size) + 1U, 0);

  const double scale = static_cast<double>(src_size) / dst_size;
  const double inv_scale = src_size > dst_size ? 1.0 / scale : 1.0;
  const double support = 3.0 / inv_scale;

  std::size_t total_taps = 0;
  for (int d = 0; d < dst_size; ++d) {
    const double c = (d + 0.5) * scale - 0.5;
    const int left = std::max(0, static_cast<int>(std::floor(c - support)));
    const int right =
        std::min(src_size - 1, static_cast<int>(std::ceil(c + support)));
    plan.lefts[static_cast<std::size_t>(d)] = left;
    plan.rights[static_cast<std::size_t>(d)] = right;
    plan.offsets[static_cast<std::size_t>(d)] = static_cast<int>(total_taps);
    total_taps += static_cast<std::size_t>(std::max(0, right - left + 1));
  }
  plan.offsets[static_cast<std::size_t>(dst_size)] =
      static_cast<int>(total_taps);
  plan.weights.resize(total_taps);

  for (int d = 0; d < dst_size; ++d) {
    const double c = (d + 0.5) * scale - 0.5;
    const int left = plan.lefts[static_cast<std::size_t>(d)];
    const int right = plan.rights[static_cast<std::size_t>(d)];
    const int base = plan.offsets[static_cast<std::size_t>(d)];
    double sum_w = 0.0;
    for (int s = left; s <= right; ++s) {
      const double w = Lanczos3Weight((c - s) * inv_scale);
      sum_w += w;
      plan.weights[static_cast<std::size_t>(base + (s - left))] =
          static_cast<float>(w);
    }
    const double inv = sum_w > 1.0e-8 ? (1.0 / sum_w) : 1.0;
    for (int s = left; s <= right; ++s) {
      const std::size_t idx = static_cast<std::size_t>(base + (s - left));
      plan.weights[idx] = static_cast<float>(plan.weights[idx] * inv);
    }
  }
  return plan;
}

const Lanczos1DPlan& GetCachedLanczos1DPlan(int src_size, int dst_size) {
  struct CacheSlot {
    int src{0};
    int dst{0};
    std::uint64_t stamp{0};
    Lanczos1DPlan plan;
  };
  thread_local std::array<CacheSlot, 16> slots{};
  thread_local std::uint64_t clock_tick = 0;
  ++clock_tick;
  std::size_t victim = 0;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    if (slots[i].src == src_size && slots[i].dst == dst_size &&
        slots[i].plan.dst_size == dst_size) {
      slots[i].stamp = clock_tick;
      return slots[i].plan;
    }
    if (slots[i].stamp < slots[victim].stamp) {
      victim = i;
    }
  }
  slots[victim] = {.src = src_size,
                   .dst = dst_size,
                   .stamp = clock_tick,
                   .plan = BuildLanczos1DPlan(src_size, dst_size)};
  return slots[victim].plan;
}

#if defined(ENGINE_ENABLE_HIP)

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct TempDirGuard {
  std::filesystem::path path;
  ~TempDirGuard() {
    if (!path.empty()) {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  }
};

std::filesystem::path FindTrackerScript() {
  std::error_code fs_err;
  const std::filesystem::path cwd = std::filesystem::current_path(fs_err);
  if (!fs_err) {
    std::filesystem::path probe = cwd;
    for (int depth = 0; depth < 6; ++depth) {
      const std::filesystem::path candidate =
          probe / "tools" / "vision" / "track_faces.py";
      if (std::filesystem::is_regular_file(candidate, fs_err)) {
        return candidate;
      }
      if (!probe.has_parent_path() || probe.parent_path() == probe) {
        break;
      }
      probe = probe.parent_path();
    }
  }
  return {};
}

std::filesystem::path FindVisionModel(
    const std::filesystem::path& explicit_path, std::string_view filename) {
  std::error_code fs_err;
  if (!explicit_path.empty() &&
      std::filesystem::is_regular_file(explicit_path, fs_err)) {
    return explicit_path;
  }
  std::vector<std::filesystem::path> roots;
  auto push_env = [&](const char* name, bool append_cache) {
    if (const char* val = std::getenv(name); val != nullptr && *val != '\0') {
      std::filesystem::path base(val);
      if (append_cache) {
        base /= ".cache";
      }
      roots.push_back(base / "gufo" / "vision");
    }
  };
  push_env("GUFO_CACHE_DIR", false);
  push_env("XDG_CACHE_HOME", false);
  push_env("USERPROFILE", true);
  push_env("HOME", true);
  push_env("LOCALAPPDATA", false);
  for (const auto& dir : roots) {
    const std::filesystem::path candidate = dir / filename;
    if (std::filesystem::is_regular_file(candidate, fs_err)) {
      return candidate;
    }
  }
  return {};
}

std::string FindPythonExecutable() {
  for (std::string_view name : {"python3", "python"}) {
    const std::filesystem::path found = gufo::platform::FindExecutable(name);
    if (!found.empty()) {
      return found.string();
    }
  }
  return {};
}

bool WritePpmImage(const std::filesystem::path& path, const core::Image& img,
                   std::string* error) {
  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    SetError(error, "failed to create temporary face-refine reference PPM");
    return false;
  }
  out << "P6\n" << img.width << ' ' << img.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(img.pixels.data()),
            static_cast<std::streamsize>(img.pixels.size()));
  if (!out) {
    SetError(error, "failed to write temporary face-refine reference PPM");
    return false;
  }
  return true;
}

bool DetectAndTrackFaces(
    const GenerationRequest& request, std::span<const core::Image> ref_images,
    int frame_count, int width, int height, std::span<const std::uint8_t> rgb24,
    std::vector<FaceTrack>* out_tracks,
    std::vector<std::optional<FaceCropBox>>* out_ref_boxes,
    std::string* error) {
  out_tracks->clear();
  if (out_ref_boxes != nullptr) {
    out_ref_boxes->assign(ref_images.size(), std::nullopt);
  }
  const std::filesystem::path script = FindTrackerScript();
  if (script.empty()) {
    SetError(error,
             "MiniMax H3 face-refine requires tools/vision/track_faces.py");
    return false;
  }
  const std::string python_exe = FindPythonExecutable();
  if (python_exe.empty()) {
    SetError(
        error,
        "MiniMax H3 face-refine requires python with OpenCV (cv2) on PATH");
    return false;
  }
  const std::filesystem::path detector = FindVisionModel(
      request.face_detector_model, "face_detection_yunet_2023mar.onnx");
  const std::filesystem::path embedder = FindVisionModel(
      request.face_embedder_model, "face_recognition_sface_2021dec.onnx");
  if (detector.empty() || embedder.empty()) {
    SetError(error,
             "MiniMax H3 face-refine could not locate YuNet/SFace ONNX models "
             "in ~/.cache/gufo/vision/ (pass --face-detector-onnx / "
             "--face-embedder-onnx)");
    return false;
  }

  std::error_code fs_err;
  const std::string stamp =
      std::to_string(Clock::now().time_since_epoch().count());
  TempDirGuard temp;
  temp.path = std::filesystem::temp_directory_path(fs_err) /
              ("gufo-face-refine-" + stamp);
  std::filesystem::create_directories(temp.path, fs_err);
  if (fs_err) {
    SetError(error, "cannot create temp directory for face tracking");
    return false;
  }

  const std::filesystem::path raw_rgb_path = temp.path / "frames.rgb24";
  {
    std::ofstream raw_out(raw_rgb_path, std::ios::binary);
    raw_out.write(reinterpret_cast<const char*>(rgb24.data()),
                  static_cast<std::streamsize>(rgb24.size()));
    if (!raw_out) {
      SetError(error, "failed writing frames for face tracking");
      return false;
    }
  }

  std::vector<std::string> ref_paths;
  ref_paths.reserve(ref_images.size());
  for (std::size_t i = 0; i < ref_images.size(); ++i) {
    const std::filesystem::path p =
        temp.path / ("ref_" + std::to_string(i) + ".ppm");
    if (!WritePpmImage(p, ref_images[i], error)) {
      return false;
    }
    ref_paths.push_back(p.string());
  }

  std::vector<std::string> args;
  args.push_back(python_exe);
  args.push_back(script.string());
  args.push_back("--raw-rgb");
  args.push_back(raw_rgb_path.string());
  args.push_back("--width");
  args.push_back(std::to_string(width));
  args.push_back("--height");
  args.push_back(std::to_string(height));
  args.push_back("--frames");
  args.push_back(std::to_string(frame_count));
  args.push_back("--detector");
  args.push_back(detector.string());
  args.push_back("--embedder");
  args.push_back(embedder.string());
  args.push_back("--refs");
  for (const std::string& rp : ref_paths) {
    args.push_back(rp);
  }

  std::string json_out;
  if (!gufo::platform::RunCapture(python_exe.c_str(), args, &json_out, error)) {
    return false;
  }

  try {
    const json::Value parsed = json::Parse(json_out);
    const json::Value* tracks_val = parsed.Find("tracks");
    if (tracks_val == nullptr || !tracks_val->IsArray()) {
      return true;
    }
    for (const json::Value& item : tracks_val->AsArray()) {
      const json::Value* r_val = item.Find("ref_index");
      const json::Value* s_val = item.Find("start_frame");
      const json::Value* e_val = item.Find("end_frame");
      const json::Value* sc_val = item.Find("score");
      const json::Value* b_val = item.Find("boxes");
      if (r_val == nullptr || s_val == nullptr || e_val == nullptr ||
          b_val == nullptr || !b_val->IsArray()) {
        continue;
      }
      FaceTrack track;
      track.ref_index = static_cast<int>(r_val->AsInt64());
      track.start_frame = static_cast<int>(s_val->AsInt64());
      track.end_frame = static_cast<int>(e_val->AsInt64());
      track.score = sc_val && sc_val->IsNumber()
                        ? static_cast<float>(sc_val->AsDouble())
                        : 0.0F;
      if (track.ref_index < 0 ||
          static_cast<std::size_t>(track.ref_index) >= ref_images.size() ||
          track.start_frame < 0 || track.end_frame >= frame_count ||
          track.end_frame < track.start_frame) {
        continue;
      }
      const auto& box_arr = b_val->AsArray();
      const std::size_t expected =
          static_cast<std::size_t>(track.end_frame - track.start_frame + 1);
      if (box_arr.size() != expected) {
        continue;
      }
      track.boxes.reserve(expected);
      bool valid = true;
      for (const json::Value& box_item : box_arr) {
        if (!box_item.IsArray() || box_item.AsArray().size() != 3U) {
          valid = false;
          break;
        }
        const auto& coords = box_item.AsArray();
        FaceCropBox box{
            .x = static_cast<int>(coords[0].AsInt64()),
            .y = static_cast<int>(coords[1].AsInt64()),
            .size = static_cast<int>(coords[2].AsInt64()),
        };
        if (box.size < 16 || box.x < 0 || box.y < 0 ||
            box.x + box.size > width || box.y + box.size > height) {
          valid = false;
          break;
        }
        track.boxes.push_back(box);
      }
      if (valid) {
        out_tracks->push_back(std::move(track));
      }
    }
    if (out_ref_boxes != nullptr) {
      const json::Value* ref_boxes_val = parsed.Find("ref_face_boxes");
      if (ref_boxes_val != nullptr && ref_boxes_val->IsArray()) {
        const auto& rb_arr = ref_boxes_val->AsArray();
        for (std::size_t i = 0; i < rb_arr.size() && i < ref_images.size();
             ++i) {
          const json::Value& box_item = rb_arr[i];
          if (!box_item.IsArray() || box_item.AsArray().size() != 3U) {
            continue;
          }
          const auto& coords = box_item.AsArray();
          const FaceCropBox box{
              .x = static_cast<int>(coords[0].AsInt64()),
              .y = static_cast<int>(coords[1].AsInt64()),
              .size = static_cast<int>(coords[2].AsInt64()),
          };
          const int rw = static_cast<int>(ref_images[i].width);
          const int rh = static_cast<int>(ref_images[i].height);
          if (box.size >= 16 && box.x >= 0 && box.y >= 0 &&
              box.x + box.size <= rw && box.y + box.size <= rh) {
            (*out_ref_boxes)[i] = box;
          }
        }
      }
    }
  } catch (const std::exception& exc) {
    SetError(error,
             std::string("failed to parse face tracker output: ") + exc.what());
    return false;
  }
  return true;
}

void ResizeSquareRgb24(std::span<const std::uint8_t> src, int src_size,
                       int dst_size, std::uint8_t* dst) {
  ResizeRgb24CropLanczos3(src.data(), src_size, 0, 0, src_size, dst_size, dst);
}

class FaceRefinePromptCache {
 public:
  bool Get(const std::string& key, PromptEmbedding* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->first == key) {
        *out = it->second;
        entries_.splice(entries_.begin(), entries_, it);
        return true;
      }
    }
    return false;
  }

  void Put(std::string key, PromptEmbedding value) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->first == key) {
        it->second = std::move(value);
        entries_.splice(entries_.begin(), entries_, it);
        return;
      }
    }
    entries_.emplace_front(std::move(key), std::move(value));
    if (entries_.size() > 8U) {
      entries_.pop_back();
    }
  }

 private:
  std::mutex mutex_;
  std::list<std::pair<std::string, PromptEmbedding>> entries_;
};

FaceRefinePromptCache& GetFaceRefinePromptCache() {
  static FaceRefinePromptCache cache;
  return cache;
}

std::string MakePromptCacheKey(std::string_view variant_dir,
                               std::string_view prompt,
                               const PreparedKeyframe& ref_kf) {
  const std::string ref_hash = Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(ref_kf.rgb.data()),
      ref_kf.rgb.size()));
  std::ostringstream key_stream;
  key_stream << variant_dir << '|' << prompt << '|' << ref_kf.width << 'x'
             << ref_kf.height << ':' << ref_hash;
  const std::string raw = key_stream.str();
  return Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(raw.data()), raw.size()));
}

struct FaceRefineProgressBridge {
  GenerationProgress progress{nullptr};
  void* opaque{nullptr};
  int completed_chunks{0};
  int total_chunks{1};
  int refine_steps{2};
};

void ForwardFaceRefineStepProgress(int completed_in_chunk, int total_in_chunk,
                                   void* opaque) {
  auto* bridge = static_cast<FaceRefineProgressBridge*>(opaque);
  if (bridge == nullptr || bridge->progress == nullptr || total_in_chunk <= 0) {
    return;
  }
  const int total_steps =
      std::max(1, bridge->total_chunks * bridge->refine_steps);
  const int done_steps =
      bridge->completed_chunks * bridge->refine_steps + completed_in_chunk;
  const int pct =
      25 + static_cast<int>(std::lround(60.0 * done_steps / total_steps));
  bridge->progress("face_refine", std::clamp(pct, 25, 85), 100, bridge->opaque);
}

int MedianTrackBoxSize(const FaceTrack& tr) {
  if (tr.boxes.empty()) {
    return 0;
  }
  std::vector<int> sizes;
  sizes.reserve(tr.boxes.size());
  for (const FaceCropBox& b : tr.boxes) {
    sizes.push_back(b.size);
  }
  const std::size_t mid = sizes.size() / 2U;
  std::nth_element(sizes.begin(), sizes.begin() + static_cast<std::ptrdiff_t>(mid),
                   sizes.end());
  return sizes[mid];
}

struct ColorTransferEma {
  bool initialized{false};
  double gain[3]{1.0, 1.0, 1.0};
  double orig_mean[3]{0.0, 0.0, 0.0};
  double ref_mean[3]{0.0, 0.0, 0.0};
};

core::Image CropSquareCoreImage(const core::Image& src,
                                const FaceCropBox& box) {
  core::Image cropped;
  cropped.width = static_cast<std::uint32_t>(box.size);
  cropped.height = static_cast<std::uint32_t>(box.size);
  const std::size_t row_bytes = static_cast<std::size_t>(box.size) * 3U;
  cropped.pixels.resize(static_cast<std::size_t>(box.size) * row_bytes);
  for (int y = 0; y < box.size; ++y) {
    const std::uint8_t* srow =
        src.pixels.data() +
        (static_cast<std::size_t>(box.y + y) * src.width + box.x) * 3U;
    std::copy_n(srow, row_bytes,
                cropped.pixels.data() + static_cast<std::size_t>(y) * row_bytes);
  }
  return cropped;
}

void BlendRefinedCropIntoFrame(std::span<const std::uint8_t> refined_patch,
                               int size, int x0, int y0, int frame_width,
                               std::uint8_t* frame_rgb,
                               ColorTransferEma* ema) {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kEmaAlpha = 0.25;
  const std::size_t count = static_cast<std::size_t>(size) * size;
  std::vector<float> weights(count, 0.0F);
  double ring_w = 0.0;
  double orig_sum[3] = {0.0, 0.0, 0.0};
  double ref_sum[3] = {0.0, 0.0, 0.0};

  for (int py = 0; py < size; ++py) {
    const double ny = ((py + 0.5) / size - 0.5) * 2.0;
    const std::uint8_t* frow =
        frame_rgb + (static_cast<std::size_t>(y0 + py) * frame_width + x0) * 3U;
    const std::uint8_t* rrow =
        refined_patch.data() + static_cast<std::size_t>(py) * size * 3U;
    for (int px = 0; px < size; ++px) {
      const double nx = ((px + 0.5) / size - 0.5) * 2.0;
      const double r = std::hypot(nx / 0.85, ny);
      float w = 0.0F;
      if (r <= 0.55) {
        w = 1.0F;
      } else if (r < 0.95) {
        const double t = (r - 0.55) / (0.95 - 0.55);
        w = static_cast<float>(0.5 * (1.0 + std::cos(kPi * t)));
      }
      weights[static_cast<std::size_t>(py) * size + px] = w;
      if (r >= 0.55 && r <= 0.95) {
        ring_w += 1.0;
        for (int c = 0; c < 3; ++c) {
          orig_sum[c] += frow[static_cast<std::size_t>(px) * 3U + c];
          ref_sum[c] += rrow[static_cast<std::size_t>(px) * 3U + c];
        }
      }
    }
  }

  double gain[3] = {1.0, 1.0, 1.0};
  double orig_mean[3] = {0.0, 0.0, 0.0};
  double ref_mean[3] = {0.0, 0.0, 0.0};
  const bool have_ring = ring_w >= 16.0;
  if (have_ring) {
    for (int c = 0; c < 3; ++c) {
      orig_mean[c] = orig_sum[c] / ring_w;
      ref_mean[c] = ref_sum[c] / ring_w;
    }
    double orig_var[3] = {0.0, 0.0, 0.0};
    double ref_var[3] = {0.0, 0.0, 0.0};
    for (int py = 0; py < size; ++py) {
      const double ny = ((py + 0.5) / size - 0.5) * 2.0;
      const std::uint8_t* frow =
          frame_rgb +
          (static_cast<std::size_t>(y0 + py) * frame_width + x0) * 3U;
      const std::uint8_t* rrow =
          refined_patch.data() + static_cast<std::size_t>(py) * size * 3U;
      for (int px = 0; px < size; ++px) {
        const double nx = ((px + 0.5) / size - 0.5) * 2.0;
        const double r = std::hypot(nx / 0.85, ny);
        if (r >= 0.55 && r <= 0.95) {
          for (int c = 0; c < 3; ++c) {
            const double do_v =
                frow[static_cast<std::size_t>(px) * 3U + c] - orig_mean[c];
            const double dr_v =
                rrow[static_cast<std::size_t>(px) * 3U + c] - ref_mean[c];
            orig_var[c] += do_v * do_v;
            ref_var[c] += dr_v * dr_v;
          }
        }
      }
    }
    for (int c = 0; c < 3; ++c) {
      const double os = std::sqrt(orig_var[c] / ring_w);
      const double rs = std::sqrt(ref_var[c] / ring_w);
      gain[c] = rs > 2.0 ? std::clamp(os / rs, 0.85, 1.18) : 1.0;
    }
    if (ema != nullptr) {
      if (!ema->initialized) {
        for (int c = 0; c < 3; ++c) {
          ema->gain[c] = gain[c];
          ema->orig_mean[c] = orig_mean[c];
          ema->ref_mean[c] = ref_mean[c];
        }
        ema->initialized = true;
      } else {
        for (int c = 0; c < 3; ++c) {
          ema->gain[c] =
              kEmaAlpha * gain[c] + (1.0 - kEmaAlpha) * ema->gain[c];
          ema->orig_mean[c] =
              kEmaAlpha * orig_mean[c] + (1.0 - kEmaAlpha) * ema->orig_mean[c];
          ema->ref_mean[c] =
              kEmaAlpha * ref_mean[c] + (1.0 - kEmaAlpha) * ema->ref_mean[c];
          gain[c] = ema->gain[c];
          orig_mean[c] = ema->orig_mean[c];
          ref_mean[c] = ema->ref_mean[c];
        }
      }
    }
  }

  for (int py = 0; py < size; ++py) {
    std::uint8_t* frow =
        frame_rgb + (static_cast<std::size_t>(y0 + py) * frame_width + x0) * 3U;
    const std::uint8_t* rrow =
        refined_patch.data() + static_cast<std::size_t>(py) * size * 3U;
    for (int px = 0; px < size; ++px) {
      const float alpha = weights[static_cast<std::size_t>(py) * size + px];
      if (alpha <= 0.0F) {
        continue;
      }
      for (int c = 0; c < 3; ++c) {
        const double orig_val = frow[static_cast<std::size_t>(px) * 3U + c];
        double ref_val = rrow[static_cast<std::size_t>(px) * 3U + c];
        if (have_ring) {
          ref_val = std::clamp(gain[c] * (ref_val - ref_mean[c]) + orig_mean[c],
                               0.0, 255.0);
        }
        const double blended = (1.0 - alpha) * orig_val + alpha * ref_val;
        frow[static_cast<std::size_t>(px) * 3U + c] = static_cast<std::uint8_t>(
            std::clamp(std::lround(blended), 0L, 255L));
      }
    }
  }
}

struct ChunkWorkItem {
  int track_index{0};
  int track_frame_start{0};  // relative to track.start_frame
  int valid_frames{0};       // <= 22
  std::vector<float> latent;
  VideoFrames decoded;
};

#endif

}  // namespace

void ResizeRgb24CropLanczos3(const std::uint8_t* src_frame, int src_stride_w,
                             int x0, int y0, int src_size, int dst_size,
                             std::uint8_t* dst_patch) {
  if (src_frame == nullptr || dst_patch == nullptr || src_size <= 0 ||
      dst_size <= 0) {
    return;
  }
  if (src_size == dst_size) {
    const std::size_t row_bytes = static_cast<std::size_t>(dst_size) * 3U;
    for (int dy = 0; dy < dst_size; ++dy) {
      const std::uint8_t* srow =
          src_frame +
          (static_cast<std::size_t>(y0 + dy) * src_stride_w + x0) * 3U;
      std::copy_n(srow, row_bytes,
                  dst_patch + static_cast<std::size_t>(dy) * row_bytes);
    }
    return;
  }

  const Lanczos1DPlan& plan = GetCachedLanczos1DPlan(src_size, dst_size);
  thread_local std::vector<float> tmp;
  tmp.resize(static_cast<std::size_t>(src_size) * dst_size * 3U);

  // Horizontal pass: [src_size, dst_size]
  for (int dy = 0; dy < src_size; ++dy) {
    const std::uint8_t* srow =
        src_frame +
        (static_cast<std::size_t>(y0 + dy) * src_stride_w + x0) * 3U;
    float* trow = tmp.data() + static_cast<std::size_t>(dy) * dst_size * 3U;
    for (int dx = 0; dx < dst_size; ++dx) {
      const std::size_t d_idx = static_cast<std::size_t>(dx);
      const int left = plan.lefts[d_idx];
      const int right = plan.rights[d_idx];
      const float* w_ptr = plan.weights.data() + plan.offsets[d_idx];
      float acc0 = 0.0F;
      float acc1 = 0.0F;
      float acc2 = 0.0F;
      for (int sx = left; sx <= right; ++sx) {
        const float w = w_ptr[sx - left];
        const std::uint8_t* px = srow + static_cast<std::size_t>(sx) * 3U;
        acc0 += w * static_cast<float>(px[0]);
        acc1 += w * static_cast<float>(px[1]);
        acc2 += w * static_cast<float>(px[2]);
      }
      trow[d_idx * 3U + 0U] = acc0;
      trow[d_idx * 3U + 1U] = acc1;
      trow[d_idx * 3U + 2U] = acc2;
    }
  }

  // Vertical pass: [dst_size, dst_size]
  for (int dy = 0; dy < dst_size; ++dy) {
    const std::size_t d_idx = static_cast<std::size_t>(dy);
    const int top = plan.lefts[d_idx];
    const int bottom = plan.rights[d_idx];
    const float* w_ptr = plan.weights.data() + plan.offsets[d_idx];
    std::uint8_t* drow =
        dst_patch + d_idx * static_cast<std::size_t>(dst_size) * 3U;
    for (int dx = 0; dx < dst_size; ++dx) {
      float acc0 = 0.0F;
      float acc1 = 0.0F;
      float acc2 = 0.0F;
      const std::size_t x_off = static_cast<std::size_t>(dx) * 3U;
      for (int sy = top; sy <= bottom; ++sy) {
        const float w = w_ptr[sy - top];
        const float* px =
            tmp.data() + static_cast<std::size_t>(sy) * dst_size * 3U + x_off;
        acc0 += w * px[0];
        acc1 += w * px[1];
        acc2 += w * px[2];
      }
      drow[x_off + 0U] = static_cast<std::uint8_t>(
          std::clamp(std::lround(acc0), 0L, 255L));
      drow[x_off + 1U] = static_cast<std::uint8_t>(
          std::clamp(std::lround(acc1), 0L, 255L));
      drow[x_off + 2U] = static_cast<std::uint8_t>(
          std::clamp(std::lround(acc2), 0L, 255L));
    }
  }
}

bool RefineRgb24VideoFaces(
    const GenerationRequest& request, const ModelInventory& inventory,
    std::span<const core::Image> ref_images,
    const std::shared_ptr<const DitLoras>& dit_loras,
    const GenerationParameters& parameters, int frame_count, int width,
    int height, std::vector<std::uint8_t>* rgb24,
    const CancellationToken* cancellation, GenerationProgress progress,
    void* progress_opaque, double* face_refine_ms, std::string* error,
    const PromptEmbedding* reusable_single_ref_embedding,
    FaceRefineTelemetry* detail_telemetry) {
  if (rgb24 == nullptr || frame_count < 1 || width < 32 || height < 32 ||
      rgb24->size() !=
          static_cast<std::size_t>(frame_count) * width * height * 3U) {
    SetError(error, "invalid MiniMax H3 face-refine input video buffers");
    return false;
  }
  if (ref_images.empty()) {
    return true;
  }
#if !defined(ENGINE_ENABLE_HIP)
  (void)request;
  (void)inventory;
  (void)dit_loras;
  (void)parameters;
  (void)cancellation;
  (void)progress;
  (void)progress_opaque;
  (void)face_refine_ms;
  (void)reusable_single_ref_embedding;
  (void)detail_telemetry;
  SetError(error, "MiniMax H3 face refinement requires ENGINE_ENABLE_HIP");
  return false;
#else
  if (!inventory.is_ref2va()) {
    SetError(error,
             "MiniMax H3 face refinement requires the Ref2VA model checkpoint");
    return false;
  }
  const auto total_begin = Clock::now();
  FaceRefineTelemetry local_telemetry;
  auto publish_telemetry = [&]() {
    local_telemetry.total_ms = Milliseconds(total_begin, Clock::now());
    if (face_refine_ms != nullptr) {
      *face_refine_ms = local_telemetry.total_ms;
    }
    if (detail_telemetry != nullptr) {
      *detail_telemetry = local_telemetry;
    }
  };
  if (progress != nullptr) {
    progress("face_refine", 0, 100, progress_opaque);
  }

  const auto track_begin = Clock::now();
  std::vector<FaceTrack> detected_tracks;
  std::vector<std::optional<FaceCropBox>> ref_face_boxes;
  if (!DetectAndTrackFaces(request, ref_images, frame_count, width, height,
                           *rgb24, &detected_tracks, &ref_face_boxes, error)) {
    return false;
  }
  local_telemetry.track_ms = Milliseconds(track_begin, Clock::now());
  local_telemetry.tracks_total = static_cast<int>(detected_tracks.size());

  const int requested_size =
      parameters.face_refine_size > 0 ? parameters.face_refine_size : 384;
  const int aligned_size =
      ((requested_size + kH3CanvasMultiple - 1) / kH3CanvasMultiple) *
      kH3CanvasMultiple;
  const int refine_size = std::clamp(aligned_size, 256, 1024);

  std::vector<FaceTrack> candidate_tracks;
  candidate_tracks.reserve(detected_tracks.size());
  int max_detected_span = 0;
  for (FaceTrack& tr : detected_tracks) {
    if (MedianTrackBoxSize(tr) >= refine_size && tr.score >= 0.45F) {
      ++local_telemetry.tracks_skipped_closeup;
      continue;
    }
    max_detected_span =
        std::max(max_detected_span, tr.end_frame - tr.start_frame + 1);
    candidate_tracks.push_back(std::move(tr));
  }
  std::vector<FaceTrack> tracks;
  tracks.reserve(candidate_tracks.size());
  for (FaceTrack& tr : candidate_tracks) {
    const int span = tr.end_frame - tr.start_frame + 1;
    if (max_detected_span >= 24 && span < 12) {
      continue;
    }
    tracks.push_back(std::move(tr));
  }
  if (tracks.empty() && !candidate_tracks.empty()) {
    tracks = std::move(candidate_tracks);
  }
  const int refine_steps = std::clamp(parameters.face_refine_steps, 2, 32);
  float denoise = std::clamp(parameters.face_refine_denoise, 0.05F, 0.95F);
  for (const FaceTrack& tr : tracks) {
    const int span = tr.end_frame - tr.start_frame + 1;
    if ((max_detected_span < 24 || span >= 12) && tr.score < 0.25F) {
      denoise = std::min(0.60F, denoise + 0.10F);
      break;
    }
  }
  if (tracks.empty()) {
    std::cerr << "h3: face_refine tracks=" << local_telemetry.tracks_total
              << " active=0 skipped_closeup="
              << local_telemetry.tracks_skipped_closeup
              << " size=" << refine_size << " steps=" << refine_steps
              << " denoise=" << denoise << '\n';
    if (progress != nullptr) {
      progress("face_refine", 100, 100, progress_opaque);
    }
    publish_telemetry();
    return true;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 face refinement cancelled");
    return false;
  }

  local_telemetry.refine_size = refine_size;
  local_telemetry.refine_steps = refine_steps;

  constexpr int kMaxFaceRefineChunkFrames = 73;  // 5 + 17 * 4 (~3.0s)
  int max_track_span = kH3VideoVaeChunkFrames;
  for (const auto& tr : tracks) {
    max_track_span =
        std::max(max_track_span, tr.end_frame - tr.start_frame + 1);
  }
  const int clamped_span =
      std::min(max_track_span, kMaxFaceRefineChunkFrames);
  const int n_strides =
      std::max(1, (clamped_span - 5 + kH3VideoVaeFrameStride - 1) /
                      kH3VideoVaeFrameStride);
  const int chunk_frames = 5 + n_strides * kH3VideoVaeFrameStride;
  const int chunk_stride = chunk_frames - kH3VideoVaeChunkStride;

  const auto chunk_geom = ResolveGenerationGeometry(
      refine_size, refine_size, chunk_frames, error);
  if (!chunk_geom.has_value()) {
    return false;
  }

  // Group chunks across tracks and associate each unique ref_index.
  std::vector<ChunkWorkItem> chunks;
  std::map<int, std::vector<std::size_t>> ref_to_chunks;
  for (int ti = 0; ti < static_cast<int>(tracks.size()); ++ti) {
    const FaceTrack& tr = tracks[static_cast<std::size_t>(ti)];
    const int span = tr.end_frame - tr.start_frame + 1;
    std::vector<int> starts;
    if (span <= chunk_frames) {
      starts.push_back(0);
    } else {
      for (int s = 0; s < span; s += chunk_stride) {
        if (s + chunk_frames >= span) {
          starts.push_back(span - chunk_frames);
          break;
        }
        starts.push_back(s);
      }
    }
    for (const int s : starts) {
      ChunkWorkItem item;
      item.track_index = ti;
      item.track_frame_start = s;
      item.valid_frames = std::min(chunk_frames, span - s);
      const std::size_t c_idx = chunks.size();
      chunks.push_back(std::move(item));
      ref_to_chunks[tr.ref_index].push_back(c_idx);
    }
  }
  local_telemetry.chunks_processed = static_cast<int>(chunks.size());
  std::cerr << "h3: face_refine tracks=" << local_telemetry.tracks_total
            << " active=" << tracks.size()
            << " skipped_closeup=" << local_telemetry.tracks_skipped_closeup
            << " chunks=" << chunks.size() << " chunk_frames=" << chunk_frames
            << " size=" << refine_size << " steps=" << refine_steps
            << " denoise=" << denoise << '\n';

  if (progress != nullptr) {
    progress("face_refine", 10, 100, progress_opaque);
  }

  // Stage A: Single VideoVaeEncoder for references + all face chunks.
  std::vector<core::Image> effective_refs;
  effective_refs.reserve(ref_images.size());
  for (std::size_t i = 0; i < ref_images.size(); ++i) {
    if (i < ref_face_boxes.size() && ref_face_boxes[i].has_value()) {
      effective_refs.push_back(
          CropSquareCoreImage(ref_images[i], *ref_face_boxes[i]));
    } else {
      effective_refs.push_back(ref_images[i]);
    }
  }
  const std::vector<ReferenceTargetSize> ref_sizes =
      ComputeReferenceTargetSizes(effective_refs, false, refine_size,
                                  parameters.ref_max_vision_tokens, refine_size,
                                  refine_size);
  std::map<int, PreparedKeyframe> encoded_refs;
  VideoVaeTelemetry vae_enc_telemetry;
  const auto vae_enc_begin = Clock::now();
  {
    auto encoder = VideoVaeEncoder::Create(inventory, cancellation,
                                           &vae_enc_telemetry, error);
    if (encoder == nullptr) {
      return false;
    }
    for (const auto& [ref_idx, _] : ref_to_chunks) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 face refinement cancelled");
        return false;
      }
      PreparedKeyframe kf;
      const auto& rsz = ref_sizes[static_cast<std::size_t>(ref_idx)];
      if (!PrepareKeyframe(effective_refs[static_cast<std::size_t>(ref_idx)],
                           rsz.width, rsz.height, true, &kf, error) ||
          !EncodeKeyframeLatent(inventory, kf, cancellation, &vae_enc_telemetry,
                                error, encoder.get())) {
        return false;
      }
      encoded_refs.emplace(ref_idx, std::move(kf));
    }

    const std::size_t patch_bytes =
        static_cast<std::size_t>(refine_size) * refine_size * 3U;
    const std::size_t frame_bytes =
        static_cast<std::size_t>(width) * height * 3U;
    std::vector<std::uint8_t> chunk_rgb(
        static_cast<std::size_t>(chunk_frames) * patch_bytes);
    for (ChunkWorkItem& item : chunks) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 face refinement cancelled");
        return false;
      }
      const FaceTrack& tr = tracks[static_cast<std::size_t>(item.track_index)];
      const auto resize_begin = Clock::now();
      for (int f = 0; f < chunk_frames; ++f) {
        const int local_f =
            std::min(item.track_frame_start + f,
                     item.track_frame_start + item.valid_frames - 1);
        const int global_f = tr.start_frame + local_f;
        const FaceCropBox& box = tr.boxes[static_cast<std::size_t>(local_f)];
        ResizeRgb24CropLanczos3(
            rgb24->data() + static_cast<std::size_t>(global_f) * frame_bytes,
            width, box.x, box.y, box.size, refine_size,
            chunk_rgb.data() + static_cast<std::size_t>(f) * patch_bytes);
      }
      local_telemetry.resize_up_ms += Milliseconds(resize_begin, Clock::now());
      int out_lf = 0;
      if (!EncodeVideoReferenceLatent(
              inventory, chunk_rgb, chunk_frames, refine_size,
              refine_size, cancellation, &vae_enc_telemetry, &item.latent,
              &out_lf, error, encoder.get())) {
        return false;
      }
    }
  }
  local_telemetry.vae_enc_ms =
      std::max(0.0, Milliseconds(vae_enc_begin, Clock::now()) -
                        local_telemetry.resize_up_ms);

  if (progress != nullptr) {
    progress("face_refine", 25, 100, progress_opaque);
  }

  // Stage B: Truncated direct schedule + single reused DenoiserSession across
  // all character references.
  auto trunc_schedule = BuildTruncatedServingSchedule(
      refine_steps, denoise, *chunk_geom, error);
  if (!trunc_schedule.has_value()) {
    return false;
  }

  const std::size_t video_elements =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(chunk_geom->temporal.video_latent_frames) *
      static_cast<std::size_t>(chunk_geom->latent_height) *
      static_cast<std::size_t>(chunk_geom->latent_width);
  const std::size_t target_rows =
      static_cast<std::size_t>(chunk_geom->temporal.video_latent_frames) *
          static_cast<std::size_t>(chunk_geom->latent_height / 2) *
          static_cast<std::size_t>(chunk_geom->latent_width / 2) +
      2U * static_cast<std::size_t>(chunk_geom->temporal.audio_latent_frames);

  struct RefConditioningPlan {
    int ref_idx{0};
    PromptEmbedding embedding;
    std::vector<std::uint8_t> tags;
    std::vector<float> condition_rows;
    std::vector<ConditionBlock> condition_blocks;
    std::size_t ref_rows{0};
    double target_origin{0.0};
  };

  std::vector<RefConditioningPlan> ref_plans;
  ref_plans.reserve(ref_to_chunks.size());
  std::optional<Tokenizer> tokenizer;
  (void)reusable_single_ref_embedding;
  const std::string track_prompt(
      "Close-up crisp portrait of @Image1, natural realistic skin texture with "
      "fine pores, detailed natural eyes, clear irises and eyelashes, refined "
      "lip lines, matching lighting and head pose.");

  std::size_t max_cond_rows = 0;
  std::size_t max_total_rows = 0;
  const auto prompt_begin = Clock::now();
  for (const auto& [ref_idx, _] : ref_to_chunks) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 face refinement cancelled");
      return false;
    }
    RefConditioningPlan plan;
    plan.ref_idx = ref_idx;
    const PreparedKeyframe& ref_kf = encoded_refs.at(ref_idx);

    const std::string cache_key =
        MakePromptCacheKey(inventory.variant_dir(), track_prompt, ref_kf);
    if (!GetFaceRefinePromptCache().Get(cache_key, &plan.embedding)) {
      if (!tokenizer.has_value()) {
        tokenizer.emplace();
        if (!Tokenizer::Load(request.model_root / inventory.variant_dir() /
                                 "tokenizer/tokenizer.json",
                             &(*tokenizer), error)) {
          return false;
        }
      }
      KeyframeVision vision;
      if (!image_processor::BuildKeyframeVision(
              ref_kf.rgb, ref_kf.width, ref_kf.height, &vision, error)) {
        return false;
      }
      std::vector<MultimodalBlock> vision_blocks{
          {.prefix_label = "<Picture 1>: ",
           .is_video = false,
           .grid_h = vision.grid_h,
           .grid_w = vision.grid_w},
      };
      std::vector<KeyframeVision> visions{std::move(vision)};
      PromptEncoderTelemetry prompt_telemetry;
      if (!EncodePromptWithVisions(inventory, *tokenizer, track_prompt,
                                   vision_blocks, visions, cancellation,
                                   &plan.embedding, &prompt_telemetry,
                                   error)) {
        if (error != nullptr && error->empty()) {
          SetError(error,
                   "MiniMax H3 face-refine EncodePromptWithVisions failed");
        }
        return false;
      }
      GetFaceRefinePromptCache().Put(cache_key, plan.embedding);
    }

    const int ref_lh = ref_kf.height / kH3VaeSpatialRatio;
    const int ref_lw = ref_kf.width / kH3VaeSpatialRatio;
    plan.ref_rows = static_cast<std::size_t>(ref_lh / 2) *
                    static_cast<std::size_t>(ref_lw / 2);
    const std::vector<std::size_t> cond_sizes{
        static_cast<std::size_t>(kH3VideoVaeLatentChannels) * ref_lh * ref_lw};
    auto ref_noise = BuildInitialNoise(
        request.seed ^ static_cast<std::uint64_t>(ref_idx + 17), cond_sizes,
        video_elements, kH3AudioLatentChannels,
        chunk_geom->temporal.audio_latent_frames, error);
    if (!ref_noise.has_value()) {
      return false;
    }
    std::vector<float> mixed_ref;
    if (!MixKeyframeNoise(ref_kf, ref_noise->conditions[0], &mixed_ref,
                          error)) {
      return false;
    }
    plan.condition_rows.resize(plan.ref_rows * kH3VideoPatchWidth);
    if (!PatchifyVideo(mixed_ref, kH3VideoLatentChannels, 1, ref_lh, ref_lw,
                       plan.condition_rows, error)) {
      return false;
    }

    const double ref_stride = VideoConditionRotarySpan(1) * 4.0;
    const double ref_time =
        static_cast<double>(plan.embedding.tokens) + ref_stride;
    plan.condition_blocks.push_back({ref_lh, ref_lw, ref_time, 1});
    plan.target_origin = ref_time + ref_stride;
    plan.tags = !plan.embedding.tags.empty()
                    ? plan.embedding.tags
                    : std::vector<std::uint8_t>(plan.embedding.tokens, 1);

    max_cond_rows = std::max(max_cond_rows, plan.ref_rows);
    max_total_rows = std::max(
        max_total_rows, plan.embedding.tokens + plan.ref_rows + target_rows);
    ref_plans.push_back(std::move(plan));
  }
  local_telemetry.prompt_ms = Milliseconds(prompt_begin, Clock::now());

  std::unique_ptr<DenoiserSession> denoiser;
  DenoiserTelemetry denoiser_telemetry;
  FaceRefineProgressBridge progress_bridge{
      .progress = progress,
      .opaque = progress_opaque,
      .completed_chunks = 0,
      .total_chunks = static_cast<int>(chunks.size()),
      .refine_steps = refine_steps};

  std::size_t chunk_serial = 0;
  for (std::size_t pi = 0; pi < ref_plans.size(); ++pi) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 face refinement cancelled");
      return false;
    }
    const RefConditioningPlan& plan = ref_plans[pi];
    const auto& chunk_indices = ref_to_chunks.at(plan.ref_idx);
    const DenoiserConditioning cond{
        .layer50 = plan.embedding.values,
        .tags = plan.tags,
        .uncond_layer50 = {},
        .uncond_tags = {},
        .condition_rows = plan.condition_rows,
        .anchor_temporal = {},
        .uncond_anchor_temporal = {},
        .condition_blocks = plan.condition_blocks,
        .uncond_condition_blocks = {},
        .target_temporal_origin = plan.target_origin,
        .uncond_target_temporal_origin = 0.0};

    const auto setup_begin = Clock::now();
    if (denoiser == nullptr) {
      denoiser = DenoiserSession::Create(
          inventory,
          {.geometry = *chunk_geom,
           .evaluations = refine_steps,
           .text_rows = plan.embedding.tokens,
           .active_blocks =
               parameters.active_blocks > 0 ? parameters.active_blocks : 50,
           .reuse_interval = 1,
           .row_parallel_attention = parameters.row_parallel_attention,
           .condition_video_rows = plan.ref_rows,
           .cfg_scale = 1.0F,
           .uncond_text_rows = 0,
           .disable_teacache = true,
           .dense_attention = parameters.dense_attention,
           .hf_detail_boost = parameters.hf_detail_boost,
           .hf_detail_start_ratio = parameters.hf_detail_start_ratio,
           .custom_schedule = *trunc_schedule,
           .max_rows_capacity = max_total_rows,
           .max_condition_rows_capacity = max_cond_rows,
           .loras = dit_loras},
          cond, cancellation, &denoiser_telemetry, error);
      if (denoiser == nullptr) {
        return false;
      }
    } else {
      if (!denoiser->UpdateConditioning(plan.embedding.tokens, plan.ref_rows,
                                        cond, cancellation, error)) {
        return false;
      }
    }
    local_telemetry.dit_setup_ms += Milliseconds(setup_begin, Clock::now());

    const float sigma = denoiser->schedule().video[0];
    const float clean_w = 1.0F - sigma;
    const auto denoise_begin = Clock::now();
    for (const std::size_t c_idx : chunk_indices) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 face refinement cancelled");
        return false;
      }
      ChunkWorkItem& item = chunks[c_idx];
      const std::uint64_t chunk_seed =
          request.seed ^
          ((++chunk_serial) * 0x9E3779B97F4A7C15ULL + 0x517CC1B727220A95ULL);
      auto chunk_noise =
          BuildInitialNoise(chunk_seed, video_elements, kH3AudioLatentChannels,
                            chunk_geom->temporal.audio_latent_frames, error);
      if (!chunk_noise.has_value()) {
        return false;
      }
      for (std::size_t e = 0; e < video_elements; ++e) {
        item.latent[e] =
            clean_w * item.latent[e] + sigma * chunk_noise->video[e];
      }
      if (!denoiser->DenoiseWithCheckpoints(
              item.latent, chunk_noise->audio, 0, nullptr, cancellation,
              ForwardFaceRefineStepProgress, &progress_bridge, nullptr,
              nullptr, &denoiser_telemetry, error)) {
        return false;
      }
      ++progress_bridge.completed_chunks;
    }
    local_telemetry.dit_denoise_ms +=
        Milliseconds(denoise_begin, Clock::now());
  }
  denoiser.reset();

  if (progress != nullptr) {
    progress("face_refine", 85, 100, progress_opaque);
  }

  // Stage C: Single VideoVaeDecoder across all refined face chunks.
  VideoVaeTelemetry vae_dec_telemetry;
  const auto vae_dec_begin = Clock::now();
  {
    auto decoder = VideoVaeDecoder::Create(
        inventory, {.geometry = *chunk_geom, .fp32 = parameters.vae_fp32},
        cancellation, &vae_dec_telemetry, error);
    if (decoder == nullptr) {
      return false;
    }
    for (ChunkWorkItem& item : chunks) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 face refinement cancelled");
        return false;
      }
      if (!decoder->Decode(item.latent, cancellation, nullptr, nullptr,
                           &item.decoded, &vae_dec_telemetry, error)) {
        return false;
      }
      item.latent.clear();
      item.latent.shrink_to_fit();
    }
  }
  local_telemetry.vae_dec_ms = Milliseconds(vae_dec_begin, Clock::now());

  if (progress != nullptr) {
    progress("face_refine", 95, 100, progress_opaque);
  }

  // Stage D: Temporal overlap stitching per track + feathered color-matched
  // blend.
  const auto blend_begin = Clock::now();
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3U;
  const std::size_t patch_bytes =
      static_cast<std::size_t>(refine_size) * refine_size * 3U;

  std::vector<std::vector<std::size_t>> track_chunks(tracks.size());
  for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
    track_chunks[static_cast<std::size_t>(chunks[ci].track_index)].push_back(
        ci);
  }

  std::vector<std::uint8_t> blended_patch(patch_bytes);
  std::vector<std::uint8_t> downscaled;
  std::vector<float> acc(patch_bytes, 0.0F);
  for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
    const FaceTrack& tr = tracks[ti];
    const auto& tc = track_chunks[ti];
    const int span = tr.end_frame - tr.start_frame + 1;
    ColorTransferEma color_ema;
    for (int f = 0; f < span; ++f) {
      // Accumulate contributing chunks for local frame f with temporal ramp
      // weights
      float weight_sum = 0.0F;
      std::fill(acc.begin(), acc.end(), 0.0F);
      for (const std::size_t ci : tc) {
        const ChunkWorkItem& ch = chunks[ci];
        if (f < ch.track_frame_start ||
            f >= ch.track_frame_start + ch.valid_frames) {
          continue;
        }
        const int local = f - ch.track_frame_start;
        float w = 1.0F;
        if (tc.size() > 1U) {
          if (ci != tc.front() && local < kH3VideoVaeChunkStride) {
            w = static_cast<float>(local + 1) /
                static_cast<float>(kH3VideoVaeChunkStride + 1);
          } else if (ci != tc.back() && local >= chunk_stride) {
            const int dist_from_end = ch.valid_frames - local;
            w = static_cast<float>(std::max(1, dist_from_end)) /
                static_cast<float>(kH3VideoVaeChunkStride + 1);
          }
        }
        const std::size_t src_off =
            static_cast<std::size_t>(local) * patch_bytes;
        for (std::size_t p = 0; p < patch_bytes; ++p) {
          acc[p] +=
              w * std::clamp(ch.decoded.rgb[src_off + p], 0.0F, 1.0F) * 255.0F;
        }
        weight_sum += w;
      }
      if (weight_sum <= 0.0F) {
        continue;
      }
      const float inv_w = 1.0F / weight_sum;
      for (std::size_t p = 0; p < patch_bytes; ++p) {
        blended_patch[p] = static_cast<std::uint8_t>(
            std::clamp(std::lround(acc[p] * inv_w), 0L, 255L));
      }
      const FaceCropBox& box = tr.boxes[static_cast<std::size_t>(f)];
      const std::uint8_t* final_patch = blended_patch.data();
      if (box.size != refine_size) {
        downscaled.resize(static_cast<std::size_t>(box.size) * box.size * 3U);
        ResizeSquareRgb24(blended_patch, refine_size, box.size,
                          downscaled.data());
        final_patch = downscaled.data();
      }
      const int global_f = tr.start_frame + f;
      BlendRefinedCropIntoFrame(
          std::span<const std::uint8_t>(
              final_patch, static_cast<std::size_t>(box.size) * box.size * 3U),
          box.size, box.x, box.y, width,
          rgb24->data() + static_cast<std::size_t>(global_f) * frame_bytes,
          &color_ema);
    }
  }
  local_telemetry.blend_ms = Milliseconds(blend_begin, Clock::now());

  if (progress != nullptr) {
    progress("face_refine", 100, 100, progress_opaque);
  }
  publish_telemetry();
  return true;
#endif
}

}  // namespace gufo::minimax_h3
