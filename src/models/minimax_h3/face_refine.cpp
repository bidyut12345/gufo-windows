#include "src/models/minimax_h3/face_refine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/platform/process.hpp>
#include <map>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/sampling.hpp"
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

bool DetectAndTrackFaces(const GenerationRequest& request,
                         std::span<const core::Image> ref_images,
                         int frame_count, int width, int height,
                         std::span<const std::uint8_t> rgb24,
                         std::vector<FaceTrack>* out_tracks,
                         std::string* error) {
  out_tracks->clear();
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
  } catch (const std::exception& exc) {
    SetError(error,
             std::string("failed to parse face tracker output: ") + exc.what());
    return false;
  }
  return true;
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

void ResizeRgb24Crop(const std::uint8_t* src_frame, int src_stride_w, int x0,
                     int y0, int src_size, int dst_size,
                     std::uint8_t* dst_patch) {
  std::vector<float> tmp(static_cast<std::size_t>(src_size) * dst_size * 3U);
  const double scale_x = static_cast<double>(src_size) / dst_size;
  const double inv_scale_x = src_size > dst_size ? 1.0 / scale_x : 1.0;
  const double support_x = 3.0 / inv_scale_x;

  // Horizontal pass: [src_size, dst_size]
  for (int dy = 0; dy < src_size; ++dy) {
    const std::uint8_t* srow =
        src_frame +
        (static_cast<std::size_t>(y0 + dy) * src_stride_w + x0) * 3U;
    float* trow = tmp.data() + static_cast<std::size_t>(dy) * dst_size * 3U;
    for (int dx = 0; dx < dst_size; ++dx) {
      const double cx = (dx + 0.5) * scale_x - 0.5;
      const int left =
          std::max(0, static_cast<int>(std::floor(cx - support_x)));
      const int right =
          std::min(src_size - 1, static_cast<int>(std::ceil(cx + support_x)));
      double sum_w = 0.0;
      double acc[3] = {0.0, 0.0, 0.0};
      for (int sx = left; sx <= right; ++sx) {
        const double w = Lanczos3Weight((cx - sx) * inv_scale_x);
        sum_w += w;
        const std::uint8_t* px = srow + static_cast<std::size_t>(sx) * 3U;
        acc[0] += w * px[0];
        acc[1] += w * px[1];
        acc[2] += w * px[2];
      }
      const double inv = sum_w > 1.0e-8 ? (1.0 / sum_w) : 1.0;
      for (int c = 0; c < 3; ++c) {
        trow[static_cast<std::size_t>(dx) * 3U + c] =
            static_cast<float>(acc[c] * inv);
      }
    }
  }

  // Vertical pass: [dst_size, dst_size]
  const double scale_y = static_cast<double>(src_size) / dst_size;
  const double inv_scale_y = src_size > dst_size ? 1.0 / scale_y : 1.0;
  const double support_y = 3.0 / inv_scale_y;
  for (int dy = 0; dy < dst_size; ++dy) {
    const double cy = (dy + 0.5) * scale_y - 0.5;
    const int top = std::max(0, static_cast<int>(std::floor(cy - support_y)));
    const int bottom =
        std::min(src_size - 1, static_cast<int>(std::ceil(cy + support_y)));
    std::uint8_t* drow =
        dst_patch + static_cast<std::size_t>(dy) * dst_size * 3U;
    for (int dx = 0; dx < dst_size; ++dx) {
      double sum_w = 0.0;
      double acc[3] = {0.0, 0.0, 0.0};
      for (int sy = top; sy <= bottom; ++sy) {
        const double w = Lanczos3Weight((cy - sy) * inv_scale_y);
        sum_w += w;
        const float* px =
            tmp.data() + (static_cast<std::size_t>(sy) * dst_size + dx) * 3U;
        acc[0] += w * px[0];
        acc[1] += w * px[1];
        acc[2] += w * px[2];
      }
      const double inv = sum_w > 1.0e-8 ? (1.0 / sum_w) : 1.0;
      for (int c = 0; c < 3; ++c) {
        drow[static_cast<std::size_t>(dx) * 3U + c] = static_cast<std::uint8_t>(
            std::clamp(std::lround(acc[c] * inv), 0L, 255L));
      }
    }
  }
}

void ResizeSquareRgb24(std::span<const std::uint8_t> src, int src_size,
                       int dst_size, std::uint8_t* dst) {
  ResizeRgb24Crop(src.data(), src_size, 0, 0, src_size, dst_size, dst);
}

void BlendRefinedCropIntoFrame(std::span<const std::uint8_t> refined_patch,
                               int size, int x0, int y0, int frame_width,
                               std::uint8_t* frame_rgb) {
  constexpr double kPi = 3.14159265358979323846;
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
      const double r = std::hypot(nx, ny);
      float w = 0.0F;
      if (r <= 0.58) {
        w = 1.0F;
      } else if (r < 0.94) {
        const double t = (r - 0.58) / (0.94 - 0.58);
        w = static_cast<float>(0.5 * (1.0 + std::cos(kPi * t)));
      }
      weights[static_cast<std::size_t>(py) * size + px] = w;
      if (r >= 0.56 && r <= 0.94) {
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
  if (ring_w >= 16.0) {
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
        const double r = std::hypot(nx, ny);
        if (r >= 0.56 && r <= 0.94) {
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
        if (ring_w >= 16.0) {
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

bool RefineRgb24VideoFaces(const GenerationRequest& request,
                           const ModelInventory& inventory,
                           std::span<const core::Image> ref_images,
                           const std::shared_ptr<const DitLoras>& dit_loras,
                           const GenerationParameters& parameters,
                           int frame_count, int width, int height,
                           std::vector<std::uint8_t>* rgb24,
                           const CancellationToken* cancellation,
                           GenerationProgress progress, void* progress_opaque,
                           double* face_refine_ms, std::string* error) {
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
  SetError(error, "MiniMax H3 face refinement requires ENGINE_ENABLE_HIP");
  return false;
#else
  if (!inventory.is_ref2va()) {
    SetError(error,
             "MiniMax H3 face refinement requires the Ref2VA model checkpoint");
    return false;
  }
  const auto total_begin = Clock::now();
  if (progress != nullptr) {
    progress("face_refine", 0, 4, progress_opaque);
  }

  std::vector<FaceTrack> tracks;
  if (!DetectAndTrackFaces(request, ref_images, frame_count, width, height,
                           *rgb24, &tracks, error)) {
    return false;
  }
  if (tracks.empty()) {
    if (progress != nullptr) {
      progress("face_refine", 4, 4, progress_opaque);
    }
    if (face_refine_ms != nullptr) {
      *face_refine_ms = Milliseconds(total_begin, Clock::now());
    }
    return true;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 face refinement cancelled");
    return false;
  }

  const int max_refine_size =
      parameters.face_refine_size > 0 ? parameters.face_refine_size : 512;
  int max_box_size = 0;
  for (const FaceTrack& tr : tracks) {
    for (const FaceCropBox& box : tr.boxes) {
      max_box_size = std::max(max_box_size, box.size);
    }
  }
  int refine_size = max_refine_size;
  if (max_box_size > 0 && max_box_size < max_refine_size) {
    const int aligned =
        ((max_box_size + kH3CanvasMultiple - 1) / kH3CanvasMultiple) *
        kH3CanvasMultiple;
    refine_size = std::clamp(aligned, 128, max_refine_size);
  }
  constexpr int kMaxFaceRefineChunkFrames = 124;  // 22 + 17 * 6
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

  if (progress != nullptr) {
    progress("face_refine", 1, 4, progress_opaque);
  }

  // Stage A: Single VideoVaeEncoder for references + all 512x512x22 face
  // chunks.
  const std::vector<ReferenceTargetSize> ref_sizes =
      ComputeReferenceTargetSizes(ref_images, false, refine_size,
                                  parameters.ref_max_vision_tokens, refine_size,
                                  refine_size);
  std::map<int, PreparedKeyframe> encoded_refs;
  VideoVaeTelemetry vae_enc_telemetry;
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
      if (!PrepareKeyframe(ref_images[static_cast<std::size_t>(ref_idx)],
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
      for (int f = 0; f < chunk_frames; ++f) {
        const int local_f =
            std::min(item.track_frame_start + f,
                     item.track_frame_start + item.valid_frames - 1);
        const int global_f = tr.start_frame + local_f;
        const FaceCropBox& box = tr.boxes[static_cast<std::size_t>(local_f)];
        ResizeRgb24Crop(
            rgb24->data() + static_cast<std::size_t>(global_f) * frame_bytes,
            width, box.x, box.y, box.size, refine_size,
            chunk_rgb.data() + static_cast<std::size_t>(f) * patch_bytes);
      }
      int out_lf = 0;
      if (!EncodeVideoReferenceLatent(
              inventory, chunk_rgb, chunk_frames, refine_size,
              refine_size, cancellation, &vae_enc_telemetry, &item.latent,
              &out_lf, error, encoder.get())) {
        return false;
      }
    }
  }

  if (progress != nullptr) {
    progress("face_refine", 2, 4, progress_opaque);
  }

  // Stage B: Single DenoiserSession per unique character reference index.
  const int refine_steps = std::clamp(parameters.face_refine_steps, 2, 50);
  const float denoise =
      std::clamp(parameters.face_refine_denoise, 0.05F, 0.95F);
  constexpr float kVideoShift = 7.0F;
  const float base_target =
      denoise / (kVideoShift - (kVideoShift - 1.0F) * denoise);
  const int total_evals = std::clamp(
      static_cast<int>(
          std::lround(static_cast<double>(refine_steps) /
                      std::max(0.01, static_cast<double>(base_target)))),
      refine_steps + 1, kH3MaximumEvaluations);
  const int start_step = total_evals - refine_steps;

  Tokenizer tokenizer;
  if (!Tokenizer::Load(request.model_root / inventory.variant_dir() /
                           "tokenizer/tokenizer.json",
                       &tokenizer, error)) {
    return false;
  }

  const std::size_t video_elements =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(chunk_geom->temporal.video_latent_frames) *
      static_cast<std::size_t>(chunk_geom->latent_height) *
      static_cast<std::size_t>(chunk_geom->latent_width);

  std::size_t chunk_serial = 0;
  for (const auto& [ref_idx, chunk_indices] : ref_to_chunks) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 face refinement cancelled");
      return false;
    }
    const PreparedKeyframe& ref_kf = encoded_refs.at(ref_idx);
    KeyframeVision vision;
    if (!image_processor::BuildKeyframeVision(ref_kf.rgb, ref_kf.width,
                                              ref_kf.height, &vision, error)) {
      return false;
    }
    std::vector<MultimodalBlock> vision_blocks{
        {.prefix_label = "<Picture 1>: ",
         .is_video = false,
         .grid_h = vision.grid_h,
         .grid_w = vision.grid_w},
    };
    std::vector<KeyframeVision> visions{std::move(vision)};

    const std::string track_prompt =
        (ref_images.size() == 1U && !request.prompt.empty())
            ? request.prompt
            : std::string(
                  "Close-up crisp portrait of @Image1, detailed natural eyes, "
                  "clear irises and eyelashes, refined lip lines, natural skin "
                  "texture matching lighting and head pose.");
    PromptEmbedding embedding;
    PromptEncoderTelemetry prompt_telemetry;
    if (!EncodePromptWithVisions(inventory, tokenizer, track_prompt,
                                 vision_blocks, visions, cancellation,
                                 &embedding, &prompt_telemetry, error)) {
      if (error != nullptr && error->empty()) {
        SetError(error,
                 "MiniMax H3 face-refine EncodePromptWithVisions failed");
      }
      return false;
    }

    const int ref_lh = ref_kf.height / kH3VaeSpatialRatio;
    const int ref_lw = ref_kf.width / kH3VaeSpatialRatio;
    const std::size_t ref_rows = static_cast<std::size_t>(ref_lh / 2) *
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
    std::vector<float> condition_rows(ref_rows * kH3VideoPatchWidth);
    if (!PatchifyVideo(mixed_ref, kH3VideoLatentChannels, 1, ref_lh, ref_lw,
                       condition_rows, error)) {
      return false;
    }

    const double ref_stride = VideoConditionRotarySpan(1) * 4.0;
    const double ref_time = static_cast<double>(embedding.tokens) + ref_stride;
    std::vector<ConditionBlock> condition_blocks{{ref_lh, ref_lw, ref_time, 1}};
    const double target_origin = ref_time + ref_stride;

    std::vector<std::uint8_t> tags =
        !embedding.tags.empty()
            ? embedding.tags
            : std::vector<std::uint8_t>(embedding.tokens, 1);

    DenoiserTelemetry denoiser_telemetry;
    auto denoiser = DenoiserSession::Create(
        inventory,
        {.geometry = *chunk_geom,
         .evaluations = total_evals,
         .text_rows = embedding.tokens,
         .active_blocks =
             parameters.active_blocks > 0 ? parameters.active_blocks : 50,
         .reuse_interval =
             parameters.disable_teacache
                 ? std::max(1, parameters.reuse_interval)
                 : std::max(2, parameters.reuse_interval),
         .row_parallel_attention = parameters.row_parallel_attention,
         .condition_video_rows = ref_rows,
         .cfg_scale = 1.0F,
         .uncond_text_rows = 0,
         .disable_teacache = parameters.disable_teacache,
         .dense_attention = parameters.dense_attention,
         .hf_detail_boost = parameters.hf_detail_boost,
         .hf_detail_start_ratio = parameters.hf_detail_start_ratio,
         .loras = dit_loras},
        {.layer50 = embedding.values,
         .tags = tags,
         .uncond_layer50 = {},
         .uncond_tags = {},
         .condition_rows = condition_rows,
         .anchor_temporal = {},
         .uncond_anchor_temporal = {},
         .condition_blocks = condition_blocks,
         .uncond_condition_blocks = {},
         .target_temporal_origin = target_origin,
         .uncond_target_temporal_origin = 0.0},
        cancellation, &denoiser_telemetry, error);
    if (denoiser == nullptr) {
      return false;
    }

    const float sigma =
        denoiser->schedule().video[static_cast<std::size_t>(start_step)];
    const float clean_w = 1.0F - sigma;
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
      if (!denoiser->DenoiseWithCheckpoints(item.latent, chunk_noise->audio,
                                            start_step, nullptr, cancellation,
                                            nullptr, nullptr, nullptr, nullptr,
                                            &denoiser_telemetry, error)) {
        return false;
      }
    }
  }

  if (progress != nullptr) {
    progress("face_refine", 3, 4, progress_opaque);
  }

  // Stage C: Single VideoVaeDecoder across all refined 512x512x22 chunks.
  VideoVaeTelemetry vae_dec_telemetry;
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

  // Stage D: Temporal overlap stitching per track + feathered color-matched
  // blend.
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3U;
  const std::size_t patch_bytes =
      static_cast<std::size_t>(refine_size) * refine_size * 3U;

  std::vector<std::vector<std::size_t>> track_chunks(tracks.size());
  for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
    track_chunks[static_cast<std::size_t>(chunks[ci].track_index)].push_back(
        ci);
  }

  std::vector<std::uint8_t> blended_512(patch_bytes);
  std::vector<std::uint8_t> downscaled;
  std::vector<float> acc(patch_bytes, 0.0F);
  for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
    const FaceTrack& tr = tracks[ti];
    const auto& tc = track_chunks[ti];
    const int span = tr.end_frame - tr.start_frame + 1;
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
        blended_512[p] = static_cast<std::uint8_t>(
            std::clamp(std::lround(acc[p] * inv_w), 0L, 255L));
      }
      const FaceCropBox& box = tr.boxes[static_cast<std::size_t>(f)];
      const std::uint8_t* final_patch = blended_512.data();
      if (box.size != refine_size) {
        downscaled.resize(static_cast<std::size_t>(box.size) * box.size * 3U);
        ResizeSquareRgb24(blended_512, refine_size, box.size,
                          downscaled.data());
        final_patch = downscaled.data();
      }
      const int global_f = tr.start_frame + f;
      BlendRefinedCropIntoFrame(
          std::span<const std::uint8_t>(
              final_patch, static_cast<std::size_t>(box.size) * box.size * 3U),
          box.size, box.x, box.y, width,
          rgb24->data() + static_cast<std::size_t>(global_f) * frame_bytes);
    }
  }

  if (progress != nullptr) {
    progress("face_refine", 4, 4, progress_opaque);
  }
  if (face_refine_ms != nullptr) {
    *face_refine_ms = Milliseconds(total_begin, Clock::now());
  }
  return true;
#endif
}

}  // namespace gufo::minimax_h3
