#include "src/models/minimax_h3/media.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/platform/os_info.hpp>
#include <gufo/ext/platform/process.hpp>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {
namespace {

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

bool SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

using KeyValues = std::vector<std::pair<std::string, std::string>>;

std::string_view Trim(std::string_view value) {
  while (!value.empty() && (value.front() == ' ' || value.front() == '\t' ||
                            value.front() == '\r' || value.front() == '\n')) {
    value.remove_prefix(1);
  }
  while (!value.empty() && (value.back() == ' ' || value.back() == '\t' ||
                            value.back() == '\r' || value.back() == '\n')) {
    value.remove_suffix(1);
  }
  return value;
}

KeyValues ParseKeyValues(std::string_view output) {
  KeyValues entries;
  while (!output.empty()) {
    const std::size_t end = output.find('\n');
    std::string_view line = output.substr(0, end);
    output = end == std::string_view::npos ? std::string_view{}
                                           : output.substr(end + 1);
    line = Trim(line);
    if (line.empty()) {
      continue;
    }
    const std::size_t equal = line.find('=');
    if (equal == std::string_view::npos) {
      continue;
    }
    entries.emplace_back(std::string(Trim(line.substr(0, equal))),
                         std::string(Trim(line.substr(equal + 1))));
  }
  return entries;
}

const std::string* FindValue(const KeyValues& entries, std::string_view key) {
  for (const auto& [name, value] : entries) {
    if (name == key) {
      return &value;
    }
  }
  return nullptr;
}

bool ParseInteger(std::string_view text, int* output) {
  if (text.empty()) {
    return false;
  }
  int value = 0;
  const auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) {
    return false;
  }
  *output = value;
  return true;
}

bool ParseDouble(std::string_view text, double* output) {
  if (text.empty() || text == "N/A") {
    *output = 0.0;
    return true;
  }
  double value = 0.0;
  const auto [end, ec] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size() ||
      !std::isfinite(value)) {
    return false;
  }
  *output = value;
  return true;
}

bool ParseRate(std::string_view text, double* output) {
  const std::size_t slash = text.find('/');
  if (slash == std::string_view::npos) {
    return ParseDouble(text, output);
  }
  double numerator = 0.0;
  double denominator = 0.0;
  if (!ParseDouble(text.substr(0, slash), &numerator) ||
      !ParseDouble(text.substr(slash + 1), &denominator) ||
      denominator == 0.0) {
    return false;
  }
  *output = numerator / denominator;
  return std::isfinite(*output);
}

}  // namespace

bool WriteSynchronizedMp4(const std::filesystem::path& path,
                          std::span<const std::uint8_t> rgb24, int frame_count,
                          const MediaVideoOptions& video,
                          std::span<const float> channel_major_pcm, int samples,
                          int channels, int sample_rate,
                          const CancellationToken* cancellation,
                          MediaMuxTelemetry* telemetry, std::string* error) {
  if (path.empty() || frame_count <= 0 || video.input_width <= 0 ||
      video.input_height <= 0 || video.output_width <= 0 ||
      video.output_height <= 0 || video.fps <= 0 || samples <= 0 ||
      channels <= 0 || sample_rate <= 0) {
    return SetError(error, "invalid MiniMax H3 media multiplexing arguments");
  }

  std::error_code filesystem_error;
  const std::filesystem::path partial_path =
      gufo::platform::PartialMediaPath(path);
  std::filesystem::remove(partial_path, filesystem_error);

  gufo::platform::MuxProcessTelemetry mux_telemetry;
  const auto is_cancelled = [&] { return IsCancelled(cancellation); };
  const bool ok = gufo::platform::RunMediaMux(
      partial_path, rgb24, frame_count, video.input_width, video.input_height,
      video.output_width, video.output_height, video.fps, channel_major_pcm,
      samples, channels, sample_rate, is_cancelled, &mux_telemetry, error);

  if (telemetry != nullptr) {
    telemetry->video_bytes = mux_telemetry.video_bytes;
    telemetry->audio_bytes = mux_telemetry.audio_bytes;
    telemetry->maximum_audio_staging_bytes =
        mux_telemetry.maximum_audio_staging_bytes;
    telemetry->child_status = mux_telemetry.child_status;
    telemetry->cancelled = mux_telemetry.cancelled;
  }
  if (!ok) {
    std::filesystem::remove(partial_path, filesystem_error);
    return false;
  }

  MediaProbe probe;
  const double expected_video_duration =
      static_cast<double>(frame_count) / video.fps;
  const double expected_audio_duration =
      static_cast<double>(samples) / sample_rate;
  if (!ProbeMediaFile(partial_path, &probe, error) ||
      probe.video_codec != "h264" || probe.audio_codec != "aac" ||
      probe.width != video.output_width ||
      probe.height != video.output_height ||
      std::abs(probe.video_frame_rate - video.fps) > 1.0e-6 ||
      probe.audio_channels != channels ||
      probe.audio_sample_rate != sample_rate ||
      std::abs(probe.video_start_seconds - probe.audio_start_seconds) >
          1.0 / sample_rate ||
      std::abs(probe.video_duration_seconds - expected_video_duration) >
          1.0 / video.fps ||
      std::abs(probe.audio_duration_seconds - expected_audio_duration) >
          2048.0 / sample_rate ||
      std::abs(probe.video_duration_seconds - probe.audio_duration_seconds) >
          0.075) {
    std::filesystem::remove(partial_path, filesystem_error);
    if (error != nullptr && error->empty()) {
      *error = "generated MiniMax H3 media violates the delivery contract";
    }
    return false;
  }

  std::filesystem::rename(partial_path, path, filesystem_error);
  if (filesystem_error) {
    const std::string message = filesystem_error.message();
    std::filesystem::remove(partial_path, filesystem_error);
    SetError(error, "cannot publish generated media: " + message);
    return false;
  }
  return true;
}

bool WriteSynchronizedMp4(const std::filesystem::path& path,
                          std::span<const std::uint8_t> rgb24, int frame_count,
                          int width, int height, int fps,
                          std::span<const float> channel_major_pcm, int samples,
                          int channels, int sample_rate,
                          const CancellationToken* cancellation,
                          MediaMuxTelemetry* telemetry, std::string* error) {
  return WriteSynchronizedMp4(path, rgb24, frame_count,
                              {.input_width = width,
                               .input_height = height,
                               .output_width = width,
                               .output_height = height,
                               .fps = fps},
                              channel_major_pcm, samples, channels, sample_rate,
                              cancellation, telemetry, error);
}

bool DecodeReferenceVideo(const std::filesystem::path& path, int max_frames,
                          DecodedReferenceVideo* out, std::string* error,
                          int max_short_edge, std::int64_t max_pixels) {
  if (path.empty() || max_frames < 5 || out == nullptr) {
    return SetError(error,
                    "invalid MiniMax H3 reference video decode arguments");
  }
  *out = {};
  const std::string path_text = path.string();
  std::string probe_output;
  std::vector<std::string> probe_args = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=width,height",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(), probe_args,
                                  &probe_output, error)) {
    return false;
  }
  const KeyValues kv = ParseKeyValues(probe_output);
  const std::string* w_str = FindValue(kv, "width");
  const std::string* h_str = FindValue(kv, "height");
  int src_w = 0;
  int src_h = 0;
  if (w_str == nullptr || h_str == nullptr || !ParseInteger(*w_str, &src_w) ||
      !ParseInteger(*h_str, &src_h) || src_w <= 0 || src_h <= 0) {
    return SetError(error,
                    "FFprobe could not determine reference video dimensions");
  }
  constexpr std::int64_t kMinVisionPixels = 65536;
  const int effective_short_edge =
      max_short_edge > 0 ? std::clamp(max_short_edge, 256, kH3CanvasShortEdge)
                         : kH3CanvasShortEdge;
  const std::int64_t effective_pixel_budget =
      max_pixels > 0
          ? std::clamp(max_pixels, kMinVisionPixels, kH3CanvasPixelBudget)
          : kH3CanvasPixelBudget;
  const auto canvas = ResolveCanvasSize(src_w, src_h, effective_short_edge,
                                        effective_pixel_budget, error);
  if (!canvas.has_value()) {
    return false;
  }
  std::error_code fs_err;
  const std::filesystem::path raw_path =
      std::filesystem::temp_directory_path(fs_err) /
      ("gufo-ref-vid-" + std::to_string(std::hash<std::string>{}(path_text)) +
       ".rgb24");
  std::string ffmpeg_out;
  std::vector<std::string> ffmpeg_args = {
      "ffmpeg",
      "-y",
      "-v",
      "error",
      "-i",
      path_text,
      "-vf",
      "fps=24,scale=" + std::to_string(canvas->width) + ":" +
          std::to_string(canvas->height) + ":flags=lanczos",
      "-frames:v",
      std::to_string(max_frames),
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      raw_path.string(),
  };
  const bool ran = gufo::platform::RunCapture(gufo::platform::FfmpegProgram(),
                                              ffmpeg_args, &ffmpeg_out, error);
  if (!ran) {
    std::filesystem::remove(raw_path, fs_err);
    return false;
  }
  const std::uintmax_t raw_size = std::filesystem::file_size(raw_path, fs_err);
  const std::size_t frame_bytes =
      static_cast<std::size_t>(canvas->width) * canvas->height * 3U;
  if (fs_err || raw_size == 0 || raw_size % frame_bytes != 0) {
    std::filesystem::remove(raw_path, fs_err);
    return SetError(error,
                    "FFmpeg reference video decode returned truncated frames");
  }
  const int decoded_frames = static_cast<int>(raw_size / frame_bytes);
  if (decoded_frames < 5) {
    std::filesystem::remove(raw_path, fs_err);
    return SetError(error,
                    "MiniMax H3 reference video must have at least 5 frames "
                    "at 24 fps");
  }
  out->width = canvas->width;
  out->height = canvas->height;
  out->frame_count = decoded_frames;
  out->rgb24.resize(static_cast<std::size_t>(raw_size));
  {
    std::ifstream in(raw_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(out->rgb24.data()),
            static_cast<std::streamsize>(raw_size));
    if (!in) {
      std::filesystem::remove(raw_path, fs_err);
      return SetError(error, "cannot read decoded reference video frames");
    }
  }
  std::filesystem::remove(raw_path, fs_err);
  return true;
}

bool DecodeReferenceAudio(const std::filesystem::path& path, double max_seconds,
                          DecodedReferenceAudio* out, std::string* error) {
  static std::atomic_uint64_t temp_nonce{0};
  if (path.empty() || out == nullptr ||
      !std::isfinite(max_seconds) || max_seconds <= 0.0) {
    return SetError(error,
                    "invalid MiniMax H3 reference audio decode arguments");
  }
  *out = {};
  const std::string path_text = path.string();
  std::string probe_output;
  std::vector<std::string> probe_args = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=channels,sample_rate",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(), probe_args,
                                  &probe_output, error)) {
    return false;
  }
  const KeyValues kv = ParseKeyValues(probe_output);
  const std::string* ch_str = FindValue(kv, "channels");
  int src_channels = 0;
  if (ch_str == nullptr || !ParseInteger(*ch_str, &src_channels) ||
      src_channels <= 0) {
    return SetError(error,
                    "FFprobe could not find an audio stream in reference "
                    "audio file");
  }

  constexpr int kTargetSampleRate = 32000;
  constexpr int kStereoChannels = 2;
  std::error_code fs_err;
  const std::uint64_t nonce =
      temp_nonce.fetch_add(1, std::memory_order_relaxed);
  const std::filesystem::path raw_path =
      std::filesystem::temp_directory_path(fs_err) /
      ("gufo-ref-aud-" + std::to_string(gufo::platform::ProcessId()) + "-" +
       std::to_string(nonce) + ".f32");
  if (fs_err) {
    return SetError(error,
                    "cannot determine temporary directory for reference audio");
  }
  std::string ffmpeg_out;
  std::vector<std::string> ffmpeg_args = {
      "ffmpeg", "-y", "-v", "error", "-i", path_text, "-vn",
  };
  if (max_seconds > 0.0) {
    ffmpeg_args.emplace_back("-t");
    ffmpeg_args.push_back(std::to_string(max_seconds));
  }
  ffmpeg_args.emplace_back("-ar");
  ffmpeg_args.push_back(std::to_string(kTargetSampleRate));
  if (src_channels == 1) {
    // Duplicate mono identically into L/R to match diffusers' mono upmix
    // without ffmpeg's default -3 dB pan law attenuation.
    ffmpeg_args.emplace_back("-af");
    ffmpeg_args.emplace_back("pan=stereo|c0=c0|c1=c0");
  } else {
    ffmpeg_args.emplace_back("-ac");
    ffmpeg_args.push_back(std::to_string(kStereoChannels));
  }
  ffmpeg_args.emplace_back("-f");
  ffmpeg_args.emplace_back("f32le");
  ffmpeg_args.emplace_back("-acodec");
  ffmpeg_args.emplace_back("pcm_f32le");
  ffmpeg_args.push_back(raw_path.string());

  const bool ran = gufo::platform::RunCapture(gufo::platform::FfmpegProgram(),
                                              ffmpeg_args, &ffmpeg_out, error);
  if (!ran) {
    std::filesystem::remove(raw_path, fs_err);
    return false;
  }
  const std::uintmax_t raw_size = std::filesystem::file_size(raw_path, fs_err);
  constexpr std::size_t kFrameBytes = kStereoChannels * sizeof(float);
  if (fs_err || raw_size == 0 || raw_size % kFrameBytes != 0) {
    std::filesystem::remove(raw_path, fs_err);
    return SetError(error,
                    "FFmpeg reference audio decode returned empty or truncated "
                    "PCM");
  }
  const std::size_t sample_count = static_cast<std::size_t>(raw_size / kFrameBytes);
  std::vector<float> interleaved(sample_count * kStereoChannels);
  {
    std::ifstream in(raw_path, std::ios::binary);
    in.read(reinterpret_cast<char*>(interleaved.data()),
            static_cast<std::streamsize>(raw_size));
    if (!in) {
      std::filesystem::remove(raw_path, fs_err);
      return SetError(error, "cannot read decoded reference audio PCM");
    }
  }
  std::filesystem::remove(raw_path, fs_err);
  out->sample_rate = kTargetSampleRate;
  out->channels = kStereoChannels;
  out->samples = static_cast<int>(sample_count);
  out->pcm.resize(sample_count * kStereoChannels);
  for (std::size_t s = 0; s < sample_count; ++s) {
    const float left = interleaved[s * 2U];
    const float right = interleaved[s * 2U + 1U];
    if (!std::isfinite(left) || !std::isfinite(right)) {
      *out = {};
      return SetError(error,
                      "reference audio contains non-finite PCM samples");
    }
    out->pcm[s] = left;
    out->pcm[sample_count + s] = right;
  }
  return true;
}

bool DecodeVideoForRefinement(const std::filesystem::path& path,
                              DecodedInputVideo* out, std::string* error) {
  if (path.empty() || out == nullptr) {
    return SetError(error, "invalid MiniMax H3 input video decode arguments");
  }
  *out = {};
  const std::string path_text = path.string();
  std::string vprobe_out;
  std::vector<std::string> vprobe_args = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=width,height,r_frame_rate",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(), vprobe_args,
                                  &vprobe_out, error)) {
    return false;
  }
  const KeyValues vkv = ParseKeyValues(vprobe_out);
  const std::string* w_str = FindValue(vkv, "width");
  const std::string* h_str = FindValue(vkv, "height");
  const std::string* rate_str = FindValue(vkv, "r_frame_rate");
  int width = 0;
  int height = 0;
  double rate = 0.0;
  if (w_str == nullptr || h_str == nullptr || !ParseInteger(*w_str, &width) ||
      !ParseInteger(*h_str, &height) || width < 32 || height < 32) {
    return SetError(error,
                    "FFprobe could not determine input video dimensions");
  }
  if (rate_str != nullptr && ParseRate(*rate_str, &rate) && rate >= 1.0 &&
      rate <= 120.0) {
    out->fps = static_cast<int>(std::llround(rate));
  } else {
    out->fps = kH3FramesPerSecond;
  }
  out->width = width;
  out->height = height;

  std::error_code fs_err;
  const std::string id = std::to_string(std::hash<std::string>{}(path_text));
  const std::filesystem::path raw_vid =
      std::filesystem::temp_directory_path(fs_err) /
      ("gufo-refine-vid-" + id + ".rgb24");
  std::string ffmpeg_out;
  std::vector<std::string> vid_args = {
      "ffmpeg",   "-y",       "-v",    "error",          "-i", path_text, "-f",
      "rawvideo", "-pix_fmt", "rgb24", raw_vid.string(),
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfmpegProgram(), vid_args,
                                  &ffmpeg_out, error)) {
    std::filesystem::remove(raw_vid, fs_err);
    return false;
  }
  const std::uintmax_t raw_size = std::filesystem::file_size(raw_vid, fs_err);
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3U;
  if (fs_err || raw_size == 0 || raw_size % frame_bytes != 0) {
    std::filesystem::remove(raw_vid, fs_err);
    return SetError(error,
                    "FFmpeg input video decode returned truncated frames");
  }
  out->frame_count = static_cast<int>(raw_size / frame_bytes);
  out->rgb24.resize(static_cast<std::size_t>(raw_size));
  {
    std::ifstream in(raw_vid, std::ios::binary);
    in.read(reinterpret_cast<char*>(out->rgb24.data()),
            static_cast<std::streamsize>(raw_size));
    if (!in) {
      std::filesystem::remove(raw_vid, fs_err);
      return SetError(error, "cannot read decoded input video frames");
    }
  }
  std::filesystem::remove(raw_vid, fs_err);

  // Optional audio extraction (falls back to silent stereo if missing).
  std::string aprobe_out;
  std::vector<std::string> aprobe_args = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=channels,sample_rate",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  int audio_channels = 0;
  int audio_rate = 0;
  if (gufo::platform::RunCapture(gufo::platform::FfprobeProgram(), aprobe_args,
                                 &aprobe_out)) {
    const KeyValues akv = ParseKeyValues(aprobe_out);
    const std::string* ch_s = FindValue(akv, "channels");
    const std::string* sr_s = FindValue(akv, "sample_rate");
    if (ch_s != nullptr) {
      ParseInteger(*ch_s, &audio_channels);
    }
    if (sr_s != nullptr) {
      ParseInteger(*sr_s, &audio_rate);
    }
  }
  if (audio_channels > 0 && audio_rate > 0) {
    const std::filesystem::path raw_aud =
        std::filesystem::temp_directory_path(fs_err) /
        ("gufo-refine-aud-" + id + ".f32");
    std::vector<std::string> aud_args = {
        "ffmpeg", "-y", "-v",    "error",   "-i",        path_text,
        "-vn",    "-f", "f32le", "-acodec", "pcm_f32le", raw_aud.string(),
    };
    if (gufo::platform::RunCapture(gufo::platform::FfmpegProgram(), aud_args,
                                   &ffmpeg_out)) {
      const std::uintmax_t aud_bytes =
          std::filesystem::file_size(raw_aud, fs_err);
      const std::size_t sample_stride =
          static_cast<std::size_t>(audio_channels) * sizeof(float);
      if (!fs_err && aud_bytes > 0 && aud_bytes % sample_stride == 0) {
        const std::size_t samples =
            static_cast<std::size_t>(aud_bytes / sample_stride);
        std::vector<float> interleaved(
            samples * static_cast<std::size_t>(audio_channels));
        std::ifstream in(raw_aud, std::ios::binary);
        in.read(reinterpret_cast<char*>(interleaved.data()),
                static_cast<std::streamsize>(aud_bytes));
        if (in) {
          out->audio_channels = audio_channels;
          out->audio_sample_rate = audio_rate;
          out->audio_samples = static_cast<int>(samples);
          out->audio_pcm.resize(interleaved.size());
          for (std::size_t s = 0; s < samples; ++s) {
            for (int c = 0; c < audio_channels; ++c) {
              out->audio_pcm[static_cast<std::size_t>(c) * samples + s] =
                  interleaved[s * static_cast<std::size_t>(audio_channels) +
                              static_cast<std::size_t>(c)];
            }
          }
        }
      }
    }
    std::filesystem::remove(raw_aud, fs_err);
  }
  if (out->audio_samples <= 0) {
    constexpr int kSilentSampleRate = 44100;
    constexpr int kSilentChannels = 2;
    out->audio_channels = kSilentChannels;
    out->audio_sample_rate = kSilentSampleRate;
    out->audio_samples = static_cast<int>(std::llround(
        static_cast<double>(out->frame_count) / out->fps * kSilentSampleRate));
    out->audio_pcm.assign(
        static_cast<std::size_t>(out->audio_samples) * kSilentChannels, 0.0F);
  }
  return true;
}

bool ProbeMediaFile(const std::filesystem::path& path, MediaProbe* probe,
                    std::string* error) {
  if (path.empty() || probe == nullptr) {
    return SetError(error, "invalid MiniMax H3 media probe arguments");
  }
  *probe = {};
  const std::string path_text = path.string();
  std::string video_output;
  std::vector<std::string> video_arguments = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "v:0",
      "-show_entries",
      "stream=codec_name,width,height,r_frame_rate,start_time,duration",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(),
                                  video_arguments, &video_output, error)) {
    return false;
  }
  const KeyValues video = ParseKeyValues(video_output);
  const std::string* video_codec = FindValue(video, "codec_name");
  const std::string* width = FindValue(video, "width");
  const std::string* height = FindValue(video, "height");
  const std::string* frame_rate = FindValue(video, "r_frame_rate");
  const std::string* video_start = FindValue(video, "start_time");
  const std::string* video_duration = FindValue(video, "duration");
  if (video_codec == nullptr || width == nullptr || height == nullptr ||
      frame_rate == nullptr || video_start == nullptr ||
      video_duration == nullptr || !ParseInteger(*width, &probe->width) ||
      !ParseInteger(*height, &probe->height) ||
      !ParseRate(*frame_rate, &probe->video_frame_rate) ||
      !ParseDouble(*video_start, &probe->video_start_seconds) ||
      !ParseDouble(*video_duration, &probe->video_duration_seconds)) {
    return SetError(error,
                    "FFprobe returned malformed MiniMax H3 video metadata");
  }
  probe->video_codec = *video_codec;

  std::string audio_output;
  std::vector<std::string> audio_arguments = {
      "ffprobe",
      "-v",
      "error",
      "-select_streams",
      "a:0",
      "-show_entries",
      "stream=codec_name,channels,sample_rate,start_time,duration",
      "-of",
      "default=noprint_wrappers=1",
      path_text,
  };
  if (!gufo::platform::RunCapture(gufo::platform::FfprobeProgram(),
                                  audio_arguments, &audio_output, error)) {
    return false;
  }
  const KeyValues audio = ParseKeyValues(audio_output);
  const std::string* audio_codec = FindValue(audio, "codec_name");
  const std::string* audio_channels = FindValue(audio, "channels");
  const std::string* audio_rate = FindValue(audio, "sample_rate");
  const std::string* audio_start = FindValue(audio, "start_time");
  const std::string* audio_duration = FindValue(audio, "duration");
  if (audio_codec == nullptr || audio_channels == nullptr ||
      audio_rate == nullptr || audio_start == nullptr ||
      audio_duration == nullptr ||
      !ParseInteger(*audio_channels, &probe->audio_channels) ||
      !ParseInteger(*audio_rate, &probe->audio_sample_rate) ||
      !ParseDouble(*audio_start, &probe->audio_start_seconds) ||
      !ParseDouble(*audio_duration, &probe->audio_duration_seconds)) {
    return SetError(error,
                    "FFprobe returned malformed MiniMax H3 audio metadata");
  }
  probe->audio_codec = *audio_codec;
  return true;
}

}  // namespace gufo::minimax_h3
