#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/face_refine.hpp"

namespace gufo::minimax_h3::face_track {

struct FaceDetection {
  float x{0.0F};
  float y{0.0F};
  float w{0.0F};
  float h{0.0F};
  float score{0.0F};
  // 5 keypoints: right_eye, left_eye, nose, right_mouth, left_mouth (x, y).
  std::array<float, 10> landmarks{};
};

struct TrackedDet {
  double cx{0.0};
  double cy{0.0};
  double w{0.0};
  double h{0.0};
  double size{0.0};
  double score{0.0};
  std::vector<float> feat;
};

struct FaceTrackState {
  std::map<int, TrackedDet> dets;
  int last_frame{0};
  double last_cx{0.0};
  double last_cy{0.0};
  double last_size{0.0};
  std::vector<float> feat_sum;
  std::vector<float> mean_feat;
  int last_embed_frame{0};
  int embed_count{0};
  bool from_fallback{false};
};

struct AssignedTrack {
  FaceTrackState track;
  int ref_index{0};
  float score{0.0F};
};

// L2-normalizes a float vector (returns zeros if norm <= 1e-8).
std::vector<float> L2Normalize(std::span<const float> vec);

// Minimal NCHW/ND float tensor for YuNet and SFace ONNX inference.
struct Tensor {
  std::vector<int64_t> shape;
  std::vector<float> data;

  std::size_t NumElements() const noexcept;
};

// Loaded ONNX graph supporting the operator subset used by YuNet and SFace.
class OnnxGraph {
 public:
  OnnxGraph() = default;
  ~OnnxGraph();
  OnnxGraph(const OnnxGraph&) = delete;
  OnnxGraph& operator=(const OnnxGraph&) = delete;
  OnnxGraph(OnnxGraph&&) noexcept;
  OnnxGraph& operator=(OnnxGraph&&) noexcept;

  bool LoadFromFile(const std::filesystem::path& path, std::string* error);

  bool Run(const std::vector<std::pair<std::string, Tensor>>& inputs,
           const std::vector<std::string>& output_names,
           std::vector<Tensor>* outputs, std::string* error) const;

  const std::string& PrimaryInputName() const noexcept;

 private:
  struct Impl;
  Impl* impl_{nullptr};
};

// Runs YuNet face detection on an RGB24 image (width x height).
bool DetectFacesYuNet(const OnnxGraph& detector,
                      std::span<const std::uint8_t> rgb24, int width,
                      int height, float score_threshold, float nms_threshold,
                      int max_side, std::vector<FaceDetection>* out_faces,
                      std::string* error);

// Aligns and crops a 112x112 face using 5 landmarks, then runs SFace.
bool ExtractFaceEmbeddingSFace(const OnnxGraph& embedder,
                               std::span<const std::uint8_t> rgb24, int width,
                               int height, const FaceDetection& face,
                               std::vector<float>* out_feat,
                               std::string* error);

// Assigns each track to the best matching reference index.
std::vector<AssignedTrack> AssignReferences(
    const std::vector<FaceTrackState>& tracks,
    const std::vector<std::vector<std::vector<float>>>& ref_feats);

// Filters tiny fragments, merges short-gap tracks per reference, and caps count.
std::vector<AssignedTrack> MergeAndCapAssignedTracks(
    const std::vector<AssignedTrack>& assigned, int expected_refs,
    int frame_count);

// Interpolates and bidirectionally EMA-smooths square crop boxes for a track.
void SmoothTrackBoxes(const FaceTrackState& track, int width, int height,
                      int* out_start_frame, int* out_end_frame,
                      std::vector<FaceCropBox>* out_boxes);

// End-to-end native face detection, tracking, and reference matching.
bool DetectAndTrackFacesNative(
    const std::filesystem::path& detector_onnx,
    const std::filesystem::path& embedder_onnx,
    std::span<const core::Image> ref_images, int frame_count, int width,
    int height, std::span<const std::uint8_t> rgb24,
    std::vector<FaceTrack>* out_tracks,
    std::vector<std::optional<FaceCropBox>>* out_ref_boxes,
    std::string* error);

}  // namespace gufo::minimax_h3::face_track
