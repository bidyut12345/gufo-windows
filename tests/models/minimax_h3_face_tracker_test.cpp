#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

#include "src/models/minimax_h3/face_tracker.hpp"

namespace {

using namespace gufo::minimax_h3::face_track;

FaceTrackState MakeTrack(const std::vector<int>& frames, double cx, double cy,
                         double size, double score,
                         const std::vector<float>& feat) {
  FaceTrackState tr;
  for (int f : frames) {
    tr.dets[f] = TrackedDet{
        .cx = cx,
        .cy = cy,
        .w = size,
        .h = size,
        .size = size,
        .score = score,
        .feat = feat,
    };
  }
  tr.last_frame = frames.back();
  tr.last_cx = cx;
  tr.last_cy = cy;
  tr.last_size = size;
  tr.mean_feat = feat;
  tr.feat_sum = feat;
  tr.embed_count = static_cast<int>(frames.size());
  return tr;
}

void TestSparseFeatsAndSmoothing() {
  const std::vector<float> feat_a = L2Normalize(std::vector<float>{1.0F, 0.0F, 0.0F});
  assert(std::abs(feat_a[0] - 1.0F) < 1e-5F);

  FaceTrackState tr;
  tr.dets[0] = TrackedDet{.cx = 100.0, .cy = 100.0, .w = 60.0, .h = 60.0, .size = 60.0, .score = 0.9, .feat = feat_a};
  tr.dets[2] = TrackedDet{.cx = 104.0, .cy = 102.0, .w = 60.0, .h = 60.0, .size = 60.0, .score = 0.9, .feat = {}};
  tr.dets[4] = TrackedDet{.cx = 108.0, .cy = 104.0, .w = 60.0, .h = 60.0, .size = 60.0, .score = 0.9, .feat = {}};
  tr.mean_feat = feat_a;

  const auto assigned = AssignReferences({tr}, {{feat_a}});
  assert(assigned.size() == 1U);
  assert(assigned[0].ref_index == 0);

  int start_f = -1;
  int end_f = -1;
  std::vector<gufo::minimax_h3::FaceCropBox> boxes;
  SmoothTrackBoxes(tr, 640, 480, &start_f, &end_f, &boxes);
  assert(start_f == 0 && end_f == 4);
  assert(boxes.size() == 5U);
  for (const auto& b : boxes) {
    assert(b.size >= 16 && (b.size % 2) == 0);
    assert(b.x >= 0 && b.y >= 0 && b.x + b.size <= 640 && b.y + b.size <= 480);
  }
}

void TestMergeAndCapAssignedTracks() {
  const std::vector<float> feat_a = L2Normalize(std::vector<float>{1.0F, 0.0F, 0.0F});
  const std::vector<float> feat_b = L2Normalize(std::vector<float>{0.0F, 1.0F, 0.0F});

  std::vector<int> f_a1, f_a2, f_dup, f_b;
  for (int f = 0; f < 60; f += 2) f_a1.push_back(f);
  for (int f = 70; f < 242; f += 2) f_a2.push_back(f);
  for (int f = 80; f < 200; f += 2) f_dup.push_back(f);
  for (int f = 0; f < 240; f += 2) f_b.push_back(f);

  const auto frag_a1 = MakeTrack(f_a1, 200, 150, 64, 0.80, feat_a);
  const auto frag_a2 = MakeTrack(f_a2, 205, 152, 64, 0.78, feat_a);
  const auto noise_a = MakeTrack({10, 12, 14, 16}, 450, 320, 40, 0.14, feat_a);
  const auto overlap_dup_a = MakeTrack(f_dup, 206, 153, 64, 0.50, feat_a);
  const auto person_b = MakeTrack(f_b, 700, 160, 68, 0.82, feat_b);

  const std::vector<AssignedTrack> raw = {
      {frag_a1, 0, 0.65F},
      {frag_a2, 0, 0.62F},
      {noise_a, 0, 0.14F},
      {overlap_dup_a, 0, 0.45F},
      {person_b, 1, 0.70F},
  };
  const auto capped = MergeAndCapAssignedTracks(raw, 2, 243);
  assert(capped.size() == 2U);
}

void TestOnnxLoadIfAvailable() {
  const char* home = std::getenv("USERPROFILE");
  if (!home || *home == '\0') {
    home = std::getenv("HOME");
  }
  if (!home || *home == '\0') {
    return;
  }
  const std::filesystem::path dir = std::filesystem::path(home) / ".cache" / "gufo" / "vision";
  const std::filesystem::path det_path = dir / "face_detection_yunet_2023mar.onnx";
  const std::filesystem::path rec_path = dir / "face_recognition_sface_2021dec.onnx";
  if (!std::filesystem::is_regular_file(det_path) ||
      !std::filesystem::is_regular_file(rec_path)) {
    return;
  }

  std::string err;
  OnnxGraph det;
  assert(det.LoadFromFile(det_path, &err));
  OnnxGraph rec;
  assert(rec.LoadFromFile(rec_path, &err));

  std::vector<std::uint8_t> blank(320U * 240U * 3U, 0);
  std::vector<FaceDetection> faces;
  assert(DetectFacesYuNet(det, blank, 320, 240, 0.3F, 0.35F, 640, &faces, &err));
  assert(faces.empty());

  FaceDetection dummy_face;
  dummy_face.x = 40.0F;
  dummy_face.y = 40.0F;
  dummy_face.w = 80.0F;
  dummy_face.h = 80.0F;
  dummy_face.landmarks = {60.0F, 65.0F, 95.0F, 65.0F, 78.0F, 82.0F, 64.0F, 100.0F, 92.0F, 100.0F};
  std::vector<float> feat;
  assert(ExtractFaceEmbeddingSFace(rec, blank, 320, 240, dummy_face, &feat, &err));
  assert(feat.size() == 128U);
}

}  // namespace

int main() {
  TestSparseFeatsAndSmoothing();
  TestMergeAndCapAssignedTracks();
  TestOnnxLoadIfAvailable();
  std::cout << "minimax_h3_face_tracker_test passed\n";
  return 0;
}
