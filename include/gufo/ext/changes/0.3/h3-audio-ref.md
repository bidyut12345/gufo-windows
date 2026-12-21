# MiniMax H3 audio reference input

Additive change to `src/ext/video.hpp` (forwarded by `include/gufo/ext/video.hpp`):
- `VideoRequest`: add `reference_audios` (`std::vector<std::filesystem::path>`)
  for optional Ref2VA standalone audio references (up to 3, in packed order).
