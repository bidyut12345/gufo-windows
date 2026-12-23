# Long multi-segment video and stereo TTS output

Additive changes to `src/ext/video.hpp` and `src/ext/tts.hpp` (forwarded by
`include/gufo/ext/video.hpp` and `include/gufo/ext/tts.hpp`):
- `LongVideoSegmentSpec`, `LongVideoAceMusicSpec`, and `LongVideoRequest`:
  define multi-segment MiniMax H3 long-video generation (up to 10 minutes /
  14,400 frames) with per-segment prompts, negative prompts, separate shared
  and per-segment image/audio references, optional audio continuation (on by
  default), and optional ACE-Music V1 Flash / driving-audio lip-sync (off by
  default).
- `VideoRunner::GenerateLongVideo`: virtual entry point with a default
  unsupported error implementation for providers that do not implement
  multi-segment long video.
- `SynthesisResult::stereo_samples`: optional interleaved stereo F32 PCM output
  populated by stereo-native synthesis models (such as ACE-Music V1 Flash).
