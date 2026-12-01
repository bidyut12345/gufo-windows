# Ref2VA precision, high-frequency detail, and face refinement options

Additive changes to `src/ext/video.hpp` (forwarded by `include/gufo/ext/video.hpp`):
- `VideoParameters`: add `vae_fp32`, `ref_token_upscale`, `ref_min_long_edge`,
  `ref_max_vision_tokens`, `disable_teacache`, `dense_attention`,
  `hf_detail_boost`, `hf_detail_start_ratio`, `face_refine`,
  `face_refine_denoise`, `face_refine_steps`, and `face_refine_size`.
- `VideoRequest`: add `input_video_path`, `decode_latents_directory`,
  `face_detector_model`, and `face_embedder_model`.
