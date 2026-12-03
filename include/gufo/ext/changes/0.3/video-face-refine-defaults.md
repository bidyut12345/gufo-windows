# Face refinement default steps and crop resolution

Updated default initializers on `gufo::ext::VideoParameters` in `src/ext/video.hpp`
(forwarded by `include/gufo/ext/video.hpp`):
- `face_refine_steps`: `8` -> `2` (uses direct truncated schedule without wasted setup).
- `face_refine_size`: `512` -> `384` (balanced default crop size; `256`/`384`/`512` selectable).
