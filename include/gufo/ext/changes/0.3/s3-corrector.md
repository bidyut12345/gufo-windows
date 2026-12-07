# Sulphur-3 corrector option on video requests

Additive changes to `src/ext/video.hpp` (forwarded by `include/gufo/ext/video.hpp`):
- `VideoParameters`: add `std::optional<bool> s3_corrector` (`std::nullopt` selects auto-enable when Sulphur-3 is detected).
- `VideoRequest`: add `std::filesystem::path s3_corrector_path`.
- `VideoProvider`: add optional `is_sulphur` and `resolve_s3_corrector` hooks (default `nullptr`).
