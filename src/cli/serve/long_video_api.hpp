#ifndef GUFO_SERVER_LONG_VIDEO_API_HPP_
#define GUFO_SERVER_LONG_VIDEO_API_HPP_

#include <string_view>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/long_video_jobs.hpp"

namespace gufo::server {

inline constexpr std::string_view kLongVideoApiSchema =
    "gufo.long-video-api.v1";

[[nodiscard]] bool IsLongVideoApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleLongVideoApiRequest(
    const HttpRequest& request, LongVideoJobService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVER_LONG_VIDEO_API_HPP_
