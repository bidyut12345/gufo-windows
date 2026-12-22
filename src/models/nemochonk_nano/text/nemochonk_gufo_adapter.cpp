#include "src/models/nemochonk_nano/text/nemochonk_gufo_adapter.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nemochonk::text::gufo_adapter {

namespace g = ::gufo::ext;

namespace {

std::string RoleName(g::ChatRole role) {
  switch (role) {
    case g::ChatRole::kSystem:
    case g::ChatRole::kDeveloper:
      return "system";
    case g::ChatRole::kUser:
      return "user";
    case g::ChatRole::kAssistant:
      return "assistant";
    case g::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

json::Value Arguments(const g::ChatMessage::ToolCall& call) {
  if (call.partial_arguments)
    return json::Value::String(*call.partial_arguments);
  json::Value obj = json::Value::Object();
  for (const auto& a : call.arguments) {
    if (a.is_string) {
      obj.Set(a.name, json::Value::String(a.value));
      continue;
    }
    json::Value v;
    obj.Set(a.name, json::Parse(a.value, &v) ? std::move(v)
                                             : json::Value::String(a.value));
  }
  return obj;
}

/// The message's images in content order (ties keep the client's order).
std::vector<std::size_t> ImageOrder(const g::ChatMessage& m) {
  std::vector<std::size_t> order(m.images.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return m.images[a].offset < m.images[b].offset;
  });
  return order;
}

/// A user or tool message's text and images as parts in content order.
void ImageParts(const g::ChatMessage& m, int* next_image, Message* r) {
  const auto order = ImageOrder(m);
  r->content_kind = Message::Content::kParts;
  const std::string content = m.content + m.framing_suffix;
  std::size_t at = 0;
  for (const std::size_t i : order) {
    const std::size_t offset = std::min(m.images[i].offset, m.content.size());
    if (offset > at)
      r->parts.push_back(
          {ContentPart::Kind::kText, content.substr(at, offset - at)});
    at = std::max(at, offset);
    ContentPart image{ContentPart::Kind::kImage, {}};
    image.image = (*next_image)++;
    r->parts.push_back(std::move(image));
  }
  if (at < content.size())
    r->parts.push_back({ContentPart::Kind::kText, content.substr(at)});
}

}  // namespace

std::string EffortName(const gufo::ReasoningOptions& reasoning) {
  if (reasoning.enabled == false)
    return "low";
  if (!reasoning.effort)
    return "high";
  switch (*reasoning.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
      return "low";
    case gufo::ReasoningEffort::kMedium:
    case gufo::ReasoningEffort::kHigh:
      return "high";
    case gufo::ReasoningEffort::kXHigh:
    case gufo::ReasoningEffort::kMax:
      return "max";
  }
  return "high";
}

std::vector<Message> ToMessages(const g::ChatRequest& request) {
  std::vector<Message> out;
  out.reserve(request.messages.size());
  int next_image = 0;
  for (const auto& m : request.messages) {
    Message r;
    r.role = RoleName(m.role);
    const bool assistant = m.role == g::ChatRole::kAssistant;
    if (!m.images.empty()) {
      if (r.role != "user" && r.role != "tool")
        throw std::invalid_argument(
            "NemoChonk takes images only in user and tool messages");
      ImageParts(m, &next_image, &r);
    } else {
      r.content_kind = Message::Content::kString;
      r.content = m.content + m.framing_suffix;
      if (assistant)
        r.reasoning = m.thought;
    }
    r.tool_call_id = m.tool_call_id;
    for (const auto& c : m.tool_calls)
      r.tool_calls.push_back({c.id, c.name, Arguments(c)});
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<const g::ChatMessage::ImagePart*> Images(
    const g::ChatRequest& request) {
  std::vector<const g::ChatMessage::ImagePart*> out;
  for (const auto& m : request.messages)
    for (const std::size_t i : ImageOrder(m))
      out.push_back(&m.images[i]);
  return out;
}

std::vector<json::Value> ToTools(const g::ChatRequest& request) {
  std::vector<json::Value> out;
  if (request.tool_choice == g::ChatRequest::ToolChoice::kNone)
    return out;
  for (const auto& t : request.tools) {
    json::Value def;
    if (!t.definition_json.empty() && json::Parse(t.definition_json, &def) &&
        def.IsObject()) {
      if (def.Find("function") != nullptr) {
        out.push_back(std::move(def));
        continue;
      }
      if (def.Find("name") != nullptr) {  // a bare function dictionary
        json::Value tool = json::Value::Object();
        tool.Set("type", json::Value::String("function"));
        tool.Set("function", std::move(def));
        out.push_back(std::move(tool));
        continue;
      }
    }
    json::Value fn = json::Value::Object();
    fn.Set("name", json::Value::String(t.name));
    fn.Set("description", json::Value::String(t.description));
    json::Value params;
    fn.Set("parameters", json::Parse(t.parameters_json, &params)
                             ? std::move(params)
                             : json::Value::Object());
    json::Value tool = json::Value::Object();
    tool.Set("type", json::Value::String("function"));
    tool.Set("function", std::move(fn));
    out.push_back(std::move(tool));
  }
  return out;
}

RenderOptions ToRenderOptions(const g::ChatRequest& request) {
  RenderOptions o;
  o.reasoning_effort = EffortName(request.reasoning);
  return o;
}

Rendered Render(const g::ChatRequest& request) {
  Rendered r;
  std::string error;
  if (!RenderChat(ToMessages(request), ToTools(request),
                  ToRenderOptions(request), &r, &error))
    throw std::invalid_argument("NemoChonk chat template: " + error);
  return r;
}

}  // namespace nemochonk::text::gufo_adapter
