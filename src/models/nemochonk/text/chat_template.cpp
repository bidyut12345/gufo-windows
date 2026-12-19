#include "src/models/nemochonk/text/chat_template.hpp"

#include <algorithm>
#include <string_view>
#include <utility>

#include "src/models/nemochonk/text/json.hpp"

namespace gufo::models::nemochonk::text {
namespace {

constexpr const char* kBos = "<s>";
constexpr const char* kEos = "</s>";
constexpr const char* kSysOpen = "[SYSTEM_PROMPT]";
constexpr const char* kSysClose = "[/SYSTEM_PROMPT]";
constexpr const char* kToolsOpen = "[AVAILABLE_TOOLS]";
constexpr const char* kToolsClose = "[/AVAILABLE_TOOLS]";
constexpr const char* kSettingsOpen = "[MODEL_SETTINGS]";
constexpr const char* kSettingsClose = "[/MODEL_SETTINGS]";
constexpr const char* kInstOpen = "[INST]";
constexpr const char* kInstClose = "[/INST]";
constexpr const char* kThinkOpen = "[THINK]";
constexpr const char* kThinkClose = "[/THINK]";
constexpr const char* kToolCalls = "[TOOL_CALLS]";
constexpr const char* kArgs = "[ARGS]";
constexpr const char* kToolResOpen = "[TOOL_RESULTS]";
constexpr const char* kToolResClose = "[/TOOL_RESULTS]";

std::string RoleName(ext::ChatRole role) {
  switch (role) {
    case ext::ChatRole::kSystem:
    case ext::ChatRole::kDeveloper:
      return "system";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

std::string ArgumentsJson(const ext::ChatMessage::ToolCall& call) {
  if (call.partial_arguments && !call.partial_arguments->empty()) {
    return *call.partial_arguments;
  }
  json::Value obj = json::Value::Object();
  for (const auto& a : call.arguments) {
    if (a.is_string) {
      obj.Set(a.name, json::Value::String(a.value));
    } else {
      json::Value v;
      obj.Set(a.name, json::Parse(a.value, &v) ? std::move(v)
                                               : json::Value::String(a.value));
    }
  }
  return json::Dump(obj);
}

bool BuildToolsJson(const ext::ChatRequest& request, std::string* out,
                    std::string* error) {
  json::Value arr = json::Value::Array();
  for (const auto& t : request.tools) {
    json::Value fn;
    if (!t.definition_json.empty()) {
      json::Value parsed;
      if (!json::Parse(t.definition_json, &parsed, error) ||
          !parsed.IsObject()) {
        if (error != nullptr)
          *error = "tool definition is not a JSON object";
        return false;
      }
      const auto* f = parsed.Find("function");
      fn = (f != nullptr && f->IsObject()) ? *f : parsed;
    } else {
      fn = json::Value::Object();
      fn.Set("name", json::Value::String(t.name));
      fn.Set("description", json::Value::String(t.description));
      json::Value params;
      fn.Set("parameters", json::Parse(t.parameters_json, &params)
                               ? std::move(params)
                               : json::Value::Object());
    }
    const auto* name = fn.Find("name");
    const auto* desc = fn.Find("description");
    const auto* params = fn.Find("parameters");
    json::Value spec = json::Value::Object();
    spec.Set("name", name != nullptr ? *name : json::Value::String(""));
    spec.Set("description", (desc != nullptr && desc->Truthy())
                                ? *desc
                                : json::Value::String(""));
    spec.Set("parameters", (params != nullptr && params->Truthy())
                               ? *params
                               : json::Value::Object());
    json::Value wrap = json::Value::Object();
    wrap.Set("type", json::Value::String("function"));
    wrap.Set("function", std::move(spec));
    arr.Push(std::move(wrap));
  }
  *out = json::Dump(arr);
  return true;
}

class Builder {
public:
  explicit Builder(Rendered* r) : r_(r) {}
  void Control(const char* s) {
    r_->items.push_back({Rendered::Kind::kControl, s, 0});
  }
  void Text(std::string s) {
    if (!s.empty())
      r_->items.push_back({Rendered::Kind::kText, std::move(s), 0});
  }
  void Image(std::size_t image_index) {
    r_->items.push_back({Rendered::Kind::kImage, "[IMG]", image_index});
  }

private:
  Rendered* r_;
};

bool EmitMessageContent(const ext::ChatMessage& msg, std::size_t image_base,
                        bool skip_single_image, Builder& b, bool* text,
                        std::string* error) {
  const std::string body = msg.content + msg.framing_suffix;
  if (msg.images.empty()) {
    if (!body.empty()) {
      if (*text)
        b.Text("\n\n");
      b.Text(body);
      *text = true;
    }
    return true;
  }

  std::string sep = *text ? "\n\n" : "";
  std::size_t cursor = 0;
  bool any_text = false;
  for (std::size_t k = 0; k < msg.images.size(); ++k) {
    const std::size_t off = msg.images[k].offset;
    if (off < cursor || off > body.size()) {
      if (error != nullptr)
        *error = "NemoChonk chat message image offset out of range";
      return false;
    }
    if (off > cursor) {
      b.Text(sep + body.substr(cursor, off - cursor));
      sep.clear();
      any_text = true;
      *text = true;
    }
    if (!skip_single_image) {
      b.Image(image_base + k);
      sep.clear();
      *text = false;
    }
    cursor = off;
  }
  if (cursor < body.size()) {
    b.Text(sep + body.substr(cursor));
    any_text = true;
    *text = true;
  }
  (void)any_text;
  return true;
}

}  // namespace

std::string Rendered::Text() const {
  std::string s;
  for (const auto& it : items)
    s += it.text;
  return s;
}

std::string ResolveEffort(const ext::ChatRequest& request) {
  if (request.reasoning.enabled && !*request.reasoning.enabled)
    return "low";
  if (!request.reasoning.effort)
    return "high";
  switch (*request.reasoning.effort) {
    case ::gufo::ReasoningEffort::kMinimal:
    case ::gufo::ReasoningEffort::kLow:
      return "low";
    case ::gufo::ReasoningEffort::kMedium:
    case ::gufo::ReasoningEffort::kHigh:
      return "high";
    case ::gufo::ReasoningEffort::kXHigh:
    case ::gufo::ReasoningEffort::kMax:
      return "max";
  }
  return "high";
}

bool RenderChat(const ext::ChatRequest& request, Rendered* out,
                std::string* error, bool allow_images) {
  std::string scratch;
  if (error == nullptr)
    error = &scratch;
  out->items.clear();

  const auto& msgs = request.messages;
  std::vector<std::size_t> image_base(msgs.size(), 0);
  std::size_t total_images = 0;
  for (std::size_t i = 0; i < msgs.size(); ++i) {
    image_base[i] = total_images;
    if (!msgs[i].images.empty()) {
      if (!allow_images) {
        *error = "NemoChonk vision input requires --mmproj";
        return false;
      }
      const std::string role = RoleName(msgs[i].role);
      if (role != "user" && role != "tool") {
        *error =
            "NemoChonk images are only supported in user and tool messages";
        return false;
      }
    }
    total_images += msgs[i].images.size();
  }

  Builder b(out);
  b.Control(kBos);

  std::size_t last_user = msgs.size();
  for (std::size_t i = 0; i < msgs.size(); ++i) {
    if (RoleName(msgs[i].role) == "user")
      last_user = i;
  }
  const bool drop_old_thinking =
      request.reasoning.preserve_thinking &&
      !*request.reasoning.preserve_thinking;

  bool first_user = true;
  bool text = false;
  bool img_first = false;
  std::size_t img_first_idx = 0;
  std::vector<ext::ChatMessage::ToolCall> calls;
  std::vector<std::size_t> result_indices;

  for (std::size_t i = 0; i < msgs.size(); ++i) {
    const auto& msg = msgs[i];
    const std::string role = RoleName(msg.role);
    const bool first = (i == 0) || (RoleName(msgs[i - 1].role) != role);
    const bool last =
        (i + 1 == msgs.size()) || (RoleName(msgs[i + 1].role) != role);
    if (first || role == "system")
      text = false;

    if (first && role == "user") {
      // Mirrors Mistral InstructTokenizerV15 `img_first`: a user run with
      // exactly one trailing image and at least one text piece moves that
      // image immediately after `[INST]`.
      std::size_t run_imgs = 0;
      std::size_t run_texts = 0;
      bool last_was_img = false;
      std::size_t only_img_idx = 0;
      for (std::size_t mi = i; mi < msgs.size() && RoleName(msgs[mi].role) == "user";
           ++mi) {
        const auto& rm = msgs[mi];
        const std::size_t body_len = rm.content.size() + rm.framing_suffix.size();
        if (!rm.images.empty()) {
          if (run_imgs == 0) {
            only_img_idx = image_base[mi];
          }
          run_imgs += rm.images.size();
          const bool has_tail_text = rm.images.back().offset < body_len;
          const bool has_lead_text = rm.images.front().offset > 0;
          if (has_lead_text || has_tail_text) {
            ++run_texts;
          }
          last_was_img = !has_tail_text;
        } else if (body_len > 0) {
          ++run_texts;
          last_was_img = false;
        }
      }
      img_first = (run_imgs == 1 && last_was_img && run_texts > 0);
      img_first_idx = only_img_idx;
    } else if (first) {
      img_first = false;
    }

    if (role == "system") {
      b.Control(kSysOpen);
      if (!EmitMessageContent(msg, image_base[i], false, b, &text, error))
        return false;
      b.Control(kSysClose);
    } else if (role == "user") {
      if (first_user) {
        first_user = false;
        if (!request.tools.empty() &&
            request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
          std::string tools_json;
          if (!BuildToolsJson(request, &tools_json, error))
            return false;
          b.Control(kToolsOpen);
          b.Text(std::move(tools_json));
          b.Control(kToolsClose);
        }
        json::Value settings = json::Value::Object();
        settings.Set("reasoning_effort",
                     json::Value::String(ResolveEffort(request)));
        b.Control(kSettingsOpen);
        b.Text(json::Dump(settings));
        b.Control(kSettingsClose);
      }
      if (first) {
        b.Control(kInstOpen);
        if (img_first) {
          b.Image(img_first_idx);
          text = false;
        }
      }
      if (!EmitMessageContent(msg, image_base[i], img_first, b, &text, error))
        return false;
      if (last)
        b.Control(kInstClose);
    } else if (role == "assistant") {
      if (!msg.thought.empty() && !(drop_old_thinking && i < last_user)) {
        b.Control(kThinkOpen);
        b.Text(msg.thought);
        b.Control(kThinkClose);
        text = false;
      }
      if (!EmitMessageContent(msg, image_base[i], false, b, &text, error))
        return false;
      if (first)
        calls.clear();
      calls.insert(calls.end(), msg.tool_calls.begin(), msg.tool_calls.end());
      if (last) {
        for (const auto& call : calls) {
          b.Control(kToolCalls);
          b.Text(call.name);
          b.Control(kArgs);
          b.Text(ArgumentsJson(call));
        }
        b.Control(kEos);
      }
    } else if (role == "tool") {
      result_indices.push_back(i);
      if (last) {
        auto emit_tool = [&](std::size_t ri) -> bool {
          bool fresh_text = false;
          b.Control(kToolResOpen);
          if (!EmitMessageContent(msgs[ri], image_base[ri], false, b,
                                  &fresh_text, error))
            return false;
          b.Control(kToolResClose);
          return true;
        };
        for (const auto& call : calls) {
          if (call.id.empty())
            continue;
          for (const std::size_t ri : result_indices) {
            if (msgs[ri].tool_call_id == call.id && !emit_tool(ri))
              return false;
          }
        }
        for (const std::size_t ri : result_indices) {
          bool matched = false;
          if (!msgs[ri].tool_call_id.empty()) {
            for (const auto& call : calls) {
              if (!call.id.empty() && call.id == msgs[ri].tool_call_id) {
                matched = true;
                break;
              }
            }
          }
          if (!matched && !emit_tool(ri))
            return false;
        }
        result_indices.clear();
        calls.clear();
      }
    }
  }
  return true;
}

void TokenizeRenderedItem(const Tokenizer& tokenizer, const Rendered::Item& item,
                          bool is_first, std::vector<TokenId>* out) {
  if (item.kind == Rendered::Kind::kControl) {
    if (is_first && item.text == kBos && tokenizer.bos_id() != kInvalidToken) {
      out->push_back(tokenizer.bos_id());
      return;
    }
    if (item.text == kEos && tokenizer.eos_id() != kInvalidToken) {
      out->push_back(tokenizer.eos_id());
      return;
    }
    const auto tok = tokenizer.FindSpecial(item.text);
    if (tok) {
      out->push_back(*tok);
    } else {
      tokenizer.Encode(item.text, true, out);
    }
  } else if (item.kind == Rendered::Kind::kText) {
    tokenizer.EncodeOrdinary(item.text, out);
  }
}

bool RenderAndTokenize(const Tokenizer& tokenizer,
                       const ext::ChatRequest& request,
                       std::vector<ext::TextRunnerToken>* out,
                       std::string* error) {
  Rendered rendered;
  if (!RenderChat(request, &rendered, error, /*allow_images=*/false))
    return false;
  std::vector<TokenId> ids;
  for (std::size_t i = 0; i < rendered.items.size(); ++i) {
    const auto& item = rendered.items[i];
    if (item.kind == Rendered::Kind::kImage) {
      if (error != nullptr)
        *error = "NemoChonk vision input requires --mmproj";
      return false;
    }
    TokenizeRenderedItem(tokenizer, item, i == 0, &ids);
  }
  out->assign(ids.begin(), ids.end());
  return true;
}

}  // namespace gufo::models::nemochonk::text
