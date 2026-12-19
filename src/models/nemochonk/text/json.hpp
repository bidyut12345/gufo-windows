#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk::text::json {

class Value {
public:
  enum class Kind : std::uint8_t {
    kNull,
    kBool,
    kInt,
    kDouble,
    kString,
    kArray,
    kObject
  };
  using Member = std::pair<std::string, Value>;

  Value() = default;
  static Value Null() { return {}; }
  static Value Bool(bool b) {
    Value v;
    v.kind_ = Kind::kBool;
    v.b_ = b;
    return v;
  }
  static Value Int(std::string digits) {
    Value v;
    v.kind_ = Kind::kInt;
    v.s_ = std::move(digits);
    return v;
  }
  static Value Int(std::int64_t n) { return Int(std::to_string(n)); }
  static Value Double(double d) {
    Value v;
    v.kind_ = Kind::kDouble;
    v.d_ = d;
    return v;
  }
  static Value String(std::string s) {
    Value v;
    v.kind_ = Kind::kString;
    v.s_ = std::move(s);
    return v;
  }
  static Value Array() {
    Value v;
    v.kind_ = Kind::kArray;
    return v;
  }
  static Value Object() {
    Value v;
    v.kind_ = Kind::kObject;
    return v;
  }

  [[nodiscard]] Kind kind() const { return kind_; }
  [[nodiscard]] bool IsNull() const { return kind_ == Kind::kNull; }
  [[nodiscard]] bool IsString() const { return kind_ == Kind::kString; }
  [[nodiscard]] bool IsObject() const { return kind_ == Kind::kObject; }
  [[nodiscard]] bool IsArray() const { return kind_ == Kind::kArray; }
  [[nodiscard]] bool AsBool() const { return b_; }
  [[nodiscard]] double AsDouble() const;
  [[nodiscard]] const std::string& str() const { return s_; }
  [[nodiscard]] const std::vector<Value>& items() const { return arr_; }
  [[nodiscard]] std::vector<Value>& items() { return arr_; }
  [[nodiscard]] const std::vector<Member>& members() const { return obj_; }
  [[nodiscard]] std::vector<Member>& members() { return obj_; }

  [[nodiscard]] const Value* Find(std::string_view key) const;
  void Set(std::string key, Value v);
  void Push(Value v) { arr_.push_back(std::move(v)); }
  [[nodiscard]] bool Truthy() const;

private:
  Kind kind_{Kind::kNull};
  bool b_{false};
  double d_{0};
  std::string s_;
  std::vector<Value> arr_;
  std::vector<Member> obj_;
};

[[nodiscard]] bool Parse(std::string_view text, Value* out,
                         std::string* error = nullptr);
[[nodiscard]] std::string QuoteString(std::string_view s);

struct DumpOptions {
  bool sort_keys{false};
  std::string item_separator{", "};
  std::string key_separator{": "};
};
[[nodiscard]] std::string Dump(const Value& v, const DumpOptions& options = {});

}  // namespace gufo::models::nemochonk::text::json
