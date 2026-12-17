#include "src/models/minimax_h3/face_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace gufo::minimax_h3::face_track {

namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// ============================================================================
// Minimal Protobuf Wire-Format Reader for ONNX ModelProto
// ============================================================================

struct ByteSlice {
  const std::uint8_t* data{nullptr};
  std::size_t size{0};

  std::string ToString() const {
    return std::string(reinterpret_cast<const char*>(data), size);
  }
};

bool ReadVarint(const std::uint8_t* data, std::size_t size, std::size_t* pos,
                std::uint64_t* out) {
  std::uint64_t val = 0;
  int shift = 0;
  while (*pos < size) {
    const std::uint8_t b = data[(*pos)++];
    val |= static_cast<std::uint64_t>(b & 0x7FU) << shift;
    if ((b & 0x80U) == 0) {
      *out = val;
      return true;
    }
    shift += 7;
    if (shift >= 64) {
      return false;
    }
  }
  return false;
}

struct ProtoField {
  std::uint32_t field_number{0};
  std::uint8_t wire_type{0};
  std::uint64_t varint{0};
  std::uint32_t fixed32{0};
  ByteSlice bytes{};
};

bool ParseProtoFields(ByteSlice buf, std::vector<ProtoField>* out) {
  out->clear();
  std::size_t pos = 0;
  while (pos < buf.size) {
    std::uint64_t tag = 0;
    if (!ReadVarint(buf.data, buf.size, &pos, &tag)) {
      return false;
    }
    ProtoField f;
    f.field_number = static_cast<std::uint32_t>(tag >> 3U);
    f.wire_type = static_cast<std::uint8_t>(tag & 0x7U);
    switch (f.wire_type) {
      case 0: {
        if (!ReadVarint(buf.data, buf.size, &pos, &f.varint)) {
          return false;
        }
        break;
      }
      case 1: {
        if (pos + 8 > buf.size) {
          return false;
        }
        f.bytes = {buf.data + pos, 8};
        pos += 8;
        break;
      }
      case 2: {
        std::uint64_t len = 0;
        if (!ReadVarint(buf.data, buf.size, &pos, &len) ||
            pos + len > buf.size) {
          return false;
        }
        f.bytes = {buf.data + pos, static_cast<std::size_t>(len)};
        pos += static_cast<std::size_t>(len);
        break;
      }
      case 5: {
        if (pos + 4 > buf.size) {
          return false;
        }
        std::memcpy(&f.fixed32, buf.data + pos, 4);
        f.bytes = {buf.data + pos, 4};
        pos += 4;
        break;
      }
      default:
        return false;
    }
    out->push_back(f);
  }
  return true;
}

bool ReadPackedVarints(ByteSlice buf, std::vector<std::int64_t>* out) {
  std::size_t pos = 0;
  while (pos < buf.size) {
    std::uint64_t v = 0;
    if (!ReadVarint(buf.data, buf.size, &pos, &v)) {
      return false;
    }
    out->push_back(static_cast<std::int64_t>(v));
  }
  return true;
}

struct OnnxTensorData {
  std::vector<std::int64_t> dims;
  int data_type{0};  // 1=FLOAT, 6=INT32, 7=INT64
  std::vector<float> f32;
  std::vector<std::int64_t> i64;
};

struct OnnxNode {
  std::string op_type;
  std::string name;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;

  // Common attributes
  std::vector<std::int64_t> kernel_shape;
  std::vector<std::int64_t> strides;
  std::vector<std::int64_t> pads;
  std::vector<std::int64_t> dilations;
  std::vector<std::int64_t> perm;
  std::int64_t group{1};
  std::int64_t ceil_mode{0};
  std::int64_t axis{1};
  std::int64_t trans_a{0};
  std::int64_t trans_b{0};
  float alpha{1.0F};
  float beta{1.0F};
  float epsilon{1.0e-5F};
  std::string mode{"nearest"};
};

bool ParseTensorProto(ByteSlice buf, std::string* name, OnnxTensorData* out) {
  std::vector<ProtoField> fields;
  if (!ParseProtoFields(buf, &fields)) {
    return false;
  }
  ByteSlice raw{};
  std::vector<float> float_data;
  std::vector<std::int64_t> int64_data;
  std::vector<std::int32_t> int32_data;

  for (const ProtoField& f : fields) {
    switch (f.field_number) {
      case 1: {  // dims
        if (f.wire_type == 0) {
          out->dims.push_back(static_cast<std::int64_t>(f.varint));
        } else if (f.wire_type == 2) {
          if (!ReadPackedVarints(f.bytes, &out->dims)) {
            return false;
          }
        }
        break;
      }
      case 2:  // data_type
        out->data_type = static_cast<int>(f.varint);
        break;
      case 4: {  // float_data
        if (f.wire_type == 5) {
          float v = 0.0F;
          std::memcpy(&v, &f.fixed32, 4);
          float_data.push_back(v);
        } else if (f.wire_type == 2 && (f.bytes.size % 4) == 0) {
          const std::size_t count = f.bytes.size / 4;
          const std::size_t old = float_data.size();
          float_data.resize(old + count);
          std::memcpy(float_data.data() + old, f.bytes.data, f.bytes.size);
        }
        break;
      }
      case 5: {  // int32_data
        if (f.wire_type == 0) {
          int32_data.push_back(static_cast<std::int32_t>(f.varint));
        } else if (f.wire_type == 2) {
          std::vector<std::int64_t> tmp;
          if (!ReadPackedVarints(f.bytes, &tmp)) {
            return false;
          }
          for (std::int64_t v : tmp) {
            int32_data.push_back(static_cast<std::int32_t>(v));
          }
        }
        break;
      }
      case 7: {  // int64_data
        if (f.wire_type == 0) {
          int64_data.push_back(static_cast<std::int64_t>(f.varint));
        } else if (f.wire_type == 2) {
          if (!ReadPackedVarints(f.bytes, &int64_data)) {
            return false;
          }
        }
        break;
      }
      case 8:  // name
        *name = f.bytes.ToString();
        break;
      case 9:  // raw_data
        raw = f.bytes;
        break;
      default:
        break;
    }
  }

  std::size_t num_elems = 1;
  if (out->dims.empty()) {
    num_elems = 1;
  } else {
    for (std::int64_t d : out->dims) {
      if (d == 0) {
        num_elems = 0;
        break;
      }
      num_elems *= static_cast<std::size_t>(d);
    }
  }

  if (out->data_type == 1) {  // FLOAT
    if (!float_data.empty()) {
      out->f32 = std::move(float_data);
    } else if (raw.size > 0) {
      if (raw.size != num_elems * 4) {
        return false;
      }
      out->f32.resize(num_elems);
      std::memcpy(out->f32.data(), raw.data, raw.size);
    }
  } else if (out->data_type == 7) {  // INT64
    if (!int64_data.empty()) {
      out->i64 = std::move(int64_data);
    } else if (raw.size > 0) {
      if (raw.size != num_elems * 8) {
        return false;
      }
      out->i64.resize(num_elems);
      std::memcpy(out->i64.data(), raw.data, raw.size);
    }
  } else if (out->data_type == 6) {  // INT32
    if (!int32_data.empty()) {
      out->i64.reserve(int32_data.size());
      for (std::int32_t v : int32_data) {
        out->i64.push_back(v);
      }
    } else if (raw.size > 0) {
      if (raw.size != num_elems * 4) {
        return false;
      }
      out->i64.resize(num_elems);
      for (std::size_t i = 0; i < num_elems; ++i) {
        std::int32_t v = 0;
        std::memcpy(&v, raw.data + i * 4, 4);
        out->i64[i] = v;
      }
    }
  }
  return true;
}

bool ParseNodeProto(ByteSlice buf, OnnxNode* node) {
  std::vector<ProtoField> fields;
  if (!ParseProtoFields(buf, &fields)) {
    return false;
  }
  for (const ProtoField& f : fields) {
    switch (f.field_number) {
      case 1:
        node->inputs.push_back(f.bytes.ToString());
        break;
      case 2:
        node->outputs.push_back(f.bytes.ToString());
        break;
      case 3:
        node->name = f.bytes.ToString();
        break;
      case 4:
        node->op_type = f.bytes.ToString();
        break;
      case 5: {
        std::vector<ProtoField> af;
        if (!ParseProtoFields(f.bytes, &af)) {
          return false;
        }
        std::string aname;
        float fval = 0.0F;
        std::int64_t ival = 0;
        std::string sval;
        std::vector<std::int64_t> ivals;
        for (const ProtoField& a : af) {
          if (a.field_number == 1) {
            aname = a.bytes.ToString();
          } else if (a.field_number == 2 && a.wire_type == 5) {
            std::memcpy(&fval, &a.fixed32, 4);
          } else if (a.field_number == 3 && a.wire_type == 0) {
            ival = static_cast<std::int64_t>(a.varint);
          } else if (a.field_number == 4 && a.wire_type == 2) {
            sval = a.bytes.ToString();
          } else if (a.field_number == 8) {
            if (a.wire_type == 0) {
              ivals.push_back(static_cast<std::int64_t>(a.varint));
            } else if (a.wire_type == 2) {
              if (!ReadPackedVarints(a.bytes, &ivals)) {
                return false;
              }
            }
          }
        }
        if (aname == "kernel_shape") {
          node->kernel_shape = std::move(ivals);
        } else if (aname == "strides") {
          node->strides = std::move(ivals);
        } else if (aname == "pads") {
          node->pads = std::move(ivals);
        } else if (aname == "dilations") {
          node->dilations = std::move(ivals);
        } else if (aname == "perm") {
          node->perm = std::move(ivals);
        } else if (aname == "group") {
          node->group = ival;
        } else if (aname == "ceil_mode") {
          node->ceil_mode = ival;
        } else if (aname == "axis") {
          node->axis = ival;
        } else if (aname == "transA") {
          node->trans_a = ival;
        } else if (aname == "transB") {
          node->trans_b = ival;
        } else if (aname == "alpha") {
          node->alpha = fval;
        } else if (aname == "beta") {
          node->beta = fval;
        } else if (aname == "epsilon") {
          node->epsilon = fval;
        } else if (aname == "mode") {
          node->mode = std::move(sval);
        }
        break;
      }
      default:
        break;
    }
  }
  return true;
}

// ============================================================================
// ONNX Tensor Operators (CPU)
// ============================================================================

std::size_t BroadcastIndex(std::size_t out_idx,
                           const std::vector<std::int64_t>& out_shape,
                           const std::vector<std::int64_t>& in_shape) {
  if (in_shape.empty()) {
    return 0;
  }
  const std::size_t out_ndim = out_shape.size();
  const std::size_t in_ndim = in_shape.size();
  std::size_t in_idx = 0;
  std::size_t in_stride = 1;
  std::size_t rem = out_idx;
  for (std::size_t k = 0; k < out_ndim; ++k) {
    const std::size_t d_out = out_ndim - 1 - k;
    const std::int64_t dim_out = out_shape[d_out];
    const std::size_t coord = rem % static_cast<std::size_t>(dim_out);
    rem /= static_cast<std::size_t>(dim_out);
    if (k < in_ndim) {
      const std::size_t d_in = in_ndim - 1 - k;
      const std::int64_t dim_in = in_shape[d_in];
      if (dim_in > 1) {
        in_idx += coord * in_stride;
      }
      in_stride *= static_cast<std::size_t>(dim_in);
    }
  }
  return in_idx;
}

std::vector<std::int64_t> BroadcastShape(
    const std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b) {
  const std::size_t ndim = std::max(a.size(), b.size());
  std::vector<std::int64_t> out(ndim, 1);
  for (std::size_t k = 0; k < ndim; ++k) {
    const std::int64_t da = (k < a.size()) ? a[a.size() - 1 - k] : 1;
    const std::int64_t db = (k < b.size()) ? b[b.size() - 1 - k] : 1;
    out[ndim - 1 - k] = std::max(da, db);
  }
  return out;
}

template <typename Fn>
Tensor BinaryOp(const Tensor& a, const Tensor& b, Fn fn) {
  Tensor out;
  out.shape = BroadcastShape(a.shape, b.shape);
  const std::size_t n = out.NumElements();
  out.data.resize(n);
  if (a.shape == b.shape) {
    for (std::size_t i = 0; i < n; ++i) {
      out.data[i] = fn(a.data[i], b.data[i]);
    }
    return out;
  }
  if (b.data.size() == 1) {
    const float bv = b.data[0];
    for (std::size_t i = 0; i < n; ++i) {
      out.data[i] = fn(a.data[i], bv);
    }
    return out;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t ia = BroadcastIndex(i, out.shape, a.shape);
    const std::size_t ib = BroadcastIndex(i, out.shape, b.shape);
    out.data[i] = fn(a.data[ia], b.data[ib]);
  }
  return out;
}

Tensor RunConv2D(const Tensor& x, const Tensor& w, const Tensor* bias,
                 const OnnxNode& node) {
  // x: [1, C_in, H, W], w: [C_out, C_in/group, kH, kW]
  const int c_in = static_cast<int>(x.shape[1]);
  const int in_h = static_cast<int>(x.shape[2]);
  const int in_w = static_cast<int>(x.shape[3]);
  const int c_out = static_cast<int>(w.shape[0]);
  const int c_per_group = static_cast<int>(w.shape[1]);
  const int kh = static_cast<int>(w.shape[2]);
  const int kw = static_cast<int>(w.shape[3]);

  const int group = static_cast<int>(node.group > 0 ? node.group : 1);
  const int sh = node.strides.size() >= 1 ? static_cast<int>(node.strides[0]) : 1;
  const int sw = node.strides.size() >= 2 ? static_cast<int>(node.strides[1]) : 1;
  const int pad_t = node.pads.size() >= 1 ? static_cast<int>(node.pads[0]) : 0;
  const int pad_l = node.pads.size() >= 2 ? static_cast<int>(node.pads[1]) : 0;
  const int pad_b = node.pads.size() >= 3 ? static_cast<int>(node.pads[2]) : pad_t;
  const int pad_r = node.pads.size() >= 4 ? static_cast<int>(node.pads[3]) : pad_l;
  const int dh =
      node.dilations.size() >= 1 ? static_cast<int>(node.dilations[0]) : 1;
  const int dw =
      node.dilations.size() >= 2 ? static_cast<int>(node.dilations[1]) : 1;

  const int out_h = (in_h + pad_t + pad_b - dh * (kh - 1) - 1) / sh + 1;
  const int out_w = (in_w + pad_l + pad_r - dw * (kw - 1) - 1) / sw + 1;

  Tensor out;
  out.shape = {1, c_out, out_h, out_w};
  out.data.assign(static_cast<std::size_t>(c_out) * out_h * out_w, 0.0F);

  const float* x_ptr = x.data.data();
  const float* w_ptr = w.data.data();
  float* y_ptr = out.data.data();

  // Fast path 1: depthwise conv (group == c_in && c_out == c_in)
  if (group == c_in && c_out == c_in && c_per_group == 1) {
    for (int c = 0; c < c_out; ++c) {
      const float bval = (bias != nullptr) ? bias->data[c] : 0.0F;
      const float* xc = x_ptr + static_cast<std::size_t>(c) * in_h * in_w;
      const float* wc = w_ptr + static_cast<std::size_t>(c) * kh * kw;
      float* yc = y_ptr + static_cast<std::size_t>(c) * out_h * out_w;
      for (int oh = 0; oh < out_h; ++oh) {
        const int ih_base = oh * sh - pad_t;
        for (int ow = 0; ow < out_w; ++ow) {
          const int iw_base = ow * sw - pad_l;
          float sum = bval;
          for (int ky = 0; ky < kh; ++ky) {
            const int ih = ih_base + ky * dh;
            if (static_cast<unsigned>(ih) >= static_cast<unsigned>(in_h)) {
              continue;
            }
            const float* x_row = xc + static_cast<std::size_t>(ih) * in_w;
            const float* w_row = wc + static_cast<std::size_t>(ky) * kw;
            for (int kx = 0; kx < kw; ++kx) {
              const int iw = iw_base + kx * dw;
              if (static_cast<unsigned>(iw) < static_cast<unsigned>(in_w)) {
                sum += x_row[iw] * w_row[kx];
              }
            }
          }
          yc[oh * out_w + ow] = sum;
        }
      }
    }
    return out;
  }

  // Fast path 2: 1x1 pointwise conv (group == 1, kh == 1, kw == 1, pad == 0)
  if (group == 1 && kh == 1 && kw == 1 && pad_t == 0 && pad_l == 0 &&
      pad_b == 0 && pad_r == 0 && sh == 1 && sw == 1) {
    const int hw = out_h * out_w;
    for (int oc = 0; oc < c_out; ++oc) {
      const float bval = (bias != nullptr) ? bias->data[oc] : 0.0F;
      float* yc = y_ptr + static_cast<std::size_t>(oc) * hw;
      std::fill(yc, yc + hw, bval);
      const float* w_oc = w_ptr + static_cast<std::size_t>(oc) * c_in;
      for (int ic = 0; ic < c_in; ++ic) {
        const float wval = w_oc[ic];
        const float* xc = x_ptr + static_cast<std::size_t>(ic) * hw;
        for (int i = 0; i < hw; ++i) {
          yc[i] += wval * xc[i];
        }
      }
    }
    return out;
  }

  // General Conv2D
  const int c_out_per_group = c_out / group;
  for (int g = 0; g < group; ++g) {
    for (int oc_g = 0; oc_g < c_out_per_group; ++oc_g) {
      const int oc = g * c_out_per_group + oc_g;
      const float bval = (bias != nullptr) ? bias->data[oc] : 0.0F;
      float* yc = y_ptr + static_cast<std::size_t>(oc) * out_h * out_w;
      const float* w_oc =
          w_ptr + static_cast<std::size_t>(oc) * c_per_group * kh * kw;
      for (int oh = 0; oh < out_h; ++oh) {
        const int ih_base = oh * sh - pad_t;
        for (int ow = 0; ow < out_w; ++ow) {
          const int iw_base = ow * sw - pad_l;
          float sum = bval;
          for (int ic_g = 0; ic_g < c_per_group; ++ic_g) {
            const int ic = g * c_per_group + ic_g;
            const float* xc =
                x_ptr + static_cast<std::size_t>(ic) * in_h * in_w;
            const float* w_ic = w_oc + static_cast<std::size_t>(ic_g) * kh * kw;
            for (int ky = 0; ky < kh; ++ky) {
              const int ih = ih_base + ky * dh;
              if (static_cast<unsigned>(ih) >= static_cast<unsigned>(in_h)) {
                continue;
              }
              const float* x_row = xc + static_cast<std::size_t>(ih) * in_w;
              const float* w_row = w_ic + static_cast<std::size_t>(ky) * kw;
              for (int kx = 0; kx < kw; ++kx) {
                const int iw = iw_base + kx * dw;
                if (static_cast<unsigned>(iw) < static_cast<unsigned>(in_w)) {
                  sum += x_row[iw] * w_row[kx];
                }
              }
            }
          }
          yc[oh * out_w + ow] = sum;
        }
      }
    }
  }
  return out;
}

Tensor RunBatchNorm(const Tensor& x, const Tensor& scale, const Tensor& bias,
                    const Tensor& mean, const Tensor& var, float eps) {
  Tensor out;
  out.shape = x.shape;
  out.data.resize(x.data.size());
  const int c = static_cast<int>(x.shape[1]);
  const std::size_t spatial =
      x.shape.size() >= 4
          ? static_cast<std::size_t>(x.shape[2] * x.shape[3])
          : 1;
  for (int ch = 0; ch < c; ++ch) {
    const float inv_std = 1.0F / std::sqrt(var.data[ch] + eps);
    const float mul = scale.data[ch] * inv_std;
    const float add = bias.data[ch] - mean.data[ch] * mul;
    const float* xp = x.data.data() + static_cast<std::size_t>(ch) * spatial;
    float* yp = out.data.data() + static_cast<std::size_t>(ch) * spatial;
    for (std::size_t i = 0; i < spatial; ++i) {
      yp[i] = xp[i] * mul + add;
    }
  }
  return out;
}

Tensor RunMaxPool2D(const Tensor& x, const OnnxNode& node) {
  const int c = static_cast<int>(x.shape[1]);
  const int in_h = static_cast<int>(x.shape[2]);
  const int in_w = static_cast<int>(x.shape[3]);
  const int kh =
      node.kernel_shape.size() >= 1 ? static_cast<int>(node.kernel_shape[0]) : 2;
  const int kw =
      node.kernel_shape.size() >= 2 ? static_cast<int>(node.kernel_shape[1]) : 2;
  const int sh = node.strides.size() >= 1 ? static_cast<int>(node.strides[0]) : 1;
  const int sw = node.strides.size() >= 2 ? static_cast<int>(node.strides[1]) : 1;
  const int pad_t = node.pads.size() >= 1 ? static_cast<int>(node.pads[0]) : 0;
  const int pad_l = node.pads.size() >= 2 ? static_cast<int>(node.pads[1]) : 0;
  const int pad_b = node.pads.size() >= 3 ? static_cast<int>(node.pads[2]) : pad_t;
  const int pad_r = node.pads.size() >= 4 ? static_cast<int>(node.pads[3]) : pad_l;

  const int num_h = in_h + pad_t + pad_b - kh;
  const int num_w = in_w + pad_l + pad_r - kw;
  const int out_h =
      node.ceil_mode ? (num_h + sh - 1) / sh + 1 : num_h / sh + 1;
  const int out_w =
      node.ceil_mode ? (num_w + sw - 1) / sw + 1 : num_w / sw + 1;

  Tensor out;
  out.shape = {1, c, out_h, out_w};
  out.data.resize(static_cast<std::size_t>(c) * out_h * out_w);

  for (int ch = 0; ch < c; ++ch) {
    const float* xc = x.data.data() + static_cast<std::size_t>(ch) * in_h * in_w;
    float* yc = out.data.data() + static_cast<std::size_t>(ch) * out_h * out_w;
    for (int oh = 0; oh < out_h; ++oh) {
      const int ih0 = oh * sh - pad_t;
      for (int ow = 0; ow < out_w; ++ow) {
        const int iw0 = ow * sw - pad_l;
        float best = -std::numeric_limits<float>::infinity();
        for (int ky = 0; ky < kh; ++ky) {
          const int ih = ih0 + ky;
          if (static_cast<unsigned>(ih) >= static_cast<unsigned>(in_h)) {
            continue;
          }
          for (int kx = 0; kx < kw; ++kx) {
            const int iw = iw0 + kx;
            if (static_cast<unsigned>(iw) < static_cast<unsigned>(in_w)) {
              best = std::max(best, xc[ih * in_w + iw]);
            }
          }
        }
        yc[oh * out_w + ow] = best;
      }
    }
  }
  return out;
}

Tensor RunResizeNearest(const Tensor& x, const std::vector<float>& scales) {
  const int c = static_cast<int>(x.shape[1]);
  const int in_h = static_cast<int>(x.shape[2]);
  const int in_w = static_cast<int>(x.shape[3]);
  const float sh = scales.size() >= 3 ? scales[2] : 1.0F;
  const float sw = scales.size() >= 4 ? scales[3] : 1.0F;
  const int out_h = static_cast<int>(std::floor(in_h * sh));
  const int out_w = static_cast<int>(std::floor(in_w * sw));

  Tensor out;
  out.shape = {1, c, out_h, out_w};
  out.data.resize(static_cast<std::size_t>(c) * out_h * out_w);

  for (int ch = 0; ch < c; ++ch) {
    const float* xc = x.data.data() + static_cast<std::size_t>(ch) * in_h * in_w;
    float* yc = out.data.data() + static_cast<std::size_t>(ch) * out_h * out_w;
    for (int oh = 0; oh < out_h; ++oh) {
      const int ih = std::min(in_h - 1, static_cast<int>(std::floor(oh / sh)));
      for (int ow = 0; ow < out_w; ++ow) {
        const int iw = std::min(in_w - 1, static_cast<int>(std::floor(ow / sw)));
        yc[oh * out_w + ow] = xc[ih * in_w + iw];
      }
    }
  }
  return out;
}

Tensor RunTranspose(const Tensor& x, const std::vector<std::int64_t>& perm) {
  const std::size_t ndim = x.shape.size();
  Tensor out;
  out.shape.resize(ndim);
  for (std::size_t i = 0; i < ndim; ++i) {
    out.shape[i] = x.shape[static_cast<std::size_t>(perm[i])];
  }
  const std::size_t n = x.NumElements();
  out.data.resize(n);

  std::vector<std::size_t> in_strides(ndim, 1);
  std::vector<std::size_t> out_strides(ndim, 1);
  for (int i = static_cast<int>(ndim) - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * static_cast<std::size_t>(x.shape[i + 1]);
    out_strides[i] =
        out_strides[i + 1] * static_cast<std::size_t>(out.shape[i + 1]);
  }

  for (std::size_t out_idx = 0; out_idx < n; ++out_idx) {
    std::size_t rem = out_idx;
    std::size_t in_idx = 0;
    for (std::size_t d = 0; d < ndim; ++d) {
      const std::size_t coord = rem / out_strides[d];
      rem %= out_strides[d];
      in_idx += coord * in_strides[static_cast<std::size_t>(perm[d])];
    }
    out.data[out_idx] = x.data[in_idx];
  }
  return out;
}

Tensor RunReshape(const Tensor& x, const std::vector<std::int64_t>& req_shape) {
  const std::int64_t total = static_cast<std::int64_t>(x.NumElements());
  std::vector<std::int64_t> new_shape = req_shape;
  int infer_idx = -1;
  std::int64_t known_prod = 1;
  for (std::size_t i = 0; i < new_shape.size(); ++i) {
    if (new_shape[i] == 0 && i < x.shape.size()) {
      new_shape[i] = x.shape[i];
    }
    if (new_shape[i] == -1) {
      infer_idx = static_cast<int>(i);
    } else {
      known_prod *= new_shape[i];
    }
  }
  if (infer_idx >= 0 && known_prod > 0) {
    new_shape[infer_idx] = total / known_prod;
  }
  Tensor out;
  out.shape = std::move(new_shape);
  out.data = x.data;
  return out;
}

Tensor RunGemm(const Tensor& a, const Tensor& b, const Tensor* c,
               const OnnxNode& node) {
  const std::int64_t a_rows = a.shape[0];
  const std::int64_t a_cols = a.shape[1];
  const std::int64_t b_rows = b.shape[0];
  const std::int64_t b_cols = b.shape[1];

  const std::int64_t m = node.trans_a ? a_cols : a_rows;
  const std::int64_t k = node.trans_a ? a_rows : a_cols;
  const std::int64_t n = node.trans_b ? b_rows : b_cols;

  Tensor out;
  out.shape = {m, n};
  out.data.resize(static_cast<std::size_t>(m * n));

  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      float sum = 0.0F;
      for (std::int64_t p = 0; p < k; ++p) {
        const float av = node.trans_a ? a.data[p * a_cols + i] : a.data[i * a_cols + p];
        const float bv = node.trans_b ? b.data[j * b_cols + p] : b.data[p * b_cols + j];
        sum += av * bv;
      }
      float val = node.alpha * sum;
      if (c != nullptr) {
        const std::size_t ci =
            c->data.size() == static_cast<std::size_t>(n)
                ? static_cast<std::size_t>(j)
                : (c->data.size() == 1 ? 0
                                       : static_cast<std::size_t>(i * n + j));
        val += node.beta * c->data[ci];
      }
      out.data[static_cast<std::size_t>(i * n + j)] = val;
    }
  }
  return out;
}

// ============================================================================
// Image Resizing, Color Conversion, and 5-Point Similarity Warp
// ============================================================================

std::vector<float> Rgb24ToBgrAreaResize(std::span<const std::uint8_t> rgb24,
                                        int src_w, int src_h, int dst_w,
                                        int dst_h, int pad_w, int pad_h) {
  std::vector<float> nchw(static_cast<std::size_t>(3) * pad_h * pad_w, 0.0F);
  const std::size_t plane = static_cast<std::size_t>(pad_h) * pad_w;
  float* b_plane = nchw.data();
  float* g_plane = nchw.data() + plane;
  float* r_plane = nchw.data() + 2 * plane;

  if (src_w == dst_w && src_h == dst_h) {
    for (int y = 0; y < dst_h; ++y) {
      const std::uint8_t* row =
          rgb24.data() + static_cast<std::size_t>(y) * src_w * 3;
      float* bp = b_plane + static_cast<std::size_t>(y) * pad_w;
      float* gp = g_plane + static_cast<std::size_t>(y) * pad_w;
      float* rp = r_plane + static_cast<std::size_t>(y) * pad_w;
      for (int x = 0; x < dst_w; ++x) {
        rp[x] = static_cast<float>(row[x * 3 + 0]);
        gp[x] = static_cast<float>(row[x * 3 + 1]);
        bp[x] = static_cast<float>(row[x * 3 + 2]);
      }
    }
    return nchw;
  }

  // Area / box-average downsampling (or bilinear if upsampling).
  const double scale_x = static_cast<double>(src_w) / dst_w;
  const double scale_y = static_cast<double>(src_h) / dst_h;
  if (scale_x >= 1.0 && scale_y >= 1.0) {
    for (int dy = 0; dy < dst_h; ++dy) {
      const double sy0 = dy * scale_y;
      const double sy1 = (dy + 1) * scale_y;
      const int iy0 = std::max(0, static_cast<int>(std::floor(sy0)));
      const int iy1 = std::min(src_h - 1, static_cast<int>(std::floor(sy1)));
      float* bp = b_plane + static_cast<std::size_t>(dy) * pad_w;
      float* gp = g_plane + static_cast<std::size_t>(dy) * pad_w;
      float* rp = r_plane + static_cast<std::size_t>(dy) * pad_w;
      for (int dx = 0; dx < dst_w; ++dx) {
        const double sx0 = dx * scale_x;
        const double sx1 = (dx + 1) * scale_x;
        const int ix0 = std::max(0, static_cast<int>(std::floor(sx0)));
        const int ix1 = std::min(src_w - 1, static_cast<int>(std::floor(sx1)));
        double sum_r = 0.0;
        double sum_g = 0.0;
        double sum_b = 0.0;
        double sum_w = 0.0;
        for (int iy = iy0; iy <= iy1; ++iy) {
          const double wy = std::min(sy1, static_cast<double>(iy + 1)) -
                            std::max(sy0, static_cast<double>(iy));
          if (wy <= 0.0) {
            continue;
          }
          const std::uint8_t* row =
              rgb24.data() + static_cast<std::size_t>(iy) * src_w * 3;
          for (int ix = ix0; ix <= ix1; ++ix) {
            const double wx = std::min(sx1, static_cast<double>(ix + 1)) -
                              std::max(sx0, static_cast<double>(ix));
            if (wx <= 0.0) {
              continue;
            }
            const double w = wx * wy;
            sum_r += w * row[ix * 3 + 0];
            sum_g += w * row[ix * 3 + 1];
            sum_b += w * row[ix * 3 + 2];
            sum_w += w;
          }
        }
        const double inv = sum_w > 1.0e-12 ? (1.0 / sum_w) : 1.0;
        rp[dx] = static_cast<float>(sum_r * inv);
        gp[dx] = static_cast<float>(sum_g * inv);
        bp[dx] = static_cast<float>(sum_b * inv);
      }
    }
  } else {
    for (int dy = 0; dy < dst_h; ++dy) {
      const double sy = std::clamp((dy + 0.5) * scale_y - 0.5, 0.0,
                                   static_cast<double>(src_h - 1));
      const int y0 = static_cast<int>(std::floor(sy));
      const int y1 = std::min(src_h - 1, y0 + 1);
      const double fy = sy - y0;
      float* bp = b_plane + static_cast<std::size_t>(dy) * pad_w;
      float* gp = g_plane + static_cast<std::size_t>(dy) * pad_w;
      float* rp = r_plane + static_cast<std::size_t>(dy) * pad_w;
      for (int dx = 0; dx < dst_w; ++dx) {
        const double sx = std::clamp((dx + 0.5) * scale_x - 0.5, 0.0,
                                     static_cast<double>(src_w - 1));
        const int x0 = static_cast<int>(std::floor(sx));
        const int x1 = std::min(src_w - 1, x0 + 1);
        const double fx = sx - x0;
        const auto sample = [&](int ch) {
          const double v00 = rgb24[(y0 * src_w + x0) * 3 + ch];
          const double v01 = rgb24[(y0 * src_w + x1) * 3 + ch];
          const double v10 = rgb24[(y1 * src_w + x0) * 3 + ch];
          const double v11 = rgb24[(y1 * src_w + x1) * 3 + ch];
          const double top = v00 + (v01 - v00) * fx;
          const double bot = v10 + (v11 - v10) * fx;
          return static_cast<float>(top + (bot - top) * fy);
        };
        rp[dx] = sample(0);
        gp[dx] = sample(1);
        bp[dx] = sample(2);
      }
    }
  }
  return nchw;
}

std::vector<std::uint8_t> UpscaleRgb24Bilinear(
    std::span<const std::uint8_t> src, int src_w, int src_h, int dst_w,
    int dst_h) {
  std::vector<std::uint8_t> dst(static_cast<std::size_t>(dst_w) * dst_h * 3);
  const double scale_x = static_cast<double>(src_w) / dst_w;
  const double scale_y = static_cast<double>(src_h) / dst_h;
  for (int dy = 0; dy < dst_h; ++dy) {
    const double sy = std::clamp((dy + 0.5) * scale_y - 0.5, 0.0,
                                 static_cast<double>(src_h - 1));
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = std::min(src_h - 1, y0 + 1);
    const double fy = sy - y0;
    for (int dx = 0; dx < dst_w; ++dx) {
      const double sx = std::clamp((dx + 0.5) * scale_x - 0.5, 0.0,
                                   static_cast<double>(src_w - 1));
      const int x0 = static_cast<int>(std::floor(sx));
      const int x1 = std::min(src_w - 1, x0 + 1);
      const double fx = sx - x0;
      for (int ch = 0; ch < 3; ++ch) {
        const double v00 = src[(y0 * src_w + x0) * 3 + ch];
        const double v01 = src[(y0 * src_w + x1) * 3 + ch];
        const double v10 = src[(y1 * src_w + x0) * 3 + ch];
        const double v11 = src[(y1 * src_w + x1) * 3 + ch];
        const double top = v00 + (v01 - v00) * fx;
        const double bot = v10 + (v11 - v10) * fx;
        const int val = static_cast<int>(std::lround(top + (bot - top) * fy));
        dst[(dy * dst_w + dx) * 3 + ch] =
            static_cast<std::uint8_t>(std::clamp(val, 0, 255));
      }
    }
  }
  return dst;
}

// 2D similarity transform (Umeyama 4-DOF) mapping src 5 landmarks -> dst 112x112
// reference landmarks. Returns inverse affine matrix [a, b, tx; -b, a, ty]
// mapping dst(x, y) -> src(x', y').
bool EstimateInverseSimilarity5Pt(const std::array<float, 10>& src_pts,
                                    std::array<double, 6>* out_inv) {
  static constexpr std::array<std::array<double, 2>, 5> kDstPts = {{
      {38.2946, 51.6963},
      {73.5318, 51.5014},
      {56.0252, 71.7366},
      {41.5493, 92.3655},
      {70.7299, 92.2041},
  }};

  double src_mx = 0.0, src_my = 0.0;
  double dst_mx = 0.0, dst_my = 0.0;
  for (int i = 0; i < 5; ++i) {
    src_mx += src_pts[i * 2 + 0];
    src_my += src_pts[i * 2 + 1];
    dst_mx += kDstPts[i][0];
    dst_my += kDstPts[i][1];
  }
  src_mx /= 5.0;
  src_my /= 5.0;
  dst_mx /= 5.0;
  dst_my /= 5.0;

  // Solve for inverse similarity: src = s * R * (dst - dst_m) + src_m
  double num_a = 0.0;
  double num_b = 0.0;
  double den = 0.0;
  for (int i = 0; i < 5; ++i) {
    const double dx = kDstPts[i][0] - dst_mx;
    const double dy = kDstPts[i][1] - dst_my;
    const double sx = src_pts[i * 2 + 0] - src_mx;
    const double sy = src_pts[i * 2 + 1] - src_my;
    num_a += dx * sx + dy * sy;
    num_b += dx * sy - dy * sx;
    den += dx * dx + dy * dy;
  }
  if (den < 1.0e-12) {
    return false;
  }
  const double a = num_a / den;
  const double b = num_b / den;
  const double tx = src_mx - (a * dst_mx - b * dst_my);
  const double ty = src_my - (b * dst_mx + a * dst_my);
  *out_inv = {a, -b, tx, b, a, ty};
  return true;
}

std::vector<float> AlignCrop112Bgr(std::span<const std::uint8_t> rgb24,
                                    int width, int height,
                                    const std::array<double, 6>& inv_mat) {
  constexpr int kSize = 112;
  std::vector<float> nchw(3U * kSize * kSize, 0.0F);
  float* b_plane = nchw.data();
  float* g_plane = nchw.data() + kSize * kSize;
  float* r_plane = nchw.data() + 2 * kSize * kSize;

  for (int dy = 0; dy < kSize; ++dy) {
    for (int dx = 0; dx < kSize; ++dx) {
      const double sx = inv_mat[0] * dx + inv_mat[1] * dy + inv_mat[2];
      const double sy = inv_mat[3] * dx + inv_mat[4] * dy + inv_mat[5];
      if (sx < 0.0 || sy < 0.0 || sx > width - 1 || sy > height - 1) {
        continue;
      }
      const int x0 = static_cast<int>(std::floor(sx));
      const int y0 = static_cast<int>(std::floor(sy));
      const int x1 = std::min(width - 1, x0 + 1);
      const int y1 = std::min(height - 1, y0 + 1);
      const double fx = sx - x0;
      const double fy = sy - y0;
      const auto sample = [&](int ch) {
        const double v00 = rgb24[(y0 * width + x0) * 3 + ch];
        const double v01 = rgb24[(y0 * width + x1) * 3 + ch];
        const double v10 = rgb24[(y1 * width + x0) * 3 + ch];
        const double v11 = rgb24[(y1 * width + x1) * 3 + ch];
        const double top = v00 + (v01 - v00) * fx;
        const double bot = v10 + (v11 - v10) * fx;
        return static_cast<float>(top + (bot - top) * fy);
      };
      const std::size_t idx = static_cast<std::size_t>(dy) * kSize + dx;
      r_plane[idx] = sample(0);
      g_plane[idx] = sample(1);
      b_plane[idx] = sample(2);
    }
  }
  return nchw;
}

double ComputeIou(const FaceDetection& a, const FaceDetection& b) {
  const double x1 = std::max(a.x, b.x);
  const double y1 = std::max(a.y, b.y);
  const double x2 = std::min(a.x + a.w, b.x + b.w);
  const double y2 = std::min(a.y + a.h, b.y + b.h);
  const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
  if (inter <= 0.0) {
    return 0.0;
  }
  const double area_a = static_cast<double>(a.w) * a.h;
  const double area_b = static_cast<double>(b.w) * b.h;
  const double uni = area_a + area_b - inter;
  return uni > 0.0 ? (inter / uni) : 0.0;
}

std::vector<double> BidirectionalEma(const std::vector<double>& vals,
                                     double alpha) {
  const std::size_t n = vals.size();
  if (n <= 1) {
    return vals;
  }
  std::vector<double> fwd(n);
  fwd[0] = vals[0];
  for (std::size_t i = 1; i < n; ++i) {
    fwd[i] = alpha * vals[i] + (1.0 - alpha) * fwd[i - 1];
  }
  std::vector<double> bwd(n);
  bwd[n - 1] = fwd[n - 1];
  for (std::size_t i = n - 1; i > 0; --i) {
    bwd[i - 1] = alpha * fwd[i - 1] + (1.0 - alpha) * bwd[i];
  }
  return bwd;
}

double DotProduct(std::span<const float> a, std::span<const float> b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  }
  return s;
}

std::vector<FaceDetection> DetectForSheet(const OnnxGraph& detector,
                                          const core::Image& img,
                                          std::string* error) {
  std::vector<FaceDetection> faces;
  const int img_w = static_cast<int>(img.width);
  const int img_h = static_cast<int>(img.height);
  if (!DetectFacesYuNet(detector, img.pixels, img_w, img_h, 0.30F, 0.35F, 1280,
                        &faces, error)) {
    return {};
  }
  if (faces.empty()) {
    if (!DetectFacesYuNet(detector, img.pixels, img_w, img_h, 0.16F, 0.35F,
                          1280, &faces, error)) {
      return {};
    }
  }
  if (faces.empty() && std::max(img_w, img_h) < 640) {
    const double scale = 640.0 / static_cast<double>(std::max(img_w, img_h));
    const int up_w = static_cast<int>(std::llround(img_w * scale));
    const int up_h = static_cast<int>(std::llround(img_h * scale));
    const std::vector<std::uint8_t> up =
        UpscaleRgb24Bilinear(img.pixels, img_w, img_h, up_w, up_h);
    if (DetectFacesYuNet(detector, up, up_w, up_h, 0.16F, 0.35F, 1280, &faces,
                         error) &&
        !faces.empty()) {
      const float inv = static_cast<float>(1.0 / scale);
      for (FaceDetection& f : faces) {
        f.x *= inv;
        f.y *= inv;
        f.w *= inv;
        f.h *= inv;
        for (float& lm : f.landmarks) {
          lm *= inv;
        }
      }
    }
  }
  return faces;
}

}  // namespace

// ============================================================================
// Tensor / OnnxGraph Implementation
// ============================================================================

std::size_t Tensor::NumElements() const noexcept {
  if (shape.empty()) {
    return data.empty() ? 0 : 1;
  }
  std::size_t n = 1;
  for (std::int64_t d : shape) {
    n *= static_cast<std::size_t>(std::max<std::int64_t>(0, d));
  }
  return n;
}

struct OnnxGraph::Impl {
  std::string primary_input;
  std::unordered_map<std::string, OnnxTensorData> initializers;
  std::vector<OnnxNode> nodes;
};

OnnxGraph::~OnnxGraph() { delete impl_; }

OnnxGraph::OnnxGraph(OnnxGraph&& other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

OnnxGraph& OnnxGraph::operator=(OnnxGraph&& other) noexcept {
  if (this != &other) {
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

const std::string& OnnxGraph::PrimaryInputName() const noexcept {
  static const std::string kEmpty;
  return impl_ != nullptr ? impl_->primary_input : kEmpty;
}

bool OnnxGraph::LoadFromFile(const std::filesystem::path& path,
                             std::string* error) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    SetError(error, "cannot open ONNX model: " + path.string());
    return false;
  }
  const std::streamsize file_size = in.tellg();
  if (file_size <= 0) {
    SetError(error, "ONNX model file is empty: " + path.string());
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(file_size));
  if (!in.read(reinterpret_cast<char*>(bytes.data()), file_size)) {
    SetError(error, "failed reading ONNX model: " + path.string());
    return false;
  }

  std::vector<ProtoField> model_fields;
  if (!ParseProtoFields({bytes.data(), bytes.size()}, &model_fields)) {
    SetError(error, "invalid ONNX protobuf in: " + path.string());
    return false;
  }

  ByteSlice graph_slice{};
  for (const ProtoField& f : model_fields) {
    if (f.field_number == 7 && f.wire_type == 2) {
      graph_slice = f.bytes;
      break;
    }
  }
  if (graph_slice.data == nullptr) {
    SetError(error, "missing ONNX graph in: " + path.string());
    return false;
  }

  std::vector<ProtoField> graph_fields;
  if (!ParseProtoFields(graph_slice, &graph_fields)) {
    SetError(error, "invalid ONNX GraphProto in: " + path.string());
    return false;
  }

  auto next_impl = std::make_unique<Impl>();
  std::vector<std::string> graph_inputs;
  for (const ProtoField& f : graph_fields) {
    if (f.field_number == 1 && f.wire_type == 2) {
      OnnxNode node;
      if (!ParseNodeProto(f.bytes, &node)) {
        SetError(error, "failed parsing ONNX NodeProto in: " + path.string());
        return false;
      }
      next_impl->nodes.push_back(std::move(node));
    } else if (f.field_number == 5 && f.wire_type == 2) {
      std::string tname;
      OnnxTensorData tdata;
      if (!ParseTensorProto(f.bytes, &tname, &tdata)) {
        SetError(error, "failed parsing ONNX TensorProto in: " + path.string());
        return false;
      }
      if (!tname.empty()) {
        next_impl->initializers[std::move(tname)] = std::move(tdata);
      }
    } else if (f.field_number == 11 && f.wire_type == 2) {
      std::vector<ProtoField> vf;
      if (ParseProtoFields(f.bytes, &vf)) {
        for (const ProtoField& v : vf) {
          if (v.field_number == 1 && v.wire_type == 2) {
            graph_inputs.push_back(v.bytes.ToString());
            break;
          }
        }
      }
    }
  }

  for (const std::string& gi : graph_inputs) {
    if (next_impl->initializers.find(gi) == next_impl->initializers.end()) {
      next_impl->primary_input = gi;
      break;
    }
  }
  if (next_impl->primary_input.empty() && !graph_inputs.empty()) {
    next_impl->primary_input = graph_inputs.front();
  }

  delete impl_;
  impl_ = next_impl.release();
  return true;
}

bool OnnxGraph::Run(const std::vector<std::pair<std::string, Tensor>>& inputs,
                    const std::vector<std::string>& output_names,
                    std::vector<Tensor>* outputs, std::string* error) const {
  if (impl_ == nullptr) {
    SetError(error, "ONNX graph is not loaded");
    return false;
  }

  std::unordered_map<std::string, Tensor> env;
  for (const auto& [name, tensor] : inputs) {
    env[name] = tensor;
  }

  auto get_tensor = [&](const std::string& name, Tensor* out) -> bool {
    if (auto it = env.find(name); it != env.end()) {
      *out = it->second;
      return true;
    }
    if (auto it = impl_->initializers.find(name);
        it != impl_->initializers.end()) {
      out->shape = it->second.dims;
      out->data = it->second.f32;
      return true;
    }
    return false;
  };

  auto get_tensor_ptr = [&](const std::string& name,
                            Tensor* scratch) -> const Tensor* {
    if (auto it = env.find(name); it != env.end()) {
      return &it->second;
    }
    if (auto it = impl_->initializers.find(name);
        it != impl_->initializers.end()) {
      scratch->shape = it->second.dims;
      scratch->data = it->second.f32;
      return scratch;
    }
    return nullptr;
  };

  for (const OnnxNode& node : impl_->nodes) {
    const std::string& op = node.op_type;
    if (op == "Conv") {
      Tensor x_buf, w_buf, b_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      const Tensor* w = get_tensor_ptr(node.inputs[1], &w_buf);
      const Tensor* b =
          (node.inputs.size() >= 3 && !node.inputs[2].empty())
              ? get_tensor_ptr(node.inputs[2], &b_buf)
              : nullptr;
      if (x == nullptr || w == nullptr) {
        SetError(error, "Conv missing input tensor");
        return false;
      }
      env[node.outputs[0]] = RunConv2D(*x, *w, b, node);
    } else if (op == "BatchNormalization") {
      Tensor x_buf, s_buf, b_buf, m_buf, v_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      const Tensor* s = get_tensor_ptr(node.inputs[1], &s_buf);
      const Tensor* b = get_tensor_ptr(node.inputs[2], &b_buf);
      const Tensor* m = get_tensor_ptr(node.inputs[3], &m_buf);
      const Tensor* v = get_tensor_ptr(node.inputs[4], &v_buf);
      if (!x || !s || !b || !m || !v) {
        SetError(error, "BatchNormalization missing input tensor");
        return false;
      }
      env[node.outputs[0]] = RunBatchNorm(*x, *s, *b, *m, *v, node.epsilon);
    } else if (op == "Relu") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "Relu missing input");
        return false;
      }
      Tensor out;
      out.shape = x->shape;
      out.data.resize(x->data.size());
      for (std::size_t i = 0; i < x->data.size(); ++i) {
        out.data[i] = x->data[i] > 0.0F ? x->data[i] : 0.0F;
      }
      env[node.outputs[0]] = std::move(out);
    } else if (op == "PRelu") {
      Tensor x_buf, s_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      const Tensor* slope = get_tensor_ptr(node.inputs[1], &s_buf);
      if (!x || !slope) {
        SetError(error, "PRelu missing input");
        return false;
      }
      Tensor out;
      out.shape = x->shape;
      out.data.resize(x->data.size());
      if (slope->data.size() == 1) {
        const float sv = slope->data[0];
        for (std::size_t i = 0; i < x->data.size(); ++i) {
          const float v = x->data[i];
          out.data[i] = v >= 0.0F ? v : sv * v;
        }
      } else if (x->shape.size() >= 2 &&
                 slope->data.size() == static_cast<std::size_t>(x->shape[1])) {
        const int c = static_cast<int>(x->shape[1]);
        const std::size_t spatial = x->data.size() / static_cast<std::size_t>(c);
        for (int ch = 0; ch < c; ++ch) {
          const float sv = slope->data[ch];
          const float* xp = x->data.data() + static_cast<std::size_t>(ch) * spatial;
          float* yp = out.data.data() + static_cast<std::size_t>(ch) * spatial;
          for (std::size_t i = 0; i < spatial; ++i) {
            const float v = xp[i];
            yp[i] = v >= 0.0F ? v : sv * v;
          }
        }
      } else {
        for (std::size_t i = 0; i < x->data.size(); ++i) {
          const std::size_t si = BroadcastIndex(i, x->shape, slope->shape);
          const float v = x->data[i];
          out.data[i] = v >= 0.0F ? v : slope->data[si] * v;
        }
      }
      env[node.outputs[0]] = std::move(out);
    } else if (op == "Sigmoid") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "Sigmoid missing input");
        return false;
      }
      Tensor out;
      out.shape = x->shape;
      out.data.resize(x->data.size());
      for (std::size_t i = 0; i < x->data.size(); ++i) {
        out.data[i] = 1.0F / (1.0F + std::exp(-x->data[i]));
      }
      env[node.outputs[0]] = std::move(out);
    } else if (op == "MaxPool") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "MaxPool missing input");
        return false;
      }
      env[node.outputs[0]] = RunMaxPool2D(*x, node);
    } else if (op == "Resize") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x || node.inputs.size() < 3) {
        SetError(error, "Resize missing input or scales");
        return false;
      }
      auto it = impl_->initializers.find(node.inputs[2]);
      if (it == impl_->initializers.end()) {
        SetError(error, "Resize scales initializer not found");
        return false;
      }
      env[node.outputs[0]] = RunResizeNearest(*x, it->second.f32);
    } else if (op == "Add") {
      Tensor a_buf, b_buf;
      const Tensor* a = get_tensor_ptr(node.inputs[0], &a_buf);
      const Tensor* b = get_tensor_ptr(node.inputs[1], &b_buf);
      if (!a || !b) {
        SetError(error, "Add missing input");
        return false;
      }
      env[node.outputs[0]] =
          BinaryOp(*a, *b, [](float x, float y) { return x + y; });
    } else if (op == "Sub") {
      Tensor a_buf, b_buf;
      const Tensor* a = get_tensor_ptr(node.inputs[0], &a_buf);
      const Tensor* b = get_tensor_ptr(node.inputs[1], &b_buf);
      if (!a || !b) {
        SetError(error, "Sub missing input");
        return false;
      }
      env[node.outputs[0]] =
          BinaryOp(*a, *b, [](float x, float y) { return x - y; });
    } else if (op == "Mul") {
      Tensor a_buf, b_buf;
      const Tensor* a = get_tensor_ptr(node.inputs[0], &a_buf);
      const Tensor* b = get_tensor_ptr(node.inputs[1], &b_buf);
      if (!a || !b) {
        SetError(error, "Mul missing input");
        return false;
      }
      env[node.outputs[0]] =
          BinaryOp(*a, *b, [](float x, float y) { return x * y; });
    } else if (op == "Transpose") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "Transpose missing input");
        return false;
      }
      env[node.outputs[0]] = RunTranspose(*x, node.perm);
    } else if (op == "Reshape") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      auto it = impl_->initializers.find(node.inputs[1]);
      if (!x || it == impl_->initializers.end()) {
        SetError(error, "Reshape missing input or shape");
        return false;
      }
      env[node.outputs[0]] = RunReshape(*x, it->second.i64);
    } else if (op == "Flatten") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "Flatten missing input");
        return false;
      }
      const std::int64_t ax =
          node.axis < 0 ? static_cast<std::int64_t>(x->shape.size()) + node.axis
                        : node.axis;
      std::int64_t dim0 = 1;
      for (std::int64_t i = 0; i < ax; ++i) {
        dim0 *= x->shape[static_cast<std::size_t>(i)];
      }
      std::int64_t dim1 = 1;
      for (std::size_t i = static_cast<std::size_t>(ax); i < x->shape.size();
           ++i) {
        dim1 *= x->shape[i];
      }
      Tensor out;
      out.shape = {dim0, dim1};
      out.data = x->data;
      env[node.outputs[0]] = std::move(out);
    } else if (op == "Gemm") {
      Tensor a_buf, b_buf, c_buf;
      const Tensor* a = get_tensor_ptr(node.inputs[0], &a_buf);
      const Tensor* b = get_tensor_ptr(node.inputs[1], &b_buf);
      const Tensor* c =
          (node.inputs.size() >= 3 && !node.inputs[2].empty())
              ? get_tensor_ptr(node.inputs[2], &c_buf)
              : nullptr;
      if (!a || !b) {
        SetError(error, "Gemm missing input");
        return false;
      }
      env[node.outputs[0]] = RunGemm(*a, *b, c, node);
    } else if (op == "Dropout") {
      Tensor x_buf;
      const Tensor* x = get_tensor_ptr(node.inputs[0], &x_buf);
      if (!x) {
        SetError(error, "Dropout missing input");
        return false;
      }
      env[node.outputs[0]] = *x;
    } else {
      SetError(error, "unsupported ONNX op: " + op);
      return false;
    }
  }

  outputs->clear();
  outputs->reserve(output_names.size());
  for (const std::string& name : output_names) {
    Tensor out;
    if (!get_tensor(name, &out)) {
      SetError(error, "ONNX output tensor not found: " + name);
      return false;
    }
    outputs->push_back(std::move(out));
  }
  return true;
}

// ============================================================================
// YuNet & SFace Inference
// ============================================================================

std::vector<float> L2Normalize(std::span<const float> vec) {
  std::vector<float> out(vec.begin(), vec.end());
  double sum_sq = 0.0;
  for (float v : out) {
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double norm = std::sqrt(sum_sq);
  if (norm > 1.0e-8) {
    const float inv = static_cast<float>(1.0 / norm);
    for (float& v : out) {
      v *= inv;
    }
  }
  return out;
}

bool DetectFacesYuNet(const OnnxGraph& detector,
                      std::span<const std::uint8_t> rgb24, int width,
                      int height, float score_threshold, float nms_threshold,
                      int max_side, std::vector<FaceDetection>* out_faces,
                      std::string* error) {
  out_faces->clear();
  if (width <= 0 || height <= 0 ||
      rgb24.size() < static_cast<std::size_t>(width) * height * 3) {
    SetError(error, "invalid RGB24 image for YuNet detection");
    return false;
  }

  double scale = 1.0;
  int det_w = width;
  int det_h = height;
  if (std::max(width, height) > max_side) {
    scale = static_cast<double>(max_side) / std::max(width, height);
    det_w = std::max(32, static_cast<int>(std::llround(width * scale)));
    det_h = std::max(32, static_cast<int>(std::llround(height * scale)));
  }

  const int pad_w = ((det_w + 31) / 32) * 32;
  const int pad_h = ((det_h + 31) / 32) * 32;

  Tensor input;
  input.shape = {1, 3, pad_h, pad_w};
  input.data =
      Rgb24ToBgrAreaResize(rgb24, width, height, det_w, det_h, pad_w, pad_h);

  const std::vector<std::string> out_names = {
      "cls_8",  "cls_16",  "cls_32",  "obj_8",  "obj_16",  "obj_32",
      "bbox_8", "bbox_16", "bbox_32", "kps_8",  "kps_16",  "kps_32",
  };
  std::vector<Tensor> outs;
  const std::string& in_name =
      detector.PrimaryInputName().empty() ? "input" : detector.PrimaryInputName();
  if (!detector.Run({{in_name, std::move(input)}}, out_names, &outs, error)) {
    return false;
  }

  static constexpr std::array<int, 3> kStrides = {8, 16, 32};
  std::vector<FaceDetection> candidates;
  for (int s_idx = 0; s_idx < 3; ++s_idx) {
    const int stride = kStrides[s_idx];
    const int cols = pad_w / stride;
    const int rows = pad_h / stride;
    const Tensor& cls = outs[s_idx];
    const Tensor& obj = outs[3 + s_idx];
    const Tensor& bbox = outs[6 + s_idx];
    const Tensor& kps = outs[9 + s_idx];
    const int count = rows * cols;
    for (int i = 0; i < count; ++i) {
      const float c_score = std::clamp(cls.data[i], 0.0F, 1.0F);
      const float o_score = std::clamp(obj.data[i], 0.0F, 1.0F);
      const float score = std::sqrt(c_score * o_score);
      if (score < score_threshold) {
        continue;
      }
      const int row = i / cols;
      const int col = i % cols;
      const float* b = bbox.data.data() + static_cast<std::size_t>(i) * 4;
      const float cx = (col + b[0]) * stride;
      const float cy = (row + b[1]) * stride;
      const float bw = std::exp(b[2]) * stride;
      const float bh = std::exp(b[3]) * stride;

      FaceDetection det;
      det.x = cx - 0.5F * bw;
      det.y = cy - 0.5F * bh;
      det.w = bw;
      det.h = bh;
      det.score = score;
      const float* k = kps.data.data() + static_cast<std::size_t>(i) * 10;
      for (int p = 0; p < 5; ++p) {
        det.landmarks[p * 2 + 0] = (col + k[p * 2 + 0]) * stride;
        det.landmarks[p * 2 + 1] = (row + k[p * 2 + 1]) * stride;
      }
      candidates.push_back(det);
    }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const FaceDetection& a, const FaceDetection& b) {
              return a.score > b.score;
            });
  if (candidates.size() > 5000U) {
    candidates.resize(5000U);
  }

  std::vector<bool> suppressed(candidates.size(), false);
  const float inv_scale = static_cast<float>(1.0 / scale);
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (suppressed[i]) {
      continue;
    }
    FaceDetection kept = candidates[i];
    if (scale != 1.0) {
      kept.x *= inv_scale;
      kept.y *= inv_scale;
      kept.w *= inv_scale;
      kept.h *= inv_scale;
      for (float& lm : kept.landmarks) {
        lm *= inv_scale;
      }
    }
    out_faces->push_back(kept);
    for (std::size_t j = i + 1; j < candidates.size(); ++j) {
      if (!suppressed[j] &&
          ComputeIou(candidates[i], candidates[j]) > nms_threshold) {
        suppressed[j] = true;
      }
    }
  }
  return true;
}

bool ExtractFaceEmbeddingSFace(const OnnxGraph& embedder,
                               std::span<const std::uint8_t> rgb24, int width,
                               int height, const FaceDetection& face,
                               std::vector<float>* out_feat,
                               std::string* error) {
  std::array<double, 6> inv_mat{};
  if (!EstimateInverseSimilarity5Pt(face.landmarks, &inv_mat)) {
    SetError(error, "degenerate facial landmarks for SFace alignment");
    return false;
  }

  Tensor input;
  input.shape = {1, 3, 112, 112};
  input.data = AlignCrop112Bgr(rgb24, width, height, inv_mat);

  std::vector<Tensor> outs;
  const std::string& in_name =
      embedder.PrimaryInputName().empty() ? "data" : embedder.PrimaryInputName();
  if (!embedder.Run({{in_name, std::move(input)}}, {"fc1"}, &outs, error)) {
    return false;
  }
  *out_feat = L2Normalize(outs[0].data);
  return true;
}

// ============================================================================
// Tracking, Reference Assignment, Fragment Merging, and Smoothing
// ============================================================================

std::vector<AssignedTrack> AssignReferences(
    const std::vector<FaceTrackState>& tracks,
    const std::vector<std::vector<std::vector<float>>>& ref_feats) {
  if (tracks.empty() || ref_feats.empty()) {
    return {};
  }

  std::vector<int> non_empty_refs;
  for (std::size_t r = 0; r < ref_feats.size(); ++r) {
    if (!ref_feats[r].empty()) {
      non_empty_refs.push_back(static_cast<int>(r));
    }
  }

  if (non_empty_refs.empty()) {
    if (ref_feats.size() == 1U) {
      std::vector<AssignedTrack> out;
      out.reserve(tracks.size());
      for (const FaceTrackState& tr : tracks) {
        out.push_back({tr, 0, 0.25F});
      }
      return out;
    }
    return {};
  }

  const std::size_t nt = tracks.size();
  const std::size_t nr = ref_feats.size();
  std::vector<std::vector<double>> sim_mat(nt, std::vector<double>(nr, -1.0));

  for (std::size_t ti = 0; ti < nt; ++ti) {
    const FaceTrackState& tr = tracks[ti];
    std::vector<std::span<const float>> det_feats;
    for (const auto& [frame_idx, det] : tr.dets) {
      if (!det.feat.empty()) {
        det_feats.push_back(det.feat);
      }
    }
    if (det_feats.empty() && !tr.mean_feat.empty()) {
      det_feats.push_back(tr.mean_feat);
    }
    if (det_feats.empty()) {
      continue;
    }
    for (int r : non_empty_refs) {
      const auto& r_list = ref_feats[r];
      std::vector<double> frame_sims;
      frame_sims.reserve(det_feats.size());
      for (const auto& df : det_feats) {
        double best = -1.0;
        for (const auto& rf : r_list) {
          best = std::max(best, DotProduct(df, rf));
        }
        frame_sims.push_back(best);
      }
      std::sort(frame_sims.begin(), frame_sims.end(), std::greater<double>());
      const std::size_t top_k = std::max<std::size_t>(1, (frame_sims.size() + 1) / 2);
      double sum = 0.0;
      for (std::size_t k = 0; k < top_k; ++k) {
        sum += frame_sims[k];
      }
      sim_mat[ti][r] = sum / static_cast<double>(top_k);
    }
  }

  std::vector<int> chosen_ref(nt, -1);
  std::vector<double> chosen_sim(nt, -1.0);
  for (std::size_t ti = 0; ti < nt; ++ti) {
    int best_r = 0;
    double best_v = sim_mat[ti][0];
    for (std::size_t r = 1; r < nr; ++r) {
      if (sim_mat[ti][r] > best_v) {
        best_v = sim_mat[ti][r];
        best_r = static_cast<int>(r);
      }
    }
    chosen_ref[ti] = best_r;
    chosen_sim[ti] = best_v;
  }

  if (non_empty_refs.size() == 2 && nt == 2 && chosen_ref[0] == chosen_ref[1]) {
    const int r0 = non_empty_refs[0];
    const int r1 = non_empty_refs[1];
    const double opt_a = sim_mat[0][r0] + sim_mat[1][r1];
    const double opt_b = sim_mat[0][r1] + sim_mat[1][r0];
    const double greedy = chosen_sim[0] + chosen_sim[1];
    if (opt_a >= opt_b && opt_a >= greedy - 0.12 && sim_mat[0][r0] >= 0.12 &&
        sim_mat[1][r1] >= 0.12) {
      chosen_ref = {r0, r1};
      chosen_sim = {sim_mat[0][r0], sim_mat[1][r1]};
    } else if (opt_b > opt_a && opt_b >= greedy - 0.12 &&
               sim_mat[0][r1] >= 0.12 && sim_mat[1][r0] >= 0.12) {
      chosen_ref = {r1, r0};
      chosen_sim = {sim_mat[0][r1], sim_mat[1][r0]};
    }
  }

  std::vector<std::size_t> low_sim_tracks;
  for (std::size_t ti = 0; ti < nt; ++ti) {
    if (chosen_sim[ti] < 0.12) {
      low_sim_tracks.push_back(ti);
    }
  }
  if (!low_sim_tracks.empty() && non_empty_refs.size() > 1) {
    std::vector<int> unused_refs;
    for (int r : non_empty_refs) {
      bool used = false;
      for (std::size_t ti = 0; ti < nt; ++ti) {
        if (chosen_sim[ti] >= 0.12 && chosen_ref[ti] == r) {
          used = true;
          break;
        }
      }
      if (!used) {
        unused_refs.push_back(r);
      }
    }
    for (std::size_t ti : low_sim_tracks) {
      if (!unused_refs.empty()) {
        auto best_it = std::max_element(
            unused_refs.begin(), unused_refs.end(),
            [&](int a, int b) { return sim_mat[ti][a] < sim_mat[ti][b]; });
        chosen_ref[ti] = *best_it;
        chosen_sim[ti] = sim_mat[ti][*best_it];
        unused_refs.erase(best_it);
      }
    }
  }

  std::vector<AssignedTrack> out;
  out.reserve(nt);
  for (std::size_t ti = 0; ti < nt; ++ti) {
    const int ref_idx =
        chosen_ref[ti] >= 0 ? chosen_ref[ti] : non_empty_refs[0];
    const float sim_score = static_cast<float>(std::max(0.0, chosen_sim[ti]));
    out.push_back({tracks[ti], ref_idx, sim_score});
  }
  return out;
}

std::vector<AssignedTrack> MergeAndCapAssignedTracks(
    const std::vector<AssignedTrack>& assigned, int expected_refs,
    int frame_count) {
  if (assigned.empty()) {
    return {};
  }

  std::map<int, std::vector<std::pair<FaceTrackState, float>>> by_ref;
  for (const AssignedTrack& item : assigned) {
    by_ref[item.ref_index].emplace_back(item.track, item.score);
  }

  std::vector<AssignedTrack> merged_all;
  const int min_keep_span =
      std::max(4, static_cast<int>(std::llround(0.05 * std::max(1, frame_count))));

  for (const auto& [ref_idx, entries] : by_ref) {
    bool strong_exists = false;
    for (const auto& [tr, sc] : entries) {
      if (tr.dets.size() >= 6U || sc >= 0.20F) {
        strong_exists = true;
        break;
      }
    }

    std::vector<std::pair<FaceTrackState, float>> filtered;
    for (const auto& [tr, score] : entries) {
      if (tr.dets.empty()) {
        continue;
      }
      const int start_f = tr.dets.begin()->first;
      const int end_f = tr.dets.rbegin()->first;
      const int span = end_f - start_f + 1;
      if (strong_exists && entries.size() > 1U) {
        if ((score < 0.16F && tr.dets.size() < 8U) ||
            (span < min_keep_span && tr.dets.size() < 6U)) {
          continue;
        }
      }
      filtered.emplace_back(tr, score);
    }
    if (filtered.empty()) {
      filtered = entries;
    }

    std::sort(filtered.begin(), filtered.end(),
              [](const auto& a, const auto& b) {
                return a.first.dets.begin()->first < b.first.dets.begin()->first;
              });

    std::vector<std::pair<FaceTrackState, float>> merged_ref;
    for (const auto& [tr, score] : filtered) {
      const int cur_start = tr.dets.begin()->first;
      const TrackedDet& cd = tr.dets.begin()->second;
      int best_idx = -1;
      double best_dist = 2.51;
      for (std::size_t mi = 0; mi < merged_ref.size(); ++mi) {
        const auto& cand_tr = merged_ref[mi].first;
        const int prev_end = cand_tr.dets.rbegin()->first;
        const int gap = cur_start - prev_end;
        if (gap > 0 && gap <= 28) {
          const TrackedDet& pd = cand_tr.dets.rbegin()->second;
          const double denom = std::max({32.0, pd.size, cd.size});
          const double dist = std::hypot(cd.cx - pd.cx, cd.cy - pd.cy) / denom;
          if (dist < best_dist) {
            best_dist = dist;
            best_idx = static_cast<int>(mi);
          }
        }
      }
      if (best_idx >= 0) {
        auto& prev_tr = merged_ref[best_idx].first;
        float& prev_score = merged_ref[best_idx].second;
        const double n_prev = static_cast<double>(prev_tr.dets.size());
        const double n_cur = static_cast<double>(tr.dets.size());
        for (const auto& [f, d] : tr.dets) {
          prev_tr.dets[f] = d;
        }
        prev_score = static_cast<float>(
            (prev_score * n_prev + score * n_cur) / std::max(1.0, n_prev + n_cur));
      } else {
        merged_ref.emplace_back(tr, score);
      }
    }

    for (auto& [tr, score] : merged_ref) {
      merged_all.push_back({std::move(tr), ref_idx, score});
    }
  }

  if (merged_all.empty()) {
    merged_all = assigned;
  }

  struct ScoredEntry {
    double weight{0.0};
    AssignedTrack assigned;
    int start_f{0};
    int end_f{0};
    double mean_cx{0.0};
    double mean_cy{0.0};
    double mean_sz{0.0};
  };

  std::vector<ScoredEntry> scored;
  scored.reserve(merged_all.size());
  for (auto& item : merged_all) {
    if (item.track.dets.empty()) {
      continue;
    }
    const int n_keys = static_cast<int>(item.track.dets.size());
    const int start_f = item.track.dets.begin()->first;
    const int end_f = item.track.dets.rbegin()->first;
    double sum_det = 0.0, sum_cx = 0.0, sum_cy = 0.0, sum_sz = 0.0;
    for (const auto& [f, d] : item.track.dets) {
      sum_det += d.score;
      sum_cx += d.cx;
      sum_cy += d.cy;
      sum_sz += d.size;
    }
    const double mean_det = sum_det / n_keys;
    const double mean_cx = sum_cx / n_keys;
    const double mean_cy = sum_cy / n_keys;
    const double mean_sz = sum_sz / n_keys;
    const double weight = static_cast<double>(n_keys) *
                          std::max(0.05, mean_det) *
                          std::max(0.15, static_cast<double>(item.score));
    scored.push_back(
        {weight, std::move(item), start_f, end_f, mean_cx, mean_cy, mean_sz});
  }

  std::sort(scored.begin(), scored.end(),
            [](const ScoredEntry& a, const ScoredEntry& b) {
              return a.weight > b.weight;
            });

  const std::size_t max_tracks =
      static_cast<std::size_t>(std::max(expected_refs * 2, 4));
  std::vector<ScoredEntry> selected;
  for (auto& entry : scored) {
    bool duplicate = false;
    for (const ScoredEntry& kept : selected) {
      if (kept.assigned.ref_index != entry.assigned.ref_index) {
        continue;
      }
      const int ov =
          std::min(entry.end_f, kept.end_f) - std::max(entry.start_f, kept.start_f) + 1;
      const int min_len = std::max(
          1, std::min(entry.end_f - entry.start_f + 1,
                      kept.end_f - kept.start_f + 1));
      if (ov > 0.40 * min_len) {
        const double dist =
            std::hypot(entry.mean_cx - kept.mean_cx, entry.mean_cy - kept.mean_cy) /
            std::max({32.0, entry.mean_sz, kept.mean_sz});
        if (dist <= 1.8) {
          duplicate = true;
          break;
        }
      }
    }
    if (duplicate) {
      continue;
    }
    selected.push_back(std::move(entry));
    if (selected.size() >= max_tracks) {
      break;
    }
  }

  std::vector<AssignedTrack> out;
  out.reserve(selected.size());
  for (auto& s : selected) {
    out.push_back(std::move(s.assigned));
  }
  return out;
}

void SmoothTrackBoxes(const FaceTrackState& track, int width, int height,
                      int* out_start_frame, int* out_end_frame,
                      std::vector<FaceCropBox>* out_boxes) {
  out_boxes->clear();
  if (track.dets.empty()) {
    *out_start_frame = 0;
    *out_end_frame = -1;
    return;
  }

  const int start_f = track.dets.begin()->first;
  const int end_f = track.dets.rbegin()->first;
  const int span = end_f - start_f + 1;

  std::vector<int> frames_sorted;
  std::vector<double> known_cx, known_cy, known_side;
  frames_sorted.reserve(track.dets.size());
  known_cx.reserve(track.dets.size());
  known_cy.reserve(track.dets.size());
  known_side.reserve(track.dets.size());
  for (const auto& [f, d] : track.dets) {
    frames_sorted.push_back(f);
    known_cx.push_back(d.cx);
    known_cy.push_back(d.cy + 0.04 * d.h);
    known_side.push_back(d.size * 1.65);
  }

  auto interp = [&](const std::vector<double>& y) {
    std::vector<double> grid(static_cast<std::size_t>(span));
    std::size_t k = 0;
    for (int i = 0; i < span; ++i) {
      const int t = start_f + i;
      while (k + 1 < frames_sorted.size() && frames_sorted[k + 1] < t) {
        ++k;
      }
      if (t <= frames_sorted[k] || k + 1 >= frames_sorted.size()) {
        grid[i] = y[k];
      } else {
        const double alpha =
            static_cast<double>(t - frames_sorted[k]) /
            static_cast<double>(frames_sorted[k + 1] - frames_sorted[k]);
        grid[i] = y[k] + (y[k + 1] - y[k]) * alpha;
      }
    }
    return grid;
  };

  const std::vector<double> cx_s = BidirectionalEma(interp(known_cx), 0.25);
  const std::vector<double> cy_s = BidirectionalEma(interp(known_cy), 0.25);
  const std::vector<double> side_s = BidirectionalEma(interp(known_side), 0.20);

  const int max_side = std::min(width, height);
  const int min_side = std::min(max_side, 96);
  out_boxes->reserve(static_cast<std::size_t>(span));

  for (int i = 0; i < span; ++i) {
    int side = std::max(
        min_side, std::min(max_side, static_cast<int>(std::ceil(side_s[i]))));
    if ((side % 2) != 0 && side + 1 <= max_side) {
      ++side;
    }
    int x0 = static_cast<int>(std::llround(cx_s[i] - 0.5 * side));
    int y0 = static_cast<int>(std::llround(cy_s[i] - 0.5 * side));
    x0 = std::max(0, std::min(width - side, x0));
    y0 = std::max(0, std::min(height - side, y0));
    out_boxes->push_back(FaceCropBox{.x = x0, .y = y0, .size = side});
  }
  *out_start_frame = start_f;
  *out_end_frame = end_f;
}

bool DetectAndTrackFacesNative(
    const std::filesystem::path& detector_onnx,
    const std::filesystem::path& embedder_onnx,
    std::span<const core::Image> ref_images, int frame_count, int width,
    int height, std::span<const std::uint8_t> rgb24,
    std::vector<FaceTrack>* out_tracks,
    std::vector<std::optional<FaceCropBox>>* out_ref_boxes,
    std::string* error) {
  out_tracks->clear();
  if (out_ref_boxes != nullptr) {
    out_ref_boxes->assign(ref_images.size(), std::nullopt);
  }

  OnnxGraph detector;
  if (!detector.LoadFromFile(detector_onnx, error)) {
    return false;
  }
  OnnxGraph embedder;
  if (!embedder.LoadFromFile(embedder_onnx, error)) {
    return false;
  }

  // 1. Reference face embeddings & crop boxes
  std::vector<std::vector<std::vector<float>>> ref_feats(ref_images.size());
  for (std::size_t i = 0; i < ref_images.size(); ++i) {
    const core::Image& img = ref_images[i];
    const int img_w = static_cast<int>(img.width);
    const int img_h = static_cast<int>(img.height);
    if (img_w <= 0 || img_h <= 0 || img.pixels.empty()) {
      continue;
    }
    const std::vector<FaceDetection> faces = DetectForSheet(detector, img, error);
    float best_score = -1.0F;
    std::optional<FaceCropBox> best_box;
    for (const FaceDetection& f : faces) {
      std::vector<float> feat;
      std::string ignored;
      if (ExtractFaceEmbeddingSFace(embedder, img.pixels, img_w, img_h, f,
                                    &feat, &ignored)) {
        ref_feats[i].push_back(std::move(feat));
      }
      if (f.score > best_score && f.w >= 8.0F && f.h >= 8.0F &&
          std::min(img_w, img_h) >= 16) {
        int side = std::min(
            std::min(img_w, img_h),
            std::max(16, static_cast<int>(
                             std::llround(std::max(f.w, f.h) * 2.0F))));
        if ((side % 2) != 0 && side + 1 <= std::min(img_w, img_h)) {
          ++side;
        }
        const double cx = f.x + 0.5 * f.w;
        const double cy = f.y + 0.45 * f.h;
        const int x0 = std::max(
            0, std::min(img_w - side,
                        static_cast<int>(std::llround(cx - 0.5 * side))));
        const int y0 = std::max(
            0, std::min(img_h - side,
                        static_cast<int>(std::llround(cy - 0.5 * side))));
        best_box = FaceCropBox{.x = x0, .y = y0, .size = side};
        best_score = f.score;
      }
    }
    if (out_ref_boxes != nullptr) {
      (*out_ref_boxes)[i] = best_box;
    }
  }

  // 2. Build tracks across video frames (stride 2 + last frame)
  std::vector<FaceTrackState> tracks;
  const std::size_t frame_bytes = static_cast<std::size_t>(width) * height * 3;
  constexpr int kFrameStride = 2;
  const int expected_refs = std::max(1, static_cast<int>(ref_images.size()));

  for (int t = 0; t < frame_count; ++t) {
    if (t != 0 && t != frame_count - 1 && (t % kFrameStride) != 0) {
      continue;
    }
    const std::size_t offset = static_cast<std::size_t>(t) * frame_bytes;
    if (offset + frame_bytes > rgb24.size()) {
      break;
    }
    const std::span<const std::uint8_t> frame_rgb =
        rgb24.subspan(offset, frame_bytes);

    std::vector<FaceDetection> primary_faces;
    if (!DetectFacesYuNet(detector, frame_rgb, width, height, 0.24F, 0.35F,
                          1024, &primary_faces, error)) {
      return false;
    }

    int recent_tracks = 0;
    for (const FaceTrackState& tr : tracks) {
      if (t - tr.last_frame > 0 && t - tr.last_frame <= 24) {
        ++recent_tracks;
      }
    }
    const bool need_extend =
        recent_tracks > static_cast<int>(primary_faces.size());
    const bool need_cold_start = tracks.empty() && primary_faces.empty();

    struct RawDet {
      FaceDetection face;
      double cx{0.0};
      double cy{0.0};
      double size{0.0};
      std::vector<float> feat;
      bool is_fallback{false};
    };

    std::vector<RawDet> dets;
    auto append_det = [&](const FaceDetection& f, bool is_fb) {
      if (f.w < 12.0F || f.h < 12.0F) {
        return;
      }
      RawDet d;
      d.face = f;
      d.cx = f.x + 0.5 * f.w;
      d.cy = f.y + 0.5 * f.h;
      d.size = std::max(f.w, f.h);
      d.is_fallback = is_fb;
      dets.push_back(std::move(d));
    };

    for (const FaceDetection& f : primary_faces) {
      append_det(f, false);
    }

    if (need_extend || need_cold_start) {
      std::vector<FaceDetection> fb_faces;
      if (!DetectFacesYuNet(detector, frame_rgb, width, height, 0.14F, 0.35F,
                            1024, &fb_faces, error)) {
        return false;
      }
      for (const FaceDetection& fb : fb_faces) {
        const double fcx = fb.x + 0.5 * fb.w;
        const double fcy = fb.y + 0.5 * fb.h;
        const double fsize = std::max(fb.w, fb.h);
        bool overlaps = false;
        for (const FaceDetection& p : primary_faces) {
          const double pcx = p.x + 0.5 * p.w;
          const double pcy = p.y + 0.5 * p.h;
          const double psize = std::max(p.w, p.h);
          if (std::hypot(fcx - pcx, fcy - pcy) <
              0.55 * std::max({8.0, fsize, psize})) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) {
          append_det(fb, true);
        }
      }
    }

    if (dets.empty()) {
      continue;
    }

    std::vector<bool> used_tracks(tracks.size(), false);
    std::vector<bool> used_dets(dets.size(), false);

    // Fast unambiguous spatial pass
    std::vector<std::size_t> active_tracks;
    for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
      const int gap = t - tracks[ti].last_frame;
      if (gap > 0 && gap <= 12) {
        active_tracks.push_back(ti);
      }
    }

    for (std::size_t tr_idx : active_tracks) {
      FaceTrackState& tr = tracks[tr_idx];
      std::vector<std::pair<double, std::size_t>> nearby_dets;
      for (std::size_t di = 0; di < dets.size(); ++di) {
        if (used_dets[di]) {
          continue;
        }
        const double denom = std::max({32.0, tr.last_size, dets[di].size});
        const double dist =
            std::hypot(dets[di].cx - tr.last_cx, dets[di].cy - tr.last_cy) /
            denom;
        if (dist < 1.2) {
          nearby_dets.emplace_back(dist, di);
        }
      }
      if (nearby_dets.size() != 1U || nearby_dets[0].first >= 0.55) {
        continue;
      }
      const std::size_t best_di = nearby_dets[0].second;
      const RawDet& best_det = dets[best_di];
      int competing = 0;
      for (std::size_t other_idx : active_tracks) {
        if (other_idx == tr_idx) {
          continue;
        }
        const FaceTrackState& otr = tracks[other_idx];
        const double denom = std::max({32.0, otr.last_size, best_det.size});
        const double odist =
            std::hypot(best_det.cx - otr.last_cx, best_det.cy - otr.last_cy) /
            denom;
        if (odist < 1.2) {
          ++competing;
        }
      }
      if (competing > 0) {
        continue;
      }

      std::vector<float> feat;
      if ((t - tr.last_embed_frame) >= 6 || tr.embed_count < 3) {
        std::string ignored;
        if (ExtractFaceEmbeddingSFace(embedder, frame_rgb, width, height,
                                      best_det.face, &feat, &ignored)) {
          if (tr.feat_sum.size() != feat.size()) {
            tr.feat_sum = feat;
          } else {
            for (std::size_t k = 0; k < feat.size(); ++k) {
              tr.feat_sum[k] += feat[k];
            }
          }
          tr.mean_feat = L2Normalize(tr.feat_sum);
          tr.last_embed_frame = t;
          ++tr.embed_count;
        }
      }

      used_tracks[tr_idx] = true;
      used_dets[best_di] = true;
      tr.dets[t] = TrackedDet{
          .cx = best_det.cx,
          .cy = best_det.cy,
          .w = best_det.face.w,
          .h = best_det.face.h,
          .size = best_det.size,
          .score = best_det.face.score,
          .feat = std::move(feat),
      };
      tr.last_frame = t;
      tr.last_cx = best_det.cx;
      tr.last_cy = best_det.cy;
      tr.last_size = best_det.size;
    }

    // Extract SFace embeddings only for remaining unmatched/ambiguous dets
    std::vector<std::size_t> remaining_dets;
    for (std::size_t di = 0; di < dets.size(); ++di) {
      if (used_dets[di]) {
        continue;
      }
      std::string ignored;
      if (ExtractFaceEmbeddingSFace(embedder, frame_rgb, width, height,
                                    dets[di].face, &dets[di].feat, &ignored)) {
        remaining_dets.push_back(di);
      }
    }

    struct Cand {
      double cost{0.0};
      std::size_t tr_idx{0};
      std::size_t det_idx{0};
    };
    std::vector<Cand> candidates;
    for (std::size_t ti = 0; ti < tracks.size(); ++ti) {
      if (used_tracks[ti]) {
        continue;
      }
      const int gap = t - tracks[ti].last_frame;
      if (gap <= 0 || gap > 24) {
        continue;
      }
      for (std::size_t di : remaining_dets) {
        const RawDet& det = dets[di];
        const double denom = std::max({32.0, tracks[ti].last_size, det.size});
        const double dist =
            std::hypot(det.cx - tracks[ti].last_cx, det.cy - tracks[ti].last_cy) /
            denom;
        if (dist > 2.2) {
          continue;
        }
        const double sim = DotProduct(det.feat, tracks[ti].mean_feat);
        if (sim < 0.16 && dist > 0.70) {
          continue;
        }
        const double cost = dist - 0.8 * sim + 0.015 * gap;
        candidates.push_back({cost, ti, di});
      }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Cand& a, const Cand& b) { return a.cost < b.cost; });
    for (const Cand& c : candidates) {
      if (used_tracks[c.tr_idx] || used_dets[c.det_idx]) {
        continue;
      }
      used_tracks[c.tr_idx] = true;
      used_dets[c.det_idx] = true;
      FaceTrackState& tr = tracks[c.tr_idx];
      const RawDet& det = dets[c.det_idx];
      tr.dets[t] = TrackedDet{
          .cx = det.cx,
          .cy = det.cy,
          .w = det.face.w,
          .h = det.face.h,
          .size = det.size,
          .score = det.face.score,
          .feat = det.feat,
      };
      tr.last_frame = t;
      tr.last_cx = det.cx;
      tr.last_cy = det.cy;
      tr.last_size = det.size;
      if (tr.feat_sum.size() != det.feat.size()) {
        tr.feat_sum = det.feat;
      } else {
        for (std::size_t k = 0; k < det.feat.size(); ++k) {
          tr.feat_sum[k] += det.feat[k];
        }
      }
      tr.mean_feat = L2Normalize(tr.feat_sum);
      tr.last_embed_frame = t;
      ++tr.embed_count;
    }

    bool has_primary_track = false;
    for (const FaceTrackState& tr : tracks) {
      if (!tr.from_fallback) {
        has_primary_track = true;
        break;
      }
    }
    for (std::size_t di : remaining_dets) {
      if (used_dets[di]) {
        continue;
      }
      const RawDet& det = dets[di];
      if (det.is_fallback &&
          (has_primary_track ||
           static_cast<int>(tracks.size()) >= expected_refs)) {
        continue;
      }
      FaceTrackState tr;
      tr.dets[t] = TrackedDet{
          .cx = det.cx,
          .cy = det.cy,
          .w = det.face.w,
          .h = det.face.h,
          .size = det.size,
          .score = det.face.score,
          .feat = det.feat,
      };
      tr.last_frame = t;
      tr.last_cx = det.cx;
      tr.last_cy = det.cy;
      tr.last_size = det.size;
      tr.feat_sum = det.feat;
      tr.mean_feat = det.feat;
      tr.last_embed_frame = t;
      tr.embed_count = 1;
      tr.from_fallback = det.is_fallback;
      tracks.push_back(std::move(tr));
      if (!det.is_fallback) {
        has_primary_track = true;
      }
    }
  }

  const int sampled_frames =
      std::max(1, (frame_count + kFrameStride - 1) / kFrameStride);
  const std::size_t min_dets = static_cast<std::size_t>(
      std::min(sampled_frames, std::max(3, std::min(10, sampled_frames / 8))));
  std::vector<FaceTrackState> kept;
  for (auto& tr : tracks) {
    if (tr.dets.size() >= min_dets) {
      kept.push_back(std::move(tr));
    }
  }
  if (kept.empty() && !tracks.empty()) {
    const std::size_t fallback_min =
        static_cast<std::size_t>(std::min(3, sampled_frames));
    for (auto& tr : tracks) {
      if (tr.dets.size() >= fallback_min) {
        kept.push_back(std::move(tr));
      }
    }
  }

  std::vector<AssignedTrack> assigned = AssignReferences(kept, ref_feats);
  assigned = MergeAndCapAssignedTracks(
      assigned, static_cast<int>(ref_images.size()), frame_count);

  out_tracks->reserve(assigned.size());
  for (const AssignedTrack& item : assigned) {
    FaceTrack ft;
    ft.ref_index = item.ref_index;
    ft.score = item.score;
    SmoothTrackBoxes(item.track, width, height, &ft.start_frame, &ft.end_frame,
                     &ft.boxes);
    if (!ft.boxes.empty() && ft.ref_index >= 0 &&
        static_cast<std::size_t>(ft.ref_index) < ref_images.size() &&
        ft.start_frame >= 0 && ft.end_frame < frame_count &&
        ft.end_frame >= ft.start_frame) {
      out_tracks->push_back(std::move(ft));
    }
  }
  return true;
}

}  // namespace gufo::minimax_h3::face_track
