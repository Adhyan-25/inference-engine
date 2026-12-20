#pragma once

#include "source.hpp"
#include <algorithm>
#include <charconv>
#include <map>

namespace inference::safetensors::detail {

// Strict JSON subset of the pinned checkpoint. No escaped keys, optional
// attributes, arbitrary nesting or coercion of non-integer values.
class Header {
    std::string_view text_;
public:
    explicit Header(std::string_view text) : text_(text) {
        if (text.empty() || text.size() > header_limit || text.front() != '{')
            throw std::invalid_argument("invalid safetensors header");
    }
    void expect(std::string_view token) {
        if (!text_.starts_with(token)) throw std::invalid_argument("unexpected header field");
        text_.remove_prefix(token.size());
    }
    std::string_view key() {
        expect("\"");
        const auto end = text_.find('"');
        if (end == text_.npos) throw std::invalid_argument("unterminated key");
        auto name = text_.substr(0, end);
        text_.remove_prefix(end + 1);
        return name;
    }
    std::size_t number() {
        std::size_t n{};
        auto [next, ec] = std::from_chars(text_.data(), text_.data() + text_.size(), n);
        if (ec == std::errc::result_out_of_range) throw std::overflow_error("integer too large");
        if (ec != std::errc{} || (text_.front() == '0' && next != text_.data() + 1))
            throw std::invalid_argument("invalid integer");
        text_.remove_prefix(next - text_.data());
        return n;
    }
    void finish() {
        expect("}");
        if (text_.find_first_not_of(' ') != text_.npos) throw std::invalid_argument("extra fields");
    }
};

inline auto roles() {
    std::map<std::string, tensor::Shape, std::less<>> shapes;
    shapes["model.embed_tokens.weight"] = {151936, 896};
    shapes["model.norm.weight"] = {896};
    for (int i = 0; i < 24; ++i) {
        const auto prefix = "model.layers." + std::to_string(i) + ".";
        shapes[prefix + "input_layernorm.weight"] = {896};
        shapes[prefix + "post_attention_layernorm.weight"] = {896};
        shapes[prefix + "mlp.down_proj.weight"] = {896, 4864};
        shapes[prefix + "mlp.gate_proj.weight"] = {4864, 896};
        shapes[prefix + "mlp.up_proj.weight"] = {4864, 896};
        shapes[prefix + "self_attn.o_proj.weight"] = {896, 896};
        for (const auto projection : {"q", "k", "v"}) {
            const auto name = prefix + "self_attn." + projection + "_proj.";
            const std::size_t rows = projection[0] == 'q' ? 896 : 128;
            shapes[name + "weight"] = {rows, 896};
            shapes[name + "bias"] = {rows};
        }
    }
    return shapes;
}

inline std::vector<Tensor> directory(std::string_view text, std::size_t payload_bytes) {
    Header header(text);
    header.expect(R"({"__metadata__":{"format":"pt"})");
    auto remaining = roles();
    std::vector<Tensor> tensors;
    tensors.reserve(remaining.size());
    while (!remaining.empty()) {
        header.expect(",");
        auto role = remaining.find(header.key());
        if (role == remaining.end()) throw std::invalid_argument("duplicate or unknown tensor");
        header.expect(R"(:{"dtype":"BF16","shape":[)");
        const auto& shape = role->second;
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            if (axis) header.expect(",");
            if (header.number() != shape[axis]) throw std::invalid_argument("wrong tensor shape");
        }
        header.expect(R"(],"data_offsets":[)");
        const auto start = header.number();
        header.expect(",");
        const auto end = header.number();
        header.expect("]}");
        tensor::Layout layout{tensor::Type::bf16, shape, {2}, start};
        if (shape.size() == 2) layout.byte_strides = {checked::multiply(shape[1], 2), 2};
        if (layout.end() != end || end > payload_bytes)
            throw std::invalid_argument("invalid tensor byte extent");
        tensors.push_back({role->first, std::move(layout)});
        remaining.erase(role);
    }
    header.finish();
    std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
        return a.layout.origin < b.layout.origin;
    });
    std::size_t cursor = 0;
    for (const auto& tensor : tensors) {
        if (tensor.layout.origin != cursor) throw std::invalid_argument("gap or overlap");
        cursor = tensor.layout.end();
    }
    if (cursor != payload_bytes || cursor != value_count * 2 || tensors.size() != 290)
        throw std::invalid_argument("wrong checkpoint size");
    return tensors;
}

} // namespace inference::safetensors::detail
