#pragma once

#include "codec.hpp"
#include <array>
#include <string>
#include <string_view>

namespace inference::text {

enum class Format { raw, single_user };

inline constexpr std::array<std::string_view,22> controls{
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
    "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>"
};

inline void reject_controls(std::string_view input) {
    for (auto control : controls)
        if (input.find(control) != input.npos) throw std::invalid_argument("reserved prompt token");
}

struct Prompt {
    std::string rendered;
    std::vector<uint32_t> ids;
};

// The caller assembles the complete input before validation. No downloaded code
// or template is evaluated. Keep original bytes for the explicit chat rendering.
inline Prompt prepare(const Codec& codec, std::string_view user, Format format) {
    if (format != Format::raw && format != Format::single_user)
        throw std::invalid_argument("unknown input format");
    if (format == Format::raw && user.empty()) throw std::invalid_argument("empty prompt");
    reject_controls(user);
    reject_controls(codec.normalize(user));
    auto ids = codec.encode(user);
    for (auto id : ids)
        if (id > 151642) throw std::invalid_argument("user text encoded a control");
    if (format == Format::raw) return {std::string(user),std::move(ids)};

    std::string prompt = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
                         "You are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
    prompt.append(user);
    prompt += "<|im_end|>\n<|im_start|>assistant\n";
    auto rendered = codec.encode(prompt);
    return {std::move(prompt), std::move(rendered)};
}

} // namespace inference::text
