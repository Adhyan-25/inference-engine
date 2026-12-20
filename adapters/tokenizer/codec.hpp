#pragma once

#include "bridge.h"
#include "core/tensor/checked.hpp"
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace inference::text {

class Codec {
    ie_tok* handle_ = nullptr;

    static void check(int32_t status) {
        if (status == IE_TOK_INVALID) throw std::invalid_argument("invalid tokenizer input");
        if (status != IE_TOK_OK)
            throw std::runtime_error("tokenizer failure " + std::to_string(status));
    }

    static const uint8_t* bytes(std::string_view text) {
        return reinterpret_cast<const uint8_t*>(text.data());
    }

    template<class Out, class Operation>
    static Out collect(Operation call) {
        uint64_t needed = 0;
        const auto status = call(nullptr, 0, &needed);
        if (status != IE_TOK_SHORT) {
            check(status);
            return {};
        }
        Out out;
        out.resize(checked::narrow<std::size_t>(needed));
        uint64_t used = 0;
        check(call(out.data(), needed, &used));
        if (used != needed) throw std::runtime_error("inconsistent tokenizer size");
        return out;
    }

public:
    explicit Codec(std::string_view json) {
        check(ie_tok_open(IE_TOK_ABI, bytes(json), json.size(), &handle_));
    }
    Codec(const Codec&) = delete;
    Codec& operator=(const Codec&) = delete;
    ~Codec() { ie_tok_close(&handle_); }

    std::vector<uint32_t> encode(std::string_view text) const {
        return collect<std::vector<uint32_t>>([&](uint32_t* out, uint64_t cap, uint64_t* used){
            return ie_tok_encode(handle_, bytes(text), text.size(), out, cap, used);
        });
    }
    std::string decode(std::span<const uint32_t> ids) const {
        return collect<std::string>([&](char* out, uint64_t cap, uint64_t* used){
            return ie_tok_decode(handle_, ids.data(), ids.size(),
                                 reinterpret_cast<uint8_t*>(out), cap, used);
        });
    }
    std::string normalize(std::string_view text) const {
        return collect<std::string>([&](char* out, uint64_t cap, uint64_t* used){
            return ie_tok_normalize(handle_, bytes(text), text.size(),
                                    reinterpret_cast<uint8_t*>(out), cap, used);
        });
    }
};

} // namespace inference::text
