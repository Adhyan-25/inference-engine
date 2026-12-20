#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace inference::text {

// The pinned ByteLevel decoder replaces incomplete scalars when asked to decode
// an ID in isolation. Recover the original bytes first, then stream through Utf8.
// Accept only the already digest-verified JSON serialization of this vocabulary.
class ByteVocab {
    std::string bytes_;
    std::vector<std::uint32_t> offsets_;

    static auto inverse() {
        std::array<unsigned,324> map;
        map.fill(256);
        unsigned extra = 256;
        for (unsigned i = 0; i < 256; ++i) {
            const bool literal = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            map[literal ? i : extra++] = i;
        }
        return map;
    }

public:
    explicit ByteVocab(std::string_view json) {
        constexpr auto marker = std::string_view{"\"vocab\": {\n"};
        auto start = json.find(marker);
        if (start == json.npos) throw std::invalid_argument("missing ByteLevel vocabulary");
        json.remove_prefix(start+marker.size());
        const auto table = inverse();
        bytes_.reserve(2u << 20);
        offsets_.reserve(151644);
        auto take = [&] {
            if (json.empty()) throw std::invalid_argument("truncated vocabulary");
            auto c = static_cast<unsigned char>(json.front());
            json.remove_prefix(1);
            return c;
        };
        auto consume = [&](std::string_view expected) {
            if (!json.starts_with(expected)) throw std::invalid_argument("unexpected vocabulary format");
            json.remove_prefix(expected.size());
        };
        for (unsigned id = 0; id < 151643; ++id) {
            offsets_.push_back(static_cast<std::uint32_t>(bytes_.size()));
            consume("      \"");
            for (unsigned c = take(); c != '"'; c = take()) {
                if (c == '\\') {
                    c = take();
                    if (c != '\\' && c != '"') throw std::invalid_argument("unexpected token escape");
                } else if (c > 127) {
                    unsigned b = take();
                    if (c < 194 || c > 197 || b < 128 || b > 191)
                        throw std::invalid_argument("invalid ByteLevel character");
                    c = (c & 31)*64 + (b & 63);
                }
                if (c >= table.size() || table[c] > 255 || bytes_.size()-offsets_.back() >= 128)
                    throw std::invalid_argument("invalid token byte");
                bytes_.push_back(static_cast<char>(table[c]));
            }
            consume(": ");
            unsigned actual;
            const auto [end,error] = std::from_chars(json.data(),json.data()+json.size(),actual);
            if (error != std::errc{} || actual != id || offsets_.back() == bytes_.size())
                throw std::invalid_argument("invalid token index");
            json.remove_prefix(end-json.data());
            consume(id == 151642 ? "\n    }" : ",\n");
        }
        offsets_.push_back(static_cast<std::uint32_t>(bytes_.size()));
    }

    std::string_view token(std::uint32_t id) const {
        if (id >= 151643) throw std::out_of_range("invalid byte token");
        return std::string_view(bytes_).substr(offsets_[id],offsets_[id+1]-offsets_[id]);
    }
};

} // namespace inference::text
