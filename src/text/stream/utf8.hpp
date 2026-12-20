#pragma once

#include <array>
#include <string_view>

namespace inference::text {

// Emit only whole scalar values. An invalid continuation ends the current
// maximal subpart and the same byte is then considered as a new lead.
class Utf8 {
    std::array<char, 4> bytes_{};
    unsigned used_ = 0, required_ = 0;

    bool continuation(unsigned char byte) const {
        if (byte < 0x80 || byte > 0xbf) return false;
        if (used_ != 1) return true;
        switch (static_cast<unsigned char>(bytes_[0])) {
            case 0xe0: return byte >= 0xa0; // overlong
            case 0xed: return byte < 0xa0;  // surrogate
            case 0xf0: return byte >= 0x90; // overlong
            case 0xf4: return byte < 0x90;  // above U+10FFFF
            default: return true;
        }
    }

public:
    static constexpr std::string_view replacement = "\xef\xbf\xbd";

    template<class Emit>
    bool append(std::string_view input, Emit emit) {
        for (char ch : input) {
            const auto byte = static_cast<unsigned char>(ch);
            if (used_ && !continuation(byte)) {
                if (!emit(replacement)) return false;
                used_ = 0;
            }
            if (!used_) {
                if (byte < 0x80) required_ = 1;
                else if (byte >= 0xc2 && byte <= 0xdf) required_ = 2;
                else if (byte >= 0xe0 && byte <= 0xef) required_ = 3;
                else if (byte >= 0xf0 && byte <= 0xf4) required_ = 4;
                else {
                    if (!emit(replacement)) return false;
                    continue;
                }
            }
            bytes_[used_++] = ch;
            if (used_ == required_) {
                used_ = 0;
                if (!emit(std::string_view(bytes_.data(), required_))) return false;
            }
        }
        return true;
    }

    template<class Emit>
    bool finish(Emit emit) {
        if (used_ && !emit(replacement)) return false;
        used_ = 0;
        return true;
    }
};

} // namespace inference::text
