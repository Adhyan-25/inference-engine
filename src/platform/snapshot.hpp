#pragma once

#include <array>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <stdexcept>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

namespace inference::platform {

inline std::string verified_json(const std::filesystem::path& path, std::size_t size,
                                 std::string_view sha256) {
    std::ifstream file(path,std::ios::binary);
    std::string data(size,'\0');
    if (!file.read(data.data(),size) || file.peek() != EOF || file.bad())
        throw std::runtime_error("wrong JSON file length");
    std::array<unsigned char,32> digest{};
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,reinterpret_cast<PUCHAR>(data.data()),
                   static_cast<ULONG>(size),digest.data(),digest.size()) < 0)
        throw std::runtime_error("SHA-256 unavailable");
    constexpr auto digits = "0123456789abcdef";
    std::string hex;
    for (auto value : digest) {
        hex += digits[value >> 4];
        hex += digits[value & 15];
    }
    if (hex != sha256) throw std::runtime_error("changed model configuration");
    return data;
}

} // namespace inference::platform
