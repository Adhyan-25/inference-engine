#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include "directory.hpp"
#include <array>
#include <bit>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>

namespace inference::safetensors {
namespace {

static_assert(std::endian::native == std::endian::little);
using Digest = std::array<unsigned char, 32>;

void check(NTSTATUS status) {
    if (status < 0) throw std::runtime_error("Windows SHA-256 failed");
}

class Hash {
    BCRYPT_HASH_HANDLE handle_{};
public:
    Hash() {
        check(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &handle_, nullptr, 0, nullptr, 0, 0));
    }
    Hash(const Hash&) = delete;
    ~Hash() { BCryptDestroyHash(handle_); }
    void update(void* data, std::size_t bytes) {
        check(BCryptHashData(handle_, static_cast<PUCHAR>(data), checked::narrow<ULONG>(bytes), 0));
    }
    Digest finish() {
        Digest digest;
        check(BCryptFinishHash(handle_, digest.data(), digest.size(), 0));
        return digest;
    }
};

std::string hex(const Digest& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (auto byte : digest) {
        result += digits[byte >> 4];
        result += digits[byte & 15];
    }
    return result;
}

class File {
    HANDLE handle_;
public:
    explicit File(const std::filesystem::path& path)
        : handle_(CreateFileW(path.c_str(), GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr)) {
        if (handle_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open checkpoint");
    }
    File(const File&) = delete;
    ~File() { CloseHandle(handle_); }
    void check_size() const {
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(handle_, &size) || size.QuadPart != file_bytes)
            throw std::runtime_error("checkpoint length mismatch");
    }
    void read(std::size_t offset, void* out, std::size_t bytes) const {
        OVERLAPPED position{};
        position.Offset = checked::narrow<DWORD>(offset); // pinned file is below 4 GiB
        DWORD count{};
        if (checked::add(offset, bytes) > file_bytes ||
            !ReadFile(handle_, out, checked::narrow<DWORD>(bytes), &count, &position) || count != bytes)
            throw std::runtime_error("short checkpoint read");
    }
};

} // namespace

struct Source::State {
    File file;
    std::size_t payload;
    std::vector<Tensor> tensors;
    std::vector<Digest> digests;

    explicit State(const std::filesystem::path& path) : file(path) {
        file.check_size();
        Hash hash;
        std::uint64_t length;
        file.read(0, &length, sizeof length);
        if (length > header_limit) throw std::invalid_argument("header exceeds 1 MiB");
        payload = checked::add(sizeof length, length);
        std::string header(length, '\0');
        file.read(sizeof length, header.data(), length);
        tensors = detail::directory(header, file_bytes - payload);
        hash.update(&length, sizeof length);
        hash.update(header.data(), length);
        // File sharing permits replacement and edits. Authenticate exactly the
        // same private bytes in the full digest and the per-tile digest list.
        digests.reserve(tensors.size() + value_count * 2 / tile_bytes);
        walk([&](const Tensor&, std::size_t, auto words, const Digest& digest) {
            hash.update(words.data(), words.size_bytes());
            digests.push_back(digest);
        });
        file.check_size();
        if (hex(hash.finish()) != sha256) throw std::runtime_error("checkpoint SHA-256 mismatch");
    }

    template<class Accept>
    void walk(Accept accept) const {
        std::vector<std::uint16_t> buffer(tile_bytes / 2);
        for (const auto& tensor : tensors) {
            const auto end = tensor.layout.end();
            for (auto start = tensor.layout.origin; start < end;) {
                const auto bytes = std::min(tile_bytes, end - start);
                file.read(checked::add(payload, start), buffer.data(), bytes);
                Hash tile;
                tile.update(buffer.data(), bytes);
                accept(tensor, (start - tensor.layout.origin) / 2,
                       std::span{buffer}.first(bytes / 2), tile.finish());
                start = checked::add(start, bytes);
            }
        }
    }
};

Source::Source(const std::filesystem::path& path) : state_(std::make_unique<State>(path)) {}
Source::~Source() = default;

std::span<const Tensor> Source::tensors() const { return state_->tensors; }

const Tensor& Source::at(std::string_view name) const {
    if (name == "lm_head.weight") name = "model.embed_tokens.weight";
    for (const auto& tensor : tensors())
        if (tensor.name == name) return tensor;
    throw std::out_of_range("unknown tensor name");
}

void Source::visit(const Visitor& consume) const {
    state_->file.check_size();
    std::size_t index = 0;
    state_->walk([&](const Tensor& tensor, std::size_t first, auto words, const Digest& digest) {
        if (digest != state_->digests.at(index++)) throw std::runtime_error("checkpoint tile changed");
        consume(tensor, first, words);
    });
    state_->file.check_size();
}

} // namespace inference::safetensors
