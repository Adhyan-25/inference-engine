#include "store/safetensors/directory.hpp"
#include "../check.hpp"
#include <cstdio>
#include <fstream>
#include <iterator>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace fs = std::filesystem;
using namespace inference::safetensors;

static void check_header(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::uint64_t length{};
    CHECK(input.read(reinterpret_cast<char*>(&length), sizeof length));
    CHECK(length == 32280);
    std::string text(length, '\0');
    CHECK(input.read(text.data(), text.size()));
    constexpr auto payload = value_count * 2;
    CHECK(detail::directory(text, payload).size() == 290);
    auto changed = [&](std::string_view from, std::string_view to) {
        const auto pos = text.find(from);
        CHECK(pos != text.npos);
        auto result = text;
        return result.replace(pos, from.size(), to);
    };
    auto bad = [&](std::string_view from, std::string_view to) {
        rejects<std::invalid_argument>([&] { detail::directory(changed(from, to), payload); });
    };
    bad("model.norm.weight", "model.embed_tokens.weight");
    bad("model.norm.weight", "lm_head.weight");
    bad("model.layers.9.", "model.layers.24.");
    bad(R"("format":"pt")", R"("format":"pt","format":"pt")");
    bad(R"("dtype":"BF16")", R"("dtype":"BF16","dtype":"BF16")");
    bad("BF16", "F16");
    bad("[151936,896]", "[896,151936]");
    bad("[272269312,272271104]", "[272269314,272271106]"); // gap
    bad("[272269312,272271104]", "[272269310,272271102]"); // overlap
    bad("[0,272269312]", "[0,272269310]");
    bad("[0,272269312]", "[-1,272269312]");
    bad("[0,272269312]", "[00,272269312]");
    bad("}} ", R"(},"lm_head.weight":{"dtype":"BF16","shape":[151936,896],"data_offsets":[0,272269312]}} )");
    rejects<std::invalid_argument>([&] { detail::directory(text + "!", payload); });
    rejects<std::invalid_argument>([&] { detail::directory(text, payload - 2); });
    rejects<std::invalid_argument>([&] { detail::directory(text, payload + 2); });
    rejects<std::invalid_argument>([&] { detail::directory(text.substr(0, 100), payload); });
    rejects<std::invalid_argument>([&] { detail::directory(text + std::string(header_limit, ' '), payload); });
    rejects<std::overflow_error>([&] {
        detail::directory(changed("[0,272269312]", "[18446744073709551614,2]"), payload);
    });
    rejects<std::overflow_error>([&] {
        detail::directory(changed("[0,272269312]", "[0,18446744073709551616]"), payload);
    });
}

static void check_values(const Source& source) {
    CHECK(source.tensors().size() == 290);
    CHECK(&source.at("lm_head.weight") == &source.at("model.embed_tokens.weight"));
    rejects<std::out_of_range>([&] { source.at("model.bad.weight"); });
    std::size_t count = 0, tiles = 0;
    source.visit([&](const Tensor& tensor, std::size_t first, std::span<const std::uint16_t> words) {
        CHECK(!words.empty() && words.size_bytes() <= tile_bytes);
        CHECK(tensor.layout.type == inference::tensor::Type::bf16);
        CHECK(tensor.layout.origin + first * 2 == count * 2);
        if (count == 0) CHECK(words.front() == 48170);
        if (tensor.name == "model.layers.1.self_attn.v_proj.bias") CHECK(words.front() == 48087);
        count += words.size();
        if (count == value_count) CHECK(words.back() == 16662);
        ++tiles;
    });
    CHECK(count == 494032768 && tiles == 1173);
}

// All destructive tests are confined to a fresh temporary directory.
struct Copy {
    fs::path dir = fs::temp_directory_path() / ("inference-source-" + std::to_string(GetCurrentProcessId()));
    fs::path file = dir / "test.safetensors";
    fs::path retained = dir / "retained.safetensors";
    Copy() { CHECK(fs::create_directory(dir)); }
    ~Copy() {
        std::error_code ignored;
        for (const auto& item : {file, retained, dir}) fs::remove(item, ignored);
    }
};

static void check_identity(const fs::path& original) {
    Copy copy;
    CHECK(fs::copy_file(original, copy.file));
    Source source(copy.file);
    fs::rename(copy.file, copy.retained);
    std::ofstream(copy.file, std::ios::binary) << "replacement";
    rejects<std::runtime_error>([&] { Source short_file(copy.file); });
    check_values(source); // the original open handle still supplies all tiles

    std::size_t verified = 0;
    rejects<std::runtime_error>([&] {
        source.visit([&](const auto&, auto, auto) {
            if (++verified != 1) return;
            std::fstream stream(copy.retained, std::ios::in | std::ios::out | std::ios::binary);
            const auto next = 8 + 32280 + tile_bytes;
            const int byte = stream.seekg(next).get();
            if (byte == EOF || !stream.seekp(next).put(static_cast<char>(byte ^ 1)))
                throw std::logic_error("could not inject late mutation");
        });
    });
    CHECK(verified == 1);
    std::puts("PASS late tile mutation blocked before second visitor call");

    // Write through the new pathname of the retained handle. No changed bytes
    // may reach even the first visitor call.
    {
        std::fstream stream(copy.retained, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(stream.seekp(8 + 32280).put('\0'));
    }
    std::size_t delivered = 0;
    auto read = [&] { source.visit([&](const auto&, auto, auto) { ++delivered; }); };
    rejects<std::runtime_error>(read);
    CHECK(delivered == 0);
    rejects<std::runtime_error>([&] { Source bad_digest(copy.retained); });
    {
        std::fstream stream(copy.retained, std::ios::in | std::ios::out | std::ios::binary);
        const std::uint64_t oversized = header_limit + 1;
        CHECK(stream.write(reinterpret_cast<const char*>(&oversized), sizeof oversized));
    }
    rejects<std::invalid_argument>([&] { Source bad_header(copy.retained); });
    fs::resize_file(copy.retained, file_bytes - 1);
    rejects<std::runtime_error>(read);
    CHECK(delivered == 0);
}

int main(int argc, char** argv) {
    const fs::path model = argc > 1 ? argv[1] : "assets/weights/qwen2.5-0.5b/model.safetensors";
    const fs::path manifest = argc > 2 ? argv[2] : "assets/manifests/qwen2.5-0.5b.json";
    std::ifstream input(manifest);
    const std::string identity{std::istreambuf_iterator<char>(input), {}};
    const auto item = identity.find("\"model.safetensors\"");
    CHECK(item != identity.npos);
    const auto record = identity.substr(item, identity.find('}', item) - item);
    CHECK(record.find(sha256) != record.npos && record.find(std::to_string(file_bytes)) != record.npos);
    check_header(model);
    check_values(Source(model));
    std::puts("PASS pinned SHA-256, 290 BF16 tensors, 494032768 values, 1173 tiles and one tied matrix");
    check_identity(model);
    std::puts("PASS header and extent errors, retained handle, replacement, in-place mutation and truncation");
}
