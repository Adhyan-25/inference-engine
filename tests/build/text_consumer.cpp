#include "codec.hpp"
#include "../check.hpp"
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>

using inference::text::Codec;

static std::string read_mini(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto n = file.tellg();
    if (!file || n <= 0 || n > 65536) throw std::runtime_error("invalid miniature fixture size");
    std::string data(static_cast<std::size_t>(n),'\0');
    CHECK(file.seekg(0) && file.read(data.data(),n));
    return data;
}

static void controls(std::string_view json) {
    ie_tok* handle = nullptr;
    const auto* bytes = reinterpret_cast<const uint8_t*>(json.data());
    CHECK(ie_tok_open(0,bytes,json.size(),&handle) == IE_TOK_INVALID && !handle);
    CHECK(ie_tok_open(1,nullptr,1,&handle) == IE_TOK_INVALID && !handle);
    CHECK(ie_tok_open(1,bytes,1,&handle) == IE_TOK_FAILURE && !handle);
    CHECK(ie_tok_open(1,bytes,json.size(),&handle) == IE_TOK_OK && handle);
    CHECK(ie_tok_open(1,bytes,json.size(),&handle) == IE_TOK_INVALID);
    const auto* words = reinterpret_cast<const uint8_t*>("Hello Hello");
    uint64_t used = 0;
    std::array<uint32_t,2> ids{42,42};
    CHECK(ie_tok_encode(handle,words,11,ids.data(),1,&used) == IE_TOK_SHORT);
    CHECK(used == 2 && ids[0] == 42 && ids[1] == 42);
    CHECK(ie_tok_encode(handle,words,11,ids.data(),2,&used) == IE_TOK_OK);
    CHECK(used == 2 && ids[0] == 1 && ids[1] == 1);
    CHECK(ie_tok_decode(handle,ids.data(),2,nullptr,0,&used) == IE_TOK_SHORT && used == 11);
    CHECK(ie_tok_decode(handle,ids.data(),UINT64_MAX,nullptr,0,&used) == IE_TOK_INVALID);
    CHECK(ie_tok_close(&handle) == IE_TOK_OK && !handle);
    CHECK(ie_tok_close(&handle) == IE_TOK_OK);
    CHECK(ie_tok_encode(handle,words,11,ids.data(),2,&used) == IE_TOK_INVALID);
}

int main() try {
    const auto json = read_mini("mini.json");
    controls(json);
    const std::string input = "Hello cafe\xcc\x81 नमस्ते 世界 🫠";
    const std::string expected = "Hello café नमस्ते 世界 🫠";
    for (int i=0; i<16; ++i) {
        Codec codec(json);
        const auto ids = codec.encode(input);
        CHECK((ids == std::vector<uint32_t>{1,2,3,4,5}));
        CHECK(codec.normalize(input) == expected);
        CHECK(codec.decode(ids) == expected);
        CHECK(codec.encode("").empty() && codec.decode({}).empty());
        CHECK(codec.encode("absent") == std::vector<uint32_t>{0});
        rejects<std::invalid_argument>([&]{ codec.encode("\xc0\xaf"); });
        rejects<std::invalid_argument>([&]{ codec.decode(std::array{999u}); });
    }
    std::puts("PASS mini text: IDs 1 2 3 4 5, NFC, Hindi, Chinese, emoji, bounds, invalid inputs, 16 lifecycles");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr,"text consumer failed: %s\n",error.what());
    return 1;
}
