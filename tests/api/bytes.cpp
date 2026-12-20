#include "codec.hpp"
#include "text/byte_vocab.hpp"
#include "text/stream/utf8.hpp"
#include "../check.hpp"
#include <fstream>
#include <cstdio>

int main() {
    std::ifstream file("tokenizer.json",std::ios::binary);
    const std::string json(std::istreambuf_iterator<char>{file},{});
    using namespace inference::text;
    const Codec codec(json);
    const ByteVocab vocabulary(json);
    rejects<std::out_of_range>([&]{ vocabulary.token(151643); });
    auto verify = [&](const std::vector<std::uint32_t>& ids) {
        Utf8 stream;
        std::string result;
        auto emit = [&](std::string_view text) { result.append(text); return true; };
        for (auto id : ids) CHECK(stream.append(vocabulary.token(id),emit));
        CHECK(stream.finish(emit));
        CHECK(result == codec.decode(ids));
    };
    std::vector<std::uint32_t> ids;
    for (unsigned i = 0; i < 151643; ++i) {
        ids.push_back(i);
        if (ids.size() == 1024) {
            verify(ids);
            ids.clear();
        }
    }
    verify(ids);
    for (auto text : {"Hello", "hello\r\n", "Hi 😀", "नमस्ते", "你好", "👍🏿", "𝗤𝘄𝗲𝗻"})
        verify(codec.encode(text));
    std::puts("PASS all 151643 plain ByteLevel IDs in batches, split Unicode and control ID exclusion");
}
