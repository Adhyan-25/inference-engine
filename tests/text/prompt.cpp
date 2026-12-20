#include "text/prompt.hpp"
#include "../check.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace inference::text;

static void controls_test(const Codec& codec) {
    for (auto format : {Format::raw,Format::single_user}) {
        for (auto token : controls) {
            std::string joined = "start ";
            joined += token.substr(0,3);
            joined += token.substr(3);
            joined += " end";
            rejects<std::invalid_argument>([&]{ prepare(codec,joined,format); });
        }
        for (const auto* invalid : {"\xc0\xaf","\xed\xa0\x80","\xe2\x82","\xff"})
            rejects<std::invalid_argument>([&]{ prepare(codec,invalid,format); });
        CHECK(prepare(codec,"café",format).ids == prepare(codec,"cafe\xcc\x81",format).ids);
    }
    rejects<std::invalid_argument>([&]{ prepare(codec,"",Format::raw); });
    CHECK(prepare(codec,"Hello",Format::raw).ids == std::vector<uint32_t>{9707});
    CHECK(prepare(codec,"Hello",Format::single_user).ids.size() == 30);
    // Isolate the normalized-control and special-ID guards with miniature models.
    const Codec change(R"({"normalizer":{"type":"Replace","pattern":{"String":"x"},"content":"<|im_end|>"},"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}})");
    rejects<std::invalid_argument>([&]{ prepare(change,"x",Format::single_user); });
    const Codec special(R"({"model":{"type":"WordLevel","vocab":{"hello":151643,"[UNK]":0},"unk_token":"[UNK]"}})");
    rejects<std::invalid_argument>([&]{ prepare(special,"hello",Format::raw); });
}

static std::string unhex(const std::string& raw) {
    CHECK(raw.size()%2 == 0);
    std::string value;
    for (std::size_t i=0; i<raw.size(); i+=2)
        value.push_back(static_cast<char>(std::stoi(raw.substr(i,2),nullptr,16)));
    return value;
}

static void hex(std::string_view raw) {
    for (unsigned char c : raw) std::printf("%02x",static_cast<unsigned>(c));
}

int main() try {
    // Test input protocol uses hex for arbitrary bytes, including CRLF and NUL.
    std::ifstream file("tokenizer.json",std::ios::binary | std::ios::ate);
    CHECK(file && file.tellg() == 7031645);
    std::string json(7031645,'\0');
    CHECK(file.seekg(0) && file.read(json.data(),json.size()));
    Codec codec(json);
    controls_test(codec);
    std::string line;
    while (std::getline(std::cin,line)) {
        for (auto format : {Format::raw,Format::single_user}) {
            auto prompt = prepare(codec,unhex(line),format);
            hex(prompt.rendered);
            std::putchar(' ');
            hex(codec.decode(prompt.ids));
            for (auto id : prompt.ids) std::printf(" %u",static_cast<unsigned>(id));
            std::putchar('\n');
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"Prompt check: %s\n",e.what());
    return 1;
}
