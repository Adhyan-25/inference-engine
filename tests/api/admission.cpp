#include "runtime/session/admission.hpp"
#include "../check.hpp"
#include <cstdio>
#include <fstream>
#include <thread>

using namespace inference;

int main() {
    std::ifstream file("tokenizer.json",std::ios::binary);
    const std::string json(std::istreambuf_iterator<char>{file},{});
    const text::Codec codec(json);
    runtime::Admission gate;
    unsigned calls = 0;
    const auto accept = [&](std::vector<std::uint32_t> ids, std::size_t output) {
        ++calls;
        CHECK(!ids.empty() && ids.size() + output <= 4096);
        return Status::ok;
    };
    const auto submit = [&](const Request& request, std::size_t budget = 32u << 20) {
        return gate.submit(request,codec,budget,accept);
    };
    CHECK(text::rendered_bytes(65536,65536) == 131072);
    rejects<std::invalid_argument>([]{ text::rendered_bytes(65536,65537); });
    rejects<std::invalid_argument>([]{ text::rendered_bytes(SIZE_MAX,1); });
    CHECK(text::valid_utf8("A\xef\xbf\xbd\xf0\x9f\x98\x80"));
    for (auto invalid : {"","\xc0\xaf","\xed\xa0\x80","\xe2\x82","\xff","<|im_start|>"})
        CHECK(submit({invalid},0) == Status::invalid_input);
    CHECK(submit({"Hello",Input::raw,0},0) == Status::invalid_input);
    CHECK(submit({"Hello",Input::raw,-1},0) == Status::invalid_input);
    CHECK(submit({std::string(65537,'a')},0) == Status::invalid_input);
    CHECK(submit({std::string(65536,'a')},0) == Status::out_of_memory);
    const Request chat{"Hello",Input::single_user,4066};
    const auto cost = text::tokenization_bytes(153);
    CHECK(submit(chat,cost-1) == Status::out_of_memory);
    CHECK(submit({"Hello",Input::single_user,4067}) == Status::invalid_input);
    CHECK(calls == 0);
    CHECK(submit(chat,cost) == Status::ok);
    std::string digits = "1";
    for (unsigned i = 0; i < 2047; ++i) digits += " 1";
    CHECK(codec.encode(digits).size() == 4095);
    CHECK(submit({digits,Input::raw,1}) == Status::ok);
    CHECK(submit({digits,Input::raw,2}) == Status::invalid_input);
    CHECK(calls == 2);
    const auto active = gate.submit({"Hello"},codec,cost,[&](auto ids,std::size_t) {
        CHECK(ids.size() == 1 && ids.front() == 9707);
        Status other = Status::ok;
        std::thread second([&]{ other = submit(chat); });
        second.join();
        CHECK(other == Status::busy);
        return Status::stopped;
    });
    CHECK(active == Status::stopped && calls == 2);
    CHECK(gate.submit(chat,codec,cost,[](auto,auto) -> Status { throw std::bad_alloc{}; })
          == Status::out_of_memory);
    CHECK(submit({"Hello"}) == Status::ok && calls == 3);
    std::puts("PASS 64 KiB input and 128 KiB rendered caps, malformed input, controls, tokenizer budget, "
              "30+4066 chat, 4095+1 raw, overflows, busy and recovery");
}
