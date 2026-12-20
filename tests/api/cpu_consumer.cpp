#include "inference/session.hpp"
#include "inference/cpu.hpp"
#include "../check.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>

using namespace inference;
namespace fs = std::filesystem;

static void refusal(Session& session) {
    unsigned calls = 0, nested_calls = 0;
    std::string attempted;
    Status nested = Status::ok;
    Report report;
    const auto status = generate(session, {"Hello",Input::raw,2}, [&](const Event& event) {
        ++calls;
        attempted += event.text;
        nested = generate(session, {"Hello"}, [&](const Event&) {
            ++nested_calls;
            return true;
        });
        return false;
    }, report);
    CHECK(status == Status::output_failure);
    CHECK(calls == 1 && attempted == "\n\n");
    CHECK(nested == Status::busy && nested_calls == 0);
    CHECK(report.ids == std::vector<std::uint32_t>{271} && report.scores.empty());
}

static void predict(Session& session, const Request& request, std::size_t prompt_size,
                    std::uint32_t expected_id, const std::string& expected_text,
                    const fs::path& path) {
    std::vector<Event> received;
    Report report;
    const auto status = generate(session, request, [&](const Event& event) {
        received.push_back(event);
        return true;
    }, report, true);
    CHECK(status == Status::length_limit && report.terminal == status);
    CHECK(received.size() == 2);
    CHECK(received[0].status == Status::ok && received[0].text == expected_text);
    CHECK(received[1].status == status && received[1].text.empty());
    CHECK(report.prompt_tokens == prompt_size && report.chunk > 0);
    CHECK(report.ids == std::vector<std::uint32_t>{expected_id});
    CHECK(report.scores.size() == 151936);
    CHECK(std::ranges::all_of(report.scores, [](float x){ return std::isfinite(x); }));
    for (std::uint32_t id = 0; id <= 151645; ++id) {
        if (id == 151644) continue;
        CHECK(report.scores[expected_id] >= report.scores[id]);
        if (id < expected_id) CHECK(report.scores[expected_id] > report.scores[id]);
    }
    static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(report.scores.data()),
               static_cast<std::streamsize>(report.scores.size() * sizeof(float)));
    file.close();
    CHECK(file);
    std::printf("prompt=%zu chunk=%zu ids=%u scores=%zu text=", report.prompt_tokens,
                report.chunk, report.ids[0], report.scores.size());
    for (unsigned char byte : received[0].text) std::printf("%02x", unsigned(byte));
    std::puts(" status=length_limit");
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
    CHECK(argc == 3);
    const fs::path directory(argv[2]);
    OpenOptions options{fs::path(argv[1]), Backend::cpu, std::nullopt};
    const auto info = inspect(options);
    CHECK(info.status == Status::ok && info.layers == 24 && info.vocabulary == 151936);
    CHECK(info.weight_bytes == 988065536 && info.memory_limit_bytes == (1536ull << 20));
    CHECK(info.planned_load_bytes >= info.weight_bytes &&
          info.planned_load_bytes <= info.memory_limit_bytes);
    auto opened = open_session(options);
    CHECK(opened.status == Status::ok && opened.session);
    auto& session = *opened.session;
    refusal(session);
    predict(session, {"Hello", Input::raw, 1}, 1, 271, "\n\n", directory / "raw.f32");
    const std::string hello = "\xe4\xbd\xa0\xe5\xa5\xbd";
    const auto chinese = hello + "\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81";
    predict(session, {chinese, Input::single_user, 1}, 33, 108386, hello, directory / "chat.f32");
    close(session);
    close(session);
    std::puts("PASS public API inspection, busy reentry, refusal and same-session recovery");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
