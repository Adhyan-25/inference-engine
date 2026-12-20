#include "../check.hpp"
#include "platform/host.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace inference::platform;

int main() {
    const auto native = probe();
    CHECK(native.representation.supported() && native.steady_clock);
#ifdef _WIN32
    CHECK(native.process_cpu != "unknown" && native.host_cpu != "unknown");
#endif
    auto value = [](Bytes v){ return v ? std::to_string(*v) : "unknown"; };
    std::printf("target=%s os=%s host=%s process=%s steady=1 u8 little binary32 "
                "avx2=%s ram=%s commit=%s process_headroom=%s job_limit=%s bytes\n",
                native.build_target.data(), native.os.data(), native.host_cpu.data(),
                native.process_cpu.data(), native.avx2 ? (*native.avx2 ? "yes" : "no") : "unknown",
                value(native.available_ram).c_str(), value(native.available_commit).c_str(),
                value(native.process_headroom).c_str(), value(native.job_limit).c_str());
    auto hidden = probe({{}, false, false});
    CHECK(!hidden.avx2 && !hidden.budget() && !hidden.fits(4096).has_value());
    for (auto cap : {0u, 4095u, 4096u, 4097u}) {
        auto bounded = probe({cap, false, false});
        CHECK(bounded.fits(4096) == (cap >= 4096));
    }
    hidden.available_ram = 8192;
    hidden.available_commit = 8000;
    hidden.process_headroom = 1000;
    hidden.job_limit = 3000;
    hidden.cap = 2000;
    CHECK(hidden.budget() == 1000);

    for (auto rep : {Representation{32,8,true,true}, Representation{64,16,true,true},
                     Representation{64,8,false,true}, Representation{64,8,true,false}})
        rejects<std::runtime_error>([&]{ probe({}, rep); });

    const std::filesystem::path path(u8"model \u03b1 \u6c49.bin");
    const std::string bytes = "\xce\xb1\r\n\xe6\xb1\x89\n";
    { std::ofstream file(path, std::ios::binary); CHECK(file << bytes); }
    std::ifstream input(path, std::ios::binary);
    const std::string actual(std::istreambuf_iterator<char>{input}, {});
    CHECK(actual == bytes);
    input.close();
    CHECK(std::filesystem::remove(path));
    std::puts("PASS unknown counters, cap 4095/4096/4097, representation and UTF-8 path");
}
