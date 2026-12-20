#include "platform/host.hpp"

#include <stdexcept>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif

namespace inference::platform {

Bytes Host::budget() const {
    auto result = cap;
    for (auto bound : {available_ram, available_commit, process_headroom, job_limit}) {
        if (bound && (!result || *bound < *result)) result = bound;
    }
    return result;
}

std::optional<bool> Host::fits(std::uint64_t required) const {
    if (auto limit = budget()) return required <= *limit;
    return std::nullopt;
}

#ifdef _WIN32
static std::string_view architecture(USHORT machine) {
    switch (machine) {
        case IMAGE_FILE_MACHINE_AMD64: return "x86_64";
        case IMAGE_FILE_MACHINE_ARM64: return "arm64";
        case IMAGE_FILE_MACHINE_I386: return "x86";
        default: return "unknown";
    }
}

static void probe_memory(Host& host) {
    MEMORYSTATUSEX state{};
    state.dwLength = sizeof(state);
    if (GlobalMemoryStatusEx(&state)) {
        host.available_ram = state.ullAvailPhys;
        host.available_commit = state.ullAvailPageFile;
    }
    BOOL in_job = FALSE;
    if (!IsProcessInJob(GetCurrentProcess(), nullptr, &in_job) || !in_job) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION job{};
    if (!QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation,
                                   &job, sizeof(job), nullptr)) return;
    const auto flags = job.BasicLimitInformation.LimitFlags;
    if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) host.job_limit = job.JobMemoryLimit;
    if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) {
        PROCESS_MEMORY_COUNTERS_EX used{};
        if (GetProcessMemoryInfo(GetCurrentProcess(),
                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&used), sizeof(used))) {
            const auto limit = job.ProcessMemoryLimit;
            host.process_headroom = used.PrivateUsage < limit ? limit - used.PrivateUsage : 0;
        }
    }
}
#endif

Host probe(ProbeOptions options, Representation representation) {
    if (!representation.supported()) throw std::runtime_error("unsupported data representation");
    Host host{};
    host.build_target = ENGINE_BUILD_TARGET;
    host.os = ENGINE_TARGET_OS;
    host.cap = options.cap;
    host.representation = representation;
#ifdef _WIN32
    USHORT process{}, native{};
    if (IsWow64Process2(GetCurrentProcess(), &process, &native)) {
        host.host_cpu = architecture(native);
        host.process_cpu = architecture(process == IMAGE_FILE_MACHINE_UNKNOWN ? native : process);
    }
    if (options.optional_features && host.process_cpu == "x86_64")
        host.avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
    if (options.counters) probe_memory(host);
#endif
    return host;
}

} // namespace inference::platform
