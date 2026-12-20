#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace inference {

enum class Backend { automatic, cpu, cuda };
enum class Input { raw, single_user };
enum class Status {
    ok, stopped, length_limit, cancelled, invalid_input, unsupported_profile,
    corrupt_artifact, out_of_memory, backend_failure, busy, output_failure
};

struct OpenOptions {
    std::filesystem::path model;
    Backend backend = Backend::automatic;
    std::optional<std::uint64_t> memory_limit_bytes;
};

struct Request {
    std::string prompt;
    Input input = Input::raw;
    std::int32_t max_output_tokens = 1;
};

struct Event {
    Status status;  // ok for text, terminal status otherwise
    std::string text;
};
// The callback can retain a copy of the event. Its reference expires on return.
using Output = std::function<bool(const Event&)>;

class Session;
struct CloseSession {
    void operator()(Session*) const noexcept;
};
using SessionHandle = std::unique_ptr<Session, CloseSession>;

struct OpenResult {
    Status status;
    SessionHandle session;
};

[[nodiscard]] OpenResult open_session(const OpenOptions&) noexcept;
[[nodiscard]] Status generate(Session&, const Request&, const Output&) noexcept;
void cancel(Session&) noexcept;

} // namespace inference
