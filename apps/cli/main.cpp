#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "inference/cpu.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <string_view>

namespace {
using namespace inference;
constexpr std::size_t input_limit = 64 * 1024;

struct Outcome {
    int code;
    std::string_view line;
};

Outcome outcome(Status status) {
    switch (status) {
        case Status::ok:                  return {0, "status=ok\n"};
        case Status::stopped:             return {0, "status=stopped\n"};
        case Status::length_limit:        return {0, "status=length_limit\n"};
        case Status::invalid_input:       return {2, "status=invalid_input\n"};
        case Status::unsupported_profile: return {3, "status=unsupported_profile\n"};
        case Status::corrupt_artifact:    return {4, "status=corrupt_artifact\n"};
        case Status::out_of_memory:       return {5, "status=out_of_memory\n"};
        case Status::backend_failure:     return {6, "status=backend_failure\n"};
        case Status::busy:                return {7, "status=busy\n"};
        case Status::output_failure:      return {8, "status=output_failure\n"};
        case Status::cancelled:           return {9, "status=cancelled\n"};
    }
    return {6, "status=backend_failure\n"};
}

bool console(HANDLE handle) {
    DWORD mode{};
    return GetConsoleMode(handle, &mode) != FALSE;
}

std::string utf8(std::wstring_view wide) {
    if (wide.empty()) return {};
    const auto n = static_cast<int>(wide.size());
    const auto size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), n,
                                          nullptr, 0, nullptr, nullptr);
    if (!size) throw Status::invalid_input;
    std::string result(size, '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), n, result.data(),
                            size, nullptr, nullptr) != size) throw Status::invalid_input;
    return result;
}

bool write_bytes(HANDLE handle, std::string_view bytes) {
    while (!bytes.empty()) {
        const auto count = static_cast<DWORD>(std::min<std::size_t>(bytes.size(), 65536));
        DWORD written{};
        if (!WriteFile(handle, bytes.data(), count, &written, nullptr) || !written) return false;
        bytes.remove_prefix(written);
    }
    return true;
}

bool write_text(DWORD stream, std::string_view bytes) {
    if (bytes.empty()) return true;
    const auto handle = GetStdHandle(stream);
    if (!console(handle)) return write_bytes(handle, bytes);
    std::wstring result(bytes.size(), L'\0');
    const auto n = static_cast<int>(bytes.size());
    const auto size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(), n, result.data(), n);
    if (!size) return false;
    for (DWORD offset = 0; offset < static_cast<DWORD>(size);) {
        DWORD written{};
        const auto count = std::min<DWORD>(8192, size - offset);
        if (!WriteConsoleW(handle, result.data() + offset, count, &written, nullptr) || !written)
            return false;
        offset += written;
    }
    return true;
}

void diagnostic(std::string_view line) {
    if (!write_text(STD_ERROR_HANDLE, line)) throw Status::output_failure;
}

std::string read_prompt() {
    const auto input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD count{};
    std::string prompt;
    if (console(input)) {
        std::wstring wide;
        std::array<wchar_t, 2048> chunk;
        for (;;) {
            if (!ReadConsoleW(input, chunk.data(), chunk.size(), &count, nullptr))
                throw Status::output_failure;
            if (!count) break;
            std::wstring_view text(chunk.data(), count);
            const auto eof = text.find(L'\x1a');
            text = text.substr(0, eof);
            if (text.size() > input_limit - wide.size()) throw Status::invalid_input;
            wide.append(text);
            if (eof != text.npos) break;
        }
        prompt = utf8(wide);
        if (prompt.size() > input_limit) throw Status::invalid_input;
    } else {
        std::array<char, 4096> chunk;
        for (;;) {
            if (!ReadFile(input, chunk.data(), chunk.size(), &count, nullptr)) {
                if (GetLastError() == ERROR_BROKEN_PIPE) break; // ordinary pipe EOF
                throw Status::output_failure;
            }
            if (!count) break;
            if (count > input_limit - prompt.size()) throw Status::invalid_input;
            prompt.append(chunk.data(), count);
        }
        if (!prompt.empty() && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, prompt.data(),
                                                    static_cast<int>(prompt.size()), nullptr, 0))
            throw Status::invalid_input;
    }
    return prompt;
}

struct Options {
    OpenOptions open;
    Request request;
    std::filesystem::path scores;
    bool inspect = false;
    bool ids = false;
};

std::uint64_t positive(std::wstring_view text, std::uint64_t limit) {
    std::uint64_t n = 0;
    for (const auto ch : text) {
        if (ch < L'0' || ch > L'9') throw Status::invalid_input;
        auto digit = static_cast<unsigned>(ch - L'0');
        if (n > (limit - digit) / 10) throw Status::invalid_input;
        n = n * 10 + digit;
    }
    if (!n) throw Status::invalid_input;
    return n;
}

Options parse(int argc, wchar_t** argv) {
    Options options;
    options.open.backend = Backend::cpu;
    bool input = false, backend = false, output = false;
    for (int i = 1; i < argc; ++i) {
        std::wstring_view arg(argv[i]);
        auto value = [&]() -> std::wstring_view {
            if (++i >= argc || !*argv[i] || std::wstring_view(argv[i]).starts_with(L"--"))
                throw Status::invalid_input;
            return argv[i];
        };
        if (arg == L"--model" && options.open.model.empty()) options.open.model = value();
        else if (arg == L"--inspect" && !options.inspect) options.inspect = true;
        else if (arg == L"--ids" && !options.ids) options.ids = true;
        else if (arg == L"--scores" && options.scores.empty()) options.scores = value();
        else if ((arg == L"--raw" || arg == L"--chat") && !input) {
            input = true;
            options.request.input = arg == L"--raw" ? Input::raw : Input::single_user;
        } else if (arg == L"--backend" && !backend) {
            backend = true;
            const auto name = value();
            if (name == L"cpu") options.open.backend = Backend::cpu;
            else if (name == L"auto") options.open.backend = Backend::automatic;
            else if (name == L"cuda") options.open.backend = Backend::cuda;
            else throw Status::invalid_input;
        } else if (arg == L"--max-output" && !output) {
            output = true;
            options.request.max_output_tokens = static_cast<std::int32_t>(positive(value(), context_limit));
        } else if (arg == L"--memory-bytes" && !options.open.memory_limit_bytes) {
            options.open.memory_limit_bytes = positive(value(), std::numeric_limits<std::uint64_t>::max());
        } else throw Status::invalid_input;
    }
    if (options.open.model.empty()) throw Status::invalid_input;
    return options;
}

bool save_scores(const std::filesystem::path& path, std::span<const float> scores) {
    const auto file = CreateFileW(path.c_str(), GENERIC_WRITE | DELETE, 0, nullptr,
                                   CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    const std::string_view bytes(reinterpret_cast<const char*>(scores.data()), scores.size_bytes());
    const bool saved = write_bytes(file, bytes) && FlushFileBuffers(file);
    if (!saved) {
        FILE_DISPOSITION_INFO remove{TRUE};
        SetFileInformationByHandle(file, FileDispositionInfo, &remove, sizeof remove);
    }
    return CloseHandle(file) && saved;
}

Status run(Options options) {
    const auto& open = options.open;
    auto& request = options.request;
    const char* backend = open.backend == Backend::cpu ? "cpu" :
                          open.backend == Backend::cuda ? "cuda" : "auto";
    diagnostic("model=" + utf8(open.model.native()) + " backend=" + backend +
               " context=" + std::to_string(context_limit) +
               " max_output=" + std::to_string(request.max_output_tokens) +
               " memory_bytes=" + std::to_string(open.memory_limit_bytes.value_or(default_memory_bytes)) +
               (request.input == Input::raw ? " input=raw\n" : " input=chat\n"));
    if (options.inspect) {
        const auto info = inspect(open);
        if (info.status == Status::ok)
            diagnostic("layers=" + std::to_string(info.layers) +
                       " vocabulary=" + std::to_string(info.vocabulary) +
                       " weight_bytes=" + std::to_string(info.weight_bytes) +
                       " planned_load_bytes=" + std::to_string(info.planned_load_bytes) + "\n");
        return info.status;
    }
    request.prompt = read_prompt();
    if (request.input == Input::raw && request.prompt.empty()) return Status::invalid_input;
    auto opened = open_session(open);
    if (opened.status != Status::ok) return opened.status;
    if (!opened.session) return Status::backend_failure;
    Report report;
    bool connected = true;
    const auto result = generate(*opened.session, request, [&](const Event& event) {
        if (connected && event.status == Status::ok) connected = write_text(STD_OUTPUT_HANDLE, event.text);
        return connected;
    }, report, !options.scores.empty());
    opened.session.reset();
    if (!connected) return Status::output_failure;
    if (options.ids) {
        std::string line = "ids=";
        for (auto id : report.ids) {
            if (line.size() > 4) line += ',';
            line += std::to_string(id);
        }
        diagnostic(line + "\n");
    }
    if (outcome(result).code == 0 && !options.scores.empty()) {
        if (report.scores.empty()) return Status::backend_failure;
        if (!save_scores(options.scores, report.scores)) return Status::output_failure;
    }
    return result;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    Status status;
    try {
        status = run(parse(argc, argv));
    } catch (Status error) {
        status = error;
    } catch (const std::bad_alloc&) {
        status = Status::out_of_memory;
    } catch (...) {
        status = Status::backend_failure;
    }
    const auto result = outcome(status);
    try {
        diagnostic(result.line);
    } catch (...) {
        return 8;
    }
    return result.code;
}
