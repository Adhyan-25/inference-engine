#include "inference/cpu.hpp"
#include "backends/cpu/half.hpp"
#include "models/qwen2/checkpoint.hpp"
#include "platform/host.hpp"
#include "platform/snapshot.hpp"
#include "runtime/planning/load.hpp"
#include "runtime/sampling/greedy.hpp"
#include "runtime/session/admission.hpp"
#include "runtime/session/lifecycle.hpp"
#include "text/byte_vocab.hpp"

namespace inference {
namespace {

constexpr std::size_t tokenizer_allowance = 256u << 20;
constexpr std::size_t metadata_allowance = 8u << 20;
constexpr std::size_t auxiliary = tokenizer_allowance + metadata_allowance;
constexpr std::size_t resident = safetensors::value_count*2 + auxiliary;
constexpr std::size_t request_extra = 2u << 20;

std::string checked_tokenizer(const std::filesystem::path& dir) {
    using platform::verified_json;
    verified_json(dir/"config.json",659,"18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45");
    verified_json(dir/"generation_config.json",242,"e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6");
    verified_json(dir/"tokenizer_config.json",7305,"5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583");
    return verified_json(dir/"tokenizer.json",7031645,"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539");
}

Status validate(const OpenOptions& options) {
    if (options.backend != Backend::automatic && options.backend != Backend::cpu)
        return Status::unsupported_profile;
    if (options.model.empty() || options.model.native().find(wchar_t{}) != std::wstring::npos)
        return Status::invalid_input;
    return Status::ok;
}

std::optional<std::size_t> headroom() {
    return platform::probe().budget();
}

} // namespace

class Session {
public:
    const std::size_t limit;
    const text::Codec codec;
    const text::ByteVocab vocab;
    const qwen2::BasicModel<weights::HalfMatrix> model;
    std::vector<std::uint8_t> valid;
    runtime::Admission admission;
    runtime::Lifecycle lifecycle;
    std::atomic<bool> closed{false};
    std::atomic<std::uint64_t> cancellations{0};

    Session(std::size_t cap, const std::string& json, const safetensors::Source& source)
        : limit(cap), codec(json), vocab(json),
          model(qwen2::bind_checkpoint(weights::Resident(planning::load(
              source,{tokenizer_allowance,0,metadata_allowance},cap,headroom())))),valid(151936) {
        std::fill_n(valid.begin(),151644,1);
        valid[151645] = 1;
    }
};

Inspection inspect(const OpenOptions& options) noexcept {
    Inspection info{};
    info.status = validate(options);
    info.memory_limit_bytes = options.memory_limit_bytes.value_or(default_memory_bytes);
    if (info.status != Status::ok) return info;
    try {
        checked_tokenizer(options.model);
        safetensors::Source source(options.model/"model.safetensors");
        const auto plan = planning::estimate(source,{tokenizer_allowance,0,metadata_allowance});
        info.layers = 24;
        info.vocabulary = 151936;
        info.weight_bytes = plan.weight_bytes;
        info.planned_load_bytes = plan.peak_bytes;
    } catch (const std::bad_alloc&) {
        info.status = Status::out_of_memory;
    } catch (...) {
        info.status = Status::corrupt_artifact;
    }
    return info;
}

OpenResult open_session(const OpenOptions& options) noexcept {
    const auto status = validate(options);
    if (status != Status::ok) return {status,{}};
    try {
        const auto cap = options.memory_limit_bytes.value_or(default_memory_bytes);
        const auto required = planning::plan_bytes(safetensors::value_count*2,
            {tokenizer_allowance,0,metadata_allowance}).peak_bytes;
        const auto remaining = headroom();
        if (cap < required || (remaining && *remaining < required))
            return {Status::out_of_memory,{}};
        const auto json = checked_tokenizer(options.model);
        safetensors::Source source(options.model/"model.safetensors");
        return {Status::ok,SessionHandle(new Session(cap,json,source))};
    } catch (const std::bad_alloc&) {
        return {Status::out_of_memory,{}};
    } catch (const std::length_error&) {
        return {Status::out_of_memory,{}};
    } catch (...) {
        return {Status::corrupt_artifact,{}};
    }
}

void cancel(Session& session) noexcept {
    ++session.cancellations;
    session.lifecycle.cancel();
}

void close(Session& session) noexcept {
    session.closed = true;
    session.lifecycle.close();
}

void CloseSession::operator()(Session* session) const noexcept {
    if (session) close(*session);
    delete session;
}

namespace {

Status drive(Session& session, std::vector<std::uint32_t> prompt, std::size_t output,
             const Output& sink, Report& report, bool save_scores, std::uint64_t epoch) {
    report.prompt_tokens = prompt.size();
    const auto capacity = prompt.size()+output;
    const auto id_bytes = checked::align_up(prompt.capacity()*sizeof(std::uint32_t),64);
    try {
        planning::CpuPool pool(session.limit,resident,id_bytes,headroom());
        // A fixed 32-token bucket keeps preflight independent of prompt length.
        // Smaller chunks are not silently substituted under memory pressure.
        constexpr std::size_t chunk = 32;
        qwen2::CheckpointDecoder decoder(session.model,chunk);
        const std::array choices{planning::Bucket{chunk,prefill::scratch(decoder.scratch_bytes(),capacity)}};
        auto result = session.lifecycle.run(pool,std::move(prompt),output,choices,request_extra,
            [&](runtime::Lifecycle::Request& request) {
                report.chunk = chunk;
                report.ids.reserve(output);
                if (save_scores) report.scores.reserve(151936);
                if (session.cancellations.load() != epoch) session.lifecycle.cancel();
                while (request.state().status == Status::ok) {
                    std::optional<std::uint32_t> selected;
                    std::vector<float> scores;
                    auto ticket = request.execute(decoder,cpu::Half{},[&](std::span<const float> row) {
                        constexpr std::array stops{151643u,151645u};
                        const auto choice = sampling::greedy(row,session.valid,stops);
                        if (save_scores) scores.assign(row.begin(),row.end());
                        if (!choice.stop) selected = choice.id;
                        return choice.id;
                    },[&](std::uint32_t id){ return session.vocab.token(id); });
                    if (ticket && request.commit(*ticket)) {
                        if (selected) report.ids.push_back(*selected);
                        if (!scores.empty()) report.scores.swap(scores);
                    }
                    // Hand off owned fragments outside the generation and slot locks.
                    while (request.deliver_one([&](const auto& item){ return sink(item.event); })) {}
                    if (!ticket && request.state().status == Status::ok) {
                        request.disconnect();
                        break;
                    }
                }
                while (request.deliver_one([&](const auto& item){ return sink(item.event); })) {}
            });
        report.terminal = result.terminal;
        return result.status();
    } catch (const std::length_error&) {
        return Status::out_of_memory;
    }
}

} // namespace

Status generate(Session& session, const Request& request, const Output& sink,
                Report& report, bool save_scores) noexcept {
    report = {};
    if (!sink) return report.terminal = Status::output_failure;
    if (session.closed) return report.terminal = Status::cancelled;
    const auto epoch = session.cancellations.load();
    try {
        const auto free = headroom();
        const auto available = std::min(session.limit-resident,free.value_or(SIZE_MAX));
        const auto status = session.admission.submit(request,session.codec,available,
            [&](auto ids,auto output) {
                return drive(session,std::move(ids),output,sink,report,save_scores,epoch);
            });
        if (report.terminal == Status::ok) report.terminal = status;
        return status;
    } catch (const std::bad_alloc&) {
        return report.terminal = Status::out_of_memory;
    } catch (...) {
        return report.terminal = Status::backend_failure;
    }
}

Status generate(Session& session, const Request& request, const Output& sink) noexcept {
    Report ignored;
    return generate(session,request,sink,ignored);
}

} // namespace inference
