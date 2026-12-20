#include "script.hpp"
#include "../check.hpp"
#include <cstdio>
#include <future>
#include <string_view>

using namespace inference;
using runtime::Lifecycle;
using namespace lifecycle_fixture;

namespace {

constexpr std::array buckets{planning::Bucket{16,2u << 20}};

// Establish the exact ordering with two barriers. An assertion in the
// observer must also release the blocked worker before the future joins.
template<class Worker, class Observe>
auto paused(Gate& gate, Worker worker, Observe observe) {
    auto result = std::async(std::launch::async,worker);
    gate.entered.wait();
    try {
        observe();
    } catch (...) {
        gate.resume.count_down();
        throw;
    }
    gate.resume.count_down();
    return result.get();
}

auto issue(Lifecycle::Request& request, char id, Gate* gate = nullptr, unsigned* steps = nullptr) {
    return request.execute(Decoder{gate,steps},ScriptBackend{},
        [id](auto){ return static_cast<unsigned>(id); },
        [](auto token){ return std::string(1,static_cast<char>(token)); });
}

auto commit(Lifecycle::Request& request, char id) {
    auto ticket = issue(request,id);
    CHECK(ticket && request.commit(*ticket));
    return *ticket;
}

struct Sink {
    std::string text;
    unsigned calls = 0;
    unsigned terminals = 0;
    Status terminal = Status::ok;
    bool malformed = false;
    bool operator()(const output::NumberedEvent& item) {
        // The driver catches sink exceptions, so validate only after delivery.
        ++calls;
        if (terminals) malformed = true;
        if (item.event.status == Status::ok) text += item.event.text;
        else {
            if (!item.event.text.empty()) malformed = true;
            terminal = item.event.status;
            ++terminals;
        }
        return true;
    }
    void verify(const Lifecycle::Result& result, std::string_view expected) const {
        CHECK(result.delivery == Status::ok && !malformed);
        CHECK(text == expected && calls == expected.size()+1);
        CHECK(terminals == 1 && terminal == result.terminal);
    }
};

struct Session {
    // Enough capacity for multiple reservations. Only the lifecycle gate
    // should reject an overlapping request.
    planning::CpuPool pool{16u << 20,0,1024,std::nullopt};
    Lifecycle life;
    template<class Drive>
    Lifecycle::Result run(Drive drive, unsigned prompt = 1, unsigned output = 3) {
        return life.run(pool,std::vector<std::uint32_t>(prompt,9707),output,buckets,65536,drive);
    }
    Status probe() {
        return run([](auto&){ throw std::logic_error("unexpected admission"); }).status();
    }
};

void cancel_wins() {
    Session s;
    Sink sink;
    const auto result = s.run([&](auto& request) {
        commit(request,'-'); // 16 prompt rows, no selection.
        const auto ticket = issue(request,'A');
        CHECK(ticket && ticket->first == 16 && ticket->count == 1);
        CHECK(s.life.cancel() && !s.life.cancel());
        CHECK(!request.commit(*ticket) && !request.commit(*ticket));
        const auto state = request.state();
        CHECK(state.valid == 16 && !state.pending && !state.committed_ids && !state.active);
        CHECK(request.deliver_one(sink) && !request.deliver_one(sink));
    },17);
    CHECK(result.terminal == Status::cancelled && result.committed_ids == 0);
    sink.verify(result,"");
    CHECK(!s.pool.claimed());
}

void commit_wins() {
    Session s;
    Sink sink;
    const auto result = s.run([&](auto& request) {
        commit(request,'A');
        CHECK(request.deliver_one(sink));
        commit(request,'B');
        CHECK(s.life.cancel());
        unsigned steps = 0;
        CHECK(!issue(request,'C',nullptr,&steps) && steps == 0);
        CHECK(request.deliver_one(sink) && !request.deliver_one(sink));
    });
    CHECK(result.committed_ids == 2 && result.terminal == Status::cancelled);
    sink.verify(result,"A");
    CHECK(!s.pool.claimed());
}

void epoch_rollover() {
    Session s;
    Gate gate;
    Sink cancelled;
    cache::Interval late{};
    const auto first = paused(gate,[&] {
        return s.run([&](auto& request) {
            const auto start = commit(request,'-');
            late = {start.epoch,start.operation+1,16,1};
            CHECK(!issue(request,'A',&gate));
            const auto state = request.state();
            CHECK(state.valid == 16 && !state.active && !state.pending && !state.committed_ids);
            CHECK(request.deliver_one(cancelled) && !request.deliver_one(cancelled));
        },17);
    },[&] {
        const auto claim = s.pool.claimed();
        CHECK(claim && s.life.cancel() && !s.life.cancel());
        CHECK(s.probe() == Status::busy && s.pool.claimed() == claim);
    });
    CHECK(first.terminal == Status::cancelled && !s.pool.claimed());
    cancelled.verify(first,"");
    CHECK(!s.life.cancel());

    // Only the epoch distinguishes the late operation from the new one.
    Sink next;
    const auto second = s.run([&](auto& request) {
        commit(request,'-');
        const auto ticket = issue(request,'A');
        CHECK(ticket && ticket->epoch != late.epoch && ticket->operation == late.operation);
        CHECK(ticket->first == late.first && ticket->count == late.count);
        const auto state = request.state();
        const auto claim = s.pool.claimed();
        CHECK(!request.commit(late) && !request.commit(late));
        CHECK(state == request.state() && claim == s.pool.claimed() && !request.deliver_one(next));
        CHECK(request.commit(*ticket));
        commit(request,'B');
        commit(request,'C');
        while (request.deliver_one(next)) {}
    },17);
    CHECK(second.committed_ids == 3 && second.terminal == Status::length_limit);
    next.verify(second,"ABC");
    CHECK(!s.pool.claimed());
}

void close_during_decode() {
    Session s;
    Gate gate;
    Sink sink;
    const auto result = paused(gate,[&] {
        return s.run([&](auto& request) {
            commit(request,'A');
            CHECK(request.deliver_one(sink));
            CHECK(!issue(request,'B',&gate));
            CHECK(request.state().valid == 1 && request.state().committed_ids == 1);
            CHECK(request.deliver_one(sink) && !request.deliver_one(sink));
        });
    },[&] {
        const auto claim = s.pool.claimed();
        s.life.close();
        s.life.close();
        CHECK(!s.life.cancel() && s.probe() == Status::busy);
        CHECK(claim && s.pool.claimed() == claim);
    });
    CHECK(result.terminal == Status::cancelled && result.committed_ids == 1);
    sink.verify(result,"A");
    CHECK(!s.pool.claimed() && s.probe() == Status::cancelled);
}

void terminal_wins(bool fail_terminal) {
    Session s;
    Gate gate;
    Sink sink;
    unsigned retries = 0;
    const auto result = paused(gate,[&] {
        return s.run([&](auto& request) {
            commit(request,'A');
            CHECK(request.state().status == Status::length_limit);
            if (fail_terminal) CHECK(request.deliver_one(sink));
            CHECK(!request.deliver_one([&](const auto& event) {
                sink(event);
                gate.pause();
                if (fail_terminal) throw std::runtime_error("terminal sink failed");
                return false;
            }));
            CHECK(!request.deliver_one([&](const auto&){ ++retries; return false; }));
        },1,1);
    },[&] {
        const auto claim = s.pool.claimed();
        CHECK(!s.life.cancel());
        s.life.close();
        CHECK(s.probe() == Status::busy && claim && s.pool.claimed() == claim);
    });
    CHECK(!retries && !sink.malformed && sink.calls == (fail_terminal ? 2u : 1u));
    CHECK(sink.text == "A" && sink.terminals == unsigned(fail_terminal));
    CHECK(sink.terminal == (fail_terminal ? Status::length_limit : Status::ok));
    CHECK(result.terminal == Status::length_limit && result.committed_ids == 1);
    CHECK(result.delivery == Status::output_failure && result.status() == Status::output_failure);
    CHECK(!s.pool.claimed() && s.probe() == Status::cancelled);
}

void reentrant_close() {
    Session s;
    Sink sink;
    const auto result = s.run([&](auto& request) {
        commit(request,'A');
        CHECK(request.deliver_one([&](const auto& event) {
            s.life.close();
            return sink(event);
        }));
        CHECK(request.deliver_one(sink) && !request.deliver_one(sink));
    });
    CHECK(result.status() == Status::cancelled && !s.pool.claimed());
    sink.verify(result,"A");
}

void unwind() {
    Session s;
    rejects<std::runtime_error>([&] {
        s.run([](auto& request) {
            if (issue(request,'A')) throw std::runtime_error("abandoned private step");
        });
    });
    CHECK(!s.pool.claimed() && !s.life.cancel());
    const auto result = s.run([](auto& request) { CHECK(issue(request,'A')); });
    CHECK(result.status() == Status::cancelled && !result.committed_ids && !s.pool.claimed());
}

} // namespace

int main() try {
    cancel_wins();
    commit_wins();
    std::puts("PASS cancellation before and after commit");
    epoch_rollover();
    std::puts("PASS cancelled prefill, busy until retirement, duplicate stale tickets, ABC on reuse");
    close_during_decode();
    reentrant_close();
    std::puts("PASS close during decode, repeated close and reentrant close");
    terminal_wins(false);
    terminal_wins(true);
    std::puts("PASS length_limit survives close, cancellation, refused text and throwing terminal sink");
    unwind();
    std::puts("PASS driver exception and early return release all claims");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
