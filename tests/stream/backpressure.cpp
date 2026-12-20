#include "../lifecycle/script.hpp"
#include "../check.hpp"
#include <cstdio>
#include <future>

using namespace inference;
using namespace lifecycle_fixture;
using runtime::Lifecycle;
using output::Credits;
using Stream = Lifecycle::Request;

namespace {

struct Session {
    planning::CpuPool pool{16u << 20,0,64,std::nullopt};
    Lifecycle life;

    template<class Drive>
    Lifecycle::Result run(Drive drive, unsigned limit = 32, Credits credits = Credits{}) {
        constexpr std::array buckets{planning::Bucket{1,2u << 20}};
        return life.run(pool,{9707},limit,buckets,65536,drive,credits);
    }
};

auto issue(Stream& stream, std::string_view bytes, unsigned* calls = nullptr,
           Gate* gate = nullptr, unsigned id = 32) {
    return stream.execute(Decoder{gate,calls},ScriptBackend{},[id](auto){ return id; },
                          [bytes](auto){ return std::string(bytes); });
}

void send(Stream& stream, std::string_view bytes, unsigned id = 32) {
    const auto ticket = issue(stream,bytes,nullptr,nullptr,id);
    CHECK(ticket && stream.commit(*ticket));
}

void paused(Stream& stream) {
    const auto before = stream.state();
    unsigned calls = 0;
    CHECK(!issue(stream,"!",&calls));
    CHECK(!calls && stream.state() == before);
}

void expect(Stream& stream, unsigned sequence, std::string_view text, Status status = Status::ok) {
    const auto event = stream.try_pull();
    CHECK(event && event->sequence == sequence && event->event.text == text);
    CHECK(event->event.status == status);
}

void stalled_writer(bool disconnect) {
    Session session;
    Gate writer;
    std::future<output::NumberedEvent> held;
    try {
        const auto result = session.run([&](Stream& stream) {
            CHECK(!stream.try_pull());
            send(stream,"A");
            auto first = stream.try_pull();
            CHECK(first);
            // The writer owns only its value. Force reuse of its former ring slot.
            held = std::async(std::launch::async,[event = std::move(*first),&writer]() mutable {
                writer.pause();
                return std::move(event);
            });
            writer.entered.wait();
            for (unsigned i = 0; i < 16; ++i) send(stream,"B");
            paused(stream);
            if (disconnect) {
                stream.disconnect();
                stream.disconnect();
                CHECK(stream.delivery() == Status::output_failure);
            } else {
                CHECK(session.life.cancel());
                expect(stream,18,"",Status::cancelled);
            }
            CHECK(!stream.try_pull() && !session.life.cancel());
            CHECK(stream.state().status == Status::cancelled);
            paused(stream);
        });
        CHECK(!session.pool.claimed() && result.committed_ids == 17);
        CHECK(result.terminal == Status::cancelled);
        CHECK(result.delivery == (disconnect ? Status::output_failure : Status::ok));
        // The same session must be reusable before the writer returns.
        const auto next = session.run([](Stream& stream) {
            send(stream,"Z");
            expect(stream,1,"Z");
            expect(stream,2,"",Status::length_limit);
            CHECK(!stream.try_pull());
        },1);
        CHECK(next.status() == Status::length_limit && !session.pool.claimed());
    } catch (...) {
        writer.resume.count_down();
        throw;
    }
    writer.resume.count_down();
    const auto first = held.get();
    CHECK(first.sequence == 1 && first.event.status == Status::ok && first.event.text == "A");
}

void slot_budget() {
    Session session;
    const auto result = session.run([](Stream& stream) {
        for (char c = 'a'; c <= 'p'; ++c) send(stream,std::string(1,c));
        paused(stream);
        expect(stream,1,"a");
        const auto ticket = issue(stream,"q");
        CHECK(ticket);
        paused(stream); // The last slot belongs to this private ticket.
        CHECK(stream.commit(*ticket));
        paused(stream);
        for (unsigned i = 2; i <= 17; ++i)
            expect(stream,i,std::string(1,static_cast<char>('a'+i-1)));
        CHECK(!stream.try_pull());
        send(stream,"r");
        expect(stream,18,"r");
        expect(stream,19,"",Status::length_limit);
        CHECK(!stream.try_pull() && stream.state().status == Status::length_limit);
    },18);
    CHECK(result.status() == Status::length_limit && result.committed_ids == 18);
}

void byte_budget() {
    // 65,280 bytes with a free slot is an abstract credit boundary. Fifteen
    // physical slots hold at most 61,440 bytes. Exercise the same deficit live.
    const Credits credits(65536,512);
    CHECK(!credits.permits(1,65280,false));
    CHECK(!credits.permits(1,65025,false));
    CHECK(credits.permits(1,65024,false));
    CHECK(!credits.permits(0,0,false));
    rejects<std::invalid_argument>([]{ Credits{512,0}; });
    rejects<std::invalid_argument>([]{ Credits{511,512}; });
    rejects<std::invalid_argument>([]{ Credits{65537,1}; });
    rejects<std::invalid_argument>([]{ Credits{65536,4097}; });
    Session session;
    const auto result = session.run([](Stream& stream) {
        const std::string a(384,'A'), b(384,'B'), c(512,'C');
        send(stream,a);
        send(stream,b);
        paused(stream);
        CHECK(stream.state().committed_ids == 2 && stream.state().valid == 2);
        expect(stream,1,a);
        const auto ticket = issue(stream,c);
        CHECK(ticket);
        expect(stream,2,b); // Drain during private staging.
        CHECK(!stream.try_pull() && stream.commit(*ticket) && !stream.commit(*ticket));
        send(stream,c); // Exact fit of 512 queued + 512 reserved.
        expect(stream,3,c);
        expect(stream,4,c);
        expect(stream,5,"",Status::length_limit);
        CHECK(!stream.try_pull());
    },4,Credits{1024,512});
    CHECK(result.status() == Status::length_limit && result.committed_ids == 4);
}

void terminal_space(bool stop) {
    Session session;
    const auto result = session.run([&](Stream& stream) {
        for (unsigned i = 0; i < 14; ++i) send(stream,"x");
        send(stream,stop ? "x\xf0" : "x");
        paused(stream); // One free slot cannot cover text plus a terminal.
        expect(stream,1,"x");
        if (stop) send(stream,"",151645);
        else send(stream,"y");
        for (unsigned i = 2; i <= 15; ++i) expect(stream,i,"x");
        expect(stream,16,stop ? "\xef\xbf\xbd" : "y");
        expect(stream,17,"",stop ? Status::stopped : Status::length_limit);
        CHECK(!stream.try_pull());
    },stop ? 32 : 16);
    CHECK(result.status() == (stop ? Status::stopped : Status::length_limit));
    CHECK(result.committed_ids == (stop ? 15u : 16u));
}

void bound_violation() {
    Session session;
    const auto result = session.run([](Stream& stream) {
        send(stream,"A");
        CHECK(!issue(stream,"\xff")); // One raw byte renders as three.
        CHECK(stream.state().valid == 1 && !stream.state().active);
        expect(stream,1,"A");
        expect(stream,2,"",Status::output_failure);
        CHECK(!stream.try_pull());
    },3,Credits{8,2});
    CHECK(result.terminal == Status::output_failure && result.committed_ids == 1);
}

void disconnect_order() {
    Session session;
    const auto running = session.run([&](Stream& stream) {
        Gate decoder;
        auto worker = std::async(std::launch::async,[&]{ return issue(stream,"B",nullptr,&decoder); });
        decoder.entered.wait();
        stream.disconnect();
        const auto state = stream.state();
        const auto claim = session.pool.claimed();
        decoder.resume.count_down();
        CHECK(!worker.get() && claim && state.active && state.status == Status::cancelled);
        CHECK(!stream.state().active && !stream.state().valid && !stream.try_pull());
    });
    CHECK(!session.pool.claimed() && running.terminal == Status::cancelled);
    CHECK(!running.committed_ids && running.delivery == Status::output_failure);
    const auto ready = session.run([](Stream& stream) {
        const auto ticket = issue(stream,"C");
        stream.disconnect();
        CHECK(ticket && !stream.commit(*ticket) && !stream.try_pull());
        CHECK(!stream.state().active && !stream.state().valid);
    });
    CHECK(ready.terminal == Status::cancelled && !ready.committed_ids);
    const auto final = session.run([](Stream& stream) {
        send(stream,"D");
        stream.disconnect();
        CHECK(!stream.try_pull() && stream.state().status == Status::length_limit);
    },1);
    CHECK(final.terminal == Status::length_limit && final.committed_ids == 1);
    CHECK(final.delivery == Status::output_failure && !session.pool.claimed());
}
} // namespace

int main() try {
    stalled_writer(true);
    stalled_writer(false);
    std::puts("PASS stalled A, 16 queued, zero extra dispatch, disconnect or cancel, release and reuse before write returns");
    slot_budget();
    std::puts("PASS 16 one-byte slots, drain one, admit exactly one, ordered events and IDs");
    byte_budget();
    std::puts("PASS 65536 - 65280 < 512, live 256-byte deficit, drain while staged and exact fit");
    terminal_space(false);
    terminal_space(true);
    bound_violation();
    std::puts("PASS terminal space at limit and UTF-8 stop, oversized rendered output rolls back");
    disconnect_order();
    std::puts("PASS disconnect during decode, before commit and after length limit");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
