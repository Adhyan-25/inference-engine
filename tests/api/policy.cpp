#include "runtime/session/request.hpp"
#include "../check.hpp"
#include <cstdio>
#include <fstream>

using namespace inference;

int main() {
    std::ifstream input("mini.json",std::ios::binary);
    const std::string json(std::istreambuf_iterator<char>{input},{});
    text::Codec codec(json);
    for (auto request : {Request{"",Input::raw,1}, Request{"Hello",Input::raw,0},
                         Request{"Hello",Input::single_user,-1}, Request{"\xff",Input::raw,1}})
        rejects<std::invalid_argument>([&]{ runtime::admit(request,codec); });
    CHECK(runtime::admit(Request{"Hello",Input::raw,1},codec).ids.size() == 1);
    text::check_budget(4095,1);
    rejects<std::invalid_argument>([]{ text::check_budget(4095,2); });
    rejects<std::invalid_argument>([]{ text::check_budget(SIZE_MAX,1); });

    std::vector<Event> events;
    auto collect = [&](const Event& event){ events.push_back(event); return true; };
    unsigned decodes = 0;
    auto decode = [&](uint32_t){ ++decodes; return std::string("Hello"); };
    for (auto stop : {151643u,151645u}) {
        Delivery output(collect);
        CHECK(runtime::deliver(output,stop,true,decode) == Status::stopped);
        CHECK(runtime::deliver(output,9707,false,decode) == Status::stopped);
        CHECK(output.finish(Status::cancelled) == Status::stopped);
        CHECK(events.size() == 1 && events[0].status == Status::stopped && events[0].text.empty());
        CHECK(decodes == 0);
        events.clear();
    }
    Delivery limit(collect);
    CHECK(runtime::deliver(limit,9707,true,decode) == Status::length_limit);
    CHECK(events.size() == 2 && events[0].status == Status::ok && events[0].text == "Hello");
    CHECK(events[1].text.empty() && events[1].status == Status::length_limit);
    for (auto status : {Status::cancelled,Status::invalid_input,Status::unsupported_profile,
                        Status::corrupt_artifact,Status::out_of_memory,Status::backend_failure,
                        Status::busy,Status::output_failure}) {
        events.clear();
        Delivery stream(collect);
        CHECK(stream.finish(status) == status);
        CHECK(stream.text("late") == status && stream.finish(Status::stopped) == status);
        CHECK(events.size() == 1 && events[0].status == status && events[0].text.empty());
    }
    Delivery disconnected([](const Event&){return false;});
    CHECK(disconnected.text("x") == Status::output_failure);
    CHECK(disconnected.finish(Status::stopped) == Status::output_failure);
    Delivery throwing([](const Event&) -> bool {throw 1;});
    CHECK(throwing.finish(Status::cancelled) == Status::output_failure);
    Delivery failure(collect);
    CHECK(runtime::deliver(failure,9707,false,[](auto) -> std::string {throw std::bad_alloc{};})
          == Status::out_of_memory);
    std::puts("PASS admission, 4096 boundary, first-token stops, terminal status and sink failures");
}
