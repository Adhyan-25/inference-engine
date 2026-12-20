#include "runtime/output/queue.hpp"
#include "inference/events.hpp"
#include "../check.hpp"
#include <cstdio>
#include <vector>

using namespace inference;
using output::Queue;
constexpr std::string_view emoji = "\xf0\x9f\x98\x80";
const std::string replacement(text::Utf8::replacement);

static void commit(Queue& q, std::string_view bytes, Status after = Status::ok) {
    auto prepared = q.prepare(bytes, after);
    CHECK(prepared && q.publish(std::move(*prepared)));
}

static void expect(Queue& q, std::uint64_t sequence, std::string_view bytes, Status status = Status::ok) {
    const auto item = q.pop();
    CHECK(item && item->sequence == sequence && item->event.status == status);
    CHECK(item->event.text == bytes && bytes.size() <= Queue::slot_bytes);
    CHECK((status == Status::ok) == !bytes.empty());
}

static void split() {
    Queue q;
    commit(q, "Hi \xf0");
    commit(q, "\x9f");
    commit(q, "\x98");
    CHECK(q.size() == 1 && q.committed_ids() == 3);
    commit(q, "\x80!");
    commit(q, "");
    CHECK(q.committed_ids() == 5);
    auto end = q.prepare_finish(Status::stopped);
    CHECK(end && q.status() == Status::ok && q.size() == 2);
    CHECK(q.publish(std::move(*end)));
    CHECK(!q.finish(Status::cancelled) && !q.prepare("late"));
    std::vector<Event> events;
    Delivery client([&](const Event& event) { events.push_back(event); return true; });
    unsigned n = 0;
    while (auto next = q.pop()) {
        CHECK(next->sequence == ++n);
        auto& event = next->event;
        if (event.status == Status::ok) client.text(std::move(event.text));
        else client.finish(event.status);
    }
    CHECK(events.size() == 3 && events[0].text == "Hi " && events[1].text == std::string(emoji) + "!");
    CHECK(events[2].text.empty() && events[2].status == Status::stopped);
    CHECK(client.status() == q.status() && q.status() == Status::stopped && q.committed_ids() == 5);
}

static void malformed() {
    Queue q;
    commit(q, "\xe2\x82");
    commit(q, "A\x80\xc0\xaf\xed\xa0\x80\xf4\x90\x80\x80");
    std::string suffix;
    for (unsigned i = 0; i < 10; ++i) suffix += replacement;
    expect(q, 1, replacement + "A" + suffix);
    commit(q, "\xe0\xa0\x80\xed\x9f\xbf\xf4\x8f\xbf\xbf");
    expect(q, 2, "\xe0\xa0\x80\xed\x9f\xbf\xf4\x8f\xbf\xbf");
    commit(q, "\xf0\x9f");
    CHECK(q.finish(Status::stopped));
    expect(q, 3, replacement);
    expect(q, 4, "", Status::stopped);
    CHECK(!q.pop());

    Queue limited;
    commit(limited, "ok\xc2", Status::length_limit);
    expect(limited, 1, "ok" + replacement);
    expect(limited, 2, "", Status::length_limit);
    CHECK(limited.committed_ids() == 1 && !limited.pop());

    Queue cancelled;
    commit(cancelled, "read\xe2");
    expect(cancelled, 1, "read");
    auto late = cancelled.prepare("\x82\xac");
    CHECK(late && cancelled.finish(Status::cancelled));
    CHECK(!cancelled.publish(std::move(*late)));
    expect(cancelled, 2, "", Status::cancelled);
    CHECK(cancelled.committed_ids() == 1 && !cancelled.pop());
}

static void credits() {
    const std::string full(4096, 'a');
    Queue q;
    commit(q, std::string(4095, 'b') + std::string(emoji));
    expect(q, 1, std::string(4095, 'b'));
    expect(q, 2, emoji);
    commit(q, std::string(15 * 4096, 'a') + "\xf0");
    CHECK(q.available() == 1);
    CHECK(!q.prepare("\x9f\x98\x80", Status::length_limit));
    CHECK(!q.finish(Status::stopped));
    CHECK(q.committed_ids() == 2 && q.status() == Status::ok && q.size() == 15);
    expect(q, 3, full);
    commit(q, "\x9f\x98\x80", Status::length_limit);
    CHECK(q.available() == 0);
    for (unsigned i = 4; i <= 17; ++i) expect(q, i, full);
    expect(q, 18, emoji);
    expect(q, 19, "", Status::length_limit);
    CHECK(!q.pop() && q.committed_ids() == 3);

    Queue blocked;
    CHECK(!blocked.prepare(std::string(65537, 'x')));
    CHECK(!blocked.prepare(std::string(22000, '\xff')));
    CHECK(!blocked.pop() && blocked.committed_ids() == 0);
    for (unsigned i = 0; i < 16; ++i) commit(blocked, full);
    CHECK(!blocked.available() && !blocked.prepare("!"));
    CHECK(blocked.finish(Status::cancelled));
    CHECK(blocked.size() == 1 && blocked.committed_ids() == 16);
    expect(blocked, 17, "", Status::cancelled);
    CHECK(!blocked.pop() && blocked.status() == Status::cancelled);
}

static void stale() {
    Queue q, other;
    auto old = q.prepare("uncommitted");
    auto next = q.prepare("new");
    CHECK(old && next && !q.pop());
    CHECK(!q.publish(std::move(*old)));
    auto unrelated = other.prepare("different");
    CHECK(unrelated && !other.publish(std::move(*next)));
    CHECK(q.publish(std::move(*next)) && !q.publish(std::move(*next)));
    auto tail = q.prepare("tail");
    expect(q, 1, "new");
    CHECK(tail && q.publish(std::move(*tail)));
    expect(q, 2, "tail");
    CHECK(q.committed_ids() == 2 && !other.pop());
    CHECK(other.finish(Status::stopped));
    expect(other, 1, "", Status::stopped);
    CHECK(other.committed_ids() == 0 && !other.pop());
    std::optional<Queue> slot(std::in_place);
    auto retired = slot->prepare("retired");
    slot.emplace();
    auto fresh = slot->prepare("fresh");
    CHECK(retired && fresh && !slot->publish(std::move(*retired)));
    CHECK(slot->publish(std::move(*fresh)));
    expect(*slot, 1, "fresh");
}

int main() {
    split();
    malformed();
    credits();
    stale();
    std::puts("PASS UTF-8 carry, replacement, cancellation, ID counts, 16 x 4096 credits, stale publication and single terminal");
}
