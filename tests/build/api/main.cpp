#include <inference/session.hpp>
#include <cstdio>
#include <type_traits>

int main() {
    using namespace inference;
    static_assert(!std::is_copy_constructible_v<SessionHandle>);
    static_assert(std::is_nothrow_invocable_v<decltype(cancel), Session&>);
    Request request{"Hello",Input::single_user,1};
    std::string copy;
    Output output = [&](const Event& event) {
        copy = event.text;
        return event.status == Status::ok;
    };
    if (!output({Status::ok,request.prompt}) || copy != "Hello") return 1;
    std::puts("PASS installed source API: request, event and callback");
}
