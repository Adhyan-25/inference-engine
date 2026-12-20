#pragma once
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    __FILE__ ": check failed: " #expr); } while (false)

template<class Exception, class F>
void rejects(F&& attempt) {
    try { attempt(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("expected rejection");
}
