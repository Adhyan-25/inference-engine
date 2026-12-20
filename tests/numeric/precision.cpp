#include "../check.hpp"
#include "core/numeric/precision.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <thread>

using namespace inference::numeric;

static std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

// Decode the dyadic rational in FP64, independently of the storage bit shifts.
static float reference(unsigned word, unsigned fraction_bits, int bias) {
    const unsigned unit = 1u << fraction_bits;
    const unsigned exponent = (word & 0x7fffu) / unit;
    const unsigned digits = word % unit + (exponent ? unit : 0u);
    const int scale = static_cast<int>(exponent ? exponent : 1u) - bias -
                      static_cast<int>(fraction_bits);
    const double magnitude = std::ldexp(static_cast<double>(digits), scale);
    return static_cast<float>(word & 0x8000u ? -magnitude : magnitude);
}

static void check_encodings() {
    alignas(2) std::array<std::byte, 3> unaligned{};
    const auto bytes = std::span(unaligned).subspan(1);
    rejects<std::invalid_argument>([&]{ read_bf16_le(bytes.first(1)); });
    rejects<std::invalid_argument>([&]{ read_bf16_le(unaligned); });

    for (unsigned word = 0; word <= 0xffffu; ++word) {
        bytes[0] = static_cast<std::byte>(word & 255u);
        bytes[1] = static_cast<std::byte>(word >> 8);
        if ((word & 0x7f80u) == 0x7f80u) {
            rejects<std::domain_error>([&]{ read_bf16_le(bytes); });
        } else {
            CHECK(bits(read_bf16_le(bytes)) == bits(reference(word, 7, 127)));
        }

        const auto half = static_cast<std::uint16_t>(word);
        if ((word & 0x7c00u) == 0x7c00u) {
            rejects<std::domain_error>([&]{ from_half(half); });
        } else {
            const float expected = reference(word, 10, 15);
            CHECK(bits(from_half(half)) == bits(expected));
            CHECK(to_half(expected) == half);
        }
    }

    const std::array weight{std::byte{0x81}, std::byte{0xbf}};
    CHECK(to_half(read_bf16_le(weight)) == 0xbc08u);
}

static void check_rounding() {
    for (const auto sign : {0u, 0x8000u}) {
        // Every adjacent finite pair has an exact FP32 midpoint. Also check
        // one FP32 step on either side, including normal/subnormal boundaries.
        for (unsigned lower = 0; lower < 0x7bffu; ++lower) {
            const float a = reference(sign + lower, 10, 15);
            const float b = reference(sign + lower + 1, 10, 15);
            const float tie = (a + b) / 2.0f;
            CHECK(to_half(std::nextafter(tie, a)) == sign + lower);
            CHECK(to_half(tie) == sign + lower + (lower & 1u));
            CHECK(to_half(std::nextafter(tie, b)) == sign + lower + 1);
        }

        const float direction = sign ? -1.0f : 1.0f;
        CHECK(to_half(direction * std::numeric_limits<float>::denorm_min()) == sign);
        CHECK(to_half(direction * 65504.0f) == sign + 0x7bffu);
        CHECK(to_half(std::nextafter(direction * 65520.0f, 0.0f)) == sign + 0x7bffu);
        for (float magnitude : {65520.0f, 65536.0f, std::numeric_limits<float>::max()})
            rejects<std::overflow_error>([&]{ to_half(direction * magnitude); });
        for (auto code : {0x7f800000u, 0x7fc00001u, 0x7f800001u})
            rejects<std::domain_error>([&]{ to_half(std::bit_cast<float>((sign << 16) | code)); });
    }
}

static void check_arithmetic() {
    volatile float smallest = std::numeric_limits<float>::min();
    volatile float subnormal = smallest * 0.5f;
    CHECK(bits(subnormal) == 0x00400000u);
    CHECK(bits(subnormal + subnormal) == bits(smallest));
    volatile float one = 1.0f;
    CHECK(bits(one + 0x1p-24f) == 0x3f800000u);
    CHECK(bits(one + 0x3p-24f) == 0x3f800002u);

    volatile float x = 1.0f + 0x1p-23f;
    volatile float y = 1.0f - 0x1p-23f;
    CHECK(x * y - 1.0f == 0.0f); // A fused result would be -2^-46.
    const float large = 0x1p30f;
    CHECK((large + one) - large == 0.0f);
}

#if defined(__x86_64__) || defined(_M_X64)
static void check_worker() {
    require_fp32();
    const unsigned initial = _mm_getcsr();
    for (int rounding : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        CHECK(std::fesetround(rounding) == 0);
        rejects<std::runtime_error>([]{ require_fp32(); });
        CHECK(std::fegetround() == rounding);
    }
    CHECK(std::fesetround(FE_TONEAREST) == 0);

    for (unsigned csr : {initial | _MM_FLUSH_ZERO_MASK, initial | _MM_DENORMALS_ZERO_MASK,
                         initial | _MM_ROUND_DOWN, initial & ~_MM_MASK_OVERFLOW}) {
        _mm_setcsr(csr);
        rejects<std::runtime_error>([]{ ScopedFp32 scope; });
        CHECK(_mm_getcsr() == csr);
        _mm_setcsr(initial);
    }

    const unsigned caller = (initial & ~_MM_EXCEPT_MASK) | _MM_EXCEPT_INEXACT;
    _mm_setcsr(caller);
    {
        ScopedFp32 scope;
        check_arithmetic();
        _mm_setcsr(caller | _MM_EXCEPT_DENORM);
    }
    CHECK(_mm_getcsr() == caller);
    rejects<std::overflow_error>([&]{
        ScopedFp32 scope;
        CHECK(std::fesetround(FE_UPWARD) == 0);
        _mm_setcsr(_mm_getcsr() | _MM_FLUSH_ZERO_MASK);
        to_half(65520.0f);
    });
    CHECK(std::fegetround() == FE_TONEAREST);
    CHECK(_mm_getcsr() == caller);
    _mm_setcsr(initial);
}
#endif

int main() {
#if defined(__x86_64__) || defined(_M_X64)
    check_worker();
    std::thread worker(check_worker);
    worker.join();
    require_fp32();
    check_encodings();
    check_rounding();
    std::puts("PASS 63488 finite halves, 65536 BF16 encodings, 63486 ties and neighbors, "
              "overflow, nonfinite rejection, worker FP controls and restoration");
#else
    rejects<std::runtime_error>([]{ require_fp32(); });
#endif
}
