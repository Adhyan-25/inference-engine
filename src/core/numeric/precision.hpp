#pragma once

#include <bit>
#include <cfenv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || (__FINITE_MATH_ONLY__ > 0)
#error "Scalar reference requires strict floating-point semantics"
#endif

namespace inference::numeric {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24);

// Stored weights and cache entries must be finite. Inspect the encoding before
// constructing a float so even a signaling NaN never enters FP arithmetic.
inline float read_bf16_le(std::span<const std::byte> bytes) {
    if (bytes.size() != 2) throw std::invalid_argument("expected one BF16 element");
    const auto bits = (std::to_integer<std::uint32_t>(bytes[1]) << 24) |
                      (std::to_integer<std::uint32_t>(bytes[0]) << 16);
    if ((bits & 0x7f800000u) == 0x7f800000u)
        throw std::domain_error("nonfinite BF16");
    return std::bit_cast<float>(bits);
}

inline float from_half(std::uint16_t half) {
    const std::uint32_t sign = (half & 0x8000u) << 16;
    std::uint32_t exponent = (half >> 10) & 31u;
    std::uint32_t fraction = half & 0x3ffu;
    if (exponent == 31) throw std::domain_error("nonfinite FP16");
    if (exponent == 0) {
        if (!fraction) return std::bit_cast<float>(sign);
        // Subnormals start at exponent -14 with no implicit leading one.
        exponent = 127 - 14;
        while (fraction < 0x400u) {
            fraction <<= 1;
            --exponent;
        }
        fraction -= 0x400u;
    } else {
        exponent += 127 - 15;
    }
    return std::bit_cast<float>(sign | (exponent << 23) | (fraction << 13));
}

inline std::uint16_t to_half(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const int exponent = static_cast<int>((bits >> 23) & 255u) - 127;
    if (exponent == 128) throw std::domain_error("nonfinite FP32");
    // 65520 is the midpoint between the largest finite half and 2^16.
    if ((bits & 0x7fffffffu) >= std::bit_cast<std::uint32_t>(65520.0f))
        throw std::overflow_error("FP16 overflow");
    if (exponent < -25) return sign;

    const auto significand = (bits & 0x7fffffu) | 0x800000u;
    // Keep eleven significant bits, fewer for subnormals with a fixed 2^-24 step.
    const int shift = exponent < -14 ? -1 - exponent : 13;
    auto rounded = significand >> shift;
    const auto remainder = significand & ((1u << shift) - 1);
    const auto midpoint = 1u << (shift - 1);
    if (remainder > midpoint || (remainder == midpoint && (rounded & 1u))) ++rounded;

    // Add the retained leading bit into the exponent, including any rounding carry.
    const auto base = exponent < -14 ? 0u : static_cast<unsigned>(exponent + 14) << 10;
    return static_cast<std::uint16_t>(sign | (base + rounded));
}

// Call on the executing worker. The FP environment is local to each thread
// and a caller can change it between requests.
inline void require_fp32() {
#if defined(__x86_64__) || defined(_M_X64)
    const auto csr = _mm_getcsr();
    if ((csr & _MM_ROUND_MASK) != _MM_ROUND_NEAREST || std::fegetround() != FE_TONEAREST)
        throw std::runtime_error("FP32 requires round-to-nearest-even");
    if (csr & (_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK))
        throw std::runtime_error("FP32 requires gradual underflow and subnormal inputs");
    if ((csr & _MM_MASK_MASK) != _MM_MASK_MASK)
        throw std::runtime_error("FP32 requires masked floating-point exceptions");
#else
    throw std::runtime_error("FP32 environment checks unavailable on this architecture");
#endif
}

// Scope the entire scalar job, including exception paths. Save MXCSR explicitly
// because the C environment need not preserve all hardware status flags.
class ScopedFp32 {
    std::fenv_t previous_;
#if defined(__x86_64__) || defined(_M_X64)
    unsigned csr_;
#endif

public:
    ScopedFp32() {
        require_fp32();
#if defined(__x86_64__) || defined(_M_X64)
        csr_ = _mm_getcsr();
#endif
        if (std::fegetenv(&previous_) != 0) throw std::runtime_error("cannot save FP environment");
    }
    ScopedFp32(const ScopedFp32&) = delete;
    ScopedFp32& operator=(const ScopedFp32&) = delete;

    ~ScopedFp32() {
        std::fesetenv(&previous_);
#if defined(__x86_64__) || defined(_M_X64)
        _mm_setcsr(csr_);
#endif
    }
};

} // namespace inference::numeric
