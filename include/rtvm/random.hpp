#pragma once

#include <cstdint>
#include <random>

namespace rtvm {

// Random values that are the same on every platform.
// std::mt19937 itself is fully specified, but std::uniform_int_distribution and
// std::uniform_real_distribution are not: libc++ (macOS), libstdc++ (Linux) and MSVC turn the
// same generator output into different values. These helpers use only the generator's raw
// 32-bit output, so a seed means the same thing everywhere (and tests behave the same in CI).

// A uniform integer in [0, n), without modulo bias (rejection sampling). n must be > 0.
inline std::uint32_t uniformIndex(std::mt19937& rng, std::uint32_t n) {
    // Accept only values below the largest multiple of n that fits in 32 bits; then % n is
    // exactly uniform. At most one draw in two is rejected, usually far fewer.
    const std::uint64_t range = std::uint64_t{1} << 32;
    const std::uint64_t limit = range - range % n;
    std::uint64_t x;
    do {
        x = rng();
    } while (x >= limit);
    return static_cast<std::uint32_t>(x % n);
}

// A uniform real number in [lo, hi), with 32 bits of resolution.
inline double uniformReal(std::mt19937& rng, double lo, double hi) {
    constexpr double kTwoTo32 = 4294967296.0;
    return lo + (hi - lo) * (static_cast<double>(rng()) / kTwoTo32);
}

}  // namespace rtvm
