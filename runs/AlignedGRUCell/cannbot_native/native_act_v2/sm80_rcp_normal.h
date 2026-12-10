// Positive normal domain used by the finite GRU Tanh denominator.
// Arithmetic recovered from SFU-Sim's MIT-licensed sfu_mufu_rcp.
#pragma once

#include <cstdint>
#include "rcp_tables.h"

inline uint16_t sm80_truncated_square(uint32_t x)
{
    uint32_t acc = 0;
    for (unsigned bit = 0; bit < 15; ++bit) {
        if (x & (1u << bit)) {
            const unsigned skip = 14 - bit;
            acc += (x & (0x7fffu << skip)) << bit;
        }
    }
    return static_cast<uint16_t>(acc >> 15);
}

// Precondition: an FP32 denominator in [4, 2^27), positive and normal.
inline uint32_t sm80_rcp_positive_normal(uint32_t input)
{
    const int exp_in = static_cast<int>(input >> 23) - 127;
    const unsigned fraction = input & 0x7fffff;
    const unsigned index = fraction >> 16;
    const unsigned low = fraction & 0xffff;
    const int64_t sum = rcp_intercept[index] + rcp_slope[index] * low
                        + rcp_curvature[index] * sm80_truncated_square(low >> 1);
    const auto result = static_cast<uint32_t>(sum >> 15);
    const int msb = 31 - __builtin_clz(result);
    int exp_out = msb - 24 - exp_in;
    const int shift = msb - 23;
    unsigned significand;
    if (shift <= 0) {
        significand = result << -shift;
    } else {
        significand = result >> shift;
        const unsigned lower = result & ((1u << shift) - 1);
        const unsigned mid = 1u << (shift - 1);
        significand += lower > mid || (lower == mid && (significand & 1));
    }
    if (significand == 0x1000000u) {
        ++exp_out;
    }
    return (static_cast<uint32_t>(exp_out + 127) << 23) | (significand & 0x7fffff);
}
