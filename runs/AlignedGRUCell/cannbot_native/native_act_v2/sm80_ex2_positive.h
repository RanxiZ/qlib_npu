// Positive normal domain used by the finite GRU Tanh exponential.
// Coefficients and fixed-point rule from the MIT-licensed SFU-Sim implementation.
#pragma once

#include <cstdint>
#include "ex2_tables.h"
#include "sm80_rcp_normal.h"

// Precondition: IEEE FP32 x in [1, 32).
inline uint32_t sm80_ex2_positive(uint32_t input)
{
    const unsigned exponent = (input >> 23) - 127;
    const unsigned fixed = ((input & 0x7fffff) | 0x800000u) << exponent;
    const unsigned whole = fixed >> 23;
    const unsigned index = (fixed >> 17) & 63u;
    const unsigned low = fixed & 0x1ffff;
    const int64_t sum = ex2_intercept[index] + ex2_slope[index] * low
                       + ex2_curvature[index] * sm80_truncated_square(low >> 2);
    return (static_cast<uint32_t>(sum >> 15) | 0x3f000000u) + (whole << 23);
}
