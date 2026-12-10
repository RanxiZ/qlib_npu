#include <cstdint>
#include <iostream>
#include "mufu_model.h"
#include "sm80_ex2_positive.h"

int main()
{
    unsigned differences = 0;
    // Sweep all 23 mantissa bits once, cycling the normal exponential exponents.
    for (uint32_t mantissa = 0; mantissa < (1u << 23); ++mantissa) {
        const uint32_t exponent = 127u + (mantissa % 5u);
        const uint32_t input = (exponent << 23) | mantissa;
        differences += sm80_ex2_positive(input) != sfu_mufu_ex2(input);
    }
    std::cout << "EX2_COMPARE count=8388608 differences=" << differences << '\n';
    return differences != 0;
}
