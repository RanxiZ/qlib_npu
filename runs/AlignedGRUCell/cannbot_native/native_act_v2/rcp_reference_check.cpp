#include <cstdint>
#include <iostream>
#include "mufu_model.h"
#include "sm80_rcp_normal.h"

int main()
{
    unsigned seen = 0;
    unsigned differences = 0;
    // Sweep all 23 mantissa bits once, cycling the normal denominator exponents.
    for (uint32_t mantissa = 0; mantissa < (1u << 23); ++mantissa) {
        const uint32_t exponent = 129u + (mantissa % 25u);
        const uint32_t input = (exponent << 23) | mantissa;
        differences += sm80_rcp_positive_normal(input) != sfu_mufu_rcp(input);
        ++seen;
    }
    std::cout << "RCP_COMPARE count=" << seen << " differences=" << differences << '\n';
    return differences != 0;
}
