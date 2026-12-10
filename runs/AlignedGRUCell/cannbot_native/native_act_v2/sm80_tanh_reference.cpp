// Host-only replay of the observed finite SM80 candidate-tanh instruction path.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include "mufu_model.h"
#include "sm80_small_tanh.h"

static float as_float(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t as_bits(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float reference(float x)
{
    if (uses_sm80_small_tanh(x)) {
        return sm80_small_tanh(x);
    }
    const float magnitude = std::fabs(x);
    if (magnitude >= 9.010913848876953125f) {
        return std::copysign(1.0f, x);
    }
    const float exponent = magnitude * 2.8853900432586669922f;
    const float exp2 = as_float(sfu_mufu_ex2(as_bits(exponent)));
    const float denominator = exp2 + 1.0f;
    const float reciprocal = as_float(sfu_mufu_rcp(as_bits(denominator)));
    return std::copysign(std::fma(-2.0f, reciprocal, 1.0f), x);
}

int main()
{
    int coordinate;
    uint32_t bits;
    while (std::cin >> std::dec >> coordinate >> std::hex >> bits) {
        const float x = as_float(bits);
        if (!std::isfinite(x)) {
            return 2;
        }
        std::cout << std::dec << coordinate << ' ' << std::hex
                  << std::setfill('0') << std::setw(8) << bits << ' '
                  << std::setw(8) << as_bits(reference(x)) << '\n';
    }
    return std::cin.eof() ? 0 : 3;
}
