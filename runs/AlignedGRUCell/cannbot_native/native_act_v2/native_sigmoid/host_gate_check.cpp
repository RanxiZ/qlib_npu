// Check the device sigmoid source against frozen SM80 gate witnesses on CPU.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#define __aicore__
#define __simt_callee__
#define __gm__
#include "sm80_small_tanh.h"
#include "activation.h"
#include "sigmoid.h"
#include "ex2_tables.h"
#include "rcp_tables.h"

static std::vector<int64_t> make_tables()
{
    std::vector<int64_t> result;
    for (auto p : {ex2_curvature, ex2_slope, ex2_intercept}) {
        result.insert(result.end(), p, p + 64);
    }
    for (auto p : {rcp_curvature, rcp_slope, rcp_intercept}) {
        result.insert(result.end(), p, p + 128);
    }
    for (unsigned k = 0; k < 32768u; ++k) {
        unsigned sum = 0;
        for (unsigned bit = 0; bit < 15; ++bit) {
            if (k & (1u << bit)) {
                sum += (k & (0x7fffu << (14 - bit))) << bit;
            }
        }
        result.push_back(sum >> 15);
    }
    return result;
}

static float witness_value(unsigned k, unsigned key)
{
    const int x = static_cast<int>((k * (53 + key * 12) + (k / 67) * (173 + key * 7)
                                    + (k / 1031) * 193 + key * 113) % 2047) - 1023;
    return std::ldexp(static_cast<float>(x), key <= 3 ? -10 : -13);
}

int main()
{
    const auto tables = make_tables();
    for (unsigned point = 0; point < 32; ++point) {
        const unsigned coordinate = point * 51199 / 31;
        const unsigned row = coordinate / 64;
        unsigned col = coordinate % 64;
        std::cout << coordinate;
        for (int gate = 0; gate < 2; ++gate, col += 64) {
            const unsigned i = row * 192 + col;
            const float x = ((witness_value(i, 1) + witness_value(i, 2))
                             + witness_value(col, 4)) + witness_value(col, 5);
            std::cout << ' ' << act_bits(native_sigmoid(x, tables.data()));
        }
        std::cout << '\n';
    }
}
