// Finite SM80 candidate Tanh with the pinned MIT SFU-Sim fixed-point rules.
#pragma once

using Tables = __gm__ const int64_t*;
constexpr int ex2_base = 0;
constexpr int rcp_base = 192;
constexpr int square_base = 576;

union ActivationWord { float value; uint32_t bits; };

__aicore__ __simt_callee__ inline uint32_t act_bits(float value)
{
    ActivationWord word;
    word.value = value;
    return word.bits;
}

__aicore__ __simt_callee__ inline float act_float(uint32_t bits)
{
    ActivationWord word;
    word.bits = bits;
    return word.value;
}

__aicore__ __simt_callee__ inline uint32_t act_ex2(uint32_t input, Tables t)
{
    const unsigned exponent = (input >> 23) - 127;
    const unsigned fixed = ((input & 0x7fffff) | 0x800000u) << exponent;
    const unsigned whole = fixed >> 23;
    const unsigned index = (fixed >> 17) & 63u;
    const unsigned low = fixed & 0x1ffff;
    const int64_t sum = t[ex2_base + index + 128] + t[ex2_base + index + 64] * low
                       + t[ex2_base + index] * t[square_base + (low >> 2)];
    return (static_cast<uint32_t>(sum >> 15) | 0x3f000000u) + (whole << 23);
}

__aicore__ __simt_callee__ inline uint32_t act_rcp(uint32_t input, Tables t)
{
    const int exp_in = static_cast<int>(input >> 23) - 127;
    const unsigned fraction = input & 0x7fffff;
    const unsigned index = fraction >> 16;
    const unsigned low = fraction & 0xffff;
    const int64_t sum = t[rcp_base + index + 256] + t[rcp_base + index + 128] * low
                        + t[rcp_base + index] * t[square_base + (low >> 1)];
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

__aicore__ __simt_callee__ inline float native_tanh(float x, Tables t)
{
    if (uses_sm80_small_tanh(x)) {
        return sm80_small_tanh(x);
    }
    const uint32_t bits = act_bits(x);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
        return tanhf(x);
    }
    const float abs_x = act_float(magnitude);
    float value = 1.0f;
    if (abs_x < 9.010913848876953125f) {
        const float exponent = abs_x * 2.8853900432586669922f;
        const float denom = act_float(act_ex2(act_bits(exponent), t)) + 1.0f;
        value = fmaf(-2.0f, act_float(act_rcp(act_bits(denom), t)), 1.0f);
    }
    return act_float((act_bits(value) & 0x7fffffffu) | (bits & 0x80000000u));
}
