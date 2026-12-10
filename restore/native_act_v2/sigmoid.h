// Replay of SM80 gate instructions 0570–06b0 and 0730–0860.
#pragma once

__aicore__ __simt_callee__ inline uint32_t gate_ex2(uint32_t input, Tables t)
{
    const bool negative = (input >> 31) != 0;
    const int exponent = static_cast<int>((input >> 23) & 255u) - 127;
    if (exponent > 6) {
        return negative ? 0u : 0x7f800000u;
    }
    const unsigned mantissa = (input & 0x7fffff) | 0x800000u;
    const unsigned fixed = exponent >= 0 ? mantissa << exponent
        : (exponent < -23 ? 0u : mantissa >> -exponent);
    const unsigned fraction = fixed & 0x7fffff;
    const bool complement = negative && fraction != 0;
    const int whole = static_cast<int>(fixed >> 23);
    const int n = negative ? -whole - static_cast<int>(complement) : whole;
    const unsigned f = complement ? 0x7fffff - fraction : fraction;
    const unsigned index = f >> 17;
    const unsigned low = f & 0x1ffff;
    const int64_t sum = t[ex2_base + index + 128] + t[ex2_base + index + 64] * low
                       + t[ex2_base + index] * t[square_base + (low >> 2)];
    const unsigned bits = (static_cast<unsigned>(sum >> 15) | 0x3f000000u)
                          + (static_cast<unsigned>(n) << 23);
    return bits & 0x7f800000u ? bits : 0u;
}

__aicore__ __simt_callee__ inline int sigmoid_scale_exponent(float x)
{
    float clamped = fmaf(-x, act_float(0x3bbb989d), 0.5f);
    // FFMA.SAT clamps to [0,1]. Emulate the following round-towards-minus-inf
    // selection from exact FP32 mantissa bits, without an intermediate rounded multiply.
    if (clamped >= 1.0f) {
        return 126;
    }
    if (clamped <= 0.0f) {
        return -126;
    }
    const unsigned bits = act_bits(clamped);
    const int shift = 150 - static_cast<int>(bits >> 23);
    const unsigned mantissa = (bits & 0x7fffff) | 0x800000u;
    const unsigned whole = shift >= 32 ? 0u : (mantissa * 252u) >> shift;
    return static_cast<int>(whole) - 126;
}

__aicore__ __simt_callee__ inline float native_sigmoid(float x, Tables t)
{
    if ((act_bits(x) & 0x7fffffffu) > 0x7f800000u) {
        return x + x;
    }
    const int n = sigmoid_scale_exponent(x);
    const float s = act_float(static_cast<unsigned>(n + 127) << 23);
    float reduced = fmaf(-x, 1.4426950216293334961f, -static_cast<float>(n));
    reduced = fmaf(-x, 1.925963033500011079e-08f, reduced);
    const float denominator = fmaf(s, act_float(gate_ex2(act_bits(reduced), t)), 1.0f);
    const unsigned bits = act_bits(denominator);
    const unsigned exponent = bits >> 23;
    if (exponent >= 253u) {
        if (exponent == 255u) {
            return 0.0f;
        }
        // The CUDA slow path scales and rounds the positive subnormal reciprocal.
        // Compute the exact rounding in subnormal units without device FTZ.
        const unsigned mantissa = (bits & 0x7fffff) | 0x800000u;
        const uint64_t numerator = uint64_t{1} << (299u - exponent);
        const unsigned q = static_cast<unsigned>(numerator / mantissa);
        const unsigned remainder = static_cast<unsigned>(numerator % mantissa);
        return act_float(q + (2u * remainder > mantissa ||
                               (2u * remainder == mantissa && (q & 1u))));
    }
    const float reciprocal = act_float(act_rcp(bits, t));
    float residual = fmaf(denominator, reciprocal, -1.0f);
    if ((act_bits(residual) & 0x7fffffffu) < 0x00800000u) {
        residual = act_float(act_bits(residual) & 0x80000000u);
    }
    return fmaf(reciprocal, -residual, reciprocal);
}
