#pragma once

#ifndef GRU_SIMT
#define GRU_SIMT
#endif

GRU_SIMT inline bool uses_sm80_small_tanh(float x)
{
    return x > -0.6f && x < 0.6f;
}

GRU_SIMT inline float sm80_small_tanh(float x)
{
    const float x2 = x * x;
    float polynomial = fmaf(x2, 0x1.01e104p-6f, -0.052303962409496307373f);
    polynomial = fmaf(x2, polynomial, 0.1331529766321182251f);
    polynomial = fmaf(x2, polynomial, -0.33332768082618713379f);
    const float correction = fmaf(x2, polynomial, 0.0f);
    return fmaf(x, correction, x);
}
