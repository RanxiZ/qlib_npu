#include <cstdint>
#include "sm80_ex2_positive.h"

extern "C" void reference_primitives(const uint32_t* input, uint32_t* output, int count, int op)
{
    for (int i = 0; i < count; ++i) {
        output[i] = op == 0 ? sm80_ex2_positive(input[i]) : sm80_rcp_positive_normal(input[i]);
    }
}
