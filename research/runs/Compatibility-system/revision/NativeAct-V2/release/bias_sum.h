// Replay ATen strided FP32 sum with output_vec_size=4, blockDim=(32,4), vt0=4.
// CUDA reference: PyTorch v2.10.0 aten/src/ATen/native/cuda/Reduce.cuh.
#pragma once

__aicore__ __simt_callee__ inline float bias_partial(
    In input, int rows, int col, int group, int groups)
{
    float lanes[4];
    for (int lane = 0; lane < 4; ++lane) {
        float accum[4] = {};
        int row = group * 4 + lane;
        const int stride = groups * 4;
        for (; row + 3 * stride < rows; row += 4 * stride) {
            accum[0] += input[row * 192 + col];
            accum[1] += input[(row + stride) * 192 + col];
            accum[2] += input[(row + 2 * stride) * 192 + col];
            accum[3] += input[(row + 3 * stride) * 192 + col];
        }
        for (int i = 0; i < 4 && row < rows; ++i, row += stride) {
            accum[i] += input[row * 192 + col];
        }
        lanes[lane] = ((accum[0] + accum[1]) + accum[2]) + accum[3];
    }
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(threads)
void BiasPartials(In di, In dg, Out si, Out sg, int rows, int groups, int block, int blocks)
{
    for (int k = block * threads + AscendC::Simt::GetThreadIdx<0>();
         k < 192 * groups; k += threads * blocks) {
        const int col = k % 192, group = k / 192;
        si[k] = bias_partial(di, rows, col, group, groups);
        sg[k] = bias_partial(dg, rows, col, group, groups);
    }
}

__aicore__ __simt_callee__ inline float combine_ctas(In partial, int col, int groups)
{
    float lanes[4] = {};
    for (int lane = 0; lane < 4; ++lane) {
        for (int group = lane; group < groups; group += 4) {
            lanes[lane] += partial[group * 192 + col];
        }
    }
    return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(threads)
void BiasMerge(In si, In sg, Out bi, Out bg, int groups)
{
    const int col = AscendC::Simt::GetThreadIdx<0>();
    if (col < 192) {
        bi[col] = combine_ctas(si, col, groups);
        bg[col] = combine_ctas(sg, col, groups);
    }
}

extern "C" __global__ __aicore__ void bias_partials(
    GM_ADDR di, GM_ADDR dg, GM_ADDR si, GM_ADDR sg, int rows, int groups)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::Simt::VF_CALL<BiasPartials>(AscendC::Simt::Dim3(threads), (In)di, (In)dg,
        (Out)si, (Out)sg, rows, groups, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
}

extern "C" __global__ __aicore__ void bias_merge(
    GM_ADDR si, GM_ADDR sg, GM_ADDR bi, GM_ADDR bg, int groups)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::Simt::VF_CALL<BiasMerge>(AscendC::Simt::Dim3(threads),
        (In)si, (In)sg, (Out)bi, (Out)bg, groups);
}

extern "C" void launch_bias_sum(void* di, void* dg, void* si, void* sg, void* bi, void* bg,
                                int rows, int groups, void* stream)
{
    const int blocks = groups == 1 ? 1 : 32;
    bias_partials<<<blocks, nullptr, stream>>>((GM_ADDR)di, (GM_ADDR)dg,
        (GM_ADDR)(groups == 1 ? bi : si), (GM_ADDR)(groups == 1 ? bg : sg), rows, groups);
    if (groups > 1) {
        bias_merge<<<1, nullptr, stream>>>((GM_ADDR)si, (GM_ADDR)sg, (GM_ADDR)bi, (GM_ADDR)bg, groups);
    }
}
