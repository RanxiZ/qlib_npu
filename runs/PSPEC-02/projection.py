import torch
import torch.nn.functional as F


def round_operand(x):
    """Binary32 sign/exponent, 10 fraction bits, ties to even; preserve specials."""
    if x.dtype != torch.float32:
        raise TypeError(x.dtype)
    bits = x.contiguous().view(torch.int32)
    mag = bits & 0x7fffffff
    # Retain sign separately; rounding maximum finite magnitude can produce infinity.
    base = mag >> 13
    tail = mag & 8191
    advance = (tail > 4096) | ((tail == 4096) & ((base & 1) != 0))
    rounded = ((base + advance.int()) << 13) | (bits & -2147483648)
    return torch.where(mag >= 0x7f800000, bits, rounded).view(torch.float32)


@torch.no_grad()
def gru_layer_forward(x, wi, wh, bi, bh):
    if x.device.type != "npu" or torch.npu.matmul.allow_hf32:
        raise RuntimeError("requires NPU FP32 matmul")
    recurrent = round_operand(wh)
    sequence = F.linear(round_operand(x), round_operand(wi), bi)
    h = x.new_zeros(x.shape[0], wh.shape[1])
    states = []
    for inputs in sequence.unbind(1):
        ir, iz, inn = inputs.chunk(3, -1)
        hr, hz, hn = F.linear(round_operand(h), recurrent, bh).chunk(3, -1)
        r = (ir + hr).sigmoid()
        z = (iz + hz).sigmoid()
        h = (1-z)*(inn+r*hn).tanh()+z*h
        states.append(h)
    return torch.stack(states, 1)
