"""Research override for the GSPEC-16 training forward, with ordinary autograd."""
import torch
from torch.nn import functional as F


def mixed_fused_layer(x, weight_ih, weight_hh, bias_ih, bias_hh):
    """Preserve the two input policies and L0 recurrent HF32."""
    width = weight_ih.shape[1]
    if width not in (20, 64) or weight_hh.shape != (192, 64):
        raise ValueError("Expected the frozen GRU layer widths and hidden size")
    previous = torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32 = width == 64
        inputs = F.linear(x, weight_ih)
        hidden = x.new_zeros(x.shape[0], weight_hh.shape[1])
        states = []
        for gates in inputs.unbind(1):
            torch.npu.matmul.allow_hf32 = width == 20
            recurrent = F.linear(hidden, weight_hh)
            torch.npu.matmul.allow_hf32 = previous
            hidden, _ = torch.ops.aten._thnn_fused_gru_cell(
                gates, recurrent, hidden, bias_ih, bias_hh
            )
            states.append(hidden)
        return torch.stack(states, dim=1)
    finally:
        torch.npu.matmul.allow_hf32 = previous
