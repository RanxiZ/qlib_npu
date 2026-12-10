"""Two bounded mature-operator candidates. Use only after a run budget is approved."""
import torch
from torch.nn import functional as F


def mixed_fused_layer(x, weight_ih, weight_hh, bias_ih, bias_hh):
    """Keep MixedProjection GEMMs and combine gates/biases in the native cell."""
    previous = torch.npu.matmul.allow_hf32
    try:
        torch.npu.matmul.allow_hf32 = weight_ih.shape[1] == 64
        inputs = F.linear(x, weight_ih)
        hidden = x.new_zeros(x.shape[0], weight_hh.shape[1])
        sequence = []
        for gates in inputs.unbind(1):
            torch.npu.matmul.allow_hf32 = True
            recurrent = F.linear(hidden, weight_hh)
            torch.npu.matmul.allow_hf32 = previous
            hidden, _ = torch.ops.aten._thnn_fused_gru_cell(
                gates, recurrent, hidden, bias_ih, bias_hh
            )
            sequence.append(hidden)
        return torch.stack(sequence, dim=1)
    finally:
        torch.npu.matmul.allow_hf32 = previous


def vector_readout(hidden, weight, bias):
    """Compute the scalar readout with addmv while retaining the original parameters."""
    assert weight.shape == (1, hidden.shape[-1]) and bias.shape == (1,)
    return torch.addmv(bias.expand(hidden.shape[0]), hidden, weight[0])
