"""Model wiring only. Preserve the existing forward and change only the L1 dW branch."""
import torch
from torch.nn import functional as F

from l1_dw_rna import l1_dw


def time_major(values):
    return values.transpose(0, 1).reshape(-1, values.shape[-1])


class _GateTap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, result, ticket):
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad, grad


class _WeightVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, sources, shape, count, compute, whole_sequence):
        ctx.sources = sources
        ctx.compute = compute
        ctx.whole_sequence = whole_sequence
        ctx.set_materialize_grads(False)
        # Broadcast views use one scalar of forward storage. Each outgoing edge
        # carries the actual corresponding projection adjoint to this node.
        zero = weight.new_zeros(())
        return tuple(zero.expand(shape) for _ in range(count))

    @staticmethod
    def backward(ctx, *grads):
        if len(ctx.sources) != len(grads) or any(g is None for g in grads):
            raise RuntimeError("Incomplete L1 projection adjoints")
        if ctx.whole_sequence:
            source, gate = time_major(ctx.sources[0]), time_major(grads[0])
        else:
            source, gate = torch.cat(ctx.sources), torch.cat(grads)
        return ctx.compute(source, gate), None, None, None, None, None


def run_layer(x, wi, wh, bi, bh, *, baseline, compute, cell=None, recurrent_hf32=True):
    if wi.shape[1] == 20 or compute is None:
        return baseline(x, wi, wh, bi, bh)
    if tuple(x.shape) != (800, 20, 64) or wi.shape != wh.shape or wi.shape != (192, 64):
        raise ValueError("Unexpected L1 training dimensions")
    use_npu = x.device.type == "npu"
    if use_npu:
        policy = torch.npu.matmul
        previous = policy.allow_hf32
    history = []
    (input_ticket,) = _WeightVJP.apply(wi, [x.detach()], (800, 20, 192), 1, compute, True)
    recurrent_tickets = _WeightVJP.apply(wh, history, (800, 192), 20, compute, False)
    wi_fixed, wh_fixed = wi.detach(), wh.detach()
    try:
        if use_npu:
            policy.allow_hf32 = True
        inputs = _GateTap.apply(F.linear(x, wi_fixed), input_ticket)
        hidden = x.new_zeros(800, 64)
        states = []
        if use_npu:
            policy.allow_hf32 = previous
        for gates, ticket in zip(inputs.unbind(1), recurrent_tickets):
            history.append(hidden.detach())
            if use_npu:
                policy.allow_hf32 = recurrent_hf32
            recurrent = F.linear(hidden, wh_fixed)
            if use_npu:
                policy.allow_hf32 = previous
            recurrent = _GateTap.apply(recurrent, ticket)
            hidden = (cell.apply(gates, recurrent, hidden, bi, bh) if cell is not None
                      else torch.ops.aten._thnn_fused_gru_cell(gates, recurrent, hidden, bi, bh)[0])
            states.append(hidden)
        return torch.stack(states, dim=1)
    finally:
        if use_npu:
            policy.allow_hf32 = previous


def rna_dw(source, grad):
    return l1_dw(source, grad, convert=True)
