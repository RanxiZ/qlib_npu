"""Isolated route for the existing two-update ALSTM regression driver."""
from contextlib import contextmanager

from l1_input_rna import l1_training_projection


@contextmanager
def compare_paths(step, cell):
    original = step.path
    matmul = step.torch.npu.matmul

    @contextmanager
    def route(net, arm, observe=None):
        if arm == 'mspec07':
            with original(net, 'mspec07', observe):
                yield
            return
        if arm not in ('nativeact_v2', 'l1_input_rna') or matmul.allow_hf32 or matmul.cube_math_type is not None:
            raise ValueError('Unexpected ALSTM regression arm or precision state')
        old = step.npu_rnn.gru_layer_forward

        def fused(x, wi, wh, bi, bh):
            if wi is net.rnn.weight_ih_l0:
                try:
                    matmul.allow_hf32 = True
                    gates = step.F.linear(x, wi)
                finally:
                    matmul.allow_hf32 = False
            elif wi is net.rnn.weight_ih_l1:
                gates = l1_training_projection(x, wi) if arm == 'l1_input_rna' else step.F.linear(x, wi)
            else:
                raise ValueError('GRU input weight identity changed')
            hidden = x.new_zeros(x.shape[0], 64)
            states = []
            for gate in gates.unbind(1):
                hidden = cell.AlignedGRUCell.apply(gate, step.F.linear(hidden, wh), hidden, bi, bh)
                states.append(hidden)
            result = step.torch.stack(states, 1)
            if observe is not None:
                observe(result, x)
            return result

        step.npu_rnn.gru_layer_forward = fused
        try:
            yield
        finally:
            step.npu_rnn.gru_layer_forward = old
            assert not matmul.allow_hf32 and matmul.cube_math_type is None

    step.path = route
    try:
        yield
    finally:
        step.path = original
