"""Installable GSPEC16 dispatch; frozen GRU_NPU training lifecycle is inherited.

No global function replacement and no parameter initialization in the wrapper.
The HF32 backend flag is process global: device execution must remain exclusive.
"""
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .GRU_NPU import GRU_NPU
from . import npu_rnn


def _project(x, weight, bias):
    torch.npu.matmul.allow_hf32 = weight.shape[1] == 64
    return F.linear(x, weight, bias)


# Same code object and globals as the frozen elementwise implementation,
# with only its private F.linear binding replaced (formal.py's construction).
_elementwise = FunctionType(
    npu_rnn.gru_layer_forward.__code__,
    dict(npu_rnn.gru_layer_forward.__globals__, F=SimpleNamespace(linear=_project)),
)


def _mixed_fused_layer(x, weight_ih, weight_hh, bias_ih, bias_hh):
    """Verbatim arithmetic/order from Acceleration/candidates.py."""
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


def _layer(phase, *args):
    assert not torch.npu.matmul.allow_hf32
    try:
        return (_mixed_fused_layer if phase == 'train' else _elementwise)(*args)
    finally:
        torch.npu.matmul.allow_hf32 = False


class GSPEC16Network(nn.Module):
    """Reuse the original network's modules in their original registration order."""
    def __init__(self, original):
        super().__init__()
        self.rnn = original.rnn
        self.fc_out = original.fc_out
        self.d_feat = original.d_feat
        self.phase = None
        self.train(original.training)

    def forward(self, x):
        if x.device.type != 'npu':
            # CPU only supports the original native CPU path for preflight.
            out = npu_rnn.rnn_forward(self.rnn, x)
        else:
            out = x
            for layer in range(self.rnn.num_layers):
                if layer > 0 and self.rnn.dropout > 0 and self.rnn.training:
                    out = F.dropout(out, p=self.rnn.dropout)
                out = _layer(
                    self.phase, out,
                    getattr(self.rnn, f'weight_ih_l{layer}'),
                    getattr(self.rnn, f'weight_hh_l{layer}'),
                    getattr(self.rnn, f'bias_ih_l{layer}'),
                    getattr(self.rnn, f'bias_hh_l{layer}'),
                )
        return self.fc_out(out[:, -1, :]).squeeze(-1)


class GRU_GSPEC16(GRU_NPU):
    """GSPEC16 NPU model; constructor retains the parent's NPU-only guard."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.GRU_model = GSPEC16Network(self.GRU_model)
        self._gspec16_eval_calls = 0

    @contextmanager
    def _phase(self, name):
        previous = self.GRU_model.phase
        self.GRU_model.phase = name
        try:
            yield
        finally:
            self.GRU_model.phase = previous

    def train_epoch(self, data_loader):
        with self._phase('train'):
            return super().train_epoch(data_loader)

    def test_epoch(self, data_loader):
        calls = getattr(self, '_gspec16_eval_calls', 0)
        name = 'train_eval' if calls % 2 == 0 else 'valid'
        self._gspec16_eval_calls = calls + 1
        with self._phase(name):
            return super().test_epoch(data_loader)

    def predict(self, dataset, segment='test'):
        with self._phase('predict'):
            return super().predict(dataset, segment)
