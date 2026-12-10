"""Unexecuted production-only scalar readout candidate; no parameter changes."""
from contextlib import contextmanager
import torch

@contextmanager
def scalar_readout_addmv(model):
    layer=model.fc_out
    assert layer.out_features==1 and layer.in_features==128
    original=layer.forward
    def forward(x):
        assert x.ndim==2 and x.shape[1]==128
        return torch.addmv(layer.bias.expand(x.shape[0]),x,layer.weight[0]).unsqueeze(-1)
    layer.forward=forward
    try:
        yield
    finally:
        layer.forward=original
