"""Single-threaded 950PR prototype. Wrap only the chosen model instance."""
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace

@contextmanager
def input_projection_only(cells, rnn, matmul):
    original = cells.gru_layer_forward
    linear = original.__globals__['F'].linear
    if matmul.allow_hf32:
        raise ValueError("Expected the native ALSTM FP32 baseline")
    def project(x, weight, bias):
        if x.ndim == 2:
            return linear(x, weight, bias)
        if x.ndim != 3 or x.shape[1:] != (20, 64):
            raise ValueError("Unexpected ALSTM input projection shape")
        try:
            matmul.allow_hf32 = True
            return linear(x, weight, bias)
        finally:
            matmul.allow_hf32 = False
    scoped = FunctionType(original.__code__, dict(original.__globals__, F=SimpleNamespace(linear=project)))
    def dispatch(x, wi, wh, bi, bh):
        layer = scoped if wi is rnn.weight_ih_l0 else original
        return layer(x, wi, wh, bi, bh)
    cells.gru_layer_forward = dispatch
    try:
        yield
    finally:
        cells.gru_layer_forward = original
        matmul.allow_hf32 = False
