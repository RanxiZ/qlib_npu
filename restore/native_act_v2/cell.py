"""FP32 Ascend cell prototype. Projection precision belongs to the caller."""
import ctypes
from pathlib import Path

import torch

from runpy import run_path

activation_tables = run_path(str(Path(__file__).with_name("activation_tables.py")))["activation_tables"]


def projection(x, weight):
    """Caller supplies the model's precision scope. Bias belongs to the cell."""
    return torch.nn.functional.linear(x, weight)


def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("libaligned_gru.so")))
    for name, count in (("fwd", 8), ("bwd", 5)):
        fn = getattr(lib, f"launch_aligned_{name}")
        fn.argtypes = [ctypes.c_void_p] * count + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        fn.restype = None
    lib.launch_bias_sum.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_bias_sum.restype = None
    return lib


def _launch(name, tensors, shape):
    rows, width = shape
    blocks = min(32, (rows * width + 255) // 256)
    stream = torch.npu.current_stream(tensors[0].device)
    getattr(_lib, f"launch_aligned_{name}")(
        *(x.data_ptr() for x in tensors), rows, width, blocks, stream.npu_stream
    )


def forward(i, g, h, bi, bg):
    global _lib
    if _lib is None:
        _lib = _library()
    assert h.ndim == 2 and h.shape[0] > 0 and h.shape[1] == 64
    n, w = h.shape
    assert i.shape == g.shape == (n, 3*w) and bi.shape == bg.shape == (3*w,)
    assert all(x.dtype == torch.float32 and x.device == h.device for x in (i,g,h,bi,bg))
    assert h.device.type == "npu"
    args = tuple(x.contiguous() for x in (i,g,h,bi,bg))
    y = torch.empty_like(args[2])
    saved = h.new_empty(n, 5*w)
    _launch("fwd", (*args, y, saved, activation_tables(h.device)), h.shape)
    return y, saved


def backward(dy, saved):
    n, w = dy.shape
    assert dy.dtype == saved.dtype == torch.float32 and dy.device == saved.device
    assert dy.device.type == "npu" and saved.shape == (n, 5*w)
    di, dg = (dy.new_empty(n, 3*w) for _ in range(2))
    dh = dy.new_empty(n,w)
    _launch("bwd", (dy.contiguous(),saved.contiguous(),di,dg,dh), dy.shape)
    groups = {800: 1, 16000: 250, 5207: 82}.get(n)
    if groups is None:
        return di, dg, dh, di.sum(0), dg.sum(0)
    bi, bg = (dy.new_empty(192) for _ in range(2))
    si, sg = ((bi, bg) if groups == 1 else tuple(dy.new_empty(groups, 192) for _ in range(2)))
    stream = torch.npu.current_stream(dy.device)
    _lib.launch_bias_sum(*(x.data_ptr() for x in (di, dg, si, sg, bi, bg)), n, groups, stream.npu_stream)
    return di, dg, dh, bi, bg


class AlignedGRUCell(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i,g,h,bi,bg):
        y, saved = forward(i,g,h,bi,bg)
        ctx.save_for_backward(saved)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        saved, = ctx.saved_tensors
        return backward(dy,saved)


_lib = None
