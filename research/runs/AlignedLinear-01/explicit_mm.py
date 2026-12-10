"""Inference-only FP32 external projection via the installed ACLNN ABI."""
import ctypes as c
from contextlib import contextmanager

import torch

ptr, u64, i64, i32 = c.c_void_p, c.c_uint64, c.c_int64, c.c_int32
acl = c.CDLL('libnnopbase.so')
op = c.CDLL('libopapi.so')
acl.aclCreateTensor.argtypes = [c.POINTER(i64), u64, i32, c.POINTER(i64), i64,
                                i32, c.POINTER(i64), u64, ptr]
acl.aclCreateTensor.restype = ptr
acl.aclDestroyTensor.argtypes = [ptr]
op.aclnnMmGetWorkspaceSize.argtypes = [ptr, ptr, ptr, c.c_int8, c.POINTER(u64), c.POINTER(ptr)]
op.aclnnMm.argtypes = [ptr, u64, ptr, ptr]


def describe(t, storage_shape):
    return {'shape': list(t.shape), 'storage_shape': list(storage_shape),
            'stride': list(t.stride()), 'offset': t.storage_offset()}


def _descriptor(view, storage):
    vec = i64 * 2
    handle = acl.aclCreateTensor(vec(*view.shape), 2, 0, vec(*view.stride()),
                                 view.storage_offset(), 2, vec(*storage.shape), 2,
                                 ptr(storage.data_ptr()))
    if not handle:
        raise RuntimeError('aclCreateTensor failed')
    return handle


def external_project(x, weight, bias, mode=4, layout='transpose', witness=None):
    if (torch.is_grad_enabled() or x.device.type != 'npu' or x.shape[-1] != 20
            or weight.shape != (64, 20) or bias.shape != (64,)
            or any(t.dtype != torch.float32 or t.device != x.device for t in (x, weight, bias))):
        raise ValueError('expected inference-only NPU FP32 Linear(20,64)')
    # Force a dedicated ND buffer if a contiguous slice retains a larger backing storage.
    left = x.contiguous().view(-1, 20)
    if left.storage_offset() or left.untyped_storage().nbytes() != left.numel()*4:
        left = left.clone()
    weights = weight.contiguous()
    if weights.storage_offset() or weights.untyped_storage().nbytes() != weights.numel()*4:
        weights = weights.clone()
    right = weights.T
    storage = weights
    if layout == 'contiguous':
        right = storage = right.contiguous()
    out = torch.empty((left.shape[0], 64), device=x.device, dtype=torch.float32)
    if witness is not None:
        witness.update(input=describe(x, (x.untyped_storage().nbytes()//4,)),
                       left=describe(left, left.shape), right=describe(right, storage.shape),
                       output=describe(out, out.shape), mode=mode, layout=layout)
    handles = []
    size, executor = u64(), ptr()
    try:
        for view, backing in ((left,left), (right,storage), (out,out)):
            handles.append(_descriptor(view, backing))
        rc = op.aclnnMmGetWorkspaceSize(*handles, mode, c.byref(size), c.byref(executor))
        if witness is not None:
            witness.update(workspace_rc=rc, workspace_bytes=size.value)
        if rc:
            raise RuntimeError(f'aclnnMmGetWorkspaceSize mode={mode} returned {rc}')
        workspace = torch.empty(size.value, device=x.device, dtype=torch.uint8)
        rc = op.aclnnMm(ptr(workspace.data_ptr()), size, executor,
                        ptr(torch.npu.current_stream().npu_stream))
        if witness is not None:
            witness['execute_rc'] = rc
        if rc:
            raise RuntimeError(f'aclnnMm mode={mode} returned {rc}')
        torch.npu.synchronize()
    finally:
        for handle in handles:
            acl.aclDestroyTensor(handle)
    return (out + bias).view(*x.shape[:-1], 64)


@contextmanager
def external_only(model, observations):
    layer = model.net.fc_in
    if type(layer) is not torch.nn.Linear:
        raise TypeError('external fc_in is not the expected Linear')
    had_override = "forward" in layer.__dict__
    original = layer.forward

    def forward(x):
        entry = {'batch': list(x.shape), 'dtype':str(x.dtype), 'device':str(x.device)}
        observations.append(entry)
        return external_project(x, layer.weight, layer.bias, mode=0, witness=entry)

    layer.forward = forward
    try:
        yield
    finally:
        if had_override:
            layer.forward = original
        else:
            del layer.forward
