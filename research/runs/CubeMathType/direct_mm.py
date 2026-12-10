"""Compare torch.mm with the installed two-stage aclnnMm ABI on identical ND tensors."""
import ctypes as c
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch_npu

mode=int(sys.argv[1])
torch.set_num_threads(1)
torch_npu.npu.matmul.cube_math_type=torch_npu.npu.CubeMathType(mode)
state=torch.load('operands.pt',map_location='cpu',weights_only=True)
left=state['actual_X'].reshape(-1,64).contiguous().npu()
weight=state['W'].contiguous().npu()
right=weight.T
reference=state['actual_X'].reshape(-1,64).double() @ state['W'].double().T
out=torch.empty((left.shape[0],right.shape[1]),device=left.device)
ptr,u64,i64,i32=c.c_void_p,c.c_uint64,c.c_int64,c.c_int32
acl=c.CDLL('libnnopbase.so')
op=c.CDLL('libopapi.so')
acl.aclCreateTensor.argtypes=[c.POINTER(i64),u64,i32,c.POINTER(i64),i64,i32,c.POINTER(i64),u64,ptr]
acl.aclCreateTensor.restype=ptr
acl.aclDestroyTensor.argtypes=[ptr]
op.aclnnMmGetWorkspaceSize.argtypes=[ptr,ptr,ptr,c.c_int8,c.POINTER(u64),c.POINTER(ptr)]
op.aclnnMm.argtypes=[ptr,u64,ptr,ptr]

def desc(view,storage):
    vec=i64*2
    handle=acl.aclCreateTensor(vec(*view.shape),2,0,vec(*view.stride()),0,2,vec(*storage.shape),2,ptr(storage.data_ptr()))
    assert handle
    return handle

def stats(t,ref):
    cpu=t.detach().cpu().contiguous()
    d=cpu.double()-ref
    return {'sha':hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),'rms':float(d.square().mean().sqrt()),'max':float(d.abs().max())}

handles=[desc(left,left),desc(right,weight),desc(out,out)]
nbytes=u64()
executor=ptr()
wrapper=torch.mm(left,right)
torch.npu.synchronize()
try:
    rc=op.aclnnMmGetWorkspaceSize(*handles,mode,c.byref(nbytes),c.byref(executor))
    result={'mode':mode,'get_workspace_rc':rc,'torch_mm':stats(wrapper,reference)}
    if rc==0:
        workspace=torch.empty(nbytes.value,device=left.device,dtype=torch.uint8)
        rc=op.aclnnMm(ptr(workspace.data_ptr()),nbytes,executor,ptr(torch.npu.current_stream().npu_stream))
        result['execute_rc']=rc
        torch.npu.synchronize()
        if rc==0:
            result['direct_mm']=stats(out,reference)
finally:
    for handle in handles:
        acl.aclDestroyTensor(handle)
Path(f'direct_{mode}.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
