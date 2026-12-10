import ctypes
from pathlib import Path
import torch
import torch.nn.functional as F
import torch_npu

library=ctypes.CDLL(str(Path(__file__).resolve().with_name("libtile.so")))
launch=library.launch_tile
launch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint]*4
launch.restype=None

def product(a,b):
    """FP32 A @ B. A and B are row-major logical matrices, including transposed views."""
    return grouped(a.unsqueeze(0),b.unsqueeze(0))[0]

def grouped(a,b):
    groups,m,k=a.shape
    gb,kb,n=b.shape
    assert groups==gb and k==kb and a.dtype==b.dtype==torch.float32 and a.device==b.device and a.device.type=="npu"
    mt,nt,kt=(m+15)//16,(n+15)//16,(k+7)//8
    left=F.pad(a,(0,kt*8-k,0,mt*16-m)).reshape(groups,mt,16,kt,8).permute(0,1,3,2,4).contiguous()
    right=F.pad(b.transpose(1,2),(0,kt*8-k,0,nt*16-n)).reshape(groups,nt,16,kt,8).permute(0,1,3,2,4).contiguous()
    out=torch.empty((groups,mt,nt,16,16),dtype=a.dtype,device=a.device)
    launch(torch.npu.current_stream().npu_stream,left.data_ptr(),right.data_ptr(),out.data_ptr(),mt,nt,kt,groups)
    return out.permute(0,1,3,2,4).reshape(groups,mt*16,nt*16)[:,:m,:n]

