import json, ctypes
import torch,torch_npu,triton,triton.language as tl
import importlib.metadata as md
@triton.jit
def gates(I,H,BI,BH,P,O,S,N:tl.constexpr,B:tl.constexpr):
    k=tl.program_id(0)*B+tl.arange(0,B)
    mask=k<N
    row=k//64; col=k%64
    a=tl.load(I+row*192+col,mask,0)+tl.load(BI+col,mask,0)
    b=tl.load(I+row*192+64+col,mask,0)+tl.load(BI+64+col,mask,0)
    c=tl.load(I+row*192+128+col,mask,0)+tl.load(BI+128+col,mask,0)
    d=tl.load(H+row*192+col,mask,0)+tl.load(BH+col,mask,0)
    e=tl.load(H+row*192+64+col,mask,0)+tl.load(BH+64+col,mask,0)
    f=tl.load(H+row*192+128+col,mask,0)+tl.load(BH+128+col,mask,0)
    r=1/(1+tl.exp(-(a+d))); z=1/(1+tl.exp(-(b+e)))
    q=c+r*f; n=2/(1+tl.exp(2*(-q)))-1
    p=tl.load(P+k,mask,0); delta=p-n
    out=tl.fma(z,delta,n)
    tl.store(O+k,out,mask)
    tl.store(S+k,r,mask);tl.store(S+N+k,z,mask);tl.store(S+2*N+k,n,mask);tl.store(S+3*N+k,delta,mask)
print('ENV',torch.__version__,torch_npu.__version__,triton.__version__,torch.npu.get_device_name(0),flush=True)
for name in ['triton','triton-ascend']:
    try:print('DIST',name,md.version(name),flush=True)
    except md.PackageNotFoundError:pass
torch.manual_seed(20261123)
i,h=[torch.randn(2,192,device='npu')*.1 for _ in range(2)]
bi,bh=[torch.randn(192,device='npu')*.1 for _ in range(2)]
p=torch.randn(2,64,device='npu')*.1
o=torch.empty_like(p);s=torch.empty(4*128,device='npu')
gates[(1,)](i,h,bi,bh,p,o,s,128,128,enable_fp_fusion=False)
torch.npu.synchronize()
assert torch.isfinite(o).all()
rr,zz,nn,dd=s.reshape(4,2,64).cpu()
lib=ctypes.CDLL(None);f=lib.fmaf;f.argtypes=[ctypes.c_float]*3;f.restype=ctypes.c_float
delta=p.cpu()-nn
expected=torch.tensor([f(float(a),float(b),float(c)) for a,b,c in zip(zz.flatten(),delta.flatten(),nn.flatten())]).reshape(2,64)
print('DELTA',torch.equal(dd,delta),float((dd-delta).abs().max()),flush=True)
print('BITS',[(int(a),int(b)) for a,b in zip(o.cpu().view(torch.int32).flatten(),expected.view(torch.int32).flatten()) if a!=b][:8],flush=True)
print('FMA_EXACT',torch.equal(o.cpu(),expected),'MAX',float((o.cpu()-expected).abs().max()),flush=True)
