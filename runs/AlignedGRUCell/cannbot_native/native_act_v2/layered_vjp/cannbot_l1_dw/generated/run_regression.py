"""Run only inside an ALREADY AUTHORIZED FIFO allocation; no scheduling/network code.
Operand NPZ: ih_source, ih_gate, hh_source, hh_gate, ih_native, hh_native.
Optional ih_coordinates/hh_coordinates [N,2] select predetermined witness coordinates.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch_npu
from wrapper import load_library, pack, l1_dw
from host_check import words

def reference(x):
    bits=x.contiguous().view(torch.int32)
    rounded=(((bits >> 13)+((bits & 0x1fff)>=0x1000).to(torch.int32)) << 13)
    return torch.where(torch.isfinite(x),rounded.view(torch.float32),x)

def error(a,b):
    d=(a.double()-b.double()).abs().flatten()
    return {'mae':d.mean().item(),'rms':d.square().mean().sqrt().item(),
            'p99':torch.quantile(d,0.99).item(),'max':d.max().item()}

def timed(fn, warmup, repeats):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    start=time.perf_counter()
    for _ in range(repeats): fn()
    torch.npu.synchronize()
    return (time.perf_counter()-start)*1000/repeats

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--operands',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--library',type=Path)
    ap.add_argument('--warmup',type=int,default=10)
    ap.add_argument('--repeats',type=int,default=50)
    args=ap.parse_args()
    if args.warmup<1 or args.repeats<1: raise ValueError('positive timing counts required')
    # Fail closed: caller configures the isolated process before invoking main.
    if torch.npu.matmul.allow_hf32 or torch.npu.matmul.cube_math_type is not None:
        raise RuntimeError('configure ordinary FP32 in the authorized isolated process')
    library=load_library(args.library)
    receipt={'status':'RUNNING','ordinary_fp32':True,'warmup':args.warmup,'repeats':args.repeats,'paths':{}}
    w=np.array(words(),dtype=np.uint32)
    a=torch.from_numpy(np.resize(w,16000*64).copy().view(np.float32).reshape(16000,64))
    b=torch.from_numpy(np.resize(w[::-1],16000*192).copy().view(np.float32).reshape(16000,192))
    aa,bb=pack(a.npu(),b.npu())
    for x,y in [(a,aa),(b,bb)]:
        assert torch.equal(reference(x).view(torch.int32),y.cpu().view(torch.int32)), 'packed bits mismatch'
    receipt['packed_special_bits']='PASS'
    with np.load(args.operands,allow_pickle=False) as data:
        for side in ['ih','hh']:
            s=torch.from_numpy(data[side+'_source'].copy())
            g=torch.from_numpy(data[side+'_gate'].copy())
            native=torch.from_numpy(data[side+'_native'].copy())
            assert s.shape==(16000,64) and g.shape==(16000,192) and native.shape==(192,64)
            assert s.dtype==g.dtype==native.dtype==torch.float32
            assert torch.isfinite(s).all() and torch.isfinite(g).all() and torch.isfinite(native).all()
            sn,gn=s.npu(),g.npu()
            rs,rg=pack(sn,gn)
            assert torch.equal(rs.cpu().view(torch.int32),reference(s).view(torch.int32))
            assert torch.equal(rg.cpu().view(torch.int32),reference(g).view(torch.int32))
            got=l1_dw(sn,gn).cpu()
            ref=reference(gn).T.matmul(reference(sn)).cpu()
            baseline=gn.T.matmul(sn).cpu()
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
            row={'candidate_vs_mature_rna':error(got,ref),'candidate_vs_native':error(got,native),
                 'fp32_vs_native':error(baseline,native),'pack_ms':timed(lambda:pack(sn,gn),args.warmup,args.repeats),
                 'dw_ms':timed(lambda:l1_dw(sn,gn),args.warmup,args.repeats),
                 'mature_rna_ms':timed(lambda:reference(gn).T.matmul(reference(sn)),args.warmup,args.repeats),
                 'fp32_ms':timed(lambda:gn.T.matmul(sn),args.warmup,args.repeats)}
            key=side+'_coordinates'
            if key not in data: raise ValueError('Missing predetermined 24 witness coordinates: '+key)
            if key in data:
                coords=data[key]
                assert coords.shape==(24,2) and np.issubdtype(coords.dtype,np.integer)
                assert ((coords[:,0]>=0)&(coords[:,0]<192)&(coords[:,1]>=0)&(coords[:,1]<64)).all()
                row['witness']=[{'coordinate':[int(i),int(j)],'candidate':got[i,j].item(),
                                 'native':native[i,j].item(),'abs_error':abs(got[i,j].item()-native[i,j].item())} for i,j in coords]
            receipt['paths'][side]=row
    root=Path(__file__).resolve().parent
    paths=list(root.glob('*.asc'))+list(root.glob('*.py'))+[root/'CMakeLists.txt',library,args.operands]
    receipt['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    receipt['versions']={'torch':torch.__version__,'torch_npu':torch_npu.__version__}
    receipt['status']='PASS'
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__': main()
