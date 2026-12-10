#!/usr/bin/env bash
set -euo pipefail
gpu=${A100_GPU:-5}
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
command -v nvcc >/dev/null
while :; do
    pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [ -z "$pids" ]; then break; fi
    echo "等待 A100 $uuid 空闲" >&2
    sleep 10
done
python3 - <<'PYTHON'
"""Single-cell boundary probe. Native states and auxiliary recomputations are distinct."""
import ctypes
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import hashlib
import torch

def controlled(rows):
    def make(shape, key):
        n = 1
        for v in shape:
            n *= v
        x = torch.arange(n, dtype=torch.int64)
        v = (((x * (53+key*12) + (x//67)*(173+key*7) + (x//1031)*193 + key*113) % 2047)-1023)
        return (v.to(torch.float32) * (2.0**(-10 if key <= 3 else -13))).reshape(shape)
    return [make(s,k) for k,s in enumerate([(rows,192),(rows,192),(rows,64),(192,),(192,),(rows,64)],1)]


def fingerprint(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


# Mirror the source expression and distinguish contraction from activation.
# The installed original is always called separately for validation.
BODY = r"""
    int row=k/64, col=k%64, gate=row*192+col;
    float a=((i[gate]+g[gate])+bi[col])+bg[col];
    float b=((i[gate+64]+g[gate+64])+bi[col+64])+bg[col+64];
    float r=1.0f/(1.0f+expf(-a)), z=1.0f/(1.0f+expf(-b));
    float x=i[gate+128]+bi[col+128], t=g[gate+128]+bg[col+128];
    float q=fmaf(r,t,x);
    float n=tanhf(q);
    float rn=ws[row*320+col], tn=ws[row*320+256+col];
    float q_fixed=fmaf(rn,tn,x), product=rn*tn, q_split=x+product;
    float* v=out+k*14;
    v[0]=a; v[1]=r; v[2]=x; v[3]=t; v[4]=q; v[5]=n;
    v[6]=z; v[7]=fmaf(z,h[k]-n,n);
    v[8]=expf(-a); v[9]=product; v[10]=q_fixed;
    v[11]=tanhf(q_fixed); v[12]=q_split; v[13]=tanhf(q_split);
"""
CUDA = r"""
#include <cuda_runtime.h>
#include <cmath>
__global__ void probe(const float* i,const float* g,const float* h,const float* bi,
    const float* bg,const float* ws,float* out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=51200) return;
""" + BODY + r"""
}
extern "C" int launch(void* i,void* g,void* h,void* bi,void* bg,void* s,void* out,void* stream) {
    probe<<<200,256,0,(cudaStream_t)stream>>>((float*)i,(float*)g,(float*)h,
        (float*)bi,(float*)bg,(float*)s,(float*)out);
    return cudaGetLastError();
}
"""
COLS = ("reset_arg","r_aux","in_bias","hn_bias_aux","candidate_arg_aux","n_aux",
        "z_aux","y_aux","exp_aux","mul_fixed_r","fma_fixed_r","tanh_fma_fixed_r",
        "split_fixed_r","tanh_split_fixed_r")
NATIVE = ("r","z","n","previous","hn_bias","y")

def build(platform, directory):
    path = Path(directory)
    src = path / ('probe.cu' if platform == 'cuda' else 'probe.asc')
    dst = path / 'probe.so'
    src.write_text(CUDA if platform == 'cuda' else ASC)
    cmd = ["nvcc","-arch=sm_80","--fmad=false","--ftz=false","--prec-div=true",
           "-Xcompiler","-fPIC","-shared","-O2"]
    subprocess.run([*cmd,str(src),'-o',str(dst)],check=True, stdout=sys.stderr)
    lib = ctypes.CDLL(str(dst))
    lib.launch.argtypes = [ctypes.c_void_p]*8
    lib.launch.restype = ctypes.c_int
    return lib

def bits(t):
    return t.detach().cpu().contiguous().view(torch.int32)

def main(platform):
    assert 'A100' in torch.cuda.get_device_name()
    assert torch.__version__ == '2.10.0a0+b4e4ee81d3.nv25.12' and torch.version.cuda == '13.1'
    sync = torch.cuda.synchronize
    stream = torch.cuda.current_stream().cuda_stream
    args = [v.to(platform) for v in controlled(800)]
    x = args[:5]
    dy = args[5]
    y, saved = torch.ops.aten._thnn_fused_gru_cell(*x)
    assert saved.shape == (800,320)
    assert all(t.dtype==torch.float32 and t.is_contiguous() for t in (*x,dy,y,saved))
    out = torch.empty((51200,len(COLS)),device=platform,dtype=torch.float32)
    with tempfile.TemporaryDirectory() as temp:
        lib = build(platform,temp)
        assert lib.launch(*(t.data_ptr() for t in (*x,saved,out)),stream)==0
        sync()
        aux = bits(out)
    native = bits(torch.stack((*saved.chunk(5,1),y),dim=-1).reshape(-1,6))
    matched = {}
    for label, field in (('r_aux','r'),('z_aux','z'),('n_aux','n'),('y_aux','y'),
                         ('hn_bias_aux','hn_bias'),('tanh_fma_fixed_r','n'),
                         ('tanh_split_fixed_r','n')):
        delta = aux[:,COLS.index(label)]!=native[:,NATIVE.index(field)]
        matched[label] = int((~delta).sum())
    # Stratified coordinates frozen before execution; disjoint interleaved holdout.
    coords = [i*51199//31 for i in range(32)]
    version = dict(torch=torch.__version__,torch_git=torch.version.git_version,
                   cuda=torch.version.cuda,
                   device=torch.cuda.get_device_name(),
                   nvcc=subprocess.check_output(['nvcc','--version'],text=True).splitlines()[-2])
    print("GRU_N_BOUNDARY_BEGIN")
    print(json.dumps(dict(platform=platform,rows=800,environment=version,
        inputs=[fingerprint(t) for t in args],
        native_hashes=dict(y=fingerprint(y),workspace=fingerprint(saved)),
        build_config=torch.__config__.show().replace('\n',' ') if platform=='cuda' else None,
        native_observed_columns=NATIVE, auxiliary_columns=COLS,
        match_counts_out_of_51200=matched, coords=coords,
        native_fp32_bits=native[coords].tolist(),auxiliary_fp32_bits=aux[coords].tolist())))
    print("GRU_N_BOUNDARY_END")

if __name__ == '__main__':
    main('cuda')
PYTHON
