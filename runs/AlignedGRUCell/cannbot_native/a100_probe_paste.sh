bash <<'GRU_RUN'
set -euo pipefail
q=/workspace/.model_device_queue/v1/run.py
tmp=$(mktemp)
trap 'rc=$?; rm -f -- "$tmp"; printf "GRU_A100_QUEUE_END status=%s\n" "$rc"' EXIT
echo GRU_A100_QUEUE_BEGIN
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$q" | sha256sum -c
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
export CUDA_VISIBLE_DEVICES="$uuid"
cat > "$tmp" <<'PYPROBE'
import ctypes as c, hashlib, json, torch
from torch.profiler import profile, ProfilerActivity
assert torch.__version__=="2.10.0a0+b4e4ee81d3.nv25.12" and torch.version.cuda=="13.1"
assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
torch.set_num_threads(1)
def make(shape,k):
    x=torch.arange(shape.numel(),dtype=torch.int64)
    v=(x*(53+k*12)+(x//67)*(173+k*7)+(x//1031)*193+k*113)%2047-1023
    return (v.float()*2.0**(-10 if k<=3 else -13)).reshape(shape).cuda()
def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
inputs=[make(torch.Size(s),k) for k,s in enumerate([(800,192),(800,192),(800,64),(192,),(192,),(800,64)],1)]
i,g,h,bi,bg,dy=inputs
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
    y,ws=torch.ops.aten._thnn_fused_gru_cell(i,g,h,bi,bg)
    torch.cuda.synchronize()
assert ws.shape==(800,320) and all(v.is_contiguous() and v.dtype==torch.float32 for v in inputs)
r,z,n,prev,t=ws.chunk(5,1)
ir,iz,ix=i.chunk(3,1); gr,gz,gx=g.chunk(3,1)
bir,biz,bix=bi.chunk(3); bgr,bgz,bgx=bg.chunk(3)
a=((ir+gr)+bir)+bgr
e=(-a).exp(); x=ix+bix
fma=c.CDLL("libm.so.6").fmaf; fma.argtypes=[c.c_float]*3; fma.restype=c.c_float
def fused(a,b,d):
    triples=zip(*(v.cpu().flatten().tolist() for v in (a,b,d)))
    return torch.tensor([fma(*v) for v in triples],dtype=torch.float32).reshape(800,64).cuda()
q=fused(r,t,x); product=r*t; split=x+product
f,s=q.tanh(),split.tanh()
za=1/(1+(-(((iz+gz)+biz)+bgz)).exp())
ra=1/(1+e); ya=fused(z,prev-n,n)
ids=[k*51199//31 for k in range(32)]
def bits(*t):
    return torch.stack(t,-1).reshape(-1,len(t)).cpu().contiguous().view(torch.int32)[ids].tolist()
counts={k:int((u.contiguous().view(torch.int32)==v.contiguous().view(torch.int32)).sum()) for k,u,v in
        [('r',ra,r),('z',za,z),('hn_bias',gx+bgx,t),('n_fma',f,n),('n_split',s,n),('y',ya,y)]}
kernels=sorted({e.name for e in prof.events() if str(e.device_type).endswith(".CUDA")})
print("GRU_N_BOUNDARY_BEGIN")
print(json.dumps(dict(inputs=list(map(sha,inputs)),native_hashes=dict(y=sha(y),workspace=sha(ws)),kernels=kernels,counts=counts,coords=ids,
 native_columns="r z n prev hn_bias y", native=bits(r,z,n,prev,t,y),aux_columns="reset_arg exp r in_bias hn_bias mul fma tanh_fma split tanh_split z y",
 aux=bits(a,e,ra,x,gx+bgx,product,q,f,split,s,za,ya),build=torch.__config__.show()),separators=(",",":")))
print("GRU_N_BOUNDARY_END")
PYPROBE
printf '%s  %s\n' b629c6db4ba8afe93fedc956f148481138b069fb12d6497a8520fce66d501db1 "$tmp" | sha256sum -c
python3 "$q" --kind gpu --index 5 --model GRU --task aligned-gru-n-boundary --task-seconds 90 -- python3 "$tmp"
GRU_RUN
