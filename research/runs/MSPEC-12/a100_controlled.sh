(
set -eu
echo ALSTM_MSPEC12_BEGIN
trap 'echo "ALSTM_MSPEC12_END status=$?"' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE NVIDIA_TF32_OVERRIDE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
/usr/bin/python - <<'PY'
import torch,hashlib
from pathlib import Path
paths=[p for p in Path('/tmp').glob('alstm10.*/E_local.pt') if 'RESULT PASS first_batch_only' in (p.parent/'probe.log').read_text()]
assert len(paths)==1,paths
v=torch.load(paths[0],map_location='cpu',weights_only=True)
X,W=v['X'].contiguous(),v['W'].contiguous()
sha=lambda t:hashlib.sha256(t.numpy().tobytes()).hexdigest()
assert sha(X)=='393acc0061203d83267541bcebd40700c0c97dedf03052553e5532b40126aa1a'
assert sha(W)=='0ccb386f78c8560e87355e311d734e446745fb64d86d43ab22bac89a71e2a1ac'
assert X.shape==(800,20,64) and W.shape==(192,64)
def rne(t):
    b=t.contiguous().view(torch.int32); u=b>>13; z=b&8191
    return ((u+((z>4096)|((z==4096)&((u&1)!=0))).int())*8192).view(torch.float32)
x,w=X.cuda().reshape(-1,64),W.cuda()
assert torch.isfinite(x).all() and torch.isfinite(w).all()
torch.backends.cuda.matmul.allow_tf32=True
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
    h=x@w.T; torch.cuda.synchronize()
print('PATH_H',sorted({k.name for e in pr.events() for k in e.kernels}))
torch.backends.cuda.matmul.allow_tf32=False
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
    n=x@w.T; r=rne(x)@rne(w).T; torch.cuda.synchronize()
print('PATH_N_R',sorted({k.name for e in pr.events() for k in e.kernels}))
ref=X.double().reshape(-1,64)@W.double().T
ids=torch.linspace(0,h.numel()-1,32,dtype=torch.int64)
print('IDENTITY',sha(X),sha(W),'no_bias_bridge',flush=True)
for tag,t in [('H',h),('N',n),('R',r)]:
    z=t.cpu().double(); delta=z-ref
    print('ARM',tag,'rms_max',float(delta.square().mean().sqrt()),float(delta.abs().max()),
          'coords',z.flatten()[ids].tolist(),'ref',ref.flatten()[ids].tolist(),flush=True)
print('RELATIVE_H_R',float((h.double()-r.double()).square().mean().sqrt()),'H_N',float((h.double()-n.double()).square().mean().sqrt()))
PY
)
