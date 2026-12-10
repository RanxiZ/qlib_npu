import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu
from torch_npu.profiler import profile, ProfilerActivity
from torch.profiler import record_function

mode, hf, order = map(int, sys.argv[1:])
opt = torch_npu.npu.matmul
enum = torch_npu.npu.CubeMathType
if order:
    opt.cube_math_type = enum(mode)
    opt.allow_hf32 = bool(hf)
else:
    opt.allow_hf32 = bool(hf)
    opt.cube_math_type = enum(mode)
tag = f'{mode}_{hf}_{order}'
print('SETTINGS', tag, torch_npu.__version__, opt.cube_math_type, opt.allow_hf32, flush=True)
torch.set_num_threads(1)
data = torch.load('operands.pt', weights_only=True)
x, w, b, g = (data[k] for k in ('X', 'W', 'b', 'G'))
xd, wd, bd, gd = (t.double() for t in (x, w, b, g))
refs = dict(linear=xd @ wd.T + bd, mm=xd.reshape(-1,20) @ wd.T,
            addmm=xd.reshape(-1,20) @ wd.T + bd,
            dw=gd.reshape(-1,192).T @ xd.reshape(-1,20), db=gd.sum((0,1)))
x,w,b,g = (t.npu() for t in (x,w,b,g))
w.requires_grad_()
b.requires_grad_()
sync = torch.npu.synchronize
def linear():
    return torch.nn.functional.linear(x,w,b)
def grad(y):
    return torch.autograd.grad(y,(w,b),g)
ops = dict(linear=linear, mm=lambda: torch.mm(x.reshape(-1,20),w.detach().T),
           addmm=lambda: torch.addmm(b.detach(),x.reshape(-1,20),w.detach().T))
def measure(fn, prepare=lambda:None):
    times=[]
    for i in range(16):
        arg=prepare()
        sync()
        start=time.perf_counter_ns()
        fn(arg)
        sync()
        if i>=5: times.append((time.perf_counter_ns()-start)/1000)
    return statistics.median(times)
def summary(t,key):
    value=t.detach().cpu().contiguous()
    delta=value.double()-refs[key]
    return dict(sha=hashlib.sha256(value.numpy().tobytes()).hexdigest(),
                rms=delta.square().mean().sqrt().item(),max=delta.abs().max().item())
result=dict(tag=tag,cube=int(opt.cube_math_type),hf32=opt.allow_hf32,outputs={},median_us={},errors={})
for name,fn in ops.items():
    try:
        result['median_us'][name]=measure(lambda _:fn())
        if name=='linear':result['median_us']['backward']=measure(grad,linear)
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU],record_shapes=True) as pr:
            with record_function(name):
                out=fn()
                sync()
            if name=='linear':
                with record_function('fixed_G_backward'):
                    dw,db=grad(out)
                    sync()
        path=Path(f'{tag}_{name}.json')
        pr.export_chrome_trace(str(path))
        trace=json.loads(path.read_text())
        events=trace if isinstance(trace,list) else trace['traceEvents']
        hw={e['pid'] for e in events if e.get('name')=='process_name' and 'Ascend Hardware' in str(e.get('args'))}
        result.setdefault('kernels',{})[name]=sorted({e['name'] for e in events if e.get('pid') in hw and e.get('ph')=='X'})
        result.setdefault('host',{})[name]=sorted({e['name'] for e in events if str(e.get('name','')).startswith('aclnn')})
        result['outputs'][name]=summary(out,name)
        if name=='linear':
            result['outputs'].update(dw=summary(dw,'dw'),db=summary(db,'db'))
    except RuntimeError as exc:
        result['errors'][name]=str(exc)
print('RESULT',json.dumps(result),flush=True)
