import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch_npu
from torch.nn import functional as F
from torch_npu.profiler import profile, ProfilerActivity
from torch.profiler import record_function

mode, hf32, order = sys.argv[1:]
tag = '_'.join(sys.argv[1:])
opts = torch_npu.npu.matmul
enum = torch_npu.npu.CubeMathType
def settings():
    mode = opts.cube_math_type
    return {'cube': None if mode is None else int(mode), 'hf32': opts.allow_hf32}

before = settings()
def set_cube():
    if mode != 'default':
        opts.cube_math_type = enum(int(mode))

if order == 'cube_last':
    opts.allow_hf32 = hf32 == 'on'
    set_cube()
else:
    set_cube()
    opts.allow_hf32 = hf32 == 'on'

torch.set_num_threads(1)
data = torch.load('operands.pt', map_location='cpu', weights_only=True)
def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

x, w, b, g, bridge = [data[k] for k in ('actual_X','W','b','G','X')]
xd,wd,bd,gd = [v.double() for v in (x,w,b,g)]
ref = {'linear': F.linear(xd,wd,bd), 'dx':gd@wd,
       'dw':gd.reshape(-1,192).T@xd.reshape(-1,64), 'db':gd.sum((0,1)),
       'mm':xd.reshape(-1,64)@wd.T, 'bridge':F.linear(bridge.double(),wd,bd)}
x,w,b,g,bridge = [t.npu() for t in (x,w,b,g,bridge)]
x.requires_grad_();w.requires_grad_();b.requires_grad_()
sync = torch.npu.synchronize

def forward():
    return F.linear(x,w,b)

def backward(y):
    return torch.autograd.grad(y,(x,w,b),g)

def measure(prepare, function):
    values=[]
    for i in range(17):
        arg=prepare()
        sync()
        start=time.perf_counter_ns()
        function(arg)
        sync()
        if i>=5:
            values.append((time.perf_counter_ns()-start)/1e3)
    return {'median_us':statistics.median(values),'min_us':min(values),'samples_us':values}

result=dict(tag=tag, version=torch_npu.__version__, before=before, after=settings(),
            inputs={k:sha(t) for k,t in data.items()}, outputs={}, timings={})
ops={'mm':lambda:torch.mm(x.detach().view(-1,64),w.detach().T),
     'bridge':lambda:F.linear(bridge,w.detach(),b.detach())}
for name,fn in {'linear':forward, **ops}.items():
    try:
        fn()
        sync()
        result['timings'][name]=measure(lambda:None,lambda _:fn())
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU], record_shapes=True) as pr:
            with record_function(name):
                out={name:fn()}
                sync()
            if name=='linear':
                with record_function('fixed_G_backward'):
                    out.update(zip(('dx','dw','db'),backward(out[name])))
                    sync()
        path=Path(f'{tag}_{name}.json')
        pr.export_chrome_trace(str(path))
        trace=json.loads(path.read_text())
        events=trace if isinstance(trace,list) else trace['traceEvents']
        hardware={str(e['pid']) for e in events if e.get('name')=='process_name' and 'Ascend Hardware' in str(e.get('args'))}
        kernels=Counter(e['name'] for e in events if str(e.get('pid')) in hardware and e.get('ph')=='X')
        result.setdefault('hardware',{})[name]=dict(kernels)
        for key,t in out.items():
            cpu=t.detach().cpu().contiguous()
            diff=cpu.double()-ref[key]
            rms=float(diff.square().mean().sqrt())
            scale=float(ref[key].square().mean().sqrt())
            result['outputs'][key]={'sha':sha(cpu), 'reference_sha':sha(ref[key]),'rms':rms,'max':float(diff.abs().max()),'relative_rms':rms/scale}
            if key=='bridge':
                ids=torch.linspace(0,cpu.numel()-1,32,dtype=torch.int64)
                result['outputs'][key]['coords']=cpu.flatten()[ids].tolist()
        if name=='linear':
            result['timings']['fixed_G_backward']=measure(forward,backward)
    except RuntimeError as exc:
        result.setdefault('errors',{})[name]=str(exc)
Path(f'{tag}.result.json').write_text(json.dumps(result,indent=2))
print(tag,result['after'], {k:v['sha'] for k,v in result['outputs'].items()},flush=True)
