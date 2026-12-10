import collections,json,torch,torch_npu,torchair
from pathlib import Path
from qlib.contrib.model.npu_rnn import gru_layer_forward
from torch_npu.profiler import profile,ProfilerActivity
torch.manual_seed(20261123)
def seq(x,*p):
    return gru_layer_forward(gru_layer_forward(x,*p[:4]),*p[4:])
args=[torch.randn(800,20,64,device='npu',requires_grad=True)]
for layer in range(2):
    args.extend(torch.randn(shape,device='npu').mul_(0.03).requires_grad_() for shape in [(192,64),(192,64),(192,),(192,)])
cfg=torchair.CompilerConfig()
cfg.debug.graph_dump.type='py'
compiled=torch.compile(seq,backend=torchair.get_npu_backend(compiler_config=cfg),fullgraph=True)
def run():
    y=compiled(*args)
    return torch.autograd.grad(y.sum(),args)
run()
torch.npu.synchronize()
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU]) as prof:
    grads=run()
    torch.npu.synchronize()
prof.export_chrome_trace('trace.json')
events=json.loads(Path('trace.json').read_text())
if isinstance(events,dict):events=events['traceEvents']
hardware={str(e['pid']) for e in events if e.get('name')=='process_name' and 'Ascend Hardware' in str(e.get('args'))}
print('HARDWARE',collections.Counter(e['name'] for e in events if str(e.get('pid')) in hardware and e.get('ph')=='X').most_common(70))
print('GRADS',[tuple(g.shape) for g in grads])
