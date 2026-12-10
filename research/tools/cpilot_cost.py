import io,pickle,time,statistics,json,torch,torch_npu
class Reader(pickle.Unpickler):
 def find_class(self,m,n):
    if (m,n)==('torch.storage','_load_from_bytes'):return lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
    return super().find_class(m,n)
with open('npu_best.pkl','rb') as f:net=Reader(f).load().ALSTM_model
arms=[];torch.manual_seed(20261123)
for k in range(2):
 ps=[p.detach().npu().clone() for p in net.parameters()]
 for p in ps:p.grad=torch.ones_like(p)*.001
 arms.append((ps,torch.optim.Adam(ps,lr=.001)))
def step(k):
 ps,o=arms[k]
 if not k:o.step();return
 prev=torch._foreach_add(ps,0.);torch._foreach_zero_(ps);o.step();err=[o.state[p].setdefault('residual',torch.zeros_like(p)) if 'residual' not in o.state[p] else o.state[p]['residual'] for p in ps]
 y=torch._foreach_sub(ps,err);new=torch._foreach_add(prev,y);torch._foreach_copy_(err,torch._foreach_sub(torch._foreach_sub(new,prev),y));torch._foreach_copy_(ps,new)
for k in (0,1):
 for _ in range(4):step(k)
times=[[],[]]
for r in range(6):
 for k in ((0,1) if r%2==0 else (1,0)):
    torch.npu.synchronize();t=time.monotonic()
    for _ in range(32):step(k)
    torch.npu.synchronize();times[k].append((time.monotonic()-t)/32)
for k in (0,1):
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:step(k)
 print('PATH',k,sorted({e.key for e in prof.key_averages() if any(s in e.key.lower() for s in ('adam','foreach','addcdiv','copy_'))}))
print('ESTIMATE',json.dumps(dict(seconds_per_update=times,conditional_wall=348.340+7982*(statistics.median(times[1])-statistics.median(times[0])))))
