"""CPU serialization smoke test for writeback arithmetic; no training or dataset."""
import io,json,torch
torch.set_num_threads(1)
gen=torch.Generator().manual_seed(20261123)
shapes=[(128,1),(32,64),(64,)]
initial=[torch.randn(s,generator=gen) for s in shapes]
grads=[[torch.randn(s,generator=gen) for s in shapes] for _ in range(4)]
def arm():
    p=[v.clone() for v in initial];q=[torch.zeros_like(v) for v in p]
    return p,q,[torch.zeros_like(v) for v in p],torch.optim.Adam(q,lr=.001)
def step(a,gs):
    p,q,e,opt=a
    for w,g in zip(q,gs):w.grad=g.clamp(-3,3)
    opt.step(); y=torch._foreach_sub(q,e); new=torch._foreach_add(p,y)
    torch._foreach_copy_(e,torch._foreach_sub(torch._foreach_sub(new,p),y))
    torch._foreach_copy_(p,new);torch._foreach_zero_(q)
a=arm()
for gs in grads[:2]:step(a,gs)
buf=io.BytesIO();torch.save((a[0],a[2],a[3].state_dict()),buf)
def restore(keep):
    buf.seek(0);p,e,s=torch.load(buf,weights_only=True);b=arm()
    torch._foreach_copy_(b[0],p)
    if keep:torch._foreach_copy_(b[2],e)
    b[3].load_state_dict(s);return b
b,c=restore(True),restore(False)
for gs in grads[2:]:
    for t in (a,b,c):step(t,gs)
assert all(torch.equal(x,y) for i in (0,1,2) for x,y in zip(a[i],b[i]))
assert all(torch.equal(a[3].state[x][k],b[3].state[y][k]) for x,y in zip(a[1],b[1]) for k in ('step','exp_avg','exp_avg_sq'))
print(json.dumps(dict(cpu_exact=True,missing_residual_changed=sum(int((x!=y).sum()) for x,y in zip(a[0],c[0])),coordinates=sum(x.numel() for x in initial))))
