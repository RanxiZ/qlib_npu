"""Production-shape synthetic CPU integration; not A100/950PR precision proof."""
import ast,copy,json,hashlib,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from linked_layer import run_layer,ordinary_cell
from mature_l1_dw import l1_dw
from l1_input_rna import l1_training_projection

torch.set_num_threads(2);torch.manual_seed(20261123)
source=Path('pytorch_alstm_ts.py').read_text()
cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='ALSTMModel')
def layer(x,wi,wh,bi,bh,rna):
 gates=l1_training_projection(x,wi) if rna else F.linear(x,wi)
 h=x.new_zeros(800,64);states=[]
 for g in gates.unbind(1):h=ordinary_cell(g,F.linear(h,wh),h,bi,bh);states.append(h)
 return torch.stack(states,1)
def create(linked,roles):
 def rnn(r,x):
  for i in range(2):
   weights=[getattr(r,f'{k}_l{i}') for k in ['weight_ih','weight_hh','bias_ih','bias_hh']]
   x=run_layer(x,*weights,cell=ordinary_cell,roles=roles) if i==1 and linked else layer(x,*weights,i==1)
  return x
 ns=dict(nn=nn,torch=torch,rnn_forward=rnn)
 exec(compile(ast.Module(body=[cls],type_ignores=[]),'<restored-full-model>','exec'),ns)
 return ns['ALSTMModel'](d_feat=20,hidden_size=64,num_layers=2,dropout=0)
def independent(v):
 # Numeric FP64 dyadic rounding, independent of bit-word implementation.
 _,e=torch.frexp(v.double());step=torch.ldexp(torch.ones_like(v,dtype=torch.float64),e-11)
 return (torch.sign(v)*torch.floor(v.double().abs()/step+.5)*step).float()
def sha(v):return hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest()
def verify(roles,net,mode):
 params=dict(net.named_parameters()); info=[]
 for r in roles:
  x,g=r.operands();expected=independent(g).T.matmul(independent(x))
  assert torch.equal(r.output,expected),r.name
  if mode=='loss':assert torch.equal(params[r.name].grad,r.output)
  info.append(dict(role=r.name,source_shape=list(x.shape),gate_shape=list(g.shape),max_error=float((r.output-expected).abs().max()),pointer=r.output.data_ptr(),sha=sha(r.output)))
 # Original result retained, never clone a returned value to hide aliasing.
 a,b=[r.output for r in roles];assert a.data_ptr()+a.numel()*4<=b.data_ptr() or b.data_ptr()+b.numel()*4<=a.data_ptr()
 for order in [roles,roles[::-1]]:
  for r in order:
   x,g=r.operands();other=l1_dw(x,g,convert=True)
   assert torch.equal(other,r.output)
   assert [sha(v.output) for v in roles]==[v['sha'] for v in info]
 return info
roles=[];model=create(True,roles);control=create(False,[]);control.load_state_dict(model.state_dict())
x=torch.randn(800,20,20,requires_grad=True);xc=x.detach().clone().requires_grad_(True);u=torch.randn(800)
rng=torch.get_rng_state().clone();pred=model(x);before=control(xc);assert torch.equal(pred,before)
params=list(model.parameters());ctrl=list(control.parameters())
a=torch.autograd.grad(pred,[x,*params],u);b=torch.autograd.grad(before,[xc,*ctrl],u)
fixed=verify(roles,model,'fixedU')
for r in roles:assert torch.equal(a[1+list(dict(model.named_parameters())).index(r.name)],r.output)
# dX and all non-L1-weight gradients remain those of original FP32 VJP.
names=list(dict(model.named_parameters()));preserved=[]
for i,name in enumerate(names):
 if name not in ['rnn.weight_ih_l1','rnn.weight_hh_l1']:
  assert torch.equal(a[i+1],b[i+1]),name;preserved.append(name)
assert torch.equal(a[0],b[0]);assert torch.equal(rng,torch.get_rng_state())
for r in roles:r.close()
roles.clear();opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=False);updates=[]
for step in [1,2]:
 inputs=torch.randn(800,20,20);labels=torch.randn(800,dtype=torch.float64)
 start=time.monotonic();rng=torch.get_rng_state().clone();opt.zero_grad();pred=model(inputs);loss=(pred.double()-labels).square().mean();loss.backward()
 assert len(list(model.parameters()))==15 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 verified=verify(roles,model,'loss');raw={n:p.grad.clone() for n,p in model.named_parameters()}
 torch.nn.utils.clip_grad_value_(model.parameters(),3.)
 assert all(torch.equal(p.grad,raw[n].clamp(-3,3)) for n,p in model.named_parameters())
 old={r.name:dict(model.named_parameters())[r.name].detach().clone() for r in roles}
 opt.step();assert len(opt.state)==15 and all(s['step'].item()==step for s in opt.state.values())
 assert all(not torch.equal(old[r.name],dict(model.named_parameters())[r.name]) for r in roles)
 assert torch.equal(rng,torch.get_rng_state())
 updates.append(dict(step=step,loss=float(loss.detach()),roles=verified,valid_gradient_groups=15,adam_states=15,seconds=time.monotonic()-start))
 for r in roles:r.close()
 roles.clear()
print(json.dumps(dict(scope='Synthetic CPU complete ALSTM B800x20x20, ordinary-cell surrogate, not NativeAct AscendC execution or device precision',fixedU=fixed,unchanged_non_L1_weight_groups=preserved,dX_max_error=0,updates=updates,pass_all=True)))
# Execute the actual full_path installer with a CPU policy facade, not just run_layer.
from types import SimpleNamespace
from full_path import install
policy=SimpleNamespace(allow_hf32=False,cube_math_type=None)
sentinel=lambda *a:None
step=SimpleNamespace(path=sentinel,F=F,torch=SimpleNamespace(stack=torch.stack,npu=SimpleNamespace(matmul=policy)),npu_rnn=SimpleNamespace(gru_layer_forward=sentinel))
def dispatched(r,x):
 for i in range(2):x=step.npu_rnn.gru_layer_forward(x,*[getattr(r,f'{k}_l{i}') for k in ['weight_ih','weight_hh','bias_ih','bias_hh']])
 return x
ns=dict(nn=nn,torch=torch,rnn_forward=dispatched)
exec(compile(ast.Module(body=[cls],type_ignores=[]),'<full-path-model>','exec'),ns)
wrapped=ns['ALSTMModel'](d_feat=20,hidden_size=64,num_layers=2,dropout=0);wrapped.load_state_dict(control.state_dict())
audits=[]
with install(step,SimpleNamespace(AlignedGRUCell=SimpleNamespace(apply=ordinary_cell)),audits):
 with step.path(wrapped,'fullcompat_v1'):
  output=wrapped(x.detach());assert torch.equal(output,before.detach())
  output.square().mean().backward()
 assert len(audits)==1 and len(audits[0])==2
 verify(audits[0],wrapped,'loss')
assert step.path is sentinel and step.npu_rnn.gru_layer_forward is sentinel and not policy.allow_hf32
print(json.dumps(dict(actual_installer_cpu_route_passed=True,scope='CPU policy facade only, no device kernel',hooks_cleaned=True)))
