"""Synthetic CPU check of restored full ALSTM; no native A100 Golden claim."""
import ast,copy,json,hashlib
from pathlib import Path
import torch
from torch import nn
from qlib.contrib.model import pytorch_alstm_ts as mod, npu_rnn
assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
assert hashlib.sha256(Path(npu_rnn.__file__).read_bytes()).hexdigest()=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
torch.set_num_threads(2);torch.manual_seed(20261123)
tree=ast.parse(Path(mod.__file__).read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ALSTMModel')
def expanded(rnn,x):
 for layer in range(rnn.num_layers):
  x=npu_rnn.gru_layer_forward(x,*[getattr(rnn,f'{name}_l{layer}') for name in ['weight_ih','weight_hh','bias_ih','bias_hh']])
 return x
def make(route):
 ns=dict(torch=torch,nn=nn,rnn_forward=route);exec(compile(ast.Module(body=[cls],type_ignores=[]),'<restored-ALSTMModel>','exec'),ns)
 return ns['ALSTMModel'](d_feat=20,hidden_size=64,num_layers=2,dropout=0)
a=make(lambda r,x:r(x)[0]); b=make(expanded);b.load_state_dict(a.state_dict())
opts=[torch.optim.Adam(n.parameters(),lr=.001) for n in [a,b]];rows=[]
for step in [1,2]:
 x=torch.randn(800,20,20); y=torch.randn(800,dtype=torch.float64); values=[]
 for net,opt in zip([a,b],opts):
  opt.zero_grad();pred=net(x);loss=((pred-y)**2).mean();loss.backward()
  assert len(list(net.parameters()))==15 and all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
  grads={k:v.grad.clone() for k,v in net.named_parameters()};torch.nn.utils.clip_grad_value_(net.parameters(),3.0);opt.step()
  assert len(opt.state)==15 and all(v['step'].item()==step for v in opt.state.values())
  values.append((pred.detach(),float(loss.detach()),grads))
 l,r=values;gradmax=max((l[2][k]-r[2][k]).abs().max().item() for k in l[2]); predmax=(l[0]-r[0]).abs().max().item()
 assert predmax<1e-4 and gradmax<1e-4
 rows.append(dict(step=step,pred_max=predmax,loss_native=l[1],loss_expanded=r[1],grad_max=gradmax,valid_gradient_groups=15,adam_states=15))
# Best epoch selection uses actual archived implementation: strict score comparison,
# deepcopy of state, load before save, and predict() consumes same model.
fit=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ALSTM');fns={n.name:ast.unparse(n) for n in fit.body if isinstance(n,ast.FunctionDef)}
assert 'copy.deepcopy(self.ALSTM_model.state_dict())' in fns['fit']
assert fns['fit'].index('self.ALSTM_model.load_state_dict(best_param)')<fns['fit'].index('torch.save(best_param, save_path)')
assert 'self.ALSTM_model(x)' in fns['predict']
print(json.dumps(dict(scope='CPU synthetic B800x20x20 two full ALSTM updates; not A100 compatibility verification; no device initialization',rows=rows,best_load_source_verified=True)))
