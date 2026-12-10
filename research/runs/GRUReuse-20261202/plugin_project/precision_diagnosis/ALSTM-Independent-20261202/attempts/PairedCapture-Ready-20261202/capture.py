"""Official numerical-role controlled fresh-state capture, no optimizer updates."""
import argparse,hashlib,json,sys,inspect,time
from pathlib import Path

def main():
 a=argparse.ArgumentParser();a.add_argument('--side',choices=['a100','npu'],required=True);a.add_argument('--config',required=True);a.add_argument('--out',required=True);x=a.parse_args()
 import torch,numpy as np,qlib
 from ruamel.yaml import YAML
 from qlib.contrib.model import pytorch_alstm_ts as mod
 from qlib.utils import init_instance_by_config
 from normal_loss_observer import collect_normal
 sha=lambda b:hashlib.sha256(b).hexdigest()
 def fp(t):return sha(t.detach().cpu().contiguous().numpy().tobytes())
 def manifest(net):return {k:{n:[str(v.dtype),list(v.shape),fp(v)] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
 config=Path(x.config);expected={'a100':('e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4','74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'),'npu':('5d3cace4c247e74e5bca0c10f18effba0b5472cad6cca0effb36145badc6c601','24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897')}
 assert (sha(config.read_bytes()),sha(Path(mod.__file__).read_bytes()))==expected[x.side]
 if x.side=='a100':
  assert torch.__version__=='2.10.0a0+b4e4ee81d3.nv25.12' and torch.backends.cudnn.version()==91700
  assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0)
  torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 else:
  import torch_npu,os
  assert torch_npu.__version__=='2.10.0.post4' and os.environ.get('MODEL_DEVICE_QUEUE_OWNER')=='ALSTM'
  torch.npu.matmul.allow_hf32=False
 cfg=YAML(typ='safe',pure=True).load(config.read_text());qlib.init(**cfg['qlib_init']);model=init_instance_by_config(cfg['task']['model']);dataset=init_instance_by_config(cfg['task']['dataset'])
 out=Path(x.out);out.mkdir(parents=True,exist_ok=False)
 class Done(Exception):pass
 def first(loader):
  assert model.seed==20261123 and not model.train_optimizer.state
  net=model.ALSTM_model.train();m=manifest(net);initial=sha(json.dumps(m,sort_keys=True).encode())
  assert initial=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
  data,weights=next(iter(loader));assert [fp(v) for v in (data,weights)]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
  features=data[:,:,:-1].float();labels=data[:,-1,-1]
  assert tuple(features.shape)==(800,20,20)
  # Independent local strict CPU reference, same actual params/data; never transmitted.
  import copy
  cpu=copy.deepcopy(net).cpu().train();cpu.zero_grad(set_to_none=True)
  identity=dict(run_id='fresh-controlled-pair',model_source_sha256=expected[x.side][1],checkpoint_tensor_manifest=m,input_manifest=[fp(data),fp(weights)],loss_source_sha256=sha(inspect.getsource(type(model).loss_fn).encode()),runtime_manifest=dict(torch=torch.__version__,python=sys.executable,side=x.side),mode='train')
  def observed(model_net,f,y,w):
   taps={};handles=[];node_inputs={}
   for name,module in [('P',model_net.net.fc_in),('X',model_net.net.act)]:
    def record(mod,args,out,n=name):
     taps[n]=out.detach().clone()
     node_inputs[n]=dict(input_hash=fp(args[0]),input_shape=list(args[0].shape),input_stride=list(args[0].stride()),parameter_hashes={k:fp(v) for k,v in mod.named_parameters()})
    handles.append(module.register_forward_hook(record))
   try:r=collect_normal(model_net,model.loss_fn,f,y,w,identity=identity)
   finally:
    for h in handles:h.remove()
   assert all(torch.isfinite(v).all() for v in [r['prediction'],r['loss'],r['H'],r['U_total'],*r['parameter_grads'].values(),*taps.values()])
   return r,taps,node_inputs
  # Execute actual same-weight/data CPU backward completely before native forward.
  ref,ref_taps,ref_nodes=observed(cpu,features.cpu(),labels.cpu(),weights.cpu())
  assert len(ref['parameter_grads'])==15
  r,taps,nodes=observed(net,features.to(model.device),labels.to(model.device),weights.to(model.device))
  arrays={n:t.detach().cpu().contiguous().numpy() for n,t in {**taps,**{k:r[k] for k in ['prediction','loss','H','Z','U_total','dZ']},**{'grad_'+k:v for k,v in r['parameter_grads'].items()}}.items()}
  np.savez(out/'actual.npz',**arrays)
  np.savez(out/'cpu_reference.npz',**{k:ref[k].cpu().numpy() for k in ['prediction','loss','H','Z','U_total','dZ']},**{k:v.cpu().numpy() for k,v in ref_taps.items()},**{'grad_'+k:v.cpu().numpy() for k,v in ref['parameter_grads'].items()})
  stats={}
  for k in ['P','X','prediction','H','U_total']:
   d=(taps[k] if k in taps else r[k]).detach().cpu().double()-(ref_taps[k] if k in ref_taps else ref[k]).double();stats[k]=dict(rms=float(d.square().mean().sqrt()),max=float(d.abs().max()))
  assert manifest(net)==m and not model.train_optimizer.state
  summary=dict(nodes=nodes,cpu_nodes=ref_nodes,Tanh_independent_cause='UNKNOWN: P may differ',cpu_preflight='actual same-state full Loss backward15grads finite passed before native',identity=identity,initial=initial,input_shape=list(features.shape),input_stride=list(features.stride()),stats=stats,loss=repr(float(r['loss'])),branch_U='UNKNOWN',updates=0,scope='fresh initial installed native ALSTM, not FIFO141 candidate; observer+local CPU reference, not A100/NPU direct comparison')
  (out/'summary.json').write_text(json.dumps(summary,default=str,indent=2));print('ALSTM_CAPTURE_RESULT',json.dumps(summary,default=str),flush=True);raise Done
 model.train_epoch=first
 try:model.fit(dataset)
 except Done:return
 raise RuntimeError('first real training batch not reached')
if __name__=='__main__':main()
