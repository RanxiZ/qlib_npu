"""ALSTM A0 one real first batch plus controlled backward; ZERO updates."""
import json,os,copy
from pathlib import Path
from probe import CONFIG,WORK,torch,qlib,YAML,mod,sha,state,fingerprint,report,init_instance_by_config,profile,ProfilerActivity
from controlled import control,measurement

def kernels(prof):
 return [(e.name,e.input_shapes,[k.name for k in e.kernels]) for e in prof.events() if e.name in ('aten::_cudnn_rnn','aten::_cudnn_rnn_backward')]

def main():
 assert os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1'
 assert sha(CONFIG.read_bytes())=='e9acbd1e3b9e9061df13b9e90ce51ce456adaaed1a973dd42945a849c8060bb4'
 assert sha(Path(mod.__file__).read_bytes())=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'
 assert torch.__version__=='2.10.0a0+b4e4ee81d3.nv25.12' and torch.backends.cudnn.version()==91700
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 cfg=YAML(typ='safe',pure=True).load(CONFIG.read_text());qlib.init(**cfg['qlib_init'])
 model,dataset=(init_instance_by_config(cfg['task'][k]) for k in ('model','dataset'))
 class Done(Exception):pass
 def first(loader):
  net=model.ALSTM_model.train();initial=state(net)
  assert initial=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
  assert model.seed==20261123 and not model.train_optimizer.state
  data,w=next(iter(loader));assert [fingerprint(v) for v in (data,w)]==['4f017d79509eebe650c60dc35d298c77011071359d4a8903520184f8ae107400','e6b8b8a54e4eff0e6eac5d5ba655608355c51ab266ca8247c9c31f27b5a08c5c']
  incoming=data[:,:,:-1].to(model.device).float();label=data[:,-1,-1].to(model.device);w=w.to(model.device);taps={}
  handle=net.rnn.register_forward_hook(lambda _,a,out:taps.update(H=out[0],X=a[0]))
  try:
   with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
    pred=net(incoming);loss=model.loss_fn(pred,label,w)
    u,=torch.autograd.grad(loss,taps['H'],retain_graph=True)
    dw=torch.autograd.grad(taps['H'],tuple(net.rnn.parameters()),u,retain_graph=True)
    torch.cuda.synchronize()
  finally:handle.remove()
  assert fingerprint(taps['H'])=='bbfb6695cb666d0f0582c8f92d025642fda4b1c5af7e809c38d4d8e4993cce1f'
  assert fingerprint(u)=='949f58a93fc17da3cb8d04ae029403cbba53b1b3ab7375330728008bc4966c11'
  prof.export_chrome_trace(str(WORK/'real.trace.json'));report('real_dispatch',kernels(prof))
  report('real_endpoint',dict(loss=repr(float(loss)),prediction_first=repr(float(pred[0])),prediction_sha=fingerprint(pred),H_sha=fingerprint(taps['H']),U_sha=fingerprint(u)))
  torch.save(dict(prediction=pred.detach(),H=taps['H'].detach(),U=u.detach(),dw=[v.detach() for v in dw]),WORK/'real_local.pt')
  # Exact same H and head parameters. Toggling head math cannot alter native GRU.
  values=[]
  for name,override,tf32 in [('A0','1',True),('strict_head','0',False)]:
   h=taps['H'].detach().requires_grad_(True)
   saved_override=os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']
   saved_flag=torch.backends.cuda.matmul.allow_tf32
   try:
    os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']=override;torch.backends.cuda.matmul.allow_tf32=tf32
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as hp:
     attention=net.att_net(h);z=torch.cat((h[:,-1],(h*attention).sum(1)),1);prediction=net.fc_out(z)[...,0];head_loss=model.loss_fn(prediction,label,w)
     upstream,=torch.autograd.grad(head_loss,h);torch.cuda.synchronize()
    hp.export_chrome_trace(str(WORK/(name+'_head.trace.json')))
    report('head_dispatch',dict(arm=name,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,override=override,events=[[e.name,e.input_shapes,[k.name for k in e.kernels]] for e in hp.events() if e.kernels]))
   finally:
    os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']=saved_override;torch.backends.cuda.matmul.allow_tf32=saved_flag
   values.append((prediction.detach(),upstream.detach()))
  assert torch.equal(values[0][0],pred.detach()) and torch.equal(values[0][1],u.detach()),'Head replay is not paired: verdict UNKNOWN'
  report('fixed_H_head_effect',dict(prediction=measurement(values[0][0],values[1][0]),U=measurement(values[0][1],values[1][1]),scope='same H/weights; head arithmetic sensitivity, not full B protocol or epoch2 weight attribution'))
  assert state(net)==initial and not model.train_optimizer.state and all(v.grad is None for v in net.parameters())
  control(WORK)
  dispatch=json.loads((WORK/"controlled.dispatch.json").read_text())
  real_kernels=sorted({k for _,_,ks in kernels(prof) for k in ks})
  report("controlled_scope_gate",dict(same_cudnn_associated_kernels=dispatch["associated"]==real_kernels,real=real_kernels,controlled=dispatch["associated"],meaning="Only matching dispatch plus carrier/db checks support ALSTM L1 controlled semantics; never full native reduction"))
  assert state(net)==initial and not model.train_optimizer.state
  report('complete',dict(updates=0,epoch2_weight_formation='NOT_TESTED',controlled_dispatch='Compare controlled.trace.json with real.trace.json; mismatch limits scope, never imports GRU specification'))
  raise Done
 model.train_epoch=first
 try:model.fit(dataset)
 except Done:return
 raise RuntimeError('No first-batch entry')
if __name__=='__main__':main()
