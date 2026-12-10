"""Single linked ALSTM candidate; run only under separately authorized FIFO."""
from pathlib import Path
import sys,os,json,time
from copy import deepcopy
BASE=Path('/workspace/alstm_nativeact_v2.GvoSwm')
sys.path.append(str(BASE))
from run_revision import digest,read_revision,load_cell
from full_path import install
from mature_l1_dw import l1_dw

def main():
 assert os.environ.get('MODEL_DEVICE_QUEUE_OWNER')=='ALSTM'
 import train_step as step
 import torch
 manifest=BASE/'release/manifest.json'
 rev=read_revision(manifest,'73f039b518dcf61f3e7413acb9b70ceea4f3740b66ce470322cb0de9537852ce')
 assert digest(Path(step.npu_rnn.__file__))=='c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
 assert digest(Path(step.model_module.__file__))=='24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897'
 cell=load_cell(manifest.parent/rev['wrapper'],'fullcompat_frozen_cell')
 audits=[]
 def run(model,loader):
  iterator=iter(loader);batches=[next(iterator),next(iterator)];del iterator
  expected=json.loads((BASE/'host_contract.json').read_text())['system']
  assert [[step.fingerprint(t) for t in batch] for batch in batches]==expected['batch_sha']
  net=deepcopy(model.ALSTM_model);parts={k:{n:[str(v.dtype),list(v.shape),step.fingerprint(v)] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
  assert step.sha(json.dumps(parts,sort_keys=True).encode())==expected['init']
  assert model.seed==20261123 and not model.train_optimizer.state
  opt=torch.optim.Adam(net.parameters(),**model.train_optimizer.defaults)
  # One fixed-U backward on a separate initial model; zero optimizer updates.
  probe=deepcopy(net); first_batch=tuple(t.to(model.device) for t in batches[0])
  names=list(dict(probe.named_parameters()))
  with step.path(probe,'fullcompat_v1'):
   prediction=probe(first_batch[0][:,:,:-1].float())
   returned=torch.autograd.grad(prediction,tuple(probe.parameters()),torch.ones_like(prediction)/prediction.numel())
  fixed_roles=audits[-1]
  fixed_shas=[step.fingerprint(r.output) for r in fixed_roles]
  for order in [fixed_roles,fixed_roles[::-1]]:
   for r in order:
    x,g=r.operands();reference=l1_dw(x,g,convert=True)
    assert torch.equal(r.output,reference) and torch.equal(returned[names.index(r.name)],r.output)
    assert [step.fingerprint(v.output) for v in fixed_roles]==fixed_shas
  a,b=[r.output for r in fixed_roles]
  assert a.data_ptr()+a.numel()*a.element_size()<=b.data_ptr() or b.data_ptr()+b.numel()*b.element_size()<=a.data_ptr()
  assert not any(v.grad is not None for v in probe.parameters())
  print('FULLCOMPAT_FIXED_U',json.dumps(dict(roles=[r.name for r in fixed_roles],returned_slots_correct=True,retained_reverse_call_check=True,updates=0)),flush=True)
  histories=[]
  for number,batch in enumerate(batches,1):
   cpu_rng=torch.get_rng_state();device_rng=torch.npu.get_rng_state(model.device)
   batch=tuple(t.to(model.device) for t in batch)
   started=time.monotonic()
   outcome=step.full_step(model,net,opt,batch,'fullcompat_v1',audit=True)
   roles=audits[-1];checks=[]
   for r in roles:
    x,g=r.operands()
    # Separate numerical reference. This verifies conversion/paired MatMul,
    # not native cuDNN's unknown accumulation tree.
    gc=g.detach().cpu();xc=x.detach().cpu()
    mant,exp=torch.frexp(gc.double());scale=torch.ldexp(torch.ones_like(mant),exp-11)
    gr=(torch.sign(gc)*torch.floor(gc.double().abs()/scale+.5)*scale).float().to(model.device)
    mant,exp=torch.frexp(xc.double());scale=torch.ldexp(torch.ones_like(mant),exp-11)
    xr=(torch.sign(xc)*torch.floor(xc.double().abs()/scale+.5)*scale).float().to(model.device)
    ref=gr.T.matmul(xr)
    assert torch.equal(r.output,ref) and torch.equal(outcome['grad.before.'+r.name].to(model.device),r.output)
    checks.append(dict(role=r.name,max_error=float((r.output-ref).abs().max()),sha=step.fingerprint(r.output),storage=[r.output.data_ptr(),r.output.numel()*r.output.element_size()]))
   a,b=checks;sa,na=a['storage'];sb,nb=b['storage'];assert sa+na<=sb or sb+nb<=sa
   assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(device_rng,torch.npu.get_rng_state(model.device))
   assert all(outcome['adam.step.'+n].item()==number for n,_ in net.named_parameters())
   assert all(torch.equal(outcome['grad.after.'+n],outcome['grad.before.'+n].clamp(-3,3)) for n,_ in net.named_parameters())
   histories.append(outcome)
   print('FULLCOMPAT_UPDATE',json.dumps(dict(step=number,loss=outcome['loss'].item(),prediction_first=outcome['prediction'].flatten()[0].item(),audited_step_seconds=time.monotonic()-started,a100_first_prediction=-0.0039338618516922,prediction_first_abs_error=abs(outcome['prediction'].flatten()[0].item()+0.0039338618516922) if number==1 else None,roles=checks,groups=15,rng_equal=True)),flush=True)
  with Path('fullcompat_two_local.pt').open('xb') as f:torch.save(histories,f)
  assert not model.train_optimizer.state
  raise step.StopBeforeUpdate()
 step.model_module.ALSTM.train_epoch=lambda model,loader:run(model,loader)
 sys.argv=['qrun',str(step.CFG)]
 with install(step,cell,audits):
  try:step.cli.run()
  except step.StopBeforeUpdate:
   print('FULLCOMPAT_COMPLETE updates=2 production_updates=0 qrun=0',flush=True);return
 raise RuntimeError('Missing two-update stop')
if __name__=='__main__':main()
