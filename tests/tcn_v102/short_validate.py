"""Bounded integration through the installed qrun entry point; no backtest."""
import hashlib,json,sys,runpy,os,time
START=time.perf_counter()
from pathlib import Path
import numpy as np,torch,yaml,torch_npu
import qlib
from qlib.data.dataset.handler import DataHandlerLP
from qlib.contrib.model.tcn_npu_v102.runtime import Runtime
from torch.utils.data import DataLoader
assert os.environ.get('QLIB_CANN_INITIALIZED')=='1', 'Source CANN and set its initialized marker before bounded qrun; CLI reexec would discard the bounded fit hook'
root=Path(sys.argv[1]); cfg=yaml.safe_load((root/'examples/benchmarks/TCN/workflow_config_tcn_Alpha158.yaml').read_text())
assert cfg['task']['model']['kwargs']['seed'] is None
cfg['task']['model']['kwargs']['seed']=20261117
cfg['task']['model']['kwargs']['lr']=float(cfg['task']['model']['kwargs']['lr'])
cfg['task']['record']=[r for r in cfg['task']['record'] if r['class']=='SignalRecord']
import tempfile
output=Path(tempfile.mkdtemp(prefix='short_validation_',dir=root))
config=output/'bounded.yaml';config.write_text(yaml.safe_dump(cfg))
def bounded_fit(runtime,dataset,evals_result,save_path):
 print("SHORT_PHASE", "fit_enter", time.perf_counter()-START,flush=True)
 owner=runtime.owner
 assert runtime.scope['digest']()=='debf588a65131ea79d2f2189a2957419336e9eb1a7cd7afaa3abd1efe9c16b0a'
 ds=dataset;train=ds.prepare('train',col_set=['feature','label'],data_key=DataHandlerLP.DK_L);train.config(fillna_type='ffill+bfill')
 loader=DataLoader(train,batch_size=2000,shuffle=True,num_workers=20,drop_last=True)
 for i,batch in enumerate(loader):
  if i==2:break
  x=batch[:,:,:-1].transpose(1,2).contiguous().float().npu();y=batch[:,-1,-1].npu();runtime.layer=0
  try:
   with runtime.reuse.step():runtime.scope['one_step'](x,y)
  finally:runtime.reuse.end_step()
  assert runtime.layer==10 and all(torch.isfinite(p.grad).all() for p in owner.TCN_model.parameters())
  print('SHORT_PHASE','update_complete',i+1,time.perf_counter()-START,flush=True)
  print('SHORT_UPDATE',json.dumps(dict(step=i+1,parameter=runtime.scope['digest'](),philox=runtime.scope['offset'])),flush=True)
 assert runtime.scope['offset']==160
 assert len(owner.train_optimizer.state)==34
 assert all(int(v['step'].item())==2 and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in owner.train_optimizer.state.values())
 print('SHORT_ADAM_OK states=34 step=2',flush=True)
 with torch.no_grad(),runtime.reuse.fixed_evaluation() as packed:
  old=runtime.scope['conv'];runtime.scope['conv']=packed
  pred=runtime.scope['predict_eval'](x);loss=runtime.evaluation['loss_finite'](pred,y)
  runtime.scope['conv']=old
  assert torch.isfinite(pred).all() and torch.isfinite(loss)
 print('SHORT_PHASE','train_eval_complete',time.perf_counter()-START,flush=True)
 print('SHORT_EVAL',float(loss),flush=True)
 evals_result['train']=[-float(loss)]
 evals_result['valid']=[]
 valid=dataset.prepare('valid',col_set=['feature','label'],data_key=DataHandlerLP.DK_L);valid.config(fillna_type='ffill+bfill')
 raw=valid[np.arange(2000,dtype=np.int64)]
 vx=torch.from_numpy(np.ascontiguousarray(raw[:,:,:-1].transpose(0,2,1),dtype=np.float32)).npu()
 vy=torch.from_numpy(np.ascontiguousarray(raw[:,-1,-1])).npu()
 with torch.no_grad(),runtime.reuse.fixed_evaluation() as packed:
  old=runtime.scope['conv'];runtime.scope['conv']=packed
  vp=runtime.scope['predict_eval'](vx);vl=runtime.evaluation['loss_finite'](vp,vy);runtime.scope['conv']=old
 evals_result['valid'].append(-float(vl))
 assert evals_result['train'][0]<=0 and evals_result['valid'][0]<=0
 print('SHORT_SCORE_PROTOCOL',evals_result,'positive_mse',float(loss),float(vl),flush=True)
 owner.fitted=True
 print('SHORT_FIT_OK updates=2 no_natural_fit_claim',flush=True)
Runtime.fit=bounded_fit
original_predict=Runtime.predict
def checked_predict(self,dataset,segment):
 print('SHORT_PHASE','prediction_start',time.perf_counter()-START,flush=True)
 pred=original_predict(self,dataset,segment)
 print('SHORT_PHASE','prediction_complete',time.perf_counter()-START,flush=True)
 assert len(pred)==261207 and np.isfinite(pred.to_numpy()).all()
 print('SHORT_COMPLETE',json.dumps(dict(updates=2,predictions=len(pred),model_file=str(Path(sys.modules[type(self.owner).__module__].__file__).resolve()),runtime_file=str(Path(sys.modules[Runtime.__module__].__file__).resolve()))),flush=True)
 return pred
Runtime.predict=checked_predict
sys.argv=[str(root/'.venv-delivery/bin/qrun'),str(config),'--experiment_name=TCN_Delivery_Bounded','--uri_folder='+str(output/'mlruns')]
print('SHORT_QRUN_ENTRY',sys.argv,flush=True)
runpy.run_path(sys.argv[0],run_name='__main__')
