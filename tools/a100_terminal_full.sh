(
set -eu
d=$(mktemp -d /tmp/gru_terminal_full_XXXXXX); touch "$d/log"; echo "===== A100_COPY_BEGIN: GRU_TERMINAL_FULL ====="; echo "output=$d"
trap 'rc=$?; grep "^result " "$d/log" || :; if [ "$rc" != 0 ]; then tail -10 "$d/log"; fi; echo "exit=$rc"; echo "===== A100_COPY_END: GRU_TERMINAL_FULL ====="' EXIT
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
apps=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader); [ -z "$apps" ] || { echo "busy=$apps"; exit 2; }
cd /home/h60072769/qlib/examples
python3 -u - "$d" >"$d/log" 2>&1 <<'PY'
import sys,time,pickle,json,hashlib,torch,numpy as np,pandas as pd,qlib
from pathlib import Path
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.backtest import backtest
from qlib.workflow import R
from qlib.backtest import backtest
from qlib.workflow import R
out=Path(sys.argv[1]); root=Path('/tmp/gru_c_five_ekfydv9_'); p=root/'seeded.yaml'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375'
art,=(root/'run_1/mlruns').glob('*/cb4dce507ccb488b82b9fddedd94212f/artifacts')
fp,=Path('/tmp').glob('gru_rank02a_*/mlruns/*/5b99929f828c461abdd800180e07c172/artifacts/pred.pkl')
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; assert torch.backends.cudnn.enabled
cfg=YAML(typ='safe').load(p); qlib.init(**cfg['qlib_init']); ds=init_instance_by_config(cfg['task']['dataset'])
with (art/'params.pkl').open('rb') as f: model=pickle.load(f)
net=model.GRU_model.cuda().eval(); sd=net.rnn.state_dict(); torch.set_grad_enabled(False)
lo,hi=[torch.nn.GRU(n,64,batch_first=True).cuda().eval() for n in (20,64)]
for j,l in enumerate((lo,hi)): l.load_state_dict({k:sd[k.replace('_l0',f'_l{j}')] for k in l.state_dict()})
cell=torch.nn.GRUCell(64,64).cuda().double(); cell.load_state_dict({k:sd[k+'_l1'] for k in cell.state_dict()})
view=ds.prepare('test',col_set=['feature','label'],data_key='infer'); view.config(fillna_type='ffill+bfill'); idx=view.get_index()
old=pd.read_pickle(art/'pred.pkl').iloc[:,0]; ref=pd.read_pickle(fp).iloc[:,0]; assert idx.equals(old.index) and idx.equals(ref.index) and idx.is_unique and len(idx)==261207
clock=time.perf_counter; chunks=[]; torch.cuda.synchronize(); t=clock()
for i in range(0,len(idx),model.batch_size):
    ids=np.arange(i,min(i+model.batch_size,len(idx))); x=torch.from_numpy(np.ascontiguousarray(view[ids][:,:,:-1])).cuda()
    u=lo(x)[0]; _,h=hi(u[:,:-1]); z=cell(u[:,-1].double(),h[0].double()).float(); chunks.append(net.fc_out(z).flatten().cpu().numpy())
pred=pd.DataFrame({'score':np.concatenate(chunks)},index=idx); infer=clock()-t; assert pred.score.dtype==np.float32 and np.isfinite(pred.values).all()
pred.to_pickle(out/'prediction.pkl'); (out/'infer_seconds.txt').write_text(repr(infer))
with R.start(experiment_name='GRU-terminal-full',uri=(out/'mlruns').as_uri()):
    R.save_objects(**{'pred.pkl':pred}); rec=R.get_recorder(); saved=rec.load_object('pred.pkl'); pd.testing.assert_frame_equal(saved,pred,check_exact=True)
score=saved.score; lab=pd.read_pickle(art/'label.pkl').iloc[:,0]; ic,ric=calc_ic(score,lab); assert len(ric)==871 and ric.notna().all()
daily=pd.DataFrame({'ic':ic,'ric':ric}); rank=lambda s:s.groupby(level='datetime').rank()
for name,series in [('production',old),('fp64',ref)]:
    e=score.astype('float64')-series.astype('float64'); other_ic,other_ric=calc_ic(series,lab); daily[name+'_ric']=other_ric; daily[name+'_ic']=other_ic
    days=rank(score).ne(rank(series)).groupby(level='datetime').any(); daily[name+'_ranking_changed']=days
    print('result',name,'max/mae/rms',e.abs().max(),e.abs().mean(),np.sqrt((e*e).mean()),'rank_days/ric_days',int(days.sum()),int(ric.ne(other_ric).sum()))
daily.to_pickle(out/'daily.pkl'); pc=cfg['port_analysis_config']; pc['strategy']['kwargs']['signal']=saved; ex=pc.get('executor',{'class':'SimulatorExecutor','module_path':'qlib.backtest.executor','kwargs':{'time_per_step':'day','generate_portfolio_metrics':True}})
t=clock(); port,ind=backtest(executor=ex,strategy=pc['strategy'],**pc['backtest']); bt=clock()-t; report,pos=port['1day']; pd.to_pickle((report,pos),out/'portfolio.pkl'); pd.to_pickle(ind['1day'][1],out/'indicators.pkl')
m={'IC':ic.mean(),'ICIR':ic.mean()/ic.std(),'Rank IC':ric.mean(),'Rank ICIR':ric.mean()/ric.std()}
for k,r in [('without',report['return']-report['bench']),('with',report['return']-report['bench']-report['cost'])]: m.update({f'1day.excess_return_{k}_cost.{n}':v for n,v in risk_analysis(r,freq='1day')['risk'].items()})
assert len(m)==14 and np.isfinite(list(m.values())).all(); print('result metrics',json.dumps({k:repr(float(v)) for k,v in m.items()})); print('result recorder',rec.id,'rank_sd',ric.std(),'infer_s',infer,'bt_s',bt)
PY
)
