(
set -eu
echo '===== A100_COPY_BEGIN: ALSTM_CPILOT_REPEAT01 ====='
trap 'echo "status=$? ===== A100_COPY_END: ALSTM_CPILOT_REPEAT01 ====="' EXIT
cd /home/h60072769/alstm_phase2_evidence/C-Pilot; mkdir -p replication01; cd replication01
exec 9>handoff.lock; flock -n 9 || { echo '已有专项进程'; exit 1; }
echo '80a376de47f1c3ffaa08be43753bc38a7080594a83e1fbe3a00059f91e78fd6f  ../cpilot.py' | sha256sum -c -
export ALSTM_SIDE=A100
nvidia-smi -i 2 --query-gpu=index,name,uuid,memory.used --format=csv,noheader
if [ ! -s run01/result.json ]; then
  test ! -e submitted || { tail -8 driver.log; exit 1; }
  cp ../cpilot.py .; touch submitted
  /usr/bin/python3 -Bu cpilot.py >driver.log 2>&1 & job=$!
  while kill -0 "$job" 2>/dev/null; do if [ -e run01/qrun.log ]; then tail -1 run01/qrun.log; else echo '等待空卡'; fi; sleep 20; done
  wait "$job" || { tail -10 driver.log; exit 1; }
fi
/usr/bin/python3 - <<'PY'
import hashlib,io,json,pickle,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sha=lambda b:hashlib.sha256(b).hexdigest()
source=Path('../fp64/replay.py').read_text()
exec(source[source.index('def business'):source.index('cfg=YAML')])
exec(source[source.index('class CPUReader'):source.index('torch.set_num_threads')])
r=json.loads(Path('run01/result.json').read_text());r['monitor_errors']=sorted(set(r['monitor_errors']));print('RESULT',json.dumps(r),flush=True)
for run in (Path('../run01'),Path('run01')):
    rid=json.loads((run/'result.json').read_text())['id'];art,=run.glob('mlruns/*/'+rid+'/artifacts')
    with (art/'params.pkl').open('rb') as f:m=CPUReader(f).load()
    state=m.ALSTM_model.state_dict();params=sha(json.dumps({k:[str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())] for k,t in sorted(state.items())},sort_keys=True).encode())
    pred=pd.read_pickle(art/'pred.pkl').iloc[:,0];ric=pd.read_pickle(art/'sig_analysis/ric.pkl');assert len(pred)==261207 and len(ric)==871 and pred.index.is_unique and ric.index.is_unique
    def sig(s):return sha(str(s.dtype).encode()+pd.util.hash_pandas_object(s.sort_index(),index=True).values.astype('<u8').tobytes())
    pf=art/'portfolio_analysis';biz=business(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl'))
    opt=getattr(m,'train_optimizer',None);res=[v['residual'] for v in opt.state.values() if 'residual' in v] if opt is not None else []
    print('SIG',rid,params,sig(pred),sig(ric),float(ric.std()),biz,len(res),sum(int(torch.any(t!=0)) for t in res))
PY
if [ ! -e cast.ok ]; then
  CUDA_VISIBLE_DEVICES='' /usr/bin/python3 - >cast.log 2>&1 <<'PYCAST' || { tail -10 cast.log; exit 1; }
from pathlib import Path
s=Path('../fp64/replay.py').read_text();exec(s[:s.index('class CPUReader')])
qlib.init(**cfg['qlib_init']);b=pd.read_pickle('../fp64/pred64.pkl').score;original=original.reindex(b.index);label=label.reindex(b.index);assert len(b)==261207 and b.index.is_unique and original.notna().all()
pred=b.astype(original.dtype).to_frame('score');ic,ric=calc_ic(pred.score,label);daily0=pd.read_pickle('../fp64/daily.pkl').sort_index();ric=ric.sort_index();assert ric.index.equals(daily0.index)
v=pd.concat([b.rename('b'),pred.score.rename('c'),label.rename('y')],axis=1).dropna()
ties=sum(int(g.c.value_counts().map(lambda n:n*(n-1)//2).sum()-g.b.value_counts().map(lambda n:n*(n-1)//2).sum()) for _,g in v.groupby(level='datetime'))
print('CAST',str(original.dtype),str(b.dtype),len(v),ties,int(ric.ne(daily0.fp64).sum()),int(ric.ne(daily0.production).sum()),float(ric.std()),float((b-pred.score).abs().mean()),flush=True)
exec(s[s.index('pc=copy.deepcopy'):s.index("print('FP64_STATS'")])
PYCAST
  touch cast.ok
fi
grep -E '^CAST |^FP64_(BUSINESS|METRICS)' cast.log
)
