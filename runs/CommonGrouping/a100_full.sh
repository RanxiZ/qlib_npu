(
echo '===== A100_COPY_BEGIN: GRU_GROUP_FULL ====='
u=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) && busy=$(nvidia-smi -i "$u" --query-compute-apps=pid --format=csv,noheader) && [ -n "$u" ] && [ -z "$busy" ] || { echo 'GPU 2 unavailable'; echo '===== A100_COPY_END: GRU_GROUP_FULL ====='; exit 1; }
d=$(mktemp -d /tmp/gru_group_full_XXXXXX) && cd "$d" || exit 1
echo "output=$d"; CUDA_VISIBLE_DEVICES="$u" NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 timeout 900 python3 -u - >run.log 2>&1 <<'PY'
from pathlib import Path
import hashlib,json,time,numpy as np,pandas as pd,torch,qlib
from torch.nn import functional as F
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.backtest import backtest
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
assert torch.backends.cudnn.enabled and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
p,=Path('/tmp/gru_d_pilot_GVRcyQ/formal').glob('mlruns/*/9788da9dcfc1409fade7e3ee229ee553/artifacts/params.pkl')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='da81d03546798e1b00f9824d70c2a4b902b432f43a92badd88548198933053b6'
model=pd.read_pickle(p); net=model.GRU_model.cuda().eval(); assert model.batch_size==800
cfg=YAML(typ='safe').load(Path('/tmp/gru_c_five_ekfydv9_/seeded.yaml')); qlib.init(**cfg['qlib_init'])
v=init_instance_by_config(cfg['task']['dataset']).prepare('test',col_set=['feature','label'],data_key='infer')
v.config(fillna_type='ffill+bfill'); idx=v.get_index(); prod=pd.read_pickle(p.parent/'pred.pkl').iloc[:,0]
assert idx.equals(prod.index) and len(idx)==261207 and idx.is_unique
ref=next(q.parent/'pred64.pkl' for q in sorted(Path('/tmp').glob('gru_d_fp64_*/daily.pkl')) if abs(pd.read_pickle(q).ric.mean()-.040891276032540586)<1e-15)
ref=pd.read_pickle(ref).score; assert ref.index.equals(idx) and ref.dtype==np.float64
def grouped(x):
    for l in range(2):
        wi,wh,bi,bh=[getattr(net.rnn,f'{k}_l{l}') for k in ('weight_ih','weight_hh','bias_ih','bias_hh')]
        gates=F.linear(x,wi,bi); h=x.new_zeros(len(x),64); seq=[]
        for t in range(x.shape[1]):
            i,j,k=gates[:,t].chunk(3,-1); a,b,c=F.linear(h,wh,bh).chunk(3,-1)
            r=(i+a).sigmoid(); z=(j+b).sigmoid(); n=(k+r*c).tanh(); h=(1-z)*n+z*h; seq.append(h)
        x=torch.stack(seq,1)
    return net.fc_out(x[:,-1]).flatten()
start=time.monotonic(); chunks=[]
with torch.inference_mode():
    for i in range(0,len(idx),800):
        raw=v[np.arange(i,min(i+800,len(idx)))][:,:,:-1]; assert raw.dtype==np.float32
        chunks.append(grouped(torch.from_numpy(np.ascontiguousarray(raw)).cuda()).cpu().numpy())
infer=time.monotonic()-start; s=pd.DataFrame({'score':np.concatenate(chunks)},index=idx); assert s.score.dtype==np.float32 and np.isfinite(s.values).all()
s.to_pickle('pred.pkl'); pd.testing.assert_frame_equal(pd.read_pickle('pred.pkl'),s,check_exact=True); lab=pd.read_pickle(p.parent/'label.pkl').iloc[:,0]
ic,r=calc_ic(s.score,lab); assert len(r)==871 and r.notna().all(); pd.DataFrame(dict(ic=ic,ric=r)).to_pickle('daily.pkl')
pc=cfg['port_analysis_config']; pc['strategy']['kwargs']['signal']=s; ex=pc.get('executor',dict(**{'class':'SimulatorExecutor'},module_path='qlib.backtest.executor',kwargs=dict(time_per_step='day',generate_portfolio_metrics=True)))
start=time.monotonic(); port,ind=backtest(executor=ex,strategy=pc['strategy'],**pc['backtest']); bt=time.monotonic()-start; rp=port['1day'][0]; assert len(rp)==871
pd.to_pickle((port,ind),'business.pkl'); m={'IC':ic.mean(),'ICIR':ic.mean()/ic.std(),'Rank IC':r.mean(),'Rank ICIR':r.mean()/r.std()}
for k,x in [('without',rp['return']-rp['bench']),('with',rp['return']-rp['bench']-rp['cost'])]: m.update({f'1day.excess_return_{k}_cost.{a}':b for a,b in risk_analysis(x,freq='1day')['risk'].items()})
assert len(m)==14 and np.isfinite(list(m.values())).all(); rms=lambda a,b:float(np.sqrt(np.mean((a.astype('float64')-b)**2)))
print('RESULT',json.dumps(dict(metrics={k:str(float(v)) for k,v in m.items()},rank_sd=float(r.std()),production_vs_fp64=rms(prod,ref),group_vs_fp64=rms(s.score,ref),infer_s=infer,bt_s=bt,rows=len(s),days=len(r))))
PY
rc=$?; if [ "$rc" -eq 0 ]; then grep '^RESULT ' run.log; else tail -10 run.log; fi; echo "exit=$rc"; echo '===== A100_COPY_END: GRU_GROUP_FULL ====='; exit "$rc"
)
