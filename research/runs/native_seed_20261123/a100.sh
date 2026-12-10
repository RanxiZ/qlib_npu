(
set -eu
D=/home/h60072769/alstm_phase2_evidence/native_seed_20261123
echo '===== A100_COPY_BEGIN: ALSTM_NATIVE_SEED ====='
trap 'echo "status=$? dir=$D"; echo "===== A100_COPY_END: ALSTM_NATIVE_SEED ====="' EXIT
mkdir -p "$D"; cd "$D"; exec 9>lock; flock -n 9 || exit 2
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
mkdir -p observe
cat > observe/sitecustomize.py <<'PY'
import sys, os, json, hashlib
from pathlib import Path
from importlib.machinery import PathFinder
original=PathFinder.find_spec('sitecustomize',[p for p in sys.path if Path(p).resolve()!=Path(__file__).parent.resolve()])
if original and original.loader:
    from importlib.util import module_from_spec
    native=module_from_spec(original); original.loader.exec_module(native)
if Path(sys.argv[0]).name=='qrun':
    M=sys.monitoring; E=M.events; t=4; M.use_tool_id(t,'ALSTM identity')
    sha=lambda b: hashlib.sha256(b).hexdigest()
    def report(code,offset,value):
        import numpy as np,torch
        if code.co_qualname=='TSDatasetH._prepare_seg':
            import pandas as pd
            arrays=(value.data_arr,value.idx_arr,value.idx_map,pd.util.hash_pandas_object(value.get_index()).values)
            with open('views','a') as f: print(len(value),*[sha(np.ascontiguousarray(x).view('u1')) for x in arrays],file=f)
            return
        m=sys._getframe(1).f_locals['self']
        if code.co_qualname=='BatchSampler.__iter__':
            if value is not None: order.update(np.asarray(value,dtype='<i8').tobytes())
            else:
                with open('orders','a') as f: print(type(m.sampler).__name__,len(m),order.hexdigest(),file=f)
            return
        flags=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32]
        assert sha(Path(code.co_filename).read_bytes())=='74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362'
        assert m.seed==torch.initial_seed()==torch.cuda.initial_seed()==20261123 and flags==[True,True]
        assert type(m.train_optimizer) is torch.optim.Adam and not m.train_optimizer.state
        assert m.device.type=='cuda' and type(m.ALSTM_model.rnn) is torch.nn.GRU and torch.backends.cudnn.enabled
        net=m.ALSTM_model
        parts={k:{n:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())] for n,v in seq} for k,seq in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
        live=dict(uuid=os.environ['CUDA_VISIBLE_DEVICES'],init=sha(json.dumps(parts,sort_keys=True).encode()),seed=m.seed,flags=flags,matmul=torch.get_float32_matmul_precision(),model=code.co_filename,model_sha=sha(Path(code.co_filename).read_bytes()),python=sys.executable,torch=str(torch.__version__),cudnn=torch.backends.cudnn.version(),card=torch.cuda.get_device_name(),cuda=torch.version.cuda,cublas_override=os.getenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'),nvidia_override=os.getenv('NVIDIA_TF32_OVERRIDE'),adam_lr=m.train_optimizer.param_groups[0]['lr'])
        Path('live.json').write_text(json.dumps(live))
    def start(code,offset):
        global order
        if code.co_qualname=='BatchSampler.__iter__' and code.co_filename.endswith('/sampler.py'):
            order=hashlib.sha256(); M.set_local_events(t,code,E.PY_YIELD|E.PY_RETURN); return
        if code.co_qualname=='TSDatasetH._prepare_seg' and code.co_filename.endswith('/dataset/__init__.py'):
            M.set_local_events(t,code,E.PY_RETURN)
        if code.co_qualname=='ALSTM.__init__' and code.co_filename.endswith('/pytorch_alstm_ts.py'):
            M.set_local_events(t,code,E.PY_RETURN)
        return M.DISABLE
    for event,fn in [(E.PY_START,start),(E.PY_RETURN,report),(E.PY_YIELD,report)]: M.register_callback(t,event,fn)
    M.set_events(t,E.PY_START)
PY
/usr/bin/python3 -u - <<'PY'
import os,sys,json,re,time,shlex,site,hashlib,subprocess as sp,importlib.util,itertools
from pathlib import Path
from decimal import Decimal,ROUND_HALF_EVEN
import pandas as pd
from qlib.cli import run as cli
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.model import pytorch_alstm_ts as mod
D=Path.cwd(); qr=Path('/usr/local/bin/qrun'); cfg=Path('/home/h60072769/qlib/examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
y=cli.YAML(typ='safe',pure=True); raw=cfg.read_text(); task=y.load(raw)
assert [sha(p) for p in (qr,cli.__file__,mod.__file__,cfg)]==['4cde86bc0a1955c5e4c2bc1dae38c5b6ceae5e7f231fcd2480ebc040ecba003b','101e1c11b518b943b8d7cab1b7bf6d5fb7d62e060581ce76601204a9b5d8a569','74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362','c3f1bb33dde95bc5e62e61d8ca37574ba75fdaa2900b8ab1b1690275abb81764']
assert sys.version_info[:2]==(3,12) and not sys.flags.optimize
assert os.getenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1' and os.getenv('NVIDIA_TF32_OVERRIDE') is None
provider=Path(task['qlib_init']['provider_uri']).expanduser()
assert [sha(provider/p) for p in ('calendars/day.txt','instruments/csi300.txt')]==['cfd6b5517b418f3979790136389f6fdcf27be60000b04bad9d65814e961e8867','13ee94b84a600f940a0cecbf53441744a545d3bd4aa0c095c2faf1f5faaa34e2']
key='            d_feat: 20'; assert raw.count(key)==1 and 'seed' not in task['task']['model']['kwargs']
raw=raw.replace(key,'            seed: 20261123\n'+key); task['task']['model']['kwargs']['seed']=20261123
assert y.load(raw)==task; seeded=D/'seeded.yaml'; seeded.write_text(raw)
print('IDENTITY',qr,sys.executable,mod.__file__,provider,'seeded_yaml_sha',sha(seeded))
def read(p): return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,sort_keys=True)); tmp.replace(p)
rows=[]; uncertain=[]; seen=set(); errors=[]
roots=[Path(p) for p in ('/home/h60072769','/root','/tmp','/workspace','/home/mlruns')]
from urllib.parse import urlparse,unquote
uri=urlparse(os.getenv('MLFLOW_TRACKING_URI','')); assert uri.scheme in ('','file')
if uri.path: roots.append(Path(unquote(uri.path)).resolve())
for base in roots:
    if not base.is_dir(): continue
    if base==D or D in base.parents: continue
    for path,dirs,files in os.walk(base,onerror=lambda e: errors.append(str(e))):
        p=Path(path); dirs[:]=[n for n in dirs if n not in ('.cache','.git','.venv','site-packages','artifacts','qlib_data','node_modules') and p/n!=D]
        if 'meta.yaml' not in files or not (p/'params').is_dir() or p.name in seen: continue
        seen.add(p.name); dirs.clear()
        def field(n):
            f=p/'params'/n; return f.read_text().strip() if f.is_file() else ''
        argv=field('cmd-sys.argv'); desc=(argv+field('model.class')+field('dataset.kwargs.handler.class')).lower()
        actual_seed=field('model.kwargs.seed')
        if 'alstm' not in desc or 'alpha158' not in desc or actual_seed!='20261123': continue
        if p.name in ('f83ed174bff7472e940e4a321b2b05ae','727046af371f4e70a35a406b1ed54058'): continue
        if argv and not any(Path(a).name=='qrun' for a in shlex.split(argv)) and 'qlib.cli.run' not in argv: continue
        if str(y.load((p/'meta.yaml').read_text()).get('status')) in ('3','FINISHED'): uncertain.append([str(p),argv])
# Previously authenticated records can be imported without moving any artifacts off A100.
unknown=uncertain

keys={'IC','ICIR','Rank IC','Rank ICIR','1day.ffr','1day.pa','1day.pos'}|{'1day.'+g+'.'+k for g in ('benchmark','excess_return_with_cost','excess_return_without_cost') for k in ('mean','std','annualized_return','information_ratio','max_drawdown')}
def gate():
    rows.sort(key=lambda r:(r['start_ms'],r['id']))
    assert len({r['id'] for r in rows})==len(rows)
    for r in rows: assert set(r['metrics'])==keys and all(Decimal(v).is_finite() for v in r['metrics'].values())
    pairs=[]
    for a,b in itertools.combinations(rows,2):
        counts=[sum(Decimal(a['metrics'][k]).quantize(q,rounding=ROUND_HALF_EVEN)==Decimal(b['metrics'][k]).quantize(q,rounding=ROUND_HALF_EVEN) for k in keys) for q in map(Decimal,('0.000001','0.0000001','0.00000001'))]
        pairs.append([a['id'],b['id'],counts])
    write(D/'pairs.json',pairs)
    bad=[p for p in pairs if p[2][1]!=22]
    if bad: print('STABILITY_FAIL',bad); raise SystemExit(7)
    if len({r['identity']['init'] for r in rows})>1: raise RuntimeError('初态指纹不同，暂停后续运行')
def collect(d,m,seconds):
    a=m.parent/'artifacts'; meta=y.load((m.parent/'meta.yaml').read_text())
    assert str(meta['status']) in ('3','FINISHED') and (a/'pred.pkl').is_file()
    v={}
    for k in keys:
        if k.startswith('1day.benchmark.'): continue
        line,=(m/k).read_text().splitlines(); v[k]=line.split()[1]
    bench=pd.read_pickle(a/'portfolio_analysis/report_normal_1day.pkl').bench
    assert len(bench)==871
    v.update({'1day.benchmark.'+k:repr(float(x)) for k,x in risk_analysis(bench,freq='1day').risk.items()})
    log=(d/'qrun.log').read_text(); best,=re.findall(r'best score:.*?@\s*(\d+)',log); epochs=len(re.findall(r'Epoch\d+:',log))
    live=read(d/'live.json'); assert live['uuid']==os.environ['CUDA_VISIBLE_DEVICES'] and live['seed']==20261123 and live['flags']==[True,True] and live['model_sha']==sha(mod.__file__) and live['torch']=='2.10.0a0+b4e4ee81d3.nv25.12' and live['cudnn']==91700 and 'A100' in live['card'] and live['adam_lr']==0.001
    orders=(d/'orders').read_text().splitlines(); assert sum(s.startswith('RandomSampler ') for s in orders)==2*epochs and epochs>0
    views=(d/'views').read_text().splitlines() if (d/'views').is_file() else []
    r=dict(data=views,id=m.parent.name,start_ms=meta['start_time'],seconds=seconds,epochs=epochs,best_zero=int(best),identity=live,orders=sha(d/'orders'),first_order=orders[0],train_orders=hashlib.sha256(('\n'.join(x for x in orders if x.startswith('RandomSampler '))+'\n').encode()).hexdigest(),train_order_by_epoch=[x.rsplit(' ',1)[-1] for x in orders if x.startswith('RandomSampler ')],checkpoint_sha=sha(a/'params.pkl'),config_sha=sha(seeded),metrics=v)
    return r
for path,argv in unknown:
    recorder=Path(path)
    store=next((p for p in recorder.parents if p.name=='mlruns'),None)
    d=store.parent if store else recorder
    try:
        assert shlex.split(argv)[0]==str(qr) and store is not None and len(list(store.glob('*/*/metrics')))==1
        for f in [recorder/'artifacts/portfolio_analysis/report_normal_1day.pkl',d/'live.json',d/'exit.json',d/'qrun.log']:
            for ancestor in (f.resolve(),*f.resolve().parents):
                st=ancestor.stat()
                assert st.st_uid in (0,os.getuid(),cfg.stat().st_uid) and (not st.st_mode&0o022 or st.st_mode&0o1000)
        assert (d/'seeded.yaml').is_file() or (d.parent/'seeded.yaml').is_file()
        histcfg=next(p for p in (d/'seeded.yaml',d.parent/'seeded.yaml') if p.is_file())
        assert y.load(histcfg.read_text())==task
        ex=read(d/'exit.json'); assert ex['code']==0
        live=read(d/'live.json'); assert live['uuid']==os.environ['CUDA_VISIBLE_DEVICES']
        rows.append(collect(d,recorder/'metrics',ex['seconds']))
    except Exception as e: errors.append(f'{path} {argv} {type(e).__name__}: {e}')
if errors: print('HISTORICAL_REVIEW',errors[:40]); raise SystemExit(3)
for d in sorted(D.glob('run[0-9][0-9]')):
    if not (d/'result.json').exists():
        ex=read(d/'exit.json'); assert ex['code']==0
        m,=(d/'mlruns').glob('*/*/metrics'); write(d/'result.json',collect(d,m,ex['seconds']))
    rows.append(read(d/'result.json'))
for r in rows: print('REUSED',json.dumps(r))
gate()
while len(rows)<5:
    i=1+len(list(D.glob('run[0-9][0-9]')))
    assert i<=5 and not any(not (p/'result.json').exists() for p in D.glob('run[0-9][0-9]')),'已有未结算运行，需要先恢复该 recorder'
    def smi(query): return sp.check_output(['nvidia-smi','-i','2',query,'--format=csv,noheader'],text=True).strip()
    busy=smi('--query-compute-apps=pid'); assert not busy,'GPU 2 busy '+busy
    d=D/f'run{i:02d}'; d.mkdir(); print('START',d,'qrun.log',flush=True)
    env=dict(os.environ,PYTHONPATH=str(D/'observe')+(os.pathsep+os.environ['PYTHONPATH'] if os.getenv('PYTHONPATH') else ''))
    with (d/'qrun.log').open('w') as log,(d/'device.log').open('w',1) as mon:
        t=time.monotonic(); proc=sp.Popen([str(qr),str(seeded)],cwd=d,env=env,stdout=log,stderr=log)
        last=None
        while True:
            try: rc=proc.wait(timeout=15); break
            except sp.TimeoutExpired:
                try: print(time.time(),smi('--query-compute-apps=pid'),file=mon)
                except Exception as e: print('MONITOR_ERROR',repr(e),file=mon)
                epochs=re.findall(r'Epoch\d+:',(d/'qrun.log').read_text(errors='replace')); phase=epochs[-1] if epochs else 'setup'
                if phase!=last: print('LIVE',d.name,phase,int(time.monotonic()-t),'s'); last=phase
        seconds=time.monotonic()-t
    write(d/'exit.json',dict(code=rc,seconds=seconds))
    if rc: print((d/'qrun.log').read_text(errors='replace')[-1400:]); raise SystemExit(rc)
    m,=(d/'mlruns').glob('*/*/metrics'); r=collect(d,m,seconds)
    write(d/'result.json',r); rows.append(r); print('RESULT',json.dumps(r),flush=True); gate()
assert len(rows)>=5
print('PAIRS',json.dumps(read(D/'pairs.json'))); print('G1_PASS',len(rows),'earliest',rows[0]['id'])
frozen=D/'native_reference.json'
if frozen.exists(): assert read(frozen)==rows[0], 'frozen reference conflict'
else: write(frozen,rows[0])
PY
)
