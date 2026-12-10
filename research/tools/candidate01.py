import fcntl, hashlib, json, math, os, re, subprocess as sp, sys, threading, time
from pathlib import Path
from statistics import median
sha=lambda b: hashlib.sha256(b).hexdigest()
gpu=os.environ.get('ALSTM_SIDE','A100')=='A100'
root=Path('/tmp/alstm_B_five_20261125' if gpu else '/workspace/alstm_phase2/candidate01')
repo=Path('/home/h60072769/qlib' if gpu else '/workspace/alstm_phase2/source')
cfg=repo/'examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml'
def worker():
    import random, numpy as np, torch
    from qlib.cli import run as cli
    from qlib.contrib.model import pytorch_alstm_ts as mod
    assert sha(Path(mod.__file__).read_bytes())==('74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362' if gpu else 'd0ae9923d0c659b5660925f8404f507bbb0d91bfda4f54104906cc678dc4041c')
    if gpu:
        assert 'A100' in torch.cuda.get_device_name(0) and os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']=='0'
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    else:
        import torch_npu
        assert not torch.npu.matmul.allow_hf32 and torch.npu.conv.allow_hf32 and torch.npu.is_available()
    seed=20261123; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); (torch.cuda if gpu else torch.npu).manual_seed_all(seed)
    cli.workflow(str(root/'seeded.yaml'))
def sample():
    if gpu:
        output=sp.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-compute-apps=pid','--format=csv,noheader'],text=True)
        return set(map(int,output.split()))
    output=sp.check_output(['npu-smi','info'],text=True)
    if 'No running processes found in NPU 0' in output: return set()
    ids=re.findall(r'^\|\s*0\s*\|\s*(\d+)\s*\|',output,re.M)
    if not ids: raise RuntimeError(output)
    return set(map(int,ids))
def main():
    root.mkdir(exist_ok=True); lock=(root/'lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if gpu:
        row=sp.check_output(['nvidia-smi','-i','2','--query-gpu=index,name,uuid','--format=csv,noheader'],text=True).strip()
        assert row.startswith('2, ') and 'A100' in row and row.endswith('GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202'); os.environ['CUDA_VISIBLE_DEVICES']=row.split(', ')[-1]; os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']='0'
    else:
        assert sp.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()=='1902eb308103d27426fe475b7464ec0e86d1813a'
    from ruamel.yaml import YAML
    from qlib.contrib.evaluate import risk_analysis
    import pandas as pd
    assert sha(cfg.read_bytes())==('c3f1bb33dde95bc5e62e61d8ca37574ba75fdaa2900b8ab1b1690275abb81764' if gpu else '943ecb1b10789e886d6521b6d6e57384782afd263dbfdb8a527967322af8560f')
    parser=YAML(typ='safe',pure=True); c=parser.load(cfg.read_text()); c['task']['model']['kwargs']['seed']=20261123
    with (root/'seeded.yaml').open('w') as f: parser.dump(c,f)
    os.environ['PYTHONHASHSEED']='20261123'; rows=[json.loads(p.read_text()) for p in sorted(root.glob('run*/result.json'))]
    valid=lambda r:not r['foreign'] and not r['monitor_errors']
    if not rows and not list(root.glob('run[0-9]*')):
        idle=0
        while idle<3:
            idle=0 if sample() else idle+1; time.sleep(2 if idle else 15)
        number=max([int(k.name[3:]) for k in root.glob('run[0-9]*') if k.is_dir()]+[0])+1
        d=root/f'run{number:02d}'; d.mkdir(); foreign=set(); errors=[]; stop=threading.Event()
        with (d/'qrun.log').open('w') as log,(d/'device.jsonl').open('w',1) as mon:
            start=time.monotonic(); p=sp.Popen([sys.executable,__file__,'worker'],cwd=d,stdout=log,stderr=log,start_new_session=True)
            def poll():
                while not stop.is_set():
                    try:
                        ids=sample(); extra=[]
                        for pid in ids-{p.pid}:
                            try:
                                if os.getpgid(pid)!=p.pid: extra.append(pid)
                            except ProcessLookupError: errors.append(f'pid vanished {pid}')
                        foreign.update(extra); print(json.dumps([time.time(),sorted(ids),extra]),file=mon)
                    except Exception as e: errors.append(str(e))
                    stop.wait(2)
            t=threading.Thread(target=poll); t.start(); rc=p.wait(); elapsed=time.monotonic()-start; stop.set(); t.join(); print('post',sorted(sample()),file=mon)
        if rc: raise RuntimeError((d,rc,(d/'qrun.log').read_text()[-1200:]))
        folder,=(d/'mlruns').glob('*/*/metrics'); vals={}
        for path in folder.iterdir():
            line,=path.read_text().splitlines(); vals[path.name]=line.split()[1]
        bench=pd.read_pickle(folder.parent/'artifacts/portfolio_analysis/report_normal_1day.pkl').bench
        vals.update({'1day.benchmark.'+k:repr(float(v)) for k,v in risk_analysis(bench,freq='1day').risk.items()})
        assert len(vals)==22 and all(math.isfinite(float(v)) for v in vals.values())
        log=(d/'qrun.log').read_text(); r=dict(run=d.name,id=folder.parent.name,seconds=elapsed,foreign=sorted(foreign),monitor_errors=errors,epochs=len(re.findall(r'Epoch\d+:',log)),best=re.findall(r'best score:.*?@\s*(\d+)',log),metrics=vals)
        (d/'result.json').write_text(json.dumps(r)); rows.append(r)
        if gpu and errors:
            raise RuntimeError(f'{d}: GPU monitor errors recorded; inspect PID visibility before retrying')
    for i,r in enumerate(rows):
        display=dict(r)
        if i and display['metrics']==rows[0]['metrics']: display['metrics']='exactly equals first'
        print('RUN',json.dumps(display),flush=True)
    print('completed',len(rows),root)
if __name__=='__main__':
    if sys.argv[1:]: worker()
    else: main()
