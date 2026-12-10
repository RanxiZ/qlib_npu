import fcntl, hashlib, json, math, os, re, subprocess as sp, sys, threading, time
from pathlib import Path
from statistics import median
sha=lambda b: hashlib.sha256(b).hexdigest()
gpu=os.environ.get('ALSTM_SIDE','A100')=='A100'
root=Path(__file__).resolve().parent
repo=Path('/home/h60072769/qlib' if gpu else '/workspace/qlib_alstm_github_1902eb3')
cfg=repo/'examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml'
def worker():
    import random, numpy as np, torch
    from qlib.cli import run as cli
    from qlib.contrib.model import pytorch_alstm_ts as mod
    assert sha(Path(mod.__file__).read_bytes())==('74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362' if gpu else '24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897')
    if gpu:
        assert 'A100' in torch.cuda.get_device_name(0) and os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']=='0'
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    else:
        import torch_npu
        assert not torch.npu.matmul.allow_hf32 and torch.npu.conv.allow_hf32 and torch.npu.is_available()
    seed=20261123; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); (torch.cuda if gpu else torch.npu).manual_seed_all(seed)
    original_step=torch.optim.Adam.step
    original_init=mod.ALSTM.__init__
    owned=[]
    def init(model,*args,**kwargs):
        original_init(model,*args,**kwargs); opt=model.train_optimizer; group,=opt.param_groups
        assert not owned and not opt.state and (group['lr'],group['betas'],group['eps'],group['weight_decay'])==(.001,(.9,.999),1e-8,0)
        def digest(t):return [str(t.dtype),list(t.shape),sha(t.detach().cpu().contiguous().numpy().tobytes())]
        net=model.ALSTM_model;parts={k:{n:digest(t) for n,t in items} for k,items in [('parameters',net.named_parameters()),('buffers',net.named_buffers())]}
        assert sha(json.dumps(parts,sort_keys=True).encode())=='2f5d7fa4f1522821ee8280d14c333038ae90bcb6137431a961d1726cb926a4c3'
        owned.append(opt)
    @torch.no_grad()
    def step(opt,*a,**kw):
        if not owned or opt is not owned[0]:return original_step(opt,*a,**kw)
        assert not a and not kw
        ps=opt.param_groups[0]['params'];old=torch._foreach_add(ps,0.);torch._foreach_zero_(ps);original_step(opt)
        for p in ps:
            if 'residual' not in opt.state[p]:opt.state[p]['residual']=torch.zeros_like(p)
        e=[opt.state[p]['residual'] for p in ps];y=torch._foreach_sub(ps,e);new=torch._foreach_add(old,y)
        torch._foreach_copy_(e,torch._foreach_sub(torch._foreach_sub(new,old),y));torch._foreach_copy_(ps,new)
    mod.ALSTM.__init__=init;torch.optim.Adam.step=step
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
    if not rows:
        assert not list(root.glob('run[0-9]*')), 'Existing unsettled run: inspect before any retry'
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
        art=folder.parent/'artifacts';ric=pd.read_pickle(art/'sig_analysis/ric.pkl').sort_index()
        assert len(ric)==871 and ric.index.is_unique and abs(ric.mean()-float(vals['Rank IC']))<1e-12
        r.update(rank_sd=float(ric.std()),monitor_errors=list(dict.fromkeys(errors)),driver_sha=sha(Path(__file__).read_bytes()),days=len(ric))
        (d/'result.json').write_text(json.dumps(r)); rows.append(r)

    print('RESULT',json.dumps(rows[0]),flush=True)
if __name__=='__main__':
    if sys.argv[1:]: worker()
    else: main()
