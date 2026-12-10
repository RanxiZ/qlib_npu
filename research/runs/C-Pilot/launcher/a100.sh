(
set -eu
echo '===== A100_COPY_BEGIN: ALSTM_C_PILOT ====='
trap 'echo "status=$? ===== A100_COPY_END: ALSTM_C_PILOT ====="' EXIT
export ALSTM_SIDE=A100
cd /home/h60072769
mkdir -p alstm_phase2_evidence/C-Pilot
cd alstm_phase2_evidence/C-Pilot
exec 9>handoff.lock
flock -n 9 || { echo '已有交接进程'; exit 1; }
/usr/bin/python3 -u - <<'PYBUILD'
from pathlib import Path
import hashlib
src=Path('/tmp/alstm_B_five_20261125/b_five.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='3f9b1ea3d021b01c5258cc11960bda8c0f69d80ccf2dd60a6cf298864461350e'
s=src.decode(); a=s.index('root=Path('); s=s[:a]+'root=Path(__file__).resolve().parent'+s[s.index('\n',a):]
hook='''    original_step=torch.optim.Adam.step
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
'''
s=s.replace('    cli.workflow(',hook+'    cli.workflow(').replace('while sum(map(valid,rows))<5:',"if not rows:\n        assert not list(root.glob('run[0-9]*')), 'inspect existing run; no retry'")
s=s[:s.index('    for i,r in enumerate(rows):')]+"    print('RESULT',json.dumps(dict(rows[0],monitor_errors=sorted(set(rows[0]['monitor_errors'])))),flush=True)\n"+s[s.index("if __name__=='__main__':"):]
compile(s,'cpilot.py','exec'); p=Path('cpilot.py'); assert not p.exists() or p.read_text()==s; p.write_text(s)
PYBUILD
nvidia-smi -i 2 --query-gpu=index,name,uuid,memory.used --format=csv,noheader
echo "空卡后运行一次。日志 $PWD/run01/qrun.log"
/usr/bin/python3 -Bu cpilot.py >driver.log 2>&1 & job=$!
while kill -0 "$job" 2>/dev/null; do date '+%T'; if [ -e run01/qrun.log ]; then tail -1 run01/qrun.log; else echo '等待启动'; fi; sleep 20; done
wait "$job" || { tail -12 driver.log; exit 1; }
grep '^RESULT ' driver.log
/usr/bin/python3 - <<'PYSTATS'
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
art,=Path('run01/mlruns').glob('*/*/artifacts'); sha=lambda b:hashlib.sha256(b).hexdigest()
src=Path('/tmp/alstm_B_five_20261125/rank_replay_v2/rank_b.py').read_bytes(); assert sha(src)=='ac4054523cc26940054f62b253e7e65b12caabfa5b21422a86c64211c3cc8801'
s=src.decode(); exec(s[s.index('def business'):s.index('cfg=YAML')]); pf=art/'portfolio_analysis'
ric=pd.read_pickle(art/'sig_analysis/ric.pkl').sort_index(); pred=pd.read_pickle(art/'pred.pkl').iloc[:,0].sort_index(); assert len(ric)==871 and len(pred)==261207
r=pred.groupby(level='datetime').rank(); print('BUSINESS',business(pd.read_pickle(pf/'positions_normal_1day.pkl'),pd.read_pickle(pf/'indicators_normal_1day_obj.pkl')))
print('RANK',ric.mean(),ric.std(),sha(pd.util.hash_pandas_object(r,index=True).values.astype('<u8').tobytes()))
PYSTATS
)
