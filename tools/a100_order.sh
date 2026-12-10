(
set -e
echo '===== A100_COPY_BEGIN: GRU_P2_ORDER ====='
d=$(mktemp -d /tmp/gru_p2_order_XXXXXX); cd "$d"; echo "output $d"
trap 'rc=$?; echo "exit=$rc"; if [ "$rc" != 0 ]; then tail -12 qrun.log 2>/dev/null || true; fi; echo "===== A100_COPY_END: GRU_P2_ORDER ====="' EXIT
export PYTHONHASHSEED=20261123 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 CUDA_VISIBLE_DEVICES=GPU-8aebbf0e-cf20-5c7d-646f-20dc0d22d8e6
python3 -u - /tmp/gru_c_five_ekfydv9_/seeded.yaml >qrun.log 2>&1 <<'PY'
import hashlib,json,random,sys,subprocess,time,re,inspect
from pathlib import Path
import numpy as np,torch,qlib.contrib.model.pytorch_gru_ts as m
from torch.utils.data import DataLoader,RandomSampler,SequentialSampler,BatchSampler,get_worker_info
from qlib.cli.run import run
H=hashlib.sha256; sha=lambda b:H(b).hexdigest(); raw=lambda t:t.detach().cpu().contiguous().numpy().tobytes()
assert sha(Path(m.__file__).read_bytes())=="d92bdbaceb46d8e7311b3a50abd122ee931b84f8a9f457ffd99afbacd6d57d2c" and sha(Path(sys.argv[1]).read_bytes())=="f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375"
while True:
    tab=subprocess.check_output(["nvidia-smi"],text=True).split("Processes:")[1]; rows=re.findall(r"^\|\s*(\d+)\s+(?:N/A|\d+)\s+(?:N/A|\d+)\s+(\d+)\s+\S+",tab,re.M); assert rows or "No running processes found" in tab
    if all(g!="0" for g,p in rows): break
    time.sleep(30)
torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
phase=""; epoch=-1; step=0
def emit(kind,**v):
    with open("audit.jsonl","a") as f: print(json.dumps(dict(kind=kind,epoch=epoch,phase=phase,**v),default=str),file=f)
def worker(i):
    if not isinstance(get_worker_info().dataset,m.ConcatDataset): return
    ns=np.random.get_state(); Path(f"worker_{epoch}_{phase}_{i}.json").write_text(json.dumps([get_worker_info().seed,sha(repr(random.getstate()).encode()),sha(ns[1].tobytes()+repr((ns[0],*ns[2:])).encode()),sha(raw(torch.get_rng_state()))]))
def wrap_sampler(cls):
    orig=cls.__iter__
    def observe(self):
        h=H();tail=[];n=0
        for i in orig(self):
            tail.append(i);n+=1
            if len(tail)==800: h.update(np.asarray(tail,dtype="<i8").tobytes());tail=[]
            yield i
        emit("sampler",n=n,complete=h.hexdigest(),tail=tail)
    cls.__iter__=observe
for cls in (RandomSampler,SequentialSampler): wrap_sampler(cls)
bi=BatchSampler.__iter__
def batches(self):
    h=H();n=0
    for b in bi(self): h.update(np.asarray([len(b),*b],dtype="<i8").tobytes());n+=1;yield b
    emit("batches",count=n,sha=h.hexdigest())
BatchSampler.__iter__=batches
class Loader(DataLoader):
    def __init__(self,*a,**k): super().__init__(*a,**dict(k,worker_init_fn=worker))
    def __iter__(self):
        hs=[H() for _ in range(4)];n=0
        for item in super().__iter__():
            if not isinstance(item,(tuple,list)) or len(item)!=2:
                yield item
                continue
            x,w=item
            y=x[:,-1,-1]
            for h,t in zip(hs,(w,y,~torch.isnan(y),torch.isfinite(y))): h.update(raw(t))
            n+=1;yield x,w
        emit("consumed",count=n,hashes=[h.hexdigest() for h in hs])
m.DataLoader=Loader
def wrap(fn,update):
    def call(self,loader):
        global epoch,phase,step
        assert self.device.type=="cuda" and torch.backends.cudnn.enabled and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
        epoch+=int(update);phase="update" if update else ("train_eval" if isinstance(loader.sampler,RandomSampler) else "valid")
        if update and epoch==0:
            h=H()
            for k,t in self.GRU_model.state_dict().items(): h.update(k.encode()+bytes(1)+raw(t))
            assert h.hexdigest()=="b8f18913bffb07db3c11c5ec6d68f5b9ba1b731d05e96fe93cd70d1133777b8a" and not self.train_optimizer.state
            emit("initial",sha=h.hexdigest(),buffers=[k for k,_ in self.GRU_model.named_buffers()],groups=[{k:v for k,v in g.items() if k!="params"} for g in self.train_optimizer.param_groups])
            def before(o,args,kw):
                global step
                if step<16 or step in (307,613) or 2456<=step<2472: torch.save({k:(p.detach().cpu(),p.grad.detach().cpu(),{n:v.detach().cpu() if torch.is_tensor(v) else v for n,v in o.state.get(p,{}).items()}) for k,p in self.GRU_model.named_parameters()},f"before_{step}.pt")
                step+=1
            self.train_optimizer.register_step_pre_hook(before)
        v=fn(self,loader)
        if not update: emit("score",loss=float(v[0]),score=float(v[1]))
        return v
    return call
m.GRU.train_epoch=wrap(m.GRU.train_epoch,True);m.GRU.test_epoch=wrap(m.GRU.test_epoch,False);sys.argv[0]="qrun";run()
PY
python3 - <<'PY'
import json,hashlib
from pathlib import Path
a=list(map(json.loads,Path("audit.jsonl").read_text().splitlines()))
def sig(rows):return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
print("initial",next(r for r in a if r["kind"]=="initial"))
for e in sorted({r["epoch"] for r in a if r["kind"]=="score"}):
    phases=["update","train_eval","valid"]; part=[r for r in a if r["epoch"]==e]; keys=["sampler","batches","consumed"]
    by=[[next(r for r in part if r["phase"]==p and r["kind"]==k) for p in phases] for k in keys]
    w=[json.loads(Path(f"worker_{e}_{p}_{i}.json").read_text()) for p in phases for i in range(20)]
    print(e,*map(sig,by),sig(w),*[r["score"] for r in part if r["kind"]=="score"])
print("metrics",{p.name:p.read_text().splitlines()[-1].split()[1] for p in next(Path("mlruns").glob("*/*/metrics")).iterdir() if p.is_file()})
PY
)
