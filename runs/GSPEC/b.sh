(
set -euo pipefail
echo GRU_GSPEC_B_BEGIN
trap 'echo "GRU_GSPEC_B_END status=$?"' EXIT
cd /home/h60072769/qlib/examples
out=$(mktemp -d /tmp/gru_gspec_b.XXXXXX); cd "$out"; echo "local=$out"
root=/tmp/gru_a100_five_135o7yej
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=20261123 python3 -u - "$root/seeded.yaml" "$root"/run_1/mlruns/*/b4d9ae54eb4143b99a5f6449f3f05260/artifacts >replay.log 2>&1 <<'PY' || { tail -12 replay.log; exit 1; }
import sys, io, pickle, hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, qlib
from ruamel.yaml import YAML
from qlib.utils import init_instance_by_config
from qlib.contrib.eva.alpha import calc_ic
from qlib.contrib.evaluate import risk_analysis
from qlib.backtest import backtest
cfg, art = map(Path, sys.argv[1:])
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(cfg) in {"26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5","f77e7886bfdec1f7bc9497988db99da10d7fc8870a7bf088aef280e334165375"}
class CPUReader(pickle.Unpickler):
    def find_class(self, m, n):
        if (m,n)==("torch.storage","_load_from_bytes"):
            return lambda b: torch.load(io.BytesIO(b),map_location="cpu",weights_only=False)
        return super().find_class(m,n)
torch.set_num_threads(1); torch.backends.mkldnn.enabled=False
with (art/"params.pkl").open("rb") as f: net=CPUReader(f).load().GRU_model.cpu().eval()
finger={k:hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k,v in net.named_parameters()}
assert hashlib.sha256(json.dumps(finger,sort_keys=True).encode()).hexdigest()=="ca286d2fd8553af339837fd73359acf5336c1a035923857ceb625dac79d921cf"
net=net.double()
c=YAML(typ="safe").load(cfg); qlib.init(**c["qlib_init"])
v=init_instance_by_config(c["task"]["dataset"]).prepare("test",col_set=["feature","label"],data_key="infer")
v.config(fillna_type="ffill+bfill"); idx=v.get_index(); label=pd.read_pickle(art/"label.pkl").iloc[:,0]
assert len(idx)==261207 and idx.is_unique and idx.equals(pd.read_pickle(art/"pred.pkl").index)
assert label.index.is_unique and idx.sort_values().equals(label.index.sort_values())
parts=[]; start=time.monotonic()
with torch.inference_mode():
    for i in range(0,len(idx),512):
        raw=v[np.arange(i,min(i+512,len(idx)))][:,:,:-1]; assert raw.dtype==np.float32
        h=net.rnn(torch.from_numpy(np.ascontiguousarray(raw)).double())[0]
        parts.append(net.fc_out(h[:,-1,:]).reshape(-1).numpy())
s=pd.DataFrame({"score":np.concatenate(parts)},index=idx); infer=time.monotonic()-start
assert s.score.dtype==np.float64 and np.isfinite(s.values).all()
s.to_pickle("pred64.pkl"); pd.testing.assert_frame_equal(s,pd.read_pickle("pred64.pkl"),check_exact=True)
ic,r=calc_ic(s.score,label); assert len(r)==871 and r.notna().all() and ic.notna().all()
pd.DataFrame(dict(ic=ic,ric=r)).to_pickle("daily.pkl"); p=c["port_analysis_config"]; p["strategy"]["kwargs"]["signal"]=s
ex=p.get("executor",{"class":"SimulatorExecutor","module_path":"qlib.backtest.executor","kwargs":{"time_per_step":"day","generate_portfolio_metrics":True}})
start=time.monotonic(); port,ind=backtest(executor=ex,strategy=p["strategy"],**p["backtest"]); report=port["1day"][0]
bt=time.monotonic()-start; assert len(report)==871; pd.to_pickle((port,ind),"business.pkl")
m={"IC":ic.mean(),"ICIR":ic.mean()/ic.std(),"Rank IC":r.mean(),"Rank ICIR":r.mean()/r.std()}
for k,x in [("without",report["return"]-report["bench"]),("with",report["return"]-report["bench"]-report["cost"])]:
    m.update({f"1day.excess_return_{k}_cost.{a}":b for a,b in risk_analysis(x,freq="1day")["risk"].items()})
assert len(m)==14 and np.isfinite(list(m.values())).all()
print("RESULT",json.dumps(dict(metrics={k:str(float(x)) for k,x in m.items()},rank_sd=float(r.std()),infer_s=infer,bt_s=bt,recorder=art.parent.name,checkpoint_sha=digest(art/"params.pkl"),rows=len(s),days=len(r))))
PY
grep '^RESULT ' replay.log
)
