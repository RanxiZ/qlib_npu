import json,os,re,subprocess,sys,time
from pathlib import Path
from npu_protocol_c import occupants,CONFIG,KEYS
root=Path.cwd()
run=root/"candidate_01"
while occupants(): time.sleep(20)
run.mkdir()
start=time.monotonic()
with (run/"qrun.log").open("w") as log:
    p=subprocess.Popen([sys.executable,str(root/"head_worker.py"),str(CONFIG)],cwd=run,stdout=log,stderr=subprocess.STDOUT)
    foreign=set()
    while True:
        try: rc=p.wait(timeout=10); break
        except subprocess.TimeoutExpired: foreign.update(occupants()-{p.pid})
elapsed=time.monotonic()-start
assert rc==0,rc
[f]=(run/"mlruns").glob("*/*/metrics")
metrics={k:(f/k).read_text().splitlines()[-1].split()[1] for k in KEYS}
import pandas as pd
[ric]=(f.parent/"artifacts").rglob("ric.pkl")
s=pd.read_pickle(ric)
txt=(run/"qrun.log").read_text()
result=dict(recorder=f.parent.name,seconds=elapsed,foreign=sorted(foreign),metrics=metrics,rank_mean=float(s.mean()),rank_sd=float(s.std(ddof=1)),epochs=len(re.findall(r"Epoch\d+:",txt)),best=re.findall(r"best score:.*?@\s*(\d+)",txt))
(run/"result.json").write_text(json.dumps(result))
