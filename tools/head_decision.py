import json,sys
from pathlib import Path
from decimal import Decimal as D, ROUND_HALF_EVEN
from statistics import median
root=Path(__file__).resolve().parents[2]/"gru/runs/GRU_PROTOCOL_C"
refs=json.loads((root/"a100_five.json").read_text())["runs"]
base=[json.loads(s)["metrics"] for s in (root/"npu_all.jsonl").read_text().splitlines()]
r=json.loads(Path(sys.argv[1]).read_text())
def detail(v,target,d):
    q=D(1).scaleb(-d)
    center=target.quantize(q,rounding=ROUND_HALF_EVEN)
    return [v.quantize(q,rounding=ROUND_HALF_EVEN)==center,str(max(D(0),abs(v-center)-q/2))]
out={}
for k,v in r["metrics"].items():
    ref=D(refs[0]["metrics"][k])
    assert all(D(row["metrics"][k])==ref for row in refs)
    nv=D(base[0][k]); assert all(D(row[k])==nv for row in base)
    out[k]=dict(candidate=v,a100=str(ref),baseline=str(nv),delta=str(D(v)-ref),candidate_checks=[detail(D(v),ref,d) for d in (6,7,8)],baseline_checks=[detail(nv,ref,d) for d in (6,7,8)])
assert len(out)==14
print(json.dumps(dict(counts=[sum(row["candidate_checks"][j][0] for row in out.values()) for j in range(3)],ratio=r["seconds"]/377.617,metrics=out),indent=2))
