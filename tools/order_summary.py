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
