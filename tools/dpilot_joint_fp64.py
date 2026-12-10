"""Compare frozen production metrics and available fixed-weight CPU replays."""
import json
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root / "gru_phase2/runs/D-Pilot/FP64"
old = json.loads((root / "gru/runs/GRU-RANK-02B/comparison.json").read_text())
pilot = {}
for side, name in {"A":"../a100", "C":"../npu", "B":"a100", "D":"npu"}.items():
    path = out / (name + ".json")
    if path.exists():
        pilot[side] = json.loads(path.read_text())

def compare(series):
    result = {}
    for left, right in ("AC", "AB", "BD", "DC", "BC", "AD"):
        if left not in series or right not in series:
            continue
        rows = {}
        assert len(series[left]) == 14 and series[left].keys() == series[right].keys()
        for key, value in series[left].items():
            x, y = Decimal(value), Decimal(series[right][key])
            checks = {}
            for digits in (6, 7, 8):
                unit = Decimal(1).scaleb(-digits)
                a,b = [v.quantize(unit,rounding=ROUND_HALF_EVEN) for v in (x,y)]
                checks[digits] = dict(left=str(a),right=str(b),passed=a==b,
                                      distance=str(max(Decimal(0),abs(x-b)-unit/2)))
            rows[key] = dict(left=str(x),right=str(y),signed=str(x-y),absolute=str(abs(x-y)),checks=checks)
        result[left+right] = dict(metrics=rows,counts=[sum(r["checks"][d]["passed"] for r in rows.values()) for d in (6,7,8)])
    if "BD" in result:
        for k,v in result["AC"]["metrics"].items():
            assert Decimal(v["signed"]) == sum(Decimal(result[p]["metrics"][k]["signed"]) for p in ("AB","BD","DC"))
    return result

report = {"protocol_C":compare(old["metrics"]), "protocol_C_rank_sd":old["std"],
          "pilot":compare({k:v["metrics"] for k,v in pilot.items()}),
          "pilot_rank_sd":{k:v["rank_sd"] for k,v in pilot.items()}, "pending":sorted(set("ABCD")-pilot.keys())}
(out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
