from pathlib import Path
import json
import pandas as pd
from qlib.contrib.evaluate import risk_analysis
here=Path('/workspace/alstm_nativeact_v2.GvoSwm/l1_rna_full_20261201')
art,=here.glob('mlruns/*/*/artifacts/pred.pkl');art=art.parent
series={p.name:[l.split()[1] for l in p.read_text().splitlines()] for p in (art.parent/'metrics').iterdir() if p.is_file()}
bench=pd.read_pickle(art/'portfolio_analysis/report_normal_1day.pkl').bench
assert len(bench)==871
series.update({'1day.benchmark.'+k:[repr(float(v))] for k,v in risk_analysis(bench,freq='1day').risk.items()})
files=['params.pkl','pred.pkl','label.pkl','portfolio_analysis/report_normal_1day.pkl','portfolio_analysis/port_analysis_1day.pkl','portfolio_analysis/indicator_analysis_1day.pkl']
print(json.dumps(dict(id=art.parent.name,series=series,seconds=(here/'seconds').read_text().strip(),artifacts={k:(art/k).is_file() for k in files},scope='CPU-only metric logs and benchmark report; no params/pred/label contents read; FIFO tainted, numerical research only')))
