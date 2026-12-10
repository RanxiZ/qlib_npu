"""Read the completed on-host MLflow recorder and emit metric and artifact identities."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


root = Path(sys.argv[1])
[artifacts] = list(root.glob("mlruns/*/*/artifacts"))
recorder = artifacts.parent
metrics = {p.name: p.read_text().splitlines()[-1].split()[1]
           for p in (recorder / "metrics").iterdir() if p.is_file()}
pred = artifacts / "pred.pkl"
report = artifacts / "portfolio_analysis/report_normal_1day.pkl"
weights = artifacts / "params.pkl"
prediction = pd.read_pickle(pred)
backtest = pd.read_pickle(report)
assert len(prediction) == 261207 and prediction.index.is_unique
assert len(backtest) == 871 and backtest.index.is_unique
print(json.dumps({"recorder": recorder.name, "metrics": metrics, "remote": str(root),
                  "prediction_rows": len(prediction), "backtest_days": len(backtest),
                  "artifact_sha256": {str(p.relative_to(artifacts)): sha(p) for p in
                                      (pred, report, weights)}}, allow_nan=False))
