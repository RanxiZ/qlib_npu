"""Summarize signed and absolute error across all 64 weight coordinates."""
import json
from pathlib import Path

import numpy as np

for batch in (0, 307, 613):
    for step in (0, 2456):
        with np.load(Path(f"head_{batch}_{step}.npz")) as data:
            ref = data["reference"].reshape(64)
            for name in ("native", "candidate"):
                error = data[name].reshape(64) - ref
                assert np.isfinite(error).all()
                absolute = np.abs(error)
                index = int(absolute.argmax())
                print(json.dumps(dict(batch=batch, step=step, path=name,
                    max_abs=float(absolute[index]), mean_abs=float(absolute.mean()),
                    abs_p50_p90_p99=np.quantile(absolute,[.5,.9,.99]).tolist(),
                    signed_mean=float(error.mean()), signed_at_max=float(error[index]),
                    index=index, signed_error=error.tolist())))
