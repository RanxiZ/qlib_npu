"""Freeze only local source and allowed compact witness values for HiDeVLab."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

here = Path(__file__).resolve().parent
base = here.parent
project = next(p for p in here.parents if (p / "AGENTS.md").is_file())

root_names = ("npu_l1_dw_check.py", "l1_dw_rna.py", "l1_dw_integration.py", "cpu_smoke.py", "fifo_task.sh")
entries = {n: (here / n).read_bytes() for n in root_names}
for n in ("real_sequence.py", "l1_recurrent_fp32.py", "a100_points.json"):
    entries[n] = (base / "controlled_sequence" / n).read_bytes()
entries["real_steps.py"] = (base / "native_bias/real_steps.py").read_bytes()
entries["candidates.py"] = (project / "runs/Acceleration/candidates.py").read_bytes()
entries["frozen_qlib/GRU_NPU.py"] = (project / "source/qlib/contrib/model/GRU_NPU.py").read_bytes()

raw = json.loads((here / "a100_layered_vjp_result.json").read_text())["controlled_dw"]
summary = dict(carrier_valid=raw["carrier_valid"], l0_final_valid=raw["l0_final_valid"],
               rows=[{k: row[k] for k in ("coordinate", "terms_hh", "observed_hh", "observed_ih")}
                     for row in raw["rows"]])
entries["a100_control_summary.json"] = json.dumps(summary).encode()
generated = here / "cannbot_l1_dw/generated"
if generated.is_dir():
    for name in ("l1_dw_rna_reg.asc", "CMakeLists.txt", "build.sh", "wrapper.py", "host_check.py"):
        entries[f"cannbot_reg/{name}"] = (generated / name).read_bytes()

entries["source.sha256"] = "".join(
    f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(entries.items())).encode()

with tarfile.open(here / "l1_dw_source.tar", "w") as tar:
    for name, source in sorted(entries.items()):
        item = tarfile.TarInfo(name)
        item.size = len(source)
        tar.addfile(item, io.BytesIO(source))
