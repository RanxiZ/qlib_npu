bash <<'GRU_STATIC'
set -euo pipefail
echo GRU_SM80_STATIC_BEGIN
trap 'printf "GRU_SM80_STATIC_END status=%s\n" "$?"' EXIT
export CUDA_VISIBLE_DEVICES=
python3 - <<'PY'
import collections, hashlib, importlib.util, json, os, re, runpy, shutil, subprocess, tempfile
from pathlib import Path
root = Path(importlib.util.find_spec("torch").origin).parent
build = runpy.run_path(str(root / "version.py"))
assert build["__version__"] == "2.10.0a0+b4e4ee81d3.nv25.12" and build["cuda"] == "13.1", build["__version__"]
tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
lib = root / "lib/libtorch_cuda.so"
out = Path(tempfile.mkdtemp(prefix="gru-sm80-"))
print("IDENTITY", build["__version__"], build["cuda"], build.get("git_version"), str(lib), flush=True)
print("LOCAL", out, flush=True)
print("TOOL", subprocess.check_output([tool, "--version"], text=True).splitlines()[-2:], flush=True)
with (out / "symbols.log").open("w") as f:
    subprocess.run([tool, "--gpu-architecture", "sm_80", "--dump-elf-symbols", str(lib)], stdout=f, check=True, timeout=240)
pattern = re.compile(r"_Z[A-Za-z0-9_]*gru_cell_(?:forward|backward)IffiLi1E[A-Za-z0-9_]*")
with (out / "symbols.log").open() as f:
    symbols = sorted({m.group() for line in f for m in pattern.finditer(line)})
print("SYMBOLS", json.dumps(symbols), flush=True)
assert len([s for s in symbols if "gru_cell_forward" in s]) == 1
with (out / "gru_sm80.sass").open("w") as f:
    subprocess.run([tool, "--gpu-architecture", "sm_80", "--dump-sass", "--function", ",".join(symbols), str(lib)], stdout=f, check=True, timeout=240)
raw = (out / "gru_sm80.sass").read_bytes()
body = raw.decode()
headers = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", body)
assert re.search(r"(?m)^\s*code for sm_80\b", body)
assert all(headers.count(s) == 1 for s in symbols), headers[1::2]
print("SASS", hashlib.sha256(raw).hexdigest(), len(raw), flush=True)
for symbol, block in zip(headers[1::2], headers[2::2]):
    ops = re.findall(r"(?m)^\s*/\*([0-9a-f]+)\*/\s+((?:@!?P\d+\s+)?([A-Z][A-Z0-9.]*).*?);", block)
    assert ops, symbol
    hist = collections.Counter(op for _, _, op in ops if op.startswith(("MUFU", "FFMA", "FMUL", "FADD", "CALL", "FSETP")))
    print("OPS", symbol, json.dumps(hist, sort_keys=True))
    if "gru_cell_forward" in symbol:
        focus = [i for i, (_, _, op) in enumerate(ops) if op.startswith(("MUFU", "CALL"))]
        indices = sorted({j for i in focus for j in range(max(0, i-2), min(len(ops), i+3))})
        for j in indices[:48]:
            print("WINDOW", ops[j][0], ops[j][1].strip())
PY
GRU_STATIC
